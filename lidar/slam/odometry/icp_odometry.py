#!/usr/bin/env python3
import argparse
import csv
import math
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


DEFAULT_MANIFEST = "data/slam/seregus-dataset-real3-_0/manifest.csv"
DEFAULT_OUT_DIR = "data/slam/seregus-dataset-real3-_0/icp_baseline"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a simple offline LiDAR ICP odometry baseline."
    )
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--split", default="train", choices=("train", "val", "test", "all")
    )
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument(
        "--max-points",
        type=int,
        default=5000,
        help="Deterministic per-frame point cap for ICP",
    )
    parser.add_argument(
        "--max-correspondence",
        type=float,
        default=1.0,
        help="Max XY correspondence distance, meters",
    )
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--min-z", type=float, default=-2.0)
    parser.add_argument("--max-z", type=float, default=3.0)
    parser.add_argument("--map-every", type=int, default=5)
    parser.add_argument("--map-max-points-per-frame", type=int, default=3000)
    return parser.parse_args()


def read_manifest(path: Path, split: str) -> list[dict[str, str]]:
    with path.open("r", newline="") as f:
        rows = list(csv.DictReader(f))
    if split != "all":
        rows = [row for row in rows if row["split"] == split]
    rows.sort(key=lambda row: int(row["frame_index"]))
    return rows


def load_points(path: str, min_z: float, max_z: float) -> np.ndarray:
    points = np.load(path).astype(np.float32, copy=False)
    if points.ndim != 2 or points.shape[1] not in (3, 4):
        raise ValueError(
            f"Unexpected shape {points.shape} in {path}; expected (N,3) or (N,4)"
        )
    mask = (points[:, 2] >= min_z) & (points[:, 2] <= max_z)
    return points[mask, :3]


def deterministic_sample(points: np.ndarray, max_points: int) -> np.ndarray:
    if max_points <= 0 or points.shape[0] <= max_points:
        return points
    indices = np.linspace(0, points.shape[0] - 1, max_points, dtype=np.int64)
    return points[indices]


def best_fit_transform_2d(source_xy: np.ndarray, target_xy: np.ndarray) -> np.ndarray:
    source_centroid = source_xy.mean(axis=0)
    target_centroid = target_xy.mean(axis=0)
    source_centered = source_xy - source_centroid
    target_centered = target_xy - target_centroid

    h = source_centered.T @ target_centered
    u, _, vt = np.linalg.svd(h)
    r = vt.T @ u.T
    if np.linalg.det(r) < 0:
        vt[-1, :] *= -1
        r = vt.T @ u.T
    t = target_centroid - r @ source_centroid

    transform = np.eye(3, dtype=np.float64)
    transform[:2, :2] = r
    transform[:2, 2] = t
    return transform


def apply_transform_2d(points_xy: np.ndarray, transform: np.ndarray) -> np.ndarray:
    return points_xy @ transform[:2, :2].T + transform[:2, 2]


def icp_2d(
    source_xyz: np.ndarray, target_xyz: np.ndarray, args: argparse.Namespace
) -> tuple[np.ndarray, dict[str, float]]:
    source_xy = source_xyz[:, :2].astype(np.float64, copy=False)
    target_xy = target_xyz[:, :2].astype(np.float64, copy=False)
    tree = cKDTree(target_xy)

    transform = np.eye(3, dtype=np.float64)
    prev_error = None
    inlier_count = 0
    mean_error = float("inf")

    for _ in range(args.iterations):
        transformed = apply_transform_2d(source_xy, transform)
        distances, indices = tree.query(transformed, k=1, workers=-1)
        mask = distances <= args.max_correspondence
        inlier_count = int(mask.sum())
        if inlier_count < 10:
            break

        delta = best_fit_transform_2d(transformed[mask], target_xy[indices[mask]])
        transform = delta @ transform
        mean_error = float(distances[mask].mean())

        if prev_error is not None and abs(prev_error - mean_error) < 1e-4:
            break
        prev_error = mean_error

    metrics = {
        "fitness": float(inlier_count / max(source_xy.shape[0], 1)),
        "mean_error": mean_error,
        "inliers": inlier_count,
    }
    return transform, metrics


def transform_xyz_2d(points_xyz: np.ndarray, transform: np.ndarray) -> np.ndarray:
    transformed = points_xyz.copy()
    transformed[:, :2] = apply_transform_2d(points_xyz[:, :2], transform)
    return transformed


def yaw_from_transform(transform: np.ndarray) -> float:
    return math.atan2(transform[1, 0], transform[0, 0])


def write_pcd_ascii(path: Path, points: np.ndarray) -> None:
    header = "\n".join(
        [
            "# .PCD v0.7 - Point Cloud Data file format",
            "VERSION 0.7",
            "FIELDS x y z",
            "SIZE 4 4 4",
            "TYPE F F F",
            "COUNT 1 1 1",
            f"WIDTH {points.shape[0]}",
            "HEIGHT 1",
            "VIEWPOINT 0 0 0 1 0 0 0",
            f"POINTS {points.shape[0]}",
            "DATA ascii",
        ]
    )
    np.savetxt(path, points[:, :3], fmt="%.6f", header=header, comments="")


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = read_manifest(Path(args.manifest), args.split)
    rows = rows[:: args.stride]
    if args.max_frames is not None:
        rows = rows[: args.max_frames]
    if len(rows) < 2:
        raise SystemExit("Need at least two frames for ICP odometry")

    trajectory_rows = []
    registration_rows = []
    world_from_frame = np.eye(3, dtype=np.float64)
    transforms = [world_from_frame.copy()]

    prev_points = deterministic_sample(
        load_points(rows[0]["path"], args.min_z, args.max_z), args.max_points
    )
    map_chunks = [
        deterministic_sample(
            load_points(rows[0]["path"], args.min_z, args.max_z),
            args.map_max_points_per_frame,
        )
    ]

    trajectory_rows.append(
        {
            "frame_index": rows[0]["frame_index"],
            "timestamp_s": rows[0].get("timestamp_s", ""),
            "x": 0.0,
            "y": 0.0,
            "yaw_rad": 0.0,
        }
    )

    for i in range(1, len(rows)):
        current_full = load_points(rows[i]["path"], args.min_z, args.max_z)
        current_points = deterministic_sample(current_full, args.max_points)
        prev_from_current, metrics = icp_2d(current_points, prev_points, args)
        world_from_frame = world_from_frame @ prev_from_current
        transforms.append(world_from_frame.copy())

        trajectory_rows.append(
            {
                "frame_index": rows[i]["frame_index"],
                "timestamp_s": rows[i].get("timestamp_s", ""),
                "x": world_from_frame[0, 2],
                "y": world_from_frame[1, 2],
                "yaw_rad": yaw_from_transform(world_from_frame),
            }
        )
        registration_rows.append(
            {
                "source_frame": rows[i]["frame_index"],
                "target_frame": rows[i - 1]["frame_index"],
                "fitness": metrics["fitness"],
                "mean_error": metrics["mean_error"],
                "inliers": metrics["inliers"],
            }
        )

        if i % args.map_every == 0:
            sampled_map_points = deterministic_sample(
                current_full, args.map_max_points_per_frame
            )
            map_chunks.append(transform_xyz_2d(sampled_map_points, world_from_frame))

        prev_points = current_points
        if i % 25 == 0 or i == len(rows) - 1:
            print(f"Registered {i + 1}/{len(rows)} frames")

    trajectory_path = out_dir / "trajectory.csv"
    with trajectory_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(trajectory_rows[0].keys()))
        writer.writeheader()
        writer.writerows(trajectory_rows)

    registration_path = out_dir / "registrations.csv"
    with registration_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(registration_rows[0].keys()))
        writer.writeheader()
        writer.writerows(registration_rows)

    map_points = np.vstack(map_chunks).astype(np.float32)
    np.save(out_dir / "map.npy", map_points)
    write_pcd_ascii(out_dir / "map.pcd", map_points)
    np.savez(out_dir / "transforms_2d.npz", transforms=np.stack(transforms, axis=0))

    fitness = np.array([row["fitness"] for row in registration_rows], dtype=np.float64)
    errors = np.array(
        [row["mean_error"] for row in registration_rows], dtype=np.float64
    )
    with (out_dir / "summary.txt").open("w") as f:
        f.write(f"manifest={args.manifest}\n")
        f.write(f"split={args.split}\n")
        f.write(f"frames={len(rows)}\n")
        f.write(f"stride={args.stride}\n")
        f.write(f"max_points={args.max_points}\n")
        f.write(f"max_correspondence={args.max_correspondence}\n")
        f.write(f"fitness_mean={fitness.mean():.4f}\n")
        f.write(f"fitness_min={fitness.min():.4f}\n")
        f.write(f"mean_error_mean={errors.mean():.4f}\n")
        f.write(f"mean_error_max={errors.max():.4f}\n")
        f.write(f"map_points={map_points.shape[0]}\n")
        f.write(f"final_x={world_from_frame[0, 2]:.4f}\n")
        f.write(f"final_y={world_from_frame[1, 2]:.4f}\n")
        f.write(f"final_yaw_rad={yaw_from_transform(world_from_frame):.4f}\n")

    print(f"Done: {out_dir}")
    print(f"Trajectory: {trajectory_path}")
    print(f"Map points: {map_points.shape[0]}")


if __name__ == "__main__":
    main()
