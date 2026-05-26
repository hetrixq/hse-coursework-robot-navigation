#!/usr/bin/env python3
import argparse
import glob
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


DEFAULT_IN_DIR = "data/extracted/seregus-dataset-real3-_0"
DEFAULT_OUT_DIR = "data/processed/seregus-dataset-real3-_0"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Filter and downsample LiDAR .npy frames for mapping/SLAM experiments."
    )
    parser.add_argument(
        "--in-dir", default=DEFAULT_IN_DIR, help="Directory with frame_*.npy files"
    )
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help="Output directory")
    parser.add_argument(
        "--voxel-size", type=float, default=0.05, help="Voxel size in meters"
    )
    parser.add_argument(
        "--sor-neighbors", type=int, default=20, help="SOR neighbor count"
    )
    parser.add_argument(
        "--sor-std-ratio", type=float, default=2.0, help="SOR standard deviation ratio"
    )
    parser.add_argument(
        "--min-range",
        type=float,
        default=0.3,
        help="Drop points closer than this range",
    )
    parser.add_argument(
        "--max-range",
        type=float,
        default=80.0,
        help="Drop points farther than this range",
    )
    parser.add_argument(
        "--min-z", type=float, default=None, help="Optional minimum z filter"
    )
    parser.add_argument(
        "--max-z", type=float, default=None, help="Optional maximum z filter"
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="Process only the first N frames"
    )
    parser.add_argument(
        "--export", choices=("none", "pcd", "ply", "both"), default="none"
    )
    return parser.parse_args()


def load_points(path: Path) -> np.ndarray:
    points = np.load(path).astype(np.float32, copy=False)
    if points.ndim != 2 or points.shape[1] not in (3, 4):
        raise ValueError(
            f"Unexpected shape {points.shape} in {path}; expected (N,3) or (N,4)"
        )
    if points.shape[1] == 3:
        intensity = np.zeros((points.shape[0], 1), dtype=np.float32)
        points = np.hstack((points, intensity))
    return points


def apply_basic_filters(points: np.ndarray, args: argparse.Namespace) -> np.ndarray:
    mask = np.isfinite(points).all(axis=1)
    xyz = points[:, :3]
    ranges = np.linalg.norm(xyz, axis=1)
    mask &= ranges >= args.min_range
    mask &= ranges <= args.max_range

    if args.min_z is not None:
        mask &= xyz[:, 2] >= args.min_z
    if args.max_z is not None:
        mask &= xyz[:, 2] <= args.max_z

    return points[mask]


def voxel_downsample_xyzi(points: np.ndarray, voxel_size: float) -> np.ndarray:
    if voxel_size <= 0 or points.shape[0] == 0:
        return points

    voxel_idx = np.floor(points[:, :3] / voxel_size).astype(np.int64)
    _, inverse, counts = np.unique(
        voxel_idx, axis=0, return_inverse=True, return_counts=True
    )

    sums = np.zeros((counts.shape[0], points.shape[1]), dtype=np.float64)
    np.add.at(sums, inverse, points)
    return (sums / counts[:, None]).astype(np.float32)


def remove_statistical_outliers(
    points: np.ndarray, nb_neighbors: int, std_ratio: float
) -> np.ndarray:
    if points.shape[0] == 0 or nb_neighbors <= 0:
        return points
    if points.shape[0] <= nb_neighbors:
        return points

    tree = cKDTree(points[:, :3])
    distances, _ = tree.query(points[:, :3], k=nb_neighbors + 1, workers=-1)
    mean_distances = distances[:, 1:].mean(axis=1)
    threshold = mean_distances.mean() + std_ratio * mean_distances.std()
    return points[mean_distances <= threshold]


def write_pcd_ascii(path: Path, points: np.ndarray) -> None:
    header = "\n".join(
        [
            "# .PCD v0.7 - Point Cloud Data file format",
            "VERSION 0.7",
            "FIELDS x y z intensity",
            "SIZE 4 4 4 4",
            "TYPE F F F F",
            "COUNT 1 1 1 1",
            f"WIDTH {points.shape[0]}",
            "HEIGHT 1",
            "VIEWPOINT 0 0 0 1 0 0 0",
            f"POINTS {points.shape[0]}",
            "DATA ascii",
        ]
    )
    np.savetxt(path, points[:, :4], fmt="%.6f", header=header, comments="")


def write_ply_ascii(path: Path, points: np.ndarray) -> None:
    header = "\n".join(
        [
            "ply",
            "format ascii 1.0",
            f"element vertex {points.shape[0]}",
            "property float x",
            "property float y",
            "property float z",
            "property float intensity",
            "end_header",
        ]
    )
    np.savetxt(path, points[:, :4], fmt="%.6f", header=header, comments="")


def export_cloud(points: np.ndarray, stem: str, out_dir: Path, mode: str) -> None:
    if mode == "none":
        return

    if mode in ("pcd", "both"):
        write_pcd_ascii(out_dir / "pcd" / f"{stem}.pcd", points)
    if mode in ("ply", "both"):
        write_ply_ascii(out_dir / "ply" / f"{stem}.ply", points)


def main() -> None:
    args = parse_args()
    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    npy_dir = out_dir / "npy"
    npy_dir.mkdir(parents=True, exist_ok=True)
    if args.export in ("pcd", "both"):
        (out_dir / "pcd").mkdir(parents=True, exist_ok=True)
    if args.export in ("ply", "both"):
        (out_dir / "ply").mkdir(parents=True, exist_ok=True)

    files = sorted(Path(p) for p in glob.glob(str(in_dir / "*.npy")))
    if args.limit is not None:
        files = files[: args.limit]
    if not files:
        raise SystemExit(f"No .npy files found in: {in_dir}")

    total_before = 0
    total_after = 0
    for i, path in enumerate(files):
        points = load_points(path)
        n_before = points.shape[0]
        points = apply_basic_filters(points, args)
        points = voxel_downsample_xyzi(points, args.voxel_size)
        points = remove_statistical_outliers(
            points, args.sor_neighbors, args.sor_std_ratio
        )

        np.save(npy_dir / path.name, points.astype(np.float32, copy=False))
        export_cloud(points, path.stem, out_dir, args.export)

        total_before += n_before
        total_after += points.shape[0]
        if (i + 1) % 100 == 0 or (i + 1) == len(files):
            print(f"Processed {i + 1}/{len(files)} frames")

    reduction = 100.0 * (1.0 - total_after / total_before) if total_before else 0.0
    print(f"Done: {out_dir}")
    print(f"Points before: {total_before}")
    print(f"Points after:  {total_after}")
    print(f"Reduction: {reduction:.1f}%")


if __name__ == "__main__":
    main()
