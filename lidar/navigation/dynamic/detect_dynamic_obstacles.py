#!/usr/bin/env python3
import sys
from pathlib import Path

sys.path.insert(
    0, next(str(p) for p in Path(__file__).resolve().parents if (p / "lidar").is_dir())
)

import argparse
import csv
import math

import numpy as np
from scipy import ndimage

from lidar.common import ensure_dir, load_json, write_csv_rows, write_json


DEFAULT_MANIFEST = "data/slam/run-7/manifest.csv"
DEFAULT_TRAJECTORY = "data/slam/run-7/icp_baseline_all_stride5/trajectory.csv"
DEFAULT_GRID = "data/navigation/run-7/occupancy_grid.npy"
DEFAULT_METADATA = "data/navigation/run-7/occupancy_metadata.json"
DEFAULT_OUT_DIR = "data/navigation/run-7/dynamic_candidates"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect transient obstacle candidates in LiDAR frames."
    )
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST)
    parser.add_argument("--trajectory", default=DEFAULT_TRAJECTORY)
    parser.add_argument("--grid", default=DEFAULT_GRID)
    parser.add_argument("--metadata", default=DEFAULT_METADATA)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--min-z", type=float, default=0.20)
    parser.add_argument("--max-z", type=float, default=1.90)
    parser.add_argument("--min-range", type=float, default=0.80)
    parser.add_argument("--max-range", type=float, default=12.0)
    parser.add_argument("--min-cluster-cells", type=int, default=4)
    parser.add_argument("--max-cluster-cells", type=int, default=120)
    parser.add_argument("--min-cluster-points", type=int, default=20)
    parser.add_argument("--max-track-gap", type=int, default=2)
    parser.add_argument("--max-link-speed", type=float, default=2.5)
    parser.add_argument("--min-track-length", type=int, default=4)
    parser.add_argument(
        "--save-top-tracks",
        type=int,
        default=10,
        help="Save point CSV files for the top N linked tracks",
    )
    return parser.parse_args()


def read_manifest(path: Path) -> dict[int, dict]:
    rows: dict[int, dict] = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            rows[int(row["frame_index"])] = row
    return rows


def read_trajectory(path: Path) -> list[dict]:
    rows = []
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            rows.append(
                {
                    "frame_index": int(row["frame_index"]),
                    "timestamp_s": float(row["timestamp_s"]),
                    "x": float(row["x"]),
                    "y": float(row["y"]),
                    "yaw_rad": float(row["yaw_rad"]),
                }
            )
    return rows


def transform_xy(points_xy: np.ndarray, x: float, y: float, yaw: float) -> np.ndarray:
    c = math.cos(yaw)
    s = math.sin(yaw)
    rot = np.array([[c, -s], [s, c]], dtype=np.float32)
    return points_xy @ rot.T + np.array([x, y], dtype=np.float32)


def grid_cells_from_world(points_xy: np.ndarray, metadata: dict) -> np.ndarray:
    resolution = float(metadata["resolution"])
    origin = np.array([metadata["origin_x"], metadata["origin_y"]], dtype=np.float32)
    return np.floor((points_xy - origin) / resolution).astype(np.int32)


def build_cluster_rows(
    frame: dict,
    points_path: Path,
    grid: np.ndarray,
    metadata: dict,
    args: argparse.Namespace,
) -> tuple[list[dict], np.ndarray]:
    points = np.load(points_path).astype(np.float32, copy=False)
    xyz = points[:, :3]
    local_range = np.linalg.norm(xyz[:, :2], axis=1)
    mask = (
        (xyz[:, 2] >= args.min_z)
        & (xyz[:, 2] <= args.max_z)
        & (local_range >= args.min_range)
        & (local_range <= args.max_range)
    )
    xyz = xyz[mask]
    if xyz.size == 0:
        return [], np.zeros_like(grid, dtype=np.uint8)

    world_xy = transform_xy(xyz[:, :2], frame["x"], frame["y"], frame["yaw_rad"])
    cells = grid_cells_from_world(world_xy, metadata)
    height, width = grid.shape
    valid = (
        (cells[:, 0] >= 0)
        & (cells[:, 0] < width)
        & (cells[:, 1] >= 0)
        & (cells[:, 1] < height)
    )
    cells = cells[valid]
    world_xy = world_xy[valid]
    if cells.size == 0:
        return [], np.zeros_like(grid, dtype=np.uint8)

    # Transient candidates: current LiDAR returns inside cells considered free in the static map.
    free_hit = grid[cells[:, 1], cells[:, 0]] == 0
    cells = cells[free_hit]
    world_xy = world_xy[free_hit]
    if cells.size == 0:
        return [], np.zeros_like(grid, dtype=np.uint8)

    candidate = np.zeros_like(grid, dtype=bool)
    candidate[cells[:, 1], cells[:, 0]] = True
    labels, n_labels = ndimage.label(
        candidate, structure=np.ones((3, 3), dtype=np.uint8)
    )

    rows = []
    for label in range(1, n_labels + 1):
        ys, xs = np.where(labels == label)
        cell_count = int(xs.size)
        if cell_count < args.min_cluster_cells or cell_count > args.max_cluster_cells:
            continue
        member_mask = labels[cells[:, 1], cells[:, 0]] == label
        cluster_points = world_xy[member_mask]
        point_count = int(cluster_points.shape[0])
        if point_count < args.min_cluster_points:
            continue
        centroid = cluster_points.mean(axis=0)
        spread = np.percentile(
            np.linalg.norm(cluster_points - centroid[None, :], axis=1), 90
        )
        rows.append(
            {
                "frame_index": frame["frame_index"],
                "timestamp_s": frame["timestamp_s"],
                "cluster_id": label,
                "centroid_x": float(centroid[0]),
                "centroid_y": float(centroid[1]),
                "cell_count": cell_count,
                "point_count": point_count,
                "spread_p90_m": float(spread),
                "score": float(point_count / max(spread, 0.2)),
            }
        )

    return rows, candidate.astype(np.uint8)


def link_tracks(
    clusters: list[dict], max_gap: int, max_speed: float, min_track_length: int
) -> list[list[dict]]:
    by_frame: dict[int, list[dict]] = {}
    for cluster in clusters:
        by_frame.setdefault(cluster["frame_index"], []).append(cluster)

    tracks: list[list[dict]] = []
    active: list[list[dict]] = []
    for frame_index in sorted(by_frame):
        candidates = sorted(
            by_frame[frame_index], key=lambda row: row["score"], reverse=True
        )
        used = set()
        new_active: list[list[dict]] = []
        for track in active:
            last = track[-1]
            best_idx = None
            best_dist = float("inf")
            dt = (
                max(candidates[0]["timestamp_s"] - last["timestamp_s"], 1e-6)
                if candidates
                else 1e-6
            )
            for idx, cand in enumerate(candidates):
                if idx in used:
                    continue
                frame_gap = cand["frame_index"] - last["frame_index"]
                if frame_gap <= 0 or frame_gap > max_gap * 5 + 5:
                    continue
                dist = math.hypot(
                    cand["centroid_x"] - last["centroid_x"],
                    cand["centroid_y"] - last["centroid_y"],
                )
                if dist / dt <= max_speed and dist < best_dist:
                    best_idx = idx
                    best_dist = dist
            if best_idx is not None:
                used.add(best_idx)
                new_active.append(track + [candidates[best_idx]])
            else:
                if len(track) >= min_track_length:
                    tracks.append(track)

        for idx, cand in enumerate(candidates):
            if idx not in used:
                new_active.append([cand])
        active = new_active

    for track in active:
        if len(track) >= min_track_length:
            tracks.append(track)
    tracks.sort(key=lambda t: (len(t), sum(row["score"] for row in t)), reverse=True)
    return tracks


def main() -> None:
    args = parse_args()
    manifest = read_manifest(Path(args.manifest))
    trajectory = read_trajectory(Path(args.trajectory))
    grid = np.load(args.grid)
    metadata = load_json(args.metadata)

    out_dir = ensure_dir(args.out_dir)

    all_clusters = []
    heatmap = np.zeros_like(grid, dtype=np.uint16)
    processed_frames = 0
    for pose in trajectory:
        frame_info = manifest.get(pose["frame_index"])
        if frame_info is None:
            continue
        rows, candidate_grid = build_cluster_rows(
            pose, Path(frame_info["path"]), grid, metadata, args
        )
        all_clusters.extend(rows)
        heatmap += candidate_grid.astype(np.uint16)
        processed_frames += 1

    cluster_fields = [
        "frame_index",
        "timestamp_s",
        "cluster_id",
        "centroid_x",
        "centroid_y",
        "cell_count",
        "point_count",
        "spread_p90_m",
        "score",
    ]
    write_csv_rows(out_dir / "dynamic_clusters.csv", all_clusters, cluster_fields)
    np.save(out_dir / "transient_heatmap.npy", heatmap)

    tracks = link_tracks(
        all_clusters, args.max_track_gap, args.max_link_speed, args.min_track_length
    )
    track_rows = []
    best_track_rows = []
    for track_id, track in enumerate(tracks):
        first = track[0]
        last = track[-1]
        dt = last["timestamp_s"] - first["timestamp_s"]
        dist = math.hypot(
            last["centroid_x"] - first["centroid_x"],
            last["centroid_y"] - first["centroid_y"],
        )
        speed = dist / dt if dt > 1e-6 else 0.0
        track_rows.append(
            {
                "track_id": track_id,
                "frames": len(track),
                "start_frame": first["frame_index"],
                "end_frame": last["frame_index"],
                "duration_s": f"{dt:.3f}",
                "distance_m": f"{dist:.3f}",
                "speed_mps": f"{speed:.3f}",
                "score_sum": f"{sum(row['score'] for row in track):.3f}",
            }
        )
        if track_id == 0:
            for point_index, row in enumerate(track):
                best_track_rows.append(
                    {"track_id": 0, "point_index": point_index, **row}
                )

    write_csv_rows(
        out_dir / "dynamic_tracks.csv",
        track_rows,
        [
            "track_id",
            "frames",
            "start_frame",
            "end_frame",
            "duration_s",
            "distance_m",
            "speed_mps",
            "score_sum",
        ],
    )
    if best_track_rows:
        write_csv_rows(
            out_dir / "best_track.csv",
            best_track_rows,
            ["track_id", "point_index", *cluster_fields],
        )

    top_dir = out_dir / "top_tracks"
    top_dir.mkdir(parents=True, exist_ok=True)
    for track_id, track in enumerate(tracks[: max(0, args.save_top_tracks)]):
        rows = [
            {"track_id": track_id, "point_index": point_index, **row}
            for point_index, row in enumerate(track)
        ]
        write_csv_rows(
            top_dir / f"track_{track_id:03d}.csv",
            rows,
            ["track_id", "point_index", *cluster_fields],
        )

    summary = {
        "manifest": args.manifest,
        "trajectory": args.trajectory,
        "grid": args.grid,
        "processed_frames": processed_frames,
        "clusters": len(all_clusters),
        "tracks": len(tracks),
        "best_track": track_rows[0] if track_rows else None,
        "parameters": {
            "min_z": args.min_z,
            "max_z": args.max_z,
            "min_range": args.min_range,
            "max_range": args.max_range,
            "min_cluster_cells": args.min_cluster_cells,
            "max_cluster_cells": args.max_cluster_cells,
            "min_cluster_points": args.min_cluster_points,
            "max_link_speed": args.max_link_speed,
            "min_track_length": args.min_track_length,
        },
    }
    write_json(out_dir / "summary.json", summary)

    print(f"Done: {out_dir}")
    print(f"Processed frames: {processed_frames}")
    print(f"Clusters: {len(all_clusters)}")
    print(f"Tracks: {len(tracks)}")
    if track_rows:
        print(f"Best track: {track_rows[0]}")


if __name__ == "__main__":
    main()
