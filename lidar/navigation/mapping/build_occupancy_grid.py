#!/usr/bin/env python3
import sys
from pathlib import Path

sys.path.insert(
    0, next(str(p) for p in Path(__file__).resolve().parents if (p / "lidar").is_dir())
)

import argparse
import math

import numpy as np
from scipy.ndimage import binary_dilation

from lidar.common import ensure_dir, write_json


DEFAULT_MAP = "data/slam/livox-2026-03-26-run2_0/icp_baseline_all_stride5/map.npy"
DEFAULT_OUT_DIR = "data/navigation/livox-2026-03-26-run2_0"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a 2D occupancy grid from an accumulated LiDAR map."
    )
    parser.add_argument(
        "--map", default=DEFAULT_MAP, help="Input accumulated map .npy with XYZ points"
    )
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--resolution", type=float, default=0.20, help="Grid resolution in meters/cell"
    )
    parser.add_argument(
        "--padding", type=float, default=2.0, help="Map border padding in meters"
    )
    parser.add_argument(
        "--obstacle-min-z",
        type=float,
        default=0.15,
        help="Minimum z for obstacle points",
    )
    parser.add_argument(
        "--obstacle-max-z",
        type=float,
        default=2.20,
        help="Maximum z for obstacle points",
    )
    parser.add_argument(
        "--min-points-per-cell",
        type=int,
        default=2,
        help="Density threshold for occupied cells",
    )
    parser.add_argument(
        "--inflation-radius",
        type=float,
        default=0.50,
        help="Obstacle inflation radius in meters",
    )
    parser.add_argument(
        "--observed-radius",
        type=float,
        default=1.00,
        help="Cells near any map point are treated as observed free/occupied space",
    )
    return parser.parse_args()


def disk_structure(radius_cells: int) -> np.ndarray:
    if radius_cells <= 0:
        return np.ones((1, 1), dtype=bool)
    yy, xx = np.ogrid[
        -radius_cells : radius_cells + 1, -radius_cells : radius_cells + 1
    ]
    return (xx * xx + yy * yy) <= radius_cells * radius_cells


def points_to_grid(
    points_xy: np.ndarray, origin_xy: np.ndarray, resolution: float
) -> np.ndarray:
    return np.floor((points_xy - origin_xy) / resolution).astype(np.int64)


def main() -> None:
    args = parse_args()
    map_path = Path(args.map)
    out_dir = ensure_dir(args.out_dir)

    points = np.load(map_path).astype(np.float32, copy=False)
    if points.ndim != 2 or points.shape[1] < 3:
        raise SystemExit(f"Unexpected map shape {points.shape}; expected (N,3+)")

    xyz = points[:, :3]
    obstacle_mask = (xyz[:, 2] >= args.obstacle_min_z) & (
        xyz[:, 2] <= args.obstacle_max_z
    )
    obstacle_points = xyz[obstacle_mask]
    if obstacle_points.shape[0] == 0:
        raise SystemExit(
            "No obstacle points after z filtering; adjust --obstacle-min-z/--obstacle-max-z"
        )

    xy_min = xyz[:, :2].min(axis=0) - args.padding
    xy_max = xyz[:, :2].max(axis=0) + args.padding
    size_xy = xy_max - xy_min
    width = int(math.ceil(size_xy[0] / args.resolution))
    height = int(math.ceil(size_xy[1] / args.resolution))

    if width <= 0 or height <= 0:
        raise SystemExit("Invalid grid size")

    all_cells = points_to_grid(xyz[:, :2], xy_min, args.resolution)
    all_valid = (
        (all_cells[:, 0] >= 0)
        & (all_cells[:, 0] < width)
        & (all_cells[:, 1] >= 0)
        & (all_cells[:, 1] < height)
    )
    all_cells = all_cells[all_valid]

    observed = np.zeros((height, width), dtype=bool)
    observed[all_cells[:, 1], all_cells[:, 0]] = True
    observed_cells = int(math.ceil(args.observed_radius / args.resolution))
    observed = binary_dilation(observed, structure=disk_structure(observed_cells))

    obstacle_cells = points_to_grid(obstacle_points[:, :2], xy_min, args.resolution)
    valid = (
        (obstacle_cells[:, 0] >= 0)
        & (obstacle_cells[:, 0] < width)
        & (obstacle_cells[:, 1] >= 0)
        & (obstacle_cells[:, 1] < height)
    )
    obstacle_cells = obstacle_cells[valid]

    counts = np.zeros((height, width), dtype=np.uint16)
    np.add.at(counts, (obstacle_cells[:, 1], obstacle_cells[:, 0]), 1)
    occupied = counts >= args.min_points_per_cell

    inflation_cells = int(math.ceil(args.inflation_radius / args.resolution))
    inflated = binary_dilation(occupied, structure=disk_structure(inflation_cells))

    # -1 = unknown, 0 = observed free, 100 = occupied after inflation.
    grid = np.full((height, width), -1, dtype=np.int8)
    grid[observed] = 0
    grid[inflated] = 100

    np.save(out_dir / "occupancy_grid.npy", grid)
    np.save(out_dir / "obstacle_counts.npy", counts)

    metadata = {
        "source_map": map_path.as_posix(),
        "resolution": args.resolution,
        "origin_x": float(xy_min[0]),
        "origin_y": float(xy_min[1]),
        "width": width,
        "height": height,
        "padding": args.padding,
        "obstacle_min_z": args.obstacle_min_z,
        "obstacle_max_z": args.obstacle_max_z,
        "min_points_per_cell": args.min_points_per_cell,
        "inflation_radius": args.inflation_radius,
        "inflation_cells": inflation_cells,
        "observed_radius": args.observed_radius,
        "observed_cells_radius": observed_cells,
        "map_points": int(xyz.shape[0]),
        "obstacle_points": int(obstacle_points.shape[0]),
        "observed_cells": int(observed.sum()),
        "occupied_cells_raw": int(occupied.sum()),
        "occupied_cells_inflated": int(inflated.sum()),
        "free_cells": int((grid == 0).sum()),
        "unknown_cells": int((grid == -1).sum()),
        "occupied_ratio": float((grid == 100).mean()),
        "free_ratio": float((grid == 0).mean()),
        "unknown_ratio": float((grid == -1).mean()),
    }
    write_json(out_dir / "occupancy_metadata.json", metadata)

    print(f"Done: {out_dir}")
    print(f"Grid: {width}x{height}, resolution={args.resolution} m/cell")
    print(f"Occupied ratio: {metadata['occupied_ratio']:.3f}")


if __name__ == "__main__":
    main()
