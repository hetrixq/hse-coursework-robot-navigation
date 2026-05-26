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

from lidar.navigation.planners.astar_planner import astar
from lidar.common import ensure_dir, load_json, write_json
from lidar.navigation.grid_utils import (
    disk_cells,
    grid_to_world,
    nearest_free,
    path_length_m,
    world_to_grid,
)


DEFAULT_GRID = "data/navigation/livox-2026-03-26-run2_0/occupancy_grid.npy"
DEFAULT_METADATA = "data/navigation/livox-2026-03-26-run2_0/occupancy_metadata.json"
DEFAULT_BASE_PATH_GRID = (
    "data/navigation/livox-2026-03-26-run2_0/astar_south_east/path_grid.npy"
)
DEFAULT_OUT_DIR = "data/navigation/livox-2026-03-26-run2_0/dynamic_replanning"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Simulate a moving human obstacle and replan with A*."
    )
    parser.add_argument("--grid", default=DEFAULT_GRID)
    parser.add_argument("--metadata", default=DEFAULT_METADATA)
    parser.add_argument("--base-path-grid", default=DEFAULT_BASE_PATH_GRID)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--robot-speed",
        type=float,
        default=1.0,
        help="Robot speed in m/s for timing estimates",
    )
    parser.add_argument(
        "--human-speed", type=float, default=1.2, help="Human speed in m/s"
    )
    parser.add_argument(
        "--prediction-horizon",
        type=float,
        default=4.0,
        help="Prediction horizon in seconds",
    )
    parser.add_argument(
        "--prediction-dt",
        type=float,
        default=0.5,
        help="Prediction time step in seconds",
    )
    parser.add_argument(
        "--safety-radius", type=float, default=1.2, help="Human safety radius in meters"
    )
    parser.add_argument(
        "--crossing-fraction",
        type=float,
        default=0.55,
        help="Where along the base path human crosses",
    )
    parser.add_argument(
        "--replan-lead-time",
        type=float,
        default=3.0,
        help="Seconds before crossing to trigger replanning",
    )
    return parser.parse_args()


def unit_vector(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm < 1e-9:
        return np.array([1.0, 0.0], dtype=np.float64)
    return vec / norm


def main() -> None:
    args = parse_args()
    grid = np.load(args.grid)
    base_path_grid = np.load(args.base_path_grid).astype(np.int64)
    metadata = load_json(args.metadata)

    out_dir = ensure_dir(args.out_dir)

    resolution = float(metadata["resolution"])
    height, width = grid.shape
    free = grid == 0

    crossing_idx = int(
        np.clip(args.crossing_fraction, 0.05, 0.95) * (len(base_path_grid) - 1)
    )
    lead_cells = int(math.ceil(args.replan_lead_time * args.robot_speed / resolution))
    event_idx = max(0, crossing_idx - lead_cells)

    crossing_cell = tuple(int(v) for v in base_path_grid[crossing_idx])
    event_cell = tuple(int(v) for v in base_path_grid[event_idx])
    goal_cell = tuple(int(v) for v in base_path_grid[-1])

    prev_cell = base_path_grid[max(0, crossing_idx - 3)].astype(np.float64)
    next_cell = base_path_grid[min(len(base_path_grid) - 1, crossing_idx + 3)].astype(
        np.float64
    )
    tangent = unit_vector(next_cell - prev_cell)
    normal = np.array([-tangent[1], tangent[0]], dtype=np.float64)

    crossing_world = np.array(grid_to_world(crossing_cell, metadata), dtype=np.float64)
    normal_world = unit_vector(normal) * args.human_speed
    human_current = crossing_world - normal_world * args.replan_lead_time

    prediction_times = np.arange(
        0.0, args.prediction_horizon + 1e-9, args.prediction_dt
    )
    predicted_world = (
        human_current[None, :] + prediction_times[:, None] * normal_world[None, :]
    )

    danger_grid = np.zeros_like(grid, dtype=bool)
    radius_cells = int(math.ceil(args.safety_radius / resolution))
    predicted_cells = []
    for point in predicted_world:
        cell = world_to_grid(float(point[0]), float(point[1]), metadata)
        predicted_cells.append(cell)
        for danger_cell in disk_cells(cell, radius_cells, width, height):
            danger_grid[danger_cell[1], danger_cell[0]] = True

    dynamic_free = free & (~danger_grid)
    start = nearest_free(event_cell, dynamic_free)
    goal = nearest_free(goal_cell, dynamic_free)
    replanned_path, expanded = astar(dynamic_free, start, goal, allow_diagonal=True)
    if not replanned_path:
        raise SystemExit("Dynamic replanning failed: no path found")

    base_remaining = [
        tuple(int(v) for v in cell) for cell in base_path_grid[event_idx:]
    ]
    base_intersects = any(danger_grid[cell[1], cell[0]] for cell in base_remaining)
    replanned_intersects = any(danger_grid[cell[1], cell[0]] for cell in replanned_path)

    replanned_world = np.array(
        [grid_to_world(cell, metadata) for cell in replanned_path], dtype=np.float32
    )
    base_remaining_world = np.array(
        [grid_to_world(cell, metadata) for cell in base_remaining], dtype=np.float32
    )

    np.save(out_dir / "danger_grid.npy", danger_grid.astype(np.uint8))
    np.save(out_dir / "predicted_human_world.npy", predicted_world.astype(np.float32))
    np.save(
        out_dir / "predicted_human_cells.npy", np.array(predicted_cells, dtype=np.int32)
    )
    np.save(out_dir / "base_remaining_world.npy", base_remaining_world)
    np.save(
        out_dir / "replanned_path_grid.npy", np.array(replanned_path, dtype=np.int32)
    )
    np.save(out_dir / "replanned_path_world.npy", replanned_world)

    with (out_dir / "predicted_human.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["t", "x", "y", "grid_x", "grid_y"])
        writer.writeheader()
        for t, point, cell in zip(prediction_times, predicted_world, predicted_cells):
            writer.writerow(
                {
                    "t": f"{t:.3f}",
                    "x": f"{point[0]:.6f}",
                    "y": f"{point[1]:.6f}",
                    "grid_x": cell[0],
                    "grid_y": cell[1],
                }
            )

    summary = {
        "base_path_grid": args.base_path_grid,
        "crossing_index": crossing_idx,
        "event_index": event_idx,
        "crossing_cell": crossing_cell,
        "event_cell": event_cell,
        "goal_cell": goal_cell,
        "crossing_world": crossing_world.tolist(),
        "event_world": list(grid_to_world(event_cell, metadata)),
        "goal_world": list(grid_to_world(goal_cell, metadata)),
        "robot_speed": args.robot_speed,
        "human_speed": args.human_speed,
        "prediction_horizon": args.prediction_horizon,
        "prediction_dt": args.prediction_dt,
        "safety_radius": args.safety_radius,
        "danger_cells": int(danger_grid.sum()),
        "base_intersects_predicted_danger": bool(base_intersects),
        "replanned_intersects_predicted_danger": bool(replanned_intersects),
        "base_remaining_length_m": path_length_m(base_remaining, resolution),
        "replanned_length_m": path_length_m(replanned_path, resolution),
        "replanned_cells": len(replanned_path),
        "expanded_nodes": expanded,
    }
    write_json(out_dir / "summary.json", summary)

    print(f"Done: {out_dir}")
    print(f"Base intersects predicted danger: {base_intersects}")
    print(f"Replanned intersects predicted danger: {replanned_intersects}")
    print(f"Replanned length: {summary['replanned_length_m']:.2f} m")


if __name__ == "__main__":
    main()
