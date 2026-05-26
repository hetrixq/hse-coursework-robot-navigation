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


DEFAULT_GRID = "data/navigation/run-7/occupancy_grid.npy"
DEFAULT_METADATA = "data/navigation/run-7/occupancy_metadata.json"
DEFAULT_BASE_PATH = "data/navigation/run-7/astar_south_north/path_grid.npy"
DEFAULT_TRACK = "data/navigation/run-7/dynamic_candidates_loose/best_track.csv"
DEFAULT_OUT_DIR = "data/navigation/run-7/replanning_from_detected_track"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict a detected transient obstacle track and replan A*."
    )
    parser.add_argument("--grid", default=DEFAULT_GRID)
    parser.add_argument("--metadata", default=DEFAULT_METADATA)
    parser.add_argument("--base-path-grid", default=DEFAULT_BASE_PATH)
    parser.add_argument("--track", default=DEFAULT_TRACK)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--prediction-horizon", type=float, default=4.0)
    parser.add_argument("--prediction-dt", type=float, default=0.5)
    parser.add_argument("--safety-radius", type=float, default=0.8)
    parser.add_argument("--robot-speed", type=float, default=1.0)
    parser.add_argument("--replan-lead-time", type=float, default=2.0)
    parser.add_argument(
        "--fit-last",
        type=int,
        default=5,
        help="Number of latest track points for velocity fit",
    )
    return parser.parse_args()


def read_track(path: Path) -> list[dict]:
    rows = []
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            rows.append(
                {
                    "frame_index": int(row["frame_index"]),
                    "timestamp_s": float(row["timestamp_s"]),
                    "x": float(row["centroid_x"]),
                    "y": float(row["centroid_y"]),
                }
            )
    if len(rows) < 2:
        raise SystemExit(f"Need at least 2 track points in {path}")
    rows.sort(key=lambda row: row["timestamp_s"])
    return rows


def fit_constant_velocity(
    track: list[dict], fit_last: int
) -> tuple[np.ndarray, np.ndarray]:
    fit = track[-max(2, fit_last) :]
    t = np.array([row["timestamp_s"] for row in fit], dtype=np.float64)
    t = t - t[-1]
    xy = np.array([[row["x"], row["y"]] for row in fit], dtype=np.float64)
    vx, x0 = np.polyfit(t, xy[:, 0], 1)
    vy, y0 = np.polyfit(t, xy[:, 1], 1)
    current = np.array([x0, y0], dtype=np.float64)
    velocity = np.array([vx, vy], dtype=np.float64)
    return current, velocity


def closest_path_index_to_points(path_world: np.ndarray, points: np.ndarray) -> int:
    best_idx = 0
    best_dist = float("inf")
    for point in points:
        dists = np.linalg.norm(path_world - point[None, :], axis=1)
        idx = int(np.argmin(dists))
        dist = float(dists[idx])
        if dist < best_dist:
            best_dist = dist
            best_idx = idx
    return best_idx


def main() -> None:
    args = parse_args()
    grid = np.load(args.grid)
    base_path_grid = np.load(args.base_path_grid).astype(np.int64)
    metadata = load_json(args.metadata)

    out_dir = ensure_dir(args.out_dir)

    track = read_track(Path(args.track))
    current, velocity = fit_constant_velocity(track, args.fit_last)
    speed = float(np.linalg.norm(velocity))
    times = np.arange(0.0, args.prediction_horizon + 1e-9, args.prediction_dt)
    predicted_world = current[None, :] + times[:, None] * velocity[None, :]

    height, width = grid.shape
    resolution = float(metadata["resolution"])
    radius_cells = int(math.ceil(args.safety_radius / resolution))
    danger_grid = np.zeros_like(grid, dtype=bool)
    predicted_cells = []
    for point in predicted_world:
        cell = world_to_grid(float(point[0]), float(point[1]), metadata)
        predicted_cells.append(cell)
        for danger_cell in disk_cells(cell, radius_cells, width, height):
            danger_grid[danger_cell[1], danger_cell[0]] = True

    base_path_world = np.array(
        [grid_to_world(tuple(cell), metadata) for cell in base_path_grid],
        dtype=np.float64,
    )
    crossing_idx = closest_path_index_to_points(base_path_world, predicted_world)
    lead_cells = int(math.ceil(args.replan_lead_time * args.robot_speed / resolution))
    event_idx = max(0, crossing_idx - lead_cells)

    free = grid == 0
    dynamic_free = free & (~danger_grid)
    event_cell = tuple(int(v) for v in base_path_grid[event_idx])
    goal_cell = tuple(int(v) for v in base_path_grid[-1])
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

    base_remaining_world = np.array(
        [grid_to_world(cell, metadata) for cell in base_remaining], dtype=np.float32
    )
    replanned_world = np.array(
        [grid_to_world(cell, metadata) for cell in replanned_path], dtype=np.float32
    )
    observed_world = np.array([[row["x"], row["y"]] for row in track], dtype=np.float32)

    np.save(out_dir / "danger_grid.npy", danger_grid.astype(np.uint8))
    np.save(out_dir / "observed_track_world.npy", observed_world)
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
        for t, point, cell in zip(times, predicted_world, predicted_cells):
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
        "track": args.track,
        "base_path_grid": args.base_path_grid,
        "track_points": len(track),
        "estimated_speed_mps": speed,
        "velocity_x_mps": float(velocity[0]),
        "velocity_y_mps": float(velocity[1]),
        "prediction_horizon": args.prediction_horizon,
        "prediction_dt": args.prediction_dt,
        "safety_radius": args.safety_radius,
        "crossing_index": crossing_idx,
        "event_index": event_idx,
        "event_world": list(grid_to_world(event_cell, metadata)),
        "goal_world": list(grid_to_world(goal_cell, metadata)),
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
    print(f"Estimated speed: {speed:.2f} m/s")
    print(f"Base intersects predicted danger: {base_intersects}")
    print(f"Replanned intersects predicted danger: {replanned_intersects}")
    print(f"Replanned length: {summary['replanned_length_m']:.2f} m")


if __name__ == "__main__":
    main()
