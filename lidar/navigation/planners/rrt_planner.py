#!/usr/bin/env python3
import sys
from pathlib import Path

sys.path.insert(
    0, next(str(p) for p in Path(__file__).resolve().parents if (p / "lidar").is_dir())
)

import argparse
import csv
import math
import random
import time

import numpy as np

from lidar.common import ensure_dir, load_json, write_json
from lidar.navigation.planners.astar_planner import load_endpoint
from lidar.navigation.grid_utils import grid_to_world, nearest_free, path_length_m


DEFAULT_GRID = "data/navigation/run-3/occupancy_grid.npy"
DEFAULT_METADATA = "data/navigation/run-3/occupancy_metadata.json"
DEFAULT_ANALYSIS = "data/navigation/run-3/occupancy_analysis.json"
DEFAULT_OUT_DIR = "data/navigation/run-3/rrt_west_east"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run RRT path planning on a 2D occupancy grid."
    )
    parser.add_argument("--grid", default=DEFAULT_GRID)
    parser.add_argument("--metadata", default=DEFAULT_METADATA)
    parser.add_argument("--analysis", default=DEFAULT_ANALYSIS)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--start", nargs=2, type=float, default=None, metavar=("X", "Y")
    )
    parser.add_argument("--goal", nargs=2, type=float, default=None, metavar=("X", "Y"))
    parser.add_argument("--start-key", default="west")
    parser.add_argument("--goal-key", default="east")
    parser.add_argument("--max-iterations", type=int, default=20000)
    parser.add_argument("--step-cells", type=int, default=12)
    parser.add_argument("--goal-sample-rate", type=float, default=0.08)
    parser.add_argument("--goal-radius-cells", type=int, default=8)
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def bresenham(a: tuple[int, int], b: tuple[int, int]) -> list[tuple[int, int]]:
    x0, y0 = a
    x1, y1 = b
    dx = abs(x1 - x0)
    dy = -abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx + dy
    x, y = x0, y0
    cells = []
    while True:
        cells.append((x, y))
        if x == x1 and y == y1:
            return cells
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x += sx
        if e2 <= dx:
            err += dx
            y += sy


def collision_free(free: np.ndarray, a: tuple[int, int], b: tuple[int, int]) -> bool:
    height, width = free.shape
    for x, y in bresenham(a, b):
        if x < 0 or x >= width or y < 0 or y >= height:
            return False
        if not free[y, x]:
            return False
    return True


def steer(a: tuple[int, int], b: tuple[int, int], step_cells: int) -> tuple[int, int]:
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    dist = math.hypot(dx, dy)
    if dist <= step_cells:
        return b
    scale = step_cells / dist
    return int(round(a[0] + dx * scale)), int(round(a[1] + dy * scale))


def sample_free(
    free_cells: np.ndarray, goal: tuple[int, int], goal_sample_rate: float
) -> tuple[int, int]:
    if random.random() < goal_sample_rate:
        return goal
    idx = random.randrange(free_cells.shape[0])
    y, x = free_cells[idx]
    return int(x), int(y)


def nearest_node(nodes: list[tuple[int, int]], target: tuple[int, int]) -> int:
    tx, ty = target
    best_idx = 0
    best_dist = float("inf")
    for i, (x, y) in enumerate(nodes):
        dist = (x - tx) ** 2 + (y - ty) ** 2
        if dist < best_dist:
            best_idx = i
            best_dist = dist
    return best_idx


def densify_path(waypoints: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not waypoints:
        return []
    path = [waypoints[0]]
    for a, b in zip(waypoints[:-1], waypoints[1:]):
        segment = bresenham(a, b)
        path.extend(segment[1:])
    return path


def shortcut_path(
    path: list[tuple[int, int]], free: np.ndarray, attempts: int, seed: int
) -> list[tuple[int, int]]:
    if len(path) < 3:
        return path
    rng = random.Random(seed)
    result = path[:]
    for _ in range(attempts):
        if len(result) < 3:
            break
        i = rng.randrange(0, len(result) - 2)
        j = rng.randrange(i + 2, len(result))
        if collision_free(free, result[i], result[j]):
            result = result[: i + 1] + result[j:]
    return densify_path(result)


def rrt(
    free: np.ndarray,
    start: tuple[int, int],
    goal: tuple[int, int],
    max_iterations: int,
    step_cells: int,
    goal_sample_rate: float,
    goal_radius_cells: int,
    seed: int,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]], int]:
    random.seed(seed)
    free_cells = np.argwhere(free)
    nodes = [start]
    parents = [-1]

    for iteration in range(1, max_iterations + 1):
        sample = sample_free(free_cells, goal, goal_sample_rate)
        nearest_idx = nearest_node(nodes, sample)
        new_node = steer(nodes[nearest_idx], sample, step_cells)
        x, y = new_node
        if x < 0 or x >= free.shape[1] or y < 0 or y >= free.shape[0] or not free[y, x]:
            continue
        if not collision_free(free, nodes[nearest_idx], new_node):
            continue

        nodes.append(new_node)
        parents.append(nearest_idx)

        if math.hypot(
            new_node[0] - goal[0], new_node[1] - goal[1]
        ) <= goal_radius_cells and collision_free(free, new_node, goal):
            nodes.append(goal)
            parents.append(len(nodes) - 2)
            idx = len(nodes) - 1
            waypoints = []
            while idx >= 0:
                waypoints.append(nodes[idx])
                idx = parents[idx]
            waypoints.reverse()
            return densify_path(waypoints), nodes, iteration

    return [], nodes, max_iterations


def main() -> None:
    args = parse_args()
    grid = np.load(args.grid)
    metadata = load_json(args.metadata)
    analysis = load_json(args.analysis)

    free = grid == 0
    start_raw = load_endpoint(args, "start", metadata, analysis)
    goal_raw = load_endpoint(args, "goal", metadata, analysis)
    start = nearest_free(start_raw, free)
    goal = nearest_free(goal_raw, free)

    t0 = time.perf_counter()
    path, nodes, iterations = rrt(
        free,
        start,
        goal,
        args.max_iterations,
        args.step_cells,
        args.goal_sample_rate,
        args.goal_radius_cells,
        args.seed,
    )
    path = shortcut_path(path, free, attempts=300, seed=args.seed + 1) if path else []
    planning_time_ms = (time.perf_counter() - t0) * 1000.0
    if not path:
        raise SystemExit(
            f"RRT failed: no path from {start} to {goal} after {args.max_iterations} iterations"
        )

    out_dir = ensure_dir(args.out_dir)

    path_world = [grid_to_world(cell, metadata) for cell in path]
    with (out_dir / "path.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["index", "grid_x", "grid_y", "x", "y"])
        writer.writeheader()
        for i, (cell, world) in enumerate(zip(path, path_world)):
            writer.writerow(
                {
                    "index": i,
                    "grid_x": cell[0],
                    "grid_y": cell[1],
                    "x": f"{world[0]:.6f}",
                    "y": f"{world[1]:.6f}",
                }
            )

    np.save(out_dir / "path_grid.npy", np.array(path, dtype=np.int32))
    np.save(out_dir / "path_world.npy", np.array(path_world, dtype=np.float32))
    np.save(out_dir / "tree_nodes.npy", np.array(nodes, dtype=np.int32))

    summary = {
        "grid": args.grid,
        "planner": "rrt",
        "start_raw": start_raw,
        "goal_raw": goal_raw,
        "start": start,
        "goal": goal,
        "start_world": grid_to_world(start, metadata),
        "goal_world": grid_to_world(goal, metadata),
        "path_cells": len(path),
        "path_length_m": path_length_m(path, metadata["resolution"]),
        "expanded_nodes": len(nodes),
        "iterations": iterations,
        "planning_time_ms": planning_time_ms,
        "step_cells": args.step_cells,
        "goal_sample_rate": args.goal_sample_rate,
        "goal_radius_cells": args.goal_radius_cells,
        "seed": args.seed,
    }
    write_json(out_dir / "summary.json", summary)

    print(f"Done: {out_dir}")
    print(f"Path cells: {summary['path_cells']}")
    print(f"Path length: {summary['path_length_m']:.2f} m")
    print(f"Tree nodes: {summary['expanded_nodes']}")
    print(f"Planning time: {planning_time_ms:.2f} ms")


if __name__ == "__main__":
    main()
