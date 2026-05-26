#!/usr/bin/env python3
import sys
from pathlib import Path

sys.path.insert(
    0, next(str(p) for p in Path(__file__).resolve().parents if (p / "lidar").is_dir())
)

import argparse
import csv
import heapq
import math
import time

import numpy as np

from lidar.common import ensure_dir, load_json, write_json
from lidar.navigation.grid_utils import (
    grid_to_world,
    nearest_free,
    path_length_m,
    world_to_grid,
)


DEFAULT_GRID = "data/navigation/livox-2026-03-26-run2_0/occupancy_grid.npy"
DEFAULT_METADATA = "data/navigation/livox-2026-03-26-run2_0/occupancy_metadata.json"
DEFAULT_ANALYSIS = "data/navigation/livox-2026-03-26-run2_0/occupancy_analysis.json"
DEFAULT_OUT_DIR = "data/navigation/livox-2026-03-26-run2_0/astar"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run A* path planning on a 2D occupancy grid."
    )
    parser.add_argument("--grid", default=DEFAULT_GRID)
    parser.add_argument("--metadata", default=DEFAULT_METADATA)
    parser.add_argument("--analysis", default=DEFAULT_ANALYSIS)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--start", nargs=2, type=float, default=None, metavar=("X", "Y")
    )
    parser.add_argument("--goal", nargs=2, type=float, default=None, metavar=("X", "Y"))
    parser.add_argument(
        "--start-key",
        default="south",
        help="Candidate key from occupancy_analysis.json",
    )
    parser.add_argument(
        "--goal-key", default="north", help="Candidate key from occupancy_analysis.json"
    )
    parser.add_argument("--allow-diagonal", action="store_true", default=True)
    return parser.parse_args()


def load_endpoint(
    args: argparse.Namespace, name: str, metadata: dict, analysis: dict
) -> tuple[int, int]:
    explicit = getattr(args, name)
    if explicit is not None:
        return world_to_grid(explicit[0], explicit[1], metadata)

    key = getattr(args, f"{name}_key")
    candidates = analysis.get("candidate_points", {})
    if key not in candidates:
        raise SystemExit(f"Candidate key {key!r} not found in {args.analysis}")
    cell = candidates[key]["cell"]
    return int(cell[0]), int(cell[1])


def heuristic(a: tuple[int, int], b: tuple[int, int]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def neighbors(
    cell: tuple[int, int], allow_diagonal: bool
) -> list[tuple[tuple[int, int], float]]:
    x, y = cell
    result = [
        ((x + 1, y), 1.0),
        ((x - 1, y), 1.0),
        ((x, y + 1), 1.0),
        ((x, y - 1), 1.0),
    ]
    if allow_diagonal:
        diag = math.sqrt(2.0)
        result.extend(
            [
                ((x + 1, y + 1), diag),
                ((x + 1, y - 1), diag),
                ((x - 1, y + 1), diag),
                ((x - 1, y - 1), diag),
            ]
        )
    return result


def astar(
    free: np.ndarray,
    start: tuple[int, int],
    goal: tuple[int, int],
    allow_diagonal: bool,
) -> tuple[list[tuple[int, int]], int]:
    width = free.shape[1]
    height = free.shape[0]
    open_heap = [(heuristic(start, goal), 0.0, start)]
    came_from = {}
    g_score = {start: 0.0}
    visited = set()
    expanded = 0

    while open_heap:
        _, current_cost, current = heapq.heappop(open_heap)
        if current in visited:
            continue
        visited.add(current)
        expanded += 1

        if current == goal:
            path = [current]
            while current in came_from:
                current = came_from[current]
                path.append(current)
            path.reverse()
            return path, expanded

        for nxt, step_cost in neighbors(current, allow_diagonal):
            x, y = nxt
            if x < 0 or x >= width or y < 0 or y >= height:
                continue
            if not free[y, x]:
                continue
            tentative = current_cost + step_cost
            if tentative < g_score.get(nxt, float("inf")):
                came_from[nxt] = current
                g_score[nxt] = tentative
                f_score = tentative + heuristic(nxt, goal)
                heapq.heappush(open_heap, (f_score, tentative, nxt))

    return [], expanded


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
    path, expanded = astar(free, start, goal, args.allow_diagonal)
    planning_time_ms = (time.perf_counter() - t0) * 1000.0
    if not path:
        raise SystemExit(f"A* failed: no path from {start} to {goal}")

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

    summary = {
        "grid": args.grid,
        "start_raw": start_raw,
        "goal_raw": goal_raw,
        "start": start,
        "goal": goal,
        "start_world": grid_to_world(start, metadata),
        "goal_world": grid_to_world(goal, metadata),
        "path_cells": len(path),
        "path_length_m": path_length_m(path, metadata["resolution"]),
        "expanded_nodes": expanded,
        "planning_time_ms": planning_time_ms,
        "allow_diagonal": args.allow_diagonal,
    }
    write_json(out_dir / "summary.json", summary)

    print(f"Done: {out_dir}")
    print(f"Path cells: {summary['path_cells']}")
    print(f"Path length: {summary['path_length_m']:.2f} m")
    print(f"Planning time: {planning_time_ms:.2f} ms")


if __name__ == "__main__":
    main()
