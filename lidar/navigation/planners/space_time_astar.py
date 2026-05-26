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
from functools import lru_cache
from typing import Optional

import numpy as np

from lidar.common import ensure_dir, load_json, write_json
from lidar.navigation.grid_utils import (
    disk_cells,
    grid_to_world,
    nearest_free,
    path_length_m,
    world_to_grid,
)


DEFAULT_SCENARIO = "data/navigation/run-3/replanning_from_detected_track_west_east"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Space-Time A* on an occupancy grid with a predicted moving obstacle."
    )
    parser.add_argument(
        "--scenario",
        default=DEFAULT_SCENARIO,
        help="Directory with summary.json and predicted_human.csv",
    )
    parser.add_argument("--grid", default=None)
    parser.add_argument("--metadata", default=None)
    parser.add_argument("--base-path-grid", default=None)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--robot-speed", type=float, default=None)
    parser.add_argument("--time-step", type=float, default=0.5)
    parser.add_argument("--max-time", type=float, default=None)
    parser.add_argument("--allow-wait", action="store_true", default=True)
    return parser.parse_args()


def read_predicted(path: Path) -> list[dict]:
    rows = []
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            rows.append(
                {
                    "t": float(row["t"]),
                    "x": float(row["x"]),
                    "y": float(row["y"]),
                }
            )
    if len(rows) < 2:
        raise SystemExit(f"Need at least two predicted points in {path}")
    rows.sort(key=lambda row: row["t"])
    return rows


def interpolate_prediction(
    predicted: list[dict], t: float
) -> Optional[tuple[float, float]]:
    if t < predicted[0]["t"] - 1e-9 or t > predicted[-1]["t"] + 1e-9:
        return None
    ts = np.array([row["t"] for row in predicted], dtype=np.float64)
    xs = np.array([row["x"] for row in predicted], dtype=np.float64)
    ys = np.array([row["y"] for row in predicted], dtype=np.float64)
    return float(np.interp(t, ts, xs)), float(np.interp(t, ts, ys))


def bresenham_line(a: tuple[int, int], b: tuple[int, int]) -> list[tuple[int, int]]:
    x0, y0 = a
    x1, y1 = b
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy
    cells = []
    while True:
        cells.append((x0, y0))
        if x0 == x1 and y0 == y1:
            return cells
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x0 += sx
        if e2 < dx:
            err += dx
            y0 += sy


def make_actions(max_step_cells: int, allow_wait: bool) -> list[tuple[int, int, float]]:
    actions: list[tuple[int, int, float]] = []
    if allow_wait:
        actions.append((0, 0, 0.0))
    for dy in range(-max_step_cells, max_step_cells + 1):
        for dx in range(-max_step_cells, max_step_cells + 1):
            if dx == 0 and dy == 0:
                continue
            dist = math.hypot(dx, dy)
            if dist <= max_step_cells + 1e-9:
                actions.append((dx, dy, dist))
    actions.sort(key=lambda item: (item[2], abs(item[0]) + abs(item[1])))
    return actions


def reconstruct(
    came_from: dict, current: tuple[int, int, int]
) -> list[tuple[int, int, int]]:
    path = [current]
    while current in came_from:
        current = came_from[current]
        path.append(current)
    path.reverse()
    return path


class DynamicObstacle:
    def __init__(
        self,
        predicted: list[dict],
        metadata: dict,
        grid_shape: tuple[int, int],
        safety_radius_m: float,
        time_step: float,
    ):
        self.predicted = predicted
        self.metadata = metadata
        self.height, self.width = grid_shape
        self.time_step = time_step
        self.radius_cells = int(
            math.ceil(safety_radius_m / float(metadata["resolution"]))
        )
        self.prediction_horizon = predicted[-1]["t"]

    @lru_cache(maxsize=None)
    def occupied_cells_at(self, t_idx: int) -> frozenset[tuple[int, int]]:
        t = t_idx * self.time_step
        point = interpolate_prediction(self.predicted, t)
        if point is None:
            return frozenset()
        center = world_to_grid(point[0], point[1], self.metadata)
        cells = disk_cells(center, self.radius_cells, self.width, self.height)
        return frozenset(cells)

    def blocked(self, cell: tuple[int, int], t_idx: int) -> bool:
        return cell in self.occupied_cells_at(t_idx)


def line_is_static_free(
    free: np.ndarray, a: tuple[int, int], b: tuple[int, int]
) -> bool:
    height, width = free.shape
    for x, y in bresenham_line(a, b):
        if x < 0 or x >= width or y < 0 or y >= height:
            return False
        if not free[y, x]:
            return False
    return True


def path_length_from_states(
    states: list[tuple[int, int, int]], resolution: float
) -> float:
    if len(states) < 2:
        return 0.0
    total = 0.0
    for a, b in zip(states[:-1], states[1:]):
        total += math.hypot(a[0] - b[0], a[1] - b[1]) * resolution
    return total


def count_wait_steps(states: list[tuple[int, int, int]]) -> int:
    return sum(
        1 for a, b in zip(states[:-1], states[1:]) if a[0] == b[0] and a[1] == b[1]
    )


def count_dynamic_collisions(
    states: list[tuple[int, int, int]], dynamic: DynamicObstacle
) -> int:
    return sum(1 for x, y, t_idx in states if dynamic.blocked((x, y), t_idx))


def timed_base_states(
    base_path: np.ndarray,
    event_index: int,
    resolution: float,
    robot_speed: float,
    time_step: float,
) -> list[tuple[int, int, int]]:
    cells = [tuple(int(v) for v in cell) for cell in base_path[event_index:]]
    states = []
    elapsed = 0.0
    previous = None
    for cell in cells:
        if previous is not None:
            elapsed += (
                math.hypot(cell[0] - previous[0], cell[1] - previous[1])
                * resolution
                / robot_speed
            )
        t_idx = int(math.ceil(elapsed / time_step))
        states.append((cell[0], cell[1], t_idx))
        previous = cell
    return states


def space_time_astar(
    free: np.ndarray,
    start: tuple[int, int],
    goal: tuple[int, int],
    dynamic: DynamicObstacle,
    resolution: float,
    robot_speed: float,
    time_step: float,
    max_time: float,
    allow_wait: bool,
) -> tuple[list[tuple[int, int, int]], int]:
    height, width = free.shape
    max_time_idx = int(math.ceil(max_time / time_step))
    max_step_cells = max(1, int(math.floor(robot_speed * time_step / resolution)))
    actions = make_actions(max_step_cells, allow_wait)

    start_state = (start[0], start[1], 0)
    open_heap = []
    start_h = (
        math.hypot(start[0] - goal[0], start[1] - goal[1]) * resolution / robot_speed
    )
    heapq.heappush(open_heap, (start_h, 0.0, 0.0, start_state))
    came_from: dict[tuple[int, int, int], tuple[int, int, int]] = {}
    best_time: dict[tuple[int, int, int], float] = {start_state: 0.0}
    visited = set()
    expanded = 0

    while open_heap:
        _, elapsed, distance_cost, current = heapq.heappop(open_heap)
        if current in visited:
            continue
        visited.add(current)
        expanded += 1

        x, y, t_idx = current
        if (x, y) == goal:
            return reconstruct(came_from, current), expanded
        if t_idx >= max_time_idx:
            continue

        next_t_idx = t_idx + 1
        for dx, dy, step_dist_cells in actions:
            nxt = (x + dx, y + dy)
            nx, ny = nxt
            if nx < 0 or nx >= width or ny < 0 or ny >= height:
                continue
            if not line_is_static_free(free, (x, y), nxt):
                continue
            if dynamic.blocked(nxt, next_t_idx):
                continue

            next_state = (nx, ny, next_t_idx)
            next_elapsed = next_t_idx * time_step
            next_distance = distance_cost + step_dist_cells * resolution
            old = best_time.get(next_state)
            if old is not None and next_elapsed >= old:
                continue
            best_time[next_state] = next_elapsed
            came_from[next_state] = current

            h = math.hypot(nx - goal[0], ny - goal[1]) * resolution / robot_speed
            wait_penalty = 0.02 if dx == 0 and dy == 0 else 0.0
            f = next_elapsed + h + wait_penalty
            heapq.heappush(open_heap, (f, next_elapsed, next_distance, next_state))

    return [], expanded


def write_path_csv(
    path: Path, states: list[tuple[int, int, int]], metadata: dict, time_step: float
) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["index", "t", "grid_x", "grid_y", "x", "y"]
        )
        writer.writeheader()
        for index, (grid_x, grid_y, t_idx) in enumerate(states):
            x, y = grid_to_world((grid_x, grid_y), metadata)
            writer.writerow(
                {
                    "index": index,
                    "t": f"{t_idx * time_step:.3f}",
                    "grid_x": grid_x,
                    "grid_y": grid_y,
                    "x": f"{x:.6f}",
                    "y": f"{y:.6f}",
                }
            )


def resolve_inputs(
    args: argparse.Namespace,
) -> tuple[Path, Path, Path, Path, Path, dict]:
    scenario = Path(args.scenario)
    summary_path = scenario / "summary.json"
    if not summary_path.exists():
        raise SystemExit(f"Missing scenario summary: {summary_path}")
    summary = load_json(summary_path)

    session_dir = scenario.parent
    grid = Path(args.grid) if args.grid else session_dir / "occupancy_grid.npy"
    metadata = (
        Path(args.metadata)
        if args.metadata
        else session_dir / "occupancy_metadata.json"
    )
    base_path_grid = (
        Path(args.base_path_grid)
        if args.base_path_grid
        else Path(summary["base_path_grid"])
    )
    predicted = scenario / "predicted_human.csv"
    out_dir = Path(args.out_dir) if args.out_dir else scenario / "space_time_astar"
    return grid, metadata, base_path_grid, predicted, out_dir, summary


def main() -> None:
    args = parse_args()
    (
        grid_path,
        metadata_path,
        base_path_path,
        predicted_path,
        out_dir,
        scenario_summary,
    ) = resolve_inputs(args)
    grid = np.load(grid_path)
    metadata = load_json(metadata_path)
    base_path = np.load(base_path_path).astype(np.int64)
    predicted = read_predicted(predicted_path)

    ensure_dir(out_dir)

    resolution = float(metadata["resolution"])
    free = grid == 0
    robot_speed = float(args.robot_speed or scenario_summary.get("robot_speed", 1.0))
    safety_radius = float(scenario_summary.get("safety_radius", 0.8))
    event_index = int(scenario_summary["event_index"])
    start_raw = tuple(int(v) for v in base_path[event_index])
    goal_raw = tuple(int(v) for v in base_path[-1])
    dynamic = DynamicObstacle(
        predicted, metadata, grid.shape, safety_radius, args.time_step
    )

    start = nearest_free(start_raw, free)
    goal = nearest_free(goal_raw, free)
    base_remaining_cells = [
        tuple(int(v) for v in cell) for cell in base_path[event_index:]
    ]
    base_remaining_len = path_length_m(base_remaining_cells, resolution)
    # Space-Time A* uses discrete time ticks and bounded per-tick motion, so the
    # timed path can need more wall-clock time than the geometric path length
    # divided by nominal robot speed. Keep the default generous enough for
    # detours and waiting, while still finite for large maps.
    max_time = float(
        args.max_time
        or max(
            60.0,
            2.5 * base_remaining_len / robot_speed + dynamic.prediction_horizon + 20.0,
        )
    )

    t0 = time.perf_counter()
    states, expanded = space_time_astar(
        free=free,
        start=start,
        goal=goal,
        dynamic=dynamic,
        resolution=resolution,
        robot_speed=robot_speed,
        time_step=args.time_step,
        max_time=max_time,
        allow_wait=args.allow_wait,
    )
    planning_time_ms = (time.perf_counter() - t0) * 1000.0
    if not states:
        raise SystemExit(f"Space-Time A* failed for {args.scenario}")

    base_states = timed_base_states(
        base_path, event_index, resolution, robot_speed, args.time_step
    )
    base_time_collisions = count_dynamic_collisions(base_states, dynamic)
    st_collisions = count_dynamic_collisions(states, dynamic)
    path_grid = np.array([[x, y, t_idx] for x, y, t_idx in states], dtype=np.int32)
    path_world = np.array(
        [
            [*grid_to_world((x, y), metadata), t_idx * args.time_step]
            for x, y, t_idx in states
        ],
        dtype=np.float32,
    )

    np.save(out_dir / "path_grid_time.npy", path_grid)
    np.save(out_dir / "path_world_time.npy", path_world)
    write_path_csv(out_dir / "path.csv", states, metadata, args.time_step)

    summary = {
        "scenario": args.scenario,
        "grid": str(grid_path),
        "metadata": str(metadata_path),
        "base_path_grid": str(base_path_path),
        "start_raw": start_raw,
        "start": start,
        "goal_raw": goal_raw,
        "goal": goal,
        "robot_speed_mps": robot_speed,
        "time_step_s": args.time_step,
        "max_time_s": max_time,
        "max_step_cells_per_tick": max(
            1, int(math.floor(robot_speed * args.time_step / resolution))
        ),
        "prediction_horizon_s": dynamic.prediction_horizon,
        "safety_radius_m": safety_radius,
        "event_index": event_index,
        "base_remaining_length_m": base_remaining_len,
        "base_timed_dynamic_collisions": base_time_collisions,
        "base_timed_intersects_dynamic": base_time_collisions > 0,
        "static_mask_base_collision": bool(
            scenario_summary.get("base_intersects_predicted_danger", False)
        ),
        "static_mask_replanned_collision": bool(
            scenario_summary.get("replanned_intersects_predicted_danger", False)
        ),
        "static_mask_replanned_length_m": scenario_summary.get("replanned_length_m"),
        "space_time_path_found": True,
        "space_time_path_states": len(states),
        "space_time_path_length_m": path_length_from_states(states, resolution),
        "space_time_arrival_time_s": states[-1][2] * args.time_step,
        "space_time_wait_steps": count_wait_steps(states),
        "space_time_dynamic_collisions": st_collisions,
        "space_time_intersects_dynamic": st_collisions > 0,
        "expanded_nodes": expanded,
        "planning_time_ms": planning_time_ms,
    }
    write_json(out_dir / "summary.json", summary)

    print(f"Done: {out_dir}")
    print(f"Base timed collisions: {base_time_collisions}")
    print(f"Space-Time collisions: {st_collisions}")
    print(f"Path length: {summary['space_time_path_length_m']:.2f} m")
    print(f"Arrival time: {summary['space_time_arrival_time_s']:.2f} s")
    print(f"Wait steps: {summary['space_time_wait_steps']}")
    print(f"Planning time: {planning_time_ms:.2f} ms")


if __name__ == "__main__":
    main()
