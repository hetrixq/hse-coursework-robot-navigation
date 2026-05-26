#!/usr/bin/env python3
import sys
from pathlib import Path

sys.path.insert(
    0, next(str(p) for p in Path(__file__).resolve().parents if (p / "lidar").is_dir())
)

import argparse
from collections import deque

import numpy as np

from lidar.common import write_json, load_json
from lidar.navigation.grid_utils import grid_to_world


DEFAULT_GRID = "data/navigation/livox-2026-03-26-run2_0/occupancy_grid.npy"
DEFAULT_METADATA = "data/navigation/livox-2026-03-26-run2_0/occupancy_metadata.json"
DEFAULT_OUT = "data/navigation/livox-2026-03-26-run2_0/occupancy_analysis.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze free-space components in an occupancy grid."
    )
    parser.add_argument("--grid", default=DEFAULT_GRID)
    parser.add_argument("--metadata", default=DEFAULT_METADATA)
    parser.add_argument("--out", default=DEFAULT_OUT)
    return parser.parse_args()


def component_bfs(
    free: np.ndarray, start: tuple[int, int], labels: np.ndarray, label: int
) -> list[tuple[int, int]]:
    height, width = free.shape
    queue = deque([start])
    labels[start[1], start[0]] = label
    cells = []
    while queue:
        x, y = queue.popleft()
        cells.append((x, y))
        for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if nx < 0 or nx >= width or ny < 0 or ny >= height:
                continue
            if not free[ny, nx] or labels[ny, nx] != 0:
                continue
            labels[ny, nx] = label
            queue.append((nx, ny))
    return cells


def main() -> None:
    args = parse_args()
    grid = np.load(args.grid)
    metadata = load_json(args.metadata)

    free = grid == 0
    labels = np.zeros(grid.shape, dtype=np.int32)
    components = []
    label = 1

    ys, xs = np.where(free)
    for x, y in zip(xs, ys):
        if labels[y, x] != 0:
            continue
        cells = component_bfs(free, (int(x), int(y)), labels, label)
        components.append(cells)
        label += 1

    components.sort(key=len, reverse=True)
    largest = components[0] if components else []
    largest_array = (
        np.array(largest, dtype=np.int64)
        if largest
        else np.empty((0, 2), dtype=np.int64)
    )

    candidates = {}
    if largest:
        min_x_idx = int(np.argmin(largest_array[:, 0]))
        max_x_idx = int(np.argmax(largest_array[:, 0]))
        min_y_idx = int(np.argmin(largest_array[:, 1]))
        max_y_idx = int(np.argmax(largest_array[:, 1]))
        candidates = {
            "west": {
                "cell": largest[min_x_idx],
                "world": grid_to_world(largest[min_x_idx], metadata),
            },
            "east": {
                "cell": largest[max_x_idx],
                "world": grid_to_world(largest[max_x_idx], metadata),
            },
            "south": {
                "cell": largest[min_y_idx],
                "world": grid_to_world(largest[min_y_idx], metadata),
            },
            "north": {
                "cell": largest[max_y_idx],
                "world": grid_to_world(largest[max_y_idx], metadata),
            },
        }

    result = {
        "grid": args.grid,
        "width": int(grid.shape[1]),
        "height": int(grid.shape[0]),
        "free_cells": int(free.sum()),
        "occupied_cells": int((grid == 100).sum()),
        "free_ratio": float(free.mean()),
        "components": len(components),
        "largest_component_cells": len(largest),
        "largest_component_ratio_of_free": float(
            len(largest) / max(int(free.sum()), 1)
        ),
        "candidate_points": candidates,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(out_path, result)

    print(f"Done: {out_path}")
    print(f"Components: {result['components']}")
    print(f"Largest free component: {result['largest_component_cells']} cells")


if __name__ == "__main__":
    main()
