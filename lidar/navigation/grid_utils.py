import math

import numpy as np


def world_to_grid(x: float, y: float, metadata: dict) -> tuple[int, int]:
    gx = int(math.floor((x - metadata["origin_x"]) / metadata["resolution"]))
    gy = int(math.floor((y - metadata["origin_y"]) / metadata["resolution"]))
    return gx, gy


def grid_to_world(cell: tuple[int, int], metadata: dict) -> tuple[float, float]:
    x, y = cell
    return (
        metadata["origin_x"] + (x + 0.5) * metadata["resolution"],
        metadata["origin_y"] + (y + 0.5) * metadata["resolution"],
    )


def nearest_free(
    cell: tuple[int, int], free: np.ndarray, max_radius: int = 50
) -> tuple[int, int]:
    width = free.shape[1]
    height = free.shape[0]
    x0, y0 = cell
    if 0 <= x0 < width and 0 <= y0 < height and free[y0, x0]:
        return cell

    best = None
    best_dist = float("inf")
    for radius in range(1, max_radius + 1):
        xmin = max(0, x0 - radius)
        xmax = min(width - 1, x0 + radius)
        ymin = max(0, y0 - radius)
        ymax = min(height - 1, y0 + radius)
        for y in range(ymin, ymax + 1):
            for x in (xmin, xmax):
                if free[y, x]:
                    dist = (x - x0) ** 2 + (y - y0) ** 2
                    if dist < best_dist:
                        best = (x, y)
                        best_dist = dist
        for x in range(xmin, xmax + 1):
            for y in (ymin, ymax):
                if free[y, x]:
                    dist = (x - x0) ** 2 + (y - y0) ** 2
                    if dist < best_dist:
                        best = (x, y)
                        best_dist = dist
        if best is not None:
            return best

    raise SystemExit(f"No free cell found near {cell}")


def path_length_m(path: list[tuple[int, int]], resolution: float) -> float:
    if len(path) < 2:
        return 0.0
    length_cells = 0.0
    for a, b in zip(path[:-1], path[1:]):
        length_cells += math.hypot(a[0] - b[0], a[1] - b[1])
    return length_cells * resolution


def disk_cells(
    center_xy: tuple[int, int], radius_cells: int, width: int, height: int
) -> list[tuple[int, int]]:
    cx, cy = center_xy
    cells = []
    for y in range(max(0, cy - radius_cells), min(height - 1, cy + radius_cells) + 1):
        for x in range(
            max(0, cx - radius_cells), min(width - 1, cx + radius_cells) + 1
        ):
            if (x - cx) ** 2 + (y - cy) ** 2 <= radius_cells**2:
                cells.append((x, y))
    return cells
