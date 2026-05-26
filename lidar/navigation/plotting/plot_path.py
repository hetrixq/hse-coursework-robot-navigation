#!/usr/bin/env python3
import sys
from pathlib import Path

sys.path.insert(
    0, next(str(p) for p in Path(__file__).resolve().parents if (p / "lidar").is_dir())
)

import argparse

import numpy as np

from lidar.common import configure_matplotlib, load_json

configure_matplotlib()
import matplotlib.pyplot as plt


DEFAULT_GRID = "data/navigation/livox-2026-03-26-run2_0/occupancy_grid.npy"
DEFAULT_METADATA = "data/navigation/livox-2026-03-26-run2_0/occupancy_metadata.json"
DEFAULT_PATH = "data/navigation/livox-2026-03-26-run2_0/astar/path_world.npy"
DEFAULT_SUMMARY = "data/navigation/livox-2026-03-26-run2_0/astar/summary.json"
DEFAULT_OUT = "figures/navigation/livox-2026-03-26-run2_0_astar_path.png"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render a planned path on an occupancy grid."
    )
    parser.add_argument("--grid", default=DEFAULT_GRID)
    parser.add_argument("--metadata", default=DEFAULT_METADATA)
    parser.add_argument("--path", default=DEFAULT_PATH)
    parser.add_argument("--summary", default=DEFAULT_SUMMARY)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    grid = np.load(args.grid)
    path = np.load(args.path)
    metadata = load_json(args.metadata)
    summary = load_json(args.summary)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    origin_x = metadata["origin_x"]
    origin_y = metadata["origin_y"]
    resolution = metadata["resolution"]
    extent = [
        origin_x,
        origin_x + metadata["width"] * resolution,
        origin_y,
        origin_y + metadata["height"] * resolution,
    ]

    image = np.full_like(grid, 0.55, dtype=np.float32)
    image[grid == 0] = 1.0
    image[grid == 100] = 0.0

    plt.style.use("seaborn-v0_8-white")
    fig, ax = plt.subplots(figsize=(9, 8), dpi=args.dpi)
    ax.imshow(
        image, cmap="gray", origin="lower", extent=extent, interpolation="nearest"
    )
    ax.plot(path[:, 0], path[:, 1], color="crimson", linewidth=2.0, label="A* path")
    ax.scatter(
        path[0, 0], path[0, 1], color="forestgreen", s=55, label="start", zorder=3
    )
    ax.scatter(path[-1, 0], path[-1, 1], color="crimson", s=55, label="goal", zorder=3)
    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.set_title("A* Path on Occupancy Grid")
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="upper right")
    ax.grid(False)

    text = (
        f"path: {summary['path_length_m']:.1f} m\n"
        f"nodes: {summary['expanded_nodes']}\n"
        f"time: {summary['planning_time_ms']:.1f} ms"
    )
    ax.text(
        0.02,
        0.98,
        text,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9,
        bbox={"facecolor": "white", "edgecolor": "0.8", "alpha": 0.9},
    )

    plt.tight_layout()
    plt.savefig(out_path, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved to: {out_path.resolve()}")


if __name__ == "__main__":
    main()
