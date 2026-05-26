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
DEFAULT_OUT = "figures/navigation/livox-2026-03-26-run2_0_occupancy_grid.png"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render a 2D occupancy grid.")
    parser.add_argument("--grid", default=DEFAULT_GRID)
    parser.add_argument("--metadata", default=DEFAULT_METADATA)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    grid = np.load(args.grid)
    metadata = load_json(args.metadata)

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
    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.set_title("2D Occupancy Grid from LiDAR SLAM Map")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(False)

    text = (
        f"resolution: {resolution:.2f} m/cell\n"
        f"inflation: {metadata['inflation_radius']:.2f} m\n"
        f"free: {metadata.get('free_ratio', 0.0) * 100:.1f}%\n"
        f"occupied: {metadata['occupied_ratio'] * 100:.1f}%\n"
        f"unknown: {metadata.get('unknown_ratio', 0.0) * 100:.1f}%"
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
