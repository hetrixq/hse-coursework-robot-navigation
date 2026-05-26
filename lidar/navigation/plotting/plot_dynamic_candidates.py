#!/usr/bin/env python3
import sys
from pathlib import Path

sys.path.insert(
    0, next(str(p) for p in Path(__file__).resolve().parents if (p / "lidar").is_dir())
)

import argparse
import csv

import numpy as np

from lidar.common import configure_matplotlib, load_json

configure_matplotlib()
import matplotlib.pyplot as plt


DEFAULT_GRID = "data/navigation/run-7/occupancy_grid.npy"
DEFAULT_METADATA = "data/navigation/run-7/occupancy_metadata.json"
DEFAULT_CANDIDATES = "data/navigation/run-7/dynamic_candidates_loose"
DEFAULT_OUT = "figures/navigation/run-7_dynamic_candidates.png"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot transient obstacle heatmap and best dynamic track."
    )
    parser.add_argument("--grid", default=DEFAULT_GRID)
    parser.add_argument("--metadata", default=DEFAULT_METADATA)
    parser.add_argument("--candidates-dir", default=DEFAULT_CANDIDATES)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def read_track(path: Path) -> np.ndarray:
    if not path.exists():
        return np.empty((0, 2), dtype=np.float32)
    points = []
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            points.append((float(row["centroid_x"]), float(row["centroid_y"])))
    return np.array(points, dtype=np.float32)


def main() -> None:
    args = parse_args()
    grid = np.load(args.grid)
    candidates_dir = Path(args.candidates_dir)
    heatmap = np.load(candidates_dir / "transient_heatmap.npy")
    track = read_track(candidates_dir / "best_track.csv")
    metadata = load_json(args.metadata)
    summary = load_json(candidates_dir / "summary.json")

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

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    plt.style.use("seaborn-v0_8-white")
    fig, ax = plt.subplots(figsize=(9, 8), dpi=args.dpi)
    ax.imshow(
        image, cmap="gray", origin="lower", extent=extent, interpolation="nearest"
    )

    masked_heatmap = np.ma.masked_where(heatmap <= 0, heatmap)
    ax.imshow(
        masked_heatmap,
        cmap="inferno",
        alpha=0.70,
        origin="lower",
        extent=extent,
        interpolation="nearest",
    )

    if track.size:
        ax.plot(
            track[:, 0],
            track[:, 1],
            color="deepskyblue",
            linewidth=2.2,
            marker="o",
            markersize=4,
            label="best transient track",
        )
        ax.scatter(
            track[0, 0],
            track[0, 1],
            color="forestgreen",
            s=55,
            label="track start",
            zorder=3,
        )
        ax.scatter(
            track[-1, 0],
            track[-1, 1],
            color="crimson",
            s=55,
            label="track end",
            zorder=3,
        )

    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.set_title("Detected Transient LiDAR Obstacles")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(False)
    ax.legend(loc="upper right", fontsize=8)

    best = summary.get("best_track") or {}
    text = (
        f"clusters: {summary.get('clusters', 0)}\n"
        f"tracks: {summary.get('tracks', 0)}\n"
        f"best speed: {best.get('speed_mps', 'n/a')} m/s\n"
        f"best duration: {best.get('duration_s', 'n/a')} s"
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
