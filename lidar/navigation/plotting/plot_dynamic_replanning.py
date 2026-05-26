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
DEFAULT_SCENARIO = "data/navigation/livox-2026-03-26-run2_0/dynamic_replanning"
DEFAULT_OUT = "figures/navigation/livox-2026-03-26-run2_0_dynamic_replanning.png"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot dynamic obstacle prediction and replanned path."
    )
    parser.add_argument("--grid", default=DEFAULT_GRID)
    parser.add_argument("--metadata", default=DEFAULT_METADATA)
    parser.add_argument("--scenario", default=DEFAULT_SCENARIO)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    grid = np.load(args.grid)
    scenario_dir = Path(args.scenario)
    danger = np.load(scenario_dir / "danger_grid.npy").astype(bool)
    predicted = np.load(scenario_dir / "predicted_human_world.npy")
    base_remaining = np.load(scenario_dir / "base_remaining_world.npy")
    replanned = np.load(scenario_dir / "replanned_path_world.npy")
    observed_track_path = scenario_dir / "observed_track_world.npy"
    observed_track = (
        np.load(observed_track_path) if observed_track_path.exists() else None
    )
    metadata = load_json(args.metadata)
    summary = load_json(scenario_dir / "summary.json")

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
    image[danger] = 0.25

    plt.style.use("seaborn-v0_8-white")
    fig, ax = plt.subplots(figsize=(9, 8), dpi=args.dpi)
    ax.imshow(
        image, cmap="gray", origin="lower", extent=extent, interpolation="nearest"
    )
    ax.plot(
        base_remaining[:, 0],
        base_remaining[:, 1],
        color="royalblue",
        linewidth=1.6,
        label="original path",
    )
    ax.plot(
        replanned[:, 0],
        replanned[:, 1],
        color="crimson",
        linewidth=2.1,
        label="replanned path",
    )
    if observed_track is not None and observed_track.size:
        ax.plot(
            observed_track[:, 0],
            observed_track[:, 1],
            color="deepskyblue",
            linewidth=1.8,
            marker="o",
            markersize=3,
            label="observed obstacle",
        )
    ax.plot(
        predicted[:, 0],
        predicted[:, 1],
        color="darkorange",
        linewidth=2.0,
        marker="o",
        markersize=3,
        label="predicted human",
    )
    ax.scatter(
        base_remaining[0, 0],
        base_remaining[0, 1],
        color="forestgreen",
        s=50,
        label="robot at replanning",
    )
    ax.scatter(
        base_remaining[-1, 0],
        base_remaining[-1, 1],
        color="crimson",
        s=50,
        label="goal",
    )
    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.set_title("Dynamic Obstacle Prediction and A* Replanning")
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(False)

    text = (
        f"base collision: {summary['base_intersects_predicted_danger']}\n"
        f"replanned collision: {summary['replanned_intersects_predicted_danger']}\n"
        f"new path: {summary['replanned_length_m']:.1f} m\n"
        f"safety radius: {summary['safety_radius']:.1f} m"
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
