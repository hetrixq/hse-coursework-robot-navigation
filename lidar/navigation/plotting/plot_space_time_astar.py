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


DEFAULT_SCENARIO = "data/navigation/run-3/replanning_from_detected_track_west_east"
DEFAULT_OUT = "figures/navigation/run-3_space_time_astar_west_east.png"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot Space-Time A* result for a dynamic replanning scenario."
    )
    parser.add_argument("--scenario", default=DEFAULT_SCENARIO)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def read_path_csv(path: Path) -> np.ndarray:
    rows = []
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            rows.append([float(row["x"]), float(row["y"]), float(row["t"])])
    return np.array(rows, dtype=np.float32)


def main() -> None:
    args = parse_args()
    scenario = Path(args.scenario)
    st_dir = scenario / "space_time_astar"
    static_summary = load_json(scenario / "summary.json")
    st_summary = load_json(st_dir / "summary.json")

    session_dir = scenario.parent
    grid = np.load(session_dir / "occupancy_grid.npy")
    metadata = load_json(session_dir / "occupancy_metadata.json")

    base_remaining = np.load(scenario / "base_remaining_world.npy")
    static_replanned_path = scenario / "replanned_path_world.npy"
    static_replanned = (
        np.load(static_replanned_path) if static_replanned_path.exists() else None
    )
    predicted_path = scenario / "predicted_human_world.npy"
    if predicted_path.exists():
        predicted = np.load(predicted_path)
    else:
        predicted = None
    observed_path = scenario / "observed_track_world.npy"
    observed = np.load(observed_path) if observed_path.exists() else None
    st_path = read_path_csv(st_dir / "path.csv")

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

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    plt.style.use("seaborn-v0_8-white")
    fig, ax = plt.subplots(figsize=(9, 8), dpi=args.dpi)
    ax.imshow(
        image, cmap="gray", origin="lower", extent=extent, interpolation="nearest"
    )
    ax.plot(
        base_remaining[:, 0],
        base_remaining[:, 1],
        color="royalblue",
        linewidth=1.5,
        label="original path",
    )
    if static_replanned is not None:
        ax.plot(
            static_replanned[:, 0],
            static_replanned[:, 1],
            color="crimson",
            linewidth=1.6,
            label="static-mask A*",
        )
    ax.plot(
        st_path[:, 0],
        st_path[:, 1],
        color="darkgreen",
        linewidth=2.1,
        label="Space-Time A*",
    )
    if observed is not None:
        ax.plot(
            observed[:, 0],
            observed[:, 1],
            color="deepskyblue",
            linewidth=1.3,
            marker="o",
            markersize=2.5,
            label="observed track",
        )
    if predicted is not None:
        ax.plot(
            predicted[:, 0],
            predicted[:, 1],
            color="darkorange",
            linewidth=2.0,
            marker="o",
            markersize=3,
            label="predicted obstacle",
        )
    ax.scatter(
        base_remaining[0, 0],
        base_remaining[0, 1],
        color="forestgreen",
        s=50,
        label="start",
    )
    ax.scatter(
        base_remaining[-1, 0], base_remaining[-1, 1], color="black", s=50, label="goal"
    )
    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.set_title("Space-Time A* vs Static Danger-Mask Replanning")
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(False)

    text = (
        f"base static coll.: {static_summary['base_intersects_predicted_danger']}\n"
        f"base timed coll.: {st_summary['base_timed_intersects_dynamic']}\n"
        f"ST-A* coll.: {st_summary['space_time_intersects_dynamic']}\n"
        f"ST-A*: {st_summary['space_time_path_length_m']:.1f} m, "
        f"{st_summary['space_time_arrival_time_s']:.1f} s\n"
        f"wait steps: {st_summary['space_time_wait_steps']}"
    )
    ax.text(
        0.02,
        0.98,
        text,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8.5,
        bbox={"facecolor": "white", "edgecolor": "0.8", "alpha": 0.9},
    )

    plt.tight_layout()
    plt.savefig(out, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved to: {out.resolve()}")


if __name__ == "__main__":
    main()
