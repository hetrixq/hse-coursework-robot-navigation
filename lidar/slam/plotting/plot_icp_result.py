#!/usr/bin/env python3
import sys
from pathlib import Path

sys.path.insert(
    0, next(str(p) for p in Path(__file__).resolve().parents if (p / "lidar").is_dir())
)

import argparse
import csv

import numpy as np

from lidar.common import configure_matplotlib, ensure_dir

configure_matplotlib()
import matplotlib.pyplot as plt


DEFAULT_IN_DIR = "data/slam/seregus-dataset-real3-_0/icp_baseline_train"
DEFAULT_OUT_DIR = "figures/slam"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot ICP baseline trajectory and accumulated map."
    )
    parser.add_argument("--in-dir", default=DEFAULT_IN_DIR)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--prefix", default="icp_train")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--point-size", type=float, default=0.2)
    return parser.parse_args()


def read_trajectory(path: Path) -> tuple[np.ndarray, np.ndarray, list[int]]:
    with path.open("r", newline="") as f:
        rows = list(csv.DictReader(f))
    x = np.array([float(row["x"]) for row in rows], dtype=np.float64)
    y = np.array([float(row["y"]) for row in rows], dtype=np.float64)
    frame_indices = [int(row["frame_index"]) for row in rows]
    return x, y, frame_indices


def plot_trajectory(
    x: np.ndarray, y: np.ndarray, frame_indices: list[int], out_path: Path, dpi: int
) -> None:
    plt.style.use("seaborn-v0_8-white")
    fig, ax = plt.subplots(figsize=(7, 6), dpi=dpi)
    ax.plot(x, y, color="crimson", linewidth=1.8)
    ax.scatter(x[0], y[0], color="forestgreen", s=45, label=f"start {frame_indices[0]}")
    ax.scatter(x[-1], y[-1], color="crimson", s=45, label=f"end {frame_indices[-1]}")
    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.set_title("ICP Odometry Trajectory")
    ax.set_aspect("equal", adjustable="box")
    ax.legend()
    ax.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_map(
    points: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    out_path: Path,
    dpi: int,
    point_size: float,
) -> None:
    plt.style.use("seaborn-v0_8-white")
    fig, ax = plt.subplots(figsize=(8, 8), dpi=dpi)
    scatter = ax.scatter(
        points[:, 0],
        points[:, 1],
        c=points[:, 2],
        s=point_size,
        cmap="viridis",
        alpha=0.65,
        linewidths=0,
    )
    ax.plot(x, y, color="crimson", linewidth=1.4)
    ax.scatter(x[0], y[0], color="white", edgecolor="black", s=35)
    ax.scatter(x[-1], y[-1], color="crimson", s=35)
    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.set_title("Accumulated ICP Map (Top-down)")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(False)
    cbar = plt.colorbar(scatter, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Z [m]")
    plt.tight_layout()
    plt.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    in_dir = Path(args.in_dir)
    out_dir = ensure_dir(args.out_dir)

    x, y, frame_indices = read_trajectory(in_dir / "trajectory.csv")
    points = np.load(in_dir / "map.npy")

    trajectory_path = out_dir / f"{args.prefix}_trajectory.png"
    map_path = out_dir / f"{args.prefix}_map_bev.png"
    plot_trajectory(x, y, frame_indices, trajectory_path, args.dpi)
    plot_map(points, x, y, map_path, args.dpi, args.point_size)

    print(f"Saved to: {trajectory_path.resolve()}")
    print(f"Saved to: {map_path.resolve()}")


if __name__ == "__main__":
    main()
