#!/usr/bin/env python3
import sys
from pathlib import Path

sys.path.insert(
    0, next(str(p) for p in Path(__file__).resolve().parents if (p / "lidar").is_dir())
)

import argparse

import numpy as np

from lidar.common import configure_matplotlib, frame_npy_files

configure_matplotlib()
import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot BEV heatmap of LiDAR occupancy changes."
    )
    parser.add_argument("--in-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--max-frames", type=int, default=800)
    parser.add_argument("--resolution", type=float, default=0.25)
    parser.add_argument("--min-z", type=float, default=0.15)
    parser.add_argument("--max-z", type=float, default=2.2)
    parser.add_argument("--dpi", type=int, default=250)
    return parser.parse_args()


def frame_cells(
    path: Path, resolution: float, min_z: float, max_z: float
) -> np.ndarray:
    points = np.load(path).astype(np.float32, copy=False)
    xyz = points[:, :3]
    mask = (xyz[:, 2] >= min_z) & (xyz[:, 2] <= max_z)
    xy = xyz[mask, :2]
    if xy.shape[0] == 0:
        return np.empty((0, 2), dtype=np.int32)
    cells = np.floor(xy / resolution).astype(np.int32)
    return np.unique(cells, axis=0)


def main() -> None:
    args = parse_args()
    files = frame_npy_files(args.in_dir)
    sampled = files[:: args.stride][: args.max_frames]
    if len(sampled) < 2:
        raise SystemExit("Need at least two sampled frames")

    all_changed = []
    prev_set = None
    for path in sampled:
        cells = frame_cells(path, args.resolution, args.min_z, args.max_z)
        cell_set = set(map(tuple, cells.tolist()))
        if prev_set is not None:
            changed = np.array(
                list(cell_set.symmetric_difference(prev_set)), dtype=np.int32
            )
            if changed.size:
                all_changed.append(changed.reshape(-1, 2))
        prev_set = cell_set

    if not all_changed:
        raise SystemExit("No changes detected")

    changed_cells = np.vstack(all_changed)
    xy = (changed_cells.astype(np.float32) + 0.5) * args.resolution

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    plt.style.use("seaborn-v0_8-white")
    fig, ax = plt.subplots(figsize=(8, 8), dpi=args.dpi)
    hist = ax.hist2d(xy[:, 0], xy[:, 1], bins=250, cmap="magma")
    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.set_title("BEV Occupancy Change Heatmap")
    ax.set_aspect("equal", adjustable="box")
    cbar = plt.colorbar(hist[3], ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Change count")
    text = f"frames: {len(sampled)}\nstride: {args.stride}\nresolution: {args.resolution:.2f} m"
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
