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


DEFAULT_GRID = "data/navigation/run-3/occupancy_grid.npy"
DEFAULT_METADATA = "data/navigation/run-3/occupancy_metadata.json"
DEFAULT_CANDIDATES = "data/navigation/run-3/dynamic_candidates_loose"
DEFAULT_OUT = "figures/navigation/run-3_multi_dynamic_tracks.png"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot multiple detected transient obstacle tracks."
    )
    parser.add_argument("--grid", default=DEFAULT_GRID)
    parser.add_argument("--metadata", default=DEFAULT_METADATA)
    parser.add_argument("--candidates-dir", default=DEFAULT_CANDIDATES)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--max-tracks", type=int, default=8)
    parser.add_argument("--dpi", type=int, default=220)
    return parser.parse_args()


def read_track(path: Path) -> np.ndarray:
    points = []
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            points.append(
                (
                    float(row["centroid_x"]),
                    float(row["centroid_y"]),
                    float(row["timestamp_s"]),
                )
            )
    return np.array(points, dtype=np.float64)


def read_track_summaries(path: Path) -> dict[int, dict]:
    if not path.exists():
        return {}
    result = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            result[int(row["track_id"])] = row
    return result


def main() -> None:
    args = parse_args()
    grid = np.load(args.grid)
    candidates_dir = Path(args.candidates_dir)
    heatmap_path = candidates_dir / "transient_heatmap.npy"
    heatmap = (
        np.load(heatmap_path)
        if heatmap_path.exists()
        else np.zeros_like(grid, dtype=np.uint16)
    )
    summaries = read_track_summaries(candidates_dir / "dynamic_tracks.csv")
    metadata = load_json(args.metadata)
    summary = load_json(candidates_dir / "summary.json")

    track_dir = candidates_dir / "top_tracks"
    track_paths = sorted(track_dir.glob("track_*.csv"))[: args.max_tracks]
    if not track_paths and (candidates_dir / "best_track.csv").exists():
        track_paths = [candidates_dir / "best_track.csv"]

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
    fig, ax = plt.subplots(figsize=(10, 8), dpi=args.dpi)
    ax.imshow(
        image, cmap="gray", origin="lower", extent=extent, interpolation="nearest"
    )
    masked_heatmap = np.ma.masked_where(heatmap <= 0, heatmap)
    ax.imshow(
        masked_heatmap,
        cmap="inferno",
        alpha=0.45,
        origin="lower",
        extent=extent,
        interpolation="nearest",
    )

    colors = plt.cm.tab10(np.linspace(0, 1, max(1, len(track_paths))))
    for idx, path in enumerate(track_paths):
        track = read_track(path)
        if track.shape[0] == 0:
            continue
        track_id = idx
        try:
            track_id = int(path.stem.split("_")[-1])
        except ValueError:
            pass
        label = f"track {track_id}"
        if track_id in summaries:
            label = f"track {track_id}: {summaries[track_id].get('speed_mps', '?')} m/s"
        ax.plot(
            track[:, 0],
            track[:, 1],
            color=colors[idx],
            linewidth=2.0,
            marker="o",
            markersize=3,
            label=label,
        )
        ax.scatter(
            track[0, 0],
            track[0, 1],
            color=colors[idx],
            edgecolor="black",
            s=42,
            zorder=4,
        )
        ax.scatter(
            track[-1, 0],
            track[-1, 1],
            color=colors[idx],
            marker="s",
            edgecolor="black",
            s=42,
            zorder=4,
        )

    ax.set_title("Multiple Detected Moving LiDAR Obstacles")
    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(False)
    ax.legend(loc="lower right", fontsize=8)

    best = summary.get("best_track") or {}
    text = (
        f"clusters: {summary.get('clusters', 0)}\n"
        f"tracks: {summary.get('tracks', 0)}\n"
        f"shown: {len(track_paths)}\n"
        f"best duration: {best.get('duration_s', 'n/a')} s\n"
        f"best speed: {best.get('speed_mps', 'n/a')} m/s"
    )
    ax.text(
        0.02,
        0.98,
        text,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9,
        bbox={"facecolor": "white", "edgecolor": "0.8", "alpha": 0.92},
    )

    plt.tight_layout()
    fig.savefig(out_path, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved to: {out_path.resolve()}")


if __name__ == "__main__":
    main()
