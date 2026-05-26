#!/usr/bin/env python3
import sys
from pathlib import Path

sys.path.insert(
    0, next(str(p) for p in Path(__file__).resolve().parents if (p / "lidar").is_dir())
)

import argparse
import csv

import numpy as np
from PIL import Image

from lidar.common import configure_matplotlib, load_json

configure_matplotlib()
import matplotlib.pyplot as plt


DEFAULT_GRID = "data/navigation/run-3/occupancy_grid.npy"
DEFAULT_METADATA = "data/navigation/run-3/occupancy_metadata.json"
DEFAULT_SCENARIO = "data/navigation/run-3/replanning_from_detected_track_west_east"
DEFAULT_TRACK = "data/navigation/run-3/dynamic_candidates_loose/best_track.csv"
DEFAULT_BASE_PATH = "data/navigation/run-3/astar_west_east/path_world.npy"
DEFAULT_OUT_GIF = "figures/navigation/run-3_dynamic_detection_demo.gif"
DEFAULT_OUT_PNG = "figures/navigation/run-3_dynamic_detection_demo_final.png"


STYLES = {
    "technical": {
        "free": 1.0,
        "unknown": 0.55,
        "occupied": 0.0,
        "cmap": "gray",
        "danger_cmap": "Reds",
        "base": "0.35",
        "unsafe": "royalblue",
        "replanned": "crimson",
        "track": "deepskyblue",
        "prediction": "darkorange",
        "start": "forestgreen",
        "goal": "crimson",
        "face": "white",
        "text": "black",
    },
    "dark": {
        "free": 0.18,
        "unknown": 0.05,
        "occupied": 0.75,
        "cmap": "magma",
        "danger_cmap": "autumn",
        "base": "#6b7280",
        "unsafe": "#60a5fa",
        "replanned": "#fb7185",
        "track": "#22d3ee",
        "prediction": "#facc15",
        "start": "#4ade80",
        "goal": "#f43f5e",
        "face": "#111827",
        "text": "white",
    },
    "presentation": {
        "free": 0.96,
        "unknown": 0.78,
        "occupied": 0.08,
        "cmap": "gray",
        "danger_cmap": "OrRd",
        "base": "#64748b",
        "unsafe": "#2563eb",
        "replanned": "#e11d48",
        "track": "#0891b2",
        "prediction": "#f97316",
        "start": "#16a34a",
        "goal": "#dc2626",
        "face": "white",
        "text": "black",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a GIF demo of detected dynamic obstacle prediction and replanning."
    )
    parser.add_argument("--grid", default=DEFAULT_GRID)
    parser.add_argument("--metadata", default=DEFAULT_METADATA)
    parser.add_argument("--scenario", default=DEFAULT_SCENARIO)
    parser.add_argument("--track", default=DEFAULT_TRACK)
    parser.add_argument("--base-path", default=DEFAULT_BASE_PATH)
    parser.add_argument("--out-gif", default=DEFAULT_OUT_GIF)
    parser.add_argument("--out-png", default=DEFAULT_OUT_PNG)
    parser.add_argument("--dpi", type=int, default=140)
    parser.add_argument("--duration-ms", type=int, default=350)
    parser.add_argument("--style", choices=sorted(STYLES), default="technical")
    return parser.parse_args()


def read_track(path: Path) -> tuple[np.ndarray, list[int]]:
    points = []
    frames = []
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            points.append((float(row["centroid_x"]), float(row["centroid_y"])))
            frames.append(int(row["frame_index"]))
    return np.array(points, dtype=np.float32), frames


def load_extent(metadata: dict) -> list[float]:
    resolution = metadata["resolution"]
    return [
        metadata["origin_x"],
        metadata["origin_x"] + metadata["width"] * resolution,
        metadata["origin_y"],
        metadata["origin_y"] + metadata["height"] * resolution,
    ]


def draw_frame(
    frame_path: Path,
    grid: np.ndarray,
    metadata: dict,
    base_path: np.ndarray,
    base_remaining: np.ndarray,
    replanned: np.ndarray,
    danger: np.ndarray,
    track: np.ndarray,
    track_frames: list[int],
    predicted: np.ndarray,
    observed_count: int,
    predicted_count: int,
    title: str,
    dpi: int,
    style_name: str,
) -> None:
    extent = load_extent(metadata)
    style = STYLES[style_name]
    image = np.full_like(grid, 0.55, dtype=np.float32)
    image[:] = style["unknown"]
    image[grid == 0] = style["free"]
    image[grid == 100] = style["occupied"]

    fig, ax = plt.subplots(figsize=(9, 8), dpi=dpi)
    fig.patch.set_facecolor(style["face"])
    ax.set_facecolor(style["face"])
    ax.imshow(
        image,
        cmap=style["cmap"],
        origin="lower",
        extent=extent,
        interpolation="nearest",
    )

    if predicted_count > 0:
        danger_overlay = np.ma.masked_where(~danger.astype(bool), danger)
        ax.imshow(
            danger_overlay,
            cmap=style["danger_cmap"],
            alpha=0.35,
            origin="lower",
            extent=extent,
            interpolation="nearest",
        )

    ax.plot(
        base_path[:, 0],
        base_path[:, 1],
        color=style["base"],
        linewidth=1.0,
        linestyle="--",
        label="planned A* path",
    )
    ax.plot(
        base_remaining[:, 0],
        base_remaining[:, 1],
        color=style["unsafe"],
        linewidth=1.8,
        label="unsafe path segment",
    )
    ax.plot(
        replanned[:, 0],
        replanned[:, 1],
        color=style["replanned"],
        linewidth=2.0,
        label="replanned safe path",
    )

    if observed_count > 0:
        observed = track[:observed_count]
        ax.plot(
            observed[:, 0],
            observed[:, 1],
            color=style["track"],
            linewidth=2.4,
            marker="o",
            markersize=4,
            label="detected moving object",
        )
        ax.scatter(
            observed[-1, 0],
            observed[-1, 1],
            color=style["track"],
            edgecolor="black",
            s=85,
            zorder=5,
        )

    if predicted_count > 0:
        pred = predicted[:predicted_count]
        ax.plot(
            pred[:, 0],
            pred[:, 1],
            color=style["prediction"],
            linewidth=2.2,
            marker="o",
            markersize=4,
            label="predicted motion",
        )
        ax.scatter(
            pred[-1, 0],
            pred[-1, 1],
            color=style["prediction"],
            edgecolor="black",
            s=75,
            zorder=5,
        )

    ax.scatter(
        base_path[0, 0],
        base_path[0, 1],
        color=style["start"],
        s=55,
        label="start",
        zorder=4,
    )
    ax.scatter(
        base_path[-1, 0],
        base_path[-1, 1],
        color=style["goal"],
        s=55,
        label="goal",
        zorder=4,
    )

    if observed_count > 0:
        frame_label = f"LiDAR frames {track_frames[0]}-{track_frames[min(observed_count - 1, len(track_frames) - 1)]}"
    else:
        frame_label = "LiDAR track not shown yet"
    text = (
        f"{frame_label}\n"
        f"track points: {observed_count}/{len(track)}\n"
        f"prediction points: {predicted_count}/{len(predicted)}\n"
        "base path collision: true\n"
        "replanned collision: false"
    )
    ax.text(
        0.02,
        0.98,
        text,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9,
        color=style["text"],
        bbox={"facecolor": style["face"], "edgecolor": "0.55", "alpha": 0.92},
    )

    ax.set_title(title)
    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.title.set_color(style["text"])
    ax.xaxis.label.set_color(style["text"])
    ax.yaxis.label.set_color(style["text"])
    ax.tick_params(colors=style["text"])
    ax.set_aspect("equal", adjustable="box")
    ax.grid(False)
    legend = ax.legend(loc="lower right", fontsize=8)
    legend.get_frame().set_facecolor(style["face"])
    legend.get_frame().set_alpha(0.88)
    for text in legend.get_texts():
        text.set_color(style["text"])
    plt.tight_layout()
    fig.savefig(frame_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    grid = np.load(args.grid)
    base_path = np.load(args.base_path)
    scenario_dir = Path(args.scenario)
    base_remaining = np.load(scenario_dir / "base_remaining_world.npy")
    replanned = np.load(scenario_dir / "replanned_path_world.npy")
    danger = np.load(scenario_dir / "danger_grid.npy")
    predicted = np.load(scenario_dir / "predicted_human_world.npy")
    track, track_frames = read_track(Path(args.track))
    metadata = load_json(args.metadata)

    out_gif = Path(args.out_gif)
    out_png = Path(args.out_png)
    out_gif.parent.mkdir(parents=True, exist_ok=True)
    frame_dir = out_gif.parent / f"{out_gif.stem}_frames"
    frame_dir.mkdir(parents=True, exist_ok=True)

    frame_paths = []
    total_frames = len(track) + len(predicted)
    for i in range(total_frames):
        observed_count = min(i + 1, len(track))
        predicted_count = max(0, i + 1 - len(track))
        title = "Detected Moving Obstacle: Track, Prediction, and Replanning"
        frame_path = frame_dir / f"frame_{i:03d}.png"
        draw_frame(
            frame_path,
            grid,
            metadata,
            base_path,
            base_remaining,
            replanned,
            danger,
            track,
            track_frames,
            predicted,
            observed_count,
            predicted_count,
            title,
            args.dpi,
            args.style,
        )
        frame_paths.append(frame_path)

    images = [
        Image.open(path).convert("P", palette=Image.Palette.ADAPTIVE)
        for path in frame_paths
    ]
    images[0].save(
        out_gif,
        save_all=True,
        append_images=images[1:],
        duration=args.duration_ms,
        loop=0,
        optimize=False,
    )
    frame_paths[-1].replace(out_png)
    print(f"Saved GIF: {out_gif.resolve()}")
    print(f"Saved final PNG: {out_png.resolve()}")
    print(f"Saved frames: {frame_dir.resolve()}")


if __name__ == "__main__":
    main()
