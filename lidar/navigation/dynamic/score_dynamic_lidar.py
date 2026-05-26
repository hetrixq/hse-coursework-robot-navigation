#!/usr/bin/env python3
import argparse
import csv
import glob
from pathlib import Path

import numpy as np


DEFAULT_OUT = "data/raw/dynamic_lidar_scores.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Score LiDAR sessions by frame-to-frame BEV occupancy changes."
    )
    parser.add_argument(
        "--session",
        action="append",
        required=True,
        help="Name:path_to_extracted_npy_dir",
    )
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--stride", type=int, default=10)
    parser.add_argument("--resolution", type=float, default=0.25)
    parser.add_argument("--min-z", type=float, default=0.15)
    parser.add_argument("--max-z", type=float, default=2.2)
    parser.add_argument("--max-frames", type=int, default=600)
    return parser.parse_args()


def occupancy(
    points: np.ndarray, resolution: float, min_z: float, max_z: float
) -> set[tuple[int, int]]:
    xyz = points[:, :3]
    mask = (xyz[:, 2] >= min_z) & (xyz[:, 2] <= max_z)
    xy = xyz[mask, :2]
    if xy.shape[0] == 0:
        return set()
    cells = np.floor(xy / resolution).astype(np.int32)
    return set(map(tuple, cells.tolist()))


def score_session(name: str, directory: Path, args: argparse.Namespace) -> dict:
    files = sorted(Path(p) for p in glob.glob(str(directory / "frame_*.npy")))
    if not files:
        raise SystemExit(f"No frames found for {name}: {directory}")

    sampled = files[:: args.stride][: args.max_frames]
    prev = None
    jaccard_changes = []
    changed_counts = []
    occupied_counts = []

    for path in sampled:
        occ = occupancy(np.load(path), args.resolution, args.min_z, args.max_z)
        occupied_counts.append(len(occ))
        if prev is not None:
            union = len(occ | prev)
            intersection = len(occ & prev)
            if union:
                jaccard_changes.append(1.0 - intersection / union)
                changed_counts.append(union - intersection)
        prev = occ

    return {
        "session": name,
        "dir": directory.as_posix(),
        "frames_total": len(files),
        "frames_sampled": len(sampled),
        "stride": args.stride,
        "occupied_cells_mean": (
            float(np.mean(occupied_counts)) if occupied_counts else 0.0
        ),
        "change_mean": float(np.mean(jaccard_changes)) if jaccard_changes else 0.0,
        "change_median": float(np.median(jaccard_changes)) if jaccard_changes else 0.0,
        "change_p95": (
            float(np.percentile(jaccard_changes, 95)) if jaccard_changes else 0.0
        ),
        "changed_cells_mean": float(np.mean(changed_counts)) if changed_counts else 0.0,
        "changed_cells_p95": (
            float(np.percentile(changed_counts, 95)) if changed_counts else 0.0
        ),
    }


def main() -> None:
    args = parse_args()
    rows = []
    for item in args.session:
        name, raw_path = item.split(":", 1)
        rows.append(score_session(name, Path(raw_path), args))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Done: {out_path}")
    for row in sorted(rows, key=lambda r: r["change_mean"], reverse=True):
        print(
            f"{row['session']}: mean={row['change_mean']:.3f}, p95={row['change_p95']:.3f}"
        )


if __name__ == "__main__":
    main()
