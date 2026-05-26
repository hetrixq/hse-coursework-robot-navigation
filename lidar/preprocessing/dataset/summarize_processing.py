#!/usr/bin/env python3
import sys
from pathlib import Path

sys.path.insert(
    0, next(str(p) for p in Path(__file__).resolve().parents if (p / "lidar").is_dir())
)

import argparse
import csv

import numpy as np

from lidar.common import frame_npy_files, load_xyzi


DEFAULT_RAW_DIR = "data/extracted/seregus-dataset-real3-_0"
DEFAULT_PROCESSED_DIR = "data/processed/seregus-dataset-real3-_0/npy"
DEFAULT_OUT_DIR = "data/processed/seregus-dataset-real3-_0"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare raw and processed LiDAR frames."
    )
    parser.add_argument("--raw-dir", default=DEFAULT_RAW_DIR)
    parser.add_argument("--processed-dir", default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    return parser.parse_args()


def frame_stats(points: np.ndarray) -> dict[str, float]:
    xyz = points[:, :3]
    ranges = np.linalg.norm(xyz, axis=1)
    return {
        "n_points": int(points.shape[0]),
        "x_min": float(xyz[:, 0].min()),
        "x_max": float(xyz[:, 0].max()),
        "y_min": float(xyz[:, 1].min()),
        "y_max": float(xyz[:, 1].max()),
        "z_min": float(xyz[:, 2].min()),
        "z_max": float(xyz[:, 2].max()),
        "range_min": float(ranges.min()),
        "range_max": float(ranges.max()),
        "intensity_mean": float(points[:, 3].mean()),
    }


def main() -> None:
    args = parse_args()
    raw_dir = Path(args.raw_dir)
    processed_dir = Path(args.processed_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_files = {path.name: path for path in frame_npy_files(raw_dir)}
    processed_files = {path.name: path for path in frame_npy_files(processed_dir)}
    names = sorted(set(raw_files) & set(processed_files))
    if not names:
        raise SystemExit("No matching frame_*.npy files found")

    rows = []
    for name in names:
        raw = frame_stats(load_xyzi(raw_files[name]))
        processed = frame_stats(load_xyzi(processed_files[name]))
        reduction = 100.0 * (1.0 - processed["n_points"] / raw["n_points"])
        rows.append(
            {
                "frame": name,
                "raw_points": raw["n_points"],
                "processed_points": processed["n_points"],
                "reduction_percent": reduction,
                "raw_range_max": raw["range_max"],
                "processed_range_max": processed["range_max"],
                "raw_z_min": raw["z_min"],
                "processed_z_min": processed["z_min"],
                "raw_z_max": raw["z_max"],
                "processed_z_max": processed["z_max"],
                "raw_intensity_mean": raw["intensity_mean"],
                "processed_intensity_mean": processed["intensity_mean"],
            }
        )

    csv_path = out_dir / "processing_summary.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    raw_total = sum(row["raw_points"] for row in rows)
    processed_total = sum(row["processed_points"] for row in rows)
    reduction_total = 100.0 * (1.0 - processed_total / raw_total)
    reductions = np.array([row["reduction_percent"] for row in rows], dtype=np.float64)
    processed_counts = np.array(
        [row["processed_points"] for row in rows], dtype=np.float64
    )

    txt_path = out_dir / "processing_summary.txt"
    with txt_path.open("w") as f:
        f.write(f"frames={len(rows)}\n")
        f.write(f"raw_points_total={raw_total}\n")
        f.write(f"processed_points_total={processed_total}\n")
        f.write(f"reduction_total_percent={reduction_total:.2f}\n")
        f.write(f"reduction_min_percent={reductions.min():.2f}\n")
        f.write(f"reduction_max_percent={reductions.max():.2f}\n")
        f.write(f"reduction_mean_percent={reductions.mean():.2f}\n")
        f.write(f"processed_points_min={processed_counts.min():.0f}\n")
        f.write(f"processed_points_max={processed_counts.max():.0f}\n")
        f.write(f"processed_points_mean={processed_counts.mean():.1f}\n")

    print(f"Done: {out_dir}")
    print(f"CSV: {csv_path}")
    print(f"Summary: {txt_path}")
    print(f"Frames: {len(rows)}")
    print(f"Reduction total: {reduction_total:.2f}%")


if __name__ == "__main__":
    main()
