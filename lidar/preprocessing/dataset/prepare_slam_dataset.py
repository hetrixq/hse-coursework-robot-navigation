#!/usr/bin/env python3
import sys
from pathlib import Path

sys.path.insert(
    0, next(str(p) for p in Path(__file__).resolve().parents if (p / "lidar").is_dir())
)

import argparse
import csv
import re
from typing import Optional

import numpy as np

from lidar.common import load_xyzi


DEFAULT_IN_DIR = "data/processed/seregus-dataset-real3-_0/npy"
DEFAULT_OUT_DIR = "data/slam/seregus-dataset-real3-_0"
DEFAULT_TIMESTAMPS_CSV = (
    "data/slam/seregus-dataset-real3-_0/timing/lidar_timestamps.csv"
)
FRAME_RE = re.compile(r"frame_(\d+)\.npy$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build SLAM dataset manifests from processed LiDAR frames."
    )
    parser.add_argument(
        "--in-dir",
        default=DEFAULT_IN_DIR,
        help="Directory with processed frame_*.npy files",
    )
    parser.add_argument(
        "--out-dir", default=DEFAULT_OUT_DIR, help="Output directory for manifests"
    )
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.10)
    parser.add_argument("--test-ratio", type=float, default=0.20)
    parser.add_argument(
        "--timestamps-csv",
        default=None,
        help=f"Optional LiDAR timestamp CSV, for example {DEFAULT_TIMESTAMPS_CSV}",
    )
    parser.add_argument(
        "--split-mode",
        choices=("contiguous", "interleaved"),
        default="contiguous",
        help="contiguous keeps trajectory segments intact; interleaved uses every Nth frame for test/val",
    )
    parser.add_argument("--dataset-name", default="seregus-dataset-real3-_0")
    return parser.parse_args()


def frame_index(path: Path) -> int:
    match = FRAME_RE.match(path.name)
    if not match:
        raise ValueError(f"Unexpected frame filename: {path.name}")
    return int(match.group(1))


def load_timestamps(path: Optional[str]) -> dict[int, dict[str, str]]:
    if path is None:
        return {}

    timestamps_path = Path(path)
    if not timestamps_path.exists():
        raise SystemExit(f"Timestamp CSV not found: {timestamps_path}")

    timestamps = {}
    with timestamps_path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            timestamps[int(row["frame_index"])] = row
    return timestamps


def timestamp_value(row: dict[str, str], key: str) -> str:
    if not row:
        return ""
    if key == "ns":
        return (
            row.get("header_stamp_ns")
            or row.get("publish_time_ns")
            or row.get("log_time_ns")
            or ""
        )
    if key == "s":
        return (
            row.get("header_stamp_s")
            or row.get("publish_time_s")
            or row.get("log_time_s")
            or ""
        )
    raise ValueError(f"Unsupported timestamp key: {key}")


def split_name(i: int, total: int, args: argparse.Namespace) -> str:
    if args.split_mode == "interleaved":
        if i % 10 == 0:
            return "test"
        if i % 10 == 1:
            return "val"
        return "train"

    train_end = int(total * args.train_ratio)
    val_end = train_end + int(total * args.val_ratio)
    if i < train_end:
        return "train"
    if i < val_end:
        return "val"
    return "test"


def validate_ratios(args: argparse.Namespace) -> None:
    total = args.train_ratio + args.val_ratio + args.test_ratio
    if not np.isclose(total, 1.0):
        raise SystemExit(f"Split ratios must sum to 1.0, got {total:.3f}")
    for name in ("train_ratio", "val_ratio", "test_ratio"):
        if getattr(args, name) < 0:
            raise SystemExit(f"{name} must be non-negative")


def main() -> None:
    args = parse_args()
    validate_ratios(args)

    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(in_dir.glob("frame_*.npy"), key=frame_index)
    if not files:
        raise SystemExit(f"No frame_*.npy files found in: {in_dir}")

    timestamps = load_timestamps(args.timestamps_csv)
    rows = []
    split_paths = {"train": [], "val": [], "test": []}

    for i, path in enumerate(files):
        current_frame_index = frame_index(path)
        points = load_xyzi(path)
        xyz = points[:, :3]
        intensity = points[:, 3]
        ranges = np.linalg.norm(xyz, axis=1)
        split = split_name(i, len(files), args)
        rel_path = path.as_posix()
        timestamp_row = timestamps.get(current_frame_index, {})

        row = {
            "dataset": args.dataset_name,
            "split": split,
            "frame_index": current_frame_index,
            "path": rel_path,
            "timestamp_ns": timestamp_value(timestamp_row, "ns"),
            "timestamp_s": timestamp_value(timestamp_row, "s"),
            "log_time_ns": timestamp_row.get("log_time_ns", ""),
            "publish_time_ns": timestamp_row.get("publish_time_ns", ""),
            "frame_id": timestamp_row.get("frame_id", ""),
            "n_points": int(points.shape[0]),
            "x_min": float(xyz[:, 0].min()),
            "x_max": float(xyz[:, 0].max()),
            "y_min": float(xyz[:, 1].min()),
            "y_max": float(xyz[:, 1].max()),
            "z_min": float(xyz[:, 2].min()),
            "z_max": float(xyz[:, 2].max()),
            "range_min": float(ranges.min()),
            "range_max": float(ranges.max()),
            "intensity_min": float(intensity.min()),
            "intensity_max": float(intensity.max()),
            "intensity_mean": float(intensity.mean()),
        }
        rows.append(row)
        split_paths[split].append(rel_path)

    manifest_path = out_dir / "manifest.csv"
    with manifest_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    for split, paths in split_paths.items():
        with (out_dir / f"{split}.txt").open("w") as f:
            for path in paths:
                f.write(f"{path}\n")

    summary_path = out_dir / "summary.txt"
    with summary_path.open("w") as f:
        f.write(f"dataset={args.dataset_name}\n")
        f.write(f"input_dir={in_dir.as_posix()}\n")
        f.write(f"split_mode={args.split_mode}\n")
        f.write(f"timestamps_csv={args.timestamps_csv or ''}\n")
        f.write(f"total_frames={len(files)}\n")
        for split, paths in split_paths.items():
            f.write(f"{split}_frames={len(paths)}\n")
        f.write(f"points_min={min(row['n_points'] for row in rows)}\n")
        f.write(f"points_max={max(row['n_points'] for row in rows)}\n")
        f.write(f"points_mean={np.mean([row['n_points'] for row in rows]):.1f}\n")
        timed_rows = [row for row in rows if row["timestamp_ns"]]
        f.write(f"timestamped_frames={len(timed_rows)}\n")
        if len(timed_rows) > 1:
            times = np.array(
                [int(row["timestamp_ns"]) for row in timed_rows], dtype=np.int64
            )
            dt = np.diff(times) / 1_000_000_000
            f.write(f"duration_s={(times[-1] - times[0]) / 1_000_000_000:.6f}\n")
            f.write(f"dt_mean_s={dt.mean():.6f}\n")
            f.write(f"dt_min_s={dt.min():.6f}\n")
            f.write(f"dt_max_s={dt.max():.6f}\n")
            f.write(f"hz_mean={1.0 / dt.mean():.3f}\n")

    print(f"Done: {out_dir}")
    print(f"Manifest: {manifest_path}")
    print(f"Frames: {len(files)}")
    print(
        f"Train/val/test: {len(split_paths['train'])}/{len(split_paths['val'])}/{len(split_paths['test'])}"
    )


if __name__ == "__main__":
    main()
