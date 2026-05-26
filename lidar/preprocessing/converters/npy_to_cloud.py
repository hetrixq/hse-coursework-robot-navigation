#!/usr/bin/env python3
import sys
from pathlib import Path

sys.path.insert(
    0, next(str(p) for p in Path(__file__).resolve().parents if (p / "lidar").is_dir())
)

import argparse

import numpy as np

from lidar.common import frame_npy_files, load_xyzi


DEFAULT_IN_DIR = "data/processed/seregus-dataset-real3-_0/npy"
DEFAULT_OUT_DIR = "data/processed/seregus-dataset-real3-_0"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert LiDAR .npy frames to ASCII .pcd/.ply point clouds."
    )
    parser.add_argument(
        "--in-dir", default=DEFAULT_IN_DIR, help="Directory with frame_*.npy files"
    )
    parser.add_argument(
        "--out-dir", default=DEFAULT_OUT_DIR, help="Output root directory"
    )
    parser.add_argument("--format", choices=("pcd", "ply", "both"), default="both")
    parser.add_argument(
        "--limit", type=int, default=None, help="Convert only the first N frames"
    )
    return parser.parse_args()


def write_pcd_ascii(path: Path, points: np.ndarray) -> None:
    header = "\n".join(
        [
            "# .PCD v0.7 - Point Cloud Data file format",
            "VERSION 0.7",
            "FIELDS x y z intensity",
            "SIZE 4 4 4 4",
            "TYPE F F F F",
            "COUNT 1 1 1 1",
            f"WIDTH {points.shape[0]}",
            "HEIGHT 1",
            "VIEWPOINT 0 0 0 1 0 0 0",
            f"POINTS {points.shape[0]}",
            "DATA ascii",
        ]
    )
    np.savetxt(path, points, fmt="%.6f", header=header, comments="")


def write_ply_ascii(path: Path, points: np.ndarray) -> None:
    header = "\n".join(
        [
            "ply",
            "format ascii 1.0",
            f"element vertex {points.shape[0]}",
            "property float x",
            "property float y",
            "property float z",
            "property float intensity",
            "end_header",
        ]
    )
    np.savetxt(path, points, fmt="%.6f", header=header, comments="")


def main() -> None:
    args = parse_args()
    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)

    files = frame_npy_files(in_dir, "frame_*.npy", args.limit)
    if not files:
        raise SystemExit(f"No frame_*.npy files found in: {in_dir}")

    if args.format in ("pcd", "both"):
        (out_dir / "pcd").mkdir(parents=True, exist_ok=True)
    if args.format in ("ply", "both"):
        (out_dir / "ply").mkdir(parents=True, exist_ok=True)

    for i, path in enumerate(files):
        points = load_xyzi(path)
        if args.format in ("pcd", "both"):
            write_pcd_ascii(out_dir / "pcd" / f"{path.stem}.pcd", points)
        if args.format in ("ply", "both"):
            write_ply_ascii(out_dir / "ply" / f"{path.stem}.ply", points)
        if (i + 1) % 50 == 0 or (i + 1) == len(files):
            print(f"Converted {i + 1}/{len(files)} frames")

    print(f"Done: {out_dir}")


if __name__ == "__main__":
    main()
