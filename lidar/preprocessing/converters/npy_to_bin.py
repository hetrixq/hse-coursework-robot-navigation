#!/usr/bin/env python3
import sys
from pathlib import Path

sys.path.insert(
    0, next(str(p) for p in Path(__file__).resolve().parents if (p / "lidar").is_dir())
)

import argparse

from lidar.common import ensure_dir, frame_npy_files, load_xyzi


DEFAULT_IN_DIR = "data/extracted/seregus-dataset-real3-_0"
DEFAULT_OUT_DIR = "data/pcdet_bin/seregus-dataset-real3-_0"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert extracted LiDAR .npy frames into OpenPCDet-compatible .bin files."
    )
    parser.add_argument(
        "--in-dir", default=DEFAULT_IN_DIR, help="Directory with frame_*.npy files"
    )
    parser.add_argument(
        "--out-dir", default=DEFAULT_OUT_DIR, help="Output directory for .bin files"
    )
    parser.add_argument(
        "--strict-xyzi",
        action="store_true",
        help="Fail on (N,3) frames instead of appending zero intensity",
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="Convert only the first N frames"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    in_dir = Path(args.in_dir)
    out_dir = ensure_dir(args.out_dir)

    files = frame_npy_files(in_dir, "*.npy", args.limit)

    print(f"Found npy: {len(files)}")
    if not files:
        raise SystemExit(f"No .npy files found in: {in_dir}")

    for i, path in enumerate(files):
        points = load_xyzi(path, strict=args.strict_xyzi)
        out_path = out_dir / path.with_suffix(".bin").name
        points.tofile(out_path)

        if (i + 1) % 1000 == 0:
            print(f"Converted {i + 1}/{len(files)}")

    print(f"Done: {out_dir}")


if __name__ == "__main__":
    main()
