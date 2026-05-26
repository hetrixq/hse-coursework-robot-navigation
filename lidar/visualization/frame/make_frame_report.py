#!/usr/bin/env python3
import sys
from pathlib import Path

sys.path.insert(
    0, next(str(p) for p in Path(__file__).resolve().parents if (p / "lidar").is_dir())
)

import argparse
import subprocess

from lidar.common import matplotlib_env


DEFAULT_INPUT = "data/processed/seregus-dataset-real3-_0/npy/frame_000205.npy"
DEFAULT_OUT_DIR = "figures/processed_seregus"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate all standard LiDAR frame figures."
    )
    parser.add_argument(
        "--input", default=DEFAULT_INPUT, help="Input .npy point cloud frame"
    )
    parser.add_argument(
        "--out-dir", default=DEFAULT_OUT_DIR, help="Directory for output figures"
    )
    parser.add_argument(
        "--prefix", default="processed", help="Prefix for output filenames"
    )
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    env = matplotlib_env()

    scripts = [
        "bev.py",
        "heatmap.py",
        "range_distribution.py",
        "height_distribution.py",
        "intensity_distribution.py",
        "table.py",
    ]
    script_dir = Path(__file__).resolve().parent

    for script in scripts:
        cmd = [
            sys.executable,
            str(script_dir / script),
            "--input",
            args.input,
            "--out-dir",
            args.out_dir,
            "--prefix",
            args.prefix,
            "--dpi",
            str(args.dpi),
        ]
        subprocess.run(cmd, check=True, env=env)


if __name__ == "__main__":
    main()
