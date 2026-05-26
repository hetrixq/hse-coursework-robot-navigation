import argparse
from pathlib import Path

import numpy as np

from lidar.common import load_xyzi


DEFAULT_INPUT = "data/processed/seregus-dataset-real3-_0/npy/frame_000205.npy"
DEFAULT_OUT_DIR = "figures"


def frame_arg_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--input", default=DEFAULT_INPUT, help="Input .npy point cloud frame"
    )
    parser.add_argument(
        "--out-dir", default=DEFAULT_OUT_DIR, help="Directory for output figures"
    )
    parser.add_argument(
        "--prefix", default="", help="Optional prefix for the output filename"
    )
    parser.add_argument("--dpi", type=int, default=300, help="Output figure DPI")
    return parser


def load_frame(path: str) -> tuple[Path, np.ndarray]:
    frame_path = Path(path)
    return frame_path, load_xyzi(frame_path)


def output_path(out_dir: str, prefix: str, plot_name: str, input_path: Path) -> Path:
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    clean_prefix = f"{prefix}_" if prefix else ""
    return directory / f"{clean_prefix}{plot_name}_{input_path.stem}.png"
