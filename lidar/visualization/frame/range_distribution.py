#!/usr/bin/env python3
import sys
from pathlib import Path

sys.path.insert(
    0, next(str(p) for p in Path(__file__).resolve().parents if (p / "lidar").is_dir())
)

import numpy as np

from lidar.common import configure_matplotlib

configure_matplotlib()
import matplotlib.pyplot as plt

from lidar.visualization.frame.common import frame_arg_parser, load_frame, output_path


def main() -> None:
    parser = frame_arg_parser("Render a radial distance histogram for a LiDAR frame.")
    parser.add_argument("--bins", type=int, default=120)
    args = parser.parse_args()

    input_path, points = load_frame(args.input)
    ranges = np.linalg.norm(points[:, :2], axis=1)

    plt.style.use("seaborn-v0_8-white")
    fig, ax = plt.subplots(figsize=(8, 5), dpi=args.dpi)
    ax.hist(ranges, bins=args.bins, color="forestgreen", alpha=0.85)

    ax.set_xlabel("Range [m]", fontsize=12)
    ax.set_ylabel("Point Count", fontsize=12)
    ax.set_title("Radial Distance Distribution", fontsize=14)
    ax.grid(False)

    out_file = output_path(args.out_dir, args.prefix, "range_hist", input_path)
    plt.tight_layout()
    plt.savefig(out_file, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved to: {out_file.resolve()}")


if __name__ == "__main__":
    main()
