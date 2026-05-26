#!/usr/bin/env python3
import sys
from pathlib import Path

sys.path.insert(
    0, next(str(p) for p in Path(__file__).resolve().parents if (p / "lidar").is_dir())
)

from lidar.common import configure_matplotlib

configure_matplotlib()
import matplotlib.pyplot as plt

from lidar.visualization.frame.common import frame_arg_parser, load_frame, output_path


def main() -> None:
    parser = frame_arg_parser("Render a top-down point density heatmap.")
    parser.add_argument("--bins", type=int, default=250)
    args = parser.parse_args()

    input_path, points = load_frame(args.input)
    x = points[:, 0]
    y = points[:, 1]

    plt.style.use("seaborn-v0_8-white")
    fig, ax = plt.subplots(figsize=(8, 8), dpi=args.dpi)
    hist = ax.hist2d(x, y, bins=args.bins, cmap="viridis")

    ax.set_xlabel("X [m]", fontsize=12)
    ax.set_ylabel("Y [m]", fontsize=12)
    ax.set_title("Point Density Heatmap (Top-down)", fontsize=14)
    ax.set_aspect("equal", adjustable="box")

    cbar = plt.colorbar(hist[3], ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Point Density", fontsize=11)

    out_file = output_path(args.out_dir, args.prefix, "density_heatmap", input_path)
    plt.tight_layout()
    plt.savefig(out_file, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved to: {out_file.resolve()}")


if __name__ == "__main__":
    main()
