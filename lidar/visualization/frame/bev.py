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
    parser = frame_arg_parser("Render a bird's-eye view of a LiDAR frame.")
    parser.add_argument("--point-size", type=float, default=0.3)
    args = parser.parse_args()

    input_path, points = load_frame(args.input)
    x = points[:, 0]
    y = points[:, 1]
    intensity = points[:, 3]

    plt.style.use("seaborn-v0_8-white")
    fig, ax = plt.subplots(figsize=(8, 8), dpi=args.dpi)
    scatter = ax.scatter(
        x,
        y,
        c=intensity,
        s=args.point_size,
        cmap="viridis",
        alpha=0.8,
        linewidths=0,
    )

    ax.set_xlabel("X [m]", fontsize=12)
    ax.set_ylabel("Y [m]", fontsize=12)
    ax.set_title("Bird's-Eye View of LiDAR Point Cloud", fontsize=14)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(False)

    cbar = plt.colorbar(scatter, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Intensity", fontsize=11)

    out_file = output_path(args.out_dir, args.prefix, "bev", input_path)
    plt.tight_layout()
    plt.savefig(out_file, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved to: {out_file.resolve()}")


if __name__ == "__main__":
    main()
