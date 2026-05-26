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
    parser = frame_arg_parser("Render a statistics table for a LiDAR frame.")
    args = parser.parse_args()

    input_path, points = load_frame(args.input)
    x, y, z, intensity = points.T
    ranges = np.linalg.norm(points[:, :3], axis=1)

    stats = {
        "Points per frame": points.shape[0],
        "X min [m]": x.min(),
        "X max [m]": x.max(),
        "Y min [m]": y.min(),
        "Y max [m]": y.max(),
        "Z min [m]": z.min(),
        "Z max [m]": z.max(),
        "Range max [m]": ranges.max(),
        "Intensity min": intensity.min(),
        "Intensity max": intensity.max(),
        "Intensity mean": intensity.mean(),
    }

    plt.style.use("seaborn-v0_8-white")
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=args.dpi)
    ax.axis("off")

    table_data = [
        [k, f"{v:.3f}" if isinstance(v, (float, np.floating)) else v]
        for k, v in stats.items()
    ]
    table = ax.table(cellText=table_data, colLabels=["Metric", "Value"], loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.25)

    out_file = output_path(args.out_dir, args.prefix, "stats_table", input_path)
    plt.tight_layout()
    plt.savefig(out_file, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved to: {out_file.resolve()}")


if __name__ == "__main__":
    main()
