#!/usr/bin/env python3
import sys
from pathlib import Path

sys.path.insert(
    0, next(str(p) for p in Path(__file__).resolve().parents if (p / "lidar").is_dir())
)

import argparse
import csv

import numpy as np

from lidar.common import configure_matplotlib, ensure_dir

configure_matplotlib()
import matplotlib.pyplot as plt


DEFAULT_ICP = (
    "data/slam/livox-2026-03-26-run2_0/icp_baseline_all_stride5/trajectory.csv"
)
DEFAULT_REFERENCE = "data/slam/livox-2026-03-26-run2_0/reference/fastlio2_lio_odom.csv"
DEFAULT_OUT_DIR = "data/slam/livox-2026-03-26-run2_0/comparison_fastlio"
DEFAULT_FIG_DIR = "figures/slam_run2"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare ICP trajectory with a reference odometry trajectory."
    )
    parser.add_argument("--icp", default=DEFAULT_ICP)
    parser.add_argument("--reference", default=DEFAULT_REFERENCE)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--fig-dir", default=DEFAULT_FIG_DIR)
    parser.add_argument("--prefix", default="icp_vs_fastlio")
    parser.add_argument("--max-delta-ms", type=float, default=80.0)
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def read_csv_points(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="") as f:
        return list(csv.DictReader(f))


def best_fit_transform_2d(
    source_xy: np.ndarray, target_xy: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    source_centroid = source_xy.mean(axis=0)
    target_centroid = target_xy.mean(axis=0)
    source_centered = source_xy - source_centroid
    target_centered = target_xy - target_centroid
    h = source_centered.T @ target_centered
    u, _, vt = np.linalg.svd(h)
    r = vt.T @ u.T
    if np.linalg.det(r) < 0:
        vt[-1, :] *= -1
        r = vt.T @ u.T
    t = target_centroid - r @ source_centroid
    return r, t


def apply_transform(points_xy: np.ndarray, r: np.ndarray, t: np.ndarray) -> np.ndarray:
    return points_xy @ r.T + t


def nearest_pairs(
    icmp_rows: list[dict[str, str]], ref_rows: list[dict[str, str]], max_delta_ms: float
) -> list[dict]:
    ref_times = np.array(
        [float(row["timestamp_s"]) for row in ref_rows], dtype=np.float64
    )
    pairs = []
    for row in icmp_rows:
        t = float(row["timestamp_s"])
        pos = int(np.searchsorted(ref_times, t))
        candidates = []
        if pos < ref_times.shape[0]:
            candidates.append(pos)
        if pos > 0:
            candidates.append(pos - 1)
        best = min(candidates, key=lambda idx: abs(ref_times[idx] - t))
        delta_ms = (ref_times[best] - t) * 1000.0
        if abs(delta_ms) <= max_delta_ms:
            pairs.append(
                {"icp": row, "reference": ref_rows[best], "delta_ms": delta_ms}
            )
    return pairs


def write_pairs(
    path: Path, pairs: list[dict], aligned_icp: np.ndarray, errors: np.ndarray
) -> None:
    with path.open("w", newline="") as f:
        fieldnames = [
            "frame_index",
            "timestamp_s",
            "reference_index",
            "delta_ms",
            "icp_x",
            "icp_y",
            "icp_aligned_x",
            "icp_aligned_y",
            "reference_x",
            "reference_y",
            "error_m",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for i, pair in enumerate(pairs):
            writer.writerow(
                {
                    "frame_index": pair["icp"]["frame_index"],
                    "timestamp_s": pair["icp"]["timestamp_s"],
                    "reference_index": pair["reference"]["index"],
                    "delta_ms": f"{pair['delta_ms']:.3f}",
                    "icp_x": pair["icp"]["x"],
                    "icp_y": pair["icp"]["y"],
                    "icp_aligned_x": f"{aligned_icp[i, 0]:.6f}",
                    "icp_aligned_y": f"{aligned_icp[i, 1]:.6f}",
                    "reference_x": pair["reference"]["x"],
                    "reference_y": pair["reference"]["y"],
                    "error_m": f"{errors[i]:.6f}",
                }
            )


def plot_trajectories(
    path: Path, aligned_icp: np.ndarray, reference: np.ndarray, dpi: int
) -> None:
    plt.style.use("seaborn-v0_8-white")
    fig, ax = plt.subplots(figsize=(8, 7), dpi=dpi)
    ax.plot(
        reference[:, 0], reference[:, 1], color="black", linewidth=1.8, label="FastLIO"
    )
    ax.plot(
        aligned_icp[:, 0],
        aligned_icp[:, 1],
        color="crimson",
        linewidth=1.4,
        label="ICP aligned",
    )
    ax.scatter(reference[0, 0], reference[0, 1], color="forestgreen", s=35)
    ax.scatter(reference[-1, 0], reference[-1, 1], color="black", s=35)
    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.set_title("ICP vs FastLIO Trajectory")
    ax.set_aspect("equal", adjustable="box")
    ax.legend()
    ax.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_errors(path: Path, times_s: np.ndarray, errors: np.ndarray, dpi: int) -> None:
    plt.style.use("seaborn-v0_8-white")
    fig, ax = plt.subplots(figsize=(9, 4.5), dpi=dpi)
    ax.plot(times_s - times_s[0], errors, color="crimson", linewidth=1.2)
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Position error [m]")
    ax.set_title("Aligned ICP Position Error vs FastLIO")
    ax.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.out_dir)
    fig_dir = ensure_dir(args.fig_dir)

    icp_rows = read_csv_points(Path(args.icp))
    ref_rows = read_csv_points(Path(args.reference))
    pairs = nearest_pairs(icp_rows, ref_rows, args.max_delta_ms)
    if len(pairs) < 3:
        raise SystemExit("Not enough timestamp pairs for trajectory comparison")

    icp_xy = np.array(
        [[float(p["icp"]["x"]), float(p["icp"]["y"])] for p in pairs], dtype=np.float64
    )
    ref_xy = np.array(
        [[float(p["reference"]["x"]), float(p["reference"]["y"])] for p in pairs],
        dtype=np.float64,
    )
    times_s = np.array(
        [float(p["icp"]["timestamp_s"]) for p in pairs], dtype=np.float64
    )

    r, t = best_fit_transform_2d(icp_xy, ref_xy)
    aligned_icp = apply_transform(icp_xy, r, t)
    errors = np.linalg.norm(aligned_icp - ref_xy, axis=1)

    write_pairs(out_dir / "trajectory_pairs.csv", pairs, aligned_icp, errors)
    with (out_dir / "summary.txt").open("w") as f:
        f.write(f"icp={args.icp}\n")
        f.write(f"reference={args.reference}\n")
        f.write(f"pairs={len(pairs)}\n")
        f.write(f"max_delta_ms={args.max_delta_ms}\n")
        f.write(
            f"abs_delta_mean_ms={np.mean(np.abs([p['delta_ms'] for p in pairs])):.3f}\n"
        )
        f.write(f"error_mean_m={errors.mean():.4f}\n")
        f.write(f"error_median_m={np.median(errors):.4f}\n")
        f.write(f"error_rmse_m={np.sqrt(np.mean(errors ** 2)):.4f}\n")
        f.write(f"error_p95_m={np.percentile(errors, 95):.4f}\n")
        f.write(f"error_max_m={errors.max():.4f}\n")
        f.write(f"rotation=[[{r[0,0]:.8f},{r[0,1]:.8f}],[{r[1,0]:.8f},{r[1,1]:.8f}]]\n")
        f.write(f"translation=[{t[0]:.8f},{t[1]:.8f}]\n")

    plot_trajectories(
        fig_dir / f"{args.prefix}_trajectory.png", aligned_icp, ref_xy, args.dpi
    )
    plot_errors(fig_dir / f"{args.prefix}_error.png", times_s, errors, args.dpi)
    print(f"Done: {out_dir}")
    print(f"Pairs: {len(pairs)}")
    print(f"RMSE: {np.sqrt(np.mean(errors ** 2)):.4f} m")


if __name__ == "__main__":
    main()
