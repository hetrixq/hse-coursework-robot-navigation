#!/usr/bin/env python3
import os
import glob
import random
import argparse
import numpy as np


def check_frame(path: str):
    pts = np.load(path)

    info = {
        "file": os.path.basename(path),
        "shape": pts.shape,
        "dtype": str(pts.dtype),
        "nan": int(np.isnan(pts).sum()),
        "inf": int(np.isinf(pts).sum()),
    }

    if pts.ndim != 2 or pts.shape[1] not in (3, 4):
        info["error"] = f"Unexpected array shape: {pts.shape} (expected (N,3) or (N,4))"
        return info

    xyz = pts[:, :3].astype(np.float64, copy=False)
    info["n_points"] = int(pts.shape[0])
    info["xyz_min"] = xyz.min(axis=0).tolist()
    info["xyz_max"] = xyz.max(axis=0).tolist()

    if pts.shape[1] == 4:
        inten = pts[:, 3].astype(np.float64, copy=False)
        info["intensity_min"] = float(np.min(inten))
        info["intensity_max"] = float(np.max(inten))
        info["intensity_mean"] = float(np.mean(inten))

    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--dir",
        default="data/extracted/livox_atrium_30.12.24",
        help="Directory containing the .npy frames",
    )
    ap.add_argument(
        "--samples",
        type=int,
        default=10,
        help="How many random frames to inspect in detail",
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--hist",
        action="store_true",
        help="Save histogram of point counts (requires matplotlib)",
    )
    args = ap.parse_args()

    random.seed(args.seed)

    files = sorted(glob.glob(os.path.join(args.dir, "*.npy")))
    if not files:
        raise SystemExit(f"No .npy files found in: {args.dir}")

    print(f"Directory: {args.dir}")
    print(f"Total frames: {len(files)}")

    # Quick check of the first/last files to catch naming issues
    print(f"First file:  {os.path.basename(files[0])}")
    print(f"Last file:   {os.path.basename(files[-1])}")

    sample_files = random.sample(files, k=min(args.samples, len(files)))

    all_n_points = []
    any_errors = False

    print("\n=== Sample checks ===")
    for p in sample_files:
        info = check_frame(p)
        if "error" in info:
            any_errors = True
            print(f"[BAD] {info['file']}: {info['error']}")
            continue

        all_n_points.append(info["n_points"])

        print(f"[OK] {info['file']}")
        print(
            f"  shape={info['shape']} dtype={info['dtype']}  NaN={info['nan']} Inf={info['inf']}"
        )
        print(f"  n_points={info['n_points']}")
        print(f"  xyz_min={np.round(info['xyz_min'], 3)}")
        print(f"  xyz_max={np.round(info['xyz_max'], 3)}")
        if "intensity_mean" in info:
            print(
                f"  intensity: min={info['intensity_min']:.3f} "
                f"mean={info['intensity_mean']:.3f} max={info['intensity_max']:.3f}"
            )

    # Additional pass over all files focusing on shape/NaN/Inf (fast but informative)
    print("\n=== Fast scan (shape + NaN/Inf) ===")
    bad_shape = 0
    nan_inf_files = 0
    for i, p in enumerate(files):
        pts = np.load(p, mmap_mode="r")
        if pts.ndim != 2 or pts.shape[1] not in (3, 4):
            bad_shape += 1
        if np.isnan(pts).any() or np.isinf(pts).any():
            nan_inf_files += 1
        if (i + 1) % 2000 == 0:
            print(f"  scanned {i+1}/{len(files)}...")

    print(f"Bad shape files: {bad_shape}")
    print(f"Files with NaN/Inf: {nan_inf_files}")

    if args.hist:
        try:
            import matplotlib.pyplot as plt

            # Limit the number of files for the histogram to keep it snappy
            subset = random.sample(files, k=min(2000, len(files)))
            counts = []
            for p in subset:
                pts = np.load(p, mmap_mode="r")
                if pts.ndim == 2:
                    counts.append(int(pts.shape[0]))

            plt.figure()
            plt.hist(counts, bins=50)
            out_path = os.path.join(args.dir, "n_points_hist.png")
            plt.title("Histogram of points per frame (sampled)")
            plt.xlabel("N points")
            plt.ylabel("Frames")
            plt.savefig(out_path, dpi=150)
            print(f"Saved histogram: {out_path}")
        except ImportError:
            print("matplotlib not installed; skipping histogram")

    if any_errors or bad_shape or nan_inf_files:
        raise SystemExit("Sanity-check FAILED: see issues above.")
    else:
        print("\nSanity-check PASSED")


if __name__ == "__main__":
    main()
