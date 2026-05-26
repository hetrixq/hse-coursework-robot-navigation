#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path


DEFAULT_ROOT = "data/slam/seregus-dataset-real3-_0"
DEFAULT_OUT = "data/slam/seregus-dataset-real3-_0/icp_summary.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize ICP baseline run summaries."
    )
    parser.add_argument("--root", default=DEFAULT_ROOT)
    parser.add_argument(
        "--run", action="append", default=None, help="Run directory name under root"
    )
    parser.add_argument("--out", default=DEFAULT_OUT)
    return parser.parse_args()


def read_summary(path: Path) -> dict[str, str]:
    values = {}
    with path.open("r") as f:
        for line in f:
            line = line.strip()
            if not line or "=" not in line:
                continue
            key, value = line.split("=", 1)
            values[key] = value
    return values


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    runs = args.run or [
        "icp_baseline_train",
        "icp_baseline_val",
        "icp_baseline_test",
        "icp_baseline_all",
    ]

    rows = []
    for run in runs:
        summary_path = root / run / "summary.txt"
        if not summary_path.exists():
            raise SystemExit(f"Missing summary: {summary_path}")
        values = read_summary(summary_path)
        values["run"] = run
        rows.append(values)

    fieldnames = [
        "run",
        "split",
        "frames",
        "fitness_mean",
        "fitness_min",
        "mean_error_mean",
        "mean_error_max",
        "map_points",
        "final_x",
        "final_y",
        "final_yaw_rad",
        "max_points",
        "max_correspondence",
    ]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})

    print(f"Done: {out_path}")


if __name__ == "__main__":
    main()
