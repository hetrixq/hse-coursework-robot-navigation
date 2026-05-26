#!/usr/bin/env python3
import sys
from pathlib import Path

sys.path.insert(
    0, next(str(p) for p in Path(__file__).resolve().parents if (p / "lidar").is_dir())
)

import argparse
import csv

from lidar.common import load_json


DEFAULT_ROOT = "data/navigation/livox-2026-03-26-run2_0"
DEFAULT_OUT = "data/navigation/livox-2026-03-26-run2_0/astar_summary.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize A* planning runs.")
    parser.add_argument("--root", default=DEFAULT_ROOT)
    parser.add_argument("--run", action="append", default=None)
    parser.add_argument("--out", default=DEFAULT_OUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    runs = args.run or [
        "astar",
        "astar_west_east",
        "astar_south_east",
        "astar_west_north",
    ]

    rows = []
    for run in runs:
        summary_path = root / run / "summary.json"
        if not summary_path.exists():
            raise SystemExit(f"Missing summary: {summary_path}")
        summary = load_json(summary_path)
        rows.append(
            {
                "run": run,
                "start_world_x": summary["start_world"][0],
                "start_world_y": summary["start_world"][1],
                "goal_world_x": summary["goal_world"][0],
                "goal_world_y": summary["goal_world"][1],
                "path_cells": summary["path_cells"],
                "path_length_m": summary["path_length_m"],
                "expanded_nodes": summary["expanded_nodes"],
                "planning_time_ms": summary["planning_time_ms"],
            }
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Done: {out_path}")


if __name__ == "__main__":
    main()
