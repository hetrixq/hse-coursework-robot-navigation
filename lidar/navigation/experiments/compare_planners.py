#!/usr/bin/env python3
import sys
from pathlib import Path

sys.path.insert(
    0, next(str(p) for p in Path(__file__).resolve().parents if (p / "lidar").is_dir())
)

import argparse
import csv

from lidar.common import load_json


DEFAULT_OUT = "data/navigation/run-3/planner_comparison.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare path planner summary.json files."
    )
    parser.add_argument(
        "--summary",
        action="append",
        required=True,
        help="Planner summary JSON path; can be repeated",
    )
    parser.add_argument("--out", default=DEFAULT_OUT)
    return parser.parse_args()


def planner_name(path: Path, summary: dict) -> str:
    if "planner" in summary:
        return summary["planner"]
    name = path.parent.name
    if name.startswith("astar"):
        return "astar"
    if name.startswith("rrt"):
        return "rrt"
    return name


def main() -> None:
    args = parse_args()
    rows = []
    for summary_arg in args.summary:
        path = Path(summary_arg)
        summary = load_json(path)
        rows.append(
            {
                "planner": planner_name(path, summary),
                "scenario": path.parent.name,
                "path_length_m": f"{float(summary['path_length_m']):.2f}",
                "path_cells": summary.get("path_cells", ""),
                "expanded_or_tree_nodes": summary.get("expanded_nodes", ""),
                "planning_time_ms": f"{float(summary['planning_time_ms']):.2f}",
                "iterations": summary.get("iterations", ""),
                "seed": summary.get("seed", ""),
            }
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "planner",
                "scenario",
                "path_length_m",
                "path_cells",
                "expanded_or_tree_nodes",
                "planning_time_ms",
                "iterations",
                "seed",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    md_path = out_path.with_suffix(".md")
    with md_path.open("w") as f:
        f.write("# Planner Comparison\n\n")
        f.write(
            "| Planner | Scenario | Length, m | Cells | Nodes | Time, ms | Iterations | Seed |\n"
        )
        f.write("|---|---|---:|---:|---:|---:|---:|---:|\n")
        for row in rows:
            f.write(
                f"| {row['planner']} | `{row['scenario']}` | {row['path_length_m']} | {row['path_cells']} | "
                f"{row['expanded_or_tree_nodes']} | {row['planning_time_ms']} | {row['iterations']} | {row['seed']} |\n"
            )

    print(f"Done: {out_path}")
    print(f"Done: {md_path}")


if __name__ == "__main__":
    main()
