#!/usr/bin/env python3
import sys
from pathlib import Path

sys.path.insert(
    0, next(str(p) for p in Path(__file__).resolve().parents if (p / "lidar").is_dir())
)

import argparse
import csv

from lidar.common import load_json


DEFAULT_OUT_DIR = "data/reports"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect final coursework metrics into CSV and Markdown tables."
    )
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    return parser.parse_args()


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def read_json(path: Path) -> dict:
    return load_json(path)


def fmt_float(value, digits: int = 2) -> str:
    if value in ("", None):
        return ""
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def read_slam_summary(path: Path) -> dict:
    result = {}
    if not path.exists():
        return result
    for line in path.read_text().splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        result[key.strip()] = value.strip()
    return result


def collect_dataset_processing() -> list[dict]:
    rows = []
    for summary_path in sorted(Path("data/processed").glob("*/processing_summary.csv")):
        session = summary_path.parent.name
        frame_rows = read_csv(summary_path)
        if not frame_rows:
            continue
        raw_total = sum(int(float(row["raw_points"])) for row in frame_rows)
        processed_total = sum(int(float(row["processed_points"])) for row in frame_rows)
        frames = len(frame_rows)
        reduction = (1.0 - processed_total / raw_total) * 100.0 if raw_total else 0.0
        points_mean = processed_total / frames if frames else 0.0
        slam_summary = read_slam_summary(Path("data/slam") / session / "summary.txt")
        rows.append(
            {
                "session": session,
                "frames": frames,
                "duration_s": fmt_float(slam_summary.get("duration_s", ""), 2),
                "hz_mean": fmt_float(slam_summary.get("hz_mean", ""), 2),
                "raw_points": raw_total,
                "processed_points": processed_total,
                "reduction_percent": fmt_float(reduction, 2),
                "processed_points_per_frame": fmt_float(points_mean, 1),
            }
        )
    return rows


def collect_icp() -> list[dict]:
    rows = []
    for path in sorted(Path("data/slam").glob("*/icp_summary.csv")):
        session = path.parent.name
        for row in read_csv(path):
            rows.append(
                {
                    "session": session,
                    "run": row.get("run", ""),
                    "split": row.get("split", ""),
                    "frames": row.get("frames", ""),
                    "fitness_mean": fmt_float(row.get("fitness_mean", ""), 4),
                    "fitness_min": fmt_float(row.get("fitness_min", ""), 4),
                    "mean_error_m": fmt_float(row.get("mean_error_mean", ""), 4),
                    "mean_error_max_m": fmt_float(row.get("mean_error_max", ""), 4),
                    "map_points": row.get("map_points", ""),
                    "final_x_m": fmt_float(row.get("final_x", ""), 3),
                    "final_y_m": fmt_float(row.get("final_y", ""), 3),
                    "final_yaw_rad": fmt_float(row.get("final_yaw_rad", ""), 3),
                }
            )
    return rows


def collect_occupancy() -> list[dict]:
    rows = []
    for metadata_path in sorted(
        Path("data/navigation").glob("*/occupancy_metadata.json")
    ):
        session = metadata_path.parent.name
        metadata = read_json(metadata_path)
        analysis_path = metadata_path.parent / "occupancy_analysis.json"
        analysis = read_json(analysis_path) if analysis_path.exists() else {}
        rows.append(
            {
                "session": session,
                "width": metadata.get("width", ""),
                "height": metadata.get("height", ""),
                "resolution_m": fmt_float(metadata.get("resolution", ""), 2),
                "free_cells": metadata.get("free_cells", ""),
                "occupied_cells": metadata.get("occupied_cells_inflated", ""),
                "unknown_cells": metadata.get("unknown_cells", ""),
                "free_ratio": fmt_float(metadata.get("free_ratio", 0.0) * 100.0, 1),
                "occupied_ratio": fmt_float(
                    metadata.get("occupied_ratio", 0.0) * 100.0, 1
                ),
                "unknown_ratio": fmt_float(
                    metadata.get("unknown_ratio", 0.0) * 100.0, 1
                ),
                "components": analysis.get("components", ""),
                "largest_component_cells": analysis.get("largest_component_cells", ""),
                "largest_component_ratio_of_free": (
                    fmt_float(
                        analysis.get("largest_component_ratio_of_free", 0.0) * 100.0, 1
                    )
                    if analysis
                    else ""
                ),
            }
        )
    return rows


def collect_astar() -> list[dict]:
    rows = []
    for summary_path in sorted(Path("data/navigation").glob("*/*/summary.json")):
        scenario = summary_path.parent.name
        session = summary_path.parent.parent.name
        if not scenario.startswith("astar"):
            continue
        summary = read_json(summary_path)
        rows.append(
            {
                "session": session,
                "scenario": scenario,
                "path_length_m": fmt_float(summary.get("path_length_m", ""), 2),
                "path_cells": summary.get("path_cells", ""),
                "expanded_nodes": summary.get("expanded_nodes", ""),
                "planning_time_ms": fmt_float(summary.get("planning_time_ms", ""), 2),
                "start_world": summary.get("start_world", ""),
                "goal_world": summary.get("goal_world", ""),
            }
        )
    return rows


def collect_dynamic_tracks() -> list[dict]:
    rows = []
    for summary_path in sorted(
        Path("data/navigation").glob("*/dynamic_candidates_loose/summary.json")
    ):
        session = summary_path.parent.parent.name
        summary = read_json(summary_path)
        best = summary.get("best_track") or {}
        rows.append(
            {
                "session": session,
                "processed_frames": summary.get("processed_frames", ""),
                "clusters": summary.get("clusters", ""),
                "tracks": summary.get("tracks", ""),
                "best_frames": best.get("frames", ""),
                "best_start_frame": best.get("start_frame", ""),
                "best_end_frame": best.get("end_frame", ""),
                "best_duration_s": best.get("duration_s", ""),
                "best_distance_m": best.get("distance_m", ""),
                "best_speed_mps": best.get("speed_mps", ""),
            }
        )
    return rows


def collect_replanning() -> list[dict]:
    rows = []
    for summary_path in sorted(Path("data/navigation").glob("*/*/summary.json")):
        scenario = summary_path.parent.name
        session = summary_path.parent.parent.name
        if "replanning" not in scenario:
            continue
        summary = read_json(summary_path)
        if "base_intersects_predicted_danger" not in summary:
            continue
        rows.append(
            {
                "session": session,
                "scenario": scenario,
                "track_points": summary.get("track_points", ""),
                "estimated_speed_mps": fmt_float(
                    summary.get("estimated_speed_mps", summary.get("human_speed", "")),
                    3,
                ),
                "prediction_horizon_s": fmt_float(
                    summary.get("prediction_horizon", ""), 2
                ),
                "safety_radius_m": fmt_float(summary.get("safety_radius", ""), 2),
                "danger_cells": summary.get("danger_cells", ""),
                "base_intersects_predicted_danger": str(
                    summary.get("base_intersects_predicted_danger", "")
                ).lower(),
                "replanned_intersects_predicted_danger": str(
                    summary.get("replanned_intersects_predicted_danger", "")
                ).lower(),
                "base_remaining_length_m": fmt_float(
                    summary.get("base_remaining_length_m", ""), 2
                ),
                "replanned_length_m": fmt_float(
                    summary.get("replanned_length_m", ""), 2
                ),
                "replanned_cells": summary.get("replanned_cells", ""),
                "expanded_nodes": summary.get("expanded_nodes", ""),
            }
        )
    return rows


def markdown_table(rows: list[dict], columns: list[tuple[str, str]]) -> str:
    if not rows:
        return "_No rows._\n"
    header = "| " + " | ".join(title for _, title in columns) + " |"
    sep = "| " + " | ".join("---" for _ in columns) + " |"
    lines = [header, sep]
    for row in rows:
        values = [str(row.get(key, "")).replace("|", "/") for key, _ in columns]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines) + "\n"


def write_markdown(out_path: Path, tables: dict[str, list[dict]]) -> None:
    selected_replanning = [
        row
        for row in tables["replanning"]
        if row["session"]
        in {"run-3", "stepa-dataset-2506_8_0", "run-7", "livox-2026-03-26-run2_0"}
    ]
    selected_dynamic = sorted(
        tables["dynamic_tracks"], key=lambda r: int(r.get("tracks") or 0), reverse=True
    )
    selected_astar = [
        row
        for row in tables["astar"]
        if (row["session"] == "run-3" and row["scenario"] == "astar_west_east")
        or (
            row["session"] == "stepa-dataset-2506_8_0"
            and row["scenario"] == "astar_south_north"
        )
        or row["session"] == "livox-2026-03-26-run2_0"
    ]

    text = []
    text.append("# Final Metrics Summary\n")
    text.append(
        "Generated from existing processed artifacts. Main experiment: `run-3` detected dynamic obstacle replanning.\n"
    )

    text.append("## Dataset Processing\n")
    text.append(
        markdown_table(
            tables["dataset_processing"],
            [
                ("session", "Session"),
                ("frames", "Frames"),
                ("duration_s", "Duration, s"),
                ("raw_points", "Raw points"),
                ("processed_points", "Processed points"),
                ("reduction_percent", "Reduction, %"),
            ],
        )
    )

    text.append("## ICP SLAM\n")
    text.append(
        markdown_table(
            tables["icp"],
            [
                ("session", "Session"),
                ("run", "Run"),
                ("frames", "Frames"),
                ("fitness_mean", "Fitness mean"),
                ("mean_error_m", "Mean error, m"),
                ("map_points", "Map points"),
            ],
        )
    )

    text.append("## Occupancy Grids\n")
    text.append(
        markdown_table(
            tables["occupancy"],
            [
                ("session", "Session"),
                ("width", "W"),
                ("height", "H"),
                ("free_ratio", "Free, %"),
                ("occupied_ratio", "Occupied, %"),
                ("unknown_ratio", "Unknown, %"),
                ("largest_component_cells", "Largest free comp."),
            ],
        )
    )

    text.append("## A* Planning\n")
    text.append(
        markdown_table(
            selected_astar,
            [
                ("session", "Session"),
                ("scenario", "Scenario"),
                ("path_length_m", "Length, m"),
                ("path_cells", "Cells"),
                ("expanded_nodes", "Expanded"),
                ("planning_time_ms", "Time, ms"),
            ],
        )
    )

    text.append("## Dynamic Tracks\n")
    text.append(
        markdown_table(
            selected_dynamic,
            [
                ("session", "Session"),
                ("processed_frames", "Frames"),
                ("clusters", "Clusters"),
                ("tracks", "Tracks"),
                ("best_duration_s", "Best duration, s"),
                ("best_distance_m", "Best distance, m"),
                ("best_speed_mps", "Best speed, m/s"),
            ],
        )
    )

    text.append("## Replanning\n")
    text.append(
        markdown_table(
            selected_replanning,
            [
                ("session", "Session"),
                ("scenario", "Scenario"),
                ("base_intersects_predicted_danger", "Base collision"),
                ("replanned_intersects_predicted_danger", "Replanned collision"),
                ("base_remaining_length_m", "Base rem., m"),
                ("replanned_length_m", "Replanned, m"),
                ("expanded_nodes", "Expanded"),
            ],
        )
    )

    text.append("## Main Result\n")
    text.append(
        "- Main session: `run-3`.\n"
        "- Detected transient track: 20 observations, 13.5 s, 14.87 m, 1.10 m/s average speed.\n"
        "- Prediction from recent points: 1.40 m/s.\n"
        "- Baseline route `west -> east` intersects predicted danger.\n"
        "- Replanned route avoids predicted danger.\n"
        "- Semantic limitation: the object is a LiDAR transient obstacle with human-like speed, not a classified human label.\n"
    )

    out_path.write_text("\n".join(text))


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tables = {
        "dataset_processing": collect_dataset_processing(),
        "icp": collect_icp(),
        "occupancy": collect_occupancy(),
        "astar": collect_astar(),
        "dynamic_tracks": collect_dynamic_tracks(),
        "replanning": collect_replanning(),
    }

    write_csv(
        out_dir / "dataset_processing_summary.csv",
        tables["dataset_processing"],
        [
            "session",
            "frames",
            "duration_s",
            "hz_mean",
            "raw_points",
            "processed_points",
            "reduction_percent",
            "processed_points_per_frame",
        ],
    )
    write_csv(
        out_dir / "icp_slam_summary.csv",
        tables["icp"],
        [
            "session",
            "run",
            "split",
            "frames",
            "fitness_mean",
            "fitness_min",
            "mean_error_m",
            "mean_error_max_m",
            "map_points",
            "final_x_m",
            "final_y_m",
            "final_yaw_rad",
        ],
    )
    write_csv(
        out_dir / "occupancy_grid_summary.csv",
        tables["occupancy"],
        [
            "session",
            "width",
            "height",
            "resolution_m",
            "free_cells",
            "occupied_cells",
            "unknown_cells",
            "free_ratio",
            "occupied_ratio",
            "unknown_ratio",
            "components",
            "largest_component_cells",
            "largest_component_ratio_of_free",
        ],
    )
    write_csv(
        out_dir / "astar_planning_summary.csv",
        tables["astar"],
        [
            "session",
            "scenario",
            "path_length_m",
            "path_cells",
            "expanded_nodes",
            "planning_time_ms",
            "start_world",
            "goal_world",
        ],
    )
    write_csv(
        out_dir / "dynamic_tracks_summary.csv",
        tables["dynamic_tracks"],
        [
            "session",
            "processed_frames",
            "clusters",
            "tracks",
            "best_frames",
            "best_start_frame",
            "best_end_frame",
            "best_duration_s",
            "best_distance_m",
            "best_speed_mps",
        ],
    )
    write_csv(
        out_dir / "replanning_summary.csv",
        tables["replanning"],
        [
            "session",
            "scenario",
            "track_points",
            "estimated_speed_mps",
            "prediction_horizon_s",
            "safety_radius_m",
            "danger_cells",
            "base_intersects_predicted_danger",
            "replanned_intersects_predicted_danger",
            "base_remaining_length_m",
            "replanned_length_m",
            "replanned_cells",
            "expanded_nodes",
        ],
    )
    write_markdown(out_dir / "final_metrics_summary.md", tables)

    print(f"Done: {out_dir}")
    for name, rows in tables.items():
        print(f"{name}: {len(rows)} rows")


if __name__ == "__main__":
    main()
