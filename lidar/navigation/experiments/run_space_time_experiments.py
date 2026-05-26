#!/usr/bin/env python3
import sys
from pathlib import Path

sys.path.insert(
    0, next(str(p) for p in Path(__file__).resolve().parents if (p / "lidar").is_dir())
)

import argparse
import csv
import subprocess
from typing import Optional

from lidar.common import load_json


DEFAULT_SCENARIOS = [
    "data/navigation/livox-2026-03-26-run2_0/dynamic_replanning",
    "data/navigation/livox-2026-03-26-run2_0/dynamic_replanning_compact",
    "data/navigation/run-3/replanning_from_detected_track_south_north",
    "data/navigation/run-3/replanning_from_detected_track_west_east",
    "data/navigation/run-7/dynamic_replanning",
    "data/navigation/run-7/replanning_from_detected_track",
    "data/navigation/run-7/replanning_from_detected_track_west_east",
    "data/navigation/stepa-dataset-2506_8_0/replanning_from_detected_track_south_north",
    "data/navigation/stepa-dataset-2506_8_0/replanning_from_detected_track_west_east",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Space-Time A* over all existing dynamic replanning scenarios."
    )
    parser.add_argument("--scenario", action="append", dest="scenarios", default=None)
    parser.add_argument("--time-step", type=float, default=0.5)
    parser.add_argument(
        "--out-csv", default="data/reports/space_time_astar_summary.csv"
    )
    parser.add_argument("--out-md", default="data/reports/space_time_astar_summary.md")
    parser.add_argument("--continue-on-error", action="store_true", default=True)
    return parser.parse_args()


def scenario_label(path: str) -> tuple[str, str]:
    parts = Path(path).parts
    if len(parts) >= 3:
        return parts[-2], parts[-1]
    return "", path


def run_scenario(
    script: Path, scenario: str, time_step: float
) -> tuple[Optional[dict], Optional[str]]:
    scenario_path = Path(scenario)
    if not (scenario_path / "summary.json").exists():
        return None, f"missing summary.json in {scenario}"
    if not (scenario_path / "predicted_human.csv").exists():
        return None, f"missing predicted_human.csv in {scenario}"

    cmd = [
        sys.executable,
        str(script),
        "--scenario",
        scenario,
        "--time-step",
        str(time_step),
    ]
    result = subprocess.run(cmd, check=False, text=True, capture_output=True)
    if result.returncode != 0:
        return None, result.stderr.strip() or result.stdout.strip()

    summary_path = scenario_path / "space_time_astar" / "summary.json"
    return load_json(summary_path), None


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "session",
        "scenario",
        "base_static_collision",
        "base_timed_collision",
        "static_replanned_collision",
        "space_time_collision",
        "base_remaining_m",
        "static_replanned_m",
        "space_time_m",
        "space_time_arrival_s",
        "wait_steps",
        "expanded_nodes",
        "planning_time_ms",
        "note",
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_md(path: Path, rows: list[dict], errors: list[tuple[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    collision_cases = [r for r in rows if r["base_static_collision"] == "true"]
    resolved = [r for r in collision_cases if r["space_time_collision"] == "false"]
    no_conflict = [r for r in rows if r["base_static_collision"] == "false"]
    static_longer = [
        r
        for r in rows
        if r["static_replanned_m"] not in ("", "None")
        and float(r["space_time_m"]) < float(r["static_replanned_m"])
    ]

    with path.open("w") as f:
        f.write("# Space-Time A* Summary\n\n")
        f.write(
            "Space-Time A* was evaluated on the existing dynamic replanning scenarios.\n\n"
        )
        f.write("## Results\n\n")
        f.write(
            "| Session | Scenario | Static base coll. | Timed base coll. | Static replanned coll. | "
            "ST-A* coll. | Base rem., m | Static repl., m | ST-A*, m | Arrival, s | Wait | Expanded | Time, ms | Note |\n"
        )
        f.write(
            "| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |\n"
        )
        for row in rows:
            f.write(
                f"| {row['session']} | {row['scenario']} | {row['base_static_collision']} | "
                f"{row['base_timed_collision']} | {row['static_replanned_collision']} | "
                f"{row['space_time_collision']} | {row['base_remaining_m']} | "
                f"{row['static_replanned_m']} | {row['space_time_m']} | "
                f"{row['space_time_arrival_s']} | {row['wait_steps']} | "
                f"{row['expanded_nodes']} | {row['planning_time_ms']} | {row['note']} |\n"
            )

        f.write("\n## Interpretation\n\n")
        f.write(
            f"- Static danger-mask collisions were present in {len(collision_cases)} scenarios; "
            f"Space-Time A* returned collision-free timed paths in {len(resolved)} of them.\n"
        )
        f.write(
            f"- {len(no_conflict)} scenarios were no-conflict cases under the static mask. "
            "They are useful negative controls: the planner should not invent a detour unless timing or geometry requires it.\n"
        )
        f.write(
            f"- In {len(static_longer)} scenarios the Space-Time A* path is shorter than the static-mask replanned path. "
            "This happens because the time-aware planner does not treat every predicted obstacle position as occupied at all times.\n"
        )
        f.write(
            "- The result should be described as a time-aware planning baseline, not as a final social navigation method. "
            "It uses a single predicted obstacle trajectory and a discrete grid-time state space.\n"
        )
        if errors:
            f.write("\n## Skipped or Failed Scenarios\n\n")
            for scenario, error in errors:
                f.write(f"- `{scenario}`: {error}\n")


def make_row(summary: dict) -> dict:
    session, scenario = scenario_label(summary["scenario"])
    static_len = summary.get("static_mask_replanned_length_m")
    if static_len is None:
        static_len_s = ""
    else:
        static_len_s = f"{float(static_len):.2f}"
    static_collision = bool(summary["static_mask_base_collision"])
    timed_collision = bool(summary["base_timed_intersects_dynamic"])
    st_collision = bool(summary["space_time_intersects_dynamic"])
    if static_collision and not timed_collision:
        note = "static mask conservative; timing avoids conflict"
    elif static_collision and not st_collision:
        note = "dynamic conflict resolved"
    elif not static_collision:
        note = "negative control"
    else:
        note = "check"
    return {
        "session": session,
        "scenario": scenario,
        "base_static_collision": str(static_collision).lower(),
        "base_timed_collision": str(timed_collision).lower(),
        "static_replanned_collision": str(
            bool(summary["static_mask_replanned_collision"])
        ).lower(),
        "space_time_collision": str(st_collision).lower(),
        "base_remaining_m": f"{float(summary['base_remaining_length_m']):.2f}",
        "static_replanned_m": static_len_s,
        "space_time_m": f"{float(summary['space_time_path_length_m']):.2f}",
        "space_time_arrival_s": f"{float(summary['space_time_arrival_time_s']):.2f}",
        "wait_steps": int(summary["space_time_wait_steps"]),
        "expanded_nodes": int(summary["expanded_nodes"]),
        "planning_time_ms": f"{float(summary['planning_time_ms']):.2f}",
        "note": note,
    }


def main() -> None:
    args = parse_args()
    scenarios = args.scenarios or DEFAULT_SCENARIOS
    script = Path(__file__).resolve().parents[1] / "planners" / "space_time_astar.py"
    rows = []
    errors = []
    for scenario in scenarios:
        summary, error = run_scenario(script, scenario, args.time_step)
        if error:
            errors.append((scenario, error))
            if not args.continue_on_error:
                raise SystemExit(error)
            continue
        assert summary is not None
        rows.append(make_row(summary))

    write_csv(Path(args.out_csv), rows)
    write_md(Path(args.out_md), rows, errors)
    print(f"Wrote {args.out_csv}")
    print(f"Wrote {args.out_md}")
    if errors:
        print(f"Completed with {len(errors)} skipped/failed scenarios")


if __name__ == "__main__":
    main()
