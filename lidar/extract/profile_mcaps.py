#!/usr/bin/env python3
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

from mcap.reader import make_reader


DEFAULT_RAW_DIR = "data/raw"
DEFAULT_OUT = "data/raw/mcap_profile.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Profile MCAP files: size, topic counts, and duration."
    )
    parser.add_argument("--raw-dir", default=DEFAULT_RAW_DIR)
    parser.add_argument("--out", default=DEFAULT_OUT)
    return parser.parse_args()


def profile(path: Path) -> dict:
    topic_counts = Counter()
    topic_start = defaultdict(lambda: None)
    topic_end = defaultdict(lambda: None)
    schemas = {}
    first_time = None
    last_time = None
    total = 0

    with path.open("rb") as f:
        reader = make_reader(f)
        for schema, channel, message in reader.iter_messages():
            topic = channel.topic
            t = message.publish_time or message.log_time
            topic_counts[topic] += 1
            schemas[topic] = schema.name
            if topic_start[topic] is None or t < topic_start[topic]:
                topic_start[topic] = t
            if topic_end[topic] is None or t > topic_end[topic]:
                topic_end[topic] = t
            if first_time is None or t < first_time:
                first_time = t
            if last_time is None or t > last_time:
                last_time = t
            total += 1

    lidar_topics = [
        topic
        for topic in topic_counts
        if "lidar" in topic.lower() or "point" in topic.lower()
    ]
    camera_topics = [
        topic
        for topic in topic_counts
        if "image" in topic.lower() or "camera" in topic.lower()
    ]
    odom_topics = [
        topic
        for topic in topic_counts
        if "odom" in topic.lower()
        or "lio" in topic.lower()
        or "localizer" in topic.lower()
    ]

    return {
        "file": path.name,
        "path": path.as_posix(),
        "size_mb": path.stat().st_size / (1024 * 1024),
        "messages": total,
        "topics": len(topic_counts),
        "duration_s": (
            (last_time - first_time) / 1_000_000_000 if first_time is not None else 0.0
        ),
        "livox_lidar_count": topic_counts.get("/livox/lidar", 0),
        "lidar_topics": ";".join(
            f"{t}:{topic_counts[t]}:{schemas[t]}" for t in sorted(lidar_topics)
        ),
        "camera_topics": ";".join(
            f"{t}:{topic_counts[t]}:{schemas[t]}" for t in sorted(camera_topics)
        ),
        "odom_topics": ";".join(
            f"{t}:{topic_counts[t]}:{schemas[t]}" for t in sorted(odom_topics)
        ),
        "all_topics": ";".join(
            f"{t}:{topic_counts[t]}:{schemas[t]}" for t in sorted(topic_counts)
        ),
    }


def main() -> None:
    args = parse_args()
    paths = sorted(Path(args.raw_dir).glob("*.mcap"))
    if not paths:
        raise SystemExit(f"No .mcap files found in {args.raw_dir}")

    rows = []
    for path in paths:
        print(f"Profiling {path}...")
        rows.append(profile(path))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Done: {out_path}")


if __name__ == "__main__":
    main()
