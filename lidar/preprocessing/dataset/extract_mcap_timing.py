#!/usr/bin/env python3
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Optional

import numpy as np
from mcap.reader import make_reader
from rosbags.typesys import Stores, get_typestore


DEFAULT_MCAP = "data/raw/seregus-dataset-real3-_0.mcap"
DEFAULT_OUT_DIR = "data/slam/seregus-dataset-real3-_0/timing"
DEFAULT_LIDAR_TOPIC = "/livox/lidar"
DEFAULT_SYNC_TOPICS = [
    "/camera/camera/color/image_raw",
    "/camera/camera/aligned_depth_to_color/image_raw",
    "/camera/camera/depth/image_rect_raw",
    "/ekf/odometry/filtered",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract MCAP topic timing metadata and sync reports."
    )
    parser.add_argument("--mcap", default=DEFAULT_MCAP)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--lidar-topic", default=DEFAULT_LIDAR_TOPIC)
    parser.add_argument(
        "--sync-topic",
        action="append",
        default=None,
        help="Topic to compare against LiDAR",
    )
    return parser.parse_args()


def stamp_to_ns(stamp) -> Optional[int]:
    if stamp is None:
        return None
    if not hasattr(stamp, "sec") or not hasattr(stamp, "nanosec"):
        return None
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def message_header_info(
    typestore, schema_name: str, data: bytes
) -> tuple[Optional[int], str]:
    try:
        msg = typestore.deserialize_cdr(data, schema_name)
    except Exception:
        return None, ""

    header = getattr(msg, "header", None)
    if header is None:
        return None, ""
    return stamp_to_ns(getattr(header, "stamp", None)), str(
        getattr(header, "frame_id", "")
    )


def seconds(ns: Optional[int]) -> str:
    if ns is None:
        return ""
    return f"{ns / 1_000_000_000:.9f}"


def write_topic_csv(out_dir: Path, rows: list[dict]) -> None:
    path = out_dir / "messages.csv"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "topic",
                "topic_index",
                "sequence",
                "schema",
                "log_time_ns",
                "publish_time_ns",
                "header_stamp_ns",
                "log_time_s",
                "publish_time_s",
                "header_stamp_s",
                "frame_id",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def write_lidar_csv(out_dir: Path, rows: list[dict], lidar_topic: str) -> None:
    lidar_rows = [row for row in rows if row["topic"] == lidar_topic]
    path = out_dir / "lidar_timestamps.csv"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "frame_index",
                "sequence",
                "log_time_ns",
                "publish_time_ns",
                "header_stamp_ns",
                "log_time_s",
                "publish_time_s",
                "header_stamp_s",
                "frame_id",
            ],
        )
        writer.writeheader()
        for row in lidar_rows:
            writer.writerow(
                {
                    "frame_index": row["topic_index"],
                    "sequence": row["sequence"],
                    "log_time_ns": row["log_time_ns"],
                    "publish_time_ns": row["publish_time_ns"],
                    "header_stamp_ns": row["header_stamp_ns"],
                    "log_time_s": row["log_time_s"],
                    "publish_time_s": row["publish_time_s"],
                    "header_stamp_s": row["header_stamp_s"],
                    "frame_id": row["frame_id"],
                }
            )


def topic_time_ns(row: dict) -> Optional[int]:
    return row["header_stamp_ns"] or row["publish_time_ns"] or row["log_time_ns"]


def write_summary(out_dir: Path, rows_by_topic: dict[str, list[dict]]) -> None:
    path = out_dir / "topics_summary.csv"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "topic",
                "count",
                "start_s",
                "end_s",
                "duration_s",
                "dt_mean_s",
                "dt_min_s",
                "dt_max_s",
                "hz_mean",
            ],
        )
        writer.writeheader()
        for topic, rows in sorted(rows_by_topic.items()):
            times = np.array(
                [topic_time_ns(row) for row in rows if topic_time_ns(row) is not None],
                dtype=np.int64,
            )
            if times.size == 0:
                writer.writerow({"topic": topic, "count": len(rows)})
                continue
            dt = np.diff(times) / 1_000_000_000
            duration = (times[-1] - times[0]) / 1_000_000_000
            writer.writerow(
                {
                    "topic": topic,
                    "count": len(rows),
                    "start_s": f"{times[0] / 1_000_000_000:.9f}",
                    "end_s": f"{times[-1] / 1_000_000_000:.9f}",
                    "duration_s": f"{duration:.6f}",
                    "dt_mean_s": f"{dt.mean():.6f}" if dt.size else "",
                    "dt_min_s": f"{dt.min():.6f}" if dt.size else "",
                    "dt_max_s": f"{dt.max():.6f}" if dt.size else "",
                    "hz_mean": (
                        f"{1.0 / dt.mean():.3f}" if dt.size and dt.mean() > 0 else ""
                    ),
                }
            )


def nearest_deltas_ns(reference: np.ndarray, target: np.ndarray) -> np.ndarray:
    positions = np.searchsorted(target, reference)
    deltas = np.empty(reference.shape[0], dtype=np.int64)
    for i, pos in enumerate(positions):
        candidates = []
        if pos < target.shape[0]:
            candidates.append(target[pos] - reference[i])
        if pos > 0:
            candidates.append(target[pos - 1] - reference[i])
        deltas[i] = min(candidates, key=lambda x: abs(x))
    return deltas


def safe_topic_name(topic: str) -> str:
    return topic.strip("/").replace("/", "__") or "root"


def write_sync_pairs(
    out_dir: Path, lidar_rows: list[dict], target_rows: list[dict], target_topic: str
) -> None:
    target_timed = [
        (row, topic_time_ns(row))
        for row in target_rows
        if topic_time_ns(row) is not None
    ]
    lidar_timed = [
        (row, topic_time_ns(row))
        for row in lidar_rows
        if topic_time_ns(row) is not None
    ]
    if not target_timed or not lidar_timed:
        return

    target_timed.sort(key=lambda item: item[1])
    target_times = np.array([item[1] for item in target_timed], dtype=np.int64)
    path = out_dir / f"sync_pairs__{safe_topic_name(target_topic)}.csv"

    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "lidar_frame_index",
                "lidar_timestamp_ns",
                "lidar_timestamp_s",
                "target_topic",
                "target_index",
                "target_timestamp_ns",
                "target_timestamp_s",
                "delta_ms",
            ],
        )
        writer.writeheader()
        for lidar_row, lidar_time in lidar_timed:
            pos = np.searchsorted(target_times, lidar_time)
            candidates = []
            if pos < target_times.shape[0]:
                candidates.append(pos)
            if pos > 0:
                candidates.append(pos - 1)
            best_pos = min(
                candidates, key=lambda idx: abs(target_times[idx] - lidar_time)
            )
            target_row, target_time = target_timed[best_pos]
            writer.writerow(
                {
                    "lidar_frame_index": lidar_row["topic_index"],
                    "lidar_timestamp_ns": lidar_time,
                    "lidar_timestamp_s": seconds(lidar_time),
                    "target_topic": target_topic,
                    "target_index": target_row["topic_index"],
                    "target_timestamp_ns": target_time,
                    "target_timestamp_s": seconds(target_time),
                    "delta_ms": f"{(target_time - lidar_time) / 1_000_000:.3f}",
                }
            )


def write_sync_report(
    out_dir: Path,
    rows_by_topic: dict[str, list[dict]],
    lidar_topic: str,
    sync_topics: list[str],
) -> None:
    lidar_rows = rows_by_topic.get(lidar_topic, [])
    lidar_times = np.array(
        [topic_time_ns(row) for row in lidar_rows if topic_time_ns(row) is not None],
        dtype=np.int64,
    )
    path = out_dir / "sync_summary.csv"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "reference_topic",
                "target_topic",
                "reference_count",
                "target_count",
                "abs_delta_mean_ms",
                "abs_delta_median_ms",
                "abs_delta_p95_ms",
                "abs_delta_max_ms",
            ],
        )
        writer.writeheader()
        if lidar_times.size == 0:
            return
        for topic in sync_topics:
            write_sync_pairs(out_dir, lidar_rows, rows_by_topic.get(topic, []), topic)
            target_times = np.array(
                [
                    topic_time_ns(row)
                    for row in rows_by_topic.get(topic, [])
                    if topic_time_ns(row) is not None
                ],
                dtype=np.int64,
            )
            if target_times.size == 0:
                writer.writerow(
                    {
                        "reference_topic": lidar_topic,
                        "target_topic": topic,
                        "reference_count": lidar_times.size,
                    }
                )
                continue
            target_times.sort()
            deltas_ms = np.abs(nearest_deltas_ns(lidar_times, target_times)) / 1_000_000
            writer.writerow(
                {
                    "reference_topic": lidar_topic,
                    "target_topic": topic,
                    "reference_count": lidar_times.size,
                    "target_count": target_times.size,
                    "abs_delta_mean_ms": f"{deltas_ms.mean():.3f}",
                    "abs_delta_median_ms": f"{np.median(deltas_ms):.3f}",
                    "abs_delta_p95_ms": f"{np.percentile(deltas_ms, 95):.3f}",
                    "abs_delta_max_ms": f"{deltas_ms.max():.3f}",
                }
            )


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    typestore = get_typestore(Stores.ROS2_HUMBLE)
    topic_indices = defaultdict(int)
    rows = []
    rows_by_topic = defaultdict(list)

    with Path(args.mcap).open("rb") as f:
        reader = make_reader(f)
        for schema, channel, message in reader.iter_messages():
            topic = channel.topic
            header_stamp_ns, frame_id = message_header_info(
                typestore, schema.name, message.data
            )
            row = {
                "topic": topic,
                "topic_index": topic_indices[topic],
                "sequence": message.sequence,
                "schema": schema.name,
                "log_time_ns": message.log_time,
                "publish_time_ns": message.publish_time,
                "header_stamp_ns": header_stamp_ns,
                "log_time_s": seconds(message.log_time),
                "publish_time_s": seconds(message.publish_time),
                "header_stamp_s": seconds(header_stamp_ns),
                "frame_id": frame_id,
            }
            rows.append(row)
            rows_by_topic[topic].append(row)
            topic_indices[topic] += 1

    sync_topics = (
        args.sync_topic if args.sync_topic is not None else DEFAULT_SYNC_TOPICS
    )
    write_topic_csv(out_dir, rows)
    write_lidar_csv(out_dir, rows, args.lidar_topic)
    write_summary(out_dir, rows_by_topic)
    write_sync_report(out_dir, rows_by_topic, args.lidar_topic, sync_topics)

    print(f"Done: {out_dir}")
    print(f"Topics: {len(rows_by_topic)}")
    print(f"Messages: {len(rows)}")


if __name__ == "__main__":
    main()
