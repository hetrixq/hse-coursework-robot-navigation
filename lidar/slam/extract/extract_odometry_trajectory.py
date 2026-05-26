#!/usr/bin/env python3
import argparse
import csv
import math
from pathlib import Path

from mcap.reader import make_reader
from rosbags.typesys import Stores, get_typestore


DEFAULT_MCAP = "data/raw/livox-2026-03-26-run2_0.mcap"
DEFAULT_TOPIC = "/fastlio2/lio_odom"
DEFAULT_OUT = "data/slam/livox-2026-03-26-run2_0/reference/fastlio2_lio_odom.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract nav_msgs/Odometry trajectory from MCAP."
    )
    parser.add_argument("--mcap", default=DEFAULT_MCAP)
    parser.add_argument("--topic", default=DEFAULT_TOPIC)
    parser.add_argument("--out", default=DEFAULT_OUT)
    return parser.parse_args()


def stamp_to_ns(stamp) -> int:
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def yaw_from_quaternion(q) -> float:
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


def main() -> None:
    args = parse_args()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    typestore = get_typestore(Stores.ROS2_HUMBLE)
    rows = []

    with Path(args.mcap).open("rb") as f:
        reader = make_reader(f)
        for _, channel, message in reader.iter_messages():
            if channel.topic != args.topic:
                continue
            msg = typestore.deserialize_cdr(message.data, "nav_msgs/msg/Odometry")
            position = msg.pose.pose.position
            orientation = msg.pose.pose.orientation
            stamp_ns = stamp_to_ns(msg.header.stamp)
            rows.append(
                {
                    "index": len(rows),
                    "timestamp_ns": stamp_ns,
                    "timestamp_s": f"{stamp_ns / 1_000_000_000:.9f}",
                    "log_time_ns": message.log_time,
                    "publish_time_ns": message.publish_time,
                    "frame_id": msg.header.frame_id,
                    "child_frame_id": msg.child_frame_id,
                    "x": position.x,
                    "y": position.y,
                    "z": position.z,
                    "yaw_rad": yaw_from_quaternion(orientation),
                }
            )

    if not rows:
        raise SystemExit(f"No odometry messages found on topic: {args.topic}")

    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Done: {out_path}")
    print(f"Messages: {len(rows)}")


if __name__ == "__main__":
    main()
