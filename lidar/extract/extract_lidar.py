#!/usr/bin/env python3
import argparse
from pathlib import Path

import numpy as np


DEFAULT_MCAP_PATH = "data/raw/seregus-dataset-real3-_0.mcap"
DEFAULT_OUT_DIR = "data/extracted/seregus-dataset-real3-_0"
DEFAULT_LIDAR_TOPIC = "/livox/lidar"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract LiDAR messages from an MCAP file into .npy frames."
    )
    parser.add_argument("--mcap", default=DEFAULT_MCAP_PATH, help="Input .mcap file")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help="Output directory for .npy frames")
    parser.add_argument("--topic", default=DEFAULT_LIDAR_TOPIC, help="LiDAR topic to extract")
    parser.add_argument(
        "--fields",
        choices=("xyz", "xyzi"),
        default="xyzi",
        help="Output point fields. xyzi fills missing intensity with zeros.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Stop after extracting this many frames")
    parser.add_argument("--start-index", type=int, default=0, help="First output frame index")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing frame_*.npy files instead of failing on collisions",
    )
    return parser.parse_args()


def build_typestore():
    from rosbags.typesys import Stores, get_typestore

    return get_typestore(Stores.ROS2_HUMBLE)


def ensure_schema_registered(typestore, schema) -> None:
    if schema.name in typestore.FIELDDEFS:
        return

    from rosbags.typesys import get_types_from_msg

    if schema.encoding != "ros2msg":
        raise ValueError(f"Cannot register schema {schema.name!r} with encoding {schema.encoding!r}")
    typestore.register(get_types_from_msg(schema.data.decode("utf-8"), schema.name))


def deserialize_message(typestore, message_data: bytes, typename: str):
    return typestore.deserialize_cdr(message_data, typename)


def load_pointcloud2(typestore, message_data: bytes, typename: str):
    from pypcd4 import PointCloud

    msg = deserialize_message(typestore, message_data, typename)
    return PointCloud.from_msg(msg)


def pointcloud_to_numpy(pc, fields_mode: str) -> np.ndarray:
    fields = set(pc.fields)
    if not {"x", "y", "z"}.issubset(fields):
        raise ValueError(f"Point cloud misses xyz fields. Available fields: {sorted(fields)}")

    xyz = pc.numpy(("x", "y", "z")).astype(np.float32, copy=False)
    if fields_mode == "xyz":
        return xyz

    if "intensity" in fields:
        intensity = pc.numpy(("intensity",)).astype(np.float32, copy=False)
        intensity = intensity.reshape(-1, 1)
    else:
        intensity = np.zeros((xyz.shape[0], 1), dtype=np.float32)

    return np.hstack((xyz, intensity)).astype(np.float32, copy=False)


def custom_livox_to_numpy(msg, fields_mode: str) -> np.ndarray:
    points = msg.points
    xyz = np.empty((len(points), 3), dtype=np.float32)
    intensity = np.empty((len(points), 1), dtype=np.float32)

    for i, point in enumerate(points):
        xyz[i, 0] = point.x
        xyz[i, 1] = point.y
        xyz[i, 2] = point.z
        intensity[i, 0] = point.reflectivity

    if fields_mode == "xyz":
        return xyz
    return np.hstack((xyz, intensity)).astype(np.float32, copy=False)


def message_to_numpy(typestore, schema, message_data: bytes, fields_mode: str) -> np.ndarray:
    ensure_schema_registered(typestore, schema)
    if schema.name == "sensor_msgs/msg/PointCloud2":
        pc = load_pointcloud2(typestore, message_data, schema.name)
        return pointcloud_to_numpy(pc, fields_mode)
    if schema.name == "livox_ros_driver2/msg/CustomMsg":
        msg = deserialize_message(typestore, message_data, schema.name)
        return custom_livox_to_numpy(msg, fields_mode)
    raise ValueError(f"Unsupported LiDAR schema: {schema.name}")


def main() -> None:
    from mcap.reader import make_reader

    args = parse_args()
    mcap_path = Path(args.mcap)
    out_dir = Path(args.out_dir)

    if not mcap_path.exists():
        raise SystemExit(f"MCAP file not found: {mcap_path}")

    out_dir.mkdir(parents=True, exist_ok=True)
    frame_idx = args.start_index
    extracted = 0
    skipped_empty = 0
    typestore = build_typestore()

    with mcap_path.open("rb") as f:
        reader = make_reader(f)

        for schema, channel, message in reader.iter_messages():
            if channel.topic != args.topic:
                continue

            points = message_to_numpy(typestore, schema, message.data, args.fields)
            if points.shape[0] == 0:
                skipped_empty += 1
                continue

            out_path = out_dir / f"frame_{frame_idx:06d}.npy"
            if out_path.exists() and not args.overwrite:
                raise SystemExit(f"Output already exists: {out_path}. Use --overwrite or --start-index.")

            np.save(out_path, points)
            frame_idx += 1
            extracted += 1

            if extracted % 1000 == 0:
                print(f"Extracted {extracted} frames...")
            if args.limit is not None and extracted >= args.limit:
                break

    print(f"Done. Extracted {extracted} frames to {out_dir}. Skipped empty frames: {skipped_empty}.")


if __name__ == "__main__":
    main()
