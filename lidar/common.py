import csv
import json
import os
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np


def configure_matplotlib() -> None:
    os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/matplotlib")
    os.environ.setdefault("XDG_CACHE_HOME", "/private/tmp")

    import matplotlib

    matplotlib.use("Agg")


def matplotlib_env(base: Optional[dict] = None) -> dict:
    env = dict(base or os.environ)
    env.setdefault("MPLCONFIGDIR", "/private/tmp/matplotlib")
    env.setdefault("XDG_CACHE_HOME", "/private/tmp")
    return env


PathLike = Union[str, Path]


def ensure_dir(path: PathLike) -> Path:
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def load_json(path: PathLike) -> Any:
    with Path(path).open("r") as f:
        return json.load(f)


def write_json(path: PathLike, data: Any, indent: int = 2) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(data, f, indent=indent)


def read_csv_rows(path: PathLike) -> list[dict[str, str]]:
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))


def write_csv_rows(
    path: PathLike, rows: list[dict], fieldnames: Optional[list[str]] = None
) -> None:
    if not rows and fieldnames is None:
        raise ValueError("fieldnames are required when writing an empty CSV")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = fieldnames or list(rows[0].keys())
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def frame_npy_files(
    directory: PathLike, pattern: str = "frame_*.npy", limit: Optional[int] = None
) -> list[Path]:
    files = sorted(Path(directory).glob(pattern))
    if limit is not None:
        return files[:limit]
    return files


def ensure_xyzi(
    points: np.ndarray, path: PathLike = "<array>", strict: bool = False
) -> np.ndarray:
    if points.ndim != 2 or points.shape[1] not in (3, 4):
        raise ValueError(
            f"Unexpected shape {points.shape} in {path}; expected (N,3) or (N,4)"
        )

    points = points.astype(np.float32, copy=False)
    if points.shape[1] == 4:
        return points
    if strict:
        raise ValueError(
            f"Missing intensity column in {path}; got shape {points.shape}"
        )

    intensity = np.zeros((points.shape[0], 1), dtype=np.float32)
    return np.hstack((points, intensity)).astype(np.float32, copy=False)


def load_xyzi(path: PathLike, strict: bool = False) -> np.ndarray:
    return ensure_xyzi(np.load(path), path, strict=strict)


def load_xyz(
    path: PathLike, min_z: Optional[float] = None, max_z: Optional[float] = None
) -> np.ndarray:
    points = load_xyzi(path)
    if min_z is not None:
        points = points[points[:, 2] >= min_z]
    if max_z is not None:
        points = points[points[:, 2] <= max_z]
    return points[:, :3]
