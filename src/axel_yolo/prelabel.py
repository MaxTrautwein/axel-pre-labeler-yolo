"""Model output -> axel-labeler prelabel (`axel-prelabel` v1, `docs/prelabel-format.md`).

The prelabel is written for the vehicle's aggregate (`<prelabel_dir>/<day>/<uuid>.prelabel.json`):
the image was rendered from selected_frames.pcd, which shares the aggregate's coordinates.
"""

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from axel_yolo import CLASS_NAMES, __version__
from axel_yolo.axel_io import (
    VehicleRef,
    aggregate_pcd,
    ground_truth,
    sha256,
    write_json_atomic,
)
from axel_yolo.geometry import PixelFrame, fit_circle

TOOL_NAME = "axel-yolo"


@dataclass(frozen=True)
class Detection:
    cls: int
    conf: float
    polygon: np.ndarray  # (n, 2) mask outline in image pixels


def parse_yolo_txt(path: Path, width: int, height: int) -> list[Detection]:
    """Ultralytics segmentation predictions saved with `save_txt=True` (`save_conf=True` appends the
    confidence; without it, conf is 1). Coordinates are normalised to the image size."""
    out = []
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 7:
            continue
        cls = int(float(parts[0]))
        values = [float(p) for p in parts[1:]]
        conf = 1.0
        if len(values) % 2 == 1:
            conf = values.pop()
        poly = np.array(values, dtype=np.float64).reshape(-1, 2) * np.array([width, height])
        out.append(Detection(cls, conf, poly))
    return out


def detections_to_axles(
    detections: list[Detection], frame: PixelFrame, min_conf: float = 0.0
) -> list[dict]:
    """Prelabel axles, front to back. Each mask outline becomes a circle in metres."""
    axles = []
    for d in detections:
        if d.conf < min_conf or not 0 <= d.cls < len(CLASS_NAMES) or len(d.polygon) == 0:
            continue
        y, z = frame.to_world(d.polygon[:, 0], d.polygon[:, 1])
        c = fit_circle(np.column_stack([y, z]))
        if c is None:
            continue
        y0, z0, r = round(c.y, 4), round(c.z, 4), round(c.radius, 4)
        if z0 <= 0 or r <= 0:
            continue
        axles.append(
            {
                "type": CLASS_NAMES[d.cls],
                "y": y0,
                "z": z0,
                "radius": r,
                "x_min": None,  # the labeler fits the depth on the points
                "x_max": None,
                "score": round(float(d.conf), 4),
            }
        )
    axles.sort(key=lambda a: a["y"], reverse=True)
    return axles


def build_prelabel(pcd_dir: Path, v: VehicleRef, axles: list[dict], tool_meta: dict) -> dict:
    agg = aggregate_pcd(pcd_dir, v)
    return {
        "format": "axel-prelabel",
        "format_version": 1,
        "vehicle_id": v.vehicle_id,
        "frame_index": None,
        "pcd": {"file": agg.name, "sha256": sha256(agg) if agg.is_file() else None},
        "tool": {"name": TOOL_NAME, "version": __version__},
        "created_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "ground_truth": ground_truth(pcd_dir, v),
        "ground_truth_incorrect": None,
        "depends_on_ground_truth": {"axle": False, "lift_axle": False},
        "axles": axles,
        "tool_meta": tool_meta,
    }


def prelabel_path(prelabel_dir: Path, v: VehicleRef) -> Path:
    return prelabel_dir / v.day / f"{v.vehicle_id}.prelabel.json"


def write_prelabel(prelabel_dir: Path, v: VehicleRef, doc: dict) -> Path:
    path = prelabel_path(prelabel_dir, v)
    write_json_atomic(path, doc)
    return path
