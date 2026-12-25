"""Synthetic axel-labeler data: a PCD folder with one day, an export with one label file."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest
from pypcd4 import PointCloud

FIXTURES = Path(__file__).parent / "fixtures"
DAY = "2000-01-01"
VID = "11111111-2222-3333-4444-555555555555"
MATRIX = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]


def example_label() -> dict:
    return json.loads((FIXTURES / "example.axles.json").read_text())


def synthetic_points(axles: list[dict], seed: int = 0) -> np.ndarray:
    """Label-frame points [x, y, z, refl]: a chassis, a box body and a ring per wheel."""
    rng = np.random.default_rng(seed)
    parts = []
    n = 4000
    parts.append(  # chassis
        np.column_stack(
            [
                rng.uniform(-2.0, -1.6, n),
                rng.uniform(2.8, 10.2, n),
                rng.uniform(0.95, 1.15, n),
                rng.gamma(2.0, 10.0, n),
            ]
        )
    )
    parts.append(  # body side
        np.column_stack(
            [
                rng.uniform(-2.0, -1.9, n),
                rng.uniform(2.8, 8.0, n),
                rng.uniform(1.2, 3.8, n),
                rng.gamma(2.0, 20.0, n),
            ]
        )
    )
    for a in axles:
        m = 1500
        t = rng.uniform(0, 2 * np.pi, m)
        r = a["radius"] * np.sqrt(rng.uniform(0.6, 1.0, m))
        parts.append(
            np.column_stack(
                [
                    rng.uniform(-2.0, -1.6, m),
                    a["y"] + r * np.cos(t),
                    a["z"] + r * np.sin(t),
                    np.where(rng.uniform(size=m) < 0.05, 3000.0, rng.gamma(2.0, 5.0, m)),
                ]
            )
        )
    return np.vstack(parts).astype(np.float32)


def write_pcd(path: Path, label_points: np.ndarray, frame_index: bool = False) -> None:
    """Write label-frame points as a PCD in the transform step's axes (pcd x = y, pcd y = -x)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    x, y, z, refl = label_points.T
    cols = [y, -x, z, refl]
    fields = ["x", "y", "z", "reflectivity"]
    types = [np.float32] * 4
    if frame_index:
        cols.append((np.arange(len(x)) % 3 + 1001).astype(np.uint32))
        fields.append("frame_index")
        types.append(np.uint32)
    PointCloud.from_points(list(cols), fields, types).save(path)


@pytest.fixture
def data(tmp_path: Path) -> dict:
    label = example_label()
    label["vehicle_id"] = VID
    label["pcd"]["file"] = f"{DAY}/{VID}.pcd"
    points = synthetic_points(label["axles"])

    pcd_dir = tmp_path / "pcd"
    day = pcd_dir / DAY
    write_pcd(day / f"{VID}.pcd", points)
    write_pcd(day / VID / "selected_frames.pcd", points, frame_index=True)
    (day / f"{VID}.transform.json").write_text(
        json.dumps({"matrix": MATRIX, "axle_space": "0;411;133", "vehicle_class": "LKW"})
    )
    (day / VID / "transform.json").write_text(json.dumps({"matrix": MATRIX}))
    # a vehicle without selected frames
    write_pcd(day / "no-sf.pcd", points[:100])

    export = tmp_path / "export" / "20000101-120000"
    (export / "labels" / DAY).mkdir(parents=True)
    (export / "labels" / DAY / f"{VID}.axles.json").write_text(json.dumps(label))
    (export / "labels" / DAY / "no-sf.axles.json").write_text(
        json.dumps({**label, "vehicle_id": "no-sf", "axles": []})
    )
    items = [
        {
            "vehicle_id": VID,
            "frame_index": None,
            "selected": None,
            "day": DAY,
            "pcd": f"/host/pcd/{DAY}/{VID}.pcd",
            "labels": f"/host/export/labels/{DAY}/{VID}.axles.json",
            "review_status": "ok",
            "axle_count": 3,
            "lift_axle_count": 1,
            "reviewed_at": None,
        },
        {
            "vehicle_id": VID,
            "frame_index": 1001,
            "selected": True,
            "day": DAY,
            "pcd": f"/host/pcd/{DAY}/{VID}/frame_1001.pcd",
            "labels": "x",
            "review_status": "ok",
            "axle_count": 3,
            "lift_axle_count": 1,
            "reviewed_at": None,
        },
        {
            "vehicle_id": "no-sf",
            "frame_index": None,
            "selected": None,
            "day": DAY,
            "pcd": f"/host/pcd/{DAY}/no-sf.pcd",
            "labels": "x",
            "review_status": "ok",
            "axle_count": 0,
            "lift_axle_count": 0,
            "reviewed_at": None,
        },
        {
            "vehicle_id": "bad",
            "frame_index": None,
            "selected": None,
            "day": DAY,
            "pcd": f"/host/pcd/{DAY}/bad.pcd",
            "labels": "x",
            "review_status": "bad_data",
            "axle_count": 0,
            "lift_axle_count": 0,
            "reviewed_at": None,
        },
    ]
    (export / "manifest.json").write_text(
        json.dumps(
            {
                "format": "axel-labels-export",
                "format_version": 2,
                "created_at": "2000-01-01T12:00:00Z",
                "labeler_version": "0.1.0",
                "filter": {"review_status": ["ok", "bad_data"]},
                "roots": {"pcd": "/host/pcd", "export": "/host/export"},
                "count": len(items),
                "items": items,
                "skipped": [],
            }
        )
    )
    return {
        "pcd_dir": pcd_dir,
        "export": export,
        "label": copy.deepcopy(label),
        "points": points,
        "tmp": tmp_path,
    }
