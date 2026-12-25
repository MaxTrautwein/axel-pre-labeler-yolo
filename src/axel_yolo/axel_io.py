"""Files of axel-labeler and its transform step: day folders, PCD paths, transform.json, export
manifests and label files (formats: axel-labeler `docs/label-format.md`)."""

import hashlib
import json
import os
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DAY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
SELECTED_FRAMES = "selected_frames.pcd"
FRAMES_TRANSFORM = "transform.json"
GT_SOURCE = "mergeservice.public.weighing_data"  # as written by axel-pre-labeler


class FormatError(ValueError):
    pass


@dataclass(frozen=True, order=True)
class VehicleRef:
    day: str
    vehicle_id: str

    @property
    def name(self) -> str:
        """File stem used for images, YOLO labels and metadata."""
        return f"{self.day}_{self.vehicle_id}"


def aggregate_pcd(pcd_dir: Path, v: VehicleRef) -> Path:
    return pcd_dir / v.day / f"{v.vehicle_id}.pcd"


def selected_frames_pcd(pcd_dir: Path, v: VehicleRef) -> Path:
    return pcd_dir / v.day / v.vehicle_id / SELECTED_FRAMES


def aggregate_transform(pcd_dir: Path, v: VehicleRef) -> Path:
    return pcd_dir / v.day / f"{v.vehicle_id}.transform.json"


def frames_transform(pcd_dir: Path, v: VehicleRef) -> Path:
    return pcd_dir / v.day / v.vehicle_id / FRAMES_TRANSFORM


def read_json(path: Path) -> Any | None:
    """Parsed JSON, or None if the file is missing or unreadable."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def write_json_atomic(path: Path, doc: Any) -> None:
    """Write via a `.<name>.tmp-<hex>` file in the same folder and rename it over the target
    (axel-labeler ignores such temporary files)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp-{uuid.uuid4().hex}"
    try:
        tmp.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def iter_vehicles(pcd_dir: Path, days: list[str] | None = None) -> list[VehicleRef]:
    """Vehicles in the `YYYY-MM-DD` day folders of a PCD directory: every `<uuid>.pcd` and every
    `<uuid>/` folder, sorted by day and id."""
    found: set[VehicleRef] = set()
    for day_dir in sorted(pcd_dir.iterdir()):
        if not day_dir.is_dir() or not DAY_RE.match(day_dir.name):
            continue
        if days and day_dir.name not in days:
            continue
        for entry in day_dir.iterdir():
            if entry.name.startswith("."):
                continue
            if entry.is_dir():
                found.add(VehicleRef(day_dir.name, entry.name))
            elif entry.suffix == ".pcd":
                found.add(VehicleRef(day_dir.name, entry.stem))
    return sorted(found)


def selected_frames_aligned(pcd_dir: Path, v: VehicleRef) -> bool:
    """True if `<uuid>/transform.json` has the same `matrix` as `<uuid>.transform.json`, i.e. the
    selected frames share the aggregate's coordinates (as `selected_frames_aligned` of the
    axel-labeler backend)."""
    agg = read_json(aggregate_transform(pcd_dir, v)) or {}
    frames = read_json(frames_transform(pcd_dir, v)) or {}
    return agg.get("matrix") is not None and agg.get("matrix") == frames.get("matrix")


def ground_truth(pcd_dir: Path, v: VehicleRef) -> dict | None:
    """The prelabel `ground_truth` object from `axle_space` of `<uuid>.transform.json` (else
    `<uuid>/transform.json`), as axel-pre-labeler fills it; None if there is none."""
    for path in (aggregate_transform(pcd_dir, v), frames_transform(pcd_dir, v)):
        doc = read_json(path)
        if isinstance(doc, dict) and doc.get("axle_space") is not None:
            return {
                "axle_space": str(doc["axle_space"]),
                "source": GT_SOURCE,
                "weighing_data_id": -1,
            }
    return None


# --- export (manifest version 2) and label files (version 1) ---


@dataclass(frozen=True)
class ExportItem:
    vehicle: VehicleRef
    review_status: str
    labels: Path  # label file inside the export folder


def read_manifest(export_dir: Path) -> dict:
    doc = read_json(export_dir / "manifest.json")
    if not isinstance(doc, dict):
        raise FormatError(f"{export_dir / 'manifest.json'} is missing or not JSON")
    if doc.get("format") != "axel-labels-export":
        raise FormatError(f"not an axel-labels-export manifest: format={doc.get('format')!r}")
    if doc.get("format_version") != 2:
        raise FormatError(
            f"unsupported manifest format_version {doc.get('format_version')!r} (expected 2)"
        )
    return doc


def aggregate_items(export_dir: Path, manifest: dict, statuses: list[str]) -> list[ExportItem]:
    """Aggregate items (not single frames) with one of the review statuses. The label path is taken
    inside `export_dir` (`labels/<day>/<uuid>.axles.json`), not the host path of the manifest."""
    out = []
    for item in manifest.get("items", []):
        if item.get("frame_index") is not None or item.get("review_status") not in statuses:
            continue
        v = VehicleRef(item["day"], item["vehicle_id"])
        out.append(
            ExportItem(
                vehicle=v,
                review_status=item["review_status"],
                labels=export_dir / "labels" / v.day / f"{v.vehicle_id}.axles.json",
            )
        )
    return out


def read_label_file(path: Path) -> dict:
    doc = read_json(path)
    if not isinstance(doc, dict):
        raise FormatError(f"{path} is missing or not JSON")
    if doc.get("format") != "axel-labels" or doc.get("format_version") != 1:
        raise FormatError(
            f"{path}: unsupported format {doc.get('format')!r} v{doc.get('format_version')!r}"
        )
    if not isinstance(doc.get("axles"), list):
        raise FormatError(f"{path}: no axles list")
    return doc
