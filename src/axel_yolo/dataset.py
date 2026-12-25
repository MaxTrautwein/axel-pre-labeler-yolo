"""axel-labeler export -> Ultralytics YOLO instance segmentation dataset.

One image per vehicle, rendered from `<pcd_dir>/<day>/<uuid>/selected_frames.pcd`, labelled with
the axles of the vehicle's aggregate label file (selected_frames.pcd shares its coordinates).
"""

import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from axel_yolo import CLASS_NAMES, __version__
from axel_yolo.axel_io import (
    ExportItem,
    FormatError,
    aggregate_items,
    read_label_file,
    read_manifest,
    write_json_atomic,
)
from axel_yolo.geometry import PixelFrame, circle_polygon
from axel_yolo.meta import SkipError, render_vehicle, save_png
from axel_yolo.render import RenderParams

POLYGON_VERTICES = 64


def is_val(name: str, val_fraction: float, seed: str = "") -> bool:
    """Deterministic train/val split by vehicle."""
    h = int.from_bytes(hashlib.sha256(f"{seed}{name}".encode()).digest()[:8], "big")
    return h / 2**64 < val_fraction


def axle_lines(axles: list[dict], frame: PixelFrame) -> list[str]:
    """YOLO segmentation lines (`class x1 y1 ... xn yn`, normalised) for label-file axles."""
    lines = []
    for a in axles:
        cls = CLASS_NAMES.index(a["type"])
        poly = circle_polygon(frame, a["y"], a["z"], a["radius"], POLYGON_VERTICES)
        if len(poly) < 3:
            continue  # outside the image
        norm = poly / np.array([frame.width, frame.height])
        norm = np.clip(norm, 0.0, 1.0)
        coords = " ".join(f"{c:.6f}" for c in norm.ravel())
        lines.append(f"{cls} {coords}")
    return lines


@dataclass(frozen=True)
class Job:
    item: ExportItem
    pcd_dir: Path
    out: Path
    split: str
    params: RenderParams
    allow_other_transform: bool


def _process(job: Job) -> dict:
    v = job.item.vehicle
    base = {"day": v.day, "vehicle_id": v.vehicle_id}
    try:
        try:
            label = read_label_file(job.item.labels)
        except FormatError as e:
            raise SkipError("invalid_label", str(e)) from e
        rendered, meta = render_vehicle(job.pcd_dir, v, job.params, job.allow_other_transform)
    except SkipError as e:
        return {**base, "skipped": e.reason, "message": str(e)}
    lines = axle_lines(label["axles"], rendered.frame)
    save_png(rendered.image, job.out / "images" / job.split / f"{v.name}.png")
    (job.out / "labels" / job.split).mkdir(parents=True, exist_ok=True)
    (job.out / "labels" / job.split / f"{v.name}.txt").write_text(
        "".join(f"{line}\n" for line in lines)
    )
    meta.save(job.out / "meta" / f"{v.name}.json")
    return {
        **base,
        "split": job.split,
        "image": f"images/{job.split}/{v.name}.png",
        "axles": len(label["axles"]),
        "instances": len(lines),
        "size": [meta.width, meta.height],
    }


def data_yaml(out: Path) -> str:
    names = "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASS_NAMES))
    path = json.dumps(str(out.resolve()))
    return f"path: {path}\ntrain: images/train\nval: images/val\nnames:\n{names}"


def build_dataset(
    export_dir: Path,
    out: Path,
    pcd_dir: Path | None = None,
    statuses: list[str] | None = None,
    val_fraction: float = 0.2,
    seed: str = "",
    params: RenderParams | None = None,
    allow_other_transform: bool = False,
    jobs: int | None = None,
    progress=None,
) -> dict:
    """Build the dataset in `out` and return the report (also written to `out/report.json`)."""
    params = params or RenderParams()
    statuses = statuses or ["ok"]
    manifest = read_manifest(export_dir)
    pcd_dir = pcd_dir or Path(manifest["roots"]["pcd"])
    items = aggregate_items(export_dir, manifest, statuses)
    work = [
        Job(
            item=it,
            pcd_dir=pcd_dir,
            out=out,
            split="val" if is_val(it.vehicle.name, val_fraction, seed) else "train",
            params=params,
            allow_other_transform=allow_other_transform,
        )
        for it in items
    ]
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    results = []
    jobs = jobs or len(os.sched_getaffinity(0))
    if jobs <= 1:
        for i, j in enumerate(work):
            results.append(_process(j))
            if progress:
                progress(i + 1, len(work), results[-1])
    else:
        with ProcessPoolExecutor(jobs) as pool:
            for i, r in enumerate(pool.map(_process, work, chunksize=4)):
                results.append(r)
                if progress:
                    progress(i + 1, len(work), r)
    (out / "data.yaml").write_text(data_yaml(out))
    done = [r for r in results if "skipped" not in r]
    skipped = [r for r in results if "skipped" in r]
    report = {
        "created_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tool": {"name": "axel-yolo", "version": __version__},
        "export": str(export_dir.resolve()),
        "pcd_dir": str(pcd_dir),
        "review_status": statuses,
        "params": params.to_dict(),
        "classes": list(CLASS_NAMES),
        "counts": {
            "items": len(results),
            "images": len(done),
            "train": sum(r["split"] == "train" for r in done),
            "val": sum(r["split"] == "val" for r in done),
            "instances": sum(r["instances"] for r in done),
            "skipped": len(skipped),
        },
        "images": done,
        "skipped": skipped,
    }
    write_json_atomic(out / "report.json", report)
    return report
