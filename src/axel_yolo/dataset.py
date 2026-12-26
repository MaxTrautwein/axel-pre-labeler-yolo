"""axel-labeler export -> Ultralytics YOLO instance segmentation dataset.

One image per vehicle, rendered from its point source (`<pcd_dir>/<day>/<uuid>/selected_frames.pcd`,
or the aggregate `<pcd_dir>/<day>/<uuid>.pcd`), labelled with the axles of the vehicle's aggregate
label file (selected_frames.pcd shares its coordinates).

With `variants`, every vehicle is rendered once per variant (point source x colour mode) into
`<out>/<points>-<color>/`, each a dataset of its own. A vehicle that fails in one variant is left
out of all of them, so the variants hold the same vehicles with the same train/val split.
"""

import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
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
from axel_yolo.meta import SkipError, Source, load_source, render_source, save_png
from axel_yolo.render import COLORS, POINTS, RenderParams

POLYGON_VERTICES = 64


def is_val(name: str, val_fraction: float, seed: str = "") -> bool:
    """Deterministic train/val split by vehicle."""
    h = int.from_bytes(hashlib.sha256(f"{seed}{name}".encode()).digest()[:8], "big")
    return h / 2**64 < val_fraction


def parse_variants(specs: list[str]) -> list[tuple[str, str]]:
    """`all` and/or `<points>:<color>` -> (points, color) pairs, without repeats."""
    out = []
    for spec in specs:
        if spec == "all":
            out += [(p, c) for p in POINTS for c in COLORS]
            continue
        p, sep, c = spec.partition(":")
        if not sep or p not in POINTS or c not in COLORS:
            raise ValueError(
                f"variant {spec!r}: expected 'all' or <points>:<color> with points in "
                f"{', '.join(POINTS)} and color in {', '.join(COLORS)}"
            )
        out.append((p, c))
    return list(dict.fromkeys(out))


def variant_params(base: RenderParams, variants: list[tuple[str, str]]) -> list[RenderParams]:
    return [replace(base, points=p, color=c) for p, c in variants]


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
    split: str
    outs: tuple[tuple[Path, RenderParams], ...]  # (dataset folder, params) per variant
    allow_other_transform: bool


def _process(job: Job) -> dict:
    v = job.item.vehicle
    base = {"day": v.day, "vehicle_id": v.vehicle_id}
    variant = None
    try:
        try:
            label = read_label_file(job.item.labels)
        except FormatError as e:
            raise SkipError("invalid_label", str(e)) from e
        sources: dict[str, Source] = {}  # each PCD is read once
        rendered = []
        for out, params in job.outs:
            variant = params.variant
            if params.points not in sources:
                sources[params.points] = load_source(
                    job.pcd_dir, v, params.points, job.allow_other_transform
                )
            rendered.append((out, *render_source(job.pcd_dir, v, sources[params.points], params)))
    except SkipError as e:
        info = {**base, "skipped": e.reason, "message": str(e)}
        if len(job.outs) > 1 and variant:
            info["variant"] = variant
        return info
    images = []
    for out, r, meta in rendered:
        lines = axle_lines(label["axles"], r.frame)
        save_png(r.image, out / "images" / job.split / f"{v.name}.png")
        (out / "labels" / job.split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / job.split / f"{v.name}.txt").write_text(
            "".join(f"{line}\n" for line in lines)
        )
        meta.save(out / "meta" / f"{v.name}.json")
        images.append(
            {
                "image": f"images/{job.split}/{v.name}.png",
                "instances": len(lines),
                "size": [meta.width, meta.height],
            }
        )
    return {**base, "split": job.split, "axles": len(label["axles"]), "variants": images}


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
    variants: list[tuple[str, str]] | None = None,
) -> dict:
    """Build the dataset in `out` (with `variants`: one per variant in `out/<points>-<color>`) and
    return the report (also written to `out/report.json`)."""
    params = params or RenderParams()
    statuses = statuses or ["ok"]
    manifest = read_manifest(export_dir)
    pcd_dir = pcd_dir or Path(manifest["roots"]["pcd"])
    items = aggregate_items(export_dir, manifest, statuses)
    if variants:
        outs = tuple((out / p.variant, p) for p in variant_params(params, variants))
    else:
        outs = ((out, params),)
    work = [
        Job(
            item=it,
            pcd_dir=pcd_dir,
            split="val" if is_val(it.vehicle.name, val_fraction, seed) else "train",
            outs=outs,
            allow_other_transform=allow_other_transform,
        )
        for it in items
    ]
    for dest, _ in outs:
        for split in ("train", "val"):
            (dest / "images" / split).mkdir(parents=True, exist_ok=True)
            (dest / "labels" / split).mkdir(parents=True, exist_ok=True)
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
    done = [r for r in results if "skipped" not in r]
    skipped = [r for r in results if "skipped" in r]
    head = {
        "created_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tool": {"name": "axel-yolo", "version": __version__},
        "export": str(export_dir.resolve()),
        "pcd_dir": str(pcd_dir),
        "review_status": statuses,
    }
    report = {}
    for k, (dest, p) in enumerate(outs):
        images = [
            {
                "day": r["day"],
                "vehicle_id": r["vehicle_id"],
                "split": r["split"],
                "axles": r["axles"],
                **r["variants"][k],
            }
            for r in done
        ]
        report = {
            **head,
            "params": p.to_dict(),
            "classes": list(CLASS_NAMES),
            "counts": {
                "items": len(results),
                "images": len(images),
                "train": sum(r["split"] == "train" for r in images),
                "val": sum(r["split"] == "val" for r in images),
                "instances": sum(r["instances"] for r in images),
                "skipped": len(skipped),
            },
            "images": images,
            "skipped": skipped,
        }
        (dest / "data.yaml").write_text(data_yaml(dest))
        write_json_atomic(dest / "report.json", report)
    if variants:
        report = {
            **head,
            "variants": [p.variant for _, p in outs],
            "params": params.to_dict(),
            "counts": {
                "items": len(results),
                "vehicles": len(done),
                "train": sum(r["split"] == "train" for r in done),
                "val": sum(r["split"] == "val" for r in done),
                "skipped": len(skipped),
            },
            "vehicles": [
                {"day": r["day"], "vehicle_id": r["vehicle_id"], "split": r["split"]} for r in done
            ],
            "skipped": skipped,
        }
        write_json_atomic(out / "report.json", report)
    return report
