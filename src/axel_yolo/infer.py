"""Inference side: render vehicles without labels, and turn predictions into prelabels.

- `render_dir`: PCD directory -> images + metadata (label-free converter; run YOLO anywhere).
- `predictions_to_prelabels`: those images' YOLO txt predictions -> prelabels.
- `predict`: both in one, with an Ultralytics model (needs the `yolo` extra).
"""

import os
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from axel_yolo import __version__
from axel_yolo.axel_io import VehicleRef, iter_vehicles, write_json_atomic
from axel_yolo.meta import ImageMeta, SkipError, render_vehicle, save_png
from axel_yolo.prelabel import (
    MAX_OVERLAP,
    Detection,
    build_prelabel,
    detections_to_axles,
    parse_yolo_txt,
    prelabel_path,
    write_prelabel,
)
from axel_yolo.render import RenderParams


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _tool_meta(meta: ImageMeta, raw: int, **extra) -> dict:
    return {
        "source": meta.source.rsplit("/", 1)[-1],
        "source_sha256": meta.source_sha256,
        "points": meta.points,
        "color": meta.color,
        "px_per_m": meta.px_per_m,
        "image": {"width": meta.width, "height": meta.height},
        "detections": raw,
        **extra,
    }


# --- render ---


@dataclass(frozen=True)
class _RenderJob:
    vehicle: VehicleRef
    pcd_dir: Path
    out: Path
    params: RenderParams
    allow_other_transform: bool


def _render_one(job: _RenderJob) -> dict:
    v = job.vehicle
    base = {"day": v.day, "vehicle_id": v.vehicle_id}
    try:
        r, meta = render_vehicle(job.pcd_dir, v, job.params, job.allow_other_transform)
    except SkipError as e:
        return {**base, "skipped": e.reason, "message": str(e)}
    save_png(r.image, job.out / f"{v.name}.png")
    meta.save(job.out / f"{v.name}.json")
    return {**base, "image": f"{v.name}.png", "size": [meta.width, meta.height]}


def render_dir(
    pcd_dir: Path,
    out: Path,
    days: list[str] | None = None,
    params: RenderParams | None = None,
    allow_other_transform: bool = False,
    skip_done: bool = False,
    jobs: int | None = None,
    progress=None,
) -> dict:
    params = params or RenderParams()
    out.mkdir(parents=True, exist_ok=True)
    vehicles = iter_vehicles(pcd_dir, days)
    if skip_done:
        vehicles = [v for v in vehicles if not (out / f"{v.name}.json").exists()]
    work = [_RenderJob(v, pcd_dir, out, params, allow_other_transform) for v in vehicles]
    results = []
    jobs = jobs or len(os.sched_getaffinity(0))
    if jobs <= 1:
        it = map(_render_one, work)
        for i, r in enumerate(it):
            results.append(r)
            if progress:
                progress(i + 1, len(work), r)
    else:
        with ProcessPoolExecutor(jobs) as pool:
            for i, r in enumerate(pool.map(_render_one, work, chunksize=4)):
                results.append(r)
                if progress:
                    progress(i + 1, len(work), r)
    done = [r for r in results if "skipped" not in r]
    skipped = [r for r in results if "skipped" in r]
    report = {
        "created_at": _now(),
        "tool": {"name": "axel-yolo", "version": __version__},
        "pcd_dir": str(pcd_dir),
        "params": params.to_dict(),
        "counts": {"vehicles": len(results), "images": len(done), "skipped": len(skipped)},
        "images": done,
        "skipped": skipped,
    }
    write_json_atomic(out / "report.json", report)
    return report


# --- YOLO txt predictions -> prelabels ---


def iter_metas(renders: Path) -> list[tuple[Path, ImageMeta]]:
    out = []
    for path in sorted(renders.glob("*.json")):
        try:
            meta = ImageMeta.load(path)
        except ValueError:
            continue  # report.json and other files
        out.append((path, meta))
    return out


def predictions_to_prelabels(
    renders: Path,
    predictions: Path,
    pcd_dir: Path,
    prelabel_dir: Path,
    min_conf: float = 0.25,
    max_overlap: float = MAX_OVERLAP,
    skip_done: bool = False,
    progress=None,
) -> dict:
    """For every rendered image, read `<predictions>/<name>.txt` (none = nothing detected) and
    write the vehicle's prelabel."""
    written, skipped = [], []
    metas = iter_metas(renders)
    for i, (path, meta) in enumerate(metas):
        v = meta.vehicle
        if skip_done and prelabel_path(prelabel_dir, v).exists():
            skipped.append({"day": v.day, "vehicle_id": v.vehicle_id, "skipped": "done"})
            continue
        txt = predictions / f"{path.stem}.txt"
        dets = parse_yolo_txt(txt, meta.width, meta.height) if txt.exists() else []
        axles = detections_to_axles(dets, meta.frame, min_conf, max_overlap)
        tool_meta = _tool_meta(
            meta, len(dets), conf=min_conf, max_overlap=max_overlap, predictions=txt.name
        )
        doc = build_prelabel(pcd_dir, v, axles, tool_meta)
        out = write_prelabel(prelabel_dir, v, doc)
        written.append({"day": v.day, "vehicle_id": v.vehicle_id, "axles": len(axles)})
        if progress:
            progress(i + 1, len(metas), {"file": str(out)})
    return {"written": written, "skipped": skipped}


# --- all in one with Ultralytics ---


@contextmanager
def _as_library():
    """Ultralytics takes a program whose argv[0] ends with "yolo" and whose arguments contain
    "predict" for its own CLI: it then saves files and returns None. `axel-yolo predict` matches."""
    import ultralytics.engine.model as um

    saved = um.ARGV
    um.ARGV = ["axel_yolo.infer"]
    try:
        yield
    finally:
        um.ARGV = saved


def predict(
    weights: Path,
    pcd_dir: Path,
    prelabel_dir: Path,
    days: list[str] | None = None,
    min_conf: float = 0.25,
    max_overlap: float = MAX_OVERLAP,
    imgsz: int = 1280,
    device: str | None = None,
    params: RenderParams | None = None,
    allow_other_transform: bool = False,
    skip_done: bool = False,
    save_renders: Path | None = None,
    progress=None,
) -> dict:
    try:
        from ultralytics import YOLO
    except ImportError as e:  # pragma: no cover - depends on the extra
        raise SystemExit("predict needs Ultralytics: install with `uv sync --extra yolo`") from e
    params = params or RenderParams()
    model = YOLO(str(weights))
    vehicles = iter_vehicles(pcd_dir, days)
    written, skipped = [], []
    for i, v in enumerate(vehicles):
        base = {"day": v.day, "vehicle_id": v.vehicle_id}
        if skip_done and prelabel_path(prelabel_dir, v).exists():
            skipped.append({**base, "skipped": "done"})
            continue
        try:
            r, meta = render_vehicle(pcd_dir, v, params, allow_other_transform)
        except SkipError as e:
            skipped.append({**base, "skipped": e.reason, "message": str(e)})
            continue
        if save_renders:
            save_png(r.image, save_renders / f"{v.name}.png")
            meta.save(save_renders / f"{v.name}.json")
        bgr = r.image[:, :, ::-1].copy()  # Ultralytics takes numpy images as BGR
        with _as_library():
            res = model.predict(
                source=bgr,
                conf=min_conf,
                imgsz=imgsz,
                device=device,
                retina_masks=True,
                verbose=False,
            )[0]
        dets = []
        if res.masks is not None and res.boxes is not None:
            for poly, cls, conf in zip(
                res.masks.xy, res.boxes.cls.tolist(), res.boxes.conf.tolist(), strict=True
            ):
                dets.append(Detection(int(cls), float(conf), poly))
        axles = detections_to_axles(dets, meta.frame, min_conf, max_overlap)
        tool_meta = _tool_meta(
            meta,
            len(dets),
            conf=min_conf,
            max_overlap=max_overlap,
            weights=weights.name,
            imgsz=imgsz,
        )
        doc = build_prelabel(pcd_dir, v, axles, tool_meta)
        write_prelabel(prelabel_dir, v, doc)
        written.append({**base, "axles": len(axles)})
        if progress:
            progress(i + 1, len(vehicles), written[-1])
    return {"written": written, "skipped": skipped}
