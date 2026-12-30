"""Comparison sheets of the image variants, to judge them by eye.

Per vehicle of an export:

- `<name>.png`: every variant's image, stacked, with the labelled axle circles drawn on.
- `<name>.axles.png`: close-ups of each labelled axle (rows) in every variant (columns), enlarged
  without smoothing and with nothing drawn on them, so the wheel's shape can be compared.
"""

import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from axel_yolo import __version__
from axel_yolo.axel_io import (
    FormatError,
    aggregate_items,
    read_label_file,
    read_manifest,
    write_json_atomic,
)
from axel_yolo.dataset import parse_variants, variant_params
from axel_yolo.geometry import PixelFrame
from axel_yolo.meta import SkipError, Source, load_source, render_source, save_png
from axel_yolo.render import BACKGROUND, DEPTH_BEYOND, Rendered, RenderParams, depth_lut

AXLE_COLOURS = {"axle": (255, 255, 255), "lift_axle": (196, 163, 255)}
BAR = (28, 32, 38)
TEXT = (220, 224, 230)
CROP_RADII = 1.5  # half the close-up's side, in axle radii
CROP_SCALE = 3  # enlargement of the close-ups
BAR_H = 22
ROW_LABEL_W = 150


def _font(size: int = 14) -> ImageFont.ImageFont:
    return ImageFont.load_default(size=size)


def describe(p: RenderParams, r: Rendered) -> str:
    if p.color == "reflectivity":
        return f"{p.variant}   log reflectivity {r.refl_lo:.0f}..{r.refl_hi:.0f}"
    near, far = p.depth_window
    ref = f"±{p.depth_ref_half_width:g} m along y" if p.depth_ref_half_width > 0 else "vehicle"
    return (
        f"{p.variant}   depth {near * 100:+.0f}..{far * 100:.0f} cm behind the near side "
        f"(p{p.depth_ref_pct:g} over {ref}; vehicle x = {r.depth_ref:.3f} m), "
        f"beyond: {p.depth_beyond}"
    )


def _bar(width: int, text: str, height: int = BAR_H) -> Image.Image:
    img = Image.new("RGB", (width, height), BAR)
    ImageDraw.Draw(img).text((6, (height - 14) // 2), text, fill=TEXT, font=_font())
    return img


def _stack(parts: list[Image.Image]) -> Image.Image:
    width = max(p.width for p in parts)
    out = Image.new("RGB", (width, sum(p.height for p in parts)), BACKGROUND)
    y = 0
    for p in parts:
        out.paste(p, (0, y))
        y += p.height
    return out


def _with_axles(r: Rendered, axles: list[dict]) -> Image.Image:
    img = Image.fromarray(r.image, "RGB")
    draw = ImageDraw.Draw(img)
    for a in axles:
        u, v = r.frame.to_px(a["y"], a["z"])
        rr = a["radius"] * r.frame.px_per_m
        colour = AXLE_COLOURS.get(a["type"], AXLE_COLOURS["axle"])
        draw.ellipse([u - rr, v - rr, u + rr, v + rr], outline=colour, width=1)
    return img


def crop_axle(image: np.ndarray, frame: PixelFrame, a: dict) -> np.ndarray:
    """Square close-up of ±CROP_RADII radii around an axle, padded with the background."""
    size = 2 * math.ceil(CROP_RADII * a["radius"] * frame.px_per_m)
    u, v = frame.to_px(a["y"], a["z"])
    u0, v0 = round(float(u) - size / 2), round(float(v) - size / 2)
    out = np.empty((size, size, 3), np.uint8)
    out[:] = BACKGROUND
    su0, sv0 = max(0, u0), max(0, v0)
    su1, sv1 = min(frame.width, u0 + size), min(frame.height, v0 + size)
    if su1 > su0 and sv1 > sv0:
        out[sv0 - v0 : sv1 - v0, su0 - u0 : su1 - u0] = image[sv0:sv1, su0:su1]
    return out


def depth_legend(p: RenderParams, width: int) -> Image.Image:
    """Colour bar of the depth window, near side on the left, with ticks every 5 or 10 cm."""
    near, far = p.depth_window
    lut = depth_lut()[:0:-1]  # the window only, near end first
    left, bar_w, bar_h = 6, min(width - 200, 900), 16
    img = Image.new("RGB", (width, 44), BAR)
    draw = ImageDraw.Draw(img)
    xs = np.linspace(0, len(lut) - 1, bar_w).round().astype(int)
    strip = np.repeat(lut[xs][None, :, :], bar_h, axis=0)
    img.paste(Image.fromarray(strip, "RGB"), (left, 4))
    step = 5 if far - near <= 0.3 else 10  # cm
    for cm in range(math.ceil(near * 100 / step) * step, math.floor(far * 100) + 1, step):
        x = left + (cm / 100 - near) / (far - near) * (bar_w - 1)
        draw.line([x, 4 + bar_h, x, 4 + bar_h + 4], fill=TEXT)
        draw.text((x - 8, 4 + bar_h + 6), f"{cm}", fill=TEXT, font=_font(11))
    sx = left + bar_w + 16
    draw.rectangle([sx, 4, sx + 16, 4 + bar_h], fill=DEPTH_BEYOND)
    draw.text(
        (sx + 22, 4),
        f"deeper (beyond {far * 100:.0f} cm; {p.depth_beyond})   ticks: cm behind the near side",
        fill=TEXT,
        font=_font(12),
    )
    return img


def vehicle_sheet(name: str, axles: list[dict], renders: list) -> Image.Image:
    parts = [_bar(max(r.frame.width for _, r in renders), name, 26)]
    for p, r in renders:
        parts.append(_bar(r.frame.width, describe(p, r)))
        parts.append(_with_axles(r, axles))
    return _stack(parts)


def axle_sheet(name: str, axles: list[dict], renders: list) -> Image.Image | None:
    if not axles:
        return None
    crops = [[crop_axle(r.image, r.frame, a) for _, r in renders] for a in axles]
    cell = max(c.shape[0] for row in crops for c in row) * CROP_SCALE
    width = ROW_LABEL_W + cell * len(renders)
    parts = [_bar(width, name, 26)]
    depth = next((p for p, _ in renders if p.color != "reflectivity"), None)
    if depth:
        parts.append(depth_legend(depth, width))
    header = Image.new("RGB", (width, BAR_H), BAR)
    draw = ImageDraw.Draw(header)
    for k, (p, _) in enumerate(renders):
        draw.text((ROW_LABEL_W + k * cell + 6, 4), p.variant, fill=TEXT, font=_font())
    parts.append(header)
    for i, (a, row) in enumerate(zip(axles, crops, strict=True)):
        line = Image.new("RGB", (width, cell), BACKGROUND)
        d = ImageDraw.Draw(line)
        d.text((6, 6), f"{i + 1}: {a['type']}", fill=TEXT, font=_font())
        d.text((6, 26), f"y {a['y']:.2f}  z {a['z']:.2f}", fill=TEXT, font=_font(12))
        d.text((6, 44), f"r {a['radius']:.2f} m", fill=TEXT, font=_font(12))
        for k, c in enumerate(row):
            s = c.shape[0] * CROP_SCALE
            big = Image.fromarray(c, "RGB").resize((s, s), Image.Resampling.NEAREST)
            line.paste(big, (ROW_LABEL_W + k * cell, 0))
            d.line([ROW_LABEL_W + k * cell, 0, ROW_LABEL_W + k * cell, cell], fill=BAR, width=2)
        parts.append(line)
    return _stack(parts)


def compare(
    export_dir: Path,
    out: Path,
    pcd_dir: Path | None = None,
    statuses: list[str] | None = None,
    variants: list[tuple[str, str]] | None = None,
    params: RenderParams | None = None,
    allow_other_transform: bool = False,
    progress=None,
) -> dict:
    """Write the comparison sheets of the export's aggregate items to `out`, and the report
    (`out/report.json`)."""
    params = params or RenderParams()
    variants = variants or parse_variants(["all"])
    manifest = read_manifest(export_dir)
    pcd_dir = pcd_dir or Path(manifest["roots"]["pcd"])
    items = aggregate_items(export_dir, manifest, statuses or ["ok"])
    out.mkdir(parents=True, exist_ok=True)
    written, skipped = [], []
    for i, it in enumerate(items):
        v = it.vehicle
        base = {"day": v.day, "vehicle_id": v.vehicle_id}
        try:
            axles = read_label_file(it.labels)["axles"]
        except FormatError as e:
            skipped.append({**base, "skipped": "invalid_label", "message": str(e)})
            continue
        sources: dict[str, Source | SkipError] = {}
        renders, missing = [], []
        for p in variant_params(params, variants):
            if p.points not in sources:
                try:
                    sources[p.points] = load_source(pcd_dir, v, p.points, allow_other_transform)
                except SkipError as e:
                    sources[p.points] = e
            src = sources[p.points]
            try:
                if isinstance(src, SkipError):
                    raise src
                renders.append((p, render_source(pcd_dir, v, src, p)[0]))
            except SkipError as e:
                missing.append({"variant": p.variant, "skipped": e.reason})
        if not renders:
            skipped.append({**base, "skipped": "no_variant", "variants": missing})
            continue
        save_png(np.asarray(vehicle_sheet(v.name, axles, renders)), out / f"{v.name}.png")
        sheet = axle_sheet(v.name, axles, renders)
        if sheet is not None:
            save_png(np.asarray(sheet), out / f"{v.name}.axles.png")
        written.append({**base, "axles": len(axles), "missing": missing})
        if progress:
            progress(i + 1, len(items), written[-1])
    report = {
        "created_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tool": {"name": "axel-yolo", "version": __version__},
        "variants": [p.variant for p in variant_params(params, variants)],
        "params": params.to_dict(),
        "written": written,
        "skipped": skipped,
    }
    write_json_atomic(out / "report.json", report)
    return report
