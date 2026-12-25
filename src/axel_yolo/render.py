"""The axel-labeler side view as an image: y (along the vehicle, front right) against z (up), the
points coloured by reflectivity.

Ported from the labeler's frontend so the images look like what the labeler shows with its default
view settings (`core/colors.ts`, `core/settings.ts`, `side-view/side-view.ts`,
`core/canvas-view.ts`): viridis, reflectivity on a log scale stretched over the 1st..99th
percentile of each vehicle, square points drawn in ascending colour order on the dark background.
Unlike the app's zoomable canvas, the scale is fixed (`px_per_m`), so wheels always have the same
size in pixels.
"""

import math
from dataclasses import asdict, dataclass

import numpy as np

from axel_yolo.geometry import PixelFrame

LUT_SIZE = 64
VIRIDIS = ((68, 1, 84), (59, 82, 139), (33, 145, 140), (94, 201, 98), (253, 231, 37))
BACKGROUND = (0x0A, 0x0C, 0x0F)  # dark theme canvas background
REFLECTIVITY = 3  # column of the reflectivity in the point array


class RenderError(ValueError):
    """The points cannot be rendered; `reason` is a short machine-readable code."""

    def __init__(self, reason: str, message: str):
        super().__init__(message)
        self.reason = reason


@dataclass(frozen=True)
class RenderParams:
    px_per_m: float = 100.0
    log: bool = True
    low_pct: float = 1.0
    high_pct: float = 99.0
    # side-view fit margins (side-view.ts `fit()`), metres
    margin_y: float = 0.4
    margin_below: float = 0.3
    margin_above: float = 0.2
    point_size: float = 1.0
    max_width_px: int = 10000
    max_height_px: int = 2000

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Rendered:
    image: np.ndarray  # (height, width, 3) uint8 RGB
    frame: PixelFrame
    refl_lo: float
    refl_hi: float
    point_count: int


def js_round(x: np.ndarray | float) -> np.ndarray:
    """JavaScript `Math.round` (halves towards +infinity)."""
    return np.floor(np.asarray(x, dtype=np.float64) + 0.5)


def interpolate(stops: tuple[tuple[int, int, int], ...], t: float) -> tuple[int, int, int]:
    x = min(1.0, max(0.0, t)) * (len(stops) - 1)
    i = min(len(stops) - 2, math.floor(x))
    f = x - i
    a, b = stops[i], stops[i + 1]
    return tuple(int(js_round(a[k] + (b[k] - a[k]) * f)) for k in range(3))  # type: ignore[return-value]


def build_lut(stops: tuple[tuple[int, int, int], ...] = VIRIDIS) -> np.ndarray:
    """(LUT_SIZE, 3) uint8 colour table, as `buildLut` in colors.ts."""
    return np.array([interpolate(stops, i / (LUT_SIZE - 1)) for i in range(LUT_SIZE)], np.uint8)


def sample_channel(values: np.ndarray, max_samples: int = 5000) -> np.ndarray:
    """Sorted sample of at most ~`max_samples` values, as `sampleChannel` in colors.ts."""
    step = max(1, len(values) // max_samples)
    return np.sort(values[::step])


def percentile(sorted_values: np.ndarray, pct: float) -> float:
    """`percentile` of colors.ts (nearest rank, no interpolation)."""
    n = len(sorted_values)
    if n == 0:
        return 0.0
    return float(sorted_values[min(n - 1, max(0, math.floor(n * pct / 100)))])


def colorize(refl: np.ndarray, params: RenderParams) -> tuple[np.ndarray, float, float]:
    """LUT index per point and the colour range (`colorize` of colors.ts, auto mode)."""
    sample = sample_channel(refl) if params.low_pct > 0 or params.high_pct < 100 else None
    lo = (
        float(refl.min())
        if params.low_pct <= 0 or sample is None
        else percentile(sample, params.low_pct)
    )
    hi = (
        float(refl.max())
        if params.high_pct >= 100 or sample is None
        else percentile(sample, params.high_pct)
    )

    def f(v):
        return np.log1p(np.maximum(0, v)) if params.log else np.asarray(v, dtype=np.float64)

    a = float(f(lo))
    span = float(f(hi)) - a or 1.0
    t = (f(refl.astype(np.float64)) - a) / span
    index = np.clip(js_round(t * (LUT_SIZE - 1)), 0, LUT_SIZE - 1)
    index = np.nan_to_num(index, nan=0.0).astype(np.uint8)
    return index, lo, hi


def point_px(px_per_m: float, multiplier: float) -> float:
    """Point size in pixels (`pointPx` of canvas-view.ts)."""
    return max(1.5, min(3.5, px_per_m * 0.02)) * multiplier


def pixel_frame(points: np.ndarray, params: RenderParams) -> PixelFrame:
    """The image area: the side view's fit bounds at the fixed scale."""
    y, z = points[:, 1], points[:, 2]
    y_min = float(y.min()) - params.margin_y
    y_max = float(y.max()) + params.margin_y
    z_bottom = min(0.0, float(z.min())) - params.margin_below
    z_top = float(z.max()) + params.margin_above
    s = params.px_per_m
    width = math.ceil((y_max - y_min) * s)
    height = math.ceil((z_top - z_bottom) * s)
    if width > params.max_width_px or height > params.max_height_px:
        raise RenderError(
            "too_large",
            f"image would be {width}x{height} px "
            f"(y {y_min:.2f}..{y_max:.2f} m, z {z_bottom:.2f}..{z_top:.2f} m)",
        )
    return PixelFrame(px_per_m=s, y_min=y_min, z_top=z_top, width=width, height=height)


def render(points: np.ndarray, params: RenderParams | None = None) -> Rendered:
    """Render points ((n, 4) [x, y, z, reflectivity] in the label frame)."""
    params = params or RenderParams()
    if len(points) == 0:
        raise RenderError("no_points", "the point cloud is empty")
    frame = pixel_frame(points, params)
    index, lo, hi = colorize(points[:, REFLECTIVITY], params)
    lut = build_lut()

    image = np.empty((frame.height, frame.width, 3), np.uint8)
    image[:] = BACKGROUND
    # ascending colour order: bright (retroreflective) points end up on top
    order = np.argsort(index, kind="stable")
    u, v = frame.to_px(points[order, 1].astype(np.float64), points[order, 2].astype(np.float64))
    colors = lut[index[order]]
    size = point_px(params.px_per_m, params.point_size)
    k = max(1, int(js_round(size)))
    u0 = js_round(u - k / 2).astype(np.int64)
    v0 = js_round(v - k / 2).astype(np.int64)
    rank = np.arange(len(order))
    pix_parts, rank_parts = [], []
    for du in range(k):
        for dv in range(k):
            uu, vv = u0 + du, v0 + dv
            ok = (uu >= 0) & (uu < frame.width) & (vv >= 0) & (vv < frame.height)
            pix_parts.append(vv[ok] * frame.width + uu[ok])
            rank_parts.append(rank[ok])
    pix = np.concatenate(pix_parts)
    ranks = np.concatenate(rank_parts)
    # per pixel, keep the point drawn last (the highest rank), as the canvas does
    by_pixel = np.lexsort((ranks, pix))
    last = np.ones(len(by_pixel), bool)
    last[:-1] = pix[by_pixel][1:] != pix[by_pixel][:-1]
    keep = by_pixel[last]
    image.reshape(-1, 3)[pix[keep]] = colors[ranks[keep]]
    return Rendered(image=image, frame=frame, refl_lo=lo, refl_hi=hi, point_count=len(points))
