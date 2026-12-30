"""The axel-labeler side view as an image: y (along the vehicle, front right) against z (up).

Colour modes (`RenderParams.color`):

- `reflectivity`: ported from the labeler's frontend so the images look like what the labeler
  shows with its default view settings (`core/colors.ts`, `core/settings.ts`,
  `side-view/side-view.ts`, `core/canvas-view.ts`): viridis, reflectivity on a log scale stretched
  over the 1st..99th percentile of each vehicle, square points drawn in ascending colour order on
  the dark background.
- `depth`: the depth behind the vehicle's near-side face (label x, see `local_depth_reference`)
  over a narrow window around the wheels, on the full turbo spectrum, so the shape of tyre, rim and
  hub shows. Points deeper than the window get one muted grey (or are hidden); nearer points are
  drawn over deeper ones.
- `refl_depth`: the depth colour, its brightness scaled by the reflectivity.

Unlike the app's zoomable canvas, the scale is fixed (`px_per_m`), so wheels always have the same
size in pixels. The image area depends on the points only, never on the colour mode.
"""

import math
from dataclasses import asdict, dataclass

import numpy as np

from axel_yolo.geometry import PixelFrame

LUT_SIZE = 64
VIRIDIS = ((68, 1, 84), (59, 82, 139), (33, 145, 140), (94, 201, 98), (253, 231, 37))
# colors.ts `COLORMAPS.turbo`
TURBO = (
    (48, 18, 59),
    (70, 107, 227),
    (40, 187, 236),
    (49, 241, 153),
    (164, 252, 60),
    (237, 208, 58),
    (251, 128, 34),
    (215, 53, 9),
    (122, 4, 3),
)
DEPTH_LUT_SIZE = 256  # entry 0: deeper than the window; 1..255: far end .. near end
# the part of turbo used for depth: its near-black ends vanish on the dark background
DEPTH_T_RANGE = (0.1, 0.9)
DEPTH_BEYOND = (70, 76, 86)  # points deeper than the window (mode `dim`)
DEPTH_REF_STEP = 0.05  # m, spacing of the local near-side reference along y
DEPTH_REF_MIN_POINTS = 30  # fewer points around a y: the vehicle-wide reference is used there
DEPTH_REF_MAX_SHIFT = 0.25  # m, the most the local reference may lie behind the vehicle-wide one
BACKGROUND = (0x0A, 0x0C, 0x0F)  # dark theme canvas background
DEPTH, REFLECTIVITY = 0, 3  # columns of the label x (depth) and reflectivity in the point array

POINTS = ("selected_frames", "aggregate")
COLORS = ("reflectivity", "depth", "refl_depth")
DEPTH_BEYOND_MODES = ("dim", "hide")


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
    # point source: <uuid>/selected_frames.pcd or the aggregate <uuid>.pcd
    points: str = "selected_frames"
    color: str = "reflectivity"
    # depth: metres behind the near-side face mapped onto the colours (near end first)
    depth_window: tuple[float, float] = (-0.02, 0.20)
    # the near-side face: this percentile of x over the points up to depth_ref_z_max, taken
    # within ±depth_ref_half_width metres along y of each point (0: over the whole vehicle)
    depth_ref_pct: float = 99.0
    depth_ref_z_max: float = 0.8
    depth_ref_half_width: float = 0.75
    depth_beyond: str = "dim"
    # refl_depth: brightness of the least reflective points (the most reflective get 1)
    refl_min_brightness: float = 0.5

    def __post_init__(self) -> None:
        for name, allowed in (
            ("points", POINTS),
            ("color", COLORS),
            ("depth_beyond", DEPTH_BEYOND_MODES),
        ):
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name} must be one of {allowed}, not {getattr(self, name)!r}")
        lo, hi = self.depth_window
        if not lo < hi:
            raise ValueError(f"depth_window must be (near, far) with near < far, not {lo}, {hi}")
        object.__setattr__(self, "depth_window", (float(lo), float(hi)))

    @property
    def variant(self) -> str:
        """`<points>-<color>`, the folder name of the variant."""
        return f"{self.points}-{self.color}"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["depth_window"] = list(self.depth_window)
        return d


@dataclass(frozen=True)
class Rendered:
    image: np.ndarray  # (height, width, 3) uint8 RGB
    frame: PixelFrame
    refl_lo: float
    refl_hi: float
    point_count: int
    depth_ref: float | None = None  # vehicle-wide label x of the near-side face (depth modes)


@dataclass(frozen=True)
class PointColours:
    rgb: np.ndarray  # (n, 3) uint8 colour per point
    key: np.ndarray  # (n,) draw order: ascending, the last drawn wins its pixels
    visible: np.ndarray  # (n,) bool, False = not drawn
    refl_lo: float
    refl_hi: float
    depth_ref: float | None


def js_round(x: np.ndarray | float) -> np.ndarray:
    """JavaScript `Math.round` (halves towards +infinity)."""
    return np.floor(np.asarray(x, dtype=np.float64) + 0.5)


def interpolate(stops: tuple[tuple[int, int, int], ...], t: float) -> tuple[int, int, int]:
    x = min(1.0, max(0.0, t)) * (len(stops) - 1)
    i = min(len(stops) - 2, math.floor(x))
    f = x - i
    a, b = stops[i], stops[i + 1]
    return tuple(int(js_round(a[k] + (b[k] - a[k]) * f)) for k in range(3))  # type: ignore[return-value]


def build_lut(
    stops: tuple[tuple[int, int, int], ...] = VIRIDIS,
    size: int = LUT_SIZE,
    t_range: tuple[float, float] = (0.0, 1.0),
) -> np.ndarray:
    """(size, 3) uint8 colour table, as `buildLut` in colors.ts; `t_range` takes a part of it."""
    a, b = t_range
    return np.array(
        [interpolate(stops, a + (b - a) * i / (size - 1)) for i in range(size)], np.uint8
    )


def depth_lut() -> np.ndarray:
    """(DEPTH_LUT_SIZE, 3) depth colours: entry 0 = deeper than the window (DEPTH_BEYOND), then
    the window from its far end (1) to its near end (the last). One table with the beyond colour
    in it keeps the index in a byte and puts the beyond points first in ascending draw order."""
    levels = build_lut(TURBO, DEPTH_LUT_SIZE - 1, DEPTH_T_RANGE)
    return np.vstack([np.array([DEPTH_BEYOND], np.uint8), levels])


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


def refl_scale(refl: np.ndarray, params: RenderParams) -> tuple[np.ndarray, float, float]:
    """Position of each reflectivity on the colour scale (unclipped, 0 = lo, 1 = hi) and the
    range (`colorize` of colors.ts, auto mode)."""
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
    return (f(refl.astype(np.float64)) - a) / span, lo, hi


def colorize(refl: np.ndarray, params: RenderParams) -> tuple[np.ndarray, float, float]:
    """LUT index per point and the colour range (`colorize` of colors.ts, auto mode)."""
    t, lo, hi = refl_scale(refl, params)
    index = np.clip(js_round(t * (LUT_SIZE - 1)), 0, LUT_SIZE - 1)
    index = np.nan_to_num(index, nan=0.0).astype(np.uint8)
    return index, lo, hi


def depth_reference(points: np.ndarray, params: RenderParams) -> float:
    """Label x of the vehicle's near-side face: the `depth_ref_pct` percentile of x over the
    points at wheel height (z <= `depth_ref_z_max`; all points if there are none). Needs no
    labels, so training and inference images get the same reference."""
    x = points[:, DEPTH]
    low = x[points[:, 2] <= params.depth_ref_z_max]
    return percentile(sample_channel(low if len(low) else x), params.depth_ref_pct)


def local_depth_reference(points: np.ndarray, params: RenderParams) -> tuple[np.ndarray, float]:
    """The near-side face behind each point, and the vehicle-wide one (`depth_reference`).

    The face is not one plane: a trailer often runs further from the sensor than its tractor, a
    body can stand out over the wheels. So on a grid along y (every DEPTH_REF_STEP m from the
    smallest y) the reference is the same percentile over the points at wheel height within
    ±`depth_ref_half_width` m, at most DEPTH_REF_MAX_SHIFT behind the vehicle-wide one (the
    vehicle-wide one where there are fewer than DEPTH_REF_MIN_POINTS points). Each point gets the
    grid values linearly interpolated at its y."""
    g = depth_reference(points, params)
    half = params.depth_ref_half_width
    low = points[points[:, 2] <= params.depth_ref_z_max]
    if half <= 0 or len(low) == 0:
        return np.full(len(points), g), g
    o = np.argsort(low[:, 1], kind="stable")
    ly, lx = low[o, 1], low[o, DEPTH]
    y0 = float(points[:, 1].min())
    n = math.ceil((float(points[:, 1].max()) - y0) / DEPTH_REF_STEP) + 1
    ys = y0 + DEPTH_REF_STEP * np.arange(n)
    a = np.searchsorted(ly, ys - half, "left")
    b = np.searchsorted(ly, ys + half, "right")
    refs = np.full(n, g)
    for i in range(n):
        if b[i] - a[i] >= DEPTH_REF_MIN_POINTS:
            refs[i] = percentile(sample_channel(lx[a[i] : b[i]], 2000), params.depth_ref_pct)
    refs = np.clip(refs, g - DEPTH_REF_MAX_SHIFT, g)
    return np.interp(points[:, 1].astype(np.float64), ys, refs), g


def depth_index(points: np.ndarray, params: RenderParams, ref: np.ndarray | float) -> np.ndarray:
    """`depth_lut` index per point (uint8): the last index at the near end of the window, 1 at
    its far end, 0 deeper than the window. Points in front of the window get the near end."""
    near, far = params.depth_window
    depth = ref - points[:, DEPTH].astype(np.float64)  # metres behind the near-side face
    t = (far - depth) / (far - near)  # 1 at the near end, 0 at the far end
    top = DEPTH_LUT_SIZE - 2
    index = 1 + np.clip(np.nan_to_num(js_round(t * top), nan=0.0), 0, top)
    index[depth > far] = 0
    return index.astype(np.uint8)


def colour_points(points: np.ndarray, params: RenderParams) -> PointColours:
    """Colour and draw order of each point for `params.color`."""
    refl = points[:, REFLECTIVITY]
    if params.color == "reflectivity":
        index, lo, hi = colorize(refl, params)
        # ascending colour order: bright (retroreflective) points end up on top
        return PointColours(
            build_lut()[index], index, np.ones(len(points), bool), lo, hi, depth_ref=None
        )

    ref, ref_all = local_depth_reference(points, params)
    index = depth_index(points, params, ref)
    beyond = index == 0
    rgb = depth_lut()[index]
    t, lo, hi = refl_scale(refl, params)
    if params.color == "refl_depth":
        b0 = params.refl_min_brightness
        brightness = b0 + (1 - b0) * np.clip(np.nan_to_num(t, nan=0.0), 0, 1)
        rgb = np.clip(js_round(rgb * brightness[:, None]), 0, 255).astype(np.uint8)
    visible = ~beyond if params.depth_beyond == "hide" else np.ones(len(points), bool)
    # ascending depth index: deeper points first, so nearer ones cover them (and the points
    # beyond the window, index 0, go first of all, as the labeler draws its filtered-out points)
    return PointColours(rgb, index, visible, lo, hi, depth_ref=ref_all)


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


def rasterise(
    frame: PixelFrame, y: np.ndarray, z: np.ndarray, colors: np.ndarray, size: float
) -> np.ndarray:
    """Square points of `size` px on the background, drawn in the given order (the last point
    drawn on a pixel keeps it, as the canvas does)."""
    image = np.empty((frame.height, frame.width, 3), np.uint8)
    image[:] = BACKGROUND
    if len(y) == 0:
        return image
    u, v = frame.to_px(y.astype(np.float64), z.astype(np.float64))
    k = max(1, int(js_round(size)))
    u0 = js_round(u - k / 2).astype(np.int64)
    v0 = js_round(v - k / 2).astype(np.int64)
    rank = np.arange(len(y))
    pix_parts, rank_parts = [], []
    for du in range(k):
        for dv in range(k):
            uu, vv = u0 + du, v0 + dv
            ok = (uu >= 0) & (uu < frame.width) & (vv >= 0) & (vv < frame.height)
            pix_parts.append(vv[ok] * frame.width + uu[ok])
            rank_parts.append(rank[ok])
    pix = np.concatenate(pix_parts)
    ranks = np.concatenate(rank_parts)
    # per pixel, keep the point drawn last (the highest rank)
    by_pixel = np.lexsort((ranks, pix))
    last = np.ones(len(by_pixel), bool)
    last[:-1] = pix[by_pixel][1:] != pix[by_pixel][:-1]
    keep = by_pixel[last]
    image.reshape(-1, 3)[pix[keep]] = colors[ranks[keep]]
    return image


def render(points: np.ndarray, params: RenderParams | None = None) -> Rendered:
    """Render points ((n, 4) [x, y, z, reflectivity] in the label frame)."""
    params = params or RenderParams()
    if len(points) == 0:
        raise RenderError("no_points", "the point cloud is empty")
    frame = pixel_frame(points, params)
    c = colour_points(points, params)
    order = np.argsort(c.key, kind="stable")
    order = order[c.visible[order]]
    image = rasterise(
        frame,
        points[order, 1],
        points[order, 2],
        c.rgb[order],
        point_px(params.px_per_m, params.point_size),
    )
    return Rendered(
        image=image,
        frame=frame,
        refl_lo=c.refl_lo,
        refl_hi=c.refl_hi,
        point_count=len(points),
        depth_ref=c.depth_ref,
    )
