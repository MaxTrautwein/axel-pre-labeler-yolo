"""Side-view metres <-> image pixels, axle circles as polygons and circles fitted to polygons."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PixelFrame:
    """Where a rendered image sits in the side view.

    Pixel coordinates are continuous: `u` grows to the right (towards the vehicle front, larger
    y), `v` grows downwards (smaller z); pixel (i, j) covers [i, i+1) x [j, j+1).
    """

    px_per_m: float
    y_min: float
    z_top: float
    width: int
    height: int

    def to_px(self, y: np.ndarray | float, z: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
        s = self.px_per_m
        return (np.asarray(y) - self.y_min) * s, (self.z_top - np.asarray(z)) * s

    def to_world(
        self, u: np.ndarray | float, v: np.ndarray | float
    ) -> tuple[np.ndarray, np.ndarray]:
        s = self.px_per_m
        return self.y_min + np.asarray(u) / s, self.z_top - np.asarray(v) / s


def circle_polygon(frame: PixelFrame, y: float, z: float, radius: float, n: int = 64) -> np.ndarray:
    """(m, 2) pixel polygon of an axle circle, clipped to the image (empty if fully outside)."""
    t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    u, v = frame.to_px(y + radius * np.cos(t), z + radius * np.sin(t))
    return clip_polygon(np.column_stack([u, v]), frame.width, frame.height)


def clip_polygon(poly: np.ndarray, width: float, height: float) -> np.ndarray:
    """Sutherland-Hodgman clipping of a polygon to [0, width] x [0, height]."""
    pts = [tuple(p) for p in poly]
    # (axis, bound, keep points with coordinate >= bound if True else <= bound)
    for axis, bound, keep_ge in (
        (0, 0.0, True),
        (0, width, False),
        (1, 0.0, True),
        (1, height, False),
    ):
        if not pts:
            break

        def inside(
            p: tuple[float, float], axis: int = axis, bound: float = bound, keep_ge: bool = keep_ge
        ) -> bool:
            return p[axis] >= bound if keep_ge else p[axis] <= bound

        out: list[tuple[float, float]] = []
        prev = pts[-1]
        for cur in pts:
            if inside(cur):
                if not inside(prev):
                    out.append(_intersect(prev, cur, axis, bound))
                out.append(cur)
            elif inside(prev):
                out.append(_intersect(prev, cur, axis, bound))
            prev = cur
        pts = out
    return np.array(pts, dtype=np.float64).reshape(-1, 2)


def _intersect(a: tuple[float, float], b: tuple[float, float], axis: int, bound: float):
    t = (bound - a[axis]) / (b[axis] - a[axis])
    return (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))


@dataclass(frozen=True)
class Circle:
    y: float
    z: float
    radius: float


def circle_overlap(a: Circle, b: Circle) -> float:
    """Area shared by two circles, as a share of the smaller one: 0 when they are apart, 1 when
    the smaller lies fully inside the larger."""
    r1, r2 = a.radius, b.radius
    if r1 <= 0 or r2 <= 0:
        return 0.0
    d = float(np.hypot(a.y - b.y, a.z - b.z))
    if d >= r1 + r2:
        return 0.0
    if d <= abs(r1 - r2):
        return 1.0
    # lens area: the two circular segments cut off by the common chord
    t1 = np.arccos(np.clip((d * d + r1 * r1 - r2 * r2) / (2 * d * r1), -1.0, 1.0))
    t2 = np.arccos(np.clip((d * d + r2 * r2 - r1 * r1) / (2 * d * r2), -1.0, 1.0))
    k = (-d + r1 + r2) * (d + r1 - r2) * (d - r1 + r2) * (d + r1 + r2)
    lens = r1 * r1 * t1 + r2 * r2 * t2 - 0.5 * np.sqrt(max(k, 0.0))
    return float(min(1.0, lens / (np.pi * min(r1, r2) ** 2)))


def fit_circle(points: np.ndarray) -> Circle | None:
    """Circle through a mask outline given in metres ((n, 2) array of [y, z]).

    Algebraic least-squares fit (Kasa). Falls back to the bounding box (centre, mean half size)
    when there are too few points or the fit disagrees with the bounding box by more than half.
    None for an empty or degenerate outline.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    pts = pts[np.isfinite(pts).all(axis=1)]
    if len(pts) == 0:
        return None
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    half = (hi - lo) / 2
    if half.max() <= 0:
        return None
    box = Circle(float((lo[0] + hi[0]) / 2), float((lo[1] + hi[1]) / 2), float(half.mean()))
    if len(pts) < 5:
        return box
    # x^2 + y^2 = 2a x + 2b y + c, r^2 = c + a^2 + b^2; centred for numerical stability
    c0 = pts.mean(axis=0)
    p = pts - c0
    a_mat = np.column_stack([2 * p[:, 0], 2 * p[:, 1], np.ones(len(p))])
    rhs = (p**2).sum(axis=1)
    try:
        (a, b, c), *_ = np.linalg.lstsq(a_mat, rhs, rcond=None)
    except np.linalg.LinAlgError:
        return box
    r2 = c + a * a + b * b
    if not np.isfinite(r2) or r2 <= 0:
        return box
    fit = Circle(float(a + c0[0]), float(b + c0[1]), float(np.sqrt(r2)))
    size = half.max()
    if abs(fit.radius - size) > 0.5 * size or np.hypot(fit.y - box.y, fit.z - box.z) > size:
        return box
    return fit
