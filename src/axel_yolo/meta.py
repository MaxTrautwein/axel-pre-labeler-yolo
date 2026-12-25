"""Sidecar metadata of a rendered image: everything needed to map its pixels back to metres."""

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from axel_yolo import __version__
from axel_yolo.axel_io import (
    VehicleRef,
    read_json,
    selected_frames_aligned,
    selected_frames_pcd,
    sha256,
    write_json_atomic,
)
from axel_yolo.geometry import PixelFrame
from axel_yolo.pcd import load_points
from axel_yolo.render import Rendered, RenderError, RenderParams, render

META_FORMAT = "axel-yolo-image"


@dataclass(frozen=True)
class ImageMeta:
    day: str
    vehicle_id: str
    source: str  # PCD path relative to the PCD directory
    source_sha256: str
    selected_frames_aligned: bool
    px_per_m: float
    y_min: float
    z_top: float
    width: int
    height: int
    refl_lo: float
    refl_hi: float
    point_count: int
    params: dict
    tool_version: str = __version__
    format: str = META_FORMAT

    @property
    def vehicle(self) -> VehicleRef:
        return VehicleRef(self.day, self.vehicle_id)

    @property
    def frame(self) -> PixelFrame:
        return PixelFrame(self.px_per_m, self.y_min, self.z_top, self.width, self.height)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ImageMeta":
        if d.get("format") != META_FORMAT:
            raise ValueError(f"not an {META_FORMAT} metadata file")
        fields = cls.__dataclass_fields__
        return cls(**{k: v for k, v in d.items() if k in fields})

    def save(self, path: Path) -> None:
        write_json_atomic(path, self.to_dict())

    @classmethod
    def load(cls, path: Path) -> "ImageMeta":
        d = read_json(path)
        if not isinstance(d, dict):
            raise ValueError(f"{path} is missing or not JSON")
        return cls.from_dict(d)


class SkipError(Exception):
    """A vehicle that gets no image; `reason` is a short code for the report."""

    def __init__(self, reason: str, message: str = ""):
        super().__init__(message or reason)
        self.reason = reason


def render_vehicle(
    pcd_dir: Path, v: VehicleRef, params: RenderParams, allow_other_transform: bool = False
) -> tuple[Rendered, ImageMeta]:
    """Render `<day>/<uuid>/selected_frames.pcd` of a vehicle. Raises SkipError."""
    path = selected_frames_pcd(pcd_dir, v)
    if not path.is_file():
        raise SkipError("no_selected_frames", f"{path} does not exist")
    aligned = selected_frames_aligned(pcd_dir, v)
    if not aligned and not allow_other_transform:
        raise SkipError(
            "other_transform",
            "selected_frames.pcd has another transform than the aggregate "
            "(transform.json matrices differ or are missing)",
        )
    try:
        points = load_points(path)
    except Exception as e:  # pypcd4 raises various errors for broken files
        raise SkipError("unreadable_pcd", f"{path}: {e}") from e
    try:
        r = render(points, params)
    except RenderError as e:
        raise SkipError(e.reason, str(e)) from e
    meta = ImageMeta(
        day=v.day,
        vehicle_id=v.vehicle_id,
        source=path.relative_to(pcd_dir).as_posix(),
        source_sha256=sha256(path),
        selected_frames_aligned=aligned,
        px_per_m=r.frame.px_per_m,
        y_min=r.frame.y_min,
        z_top=r.frame.z_top,
        width=r.frame.width,
        height=r.frame.height,
        refl_lo=r.refl_lo,
        refl_hi=r.refl_hi,
        point_count=r.point_count,
        params=params.to_dict(),
    )
    return r, meta


def save_png(image: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    Image.fromarray(image, "RGB").save(tmp, format="PNG")
    tmp.replace(path)
