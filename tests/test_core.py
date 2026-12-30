import json
from pathlib import Path

import jsonschema
import numpy as np
import pytest
from conftest import DAY, FIXTURES, VID, write_pcd

from axel_yolo.axel_io import VehicleRef, ground_truth, iter_vehicles, selected_frames_aligned
from axel_yolo.geometry import (
    Circle,
    PixelFrame,
    circle_overlap,
    circle_polygon,
    clip_polygon,
    fit_circle,
)
from axel_yolo.pcd import load_points
from axel_yolo.prelabel import Detection, build_prelabel, detections_to_axles, parse_yolo_txt
from axel_yolo.render import (
    BACKGROUND,
    LUT_SIZE,
    RenderParams,
    build_lut,
    colorize,
    percentile,
    point_px,
    render,
)

PRELABEL_SCHEMA = json.loads((FIXTURES / "axel-prelabel.v1.schema.json").read_text())


def test_pcd_axes_match_labeler(tmp_path: Path):
    label_pts = np.array([[-1.5, 7.0, 0.5, 12.0], [-0.2, 1.0, 2.0, 300.0]], np.float32)
    write_pcd(tmp_path / "a.pcd", label_pts)
    np.testing.assert_allclose(load_points(tmp_path / "a.pcd"), label_pts)


def test_lut_matches_colors_ts():
    lut = build_lut()
    assert lut.shape == (LUT_SIZE, 3)
    # end stops of viridis and an interior value computed with colors.ts `interpolate`
    assert tuple(lut[0]) == (68, 1, 84)
    assert tuple(lut[-1]) == (253, 231, 37)
    # i = 21: t = 21/63, x = 1.3333, between stops 1 and 2, f = 1/3
    assert tuple(lut[21]) == (50, 103, 139)


def test_percentile_and_colorize():
    s = np.arange(100, dtype=np.float64)
    assert percentile(s, 1) == 1
    assert percentile(s, 99) == 99
    assert percentile(np.array([]), 50) == 0
    refl = np.array([0.0, 1.0, 10.0, 100.0, 1000.0] * 100)
    params = RenderParams(low_pct=0, high_pct=100)
    idx, lo, hi = colorize(refl, params)
    assert (lo, hi) == (0.0, 1000.0)
    assert idx[0] == 0 and idx[4] == LUT_SIZE - 1
    # log scale: 100 is at log1p(100)/log1p(1000) of the range
    assert idx[3] == np.floor(np.log1p(100) / np.log1p(1000) * 63 + 0.5)


def test_point_px():
    assert point_px(100, 1) == 2.0
    assert point_px(10, 1) == 1.5
    assert point_px(1000, 1) == 3.5


def test_render_bounds_and_colours(data):
    pts = data["points"]
    r = render(pts, RenderParams(px_per_m=50))
    f = r.frame
    assert f.y_min == pytest.approx(pts[:, 1].min() - 0.4)
    assert f.z_top == pytest.approx(pts[:, 2].max() + 0.2)
    assert r.image.shape == (f.height, f.width, 3)
    assert tuple(r.image[0, 0]) == BACKGROUND
    # the bright retroreflector points end up on top: the brightest LUT colour is present
    assert (r.image == build_lut()[-1]).all(axis=2).any()
    # ground (z = 0) lies 0.3 m above the bottom edge
    _, v0 = f.to_px(0.0, 0.0)
    assert f.height - v0 == pytest.approx(0.3 * 50, abs=1)


def test_frame_round_trip():
    f = PixelFrame(100, -0.4, 4.2, 1000, 450)
    u, v = f.to_px(3.21, 0.49)
    y, z = f.to_world(u, v)
    assert (y, z) == pytest.approx((3.21, 0.49))
    assert u == pytest.approx(361) and v == pytest.approx(371)


def test_clip_polygon():
    sq = np.array([[-5, -5], [5, -5], [5, 5], [-5, 5]], float)
    c = clip_polygon(sq, 10, 10)
    assert c.min() == 0 and c.max() == 5
    assert len(clip_polygon(sq + 100, 10, 10)) == 0


@pytest.mark.parametrize("y,z,r", [(5.03, 0.49, 0.49), (9.12, 0.505, 0.505), (7.4, 0.68, 0.3)])
def test_circle_polygon_fit_round_trip(y, z, r):
    f = PixelFrame(100, 0.0, 4.0, 1200, 450)
    poly = circle_polygon(f, y, z, r)
    yy, zz = f.to_world(poly[:, 0], poly[:, 1])
    c = fit_circle(np.column_stack([yy, zz]))
    assert c is not None
    # within 1 px
    assert abs(c.y - y) < 0.01 and abs(c.z - z) < 0.01 and abs(c.radius - r) < 0.01


def test_fit_circle_clipped_and_degenerate():
    f = PixelFrame(100, 0.0, 1.0, 600, 100)  # cuts the lower part of the wheel
    poly = circle_polygon(f, 3.0, 0.5, 0.5)
    yy, zz = f.to_world(poly[:, 0], poly[:, 1])
    c = fit_circle(np.column_stack([yy, zz]))
    assert c is not None and abs(c.y - 3.0) < 0.02
    assert fit_circle(np.empty((0, 2))) is None
    assert fit_circle(np.array([[1.0, 1.0], [1.0, 1.0]])) is None


def test_parse_yolo_txt(tmp_path: Path):
    p = tmp_path / "a.txt"
    p.write_text("1 0.1 0.2 0.3 0.2 0.3 0.4 0.87\n0 0.5 0.5 0.6 0.5 0.6 0.6\n\n")
    d = parse_yolo_txt(p, 200, 100)
    assert [x.cls for x in d] == [1, 0]
    assert d[0].conf == pytest.approx(0.87) and d[1].conf == 1.0
    np.testing.assert_allclose(d[0].polygon[0], [20, 20])


def test_detections_to_axles_sorted_and_filtered():
    f = PixelFrame(100, 0.0, 4.0, 1200, 450)
    dets = [
        Detection(0, 0.9, circle_polygon(f, 3.0, 0.5, 0.5)),
        Detection(1, 0.8, circle_polygon(f, 7.0, 0.7, 0.45)),
        Detection(0, 0.1, circle_polygon(f, 9.0, 0.5, 0.5)),  # below conf
        Detection(0, 0.9, circle_polygon(f, 5.0, -0.6, 0.5)),  # centre below ground
    ]
    axles = detections_to_axles(dets, f, 0.25)
    assert [a["type"] for a in axles] == ["lift_axle", "axle"]
    assert axles[0]["y"] == pytest.approx(7.0, abs=0.01)
    assert axles[0]["score"] == 0.8 and axles[0]["x_min"] is None


def test_circle_overlap():
    a = Circle(0.0, 0.5, 0.5)
    assert circle_overlap(a, a) == 1.0
    assert circle_overlap(a, Circle(1.0, 0.5, 0.5)) == 0.0  # touching
    assert circle_overlap(a, Circle(0.05, 0.5, 0.3)) == 1.0  # nested
    # equal circles one radius apart: (2*pi/3 - sqrt(3)/2) / pi
    assert circle_overlap(Circle(0, 0, 1), Circle(1, 0, 1)) == pytest.approx(0.391, abs=1e-3)
    b = Circle(0.3, 0.6, 0.4)
    assert circle_overlap(a, b) == pytest.approx(circle_overlap(b, a))


def test_detections_to_axles_drops_stacked_duplicates():
    f = PixelFrame(100, 0.0, 4.0, 1200, 450)
    wheel = circle_polygon(f, 3.0, 0.5, 0.5)

    axles = detections_to_axles([Detection(0, 0.7, wheel), Detection(1, 0.9, wheel)], f, 0.25)
    assert [(a["type"], a["score"]) for a in axles] == [("lift_axle", 0.9)]
    axles = detections_to_axles([Detection(0, 0.9, wheel), Detection(1, 0.7, wheel)], f, 0.25)
    assert [(a["type"], a["score"]) for a in axles] == [("axle", 0.9)]

    rim = Detection(1, 0.95, circle_polygon(f, 3.02, 0.52, 0.3))
    assert len(detections_to_axles([Detection(0, 0.9, wheel), rim], f)) == 1

    tandem = [
        Detection(0, 0.9, wheel),
        Detection(1, 0.8, circle_polygon(f, 4.0, 0.5, 0.5)),
        Detection(0, 0.85, circle_polygon(f, 5.0, 0.5, 0.5)),
    ]
    assert [a["y"] for a in detections_to_axles(tandem, f)] == pytest.approx([5, 4, 3], abs=0.01)

    both = [Detection(0, 0.7, wheel), Detection(1, 0.9, wheel)]
    assert len(detections_to_axles(both, f, 0.25, max_overlap=1.0)) == 2


def test_io_helpers(data):
    v = VehicleRef(DAY, VID)
    assert iter_vehicles(data["pcd_dir"]) == [VehicleRef(DAY, VID), VehicleRef(DAY, "no-sf")]
    assert iter_vehicles(data["pcd_dir"], ["1999-01-01"]) == []
    assert selected_frames_aligned(data["pcd_dir"], v)
    assert not selected_frames_aligned(data["pcd_dir"], VehicleRef(DAY, "no-sf"))
    assert ground_truth(data["pcd_dir"], v)["axle_space"] == "0;411;133"
    assert ground_truth(data["pcd_dir"], VehicleRef(DAY, "no-sf")) is None


def test_prelabel_validates_against_schema(data):
    f = PixelFrame(100, 0.0, 4.0, 1200, 450)
    axles = detections_to_axles([Detection(0, 0.9, circle_polygon(f, 3.0, 0.5, 0.5))], f)
    doc = build_prelabel(data["pcd_dir"], VehicleRef(DAY, VID), axles, {"k": 1})
    jsonschema.validate(doc, PRELABEL_SCHEMA)
    assert doc["pcd"]["file"] == f"{VID}.pcd" and len(doc["pcd"]["sha256"]) == 64
    assert doc["ground_truth"]["axle_space"] == "0;411;133"
