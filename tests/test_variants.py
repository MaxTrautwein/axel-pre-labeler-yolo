"""Image variants: point source (selected frames / aggregate) x colour mode."""

import hashlib
import json

import numpy as np
import pytest
from conftest import DAY, VID, example_label, synthetic_points

from axel_yolo.cli import main
from axel_yolo.dataset import parse_variants
from axel_yolo.meta import ImageMeta
from axel_yolo.render import (
    BACKGROUND,
    DEPTH_BEYOND,
    DEPTH_LUT_SIZE,
    RenderParams,
    colour_points,
    depth_index,
    depth_lut,
    local_depth_reference,
    render,
)

# the image of the synthetic vehicle before the variants existed: the default (selected frames,
# reflectivity) must stay byte-identical so that existing models and datasets keep fitting
DEFAULT_RENDER_SHA256 = "818e449f6425a5d784bfd9d711d439401f409206969e29f9a3d9126f094997de"


def test_default_render_unchanged():
    img = render(synthetic_points(example_label()["axles"])).image
    assert hashlib.sha256(img.tobytes()).hexdigest() == DEFAULT_RENDER_SHA256


def test_params_validated():
    with pytest.raises(ValueError):
        RenderParams(color="x")
    with pytest.raises(ValueError):
        RenderParams(points="frames")
    with pytest.raises(ValueError):
        RenderParams(depth_window=(0.2, 0.1))
    assert RenderParams(points="aggregate", color="depth").variant == "aggregate-depth"
    assert RenderParams(depth_window=[0, 1]).to_dict()["depth_window"] == [0.0, 1.0]


def test_depth_index_window():
    p = RenderParams(depth_window=(-0.02, 0.20))
    x = np.array([0.02, 0.10, 0.0, -0.20, -0.21])  # label x, the reference at 0
    pts = np.column_stack([x, np.zeros((len(x), 3))])
    idx = depth_index(pts, p, 0.0)
    last = DEPTH_LUT_SIZE - 1
    # the near end, in front of the window (clamped), the face, the far end, beyond
    assert list(idx) == [last, last, 1 + round(0.20 / 0.22 * (last - 1)), 1, 0]
    lut = depth_lut()
    assert lut.shape == (DEPTH_LUT_SIZE, 3) and tuple(lut[0]) == DEPTH_BEYOND
    # near = the warm end of turbo, far = the cold end, without turbo's near-black ends
    assert (
        lut[-1, 0] > 150 and lut[-1, 2] < 30 and lut[1, 2] > 150 and lut[1:].max(axis=1).min() > 150
    )


def _side(rng, y0, y1, face, n=2000):
    """Points at wheel height with a near-side face at label x = face."""
    return np.column_stack(
        [
            face - rng.uniform(0, 0.1, n),
            rng.uniform(y0, y1, n),
            rng.uniform(0.1, 0.7, n),
            rng.uniform(1, 50, n),
        ]
    )


def test_local_depth_reference():
    rng = np.random.default_rng(1)
    pts = np.vstack(
        [
            _side(rng, 0, 5, -0.2),  # tractor
            _side(rng, 5, 10, -0.35),  # trailer, further from the sensor
            _side(rng, 10, 15, -0.8),  # more than DEPTH_REF_MAX_SHIFT behind
            # high up and nearer (a mirror): ignored, it is above depth_ref_z_max
            np.column_stack(
                [np.zeros(500), rng.uniform(0, 15, 500), np.full(500, 2.5), np.ones(500)]
            ),
        ]
    )
    ref, g = local_depth_reference(pts, RenderParams())
    assert g == pytest.approx(-0.2, abs=0.01)
    at = {y: ref[np.abs(pts[:, 1] - y) < 0.05].mean() for y in (2.0, 7.5, 12.5)}
    assert at[2.0] == pytest.approx(-0.2, abs=0.01)
    assert at[7.5] == pytest.approx(-0.35, abs=0.01)
    assert at[12.5] == pytest.approx(-0.45, abs=0.01)  # clamped to 0.25 m behind
    ref0, _ = local_depth_reference(pts, RenderParams(depth_ref_half_width=0))
    assert np.all(ref0 == g)


def _probe_cloud(rng, test_points):
    """A face at x = -0.2 at y 5..6 (the reference) and test points at y = 1, z = 0.5."""
    face = _side(rng, 5, 6, -0.2)
    face[:, 0] = -0.2
    return np.vstack([test_points, face]).astype(np.float32)


def test_depth_nearer_points_cover_deeper_ones():
    rng = np.random.default_rng(2)
    p = RenderParams(color="depth", depth_ref_half_width=0)
    # the nearer point first: the input order alone would let the deeper one win
    pts = _probe_cloud(rng, np.array([[-0.21, 1.0, 0.5, 10.0], [-0.35, 1.0, 0.5, 10.0]]))
    r = render(pts, p)
    u, v = r.frame.to_px(1.0, 0.5)
    near = depth_index(pts[:1], p, r.depth_ref)[0]
    assert tuple(r.image[int(v), int(u)]) == tuple(depth_lut()[near])


@pytest.mark.parametrize("mode,colour", [("dim", DEPTH_BEYOND), ("hide", BACKGROUND)])
def test_depth_beyond_window(mode, colour):
    rng = np.random.default_rng(3)
    p = RenderParams(color="depth", depth_ref_half_width=0, depth_beyond=mode)
    pts = _probe_cloud(rng, np.array([[-0.9, 1.0, 0.5, 10.0]]))
    r = render(pts, p)
    u, v = r.frame.to_px(1.0, 0.5)
    assert tuple(r.image[int(v), int(u)]) == tuple(colour)


def test_refl_depth_brightness_follows_reflectivity():
    n = 200
    pts = np.column_stack(
        [np.full(n, -0.25), np.linspace(0, 5, n), np.full(n, 0.5), np.geomspace(1, 1000, n)]
    )
    pts[:10, 0] = -0.2  # the face
    depth = colour_points(pts, RenderParams(color="depth", depth_ref_half_width=0))
    both = colour_points(pts, RenderParams(color="refl_depth", depth_ref_half_width=0))
    rest = slice(10, None)
    assert np.all(depth.rgb[rest] == depth.rgb[10])  # one depth: one colour
    s = both.rgb[rest].astype(int).sum(axis=1)
    assert np.all(np.diff(s) >= 0) and s[-1] > 1.8 * s[0]
    assert np.all(both.rgb[rest] <= depth.rgb[rest])
    np.testing.assert_array_equal(both.key, depth.key)  # the same draw order


def test_parse_variants():
    assert len(parse_variants(["all"])) == 6
    assert parse_variants(["aggregate:depth", "all"])[0] == ("aggregate", "depth")
    assert len(parse_variants(["aggregate:depth", "aggregate:depth"])) == 1
    with pytest.raises(ValueError):
        parse_variants(["aggregate"])
    with pytest.raises(SystemExit):
        main(["dataset", "x", "--pcd-dir", "z", "--out", "y", "--variants", "frames:depth"])


@pytest.mark.parametrize("cmd", ["dataset", "compare"])
def test_pcd_dir_required(cmd, capsys):
    with pytest.raises(SystemExit):
        main([cmd, "x", "--out", "y"])
    assert "--pcd-dir" in capsys.readouterr().err


def test_render_aggregate(data):
    # the selected frames have another transform: the aggregate does not care
    (data["pcd_dir"] / DAY / VID / "transform.json").write_text(json.dumps({"matrix": [[2]]}))
    out = data["tmp"] / "r"
    main(["-q", "render", str(data["pcd_dir"]), "--out", str(out), "-j", "1",
          "--points", "aggregate", "--color", "refl_depth"])  # fmt: skip
    report = json.loads((out / "report.json").read_text())
    assert report["counts"] == {"vehicles": 2, "images": 2, "skipped": 0}
    meta = ImageMeta.load(out / f"{DAY}_no-sf.json")
    assert meta.source == f"{DAY}/no-sf.pcd"
    assert meta.selected_frames_aligned is None
    assert (meta.points, meta.color) == ("aggregate", "refl_depth")
    assert meta.depth_ref is not None
    # older metadata without the variant fields still loads, as the default variant
    d = meta.to_dict()
    for k in ("points", "color", "depth_ref"):
        del d[k]
    old = ImageMeta.from_dict(d)
    assert (old.points, old.color, old.depth_ref) == ("selected_frames", "reflectivity", None)


def test_dataset_variants(data):
    ds = data["tmp"] / "ds"
    main(["-q", "dataset", str(data["export"]), "--pcd-dir", str(data["pcd_dir"]),
          "--out", str(ds), "--val-fraction", "0", "-j", "1", "--variants", "all"])  # fmt: skip
    report = json.loads((ds / "report.json").read_text())
    assert len(report["variants"]) == 6
    assert report["counts"]["vehicles"] == 1
    # no-sf cannot be rendered from selected frames: it is left out of every variant
    [skip] = report["skipped"]
    assert skip["vehicle_id"] == "no-sf" and skip["variant"] == "selected_frames-reflectivity"
    name = f"{DAY}_{VID}"
    labels = set()
    for v in report["variants"]:
        sub = json.loads((ds / v / "report.json").read_text())
        assert sub["counts"]["images"] == 1 and sub["params"]["points"] in v
        assert (ds / v / "data.yaml").is_file()
        assert (ds / v / "images" / "train" / f"{name}.png").is_file()
        assert ImageMeta.load(ds / v / "meta" / f"{name}.json").color == v.split("-")[1]
        labels.add((ds / v / "labels" / "train" / f"{name}.txt").read_text())
    assert len(labels) == 1  # the same points in both sources here: the same labels


def test_compare(data):
    out = data["tmp"] / "cmp"
    main(["-q", "compare", str(data["export"]), "--pcd-dir", str(data["pcd_dir"]),
          "--out", str(out)])  # fmt: skip
    report = json.loads((out / "report.json").read_text())
    assert len(report["written"]) == 2
    assert (out / f"{DAY}_{VID}.png").is_file() and (out / f"{DAY}_{VID}.axles.png").is_file()
    # no-sf: only the aggregate variants, and it has no axles to show close up
    no_sf = next(w for w in report["written"] if w["vehicle_id"] == "no-sf")
    assert {m["variant"] for m in no_sf["missing"]} == {
        "selected_frames-reflectivity",
        "selected_frames-depth",
        "selected_frames-refl_depth",
    }
    assert (out / f"{DAY}_no-sf.png").is_file() and not (out / f"{DAY}_no-sf.axles.png").exists()
