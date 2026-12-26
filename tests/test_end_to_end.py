"""dataset -> (labels as predictions) -> to-prelabel reproduces the labelled axles."""

import json
import shutil

import jsonschema
import pytest
from conftest import DAY, FIXTURES, VID

from axel_yolo.cli import main
from axel_yolo.meta import ImageMeta

PRELABEL_SCHEMA = json.loads((FIXTURES / "axel-prelabel.v1.schema.json").read_text())


def test_dataset_and_back(data):
    tmp = data["tmp"]
    ds = tmp / "ds"
    main(
        [
            "-q",
            "dataset",
            str(data["export"]),
            "--pcd-dir",
            str(data["pcd_dir"]),
            "--out",
            str(ds),
            "--val-fraction",
            "0",
            "-j",
            "1",
        ]
    )

    report = json.loads((ds / "report.json").read_text())
    # the single frame and the bad_data item are not taken; no-sf is skipped
    assert report["counts"]["images"] == 1
    assert [s["skipped"] for s in report["skipped"]] == ["no_selected_frames"]
    name = f"{DAY}_{VID}"
    assert (ds / "images" / "train" / f"{name}.png").is_file()
    lines = (ds / "labels" / "train" / f"{name}.txt").read_text().splitlines()
    assert [ln.split()[0] for ln in lines] == ["0", "1", "0", "0"]
    assert all(len(ln.split()) == 1 + 2 * 64 for ln in lines)
    yaml = (ds / "data.yaml").read_text()
    assert "train: images/train" in yaml and "1: lift_axle" in yaml

    # use the training labels as predictions (with a conf column)
    renders = tmp / "renders"
    preds = tmp / "preds"
    renders.mkdir()
    preds.mkdir()
    shutil.copy(ds / "meta" / f"{name}.json", renders / f"{name}.json")
    (preds / f"{name}.txt").write_text("".join(f"{ln} 0.9\n" for ln in lines))
    out = tmp / "prelabels"
    main(
        [
            "-q",
            "to-prelabel",
            str(renders),
            str(preds),
            "--pcd-dir",
            str(data["pcd_dir"]),
            "--prelabel-dir",
            str(out),
        ]
    )

    doc = json.loads((out / DAY / f"{VID}.prelabel.json").read_text())
    jsonschema.validate(doc, PRELABEL_SCHEMA)
    assert doc["ground_truth"]["axle_space"] == "0;411;133"
    assert doc["tool_meta"]["source"] == "selected_frames.pcd"
    assert (doc["tool_meta"]["points"], doc["tool_meta"]["color"]) == (
        "selected_frames",
        "reflectivity",
    )
    want = data["label"]["axles"]  # front to back, as the prelabel
    assert [a["type"] for a in doc["axles"]] == [a["type"] for a in want]
    for got, exp in zip(doc["axles"], want, strict=True):
        for k in ("y", "z", "radius"):
            assert got[k] == pytest.approx(exp[k], abs=0.01)  # 1 px at 100 px/m


def test_render_without_labels(data):
    out = data["tmp"] / "renders"
    main(["-q", "render", str(data["pcd_dir"]), "--out", str(out), "-j", "1"])
    report = json.loads((out / "report.json").read_text())
    assert report["counts"] == {"vehicles": 2, "images": 1, "skipped": 1}
    meta = ImageMeta.load(out / f"{DAY}_{VID}.json")
    assert meta.source == f"{DAY}/{VID}/selected_frames.pcd"
    assert meta.selected_frames_aligned
    # no predictions at all: an empty prelabel is still written (it carries the GT)
    main(
        [
            "-q",
            "to-prelabel",
            str(out),
            str(data["tmp"] / "none"),
            "--pcd-dir",
            str(data["pcd_dir"]),
            "--prelabel-dir",
            str(data["tmp"] / "pl"),
        ]
    )
    doc = json.loads((data["tmp"] / "pl" / DAY / f"{VID}.prelabel.json").read_text())
    assert doc["axles"] == [] and doc["ground_truth"] is not None


def test_other_transform_is_skipped(data):
    (data["pcd_dir"] / DAY / VID / "transform.json").write_text(json.dumps({"matrix": [[2]]}))
    out = data["tmp"] / "r"
    main(["-q", "render", str(data["pcd_dir"]), "--out", str(out), "-j", "1"])
    reasons = {s["skipped"] for s in json.loads((out / "report.json").read_text())["skipped"]}
    assert "other_transform" in reasons
    main(
        [
            "-q",
            "render",
            str(data["pcd_dir"]),
            "--out",
            str(out),
            "-j",
            "1",
            "--allow-other-transform",
        ]
    )
    assert (out / f"{DAY}_{VID}.png").is_file()
