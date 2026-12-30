"""`axel-yolo train` and `compare-runs`, with a fake `yolo` executable instead of Ultralytics."""

import csv
import json
import sys
from pathlib import Path

import pytest

from axel_yolo.cli import main
from axel_yolo.train import (
    Dataset,
    default_group,
    find_datasets,
    find_runs,
    free_dir,
    parse_train_args,
    plan_runs,
    summarize,
    yolo_command,
)

HEADER = ["epoch", "time", "metrics/mAP50(B)", "metrics/mAP50-95(B)", "metrics/precision(M)",
          "metrics/recall(M)", "metrics/mAP50(M)", "metrics/mAP50-95(M)"]  # fmt: skip

# Stands in for `yolo segment train`: writes args.yaml and results.csv into project/name like
# Ultralytics, refuses a folder that exists, and fails for datasets named "broken".
FAKE_YOLO = """\
import sys
from pathlib import Path

kv = dict(a.split("=", 1) for a in sys.argv[3:])
assert sys.argv[1:3] == ["segment", "train"], sys.argv
run = Path(kv["project"]) / kv["name"]
if run.exists() or not run.is_absolute() or kv["exist_ok"] != "False":
    sys.exit(9)
run.mkdir(parents=True)
single = kv["single_cls"] == "True"
args = dict(kv, single_cls=str(single).lower(), task="segment", mode="train")
(run / "args.yaml").write_text("".join(f"{k}: {v}\\n" for k, v in args.items()))
dataset = Path(kv["data"]).parent.name
if dataset == "broken":
    sys.exit(3)
best = {"a": 0.5, "b": 0.7}[dataset] + (0.1 if single else 0.0)
header = HEADER
rows = [[1, 60, 0.3, 0.2, 0.4, 0.4, 0.3, 0.2], [2, 120, 0.8, best - 0.1, 0.9, 0.8, 0.9, best],
        [3, 180, 0.8, best, 0.9, 0.8, 0.9, best - 0.05]]
lines = [",".join(f"{h:>25}" for h in header)]  # padded as in older Ultralytics
lines += [",".join(f"{v:>25}" for v in r) for r in rows]
(run / "results.csv").write_text("\\n".join(lines) + "\\n")
"""


def make_dataset(root: Path, name: str) -> Path:
    (root / name).mkdir(parents=True)
    (root / name / "data.yaml").write_text(f"path: {root / name}\n")
    return root / name


@pytest.fixture
def fake_yolo(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    exe = bin_dir / "yolo"
    exe.write_text(f"#!{sys.executable}\nHEADER = {HEADER!r}\n{FAKE_YOLO}")
    exe.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{Path(sys.executable).parent}")
    return exe


def test_find_datasets(tmp_path):
    variants = tmp_path / "variants"
    a, b = make_dataset(variants, "a"), make_dataset(variants, "b")
    other = make_dataset(tmp_path / "other", "a")
    assert [d.label for d in find_datasets([variants])] == ["a", "b"]
    # a folder, a data.yaml, and the same dataset twice
    found = find_datasets([a, b / "data.yaml", a / "data.yaml"])
    assert found == [Dataset("a", (a / "data.yaml").resolve()), Dataset("b", b / "data.yaml")]
    assert default_group(found) == "variants"
    assert default_group(find_datasets([a])) == "a"
    with pytest.raises(ValueError, match="two datasets named 'a'"):
        find_datasets([variants, other])
    with pytest.raises(ValueError, match="not found"):
        find_datasets([tmp_path / "missing"])
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="no data.yaml"):
        find_datasets([tmp_path / "empty"])


def test_plan_runs(tmp_path):
    ds = find_datasets([make_dataset(tmp_path / "v", "aggregate-refl_depth")])
    runs = plan_runs(ds, ["yolo26n-seg.pt", "w/yolo26s-seg.pt"], "both", tmp_path / "g")
    assert [r.name for r in runs] == [
        "aggregate-refl_depth_yolo26n_2cls",
        "aggregate-refl_depth_yolo26n_1cls",
        "aggregate-refl_depth_yolo26s_2cls",
        "aggregate-refl_depth_yolo26s_1cls",
    ]
    assert [r.single_cls for r in runs] == [False, True, False, True]
    assert all(r.dir.parent == (tmp_path / "g").resolve() for r in runs)
    assert len(plan_runs(ds, ["yolo26n-seg.pt"], "on", tmp_path / "g")) == 1
    with pytest.raises(ValueError, match="same run name"):
        plan_runs(ds, ["yolo26n-seg.pt", "other/yolo26n-seg.pt"], "off", tmp_path / "g")
    # a taken folder gets -2, -3, ... as in Ultralytics
    (tmp_path / "g").mkdir()
    assert free_dir(tmp_path / "g") == tmp_path / "g-2"
    (tmp_path / "g-2").mkdir()
    assert free_dir(tmp_path / "g") == tmp_path / "g-3"
    (tmp_path / "g" / runs[0].name).mkdir()
    assert plan_runs(ds, ["yolo26n-seg.pt"], "off", tmp_path / "g")[0].name == f"{runs[0].name}-2"


def test_command(tmp_path):
    args = parse_train_args(["epochs=5", "imgsz=960", "lr0=0.01"])
    assert args == {"imgsz": "960", "rect": "True", "epochs": "5", "lr0": "0.01"}
    for key in ("name", "project", "exist_ok", "single_cls", "data", "model", "resume"):
        with pytest.raises(ValueError, match=f"{key}= is set by"):
            parse_train_args([f"{key}=x"])
    ds = find_datasets([make_dataset(tmp_path, "a")])
    [run] = plan_runs(ds, ["yolo26n-seg.pt"], "on", Path("rel/g"))
    cmd = yolo_command(run, args)
    assert cmd[:3] == ["yolo", "segment", "train"]
    assert f"data={(tmp_path / 'a' / 'data.yaml').resolve()}" in cmd
    assert f"project={Path('rel/g').resolve()}" in cmd  # absolute: Ultralytics nests relative ones
    assert {"name=a_yolo26n_1cls", "exist_ok=False", "single_cls=True", "epochs=5"} <= set(cmd)


def test_cli_dry_run(tmp_path, capsys):
    v = tmp_path / "variants"
    make_dataset(v, "a"), make_dataset(v, "b")
    out = tmp_path / "runs" / "g"
    # key=value after options, and --single-cls alone means on
    main(["train", str(v), "--out", str(out), "--dry-run", "--single-cls", "epochs=1"])
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == f"group: {out}"
    assert len(lines) == 3 and all("single_cls=True" in x and "epochs=1" in x for x in lines[1:])
    assert not (tmp_path / "runs").exists()
    for bad in (["--single-cls", "maybe"], ["name=x"], ["--frobnicate"], []):
        with pytest.raises(SystemExit):
            main(["train", *([str(v)] if bad else []), "--dry-run", *bad])
    with pytest.raises(SystemExit):  # extra positionals stay an error for the other commands
        main(["render", "x", "--out", "y", "extra"])


def test_train_and_compare(tmp_path, fake_yolo, capsys):
    v = tmp_path / "variants"
    for name in ("a", "b", "broken"):
        make_dataset(v, name)
    out = tmp_path / "runs" / "variants"
    cmd = ["-q", "train", str(v), "--out", str(out), "--single-cls", "both", "epochs=3"]
    with pytest.raises(SystemExit) as e:  # one dataset fails: the others still train
        main(cmd)
    assert e.value.code == 1
    manifest = json.loads((out / "train.json").read_text())
    status = {r["name"]: r["status"] for r in manifest["runs"]}
    assert status == {
        "a_yolo26n_2cls": "done",
        "a_yolo26n_1cls": "done",
        "b_yolo26n_2cls": "done",
        "b_yolo26n_1cls": "done",
        "broken_yolo26n_2cls": "failed:3",
        "broken_yolo26n_1cls": "failed:3",
    }
    with (out / "summary.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [r["run"] for r in rows] == [
        "b_yolo26n_1cls", "b_yolo26n_2cls", "a_yolo26n_1cls", "a_yolo26n_2cls"
    ]  # fmt: skip
    assert rows[0]["best_epoch"] == "2" and rows[0]["epochs"] == "3"
    assert rows[0]["epochs_planned"] == "3"
    assert float(rows[0]["mask_map50_95"]) == pytest.approx(0.8)
    assert (rows[0]["classes"], rows[1]["classes"]) == ("1", "2")
    summary = json.loads((out / "summary.json").read_text())
    assert [s["skipped"] for s in summary["skipped"]] == ["failed:3", "failed:3"]
    table = capsys.readouterr().out
    assert "b_yolo26n_1cls" in table and "note: a 2-class run's mAP is the mean" in table
    assert "skipped broken_yolo26n_2cls: failed:3" in table

    # the same call again: a new group, the first one stays as it is
    with pytest.raises(SystemExit):
        main(cmd)
    assert (out.parent / "variants-2" / "a_yolo26n_2cls" / "results.csv").is_file()
    assert json.loads((out / "train.json").read_text()) == manifest

    # compare-runs over everything below runs/, and a single run folder
    main(["compare-runs", str(tmp_path / "runs"), "--out", str(tmp_path / "cmp")])
    table = capsys.readouterr().out
    assert "variants-2/b_yolo26n_1cls" in table
    assert "skipped variants/broken_yolo26n_1cls: no results.csv" in table
    summary = json.loads((tmp_path / "cmp" / "summary.json").read_text())
    assert len(summary["runs"]) == 8 and len(summary["skipped"]) == 4
    main(["compare-runs", str(out / "a_yolo26n_2cls")])
    assert capsys.readouterr().out.splitlines()[2].startswith("a_yolo26n_2cls ")


def test_compare_older_runs(tmp_path):
    """Runs trained without the helper: no train.json, padded columns, a run with no epoch yet."""
    old = tmp_path / "segment" / "train"
    old.mkdir(parents=True)
    (old / "args.yaml").write_text(
        "task: segment\nmode: train\nmodel: yolo26n-seg.pt\ndata: /d/aggregate-depth/data.yaml\n"
        "epochs: 100\nsingle_cls: false\nimgsz: 1280\nnames:\n  - x\n"
    )
    (old / "results.csv").write_text(
        "  epoch,  time,  metrics/mAP50-95(M),  metrics/mAP50(M)\n"
        "1, 30.5, 0.4, 0.6\n2, 61.0, nan, nan\n3, 4000, 0.5, 0.7\n"
    )
    (tmp_path / "segment" / "train2").mkdir()
    (tmp_path / "segment" / "train2" / "args.yaml").write_text("model: yolo26n-seg.pt\n")
    runs, skipped = find_runs([tmp_path / "segment"])
    assert skipped == [
        {"run": "train2", "dir": str(tmp_path / "segment" / "train2"), "skipped": "no results.csv"}
    ]
    [row] = summarize(runs)
    assert (row["run"], row["dataset"], row["model"], row["classes"]) == (
        "train", "aggregate-depth", "yolo26n", 2
    )  # fmt: skip
    assert (row["epochs"], row["epochs_planned"], row["best_epoch"]) == (3, 100, 3)
    assert (row["mask_map50_95"], row["box_map50"], row["time_s"]) == (0.5, None, 4000.0)
    with pytest.raises(ValueError, match="not a folder"):
        find_runs([tmp_path / "missing"])
