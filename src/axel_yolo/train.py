"""Train several datasets with Ultralytics, and compare the runs.

- `plan_runs` + `train_runs` (`axel-yolo train`): one `yolo segment train` process per dataset,
  model and class mode, one after another, into a new group folder. The runs get semantic names,
  `<dataset>_<model>_<2cls|1cls>`, and no folder is written twice: a group or run folder that
  exists already gets `-2`, `-3`, … as Ultralytics does it.
- `find_runs` + `summarize` (`axel-yolo compare-runs`): a table over Ultralytics runs, from
  their `args.yaml` and `results.csv`, so it also covers runs that were trained without the helper.
  It needs neither Ultralytics nor PyYAML.

Ultralytics nests a relative `project` under its `runs_dir` setting and `<task>/`. The helper
passes it as an absolute path, so each run lands exactly in `<group>/<name>`.
"""

import csv
import io
import math
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

from axel_yolo import CLASS_NAMES, __version__
from axel_yolo.axel_io import write_json_atomic

DEFAULT_MODEL = "yolo26n-seg.pt"
DEFAULT_ARGS = {"imgsz": "1280", "rect": "True"}
RUNS_DIR = Path("runs/segment")
KEY_VALUE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
"""An Ultralytics `key=value` argument, as opposed to a dataset path."""

RESERVED = {
    "data": "give the datasets as arguments",
    "model": "use --model",
    "project": "use --out",
    "name": "runs are named after dataset, model and classes",
    "exist_ok": "runs are never overwritten",
    "single_cls": "use --single-cls",
    "mode": "this is train",
    "task": "this is segment",
    "resume": "resume a run with `yolo segment train resume model=<run>/weights/last.pt`",
}
"""Ultralytics arguments the helper sets itself, with what to do instead."""

SINGLE_CLS = {"off": (False,), "on": (True,), "both": (False, True)}

METRICS = {
    "mask_map50_95": "metrics/mAP50-95(M)",
    "mask_map50": "metrics/mAP50(M)",
    "mask_precision": "metrics/precision(M)",
    "mask_recall": "metrics/recall(M)",
    "box_map50_95": "metrics/mAP50-95(B)",
    "box_map50": "metrics/mAP50(B)",
}
"""Summary field -> results.csv column. The best epoch is the one with the best mask mAP50-95."""


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


# --- planning ---


@dataclass(frozen=True)
class Dataset:
    label: str
    data: Path  # data.yaml, absolute


@dataclass(frozen=True)
class Run:
    name: str
    dir: Path  # <group>/<name>, absolute
    dataset: str
    data: Path
    model: str
    single_cls: bool


def dataset_label(data_yaml: Path) -> str:
    """`aggregate-depth` for `…/aggregate-depth/data.yaml`; the stem for other yaml names."""
    return data_yaml.parent.name if data_yaml.name == "data.yaml" else data_yaml.stem


def model_label(model: str) -> str:
    """`yolo26n` for `yolo26n-seg.pt`: the file stem without `-seg`."""
    stem = Path(model).stem
    return stem.removesuffix("-seg") or stem


def classes_tag(single_cls: bool) -> str:
    return "1cls" if single_cls else f"{len(CLASS_NAMES)}cls"


def find_datasets(paths: list[Path]) -> list[Dataset]:
    """Each path is a data.yaml, a dataset folder with one, or a folder whose subfolders hold one
    (the `--variants` root)."""
    found: list[Path] = []
    for p in paths:
        if p.is_file():
            found.append(p)
        elif (p / "data.yaml").is_file():
            found.append(p / "data.yaml")
        elif p.is_dir():
            subs = sorted(d / "data.yaml" for d in p.iterdir() if (d / "data.yaml").is_file())
            if not subs:
                raise ValueError(f"{p}: no data.yaml in it or in its subfolders")
            found += subs
        else:
            raise ValueError(f"{p}: not found")
    by_label: dict[str, Path] = {}
    for f in found:
        f = f.resolve()
        label = dataset_label(f)
        if by_label.setdefault(label, f) != f:
            raise ValueError(
                f"two datasets named {label!r}: {by_label[label]} and {f}; train them separately"
            )
    return [Dataset(label, f) for label, f in by_label.items()]


def default_group(datasets: list[Dataset]) -> str:
    """The name of the datasets' common folder: the variants root, or the one dataset's folder."""
    common = Path(os.path.commonpath([d.data.parent for d in datasets]))
    return common.name or "train"


def free_dir(path: Path) -> Path:
    """`path`, or else the first of `path-2`, `path-3`, … that does not exist (as Ultralytics
    names a run whose folder is taken)."""
    if not path.exists():
        return path
    n = 2
    while (p := path.with_name(f"{path.name}-{n}")).exists():
        n += 1
    return p


def parse_train_args(tokens: list[str]) -> dict[str, str]:
    """`key=value` tokens over DEFAULT_ARGS; keys the helper sets itself are refused."""
    args = dict(DEFAULT_ARGS)
    for t in tokens:
        if not KEY_VALUE.match(t):
            raise ValueError(f"{t!r}: expected key=value")
        k, _, v = t.partition("=")
        if k in RESERVED:
            raise ValueError(f"{k}= is set by axel-yolo train: {RESERVED[k]}")
        args[k] = v
    return args


def plan_runs(
    datasets: list[Dataset], models: list[str], single_cls: str, group: Path
) -> list[Run]:
    """One run per dataset, model and class mode (`off`, `on`, `both`), in `group`."""
    labels: dict[str, str] = {}
    for m in models:
        if labels.setdefault(model_label(m), m) != m:
            raise ValueError(f"models {labels[model_label(m)]!r} and {m!r} get the same run name")
    group = group.resolve()
    runs = []
    for d in datasets:
        for m in dict.fromkeys(models):
            for sc in SINGLE_CLS[single_cls]:
                name = f"{d.label}_{model_label(m)}_{classes_tag(sc)}"
                run_dir = free_dir(group / name)
                runs.append(Run(run_dir.name, run_dir, d.label, d.data, m, sc))
    return runs


def yolo_command(run: Run, args: dict[str, str], exe: str = "yolo") -> list[str]:
    return [
        exe,
        "segment",
        "train",
        f"data={run.data}",
        f"model={run.model}",
        f"project={run.dir.parent}",
        f"name={run.dir.name}",
        "exist_ok=False",
        f"single_cls={run.single_cls}",
        *(f"{k}={v}" for k, v in args.items()),
    ]


# --- training ---


def yolo_executable() -> str:
    exe = shutil.which("yolo")
    if exe is None:
        raise SystemExit("train needs Ultralytics: install with `uv sync --extra yolo`")
    return exe


def train_runs(
    runs: list[Run], group: Path, args: dict[str, str], exe: str, quiet: bool = False
) -> dict:
    """Train the runs one after another, each in its own `yolo` process. A failed run does not stop
    the others; Ctrl-C stops them all. `<group>/train.json` is rewritten after every change."""
    group = group.resolve()
    group.mkdir(parents=True)  # a new group: never into an earlier call's folder
    manifest = {
        "created_at": _now(),
        "tool": {"name": "axel-yolo", "version": __version__},
        "group": str(group),
        "yolo_args": args,
        "runs": [
            {
                "name": r.name,
                "dir": str(r.dir),
                "dataset": r.dataset,
                "data": str(r.data),
                "model": r.model,
                "single_cls": r.single_cls,
                "command": yolo_command(r, args, exe),
                "status": "pending",
            }
            for r in runs
        ],
        "interrupted": False,
    }
    path = group / "train.json"
    write_json_atomic(path, manifest)
    for i, entry in enumerate(manifest["runs"]):
        free = free_dir(runs[i].dir)  # in case something took the folder since the plan
        run = replace(runs[i], name=free.name, dir=free)
        if run.dir != runs[i].dir:
            entry.update(name=run.name, dir=str(run.dir), command=yolo_command(run, args, exe))
        if not quiet:
            print(f"== [{i + 1}/{len(runs)}] {run.name}", file=sys.stderr, flush=True)
        entry["status"] = "running"
        write_json_atomic(path, manifest)
        try:
            rc = subprocess.run(entry["command"]).returncode
        except KeyboardInterrupt:
            entry["status"] = "interrupted"
            manifest["interrupted"] = True
            write_json_atomic(path, manifest)
            break
        entry["status"] = "done" if rc == 0 else f"failed:{rc}"
        write_json_atomic(path, manifest)
    return manifest


# --- comparison ---


def read_args_yaml(path: Path) -> dict[str, str]:
    """The top-level `key: value` lines of Ultralytics' flat args.yaml, as strings."""
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line[0] in " \t#-":
            continue
        k, sep, v = line.partition(":")
        if sep:
            out[k.strip()] = v.strip().strip("'\"")
    return out


def _float(v: str | None) -> float | None:
    try:
        f = float(v.strip())  # type: ignore[union-attr]
    except (AttributeError, ValueError):
        return None
    return None if math.isnan(f) else f


def read_results(path: Path) -> list[dict[str, float | None]]:
    """results.csv as numbers per epoch, column names stripped (older versions pad them)."""
    with path.open(newline="", encoding="utf-8") as f:
        return [
            {k.strip(): _float(v) for k, v in row.items() if k is not None}
            for row in csv.DictReader(f)
        ]


def _rel(run_dir: Path, base: Path) -> str:
    try:
        return run_dir.relative_to(base).as_posix()
    except ValueError:
        return str(run_dir)


def read_run(run_dir: Path, base: Path) -> dict:
    """One summary row: the run's settings and its best epoch by mask mAP50-95."""
    args = read_args_yaml(run_dir / "args.yaml")
    results = read_results(run_dir / "results.csv")
    best = max(
        (r for r in results if r.get(METRICS["mask_map50_95"]) is not None),
        key=lambda r: r[METRICS["mask_map50_95"]],
        default=None,
    )
    single = args.get("single_cls", "").lower() == "true"
    last_epoch = results[-1].get("epoch") if results else None
    best_epoch = best.get("epoch") if best else None
    return {
        "run": _rel(run_dir, base),
        "dataset": dataset_label(Path(args["data"])) if args.get("data") else "",
        "model": model_label(args.get("model", "")),
        "classes": 1 if single else len(CLASS_NAMES),
        "imgsz": args.get("imgsz", ""),
        "epochs": int(last_epoch) if last_epoch is not None else len(results),
        "epochs_planned": int(_float(args.get("epochs")) or 0) or None,
        "best_epoch": int(best_epoch) if best_epoch is not None else None,
        **{k: (best.get(col) if best else None) for k, col in METRICS.items()},
        "time_s": results[-1].get("time") if results else None,
        "dir": str(run_dir),
    }


def find_runs(paths: list[Path]) -> tuple[list[tuple[Path, Path]], list[dict]]:
    """(run folder, folder its name is relative to) for each run in or below the paths, and the
    folders that look like runs but lack args.yaml or results.csv."""
    found: dict[Path, Path] = {}
    for p in paths:
        if not p.is_dir():
            raise ValueError(f"{p}: not a folder")
        p = p.resolve()
        if (p / "results.csv").is_file() or (p / "args.yaml").is_file():
            found.setdefault(p, p.parent)
            continue
        dirs = {f.parent for name in ("results.csv", "args.yaml") for f in p.rglob(name)}
        for d in sorted(dirs):
            found.setdefault(d, p)
    runs, skipped = [], []
    for d, base in found.items():
        missing = [n for n in ("args.yaml", "results.csv") if not (d / n).is_file()]
        if missing:
            skipped.append({"run": _rel(d, base), "dir": str(d), "skipped": f"no {missing[0]}"})
        else:
            runs.append((d, base))
    return runs, skipped


def group_runs(manifest: dict) -> tuple[list[tuple[Path, Path]], list[dict]]:
    """The runs of a `train_runs` manifest, as `find_runs` gives them."""
    group = Path(manifest["group"])
    runs, skipped = [], []
    for e in manifest["runs"]:
        d = Path(e["dir"])
        if (d / "args.yaml").is_file() and (d / "results.csv").is_file():
            runs.append((d, group))
        else:
            why = e["status"] if e["status"] != "done" else "no results.csv"
            skipped.append({"run": e["name"], "dir": e["dir"], "skipped": why})
    return runs, skipped


def summarize(runs: list[tuple[Path, Path]]) -> list[dict]:
    """Rows sorted by mask mAP50-95, best first; runs without it last."""
    rows = [read_run(d, base) for d, base in runs]
    return sorted(rows, key=lambda r: (r["mask_map50_95"] is None, -(r["mask_map50_95"] or 0)))


def _duration(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    m = round(seconds / 60)
    return f"{m // 60}h{m % 60:02d}m" if m >= 60 else f"{m}m"


def _num(v: float | None) -> str:
    return "-" if v is None else f"{v:.3f}"


TABLE = (
    ("run", lambda r: r["run"]),
    ("dataset", lambda r: r["dataset"]),
    ("model", lambda r: r["model"]),
    ("cls", lambda r: str(r["classes"])),
    ("imgsz", lambda r: str(r["imgsz"])),
    ("epochs", lambda r: f"{r['epochs']}/{r['epochs_planned'] or '?'}"),
    ("best", lambda r: "-" if r["best_epoch"] is None else str(r["best_epoch"])),
    ("mask mAP50-95", lambda r: _num(r["mask_map50_95"])),
    ("mask mAP50", lambda r: _num(r["mask_map50"])),
    ("mask P", lambda r: _num(r["mask_precision"])),
    ("mask R", lambda r: _num(r["mask_recall"])),
    ("box mAP50-95", lambda r: _num(r["box_map50_95"])),
    ("box mAP50", lambda r: _num(r["box_map50"])),
    ("time", lambda r: _duration(r["time_s"])),
)
LEFT = 3  # the first columns are text, the others numbers


def format_table(rows: list[dict], skipped: list[dict] | None = None) -> str:
    """The rows as an aligned text table, the metrics of each run's best epoch."""
    if not rows:
        lines = ["no finished epochs found"]
    else:
        cells = [[h for h, _ in TABLE]] + [[f(r) for _, f in TABLE] for r in rows]
        widths = [max(len(row[i]) for row in cells) for i in range(len(TABLE))]
        lines = [
            "  ".join(
                c.ljust(w) if i < LEFT else c.rjust(w)
                for i, (c, w) in enumerate(zip(row, widths, strict=True))
            ).rstrip()
            for row in cells
        ]
        lines.insert(1, "  ".join("-" * w for w in widths))
        if len({r["classes"] for r in rows}) > 1:
            lines.append(
                f"note: a {len(CLASS_NAMES)}-class run's mAP is the mean over "
                f"{' and '.join(CLASS_NAMES)}, a 1-class run's takes all axles as one class: "
                "they do not measure the same"
            )
    for s in skipped or []:
        lines.append(f"skipped {s['run']}: {s['skipped']}")
    return "\n".join(lines)


def write_summary(rows: list[dict], skipped: list[dict], out: Path) -> None:
    """`out/summary.csv` and `out/summary.json` (regenerated: both derive from the runs)."""
    out.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else ["run"]
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    (out / "summary.csv").write_text(buf.getvalue(), encoding="utf-8")
    write_json_atomic(
        out / "summary.json",
        {
            "created_at": _now(),
            "tool": {"name": "axel-yolo", "version": __version__},
            "best_epoch_by": METRICS["mask_map50_95"],
            "runs": rows,
            "skipped": skipped,
        },
    )
