"""Command line: `axel-yolo dataset | render | to-prelabel | predict | compare | train |
compare-runs`."""

import argparse
import json
import shlex
import sys
from pathlib import Path

from axel_yolo import __version__
from axel_yolo.prelabel import MAX_OVERLAP
from axel_yolo.render import COLORS, DEPTH_BEYOND_MODES, POINTS, RenderParams

_DEFAULT = RenderParams()


def _progress(quiet: bool):
    if quiet:
        return None

    def show(i: int, n: int, info: dict) -> None:
        what = info.get("skipped")
        tail = f"skipped: {what}" if what else "ok"
        name = f"{info.get('day', '')}/{info.get('vehicle_id', info.get('file', ''))}"
        print(f"[{i}/{n}] {name} {tail}", file=sys.stderr, flush=True)

    return show


def _render_args(p: argparse.ArgumentParser, variant: bool = True) -> None:
    g = p.add_argument_group("rendering")
    g.add_argument("--px-per-m", type=float, default=100.0, help="image scale (default 100)")
    g.add_argument(
        "--point-size", type=float, default=1.0, help="point size multiplier (default 1)"
    )
    if variant:
        g.add_argument(
            "--points",
            choices=POINTS,
            default=_DEFAULT.points,
            help="point source (default selected_frames); use the same as for training",
        )
        g.add_argument(
            "--color",
            choices=COLORS,
            default=_DEFAULT.color,
            help="colour mode (default reflectivity); use the same as for training",
        )
    g.add_argument(
        "--depth-window",
        type=float,
        nargs=2,
        metavar=("NEAR", "FAR"),
        default=_DEFAULT.depth_window,
        help="depth colours: metres behind the near side, near end first "
        f"(default {_DEFAULT.depth_window[0]} {_DEFAULT.depth_window[1]})",
    )
    g.add_argument(
        "--depth-ref-half-width",
        type=float,
        default=_DEFAULT.depth_ref_half_width,
        metavar="M",
        help="near-side reference taken over ±M metres along the vehicle; 0: one for the whole "
        f"vehicle (default {_DEFAULT.depth_ref_half_width})",
    )
    g.add_argument(
        "--depth-beyond",
        choices=DEPTH_BEYOND_MODES,
        default=_DEFAULT.depth_beyond,
        help="points deeper than the window: one grey (dim, default) or not drawn (hide)",
    )
    g.add_argument(
        "--allow-other-transform",
        action="store_true",
        help="also use selected_frames.pcd whose transform.json matrix differs from the "
        "aggregate's",
    )


def _overlap_arg(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--max-overlap",
        type=float,
        default=MAX_OVERLAP,
        help="drop a detection whose circle overlaps a more confident one, of any class, by more "
        f"than this share of the smaller circle (default {MAX_OVERLAP}; 1 = keep all)",
    )


def _params(a: argparse.Namespace) -> RenderParams:
    return RenderParams(
        px_per_m=a.px_per_m,
        point_size=a.point_size,
        points=getattr(a, "points", _DEFAULT.points),
        color=getattr(a, "color", _DEFAULT.color),
        depth_window=tuple(a.depth_window),
        depth_beyond=a.depth_beyond,
        depth_ref_half_width=a.depth_ref_half_width,
    )


def _variants(parser: argparse.ArgumentParser, specs: list[str] | None):
    from axel_yolo.dataset import parse_variants

    try:
        return parse_variants(specs) if specs else None
    except ValueError as e:
        parser.error(str(e))


def _summary(report: dict) -> None:
    counts = report.get("counts")
    if counts is None:
        counts = {k: len(v) for k, v in report.items() if isinstance(v, list)}
    reasons: dict[str, int] = {}
    for s in report.get("skipped", []):
        reasons[s["skipped"]] = reasons.get(s["skipped"], 0) + 1
    print(json.dumps({"counts": counts, "skipped_by_reason": reasons}, indent=2))


def _train(parser: argparse.ArgumentParser, a: argparse.Namespace, inputs: list[str]) -> None:
    from axel_yolo import train as t

    paths = [Path(x) for x in inputs if not t.KEY_VALUE.match(x)]
    if not paths:
        parser.error("train: no datasets given")
    try:
        args = t.parse_train_args([x for x in inputs if t.KEY_VALUE.match(x)])
        datasets = t.find_datasets(paths)
        group = t.free_dir((a.out or t.RUNS_DIR / t.default_group(datasets)).resolve())
        runs = t.plan_runs(datasets, a.model or [t.DEFAULT_MODEL], a.single_cls, group)
    except ValueError as e:
        parser.error(f"train: {e}")
    if a.dry_run:
        print(f"group: {group}")
        for r in runs:
            print(shlex.join(t.yolo_command(r, args)))
        return
    manifest = t.train_runs(runs, group, args, t.yolo_executable(), quiet=a.quiet)
    found, skipped = t.group_runs(manifest)
    rows = t.summarize(found)
    t.write_summary(rows, skipped, group)
    print(t.format_table(rows, skipped))
    print(f"\n{group}")
    if manifest["interrupted"]:
        raise SystemExit(130)
    if any(e["status"] != "done" for e in manifest["runs"]):
        raise SystemExit(1)


def _compare_runs(parser: argparse.ArgumentParser, a: argparse.Namespace) -> None:
    from axel_yolo import train as t

    try:
        found, skipped = t.find_runs(a.paths)
    except ValueError as e:
        parser.error(f"compare-runs: {e}")
    rows = t.summarize(found)
    if a.out:
        t.write_summary(rows, skipped, a.out)
    print(t.format_table(rows, skipped))


SINGLE_CLS_MODES = ("off", "on", "both")


def _single_cls_alone(argv: list[str]) -> list[str]:
    """`--single-cls` without a mode means on, also when a dataset or key=value follows it
    (argparse would take that for the mode)."""
    return [
        "--single-cls=on"
        if t == "--single-cls" and (i + 1 == len(argv) or argv[i + 1] not in SINGLE_CLS_MODES)
        else t
        for i, t in enumerate(argv)
    ]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="axel-yolo",
        description="axel-labeler export <-> Ultralytics YOLO instance segmentation",
    )
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("-q", "--quiet", action="store_true", help="no per-vehicle progress")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("dataset", help="export folder -> YOLO segmentation dataset")
    p.add_argument("export_dir", type=Path, help="EXPORT_DIR/<timestamp> with manifest.json")
    p.add_argument("--out", type=Path, required=True, help="dataset folder")
    p.add_argument("--pcd-dir", type=Path, required=True, help="PCD_DIR")
    p.add_argument(
        "--status",
        nargs="+",
        default=["ok"],
        choices=["ok", "not_ok", "bad_data", "unreviewed"],
        help="review statuses to use (default: ok)",
    )
    p.add_argument("--val-fraction", type=float, default=0.2)
    p.add_argument("--seed", default="", help="changes the train/val split")
    p.add_argument("-j", "--jobs", type=int, help="worker processes (default: all cores)")
    p.add_argument(
        "--variants",
        nargs="+",
        metavar="VARIANT",
        help="one dataset per variant in OUT/<points>-<color>: 'all' or <points>:<color> "
        "(e.g. aggregate:depth); overrides --points/--color",
    )
    _render_args(p)

    p = sub.add_parser("render", help="PCD_DIR -> side-view images + metadata (no labels needed)")
    p.add_argument("pcd_dir", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--day", nargs="+", help="only these day folders (YYYY-MM-DD)")
    p.add_argument("--skip-done", action="store_true", help="skip vehicles rendered already")
    p.add_argument("-j", "--jobs", type=int, help="worker processes (default: all cores)")
    _render_args(p)

    p = sub.add_parser("to-prelabel", help="YOLO txt predictions of rendered images -> prelabels")
    p.add_argument("renders", type=Path, help="output folder of `axel-yolo render`")
    p.add_argument("predictions", type=Path, help="folder with <name>.txt (save_txt=True)")
    p.add_argument("--pcd-dir", type=Path, required=True, help="PCD_DIR (ground truth, sha256)")
    p.add_argument(
        "--prelabel-dir", type=Path, required=True, help="writes <day>/<uuid>.prelabel.json"
    )
    p.add_argument("--conf", type=float, default=0.25, help="minimum confidence (default 0.25)")
    _overlap_arg(p)
    p.add_argument("--skip-done", action="store_true", help="keep existing prelabel files")

    p = sub.add_parser("predict", help="PCD_DIR -> prelabels with a trained YOLO model")
    p.add_argument("pcd_dir", type=Path)
    p.add_argument("--weights", type=Path, required=True, help="trained model, e.g. best.pt")
    p.add_argument(
        "--prelabel-dir", type=Path, required=True, help="writes <day>/<uuid>.prelabel.json"
    )
    p.add_argument("--day", nargs="+", help="only these day folders (YYYY-MM-DD)")
    p.add_argument("--conf", type=float, default=0.25, help="minimum confidence (default 0.25)")
    _overlap_arg(p)
    p.add_argument("--imgsz", type=int, default=1280, help="inference size (default 1280)")
    p.add_argument("--device", help="e.g. cpu, 0")
    p.add_argument("--skip-done", action="store_true", help="keep existing prelabel files")
    p.add_argument("--save-renders", type=Path, help="also save the rendered images here")
    _render_args(p)

    p = sub.add_parser("compare", help="export -> sheets comparing the image variants per vehicle")
    p.add_argument("export_dir", type=Path, help="EXPORT_DIR/<timestamp> with manifest.json")
    p.add_argument("--out", type=Path, required=True, help="sheet folder")
    p.add_argument("--pcd-dir", type=Path, required=True, help="PCD_DIR")
    p.add_argument(
        "--status",
        nargs="+",
        default=["ok"],
        choices=["ok", "not_ok", "bad_data", "unreviewed"],
        help="review statuses to use (default: ok)",
    )
    p.add_argument(
        "--variants",
        nargs="+",
        default=["all"],
        metavar="VARIANT",
        help="'all' (default) or <points>:<color> ...",
    )
    _render_args(p, variant=False)

    p = sub.add_parser(
        "train",
        help="train several datasets one after another, with semantic run names",
        description="Trains every dataset with every model (and class mode), each in its own "
        "`yolo segment train` process, into a new group folder: "
        "<out>/<dataset>_<model>_<2cls|1cls>. A taken folder gets -2, -3, ...; nothing is "
        "overwritten. Then compares the runs.",
    )
    p.add_argument(
        "inputs",
        nargs="+",
        metavar="DATASET | KEY=VALUE",
        help="data.yaml, a dataset folder or a --variants root; key=value goes to Ultralytics "
        "(e.g. epochs=100 batch=8 device=0; defaults imgsz=1280 rect=True)",
    )
    p.add_argument(
        "--model",
        action="append",
        help="model to start from; repeat to compare models (default yolo26n-seg.pt)",
    )
    p.add_argument(
        "--single-cls",
        nargs="?",
        const="on",
        default="off",
        choices=SINGLE_CLS_MODES,
        help="single_cls=True: off (default), on (alone: --single-cls), or both (each dataset "
        "twice)",
    )
    p.add_argument(
        "--out",
        type=Path,
        help="group folder (default runs/segment/<the datasets' common folder>); a taken one "
        "gets -2, -3, ...",
    )
    p.add_argument("--dry-run", action="store_true", help="print the commands, train nothing")

    p = sub.add_parser(
        "compare-runs",
        help="table of Ultralytics training runs (best epoch by mask mAP50-95)",
    )
    p.add_argument(
        "paths", nargs="+", type=Path, help="run folders, or folders to search for runs below"
    )
    p.add_argument("--out", type=Path, help="also write summary.csv and summary.json here")

    a, extra = parser.parse_known_args(_single_cls_alone(sys.argv[1:] if argv is None else argv))
    if extra and (a.cmd != "train" or any(t.startswith("-") for t in extra)):
        parser.error(f"unrecognized arguments: {' '.join(extra)}")
    if a.cmd == "train":
        _train(parser, a, a.inputs + extra)
        return
    if a.cmd == "compare-runs":
        _compare_runs(parser, a)
        return
    progress = _progress(a.quiet)

    if a.cmd == "dataset":
        from axel_yolo.dataset import build_dataset

        report = build_dataset(
            a.export_dir,
            a.out,
            pcd_dir=a.pcd_dir,
            statuses=a.status,
            val_fraction=a.val_fraction,
            seed=a.seed,
            params=_params(a),
            allow_other_transform=a.allow_other_transform,
            jobs=a.jobs,
            progress=progress,
            variants=_variants(parser, a.variants),
        )
    elif a.cmd == "compare":
        from axel_yolo.compare import compare

        report = compare(
            a.export_dir,
            a.out,
            pcd_dir=a.pcd_dir,
            statuses=a.status,
            variants=_variants(parser, a.variants),
            params=_params(a),
            allow_other_transform=a.allow_other_transform,
            progress=progress,
        )
    elif a.cmd == "render":
        from axel_yolo.infer import render_dir

        report = render_dir(
            a.pcd_dir,
            a.out,
            days=a.day,
            params=_params(a),
            allow_other_transform=a.allow_other_transform,
            skip_done=a.skip_done,
            jobs=a.jobs,
            progress=progress,
        )
    elif a.cmd == "to-prelabel":
        from axel_yolo.infer import predictions_to_prelabels

        report = predictions_to_prelabels(
            a.renders,
            a.predictions,
            a.pcd_dir,
            a.prelabel_dir,
            min_conf=a.conf,
            max_overlap=a.max_overlap,
            skip_done=a.skip_done,
            progress=progress,
        )
    else:
        from axel_yolo.infer import predict

        report = predict(
            a.weights,
            a.pcd_dir,
            a.prelabel_dir,
            days=a.day,
            min_conf=a.conf,
            max_overlap=a.max_overlap,
            imgsz=a.imgsz,
            device=a.device,
            params=_params(a),
            allow_other_transform=a.allow_other_transform,
            skip_done=a.skip_done,
            save_renders=a.save_renders,
            progress=progress,
        )
    _summary(report)


if __name__ == "__main__":
    main()
