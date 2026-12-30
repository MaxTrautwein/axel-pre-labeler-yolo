# axel-yolo

Converts [axel-labeler](https://github.com/MaxTrautwein/axel-labeler) exports into an
[Ultralytics YOLO26](https://huggingface.co/Ultralytics/YOLO26) **instance segmentation** dataset,
and converts the model's predictions back into axel-labeler **prelabel** files.

- **One image per vehicle**, rendered from `<PCD_DIR>/<day>/<uuid>/selected_frames.pcd` (the
  selected frames in one cloud). Vehicles without one are skipped and listed in `report.json`.
- The image is the labeler's **side view**: y (along the vehicle, front on the right) against z (up),
  points coloured by **reflectivity**. The colouring follows the labeler's defaults: viridis, log
  scale over the 1st to 99th percentile of each vehicle, square points on the dark background.
  Unlike the app, the scale is fixed (`--px-per-m`, default 100), so wheels always have the same
  size in pixels.
- Classes: `0: axle`, `1: lift_axle` (the label `type`). Each axle circle `(y, z, radius)` becomes a
  64-vertex polygon.
- Back-conversion: each predicted mask outline is mapped to metres and fitted with a circle. The
  results are written as the **aggregate** prelabel `<prelabel_dir>/<day>/<uuid>.prelabel.json`,
  which the labeler imports like any prelabel. This works because selected_frames.pcd shares the
  aggregate's coordinates.
- The ground truth (`axle_space`) is read from `<uuid>.transform.json` (else
  `<uuid>/transform.json`), as axel-pre-labeler does. `x_min`/`x_max` are left `null`, and the
  labeler fits the depth.

selected_frames.pcd is only used when its `transform.json` `matrix` equals the aggregate's (as the
labeler checks it), so the labels fit the points. `--allow-other-transform` overrides this.

## Setup

```bash
uv sync                 # converter only
uv sync --extra yolo    # + Ultralytics / torch for training and `axel-yolo predict`
```

### GPU (CUDA 12.x)

On Linux and Windows, torch and torchvision come from the PyTorch **cu128** index
(`[tool.uv.sources]` in `pyproject.toml`). Those builds run on any CUDA 12 driver, CUDA 12.2
included. The PyPI wheels need a newer driver. Check it after `uv sync --extra yolo`:

```bash
uv run python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

This should print `…+cu128 12.8 True`. Then train with `device=0` and predict with
`axel-yolo predict … --device 0`. Without `--device`, the GPU is used whenever one is available.
A driver older than 12.8 runs these builds through CUDA's minor-version compatibility. If a CUDA
error mentions PTX or an unsupported toolchain, update the driver.

## Training data

```bash
uv run axel-yolo dataset /mnt/share/export/20260101-120000 --pcd-dir /mnt/share/pcd --out data/axles
```

- Takes the aggregate items of the export manifest (version 2) with `review_status` `ok`
  (`--status ok not_ok …` to change). Single-frame items are ignored.
- Writes `images/{train,val}/<day>_<uuid>.png`, `labels/{train,val}/<day>_<uuid>.txt`,
  `meta/<day>_<uuid>.json` (pixel ↔ metre mapping), `data.yaml` and `report.json`.
- The train/val split is deterministic per vehicle (`--val-fraction 0.2`, `--seed`).
- `--pcd-dir` is required.

Train with Ultralytics:

```bash
uv run yolo segment train data=data/axles/data.yaml model=yolo26n-seg.pt imgsz=1280 rect=True device=0
```

To train one class, with lift axles counted as axles, add `single_cls=True`. The dataset stays the
same:

```bash
uv run yolo segment train data=data/axles/data.yaml model=yolo26n-seg.pt imgsz=1280 rect=True device=0 single_cls=True
```

Such a model only predicts class 0, so `predict` and `to-prelabel` write every axle as `axle`. Lift
axles then have to be marked by hand in the labeler.

## Image variants

The image can be rendered from another point source and coloured another way. The defaults give the
images described above.

| Flag | Values |
|---|---|
| `--points` | `selected_frames` (default), `aggregate` (`<day>/<uuid>.pcd`: no transform check, so vehicles without selected frames are used too) |
| `--color` | `reflectivity` (default), `depth`, `refl_depth` |

- `depth` colours the depth behind the vehicle's near side. A narrow window around the wheels
  gets the whole turbo spectrum, so tyre, rim and hub get different colours. Nearer points are
  drawn over deeper ones, and anything deeper than the window is one grey.
  - The near side is the 99th percentile of x over the points up to 0.8 m high, within ±0.75 m
    along the vehicle. A trailer that runs further from the sensor than its tractor, or a body that
    stands out over the wheels, gets its own reference.
  - The window is −2 to 20 cm behind it (`--depth-window NEAR FAR`). `--depth-beyond hide` drops
    the deeper points instead of drawing them grey. `--depth-ref-half-width 0` takes one reference
    for the whole vehicle.
- `refl_depth`: the depth colour, darker for less reflective points.

Use the same flags for `render` and `predict` as for training. The prelabel's `tool_meta` and the
image metadata record `points` and `color`.

One dataset per variant, with the same vehicles and split in each (a vehicle that fails in any
variant is left out of all):

```bash
uv run axel-yolo dataset /mnt/share/export/20260101-120000 --out data/variants --variants all
uv run yolo segment train data=data/variants/aggregate-depth/data.yaml model=yolo26n-seg.pt imgsz=1280 rect=True device=0
```

`--variants` takes `all` or `<points>:<color> …`, e.g. `--variants selected_frames:reflectivity aggregate:depth`.

To compare the variants by eye:

```bash
uv run axel-yolo compare /mnt/share/export/20260101-120000 --pcd-dir /mnt/share/pcd --out data/compare
```

This writes, per vehicle, `<name>.png` (every variant, labelled axles drawn on) and
`<name>.axles.png` (close-ups of each axle in every variant).

## Comparing datasets

`axel-yolo train` trains several datasets one after another and then compares the runs:

```bash
uv run axel-yolo train data/variants epochs=100 device=0 --single-cls both
```

- A dataset is a `data.yaml`, a dataset folder or a `--variants` root (each of its subfolders).
- `key=value` goes to `yolo segment train` as it is. The defaults are `imgsz=1280 rect=True`. The
  helper sets `data`, `model`, `project`, `name`, `exist_ok` and `single_cls` itself.
- `--single-cls` trains with `single_cls=True`. `--single-cls both` trains every dataset twice, with
  2 classes and with 1.
- `--model` picks the model to start from (default `yolo26n-seg.pt`). Repeat it to compare models.
- `--dry-run` prints the commands and trains nothing.

The runs go into a new group folder, `runs/segment/<name>`. The name is that of the datasets'
common folder, e.g. `variants`, or set it with `--out`. Each run is named
`<dataset>_<model>_<2cls|1cls>`:

```
runs/segment/variants/
  aggregate-depth_yolo26n_2cls/    # an Ultralytics run: weights/best.pt, args.yaml, results.csv, …
  aggregate-depth_yolo26n_1cls/
  …
  train.json                       # the commands and the status of each run
  summary.csv, summary.json        # the comparison
```

Nothing is overwritten. A group or run folder that exists already gets `-2`, `-3`, …, as
Ultralytics does it, so the same call twice gives `variants` and `variants-2`. Each run is its own
`yolo` process. A run that fails does not stop the others, and the exit code is then 1.

To compare runs that are already trained, made with the helper or not:

```bash
uv run axel-yolo compare-runs runs/segment/variants        # a group
uv run axel-yolo compare-runs runs/segment --out cmp/      # every run below, plus summary.csv/json
```

The table holds one row per run, best first. It shows the metrics of the epoch with the best mask
mAP50-95, taken from `results.csv`. Runs without a `results.csv` yet are listed as skipped. The mAP
of a 2-class run is the mean over `axle` and `lift_axle`, while a 1-class run counts all axles as
one class. The two numbers are therefore not the same measure.

## Inference

All in one: render, predict, write the prelabels.

```bash
uv run axel-yolo predict /mnt/share/pcd --weights runs/segment/train/weights/best.pt \
  --prelabel-dir /mnt/share/prelabel-yolo --imgsz 1280 --conf 0.25
```

Or in steps, for example to run the model elsewhere:

```bash
uv run axel-yolo render /mnt/share/pcd --out renders/          # images + <name>.json, no labels needed
```

```bash
uv run yolo segment predict model=best.pt source=renders/ imgsz=1280 save_txt=True save_conf=True
```

```bash
uv run axel-yolo to-prelabel renders/ runs/segment/predict/labels \
  --pcd-dir /mnt/share/pcd --prelabel-dir /mnt/share/prelabel-yolo
```

- Use the same `--px-per-m` as for training (the default matches).
- Ultralytics suppresses overlapping masks only within a class, so one wheel can come back as both
  `axle` and `lift_axle`. Of two circles that overlap by more than half of the smaller one, only the
  more confident is kept, whatever the classes. `--max-overlap` sets the share (`1` keeps all).
- A vehicle with no detections still gets a prelabel with no axles. It carries the ground truth,
  so the labeler shows the GT guide.
- `--skip-done` keeps existing files. The output overwrites `<uuid>.prelabel.json`, so do not point
  `--prelabel-dir` at axel-pre-labeler's folder unless you mean to replace its prelabels.
- `--day 2026-01-01 …` limits a run to some day folders. `-j` sets the worker processes for
  `dataset` and `render`.

## Development

```bash
uv run ruff check && uv run ruff format --check && uv run pytest
```

The tests validate the prelabels against the vendored `axel-prelabel.v1` schema
(`tests/fixtures/`) and check the round trip: labels → polygons → fitted circles → the same axles
within 1 px.

## License

axel-yolo is licensed under the [GNU Affero General Public License v3.0 or later](LICENSE)
(`AGPL-3.0-or-later`).

It uses [Ultralytics](https://github.com/ultralytics/ultralytics) for training and
`axel-yolo predict`, which is itself AGPL-3.0.
