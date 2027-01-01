# Run LOOM-data

[Install and convert a sample](#convert-a-sample) · [Source keys and models](#source-keys-and-required-models)
· [Multiple machines](#use-multiple-machines) · [Recovery](#resume-or-diagnose-a-conversion)

| Task | Input | Result |
|---|---|---|
| [Download](#download-a-subset) | Source key, then manifest | Local sample |
| [Convert](#convert-local-data) | Source key and raw files | One dataset per camera layout |
| [Inspect](#inspect-a-layout) | One layout | Report, summary or viewer |
| [Clean](#clean-a-layout-in-place) | One layout | Updated export and separate originals |
| [Pack](#pack-videos-for-training) | Layouts or their parent | Video shards and frame indexes |

## Convert a sample

From the checkout, create the Python 3.11 environment. It installs the CLI,
browser viewer and model preview in editable mode. To refresh an existing
environment after a dependency change, run `python -m pip install -e '.[viewer,model-preview]'`
in the activated environment.

```bash
conda env create -f environment.yml
conda activate loom-data
```

HiFi-UMI needs no robot model. On a fresh checkout with access to the
[upstream data](https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K),
select five episodes once. Keep the manifest to repeat the download.

```bash
loom-data download hifi_umi select --count 5
loom-data download hifi_umi download
loom-data convert run --dataset hifi_umi --workers 2
out=dataset/export/HiFi-UMI-2K
loom-data stats "$out"
```

A **layout** groups episodes with the same cameras and resolutions. Choose a
layout from the `stats` output. For three 640×480 cameras, run the following
in the same shell.

```bash
layout="$out/top+left_wrist+right_wrist_640x480"
loom-data check run "$layout" --workers 2
loom-data anomaly-stats "$layout"
loom-data view "$layout"
```

Open [the viewer](http://127.0.0.1:8765/) and select an anomaly to inspect the
surrounding frames. An empty report means no state rule fired. Video and
instruction quality still need review. Stop the server with Ctrl+C.

**Cleaning is optional and changes the layout in place.** Review the
[cleaning rules and recovery steps](#clean-a-layout-in-place)
before running it.

## Source keys and required models

Pass the key to `--dataset`. Each linked guide identifies the files to supply,
how the mount is located and which observations the converter rejects.
Install the [robot models](#robot-models) only where listed.
All six sources export both wrist views and a top or head view.

| Source guide | CLI key | How the pose is obtained | Model |
|---|---|---|---|
| [ABC-130K](sources/abc130k.md#convert-this-source) | `abc130k` | Measured joints, common base | YAM |
| [MolmoAct2-BimanualYAM](sources/molmoact2.md#convert-this-source) | `molmoact2` | Measured joints, separate arm bases | YAM |
| [HiFi-UMI-2K](sources/hifi_umi.md#convert-this-source) | `hifi_umi` | Tracked hand, nominal 12 cm offset | None |
| [Galaxea Open-World Dataset](sources/galaxea.md#convert-this-source) | `galaxea` | Recorded pose with torso motion accounted for | R1 Lite / Pro |
| [AgiBot World 2026](sources/agibotworld2026.md#convert-this-source) | `agibotworld2026` | Recorded flange and waist joints | G2 |
| [AgiBot World Beta](sources/agibotworld_beta.md#convert-this-source) | `agibotworld_beta` | Recorded flange including waist motion | None |

## Pick the right directory

A **key** selects a converter. Its **source directory** holds all layouts.
A **layout directory** contains `meta/info.json` and is the unit of checking,
cleaning and viewing. For example, with key `hifi_umi` and three 4:3 cameras,
the following paths are relative to the checkout.

```bash
out=dataset/export/HiFi-UMI-2K
layout="$out/top+left_wrist+right_wrist_640x480"
```

Use these variables in the examples below. Replace the layout with the one
listed by `loom-data stats "$out"`. See the [source table](#source-keys-and-required-models) for keys and model requirements.

| Directory under the root | Contents |
|---|---|
| `dataset/manifests/` | Pinned sample selections |
| `dataset/raw/<source>/` | Input for conversion |
| `dataset/export/<source>/<layout>/` | Default published dataset |
| `dataset/work/` | Plans, partial results and logs |
| `dataset/removed/` | Originals from in-place cleaning |
| `dataset/packed/` | Optional video shards |
| `assets/robot_models/` | URDF packages and manifests |

`LOOM_DATA_ROOT` changes the base for **all** defaults, including model lookup.
Explicit relative paths use the current working directory. For a separate data
volume, set the variable before starting the commands and adjust `out` and
`layout` accordingly. Keep work and publication on the same filesystem for renames.

## Download a subset

The [sample](#convert-a-sample) uses a pinned selection. Use `loom-data download <key> select --help` to check what a source samples.

1. `select` resolves a Hub revision to a commit and saves a manifest. An existing
   manifest protects the selection from accidental replacement. To change it,
   pass a fresh `--manifest PATH` to both steps.
2. `download` uses that manifest. Resume by repeating just this step. If you set
   `--output-dir` here, pass the same path as `--input-dir` to conversion.
   A different selection needs a fresh raw directory as well as a new manifest.
   Check the command output and any `download_failures.json` for incomplete files.
3. [Galaxea](sources/galaxea.md) also requires `loom-data download galaxea extract`.
   For restricted datasets, obtain access and run `hf auth login` first.

Already have a full release? Point conversion at the local files directly.
The sample downloader need not run first.

## Robot models

Download [RobotDataHub-Assets](https://modelscope.cn/models/BingqianWu/RobotDataHub-Assets)
and place its `assets/` under the configured root. The model packages live outside Git.

```bash
loom-data robot check
loom-data robot fk --dataset ABC-130K --link arm_left_link6
loom-data robot fk --dataset Galaxea-Open-World-Dataset --robot-type r1pro --link arm_left_link7
```

`robot fk` takes the **catalog name**. `convert` takes the **CLI key**.
For conversion, `--model-dir` points to `yam/` for ABC and MolmoAct2,
`agibot_g2/` for AgiBot 2026, or the parent of both Galaxea packages.
`loom-data robot show` opens the MuJoCo preview with the `model-preview` extra.

## Convert local data

Choose a [source key](#source-keys-and-required-models) and check its input
layout. Set `--input-dir` for data outside the default tree. To see the flags
specific to a source, run `loom-data convert run --help`.

```bash
out=dataset/export/HiFi-UMI-2K
loom-data convert run --dataset hifi_umi --workers 2
loom-data stats "$out" --json
```

`run` prepares a plan, runs local worker processes and publishes the source
directory after an audit. For a new plan, choose an output path that does
not yet exist and keep it outside the raw directory. Each worker uses
single-threaded video codecs.
Increase `--workers` to process more tasks at once. Set `LOOM_DATA_NO_PROGRESS=1`
to suppress progress bars. While workers run, use
`loom-data convert status --output-dir "$out"` to see progress and active hosts.

To keep separate experiments, put a run name between `export` and the source.
For example, this creates a second conversion with a fixed selection.

```bash
loom-data convert run --dataset hifi_umi --input-dir dataset/raw/HiFi-UMI-2K \
  --output-dir dataset/export/pilot/HiFi-UMI-2K --limit-episodes 2 --workers 2
```

### Limit a conversion

| Option | Selection made during planning |
|---|---|
| `--limit N` | First N episodes, or first N archives for AgiBot 2026 |
| `--limit-episodes N` | First N candidates across tasks, including later skips and drops |
| `--storage-budget 100GiB` | Seeded sample that fits the **estimated** byte budget |
| `--sample-seed N` | Change budget sampling order, default 0 |
| `--storage-estimate-ratio R` | Multiply source bytes by estimated output/input ratio, default 1 |

Limits apply before budget sampling. Planning divides shared file sizes among
tasks and then candidate episodes. It considers episodes in seeded hash order,
keeps those whose estimate fits the remaining budget, and restores source order
for publication. A 10 GiB sample that exports to 15 GiB suggests a ratio of
`1.5`. Leave headroom for estimation error, work files and any packed copy.
The last two options require a budget.

### Resume or diagnose a conversion

Wait for workers to exit. Repeat the original `run` command to retry unfinished
episodes. You can change the worker count. For different inputs, limits, geometry,
or an incompatible export version, choose a fresh output. Legacy asynchronous
`episodes.jsonl` exports require reconversion.

For `$out` the plan is `dataset/work/HiFi-UMI-2K.work/plan.json`.
Paths below `dataset/export/` retain their relative path below `dataset/work/`.
An output elsewhere gets an adjacent `.work` suffix.

| Evidence under the work directory | Meaning and next step |
|---|---|
| `records/<id>.json` with a successful result | Already converted. Before publication, its files live in `dataset/episodes/<id>/`. |
| A skipped record with a reason | The candidate is settled. Inspect `unsupported_layout`, `sampling_gap`, `no_common_interval` or the source policy. A retry keeps this decision. |
| `errors/<id>.err` | Read the traceback and fix the failure. A new round retries it. |
| No result and no error | Inspect `logs/worker-*.err` and scheduler exit codes before retrying. A killed worker may leave no traceback. |
| `conversion_summary.json` | Counts and reasons for sources with a drop policy or runs with drops. |
| `published.json` and the final output | Publication completed. Keep the plan and records for later verification. |

`run` returns nonzero on worker failure. **Manual finalization can publish a
partial dataset** by omitting episodes with recorded errors. Use
`loom-data convert finalize --output-dir "$out"` only if those omissions are
acceptable. Unfinished episodes without errors block publication, as does a
plan with no successful episodes. Save diagnostic logs before preparing again.

## Use multiple machines

All processes need the same paths to inputs, models, work files and output.
Use the same code and environment on each machine. Run `prepare` and `finalize`
once each, with **no workers active**. Preparation clears old claims and staging.

```bash
# Run once
loom-data convert prepare --dataset hifi_umi --output-dir "$out"

# Run on each worker host after preparation
loom-data convert worker --output-dir "$out" --processes auto

# After all workers exit, review failures before publishing
loom-data convert status --output-dir "$out"
loom-data convert finalize --output-dir "$out"
```

Conversion workers claim tasks dynamically. Add hosts during a round or use
`srun loom-data convert worker --output-dir "$out"` inside a Slurm allocation.
`--processes auto` uses the local CPU quota. A worker refreshes its claim every
minute. After ten minutes without an update, another worker can take over.
Failures recorded this round wait for the next `prepare`.

Checks use fixed worker ranks. Slurm supplies them automatically.

```bash
loom-data check prepare "$layout"
srun loom-data check worker "$layout"
loom-data check finalize "$layout"
```

Outside Slurm launch each `--worker-id` from 0 through N−1 once, all with
`--worker-count N`. Pass a custom `--output` to all three stages and thresholds
to `prepare`. Check finalization requires every episode to succeed. An older
report stays in place until the new report is complete.

## Inspect a layout

Set `out` to your source directory and `layout` to one of its
[layout directories](#pick-the-right-directory).

```bash
loom-data stats "$out"
loom-data check run "$layout" --workers 2
loom-data anomaly-stats "$layout"
loom-data view "$layout"
```

- `stats` reads `meta/info.json` and computes duration as frames divided by 30.
  Both summary commands support `--json` and accept one or more layouts or
  their parents. Discovery stops at the first matching level, up to two levels
  below each path. For a named run pass `dataset/export/pilot` explicitly.
- `check` reads state without decoding video and writes `$layout/anomalies.jsonl`.
  Repeat the command to resume. Recovery files follow the report path with
  `.anomaly-work` appended, mirrored under `dataset/work/` for default exports.
- In `anomaly-stats`, `Records` counts lines. `Affected` and each reason count
  distinct episodes. An episode can trigger several reasons. The overall rate
  includes only layouts with a report.

To compare [thresholds](contract/anomaly.md) or switch rule versions,
choose a fresh JSONL path outside `meta/`, `data/` and `videos/`. The existing
plan fixes the thresholds. Pass the matching report to the viewer or summary.

```bash
report="$layout/idle-5s.jsonl"
loom-data check run "$layout" --max-boundary-idle-s 5 --output "$report"
loom-data anomaly-stats "$layout" --anomalies "$report"
loom-data view "$layout" --anomalies "$report"
```

### Review an interval in the browser

Open the printed URL, normally `http://127.0.0.1:8765/`. Keep the trailing slash
through port proxies. Change the listener with `--host` and `--port`.
The viewer loads the report and [text annotations](contract/annotation.md)
at startup. Restart it after changes.

**Text** shows the episode instruction and highlights the current subtask.
Click any interval, including a gap, to seek to its first frame. **State**
switches back to curves and poses. All text comes from `$layout/annotations.parquet`.

To browse trajectories by stable ID, [build a catalog](contract/catalog.md)
and run `loom-data view catalog/catalog.parquet`. A bookmark such as
`?id=42` resolves from the catalog even when the list changes.

Choose a source and an episode, or use **Random** within that source.

Filter the anomaly report by episode, reason or stream. Select a range, pause and use the arrow
keys with focus on the images or curves. Select a thumbnail to switch the main
camera. The curves and poses follow its displayed frame. Browsers without H.264
playback can fall back to frame images.

The white point marks the mount. Red, green and blue show tool X, Y and Z.
The two-second trails show each arm in its own reference frame. Use them to
check a jump against the video. Their separation on screen has no physical scale
between arms.

### Compare paired trajectories

Pass a [pair table](contract/pairing.md) and the catalog used to build it.

```bash
loom-data view dataset/catalog/catalog.parquet --pairs dataset/pairing/installation/pairs.parquet
```

With `--pairs`, the inspector opens in **Pair** mode. Select **Text** or **State**
to inspect the same episode at the current playback position. The source and
episode selectors cover the full catalog of trajectories, including episodes
without outgoing trajectory pairs.

The target stays on the left. On the right, select a relation and use the arrows
to change the reference. Click the counter to see thumbnails for the current
page. Selecting a target camera selects the same camera on the right when
available. Copy the URL to reopen the target, relation, reference and target camera.

The top timeline controls the target. Use the timeline below the reference
to position it independently. **Play both** starts each clip from its current
position. The two recordings need no frame alignment.

## Clean a layout in place

**Stop readers and writers first.** Cleaning replaces the layout at its current
path and renumbers episodes. It computes [its own decisions](contract/anomaly.md#cleaning-order)
from state. Pass the same thresholds again if you used a custom check.

```bash
loom-data clean "$layout"
loom-data check run "$layout"
loom-data anomaly-stats "$layout"
```

The originals of changed and dropped episodes form another readable dataset at
`dataset/removed/<source>/<layout>`, preserving any run prefix. Outside the
export tree the default is `<layout>.removed`. Use `--removed PATH` to select a
new directory outside the layout on the same filesystem as the layout and work
directory. An existing destination blocks a new clean.

- `cleaning.jsonl` links the old index and stable `episode_id` to each drop
  reason or retained frame range and repair count. Run `loom-data view` on
  the originals directory to inspect the unmodified episodes.
- `anomalies.before-clean.jsonl` holds the previous default report if it existed.
  Its indexes refer to the **pre-clean** layout. Recreate any custom reports
  under fresh names too.
- Trimmed videos copy packets from a shared keyframe. State statistics are
  recomputed. Both outputs reuse image estimates with updated counts.

If nothing changes, no originals directory is created. If every episode would
be dropped, cleaning stops with an error and leaves the layout unchanged.
After interruption repeat the same command. It restarts staging or finishes
the journaled replacement. Keep the layout offline until replacement finishes.
If cleaning changed episode or frame totals, rerunning conversion against
that path fails the publication audit. To recreate the original export, use
a fresh conversion output.

## Pack videos for training

For the default conversion path, **supply the packed root explicitly**.

```bash
loom-data pack "$out" --output dataset/packed --workers 2
```

| Export layout | Pack option | Destination |
|---|---|---|
| `dataset/export/HiFi-UMI-2K/<layout>` | `--output dataset/packed` | `dataset/packed/HiFi-UMI-2K/<layout>` |
| `dataset/export/pilot/HiFi-UMI-2K/<layout>` | Omit `--output` | `dataset/packed/pilot/HiFi-UMI-2K/<layout>` |

Automatic mapping requires exactly `<run>/<source>/<layout>` below the export
root. An explicit root always appends just `<source>/<layout>`. Give separate
runs separate roots to prevent collisions.

Pass a layout, source or run directory. By default the packer uses the local
CPU allowance. Run the same command on several hosts to split the shards
between them. Repeat it to resume. Allow space for another copy
of the compressed video plus indexes. Read a layout only after its packed
`info.json` appears. Keep the export for state and text. Editing
`annotations.parquet` alone requires no repacking.

Pack after cleaning. A change in episode order, IDs or lengths invalidates the
indexes. Replacing video while preserving these fields can escape the check.
Choose a fresh packed root after such changes. See the
[packet lookup example](contract/packed.md#4-read-a-frame).
