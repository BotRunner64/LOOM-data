# Develop a converter

Before writing a reader, find a short segment where the hand does something
you can recognize. A wrist turning in place tests the origin. Opening a
stationary gripper tests whether opening leaks into translation. A moving
torso tests whether motion is missing or counted twice.

For example, the [HiFi-UMI test](../tests/test_mount_origin_contract.py)
uses six recorded rows to check that the fingers can open while the mount
stays nearly still. A file can pass every schema check with the wrong
transform. Keep the evidence for your choice alongside a regression test.

[Add an adapter](#add-a-source) · [Run a small conversion offline](#run-a-small-conversion-offline) · [Run tests](#run-tests)

## Add a source

1. Register the CLI key and upstream directory name in `sources.TITLES`.
   Add `sources/<key>.py` with a [Source](../src/loom_data/sources/base.py)
   subclass exported as `SOURCE`. See [ABC](../src/loom_data/sources/abc130k.py)
   for independent timestamps or [MolmoAct2](../src/loom_data/sources/molmoact2.py)
   for a frame table.
2. Set `name`, `model` and `camera_sets`. A model of `None` needs no assets,
   an empty string means the models root, and a name selects its subdirectory.
   Use sorted camera tuples such as `('left_wrist', 'right_wrist', 'top')`.
   Layout naming uses a different order. Register new aspect ratios in the
   [resolution table](contract/data/trajectory.md#5-rgb-video) and `contract.RESOLUTIONS`.
3. Put argparse keyword arguments in `OPTIONS` keyed by underscore names.
   `make_params(options)` resolves defaults and validates geometry. The result
   becomes part of the plan. Unset options arrive as `None`.
4. Implement `discover(config, progress)`. Return ordered JSON-serializable
   tasks and shared input paths. Each task needs `source`, `episode_ids` and
   `inputs`. Include optional dependencies whose later appearance matters.
   Ensure IDs are unique even when upstream indexes restart in each shard.
5. Implement `episode(self, task, destination)` for one episode. For many
   episodes per task override `process`, honor `pending`, and use `self.commit`
   for each success. [HiFi-UMI](../src/loom_data/sources/hifi_umi.py) groups
   full inputs by shard and [AgiBot 2026](../src/loom_data/sources/agibotworld2026.py)
   by archive.
6. Add `download/<key>.py`. The [download parser](../src/loom_data/download/__init__.py)
   imports every registered module. Supply `REPO_ID`, `MANIFEST`, `WORKERS`,
   `COMMANDS`, a module docstring and `add_arguments`. Follow
   [ABC-130K](../src/loom_data/download/abc130k.py) for a sample downloader.
7. Link a guide in the [source overview](../README.md#choose-a-source) and add the key to the
   [command guide](usage.md#source-keys-and-required-models). Record the
   raw schema, clock and rate, camera mapping, fixed reference, mount transform,
   gripper endpoints, instruction selection, evidence and failure policy.

### Stage a single episode

Supply the four streams keyed by `left_eef`, `right_eef`, `left_gripper` and
`right_gripper`. Each holds native nanosecond timestamps and values. Compute
poses at the native samples before interpolation. Instruction intervals use
`start_ns` and `end_ns` relative to `origin`, plus nonblank `text`.

- For asynchronous streams call `sync.frame_grid` with timestamps from **all**
  selected cameras and state streams. For aligned rows use `sync.table_grid(times, fps)`.
  A result of `None` preserves aligned rows.
- `contract.write_frames(destination, streams, subtasks, origin, grid, task=goal)`
  writes `frames.parquet` and `annotations.parquet` and returns the frame count. Use the same grid for
  `video.transcode_video`, `video.extract_video_segment` or `video.VideoWriter`.
- Return `contract.episode_record(episode_id, length, videos)` with the per-camera
  results. The staged table and `<camera_id>.mp4` files are internal. Only the
  final assembly assigns layout indexes.

### Decide which errors are recoverable

All sources recognize `unsupported_layout`, `sampling_gap` and
`no_common_interval`. For other cases choose the narrowest policy.

| Policy | Adapter behavior | Example |
|---|---|---|
| `strict` | Fail malformed observations for diagnosis | ABC |
| `skip` | Return `None` for a selection rule and supply `skip_reason` | Galaxea chassis motion |
| `drop` | Classify known input defects with `SourceDataError` | AgiBot Beta |

Keep disk, implementation and environment errors visible. Skips are completed
decisions. Failures can be retried in another round.

## Follow an episode through the code

| Question | Where to look |
|---|---|
| How does a key become a source directory? | [CLI dispatch](../src/loom_data/cli.py), [paths](../src/loom_data/paths.py), [source registry](../src/loom_data/sources/__init__.py) |
| Which files and settings does the plan freeze? | [Conversion config](../src/loom_data/convert/config.py), [budget](../src/loom_data/convert/budget.py), [source interface](../src/loom_data/sources/base.py) |
| How do native samples become frames? | [Geometry](../src/loom_data/geometry.py), [robot models](../src/loom_data/robot/), [synchronization](../src/loom_data/sync.py), [video](../src/loom_data/video.py) |
| What commits and publishes the files? | [Conversion job](../src/loom_data/convert/job.py), [contract writer and reader](../src/loom_data/contract.py) |
| Who consumes the layout? | [Checks and cleaning](../src/loom_data/check/), [viewer](../src/loom_data/viewer/), [packer](../src/loom_data/pack.py) |

Keep source interpretation in the adapter. A viewer or checker should be able
to open the layout with `contract.Dataset` after the raw files are gone.
Update the relevant contract first. Each format has one current definition.
Keep readers, writers and resume checks aligned with it. Migrate or rebuild
incompatible data before combining results.

- [Trajectory](contract/data/trajectory.md) and [Video](contract/data/video.md) cover recordings. [Image](contract/data/image.md) covers standalone files and frames selected from recordings.
- [Annotations](contract/annotation.md) attach text to recording intervals or whole images.
- [Anomaly detection](contract/anomaly.md) and [packing](contract/packed.md) apply to trajectory exports.

## Recovery invariants

[Operational instructions](usage.md#use-multiple-machines) cover launching jobs.
These are the boundaries to preserve when changing them.

- **Plan.** `prepare` fixes configuration, ordering, file sizes and modification
  times. Conversion uses `plan.json` and checks use `plan.sqlite`. Resuming
  reuses the plan. [Shared helpers](../src/loom_data/resumable.py) provide input
  stamps, atomic writes, worker launch and diagnostics.
- **Task ownership.** Conversion [claims](../src/loom_data/convert/claims.py)
  use exclusive creation, 60-second heartbeats, a 600-second expiry and
  15-second polling. Age uses the shared filesystem clock. A stalled owner can
  resume after takeover, so a separate exclusive commit lock protects each
  episode. Check workers instead take `tasks[worker_id::worker_count]`.
- **Episode commit.** Validate and flush staged files, acquire the lock, write
  `records/<id>.json` atomically, then rename into `dataset/episodes/<id>`.
  That rename commits the episode. A success record alone can be retried.
  A directory without a record, an invalid record or mismatched file sizes
  stops the audit. Skips need only a record.
- **Publication.** Group records in plan order by layout. `build_dataset` merges
  tables, assigns dense indexes, combines moments and hard-links videos with a
  copy fallback. Write `published.json`, rename `publish/` to the output on
  the same filesystem, then remove staged episodes. An interrupted assembly
  can rebuild from the committed files. Checks publish only complete reports.

## Run a small conversion offline

From the checkout with the [environment active](usage.md#convert-a-sample),
create one synthetic HiFi-UMI episode using the test helper. The subshell keeps
the temporary root local to this example. It needs neither Hub access nor a URDF.

```bash
(
  set -e
  demo=$(mktemp -d)
  export LOOM_DATA_ROOT="$demo"
  echo "Demo files in $demo"
  PYTHONPATH=tests python - <<'PY'
from loom_data.paths import RAW
from test_convert_hifi_umi import make_source

make_source(RAW / "HiFi-UMI-2K")
PY
  loom-data convert run --dataset hifi_umi
  out="$demo/dataset/export/HiFi-UMI-2K"
  layout="$out/top+left_wrist+right_wrist_640x480"
  loom-data stats "$out" --json
  loom-data check run "$layout"
  loom-data anomaly-stats "$layout"
  loom-data pack "$out" --output "$demo/dataset/packed" --workers 1
  echo "Layout saved at $layout"
)
```

Expect one episode, `episode_000007`, four frames, three cameras, an empty
report and one packed shard. The display duration rounds down to zero seconds.
Set `layout` to the printed path to try the [Python reader](contract/data/trajectory.md#read-an-episode-in-python).
The temporary directory remains available for inspection.

## Run tests

```bash
python -m unittest discover -s tests
node --test tests/*.mjs
```

Install the [robot models](usage.md#robot-models) for model-dependent tests.
Use [support.py](../tests/support.py) for synthetic inputs and
[fixtures](../tests/fixtures/) for real pose regressions. Test a known
rotation, a gripper endpoint, a timestamp boundary and a malformed input.
For grouped tasks, verify that resuming skips committed siblings.
