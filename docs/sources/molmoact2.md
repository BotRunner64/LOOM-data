# MolmoAct2-BimanualYAM

[MolmoAct2](https://huggingface.co/datasets/allenai/MolmoAct2-BimanualYAM-Dataset)
and [ABC-130K](abc130k.md#yam-mount-geometry) use the same YAM gripper mount.
The installation geometry differs. Each MolmoAct2 pose uses **its own fixed
arm base** (`arm_{side}_base_link`). Importing the ABC workstation spacing
would introduce an unverified transform between the hands.

[Convert this source](#convert-this-source) · [Trajectory contract](../contract/data/trajectory.md)

## Decode the measured state

Require `robot_type = bi_yam_follower` and the named `float32[14]`
`observation.state` fields in the following order.

| Input | Left | Right | Mapping |
|---|---|---|---|
| `{side}_joint_0.pos` through `{side}_joint_5.pos` | `0:6` | `7:13` | Six radians, base to wrist, passed to YAM FK |
| `{side}_gripper.pos` | `6` | `13` | Normalized opening, clipped to `[0, 1]` |

The [driver](https://github.com/allenai/molmoact2/blob/main/examples/yam/gello_min/yam.py)
reads the joints and gripper through `get_joint_pos()`. The
[I2RT mapper](https://github.com/i2rt-robotics/i2rt/blob/120c3c81400171174604e503943f8d1ebc891058/i2rt/robots/utils.py)
already maps closed to 0 and open to 1. Dividing by travel or 100 would scale
the value twice. Ignore the separate `action` vector.

Use `link6` at the model TCP site, with zero offset. The tool axes in link
coordinates are (+Z, +X, +Y). The [YAM transform](abc130k.md#yam-mount-geometry)
gives the full matrix. The grasp site would shift the origin by 0.1347 m.
The model supplies nominal geometry without per-device calibration.

## Match images and instructions

One row has one float32 `timestamp` in seconds and one displayed frame per
camera. Five inspected samples followed `frame_index / 30`. The
[example converter](https://github.com/allenai/molmoact2/blob/main/examples/yam/lerobot_convert.py)
also lacks per-sensor acquisition timestamps. Hardware jitter cannot be
recovered from the common clock. Use [row alignment](../contract/data/trajectory.md#row-aligned-input)
at nominal 30 fps and resample other rates.

- `top`, `left` and `right` become `top`, `left_wrist` and `right_wrist`.
  All three are required. The 640×360 inputs yield `top+left_wrist+right_wrist_640x360`.
- For each full video, seek from a preceding keyframe and take display frames in
  `[from_timestamp, to_timestamp)`. These offsets locate the episode inside
  separate files. Adding them to sample times would misalign the views.
- Prefer a nonblank `tasks_annotated.parquet` entry for the episode. Otherwise
  join each `task_index` to `tasks.parquet` using its `__index_level_0__` text.
  Metadata task tables take precedence over cached text in `episode.json`.
  The fallback indexes and episode task list must agree even with an annotation.

## Diagnose a length mismatch

The adapter checks identity, length, consecutive local and global indexes,
ordered nonnegative time, finite state, unique task IDs and video lengths.
For the full release it checks video durations during episode conversion.
For example, in one v1 copy episode 31749 had 1,619 rows, top and left spans
of 2,832 frames and a right span of 2,658. The episode fails while other
episodes can commit. See [retry and partial publication](../usage.md#resume-or-diagnose-a-conversion).

## Convert this source

Install the [YAM model](../usage.md#robot-models) in `assets/robot_models/yam`.

```bash
loom-data download molmoact2 select --count 5
loom-data download molmoact2 download
loom-data convert run --dataset molmoact2 --workers 2
```

## Choose the input root

The [adapter](../../src/loom_data/sources/molmoact2.py) accepts either layout
under `dataset/raw/MolmoAct2-BimanualYAM/` or `--input-dir`.

| Input | Metadata | Frame tables and videos |
|---|---|---|
| Full LeRobot v3.0 release | `meta/info.json`, task tables and `meta/episodes/**/*.parquet` | Shared `data/chunk-*/file-*.parquet` and concatenated AV1 MP4s under `videos/` |
| Downloader subset | `source/meta/` and `episodes/episode_NNNNNN/episode.json` | `data.parquet` and `videos/observation.images.{top,left,right}.mp4` in each episode directory |

The downloader stores the selection in `subset_manifest.json` and can retain
source tables under `source/data/`. Subset videos are already H.264.
Full conversion schedules individual episodes, caches selected columns from
one data file at a time and cuts each camera at its own segment boundaries.
