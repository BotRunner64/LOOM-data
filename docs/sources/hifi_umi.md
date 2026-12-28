# HiFi-UMI-2K

[HiFi-UMI](https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K)
calls its tracked point the fingertip. A real fingertip moves when the
gripper opens. Does the recorded point move with it? The
[converter](../../src/loom_data/sources/hifi_umi.py) treats it as a virtual
point fixed to the housing and places the mount 12 cm behind it.

[Convert this source](#convert-this-source) · [Trajectory contract](../contract/data/trajectory.md)

## Why the offset stays fixed

In episode 857, frames 892–897, the right gripper opened from 5.7° to
27.1°. With symmetric 12 cm fingers the physical midpoint would
move about **12.55 mm**. The reported origin moved **0.52 mm**. All validity
flags held and three views showed opening with little body or background motion.
This supports a body-fixed virtual tip. Applying a second angle-dependent
correction would introduce motion during opening.

The 12.55 mm estimate above describes the fingers alone. To estimate how far
the **mount** would appear to move, we also need the measured orientation
and position at each instant. Applying the two candidate transforms to the
same poses gives the following result.

![Mount displacement over the six frames ends at 1.28 mm for a fixed offset and 12.17 mm for an angle-dependent offset.](../mount-displacement.svg)

[Reproduce the comparison](#reproduce-the-comparison) from the source rows.

The [tracking description](https://arxiv.org/html/2607.25895) identifies a
rigid marker and a separate opening encoder. It leaves open whether the
published fingertip position moves with the fingers.
The [maintainer's dimensions](https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/discussions/2)
suggest approximately 12 cm to the pivot and 35° per finger, or 70° total.
Valid maxima on the inspected shard were 29.62° right and 29.27° left.
Together with the images these support the single-finger convention.
The release does not specify a precise marker transform or per-unit calibration.
The [six-row fixture](../../tests/fixtures/hifi_umi_rigid_frame_samples.json)
preserves the revision, states, video locations and hashes for review.

## Map a recorded row

Check `info.json` and `modality.json` against the `float32[20]` layout.
The separate `action` field describes a subsequent target. Use only measured
`observation.state`.

| Input quantity | Right | Left | Interpretation |
|---|---|---|---|
| Position | `0:3` | `10:13` | Metres in a fixed world shared by the two hands |
| Rotation | `3:9` | `13:19` | First two **rows** of the rotation matrix |
| Gripper | `9` | `19` | Single-finger angle in radians |

Check the squared norms against one and the dot product against zero with
absolute tolerance `1e-5`. Apply Gram–Schmidt to remove roundoff, recover the
third row by cross product, then serialize the full matrix by **columns**.
The [published axes](https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K#-coordinate-frames)
already point forward, left and up. The world origin is recording-specific.

```text
p_world_mount = p_world_raw + R_world_raw @ offset
R_world_mount = R_world_raw
openness = clip((angle - closed_rad) / (open_rad - closed_rad), 0, 1)
```

| Option | Default | Meaning |
|---|---|---|
| `--left-eef-offset X Y Z` | `-0.12 0 0` | Left mount in raw axes, metres |
| `--right-eef-offset X Y Z` | `-0.12 0 0` | Right mount in raw axes, metres |
| `--gripper-closed-rad` | `0` | Closed angle |
| `--gripper-open-rad` | `0.6108652382` | Open angle, 35° |

Offsets are independent and remain fixed as the fingers move. Endpoints are
shared across episodes and require finite `open_rad > closed_rad`.

## Align the views and text

The float32 `timestamp` in seconds is common to state and video. Display
frame `i` belongs to row `i`. Use [row alignment](../contract/data/trajectory.md#row-aligned-input)
for `info.json` rates within 1% of 30 fps and resample other rates. MP4 times
locate segments. Independent hardware timestamps are unavailable.

| Source view under `observation.images.` | Export |
|---|---|
| `head_main` | `top` |
| `left_hand_up` | `left_wrist` |
| `right_hand_up` | `right_wrist` |
| `head_main_stereo_right`, `left_hand_down`, `right_hand_down` | Omitted |

Require all three selected views. Resolve each `task_index` through
`tasks.parquet` (`task_index`, `task`). The last transition at a timestamp
wins. A single instruction is the goal. Multiple runs become timed subtasks.

An invalid `valid.frame` or **any** false component of
`observation.state_valid` fails the episode. Upstream can retain a previous
state or substitute a black image. Silently discarding masks would turn these
into apparent observations. Identity, row ranges, timestamps, finite values,
rotations, task references and video lengths are also checked.

## Convert this source

No robot model is required.

```bash
loom-data download hifi_umi select --count 5
loom-data download hifi_umi download
loom-data convert run --dataset hifi_umi --workers 2
```

## Select a shard or subset

Use `dataset/raw/HiFi-UMI-2K/` or pass `--input-dir`. The downloader picks
one shard, by default the smallest. Set `--shard chunk-XXXX/part-YYYY` at
selection to choose another. It fetches metadata and frame data and cuts
the six video streams for the selected episodes.

| Input | Required structure | Export ID |
|---|---|---|
| Downloader subset | `source/{info.json,modality.json,tasks.parquet}` and `episodes/episode_NNNNNN/{episode.json,data.parquet,videos/}` | `episode_NNNNNN` |
| Full release or single shard | `chunk-XXXX/part-YYYY/` with `meta/`, `data/` and `videos/` | `chunk_XXXX_part_YYYY_episode_NNNNNN` |

Each shard is an independent LeRobot v3 dataset. Episode numbers can repeat.
Workers take whole shards, cache the needed columns from one frame file and
process one camera at a time. `meta/episodes/**/*.parquet` identifies the
frame table, global row range and per-camera MP4 segments. Decode each segment
from a preceding keyframe and retain display frames in `[from_timestamp, to_timestamp)`.

## Reproduce the comparison

The 2026-11-10 check used revision `a53b7b5784afdd50b2fda9195c9f724ef75ffdaf`,
shard `chunk-0000/part-0000` (478,810 rows). Run this from the checkout with
the [environment active](../usage.md#convert-a-sample). Both estimates use
the same six native poses. Only the distance back along the tool X axis
changes, from a constant 12 cm to the projection of a 12 cm finger at the
measured opening angle.

```bash
python - <<'PY'
import json
from pathlib import Path
import numpy as np
from loom_data.sources.hifi_umi import poses_from_rows

sample = json.loads(Path("tests/fixtures/hifi_umi_rigid_frame_samples.json").read_text())
right = np.array([row["observation.state"][:10] for row in sample["rows"]])
mount = poses_from_rows(right[:, :9])
raw, angle = right[:, :3], right[:, 9]
tool_x = mount[:, 3:6]
moving = raw - 0.12 * np.cos(angle[:, None]) * tool_x
for name, points in [("Fixed", mount[:, :3]), ("Angle-dependent", moving)]:
    mm = 1000 * np.linalg.norm(points - points[0], axis=1)
    print(name, mm.round(2))
PY
```

The endpoint displacements are 1.28 mm and 12.17 mm respectively. These are
estimates from the same source recording. Neither is an independent measurement
of the mount.
