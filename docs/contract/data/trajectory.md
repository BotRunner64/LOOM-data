# Trajectory contract

A **trajectory** records what the cameras saw and how both grippers moved.
Robot and handheld tracker recordings use the same contract. A recording
with images alone belongs to the [Video contract](video.md).

To read just the images from an existing trajectory, select its camera
streams. The episode keeps its identity and needs no second export.

## 1. What a demonstration records

Each episode has **one measured state and one image per camera at every
tick** of a 30 fps clock. Each frame has a text instruction. Each hand has an absolute pose at the gripper
mount and a normalized opening. These observations are enough to derive
motion over any interval inside the episode.

For example, suppose a gripper advances 1 cm per frame without rotating.
Starting from frame 20, its displacements at frames 21, 22 and 23 are
1, 2 and 3 cm along its approach axis. The same measurements also give
three consecutive 1 cm steps. The choice of starting frame belongs to
the learner.

For one hand, let `T_i` and `T_j` be its poses at two frames. The relative
motion is `inverse(T_i) @ T_j`. The target opening is the opening at frame
`j`. Two conditions make that interpretation portable across recordings.

- **The reference stays fixed during the episode.** Its origin and orientation
  cancel in the relative motion. Each hand can have its own reference, so the
  export alone cannot always tell you the distance between the hands.
- **The tool origin and axes have a shared physical meaning.** A wrist can
  turn in place while the fingers sweep an arc. Measuring at the fingertips
  would give a different translation for the same turn.

See [coordinate frames](#4-state-and-coordinate-frames) for the derivation,
[synchronization](#3-frame-clock-and-synchronization) for the timing rules
and the [Python example](#read-an-episode-in-python) for a working reader.

Each camera layout is a LeRobot v3.0 dataset. The same rules apply before
and after [cleaning](../anomaly.md). The [source guides](../../../README.md#choose-a-source)
explain how each adapter interprets native observations.

There is no `action` feature. Downstream code chooses how to derive targets from
measured state. The export omits joints, velocities, depth, touch, force and audio.

## 2. Layout and files

A layout groups episodes with exactly the same camera names and per-camera
output sizes. Within one source, changing even one size creates another
dataset. The layout directory exists even for a single layout. A shared
layout alone tells us nothing about camera extrinsics or robot identity.

```text
<source>/<layout>/
├── meta/
│   ├── info.json
│   ├── stats.json
│   ├── tasks.parquet
│   └── episodes/chunk-000/file-000.parquet
├── data/chunk-000/file-000.parquet
└── videos/observation.images.<camera_id>/chunk-000/file-000.mp4
```

Join camera IDs in `top`, `left_wrist`, `right_wrist` order, omitting absent
views. Append an underscore and the shared width and height. When sizes differ,
list **all** sizes in camera order.

| Views and sizes | Layout directory |
|---|---|
| Two 640×480 wrists | `left_wrist+right_wrist_640x480` |
| All three at 640×480 | `top+left_wrist+right_wrist_640x480` |
| 640×360 top, two 640×480 wrists | `top+left_wrist+right_wrist_640x360+640x480+640x480` |

Use the templates in `meta/info.json` and the chunk and file indexes in
[episode metadata](#7-episode-metadata). A Parquet file can contain many
episodes. Each episode has a separate MP4 per camera.

`meta/info.json` declares `fps = 30`, the feature names and shapes, file
templates and counts. `total_episodes` counts episode rows and `total_frames`
is the sum of their lengths, counted once across all cameras. The writer
sets `codebase_version = "v3.0"`.

`stats.json` supplies `min`, `max`, `mean`, `std` and `count`.
Image statistics use RGB values scaled to [0, 1] on a reduced image
sampled once per second. Image counts cover all frames. Cleaning reuses image estimates. Quantiles are unavailable.

## 3. Frame clock and synchronization

Frame `k` occurs at `k / 30` seconds from the start of the exported episode.
Frame 0 is the first retained instant. A length of 61 gives a last timestamp
of 2 seconds and a playback duration of 61/30 seconds. No clock identity or
absolute time connects different episodes.

| Frame table column | Stored type | Scope |
|---|---|---|
| `index` | int64 | Row across the layout |
| `episode_index` | int64 | Episode within this layout |
| `frame_index` | int64 | Frame within the episode, 0 through `length - 1` |
| `timestamp` | float32 | Seconds within the episode |
| `observation.state` | float32[26] | Two poses and two openings |
| `task_index` | int64 | Active instruction in the layout's task table |

### Row-aligned input

For sources using `table_grid`, ordered timestamps must span positive time.
If the declared rate is within 1% of 30 fps, preserve rows and corresponding
images. Without a declared rate the median positive row interval determines
the rate. Rewrite the output clock even when native timestamps jitter.
The interpolation gap checks below do not detect missing recordings on this path.

### Resampled input

For asynchronous streams and other rates, start at the latest first sample
and stop at the last grid instant at or before the earliest final sample.
The grid uses whole nanoseconds rounded from `k / 30`. Fewer than two shared
instants gives `no_common_interval`. Never extrapolate.

| Observation | Value at a grid instant | When to drop the episode as `sampling_gap` |
|---|---|---|
| Mount position and opening | Linear interpolation | Interpolation across more than 500 ms |
| Orientation | Quaternion spherical linear interpolation (SLERP) | Same 500 ms limit |
| RGB | Closest native image, earlier at a tie within 1 µs | Selected image more than 250 ms away |

At 15 fps a grid instant halfway between two images repeats the earlier image
while position can fall halfway between samples. At higher rates some images
are skipped. There is no blending. Source-specific validity checks still apply
on both paths. See [sync.py](../../../src/loom_data/sync.py).

## 4. State and coordinate frames

All 26 values must be finite. Python slices below are half-open. The full names
in `info.json` use prefixes such as `left_eef.x` and `right_gripper.openness`.

| Quantity | Left | Right | Interpretation |
|---|---|---|---|
| Mount position | `0:3` | `13:16` | x, y, z in metres |
| Mount orientation | `3:12` | `16:25` | Three columns of a rotation matrix |
| Gripper opening | `12` | `25` | 0 closed, 1 open |

Each end-effector (EEF) pose maps a tool point into that arm's reference frame.

```text
p_reference = R @ p_eef + t
pose = [x, y, z, r00, r10, r20, r01, r11, r21, r02, r12, r22]
```

The columns of `R` give the directions of tool X, Y and Z in the reference
frame. Use column-major order when reshaping a single pose. Row-major order
would give the inverse rotation. The matrix must be orthonormal with determinant
+1 to floating-point precision.

### What stays fixed

Each arm needs a reference frame fixed in the world for the episode. A moving
torso must be accounted for before export. The origin and axes can differ by
source, episode and arm. Their identities are not stored. In particular,
subtracting the two exported positions can give a meaningless hand separation.

For a single arm let `T_k` map the mount to its reference frame. A constant
change of reference `A` cancels from a body-frame step.

```text
(A T_k)⁻¹ (A T_{k+1}) = T_k⁻¹ T_{k+1}
(T_k B)⁻¹ (T_{k+1} B) = B⁻¹ (T_k⁻¹ T_{k+1}) B
```

The second line shows why the tool transform `B` matters. During a wrist turn
a fingertip can travel several centimetres while the mount stays in place.
For example, a 90° turn around a stationary mount moves a point 10 cm from
the rotation axis by about 14.1 cm in a straight line.

### Tool origin and axes

Use the gripper mounting datum at the wrist or tool holder. Its location stays
fixed as fingers open or tips change. Each source specifies a fixed transform
from its native tool to this datum, including any nominal geometry or calibration
limits.

| Axis | Positive direction |
|---|---|
| X | Approach, from mount toward the working end |
| Z | Back of the hand, perpendicular to X, defined by the hardware |
| Y | Z × X, completing a right-handed frame |

Each adapter converts measured opening to `[0, 1]` using its own documented
endpoints. Finite overshoot may be clipped. Nonfinite input is invalid.
The writer does not recalibrate endpoints per episode.

## 5. RGB video

Each `observation.images.<camera_id>` feature has dtype `video`. `top` is the
overhead or primary head camera and may move. `left_wrist` and `right_wrist`
are the primary views attached to their respective hands. Each source selects
at most one stream per view and declares its allowed sets. No placeholder camera
is added. A disallowed set at commit gives `unsupported_layout`.

Each MP4 contains exactly `length` H.264 frames at constant 30 fps, `yuv420p`,
without audio. Frame zero is a keyframe and the maximum keyframe distance is
two frames. This bounds the work to [decode a packed frame](../packed.md#4-read-a-frame).

Use decoded dimensions to select the output size. Resize proportionally,
including upscaling, without cropping or padding.

| Aspect ratio | Width × height |
|---|---|
| 4:3 | 640×480 |
| 16:9 | 640×360 |
| 16:10 | 640×400 |
| 16:13 | 640×520 |
| 5:4 | 640×512 |
| 40:33 | 640×528 |
| 53:30 | 848×480 |

Only registered ratios are supported. To add one, use width 640 when the
resulting height is an even integer. Otherwise register the native size.
Update this table and `contract.RESOLUTIONS` together.

## 6. Instructions

The optional [text annotations](../annotation.md) separate episode goals
from timed subtasks and allow gaps. The LeRobot frame table keeps its original
single instruction per frame.

Every frame has exactly one nonblank UTF-8 instruction. Join `task_index` to
`meta/tasks.parquet`, where the text is the `task` index column. An episode
with one instruction repeats the same index. For subtasks the latest start
at or before the frame determines the text. The first text covers any prefix
before its start. A transition exactly at frame time applies to that frame.

## 7. Episode metadata

Each row in `meta/episodes/` describes one episode. Its `episode_id` is a
string matching `[A-Za-z0-9_-]+`, unique within this dataset. Use the pair
`(dataset_id, episode_id)` to refer to it across datasets. The caller assigns
a stable ID to each dataset in its collection. Existing exports need no
extra column.

The integer `episode_index` is dense from zero within the current layout.
Cleaning can change that index and trim frames while preserving the ID.
Regenerate index-based reports after reordering and remap frame ranges
after trimming.

`[dataset_from_index, dataset_to_index)` spans `length` global rows. Use
`data/chunk_index` and `data/file_index` for the frame table. For each video
key, `videos/<key>/` prefixes the file and chunk indexes and the time bounds
`from_timestamp = 0` and `to_timestamp = length / 30`. The episode's `tasks`
list summarizes texts. Only the frame table specifies when they apply.

## Read an episode in Python

Given a layout path in the shell variable `layout`, this reads the first frame
and computes the next translation in the left tool's current axes. It works on
the [four-frame example](../../development.md#run-a-small-conversion-offline).

```bash
python - "$layout" <<'PY'
from pathlib import Path
import sys
from loom_data.contract import Dataset

dataset = Dataset(Path(sys.argv[1]))
episode = dataset.episodes[0]
state, instructions = dataset.frames(episode)
position = state[:, :3]
rotation = state[0, 3:12].reshape(3, 3, order="F")
step = rotation.T @ (position[1] - position[0])
print(episode["episode_id"], state.shape, instructions[0])
print("Left opening", state[0, 12], "next displacement in metres", step)
for camera in dataset.cameras:
    path, first = dataset.video(episode, camera)
    print(camera, path, first)
PY
```

The reader returns an `N × 26` array in float64 for computation and N strings.
On disk the state is float32. For frame `k`, use `state[k]`, `instructions[k]`
and display frame `first + k` of each video. LOOM writes `first = 0`.
