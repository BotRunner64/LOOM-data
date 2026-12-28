# ABC-130K

[XDOF/ABC-130k](https://huggingface.co/datasets/XDOF/ABC-130k) records each
arm, gripper and camera at independent sample times. The [adapter](../../src/loom_data/sources/abc130k.py)
computes forward kinematics (FK) at each measured joint sample **before**
interpolating poses. Both arms use the model's fixed `base_link`.
The release also provides a pose, but the choice of tool site is ambiguous.
Two plausible sites on this robot are 13.47 cm apart.

[Convert this source](#convert-this-source) · [Trajectory contract](../contract/data/trajectory.md)

## YAM mount geometry

The [bimanual model](https://github.com/amazon-far/abc/blob/6c467cebcecf16a4dce79e6fd87a7ca2281c3ef0/abc_sim/models/yam_bimanual_empty.xml#L182)
places `tcp_site` at `arm_{side}_link6` and `grasp_site` 0.1347 m farther
along link Z. Both sites have local axes (−Y, +X, +Z) in link coordinates.
[Shared YAM FK](../../src/loom_data/robot/yam.py) uses the coincident TCP
and link origins, with zero translation from that site.

| Export axis | Direction in link6 | Physical meaning |
|---|---|---|
| X | +Z | Approach |
| Y | +X | Opening toward finger 2 |
| Z | +Y | Back of hand, D405 camera side |

Right-multiply the site rotation by the matrix below. This is nominal model
geometry. Physical joint zero offsets remain a calibration uncertainty.

```text
R_tcp_eef = [[0, 0, -1],
             [0, 1,  0],
             [1, 0,  0]]
```

[MolmoAct2](molmoact2.md) uses the same mount with a different base choice.

## Read the MCAP streams

Under `dataset/raw/ABC-130K/`, discovery recursively finds `episode.mcap`.
Its parent directory name becomes `episode_id`. An optional sibling
`annotation.mcap` supplies subtasks. The release's `docs/YAM_DATA_FORMAT.md`
describes the embedded Protobuf messages.

| Topic | Measurement or label used |
|---|---|
| `/{side}-arm-state` | `RobotState.position`, six measured radians from base to wrist |
| `/{side}-ee-state` | `GripperState.position[0]`, measured opening |
| `/instruction` | Exactly one nonempty `data` string for the episode |
| `/subtask-annotation` | Optional `data` in the annotation file, effective at its timestamp |

`{side}` is `left` or `right`. The corresponding `-action` topics hold
commanded values. Velocity and torque fields are unused. The recorded
row-major 4×4 `pose` uses a shared workstation world near the left base
(X forward, Y left, Z up). Its precise tool site is ambiguous. Reconstructing
from the six measured joints gives an explicit mount on each side.

Finite opening values are clipped to `[0, 1]`. For example, the right gripper in
`episode_e18a509f-5940-49ca-815b-a27ebfdcd4b1` reached `1.0023205498338077`.
Nonfinite readings fail conversion.

## Time, instructions and cameras

MCAP `log_time` must equal payload `seconds × 10⁹ + nanos` in Unix nanoseconds.
Both files share this clock. Session metadata start and end times use
**milliseconds**. Native rates vary, so the [30 fps grid](../contract/data/trajectory.md#resampled-input)
uses acquisition times from all four state streams and the selected cameras.
Keep the full instruction as the episode goal. A subtask runs from its
timestamp until the next transition or the end. Leave the prefix uncovered.
The last annotation at a repeated time wins.

Use `/top-camera` or the left stereo `/top-left-camera` as `top`.
`/left-wrist-camera` and `/right-wrist-camera` supply the wrist views.
All three output views are required. The ZED-X right eye and optional
`-info` calibration topics stay in the source.

| Station | Decoded input | Output layout |
|---|---|---|
| RealSense | 640×480 | `top+left_wrist+right_wrist_640x480` |
| RealSense wide | 848×480 | `top+left_wrist+right_wrist_848x480` |
| ZED-X | 1920×1200 | `top+left_wrist+right_wrist_640x400` |

Each `foxglove.CompressedVideo` message carries one Annex B image. Use its
declared H.264 or H.265 format and map decoded display frames to input
messages by PTS. The CPU path uses the project's [PyAV dependency](../../pyproject.toml).
A missing state stream, no usable camera, conflicting camera topics, an invalid
instruction or a frame mismatch fails the episode. A partial set reaching
layout validation is skipped. See [recovery](../usage.md#resume-or-diagnose-a-conversion).

## Convert this source

Install the [YAM package](../usage.md#robot-models) under `assets/robot_models/yam`.

```bash
loom-data download abc130k select --per-task 1
loom-data download abc130k download
loom-data convert run --dataset abc130k --workers 2
```

The sample selects up to one episode **per task**. Restrict selection with
`--task` and an exact task directory name to download from a single task.
