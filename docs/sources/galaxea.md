# Galaxea Open-World Dataset

The [release](https://huggingface.co/datasets/OpenGalaxea/Galaxea-Open-World-Dataset)
contains two embodiments. The same `ee_pose` field locates the flange on
R1 Lite and the gripper base on R1 Pro. Read **each task's `robot_type`**
before interpreting a pose.

[Convert this source](#convert-this-source) · [Trajectory contract](../contract/data/trajectory.md)

## Transform the recorded pose

`observation.state.{left,right}_ee_pose` holds metres and an xyzw quaternion.
Use measured torso joints to move this recorded pose into the chassis frame.
Arm joint arrays check embodiment and shape. The converter retains the measured
arm pose, since joint and pose topics can differ slightly in time.

```text
T_chassis_eef = T_chassis_torso(joints) @ T_torso_native @ T_native_eef
```

| Quantity | `r1lite` / A1X | `r1pro` / A2 |
|---|---|---|
| Arm joints per side | 6 | 7 |
| `observation.state.torso` | Three angles and a zero placeholder | Four angles |
| Native reference | `torso_link3` | `torso_link4` |
| Native tool | `arm_*_link6` | `arm_*_gripper_base_link` |
| Export mount | `arm_*_link6` | `arm_*_link7` |
| Mount in native metres | `[0, 0, 0]` | `[0.0295, 0, 0.16065]` |
| Export X, Y, Z in native axes | +X, +Y, +Z | −Z, +Y, +X |
| Translation override | `--r1lite-eef-offset X Y Z` | `--r1pro-eef-offset X Y Z` |

The Pro fixed joint from link7 to the gripper base translates by
`[-0.0295, 0, -0.16065]` m with identity rotation. Invert that translation
to recover the mount. The following rotation puts Z on the wrist camera side.

```text
R_native_eef_pro = [[ 0, 0, 1],
                    [ 0, 1, 0],
                    [-1, 0, 0]]
```

The [20-sample fixture](../../tests/fixtures/galaxea_pose_samples.json)
covers four instants in episode zero of five tasks. Comparisons with arm
FK support these frame assignments. Actual mounting error remains unknown.
See the [Lite interface](https://docs.galaxea-ai.com/Guide/R1Lite/software_introduction/ros2/R1Lite_Software_Introduction_ros2/),
[Pro interface](https://docs.galaxea-ai.com/Guide/R1Pro/software_introduction/R1Pro_Software_Guide_ROS2/)
and [model definitions](https://github.com/OpenGalaxea/GalaxeaManipSim/tree/abe7f5161eeaa150e6eaffdf443af5df7f23f356/galaxea_sim/assets).
Package manifests record asset provenance.

## Select a fixed reference

The source lacks a usable odometry pose. The [adapter](../../src/loom_data/sources/galaxea.py)
keeps an episode only when **every** `action.chassis.velocities` component
is finite and has magnitude at most `1e-6` throughout. Invalid command rows
or motion commands skip the whole episode. Malformed metadata, time, state
or video remains a conversion failure. A run with no accepted episodes
cannot publish a layout.

| Field | Why it matters |
|---|---|
| `action.chassis.velocities` | Check the declared shape. Older samples use `[vx,vy,vz,wx,wy,wz]`, all 227 tasks inspected on 2026-09-27 used `[vx,vy,wz]`. |
| `observation.state.chassis` | Wheel steering feedback, sometimes combined with wheel velocities. It supplies no base pose. |
| `observation.state.chassis.velocities` | Linear wheel speeds. The filter does not require these values. |
| `observation.state.chassis.imu` | Insufficient to recover translation directly. Inspected samples also showed orientation jumps. |

Zero commands support a fixed-base assumption. Sliding or external pushes
remain possible. In a five-task sample, 193 of 224 Lite episodes and all
20 Pro episodes passed, for 213 accepted and 31 skipped.

## Align opening, images and language

- `observation.state.{left,right}_gripper` measures G1 stroke in millimetres.
  Accept scalar or singleton readings. Use `clip(stroke_mm / 100, 0, 1)`
  and reject nonfinite values.
- The inspected AV1 videos use 15 fps. The float32 `timestamp` column in
  seconds is the shared row clock. [Resample](../contract/data/trajectory.md#resampled-input)
  onto 30 fps within the recorded interval. Midpoints interpolate state and
  repeat the earlier image. Nominal rates within 1% of 30 pass rows through.
- Select `head_rgb`, `left_wrist_rgb` and `right_wrist_rgb` as `top`,
  `left_wrist` and `right_wrist`. Require all three with display counts equal
  to the source row count. Omit `head_right_rgb`.
- Use a single consistent coarse instruction as the episode goal. Keep fine
  instructions as subtasks, leaving blank intervals uncovered. For bilingual
  labels keep the English text, including quoted characters on signs.
  The last label at a repeated time wins. Quality labels are invalid instructions.

## Convert this source

Install the [model packages](../usage.md#robot-models).
`--model-dir` points to the parent of `galaxea_r1lite/` and `galaxea_r1pro/`.
The downloader selects task archives. Extract them before conversion.

```bash
loom-data download galaxea select --count 5
loom-data download galaxea download
loom-data download galaxea extract
loom-data convert run --dataset galaxea --workers 2
```

## Read a task

Under `dataset/raw/Galaxea-Open-World-Dataset/`, each unpacked task is a
LeRobot v2.1 dataset. `meta/info.json` provides paths, chunk size, rate and
embodiment. `meta/episodes.jsonl` gives lengths and local indexes.
`meta/tasks.jsonl` maps text indexes. A Parquet table under `data/chunk-*/`
and a separate MP4 per camera under `videos/chunk-*/` share the episode number.
Exports use `<task_directory>_episode_<index:06d>` to distinguish repeated indexes.

Use `--robot-type r1lite` or `--robot-type r1pro` to restrict discovery.
Both `--limit` and `--limit-episodes` count candidates before chassis filtering.
