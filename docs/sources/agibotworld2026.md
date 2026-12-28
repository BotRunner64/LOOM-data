# AgiBot World 2026

[AgiBot World 2026](https://huggingface.co/datasets/agibot-world/AgiBotWorld2026)
records flange poses relative to a **moving arm base**. Recover waist motion
with the [G2 model](../usage.md#robot-models) in `assets/robot_models/agibot_g2`.
[AgiBot Beta](agibotworld_beta.md) already includes that motion and uses a
different tool rotation.

[Convert this source](#convert-this-source) · [Trajectory contract](../contract/data/trajectory.md)

## Recover the mount in a fixed frame

A bend at the waist can move both hands even if the arms stay still relative
to the torso. Multiply the recorded flange pose by the measured waist
transform to retain that movement. Use the per-archive state indices for
these fields.

| Source field | Measurement |
|---|---|
| `state/end/arm_position` | Left xyz then right xyz, metres |
| `state/end/arm_orientation` | Left xyzw then right xyzw |
| `state/waist/position` | Five measured joints for `body_joint1` through `body_joint5` |
| `state/robot/position`, `state/robot/orientation` | Chassis xyz and xyzw, present or absent together |
| `state/{left,right}_effector/position` | One measured gripper value per hand |

With `T_A_B` mapping B into A, compose the following transforms.

```text
T_fixed_eef = T_fixed_base @ T_base_arm_base(waist) @ T_arm_base_flange @ T_flange_eef
R_flange_eef = [[0,  0, 1],
                [0, -1, 0],
                [1,  0, 0]]
```

Use the `crsB + omnipicker` model only from `base_link` to `arm_base_link`.
Its arm lengths disagree with the recorded poses. The flange origin is the
mount. `--eef-offset X Y Z` overrides the default `0 0 0` metres in flange
axes. The 0.207056 m long-finger pad offset would locate a different point.
Approach is flange +Z and the back of the hand is flange +X, toward the camera.

The [G2 IK/FK convention](https://github.com/AgibotTech/genie_sim/blob/6ca11c7593ecf6b7dae58c28fd19f4a789a0dd46/source/geniesim_benchmark/src/geniesim_benchmark/utils/g2_ikfk_converter.py)
and a rigidity check support this choice. Sampling every tenth frame of the
first inspected episode after waist composition gave wrist camera position
standard deviations below 4 × 10⁻⁸ m per component relative to the flange.
[Six regression samples](../../tests/fixtures/agibotworld2026_pose_samples.json)
test the relationship. Physical camera and mount calibration remain separate.

### Missing chassis poses

Keep valid measured poses. Empty index lists or simultaneous all-zero position
and quaternion indicate missing data. If **any** pose is missing, require finite
`action/robot/velocity` commands with magnitudes at most `1e-6` throughout
that episode. Use the commands only for this check.

| Observed case | Handling |
|---|---|
| `task_3401/399093_399454.tar.gz`, empty indices for 14 episodes, zero commands across 38,345 frames | Use an identity base transform |
| `task_3777/368929_370517.tar.gz`, episode 1 all zero | Same stationary-base assumption |
| `task_3402/375260_377477.tar.gz`, episode 56 with 1,655 valid then 858 zero rows | Carry the last measured pose forward. Leading gaps use the first valid pose. |

Invalid quaternions, a zero quaternion with nonzero position, or missing poses
with unverified stationarity fail conversion.

## Interpret the grippers, images and text

Five inspected archives contained readings near `[-0.91, 0]`. At frame 0 of
the first inspected task 3401 episode both readings were zero with open hands.
At frame 1000 the hands grasped an object at about −0.64064 and −0.63882.
Use `clip(1 + value / 0.91, 0, 1)`. The endpoint is empirical. Verify it for
other hardware before treating it as a physical opening.

- The common clock starts at zero. Convert float32 seconds to rounded
  nanoseconds. [Pass through](../contract/data/trajectory.md#row-aligned-input)
  nominal 30 fps rows or resample using the recorded times.
- `top_head`, `hand_left` and `hand_right` supply `top`, `left_wrist` and
  `right_wrist`. Require all three RGB streams with one display frame per
  row. Ignore depth maps. The inspected RGB videos use AV1.
- Use nonblank `default` track instructions on half-open source frame ranges.
  An end of N includes the last sample. Keep `tasks[0]` as the separate goal.
  Other tracks may overlap and are ignored. Overlapping or out-of-range
  default segments fail conversion.

The head view itself can move. In the same episode, sampled head extrinsics
changed by up to about 0.47 m and 91° relative to frame zero. A fixed viewer
angle can match a single instant. Continuous projection would need per-frame
calibration beyond the [trajectory contract](../contract/data/trajectory.md).

## Convert this source

```bash
loom-data download agibotworld2026 select --count 5
loom-data download agibotworld2026 download
loom-data convert run --dataset agibotworld2026 --workers 2
```

## Keep the archives intact

Use `dataset/raw/AgiBotWorld2026/` or point `--input-dir` to a directory
of archives or a single `task_<number>/<start>_<end>.tar.gz`. The example
samples archives from `ImitationLearning/CommercialSpaces`. One archive
can contain many episodes. `--limit` counts archives and `--limit-episodes`
counts candidates across them. Allow temporary space for a source MP4 per
worker. The [adapter](../../src/loom_data/sources/agibotworld2026.py) reads
archives sequentially and commits individual episodes as they finish.

Each inspected archive is an independent LeRobot v2.1 dataset for `g2a`.
The archive index expects metadata and frame tables before the videos.

| Archive member | What the converter reads |
|---|---|
| `data/meta/info.json` | Per-archive `observation.state.field_descriptions` indices, cameras, fps and optional `instruction_segments` |
| `data/meta/episodes.jsonl` | Local episode number, length and `tasks[0]` |
| `data/data/chunk-*/episode_*.parquet` | Measured state, float32 seconds, consecutive frame and episode IDs |
| `data/videos/chunk-*/observation.images.*/episode_*.mp4` | One video per camera and episode |

The exported ID prefixes the local episode name with task and archive range.
State vector lengths vary. Read the index list for each field in the current archive.
