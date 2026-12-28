# AgiBot World Beta

[AgiBot World Beta](https://huggingface.co/datasets/agibot-world/AgiBotWorld-Beta)
records both flanges in the chassis frame. **Waist motion is already present.**
Adding the [2026 waist transform](agibotworld2026.md) would count it twice.
The [Beta adapter](../../src/loom_data/sources/agibotworld_beta.py) needs no
model assets.

[Convert this source](#convert-this-source) · [Trajectory contract](../contract/data/trajectory.md)

## Interpret a state row

| HDF5 path | Shape | Meaning |
|---|---|---|
| `timestamp` | `[N]` | Nondecreasing int64 nanoseconds with positive total span |
| `state/end/position` | `[N,2,3]` | Left then right flange xyz in metres |
| `state/end/orientation` | `[N,2,4]` | Left then right xyzw |
| `state/effector/position` | `[N,2]` | Measured gripper readings, increasing toward closed |
| `state/robot/position` | `[N,3]` | Chassis xyz in odometry coordinates |
| `state/robot/orientation` | `[N,4]` | Chassis xyzw |

`state/waist/position` contains pitch and lift. Independent FK with the
[G1_120s model](https://github.com/AgibotTech/genie_sim/blob/6ca11c7593ecf6b7dae58c28fd19f4a789a0dd46/source/geniesim_benchmark/src/geniesim_benchmark/app/robot_cfg/G1_120s/G1_120s.urdf)
at [six samples of episode 881865](../../tests/fixtures/agibotworld_beta_pose_samples.json)
matched the recorded orientations. Translation differed by a constant −0.3 m
Z offset plus micrometre-scale residuals. Keep the recorded origin. A constant reference shift
cancels in [body-frame motion](../contract/data/trajectory.md#what-stays-fixed).

### Mount and tool axes

```text
T_fixed_eef = T_odom_base @ T_base_flange @ T_flange_eef
R_flange_eef = [[0, -1,  0],
                [0,  0, -1],
                [1,  0,  0]]
```

Both hands use the flange origin. In flange coordinates, the approach is +Z,
opening axis −X and back of hand −Y. First-frame wrist extrinsics from one
episode in each of 131 pretrain-1kh tasks placed both cameras on the negative
Y side, with median offsets −70.5 and −58.1 mm. Wrist images in episode
670670 also showed opening along the exported Y axis.

| Option | Default | Interpretation |
|---|---|---|
| `--eef-offset X Y Z` | `0 0 0` | Mount in flange metres for both hands |
| `--left-tool-rpy R P Y`, `--right-tool-rpy R P Y` | `[π/2, -π/2, 0]` on both sides | Independent overrides in radians |
| `--gripper-open`, `--gripper-closed` | 35, 120 | Provisional endpoints in source units |

At frame 0 of episode 881865, wrist images showed open fingers at about
35.73 and 35.11. At frame 250 the left hand held the bottle at about 117.07.
Despite the card's width description, these readings increase during closure.
Use `clip((value - 120) / (35 - 120), 0, 1)`. Verify endpoints for other
firmware or hardware. They do not measure fingertip distance directly.

### Missing base poses

A simultaneous all-zero position and quaternion marks missing odometry.
Require a finite `[N,2]` `action/robot/velocity` array with every magnitude
at most `1e-6` for the entire episode before filling any such sample.

- If all rows are missing, use identity (`stationary_base_identity`).
- For a partial gap keep the last measurement, using the first valid pose for
  leading gaps (`stationary_base_fill`). Preserve all valid measurements.
- Drop on unverified stationarity, invalid rotations or a zero quaternion at
  nonzero position. No command integration is performed.

In a sample of one episode from each of 233 tasks, 50 had all-zero poses
and zero commands. Among 183 with odometry, none combined zero commands with
motion over 0.1 m or 10°. The [recovery check](../../src/loom_data/sources/policy.py)
still runs per episode.

## Align images and annotations

The HDF5 clock determines timing. Pair displayed frame `i` with row `i` as in
the [Alpha reader](https://huggingface.co/datasets/agibot-world/AgiBotWorld-Alpha/blob/main/scripts/convert_to_lerobot.py).
Infer the rate from positive timestamp intervals and use the
[row-aligned rule](../contract/data/trajectory.md#row-aligned-input).
The MP4's nominal 30 fps and zero-based PTS alone cannot establish acquisition times.

Select `head_color`, `hand_left_color` and `hand_right_color` for `top`,
`left_wrist` and `right_wrist`. The sample yields
`top+left_wrist+right_wrist_640x480`. Omit three head and two rear fisheye
views at 960×768. All three selected cameras must be present.

Read `label_info.action_config` (also accepts `lable_info`). Apply nonblank
`action_text` to `[start_frame, end_frame)` using HDF5 times. Fill gaps with
`task_name`. An end of N reaches the last sample. An end of N−1 leaves the
last row to the next segment or task fallback. Identical annotation objects
are deduplicated. Conflicts reject only the affected episode.

Missing state, RGB or annotations, unsupported `[N,12]` dexterous hands,
invalid measurements, broken video, frame mismatches and invalid intervals
are recorded as drops. `action/end` length is irrelevant. Disk and program
errors remain [retryable failures](../usage.md#resume-or-diagnose-a-conversion).

## Convert this source

```bash
loom-data download agibotworld_beta select --count 5
loom-data download agibotworld_beta download
loom-data convert run --dataset agibotworld_beta --workers 2
```

## Match tasks to episodes

Keep the unpacked tree below `dataset/raw/AgiBotWorld-Beta/` or `--input-dir`.

```text
proprio_stats/<task>/<episode>/proprio_stats.h5
observations/<task>/<episode>/videos/*.mp4
task_info/task_<task>.json
```

With `subset_manifest.json` only listed episodes are considered. Otherwise
scan numeric task and episode directories under `proprio_stats/`. Each ID
becomes `task_<task>_episode_<episode>`. Limits count candidates, including drops.

Upstream TAR ranges can overlap and contain sparse IDs. The downloader
matches actual members using both IDs. Selection can download large archives
to `.archives/`. The selection budget `--max-download-gib` defaults to 4.
Keep the same `--output-dir` on both download steps if
changing it. The converter reads unpacked files and ignores cached TARs,
depth and camera parameters.

<details>
<summary>Reference archive sizes and frame counts</summary>

At revision `2252b3fdc88dc67fa5d5e4b771e1b86f5e71c278` the downloader matched
`proprio_stats/866961-940165.tar` and `observations/694/881816-883115.tar`
for task 694, “Twist the bottle cap”. All eight AV1 streams per episode decoded
to the corresponding HDF5 row count.

| Episode | 881865 | 881883 | 881898 | 881984 | 883115 |
|---|---:|---:|---:|---:|---:|
| Rows per stream | 2,000 | 1,825 | 1,848 | 1,892 | 1,878 |

The selected HDF5 and RGB files occupied about 254 MiB. Matching archives took
about 3.55 GiB plus about 253 MiB for an unmatched cached archive.

</details>
