# 10Kh-RealOmin-OpenData

[RealOmin](https://huggingface.co/datasets/genrobot2025/10Kh-RealOmin-OpenData)
tracks the central camera of each gripper. The [adapter](../../src/loom_data/sources/realomin.py)
moves that origin to a nominal V3 rear mount, preserving each hand's fixed
visual-inertial odometry (VIO) world. The two wrist views are the only cameras
in the export. Conversion uses stored transform values and needs no robot files.

[Convert this source](#convert-this-source) · [Export contract](../contract/export-contract.md)

## Map the camera to the mount

The [Matrix Studio convention](https://docs.genrobot.ai/products/matrix-studio#_5-data-instruction)
places the raw origin at the central optical center with X forward, Y left
and Z up. World starts at the initial camera center with Z against gravity.
In the sample, `/vio/eef_pose` agrees with `/sim/robot_info.base_link.transform`.
The camera-to-mount transform stays fixed as the gripper opens.

```text
T_world_eef = T_world_raw @ T_raw_eef
p_raw_eef = [-0.068277831741, 0.000372712242, -0.098051703299] m
R_raw_eef = Ry(-15°)
openness = clip(value / 0.103, 0, 1)
```

| Option | Default | Units |
|---|---|---|
| `--eef-offset X Y Z` | `p_raw_eef` above | Metres in raw axes |
| `--tool-rpy R P Y` | `[0, -π/12, 0]` | Radians |
| `--gripper-open`, `--gripper-closed` | 0.103, 0 | Metres |

The rotation points X along finger extension and Z toward the back of the
hand. The stated encoder range supplies common endpoints. Finite overshoots
are clipped. With overrides use `clip((value - closed) / (open - closed), 0, 1)`.

## Match hands, messages and images

Use the MCAP channel to select `/robot0` (left) or `/robot1` (right).
The right-hand payload's `header.topic_name` can say `robot0`.
Use integer nanoseconds from `header.timestamp` for every stream.
The MCAP log and publish times serve different purposes.

| Topic suffix | Interpretation |
|---|---|
| `/vio/eef_pose` | `world` position and xyzw orientation at the central camera |
| `/sensor/magnetic_encoder` | Measured finger separation in metres |
| `/sensor/camera0/compressed` | H.264 camera data, one message per display frame |
| `/sensor/camera0/camera_info` | Calibration including `K/D/R/P` and `T_b_c`, excluded from sizing |
| `/sensor/imu` | Angular velocity and acceleration, unused |

Four state streams and two cameras have independent sample counts and rates.
Use their [common interval](../contract/export-contract.md#resampled-input).
Map decoded frames back to acquisition times, then choose the nearest image
for each 30 fps output instant.

The inspected `camera_info` reported 640×480 while decoded images measured
1600×1300. The 16:13 frames yield `left_wrist+right_wrist_640x520`.
Both wrists are required. Check calibration separately before using it for
projection. See also the [vendor reader](https://github.com/genrobot-ai/das-datakit).

Missing streams, invalid world poses, nonfinite readings, decreasing state
times, known MCAP corruption and frame mapping or decoding errors drop the
episode. Operational errors remain [failures](../usage.md#resume-or-diagnose-a-conversion).

## Convert this source

```bash
loom-data download realomin select --count 5
loom-data download realomin download
loom-data convert run --dataset realomin --workers 2
```

## Identify a trajectory

Each MCAP contains one trajectory with embedded Protobuf schemas. Use
`dataset/raw/10Kh-RealOmin-OpenData/` or `--input-dir`. With `subset_manifest.json`,
discovery reads only listed MCAPs. Otherwise it walks the tree, excluding hidden
directories. The ID is `realomin_` plus the first 16 hexadecimal digits of the
SHA-256 of the relative POSIX path. Moving a file between skills changes its ID.

The nearest nonnumeric parent directory supplies the instruction. For example,
`Cooking_and_Kitchen_Clean/clean_bowl/00001/00032.mcap` produces “clean bowl”.
Numeric Stage 2 groups can leave only the scene name, such as
“Clutter Tidy-Up [Stage2]”. Use `--instruction TEXT` for a common label
if no suitable directory exists. No subtask annotations are inferred.

## Reproduce the V3 translation

The capture gripper lacks a flange link. The paired controller has one,
but its base origin differs. The [geometry helper](../../src/loom_data/robot/realomin_mount.py)
registers the two models using the drive pivots.

1. Match capture `joint_1` and `joint_2` to controller `joint1` and `joint2`.
   Align their midpoints and the fixed rotations of the first pivots. The
   largest pivot residual is 0.0001 m. The helper rejects a residual over 1 mm.
2. Transfer the controller's `joint_Flange` origin
   `[-0.067889, -0.000038794, -0.097619]` m into the capture base to obtain
   `[-0.069069831741, 0.000491298867, -0.099666510099]` m.
3. Identify camera0 with the middle camera `joint_ca2` at
   `[-0.000792, 0.000118586625, -0.0016148068]` m. Convert optical axes
   (right, down, forward) to the raw convention. Subtract the camera origin
   and express the difference in raw axes to obtain `p_raw_eef`.

This is nominal model registration. The optical-center assumption, CAD
differences and assembly errors limit accuracy. Override the transform when
measured extrinsics are available.

Extract the V3 gripper and controller-with-flange archives from the
[vendor changelog](https://zcnma1sv5kma.feishu.cn/wiki/CKpbwye45iOlrckukIPc5hKCndh)
into the current directory to rerun the calculation.

```bash
loom-data robot realomin-mount \
  --gripper-urdf DAS_Gripper_V3/urdf/DAS_Gripper_V3.urdf \
  --controller-urdf DAS_Controller_V3_with_flange/urdf/DAS_Controller_V3_with_flange.urdf
```

Compare the offset, capture-base point, residual and both hashes with the
[geometry fixture](../../tests/fixtures/realomin_v3_mount_geometry.json).

| URDF | SHA-256 |
|---|---|
| `DAS_Gripper_V3.urdf` | `dab31fdcd0978b2c49e014981eee119988ae41eb484a21c07f496abc95fd160c` |
| `DAS_Controller_V3_with_flange.urdf` | `45fcd5f7585a25933d6a1e471024ac7e7f9a7e8328e4502926f8944f74ca77db` |

<details>
<summary>Reference recording IDs and durations</summary>

Revision `fcbc0d38550e134f273426aa7c9cc2b491270bc4` had 724 recordings
in `Cooking_and_Kitchen_Clean/clean_bowl/00001`. Seed 42 selected five files
(about 304 MiB including the gripper asset). These durations cover source
messages before intersection and resampling.

| MCAP stem | 00032 | 00246 | 00307 | 00526 | 00557 |
|---|---:|---:|---:|---:|---:|
| Seconds | 103.47 | 53.93 | 91.35 | 32.25 | 52.25 |

</details>
