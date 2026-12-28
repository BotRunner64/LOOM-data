# Packed video contract

A training sample may need one instant from three cameras. In a
[trajectory export](data/trajectory.md) these images live in three different MP4 files.
Packing puts their compressed packets next to each other in one shard.
A reader can fetch all three packets in a single range read. Decoding a
non-keyframe also requires the preceding frame for that camera.

The H.264 packet bytes stay unchanged. Keep the export for state, instructions
and metadata. [See the byte ranges for one frame](#4-read-a-frame).

## 1. Files and publication

Each layout has its own directory. See [pack paths](../usage.md#pack-videos-for-training)
for the difference between automatic and explicit destinations.

```text
<packed directory>/
├── info.json
├── episodes.parquet
├── frames.parquet
└── shards/
    ├── 000000.bin
    └── 000001.bin
```

**Wait for `info.json`** before reading. During packing, workers write index
fragments under `.work/`. Publication merges them and writes `info.json` last.

## 2. Shard order

Shards are numbered from zero with six digits. They contain whole episodes
in `episode_index` order. The planner starts a new shard after accumulating
about 4 GiB of source videos. A large episode can take a shard over the target.

Within an episode, all cameras for frame 0 precede all cameras for frame 1.
The camera order comes from `info.json`. For example, a three-camera layout
has the following byte sequence.

```text
frame 0                             frame 1
[top][left_wrist][right_wrist]      [top][left_wrist][right_wrist] ...
^ offset for row 0                  ^ offset for row 1
```

There is no padding between packets. Each retains the MP4 length-prefixed H.264
representation. Decoder configuration is stored separately for each video.

## 3. Episode index

`episodes.parquet` has one row per episode. In both tables `<key>` is a full
feature name such as `observation.images.top`.

| Column | Type | Meaning |
|---|---|---|
| `episode_index` | int64 | Layout-local episode number |
| `episode_id` | string | Stable source identifier |
| `length` | int64 | Number of frames |
| `shard` | int64 | Number of the file containing this episode |
| `<key>.extradata` | binary | H.264 decoder configuration from the MP4 `avcC` box, per camera |

Compare `(episode_index, episode_id, length)` row by row with the export.
Any mismatch invalidates the packing. Matching triples alone cannot detect
video content replaced in place.

## 4. Read a frame

`frames.parquet` has one row per frame ordered by `(episode_index, frame_index)`.

| Column | Type | Meaning |
|---|---|---|
| `episode_index` | int64 | Join to the episode index for shard and decoder configuration |
| `frame_index` | int64 | Zero-based position in the episode |
| `offset` | int64 | Byte offset of this frame's first camera in its shard |
| `<key>.size` | int32 | Packet length in bytes for this camera |
| `<key>.keyframe` | bool | Whether this packet starts a decoding sequence |

Suppose `offset = 1000` and packet sizes in camera order are 120, 80 and 90.
The second packet occupies bytes `[1120, 1200)`. For any camera, add the
sizes of preceding cameras in **that row** to its offset.

1. Find the episode and target frame. Look up the target camera's keyframe flag.
   If false, start one frame earlier in the same episode. The first frame is
   always a keyframe and keyframes are at most two frames apart.
2. Initialize an H.264 decoder with that episode's `<key>.extradata`. Read the
   selected camera packet for each row from the keyframe through the target.
3. Decode in order, flush the decoder and take the last image. A seek requires
   at most two packets for that camera.

[The round-trip test](../../tests/test_pack.py) implements this lookup and compares
each decoded RGB frame with the MP4. Its tiny fixture fits in memory. A training
reader should seek to the computed byte ranges.

## 5. Manifest

| `info.json` key | Value |
|---|---|
| `format`, `version` | `"loom-packed"`, `1` |
| `codec`, `fps` | `"h264"`, `30` |
| `cameras` | Present feature keys in top, left wrist, right wrist order |
| `episodes`, `frames` | Row counts of the episode and frame indexes |
| `shards` | Array in shard order, each entry containing `bytes` and the file's `sha256` digest |
