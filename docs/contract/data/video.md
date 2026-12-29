# Video contract

A Video dataset needs one index, `videos.parquet`, and the files it points to.
Add [`annotations.parquet`](../annotation.md#video-files) only when there is
text to attach. The index doubles as the dataset description.

Use Video for recordings without measured state. To use just the images
from a [trajectory](trajectory.md), read its existing camera streams directly.
The catalog can index standalone videos. The viewer plays trajectories.

## Video index

Each row describes one view. A single-camera recording takes one row.
Synchronized cameras share a `video_id` and have distinct view names.

| video_id | view | path | fps | length | width | height |
|---|---|---|---:|---:|---:|---:|
| fold_007 | ego | head/007.mp4 | 24 | 240 | 1280 | 720 |
| fold_007 | side | side/007.mp4 | 24 | 240 | 640 | 480 |
| pour_002 | front | samples/pour.mov | 30 | 150 | 1920 | 1080 |

The three files above describe two recordings. To get both views of
`fold_007` at two seconds, read frame 48 from each file. For `pour_002`,
the same offset is frame 60.

All columns are required and non-null.

- `video_id`, `view` and `path` are nonempty strings. The pair
  `(video_id, view)` is unique. Keep the recording ID stable across moves
  and reordering. Across datasets, use the [catalog ID](../catalog.md).
- Resolve each path relative to the directory containing `videos.parquet`.
  File names, directory layout and codec are unrestricted.
- `fps` is a finite positive float64. `length` is the positive int64 frame
  count of this view. `width` and `height` are positive int64 pixel dimensions.

## Frame clock

Each recording has its own constant frame rate. Frame `k` occurs at `k / fps`
seconds from the first frame. All views of a recording must share the same
start time, frame rate and length. Frame `k` must show the same instant in
every view. Give unsynchronized clips separate IDs.

Use half-open frame intervals `[start, end)` within `[0, length)`. For variable-rate
sources, map images and any text intervals to a constant clock before indexing.
