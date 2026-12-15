# Anomaly contract

A hand appears to jump 3 cm for two frames and then returns. If the surrounding
poses are stable, that jump can become a spurious training target. If the
hand is already moving, a two-frame change alone tells us much less.

`check` reports intervals in the [exported state](export-contract.md#4-state-and-coordinate-frames).
`clean` makes its own pass over state and changes the layout in place.
Neither evaluates image content or the meaning of an instruction.
The defaults are starting points for review. An empty report cannot certify a recording.

## Detection rules

| Reason | Default trigger at 30 fps | Cleaning decision |
|---|---|---|
| `boundary_idle` | More than 90 frames at either end | Trim a long end, normally retaining 30 idle frames |
| `internal_idle` | More than 300 frames in an interior segment | Drop episode |
| `eef_spike` | 1–4 frames away from a stable pose with a peak over 2 cm or 10° | Interpolate, or drop if more than five events |

### What counts as motion

Compare both hands to a reference frame. An episode moves if **any** quantity
on either hand exceeds its tolerance. A stationary left arm is fine while the
right gripper opens. All comparisons are strict, so equality stays within tolerance.

| Quantity | Distance | Default | Option |
|---|---|---|---|
| Mount position | Euclidean | 0.01 m | `--position-tolerance-m` |
| Orientation | Shortest rotation angle | 5° | `--orientation-tolerance-deg` |
| Opening | Absolute difference | 0.05 | `--openness-tolerance` |

### Boundary idle

Compare consecutive frames from the start to frame zero until motion.
Independently scan backward against the final frame. Report each end lasting
more than `--max-boundary-idle-s` (3 seconds). If every frame stays within
tolerance of the first, report at most one interval.

### Internal idle

Anchor a segment at its first frame. The first frame that moves relative to
that anchor becomes the next anchor. Ignore the first and last segments.
Report each remaining segment longer than `--max-internal-idle-s` (10 seconds).

This distinction matters during slow motion. A hand advancing 2 mm per frame
can exceed the 1 cm tolerance relative to its starting point even though every
adjacent pair differs by only 2 mm.

### EEF spike

Test each arm independently. For an interval `[s, e)` the anchor is `a = s - 1`.
All comparisons below use the pose at `a`.

| Frames | Required behavior |
|---|---|
| `a-3` through `a-1` | All three exist and stay within tolerance |
| `s` through `e-1` | Each of 1–4 frames exceeds a motion tolerance. At least one exceeds `--position-spike-min-m` (0.02 m) or `--orientation-spike-min-deg` (10°). |
| `e` through `e+2` | All three exist and return within tolerance |

A lasting step, a longer excursion or insufficient stable context fails this
test. Short excursions can span several output frames after resampling.
Gripper opening can legitimately reverse quickly and is excluded from this rule.

## Cleaning order

1. Count spike intervals across both arms. Above `--max-spikes` (5), drop the
   episode with reason `eef_spike`. Otherwise interpolate between frames
   `s-1` and `e`, linearly for position and by SLERP for rotation.
2. Recompute idle segments on the repaired state. A spike may have split one
   long pause into two short ones. Drop the episode for any internal idle.
3. Recompute the ends. Drop a completely motionless episode **even if it is
   too short to trigger a report**. Also drop if both long ends meet or
   overlap, or the proposed trim leaves fewer than two frames.
4. At each flagged end keep `round(30 × keep_idle_s)` frames next to motion
   (`--keep-idle-s` defaults to 1). Move the start backward to the latest
   shared keyframe at or before it so every camera can be cut without
   re-encoding. The actual retained interval may therefore be longer.

See [cleaning and recovery](../usage.md#clean-a-layout-in-place) for the
originals and log. The implementations are [anomalies.py](../../src/loom_data/check/anomalies.py)
and [clean.py](../../src/loom_data/check/clean.py).

## Read a report

The default `anomalies.jsonl` contains one JSON object per line in ascending
`episode_index` and then `start_frame` order. For example, these two lines
describe one affected episode.

```jsonl
{"episode_index":3,"reason":"boundary_idle","stream":null,"start_frame":0,"end_frame":123}
{"episode_index":3,"reason":"eef_spike","stream":"left_eef","start_frame":200,"end_frame":202}
```

The first 123 frames are idle for 4.1 seconds. The left pose jumps on frames
200 and 201. Inspect frames 199 and 202 to see the endpoints a repair would
use. A report gives locations and reasons only.

| Field | Type | Interpretation |
|---|---|---|
| `episode_index` | integer | Local index in the checked layout |
| `reason` | string | One of the three rules below |
| `stream` | string or null | `left_eef` or `right_eef` for a spike, null for whole-episode motion |
| `start_frame` | integer | First affected frame, inclusive |
| `end_frame` | integer | First frame outside the range, exclusive |

Every successful report covers the full layout. No line for an episode means
no rule fired. A zero-byte report is valid. A missing file means no report is
available at that path. Regenerate reports after cleaning changes the indexing.
