# Text annotations

Each row in `annotations.parquet` describes a frame interval in a recording
or a [whole image](#image-files).

| Dataset | ID column | Frame clock | Unlabeled dataset |
|---|---|---|---|
| [Trajectory](data/trajectory.md#2-layout-and-files) | `episode_id` | 30 fps | Keep an empty table |
| [Video](data/video.md#frame-clock) | `video_id` | Recording's `fps` in `videos.parquet` | File optional |
| [Image](data/image.md#image-index) | `image_id` | None | File optional |

For a cross-dataset lookup, [Catalog](catalog.md) exposes
`catalog.annotations(id)` as rows of `id, type, start, end, text`.
Image rows return `None` for both bounds. The files keep their local IDs.

## Timed annotations

Trajectory and Video use five columns. Measure intervals on the recording's
own frame clock.

For example, one trajectory has a task and two known subtasks.

| episode_id | type | start | end | text |
|---|---|---:|---:|---|
| ep_2 | subtask | 0 | 138 | Lay the shirt on the table. |
| ep_2 | subtask | 438 | 645 | Fold the shirt into a long strip. |
| ep_2 | task | 0 | 862 | Take the shirt out of the basket and fold it. |

At frame 200 only the task is known. At frame 438 the second subtask applies.

- All five columns are non-null. The ID, `type` and `text` are UTF-8
  strings. Use the recording's stable ID and nonblank text.
- `start` and `end` are int64 frame boundaries. Frame zero is the first
  retained frame. A row covers `[start, end)` within `[0, length)`.
- A `task` covers the entire recording. A `subtask` covers a nonempty interval.
  Sort by recording ID, then `type`, then `start`. Intervals for the same
  recording and type cannot overlap.
- Leave gaps uncovered. A missing row means unknown.

Remap boundaries whenever the time origin or frame clock changes, even
if lengths stay the same. For example, the interval from 2 s up to 3 s corresponds
to `[48, 72)` at 24 fps and `[60, 90)` at 30 fps.

## Trajectory files

The trajectory reader checks the fixed metadata fields `loom.schema=text-v1`,
`loom.ticks_per_second=30` and `loom.timeline`. The last field is the lowercase
SHA-256 hex digest of UTF-8 lines `<episode_id> <length>\n` in episode index
order, including unlabeled episodes. This checks the inventory.

Read with `loom_data.annotations.Annotations(path, dataset.episodes).get(episode_id)`.
Write a complete table with `loom_data.annotations.write(path, dataset.episodes, rows)`.

## Video files

Join by `video_id` once per recording. The same text covers all synchronized
views. A video can have `task` and `subtask` instructions just like an episode.
It can also have a `caption` describing visible content over an interval or
a `generation_prompt` covering the whole clip.

| video_id | type | start | end | text |
|---|---|---:|---:|---|
| fold_007 | caption | 48 | 72 | The person folds the left sleeve. |
| fold_007 | task | 0 | 240 | Fold the shirt. |

Keep a generation prompt separate from the task instruction. The generated
clip may show a different action than the one requested.

## Image files

Image annotations use three nonempty UTF-8 strings. Each `image_id` must
identify one image in `images.parquet`. Multiple rows can describe the same image.
Omit `start` and `end` because a still image has no frame clock.

| image_id | type | text |
|---|---|---|
| table_007 | caption | The blue mug is on the tray. |
| table_007 | task | Place the blue mug on the tray. |

Use `caption` for visible content, `task` for an instruction and
`generation_prompt` for the text used to generate an image. Each is optional.
