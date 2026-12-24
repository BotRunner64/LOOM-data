# Text annotations

One `annotations.parquet` belongs to one [export layout](export-contract.md#2-layout-and-files).
Each row is an instruction on the cleaned episode clock.

| episode_id | type | start | end | text |
|---|---|---:|---:|---|
| ep_2 | subtask | 0 | 138 | Lay the shirt on the table. |
| ep_2 | subtask | 438 | 645 | Fold the shirt into a long strip. |
| ep_2 | task | 0 | 862 | Take the shirt out of the basket and fold it. |

At frame 200 only the task is known. At frame 438 the second subtask applies.

- All five columns are non-null. `episode_id`, `type` and `text` are UTF-8
  strings. Use the export's stable episode ID and nonblank text.
- `start` and `end` are int64 frame boundaries. Frame zero is the first
  retained frame. A row covers `[start, end)` within `[0, length)`.
- A `task` covers the entire episode. A `subtask` covers a nonempty interval.
  Sort by `(episode_id, type, start)`. Intervals within a type cannot overlap.
- Either type can be absent. Leave gaps uncovered. A missing row means
  unknown, including when the entire table is empty.
- File metadata records `loom.schema=text-v1`, `loom.ticks_per_second=30`
  and `loom.timeline`, the lowercase SHA-256 hex digest of UTF-8 lines
  `<episode_id> <length>\n` in episode index order, including unlabeled episodes.
  This checks the inventory. Re-map boundaries if the time origin or frame
  clock changes, even if lengths stay the same.

Read with `loom_data.annotations.Annotations(path, dataset.episodes).get(episode_id)`.
Write a complete table with `loom_data.annotations.write(path, dataset.episodes, rows)`.
The original LeRobot frame instructions remain available independently.
