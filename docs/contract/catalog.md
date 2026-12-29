# Catalog

Two layouts can both contain an episode called `ep_2`. The catalog gives
each recording its own integer ID. A [pair](pairing.md) can now refer to a
recording without carrying the source name, layout path or camera selection.

| id | type | source | storage_id | item_id | path | length |
|---:|---|---|---|---|---|---:|
| 0 | trajectory | robot | robot/a | ep_2 | /export/robot/a | 862 |
| 1 | trajectory | robot | robot/b | ep_2 | /export/robot/b | 420 |
| 2 | video | human | human/fold | fold_007 | /videos/fold | 240 |
| 3 | image | goals | goals/main | table_007 | /images/goals | null |

## Build from an inventory

Use a JSON array like this one as build input. Training and the multi-layout
viewer read the resulting Parquet file.
Relative paths resolve from the JSON file. Each entry describes a complete
layout or media dataset.

```json
[
  {"source":"robot", "path":"/export/robot/a"},
  {"source":"robot", "path":"/export/robot/b"},
  {"source":"human", "path":"/videos/fold", "type":"video", "storage_id":"human/fold"},
  {"source":"goals", "path":"/images/goals", "type":"image", "storage_id":"goals/main"}
]
```

```bash
loom-data catalog layouts.json catalog/catalog.parquet
loom-data view catalog/catalog.parquet
```

The builder reads episode metadata and media indexes. It checks supplied
trajectory totals (`episodes`, `frames`) and never opens the state tables
or media. The viewer lists trajectories. A link ending in `?id=1` follows
episode 1 across changes in page order.

```python
from loom_data.catalog import Catalog

catalog = Catalog("catalog/catalog.parquet")
storage, local_id = catalog.resolve(1)
print(storage.path, local_id)
print(catalog.annotations(1))
```

## Identity and updates

One external Parquet file holds one row per item. All fields are required.
`id` is a nonnegative int64. `length` is the positive int64 frame count
for a recording and null for a still image. All other columns are non-null
UTF-8 strings. The footer stores the sum of trajectory lengths as
`loom.trajectory_frames`. This lets the launcher size the state cache
without opening thousands of layouts. Rows of a storage are contiguous
and share its absolute path, source and type. Parquet
dictionary encoding compresses repeated values. The path points to the
directory holding the local index.

| Type | Local index | Meaning of `item_id` |
|---|---|---|
| [trajectory](data/trajectory.md) (default) | `meta/episodes/` | One `episode_id` |
| [video](data/video.md) | `videos.parquet` | One `video_id` across all views |
| [image](data/image.md) | `images.parquet` | One `image_id` |

- `source` records provenance. Each `storage_id` names one dataset in the
  collection. For existing exports it defaults to `source/[piece/]layout`
  starting at the nearest directory named after the source, or the absolute
  path if absent. Give new datasets explicit stable storage IDs.
- Rerun the command **against the same catalog file**. The key
  `(storage_id, item_id)` keeps its integer through reordering, cleaning and
  moves. When moving a dataset, keep the same storage ID. Never reuse that
  key for different material. Moving items between storages or changing
  local IDs requires an explicit identity mapping before refreshing.
- Each supplied storage replaces its membership. Missing items retire.
  Omitted storages remain unless you pass `--prune` with the full inventory.
  Retired IDs stay unused. Reimporting a retired item assigns a fresh ID.
- A writer locks the catalog, assigns new IDs from Parquet metadata
  `loom.next_id`, then publishes the file by atomic replacement.
  `loom.catalog` identifies the collection so a reader can reject pairs
  from another catalog. Keep one writable master. Back it up with its pairs.
  Rebuilding from scratch creates a different collection.
- Readers bind the IDs to the current episode order once with
  `storage.align(local_ids, lengths)`. They can keep dense array positions for training.
  Reopen after refreshing. A checkpoint needs the same ordered training pool.

Local [annotations](annotation.md) remain authoritative. Only the catalog
lookup translates local IDs. Refresh affected pairs when membership changes.
