# Image contract

An image can be a standalone file or a specific frame of a recording.
For example, if frame 810 shows the completed task, index that frame once
and use the image's [catalog ID](../catalog.md) in [pairs](../pairing.md).
Training can read the original frame without storing a second copy.

## Image index

Each dataset has one `images.parquet` index. Use exactly one of the two
column sets below for the entire dataset. The columns identify the storage
form. All values are required. Strings must be nonblank UTF-8.

Each row identifies one image. Its `image_id` is a string unique within
the dataset and stable across moves and reordering. Both forms use catalog
type `image` and optionally [`annotations.parquet`](../annotation.md#image-files)
for labels on the whole image.

### File

| image_id | path |
|---|---|
| table_007 | goals/table.jpg |
| mug_002 | objects/mug.png |
| sketch_003 | diagrams/grasp.webp |

Resolve the string `path` relative to the directory containing
`images.parquet`. File names, directory layout and image formats may vary.

### Frame

| image_id | source_id | frame_index | camera |
|---|---:|---:|---|
| goal_007 | 0 | 810 | top |
| fold_side | 2 | 239 | side |

Register the source recordings first. Copy the catalog's `loom.catalog`
value into the Parquet metadata of `images.parquet`. Reject the index if
that value is missing or differs from the catalog used to resolve the rows.

- `source_id` is the int64 catalog ID of an existing [trajectory](trajectory.md)
  or [video](video.md). Only these two types can supply frames.
- `frame_index` is an int64 position on that recording's own frame clock,
  with `0 <= frame_index < length`.
- `camera` is the exact trajectory camera name (e.g. `top`) or video
  `view` (e.g. `side`). The named stream must exist in the recording.

After trimming or resampling a recording, remap references to the same
images. Retire any images whose frames are gone and refresh affected pairs.

## Switching storage

To cache selected frames as standalone files, export the images and replace
the dataset's Frame index with a File index. Keep the same `source`,
`storage_id` and `image_id` values when refreshing the same catalog.
The image IDs in the catalog and all existing pairs then stay valid.
