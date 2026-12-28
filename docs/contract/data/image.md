# Image contract

An Image dataset needs one index, `images.parquet`, and the still images
it points to. Add [`annotations.parquet`](../annotation.md#image-files)
only for labeled images. The current LOOM tools implement trajectories only.

Use Image for standalone photos, illustrations, diagrams and generated
images. If a goal is already visible in a [trajectory](trajectory.md) or
[video](video.md), reference the source frame directly to avoid a second copy.

## Image index

Each row identifies one image. Both columns are required, nonempty UTF-8 strings.

| image_id | path |
|---|---|
| table_007 | goals/table.jpg |
| mug_002 | objects/mug.png |
| sketch_003 | diagrams/grasp.webp |

- `image_id` is unique within the dataset and stays stable across file moves
  and row reordering. Across datasets, use the caller's `(dataset_id, image_id)`.
- Resolve `path` relative to the directory containing `images.parquet`.
  File names, directory layout and image formats may vary.
