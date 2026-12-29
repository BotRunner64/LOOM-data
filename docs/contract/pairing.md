# Pairing

Each row represents a directed relation from one [Catalog](catalog.md)
item to another or to itself. Both endpoints refer to whole items.

| target | type | reference |
|---:|---|---:|
| 0 | same_task | 2 |
| 0 | same_scene | 2 |
| 3 | same_scene | 0 |
| 3 | same_scene | 3 |

In the example catalog, trajectory 0 and video 2 share two relations.
Image 3 is also a target. The relation names above are examples.
Each application defines its own names and their meaning.

## File format

Store the table in a separate Parquet file outside the datasets, for example
`pairing/pairs.parquet`. Its `loom.catalog` metadata must match the catalog's
`loom.catalog` value. The table has exactly three columns in this order.
All values are required.

| Column | Type | Meaning |
|---|---|---|
| `target` | int64 | Catalog `id` of the target item |
| `type` | UTF-8 string | Any nonblank relation name |
| `reference` | int64 | Catalog `id` of the reference item |

## Validity

- Both IDs must exist in the same catalog. Either endpoint can be any item
  type. Self-pairs (`target = reference`) are valid.
- Each `(target, type, reference)` triple is unique within the file.
  Relation names are compared exactly.
- A row implies no reverse relation. A target may have zero or more
  references per relation. An empty table with the required schema and
  metadata is valid.
- Row order carries no meaning. Pairs contain no frame numbers, time
  intervals or camera selections.
