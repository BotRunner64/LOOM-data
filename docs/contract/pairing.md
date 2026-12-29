# Pairing

A row gives one candidate reference for one target trajectory. Using the
[example catalog](catalog.md), trajectory 0 can supply its own history,
use a human video as a demonstration and use a still image as a goal.

| target | type | reference |
|---:|---|---:|
| 0 | history | 0 |
| 0 | demo | 2 |
| 0 | goal | 3 |

Store these three non-null columns in a separate Parquet file. Both endpoints
are int64 catalog IDs. The UTF-8 `type` defines what the reference means.

| Type | Valid reference | Selection rule |
|---|---|---|
| `history` | The target itself | Draw earlier observations without revealing the future. |
| `goal` | The target itself or a standalone image | Select a goal frame at sampling time or use the image. |
| `demo` | Another trajectory or a video | Choose a demonstration of the intended task. |
| `calibration` | Another trajectory | Keep the physical setup fixed. A short different task can suffice. |

Each distinct triple occurs at most once. The reverse direction needs its own
row. A target may have several candidates or none. Pairing stores no intervals,
frame offsets or camera choices. A matching camera layout alone cannot establish
the same setup. The pair producer supplies evidence for task and setup matches.

```python
from loom_data.catalog import Catalog
from loom_data.pairing import read_pairs, write_pairs

catalog = Catalog("catalog/catalog.parquet")
path = "pairing/pairs.parquet"
write_pairs(path, catalog, [
    {"target": 0, "type": "history", "reference": 0},
    {"target": 0, "type": "demo", "reference": 2},
    {"target": 0, "type": "goal", "reference": 3},
])
print(read_pairs(path, catalog))
```

The writer accepts rows or an Arrow table and replaces the complete file.
It records the catalog's `loom.catalog` metadata and sorts by the three
columns above. The reader checks the collection, endpoints, allowed types
and uniqueness. Removing a referenced item invalidates the affected table.
New items can be added to the catalog without rewriting existing pairs.
