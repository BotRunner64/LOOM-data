"""Index complete datasets without opening frame tables or copying media."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import fcntl
from functools import cached_property
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

LOCAL_ID = {'trajectory': 'episode_id', 'video': 'video_id', 'image': 'image_id'}
SCHEMA = pa.schema([('id', pa.int64()), ('type', pa.string()), ('source', pa.string()),
                    ('storage_id', pa.string()), ('item_id', pa.string()), ('path', pa.string()),
                    ('length', pa.int64())])


@dataclass(frozen=True)
class Storage:
    storage_id: str
    source: str
    type: str
    path: Path
    ids: np.ndarray
    items: pa.Array
    lengths: pa.Array

    def align_episodes(self, episodes):
        return self.align([row['episode_id'] for row in episodes], [row['length'] for row in episodes])

    def align(self, items, lengths=None):
        """Return catalog IDs in the reader's local order, checking full membership."""
        local = self.items.to_pylist()
        if local == items:
            ids, expected = self.ids, self.lengths
        else:
            lookup = {key: i for i, key in enumerate(local)}
            if len(items) != len(local) or set(items) != lookup.keys():
                raise ValueError(f'{self.path}: stale catalog membership')
            order = [lookup[key] for key in items]
            ids, expected = self.ids[order], self.lengths.take(order)
        if lengths is not None and expected.to_pylist() != lengths:
            raise ValueError(f'{self.path}: stale catalog lengths')
        return ids


def trajectory_frames(path):
    """Size the node state cache from the footer alone."""
    return int(pq.read_schema(path).metadata[b'loom.trajectory_frames'])


class Catalog:
    def __init__(self, path):
        self.path = Path(path)
        if self.path.suffix != '.parquet':
            raise ValueError(f'{path}: expected a catalog.parquet file')
        table = pq.ParquetFile(path).read().combine_chunks()
        meta = table.schema.metadata or {}
        if (not table.schema.equals(SCHEMA) or not len(table) or any(c.null_count for c in table.columns[:-1])
                or not meta.get(b'loom.catalog') or b'loom.next_id' not in meta):
            raise ValueError(f'{path}: invalid catalog')
        if (not pc.all(pc.equal(pc.is_null(table['length']), pc.equal(table['type'], 'image'))).as_py()
                or pc.any(pc.less_equal(table['length'], 0)).as_py()):
            raise ValueError(f'{path}: invalid item lengths')
        self.namespace = meta[b'loom.catalog']
        self.next_id = int(meta[b'loom.next_id'])
        self.table = table
        self.ids = table['id'].to_numpy()
        self.order = self.ids.argsort()
        self.sorted_ids = self.ids[self.order]
        if (self.sorted_ids[0] < 0 or self.sorted_ids[-1] >= self.next_id
                or np.any(self.sorted_ids[1:] == self.sorted_ids[:-1])):
            raise ValueError(f'{path}: invalid or duplicate catalog IDs')
        self.storages = {}
        paths = set()
        runs = pc.run_end_encode(table['storage_id'].chunk(0), run_end_type=pa.int64())
        self.ends = runs.run_ends.to_numpy()
        start = 0
        for key, end in zip(runs.values.to_pylist(), self.ends.tolist()):
            block = table.slice(start, end - start)
            source, kind, root = (block[k][0].as_py() for k in ('source', 'type', 'path'))
            items = block['item_id'].chunk(0)
            if (not key.strip() or key in self.storages or kind not in LOCAL_ID or not source.strip()
                    or not Path(root).is_absolute() or root in paths):
                raise ValueError(f'{path}: invalid or repeated storage {key}')
            paths.add(root)
            self.storages[key] = Storage(key, source, kind, Path(root), self.ids[start:end], items,
                                         block['length'].chunk(0))
            start = end
        # Reject mixed blocks without a per-row Python string index.
        for name in ('source', 'type', 'path'):
            ends = pc.run_end_encode(table[name].chunk(0), run_end_type=pa.int64()).run_ends
            if not np.isin(ends.to_numpy(), self.ends).all():
                raise ValueError(f'{path}: inconsistent {name} within storage')

    @cached_property
    def trajectories(self):
        return [s for s in self.storages.values() if s.type == 'trajectory']

    def overlaps(self, other):
        """Check trajectory overlap before loading states. Integers are local to a collection."""
        paths = {s.path for s in self.trajectories}
        if any(s.path in paths for s in other.trajectories):
            return True
        if self.namespace == other.namespace:
            held = {key for s in other.trajectories for key in s.ids}
            return any(key in held for s in self.trajectories for key in s.ids)
        for storage in other.trajectories:
            current = self.storages.get(storage.storage_id)
            if current and current.type == 'trajectory' and pc.any(
                    pc.is_in(storage.items, value_set=current.items)).as_py():
                return True
        return False

    def positions(self, ids):
        """Map a vector of persistent IDs to row positions, including after deletion."""
        indexes = np.searchsorted(self.sorted_ids, ids)
        if np.any(indexes == len(self.ids)) or np.any(self.sorted_ids[indexes] != ids):
            raise ValueError('Unknown catalog ID')
        return self.order[indexes]

    def resolve(self, item_id):
        row = self.table.slice(int(self.positions(item_id)), 1).to_pylist()[0]
        return self.storages[row['storage_id']], row['item_id']

    def annotations(self, item_id):
        """Read labels for one item on demand, keeping local tables authoritative."""
        storage, local = self.resolve(item_id)
        path = storage.path / 'annotations.parquet'
        if storage.type != 'trajectory' and not path.exists():
            return []
        key = LOCAL_ID[storage.type]
        labels = pq.read_table(path, filters=[(key, '=', local)], partitioning=None)
        return [dict(id=int(item_id), type=r['type'], start=r.get('start'), end=r.get('end'), text=r['text'])
                for r in labels.to_pylist()]


def _items(root, kind, entry):
    if kind == 'trajectory':
        info = json.loads((root / 'meta/info.json').read_text())
        if info.get('codebase_version') != 'loom-v1' or info.get('fps') != 30:
            raise ValueError(f'{root}: expected a LOOM trajectory layout')
        files = sorted((root / 'meta/episodes').rglob('*.parquet'))
        if not files:
            raise ValueError(f'{root}: missing episode metadata')
        columns = ['episode_index', 'episode_id', 'length']
        rows = pa.concat_tables([pq.ParquetFile(p).read(columns=columns) for p in files])
        rows = rows.sort_by([('episode_index', 'ascending')])
        items = rows['episode_id'].to_pylist()
        lengths = rows['length'].to_pylist()
        frames = sum(lengths)
        if (rows['episode_index'].to_pylist() != list(range(len(items)))
                or info.get('total_episodes', len(items)) != len(items)
                or entry.get('episodes', len(items)) != len(items)
                or info.get('total_frames', frames) != frames or entry.get('frames', frames) != frames):
            raise ValueError(f'{root}: episode inventory mismatch')
    elif kind == 'video':
        views = set()
        clocks = {}
        rows = pq.ParquetFile(root / 'videos.parquet').read(columns=['video_id', 'view', 'fps', 'length'])
        for video, view, fps, length in zip(*(c.to_pylist() for c in rows.columns)):
            clock = fps, length
            if not view or (video, view) in views or clocks.setdefault(video, clock) != clock:
                raise ValueError(f'{root}: duplicate or unsynchronized view of {video}')
            views.add((video, view))
        items = list(clocks)
        lengths = [clock[1] for clock in clocks.values()]
    else:
        items = pq.ParquetFile(root / 'images.parquet').read(columns=['image_id'])['image_id'].to_pylist()
    if (not items or any(not isinstance(x, str) or not x.strip() for x in items)
            or len(items) != len(set(items))):
        raise ValueError(f'{root}: missing or duplicate local IDs')
    if kind == 'image':
        return items, pa.nulls(len(items), type=pa.int64())
    if any(type(n) is not int or n <= 0 for n in lengths):
        raise ValueError(f'{root}: invalid item lengths')
    return items, pa.array(lengths, type=pa.int64())


def _storage_key(root, source):
    # Existing inventories identify a layout by source / [piece /] layout.
    for parent in (root, *root.parents):
        if parent.name == source:
            return str(root.relative_to(parent.parent))
    return str(root)


def write_table(path, table):
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        pq.write_table(table, tmp, compression='zstd')
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _read_entry(entry):
    source, kind = entry['source'], entry.get('type', 'trajectory')
    root = Path(entry['path']).resolve()
    key = entry.get('storage_id', _storage_key(root, source))
    if (not isinstance(key, str) or not key.strip() or not isinstance(source, str)
            or not source.strip() or kind not in LOCAL_ID):
        raise ValueError(f'{root}: invalid storage {key}')
    return key, source, kind, root, _items(root, kind, entry)


def _inventory(entries):
    # Bound both outstanding filesystem requests and buffered metadata, preserving input order.
    with ThreadPoolExecutor(3) as workers:
        for start in range(0, len(entries), 256):
            yield from workers.map(_read_entry, entries[start:start + 256])


def build_catalog(path, entries, *, prune=False):
    """Refresh listed storages. Allocate new IDs under a single writer lock."""
    path = Path(path).resolve()
    if path.suffix != '.parquet':
        raise ValueError('Catalog output must be a .parquet file')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix('.parquet.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        previous = Catalog(path) if path.exists() else None
        old = previous.storages if previous else {}
        namespace = previous.namespace if previous else uuid4().hex.encode()
        next_id = previous.next_id if previous else 0
        if not isinstance(entries, list) or not entries:
            raise ValueError('Expected a nonempty inventory list')
        updates = {}
        for key, source, kind, root, (items, lengths) in _inventory(entries):
            if key in updates:
                raise ValueError(f'{root}: duplicate storage {key}')
            prior = old.get(key)
            if prior and (prior.type, prior.source) != (kind, source):
                raise ValueError(f'{key}: cannot change storage type or source')
            lookup = dict(zip(prior.items.to_pylist(), prior.ids)) if prior else {}
            ids = []
            for item in items:
                if item not in lookup:
                    lookup[item] = next_id
                    next_id += 1
                ids.append(lookup[item])
            updates[key] = Storage(key, source, kind, root, np.asarray(ids), pa.array(items), lengths)
        storages = {k: s for k, s in old.items() if not prune or k in updates}
        storages.update(updates)
        if len({s.path for s in storages.values()}) != len(storages):
            raise ValueError('Duplicate storage path')
        columns = [[] for _ in SCHEMA]
        for s in storages.values():
            values = (s.ids, s.type, s.source, s.storage_id, s.items, str(s.path), s.lengths)
            for col, value in zip(columns, values):
                col.append(pa.repeat(value, len(s.ids)) if isinstance(value, str) else pa.array(value))
        table = pa.Table.from_arrays([pa.concat_arrays(c) for c in columns], schema=SCHEMA)
        frames = sum(pc.sum(s.lengths).as_py() for s in storages.values() if s.type == 'trajectory')
        write_table(path, table.replace_schema_metadata({
            b'loom.catalog': namespace, b'loom.next_id': str(next_id).encode(),
            b'loom.trajectory_frames': str(frames).encode(),
        }))
    return Catalog(path)


def main(argv=None):
    parser = argparse.ArgumentParser(prog='loom-data catalog', description=__doc__)
    parser.add_argument('inventory', type=Path, help='JSON list of datasets (source, path, optional type and storage_id)')
    parser.add_argument('output', type=Path, help='external catalog.parquet to create or update')
    parser.add_argument('--prune', action='store_true', help='also remove storages omitted from this inventory')
    args = parser.parse_args(argv)
    try:
        entries = json.loads(args.inventory.read_text())
        for entry in entries:
            entry['path'] = args.inventory.parent / entry['path']
        catalog = build_catalog(args.output, entries, prune=args.prune)
        print(f'{args.output}: {len(catalog.ids)} items in {len(catalog.storages)} storages')
    except (KeyError, OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))
