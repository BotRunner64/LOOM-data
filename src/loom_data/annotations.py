"""Sparse instructions on the frame clock of one exported layout."""
from hashlib import sha256

import pyarrow as pa
import pyarrow.parquet as pq

from loom_data.sync import FPS

SCHEMA = pa.schema([pa.field(name, dtype, nullable=False) for name, dtype in (
    ('episode_id', pa.string()), ('type', pa.string()), ('start', pa.int64()),
    ('end', pa.int64()), ('text', pa.string()))])


def schema(episodes):
    """Bind the table to the ordered episode inventory, even when coverage is sparse."""
    digest = sha256()
    for episode in episodes:
        digest.update(f"{episode['episode_id']} {episode['length']}\n".encode())
    return SCHEMA.with_metadata({'loom.schema': 'text-v1', 'loom.timeline': digest.hexdigest(),
                                 'loom.ticks_per_second': str(FPS)})


def _index(table, episodes):
    if not table.schema.equals(schema(episodes), check_metadata=True) or any(c.null_count for c in table.columns):
        raise ValueError('Annotation schema, frame clock or episode inventory mismatch')
    lengths = {e['episode_id']: e['length'] for e in episodes}
    ranges = dict.fromkeys(lengths, (0, 0))
    previous, stop = None, 0
    offset = 0
    for batch in table.to_batches(max_chunksize=32768):
        for eid, kind, start, end, text in zip(*(col.to_pylist() for col in batch.columns)):
            key = eid, kind
            length = lengths.get(eid, 0)
            if (kind not in ('task', 'subtask') or not text.strip() or not 0 <= start < end <= length
                    or kind == 'task' and (start, end) != (0, length)
                    or previous is not None and (key < previous or key == previous and start < stop)):
                raise ValueError(f'Invalid or unsorted annotation: {eid} {kind} [{start}, {end})')
            start_row = ranges[eid][0] if previous and previous[0] == eid else offset
            offset += 1
            ranges[eid] = start_row, offset
            previous, stop = key, end
    return ranges


def write(path, episodes, rows):
    """Write a complete revision. An episode with no known text contributes no rows."""
    table = pa.Table.from_pylist(rows, schema=schema(episodes))
    table = table.sort_by([(name, 'ascending') for name in ('episode_id', 'type', 'start')])
    _index(table, episodes)
    pq.write_table(table, path, compression='zstd')


class Annotations:
    """Keep the sorted table in Arrow and slice only the requested episode."""

    def __init__(self, path, episodes):
        self.table = pq.ParquetFile(path).read()
        self.ranges = _index(self.table, episodes)

    def get(self, episode_id):
        start, end = self.ranges[episode_id]
        return self.table.slice(start, end - start).select(['type', 'start', 'end', 'text']).to_pylist()
