"""Directed, whole-item reference candidates outside the datasets."""
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from loom_data.catalog import write_table

SCHEMA = pa.schema([('target', pa.int64()), ('type', pa.string()), ('reference', pa.int64())])
REFERENCES = {'history': ['trajectory'], 'goal': ['trajectory', 'image'],
              'demo': ['trajectory', 'video'], 'calibration': ['trajectory']}


def _validate(catalog, pairs):
    if not pairs.schema.equals(SCHEMA) or any(c.null_count for c in pairs.columns):
        raise ValueError('Expected non-null target, type, reference')
    target, kind, reference = pairs.columns
    source_types = catalog.table['type']
    targets = pc.take(source_types, catalog.positions(target.to_numpy()))
    refs = pc.take(source_types, catalog.positions(reference.to_numpy()))
    same = pc.equal(target, reference)
    valid = pc.equal(targets, 'trajectory')
    valid = pc.and_(valid, pc.is_in(kind, value_set=pa.array(list(REFERENCES))))
    for name, types in REFERENCES.items():
        allowed = pc.is_in(refs, value_set=pa.array(types))
        if name == 'history':
            allowed = pc.and_(allowed, same)
        elif name == 'goal':
            allowed = pc.and_(allowed, pc.or_(same, pc.equal(refs, 'image')))
        else:
            allowed = pc.and_(allowed, pc.invert(same))
        valid = pc.and_(valid, pc.or_(pc.not_equal(kind, name), allowed))
    if len(pairs) and not pc.all(valid).as_py():
        raise ValueError(f'Invalid pair: {pairs.slice(pc.index(valid, False).as_py(), 1).to_pylist()[0]}')
    ordered = pairs.sort_by([(name, 'ascending') for name in SCHEMA.names])
    if len(pairs) > 1:
        equal = [pc.equal(c.slice(1), c.slice(0, len(pairs) - 1)) for c in ordered.columns]
        if pc.any(pc.and_(equal[0], pc.and_(equal[1], equal[2]))).as_py():
            raise ValueError('Duplicate pair')
    return ordered


def write_pairs(path, catalog, rows):
    """Publish a complete table after checking all foreign keys and relation types."""
    path = Path(path).resolve()
    if path == catalog.path.resolve() or path.suffix != '.parquet':
        raise ValueError('Use a separate .parquet file for pairs')
    if path.exists():
        schema = pq.read_schema(path)
        if not schema.equals(SCHEMA) or (schema.metadata or {}).get(b'loom.catalog') != catalog.namespace:
            raise ValueError('Refusing to overwrite an unrelated file')
    if isinstance(rows, pa.Table):
        if (rows.schema.metadata or {}).get(b'loom.catalog', catalog.namespace) != catalog.namespace:
            raise ValueError('Pairs belong to a different catalog')
        table = rows
    else:
        rows = list(rows)
        if any(set(r) != set(SCHEMA.names) for r in rows):
            raise ValueError('Expected only target, type, reference')
        table = pa.Table.from_pylist(rows) if rows else SCHEMA.empty_table()
    table = _validate(catalog, table)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_table(path, table.replace_schema_metadata({b'loom.catalog': catalog.namespace}))


def read_pairs(path, catalog):
    table = pq.ParquetFile(path).read()
    if (table.schema.metadata or {}).get(b'loom.catalog') != catalog.namespace:
        raise ValueError('Pairs belong to a different catalog')
    return _validate(catalog, table)
