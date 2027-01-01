"""Browse directed trajectory pairs without loading their state tables."""

from collections import Counter

import pyarrow.compute as pc

from loom_data.pairing import read_pairs

PAGE_SIZE = 8


class PairBrowser:
    def __init__(self, layouts, path):
        self.layouts = layouts
        catalog = layouts.catalog
        table = read_pairs(path, catalog)
        # The contract also admits images and standalone videos. Neither can
        # be opened by the trajectory inspector, on either side of a pair.
        if len(catalog.trajectories) != len(catalog.storages):
            trajectory = pc.equal(catalog.table['type'], 'trajectory').to_numpy()
            for column in ('target', 'reference'):
                table = table.filter(trajectory[catalog.positions(table[column].to_numpy())])
        # read_pairs returns target/type/reference order. Keep flat arrays,
        # not one Python object per edge, even for multi-million-row files.
        self.targets = table['target'].to_numpy()
        self.refs = table['reference'].to_numpy()
        types = table['type'].dictionary_encode().combine_chunks()
        self.names = types.dictionary.to_pylist()
        self.types = types.indices.to_numpy()

    def describe(self, key):
        layout, episode = self.layouts.resolve(key)
        cameras = {name: layout.dataset.video(episode, name)[1] for name in layout.dataset.cameras}
        return dict(id=str(key), task=layout.goal(episode['episode_id']), frames=episode['length'],
                    first_frames=cameras)

    def page(self, query):
        key = int(query['id'][0])
        kind = query.get('type', [None])[0]
        start = int(self.targets.searchsorted(key))
        end = int(self.targets.searchsorted(key, side='right'))
        kinds = [self.names[i] for i in self.types[start:end]]
        counts = Counter(kinds)
        if not counts:
            self.layouts.resolve(key)
            return dict(counts={}, references=[])
        if kind not in counts:
            if 'ref' in query and kind is not None:
                raise ValueError('Unknown relation for this target')
            kind = next(iter(counts))
        start += kinds.index(kind)
        refs = self.refs[start:start + counts[kind]]
        ref = int(query['ref'][0]) if 'ref' in query else None
        offset = 0
        if ref is not None:
            index = int(refs.searchsorted(ref))
            if index == len(refs) or refs[index] != ref:
                raise ValueError('Reference is outside this directed pair set')
            offset = index // PAGE_SIZE * PAGE_SIZE
        elif 'offset' in query:
            offset = int(query['offset'][0])
            if not 0 <= offset < len(refs):
                raise ValueError('Invalid reference offset')
        return dict(counts=counts, type=kind, offset=offset, limit=PAGE_SIZE,
                    references=[self.describe(int(i)) for i in refs[offset:offset + PAGE_SIZE]])
