import json
from pathlib import Path
import tempfile
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

from loom_data.catalog import Catalog, build_catalog, main, trajectory_frames
from loom_data.pairing import read_pairs, write_pairs
from support import make_dataset


def pair(target, kind, reference):
    return dict(target=target, type=kind, reference=reference)


class CatalogTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.path = self.root / 'catalog.parquet'
        self.pairs = self.root / 'pairing/pairs.parquet'
        self.images = self.root / 'images'
        self.images.mkdir()
        self.image = dict(source='goals', storage_id='photos', type='image', path=self.images)
        self.set_images(['one', 'two'])

    def set_images(self, items):
        pq.write_table(pa.table(dict(image_id=items, path=[f'{i}.png' for i in items])),
                       self.images / 'images.parquet')

    def video(self, lengths=(3, 3)):
        pq.write_table(pa.table(dict(video_id=['one', 'one'], view=['left', 'right'], fps=[24., 24.],
                                     length=lengths, path=['l.mp4', 'r.mp4'], width=[640]*2, height=[480]*2)),
                       self.root / 'videos.parquet')
        return dict(source='human', type='video', path=self.root)

    def test_refresh_move_delete_and_append(self):
        initial = build_catalog(self.path, [self.image, self.video()])
        self.assertEqual(len(initial.ids), 3)
        self.assertEqual(trajectory_frames(self.path), 0)
        self.assertEqual(initial.table['length'].to_pylist(), [None, None, 3])
        self.set_images(['two', 'one'])
        self.images.rename(self.root / 'moved')
        self.images = self.root / 'moved'
        self.image['path'] = self.images
        updated = build_catalog(self.path, [self.video(), self.image])
        self.assertEqual(updated.namespace, initial.namespace)
        self.assertEqual(updated.resolve(0)[0].path, self.images)
        self.assertEqual(updated.resolve(1)[1], 'two')
        self.assertEqual(updated.storages['photos'].align(['one', 'two']).tolist(), [0, 1])
        with self.assertRaisesRegex(ValueError, 'stale'):
            updated.storages['photos'].align(['one', 'new'])
        self.set_images(['one'])
        build_catalog(self.path, [self.image], prune=True)
        self.set_images(['new', 'one'])
        final = build_catalog(self.path, [self.image])
        self.assertEqual(final.ids.tolist(), [3, 0])
        for missing in [-1, 1, 2, 4]:
            with self.assertRaises(ValueError):
                final.resolve(missing)

    def test_failed_update_preserves_catalog(self):
        build_catalog(self.path, [self.image])
        before = self.path.read_bytes()
        for entries in ([self.image, self.image], [self.video((2, 3))],
                        [dict(self.image, storage_id='other')], [dict(self.image, source='another')]):
            with self.assertRaises(ValueError):
                build_catalog(self.path, entries)
        self.set_images(['one', 'one'])
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            build_catalog(self.path, [self.image])
        self.assertEqual(before, self.path.read_bytes())

    def test_layout_inventory_and_text(self):
        make_dataset(self.root / 'layout', {'one': {'left_gripper': [0., 0.]}})
        manifest = self.root / 'layouts.json'
        manifest.write_text(json.dumps([dict(source='robot', path='layout', episodes=1, frames=2)]))
        main([str(manifest), str(self.path)])
        catalog = build_catalog(self.path, [self.image])
        self.assertEqual(len(catalog.trajectories), 1)
        self.assertEqual(trajectory_frames(self.path), 2)
        with self.assertRaisesRegex(ValueError, 'stale catalog lengths'):
            catalog.trajectories[0].align(['one'], [4])
        self.assertEqual(catalog.annotations(0)[0]['text'], 'task')
        self.assertEqual(catalog.annotations(1), [])
        pq.write_table(pa.table(dict(image_id=['one'], type=['caption'], text=['cup'])),
                       self.images / 'annotations.parquet')
        self.assertEqual(catalog.annotations(1), [dict(id=1, type='caption', text='cup', start=None, end=None)])
        with self.assertRaisesRegex(ValueError, 'inventory'):
            build_catalog(self.path, [dict(source='robot', path=self.root / 'layout', episodes=2)])

    def test_whole_item_pairs(self):
        make_dataset(self.root / 'layout', {k: {'left_gripper': [0., 0.]} for k in ('one', 'two')})
        trajectory = dict(source='robot', path=self.root / 'layout')
        catalog = build_catalog(self.path, [trajectory, self.image, self.video()])
        valid = [pair(0, 'history', 0), pair(0, 'goal', 0), pair(0, 'goal', 2),
                 pair(0, 'demo', 1), pair(0, 'demo', 4), pair(0, 'calibration', 1)]
        write_pairs(self.pairs, catalog, valid)
        for invalid in [pair(0, 'unknown', 1), pair(0, 'demo', 0), pair(0, 'demo', 2),
                        pair(0, 'goal', 1), pair(0, 'calibration', 0), pair(0, 'calibration', 4),
                        pair(1, 'history', 0), pair(0, 'demo', 5), pair(4, 'goal', 2),
                        dict(valid[0], start=0), valid[0]]:
            with self.assertRaises(ValueError):
                write_pairs(self.pairs, catalog, [valid[0], invalid])
        self.assertCountEqual(read_pairs(self.pairs, catalog).to_pylist(), valid)
        other = build_catalog(self.root / 'other.parquet', [trajectory, self.image, self.video()])
        with self.assertRaisesRegex(ValueError, 'different catalog'):
            read_pairs(self.pairs, other)
        with self.assertRaisesRegex(ValueError, 'different catalog'):
            write_pairs(self.root / 'copy.parquet', other, read_pairs(self.pairs, catalog))
        with self.assertRaisesRegex(ValueError, 'separate'):
            write_pairs(self.path, catalog, valid)
        build_catalog(self.path, [trajectory], prune=True)
        with self.assertRaisesRegex(ValueError, 'Unknown'):
            read_pairs(self.pairs, Catalog(self.path))
        write_pairs(self.pairs, catalog, [])
        self.assertEqual(len(read_pairs(self.pairs, catalog)), 0)
