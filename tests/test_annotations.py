import tempfile
import unittest
from pathlib import Path

import pyarrow.parquet as pq

from loom_data.annotations import Annotations, write
from loom_data.contract import frame_annotations, frame_times


class TextAnnotations(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / 'annotations.parquet'
        self.episodes = [dict(episode_id='b', length=6), dict(episode_id='a', length=5)]
        self.step = dict(episode_id='b', type='subtask', start=2, end=4, text='Fold the shirt.')
        self.task = dict(self.step, type='task', start=0, end=6, text='Fold and stack the shirts.')

    def test_sampling_keeps_gaps_and_drops_intervals_between_samples(self):
        times = frame_times(5)
        self.assertEqual(frame_annotations(None, [], times), [])
        steps = [dict(start_ns=1, end_ns=2, text='Not sampled'),
                 dict(start_ns=int(times[2]), end_ns=int(times[3]), text='Turn')]
        self.assertEqual(frame_annotations('Open', steps, times), [
            dict(type='task', start=0, end=5, text='Open'),
            dict(type='subtask', start=2, end=3, text='Turn')])

    def test_missing_and_partial_coverage(self):
        write(self.path, self.episodes, [])
        self.assertEqual(Annotations(self.path, self.episodes).get('b'), [])
        write(self.path, self.episodes, [self.task, self.step])
        index = Annotations(self.path, self.episodes)
        self.assertEqual(index.get('a'), [])
        self.assertEqual(index.get('b'), [
            dict(type='subtask', start=2, end=4, text='Fold the shirt.'),
            dict(type='task', start=0, end=6, text='Fold and stack the shirts.')])
        with self.assertRaises(KeyError):
            index.get('unknown')

    def test_slice_and_inventory(self):
        last = dict(self.step, start=4, end=6, text='Stack it.')
        write(self.path, self.episodes, [last, dict(self.step, episode_id='a'), self.step])
        index = Annotations(self.path, self.episodes)
        self.assertEqual([row['start'] for row in index.get('b')], [2, 4])
        self.assertEqual(len(index.get('a')), 1)
        with self.assertRaises(ValueError):
            Annotations(self.path, [dict(self.episodes[0], length=7), self.episodes[1]])
        table = pq.read_table(self.path)
        pq.write_table(table.take([2, 1, 0]), self.path)
        with self.assertRaises(ValueError):
            Annotations(self.path, self.episodes)

    def test_reject_invalid_intervals_and_labels(self):
        for change in (dict(start=3, end=5), dict(end=7), dict(start=-1), dict(start=4),
                       dict(text=' '), dict(text=None), dict(episode_id='c'), dict(type='motion'),
                       dict(type='task')):
            with self.subTest(change=change), self.assertRaises(ValueError):
                write(self.path, self.episodes, [self.step, dict(self.step, **change)])
