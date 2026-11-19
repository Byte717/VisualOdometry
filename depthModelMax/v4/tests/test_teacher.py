"""Teacher cache format, resume and the held-out guard. numpy only."""

import tempfile
import types
import unittest
from pathlib import Path

import numpy as np

from depthModelMax.v4 import teacher as T
from depthModelMax.v4.common import DataIntegrityError


class Allocation(unittest.TestCase):
    def test_sums_to_total_and_respects_availability(self):
        a = T.allocate({'nyu': 700, 'diode': 20000, 'hypersim': 3000, 'vkitti2': 50}, {'nyu': 1, 'diode': 1.5, 'hypersim': 1, 'vkitti2': 0.5}, 12000)
        self.assertEqual(sum(a.values()), 12000)
        self.assertEqual(a['nyu'], 700)
        self.assertEqual(a['vkitti2'], 50)
        self.assertGreater(a['diode'], a['hypersim'])

    def test_total_above_availability(self):
        self.assertEqual(T.allocate({'a': 3, 'b': 4}, {'a': 1, 'b': 1}, 100), {'a': 3, 'b': 4})

    def test_deterministic(self):
        c, w = {'a': 100, 'b': 80, 'c': 5}, {'a': 1, 'b': 2, 'c': 1}
        self.assertEqual(T.allocate(c, w, 90), T.allocate(c, w, 90))

    def test_select_rows_spread_and_sorted(self):
        r = T.select_rows(np.arange(100, 200), 10)
        self.assertEqual(len(r), 10)
        self.assertTrue(np.all(np.diff(r) > 5))
        self.assertTrue(np.array_equal(T.select_rows(np.array([5, 3, 9]), 10), np.array([3, 5, 9])))


class HeldOutGuard(unittest.TestCase):
    def split(self, official):
        return types.SimpleNamespace(meta={'official_eval': official}, path='x', name='nyu')

    def test_official_cache_refused(self):
        with self.assertRaises(DataIntegrityError):
            T.assert_training_rows(self.split(True), [1, 2])

    def test_dev_rows_refused(self):
        with self.assertRaises(DataIntegrityError):
            T.assert_training_rows(self.split(False), [1, 2, 3], dev_rows=[3, 9])
        T.assert_training_rows(self.split(False), [1, 2, 3], dev_rows=[9])


class Shards(unittest.TestCase):
    def make(self, d, rows=(4, 7, 9), complete=True):
        w = T.ShardWriter(d, np.array(rows), (6, 8), True, {'teacher': 't', 'checkpoint_sha256': 'abc'})
        rng = np.random.default_rng(0)
        data = {}
        for pos in w.pending():
            depth = (rng.random((6, 8)) * 5).astype(np.float32)
            normal = rng.random((6, 8, 3)).astype(np.float32) - 0.5
            w.put(pos, depth, normal, {'scene': f's{pos}', 'camera': 'estimated', 'fov_x_deg': None, 'intrinsics_estimated': [[1, 0, .5], [0, 1, .5], [0, 0, 1]], 'hw': [6, 8]})
            data[int(rows[pos])] = (depth.astype(np.float16).astype(np.float32), normal)
        if complete:
            w.finish()
        return w, data

    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t) / 'moge3' / 'nyu' / 'shard0of1'
            _, data = self.make(root)
            rd = T.TeacherReader(Path(t), 'moge3', ['nyu'])
            self.assertEqual(rd.rows('nyu').tolist(), [4, 7, 9])
            depth, normal = rd.get('nyu', 7)
            self.assertTrue(np.allclose(depth, data[7][0]))
            self.assertTrue(np.allclose(normal, np.clip(data[7][1], -1, 1), atol=1 / 127))
            self.assertIsNone(rd.get('nyu', 5))
            self.assertEqual(rd.identity()['entries'], {'nyu': 3})

    def test_incomplete_shard_is_not_read(self):
        with tempfile.TemporaryDirectory() as t:
            self.make(Path(t) / 'm' / 'nyu' / 'shard0of1', complete=False)
            self.assertEqual(T.TeacherReader(Path(t), 'm', ['nyu']).rows('nyu').tolist(), [])

    def test_resume_skips_done_and_changed_rows_refused(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t) / 'shard'
            w = T.ShardWriter(d, np.array([1, 2, 3]), (6, 8), False, {})
            w.put(0, np.ones((6, 8)), None, {'scene': 'a'})
            w.flush()
            w2 = T.ShardWriter(d, np.array([1, 2, 3]), (6, 8), False, {})
            self.assertEqual(w2.pending(), [1, 2])
            with self.assertRaises(DataIntegrityError):
                T.ShardWriter(d, np.array([1, 2, 4]), (6, 8), False, {})
            with self.assertRaises(RuntimeError):
                w2.finish()                                       # entries missing: never marked complete

    def test_metadata_records_camera_and_preprocessing(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t) / 's'
            self.make(d)
            lines = (d / 'meta.jsonl').read_text().splitlines()
            self.assertEqual(len(lines), 3)
            self.assertIn('camera', lines[0])


if __name__ == '__main__':
    unittest.main()
