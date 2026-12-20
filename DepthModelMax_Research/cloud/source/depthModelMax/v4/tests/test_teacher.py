"""Teacher cache provenance and corruption regression tests (run on Lambda/CPU, not on macOS)."""
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np

from depthModelMax.v4 import teacher as T
from depthModelMax.v4.common import DataIntegrityError


def identity(rows, camera='known', preprocessing='rgb'):
    return {'schema': 2, 'row_selection': list(rows), 'hw': [6, 8], 'image_sha256': [f'image-{r}' for r in rows],
            'teacher': {'checkpoint_sha256': 'teacher-sha', 'source_sha256': 'source-sha'},
            'dataset_files': {'manifest.jsonl': 'manifest-sha', 'rgb.npy': 'rgb-sha'},
            'camera_policy': camera, 'preprocessing': preprocessing}


def write_shard(path, ident, complete=True):
    rows = np.asarray(ident['row_selection'], dtype=np.int32)
    writer = T.ShardWriter(path, rows, (6, 8), True, ident)
    for pos in writer.pending():
        writer.put(pos, np.full((6, 8), 2.0, np.float32), np.ones((6, 8, 3), np.float32), {'scene': 's'})
    if complete:
        writer.finish()
    return writer


class Allocation(unittest.TestCase):
    def test_sums_to_total_and_respects_availability(self):
        a = T.allocate({'nyu': 700, 'diode': 20000, 'hypersim': 3000, 'vkitti2': 50},
                       {'nyu': 1, 'diode': 1.5, 'hypersim': 1, 'vkitti2': 0.5}, 12000)
        self.assertEqual(sum(a.values()), 12000)
        self.assertEqual((a['nyu'], a['vkitti2']), (700, 50))
        self.assertGreater(a['diode'], a['hypersim'])

    def test_total_above_availability_and_determinism(self):
        self.assertEqual(T.allocate({'a': 3, 'b': 4}, {'a': 1, 'b': 1}, 100), {'a': 3, 'b': 4})
        c, w = {'a': 100, 'b': 80, 'c': 5}, {'a': 1, 'b': 2, 'c': 1}
        self.assertEqual(T.allocate(c, w, 90), T.allocate(c, w, 90))

    def test_select_rows_spread_and_sorted(self):
        rows = T.select_rows(np.arange(100, 200), 10)
        self.assertEqual(len(rows), 10)
        self.assertTrue(np.all(np.diff(rows) > 5))
        self.assertTrue(np.array_equal(T.select_rows(np.array([5, 3, 9]), 10), np.array([3, 5, 9])))


class HeldOutGuard(unittest.TestCase):
    def test_official_and_dev_rows_refused(self):
        split = types.SimpleNamespace(meta={'official_eval': True}, path='x', name='nyu')
        with self.assertRaises(DataIntegrityError):
            T.assert_training_rows(split, [1, 2])
        split.meta['official_eval'] = False
        with self.assertRaises(DataIntegrityError):
            T.assert_training_rows(split, [1, 2, 3], dev_rows=[3, 9])
        T.assert_training_rows(split, [1, 2, 3], dev_rows=[9])


class Shards(unittest.TestCase):
    def test_resume_preserves_completed_rows_and_rejects_changed_selection(self):
        with tempfile.TemporaryDirectory() as temp:
            path, ident = Path(temp) / 'shard', identity([1, 2, 3])
            writer = T.ShardWriter(path, np.array([1, 2, 3]), (6, 8), True, ident)
            writer.put(0, np.ones((6, 8)), np.ones((6, 8, 3)), {'scene': 'a', 'camera': 'estimated'})
            writer.flush()
            resumed = T.ShardWriter(path, np.array([1, 2, 3]), (6, 8), True, ident)
            self.assertEqual(resumed.pending(), [1, 2])
            with self.assertRaises(DataIntegrityError):
                T.ShardWriter(path, np.array([1, 2, 4]), (6, 8), True, identity([1, 2, 4]))
            with self.assertRaises(RuntimeError):
                resumed.finish()

    def test_depth_normal_and_metadata_roundtrip(self):
        with tempfile.TemporaryDirectory() as temp:
            root, ident = Path(temp), identity([1])
            path = root / 'teacher' / 'nyu' / 'shard0of1'
            write_shard(path, ident)
            reader = T.TeacherReader(root, 'teacher', ['nyu'], {'nyu': {'shard0of1': ident}})
            depth, normal = reader.get('nyu', 1)
            self.assertTrue(np.allclose(depth, 2.0))
            self.assertTrue(np.allclose(normal, 1.0, atol=1 / 127))
            self.assertIn('image-1', (path / 'meta.jsonl').read_text())

    def test_roundtrip_and_changed_identity(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            ident = identity([2, 5])
            write_shard(root / 'teacher' / 'nyu' / 'shard0of1', ident)
            rd = T.TeacherReader(root, 'teacher', ['nyu'], {'nyu': {'shard0of1': ident}})
            self.assertEqual(rd.rows('nyu').tolist(), [2, 5])
            self.assertEqual(float(rd.get('nyu', 2)[0].mean()), 2.0)
            for changed in (identity([5, 2]), identity([2, 5], camera='unknown'), identity([2, 5], preprocessing='changed'),
                            {**ident, 'teacher': {**ident['teacher'], 'checkpoint_sha256': 'changed'}}):
                with self.assertRaises(DataIntegrityError):
                    T.TeacherReader(root, 'teacher', ['nyu'], {'nyu': {'shard0of1': changed}})

    def test_incomplete_and_corrupt_are_explicit_failures(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            ident = identity([1])
            path = root / 'teacher' / 'nyu' / 'shard0of1'
            write_shard(path, ident, complete=False)
            with self.assertRaises(DataIntegrityError):
                T.TeacherReader(root, 'teacher', ['nyu'], {'nyu': {'shard0of1': ident}})
            T.ShardWriter(path, np.array([1]), (6, 8), True, ident).finish()
            with (path / 'depth.npy').open('r+b') as f:
                f.seek(-1, 2)
                f.write(b'X')
            with self.assertRaises(DataIntegrityError):
                T.TeacherReader(root, 'teacher', ['nyu'], {'nyu': {'shard0of1': ident}})

    def test_duplicate_rows_across_shards_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            a, b = identity([1, 2]), identity([2, 3])
            write_shard(root / 'teacher' / 'nyu' / 'shard0of2', a)
            write_shard(root / 'teacher' / 'nyu' / 'shard1of2', b)
            with self.assertRaises(DataIntegrityError):
                T.TeacherReader(root, 'teacher', ['nyu'], {'nyu': {'shard0of2': a, 'shard1of2': b}})


if __name__ == '__main__':
    unittest.main()
