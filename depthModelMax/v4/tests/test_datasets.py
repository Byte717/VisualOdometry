"""Dataset manifests, leakage checks, audit and the bounded download plan on synthetic caches. No real data, no cv2."""

import json
import unittest
from pathlib import Path

import numpy as np

from depthModelMax.v4 import datasets as D
from depthModelMax.v4.common import Paths
from depthModelMax.v4.tests._common import TempHome


def write_cache(root, ds, split, n=6, hw=(48, 64), official=False, domain='indoor', depth_scale=3.0, scenes=None, sources=None, seed=0):
    rng = np.random.default_rng(seed)
    d = Path(root) / ds / split
    d.mkdir(parents=True)
    h, w = hw
    rgb = rng.integers(0, 255, (n, h, w, 3), dtype=np.uint8)
    depth = (rng.random((n, h, w)) * depth_scale + 0.5).astype(np.float16)
    np.save(d / 'rgb.npy', rgb)
    np.save(d / 'depth.npy', depth)
    meta = {'cache_version': 1, 'dataset': ds, 'split': split, 'count': n, 'height': h, 'width': w, 'domain': domain, 'min_depth': 0.001, 'max_depth': 10.0,
            'official_eval': official, 'depth_units': 'meters', 'license': 'test', 'source': 'synthetic'}
    (d / 'meta.json').write_text(json.dumps(meta))
    rows = [{'index': i, 'scene': (scenes or [f'scene{i // 2}'] * n)[i], 'source': (sources or [f'images/{split}/nyu_{i:04d}.png'] * n)[i]} for i in range(n)]
    (d / 'manifest.jsonl').write_text('\n'.join(json.dumps(r) for r in rows) + '\n')
    (d / 'COMPLETE').write_text('1')
    return d


class Readiness(unittest.TestCase):
    def test_ready_and_not_ready(self):
        with TempHome() as home:
            d = write_cache(home, 'nyu', 'train')
            self.assertEqual(D.split_ready(d), (True, 'ok'))
            (d / 'COMPLETE').unlink()
            self.assertFalse(D.split_ready(d)[0])
            self.assertFalse(D.split_ready(home / 'nyu' / 'nothing')[0])

    def test_wrong_dtype_rejected(self):
        with TempHome() as home:
            d = write_cache(home, 'nyu', 'train')
            np.save(d / 'depth.npy', np.zeros((6, 48, 64), np.float32))
            self.assertFalse(D.split_ready(d)[0])


class Audit(unittest.TestCase):
    def test_reports_units_range_and_calibration(self):
        with TempHome() as home:
            write_cache(home, 'nyu', 'train', hw=(48, 64))
            rep = D.audit_caches(home)
            e = rep['caches']['nyu/train']
            self.assertTrue(e['ready'])
            self.assertEqual(e['intrinsics_quality'], 'calibrated')
            self.assertAlmostEqual(e['intrinsics_cache_res'][0], 518.8579 * 64 / 640, places=1)
            self.assertEqual(rep['issues'], [])
            self.assertEqual(len(e['manifest_sha256']), 64)

    def test_millimetre_depths_flagged(self):
        with TempHome() as home:
            write_cache(home, 'nyu', 'train', depth_scale=2000.0)
            self.assertTrue(any('millimetres' in i or 'outside the declared range' in i for i in D.audit_caches(home)['issues']))

    def test_heldout_must_be_marked_official(self):
        with TempHome() as home:
            write_cache(home, 'nyu', 'test', hw=(480, 640), official=False)
            self.assertTrue(any('not marked official_eval' in i for i in D.audit_caches(home)['issues']))

    def test_nyu_test_size_checked(self):
        with TempHome() as home:
            write_cache(home, 'nyu', 'test', hw=(48, 64), official=True)
            self.assertTrue(any('480x640' in i for i in D.audit_caches(home)['issues']))

    def test_float16_quantisation_reported(self):
        with TempHome() as home:
            write_cache(home, 'diode', 'val_outdoor', domain='outdoor', official=True)
            e = D.audit_caches(home)['caches']['diode/val_outdoor']
            self.assertAlmostEqual(e['float16_depth_step_at_max_range_m'], 2.0 ** -7 * 8 / 8, places=1)


class Hashing(unittest.TestCase):
    def test_dhash_stable_and_discriminative(self):
        rng = np.random.default_rng(0)
        a = rng.integers(0, 255, (6, 48, 72, 3), dtype=np.uint8)
        h = D.dhash(a)
        self.assertEqual(h.dtype, np.uint64)
        self.assertTrue(np.array_equal(h, D.dhash(a.copy())))
        self.assertGreater(int(D.hamming(h[:1], h[1:2])[0, 0]), 10)

    def test_near_duplicates_found(self):
        rng = np.random.default_rng(1)
        a = rng.integers(0, 255, (5, 48, 72, 3), dtype=np.uint8)
        b = np.clip(a[2].astype(int) + 3, 0, 255).astype(np.uint8)[None]            # slightly brightened copy of image 2
        hits = D.near_duplicates(D.dhash(a), D.dhash(b), 4)
        self.assertEqual([(t, o) for t, o, _ in hits], [(2, 0)])

    def test_hash_rows_order(self):
        with TempHome() as home:
            d = write_cache(home, 'nyu', 'train', n=5, hw=(48, 72))
            h = D.hash_rows(d, [3, 1, 4])
            allh = D.hash_rows(d, [0, 1, 2, 3, 4])
            self.assertTrue(np.array_equal(h, allh[[3, 1, 4]]))


class DuplicateConfirmation(unittest.TestCase):
    def test_identical_thumbs_confirmed_similar_layout_not(self):
        with TempHome() as home:
            d = write_cache(home, 'nyu', 'train', n=3, hw=(64, 96))
            a, b, c = (D.thumb(d, i) for i in range(3))
            self.assertEqual(a.shape, (32, 32))
            self.assertTrue(D.confirm_duplicate(a, a.copy()))
            self.assertFalse(D.confirm_duplicate(a, b))                  # different pictures are never 'duplicates'
            self.assertTrue(D.confirm_duplicate(a, a + 1.0))             # a global brightness change of 1 grey level is still the same picture


class Leakage(unittest.TestCase):
    def manifest(self):
        return {'train': {'nyu': {'dataset': 'nyu', 'count': 3, 'official': False, 'scenes': ['b1', 'b2'], 'sources': ['a', 'b', 'c']}},
                'dev': {'nyu': {'dataset': 'nyu', 'count': 2, 'official': False, 'scenes': ['b9'], 'sources': ['d', 'e']}},
                'test': {'nyu_test': {'dataset': 'nyu', 'count': 4, 'official': True, 'scenes': ['t1'], 'sources': ['x']}},
                'exact_duplicates': {}, 'nyu_guard_violations': 0}

    def test_clean(self):
        self.assertEqual(D.check_leakage(self.manifest()), [])

    def test_official_split_in_training_is_an_error(self):
        m = self.manifest()
        m['train']['nyu']['official'] = True
        self.assertTrue(any('official' in e for e in D.check_leakage(m)))

    def test_scene_overlap_train_dev(self):
        m = self.manifest()
        m['dev']['nyu']['scenes'].append('b2')
        self.assertTrue(any('shares scenes' in e for e in D.check_leakage(m)))

    def test_source_overlap(self):
        m = self.manifest()
        m['dev']['nyu']['sources'].append('a')
        self.assertTrue(any('source files' in e for e in D.check_leakage(m)))

    def test_guard_band_violation(self):
        m = self.manifest()
        m['nyu_guard_violations'] = 4
        self.assertTrue(any('guard band' in e for e in D.check_leakage(m)))

    def test_exact_duplicates_across_splits(self):
        m = self.manifest()
        m['exact_duplicates'] = {'train:nyu~test:nyu_test': [(0, 0, 0)]}
        self.assertTrue(any('duplicates' in e for e in D.check_leakage(m)))

    def test_diode_test_scene_name_overlap(self):
        m = self.manifest()
        m['train']['diode'] = {'dataset': 'diode', 'count': 1, 'official': False, 'scenes': ['indoors/scene_1'], 'sources': ['s']}
        m['test']['diode_indoor_test'] = {'dataset': 'diode', 'count': 1, 'official': True, 'scenes': ['indoors/scene_1'], 'sources': ['t']}
        self.assertTrue(any('test split' in e for e in D.check_leakage(m)))

    def test_nyu_guard_violation_counter(self):
        self.assertEqual(D.nyu_guard_violations([0, 10, 20, 30], [12], 5), 1)
        self.assertEqual(D.nyu_guard_violations([0, 10, 20, 30], [12], 1), 0)
        self.assertEqual(D.nyu_guard_violations([1], [], 5), 0)


class EvalSets(unittest.TestCase):
    def test_test_sets_require_official_flag(self):
        with TempHome() as home:
            write_cache(home, 'nyu', 'test', hw=(480, 640), official=False)
            with self.assertRaises(Exception):
                D.test_sets(home)

    def test_test_sets_identity(self):
        with TempHome() as home:
            write_cache(home, 'nyu', 'test', n=4, hw=(48, 64), official=True)
            sets = D.test_sets(home)
            self.assertEqual([s.name for s in sets], ['nyu_test'])
            s = sets[0]
            self.assertEqual((s.score_key, s.kind, s.eigen_crop, s.official), ('nyu', 'test', True, True))
            self.assertEqual(s.depth_range, (0.001, 10.0))
            self.assertEqual(s.identity()['count'], 4)
            self.assertIsNotNone(s.intrinsics())


class Downloads(unittest.TestCase):
    def test_nothing_planned_when_prepared(self):
        with TempHome() as home:
            P = Paths()
            P.data.mkdir(parents=True, exist_ok=True)
            for ds, sp in (('nyu', 'train'), ('nyu', 'test'), ('diode', 'train'), ('diode', 'val_indoor'), ('diode', 'val_outdoor'), ('hypersim', 'train'), ('vkitti2', 'train')):
                write_cache(P.data, ds, sp, n=2)
            plan = D.plan_prepare(P, ['nyu', 'diode', 'hypersim', 'vkitti2'], 150)
            self.assertTrue(plan['nothing_to_do'])
            self.assertEqual(plan['download'], [])

    def test_budget_enforced_largest_skipped(self):
        with TempHome():
            P = Paths()
            plan = D.plan_prepare(P, ['nyu', 'diode', 'hypersim', 'vkitti2'], 30)
            names = [d['dataset'] for d in plan['download']]
            self.assertIn('nyu', names)
            self.assertNotIn('diode_train', names)
            self.assertIn('diode_train', [s['dataset'] for s in plan['skipped']])
            self.assertLessEqual(plan['planned_gb'], 30)

    def test_default_cap_allows_everything(self):
        with TempHome():
            plan = D.plan_prepare(Paths(), ['nyu', 'diode', 'hypersim', 'vkitti2'], 150)
            self.assertEqual(plan['skipped'], [])
            self.assertLessEqual(plan['planned_gb'], 150)

    def test_ledger_reduces_remaining_budget(self):
        with TempHome():
            P = Paths()
            D.record_download(P, 'something', 140.0)
            self.assertAlmostEqual(D.ledger_total_gb(P), 140.0)
            plan = D.plan_prepare(P, ['nyu', 'diode', 'hypersim', 'vkitti2'], 150)
            self.assertTrue(plan['skipped'])

    def test_dry_run_downloads_nothing(self):
        with TempHome():
            P = Paths()
            res = D.prepare(P, ['nyu'], 150, dry_run=True)
            self.assertEqual(res['done'], [])


if __name__ == '__main__':
    unittest.main()
