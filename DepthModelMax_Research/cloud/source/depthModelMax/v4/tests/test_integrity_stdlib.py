"""Fast, standard-library-only tests; safe on a development Mac without model imports."""

import math
import hashlib
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from depthModelMax.v4.cache_integrity import (dataset_files_identity, reject_same_cache_overlap,
                                             require_exact_coverage, require_identity)
from depthModelMax.v4.integrity import (augmentation_seed, checkpoint_outcome, evaluation_coverage, export_file_hash, gate_collapsed,
                                        finalization_status, paired_manifest, seeded_draws)
from depthModelMax.v4.lifecycle import reconcile_launch
from depthModelMax.v4.storage import CheckpointIdentityError, checkpoint_reservation, load_verified, require_space
from depthModelMax.v4 import export, registry, train
from depthModelMax.v4.common import DataIntegrityError, Paths


class EvaluationIntegrity(unittest.TestCase):
    def record(self, i, value):
        return {'id': i, 'scene': 'scene', 'abs_rel': value, 'rmse': value, 'd1': 0.9}

    def manifest(self, records, ids=(1, 2)):
        return {'expected_ids': list(ids), 'identity': {'dataset': 'fixed'}, 'records': records, 'failures': []}

    def test_export_resolves_relative_cache_symlink_before_linking_or_copying(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'blobs').mkdir()
            (root / 'snapshots' / 'revision').mkdir(parents=True)
            (root / 'blobs' / 'checkpoint').write_bytes(b'verified checkpoint')
            snapshot = root / 'snapshots' / 'revision' / 'model.pt'
            snapshot.symlink_to('../../blobs/checkpoint')
            (root / 'output').mkdir()
            linked = root / 'output' / 'linked.pt'
            export.copy_checkpoint(snapshot, linked)
            self.assertFalse(linked.is_symlink())
            self.assertEqual(linked.read_bytes(), b'verified checkpoint')
            copied = root / 'output' / 'copied.pt'
            with patch.object(export.os, 'link', side_effect=OSError('cross-device')):
                export.copy_checkpoint(snapshot, copied)
            self.assertFalse(copied.is_symlink())
            self.assertEqual(copied.read_bytes(), b'verified checkpoint')

    def test_export_missing_cache_target_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'missing.pt'
            source.symlink_to('absent-blob')
            with self.assertRaises(FileNotFoundError):
                export.copy_checkpoint(source, root / 'export.pt')
            self.assertFalse((root / 'export.pt').exists())

    def test_hard_image_cannot_disappear(self):
        result = evaluation_coverage([1, 2], [self.record(1, 0.1)], [{'id': 2, 'reason': 'invalid'}])
        self.assertFalse(result['complete'])
        self.assertEqual(result['missing_ids'], [2])

    def test_nonfinite_and_duplicate_cannot_disappear(self):
        for value in (math.nan, math.inf, -math.inf):
            self.assertFalse(evaluation_coverage([1], [self.record(1, value)])['complete'])
        self.assertFalse(evaluation_coverage([1], [self.record(1, 0.1)] * 2)['complete'])

    def test_pairing_requires_same_complete_manifest(self):
        good = self.manifest([self.record(1, 0.1), self.record(2, 0.2)])
        self.assertTrue(paired_manifest(good, good)['ok'])
        self.assertFalse(paired_manifest(good, self.manifest([self.record(1, 0.1)]))['ok'])
        self.assertFalse(paired_manifest(good, self.manifest([self.record(1, 0.1)], (1,)))['ok'])
        self.assertFalse(paired_manifest(good, good['records'])['ok'])


class CacheIntegrity(unittest.TestCase):
    def test_source_content_changes_invalidate_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ('meta.json', 'manifest.jsonl', 'rgb.npy', 'depth.npy'):
                (root / name).write_bytes(name.encode())
            old = dataset_files_identity(root)
            (root / 'rgb.npy').write_bytes(b'different image ordering')
            with self.assertRaises(ValueError):
                require_identity(dataset_files_identity(root), old)

    def test_checkpoint_preprocessing_and_camera_changes_fail(self):
        old = {'checkpoint': 'abc', 'preprocessing': 'rgb', 'camera': 'known'}
        for key in old:
            changed = dict(old, **{key: 'changed'})
            with self.assertRaises(ValueError):
                require_identity(changed, old)

    def test_row_namespace_and_coverage(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / 'train', Path(tmp) / 'val'
            reject_same_cache_overlap(a, [100], b, [100])
            with self.assertRaises(ValueError):
                reject_same_cache_overlap(a, [100], a, [100])
        require_exact_coverage({'a': [1], 'b': [2]}, {'a': [1], 'b': [2]})
        for actual in ({'a': [1]}, {'a': [1, 1], 'b': [2]}, {'a': [], 'b': [2]}):
            with self.assertRaises(ValueError):
                require_exact_coverage({'a': [1], 'b': [2]}, actual)


class CheckpointsAndLifecycle(unittest.TestCase):
    def test_checkpoint_hash_rejects_same_size_changed_weights_before_model_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec = replace(registry.get('moge2_vitb_normal'), hf_repo='fixture/model', hf_revision='rev', hf_file='weights',
                           size_bytes=4, sha256=hashlib.sha256(b'good').hexdigest())
            weights = root / 'hub/models--fixture--model/snapshots/rev/weights'
            weights.parent.mkdir(parents=True)
            weights.write_bytes(b'good')
            with patch.dict(registry.REGISTRY, {spec.id: spec}):
                self.assertTrue(registry.verify(spec.id, root).ok)
                weights.write_bytes(b'evil')
                self.assertEqual(registry.verify(spec.id, root).state, 'hash_mismatch')
                paths = Paths(root / 'runs')
                paths.hf = root
                with self.assertRaises(DataIntegrityError):
                    train.load_base(paths, spec.id, None)

    def test_nonfinite_and_collapsed_gate_cannot_be_described_as_healthy(self):
        for mean, correction in ((math.nan, 0.1), (0.5, math.inf), (0, 0.1), (1, 0.1), (0.5, 0), (-1, 0.1), (2, 0.1)):
            self.assertTrue(gate_collapsed(mean, correction))
        self.assertFalse(gate_collapsed(0.5, 0.01))
    def test_interrupted_draw_stream_reuses_exact_augmentation_seeds(self):
        indices = [9, 2, 9, 7, 4, 2, 8]
        uninterrupted = list(seeded_draws(indices, seed=7, epoch=3, offset=0))
        resumed = list(seeded_draws(indices[:4], 7, 3, 0)) + list(seeded_draws(indices[4:], 7, 3, 4))
        self.assertEqual(uninterrupted, resumed)
        self.assertEqual([augmentation_seed(seed, epoch, draw, index) for index, seed, epoch, draw in uninterrupted],
                         [augmentation_seed(seed, epoch, draw, index) for index, seed, epoch, draw in resumed])
        self.assertNotEqual(augmentation_seed(7, 3, 0, 9), augmentation_seed(7, 3, 2, 9))

    def test_budget_and_no_improvement_are_parent_fallbacks(self):
        for result in ({'step': 0, 'best_step': 0, 'optimization_occurred': False},
                       {'step': 50, 'best_step': 0, 'optimization_occurred': True}):
            self.assertEqual(checkpoint_outcome({**result, 'best_checkpoint': 'best.pt', 'best_role': 'parent_fallback'}), 'parent_fallback')
        self.assertEqual(checkpoint_outcome({'step': 50, 'best_step': 25, 'optimization_occurred': True,
                                             'best_checkpoint': 'best.pt', 'best_role': 'trained_candidate'}), 'trained_candidate')
        self.assertEqual(checkpoint_outcome({'step': 0, 'best_step': 1, 'best_checkpoint': 'best.pt'}), 'failed')

    def test_crash_windows_and_pid_reuse_never_trigger_retry(self):
        job = {'launch_token': 'unique', 'started_ts': 100, 'pid': 42}
        identity = {'pid': 42, 'boot_id': 'boot', 'start_ticks': 10}
        receipt = {'token': 'unique', 'identity': identity}
        self.assertEqual(reconcile_launch(job, None, None, False, 101), 'waiting')
        self.assertEqual(reconcile_launch(job, None, None, False, 300), 'uncertain')
        self.assertEqual(reconcile_launch(job, receipt, identity, True, 300), 'alive')
        self.assertEqual(reconcile_launch(job, receipt, None, True, 300), 'uncertain')
        self.assertEqual(reconcile_launch(job, receipt, None, False, 300), 'exited')
        self.assertEqual(reconcile_launch(job, receipt, {**identity, 'start_ticks': 11}, True, 300), 'uncertain')
        self.assertEqual(reconcile_launch(job, {**receipt, 'token': 'other'}, identity, True, 300), 'uncertain')

    def test_disk_full_and_checkpoint_cap_fail_before_writes(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch('depthModelMax.v4.storage.shutil.disk_usage') as usage:
                usage.return_value = type('Usage', (), {'free': 10})()
                with self.assertRaises(OSError) as error:
                    require_space(Path(tmp), 5, reserve_bytes=6)
                self.assertEqual(error.exception.errno, 28)
            with self.assertRaises(OSError):
                with checkpoint_reservation(Path(tmp) / 'jobs', 2, 1):
                    self.fail('write must not start')

    def test_corrupt_latest_uses_verified_previous_and_foreign_latest_does_not(self):
        with tempfile.TemporaryDirectory() as tmp:
            latest = Path(tmp) / 'latest.pt'
            previous = Path(tmp) / 'latest.pt.prev'
            def write_checkpoint(path, config):
                data = json.dumps({'config': config}).encode()
                path.write_bytes(data)
                path.with_name(path.name + '.sha256').write_text(hashlib.sha256(data).hexdigest())
            def validate(blob):
                if blob['config'] != 'wanted':
                    raise CheckpointIdentityError('foreign config')
            write_checkpoint(previous, 'wanted')
            write_checkpoint(latest, 'wanted')
            latest.write_bytes(b'corrupt')
            blob, chosen = load_verified(latest, lambda p: json.loads(p.read_text()), validate)
            self.assertEqual((blob['config'], chosen), ('wanted', previous))
            write_checkpoint(latest, 'foreign')
            with self.assertRaises(CheckpointIdentityError):
                load_verified(latest, lambda p: json.loads(p.read_text()), validate)

    def test_deadline_during_training_selection_test_or_export_is_incomplete(self):
        for selection, jobs in ((None, {'train:A': {'kind': 'train', 'state': 'running'}}),
                                (None, {}),
                                ({'accuracy': 'A', 'efficiency': 'A'}, {'test:A': {'kind': 'test', 'state': 'running'}}),
                                ({'accuracy': 'A', 'efficiency': 'A'}, {'export:accuracy:A': {'kind': 'export', 'state': 'running'}})):
            state = {'deadline_ts': 100, 'selection': selection, 'jobs': jobs}
            self.assertEqual(finalization_status(state, 100)['phase'], 'incomplete')

    def test_finalization_requires_tests_verified_exports_and_report_stage(self):
        with tempfile.TemporaryDirectory() as tmp:
            artifact = Path(tmp)
            for name in ('inference.py', 'estimators.py', 'units.json', 'camera.json', 'PROVENANCE.json', 'model.pt'):
                (artifact / name).write_text('contents')
            (artifact / 'config.json').write_text(json.dumps({'kind': 'pretrained', 'weights': 'model.pt'}))
            (artifact / 'verification.json').write_text(json.dumps({'passed': True}))
            files = {p.name: export_file_hash(p) for p in artifact.iterdir()}
            (artifact / 'artifact_manifest.json').write_text(json.dumps({'files': files}))
            job_names = ('test:A', 'export:accuracy:A', 'export:efficiency:A')
            state = {'deadline_ts': 100, 'selection': {'accuracy': 'A', 'efficiency': 'A'},
                     'jobs': {name: {'kind': name.split(':')[0], 'state': 'done'} for name in job_names},
                     'tests': {'A': {'score': 0.2}},
                     'exports': {f'{role}:A': {'path': tmp, 'verify': {'passed': True}} for role in ('accuracy', 'efficiency')}}
            self.assertEqual(finalization_status(state, 20)['phase'], 'finalizing')
            state['time_limited'] = True
            self.assertEqual(finalization_status(state, 20)['phase'], 'incomplete')
            state['time_limited'] = False
            state['exports']['accuracy:A']['verify']['passed'] = False
            self.assertEqual(finalization_status(state, 20)['phase'], 'failed')
            state['exports']['accuracy:A']['verify']['passed'] = True
            (artifact / 'model.pt').write_text('corrupt')
            self.assertEqual(finalization_status(state, 20)['phase'], 'failed')
            (artifact / 'model.pt').write_text('contents')
            del state['jobs']['test:A']
            self.assertEqual(finalization_status(state, 20)['phase'], 'failed')


if __name__ == '__main__':
    unittest.main()
