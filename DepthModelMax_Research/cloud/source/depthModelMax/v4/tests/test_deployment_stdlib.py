"""Lightweight deployment safety tests; no model, dataset, GPU, or network execution."""

import argparse
import contextlib
import io
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import depthModelMax.v4 as package
from depthModelMax.v4 import cli, config, preflight, registry, scheduler
from depthModelMax.v4.common import Paths


class DeploymentSafety(unittest.TestCase):
    def test_checkpoint_preparation_preserves_mismatches_and_reuses_verified(self):
        fake_data = types.SimpleNamespace(prepare=lambda *args, **kw: {'plan': {}, 'done': []}, ledger_total_gb=lambda P: 0)
        results = [registry.Status('moge3_vitl', 'hash_mismatch', 'fixture mismatch', path='/existing'),
                   registry.Status('moge2_vitb_normal', 'verified', 'fixture verified', path='/existing')]
        with tempfile.TemporaryDirectory() as tmp:
            paths = Paths(Path(tmp) / 'runs')
            args = argparse.Namespace(models='all', datasets='', max_download_gb=150, hypersim_scenes=40,
                                      hypersim_frames=50, vkitti_stride=5, dry_run=False)
            with patch.object(package, 'datasets', fake_data, create=True), patch.object(cli, '_P', return_value=paths), \
                    patch.object(registry, 'verify', side_effect=results), patch.object(registry, 'download') as download, \
                    contextlib.redirect_stdout(io.StringIO()) as output:
                self.assertEqual(cli.cmd_prepare(args), 1)
            download.assert_not_called()
            self.assertIn('existing checkpoint preserved', output.getvalue())
            self.assertIn('already verified', output.getvalue())

    def test_only_missing_enabled_checkpoint_is_downloaded(self):
        fake_data = types.SimpleNamespace(prepare=lambda *args, **kw: {'plan': {}, 'done': []},
                                          ledger_total_gb=lambda P: 0, record_download=lambda *args, **kw: None)
        results = [registry.Status('moge3_vitl', 'missing'), registry.Status('moge3_vitl', 'verified', path='/new'),
                   registry.Status('moge2_vitb_normal', 'verified', path='/existing')]
        with tempfile.TemporaryDirectory() as tmp:
            paths = Paths(Path(tmp) / 'runs')
            args = argparse.Namespace(models='all', datasets='', max_download_gb=150, hypersim_scenes=40,
                                      hypersim_frames=50, vkitti_stride=5, dry_run=False)
            with patch.object(package, 'datasets', fake_data, create=True), patch.object(cli, '_P', return_value=paths), \
                    patch.object(registry, 'verify', side_effect=results), \
                    patch.object(registry, 'download', return_value=Path('/new')) as download, \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cli.cmd_prepare(args), 0)
            self.assertEqual(download.call_count, 1)
            self.assertEqual(download.call_args.args[0], 'moge3_vitl')

    def test_macos_refuses_gpu_benchmark_and_supervisor_before_import_or_launch(self):
        with patch.object(cli.sys, 'platform', 'darwin'), patch.dict('sys.modules', {'torch': None}), \
                patch.object(scheduler.Supervisor, 'run') as supervise, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(['benchmark']), 2)
            self.assertEqual(cli.main(['_supervise']), 2)
            supervise.assert_not_called()

    def test_macos_refuses_campaign_after_qualified_preflight_without_state_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = Paths(Path(tmp) / 'runs')
            with patch.object(cli.sys, 'platform', 'darwin'), patch.object(cli, '_P', return_value=paths), \
                    patch.object(scheduler, 'supervisor_alive', return_value=None), \
                    patch.object(preflight, 'valid', return_value={'ok': True, 'timings': {}}), \
                    patch.object(cli, 'disk_free_gib', return_value=200), \
                    patch.object(cli.subprocess, 'Popen') as popen, contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(['run']), 2)
                self.assertFalse(paths.campaign.exists())
                popen.assert_not_called()

    def test_launcher_setup_is_read_only_and_macos_is_guarded(self):
        launcher = (Path(__file__).resolve().parents[3] / 'scripts' / 'train_v4.sh').read_text()
        setup = launcher.split('  setup)', 1)[1].split('  run|preflight|', 1)[0]
        self.assertIn('Darwin)', launcher)
        self.assertIn('refusing to run on macOS', launcher)
        self.assertIn('verify_installed_source', setup)
        self.assertNotIn('pip install', setup)
        self.assertNotIn('git clone', setup)
        self.assertEqual(config.CampaignConfig().enabled_models, ('moge3_vitl', 'moge2_vitb_normal'))
