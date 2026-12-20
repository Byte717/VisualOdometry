"""Lightweight regressions based on the archived closeout results."""
import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from fresh_protocol import verify


ROOT = Path(__file__).resolve().parents[2]


class CloseoutTests(unittest.TestCase):
    def test_direct_kitti_pair_and_clone_sensitivity(self):
        path = ROOT / 'benchmarks/consolidated/kitti_clone_sensitivity.csv'
        with path.open(newline='') as stream:
            rows = [r for r in csv.DictReader(stream) if r['candidate'] == 'V4-A1' and r['reference'] == 'A.vitb'
                    and r['mode'] == 'unknown' and r['metric'] == 'abs_rel']
        self.assertEqual([int(r['included_images']) for r in rows], [652, 628, 604])
        self.assertTrue(all(float(r['point']) < -.30 and json.loads(r['ci95'])[1] < 0 for r in rows))

    def test_gso_archive_scale_stays_out_of_metric_columns(self):
        with (ROOT / 'benchmarks/consolidated/accuracy.csv').open(newline='') as stream:
            rows = [r for r in csv.DictReader(stream) if r['dataset'] == 'GSO' and r['status'] == 'ok']
        self.assertGreater(len(rows), 0)
        self.assertTrue(all(r['archive_raw_absrel'] and not r['metric_absrel'] and r['aligned_absrel'] for r in rows))

    def test_resume_dry_run_keeps_optimizer_extension_explicit(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / 'future-run'
            command = [sys.executable, str(Path(__file__).with_name('a1.py')), 'train', '--from-state', 'latest',
                       '--run', str(out), '--end-step', '1750']
            receipt = json.loads(subprocess.check_output(command, text=True))
            self.assertEqual(receipt['config']['train']['steps'], 1750)
            self.assertFalse(out.exists())
            command[-1] = '1250'
            invalid = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(invalid.returncode, 0)
            self.assertIn('already reached step 1250', invalid.stderr)

    def test_future_manifest_rejects_shared_drive_identity(self):
        def group(name, number):
            return dict(source_group=name, rgb_sha256=f'{number:064x}', real=True, outdoor=True, metric=True)

        manifest = {'final_opened': False, 'selection_reads_final': False, 'datasets':
                    {'training': [group('train-only', 1)],
                     'development': [group(f'dev-{n}', n) for n in (2, 3, 4)],
                     'final': [group(f'final-{n}', n) for n in (5, 6, 7)]}}
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory) / 'cohorts.json'
            file.write_text(json.dumps(manifest))
            self.assertEqual(len(verify(file)), 64)
            manifest['datasets']['final'][0]['source_group'] = 'dev-2'
            file.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'overlapping source group'):
                verify(file)


def main(argc: int, *argv: str) -> int:
    return int(not unittest.main(argv=list(argv[:argc]), exit=False).result.wasSuccessful())


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
