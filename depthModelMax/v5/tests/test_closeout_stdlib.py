"""Coverage and retention checks for the evaluation-only closeout."""

import tempfile
import unittest
from pathlib import Path

from depthModelMax.v4.common import write_json
from scripts.finalize_v5_followup import freeze
from scripts.package_v5_continuation import relocate_text
from scripts.report_v5_closeout import accuracy_data
from scripts.resume_v5_portable import bind_datasets


class CloseoutTests(unittest.TestCase):
    def test_cannot_freeze_if_reserved_results_already_exist(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            write_json(out / 'final' / 'candidate' / 'unknown' / 'kitti.json', {})
            with self.assertRaisesRegex(ValueError, 'without a frozen selection'):
                freeze(None, out, None, (0, 1), 0)

    def test_archived_result_is_rejected_if_intended_rows_disappear(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            entry = {'id': 'candidate'}
            protocol = {'plan': {'final': {'kitti': {'archive': {'sha256': 'archive'},
                                                    'record': {'rows': [0, 1], 'image_ids': ['a', 'b']}}}}}
            frozen = {'digest': 'selection', 'selection': {'roster': {'candidate': entry}}}
            write_json(out / 'final' / 'candidate' / 'unknown' / 'kitti.json', {
                'selection': 'selection', 'entry': entry, 'cell': {'status': 'ok', 'identity': {'archive_sha256': 'archive'},
                'expected_ids': [0], 'gt_excluded_ids': [], 'missing_camera_ids': []}})
            data, _, _ = accuracy_data(out, frozen, protocol)
            self.assertEqual(data['candidate', 'unknown']['kitti']['status'], 'invalid_receipt')

    def test_package_relocation_removes_paths_and_url_credentials(self):
        text = '"/home/owner/run/data" "https://u:secret@example.org/data?access_token=hidden"'
        safe = relocate_text(text, [('/home/owner/run', '${RUN}')])
        self.assertIn('${RUN}/data', safe)
        self.assertNotIn('/home/owner', safe)
        self.assertNotIn('secret', safe)
        self.assertNotIn('hidden', safe)

    def test_rebuilt_dataset_only_accepts_a_metadata_timestamp_change(self):
        from depthModelMax.v4.common import sha256_file

        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            metadata = out / 'metadata'
            original = metadata / 'nyu.json'
            actual = out / 'nyu' / 'train' / 'meta.json'
            write_json(original, {'created': 'old', 'count': 3})
            write_json(actual, {'created': 'new', 'count': 3})
            record = {'name': 'nyu', 'dataset': 'nyu', 'split': 'train',
                      'files': {'meta.json': {'sha256': sha256_file(original)}}}
            manifest = {'splits': {'train': [record]}}
            self.assertEqual(bind_datasets(out, manifest, metadata)['splits']['train'][0]['path'], str(actual.parent))
            write_json(actual, {'created': 'new', 'count': 4})
            with self.assertRaisesRegex(ValueError, 'dataset content mismatch'):
                bind_datasets(out, manifest, metadata)
