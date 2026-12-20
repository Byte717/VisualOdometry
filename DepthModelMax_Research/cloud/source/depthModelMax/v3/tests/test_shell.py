"""The two user-facing scripts: location, syntax, macOS refusal, read-only monitor. Pure Python + bash -n.

    python -m unittest depthModelMax.v3.tests.test_shell -v
"""

from __future__ import annotations

import os
import platform
import subprocess
import unittest

from depthModelMax.v3.tests._common import REPO

TRAIN = REPO / 'scripts' / 'train_v3.sh'
MONITOR = REPO / 'scripts' / 'monitor_v3.sh'


class ShellTests(unittest.TestCase):
    def test_scripts_live_in_repo_scripts_and_are_executable(self):
        for p in (TRAIN, MONITOR):
            self.assertTrue(p.is_file(), p)
            self.assertTrue(os.access(p, os.X_OK), p)
        self.assertFalse(list((REPO / 'depthModelMax' / 'v3').glob('*.sh')))

    def test_bash_syntax(self):
        for p in (TRAIN, MONITOR):
            r = subprocess.run(['bash', '-n', str(p)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)

    def test_train_refuses_macos(self):
        text = TRAIN.read_text()
        self.assertIn('Darwin)', text)
        self.assertIn('refusing to train on macOS', text)
        if platform.system() == 'Darwin':
            r = subprocess.run([str(TRAIN)], capture_output=True, text=True, timeout=30)
            self.assertEqual(r.returncode, 2)
            self.assertIn('refusing to train on macOS', r.stderr)

    def test_entry_points(self):
        self.assertIn('-m depthModelMax.v3.launch', TRAIN.read_text())
        self.assertIn('-m depthModelMax.v3.monitor', MONITOR.read_text())
        self.assertIn('HF_HUB_OFFLINE=1', TRAIN.read_text())

    def test_monitor_script_never_writes_or_signals(self):
        body = '\n'.join(ln for ln in MONITOR.read_text().splitlines() if not ln.lstrip().startswith('#'))
        for word in (' rm ', 'kill', 'touch ', ' > ', 'mkdir', 'STOP'):
            self.assertNotIn(word, body)

    def test_v2_scripts_untouched_by_design(self):
        """scripts/max still dispatches to the V2 CLI (V3 adds files, it does not change V2 entry points)."""
        self.assertIn('depthModelMax.v2.cli', (REPO / 'scripts' / 'max').read_text())


if __name__ == '__main__':
    unittest.main()
