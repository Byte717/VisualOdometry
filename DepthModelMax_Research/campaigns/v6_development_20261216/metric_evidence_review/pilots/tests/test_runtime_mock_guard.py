import json
import os
import subprocess
import sys

import pytest

from conftest import ROOT
from pilots.common import runtime as RT


def test_mock_root_inside_the_real_research_tree_is_refused(monkeypatch):
    monkeypatch.setenv('PILOTS_MOCK_ROOT', str(RT.REAL_CAMPAIGN / 'mock'))
    with pytest.raises(RuntimeError, match='outside the real research tree'):
        RT.mock_root()
    monkeypatch.setenv('PILOTS_MOCK_ROOT', str(RT.PILOTS / 'runs' / 'x'))
    with pytest.raises(RuntimeError):
        RT.mock_root()


def test_real_mode_paths_and_mock_mode_isolation(monkeypatch, tmp_path):
    monkeypatch.delenv('PILOTS_MOCK_ROOT', raising=False)
    assert not RT.is_mock() and RT.campaign() == RT.REAL_CAMPAIGN and RT.runs_dir() == RT.PILOTS / 'runs'
    monkeypatch.setenv('PILOTS_MOCK_ROOT', str(tmp_path))
    assert RT.is_mock() and all(str(p).startswith(str(tmp_path.resolve())) for p in (RT.campaign(), RT.scratch(), RT.runs_dir(), RT.auth_file(), RT.ledger_file(), RT.repo_root(), RT.pilot_base()))


def test_mock_backends_never_import_torch_or_transformers(world):
    code = '\n'.join(['import sys, json, numpy as np', 'from pilots.common import backends',
                      "fm, feed, tok = backends.load_foundation('A.vitl', 'mps')",
                      'img, K = feed(np.zeros((96, 128, 3), np.uint8), (1, 1, 0, 0))',
                      "print(json.dumps({'torch': 'torch' in sys.modules, 'transformers': 'transformers' in sys.modules, 'v6': 'depthModelMax' in sys.modules}))"])
    env = dict(os.environ, PILOTS_MOCK_ROOT=str(world), OMP_NUM_THREADS='1')
    r = subprocess.run([sys.executable, '-B', '-c', code], cwd=ROOT, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout.strip().splitlines()[-1]) == {'torch': False, 'transformers': False, 'v6': False}


def test_real_pilots_runs_directory_is_untouched_by_the_test_suite():
    import conftest
    assert conftest.real_runs_listing() == conftest.REAL_RUNS_AT_START                 # no stage directory or download record appeared in the real runs/ during the suite


def test_hermetic_fixture_hides_the_real_authorisation_file():
    """If this fails, unit tests could start real models: the autouse fixture in conftest.py is missing."""
    from pilots.launch import preflight as PF
    assert not RT.is_mock() and not RT.auth_file().exists()
    assert PF.read_authorization() is None
