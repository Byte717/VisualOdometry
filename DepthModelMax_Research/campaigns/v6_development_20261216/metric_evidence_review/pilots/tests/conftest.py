import os
import sys
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '1')
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]          # metric_evidence_review/
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def pytest_configure(config):
    config.addinivalue_line('filterwarnings', 'ignore:.*encountered in matmul:RuntimeWarning')     # spurious NumPy-2 / Accelerate warnings (outputs checked finite)


# ---------------------------------------------------------------- mock world fixtures
import shutil

import pytest


@pytest.fixture(scope='session')
def mock_world(tmp_path_factory):
    """Session-wide synthetic world (87 views, 5 families) built once (~10 s CPU). Tests copy it before mutating."""
    from pilots.launch import mock_assets
    root = tmp_path_factory.mktemp('mockworld') / 'root'
    mock_assets.build(root)
    return root


@pytest.fixture()
def world(mock_world, tmp_path, monkeypatch):
    """A private copy of the mock world with PILOTS_MOCK_ROOT pointing at it (runs/ is empty)."""
    dst = tmp_path / 'root'
    shutil.copytree(mock_world, dst)
    for stale in ('runs', 'calls.jsonl'):
        p = dst / stale
        shutil.rmtree(p) if p.is_dir() else p.unlink(missing_ok=True)
    monkeypatch.setenv('PILOTS_MOCK_ROOT', str(dst))
    return dst


@pytest.fixture()
def small_world(tmp_path, monkeypatch):
    """Tiny world (3 groups per family) for fast plumbing/leak tests."""
    from pilots.launch import mock_assets
    root = tmp_path / 'small'
    mock_assets.build(root, groups=3)
    monkeypatch.setenv('PILOTS_MOCK_ROOT', str(root))
    return root


def run_launcher(root, *args, env_extra=None, timeout=900):
    """Run the sequential launcher as a subprocess in mock mode with all network access blocked at interpreter start-up (sitecustomize)."""
    import os
    import subprocess
    import sys
    nonet = Path(root) / 'nonet'
    nonet.mkdir(exist_ok=True)
    (nonet / 'sitecustomize.py').write_text(
        "import socket\n\ndef _blocked(*a, **k):\n    raise RuntimeError('NETWORK ACCESS ATTEMPTED (blocked in mock mode)')\n\n"
        "socket.socket.connect = _blocked\nsocket.create_connection = _blocked\nsocket.getaddrinfo = _blocked\n")
    env = dict(os.environ, PILOTS_MOCK_ROOT=str(root), PYTHONPATH=str(nonet), OMP_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1', **(env_extra or {}))
    return subprocess.run([sys.executable, '-B', '-m', 'pilots.launch.sequence', *args], cwd=ROOT, env=env, capture_output=True, text=True, timeout=timeout)


@pytest.fixture(scope='session')
def launched(mock_world, tmp_path_factory):
    """The FULL sequential launcher (every step except T0) executed once against the mock world, no network, no real model."""
    dst = tmp_path_factory.mktemp('launched') / 'root'
    shutil.copytree(mock_world, dst)
    ledger_before = (dst / 'campaign' / 'download_ledger.json').read_bytes()
    stop = run_launcher(dst, '--execute-all', '--skip', 'T0')                      # the mock world has ONE externally sourced category -> the pre-registered Tier-1 rule must STOP (exit 3)
    r = run_launcher(dst, '--execute-all', '--skip', 'T0,B4a')                     # simulate an explicit owner override of Tier 1 so that the rest of the pipeline is exercised
    return {'root': dst, 'proc': r, 'stop_proc': stop, 'ledger_before': ledger_before}


# ---------------------------------------------------------------- hermeticity against a REAL AUTHORIZATION.json / real runs
def real_runs_listing():
    from pilots.common import runtime as RT
    d = RT.PILOTS / 'runs'
    return sorted(p.name for p in d.iterdir() if p.is_dir() or not (p.name.endswith('.log') or p.name.endswith('.status.json'))) if d.exists() else []


REAL_RUNS_AT_START = None


@pytest.fixture(scope='session', autouse=True)
def _record_real_runs():
    global REAL_RUNS_AT_START
    REAL_RUNS_AT_START = real_runs_listing()
    yield


@pytest.fixture(autouse=True)
def _no_real_authorisation(monkeypatch, tmp_path):
    """Unit tests must behave the same whether or not the owner has written pilots/AUTHORIZATION.json: outside mock mode the authorisation file is redirected to a non-existent path,
    so no test can ever start a real model, download or install. (A previous edit of this file accidentally dropped this fixture; the suite then executed real GeoCalib / GroundingDINO smoke runs
    once. A regression test below pins the fixture.)"""
    from pilots.common import runtime as RT
    orig = RT.auth_file
    monkeypatch.setattr(RT, 'auth_file', lambda: orig() if RT.is_mock() else tmp_path / 'NO_AUTHORIZATION.json')
