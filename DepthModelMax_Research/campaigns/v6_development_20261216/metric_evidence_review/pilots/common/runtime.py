"""Where the pilots read and write. Real mode: the campaign tree (read-only for data) and pilots/runs (writes). MOCK mode (env PILOTS_MOCK_ROOT=<dir>): EVERY path
(campaign manifests, scratch data/cache, ledger, authorisation file, runs, repo snapshot root) is redirected into that directory, and the model backends are replaced by
synthetic mocks (common/backends.py). Mock mode exists only for tests of the launcher/driver plumbing; it can never touch the real campaign because the mock root must lie
outside the real campaign and scratch trees, and in mock mode no real data path is resolvable from here.
Paths are computed at call time (not import time) so a process environment change is honoured.
"""
from __future__ import annotations

import os
from pathlib import Path

PILOTS = Path(__file__).resolve().parents[1]
REAL_CAMPAIGN = PILOTS.parents[1]
REAL_RESEARCH = REAL_CAMPAIGN.parents[1]
REAL_SCRATCH = REAL_RESEARCH / '.scratch' / REAL_CAMPAIGN.name
REAL_REPO = REAL_RESEARCH.parent


def mock_root():
    v = os.environ.get('PILOTS_MOCK_ROOT')
    if not v:
        return None
    r = Path(v).resolve()
    for forbidden in (REAL_RESEARCH.resolve(), PILOTS.resolve()):
        if r == forbidden or forbidden in r.parents:
            raise RuntimeError(f'PILOTS_MOCK_ROOT {r} must lie outside the real research tree ({forbidden})')
    return r


def is_mock():
    return mock_root() is not None


def campaign():
    return mock_root() / 'campaign' if is_mock() else REAL_CAMPAIGN


def scratch():
    return mock_root() / 'scratch' if is_mock() else REAL_SCRATCH


def repo_root():
    return mock_root() / 'repo' if is_mock() else REAL_REPO


def runs_dir():
    return mock_root() / 'runs' if is_mock() else PILOTS / 'runs'


def auth_file():
    return mock_root() / 'AUTHORIZATION.json' if is_mock() else PILOTS / 'AUTHORIZATION.json'


def ledger_file():
    return campaign() / 'download_ledger.json'


def pilot_base():
    return scratch() / 'metric_evidence_pilots'


def stage_dir(name):
    """Canonical, stable run directory of a stage (re-running a stage resumes this directory)."""
    d = runs_dir() / name
    d.mkdir(parents=True, exist_ok=True)
    return d
