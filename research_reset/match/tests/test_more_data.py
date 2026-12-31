"""The second round of ARKit rooms (remote/more_data.py): visits of an earlier round are skipped, and with nothing set the
first round's folder and cap are unchanged."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]


def load(tmp_path, **env):
    """Import more_data in a fresh interpreter with this environment; return what the module reports."""
    code = (
        'import json, sys\n'
        'sys.path.insert(0, %r)\n'                       # -I ignores PYTHONPATH, so the repository goes on the path here
        'from research_reset.match.remote import more_data as m\n'
        'print(json.dumps({"root": str(m.ROOT), "skip": [str(p) for p in m.SKIP], "cap": m.ARKIT_CAP}))\n' % str(REPO))
    out = subprocess.run([sys.executable, '-I', '-c', code], cwd=tmp_path, capture_output=True, text=True,
                         env={**{k: v for k, v in os.environ.items() if not k.startswith('MORE_DATA')}, **env})
    assert out.returncode == 0, out.stderr[-2000:]
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_defaults_are_the_first_round(tmp_path):
    got = load(tmp_path)
    assert got['root'].endswith('DepthModelMax_Research/.scratch/more_data_20261228')
    assert got['skip'] == [] and got['cap'] == 12_000_000_000


def test_environment_moves_the_round(tmp_path):
    a, b = tmp_path / 'a.jsonl', tmp_path / 'b.jsonl'
    got = load(tmp_path, MORE_DATA_ROOT=str(tmp_path / 'round2'), MORE_DATA_SKIP=os.pathsep.join((str(a), str(b))),
               MORE_DATA_ARKIT_CAP='9500000000')
    assert got == {'root': str(tmp_path / 'round2'), 'skip': [str(a), str(b)], 'cap': 9_500_000_000}


def test_visits_of_an_earlier_round_are_skipped(tmp_path, monkeypatch):
    from research_reset.match.remote import more_data as m
    raw = [{'video_id': 'v%d' % i, 'visit_id': str(1000 + i), 'sky_direction': 'Up', 'fold': 'Training'} for i in range(6)]
    upsampling = [{'video_id': 'v%d' % i, 'visit_id': str(1000 + i), 'sky_direction': 'Up', 'fold': 'Training'} for i in range(6)]
    earlier = tmp_path / 'frames.jsonl'
    earlier.write_text(''.join(json.dumps({'group': str(1000 + i)}) + '\n' for i in (0, 1)))
    monkeypatch.setattr(m, 'listing', lambda store, url, name: raw if 'raw' in name else upsampling)
    monkeypatch.setattr(m, 'existing', lambda name: [{'group': '1002'}])
    monkeypatch.setattr(m.cohort, 'bucket_of', lambda *a: 0)
    monkeypatch.setattr(m.cohort, 'firewall', lambda *a: None)
    monkeypatch.setattr(m, 'HOLDOUT_SKIP', 0)
    monkeypatch.setattr(m, 'SKIP', [])
    plain = {j['visit'] for j in m.arkit_jobs(None)}
    monkeypatch.setattr(m, 'SKIP', [earlier])
    skipped = {j['visit'] for j in m.arkit_jobs(None)}
    assert plain == {'1000', '1001', '1003', '1004', '1005'}          # only the first download's own list is out
    assert skipped == {'1003', '1004', '1005'}                         # and the earlier round's two visits as well
    assert all(j['split'] == 'train' for j in m.arkit_jobs(None))


def test_plan_fetches_nothing(tmp_path, monkeypatch):
    from research_reset.match.remote import more_data as m
    raw = [{'video_id': 'v%d' % i, 'visit_id': str(1000 + i), 'sky_direction': 'Up', 'fold': 'Training'} for i in range(3)]
    monkeypatch.setattr(m, 'listing', lambda store, url, name: raw)
    monkeypatch.setattr(m, 'existing', lambda name: [])
    monkeypatch.setattr(m.cohort, 'bucket_of', lambda *a: 0)
    monkeypatch.setattr(m.cohort, 'firewall', lambda *a: None)
    monkeypatch.setattr(m, 'HOLDOUT_SKIP', 0)
    monkeypatch.setattr(m.frames, 'make_store', lambda: None)
    monkeypatch.setattr(m.frames, 'fetch_video', lambda *a: pytest.fail('a video was fetched'))
    assert m.arkit(None, plan=True) == 0
