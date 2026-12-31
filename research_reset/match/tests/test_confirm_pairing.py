"""confirm.py pairs seed i with seed i and averages seeds photo by photo.  No test here opens a sealed photo: `score` is
replaced by constructed rows, and the photo folder does not exist on the Mac."""
import json

import numpy as np
import pytest
import torch

from research_reset.match import bench, train
from research_reset.match.remote import camera, confirm

GROUPS = {'arkit': ['a', 'b', 'c', 'd'], 'hypersim': ['p', 'q', 'r']}


def rows_for(offsets):
    """{source: [row]} with two photos per scene; metric values are offset + a per-photo constant, so differences are known."""
    out = {}
    for source, groups in GROUPS.items():
        out[source] = []
        for g, group in enumerate(groups):
            for k in range(2):
                base = 0.10 + 0.01 * g + 0.002 * k
                out[source].append({'id': '%s/%s/%d' % (source, group, k), 'group': group,
                                    'absrel': base + offsets, 'd1': 0.9, 'absrel_si': base / 2 + offsets, 'd1_si': 0.95, 'size': 0.05})
    return out


def run_main(tmp_path, monkeypatch, ours, theirs, offsets):
    class Fake:
        def __init__(self, run):
            self.run = run
    monkeypatch.setattr(bench, 'pick_device', lambda name=None: torch.device('cpu'))
    monkeypatch.setattr(camera, 'load_model', lambda run, device: Fake(run))
    monkeypatch.setattr(train, 'predictor', lambda model, device: model.run)
    monkeypatch.setattr(confirm, 'score', lambda tag: rows_for(offsets[tag]))
    code = confirm.main(7, 'confirm', '--out', str(tmp_path / 'out'), '--ours', ','.join(ours), '--theirs', ','.join(theirs))
    assert code == 0
    return json.loads((tmp_path / 'out' / 'confirm.json').read_text())


def test_seeds_are_averaged_and_paired_by_position(tmp_path, monkeypatch):
    offsets = {'o0': -0.02, 'o1': -0.04, 'o2': -0.03, 't0': 0.00, 't1': 0.00, 't2': 0.00}
    got = run_main(tmp_path, monkeypatch, ['o0', 'o1', 'o2'], ['t0', 't1', 't2'], offsets)
    assert abs(got['ours_minus_theirs']['absrel']['difference'] - (-0.03)) < 1e-12        # the mean of the three seeds
    assert [abs(p['absrel']['difference'] - d) < 1e-12 for p, d in zip(got['per_seed'], (-0.02, -0.04, -0.03))] == [True] * 3
    assert [p['ours'] for p in got['per_seed']] == ['o0', 'o1', 'o2'] and [p['theirs'] for p in got['per_seed']] == ['t0', 't1', 't2']
    assert got['veto'] is False
    assert abs(got['ours_seeds_averaged']['absrel'] - got['theirs_seeds_averaged']['absrel'] - (-0.03)) < 1e-12
    assert set(got['runs']) == {'o0', 'o1', 'o2', 't0', 't1', 't2'}


def test_a_seed_average_that_is_not_better_vetoes(tmp_path, monkeypatch):
    offsets = {'o0': -0.05, 'o1': 0.07, 'o2': 0.00, 't0': 0.0, 't1': 0.0, 't2': 0.0}      # one seed far better, one worse
    got = run_main(tmp_path, monkeypatch, ['o0', 'o1', 'o2'], ['t0', 't1', 't2'], offsets)
    assert abs(got['ours_minus_theirs']['absrel']['difference'] - 0.02 / 3) < 1e-12
    assert got['veto'] is True                                                               # first-seed-only would have said no


def test_unequal_seed_counts_are_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, 'pick_device', lambda name=None: torch.device('cpu'))
    with pytest.raises(SystemExit):
        confirm.main(7, 'confirm', '--out', str(tmp_path / 'out'), '--ours', 'a,b', '--theirs', 'c')
    with pytest.raises(SystemExit):
        confirm.main(5, 'confirm', '--out', str(tmp_path / 'out'), '--ours', 'a')


def test_seeds_that_scored_different_photos_are_refused():
    a, b = rows_for(0.0), rows_for(0.0)
    b['arkit'] = b['arkit'][:-1]
    with pytest.raises(AssertionError):
        confirm.average([a, b])


def test_a_failed_photo_stays_nan_in_the_average():
    a, b = rows_for(0.0), rows_for(0.0)
    b['arkit'][0]['absrel'] = float('nan')
    avg = confirm.average([a, b])
    assert np.isnan(avg['arkit'][0]['absrel']) and not np.isnan(avg['arkit'][1]['absrel'])
