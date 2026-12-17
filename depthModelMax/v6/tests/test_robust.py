import numpy as np
import torch

from depthModelMax.v6 import robust as R, s2cohort as S2


def _toy(n=120, d=4, seed=0):
    rng = np.random.default_rng(seed)
    g = torch.from_numpy(rng.normal(size=(n, d)).astype(np.float32))
    gt = torch.from_numpy(rng.uniform(1, 5, (n, 50)).astype(np.float32))
    ystar = (0.3 * g[:, 0]).numpy()
    logD = torch.log(gt) - torch.from_numpy(ystar)[:, None]
    return g, logD.float(), gt, torch.from_numpy(ystar.astype(np.float32))


def test_view_loss_zero_at_oracle():
    g, logD, gt, ys = _toy()
    assert float(R.view_loss(logD, gt, ys).max()) < 1e-5


def test_fit_strategies_and_offsets_run_and_reduce_loss():
    g, logD, gt, ys = _toy()
    fam = np.arange(len(g)) % 3
    idx = np.arange(100); va = np.arange(100, 120)
    for strat, unit in (('R0', None), ('R3', None), ('R4', None), ('R0', fam)):
        m, h = R.fit(g, None, logD, gt, ys, idx, va, 0, strategy=strat, fam=fam, dset=fam, scene=np.arange(len(g)), unit=unit, epochs=15, patience=15)
        y = torch.from_numpy(R.predict(m, g, None))
        assert float(R.view_loss(logD, gt, y).mean()) < float(R.view_loss(logD, gt, torch.zeros(len(g))).mean())


def test_paired_term_runs():
    g, logD, gt, ys = _toy()
    pm = np.ones(len(g), bool)
    m, _ = R.fit(g, None, logD, gt, ys, np.arange(100), np.arange(100, 120), 0, strategy='R0', epochs=5, patience=5, paired=(g, None, np.zeros(len(g)), pm, 0.3))
    assert m is not None


def test_family_of_and_aggregate():
    assert S2.family_of('av2', 'av2/ring_front_left') == 'av2_ring'
    assert S2.family_of('sunrgbd', 'sunrgbd/kv2/529.5') == 'sun_kv2'
    rows = {'a': {'rel': -0.2, 'n_groups': 30, 'ci_hi': -0.1, '_samp': np.full(20, -0.2)}, 'b': {'rel': 0.1, 'n_groups': 5, 'ci_hi': 0.2, '_samp': np.full(20, 0.1)}}
    out = R.aggregate_rows(rows)
    assert out['adequate']['n_families'] == 1 and abs(out['adequate']['rel'] + 0.2) < 1e-9 and out['all']['n_families'] == 2
