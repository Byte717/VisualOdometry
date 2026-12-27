"""Tests of the VOD-E035 driver.  CPU only, synthetic inputs; the allocation regression and the real-manifest checks run
when the campaign files are present.  No prediction and no label is read.

  E035_REPO=<repo> python -m pytest -p no:cacheprovider tests/test_e035.py"""
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import e035lib as L

try:
    REPO = L.repo_root()
except L.Hold:
    pytest.skip('set E035_REPO', allow_module_level=True)
L.use_repo(REPO)
import e035model as M
import e035o3 as O
import e035stats as ST
import e035sw as SW
import stages_e035 as S

P = L.Paths(REPO, True)
has_data = pytest.mark.skipif(not (P.native.is_file() and P.spectra.is_file()), reason='campaign files absent')


# ---------------------------------------------------------------------------------------------- O3
def data(seed=0, n=400, kappa=12, d=5):
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(n, kappa, generator=g, dtype=torch.float64) @ torch.randn(kappa, kappa, generator=g, dtype=torch.float64) + 0.7
    e = a @ torch.randn(kappa, d, generator=g, dtype=torch.float64) + 0.3 * torch.randn(n, d, generator=g, dtype=torch.float64) - 1.1
    w = torch.ones(n, dtype=torch.float64)
    w[::50] = 50.0
    return a, e, w


def moments(a, e, w, step=130):
    m = O.Moments(a.shape[1], e.shape[1])
    for i in range(0, len(a), step):
        m.add(a[i:i + step], e[i:i + step], w[i:i + step])
    return m.centred()


@pytest.mark.parametrize('eps', [0.3, 10.0, 100.0])
def test_ridge_equals_direct_weighted_least_squares(eps):
    """min sum w |E - D a - d|^2 / sum w + lambda |D|^2, solved directly as an augmented system with free intercept."""
    a, e, w = data()
    D, d = O.ridge(moments(a, e, w), eps)
    kappa, W = a.shape[1], w.sum()
    ma = (w @ a) / W
    lam = eps * float((w[:, None] * (a - ma) ** 2).sum() / W) / kappa
    X = torch.cat([a, torch.ones(len(a), 1, dtype=torch.float64)], 1) * (w / W).sqrt()[:, None]
    reg = torch.cat([math.sqrt(lam) * torch.eye(kappa, dtype=torch.float64), torch.zeros(kappa, 1, dtype=torch.float64)], 1)
    Y = torch.cat([e * (w / W).sqrt()[:, None], torch.zeros(kappa, e.shape[1], dtype=torch.float64)])
    direct = torch.linalg.lstsq(torch.cat([X, reg]), Y).solution
    assert torch.allclose(D, direct[:kappa].T, atol=1e-9) and torch.allclose(d, direct[kappa], atol=1e-9)


def test_infinite_eps_is_bias_only():
    a, e, w = data()
    D, d = O.ridge(moments(a, e, w), math.inf)
    assert not D.any() and torch.allclose(d, (w @ e) / w.sum(), atol=1e-12)
    W0, b0, g = torch.randn(5, 12), torch.randn(5), torch.tensor([1e-3, -.2, .5, 2., 1.])
    W, b = O.to_weights(D, d, g, W0, b0)
    assert torch.equal(W, W0) and torch.allclose(b.double(), b0.double() + d / g.double(), rtol=1e-6)


def test_held_error_equals_the_token_sum_and_gamma_units():
    a, e, w = data()
    D, d = O.ridge(moments(a[:200], e[:200], w[:200]), 3.0)
    ah, eh, wh = a[200:], e[200:], w[200:]
    direct = float((wh[:, None] * (eh - ah @ D.T - d) ** 2).sum() / wh.sum())
    assert O.held_error(moments(ah, eh, wh), D, d) == pytest.approx(direct, rel=1e-10)
    # solving for r = E / gamma and weighting the error by gamma^2 is the same problem
    g = torch.tensor([1e-3, -.2, .5, 2., 1.], dtype=torch.float64)
    Dr, dr = O.ridge(moments(a[:200], e[:200] / g, w[:200]), 3.0)
    assert torch.allclose(Dr * g[:, None], D, atol=1e-10) and torch.allclose(dr * g, d, atol=1e-10)


def test_eps_ties_go_to_the_larger_and_grid_is_registered():
    assert O.choose_eps({0.3: 2.0, 1.0: 1.0, 10.0: 1.0, math.inf: 1.5}) == 10.0
    assert O.choose_eps({e: 1.0 for e in L.EPS_GRID}) == math.inf
    assert L.EPS_GRID == (0.3, 1.0, 3.0, 10.0, 30.0, 100.0, math.inf) and L.REFIT_BLOCKS == tuple(range(5, 19))


def test_token_weights():
    w = O.token_weights(7)
    assert w[0] == 50 and (w[1:] == 1).all()


def test_zero_gamma_is_refused():
    with pytest.raises(L.CheckFailed):
        O.to_weights(torch.zeros(2, 3).double(), torch.zeros(2).double(), torch.tensor([0., 1.]), torch.zeros(2, 3), torch.zeros(2))


# --- a whole refit on toy models, with the frame source replaced
class Attn(torch.nn.Module):
    def __init__(s, d):
        super().__init__()
        s.q = torch.nn.Linear(d, d)

    def forward(s, x):
        return torch.tanh(s.q(x))


class Scale(torch.nn.Module):
    def __init__(s, d, v):
        super().__init__()
        s.gamma = torch.nn.Parameter(torch.full((d,), v))

    def forward(s, x):
        return x * s.gamma


class Blk(torch.nn.Module):
    def __init__(s, d, k):
        super().__init__()
        from research_reset.vodepth import tying as T
        s.norm1, s.norm2 = torch.nn.LayerNorm(d), torch.nn.LayerNorm(d)
        s.attn, s.ls1, s.ls2 = Attn(d), Scale(d, .5), Scale(d, .25)
        s.mlp = torch.nn.Module()
        s.mlp = T.ComposedMLP.__new__(T.ComposedMLP)
        torch.nn.Module.__init__(s.mlp)
        s.mlp.fc1, s.mlp.act, s.mlp.drop = torch.nn.Linear(d, k), torch.nn.GELU(), torch.nn.Identity()
        s.mlp.fc2 = T.TiedLinear.__new__(T.TiedLinear)
        torch.nn.Module.__init__(s.mlp.fc2)
        s.mlp.fc2.rank = 0
        s.mlp.fc2.shared_weight = torch.nn.Parameter(torch.randn(d, k) * .3)
        s.mlp.fc2.bias = torch.nn.Parameter(torch.randn(d) * .1)
        s.mlp.fc2.forward = lambda x, f=s.mlp.fc2: torch.nn.functional.linear(x, f.shared_weight, f.bias)
        s.mlp.forward = lambda x, m=s.mlp: m.drop(m.fc2(m.drop(m.act(m.fc1(x)))))

    def forward(s, x):
        x = x + s.ls1(s.attn(s.norm1(x)))
        return x + s.ls2(s.mlp(s.norm2(x)))


def toy(seed, n=3, d=6, k=9):
    torch.manual_seed(seed)
    bb = torch.nn.Module()
    bb.blocks = torch.nn.ModuleList(Blk(d, k) for _ in range(n))
    return bb.requires_grad_(False)


@pytest.fixture
def toy_refit(monkeypatch):
    from research_reset.vodepth import harness as HA
    seen = []

    def tokens(teacher, f):
        seen.append(f['id'])
        return torch.randn(1, 40, 6, generator=torch.Generator().manual_seed(f['seed']))
    monkeypatch.setattr(O, 'tokens_in', tokens)
    monkeypatch.setattr(O, 'verify_walk', lambda *a: None)
    monkeypatch.setattr(HA, 'teacher_backbone', lambda t: t)

    def run(frames, inner, blocks=(1, 2)):
        t, s = toy(1), toy(2)
        return s, O.refit(t, s, frames, inner, lambda *a, **k: None, blocks), seen
    return run


def toy_frames(n=9):
    f = [dict(id=f'f{i}', family='x', group=f'g{i // 1}', seed=i) for i in range(n)]
    return f, {r['id']: i % 3 for i, r in enumerate(f)}


def test_refit_is_deterministic_and_touches_only_fc2(toy_refit):
    frames, inner = toy_frames()
    a, ra, seen = toy_refit(frames, inner)
    b, rb, _ = toy_refit(frames, inner)
    start, changed = toy(2).state_dict(), set()
    for k, v in a.state_dict().items():
        assert torch.equal(v, b.state_dict()[k])
        if not torch.equal(v, start[k]):
            changed.add(k)
    assert changed == {f'blocks.{k}.mlp.fc2.{n}' for k in (1, 2) for n in ('shared_weight', 'bias')}
    assert set(seen) == {f['id'] for f in frames} == set(ra['fit_ids'])
    for r in ra['table']:
        assert float(r['held_out'][str(r['eps'])]) == min(r['held_out'].values())


def test_refit_first_block_equals_direct_solution(toy_refit):
    """Block 1 (the first refitted one) against a direct computation of T = m_t + (y_t - y_s) / gamma."""
    frames, inner = toy_frames()
    s, rec, _ = toy_refit(frames, inner, (1,))
    t, s0, A, R, W = toy(1), toy(2), [], [], []
    for f in frames:
        x = torch.randn(1, 40, 6, generator=torch.Generator().manual_seed(f['seed']))
        ht, hs = t.blocks[0](x), s0.blocks[0](x)
        bt, bs = t.blocks[1], s0.blocks[1]
        yt, ys = ht + bt.ls1(bt.attn(bt.norm1(ht))), hs + bs.ls1(bs.attn(bs.norm1(hs)))
        a = bs.mlp.act(bs.mlp.fc1(bs.norm2(ys)))
        T = bt.mlp(bt.norm2(yt)) + (yt - ys) / bs.ls2.gamma
        A.append(a[0].double()), R.append((T - bs.mlp.fc2(a))[0].double()), W.append(O.token_weights(40))
    a, r, w = torch.cat(A), torch.cat(R), torch.cat(W)
    eps = rec['table'][0]['eps']
    ma, mr = (w @ a) / w.sum(), (w @ r) / w.sum()
    ac, rc = a - ma, r - mr
    Saa, Sra = (ac.T * w) @ ac / w.sum(), (rc.T * w) @ ac / w.sum()
    D = torch.zeros_like(Sra) if math.isinf(eps) else \
        Sra @ torch.linalg.inv(Saa + eps * Saa.trace() / len(Saa) * torch.eye(len(Saa)).double())
    f0, f1 = s0.blocks[1].mlp.fc2, s.blocks[1].mlp.fc2
    assert torch.allclose(f1.shared_weight.double(), f0.shared_weight.double() + D, atol=1e-5)
    assert torch.allclose(f1.bias.double(), f0.bias.double() + mr - D @ ma, atol=1e-5)


def test_refit_refuses_a_group_split_over_inner_folds(toy_refit):
    frames, inner = toy_frames()
    frames[1]['group'] = frames[0]['group']
    with pytest.raises(L.CheckFailed, match='split over inner folds'):
        toy_refit(frames, inner)
    with pytest.raises(L.CheckFailed, match='cover'):
        toy_refit(toy_frames()[0], {**inner, 'other': 0})


# ---------------------------------------------------------------------------------------------- folds and leakage
def synthetic_frames():
    return [dict(id=f'{f}-{g}-{i}', family=f, group=f'g{g}', bucket=3, path='') for f in L.FAMILIES for g in range(11)
            for i in range(4)]


@pytest.mark.parametrize('real', [False, pytest.param(True, marks=has_data)])
def test_folds_are_group_disjoint_stratified_and_stable(real):
    frames = L.split_frames(P)[0] if real else synthetic_frames()
    doc = L.make_folds(frames)
    assert doc == L.make_folds(list(reversed(frames))) or json.dumps(doc, sort_keys=True) == json.dumps(
        L.make_folds(list(reversed(frames))), sort_keys=True)
    L.check_folds(doc, frames)
    seen = []
    for tag in ('0', '1', '2'):
        fit, held, inner = L.fold_sets(doc, frames, tag)
        gf, gh = ({(f['family'], f['group']) for f in v} for v in (fit, held))
        assert not gf & gh and len(gf) + len(gh) == 33 and len(fit) + len(held) == 132
        assert sorted(sum(g[0] == fam for g in gh) for fam in L.FAMILIES) == [{'0': 4, '1': 4, '2': 3}[tag]] * 3
        for fam in L.FAMILIES:                              # inner folds: whole groups, every family in every fold
            per = {j: {f['group'] for f in fit if f['family'] == fam and inner[f['id']] == j} for j in range(3)}
            assert all(per.values()) and sum(map(len, per.values())) == len(set().union(*per.values()))
        seen += [f['id'] for f in held]
    assert sorted(seen) == sorted(f['id'] for f in frames)
    fit, held, _ = L.fold_sets(doc, frames, 'final')
    assert len(fit) == 132 and held == []


def test_fold_assignment_follows_the_registered_hash():
    groups = {('Taskonomy', f'g{i}') for i in range(11)}
    order = sorted(groups, key=lambda g: L.sha256_text(f'vod-e035-fold:{g[0]}:{g[1]}'))
    assert L.round_robin(groups, 'vod-e035-fold', 3) == {g: i % 3 for i, g in enumerate(order)}


@has_data
def test_no_dev_frame_can_enter_a_fitting_set():
    train, dev_ids, dev_groups = L.split_frames(P)
    assert len(dev_ids) == L.N_DEV and not dev_ids & {f['id'] for f in train}
    assert not dev_groups & {(f['family'], f['group']) for f in train}
    doc = L.make_folds(train)
    for tag in ('0', '1', '2', 'final'):
        fit, held, inner = L.fold_sets(doc, train, tag)
        assert not dev_ids & ({f['id'] for f in fit + held} | set(inner))
    with pytest.raises(L.CheckFailed):
        L.require_train([dict(train[0], id=next(iter(dev_ids)))], dev_ids, dev_groups)
    fam, grp = next(iter(dev_groups))
    with pytest.raises(L.CheckFailed):
        L.require_train([dict(train[0], family=fam, group=grp)], dev_ids, dev_groups)
    with pytest.raises(L.CheckFailed):
        L.require_train([dict(train[0], bucket=85)], dev_ids, dev_groups)
    with pytest.raises(L.CheckFailed):                      # a fold file that names a dev frame
        L.check_folds(dict(doc, frames={**doc['frames'], next(iter(dev_ids)): 'x/y'}), train)


def test_labels_and_dev_stay_closed_without_a_decision(tmp_path, monkeypatch):
    monkeypatch.setenv('E035_SMOKE_DIR', str(tmp_path))
    Q = L.Paths(REPO, True)
    for stage in (S.stage_reads, S.stage_trainread, S.stage_verdicts):
        with pytest.raises(L.Hold, match='gate decision'):
            stage(Q)
    L.write_json(Q.decision, dict(smoke=False, inputs={}))
    with pytest.raises(L.CheckFailed, match='another kind of run'):
        S.stage_reads(Q)


def test_smoke_outputs_are_separate_and_registered_runs_need_the_installed_folder(monkeypatch, tmp_path):
    monkeypatch.setenv('E035_SMOKE_DIR', str(tmp_path))
    Q, R = L.Paths(REPO, True), L.Paths(REPO, False)
    names = ('logs', 'folds', 'knockin', 'sw', 'gate', 'reads', 'trainread', 'analysis', 'preds', 'export')
    assert all('SMOKE_NOT_REGISTERED' in str(getattr(Q, n)) and REPO not in getattr(Q, n).parents for n in names)
    assert all('SMOKE' not in str(getattr(R, n)) for n in names)
    if HERE != R.logs.resolve():
        assert S.main(4, 'stages_e035.py', 'identity', '--repo', str(REPO)) == L.EXIT_HOLD
        r = subprocess.run(['bash', str(HERE / 'run_e035.sh'), '--repo', str(REPO)], capture_output=True, text=True)
        assert r.returncode == 12 and 'installed folder' in r.stdout


# ---------------------------------------------------------------------------------------------- reallocation
@pytest.fixture(scope='module')
def tab():
    if not P.spectra.is_file():
        pytest.skip('campaign files absent')
    return SW.load_tables(P)


def test_unit_weights_reproduce_h0_digests(tab):
    r = SW.regression(tab)
    assert r['mlp_plan_digest'].startswith('4236ae27') and r['rank_map_digest'].startswith('1d9abaa5')
    assert r['planned_trunk_net'] == L.H0_BACKBONE_PARAMS


def test_common_factor_on_all_weights_changes_nothing(tab):
    r = SW.solve(tab, {k: 7.5 for k in SW.UNIT}, False, L.BUDGET)
    assert (r['mlp_plan_digest'], r['rank_map_digest']) == (L.MLP_PLAN_DIGEST, L.RANK_MAP_DIGEST)


@pytest.mark.parametrize('seed', range(4))
def test_constraints_hold_under_extreme_weights(tab, seed):
    w = dict(zip(SW.UNIT, np.random.default_rng(seed).lognormal(0, 3, len(SW.UNIT))))
    r = SW.solve(tab, w, True, L.BUDGET - 1536)
    assert r['planned_trunk_net'] <= L.H0_BACKBONE_PARAMS and r['e035']['surrogate_change'] <= 1e-12
    for it in r['e035']['items']:
        assert it['rho'] <= 2 * it['rho_h0'] + 1e-15
        if it['matrix'] == 'mlp':
            assert it['choice']['fc2'] == 'untie'
        elif it['pair'] in ('1-2', '3-4'):
            assert it['choice'] == 'untie' or it['choice'] >= it['h0'] / 2
    pairs = r['rank_map']['pairs']
    assert pairs['17-18']['qkv'] == pairs['17-18']['proj'] == 'untie'
    assert set(r['mlp_plan']['pairs'] if 'pairs' in r['mlp_plan'] else r['mlp_plan']) >= set(L.PAIRS[2:])


def test_weights_are_the_registered_ratio():
    rows = [dict(family=f, variant=v, var=x) for f, s in zip(L.FAMILIES, (1., 2., 4.))
            for v, x in (('all', 10 * s), ('all', 30 * s), ('attn1-2', 5 * s), ('attn1-2', 5 * s), ('mlp1-2', 2 * s * s))]
    w = SW.weights_from_rows(rows, {('attn', '1-2'): .5, ('mlp', '1-2'): .1})
    assert w[('attn', '1-2')] == pytest.approx((5 / 20) / .5)
    assert w[('mlp', '1-2')] == pytest.approx(np.mean([2 / 20, 4 / 20, 8 / 20]) / .1)


def test_variants_are_the_registered_23():
    v = M.variants()
    assert len(v) == 23 and v['none'] == (frozenset(), frozenset()) and v['mlp5-6'] == (frozenset(), frozenset({5, 6}))
    assert v['attn17-18'] == (frozenset({17, 18}), frozenset()) and v['b0'] == (frozenset({0}), frozenset({0}))
    assert v['all'][0] == v['all'][1] == v['allattn'][0] == v['allmlp'][1] == frozenset(range(24))


# ---------------------------------------------------------------------------------------------- statistics
def gate_rows(scale, seed=0, dls=0.0, noise=.2):
    r = np.random.default_rng(seed)
    base = {f['id']: float(r.lognormal(3, .5)) for f in synthetic_frames()}
    s = np.random.default_rng(seed + 1)
    return [dict(id=f['id'], family=f['family'], group=f['group'], dls=dls,
                 var=base[f['id']] * scale[f['family']] * float(s.lognormal(0, noise))) for f in synthetic_frames()]


def same(x):
    return {f: x for f in L.FAMILIES}


def test_g35a_point_is_the_mean_log_ratio_of_family_means():
    a, h = gate_rows(same(.7)), gate_rows(same(1.), noise=0.)
    res = ST.g35a(a, h, 200)
    m = lambda rows, f: np.mean([r['var'] for r in rows if r['family'] == f])
    want = 100 * np.mean([np.log(m(a, f) / m(h, f)) for f in L.FAMILIES])
    assert res['pooled']['point'] == pytest.approx(want) and res['passed']
    assert res['pooled'] == ST.g35a(a, h, 200)['pooled']            # deterministic


@pytest.mark.parametrize('scale, failing', [
    (same(.9), {'point'}),
    (dict(ARKitScenes=1.05, Argoverse2=.5, Taskonomy=.5), {'arkitscenes'}),
    (dict(ARKitScenes=.4, Argoverse2=.4, Taskonomy=1.2), {'no_family_above'}),
    (same(1.3), {'point', 'upper', 'arkitscenes', 'no_family_above'})])
def test_g35a_each_condition_can_fail(scale, failing):
    res = ST.g35a(gate_rows(scale, noise=0.), gate_rows(same(1.), noise=0.), 300)
    assert not res['passed'] and {k for k, v in res['checks'].items() if not v} == failing


def test_g35a_needs_a_bound_and_the_same_frames():
    one = [r for r in gate_rows(same(.5)) if r['group'] == 'g0']
    h = [r for r in gate_rows(same(1.)) if r['group'] == 'g0']
    assert not ST.g35a(one, h, 100)['checks']['upper']              # one group per family: no bootstrap, no pass
    with pytest.raises(L.CheckFailed):
        ST.g35a(gate_rows(same(.5))[1:], gate_rows(same(1.)), 100)
    with pytest.raises(L.CheckFailed):
        ST.g35a(one + one[:1], h, 100)


def test_g35b_tolerance():
    h = gate_rows(same(1.), dls=2.0)
    ok, bad = ST.g35b(gate_rows(same(1.), dls=2.25), h), ST.g35b(gate_rows(same(1.), dls=2.35), h)
    assert ok['passed'] and not bad['passed']
    rows = [dict(family=f, dls=d) for f, v in zip(L.FAMILIES, ((3, -3), (1, 1), (0, 0))) for d in v]
    s = ST.scale_error(rows)
    assert s['rms'] == pytest.approx(math.sqrt((9 + 1 + 0) / 3)) and s['abs_mean'] == pytest.approx(1 / 3)


def test_admission():
    assert ST.admission(dict(P=True, A=False)) == dict(primary='P', descriptive=['A', 'W'])
    assert ST.admission(dict(P=False, A=True)) == dict(primary='A', descriptive=['W'])
    assert ST.admission(dict(P=False, A=False)) == dict(primary=None, descriptive=[])


def test_verdict_and_use_rules():
    b = lambda p, l, u: dict(point=p, lb95=l, ub95=u)
    good, meh, bad = b(-1, -2, -.1), b(-1, -2, .5), b(1, .1, 2)
    assert [ST.superiority(x) for x in (good, meh, bad)] == ['supported', 'inconclusive', 'refuted']
    assert ST.superiority(dict(point=-5.)) == 'not estimable' and ST.superiority(b(-1, math.nan, math.nan)) == 'not estimable'
    use = lambda *a: ST.use_rule(*a)['new_lead_candidate']
    assert use(good, meh, 1.5, 3.0, True) and use(meh, good, 0, 0, True)
    assert not use(meh, meh, 0, 0, True) and not use(bad, good, 0, 0, True)
    assert not use(good, good, 1.51, 0, True) and not use(good, good, 0, 3.01, True) and not use(good, good, 0, 0, False)
    assert ST.null_reading(-.3) and ST.null_reading(.2) and not ST.null_reading(-.31)


def test_pair_scoring_uses_one_common_mask():
    gt = np.full((20, 20), 2.0)
    gt[0, 0] = np.nan
    a, b = np.full((20, 20), 4.0), np.full((20, 20), 2.2)
    va, vb = np.ones((20, 20), bool), np.ones((20, 20), bool)
    va[1, :5], vb[2, :7] = False, False
    n, m = S.score_pair(gt, dict(arm=(a, va), h0=(b, vb)))
    assert n == 400 - 1 - 5 - 7
    assert m['arm']['raw_absrel'] == pytest.approx(1.0) and m['h0']['raw_absrel'] == pytest.approx(.1)
    assert m['arm']['oracle_absrel'] == pytest.approx(0, abs=1e-12)
    assert S.score_pair(np.full((5, 5), np.nan), {})[1] is None


# ---------------------------------------------------------------------------------------------- records and limits
def test_guard_limits():
    assert L.guard_reason(50, 100, 100, 10) is None
    assert 'free memory' in L.guard_reason(19, 0, 0, 0) and 'swap' in L.guard_reason(50, 869, 100, 0)
    assert 'footprint' in L.guard_reason(50, 0, 0, 25_000_000_001)


def test_code_event_and_stage_inputs(tmp_path):
    ev, shas = tmp_path / 'events.jsonl', dict(a='1')
    assert L.code_event_status(ev, shas) == 'absent'
    ev.write_text(json.dumps(dict(experiment='VOD-E035', driver_sha256=dict(a='0'))) + '\n')
    assert L.code_event_status(ev, shas) == 'mismatch'
    with ev.open('a') as fh:
        fh.write(json.dumps(dict(experiment='VOD-E035', driver_sha256=shas)) + '\nnot json\n')
    assert L.code_event_status(ev, shas) == 'match'
    L.stage_inputs(tmp_path / 'i.json', dict(x=1))
    L.stage_inputs(tmp_path / 'i.json', dict(x=1))
    with pytest.raises(L.Hold):
        L.stage_inputs(tmp_path / 'i.json', dict(x=2))


def test_prediction_round_trip(tmp_path):
    r = dict(depth=np.random.default_rng(0).random((7, 9)), valid=np.random.default_rng(1).random((7, 9)) > .5, focal=.8,
             log_scale=.1)
    sha = M.save_prediction(tmp_path / 'p.npz', r)
    d, v = M.load_prediction(tmp_path / 'p.npz')
    assert sha == L.sha256_file(tmp_path / 'p.npz') and np.array_equal(v, r['valid']) and np.allclose(d, r['depth'], atol=1e-7)


def test_code_identity_is_the_registered_one():
    assert L.assert_identity() == L.IDENTITY
    assert not any('missing' == v for v in L.driver_shas().values())


# ---------------------------------------------------------------------------------------------- resume, watch, done records
class Stop(Exception):
    pass


def test_interrupted_refit_resumes_to_the_same_model(toy_refit, tmp_path, monkeypatch):
    frames, inner = toy_frames()
    want, rec, _ = toy_refit(frames, inner)
    from research_reset.vodepth import harness as HA
    monkeypatch.setattr(HA, 'teacher_backbone', lambda t: t)
    store = L.Store(tmp_path / 's', dict(x=1))

    def guard(label, **k):
        if label == 'O3 block 1':                       # a memory stop right after the first refitted block
            raise Stop
    with pytest.raises(Stop):
        O.refit(toy(1), toy(2), frames, inner, guard, (1, 2), store=store, name='P')
    assert sorted(p.name for p in store.dir.iterdir()) == ['P_b01.json', 'P_b01.pt']
    got = toy(2)
    r = O.refit(toy(1), got, frames, inner, lambda *a, **k: None, (1, 2), store=store, name='P')
    assert r['replayed_blocks'] == [1] and rec['replayed_blocks'] == []
    assert all(torch.equal(v, got.state_dict()[k]) for k, v in want.state_dict().items())
    assert [(t['eps'], t['held_out']) for t in r['table']] == [(t['eps'], t['held_out']) for t in rec['table']]
    store.clear('P_')
    assert not store.dir.exists()


def test_resume_files_of_other_inputs_or_damaged_ones_are_ignored(tmp_path):
    s = L.Store(tmp_path / 's', dict(core='a'))
    assert s.save('m', dict(t=torch.ones(3), j='{}'), 12) and torch.equal(s.load('m')['t'], torch.ones(3))
    assert L.Store(tmp_path / 's', dict(core='b')).load('m') is None and s.load('other') is None
    with open(s.dir / 'm.pt', 'ab') as fh:
        fh.write(b'x')
    assert s.load('m') is None

    class Full:
        def room_for(self, size):
            return False
    assert not L.Store(tmp_path / 't', {}, Full()).save('m', {}, 1) and not (tmp_path / 't').exists()


@pytest.mark.parametrize('swallow', [False, True])
def test_watch_stops_a_long_call_and_is_quiet_otherwise(monkeypatch, swallow):
    import signal
    import time
    g = object.__new__(L.Guard)
    g.swap0, old = 100.0, signal.getsignal(signal.SIGUSR1)
    monkeypatch.setattr(L, 'mac_memory', lambda: (100.0 + 768, 50))
    with g.watch('build', every=.01):
        time.sleep(.1)
    monkeypatch.setattr(L, 'mac_memory', lambda: (100.0 + 769, 50))
    t = time.time()
    with pytest.raises(L.GuardStop, match='build: swap grew 769 MiB'):
        with g.watch('build', every=.01):
            try:
                time.sleep(20)
            except L.GuardStop:
                if swallow:                             # a callee that turns every exception into its own
                    raise RuntimeError('frames failed to load')
                raise
    assert time.time() - t < 5 and signal.getsignal(signal.SIGUSR1) == old


def test_headroom_is_checked_before_a_build(monkeypatch):
    g = object.__new__(L.Guard)
    monkeypatch.setattr(L.subprocess, 'check_output', lambda *a, **k: '34359738368')
    monkeypatch.setattr(L, 'mac_memory', lambda: (0.0, 60))
    g.headroom('b', L.BUILD_BYTES)
    monkeypatch.setattr(L, 'mac_memory', lambda: (0.0, 43))
    with pytest.raises(L.GuardStop, match='not enough'):
        g.headroom('b', L.BUILD_BYTES)
    # a restarted stage must pass this check: the teacher and libraries took 8 % of memory in the smoke run
    monkeypatch.setattr(L, 'mac_memory', lambda: (0.0, L.RESTART_FREE_PCT - 10))
    g.headroom('b', L.BUILD_BYTES)
    assert f'"$free" -ge {L.RESTART_FREE_PCT} ' in (HERE / 'run_e035.sh').read_text()


@pytest.fixture
def smoke_paths(tmp_path, monkeypatch):
    monkeypatch.setenv('E035_SMOKE_DIR', str(tmp_path / 'out'))
    return L.Paths(REPO, True)


OTHER = dict(L.core_shas(), **{'e035model.py': '0' * 64})


@has_data
def test_done_record_is_bound_to_code_inputs_and_outputs(smoke_paths, monkeypatch):
    Q = smoke_paths
    assert not S.is_done(Q, 'folds')
    assert S.main(5, 'stages_e035.py', 'folds', '--repo', str(REPO), '--smoke') == 0 and S.is_done(Q, 'folds')
    check = lambda s: S.main(6, 'stages_e035.py', 'check', s, '--repo', str(REPO), '--smoke')
    assert check('folds') == L.EXIT_OK and check('sw') == L.EXIT_NOT_DONE
    with monkeypatch.context() as m:                    # the driver was edited after the stage
        m.setattr(L, 'core_shas', lambda *a: OTHER)
        with pytest.raises(L.Hold, match='other driver code'):
            S.is_done(Q, 'folds')
        assert check('folds') == L.EXIT_HOLD
        assert S.main(5, 'stages_e035.py', 'knockin', '--repo', str(REPO), '--smoke') == L.EXIT_HOLD
        m.setattr(L, 'accepted_cores', lambda P: {L.core_id(d) for d in (OTHER, S.L.read_json(S.done_file(Q, 'folds'))['core'])})
        assert S.is_done(Q, 'folds')                    # named by the code event
    text = Q.folds.read_text()
    Q.folds.write_text(text + ' ')
    with pytest.raises(L.Hold, match='changed'):
        S.is_done(Q, 'folds')
    Q.folds.unlink()
    with pytest.raises(L.Hold, match='missing'):
        S.is_done(Q, 'folds')
    assert S.main(5, 'stages_e035.py', 'gate', '--repo', str(REPO), '--smoke') == L.EXIT_HOLD


@has_data
def test_gate_refuses_folds_of_another_driver_version(smoke_paths, monkeypatch):
    Q = smoke_paths
    S.stage_folds(Q)
    frames, folds = S.frames_and_folds(Q)
    fit, held, _ = L.fold_sets(folds, frames, '0')
    L.write_json(Q.sw / 'sw.json', dict(folds={'0': dict(sha256='c')}))
    ids = lambda v: [f['id'] for f in v]

    def write(core, composed='c'):
        L.write_json(Q.gate / 'fold0_inputs.json', dict(core=core, folds_sha256=L.sha256_file(Q.folds),
                                                        composed_sha256=composed))
        for a in ('H0', 'A', 'W', 'P'):
            L.write_json(Q.gate / f'fold0_{a}.json', dict(
                smoke=True, fold=0, arm=a, held=ids(held), fit=ids(fit), backbone_sha256=L.H0_DIGEST,
                record=dict(fit_ids=sorted(ids(fit))) if a == 'A' else dict(refit=dict(fit_ids=sorted(ids(fit)))),
                rows=[dict(id=f['id'], family=f['family'], group=f['group'], var=1. if a == 'H0' else .5, dls=0.) for f in held]))
    write(OTHER)
    with pytest.raises(L.Hold, match='other driver code'):
        S.stage_gate(Q)
    write(L.core_shas(), composed='another')
    with pytest.raises(L.CheckFailed, match='another allocation'):
        S.stage_gate(Q)
    assert not Q.decision.exists()
    write(L.core_shas())
    assert S.stage_gate(Q) == 0
    d = S.decision(Q)
    assert d['code']['core'] == L.core_shas() and d['code']['folds'] == {'fold0': L.core_id(L.core_shas())}
    assert 'fold0_inputs.json' in d['inputs'] and L.STATS_NOTE in d['note']
    monkeypatch.setattr(L, 'core_shas', lambda *a: OTHER)
    with pytest.raises(L.Hold, match='other driver code'):
        S.decision(Q)


def test_older_code_counts_only_when_the_matching_event_accepts_it(tmp_path, monkeypatch):
    class R:
        smoke, events = False, tmp_path / 'e.jsonl'
    now, old = L.core_id(L.core_shas()), L.core_id(OTHER)
    assert L.accepted_cores(R) == {now}
    ev = dict(experiment='VOD-E035', driver_sha256=L.driver_shas(), accept_core_ids=[old])
    R.events.write_text(json.dumps(ev) + '\n')
    assert L.accepted_cores(R) == {now, old}
    R.events.write_text(json.dumps(dict(ev, driver_sha256={})) + '\n')
    assert L.accepted_cores(R) == {now}
    f = tmp_path / 'i.json'
    L.stage_inputs(f, dict(x=1, core=OTHER))
    with pytest.raises(L.Hold):
        L.stage_inputs(f, dict(x=1, core=L.core_shas()), {now})
    L.stage_inputs(f, dict(x=1, core=L.core_shas()), {now, old})
    with pytest.raises(L.Hold):
        L.stage_inputs(f, dict(x=2, core=L.core_shas()), {now, old})


def test_code_event_records_the_solve_budget(capsys):
    assert L.main(2, 'e035lib.py', 'code-event') == 0
    j = json.loads(capsys.readouterr().out)
    assert j['solve_budget'] == 37_128_192 == L.BUDGET - (L.TRUNK_CAP - L.H0_BACKBONE_PARAMS)
    assert '37,129,728' in j['note'] and j['driver_sha256'] == L.driver_shas() and j['accept_core_ids'] == []


@has_data
def test_saved_arm_recipe_resolves_tensors_the_package_holds_under_another_name():
    al = L.read_json(P.export_check / 'build.json')['aliases']
    name = 'encoder.backbone.blocks.2.attn.proj.shared_weight'
    assert al[name] != name                             # absent from the package under its own name
    m = dict(all_keys=['a', 'blocks.2.attn.proj.shared_weight'], changed_keys={'a': 'a'},
             package_keys={'blocks.2.attn.proj.shared_weight': al[name]})
    assert M.from_files({al[name]: 7}, {'a': 1}, m) == {'a': 1, 'blocks.2.attn.proj.shared_weight': 7}


def test_missing_or_damaged_primary_is_noticed(smoke_paths):
    Q = smoke_paths
    Q.export.mkdir(parents=True)
    for n in ('tensors.pt', 'map.json'):
        (Q.export / n).write_text(n)
    saved = dict(tensors_sha256=L.sha256_text('tensors.pt'), map_sha256=L.sha256_text('map.json'))
    assert M.saved_arm_ok(Q, saved)
    (Q.export / 'map.json').write_text('x')
    assert not M.saved_arm_ok(Q, saved)
    (Q.export / 'map.json').write_text('map.json')
    (Q.export / 'tensors.pt').unlink()
    assert not M.saved_arm_ok(Q, saved)


# ---------------------------------------------------------------------------------------------- run_e035.sh with stub tools
FAKE_PY = r'''#!/bin/bash
# stub interpreter: "... stages_e035.py STAGE" runs the next line "RC MESSAGE" of $CTL/STAGE (none: success)
while [ "${1##*/}" != stages_e035.py ]; do shift; done; shift
if [ "$1" = check ]; then [ -f "$CTL/done_$2" ] && exit 0; exit 6; fi
echo "$1 swap0=$E035_SWAP0_MIB" >>"$CTL/ran"
line="$(head -n 1 "$CTL/$1" 2>/dev/null)"; [ -f "$CTL/$1" ] && sed -i '' 1d "$CTL/$1"
[ -z "$line" ] && { touch "$CTL/done_$1"; exit 0; }
rc="${line%% *}"; [ "$rc" = kill ] && kill -9 $$
echo "${line#* }"; exit "$rc"
'''
TOOLS = dict(ps='[ "$1" = -axo ] && { cat "$CTL/ps"; exit 0; }; exec /bin/ps "$@"',
             sysctl='echo "total = 9M  used = $(cat "$CTL/swap").00M  free = 1M"', caffeinate='echo "$*" >>"$CTL/awake"',
             memory_pressure='echo "System-wide memory free percentage: $(cat "$CTL/free")%"', pmset='cat "$CTL/power"')


class Runner:
    def __init__(self, tmp):
        self.repo, self.ctl = tmp / 'repo', tmp / 'ctl'
        self.logs = self.repo / L.CAMPAIGN_REL / 'experiments' / 'VOD-E035_logs'
        for d in (self.repo / 'research_reset' / 'vodepth', self.logs, self.ctl, tmp / 'bin'):
            d.mkdir(parents=True)
        for n in ('run_e035.sh', 'monitor_e035.sh'):
            (self.logs / n).write_bytes((HERE / n).read_bytes())
        for n, body in {**{k: '#!/bin/bash\n' + v + '\n' for k, v in TOOLS.items()}, 'fakepy': FAKE_PY}.items():
            (tmp / 'bin' / n).write_text(body)
            (tmp / 'bin' / n).chmod(0o755)
        self.set(ps='', swap='100', free='80', power="Now drawing from 'AC Power'")
        self.env = dict(os.environ, PATH=f'{tmp / "bin"}:{os.environ["PATH"]}', CTL=str(self.ctl), E035_WAIT_POLL='0.05',
                        E035_PYTHON=str(tmp / 'bin' / 'fakepy'), E035_REPO=str(self.repo), E035_WAIT_MAX='3')

    def set(self, **files):
        for n, v in files.items():
            (self.ctl / n).write_text(v)

    def __call__(self, *args):
        return subprocess.run(['bash', str(self.logs / 'run_e035.sh'), *args], env=self.env, capture_output=True, text=True,
                              timeout=100)

    def status(self):
        return json.loads((self.logs / 'status.json').read_text())

    def ran(self):
        f = self.ctl / 'ran'
        return [x.split()[0] for x in f.read_text().splitlines()] if f.is_file() else []

    def monitor(self):
        return subprocess.run(['bash', str(self.logs / 'monitor_e035.sh')], env=self.env, capture_output=True, text=True).stdout


@pytest.fixture
def runner(tmp_path):
    return Runner(tmp_path)


def test_runner_finishes_resumes_and_leaves_no_pid(runner):
    r = runner()
    assert r.returncode == 0 and runner.ran() == list(S.STAGES) and runner.status()['state'] == 'done'
    assert not (runner.logs / 'driver.pid').exists() and '-i -w' in (runner.ctl / 'awake').read_text()
    assert runner().returncode == 0 and runner.ran() == [*S.STAGES, 'identity']         # the rest is checked and skipped


def test_runner_restarts_after_memory_recovers_with_a_new_baseline(runner):
    runner.set(fold0='4 [x] STOPPED by the memory guard: one\n4 [x] STOPPED by the memory guard: two\n')
    r = runner()
    assert r.returncode == 0 and runner.ran().count('fold0') == 3 and 'restart 2 of 5' in r.stdout
    runner.set(done_x='', swap='500')
    (runner.ctl / 'done_gate').unlink()
    runner.set(gate='4 STOPPED g\n', ran='')
    assert runner().returncode == 0
    assert (runner.ctl / 'ran').read_text().split('\n')[1] == 'gate swap0=500'


def test_runner_restarts_are_bounded_and_need_recovered_memory(runner):
    runner.env['E035_GUARD_RETRIES'] = '2'
    runner.set(fold0='4 STOPPED again\n' * 9)
    r = runner()
    assert r.returncode == 13 and runner.ran().count('fold0') == 3 and '2 restarts used' in runner.status()['message']
    runner.env['E035_WAIT_MAX'] = '1'
    runner.set(free='40')
    r = runner()
    assert r.returncode == 13 and runner.ran().count('fold0') == 4 and 'did not recover' in runner.status()['message']


def test_runner_does_not_retry_a_disk_stop_hold_or_failure(runner):
    for rc, want, state in ((5, 13, 'stopped'), (3, 12, 'hold'), (1, 10, 'failed')):
        runner.set(ran='', knockin=f'{rc} FAIL or STOPPED {rc}\n')
        assert runner().returncode == want and runner.ran().count('knockin') == 1
        assert runner.status()['state'] == state and 'fold0' not in runner.ran()


def test_runner_never_reports_the_reason_of_an_earlier_run(runner):
    (runner.logs / 'fold0.log').write_text('STOPPED by the memory guard: OLD MESSAGE\n')
    runner.set(fold0='kill\n')
    r = runner()
    assert r.returncode == 10 and 'OLD MESSAGE' not in r.stdout + runner.status()['message']
    assert 'rc=137: no message; killed by signal 9' in runner.status()['message']


def test_runner_busy_check_sees_python_jobs_only(runner):
    mac = '/L/Python.app/Contents/MacOS/Python'
    runner.set(ps="  11 /bin/zsh -c cp stages_e035.py x && python -m research_reset.vodepth.heal run\n"
                  f"  12 vim stages_e035.py\n  13 {mac} -m pytest tests/test_e035.py\n")
    assert runner('--until', 'folds').returncode == 0
    for cmd in (f'{mac} -m research_reset.vodepth.heal run', 'python3.9 -W x /a/stages_e035.py fold0', f'{mac} /b/read_e034.py'):
        runner.set(ps=f'  14 {cmd}\n')
        for args in ((), ('--detach',)):
            r = runner(*args)
            assert r.returncode == 11 and 'another vodepth job' in r.stdout and 'detached driver' not in r.stdout


def test_detach_reports_what_really_happened(runner):
    runner.set(identity='3 HOLD: code event absent\n')
    r = runner('--detach')
    assert r.returncode == 12 and 'code event absent' in r.stdout and 'survives' not in r.stdout
    assert runner.ran() == ['identity']                                                 # nothing was started
    (runner.ctl / 'done_identity').unlink(missing_ok=True)
    runner.set(identity='\n3 HOLD: changed meanwhile\n')                                 # passes in front, holds detached
    r = runner('--detach')
    assert r.returncode == 11 and 'NOT RUNNING' in r.stdout and 'changed meanwhile' in r.stdout and 'survives' not in r.stdout
    r = runner('--detach')
    assert r.returncode == 0 and 'it survives logout' in r.stdout


def test_reused_process_id_is_not_a_driver(runner):
    (runner.logs / 'driver.pid').write_text(str(os.getpid()))
    assert 'NOT RUNNING' in (runner('--until', 'identity'), (runner.logs / 'driver.pid').write_text(str(os.getpid())),
                             runner.monitor())[2]
    assert runner('--until', 'folds').returncode == 0


def test_battery_power_holds_unless_allowed(runner):
    runner.set(power="Now drawing from 'Battery Power'")
    r = runner()
    assert r.returncode == 12 and 'charger' in r.stdout and runner.ran() == []
    assert runner('--on-battery').returncode == 0


@has_data
@pytest.mark.parametrize('lost', ['nothing', 'tensors.pt', 'map.json'])
def test_reads_resumed_after_the_freeze_writes_a_lost_primary_again(smoke_paths, monkeypatch, lost):
    """stage_reads with stub models: the second call finds final_arms.json and must leave a complete saved primary."""
    from research_reset.vodepth import harness as HA
    Q, saves = smoke_paths, []
    S.stage_folds(Q)
    frames, _ = S.frames_and_folds(Q)
    L.write_json(Q.composed_file('final'), dict(weight_ids=sorted(f['id'] for f in frames)))
    L.write_json(Q.sw / 'sw.json', dict(folds=dict(final=dict(sha256=L.sha256_file(Q.composed_file('final'))))))
    L.write_json(Q.decision, dict(smoke=True, inputs={}, code=dict(core=L.core_shas()), admission=dict(primary='P', descriptive=[])))

    def save(P_, teacher, bb, h0_state, meta, guard):
        saves.append(1)
        for n in ('tensors.pt', 'map.json'):
            Q.export.mkdir(parents=True, exist_ok=True)
            (Q.export / n).write_text(n)
        return dict(tensors_sha256=L.sha256_text('tensors.pt'), map_sha256=L.sha256_text('map.json'))
    model = object()
    for obj, name, fn in ((M, 'setup', lambda P_: model), (M, 'sw_model', lambda *a: (model, {})), (M, 'load_h0', lambda *a: model),
                          (M, 'state_cpu', lambda b: {}), (M, 'save_arm', save), (M, 'teacher_unchanged', lambda t: None),
                          (O, 'refit', lambda *a, **k: {}), (O, 'fc2_state', lambda *a: {}), (HA, 'count_params', lambda b: 1),
                          (HA, 'backbone_digest', lambda b: 'd'), (HA, 'controls', lambda *a, **k: {}),
                          (HA, 'read_backbone', lambda *a, **k: dict(student_sha256='d', status='complete', n_ok=3)),
                          (S, 'synthetic_manifest', lambda *a: Path('unused'))):
        monkeypatch.setattr(obj, name, fn)
    assert S.stage_reads(Q) == 0 and len(saves) == 1
    if lost != 'nothing':
        (Q.export / lost).unlink()
    assert S.stage_reads(Q) == 0 and len(saves) == (1 if lost == 'nothing' else 2)
    frozen = L.read_json(Q.reads / 'final_arms.json')
    assert M.saved_arm_ok(Q, frozen['saved']) and len(frozen.get('saved_again', [])) == len(saves) - 1
