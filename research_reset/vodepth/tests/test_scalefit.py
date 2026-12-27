"""VOD-E028 scale-path refit / VOD-E029 compose (research_reset/vodepth/scalefit.py; VOD-PREREG Amendment 26 sections 7-8)
on a tiny synthetic MoGe-2 teacher.

The world is test_headfit's `hw` (test_e017_contract's tiny cohort: 8 train frames in 4 groups, 12 dev_select frames with
intrinsics; faked weight loading; teacher_eval dumps and memory readings inside tmp_path; assets off) with scalefit's
assets switched off too. The harness contract (load_teacher, read_model, controls, eval, analyze) is the real one. CPU
only, no real weights, no download.
Run: source /Users/Shared/Code/Globals/globalEnv/bin/activate && python -m pytest
     research_reset/vodepth/tests/test_scalefit.py -q
"""
import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_headfit as THF  # noqa: E402  (the tiny world, plan / headfit helpers, GT spy; no tests imported)
from test_headfit import hw  # noqa: E402,F401  (fixture)
from research_reset.vodepth import harness as HA  # noqa: E402
from research_reset.vodepth import headfit as HF  # noqa: E402
from research_reset.vodepth import heal as H  # noqa: E402
from research_reset.vodepth import p1 as P  # noqa: E402
from research_reset.vodepth import scalefit as SF  # noqa: E402
from research_reset.models import moge_adapter as ma  # noqa: E402

TOK = THF.TOK
SEEDS = THF.SEEDS


@pytest.fixture()
def sw(hw, monkeypatch):  # noqa: F811
    monkeypatch.setattr(SF, 'USE_ASSETS', False)
    return hw


def _sf(w, name, *subjects, extra=(), views=3):
    d = w['exp'] / name
    argv = ['scalefit', 'run', '--exp-dir', str(d), '--manifest', str(w['man']), '--device', 'cpu', '--tokens', str(TOK),
            '--views', str(views), '--min-free-pct', '-1', '--max-swap-growth-mib', '-1', '--min-disk-free-gb', '0',
            '--phi-dev-frames', '3', *[x for s in subjects for x in ('--subject', s)], *extra]
    return SF.main(len(argv), *argv), d


def _analyze(d, *extra):
    argv = ['scalefit', 'analyze', '--exp-dir', str(d), '--draws', '200', *extra]
    rc = SF.main(len(argv), *argv)
    out = d / ('analysis_h28' if '--h28' in extra else 'analysis_h29')
    return rc, json.loads((out / 'summary.json').read_text())


def _csv(path):
    with Path(path).open() as fh:
        return list(csv.DictReader(fh))


def _summary(d):
    return json.loads((d / 'summary.json').read_text())


def _ident(row):
    return json.loads((Path(row) / 'identity.json').read_text())


def _phi(m, cls):
    """scale_head[:-1](cls), written out independently of scalefit (moge's MLP cannot be sliced)."""
    mods = list(m.scale_head)
    x = cls
    for mod in mods[:-1]:
        x = mod(x)
    return x


def _rel_oracle(a, b):
    ra = {(r['id'], r['mode']): r for r in _csv(Path(a) / 'per_image.csv')}
    rb = {(r['id'], r['mode']): r for r in _csv(Path(b) / 'per_image.csv')}
    keys = [k for k in ra if k[1] == 'U' and ra[k]['status'] == 'ok']
    assert keys and {k for k in rb if k[1] == 'U' and rb[k]['status'] == 'ok'} == set(keys)
    return max(abs(float(ra[k]['oracle_absrel']) - float(rb[k]['oracle_absrel'])) / float(rb[k]['oracle_absrel'])
               for k in keys)


# ----------------------------------------------------------------------------------------------------------------------
# The fit (float64 closed forms, LOGO-CV, lambda selection, G28)
# ----------------------------------------------------------------------------------------------------------------------
def _augmented_lstsq(Phi, y, w0, lam):
    """Independent solution of argmin_{w,b} sum (y - b - Phi w)^2 + lam ||w - w0||^2 by stacked least squares."""
    n, h = Phi.shape
    A = np.zeros((n + h, h + 1))
    A[:n, 0] = 1.0
    A[:n, 1:] = Phi
    A[n:, 1:] = np.sqrt(lam) * np.eye(h)
    rhs = np.concatenate([y, np.sqrt(lam) * w0])
    sol = np.linalg.lstsq(A, rhs, rcond=None)[0]
    return sol[1:], float(sol[0])


def _synthetic(seed=0, n_groups=12, per_group=10, h=6, delta=0.0, noise=1.0, group_effect=0.0):
    rng = np.random.default_rng(seed)
    groups = [f'fam/g{g:02d}' for g in range(n_groups) for _ in range(per_group)]
    Phi = rng.normal(size=(len(groups), h)) + 0.5
    w0 = rng.normal(size=h)
    w_true = w0 + delta * rng.normal(size=h)
    ge = {g: group_effect * rng.normal() for g in set(groups)}
    y = 0.3 + Phi @ w_true + noise * rng.normal(size=len(groups)) + np.array([ge[g] for g in groups])
    return Phi, y, groups, w0, w_true


def test_ridge_closed_form_free_bias_and_the_sprb_control():
    """SPR's centred closed form IS the bias-free-penalty ridge (stacked least squares); lam -> 0 is OLS with a free
    bias; lam -> inf keeps w0 and leaves the least-squares bias, which is SPRb's closed form b = mean(y - Phi w0)."""
    Phi, y, groups, w0, _ = _synthetic(delta=0.5, noise=0.2)
    for lam in (1e-6, 0.3, 7.0, 1e3):
        w, b = SF.ridge_fit(Phi, y, w0, lam)
        w2, b2 = _augmented_lstsq(Phi, y, w0, lam)
        assert np.allclose(w, w2, atol=1e-9) and b == pytest.approx(b2, abs=1e-9)
    ols = np.linalg.lstsq(np.c_[np.ones(len(y)), Phi], y, rcond=None)[0]
    w, b = SF.ridge_fit(Phi, y, w0, 1e-12)
    assert np.allclose(w, ols[1:], atol=1e-8) and b == pytest.approx(ols[0], abs=1e-8)
    w, b = SF.ridge_fit(Phi, y, w0, 1e14)
    bb = SF.bias_fit(Phi, y, w0)
    assert np.allclose(w, w0, atol=1e-9) and b == pytest.approx(bb, abs=1e-8)
    # SPRb: the least-squares bias with w fixed at w0 (one free parameter), and the in-sample order SPR <= SPRb
    assert bb == pytest.approx(np.linalg.lstsq(np.ones((len(y), 1)), y - Phi @ w0, rcond=None)[0][0], abs=1e-12)
    assert bb == pytest.approx(float(np.mean(y - Phi @ w0)), abs=1e-15)
    for lam in (1e-3, 1.0, 1e3):
        w, b = SF.ridge_fit(Phi, y, w0, lam)
        assert np.sum((y - b - Phi @ w) ** 2) <= np.sum((y - bb - Phi @ w0) ** 2) + 1e-9


def test_logo_cv_holds_out_whole_groups_and_never_trains_on_them():
    """Every fold holds out exactly one group (every view of it) and fits on the others only; each view is held out
    once; the pooled CV residuals equal an independent per-fold refit; fewer than 2 groups is refused."""
    Phi, y, groups, w0, _ = _synthetic(n_groups=5, per_group=6, delta=0.3, noise=0.5)
    folds = SF.logo_folds(groups)
    assert [f[0] for f in folds] == sorted(set(groups))
    seen = np.zeros(len(groups), int)
    for g, test, train in folds:
        assert {groups[i] for i in test} == {g} and g not in {groups[i] for i in train}
        assert sorted(np.r_[test, train].tolist()) == list(range(len(groups)))
        seen[test] += 1
    assert (seen == 1).all()
    _, lambdas = SF.lambda_grid(Phi, SF.LAMBDA_EXPS)
    cv = SF.cross_validate(Phi, y, groups, w0, lambdas)
    for i, lam in enumerate(lambdas):
        res = np.zeros(len(y))
        for g in sorted(set(groups)):
            te = np.array([k for k, x in enumerate(groups) if x == g])
            tr = np.array([k for k, x in enumerate(groups) if x != g])
            w, b = _augmented_lstsq(Phi[tr], y[tr], w0, lam)
            res[te] = y[te] - b - Phi[te] @ w
        assert np.allclose(cv['res'][i], res, atol=1e-8)
        assert cv['rms'][i] == pytest.approx(float(np.sqrt(np.mean(res ** 2))), rel=1e-10)
    resb = np.zeros(len(y))
    for g in sorted(set(groups)):
        te = [k for k, x in enumerate(groups) if x == g]
        tr = [k for k, x in enumerate(groups) if x != g]
        resb[te] = y[te] - np.mean(y[tr] - Phi[tr] @ w0) - Phi[te] @ w0
    assert np.allclose(cv['res_b'], resb, atol=1e-12)
    with pytest.raises(AssertionError, match='>= 2 groups'):
        SF.logo_folds(['a'] * 4)


def test_lambda_grid_and_selection_on_problems_with_a_known_optimum():
    """The grid is 10^k tr(Pc^T Pc) / h (k = -4..2, centred over all rows); the chosen lam is the CV argmin (ties ->
    the larger lam); a w0-is-true problem picks the largest lam, a far-from-w0 low-noise problem the smallest."""
    Phi, y, groups, w0, _ = _synthetic(delta=0.0, noise=1.0, n_groups=30, per_group=20)
    base, lambdas = SF.lambda_grid(Phi, SF.LAMBDA_EXPS)
    Pc = Phi - Phi.mean(0)
    assert base == pytest.approx(np.trace(Pc.T @ Pc) / Phi.shape[1], rel=1e-12)
    assert lambdas == [pytest.approx(10.0 ** k * base, rel=1e-12) for k in range(-4, 3)]
    rec, arr = SF.fit_subject(Phi.reshape(30, 20, -1).astype(np.float32), y.reshape(30, 20).astype(np.float32),
                              y.reshape(30, 20).astype(np.float32), [g for g in groups[::20]], w0, 0.3,
                              SF.LAMBDA_EXPS)
    assert rec['chosen']['k'] == 2                           # w = w0 is the truth: maximal shrinkage wins
    cvr = [c['cv_rms'] for c in rec['cv']]
    assert rec['chosen']['index'] == int(np.argmin(cvr))
    Phi, y, groups, w0, w_true = _synthetic(delta=2.0, noise=1e-3, n_groups=30, per_group=20)
    rec, arr = SF.fit_subject(Phi.reshape(30, 20, -1), y.reshape(30, 20), y.reshape(30, 20),
                              [g for g in groups[::20]], w0, 0.0, SF.LAMBDA_EXPS)
    assert rec['chosen']['k'] == -4 and np.allclose(arr['w64'], w_true, atol=1e-3)
    assert rec['g28']['passed'] and rec['g28']['ratio'] < 0.01
    assert SF.choose_lambda([3.0, 1.0, 1.0, 2.0]) == 2 and SF.choose_lambda([1.0, 2.0]) == 0     # ties -> larger lam


def test_g28_decision_pass_and_fail():
    assert SF.g28_decision(0.9, 1.0)['passed'] is True
    assert SF.g28_decision(0.9000001, 1.0)['passed'] is False
    assert SF.g28_decision(5.0, 1.0, ratio=10)['passed'] is True
    d = SF.g28_decision(0.45, 0.5)
    assert d['ratio'] == pytest.approx(0.9) and 'train only' in d['rule']


# ----------------------------------------------------------------------------------------------------------------------
# Fold and composition (tensor bookkeeping)
# ----------------------------------------------------------------------------------------------------------------------
def test_fold_changes_only_the_last_scale_layer_and_vitl_refit_is_an_identity():
    """Folding (w0, b0) reproduces the teacher's heads bit for bit; folding any (w, b) changes only scale_head[-1] (state
    digest of everything else and the parameter count unchanged) and the folded head computes b + w . phi; refitting
    the teacher's own features (the vitl pipeline control) returns w0 / b0 to fp32 rounding."""
    m = THF.tiny_teacher_n(0)
    sh = SF.scale_head_info(m)
    assert sh['weight'] == f'scale_head.{len(m.scale_head) - 1}.weight' and sh['h'] == 64
    base = HF.Heads(m, copy_modules=False).state()
    same, rec = SF.fold_state(base, sh, sh['w0'], sh['b0'])
    assert HA.state_digest(same) == HA.state_digest(base) and rec['changed'] == []
    rng = np.random.default_rng(3)
    w, b = sh['w0'] + 0.1 * rng.normal(size=sh['h']), sh['b0'] + 0.25
    new, rec = SF.fold_state(base, sh, w, b)
    assert rec['changed'] == sorted([sh['weight'], sh['bias']]) and rec['params'] == sum(v.numel() for v in base.values())
    assert HA.state_digest({k: v for k, v in new.items() if k not in (sh['weight'], sh['bias'])}) == rec['rest_sha256']
    assert all(torch.equal(new[k], base[k]) for k in base if k not in (sh['weight'], sh['bias']))
    assert new[sh['weight']].dtype == torch.float32 and torch.equal(
        new[sh['weight']].reshape(-1), torch.from_numpy(w.astype(np.float32)))
    tampered = dict(new)
    k0 = next(k for k in base if k.startswith('neck.'))
    tampered[k0] = base[k0] + 1
    with pytest.raises(AssertionError, match='outside'):
        SF.check_only_changed(tampered, base, (sh['weight'], sh['bias']))
    with pytest.raises(AssertionError, match='names differ'):
        SF.check_only_changed({k: v for k, v in new.items() if k != k0}, base, (sh['weight'], sh['bias']))
    # the folded head on a class token: b + w . phi (float64 reference), phi = scale_head[:-1](cls)
    m2 = THF.tiny_teacher_n(0)
    HF.Heads(m2, copy_modules=False).load_state(new)
    cls = torch.randn(5, 64, generator=torch.Generator().manual_seed(4))
    phi = _phi(m, cls).double().numpy()
    got = m2.scale_head(cls).double().numpy().reshape(-1)
    assert np.allclose(got, b + phi @ w, atol=1e-5)
    # vitl control: the teacher's own (phi, l) -> w0, b0 to fp32 rounding (pure noise: maximal shrinkage)
    cls = torch.randn(4, 3, 64, generator=torch.Generator().manual_seed(5))
    phi = torch.stack([_phi(m, c) for c in cls]).numpy()
    ell = torch.stack([m.scale_head(c) for c in cls])[..., 0].numpy()
    fit, arr = SF.fit_subject(phi, ell, ell, ['a', 'b', 'c', 'd'], sh['w0'], sh['b0'], SF.LAMBDA_EXPS)
    assert np.max(np.abs(arr['w64'] - sh['w0'])) < 1e-5 and abs(float(arr['b64'][0]) - sh['b0']) < 1e-5
    assert fit['in_sample']['rms_frozen'] < 1e-6


def test_compose_takes_only_the_scale_or_only_the_dense_tensors():
    """+scale = the teacher's heads with every scale_head.* tensor from the re-fit; +dense = the re-fit's
    encoder.output_projections, neck, points / normal / mask heads with the teacher's scale head (digests checked)."""
    m = THF.tiny_teacher_n(0)
    t = HF.Heads(m, copy_modules=False).state()
    r = {k: v + 0.01 * (i + 1) for i, (k, v) in enumerate(t.items())}
    sc, rec = SF.compose_state(t, r, 'scale')
    assert rec['from_refit'] == sorted(k for k in t if k.startswith('scale_head.')) and rec['from_refit']
    assert all(torch.equal(sc[k], r[k] if k.startswith('scale_head.') else t[k]) for k in t)
    de, rec2 = SF.compose_state(t, r, 'dense')
    assert any(k.startswith('encoder.output_projections.') for k in rec2['from_refit'])
    assert not any(k.startswith('scale_head.') for k in rec2['from_refit'])
    assert set(rec['from_refit']) | set(rec2['from_refit']) == set(t) and not set(rec['from_refit']) & set(
        rec2['from_refit'])
    assert all(torch.equal(de[k], t[k] if k.startswith('scale_head.') else r[k]) for k in t)
    assert rec['params'] == rec2['params'] == sum(v.numel() for v in t.values())
    with pytest.raises(ValueError, match='take'):
        SF.compose_state(t, r, 'neck')
    with pytest.raises(ValueError, match='names differ'):
        SF.compose_state(t, {k: v for k, v in r.items() if not k.startswith('neck.')}, 'scale')
    assert SF.parse_takes('scale,dense') == ['scale', 'dense']
    with pytest.raises(ValueError):
        SF.parse_takes('scale,scale')


def test_refit_checkpoint_is_loaded_weight_only_with_its_recorded_sha256(tmp_path):
    m = THF.tiny_teacher_n(0)
    heads = HF.Heads(m)
    meta = dict(update=2, subject='ST-x', subject_sha256='s' * 64, heads_sha256=HF.heads_digest(heads))
    n, sha = HF.save_ckpt(tmp_path / 'u0002.pt', heads, None, meta)
    st, rec = SF.load_refit_heads(tmp_path / 'u0002.pt', sha, 'ST-x', 2, 's' * 64)
    assert HA.state_digest(st) == HF.heads_digest(heads) and rec['sha256'] == sha
    with pytest.raises(ValueError, match='sha256'):
        SF.load_refit_heads(tmp_path / 'u0002.pt', '0' * 64, 'ST-x', 2, None)
    with pytest.raises(ValueError, match='wanted'):
        SF.load_refit_heads(tmp_path / 'u0002.pt', sha, 'ST-y', 2, None)
    with pytest.raises(ValueError, match='subject identity'):
        SF.load_refit_heads(tmp_path / 'u0002.pt', sha, 'ST-x', 2, 't' * 64)


def test_vitl_phi_check_against_the_e003_train_row(tmp_path):
    """The teacher's view-0 l on the train frames vs E003 L<tokens>_train's log_metric_scale (a model output): passed
    within PHI_TOL, failed beyond it or with a frame missing, not run without --e003."""
    import types
    ids = ['a1', 'a2', 'b1']
    tf = dict(ell=np.array([[0.5, 9.0], [-0.25, 9.0], [1.125, 9.0]], np.float32))
    row = tmp_path / 'E003' / f'L{TOK}_train'
    row.mkdir(parents=True)

    def write(vals):
        with (row / 'per_image.csv').open('w', newline='') as fh:
            wr = csv.DictWriter(fh, ['id', 'mode', 'log_metric_scale'], lineterminator='\n')
            wr.writeheader()
            for i, v in vals.items():
                for mode in ('U', 'K', 'Kc'):
                    wr.writerow(dict(id=i, mode=mode, log_metric_scale=repr(v)))
    self = types.SimpleNamespace(a=types.SimpleNamespace(e003=str(tmp_path / 'E003'), tokens=TOK), ids=ids)
    write({'a1': 0.5, 'a2': -0.25, 'b1': 1.125, 'zz': 7.0})
    r = SF.ScaleFit.e003_phi_check(self, tf)
    assert r['status'] == 'passed' and r['n'] == 3 and r['n_exact'] == 3 and r['max_abs'] == 0.0
    write({'a1': 0.5, 'a2': -0.25 + 1e-4, 'b1': 1.125})
    assert SF.ScaleFit.e003_phi_check(self, tf)['status'] == 'failed'
    write({'a1': 0.5, 'a2': -0.25})
    r = SF.ScaleFit.e003_phi_check(self, tf)
    assert r['status'] == 'failed' and r['missing'] == ['b1']
    self.a.e003 = None
    assert SF.ScaleFit.e003_phi_check(self, tf)['status'] == 'not_run'


def test_subject_grammar_with_the_width_splice():
    s = SF.parse_subject('tied:/p:ps:rank=2:map=/m.json:wplan=/w:wname=Wobs-global+ridge:wblocks=0')
    assert s['kind'] == 'tied' and s['base_spec'] == 'tied:/p:ps:rank=2:map=/m.json' and s['rank'] == 2
    assert s['splice'] == dict(dir='/w', name='Wobs-global+ridge', blocks_text='0', control=False)
    assert SF.parse_subject('tied:/p:ps:wplan=/w:wblocks=0-1')['splice']['name'] == 'selected'
    for bad in ('tied:/p:ps:wplan=/w', 'tied:/p:ps:wblocks=0', 'tied:/p:ps:wplan=/w:wplan=/v:wblocks=0'):
        with pytest.raises(ValueError):
            SF.parse_subject(bad)
    assert SF.parse_subject('vitl') == HF.parse_subject('vitl')
    assert SF.parse_subject('heal:/e@u0250') == HF.parse_subject('heal:/e@u0250')


# ----------------------------------------------------------------------------------------------------------------------
# run end to end
# ----------------------------------------------------------------------------------------------------------------------
def test_run_end_to_end_vitl_width_tied(sw, monkeypatch):
    plan = THF._plan(sw, keep=64)
    name = 'VOD-E9S1_spr'
    d = sw['exp'] / name
    calls = THF._gt_spy(monkeypatch)
    gates_at_read = []
    for fn in ('read_model', 'controls'):
        orig = getattr(HA, fn)

        def wrap(*a, _orig=orig, **k):
            gates_at_read.append((d / 'gates.json').is_file())
            return _orig(*a, **k)
        monkeypatch.setattr(HA, fn, wrap)
    seen = []
    orig_vi = SF.view_inputs

    def vi(path, *a, **k):
        seen.append(str(path))
        yield from orig_vi(path, *a, **k)
    monkeypatch.setattr(SF, 'view_inputs', vi)
    rc, d = _sf(sw, name, 'vitl', f'width:{plan}', f'tied:{plan}:meanC:rank=2', extra=('--g28-ratio', '10'),
                views=16)
    s = _summary(d)
    assert rc == 0 and s['status'] == 'complete', s['error']
    res = s['result']
    sel = json.loads((plan / 'summary.json').read_text())['result']['selected']
    tags = res['subject_tags']
    assert tags == ['SL', f'SW-{HA._safe(sel)}', 'ST-F9r2w']
    SL, SW, ST = tags
    # --- firewall: features of train frames only (every train frame), G28 recorded before the first dev read ---------
    train, info = HF.load_train_frames(sw['man'])
    dev = P.load_frames(sw['man'], None, None, ['dev_select'], None, P.SALT, None, [])
    assert set(seen) == {str(f.path) for f in train} and not set(seen) & {str(f.path) for f in dev}
    assert gates_at_read and all(gates_at_read)
    assert calls and all(c['read'] is not None for c in calls)              # labels only inside harness reads
    assert {c['role'] for c in calls if c['fn'] == 'load_frame'} == {'dev_select'}
    gates = json.loads((d / 'gates.json').read_text())
    assert set(gates['subjects']) == set(tags) and all(g['passed'] for g in gates['subjects'].values())
    assert gates['subjects'][SL]['applies'] is False and gates['subjects'][SW]['applies'] is True
    assert any('--g28-ratio 10' in x for x in res['deviations'])
    # --- features: view 0 = the harness path (encode -> decode log_scale), views >= 1 = heal.augment_moge, rng tag ---
    feats = SF.load_npz(d / 'features' / 'teacher.npz')
    ids = [f.id for f in train]
    assert feats['phi'].shape == (8, 16, 64) and list(feats['ids']) == ids
    teacher = HA.load_teacher('cpu')
    m = teacher.m
    for i in (0, 5):
        x01 = H.moge_rgb01(train[i].path)
        assert float(ma.decode(m, ma.encode(m, x01, TOK))['log_scale'].reshape(-1)[0]) == float(feats['ell'][i, 0])
        x, _ = H.augment_moge(x01, TOK, np.random.default_rng([0, 0x5CA1E, i, 2]), H.AugConfig())
        tapped = HF.tapped_layers(m.encoder)
        want = sorted(set(tapped))
        cls = m.encoder.backbone.get_intermediate_layers(x, n=want, return_class_token=True)[want.index(tapped[-1])][1]
        assert np.array_equal(_phi(m, cls).reshape(-1).numpy(), feats['phi'][i, 2])
        assert float(m.scale_head(cls).reshape(-1)[0]) == float(feats['ell'][i, 2])
    assert res['pipeline']['vitl_features_spot_check']['equal'] is True
    # --- fits: CV table, chosen lam, in-sample order, vitl ~ identity ------------------------------------------------
    sh = SF.scale_head_info(m)
    for t in tags:
        fit = json.loads((d / 'subjects' / t / 'fit.json').read_text())
        cv = _csv(d / 'subjects' / t / 'cv.csv')
        assert [r['arm'] for r in cv] == ['SPR'] * 7 + ['SPRb'] and sum(r['chosen'] == '1' for r in cv) == 1
        assert fit['n'] == 128 and fit['n_groups'] == 4 and fit['train_only'] is True
        assert fit['in_sample']['rms_spr'] <= fit['in_sample']['rms_sprb'] + 1e-12
        arr = SF.load_npz(d / 'subjects' / t / 'fit.npz')
        assert SF._arr_sha(arr['w32']) == fit['w_sha256'] and np.array_equal(arr['w0'], sh['w0'])
    arr = SF.load_npz(d / 'subjects' / SL / 'fit.npz')
    assert np.max(np.abs(arr['w64'] - sh['w0'])) < 1e-5
    # --- reads: frozen / +SPR / +SPRb for every subject; P1, P2, reference and phi checks ------------------------------
    reads = d / 'reads'
    lab = lambda t, arm: f'{name}-{t}{SF.ARM_SUFFIX[arm]}'  # noqa: E731
    assert res['pipeline']['void'] is False and res['pipeline']['vitl_spr_equals_L']['passed']
    assert res['pipeline']['vitl_spr_equals_L']['max_abs_raw_absrel'] <= 1e-6
    assert THF._rows_equal(reads / f'{lab(SL, "frozen")}_dev', reads / f'L{TOK}_dev')
    assert res['subjects'][SL]['checks']['frozen_vs_reference']['identical'] is True
    for t in tags:
        r = res['subjects'][t]
        assert r['checks']['phi_dev']['status'] == 'passed' and r['checks']['phi_dev']['n'] == 3
        for arm in ('SPR', 'SPRb'):
            row = reads / f'{lab(t, arm)}_dev'
            assert r['checks'][f'oracle_{arm}']['passed'] and _rel_oracle(row, reads / f'{lab(t, "frozen")}_dev') <= 1e-6
            i = _ident(row)
            assert i['identity']['arm'] == arm and i['identity']['subject'] == t
            fold = i['identity']['fold']
            allowed = [sh['bias']] if arm == 'SPRb' else [sh['bias'], sh['weight']]
            assert set(fold['changed']) <= set(allowed) and fold['params'] == sum(
                v.numel() for v in HF.Heads(m, copy_modules=False).state().values())
            w = arr_t = SF.load_npz(d / 'subjects' / t / 'fit.npz')
            wv = arr_t['w32'] if arm == 'SPR' else arr_t['w0'].astype(np.float32)
            bv = arr_t['b32'] if arm == 'SPR' else arr_t['sprb_b32']
            want = {sh['weight']: torch.from_numpy(wv.reshape(1, -1)), sh['bias']: torch.from_numpy(bv.reshape(1))}
            assert fold['last_sha256'] == HA.state_digest(want) and i['heads_sha256'] == fold['heads_sha256']
            del w
        fz = _ident(reads / f'{lab(t, "frozen")}_dev')
        assert fz['identity']['heads_are_teacher'] is True and fz['student_sha256'] == json.loads(
            (d / 'subjects' / t / 'subject.json').read_text())['identity']['backbone_sha256']
        if t != SL:
            assert r['checks']['frozen_vs_reference']['identical'] is None       # no --ref given: recorded deviation
    assert any('no --ref' in x for x in res['deviations'])
    # --- analyze --h28 ------------------------------------------------------------------------------------------------
    rc, a = _analyze(d, '--h28')
    assert rc == 0, a['error']
    hs = {h['id']: h for h in a['result']['hypotheses']}
    assert a['result']['roles']['T0'] == ST and a['result']['roles']['WR'] == SW and a['result']['roles']['L'] == SL
    assert hs['H28a']['subject'] == lab(ST, 'SPR') and hs['H28a']['ref'] == lab(ST, 'frozen')
    assert hs['H28b']['ref'] == lab(ST, 'SPRb') and hs['H28d']['subject'] == lab(SW, 'SPR')
    assert hs['H28c']['verdict'] == 'not_estimable' and hs['H28-TB0']['verdict'] == 'not_estimable'
    for k in ('H28a', 'H28b', 'H28d'):
        assert hs[k]['verdict'] in ('supported', 'refuted', 'inconclusive') and hs[k]['confirmatory'] is False
        assert set(hs[k]['by_mode']) == {'U', 'K', 'Kc', 'U_oracle'} and hs[k]['dev_dl']['frozen']['n'] > 0
    assert a['result']['registered'] is False and a['result']['void'] is False
    assert (d / 'analysis_h28' / 'comparisons.csv').is_file() and (d / 'analysis_h28' / 'report.txt').is_file()


def test_g28_failure_removes_the_spr_row_but_keeps_the_frozen_and_sprb_rows(sw):
    plan = THF._plan(sw, keep=64)
    rc, d = _sf(sw, 'VOD-E9S2_g28fail', 'vitl', f'width:{plan}', extra=('--g28-ratio', '1e-9'), views=16)
    s = _summary(d)
    assert rc == 0 and s['status'] == 'complete', s['error']
    SL, SW = s['result']['subject_tags']
    gates = json.loads((d / 'gates.json').read_text())['subjects']
    assert gates[SW]['passed'] is False and gates[SW]['applies'] is True
    assert gates[SL]['passed'] is False and gates[SL]['applies'] is False      # the pipeline control is read anyway
    assert gates[SL]['p1_forecast']['at_risk'] is False and gates[SL]['fold_shift']['n_over_h'] == 2.0
    labs = {r['label'] for r in _csv(d / 'reads.csv')}
    lab = lambda t, arm: f'{d.name}-{t}{SF.ARM_SUFFIX[arm]}'  # noqa: E731
    assert lab(SW, 'SPR') not in labs and not (d / 'reads' / f'{lab(SW, "SPR")}_dev').exists()
    assert {lab(SW, 'frozen'), lab(SW, 'SPRb'), lab(SL, 'SPR'), lab(SL, 'SPRb')} <= labs
    assert s['result']['subjects'][SW]['reads']['SPR'] == dict(label=lab(SW, 'SPR'), status='not_read',
                                                               reason='G28 failed (train gate)')
    assert s['result']['pipeline']['vitl_spr_equals_L']['passed']
    rc, a = _analyze(d, '--h28')
    assert rc == 0, a['error']
    hd = {h['id']: h for h in a['result']['hypotheses']}['H28d']
    assert hd['verdict'] == 'not_read' and 'G28 failed' in hd['reason']


def test_a_pipeline_control_failure_voids_the_run(sw, monkeypatch):
    """P1 / P2 semantics: a constant shift of l (here an injected +1e-3 on every fitted bias) moves raw AbsRel (vitl+SPR
    != L: E028 void, every hypothesis descriptive) but not the U oracle (the per-image optimal scale absorbs it: P2
    passes)."""
    orig = SF.ridge_fit
    monkeypatch.setattr(SF, 'ridge_fit', lambda *a, **k: (lambda wb: (wb[0], wb[1] + 1e-3))(orig(*a, **k)))
    rc, d = _sf(sw, 'VOD-E9SB_void', 'vitl', views=4)
    s = _summary(d)
    assert rc == 0 and s['status'] == 'complete', s['error']
    pl = s['result']['pipeline']
    assert pl['void'] is True and pl['reasons'] == ['P1: vitl+SPR != L']
    assert pl['vitl_spr_equals_L']['max_abs_raw_absrel'] > 1e-4
    chk = s['result']['subjects']['SL']['checks']
    assert chk['oracle_SPR']['passed'] and chk['oracle_SPR']['max_rel_oracle_absrel'] <= 1e-6
    rc, a = _analyze(d, '--h28')
    assert rc == 0 and a['result']['void'] is True
    assert all(h['confirmatory'] is False for h in a['result']['hypotheses'])


def test_planted_manifest_is_refused_before_any_model_or_read(sw):
    recs = [json.loads(line) for line in sw['man'].read_text().splitlines()]
    k = next(i for i, r in enumerate(recs) if r['role'] == 'dev_select')
    recs[k] = dict(recs[k], role='train', split='train')
    bad = sw['tmp'] / 'planted.jsonl'
    bad.write_text('\n'.join(json.dumps(r) for r in recs))
    sw['man'] = bad
    rc, d = _sf(sw, 'VOD-E9S3_planted', 'vitl')
    s = _summary(d)
    assert rc == 1 and s['status'] == 'failed' and 'FirewallError' in s['error']
    assert not (d / 'reads').exists() and not (d / 'features').exists() and sw['loads'] == []


def test_fits_only_then_resume_and_every_refusal(sw, monkeypatch):
    rc, d = _sf(sw, 'VOD-E9S4_resume', 'vitl', extra=('--fits-only',), views=16)
    s = _summary(d)
    assert rc == 0 and s['result']['phase'] == 'fits' and (d / 'gates.json').is_file() and not (d / 'reads').exists()
    # a changed knob or another code identity: refused up front
    with pytest.raises(SystemExit, match='different configuration'):
        _sf(sw, 'VOD-E9S4_resume', 'vitl', extra=('--resume', '--lambda-exps=-1,0,1'), views=16)
    real = HA.code_identity()
    monkeypatch.setattr(HA, 'code_identity', lambda: 'f' * 64)
    with pytest.raises(SystemExit, match='code identity'):
        _sf(sw, 'VOD-E9S4_resume', 'vitl', extra=('--resume',), views=16)
    monkeypatch.setattr(HA, 'code_identity', lambda: real)
    with pytest.raises(SystemExit, match='already holds'):
        _sf(sw, 'VOD-E9S4_resume', 'vitl', views=16)
    # changed features or a changed subject identity: refused (exit 2), nothing read
    f = d / 'features' / 'teacher.npz'
    keep = f.read_bytes()
    f.write_bytes(keep + b'x')
    rc, _ = _sf(sw, 'VOD-E9S4_resume', 'vitl', extra=('--resume',), views=16)
    assert rc == 2 and _summary(d)['status'] == 'refused' and 'changed' in _summary(d)['error']
    f.write_bytes(keep)
    sj = d / 'subjects' / 'SL' / 'subject.json'
    keep_sj = sj.read_text()
    j = json.loads(keep_sj)
    j['identity']['backbone_sha256'] = '0' * 64
    sj.write_text(json.dumps(j))
    rc, _ = _sf(sw, 'VOD-E9S4_resume', 'vitl', extra=('--resume',), views=16)
    assert rc == 2 and 'identity differs' in _summary(d)['error'] and not (d / 'reads').exists()
    sj.write_text(keep_sj)
    fj = d / 'subjects' / 'SL' / 'fit.json'
    keep_fj = fj.read_text()
    j = json.loads(keep_fj)
    j['fit_sha256'] = '1' * 64
    fj.write_text(json.dumps(j))
    rc, _ = _sf(sw, 'VOD-E9S4_resume', 'vitl', extra=('--resume',), views=16)
    assert rc == 2 and 'recomputed fit differs' in _summary(d)['error']
    fj.write_text(keep_fj)
    # the clean resume reads the rows (the fits and gates are verified, not redone); a second resume skips them
    rc, _ = _sf(sw, 'VOD-E9S4_resume', 'vitl', extra=('--resume',), views=16)
    s = _summary(d)
    assert rc == 0 and s['result']['phase'] == 'reads' and s['result']['pipeline']['vitl_spr_equals_L']['passed']
    n = len(_csv(d / 'reads.csv'))
    before = (d / 'reads' / f'{d.name}-SL+SPR_dev' / 'per_image.csv').read_text()
    rc, _ = _sf(sw, 'VOD-E9S4_resume', 'vitl', extra=('--resume',), views=16)
    assert rc == 0 and (d / 'reads' / f'{d.name}-SL+SPR_dev' / 'per_image.csv').read_text() == before
    assert len(_csv(d / 'reads.csv')) == n + 3          # frozen, +SPR, +SPRb recorded again as skipped-complete


def test_tb0_splice_is_admitted_only_if_its_frozen_read_reproduces_the_eval_row(sw):
    """The spliced subject (tied build + harness's width splice of block 0) reproduces a harness `eval --tied
    --tied-width-plan ... --tied-width-blocks 0` row bit for bit: admitted, +SPR / +SPRb read. A reference row whose
    scored cells differ: not admitted, nothing more read. A reference row of another backbone: not admitted before any
    read of the subject."""
    plan = THF._plan(sw, keep=64)
    rplan = THF._plan(sw, 'ridge', keep=64)
    wname = json.loads((rplan / 'summary.json').read_text())['result']['selected']
    root = sw['tmp'] / 'heval'
    argv = ['eval', '--manifest', str(sw['man']), '--plan', str(plan), '--tokens', str(TOK), '--device', 'cpu',
            '--exp-id', 'VOD-E923', '--name', 'tb0', '--experiments-root', str(root), '--bench-repeats', '0',
            '--memlog', 'off', '--warmup', '0', '--dump-root', str(root / 'dumps'), '--no-controls', '--tied',
            '--tied-rank', '2', '--tied-metrics', 'ps', '--tied-width-plan', f'{rplan}:{wname}',
            '--tied-width-blocks', '0']
    assert HA.execute(HA.build_parser().parse_args(argv), argv, {'vitl': THF.tiny_teacher_n(SEEDS['moge2_vitl'])}) == 0
    rows = json.loads((root / 'VOD-E923_tb0' / 'summary.json').read_text())['result']['rows']
    tb0 = next(r for r in rows if r['label'].endswith('+wb0'))
    other = next(r for r in rows if not r['label'].endswith('+wb0'))      # the eval's W row: another backbone
    ref, ref_other = Path(tb0['per_image']).parent, Path(other['per_image']).parent
    tag = 'ST-' + tb0['label'][len('vitl-'):]
    subj = f'tied:{plan}:ps:rank=2:wplan={rplan}:wname={wname}:wblocks=0'
    rc, d = _sf(sw, 'VOD-E9S7_tb0', subj, extra=('--g28-ratio', '10', '--ref', f'{tag}={ref}'), views=2)
    s = _summary(d)
    assert rc == 0, s['error']
    assert s['result']['subject_tags'] == [tag]
    r = s['result']['subjects'][tag]
    assert r['status'] == 'read' and r['checks']['frozen_vs_reference']['identical'] is True
    assert r['checks']['reference_backbone']['passed'] is True
    ident = json.loads((d / 'subjects' / tag / 'subject.json').read_text())['identity']
    href = json.loads((ref / 'harness_row.json').read_text())['identity']
    assert ident['backbone_sha256'] == href['backbone_sha256'] and ident['backbone_params'] == href['compressed_backbone']
    assert ident['width_splice']['blocks'] == [0] and ident['harness_label'] == tb0['label']
    assert ident['backbone_params'] == ident['base_backbone_params'] - ident['width_splice']['removed_params']
    for arm in ('SPR', 'SPRb'):
        assert (d / 'reads' / f'{d.name}-{tag}{SF.ARM_SUFFIX[arm]}_dev' / 'per_image.csv').is_file()
    # a reference whose scored cells differ (one oracle cell): the frozen read happens, the subject is not admitted
    bad = sw['tmp'] / 'badref'
    shutil.copytree(ref, bad)
    rows_b = _csv(bad / 'per_image.csv')
    k = next(i for i, x in enumerate(rows_b) if x['status'] == 'ok')
    rows_b[k]['oracle_absrel'] = repr(float(rows_b[k]['oracle_absrel']) * (1 + 1e-9))
    with (bad / 'per_image.csv').open('w', newline='') as fh:
        wr = csv.DictWriter(fh, list(rows_b[0]), lineterminator='\n')
        wr.writeheader()
        wr.writerows(rows_b)
    rc, d2 = _sf(sw, 'VOD-E9S8_tb0bad', subj, extra=('--g28-ratio', '10', '--ref', f'{tag}={bad}'), views=2)
    r2 = _summary(d2)['result']['subjects'][tag]
    assert rc == 0 and r2['status'] == 'not_admitted' and r2['checks']['frozen_vs_reference']['identical'] is False
    assert r2['checks']['frozen_vs_reference']['mismatched_columns'] == {'oracle_absrel': 1}
    assert not (d2 / 'reads' / f'{d2.name}-{tag}+SPR_dev').exists()
    assert not (d2 / 'reads' / f'{d2.name}-{tag}+SPRb_dev').exists()
    # a reference of another backbone (the eval's W row): not admitted before the subject is read at all
    rc, d3 = _sf(sw, 'VOD-E9S9_tb0w', subj, extra=('--g28-ratio', '10', '--ref', f'{tag}={ref_other}'), views=2)
    r3 = _summary(d3)['result']['subjects'][tag]
    assert rc == 0 and r3['status'] == 'not_admitted' and r3['checks']['reference_backbone']['passed'] is False
    assert not (d3 / 'reads' / f'{d3.name}-{tag}_dev').exists()
    # a spliced subject without --ref is refused before anything runs
    rc, d4 = _sf(sw, 'VOD-E9SA_tb0noref', subj, views=2)
    assert rc == 1 and 'need --ref' in _summary(d4)['error']


# ----------------------------------------------------------------------------------------------------------------------
# compose (VOD-E029)
# ----------------------------------------------------------------------------------------------------------------------
def _compose(w, name, r1, *extra):
    d = w['exp'] / name
    argv = ['scalefit', 'compose', '--exp-dir', str(d), '--manifest', str(w['man']), '--headfit-exp', str(r1),
            '--device', 'cpu', '--tokens', str(TOK), '--min-free-pct', '-1', '--max-swap-growth-mib', '-1',
            '--min-disk-free-gb', '0', *extra]
    return SF.main(len(argv), *argv), d


def test_compose_reads_scale_only_and_dense_only_r1_heads(sw):
    plan = THF._plan(sw, keep=64)
    rc, r1 = THF._hf(sw, 'VOD-E9S5_r1', f'tied:{plan}:meanC:rank=2', updates=2, reads='0,2',
                     extra=('--batch', '8', '--lr', '1e-3'))
    assert rc == 0, _summary(r1)['error']
    rc, d = _compose(sw, 'VOD-E9S6_compose', r1)
    s = _summary(d)
    assert rc == 0 and s['status'] == 'complete', s['error']
    tag = 'ST-F9r2w'
    r = s['result']['subjects'][tag]
    assert r['identity_matches_r1'] is True
    assert r['checks']['reread_zero']['identical'] and r['checks']['reread_final']['identical']
    ck = [x for x in _csv(r1 / 'checkpoints.csv') if x['subject'] == tag and x['kind'] == 'read' and x['update'] == '2']
    assert r['ckpt']['sha256'] == ck[-1]['sha256']
    refit = torch.load(ck[-1]['path'], map_location='cpu', weights_only=True)['heads']
    teacher = HF.Heads(HA.load_teacher('cpu').m, copy_modules=False).state()
    reads = d / 'reads'
    for take in ('scale', 'dense'):
        row = reads / f'{d.name}-{tag}@u0002+{take}_dev'
        i = _ident(row)
        want = {k: (refit[k] if (k.startswith('scale_head.') == (take == 'scale')) else teacher[k]) for k in teacher}
        assert i['heads_sha256'] == HA.state_digest(want) != HA.state_digest(teacher)
        assert i['heads_sha256'] != HA.state_digest(refit)
        names = i['identity']['compose']['from_refit']
        assert all(n.startswith('scale_head.') for n in names) if take == 'scale' else (
            not any(n.startswith('scale_head.') for n in names) and any(n.startswith('encoder.output_projections.')
                                                                         for n in names))
    assert _ident(reads / f'{d.name}-{tag}@u0002_dev')['heads_sha256'] == HA.state_digest(refit)
    rc, a = _analyze(d, '--h29')
    assert rc == 0, a['error']
    rec = a['result']['subjects'][tag]
    assert isinstance(rec['scale_path_dominant_U'], bool)
    assert all(rec[w]['delta']['U']['point'] is not None for w in ('final', 'scale', 'dense'))
    # a checkpoint whose sha256 is not the recorded one is refused
    rows = _csv(r1 / 'checkpoints.csv')
    for x in rows:
        if x['subject'] == tag and x['kind'] == 'read':
            x['sha256'] = '0' * 64
    with (r1 / 'checkpoints.csv').open('w', newline='') as fh:
        wr = csv.DictWriter(fh, list(rows[0]), lineterminator='\n')
        wr.writeheader()
        wr.writerows(rows)
    rc, d2 = _compose(sw, 'VOD-E9S6_compose_bad', r1)
    assert rc == 1 and 'sha256' in _summary(d2)['error']
    assert not any(p.name.endswith('+scale_dev') for p in (d2 / 'reads').glob('*'))


# ----------------------------------------------------------------------------------------------------------------------
# Review additions (tag scalefit_review, 2026-12-25): tests that kill surviving mutants of scalefit.py and cover the
# fit.npz resume check and the --e028-exp cross comparison.
# ----------------------------------------------------------------------------------------------------------------------
def _table(path, rows):
    """A minimal per_image.csv (the columns the row gates read, plus two volatile ones)."""
    path.mkdir(parents=True, exist_ok=True)
    cols = ['id', 'mode', 'model', 'status', 'raw_absrel', 'oracle_absrel', 'log_metric_scale', 'forward_s']
    with (path / 'per_image.csv').open('w', newline='') as fh:
        wr = csv.DictWriter(fh, cols, lineterminator='\n')
        wr.writeheader()
        wr.writerows(rows)
    return path


def _cells(model, fs=0.5, edit=None, status=None, drop=()):
    out = []
    for i in ('a', 'b', 'c'):
        for mode in ('U', 'K', 'Kc'):
            if (i, mode) in drop:
                continue
            r = dict(id=i, mode=mode, model=model, status=(status or {}).get((i, mode), 'ok'), raw_absrel=0.25,
                     oracle_absrel=0.125, log_metric_scale=0.5, forward_s=fs)
            r.update((edit or {}).get((i, mode), {}))
            out.append({k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()})
    return out


def test_row_gates_p1_p2_and_reference_equality_on_synthetic_tables(tmp_path):
    """P1 (raw_absrel, every mode, 1e-6 absolute, statuses equal), P2 (U oracle_absrel, 1e-6 relative, the same ok
    frames) and the G2-like reference equality (every scored cell, the same (frame, mode) keys; model / timing columns
    are not scored) on hand-made per_image.csv tables."""
    base = _table(tmp_path / 'base', _cells('m0'))
    # reference equality: volatile columns ignored, a dropped key or a changed scored cell is not identical
    assert SF.compare_rows(_table(tmp_path / 'vol', _cells('m1', fs=9.0)), base)['identical'] is True
    c = SF.compare_rows(_table(tmp_path / 'drop', _cells('m0', drop=[('c', 'Kc')])), base)
    assert c['identical'] is False and c['keys_equal'] is False and c['mismatched_columns'] == {}
    c = SF.compare_rows(_table(tmp_path / 'cell', _cells('m0', edit={('b', 'K'): dict(log_metric_scale=0.5 + 1e-12)})),
                        base)
    assert c['identical'] is False and c['mismatched_columns'] == {'log_metric_scale': 1}
    # P1: an absolute raw_absrel difference of 2e-6 (any mode) fails, 5e-7 passes; a status mismatch or a missing key fails
    assert SF.raw_gate(_table(tmp_path / 'p1ok', _cells('m', edit={('a', 'Kc'): dict(raw_absrel=0.25 + 5e-7)})),
                       base)['passed'] is True
    g = SF.raw_gate(_table(tmp_path / 'p1bad', _cells('m', edit={('a', 'Kc'): dict(raw_absrel=0.25 + 2e-6)})), base)
    assert g['passed'] is False and g['max_abs_raw_absrel'] == pytest.approx(2e-6, rel=1e-6)
    g = SF.raw_gate(_table(tmp_path / 'p1st', _cells('m', status={('b', 'K'): 'fail'})), base)
    assert g['passed'] is False and g['n_status_mismatch'] == 1
    assert SF.raw_gate(_table(tmp_path / 'p1key', _cells('m', drop=[('c', 'U')])), base)['passed'] is False
    # P2: U oracle_absrel relative difference 2e-6 fails, 5e-7 passes; K / Kc oracle cells are not gated; another set of
    # ok U frames fails
    assert SF.oracle_gate(_table(tmp_path / 'p2ok', _cells('m', edit={('c', 'U'): dict(oracle_absrel=0.125 * (1 + 5e-7)),
                                                                       ('c', 'K'): dict(oracle_absrel=0.5)})),
                          base)['passed'] is True
    g = SF.oracle_gate(_table(tmp_path / 'p2bad', _cells('m', edit={('c', 'U'): dict(oracle_absrel=0.125 * (1 + 2e-6))})),
                       base)
    assert g['passed'] is False and g['max_rel_oracle_absrel'] == pytest.approx(2e-6, rel=1e-6)
    g = SF.oracle_gate(_table(tmp_path / 'p2set', _cells('m', status={('a', 'U'): 'fail'})), base)
    assert g['passed'] is False and g['n_only_b'] == 1


def test_paired_abs_dl_change_and_dl_summary_by_hand():
    """abs_dl_change = family-equal mean of (mean |dl_a| - mean |dl_b|) over the shared frames (frame weighting);
    dl_summary's rms is sqrt(mean dl^2) (rms^2 = sd^2 + bias^2), not mean |dl|."""
    da = {f'f{k}': ('famA', f'g{k % 3}', 0.3 if k % 2 else -0.3) for k in range(6)}
    da.update({f'h{k}': ('famB', f'g{k % 2}', 0.05) for k in range(4)})
    db = {f'f{k}': ('famA', f'g{k % 3}', 0.1) for k in range(6)}
    db.update({f'h{k}': ('famB', f'g{k % 2}', -0.15) for k in range(4)})
    db['zz'] = ('famB', 'g9', 5.0)                                  # not shared: ignored
    r = SF.abs_dl_change(da, db, 200, 7, 'x')
    assert r['point'] == pytest.approx(((0.3 - 0.1) + (0.05 - 0.15)) / 2, abs=1e-12) and r['status'] == 'ok'
    assert r['lb95'] <= r['point'] <= r['ub95']
    s = SF.dl_summary({'a': ('F', 'g', 0.03), 'b': ('F', 'g', -0.01), 'c': ('G', 'h', 0.04)})
    v = np.array([0.03, -0.01, 0.04])
    assert s['rms_lp'] == pytest.approx(100 * np.sqrt(np.mean(v ** 2)), rel=1e-12)
    assert s['mean_abs_lp'] == pytest.approx(100 * np.mean(np.abs(v)), rel=1e-12)
    assert s['rms_lp'] ** 2 == pytest.approx(s['sd_lp'] ** 2 + s['bias_lp'] ** 2, rel=1e-9)
    assert s['rms_family_equal_lp'] == pytest.approx(100 * np.sqrt((np.mean(v[:2] ** 2) + v[2] ** 2) / 2), rel=1e-12)


def test_refit_checkpoint_update_is_checked_and_loading_is_weight_only(tmp_path, monkeypatch):
    m = THF.tiny_teacher_n(0)
    heads = HF.Heads(m)
    meta = dict(update=2, subject='ST-x', subject_sha256='s' * 64, heads_sha256=HF.heads_digest(heads))
    _, sha = HF.save_ckpt(tmp_path / 'u0002.pt', heads, None, meta)
    with pytest.raises(ValueError, match='wanted'):
        SF.load_refit_heads(tmp_path / 'u0002.pt', sha, 'ST-x', 3, None)
    seen = []
    orig = torch.load

    def spy(*a, **k):
        seen.append(k.get('weights_only'))
        return orig(*a, **k)
    monkeypatch.setattr(torch, 'load', spy)
    SF.load_refit_heads(tmp_path / 'u0002.pt', sha, 'ST-x', 2, 's' * 64)
    assert seen == [True]


def test_disk_floor_stops_the_run_before_any_feature_is_written(sw):
    rc, d = _sf(sw, 'VOD-E9SF_disk', 'vitl', extra=('--min-disk-free-gb', '1e12'), views=2)
    s = _summary(d)
    assert rc == 3 and s['status'] == 'stopped' and 'disk' in s['error']
    assert not (d / 'features' / 'teacher.npz').exists() and not (d / 'reads').exists()


def test_resume_refuses_a_changed_gates_record_or_fit_arrays_before_any_read(sw):
    """--fits-only, then: a gates.json whose G28 decision was edited, or a fit.npz whose SPR bias was edited (fit.json
    unchanged), is refused on --resume (exit 2) before any dev read (controls included)."""
    rc, d = _sf(sw, 'VOD-E9SE_res2', 'vitl', extra=('--fits-only',), views=2)
    assert rc == 0 and (d / 'gates.json').is_file()
    gp = d / 'gates.json'
    keep = gp.read_text()
    g = json.loads(keep)
    g['subjects']['SL']['passed'] = not g['subjects']['SL']['passed']
    gp.write_text(json.dumps(g))
    rc, _ = _sf(sw, 'VOD-E9SE_res2', 'vitl', extra=('--resume',), views=2)
    assert rc == 2 and 'G28 decisions differ' in _summary(d)['error'] and not (d / 'reads').exists()
    gp.write_text(keep)
    fz = d / 'subjects' / 'SL' / 'fit.npz'
    keep_b = fz.read_bytes()
    arr = SF.load_npz(fz)
    arr['b64'] = arr['b64'] + 1e-3
    np.savez(fz, **arr)
    rc, _ = _sf(sw, 'VOD-E9SE_res2', 'vitl', extra=('--resume',), views=2)
    assert rc == 2 and 'fit.npz' in _summary(d)['error'] and not (d / 'reads').exists()
    fz.write_bytes(keep_b)


def test_reference_mismatch_phi_failure_and_p2_failure(sw, monkeypatch):
    """A non-spliced subject whose frozen read differs from its --ref row in one scored cell, or whose phi dev check
    fails, is descriptive (all three rows still read); a +SPR row whose U oracle moved voids E028 through P2 while P1
    (raw) still passes; analyze then makes every hypothesis non-confirmatory."""
    rc, d0 = _sf(sw, 'VOD-E9SC_ref0', 'vitl', views=2)
    assert rc == 0
    bad = sw['tmp'] / 'badref_sl'
    shutil.copytree(d0 / 'reads' / f'{d0.name}-SL_dev', bad)
    rows = _csv(bad / 'per_image.csv')
    k = next(i for i, x in enumerate(rows) if x['status'] == 'ok')
    rows[k]['raw_absrel'] = repr(float(rows[k]['raw_absrel']) * (1 + 1e-9))
    with (bad / 'per_image.csv').open('w', newline='') as fh:
        wr = csv.DictWriter(fh, list(rows[0]), lineterminator='\n')
        wr.writeheader()
        wr.writerows(rows)
    monkeypatch.setattr(SF, 'PHI_TOL', -1.0)            # every phi dev check fails (the E003 check is not run here)
    orig = HA.read_model

    def read_and_move_oracle(*a, **kw):
        res = orig(*a, **kw)
        if kw['label'].endswith('+SPR'):
            p = Path(res['row_dir']) / 'per_image.csv'
            rr = _csv(p)
            j = next(i for i, x in enumerate(rr) if x['status'] == 'ok' and x['mode'] == 'U')
            rr[j]['oracle_absrel'] = repr(float(rr[j]['oracle_absrel']) * (1 + 1e-3))
            with p.open('w', newline='') as fh:
                wr = csv.DictWriter(fh, list(rr[0]), lineterminator='\n')
                wr.writeheader()
                wr.writerows(rr)
        return res
    monkeypatch.setattr(HA, 'read_model', read_and_move_oracle)
    # views 16 (n = 128 > h = 64): at n = 16 the CV picks a small lambda that chases fp32 rounding and P1 fails
    rc, d = _sf(sw, 'VOD-E9SD_ref1', 'vitl', extra=('--ref', f'SL={bad}'), views=16)
    s = _summary(d)
    assert rc == 0 and s['status'] == 'complete', s['error']
    r = s['result']['subjects']['SL']
    assert r['status'] == 'descriptive'
    assert set(r['descriptive_reasons']) == {'frozen row != reference row', 'phi dev check failed'}
    assert r['checks']['frozen_vs_reference']['mismatched_columns'] == {'raw_absrel': 1}
    assert r['checks']['phi_dev']['status'] == 'failed' and r['reads']['SPR']['status'] == 'read'
    pl = s['result']['pipeline']
    assert pl['void'] is True and pl['reasons'] == ['P2: SL+SPR U oracle != frozen']
    assert pl['vitl_spr_equals_L']['passed'] is True and r['checks']['oracle_SPRb']['passed'] is True
    rc, a = _analyze(d, '--h28')
    assert rc == 0 and a['result']['void'] is True
    assert all(h['confirmatory'] is False for h in a['result']['hypotheses'])


def test_h28_falsifier_and_dev_dl_numbers_are_consistent(sw):
    """On a width subject: the falsifier flag is exactly 'G28 passed and dev rms dl(+SPR) >= 0.95 x frozen', the dev dl
    summaries satisfy rms^2 = sd^2 + bias^2, and H28d's U point is the difference of the +SPR and frozen points vs L
    (paired log ratios on the same common-mask frames add up)."""
    plan = THF._plan(sw, keep=64)
    rc, d = _sf(sw, 'VOD-E9SJ_fals', 'vitl', f'width:{plan}', extra=('--g28-ratio', '10'), views=4)
    assert rc == 0, _summary(d)['error']
    rc, a = _analyze(d, '--h28')
    assert rc == 0, a['error']
    hd = {h['id']: h for h in a['result']['hypotheses']}['H28d']
    dd = hd['dev_dl']
    assert dd['falsified'] == bool(hd['g28']['passed'] and dd['spr']['rms_lp'] >= SF.FALSIFIER_RATIO * dd['frozen']['rms_lp'])
    assert dd['rms_ratio'] == pytest.approx(dd['spr']['rms_lp'] / dd['frozen']['rms_lp'], rel=1e-12)
    for x in (dd['spr'], dd['frozen']):
        assert x['rms_lp'] ** 2 == pytest.approx(x['sd_lp'] ** 2 + x['bias_lp'] ** 2, rel=1e-9)
    tag = hd['subject_tag']
    desc = a['result']['descriptive'][tag]
    assert hd['point'] == pytest.approx(desc['spr_vs_L']['U']['point'] - desc['frozen_vs_L']['U']['point'], abs=1e-12)


def test_compose_dominance_rule_and_the_e028_cross_comparison(sw):
    """E029 analyze: 'scale path dominant' is exactly |d(scale)| > |d(dense)| with d(x) = lp(x) - lp(X@u0000), and
    --e028-exp compares the E028 +SPR row with the E029 +scale row of the same subject tag."""
    plan = THF._plan(sw, keep=64)
    subj = f'tied:{plan}:meanC:rank=2'
    rc, r1 = THF._hf(sw, 'VOD-E9SG_r1', subj, updates=2, reads='0,2', extra=('--batch', '8', '--lr', '1e-3'))
    assert rc == 0, _summary(r1)['error']
    rc, e28 = _sf(sw, 'VOD-E9SH_spr', subj, extra=('--g28-ratio', '10'), views=2)
    assert rc == 0, _summary(e28)['error']
    rc, d = _compose(sw, 'VOD-E9SI_compose', r1)
    assert rc == 0, _summary(d)['error']
    rc, a = _analyze(d, '--h29', '--e028-exp', str(e28))
    assert rc == 0, a['error']
    tag = 'ST-F9r2w'
    rec = a['result']['subjects'][tag]
    ds, dn = rec['scale']['delta']['U']['point'], rec['dense']['delta']['U']['point']
    assert rec['scale_path_dominant_U'] == (abs(ds) > abs(dn))
    cross = a['result']['e028_cross']
    assert cross[tag]['spr'] == f'{e28.name}-{tag}+SPR' and cross[tag]['scale'] == f'{d.name}-{tag}@u0002+scale'
    assert cross[tag]['spr_vs_r1_scale']['U']['point'] is not None


def test_phi_dev_check_on_the_read_path_and_its_tolerance(sw):
    """phi dev check: view 0 of the first dev_select frames through the subject trunk (here vitl) vs the frozen row's U
    log_metric_scale: the read path's own l (moge_adapter encode -> decode) matches exactly; +5e-6 passes, +2e-5 fails
    (PHI_TOL 1e-5); K / Kc cells are not read."""
    import types
    from research_reset.vodepth import teacher_eval as TE
    teacher = HA.load_teacher('cpu')
    m = teacher.m
    sbb, _ = HF.build_vitl(teacher)
    dev = sorted(P.load_frames(sw['man'], None, None, ['dev_select'], None, P.SALT, None, []), key=lambda f: f.id)[:3]
    ells = {f.id: float(ma.decode(m, ma.encode(m, HA.rgb_input(f.path, TE.MAX_AREA), TOK))['log_scale'].reshape(-1)[0])
            for f in dev}
    me = types.SimpleNamespace(a=types.SimpleNamespace(phi_dev_frames=3, manifest=str(sw['man']), tokens=TOK),
                               teacher=teacher, device=torch.device('cpu'))

    def row(name, delta):
        p = sw['tmp'] / name
        p.mkdir()
        with (p / 'per_image.csv').open('w', newline='') as fh:
            wr = csv.DictWriter(fh, ['id', 'mode', 'log_metric_scale'], lineterminator='\n')
            wr.writeheader()
            for i, v in ells.items():
                for mode in ('U', 'K', 'Kc'):
                    wr.writerow(dict(id=i, mode=mode, log_metric_scale=repr(v + (delta if mode == 'U' else 1.0))))
        return p
    r = SF.ScaleFit.phi_dev_check(me, sbb, row('phi0', 0.0))
    assert r['status'] == 'passed' and r['n'] == 3 and r['n_exact'] == 3 and r['max_abs'] == 0.0
    assert SF.ScaleFit.phi_dev_check(me, sbb, row('phi1', 5e-6))['status'] == 'passed'
    r = SF.ScaleFit.phi_dev_check(me, sbb, row('phi2', 2e-5))
    assert r['status'] == 'failed' and r['max_abs'] == pytest.approx(2e-5, rel=1e-3)


# ----------------------------------------------------------------------------------------------------------------------
# HYB subject (VOD-PREREG Amendment 27 section 3: E028 adds HYB221 = the E024 HYB row, built inside scalefit; H28e)
# ----------------------------------------------------------------------------------------------------------------------
import gc  # noqa: E402
import types  # noqa: E402
import weakref  # noqa: E402

from research_reset.vodepth import tying as TY  # noqa: E402
from research_reset.vodepth import widthprune as WPR  # noqa: E402

HYB_KEEP = 64                   # the tiny width plans' keep (THF._plan(sw, 'ridge', keep=64))
HYB_LOSSY = {'1-2': dict(kappa=192, r1=1, fc2='untie'), '3-4': dict(kappa=224, r1='untie', fc2=3)}


def _hyb_geometry(model):
    bb = HA.backbone_of(model)
    dm = WPR.dims(bb)
    return dict(depth=dm['depth'], d=dm['d'], hidden=dm['hidden'], n_pos=int(bb.pos_embed.shape[1]),
                patch=int(getattr(bb, 'patch_size', 14)))


def _hyb_cut(model, keep=HYB_KEEP):
    """The block-0 splice's removed parameters (m - keep)(2d + 1): the width credit of a spliced composed file."""
    g = _hyb_geometry(model)
    return (g['hidden'] - keep) * (2 * g['d'] + 1)


def _hyb_composed(path, model, credit=0, plan=None, rank_pairs=None, default_rank=2, **over):
    """A composed.json as alloc composed writes it, on this world's tiny teacher (F9 at depth 6: pairs (1,2), (3,4);
    --tied-rank 2): format, mlp_plan / rank_map docs and digests, planned_trunk = spec_trunk_params of the HYB spec,
    planned_trunk_net = planned_trunk - credit. Returns (spec, planned_trunk)."""
    g = _hyb_geometry(model)
    plan = plan or HYB_LOSSY
    rm_doc = dict(default_rank=default_rank, pairs=rank_pairs or {'1-2': {'qkv': 1}}, note='tiny')
    mp = TY.parse_mlp_plan({'pairs': plan})
    _, entries = TY.parse_rank_map(rm_doc)
    ns = HA.build_parser().parse_args(['eval', '--manifest', 'x', '--plan', 'y', '--tied', '--tied-rank',
                                       str(default_rank), '--tied-metrics', 'ps'])
    spec = HA.hyb_spec(ns, g['depth'], 'ps', dict(entries=entries, mlp_plan=mp))
    n = TY.spec_trunk_params(spec, g['d'], g['hidden'], n_pos=g['n_pos'], patch=g['patch'])
    doc = dict(format=HA.COMPOSED_FORMAT, mlp_plan=TY.mlp_plan_doc(mp), rank_map=rm_doc,
               pairs={p: dict(v, keep_source='joint OBS', anchor_ranks=[2, 2]) for p, v in plan.items()},
               phi=0.5, phi_in=0.25, phi_ho=0.3, phi_note='tiny', group_error='ho', budget=n, planned_trunk=n,
               planned_trunk_net=n - credit, width_credit=credit, trunk_rank0=0, iso=None, label=spec.label,
               mlp_plan_digest=TY.mlp_plan_digest(mp), rank_map_digest=TY.rank_map_digest(entries))
    doc.update(over)
    Path(path).write_text(json.dumps(doc))
    return spec, n


def _fake_plan_record(d, model):
    """Only what a HYB subject's pre-run checks read of a harness plan run: summary.json result.dims / backbone."""
    g = _hyb_geometry(model)
    Path(d).mkdir(parents=True, exist_ok=True)
    (Path(d) / 'summary.json').write_text(json.dumps(dict(result=dict(
        dims=dict(depth=g['depth'], d=g['d'], hidden=g['hidden']),
        backbone=dict(pos_embed=[1, g['n_pos'], g['d']], patch_size=g['patch'])))))
    return Path(d)


def test_hyb_subject_grammar_and_every_refusal_before_anything_is_written(sw, monkeypatch, tmp_path):
    """tied:<plan>:<metric>[:rank=r]:mlp=<composed.json>[:wplan=..[:wname=..]:wblocks=..]: map= and mlp= exclusive,
    mlp= once; the composed file is parsed by harness (format, digests, default_rank == rank); a credit needs the
    splice and no credit refuses it; the label / tag are harness's; the tag needs a --ref. Every refusal comes before
    the experiment directory is written or a model is loaded."""
    model = THF.tiny_teacher_n(SEEDS['moge2_vitl'])
    cut = _hyb_cut(model)
    cap, nocr, badt = tmp_path / 'cap.json', tmp_path / 'nocredit.json', tmp_path / 'badtrunk.json'
    spec, n = _hyb_composed(cap, model, credit=cut)
    _hyb_composed(nocr, model)
    _hyb_composed(badt, model, credit=cut, planned_trunk=1)
    plan = _fake_plan_record(tmp_path / 'plan', model)
    sp = f':wplan={tmp_path / "wp"}:wname=x:wblocks=0'
    s = SF.parse_subject(f'tied:{plan}:ps:rank=2:mlp={cap}{sp}')
    assert s['kind'] == 'tied' and s['metric'] == 'ps' and s['mlp_plan'] == str(cap)
    assert s['splice'] == dict(dir=str(tmp_path / 'wp'), name='x', blocks_text='0', control=False)
    assert s['spec'] == f'tied:{plan}:ps:rank=2:mlp={cap}{sp}' and SF.is_hyb(s) and SF.needs_admission(s)
    s2 = SF.parse_subject(f'tied:{plan}:ps:rank=2:mlp={nocr}')
    assert SF.is_hyb(s2) and 'splice' not in s2 and SF.needs_admission(s2)
    t0 = SF.parse_subject(f'tied:{plan}:ps:rank=2')
    tb0 = SF.parse_subject(f'tied:{plan}:ps:rank=2{sp}')
    assert not SF.is_hyb(t0) and not SF.needs_admission(t0) and not SF.is_hyb(tb0) and SF.needs_admission(tb0)
    assert 'mlp_plan' not in tb0 and tb0['splice']['blocks_text'] == '0'
    assert [SF.subject_role(x) for x in (s, s2, t0, tb0)] == ['HYB', 'HYB', 'T0', 'TB0']
    for bad, why in ((f'tied:{plan}:ps:map={cap}:mlp={cap}', 'mutually exclusive'),
                     (f'tied:{plan}:ps:mlp=', 'empty or repeated'),
                     (f'tied:{plan}:ps:mlp={cap}:mlp={nocr}', 'empty or repeated'),
                     (f'tied:{plan}:ps:mlp={cap}:wplan=x', 'wblocks')):
        with pytest.raises(ValueError, match=why):
            SF.parse_subject(bad)
    pre = SF.preflight_hyb(s, TOK, sw['man'], 'cpu')
    tag = 'ST-' + HA.hyb_label(spec)[len('vitl-'):] + '+wb0'
    assert pre['label'] == HA.hyb_label(spec) + '+wb0' and pre['tag'] == tag and pre['hp']['width_credit'] == cut
    assert pre['spec'].mlp_plan_digest == spec.mlp_plan_digest and pre['hp']['planned_trunk_net'] == n - cut
    loads = []
    monkeypatch.setattr(HA, 'load_teacher', lambda *a, **k: loads.append(1))
    (tmp_path / 'ref').mkdir()
    (tmp_path / 'ref' / 'per_image.csv').write_text('id\n')       # parse_refs: a row directory
    ok = ('--ref', f'{tag}={tmp_path / "ref"}')
    cases = [((f'tied:{plan}:ps:rank=2:mlp={cap}',), ok, 'needs the width splice'),
             ((f'tied:{plan}:ps:rank=2:mlp={nocr}{sp}',), ok, 'no width credit'),
             ((f'tied:{plan}:ps:rank=2:mlp={cap}{sp}',), (), 'needs --ref'),
             ((f'tied:{plan}:ps:rank=2:mlp={cap}{sp}',), ('--ref', f'ST-other={tmp_path / "ref"}'), 'needs --ref'),
             ((f'tied:{plan}:ps:rank=3:mlp={cap}{sp}',), ok, 'default_rank'),
             ((f'tied:{plan}:ps:rank=2:mlp={tmp_path / "missing.json"}{sp}',), ok, 'missing.json'),
             ((f'tied:{plan}:ps:rank=2:mlp={badt}{sp}',), ok, 'planned_trunk'),
             ((f'tied:{plan}:meanC:rank=2:mlp={cap}{sp}',), ok, 'scalefit run refused'),
             ((f'tied:{tmp_path / "noplan"}:ps:rank=2:mlp={cap}{sp}',), ok, 'no readable harness plan record'),
             ((f'tied:{plan}:ps:rank=2:mlp={cap}{sp}', f'tied:{plan}:ps:rank=2:mlp={cap}{sp}'), ok, 'twice')]
    for i, (subjects, extra, why) in enumerate(cases):
        with pytest.raises(SystemExit, match=why):
            _sf(sw, f'VOD-E9H{i}_refused', *subjects, extra=extra, views=2)
        assert not (sw['exp'] / f'VOD-E9H{i}_refused').exists()
    assert loads == []


def _hyb_eval(sw, rplan, wname, cap):
    """harness eval --tied --tied-rank 2 --tied-metrics ps --tied-mlp-plan <cap> + the block-0 splice of the ridge plan
    (the E024 HYB221 command on the tiny world): rows W, the spliced standard row and the spliced HYB row."""
    root = sw['tmp'] / 'heval_hyb'
    argv = ['eval', '--manifest', str(sw['man']), '--plan', str(rplan), '--tokens', str(TOK), '--device', 'cpu',
            '--exp-id', 'VOD-E924', '--name', 'hyb', '--experiments-root', str(root), '--bench-repeats', '0',
            '--memlog', 'off', '--warmup', '0', '--dump-root', str(root / 'dumps'), '--no-controls', '--tied',
            '--tied-rank', '2', '--tied-metrics', 'ps', '--tied-mlp-plan', str(cap), '--tied-width-plan',
            f'{rplan}:{wname}', '--tied-width-blocks', '0']
    assert HA.execute(HA.build_parser().parse_args(argv), argv, {'vitl': THF.tiny_teacher_n(SEEDS['moge2_vitl'])}) == 0
    return json.loads((root / 'VOD-E924_hyb' / 'summary.json').read_text())['result']


def _analyze_to(d, out, *extra):
    argv = ['scalefit', 'analyze', '--exp-dir', str(d), '--draws', '200', '--h28', '--out', str(out), *extra]
    rc = SF.main(len(argv), *argv)
    return rc, json.loads((Path(out) / 'summary.json').read_text())


def test_hyb_subject_reproduces_the_eval_hyb_row_and_h28e_runs_only_if_it_is_admitted(sw, monkeypatch):
    """The strongest check: harness `eval --tied-mlp-plan <composed> --tied-width-plan ... --tied-width-blocks 0`
    and scalefit's HYB subject build the same backbone (sha256), with the same harness identity of the row, and the
    subject's frozen read equals the eval's HYB row in every scored column: admitted (fits phase: the backbone sha256
    before any feature extraction; reads: the frozen read), +SPR / +SPRb read, role HYB, H28e co-primary with H28a.
    The fc2-input moments are released before the subject's feature pass; --fits-only then --resume reuses the
    features (one rebuild, for the reads). Not admitted: a reference of another backbone (fits phase: no feature, fit or
    read of the subject, no rebuild on --resume), a reference whose scored cells differ (after the frozen read); G28
    failed (+SPR not read); a void run. In each of those H28e is 'not_run' with its cause."""
    rplan = THF._plan(sw, 'ridge', keep=HYB_KEEP)
    wname = 'Wobs-uniform+ridge'            # keep 64 in every block: the credit is (m - 64)(2d + 1)
    model = THF.tiny_teacher_n(SEEDS['moge2_vitl'])
    cut = _hyb_cut(model)
    cap = sw['tmp'] / 'cap.json'
    spec, n = _hyb_composed(cap, model, credit=cut)
    res_e = _hyb_eval(sw, rplan, wname, cap)
    hrow = next(r for r in res_e['rows'] if HA.MLP_PLAN_PREFIX in r['label'])
    wrow = next(r for r in res_e['rows'] if not r['label'].startswith('vitl-F9'))      # the eval's W row
    assert hrow['label'] == HA.hyb_label(spec) + '+wb0'
    ref, ref_w = Path(hrow['per_image']).parent, Path(wrow['per_image']).parent
    href = json.loads((ref / 'harness_row.json').read_text())['identity']
    assert href['compressed_backbone'] == n - cut and res_e['hyb']['split']['matches_plan'] is True
    tag = 'ST-' + hrow['label'][len('vitl-'):]
    # the registration constants pointed at the tiny inputs (so the subject records no deviation)
    monkeypatch.setattr(SF, 'HYB221_COMPOSED_SHA256', TY.sha256_file(cap))
    monkeypatch.setattr(SF, 'HYB221_STATS_IDS_SHA256', href['stats_ids_sha256'])
    monkeypatch.setattr(SF, 'HYB221_SPLIT_SHA256', href['hyb_ridge']['split_sha256'])
    monkeypatch.setattr(HA, 'E018_WRIDGE_PLAN_SHA256', href['width_plan_sha256'])
    monkeypatch.setattr(HA, 'E018_WRIDGE_PLAN_NAME', wname)
    monkeypatch.setattr(HA, 'WF_PS_MAP_DEFAULT_RANK', 2)
    builds, order, live = [], [], []
    orig_build, orig_hs, orig_cf, orig_admit = SF.build_hyb, HA.hyb_statistics, SF.ScaleFit.compute_features, \
        SF.ScaleFit.hyb_admit

    def spy_build(*a, **k):
        builds.append(1)
        return orig_build(*a, **k)

    def spy_hs(*a, **k):
        out = orig_hs(*a, **k)
        live.extend(weakref.ref(v) for v in out['mom'].values() if isinstance(v, (np.ndarray, torch.Tensor)))
        return out

    def spy_cf(self, bb, what):
        gc.collect()
        order.append(('features', what, sum(r() is not None for r in live)))
        return orig_cf(self, bb, what)

    def spy_admit(self, s, ident):
        order.append(('admit', s['tag'], None))
        return orig_admit(self, s, ident)
    monkeypatch.setattr(SF, 'build_hyb', spy_build)
    monkeypatch.setattr(HA, 'hyb_statistics', spy_hs)
    monkeypatch.setattr(SF.ScaleFit, 'compute_features', spy_cf)
    monkeypatch.setattr(SF.ScaleFit, 'hyb_admit', spy_admit)
    t0s = f'tied:{rplan}:ps:rank=2'
    hs_ = f'tied:{rplan}:ps:rank=2:mlp={cap}:wplan={rplan}:wname={wname}:wblocks=0'
    good = ('--g28-ratio', '10', '--ref', f'{tag}={ref}')
    rc, d = _sf(sw, 'VOD-E9HA_hyb', t0s, hs_, extra=good + ('--fits-only',), views=2)
    s = _summary(d)
    assert rc == 0, s['error']
    T0 = s['result']['subject_tags'][0]
    assert s['result']['subject_tags'] == [T0, tag] and T0 == 'ST-F9r2w+ps'
    adm = s['result']['subjects'][tag]['admission']
    assert adm['passed'] is True and adm['reference_backbone'] == adm['subject_backbone'] == href['backbone_sha256']
    ivr = adm['identity_vs_reference']
    assert ivr['available'] and ivr['all_equal'] is True and ivr['mismatched'] == [], ivr['mismatched']
    assert {'backbone_sha256', 'hyb_moments_sha256', 'mlp_plan_digest', 'width_comp_digest'} <= set(ivr['fields'])
    assert len(builds) == 1 and live and all(r() is None for r in live)
    # admitted before any feature extraction of the run (the teacher pass included); the moments released before
    # the subject's feature pass
    assert order[:2] == [('admit', tag, None), ('features', tag, 0)] and ('features', 'teacher', 0) in order
    ident = json.loads((d / 'subjects' / tag / 'subject.json').read_text())['identity']
    for key in SF.HYB_REF_KEYS:
        if key in href:
            assert ident['harness_identity'][key] == href[key], key
    assert ident['backbone_sha256'] == href['backbone_sha256'] and ident['backbone_params'] == n - cut
    assert ident['hyb'] is True and ident['deviations'] == [] and ident['harness_label'] == hrow['label']
    assert ident['composed_sha256'] == TY.sha256_file(cap) == ident['composed']['sha256']
    assert ident['mlp_plan_digest'] == spec.mlp_plan_digest and ident['rank_map_digest'] == spec.rank_map_digest
    assert ident['hyb_split']['split_sha256'] == res_e['hyb']['split']['split_sha256']
    assert ident['hyb_split']['matches_plan'] is True and 'split' not in ident['hyb_split']
    assert ident['width_splice']['blocks'] == [0] and ident['width_splice']['removed_params'] == cut
    assert ident['composed']['width_credit'] == cut and ident['stats_ids_sha256'] == href['stats_ids_sha256']
    assert 'seconds' not in ident['hyb_statistics'] and ident['registration'].startswith('VOD-PREREG Amendment 27')
    gates = json.loads((d / 'gates.json').read_text())['subjects']
    assert gates[tag]['passed'] is True and gates[tag]['applies'] is True
    assert not (d / 'reads').exists() or not list((d / 'reads').glob(f'*{tag}*'))
    # --resume: features reused (no phase-1 build), one rebuild for the reads; admitted on the frozen read
    rc, d = _sf(sw, 'VOD-E9HA_hyb', t0s, hs_, extra=good + ('--resume',), views=2)
    s = _summary(d)
    assert rc == 0 and s['status'] == 'complete', s['error']
    assert len(builds) == 2
    r = s['result']['subjects'][tag]
    assert r['status'] == 'read' and r['checks']['frozen_vs_reference']['identical'] is True
    assert r['checks']['reference_backbone']['passed'] is True and r['admission']['frozen_vs_reference_identical']
    frozen = d / 'reads' / f'{d.name}-{tag}_dev'
    assert SF.compare_rows(frozen, ref)['identical'] is True
    for arm in ('SPR', 'SPRb'):
        assert (d / 'reads' / f'{d.name}-{tag}{SF.ARM_SUFFIX[arm]}_dev' / 'per_image.csv').is_file()
    rc, a = _analyze(d, '--h28')
    assert rc == 0, a['error']
    res = a['result']
    assert res['roles']['HYB'] == tag and res['roles']['T0'] == T0 and res['roles']['TB0'] is None
    hs = {h['id']: h for h in res['hypotheses']}
    he = hs['H28e']
    assert he['primary'] is True and he['co_primary_with'] == 'H28a' and hs['H28a']['co_primary_with'] == 'H28e'
    assert he['verdict'] in ('supported', 'refuted', 'inconclusive') and he['point_lp'] is not None
    assert he['subject'] == f'{d.name}-{tag}+SPR' and he['ref'] == f'{d.name}-{tag}'
    assert he['multiplicity'] == res['multiplicity'] == SF.MULTIPLICITY_H28 and 'subject_deviations' not in he
    assert hs['H28a']['verdict'] in ('supported', 'refuted', 'inconclusive')
    assert 'co-primary' in (d / 'analysis_h28' / 'report.txt').read_text()
    # a void run: H28e not run (its estimate kept as descriptive)
    sp = d / 'summary.json'
    keep = sp.read_text()
    j = json.loads(keep)
    j['result']['pipeline']['void'] = True
    sp.write_text(json.dumps(j))
    rc, av = _analyze_to(d, d / 'analysis_void')
    sp.write_text(keep)
    hv = {h['id']: h for h in av['result']['hypotheses']}['H28e']
    assert rc == 0 and hv['verdict'] == 'not_run' and hv['cause'] == 'void' and hv['confirmatory'] is False
    assert hv['descriptive_estimate']['verdict'] in ('supported', 'refuted', 'inconclusive') and 'point' not in hv
    # a reference of another backbone: not admitted in the fits phase (no feature, fit or read; no rebuild on resume)
    nb = len(builds)
    rc, d3 = _sf(sw, 'VOD-E9HB_hybw', hs_, extra=('--g28-ratio', '10', '--ref', f'{tag}={ref_w}'), views=2)
    s3 = _summary(d3)
    r3 = s3['result']['subjects'][tag]
    assert rc == 0 and s3['status'] == 'complete', s3['error']
    assert r3['status'] == 'not_admitted' and r3['stage'] == 'fits' and r3['admission']['passed'] is False
    assert r3['checks']['reference_backbone']['passed'] is False and len(builds) == nb + 1
    assert not (d3 / 'features' / f'{tag}.npz').exists() and not (d3 / 'subjects' / tag / 'fit.json').exists()
    assert json.loads((d3 / 'gates.json').read_text())['subjects'][tag]['status'] == 'not_admitted'
    assert not list((d3 / 'reads').glob(f'*{tag}*'))
    k = [i for i, o in enumerate(order) if o[0] == 'admit'][-1]
    assert ('features', tag, 0) not in order[k:] and order[k + 1][:2] == ('features', 'teacher')   # decided first
    rc, d3 = _sf(sw, 'VOD-E9HB_hybw', hs_, extra=('--g28-ratio', '10', '--ref', f'{tag}={ref_w}', '--resume'), views=2)
    assert rc == 0 and len(builds) == nb + 1 and _summary(d3)['result']['subjects'][tag]['status'] == 'not_admitted'
    rc, a3 = _analyze(d3, '--h28')
    h3 = {h['id']: h for h in a3['result']['hypotheses']}
    assert rc == 0 and h3['H28e']['verdict'] == 'not_run' and h3['H28e']['cause'] == 'not_admitted'
    assert 'H28e is not run' in h3['H28e']['reason'] and h3['H28a']['verdict'] == 'not_estimable'
    # a reference whose scored cells differ (one oracle cell): admitted in the fits phase, not on the frozen read
    bad = sw['tmp'] / 'badref_hyb'
    shutil.copytree(ref, bad)
    rows_b = _csv(bad / 'per_image.csv')
    k = next(i for i, x in enumerate(rows_b) if x['status'] == 'ok')
    rows_b[k]['oracle_absrel'] = repr(float(rows_b[k]['oracle_absrel']) * (1 + 1e-9))
    with (bad / 'per_image.csv').open('w', newline='') as fh:
        wr = csv.DictWriter(fh, list(rows_b[0]), lineterminator='\n')
        wr.writeheader()
        wr.writerows(rows_b)
    rc, d2 = _sf(sw, 'VOD-E9HC_hybbad', hs_, extra=('--g28-ratio', '10', '--ref', f'{tag}={bad}'), views=2)
    r2 = _summary(d2)['result']['subjects'][tag]
    assert rc == 0 and r2['status'] == 'not_admitted' and r2['admission']['passed'] is True
    assert r2['checks']['frozen_vs_reference']['mismatched_columns'] == {'oracle_absrel': 1}
    assert r2['admission']['frozen_vs_reference_identical'] is False
    assert not (d2 / 'reads' / f'{d2.name}-{tag}+SPR_dev').exists()
    assert not (d2 / 'reads' / f'{d2.name}-{tag}+SPRb_dev').exists()
    rc, a2 = _analyze(d2, '--h28')
    h2 = {h['id']: h for h in a2['result']['hypotheses']}['H28e']
    assert rc == 0 and h2['verdict'] == 'not_run' and h2['cause'] == 'not_admitted'
    # G28 failed: admitted, +SPR not read, H28e not run
    rc, d4 = _sf(sw, 'VOD-E9HD_hybg28', hs_, extra=('--g28-ratio', '1e-9', '--ref', f'{tag}={ref}'), views=2)
    s4 = _summary(d4)
    assert rc == 0 and s4['result']['subjects'][tag]['status'] == 'read', s4['error']
    assert not (d4 / 'reads' / f'{d4.name}-{tag}+SPR_dev').exists()
    rc, a4 = _analyze(d4, '--h28')
    h4 = {h['id']: h for h in a4['result']['hypotheses']}['H28e']
    assert rc == 0 and h4['verdict'] == 'not_run' and h4['cause'] == 'not_read' and 'G28 failed' in h4['reason']


def test_hyb_deviations_name_every_departure_from_the_registered_hyb221():
    """The registered HYB221: ps tie, F9 r101 aligned+split eps 1e-4, VOD-E024_composed_cap/composed.json, the E018
    W-ridge Wobs-global+ridge block-0 splice, E024's 48 statistics frames and the E018 split recorded by the plan."""
    def ns(**kw):
        n_ = HA.build_parser().parse_args(['eval', '--manifest', 'x', '--plan', 'y', '--tied', '--tied-rank', '101',
                                           '--tied-metrics', 'ps'])
        for k_, v_ in kw.items():
            setattr(n_, k_, v_)
        return n_
    spec = types.SimpleNamespace(tie_metric='ps')
    hp = dict(path='c.json', file_sha256=SF.HYB221_COMPOSED_SHA256)
    sp = dict(dir='d', name=HA.E018_WRIDGE_PLAN_NAME, plan_sha256=HA.E018_WRIDGE_PLAN_SHA256, blocks=[0])
    split = dict(split_sha256=SF.HYB221_SPLIT_SHA256, matches_plan=True)
    reg = (ns(), spec, hp, sp, SF.HYB221_STATS_IDS_SHA256, split)
    assert SF.hyb_deviations(*reg) == []
    cases = [((ns(tied_rank=2),) + reg[1:], 'ps tie of F9 r101'),
             ((ns(tied_ps_eps=1e-3),) + reg[1:], 'ps tie of F9 r101'),
             ((reg[0], types.SimpleNamespace(tie_metric='psc')) + reg[2:], 'ps tie of F9 r101'),
             (reg[:2] + (dict(hp, file_sha256='0' * 64),) + reg[3:], 'VOD-E024_composed_cap'),
             (reg[:3] + (None,) + reg[4:], 'no width splice'),
             (reg[:3] + (dict(sp, name='Wobs-uniform'),) + reg[4:], 'Wobs-uniform'),
             (reg[:3] + (dict(sp, blocks=[1]),) + reg[4:], 'blocks [1]'),
             (reg[:3] + (dict(sp, plan_sha256='1' * 64),) + reg[4:], 'VOD-E018_wridge_plan'),
             (reg[:4] + ('2' * 64,) + reg[5:], 'statistics frames'),
             (reg[:5] + (dict(split, split_sha256='3' * 64),), 'split sha256'),
             (reg[:5] + (dict(split, matches_plan=None),), 'records none'),
             (reg[:5] + (dict(split, matches_plan=False),), 'it differs')]
    for args, why in cases:
        dev = SF.hyb_deviations(*args)
        assert len(dev) == 1 and why in dev[0], (why, dev)


def test_h28_roles_without_a_hyb_subject_are_unchanged_and_hyb_is_its_own_role(tmp_path):
    """Runs without a HYB subject: exactly the roles of before (T0, B2, WR, TB0, L; no HYB key); a tied subject with
    mlp= (spliced or not) is HYB, never TB0 / T0; --roles accepts HYB; unknown roles are refused."""
    def roles(*subjects, override=None):
        (tmp_path / 'config.json').write_text(json.dumps(dict(subject=list(subjects))))
        return SF.h28_roles(tmp_path, override)
    base = ('vitl', 'tied:p:ps:map=m.json', 'heal:e@u0250', 'width:w',
            'tied:p:ps:map=m.json:wplan=w:wname=n:wblocks=0')
    r = roles(*base)
    assert list(r) == ['T0', 'B2', 'WR', 'TB0', 'L'] and all(v is None for v in r.values())
    r = roles(*base, 'tied:p:ps:mlp=c.json:wplan=w:wname=n:wblocks=0')
    assert list(r) == ['T0', 'B2', 'WR', 'TB0', 'L', 'HYB']
    r = roles('tied:p:ps:mlp=c.json')
    assert 'HYB' in r and r['T0'] is None
    assert roles(*base, override='HYB=ST-x')['HYB'] == 'ST-x'
    assert roles(*base, override='TB0=ST-y')['TB0'] == 'ST-y' and 'HYB' not in roles(*base, override='TB0=ST-y')
    with pytest.raises(SystemExit, match='HYB'):
        roles(*base, override='XX=ST-z')


def test_hyb221_label_tag_and_reference_from_the_real_e024_records():
    """Read-only on the campaign records (skipped where they are absent): the HYB subject of the E028 command resolves
    to E024's row label and tag at ViT-L depth, passes harness.hyb_checks on the plan's recorded ViT-L geometry with
    the 7,343,616 credit, and its reference row records the registered backbone sha256 (no model is loaded)."""
    X = Path('/Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/campaigns/v5_macos_20261216/experiments')
    cap = X / 'VOD-E024_composed_cap' / 'composed.json'
    ref = X / 'VOD-E024_eval' / f'{SF.HYB221_LABEL}_dev'
    if not (cap.is_file() and (ref / 'harness_row.json').is_file() and (X / 'VOD-E018_wridge_plan').is_dir()):
        pytest.skip('campaign records not present')
    s = SF.parse_subject(f'tied:{X}/VOD-E018_wridge_plan:ps:mlp={cap}:wplan={X}/VOD-E018_wridge_plan:'
                         'wname=Wobs-global+ridge:wblocks=0')
    pre = SF.preflight_hyb(s, HA.TOKENS, X / 'nonexistent_manifest.jsonl', 'cpu')
    assert pre['label'] == SF.HYB221_LABEL and pre['tag'] == 'ST-' + SF.HYB221_LABEL[len('vitl-'):]
    assert pre['hp']['file_sha256'] == SF.HYB221_COMPOSED_SHA256 and pre['hp']['width_credit'] == 7_343_616
    assert pre['spec'].mlp_plan_digest == SF.HYB221_MLP_PLAN_DIGEST
    assert pre['spec'].rank_map_digest == SF.HYB221_RANK_MAP_DIGEST and pre['dims']['depth'] == 24
    href = json.loads((ref / 'harness_row.json').read_text())['identity']
    assert href['spec'] == pre['spec'].label and href['label'] == SF.HYB221_LABEL
    assert SF.ref_backbone_sha(ref) == SF.HYB221_BACKBONE_SHA256 == href['backbone_sha256']
    assert href['stats_ids_sha256'] == SF.HYB221_STATS_IDS_SHA256
    assert href['hyb_ridge']['split_sha256'] == SF.HYB221_SPLIT_SHA256
    assert href['width_plan_sha256'] == HA.E018_WRIDGE_PLAN_SHA256 and href['width_plan_name'] == HA.E018_WRIDGE_PLAN_NAME
    assert href['compressed_backbone'] == pre['hp']['planned_trunk_net'] <= HA.HYB221_CAP


# ----------------------------------------------------------------------------------------------------------------------
# Review A (A27): the release of the HYB moments at its guard call; a HYB subject with deviations makes H28e descriptive
# ----------------------------------------------------------------------------------------------------------------------
def test_hyb_build_releases_every_moment_and_tie_statistic_at_its_release_guard(sw, monkeypatch, tmp_path):
    """build_hyb's two guard calls bracket the release: at 'HYB fc2-input moments' every fc2-input moment accumulator
    (collect_mlp_moments m2: the ViT-L 3.76 GB), every BlockMoments view and every tie-statistics tensor is alive; at
    'HYB build (moments released)' none is (before the splice, the count checks and the backbone digest). The
    end-to-end test above tracks only the moments' n / mean arrays, after build_hyb has returned."""
    rplan = THF._plan(sw, 'ridge', keep=HYB_KEEP)
    model = THF.tiny_teacher_n(SEEDS['moge2_vitl'])
    cap = tmp_path / 'cap.json'
    _hyb_composed(cap, model, credit=_hyb_cut(model))
    teacher = HA.load_teacher('cpu')
    s = SF.resolve_subject(SF.parse_subject(f'tied:{rplan}:ps:rank=2:mlp={cap}:wplan={rplan}:wname=Wobs-uniform+ridge:'
                                            'wblocks=0'), teacher, TOK, sw['man'], 'cpu')
    refs = dict(m2=[], views=[], C=[])
    orig_hs, orig_ct = HA.hyb_statistics, HA.collect_tie_stats

    def spy_hs(*a, **k):
        out = orig_hs(*a, **k)
        refs['m2'].extend(weakref.ref(t) for per in out['mom']['m2'] for t in per.values())
        refs['views'].extend(weakref.ref(x) for x in (out['full'], out['ridge']['fit'], out['ridge']['val']))
        return out

    def spy_ct(*a, **k):
        out = orig_ct(*a, **k)
        C = out[0] if isinstance(out, tuple) else out
        refs['C'].extend(weakref.ref(t) for per in C.values() for t in per.values())
        return out
    monkeypatch.setattr(HA, 'hyb_statistics', spy_hs)
    monkeypatch.setattr(HA, 'collect_tie_stats', spy_ct)
    at = {}

    def guard(where):
        at[where] = {k: sum(r() is not None for r in v) for k, v in refs.items()}
    sbb, ident = SF.build_hyb(teacher, s, TOK, sw['man'], 'cpu', guard=guard)
    n = {k: len(v) for k, v in refs.items()}
    assert all(n.values()) and list(at) == ['HYB fc2-input moments', 'HYB build (moments released)']
    assert at['HYB fc2-input moments'] == n
    assert at['HYB build (moments released)'] == {k: 0 for k in refs}
    assert ident['harness_label'] == s['harness_label'] and ident['backbone_params'] == HA.count_params(sbb)


def test_hyb_subject_with_deviations_is_admitted_but_h28e_is_descriptive(sw):
    """A HYB subject that is not the registered HYB221 construction (here: the tiny world's own rank, composed file,
    splice, statistics frames and split; the registration constants are NOT pointed at them) is still admitted when it
    reproduces its reference row, but its subject.json lists the deviations and H28e carries them and is descriptive
    (never confirmatory); H28a does not inherit them."""
    rplan = THF._plan(sw, 'ridge', keep=HYB_KEEP)
    wname = 'Wobs-uniform+ridge'
    model = THF.tiny_teacher_n(SEEDS['moge2_vitl'])
    cap = sw['tmp'] / 'cap.json'
    _hyb_composed(cap, model, credit=_hyb_cut(model))
    res_e = _hyb_eval(sw, rplan, wname, cap)
    hrow = next(r for r in res_e['rows'] if HA.MLP_PLAN_PREFIX in r['label'])
    ref = Path(hrow['per_image']).parent
    tag = 'ST-' + hrow['label'][len('vitl-'):]
    hs_ = f'tied:{rplan}:ps:rank=2:mlp={cap}:wplan={rplan}:wname={wname}:wblocks=0'
    rc, d = _sf(sw, 'VOD-E9HR_hybdev', f'tied:{rplan}:ps:rank=2', hs_,
                extra=('--g28-ratio', '10', '--ref', f'{tag}={ref}'), views=2)
    s = _summary(d)
    assert rc == 0 and s['status'] == 'complete', s['error']
    r = s['result']['subjects'][tag]
    assert r['status'] == 'read' and r['admission']['passed'] is True
    assert r['checks']['frozen_vs_reference']['identical'] is True
    dev = json.loads((d / 'subjects' / tag / 'subject.json').read_text())['identity']['deviations']
    assert len(dev) == 5, dev
    for why in ('ps tie of F9 r101', 'VOD-E024_composed_cap', 'VOD-E018_wridge_plan', 'statistics frames',
                'split sha256'):
        assert sum(why in x for x in dev) == 1, (why, dev)
    rc, a = _analyze(d, '--h28')
    assert rc == 0, a['error']
    hs = {h['id']: h for h in a['result']['hypotheses']}
    he = hs['H28e']
    assert he['verdict'] in ('supported', 'refuted', 'inconclusive') and he['subject_deviations'] == dev
    assert any('HYB subject deviations' in x for x in he['descriptive']) and he['confirmatory'] is False
    assert 'subject_deviations' not in hs['H28a'] and not any('HYB' in x for x in hs['H28a'].get('descriptive') or [])


# ----------------------------------------------------------------------------------------------------------------------
# A27 reviewer B (mutation tests of the HYB subject): each test below kills mutants of scalefit.py's HYB code that the
# tests above let survive (mutant table: scratchpad a27/hyb_review_b.md)
# ----------------------------------------------------------------------------------------------------------------------
def test_a27_b_identity_vs_reference_names_every_differing_or_one_sided_field(tmp_path):
    """identity_vs_reference (the recorded field-by-field diagnostic): a differing value and a field present on one side
    only are mismatches (all_equal False, listed in mismatched); 'teacher' and keys outside HYB_REF_KEYS are not
    compared ('teacher' is reported apart); a reference row without harness_row.json is not available."""
    ref = tmp_path / 'ref'
    ref.mkdir()
    rid = dict(label='vitl-F9r2w+ps+mpx', spec='F9|svd2', stats_sha256='1' * 64, backbone_sha256='2' * 64,
               hyb_moments_sha256='3' * 64, width_blocks=[0], hyb_ridge=dict(grid=[1e-06, 1.0], salt='s'),
               teacher='injected:a', gate=dict(passed=True))
    (ref / 'harness_row.json').write_text(json.dumps(dict(identity=rid)))
    mine = dict(rid, teacher='injected:b', gate=None)
    r = SF.identity_vs_reference(dict(harness_identity=mine), ref)
    assert r['available'] is True and r['all_equal'] is True and r['mismatched'] == []
    assert set(r['fields']) == {'label', 'spec', 'stats_sha256', 'backbone_sha256', 'hyb_moments_sha256',
                                'width_blocks', 'hyb_ridge'}
    assert r['teacher'] == dict(subject='injected:b', reference='injected:a')
    r = SF.identity_vs_reference(dict(harness_identity=dict(mine, backbone_sha256='4' * 64)), ref)
    assert r['all_equal'] is False and r['mismatched'] == ['backbone_sha256']
    assert r['fields']['backbone_sha256'] == dict(subject='4' * 64, reference='2' * 64, equal=False)
    r = SF.identity_vs_reference(dict(harness_identity={k: v for k, v in mine.items() if k != 'hyb_moments_sha256'}),
                                 ref)
    assert r['all_equal'] is False and r['mismatched'] == ['hyb_moments_sha256']
    assert r['fields']['hyb_moments_sha256'] == dict(subject=None, reference='3' * 64, equal=False)
    r = SF.identity_vs_reference(dict(harness_identity=dict(mine, composed_sha256='5' * 64)), ref)
    assert r['all_equal'] is False and r['mismatched'] == ['composed_sha256']
    r = SF.identity_vs_reference(dict(harness_identity=dict(mine, hyb_ridge=dict(grid=[1e-06, 2.0], salt='s'))), ref)
    assert r['all_equal'] is False and r['mismatched'] == ['hyb_ridge']
    (ref / 'harness_row.json').unlink()
    assert SF.identity_vs_reference(dict(harness_identity=mine), ref)['available'] is False


def test_a27_b_one_composed_file_per_subject_and_the_subjects_tie_metric(sw, tmp_path):
    """mlp= takes exactly one composed.json (harness --tied-mlp-plan accepts FILE,FILE2, one HYB row each; a scalefit
    subject is one row): two files are refused before anything is built. The HYB spec, label and tag carry the
    subject's tie metric (psc stays psc), and a meanC subject is refused by harness eval's own option check."""
    model = THF.tiny_teacher_n(SEEDS['moge2_vitl'])
    cut = _hyb_cut(model)
    cap, cap2 = tmp_path / 'cap.json', tmp_path / 'cap2.json'
    _hyb_composed(cap, model, credit=cut)
    _hyb_composed(cap2, model, credit=cut, rank_pairs={'3-4': {'qkv': 1}})
    plan = _fake_plan_record(tmp_path / 'plan', model)
    sp = f':wplan={tmp_path / "wp"}:wname=x:wblocks=0'
    with pytest.raises(ValueError, match='exactly one composed.json'):
        SF.preflight_hyb(SF.parse_subject(f'tied:{plan}:ps:rank=2:mlp={cap},{cap2}{sp}'), TOK, sw['man'], 'cpu')
    one = SF.preflight_hyb(SF.parse_subject(f'tied:{plan}:ps:rank=2:mlp={cap}{sp}'), TOK, sw['man'], 'cpu')
    pre = SF.preflight_hyb(SF.parse_subject(f'tied:{plan}:psc:rank=2:mlp={cap}{sp}'), TOK, sw['man'], 'cpu')
    assert one['spec'].tie_metric == 'ps' and pre['spec'].tie_metric == 'psc'
    assert '+psc+' in pre['label'] and '+psc+' not in one['label'] and pre['tag'] != one['tag']
    assert pre['tag'].endswith('+wb0') and pre['tag'] == 'ST-' + pre['label'][len('vitl-'):]
    with pytest.raises(ValueError, match='exactly one tie metric, ps or psc'):
        SF.preflight_hyb(SF.parse_subject(f'tied:{plan}:meanC:rank=2:mlp={cap}{sp}'), TOK, sw['man'], 'cpu')


def test_a27_b_two_hyb_subjects_keep_an_unresolved_hyb_role(tmp_path):
    """Several HYB subjects: the HYB role exists but is unresolved (so analyze --h28 reports H28e as not estimable and
    asks for --roles HYB=<tag>), never silently absent; --roles HYB= resolves it."""
    (tmp_path / 'config.json').write_text(json.dumps(dict(subject=[
        'vitl', 'tied:p:ps:mlp=cap.json:wplan=w:wname=n:wblocks=0', 'tied:p:ps:mlp=iso.json:wplan=w:wname=n:wblocks=0'])))
    r = SF.h28_roles(tmp_path, None)
    assert list(r) == ['T0', 'B2', 'WR', 'TB0', 'L', 'HYB'] and r['HYB'] is None and r['TB0'] is None
    assert SF.h28_roles(tmp_path, 'HYB=ST-a')['HYB'] == 'ST-a'


def test_a27_b_unspliced_hyb_release_firewall_deviations_disclosures_and_admission(sw, monkeypatch):
    """An unspliced HYB subject (a composed file without width credit that composes pair 3-4 only) against harness
    eval's unspliced HYB row, the registration constants NOT pointed at the tiny inputs:
    - the fc2-input moments cover the composed blocks only (harness get_hstats; the tie statistics every tied block),
      and the harness identity equals the eval row's field for field;
    - in each build the memory guard runs after the moments are collected (moments alive) and right after their
      release (no moment array alive), and the statistics frames pass the firewall;
    - the identity lists one labelled departure from the registered HYB221 each (rank, composed file, no splice,
      statistics frames, split, plan run status), and analyze --h28 makes H28e descriptive with them, with the
      co-primary multiplicity, the Amendment 27 section 2 selection disclosure (also in report.txt) and the registration;
    - two HYB subjects: H28e present, not estimable, with the --roles hint; no HYB subject: no H28e, no disclosure;
    - an unspliced HYB whose frozen read differs from its reference in one scored cell is not admitted (no +SPR /
      +SPRb) and H28e is not run."""
    rplan = THF._plan(sw, 'ridge', keep=HYB_KEEP)
    model = THF.tiny_teacher_n(SEEDS['moge2_vitl'])
    nocr = sw['tmp'] / 'nocredit_34.json'
    spec, n = _hyb_composed(nocr, model, plan={'3-4': HYB_LOSSY['3-4']})
    root = sw['tmp'] / 'heval_a27b'
    argv = ['eval', '--manifest', str(sw['man']), '--plan', str(rplan), '--tokens', str(TOK), '--device', 'cpu',
            '--exp-id', 'VOD-E925', '--name', 'hybu', '--experiments-root', str(root), '--bench-repeats', '0',
            '--memlog', 'off', '--warmup', '0', '--dump-root', str(root / 'dumps'), '--no-controls', '--no-w-row',
            '--tied', '--tied-rank', '2', '--tied-metrics', 'ps', '--tied-mlp-plan', str(nocr)]
    assert HA.execute(HA.build_parser().parse_args(argv), argv, {'vitl': THF.tiny_teacher_n(SEEDS['moge2_vitl'])}) == 0
    res_e = json.loads((root / 'VOD-E925_hybu' / 'summary.json').read_text())['result']
    hrow = next(r for r in res_e['rows'] if HA.MLP_PLAN_PREFIX in r['label'])
    assert hrow['label'] == HA.hyb_label(spec)                  # unspliced: no '+wb' suffix
    ref = Path(hrow['per_image']).parent
    href = json.loads((ref / 'harness_row.json').read_text())['identity']
    assert href['compressed_backbone'] == n and 'width_blocks' not in href
    tag = 'ST-' + hrow['label'][len('vitl-'):]
    live, guards, fw = [], [], dict(n=0, in_build=[])
    orig_hs, orig_guard, orig_fw = HA.hyb_statistics, SF.ScaleFit.guard, HF.check_firewall
    orig_build, orig_lp = SF.build_hyb, HA.load_plan

    def spy_hs(*a, **k):
        out = orig_hs(*a, **k)
        mom = out['mom']
        live.extend(weakref.ref(v) for v in mom.values() if isinstance(v, (np.ndarray, torch.Tensor)))
        live.extend(weakref.ref(t) for per in mom['m2'] for t in per.values())
        return out

    def spy_guard(self, where):
        gc.collect()
        guards.append((where, sum(r() is not None for r in live)))
        return orig_guard(self, where)

    def spy_fw(*a, **k):
        fw['n'] += 1
        return orig_fw(*a, **k)

    def spy_build(*a, **k):
        n0 = fw['n']
        out = orig_build(*a, **k)
        fw['in_build'].append(fw['n'] - n0)
        return out

    def spy_lp(*a, **k):                # the plan run as not complete (a recorded deviation of the HYB subject)
        plans, means, info, fc2 = orig_lp(*a, **k)
        return plans, means, dict(info, summary_status='running'), fc2
    monkeypatch.setattr(HA, 'hyb_statistics', spy_hs)
    monkeypatch.setattr(SF.ScaleFit, 'guard', spy_guard)
    monkeypatch.setattr(HF, 'check_firewall', spy_fw)
    monkeypatch.setattr(SF, 'build_hyb', spy_build)
    monkeypatch.setattr(HA, 'load_plan', spy_lp)
    hs_ = f'tied:{rplan}:ps:rank=2:mlp={nocr}'
    rc, d = _sf(sw, 'VOD-E9HU_unsp', hs_, extra=('--g28-ratio', '10', '--ref', f'{tag}={ref}'), views=2)
    s = _summary(d)
    assert rc == 0 and s['status'] == 'complete', s['error']
    r = s['result']['subjects'][tag]
    assert r['status'] == 'read' and r['admission']['passed'] is True and r['admission']['frozen_vs_reference_identical']
    ivr = r['admission']['identity_vs_reference']
    assert ivr['all_equal'] is True and 'hyb_moments_sha256' in ivr['fields'], ivr['mismatched']
    for arm in ('SPR', 'SPRb'):
        assert (d / 'reads' / f'{d.name}-{tag}{SF.ARM_SUFFIX[arm]}_dev' / 'per_image.csv').is_file()
    ident = json.loads((d / 'subjects' / tag / 'subject.json').read_text())['identity']
    assert ident['hyb_statistics']['blocks'] == [3, 4] and ident['stats_blocks'] == [1, 2, 3, 4]
    assert ident['hyb_moments_sha256'] == href['hyb_moments_sha256'] and ident['width_splice'] is None
    # memory guard after the moments (alive) and right after their release (none alive); firewall in each build
    assert [w for w, _ in guards if w.startswith('HYB ')] == ['HYB fc2-input moments', 'HYB build (moments released)'] * 2
    for i, (w, nlive) in enumerate(guards):
        if w == 'HYB fc2-input moments':
            assert nlive > 0 and guards[i + 1] == ('HYB build (moments released)', 0), guards
    assert fw['in_build'] == [1, 1]
    wh = [w for w, _ in guards]
    assert f'{tag} features' in wh and wh.index('HYB build (moments released)') < wh.index(f'{tag} features')
    # one labelled departure from the registered HYB221 each
    dev = ident['deviations']
    whys = ('ps tie of F9 r101', 'VOD-E024_composed_cap', 'no width splice', 'statistics frames', 'split sha256',
            'plan run status running')
    assert len(dev) == len(whys) and all(sum(w in x for x in dev) == 1 for w in whys), dev
    rc, a = _analyze(d, '--h28')
    assert rc == 0, a['error']
    res = a['result']
    assert res['roles']['HYB'] == tag and res['roles']['TB0'] is None and res['roles']['T0'] is None
    hs = {h['id']: h for h in res['hypotheses']}
    he = hs['H28e']
    assert he['verdict'] in ('supported', 'refuted', 'inconclusive') and he['subject_deviations'] == dev
    assert 'HYB subject deviations (not the registered HYB221 construction)' in he['descriptive']
    assert he['confirmatory'] is False and he['registration'] == SF.REGISTRATION_HYB
    assert hs['H28a']['co_primary_with'] == 'H28e' and he['co_primary_with'] == 'H28a'
    assert res['multiplicity'] == SF.MULTIPLICITY_H28 and 'Amendment 27 section 2' in res['selection_disclosure']
    rep = (d / 'analysis_h28' / 'report.txt').read_text()
    assert SF.MULTIPLICITY_H28 in rep and res['selection_disclosure'] in rep
    # a void run: H28e not run, its whole estimate moved to descriptive_estimate (none left at the top level)
    spj = d / 'summary.json'
    keep_s = spj.read_text()
    j = json.loads(keep_s)
    j['result']['pipeline'] = dict(j['result'].get('pipeline') or {}, void=True)
    try:
        spj.write_text(json.dumps(j))
        rc, av = _analyze_to(d, d / 'analysis_void')
    finally:
        spj.write_text(keep_s)
    hv = {h['id']: h for h in av['result']['hypotheses']}['H28e']
    assert rc == 0 and hv['verdict'] == 'not_run' and hv['cause'] == 'void' and hv['confirmatory'] is False
    est = ('point', 'lb95', 'ub95', 'status', 'point_lp', 'lb95_lp', 'ub95_lp', 'by_mode', 'dev_dl')
    assert [k for k in est if k in hv] == [] and hv['descriptive_estimate']['point_lp'] == he['point_lp']
    assert hv['descriptive_estimate']['verdict'] == he['verdict'] and hv['subject_deviations'] == dev
    # two HYB subjects (H28e not estimable, --roles hint) and none (the outputs of before: no H28e, no disclosure)
    cfgp = d / 'config.json'
    keep = cfgp.read_text()
    cfg = json.loads(keep)
    try:
        cfgp.write_text(json.dumps(dict(cfg, subject=list(cfg['subject']) +
                                        [f'tied:{rplan}:ps:rank=2:mlp={sw["tmp"] / "other.json"}'])))
        rc, a2 = _analyze_to(d, d / 'analysis_two')
        h2 = {h['id']: h for h in a2['result']['hypotheses']}
        assert rc == 0 and a2['result']['roles']['HYB'] is None and h2['H28e']['verdict'] == 'not_estimable'
        assert '--roles HYB=' in h2['H28e']['reason'] and h2['H28a']['co_primary_with'] == 'H28e'
        cfgp.write_text(json.dumps(dict(cfg, subject=['vitl'])))
        rc, a3 = _analyze_to(d, d / 'analysis_nohyb')
        r3 = a3['result']
        assert rc == 0 and 'HYB' not in r3['roles'] and 'H28e' not in {h['id'] for h in r3['hypotheses']}
        assert 'multiplicity' not in r3 and 'selection_disclosure' not in r3
        assert 'co_primary_with' not in r3['hypotheses'][0]
        assert SF.MULTIPLICITY_H28 not in (d / 'analysis_nohyb' / 'report.txt').read_text()
    finally:
        cfgp.write_text(keep)
    # an unspliced HYB whose frozen read differs in one scored cell: not admitted, nothing more read, H28e not run
    bad = sw['tmp'] / 'badref_unspliced'
    shutil.copytree(ref, bad)
    rows_b = _csv(bad / 'per_image.csv')
    k = next(i for i, x in enumerate(rows_b) if x['status'] == 'ok')
    rows_b[k]['oracle_absrel'] = repr(float(rows_b[k]['oracle_absrel']) * (1 + 1e-9))
    with (bad / 'per_image.csv').open('w', newline='') as fh:
        wr = csv.DictWriter(fh, list(rows_b[0]), lineterminator='\n')
        wr.writeheader()
        wr.writerows(rows_b)
    rc, d2 = _sf(sw, 'VOD-E9HU_unspbad', hs_, extra=('--g28-ratio', '10', '--ref', f'{tag}={bad}'), views=2)
    r2 = _summary(d2)['result']['subjects'][tag]
    assert rc == 0 and r2['status'] == 'not_admitted' and r2['admission']['passed'] is True
    assert r2['admission']['frozen_vs_reference_identical'] is False
    assert r2['checks']['frozen_vs_reference']['mismatched_columns'] == {'oracle_absrel': 1}
    assert not list((d2 / 'reads').glob(f'*{tag}+SPR*'))
    rc, a4 = _analyze(d2, '--h28')
    h4 = {h['id']: h for h in a4['result']['hypotheses']}['H28e']
    assert rc == 0 and h4['verdict'] == 'not_run' and h4['cause'] == 'not_admitted'


def test_a27_b_build_rechecks_the_width_credit_against_the_real_splice_before_any_statistics(sw, monkeypatch, tmp_path):
    """The pre-run check takes the composed file's width credit as the splice's removed parameters (no model); the build
    re-checks it with harness.hyb_checks against the REAL splice (load_width_splice), before any statistics are
    collected: a credit that is not the splice's removed-parameter count is refused with harness's R4 message, and no
    tie statistics or fc2-input moments are computed."""
    rplan = THF._plan(sw, 'ridge', keep=HYB_KEEP)
    model = THF.tiny_teacher_n(SEEDS['moge2_vitl'])
    cut = _hyb_cut(model)
    off = tmp_path / 'credit_off.json'
    _hyb_composed(off, model, credit=cut - 1)
    teacher = HA.load_teacher('cpu')
    s = SF.resolve_subject(SF.parse_subject(f'tied:{rplan}:ps:rank=2:mlp={off}:wplan={rplan}:wname=Wobs-uniform+ridge:'
                                            'wblocks=0'), teacher, TOK, sw['man'], 'cpu')
    calls = []
    monkeypatch.setattr(HA, 'hyb_statistics', lambda *a, **k: calls.append('moments'))
    monkeypatch.setattr(HA, 'collect_tie_stats', lambda *a, **k: calls.append('tie statistics'))
    with pytest.raises(ValueError, match=f"width credit {cut - 1:,} != the width splice's removed parameters {cut:,}"):
        SF.build_hyb(teacher, s, TOK, sw['man'], 'cpu')
    assert calls == []
