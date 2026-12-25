"""CPU-only tests for research_reset/vodepth/teacher_eval.py: synthetic depth maps, a synthetic exact point-map
teacher, a tiny random-weight MoGe-2-shaped model (no weights, no data, no downloads) and the analysis maths."""
import csv
import hashlib
import json
import math
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from research_reset.data.interface import group_bucket
from research_reset.vodepth import teacher_eval as te

_GROUPS = {}


def _grp(fam, split, g):
    """A group name whose group_bucket(fam, ., 'vod1') lies in `split`'s R15 P0.4 range (buckets are recomputed by
    teacher_eval, never trusted from a file)."""
    key = (fam, split, str(g))
    if key not in _GROUPS:
        lo, hi = te.BUCKET_RANGES[split]
        n = 0
        while not lo <= group_bucket(fam, f'{g}-{n}', 'vod1') <= hi:
            n += 1
        _GROUPS[key] = f'{g}-{n}'
    return _GROUPS[key]


# ---------------------------------------------------------------------------------------------------------------
# scoring with known answers
# ---------------------------------------------------------------------------------------------------------------

def _gt(h=30, w=40, seed=0):
    rng = np.random.default_rng(seed)
    return rng.uniform(1.0, 10.0, (h, w))


def test_scaled_gt_known_answers():
    gt = _gt()
    row, sk = te.score_depth(2.0 * gt, np.ones_like(gt, bool), gt)
    assert row['status'] == 'ok' and row['n'] == gt.size and row['coverage'] == 1.0 and row['n_excluded'] == 0
    assert row['raw_absrel'] == pytest.approx(1.0, abs=1e-12)
    assert row['signed_log'] == pytest.approx(math.log(2.0), abs=1e-12)        # > 0: prediction too far
    assert row['mean_log'] == pytest.approx(math.log(2.0), abs=1e-12)
    assert row['oracle_absrel'] == pytest.approx(0.0, abs=1e-12)               # scaled GT: zero shape error
    assert row['s_i'] == pytest.approx(-math.log(2.0), abs=1e-12)              # the correction, opposite sign
    assert row['medalign_absrel'] == pytest.approx(0.0, abs=1e-12)
    assert row['delta1'] == 0.0
    assert len(sk) == te.SKETCH_BINS and np.allclose(sk, 2.0)
    from research_reset.evaluation.metrics import optimal_log_scale
    assert row['s_i'] == pytest.approx(optimal_log_scale(2.0 * gt.ravel(), gt.ravel()), abs=1e-12)


def test_signed_log_is_lower_median_on_gt_and_validity_mask():
    h, w = 20, 30
    gt = _gt(h, w, 1)
    gt[0, :10] = np.inf            # invalid GT: excluded everywhere
    gt[1, :5] = 0.0
    gt[2, :3] = np.nan
    rng = np.random.default_rng(2)
    e = rng.normal(0.0, 0.2, (h, w))
    pred = gt * np.exp(e)
    valid = np.ones((h, w), bool)
    valid[10:, :] = False
    pred[5, 5] = np.nan            # non-finite prediction: excluded, counted
    row, _ = te.score_depth(pred, valid, gt)
    gv = np.isfinite(gt) & (gt > 0)
    m = gv & valid & np.isfinite(pred)
    es = np.sort(e[m])
    assert row['n_gt'] == int(gv.sum()) and row['n'] == int(m.sum()) and row['n_excluded'] == int(gv.sum() - m.sum())
    assert row['coverage'] == pytest.approx(m.sum() / gv.sum())
    assert row['signed_log'] == pytest.approx(es[(len(es) - 1) // 2], abs=1e-12)
    assert row['raw_absrel'] == pytest.approx(np.mean(np.abs(np.exp(e[m]) - 1)), abs=1e-12)
    r = np.exp(e[m])
    assert row['delta1'] == pytest.approx(np.mean(np.maximum(r, 1 / r) < 1.25), abs=1e-12)


def test_oracle_scalar_is_the_absrel_minimiser_and_exact_curve():
    rng = np.random.default_rng(3)
    gt = _gt(25, 25, 4)
    pred = gt * np.exp(0.3 + rng.normal(0, 0.15, gt.shape))
    row, _ = te.score_depth(pred, np.ones_like(gt, bool), gt)
    r = np.sort((pred / gt).ravel())
    grid = np.linspace(-1, 0.5, 30001)
    brute = np.array([np.mean(np.abs(np.exp(k) * r - 1)) for k in grid[::100]])
    assert np.allclose(te.exact_curve(r, grid[::100]), brute, atol=1e-12)
    assert row['oracle_absrel'] <= brute.min() + 1e-12
    assert te.exact_curve(r, np.array([row['s_i']]))[0] == pytest.approx(row['oracle_absrel'], abs=1e-12)
    assert row['oracle_absrel'] <= row['medalign_absrel'] + 1e-12 <= row['raw_absrel'] + 1e-12


def test_too_few_pixels_fails_not_dropped():
    # regression: the registered minimum is 50 scored pixels (VOD-PREREG section 6; dev_eval._metrics, S7 score.py),
    # not the 10 of metrics.score
    assert te.MIN_PIXELS == 50
    gt = _gt(10, 10)
    mv = np.zeros_like(gt, bool)
    mv.ravel()[:49] = True
    row, sk = te.score_depth(gt, mv, gt)
    assert row['status'] == 'fail' and 'too_few_pixels(49<50)' == row['reason'] and len(sk) == 0
    mv.ravel()[49] = True
    assert te.score_depth(gt, mv, gt)[0]['status'] == 'ok'                      # REG minimum: 50 pixels
    for sub in ('run', 'analyze'):
        extra = ['--model', 'vitl', '--tokens', '1', '--frames', 'f', '--out', 'o'] if sub == 'run' else \
            ['--runs', 'x', '--out', 'o', '--t-off', '3600']
        assert te.parser().parse_args([sub, *extra]).min_pixels == 50


def test_sketch_curve_matches_exact_curve():
    rng = np.random.default_rng(5)
    r = np.sort(np.exp(rng.normal(0.1, 0.25, 7000)))
    grid = np.linspace(-0.8, 0.6, 141)
    approx = te.sketch_curve(te.bin_means(r, 256), len(r), grid)
    assert np.max(np.abs(approx - te.exact_curve(r, grid))) < 2e-4


def test_focal_conventions_round_trip():
    for fx_n, (h, w) in ((0.8, (30, 40)), (1.3, (480, 640)), (0.55, (640, 480))):
        fov = te.fov_x_from_normalized(fx_n)
        a = w / h
        focal = a / math.sqrt(1 + a * a) / math.tan(math.radians(fov) / 2)   # moge v2.infer, known fov_x
        assert te.focal_from_moge(focal, h, w) == pytest.approx(fx_n, rel=1e-12)
        assert te.moge_focal_from_fx(fx_n, h, w) == pytest.approx(focal, rel=1e-12)


def test_cap_area_matches_dev_eval_rule():
    x = torch.rand(1, 3, 1000, 1500)
    y = te.cap_area(x, 400_000)
    f = math.sqrt(400_000 / (1000 * 1500))
    assert tuple(y.shape[-2:]) == (int(round(1000 * f)), int(round(1500 * f))) and y.shape[-2] * y.shape[-1] <= 400_000
    small = torch.rand(1, 3, 300, 400)
    assert te.cap_area(small, 400_000) is small and te.cap_area(x, 0) is x


def test_weighted_median_rows_matches_project_rule():
    rng = np.random.default_rng(9)
    v = rng.normal(size=37)
    W = rng.integers(0, 4, size=(20, 37)).astype(float)
    W[:, 0] += 1
    _, med = te.wmedian_rows(v, W)
    for i in range(20):
        assert med[i] == te.weighted_median(v, W[i])


# ---------------------------------------------------------------------------------------------------------------
# rules and bands
# ---------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('lb,ub,code', [
    (0.1, 0.89, 'ub_lt_0.9'), (-3.0, 0.0, 'ub_lt_0.9'), (0.5, 0.9, 'ub_lt_1.3'), (1.0, 1.29, 'ub_lt_1.3'),
    (1.0, 1.3, 'between'), (1.61, 3.0, 'between'), (1.62, 3.0, 'lb_ge_1.62'), (1.9, 2.5, 'lb_ge_1.62'),
    (1.93, 2.5, 'lb_ge_1.93'), (5.0, 9.0, 'lb_ge_1.93'), (float('nan'), 1.0, 'not_estimable'),
])
def test_decision_bands(lb, ub, code):
    assert te.decision_band(lb, ub)[0] == code


def test_lower_band_decides():
    assert te.lower_band('lb_ge_1.93', 'between') == 'between'
    assert te.lower_band('lb_ge_1.62', 'lb_ge_1.93') == 'lb_ge_1.62'
    assert te.lower_band('between', 'ub_lt_0.9') == 'ub_lt_0.9'
    assert te.lower_band('lb_ge_1.62', 'not_estimable') == 'lb_ge_1.62'
    assert te.lower_band('not_estimable', 'ub_lt_0.9') == 'not_estimable'


def test_band_record_uses_percent_of_natural_log():
    b = te.band_record(dict(point=0.017, lb95=0.0163, ub95=0.02))
    assert b['code'] == 'lb_ge_1.62' and b['lb_pct'] == pytest.approx(1.63)
    assert te.band_record(dict(point=0.01))['code'] == 'not_estimable'
    assert te.band_record(dict(point=None))['code'] == 'not_estimable'


def test_tstar_rule():
    assert te.tstar_rule(1.025, 1.0)['t_star'] == 1800
    assert te.tstar_rule(1.0, 1.021)['t_star'] == 1800
    assert te.tstar_rule(1.02, 1.019)['t_star'] == 1200          # "more than 2% worse" is strict
    assert te.tstar_rule(None, 1.0)['decided'] is False


# ---------------------------------------------------------------------------------------------------------------
# analysis on synthetic runs (per_image.csv + sketch.jsonl + per-pixel dumps + config.json, as `run` writes them)
# ---------------------------------------------------------------------------------------------------------------

FAMS = ('Argoverse2', 'Taskonomy')
N_L, N_B = 330_901_544, 104_000_000          # parameter counts used only by the synthetic CAP-LEDGER check


def _two_point(b, a, n_side=32):
    """GT 3 m; half the pixels at ratio exp(b - a), half at exp(b + a) (alternating)."""
    gt = np.full((n_side, n_side), 3.0)
    e = np.where(np.arange(gt.size).reshape(gt.shape) % 2 == 0, -a, a)
    return gt * np.exp(b + e), gt


def _write_run(folder: Path, model, tokens, split, frames, kc=1.0, invalid=None, fail_ids=(), params=None,
               dtype='float32'):
    """frames: list of (id, family, group, pred, gt). Writes the artifacts `run` writes. `invalid` maps a frame id to a
    number of leading pixels made invalid (NaN) in the U and K readouts; `fail_ids` rows are written as failures."""
    folder.mkdir(parents=True, exist_ok=True)
    dump_dir = folder / 'dumps'
    dump_dir.mkdir(exist_ok=True)
    with (folder / 'per_image.csv').open('w', newline='') as fh, (folder / 'sketch.jsonl').open('w') as sk:
        w = csv.DictWriter(fh, te.FIELDS, extrasaction='ignore', lineterminator='\n')
        w.writeheader()
        for fid, fam, grp, pred, gt in frames:
            grp = _grp(fam, split, grp)
            base = dict(id=fid, family=fam, group=grp, split=split, bucket=group_bucket(fam, grp, 'vod1'), model=model,
                        tokens=tokens)
            if fid in fail_ids:
                for mode in te.MODES:
                    w.writerow(dict(base, mode=mode, status='fail', reason='RuntimeError: synthetic'))
                continue
            pred = pred.copy()
            if invalid and fid in invalid:
                pred.ravel()[:invalid[fid]] = np.nan
            dump = {}
            for mode in te.MODES:
                p = pred * (kc if mode == 'Kc' else 1.0)
                row, s = te.score_depth(p, np.isfinite(p), gt)
                w.writerow(dict(row, **base, mode=mode, kc_factor=kc if mode == 'Kc' else float('nan')))
                sk.write(json.dumps(dict(id=fid, model=model, tokens=tokens, split=split, mode=mode, n=row['n'],
                                         r=[float(f'{v:.9g}') for v in s])) + '\n')
                with np.errstate(invalid='ignore'):
                    dump[mode] = np.log(p / gt)[np.isfinite(gt) & (gt > 0)]
            te.write_dump(dump_dir / f'{fid}.npz', dump, gt, dtype)
    (folder / 'config.json').write_text(json.dumps(dict(dump_dir=str(dump_dir), decode_grid='image', max_area=400000,
                                                        device='cpu')))
    (folder / 'environment.json').write_text(json.dumps(dict(teacher=dict(params=params or
                                                                          (N_L if model == 'vitl' else N_B)))))
    return folder / 'per_image.csv'


def _frames(prefix, b, a, bias=None):
    out = []
    for fam in FAMS:
        for g in range(4):
            for j in range(2):
                bb = b + (bias(fam, g) if bias else 0.0)
                pred, gt = _two_point(bb, a)
                out.append((f'{prefix}-{fam}{g}-{j}', fam, f'g{g}', pred, gt))
    return out


def _analyze_args(runs, out, *extra, draws=200):
    a = te.parser().parse_args(['analyze', '--runs', *map(str, runs), '--out', str(out), '--t-off', '3600',
                                '--draws', str(draws), *extra])
    a.argv = ['test']
    return a


def _e003_runs(tmp_path, dtype='float32'):
    return [_write_run(tmp_path / 'L3600_dev', 'vitl', 3600, 'dev_select', _frames('d', 0.10, 0.05), dtype=dtype),
            _write_run(tmp_path / 'L1200_dev', 'vitl', 1200, 'dev_select', _frames('d', 0.00, 0.05), dtype=dtype),
            _write_run(tmp_path / 'L3600_trn', 'vitl', 3600, 'train', _frames('t', 0.10, 0.05), dtype=dtype),
            _write_run(tmp_path / 'L1200_trn', 'vitl', 1200, 'train', _frames('t', 0.00, 0.05), dtype=dtype),
            _write_run(tmp_path / 'L1800_dev', 'vitl', 1800, 'dev_select', _frames('d', 0.00, 0.05), dtype=dtype),
            _write_run(tmp_path / 'B3600_dev', 'vitb', 3600, 'dev_select', _frames('d', 0.20, 0.05), dtype=dtype),
            _write_run(tmp_path / 'B1200_dev', 'vitb', 1200, 'dev_select', _frames('d', 0.10, 0.05), dtype=dtype)]


def test_analyze_e003_known_values(tmp_path):
    assert te.analyze(_analyze_args(_e003_runs(tmp_path), tmp_path / 'an')) == 0
    s = json.loads((tmp_path / 'an' / 'summary.json').read_text())
    m_t = 0.5 * ((math.exp(0.15) - 1) + (math.exp(0.05) - 1))       # L@3600 dev: ratios e^0.05, e^0.15
    m_b = 0.5 * ((math.exp(0.05) - 1) + (1 - math.exp(-0.05)))      # L@1200 dev: ratios e^-0.05, e^0.05
    m_ctl = 0.5 * (1 - math.exp(-0.10))      # kappa = s_i = -(b + a) for this law; both token counts give this
    for mode in ('K', 'U'):
        c = s['credit'][mode]
        for fam in FAMS:
            p = c['families'][fam]['point']
            assert p['kappa_toff'] == pytest.approx(-0.15, abs=1e-6)
            assert p['kappa_base'] == pytest.approx(-0.05, abs=1e-6)
            assert p['c_opt_toff'] == pytest.approx(-0.15, abs=1e-9)
            assert p['m_ctl_toff'] == pytest.approx(m_ctl, abs=1e-7)
            assert p['m_ctl_base'] == pytest.approx(m_ctl, abs=1e-7)
            assert p['p'] == pytest.approx(math.log(m_t / m_b), abs=1e-7)
            assert p['h_off_base'] == pytest.approx(math.log(m_b / m_ctl), abs=1e-6)
            assert p['h_off_toff'] == pytest.approx(math.log(m_t / m_ctl), abs=1e-6)
            assert p['h'] == pytest.approx(math.log(m_t / m_ctl), abs=1e-6)          # = log M(L@T) - log M(ctl@1200)
            assert p['h_brief'] == pytest.approx(p['h_off_toff'] + p['p'], abs=1e-12)
        h = c['pooled']['h']
        assert h['families'] == list(FAMS)
        assert h['lb95'] == pytest.approx(h['point'], abs=1e-9)          # identical frames: no variance
        assert c['band_primary']['code'] == 'lb_ge_1.93' and c['decision_band'] == 'lb_ge_1.93'
    assert 'no band is registered for U' in s['credit']['U']['note']
    k = s['kills']
    assert k['u_drift']['kill'] is False and k['u_drift']['lb'] == pytest.approx(math.log(m_t / m_b), abs=1e-7)
    assert k['fwl_1']['av2_oracle_drop'] == pytest.approx(0.0, abs=1e-9) and k['fwl_1']['kill'] is True   # Kc == U
    assert k['gt_first']['K']['share'] == pytest.approx(m_ctl / m_t, abs=1e-7) and k['gt_first']['K']['kill'] is True
    assert s['t_star']['rule']['t_star'] == 1200
    m_b3600 = 0.5 * ((math.exp(0.15) - 1) + (math.exp(0.25) - 1))
    cap = {(r['tokens'], r['mode'], r['family']): r for r in s['cap_ledger']}
    assert cap[(3600, 'K', 'Argoverse2')]['alpha'] == pytest.approx(math.log(m_b3600 / m_t) / math.log(N_L / N_B),
                                                                     abs=1e-6)
    fam = {(r['model'], r['tokens'], r['mode'], r['family']): r for r in s['family_table'] if r['split'] == 'dev_select'}
    r = fam[('vitl', 3600, 'K', 'Argoverse2')]
    assert r['M_raw'] == pytest.approx(m_t, abs=1e-7) and r['mean_s_i'] == pytest.approx(-0.15, abs=1e-6)
    assert r['mean_signed_log'] == pytest.approx(0.05, abs=1e-6) and r['n_frames'] == 8 and r['n_groups'] == 4
    assert s['common_mask']['excluded_frames'] == 0 and s['common_mask']['dump_vs_csv_raw_max_abs_err'] < 1e-6
    assert 'PROXY' in s['proxy_note'] and 'diagnostic only' in s['exposure'] and s['settings']['registered'] is False
    for f in ('report.txt', 'family_table.csv', 'per_image.csv', 'config.json', 'environment.json', 'command.txt'):
        assert (tmp_path / 'an' / f).exists()


def test_own_mask_sketch_path_agrees_on_identical_masks(tmp_path):
    runs = _e003_runs(tmp_path)
    assert te.analyze(_analyze_args(runs, tmp_path / 'own', '--mask', 'own', draws=50)) == 0
    assert te.analyze(_analyze_args(runs, tmp_path / 'com', draws=50)) == 0
    a = json.loads((tmp_path / 'own' / 'summary.json').read_text())['credit']['K']['pooled']['h']['point']
    b = json.loads((tmp_path / 'com' / 'summary.json').read_text())['credit']['K']['pooled']['h']['point']
    assert a == pytest.approx(b, abs=1e-6)


def test_common_mask_kc_and_failed_frames(tmp_path):
    fr = _frames('d', 0.10, 0.05)
    bad, failed = fr[0][0], fr[1][0]
    runs = [_write_run(tmp_path / 'a', 'vitl', 3600, 'dev_select', fr, kc=2.0),
            _write_run(tmp_path / 'b', 'vitl', 1200, 'dev_select', _frames('d', 0.0, 0.05), invalid={bad: 101},
                       fail_ids=(failed,))]
    A = te.Analysis(te.read_rows(runs), None, te.run_meta(runs))
    key = ('vitl', 3600, 'dev_select')
    pred, gt = fr[0][3], fr[0][4]
    r = (pred / gt).ravel()[101:]
    for mode, factor in (('U', 1.0), ('K', 1.0), ('Kc', 2.0)):
        d = A.ok(key, mode)[bad]
        assert d['n'] == 1024 - 101 and d['n_excluded'] == 101            # the other run's invalid pixels removed
        assert d['raw_absrel'] == pytest.approx(np.mean(np.abs(factor * r - 1)), abs=1e-6)
        assert failed not in A.ok(key, mode)                               # failed in one row -> excluded in all
    assert A.ok(key, 'U')[fr[2][0]]['n'] == 1024
    assert 'row failed' in A.common_excluded[failed]
    pi = {(x['id'], x['tokens'], x['mode']): x for x in A.per_image()}
    assert pi[(failed, 3600, 'K')]['status'] == 'excluded'
    with pytest.raises(FileNotFoundError, match='common mask'):
        te.Analysis(te.read_rows(runs), None, {}, 'common')


def test_bootstrap_is_deterministic_and_seed_dependent(tmp_path):
    rng = np.random.default_rng(7)
    biases = {(f, g): rng.normal(0, 0.1) for f in FAMS for g in range(4)}
    paths = [_write_run(tmp_path / 'dev', 'vitl', 3600, 'dev_select', _frames('d', 0.1, 0.05, lambda f, g: biases[f, g])),
             _write_run(tmp_path / 'base', 'vitl', 1200, 'dev_select',
                        _frames('d', 0.0, 0.05, lambda f, g: -biases[f, g])),
             _write_run(tmp_path / 'trn', 'vitl', 1200, 'train', _frames('t', 0.1, 0.05, lambda f, g: biases[f, 3 - g]))]
    A = te.Analysis(te.read_rows(paths), None, te.run_meta(paths))
    r1, b1 = A.credit('K', 'Taskonomy', 'vitl', 3600, 1200, draws=300, seed=11)
    r2, b2 = A.credit('K', 'Taskonomy', 'vitl', 3600, 1200, draws=300, seed=11)
    r3, b3 = A.credit('K', 'Taskonomy', 'vitl', 3600, 1200, draws=300, seed=12)
    assert np.array_equal(b1['h'], b2['h']) and r1['bootstrap'] == r2['bootstrap']
    assert not np.array_equal(b1['h'], b3['h'])
    hb = r1['bootstrap']['h']
    assert hb['lb95'] < hb['ub95'] and hb['draws'] == 300
    assert 'h_off_toff' not in r1['point']                           # no train run at T_off: secondary not estimable
    assert len(np.unique(b1['kappa_base'])) > 1                      # kappa is refitted in every draw
    c1 = te.group_counts(['a', 'a', 'b', 'c'], 50, te.stable_seed(3, 'x'))
    c2 = te.group_counts(['a', 'a', 'b', 'c'], 50, te.stable_seed(3, 'x'))
    assert np.array_equal(c1, c2) and np.all(c1[:, 0] == c1[:, 1])     # frames of one group move together
    assert np.all(c1[:, [0, 2, 3]].sum(1) == 3)          # 3 groups drawn per resample


def test_analyze_refuses_split_bucket_mismatch_and_dev_estimate(tmp_path):
    p = _write_run(tmp_path / 'r', 'vitl', 3600, 'dev_select', _frames('d', 0.1, 0.05))
    rows = te.read_rows([p])
    rows[0]['bucket'] = 5.0                               # a train-bucket group labelled dev_select
    with pytest.raises(ValueError, match='does not match'):
        te.check_buckets(rows, 'error')
    assert te.check_buckets(rows, 'warn')['mismatches'] == 1
    rows = te.read_rows([p])
    rows[0]['split'], rows[0]['bucket'] = 'dev_estimate', 95.0
    with pytest.raises(ValueError, match='dev_estimate'):
        te.check_buckets(rows, 'error')


# ---------------------------------------------------------------------------------------------------------------
# run loop (CPU, synthetic frames)
# ---------------------------------------------------------------------------------------------------------------

H, W, FX_N = 30, 40, 0.8
SPLITS = ('dev_select', 'dev_select', 'train', 'train', 'dev_estimate')


def _scene():
    yy, xx = np.mgrid[0:H, 0:W]
    gt = 2.0 + 0.05 * yy + 0.02 * xx
    gt[0, :5] = np.inf
    return gt


def _write_frames(tmp_path, splits=SPLITS, rgb_scale=1, gt=None):
    gt = _scene() if gt is None else gt
    k = np.array([[FX_N, 0, 0.5], [0, FX_N * W / H, 0.5], [0, 0, 1.0]])
    rng = np.random.default_rng(0)
    lines = []
    for i, sp in enumerate(splits):
        fid = f'f{i}'
        hh, ww = (rgb_scale * gt.shape[0], rgb_scale * gt.shape[1])
        np.savez(tmp_path / f'{fid}.npz', rgb=rng.integers(0, 255, (3, hh, ww), dtype=np.uint8), depth=gt, k=k)
        ds = 'A' if i % 2 else 'B'
        scene = _grp(ds, sp, f's{i}')
        lines.append(json.dumps(dict(id=fid, dataset=ds, scene=scene, role=sp, bucket=group_bucket(ds, scene, 'vod1'))))
    (tmp_path / 'frames.jsonl').write_text('\n'.join(lines) + '\n')
    return tmp_path / 'frames.jsonl', gt


def test_load_frame_cohort_layout(tmp_path):
    rgb = np.random.default_rng(1).integers(0, 255, (6, 8, 3), dtype=np.uint8)
    depth = np.full((3, 4), 2.0, np.float32)
    valid = np.ones((3, 4), bool)
    valid[0, 0] = False
    k = np.array([[0.8, 0, 0.5], [0, 1.0, 0.5], [0, 0, 1]], np.float32)
    np.savez_compressed(tmp_path / 'x.npz', rgb=rgb, depth=depth, valid=valid, k=k)
    x, d, kk = te.load_frame(dict(id='x', npz='x.npz'), tmp_path)
    assert x.shape == (3, 6, 8) and x.dtype == np.float32 and x.max() <= 1.0
    assert np.isnan(d[0, 0]) and np.isfinite(d).sum() == 11 and kk.dtype == np.float64 and kk[0, 0] == pytest.approx(0.8)


class PlaneTeacher:
    """Returns an exact affine point map of `gt` (metric scale 2, z shifted by -0.3) on the input grid (= GT grid
    here), so the U, K and Kc readouts must recover the GT depth; ignores the image (synthetic test only)."""

    def __init__(self, gt):
        self.gt = gt

    def __call__(self, rgb01, tokens, out_hw):
        from moge.utils.geometry_torch import normalized_view_plane_uv
        h, w = out_hw or tuple(rgb01.shape[-2:])
        assert (h, w) == self.gt.shape
        uv = normalized_view_plane_uv(w, h, dtype=torch.float32)
        f = te.moge_focal_from_fx(FX_N, h, w)
        z = torch.from_numpy(np.where(np.isfinite(self.gt), self.gt, 3.0)).float() / 2
        pts = torch.stack([uv[..., 0] * z / f, uv[..., 1] * z / f, z - 0.3], -1)[None]
        return dict(points=pts, mask=torch.full((1, h, w), 0.9), log_scale=torch.tensor([math.log(2.0)]),
                    base_hw=(5, 7))


def _run_args(frames, out, tokens=64, **kw):
    a = te.parser().parse_args(['run', '--model', 'vitl', '--tokens', str(tokens), '--frames', str(frames),
                                '--out', str(out), '--device', 'cpu', '--bench-repeats', '2', '--bench-warmup', '1',
                                '--warmup', '0', '--dump-dir', str(Path(out).parent / f'dump_{Path(out).name}')])
    for k, v in kw.items():
        setattr(a, k, v)
    a.argv = ['test']
    return a


def test_run_with_exact_point_map_teacher(tmp_path):
    frames, gt = _write_frames(tmp_path)
    out = tmp_path / 'E'
    assert te.run(_run_args(frames, out), teacher=PlaneTeacher(gt)) == 0
    rows = list(csv.DictReader((out / 'per_image.csv').open()))
    assert len(rows) == 12 and {r['id'] for r in rows} == {'f0', 'f1', 'f2', 'f3'}      # dev_estimate refused
    for r in rows:
        assert r['status'] == 'ok'
        assert float(r['raw_absrel']) < (1e-3 if r['mode'] in ('U', 'Kc') else 1e-5)
        assert int(r['n']) == int(np.isfinite(gt).sum()) and int(r['n_excluded']) == 0
    u = [r for r in rows if r['mode'] == 'U']
    assert all(abs(float(r['focal_log_err'])) < 1e-3 and abs(float(r['shift']) - 0.3) < 1e-3 for r in u)
    assert all(abs(float(r['kc_factor']) - 1) < 1e-3 for r in rows if r['mode'] == 'Kc')
    with np.load(tmp_path / 'dump_E' / 'f0.npz') as z:
        assert set(z.files) == {'gt_shape', 'gt_valid_sha', 'U', 'K'} and z['K'].dtype == np.float16
        assert len(z['K']) == int(np.isfinite(gt).sum()) and np.max(np.abs(z['K'].astype(float))) < 1e-3
    summ = json.loads((out / 'summary.json').read_text())
    cfg = json.loads((out / 'config.json').read_text())
    env = json.loads((out / 'environment.json').read_text())
    assert summ['status'] == 'complete' and summ['frames']['excluded_by_split'] == {'dev_estimate': 1}
    assert summ['latency']['bench']['repeats'] == 2 and summ['latency']['per_frame']['n'] == 4
    assert summ['protocol']['label'] == 'common <= 0.4 MP' and summ['dump']['bytes'] > 0
    assert cfg['shared_forward'] is True and cfg['apply_mask'] is False and cfg['decode_grid'] == 'image'
    assert 'code_identity_v5' in env and 'combined' in env['vodepth_sha256'] and env['git_head']
    assert len((out / 'sketch.jsonl').read_text().splitlines()) == 12
    for f in ('command.txt', 'stdout.txt', 'stderr.txt'):
        assert (out / f).exists()
    with pytest.raises(FileExistsError):
        te.run(_run_args(frames, out), teacher=PlaneTeacher(gt))
    with pytest.raises(FileExistsError, match='dump folder'):          # another row may not reuse a dump folder
        te.run(_run_args(frames, tmp_path / 'E2', dump_dir=str(tmp_path / 'dump_E')), teacher=PlaneTeacher(gt))
    assert json.loads((tmp_path / 'E2' / 'summary.json').read_text())['status'] == 'failed_setup'


def test_run_then_analyze_end_to_end(tmp_path):
    frames, gt = _write_frames(tmp_path)
    runs = []
    for tok in (3600, 1200):
        out = tmp_path / f'L{tok}'
        assert te.run(_run_args(frames, out, tokens=tok, bench_repeats=0), teacher=PlaneTeacher(gt)) == 0
        runs.append(out / 'per_image.csv')
    assert te.analyze(_analyze_args(runs, tmp_path / 'an', draws=20)) == 0
    s = json.loads((tmp_path / 'an' / 'summary.json').read_text())
    assert s['common_mask']['excluded_frames'] == 0 and s['common_mask']['dump_vs_csv_raw_max_abs_err'] < 1e-3
    assert {r['n_frames'] for r in s['family_table']} == {1}
    assert s['credit']['K']['families']['A']['status'] == 'ok'
    assert s['credit']['K']['band_primary']['code'] == 'not_estimable'      # one group per family: no bounds


def test_run_resume_appends_only_missing_frames(tmp_path):
    frames, gt = _write_frames(tmp_path)
    out = tmp_path / 'R'
    assert te.run(_run_args(frames, out, limit=1, bench_repeats=0), teacher=PlaneTeacher(gt)) == 0
    assert len(list(csv.DictReader((out / 'per_image.csv').open()))) == 3
    assert te.run(_run_args(frames, out, resume=True, bench_repeats=0), teacher=PlaneTeacher(gt)) == 0
    rows = list(csv.DictReader((out / 'per_image.csv').open()))
    assert len(rows) == 12 and len({(r['id'], r['mode']) for r in rows}) == 12
    summ = json.loads((out / 'summary.json').read_text())
    assert summ['frames']['resumed_done'] == 1 and summ['frames']['processed_this_process'] == 3


def test_failures_are_recorded_and_setup_failure_leaves_summary(tmp_path):
    frames, gt = _write_frames(tmp_path)

    def broken(rgb01, tokens, out_hw):
        raise RuntimeError('synthetic forward failure')
    out = tmp_path / 'F'
    assert te.run(_run_args(frames, out, bench_repeats=0, max_consecutive_failures=2), teacher=broken) == 2
    rows = list(csv.DictReader((out / 'per_image.csv').open()))
    assert len(rows) == 6 and all(r['status'] == 'fail' and 'synthetic' in r['reason'] for r in rows)
    summ = json.loads((out / 'summary.json').read_text())
    assert summ['status'] == 'failed' and summ['frames']['not_run'] == 2
    out2 = tmp_path / 'G'
    with pytest.raises(FileNotFoundError):
        te.run(_run_args(frames, out2, weights=str(tmp_path / 'missing.pt')))
    assert json.loads((out2 / 'summary.json').read_text())['status'] == 'failed_setup'
    assert 'missing.pt' in (out2 / 'stderr.txt').read_text()


def test_resolve_weights_checks_sha(tmp_path):
    from research_reset.models import moge_adapter as ma
    saved = dict(ma.CHECKPOINTS)
    try:
        fake = tmp_path / 'model.pt'
        fake.write_bytes(b'not a checkpoint')
        with pytest.raises(FileNotFoundError, match='sha_mismatch'):
            te.resolve_weights('vitl', str(fake), 'pinned')
        info = te.resolve_weights('vitl', str(fake), 'none')
        assert info['path'] == str(fake) and ma.CHECKPOINTS['moge2_vitl'] == fake
    finally:
        ma.CHECKPOINTS.clear()
        ma.CHECKPOINTS.update(saved)


# ---------------------------------------------------------------------------------------------------------------
# regression tests for the adversarial review (one per fixed defect)
# ---------------------------------------------------------------------------------------------------------------

def test_prepare_frame_is_the_registered_joint_resize():
    """REG (VOD-PREREG section 6): RGB and GT resized jointly by dev_eval._prep; K normalised from the resized K."""
    from research_reset.data import interface as DI
    from research_reset.evaluation import dev_eval
    rng = np.random.default_rng(4)
    u8 = rng.integers(0, 255, (3, 60, 80), dtype=np.uint8)
    gt = rng.uniform(1, 9, (60, 80))
    gt[0, 0], gt[5, 7] = np.nan, 0.0
    k = np.array([[0.8, 0, 0.47], [0, 1.05, 0.52], [0, 0, 1.0]])
    x, g2, k2, grid = te.prepare_frame(u8.astype(np.float32) / 255, gt, k, 1200)
    v = np.isfinite(gt) & (gt > 0)
    K = np.array([[0.8 * 80, 0, 0.47 * 80 - 0.5], [0, 1.05 * 60, 0.52 * 60 - 0.5], [0, 0, 1.0]])
    ref = dev_eval._prep(DI.DepthSample(rgb=u8.transpose(1, 2, 0).copy(), depth=np.where(v, gt, 0).astype(np.float32),
                                        valid=v, K=K), 1200)
    assert grid == 'joint' and x.shape == (3, 30, 40) and g2.shape == (30, 40)
    assert np.array_equal(x, ref.rgb.transpose(2, 0, 1).astype(np.float32) / 255)
    assert np.array_equal(np.isfinite(g2), ref.valid) and np.array_equal(g2[ref.valid], ref.depth[ref.valid])
    assert np.allclose(k2, k, atol=1e-12)                         # normalised intrinsics survive the resize exactly
    x1, g1, k1, _ = te.prepare_frame(u8.astype(np.float32) / 255, gt, k, 400_000)   # small frame: unchanged
    assert x1.shape == (3, 60, 80) and g1 is gt and k1 is k
    with pytest.raises(ValueError, match='RGB grid'):
        te.prepare_frame(u8.astype(np.float32) / 255, gt[:30, :40], k, 400_000)
    assert te.prepare_frame(u8.astype(np.float32) / 255, gt[:30, :40], k, 400_000, 'resample')[3] == 'resampled'


def test_run_scores_on_the_jointly_resized_grid(tmp_path):
    """Regression: the prediction must NOT be resampled to the native GT grid; GT is resized with the RGB."""
    frames, _ = _write_frames(tmp_path, gt=np.repeat(np.repeat(_scene(), 2, 0), 2, 1))   # 60x80, one grid
    out = tmp_path / 'J'
    assert te.run(_run_args(frames, out, max_area=1200), teacher=PlaneTeacher(_scene())) == 0
    rows = list(csv.DictReader((out / 'per_image.csv').open()))
    assert len(rows) == 12 and {r['score_grid'] for r in rows} == {'joint'}
    for r in rows:
        assert r['status'] == 'ok' and int(r['n_gt']) == int(np.isfinite(_scene()).sum())    # 30x40 GT, not 60x80
        assert float(r['raw_absrel']) < (1e-3 if r['mode'] in ('U', 'Kc') else 1e-5)
    summ = json.loads((out / 'summary.json').read_text())
    assert summ['protocol']['registered'] is False                 # max_area 1200 is not the registered 400,000
    frames2, _ = _write_frames(tmp_path, splits=('dev_select', 'train'), rgb_scale=2)    # layout 's7' grids
    out2 = tmp_path / 'M'
    assert te.run(_run_args(frames2, out2, bench_repeats=0), teacher=PlaneTeacher(_scene())) == 0
    rows2 = list(csv.DictReader((out2 / 'per_image.csv').open()))
    assert len(rows2) == 6 and all(r['status'] == 'fail' and r['reason'].startswith('ValueError: RGB grid')
                                   for r in rows2)


def _three_point(b, a, n_side=30):
    """GT 3 m; ratios e^b * (1 - a, 1, 1 + a) in equal thirds: s_i = -b exactly (for a < 0.5), M = mean |r - 1|."""
    gt = np.full((n_side, n_side), 3.0)
    f = np.array([1 - a, 1.0, 1 + a])[np.arange(gt.size).reshape(gt.shape) % 3]
    return gt * math.exp(b) * f, gt


def _frames3(prefix, b, a):
    out = []
    for fam in FAMS:
        for g in range(4):
            for j in range(2):
                pred, gt = _three_point(b, a)
                out.append((f'{prefix}-{fam}{g}-{j}', fam, f'g{g}', pred, gt))
    return out


@pytest.mark.parametrize('t_off,decision,read', [(3600, 'ub_lt_0.9', 'h'), (1800, 'lb_ge_1.93', 'h_off_toff')])
def test_row_0a_decides_on_h_off_toff(tmp_path, t_off, decision, read):
    """Regression (REG, VOD-E003): if T_off <= 1800 the drift credit is dropped and the decisive read is H_off(T_off)
    with no secondary.  Data: H = 0 (L@1200 carries the same error, no constant helps) but H_off(T_off) = 1.89."""
    a2 = 1.5 * (math.exp(0.2) - 1)                     # makes M(L@1200) = M(L@T_off) = e^0.2 - 1 with kappa(1200) = 0
    runs = [_write_run(tmp_path / 'dT', 'vitl', t_off, 'dev_select', _frames3('d', 0.2, 0.05)),
            _write_run(tmp_path / 'd1', 'vitl', 1200, 'dev_select', _frames3('d', 0.0, a2)),
            _write_run(tmp_path / 'tT', 'vitl', t_off, 'train', _frames3('t', 0.2, 0.05)),
            _write_run(tmp_path / 't1', 'vitl', 1200, 'train', _frames3('t', 0.0, a2))]
    a = te.parser().parse_args(['analyze', '--runs', *map(str, runs), '--out', str(tmp_path / 'an'), '--t-off',
                                str(t_off), '--draws', '50'])
    a.argv = ['test']
    assert te.analyze(a) == 0
    c = json.loads((tmp_path / 'an' / 'summary.json').read_text())['credit']['K']
    assert c['pooled']['h']['point'] == pytest.approx(0.0, abs=1e-6)
    assert c['pooled']['h_off_toff']['point'] == pytest.approx(math.log((math.exp(0.2) - 1) / (0.1 / 3)), abs=1e-5)
    assert c['decisive_read'] == read and c['decision_band'] == decision
    if t_off <= 1800:
        assert c['band_secondary'] is None and c['secondary_read'] is None
        assert 'row_0a' in json.loads((tmp_path / 'an' / 'summary.json').read_text())['credit']
    else:
        assert c['band_primary']['code'] == 'ub_lt_0.9' and c['band_secondary']['code'] == 'lb_ge_1.93'


def test_kappa_uses_every_train_frame_of_its_own_run(tmp_path):
    """Regression: a truncated train run at T_off must not shrink the train set of kappa(1200) (the primary read)."""
    bias = lambda f, g: 0.03 * g  # noqa: E731
    full = _frames('t', 0.0, 0.05, bias)
    half = [f for f in _frames('t', 0.1, 0.05, bias) if f[2] in ('g0', 'g1')]            # truncated row 4
    runs = [_write_run(tmp_path / 'dT', 'vitl', 3600, 'dev_select', _frames('d', 0.1, 0.05)),
            _write_run(tmp_path / 'd1', 'vitl', 1200, 'dev_select', _frames('d', 0.0, 0.05)),
            _write_run(tmp_path / 't1', 'vitl', 1200, 'train', full),
            _write_run(tmp_path / 'tT', 'vitl', 3600, 'train', half)]
    A = te.Analysis(te.read_rows(runs), None, te.run_meta(runs))
    r, boot = A.credit('K', 'Taskonomy', 'vitl', 3600, 1200, draws=60, seed=5)
    s_full = np.sort([-(0.03 * g + 0.05) for g in range(4) for _ in range(2)])
    s_half = np.sort([-(0.1 + 0.03 * g + 0.05) for g in range(2) for _ in range(2)])
    assert r['n_train_frames_by_tokens'] == {'1200': 8, '3600': 4}
    assert r['point']['kappa_base'] == pytest.approx(s_full[(len(s_full) - 1) // 2], abs=1e-6)      # -0.11
    assert r['point']['kappa_toff'] == pytest.approx(s_half[(len(s_half) - 1) // 2], abs=1e-6)
    assert np.isfinite(boot['kappa_base']).sum() == 60 and np.isfinite(boot['h']).all()


def test_environment_records_the_registered_digests():
    """Regression (VOD-PREREG section 8): recursive vodepth digest (tests/ included), REASONED_IDEAS sha256 and git
    status of research_reset and depthModelMax."""
    env = te.environment(None)
    files = env['vodepth_sha256']['files']
    assert 'teacher_eval.py' in files and 'tests/test_teacher_eval.py' in files
    assert not any('__pycache__' in f for f in files)
    assert set(env['vodepth_py_sha256']['files']) == {p.name for p in te.VODEPTH.glob('*.py')}
    ri = te.REPO / 'reasonedIdeas' / 'REASONED_IDEAS.md'
    assert env['reasoned_ideas_sha256'] == hashlib.sha256(ri.read_bytes()).hexdigest()
    assert 'git_status_research_reset_depthModelMax' in env and 'code_identity_v5' in env


def test_pinned_sha_is_never_silently_disabled(tmp_path, monkeypatch):
    """Regression: if depthModelMax/v5/models.py cannot be imported, 'pinned' falls back to the digest recorded in
    vodepth/assets.py, and refuses when neither is available (it used to accept any file)."""
    from research_reset.models import moge_adapter as ma
    saved = dict(ma.CHECKPOINTS)
    fake = tmp_path / 'model.pt'
    fake.write_bytes(b'not a checkpoint')
    monkeypatch.setitem(sys.modules, 'depthModelMax.v5.models', types.ModuleType('depthModelMax.v5.models'))
    try:
        with pytest.raises(FileNotFoundError, match='sha_mismatch'):
            te.resolve_weights('vitl', str(fake), 'pinned')
        monkeypatch.setattr(te, '_assets', lambda: None)
        with pytest.raises(FileNotFoundError, match='No pinned SHA-256'):
            te.resolve_weights('vitl', str(fake), 'pinned')
    finally:
        ma.CHECKPOINTS.clear()
        ma.CHECKPOINTS.update(saved)


def test_buckets_are_recomputed_not_trusted(tmp_path):
    """Regression (GT leakage guard): a frames file or CSV whose bucket/split disagree with group_bucket(..., 'vod1')
    is refused by run and by analyze; dev_estimate is never scored."""
    frames, gt = _write_frames(tmp_path)
    lines = [json.loads(x) for x in frames.read_text().splitlines()]
    dev = next(x for x in lines if x['role'] == 'dev_select')
    dev['scene'] = _grp(dev['dataset'], 'train', 'leak')            # a train-bucket group labelled dev_select ...
    dev['bucket'] = 85                                              # ... with a forged dev bucket
    bad = tmp_path / 'bad.jsonl'
    bad.write_text(''.join(json.dumps(x) + '\n' for x in lines))
    with pytest.raises(ValueError, match='disagree'):
        te.run(_run_args(bad, tmp_path / 'B1'), teacher=PlaneTeacher(gt))
    assert json.loads((tmp_path / 'B1' / 'summary.json').read_text())['status'] == 'failed_setup'
    with pytest.raises(ValueError, match='dev_estimate'):
        te.run(_run_args(frames, tmp_path / 'B2', splits='dev_select,dev_estimate'), teacher=PlaneTeacher(gt))
    p = _write_run(tmp_path / 'r', 'vitl', 3600, 'dev_select', _frames('d', 0.1, 0.05))
    rows = te.read_rows([p])
    g = _grp(rows[0]['family'], 'train', 'leak')
    rows[0]['group'], rows[0]['bucket'] = g, 85.0                  # consistent-looking label, wrong hash
    with pytest.raises(ValueError, match='does not match'):
        te.check_buckets(rows, 'error')


def test_resume_drops_partial_frames_and_refuses_changed_settings(tmp_path):
    """Regression: an interrupt between row writes left a partial frame that --resume duplicated (analyze then
    refused the duplicate rows); resuming with different settings mixed protocols."""
    frames, gt = _write_frames(tmp_path)
    out = tmp_path / 'R'
    assert te.run(_run_args(frames, out, limit=1, bench_repeats=0), teacher=PlaneTeacher(gt)) == 0
    rows = list(csv.DictReader((out / 'per_image.csv').open()))
    assert {r['id'] for r in rows} == {'f1'}
    with (out / 'per_image.csv').open('a', newline='') as fh:     # simulate an interrupt after one of three rows
        csv.DictWriter(fh, te.FIELDS, lineterminator='\n').writerow(dict(rows[0], id='f0'))
    with pytest.raises(ValueError, match='differ'):
        te.run(_run_args(frames, out, resume=True, bench_repeats=0, tokens=99), teacher=PlaneTeacher(gt))
    assert te.run(_run_args(frames, out, resume=True, bench_repeats=0), teacher=PlaneTeacher(gt)) == 0
    rows = list(csv.DictReader((out / 'per_image.csv').open()))
    assert len(rows) == 12 and len({(r['id'], r['mode']) for r in rows}) == 12
    cfg = json.loads((out / 'config.json').read_text())
    assert cfg['resume_dropped_partial'] == ['f0'] and (out / 'initial_config.json').exists()
    assert len((out / 'sketch.jsonl').read_text().splitlines()) == 12
    te.Analysis(te.read_rows([out / 'per_image.csv']), None, te.run_meta([out / 'per_image.csv']))   # no duplicates


def test_analysis_per_image_keeps_metric_columns_when_first_frame_is_excluded(tmp_path):
    """Regression: write_csv took its columns from the first row; an excluded first frame dropped every metric."""
    fr = _frames('d', 0.1, 0.05)
    first = sorted(f[0] for f in fr)[0]
    runs = [_write_run(tmp_path / 'a', 'vitl', 3600, 'dev_select', fr, fail_ids=(first,)),
            _write_run(tmp_path / 'b', 'vitl', 1200, 'dev_select', _frames('d', 0.0, 0.05))]
    assert te.analyze(_analyze_args(runs, tmp_path / 'an', draws=20)) == 0
    rows = list(csv.DictReader((tmp_path / 'an' / 'per_image.csv').open()))
    assert rows[0]['id'] == first and rows[0]['status'] == 'excluded'
    ok = [r for r in rows if r['status'] == 'ok']
    assert ok and all(r['raw_absrel'] not in ('', None) and r['s_i'] not in ('', None) for r in ok)


def test_dumps_outside_the_scratch_root_count_toward_the_footprint(tmp_path, monkeypatch):
    """Regression: dumps written outside the scratch root were never checked against the footprint cap."""
    calls = []

    def footprint(extra=0, **_):
        calls.append(extra)
        if extra > 10 ** 9:
            raise RuntimeError('cap')
        return 0
    fake = types.SimpleNamespace(SCRATCH=tmp_path / 'scratch', ROOT=tmp_path / 'scratch' / 'vod', footprint=footprint)
    monkeypatch.setattr(te, '_assets', lambda: fake)
    frames, gt = _write_frames(tmp_path)
    out = tmp_path / 'D'
    assert te.run(_run_args(frames, out, bench_repeats=0, guard_every=1), teacher=PlaneTeacher(gt)) == 0
    summ = json.loads((out / 'summary.json').read_text())
    assert calls and max(calls) > 0 and max(calls) < summ['dump']['bytes']     # extra = dump bytes written so far

    def full(extra=0, **_):
        raise RuntimeError('Temporary disk cap')
    monkeypatch.setattr(te, '_assets', lambda: types.SimpleNamespace(SCRATCH=fake.SCRATCH, ROOT=fake.ROOT,
                                                                       footprint=full))
    out2 = tmp_path / 'D2'
    assert te.run(_run_args(frames, out2, bench_repeats=0), teacher=PlaneTeacher(gt)) == 2
    assert json.loads((out2 / 'summary.json').read_text())['status'] == 'stopped_disk'


def _tiny_moge():
    from research_reset.training import compat
    compat.install()
    from moge.model.v2 import MoGeModel
    stack = lambda out: dict(dim_in=[32, 16, 8, 8, 8], dim_out=[None, None, None, None, out],  # noqa: E731
                             dim_res_blocks=[32, 16, 8, 8, 8], num_res_blocks=[0, 1, 1, 1, 0],
                             res_block_in_norm='none', res_block_hidden_norm='none',
                             resamplers=['conv_transpose', 'conv_transpose', 'conv_transpose', 'bilinear'])
    torch.manual_seed(0)
    cfg = dict(encoder=dict(backbone='dinov2_vits14', intermediate_layers=[2, 5, 8, 11], dim_out=32),
               neck=dict(stack(None), dim_in=[34, 2, 2, 2, 2], dim_out=None),
               points_head=stack(3), mask_head=stack(1), scale_head=dict(dims=[384, 32, 1]), remap_output='exp')
    return MoGeModel(**cfg).eval()


@pytest.mark.parametrize('grid,max_area,img_h', [('image', 400_000, 2 * H), ('image', 1200, H), ('gt', 400_000, 2 * H)])
def test_run_with_tiny_random_moge_records_every_frame(tmp_path, grid, max_area, img_h):
    """Labelled deviation path (cohort layout 's7': RGB 2x the GT grid): --grid-mismatch resample."""
    frames, _ = _write_frames(tmp_path, splits=('dev_select', 'train'), rgb_scale=2)
    out = tmp_path / 'T'
    code = te.run(_run_args(frames, out, tokens=48, decode_grid=grid, max_area=max_area, grid_mismatch='resample'),
                  teacher=te.MoGeTeacher(_tiny_moge()))
    assert code == 0
    rows = list(csv.DictReader((out / 'per_image.csv').open()))
    assert len(rows) == 6 and {r['status'] for r in rows} <= {'ok', 'fail'}
    assert all(int(float(r['base_h'])) * int(float(r['base_w'])) > 0 for r in rows)
    assert {int(float(r['img_h'])) for r in rows} == {img_h} and {int(float(r['img_h0'])) for r in rows} == {2 * H}
    assert {int(float(r['out_h'])) for r in rows} == ({H} if grid == 'gt' else {img_h})
    assert all(int(r['n_gt']) == int(np.isfinite(_scene()).sum()) for r in rows)
    assert {r['score_grid'] for r in rows} == {'resampled'}
    summ = json.loads((out / 'summary.json').read_text())
    assert summ['status'] == 'complete' and summ['frames']['not_run'] == 0
    assert (out / 'memory.csv').exists() and summ['memory']['e001_logger'].get('n_samples', 0) > 0
    assert summ['protocol']['registered'] is False and summ['protocol']['label'].startswith('DEVIATION')
    assert any('protocol differs' in w for w in summ['warnings'])


def test_run_tiny_random_moge_native_layout_joint_resize(tmp_path):
    """REG path with the real adapter: RGB and GT on one 60x80 grid, max_area 1200 -> both resized to 30x40."""
    gt = np.repeat(np.repeat(_scene(), 2, 0), 2, 1)
    frames, _ = _write_frames(tmp_path, splits=('dev_select', 'train'), gt=gt)
    out = tmp_path / 'N'
    assert te.run(_run_args(frames, out, tokens=48, max_area=1200), teacher=te.MoGeTeacher(_tiny_moge())) == 0
    rows = list(csv.DictReader((out / 'per_image.csv').open()))
    assert len(rows) == 6 and {r['score_grid'] for r in rows} == {'joint'}
    assert {(int(float(r['img_h'])), int(float(r['out_h']))) for r in rows} == {(H, H)}
    assert {int(float(r['img_h0'])) for r in rows} == {2 * H}
    assert all(int(r['n_gt']) == int(np.isfinite(_scene()).sum()) for r in rows)   # scored on the RESIZED GT grid
