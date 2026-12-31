"""CPU tests of research_reset/vodepth/teacherdist.py (GT-free teacher distances; VOD-PREREG Amendment 26 section 5).

Run: source /Users/Shared/Code/Globals/globalEnv/bin/activate && \
     OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m pytest research_reset/vodepth/tests/test_teacherdist.py -q
Synthetic harness rows (per_image.csv + per-pixel dumps written by teacher_eval.write_dump) under pytest's tmp_path; no
model, no torch tensor, no MPS, no download. The last test reads the archived VOD-E022 b1 / b2 harness rows and dumps
(read-only; skipped if absent) and reproduces the design record's b2 / b1 dev |dl| changes and the E022 diagnosis
script's numbers bit for bit.
"""
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from research_reset.vodepth import teacherdist as TD  # noqa: E402
from research_reset.vodepth import harness as HA  # noqa: E402
from research_reset.vodepth import teacher_eval as TE  # noqa: E402
from research_reset.data.interface import group_bucket  # noqa: E402

H = W = 16
N_INVALID = 4                         # GT-invalid pixels (the first 4 of the grid)
GT_FX = 0.9
KC = 1.1
FAMS = ('FamA', 'FamB')
GROUPS, PER = 3, 2
S0, S1 = 'EXP-x@u0000', 'EXP-x@u0250'
_GROUPS = {}


@pytest.fixture(autouse=True)
def _no_assets(monkeypatch):
    monkeypatch.setattr(TD, 'USE_ASSETS', False)


def _grp(fam, g):
    key = (fam, g)
    if key not in _GROUPS:
        lo, hi = TE.BUCKET_RANGES['dev_select']
        n = 0
        while not lo <= group_bucket(fam, f'{g}-{n}', 'vod1') <= hi:
            n += 1
        _GROUPS[key] = f'{g}-{n}'
    return _GROUPS[key]


def frames():
    """(k, id, family, group) of the 12 synthetic frames."""
    out, k = [], 0
    for fam in FAMS:
        for g in range(GROUPS):
            for j in range(PER):
                out.append((k, f'{fam}-{g}-{j}', fam, _grp(fam, f'g{g}')))
                k += 1
    return out


def gt_of(seed=0):
    gt = 2.0 + 0.05 * np.arange(H * W, dtype=np.float64).reshape(H, W)
    if seed:
        gt = gt * np.exp(np.random.default_rng(seed).normal(0.0, 0.3, gt.shape))
    gt.ravel()[:N_INVALID] = np.nan
    return gt


def sign_of(gt):
    """+1 / -1 alternating over the GT-valid pixels (C order), 0 elsewhere: balanced, so the median of c + a s is c."""
    s = np.zeros(gt.size)
    idx = np.flatnonzero(np.isfinite(gt.ravel()))
    s[idx] = np.where(np.arange(len(idx)) % 2 == 0, 1.0, -1.0)
    return s.reshape(gt.shape), idx


# per-label parameters of frame k: depth level c, shape amplitude a, scale-head output l, U focal fx
def p_l(k):
    return dict(c=0.0, a=0.0, l=0.1 * k, fx=0.8 + 0.01 * k)


def p_s0(k):
    return dict(c=0.05 + 0.01 * k, a=0.02 + 0.001 * k, l=0.1 * k + 0.04 + 0.005 * k,
                fx=(0.8 + 0.01 * k) * math.exp(0.03 + 0.002 * k))


def p_s1(k):
    return dict(c=0.01 + 0.001 * (k % 3), a=0.01, l=0.1 * k + 0.01 - 0.002 * (k % 2),
                fx=(0.8 + 0.01 * k) * math.exp(-0.01 * (k % 4)))


def p_b(k):
    return dict(c=-0.1, a=0.05, l=0.1 * k - 0.2, fx=(0.8 + 0.01 * k) * math.exp(0.05))


def write_row(folder: Path, label: str, par, *, gt_seed=0, fail=(), u_nan=None, k_nan=None, dtype='float64',
              code='c0de'):
    """One harness row: per_image.csv (U, K, Kc; teacher_eval.score_depth metrics), float dumps, config.json,
    environment.json (code identity) and summary.json (complete)."""
    folder.mkdir(parents=True, exist_ok=True)
    dump_dir = folder / 'dumps'
    dump_dir.mkdir(exist_ok=True)
    gt = gt_of(gt_seed)
    s, idx = sign_of(gt)
    with (folder / 'per_image.csv').open('w', newline='') as fh:
        w = csv.DictWriter(fh, TE.FIELDS, extrasaction='ignore', lineterminator='\n')
        w.writeheader()
        for k, fid, fam, grp in frames():
            p = par(k)
            depth = 3.0 + 0.02 * k + 0.01 * np.arange(H * W).reshape(H, W) / (H * W)
            pred = {'U': depth * np.exp(p['c'] + p['a'] * s)}
            if u_nan and k in u_nan:
                pred['U'].ravel()[idx[u_nan[k]]] = np.nan
            pred['K'] = pred['U'] * math.exp(0.02)
            if k_nan and k in k_nan:
                pred['K'].ravel()[idx[k_nan[k]]] = np.nan
            pred['Kc'] = pred['U'] * KC
            for mode in TE.MODES:
                row, _ = TE.score_depth(pred[mode], np.isfinite(pred[mode]), gt)
                if k in fail:
                    row.update(status='fail', reason='nan_prediction')
                fx = p['fx'] if mode != 'K' else GT_FX
                w.writerow(dict(row, id=fid, family=fam, group=grp, split='dev_select',
                                bucket=group_bucket(fam, grp, 'vod1'), model=label, tokens=1200, mode=mode,
                                kc_factor=KC if mode == 'Kc' else float('nan'), log_metric_scale=p['l'],
                                pred_fx_n=fx, gt_fx_n=GT_FX, focal_log_err=math.log(fx / GT_FX)))
            with np.errstate(invalid='ignore', divide='ignore'):
                dump = {m: np.log(pred[m] / gt)[np.isfinite(gt)] for m in ('U', 'K')}
            TE.write_dump(dump_dir / f'{fid}.npz', dump, gt, dtype)
    (folder / 'config.json').write_text(json.dumps(dict(dump_dir=str(dump_dir), decode_grid='image', max_area=400000,
                                                        min_pixels=50, grid_mismatch='error', device='cpu')))
    (folder / 'environment.json').write_text(json.dumps(dict(vodepth_sha256=dict(combined=code))))
    (folder / 'summary.json').write_text(json.dumps(dict(status='complete')))
    return folder / 'per_image.csv'


EXCLUDED = {1: 'row failed', 2: 'common mask has 32 < 50'}       # frame 1: S1 failed; frame 2: S0 has 32 pixels


def write_set(root: Path, gt_seed=0, dtype='float64', code_s1='c0de'):
    """reads/{L1200_dev, B1200_dev, S0_dev, S1_dev}: frame 0 loses 10 balanced pixels to S1's K readout (common mask
    242), frame 1 fails in S1, frame 2 keeps 32 < 50 pixels in S0 (too_few_pixels)."""
    reads = root / 'reads'
    paths = [write_row(reads / 'L1200_dev', 'vitl', p_l, gt_seed=gt_seed, dtype=dtype),
             write_row(reads / 'B1200_dev', 'vitb', p_b, gt_seed=gt_seed, dtype=dtype),
             write_row(reads / f'{S0}_dev', S0, p_s0, gt_seed=gt_seed, dtype=dtype, u_nan={2: slice(0, 220)}),
             write_row(reads / f'{S1}_dev', S1, p_s1, gt_seed=gt_seed, dtype=dtype, fail=(1,),
                       k_nan={0: slice(0, 10)}, code=code_s1)]
    return reads, paths


def run_cli(*argv):
    full = ('teacherdist', 'analyze', *argv)
    return TD.main(len(full), *full)


# --------------------------------------------------------------------------------------------------------------------
def test_per_image_distances_closed_form_and_teacher_eval_common_mask(tmp_path):
    """dl, dphi, mSL_U, rms_U per frame equal their closed forms; the frame exclusions and the per-frame pixel count are
    exactly teacher_eval.Analysis._common's over the same rows (K-readout NaNs, failed row, too few pixels)."""
    _, paths = write_set(tmp_path)
    rows, meta = TE.read_rows(paths), TE.run_meta(paths)
    per, excluded, qa = TD.frame_values(rows, meta, 'vitl')
    A = TE.Analysis(rows, None, meta, 'common', 'frame', need_curve=lambda key, mode: False)
    assert set(excluded) == set(A.common_excluded) == {f for k, f, _, _ in frames() if k in EXCLUDED}
    for k, fid, _, _ in frames():
        if k in EXCLUDED:
            assert excluded[fid].startswith(EXCLUDED[k]) and A.common_excluded[fid].startswith(EXCLUDED[k])
            assert all(fid not in per[lab] for lab in per)
    for lab, par in (('vitl', p_l), ('vitb', p_b), (S0, p_s0), (S1, p_s1)):
        for k, fid, fam, grp in frames():
            if k in EXCLUDED:
                continue
            v, p, q = per[lab][fid], par(k), p_l(k)
            assert v['n'] == A.data[((lab, 1200, 'dev_select'), 'U')][fid]['n'] == (242 if k == 0 else 252)
            assert (v['family'], v['group']) == (fam, grp)
            assert v['dlms'] == pytest.approx(p['l'] - q['l'], abs=1e-12)
            assert v['dfoc'] == pytest.approx(math.log(p['fx'] / q['fx']), abs=1e-12)
            assert v['dfle'] == pytest.approx(v['dfoc'], abs=1e-12)
            assert v['mSL_U'] == pytest.approx(p['c'] - q['c'], abs=1e-12)
            assert v['rms_U'] == pytest.approx(math.hypot(p['c'] - q['c'], p['a']), abs=1e-12)
    assert all(v == dict(v, dlms=0.0, dfoc=0.0, mSL_U=0.0, rms_U=0.0) for v in per['vitl'].values())
    assert qa['max_abs_l_mode_spread'] == 0.0 and qa['max_abs_dfoc_minus_dfle'] < 1e-12
    assert qa['family_group_mismatch'] == 0 and not qa['nonfinite'] and qa['frames_without_reference'] == 0
    assert qa['n_dump_vs_csv'] > 0 and qa['max_dump_vs_csv_raw_absrel'] < 1e-12


def test_distances_are_gt_free_except_the_valid_set(tmp_path):
    """Re-scoring the same predictions against different GT depths (same GT-valid set) changes every GT-referenced
    per_image metric but no teacher distance (float64 dumps: identical up to log rounding)."""
    _, p1 = write_set(tmp_path / 'g0', gt_seed=0)
    _, p2 = write_set(tmp_path / 'g1', gt_seed=7)
    r1, r2 = TE.read_rows(p1), TE.read_rows(p2)
    raw = lambda rows: {(r['model'], r['id'], r['mode']): r['raw_absrel'] for r in rows}   # noqa: E731
    a, b = raw(r1), raw(r2)
    assert max(abs(a[k] - b[k]) for k in a if np.isfinite(a[k])) > 1e-2
    d1, e1, _ = TD.frame_values(r1, TE.run_meta(p1), 'vitl')
    d2, e2, _ = TD.frame_values(r2, TE.run_meta(p2), 'vitl')
    assert set(e1) == set(e2)
    for lab in d1:
        assert set(d1[lab]) == set(d2[lab])
        for fid, v in d1[lab].items():
            for f in ('dlms', 'dfoc', 'mSL_U', 'rms_U'):
                assert d2[lab][fid][f] == pytest.approx(v[f], abs=1e-12)
            assert d2[lab][fid]['n'] == v['n']


def test_paired_change_is_the_harness_group_bootstrap_with_the_diag_rng_labels():
    """paired_change against a per-draw re-implementation: groups drawn with replacement within each family, RNG
    teacher_eval.stable_seed(seed, 'diag|A|B|<family>|<metric>'), frame-weighted mean difference, pooled = mean over
    families draw by draw; LB / UB = 5th / 95th percentiles."""
    rng = np.random.default_rng(3)
    per = {'A': {}, 'B': {}}
    groups = {'F1': ['g0', 'g0', 'g1', 'g2', 'g2'], 'F2': ['h0', 'h1', 'h1', 'h2', 'h3', 'h3']}
    for fam, gs in groups.items():
        for i, g in enumerate(gs):
            for lab in per:
                per[lab][f'{fam}{i}'] = dict(family=fam, group=g, dlms=rng.normal(0, 0.05), dfoc=0.0, mSL_U=0.0,
                                             rms_U=0.0)
    draws, seed = 3000, 11
    res = TD.paired_change(per, 'A', 'B', 'abs:dlms', draws, seed)
    want_pts, want_boot = [], []
    for fam in sorted(groups):
        ids = sorted(i for i in per['A'] if per['A'][i]['family'] == fam)
        g = [per['A'][i]['group'] for i in ids]
        va = np.abs([per['A'][i]['dlms'] for i in ids])
        vb = np.abs([per['B'][i]['dlms'] for i in ids])
        want_pts.append(va.mean() - vb.mean())
        uniq = sorted(set(g))
        r = TE.stable_seed(seed, f'diag|A|B|{fam}|abs:dlms')
        assert res['families'][fam]['rng_label'] == f'diag|A|B|{fam}|abs:dlms' == TD.rng_label('A', 'B', fam,
                                                                                               'abs:dlms')
        boot = []
        for row in r.integers(len(uniq), size=(draws, len(uniq))):
            cnt = np.bincount(row, minlength=len(uniq))[[uniq.index(x) for x in g]].astype(float)
            boot.append((cnt @ va - cnt @ vb) / cnt.sum())
        want_boot.append(boot)
    pooled = np.mean(want_boot, axis=0)
    p = res['pooled']
    assert p['point'] == pytest.approx(np.mean(want_pts), abs=1e-12)
    assert p['lb95'] == pytest.approx(np.quantile(pooled, 0.05), abs=1e-12)
    assert p['ub95'] == pytest.approx(np.quantile(pooled, 0.95), abs=1e-12)
    other = TD.paired_change(per, 'A', 'B', 'dlms', draws, seed)['pooled']          # another label, other draws
    assert other['point'] != p['point'] and other['lb95'] != pytest.approx(p['lb95'], abs=1e-6)
    assert TD.reading('abs:dlms', dict(lb95=-2, ub95=-1)) == 'closer to L'
    assert TD.reading('rms_U', dict(lb95=1, ub95=2)) == 'farther from L'
    assert TD.reading('dlms', dict(lb95=-1, ub95=1)) == 'inconclusive'
    assert TD.reading('dlms', dict(lb95=-2, ub95=-1)) == 'lower'


def test_split_guard():
    for ok in ('dev_select', 'train'):
        TD.check_split(ok)
    for bad in ('dev_estimate', 'confirm', ''):
        with pytest.raises(TD.Refused):
            TD.check_split(bad)


def test_pairs_syntax():
    assert TD.parse_pairs(['E@u0250,@u0000', 'vitb,vitl']) == [('E@u0250', 'E@u0000'), ('vitb', 'vitl')]
    assert TD.parse_pairs(['a-b+c@u0100,x@u0000']) == [('a-b+c@u0100', 'x@u0000')]
    for bad in (['E@u0250'], ['E@u0250,'], ['E,E'], ['E,@u0000'], ['E@u1,@x'], ['@u0,E'], ['A,B', 'A,B'],
                ['A,B,C']):
        with pytest.raises(TD.Refused):
            TD.parse_pairs(bad)


def test_cli_record_comparisons_and_cpu_only(tmp_path, monkeypatch):
    """`analyze` writes a p1.Run record (command.txt with this module's name, config.json with the code identity,
    environment.json, per_image.csv, subjects.csv, comparisons.csv, report.txt, summary.json complete). The pair
    S1 - S0 moves toward L in every distance. No torch device is queried."""
    import torch

    def no_device(*a, **k):
        raise AssertionError('teacherdist touched a torch device')
    monkeypatch.setattr(torch.backends.mps, 'is_available', no_device)
    monkeypatch.setattr(torch.Tensor, 'to', no_device)
    reads, _ = write_set(tmp_path)
    out = tmp_path / 'an'
    assert run_cli('--rows', str(reads), '--controls', str(reads), '--pairs', f'{S1},@u0000', f'{S0},vitl',
                   '--draws', '500', '--out', str(out)) == 0
    for name in ('command.txt', 'config.json', 'environment.json', 'stdout.txt', 'stderr.txt', 'progress.json',
                 'per_image.csv', 'subjects.csv', 'comparisons.csv', 'report.txt', 'summary.json'):
        assert (out / name).is_file(), name
    assert 'research_reset.vodepth.teacherdist analyze' in (out / 'command.txt').read_text()
    cfg = json.loads((out / 'config.json').read_text())
    assert cfg['code'] == HA.code_identity() and cfg['pairs'] == [[S1, S0], [S0, 'vitl']]
    s = json.loads((out / 'summary.json').read_text())
    assert s['status'] == 'complete' and s['exit_code'] == 0 and s['result']['descriptive'] is True
    res = s['result']
    assert res['settings']['mechanics_registered'] is False          # 500 draws
    assert res['settings']['rng_label'] == 'diag|<label A>|<label B>|<family>|<metric>'
    assert res['common_mask']['excluded_frames'] == 2 and sorted(res['subjects']) == sorted([S0, S1, 'vitb'])
    comp = {(c['a'], c['b'], c['metric']): c for c in csv.DictReader((out / 'comparisons.csv').open())}
    assert len(comp) == 2 * len(TD.METRICS)
    for m in TD.DISTANCES:
        c = comp[(S1, S0, m)]
        assert c['reading'] == 'closer to L' and float(c['ub95']) < 0 and int(c['n_frames']) == 10
        assert float(c['point_lp']) == pytest.approx(100 * float(c['point']), rel=1e-12)
        assert c['rng_label'] == f'diag|{S1}|{S0}|{{family}}|{m}'
    lv = {(r['subject'], r['metric']): r for r in csv.DictReader((out / 'subjects.csv').open())}
    c = comp[(S0, 'vitl', 'abs:dlms')]
    assert float(c['point']) == pytest.approx(float(lv[(S0, 'abs:dlms')]['mean']), abs=1e-15)
    pim = list(csv.DictReader((out / 'per_image.csv').open()))
    assert len(pim) == 3 * 10 and {r['subject'] for r in pim} == {S0, S1, 'vitb'}
    assert 'DESCRIPTIVE' in (out / 'report.txt').read_text()


def test_cli_refusals_resume_and_mixed_code(tmp_path, monkeypatch):
    reads, _ = write_set(tmp_path)
    out = tmp_path / 'an'
    base = ['--rows', str(reads), '--controls', str(reads), '--pairs', f'{S1},@u0000', '--draws', '200']
    assert run_cli(*base, '--out', str(out)) == 0
    before = (out / 'summary.json').read_bytes()
    assert run_cli(*base, '--out', str(out)) == 2                            # an existing record needs --resume
    assert (out / 'summary.json').read_bytes() == before
    assert run_cli(*base, '--out', str(out), '--resume') == 0                # same configuration: recomputed
    assert run_cli(*base[:-1], '300', '--out', str(out), '--resume') == 2    # changed knob
    monkeypatch.setattr(HA, 'code_identity', lambda: 'another')
    assert run_cli(*base, '--out', str(out), '--resume') == 2                # changed code identity
    monkeypatch.undo()
    monkeypatch.setattr(TD, 'USE_ASSETS', False)
    assert run_cli(*base, '--out', str(tmp_path / 'x'), '--exp-id', 'VOD-E999') == 2        # both outputs
    assert run_cli(*base[:-2]) == 2                                                          # no output
    assert run_cli('--rows', str(reads), '--pairs', 'A', '--out', str(tmp_path / 'y')) == 2  # malformed pair
    assert not (tmp_path / 'y').exists()
    assert run_cli('--rows', str(reads), '--controls', str(reads), '--pairs', 'nope@u1,@u0',
                   '--out', str(tmp_path / 'z')) == 2                                        # unknown row: recorded
    s = json.loads((tmp_path / 'z' / 'summary.json').read_text())
    assert s['status'] == 'refused' and 'not among the rows' in s['error']
    assert run_cli('--rows', str(reads), '--pairs', f'{S1},@u0000', '--out', str(tmp_path / 'w')) == 0  # L in rows
    # mixed code identities: refused unless --allow-mixed-code (then recorded and not registered)
    reads2, _ = write_set(tmp_path / 'mixed', code_s1='other')
    assert run_cli('--rows', str(reads2), '--controls', str(reads2), '--out', str(tmp_path / 'm1')) == 2
    assert 'code identities' in json.loads((tmp_path / 'm1' / 'summary.json').read_text())['error']
    assert run_cli('--rows', str(reads2), '--controls', str(reads2), '--allow-mixed-code',
                   '--out', str(tmp_path / 'm2')) == 0
    r = json.loads((tmp_path / 'm2' / 'summary.json').read_text())['result']
    assert r['source']['code_mixed'] is True and r['settings']['mechanics_registered'] is False


def test_registered_mechanics_flag_and_mask_own(tmp_path):
    """10,000 draws, seed 20261224, common mask, one identity, complete rows: mechanics_registered. --mask own reads no
    dump (dumps deleted) and gives the same dl / dphi on the frames both masks keep; mSL_U / rms_U are not computed."""
    reads, _ = write_set(tmp_path)
    pairs = ['--pairs', f'{S1},@u0000']
    assert run_cli('--rows', str(reads), '--controls', str(reads), *pairs, '--out', str(tmp_path / 'c')) == 0
    rc = json.loads((tmp_path / 'c' / 'summary.json').read_text())['result']
    assert rc['settings']['mechanics_registered'] is True and rc['settings']['draws'] == 10000
    for d in reads.iterdir():
        for f in (d / 'dumps').iterdir():
            f.unlink()
    assert run_cli('--rows', str(reads), '--controls', str(reads), *pairs, '--out', str(tmp_path / 'c2')) == 0
    assert json.loads((tmp_path / 'c2' / 'summary.json').read_text())['result']['common_mask']['excluded_frames'] == 12
    assert run_cli('--rows', str(reads), '--controls', str(reads), *pairs, '--mask', 'own',
                   '--out', str(tmp_path / 'o')) == 0
    ro = json.loads((tmp_path / 'o' / 'summary.json').read_text())['result']
    assert ro['settings']['mechanics_registered'] is False and ro['settings']['metrics'] == ['abs:dlms', 'abs:dfoc',
                                                                                             'dlms', 'dfoc']
    own = {(r['subject'], r['id']): r for r in csv.DictReader((tmp_path / 'o' / 'per_image.csv').open())}
    com = {(r['subject'], r['id']): r for r in csv.DictReader((tmp_path / 'c' / 'per_image.csv').open())}
    assert set(com) < set(own)                  # own keeps frame 0 and the frames only one subject failed
    for k, r in com.items():
        assert float(own[k]['dlms']) == float(r['dlms']) and float(own[k]['dfoc']) == float(r['dfoc'])
        assert own[k]['mSL_U'] == 'nan' and own[k]['rms_U'] == 'nan'


def test_ignored_controls_must_equal_the_controls_read(tmp_path):
    """Rows of several runs carry their own L / B controls; --controls picks one pair and every other copy is compared
    with it column by column. Equal copies: no warning. A copy differing in one value: a recorded warning and the
    mechanics are not registered (the result is still written)."""
    import shutil
    reads, _ = write_set(tmp_path)
    other = tmp_path / 'other_run'
    for name in ('L1200_dev', 'B1200_dev'):
        shutil.copytree(reads / name, other / name)
    argv = ['--rows', str(reads), str(other), '--controls', str(reads), '--pairs', f'{S1},@u0000']
    assert run_cli(*argv, '--out', str(tmp_path / 'eq')) == 0
    r = json.loads((tmp_path / 'eq' / 'summary.json').read_text())['result']
    ign = r['source']['ignored_ref_rows']
    assert len(ign) == 4 and all(x['max_abs_diff'] == 0 and x['n_compared'] == 36 for x in ign)
    assert not r['source']['warnings'] and r['settings']['mechanics_registered'] is True
    p = other / 'L1200_dev' / 'per_image.csv'
    rows = list(csv.DictReader(p.open()))
    rows[5]['log_metric_scale'] = repr(float(rows[5]['log_metric_scale']) + 1e-6)
    with p.open('w', newline='') as fh:
        w = csv.DictWriter(fh, list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    assert run_cli(*argv, '--out', str(tmp_path / 'ne')) == 0
    r = json.loads((tmp_path / 'ne' / 'summary.json').read_text())['result']
    bad = [x for x in r['source']['ignored_ref_rows'] if x['max_abs_diff'] > 0]
    assert len(bad) == 1 and bad[0]['path'] == str(p) and bad[0]['max_abs_diff'] == pytest.approx(1e-6, rel=1e-6)
    assert any('ignored control vitl' in w for w in r['source']['warnings'])
    assert r['settings']['mechanics_registered'] is False


def test_disk_cap_inside_the_campaign_scratch_and_exp_id_output(tmp_path, monkeypatch):
    """An output inside the campaign scratch is checked with assets.footprint before anything is written (a cap
    excess stops with exit 3 and no record) and again before the tables; outside the scratch nothing is checked.
    --exp-id writes <experiments>/<exp-id>_<name>."""
    from research_reset.vodepth import assets as A
    from research_reset.vodepth import p1 as P
    reads, _ = write_set(tmp_path)
    scratch = tmp_path / 'scr'
    monkeypatch.setattr(P, 'SCRATCH', scratch / 'vod')
    monkeypatch.setattr(A, 'SCRATCH', scratch)
    calls = []

    def over(root, extra=0, **kw):
        calls.append((Path(root), extra))
        raise A.CapExceeded('Temporary disk cap: test', 'disk')
    monkeypatch.setattr(A, 'footprint', over)
    base = ['--rows', str(reads), '--controls', str(reads), '--pairs', f'{S1},@u0000', '--draws', '100']
    assert run_cli(*base, '--out', str(scratch / 'an')) == 3
    assert calls and calls[0][0] == scratch and not (scratch / 'an').exists()
    calls.clear()
    monkeypatch.setattr(A, 'footprint', lambda root, extra=0, **kw: calls.append((Path(root), extra)) or 0)
    assert run_cli(*base, '--out', str(scratch / 'an')) == 0
    assert len(calls) == 2 and calls[1][1] > calls[0][1] > 0
    calls.clear()
    assert run_cli(*base, '--exp-id', 'VOD-E999', '--experiments-root', str(tmp_path / 'exps')) == 0
    assert not calls and (tmp_path / 'exps' / 'VOD-E999_teacherdist' / 'summary.json').is_file()


# --------------------------------------------------------------------------------------------------------------------
# Real data: the archived VOD-E022 heal rows (read-only)
# --------------------------------------------------------------------------------------------------------------------
X = ROOT / 'DepthModelMax_Research' / 'campaigns' / 'v5_macos_20261216' / 'experiments'
LIVE_X = Path('/Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/campaigns/v5_macos_20261216/'
              'experiments')
B1, B2 = 'VOD-E022_b1_heal_tied_heads', 'VOD-E022_b2_heal_width_heads'
# experiments/VOD-E022_diag/diag/diag.json task4_5.dev_paired_changes (x100 = lp): (point, LB, UB) of u0250 - u0000
DIAG = {
    (B2, 'abs:dlms'): (-2.1898011812785017, -2.8532753256041796, -1.531388720085724),
    (B1, 'abs:dlms'): (0.6843999139770556, 0.1664572950000918, 1.1668665460456393),
    (B2, 'abs:dfoc'): (-2.1464858488848373, -2.68884130326803, -1.5577884406095284),
    (B1, 'abs:dfoc'): (-0.5529179349148843, -0.9095986699030115, -0.18702244908173016),
    (B2, 'abs:mSL_U'): (-2.58682070782891, -3.5877055571311045, -1.57370081378354),
    (B1, 'abs:mSL_U'): (0.23732563411747976, -0.21236859951858159, 0.6936053973105216),
    (B2, 'dlms'): (-3.7808635088839324, -4.4300572972214365, -3.1265422335342956),
    (B1, 'dlms'): (-0.7199101409275533, -1.1270150678831634, -0.32238206182632406),
}


def _exp_root():
    for root in (X, LIVE_X):
        if all((root / r / 'harness_reads' / 'L1200_dev' / 'per_image.csv').is_file() for r in (B1, B2)):
            return root
    return None


def test_real_e022_reproduces_the_design_record_and_diag(tmp_path):
    root = _exp_root()
    if root is None:
        pytest.skip('archived VOD-E022 b1 / b2 harness rows not present')
    dumps = json.loads((root / B2 / 'harness_reads' / f'{B2}@u0250_dev' / 'config.json').read_text())['dump_dir']
    if not Path(dumps).is_dir():
        pytest.skip('VOD-E022 dumps not present')
    out = tmp_path / 'real'
    pairs = [f'{r}@{a},@{b}' for r in (B2, B1) for a, b in (('u0250', 'u0000'), ('u0100', 'u0000'),
                                                             ('u0250', 'u0100'))]
    assert run_cli('--rows', str(root / B2 / 'harness_reads'), str(root / B1 / 'harness_reads'),
                   '--controls', str(root / B1 / 'harness_reads'), '--pairs', *pairs, '--out', str(out)) == 0
    res = json.loads((out / 'summary.json').read_text())['result']
    assert res['settings']['mechanics_registered'] is True and res['common_mask']['excluded_frames'] == 0
    assert res['qa']['max_abs_l_mode_spread'] == 0.0 and res['qa']['max_dump_vs_csv_raw_absrel'] < 1e-4
    comp = {(c['a'], c['b'], c['metric']): c for c in res['comparisons']}
    for (run, m), want in DIAG.items():
        c = comp[(f'{run}@u0250', f'{run}@u0000', m)]
        assert c['n_frames'] == 104
        for k, v in zip(('point', 'lb95', 'ub95'), want):
            assert 100 * c[k] == pytest.approx(v, abs=1e-12), (run, m, k)
    # the design record's F4 statement, as printed (lp, 2 decimals)
    fmt = lambda c: (round(100 * c['point'], 2), round(100 * c['lb95'], 2), round(100 * c['ub95'], 2))  # noqa: E731
    assert fmt(comp[(f'{B2}@u0250', f'{B2}@u0000', 'abs:dlms')]) == (-2.19, -2.85, -1.53)
    assert fmt(comp[(f'{B1}@u0250', f'{B1}@u0000', 'abs:dlms')]) == (0.68, 0.17, 1.17)
    diag = root / 'VOD-E022_diag' / 'diag' / 'diag.json'
    if diag.is_file():                          # every overlapping diag number (b1, b2; all three read pairs)
        ch = json.loads(diag.read_text())['task4_5']['dev_paired_changes']
        names = {'abs:dlms': 'dlms', 'abs:dfoc': 'dfoc', 'abs:mSL_U': 'mSL_U', 'dlms': 'signed:dlms',
                 'dfoc': 'signed:dfoc', 'mSL_U': 'signed:mSL_U'}
        n = 0
        for (a, b, m), c in comp.items():
            key = f'{"b2" if a.startswith(B2) else "b1"}:{a.split("@")[1]}-{b.split("@")[1]}'
            if m in names and names[m] in ch.get(key, {}):
                for k in ('point', 'lb95', 'ub95'):
                    assert 100 * c[k] == pytest.approx(ch[key][names[m]][k], abs=1e-12), (key, m, k)
                n += 1
        assert n == 30


# --------------------------------------------------------------------------------------------------------------------
# Review additions (tdist_review, 2026-12-25): regression tests for the two mechanics_registered defects, and tests
# that kill the surviving mutants of the review's mutation run (append-only; nothing above is changed).
# --------------------------------------------------------------------------------------------------------------------
def _edit_csv(path: Path, fn):
    """Rewrite one per_image.csv line by line: fn(row) -> row, or None to drop the line."""
    rows = list(csv.DictReader(path.open()))
    out = [x for x in (fn(dict(r)) for r in rows) if x is not None]
    with path.open('w', newline='') as fh:
        w = csv.DictWriter(fh, list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(out)


def _res(out: Path) -> dict:
    return json.loads((out / 'summary.json').read_text())


def test_review_registered_needs_1200_tokens_and_a_registered_harness_eval(tmp_path):
    """Defects found in review: mechanics_registered was true for rows at a non-registered token count and for rows of
    a harness eval directory whose own record says registered: false. harness analyze requires tok == TOKENS and
    eval_registered; teacherdist now does too (the result is still written)."""
    reads, paths = write_set(tmp_path / 'a')
    argv = ['--controls', str(reads), '--pairs', f'{S1},@u0000', '--draws', '10000']
    assert run_cli('--rows', str(reads), *argv, '--out', str(tmp_path / 'r1200')) == 0
    assert _res(tmp_path / 'r1200')['result']['settings']['mechanics_registered'] is True
    reads2, paths2 = write_set(tmp_path / 'b')
    for p in paths2:
        _edit_csv(p, lambda r: dict(r, tokens='2400'))
    argv2 = ['--controls', str(reads2), '--pairs', f'{S1},@u0000', '--draws', '10000']
    assert run_cli('--rows', str(reads2), *argv2, '--out', str(tmp_path / 'r2400')) == 0
    r = _res(tmp_path / 'r2400')['result']
    assert r['tokens'] == 2400 and r['settings']['mechanics_registered'] is False
    for registered in (False, True):
        ev = tmp_path / f'eval_{registered}'
        ev.mkdir()
        rows = [dict(label=lab, per_image=str(reads / f'{lab}_dev' / 'per_image.csv'), status='complete')
                for lab in (S0, S1)]
        (ev / 'summary.json').write_text(json.dumps(dict(status='complete', result=dict(
            phase='harness-eval', registered=registered, deviations=[] if registered else ['--limit 3'], rows=rows))))
        out = tmp_path / f'an_{registered}'
        assert run_cli('--rows', str(ev), *argv, '--out', str(out)) == 0
        r = _res(out)['result']
        assert [x['kind'] for x in r['source']['rows'][:2]] == ['eval', 'eval']
        assert r['settings']['mechanics_registered'] is registered
        assert any('not registered' in w for w in r['source']['warnings']) is (not registered)


def test_review_unrecorded_code_identity_is_refused_unless_allowed(tmp_path):
    """A row without a recorded code identity (no environment.json) counts as mixed code."""
    reads, _ = write_set(tmp_path)
    (reads / f'{S1}_dev' / 'environment.json').unlink()
    base = ['--rows', str(reads), '--controls', str(reads), '--pairs', f'{S1},@u0000', '--draws', '100']
    assert run_cli(*base, '--out', str(tmp_path / 'n1')) == 2
    assert 'code identities' in _res(tmp_path / 'n1')['error']
    assert run_cli(*base, '--allow-mixed-code', '--out', str(tmp_path / 'n2')) == 0
    r = _res(tmp_path / 'n2')['result']
    assert r['source']['code_identities'][S1] is None and r['source']['code_mixed'] is True
    assert r['settings']['mechanics_registered'] is False


def test_review_ignored_control_nan_or_status_mismatch_is_a_warning(tmp_path):
    """The Amendment 24 control-equality check also flags a value present in one copy and NaN in the other, and a
    status difference (each makes the mechanics unregistered)."""
    import shutil
    reads, _ = write_set(tmp_path)
    fid = frames()[4][1]
    for tag, edit, key in (('nan', lambda r: dict(r, raw_absrel='') if r['id'] == fid and r['mode'] == 'U' else r,
                            'nan_mismatch'),
                           ('status', lambda r: dict(r, status='fail') if r['id'] == fid and r['mode'] == 'K' else r,
                            'status_mismatch')):
        other = tmp_path / f'other_{tag}'
        for name in ('L1200_dev', 'B1200_dev'):
            shutil.copytree(reads / name, other / name)
        p = other / 'L1200_dev' / 'per_image.csv'
        _edit_csv(p, edit)
        out = tmp_path / f'an_{tag}'
        assert run_cli('--rows', str(reads), str(other), '--controls', str(reads), '--pairs', f'{S1},@u0000',
                       '--out', str(out)) == 0
        r = _res(out)['result']
        bad = [x for x in r['source']['ignored_ref_rows'] if x[key]]
        assert len(bad) == 1 and bad[0]['path'] == str(p) and bad[0][key] == 1 and bad[0]['max_abs_diff'] == 0
        assert any('ignored control vitl' in w for w in r['source']['warnings'])
        assert r['settings']['mechanics_registered'] is False


def test_review_kc_factor_and_min_pixel_boundary_match_teacher_eval(tmp_path):
    """Frame 3 keeps exactly 50 common pixels (kept, n = 50), frame 4 keeps 49 (excluded), frame 5 has no Kc factor
    in one row (excluded): the same frames and counts as teacher_eval.Analysis._common."""
    reads = tmp_path / 'reads'
    paths = [write_row(reads / 'L1200_dev', 'vitl', p_l), write_row(reads / 'B1200_dev', 'vitb', p_b),
             write_row(reads / f'{S0}_dev', S0, p_s0, u_nan={3: slice(0, 202), 4: slice(0, 203)}),
             write_row(reads / f'{S1}_dev', S1, p_s1)]
    f3, f4, f5 = frames()[3][1], frames()[4][1], frames()[5][1]
    _edit_csv(paths[3], lambda r: dict(r, kc_factor='') if r['id'] == f5 and r['mode'] == 'Kc' else r)
    rows, meta = TE.read_rows(paths), TE.run_meta(paths)
    per, excluded, _ = TD.frame_values(rows, meta, 'vitl')
    A = TE.Analysis(rows, None, meta, 'common', 'frame', need_curve=lambda key, mode: False)
    assert set(excluded) == set(A.common_excluded) == {f4, f5}
    assert excluded[f4].startswith('common mask has 49 < 50') and excluded[f5] == 'Kc factor missing'
    assert per[S0][f3]['n'] == A.data[((S0, 1200, 'dev_select'), 'U')][f3]['n'] == 50
    assert per[S0][f3]['mSL_U'] == pytest.approx(p_s0(3)['c'], abs=1e-12)


def test_review_gt_valid_mask_disagreement_fails_as_teacher_eval(tmp_path):
    """Rows whose dumps carry different GT-valid masks for one frame (relabelled rows) stop the analysis (failed,
    exit 1), as teacher_eval.Analysis._common raises."""
    reads, paths = write_set(tmp_path)
    gt = gt_of(0)
    gt.ravel()[N_INVALID] = np.nan                                  # one more GT-invalid pixel
    nv = int(np.isfinite(gt).sum())
    TE.write_dump(reads / f'{S0}_dev' / 'dumps' / f'{frames()[3][1]}.npz',
                  {'U': np.zeros(nv), 'K': np.zeros(nv)}, gt, 'float64')
    with pytest.raises(ValueError, match='GT-valid masks differ'):
        TE.Analysis(TE.read_rows(paths), None, TE.run_meta(paths), 'common', 'frame', need_curve=lambda k, m: False)
    out = tmp_path / 'an'
    assert run_cli('--rows', str(reads), '--controls', str(reads), '--pairs', f'{S1},@u0000', '--draws', '100',
                   '--out', str(out)) == 1
    s = _res(out)
    assert s['status'] == 'failed' and 'GT-valid masks differ' in s['error']


def test_review_split_and_token_guards_inside_analyze(tmp_path):
    """dev_estimate rows are refused even with --bucket-check off (the split guard runs inside analyze), and rows of
    two token counts are refused."""
    reads, paths = write_set(tmp_path / 'est')
    for p in paths:
        _edit_csv(p, lambda r: dict(r, split='dev_estimate'))
    base = ['--rows', str(reads), '--controls', str(reads), '--pairs', f'{S1},@u0000', '--draws', '100']
    for extra, name in ((['--bucket-check', 'off'], 'off'), ([], 'err')):
        out = tmp_path / f'an_{name}'
        assert run_cli(*base, *extra, '--out', str(out)) == 2
        s = _res(out)
        assert s['status'] == 'refused' and 'dev_estimate' in s['error'] and not (out / 'per_image.csv').exists()
    reads2, paths2 = write_set(tmp_path / 'tok')
    _edit_csv(paths2[3], lambda r: dict(r, tokens='2400'))
    out = tmp_path / 'an_tok'
    assert run_cli('--rows', str(reads2), '--controls', str(reads2), '--out', str(out)) == 2
    assert 'token counts' in _res(out)['error']


def test_review_registered_flag_tracks_every_registered_setting(tmp_path):
    """Each departure from the registered settings (seed, bucket check, row protocol, row deviations) makes
    mechanics_registered false; the defaults on clean rows make it true."""
    reads, _ = write_set(tmp_path)
    base = ['--rows', str(reads), '--controls', str(reads), '--pairs', f'{S1},@u0000']
    reg = lambda name: _res(tmp_path / name)['result']['settings']            # noqa: E731
    assert run_cli(*base, '--out', str(tmp_path / 'ok')) == 0 and reg('ok')['mechanics_registered'] is True
    assert run_cli(*base, '--boot-seed', '1', '--out', str(tmp_path / 'seed')) == 0
    assert reg('seed')['mechanics_registered'] is False
    assert run_cli(*base, '--bucket-check', 'warn', '--out', str(tmp_path / 'warn')) == 0
    assert reg('warn')['mechanics_registered'] is False
    cfg_path = reads / f'{S0}_dev' / 'config.json'
    cfg = json.loads(cfg_path.read_text())
    cfg_path.write_text(json.dumps(dict(cfg, max_area=300000)))
    assert run_cli(*base, '--out', str(tmp_path / 'proto')) == 0
    assert reg('proto')['mechanics_registered'] is False and reg('proto')['row_protocols_registered'] is False
    cfg_path.write_text(json.dumps(dict(cfg, limit=3)))
    assert run_cli(*base, '--out', str(tmp_path / 'limit')) == 0
    assert reg('limit')['mechanics_registered'] is False and reg('limit')['row_protocols_registered'] is True
    assert any('--limit 3' in d for d in reg('limit')['row_deviations'])


def test_review_paired_change_single_group_nonfinite_and_reading_boundaries():
    """A family with one group has no bootstrap (pooled CI not estimable, reading 'not estimable'); a non-finite
    per-image value drops that frame from that metric only; UB = 0 or LB = 0 reads 'inconclusive'."""
    per = {'A': {}, 'B': {}}
    groups = {'F1': ['g0', 'g0'], 'F2': ['h0', 'h1', 'h2']}
    for fam, gs in groups.items():
        for i, g in enumerate(gs):
            for j, lab in enumerate(per):
                per[lab][f'{fam}{i}'] = dict(family=fam, group=g, dlms=0.01 * (i + 1) * (j + 1), dfoc=0.02 * (i - j),
                                             mSL_U=0.0, rms_U=0.0)
    res = TD.paired_change(per, 'A', 'B', 'abs:dlms', 500, 3)
    assert 'lb95' not in res['families']['F1']['diff'] and 'lb95' in res['families']['F2']['diff']
    assert res['pooled'].get('lb95') is None and 'F1' in res['pooled']['bootstrap']
    assert TD.reading('abs:dlms', res['pooled']) == 'not estimable'
    per['A']['F2' + '1']['dfoc'] = float('nan')
    res = TD.paired_change(per, 'A', 'B', 'abs:dfoc', 500, 3)
    f2 = res['families']['F2']
    ids = ['F20', 'F22']
    want = np.mean([abs(per['A'][i]['dfoc']) for i in ids]) - np.mean([abs(per['B'][i]['dfoc']) for i in ids])
    assert f2['n_frames'] == 2 and f2['diff']['point'] == pytest.approx(want, abs=1e-15)
    assert all(math.isfinite(f2['diff'][k]) for k in ('lb95', 'ub95'))
    for m in ('abs:dlms', 'rms_U', 'dlms'):
        assert TD.reading(m, dict(lb95=-1.0, ub95=0.0)) == 'inconclusive'
        assert TD.reading(m, dict(lb95=0.0, ub95=1.0)) == 'inconclusive'


def test_review_levels_equal_the_pair_against_the_teacher_for_every_metric(tmp_path):
    """subjects.csv levels are family-equal means of x (signed) or |x| (abs:); each equals the point of the pair
    (S, vitl). vitb's signed levels are negative by construction (l - 0.2, c = -0.1)."""
    _, paths = write_set(tmp_path)
    per, _, _ = TD.frame_values(TE.read_rows(paths), TE.run_meta(paths), 'vitl')
    for lab in ('vitb', S0, S1):
        for m in TD.METRICS:
            lv = TD.level(per[lab], m)
            assert lv['mean'] == pytest.approx(TD.paired_change(per, lab, 'vitl', m, 0)['pooled']['point'], abs=1e-15)
    assert TD.level(per['vitb'], 'dlms')['mean'] == pytest.approx(-0.2, abs=1e-12)
    assert TD.level(per['vitb'], 'mSL_U')['mean'] == pytest.approx(-0.1, abs=1e-12)
    assert TD.level(per['vitb'], 'abs:mSL_U')['mean'] == pytest.approx(0.1, abs=1e-12)


def test_review_mask_own_drops_failed_subject_frames(tmp_path):
    """--mask own: a frame enters S only if S's own U row is 'ok' (S1 failed frame 1; S0 has too few pixels on
    frame 2); the other subjects keep those frames."""
    _, paths = write_set(tmp_path)
    per, excluded, qa = TD.frame_values(TE.read_rows(paths), TE.run_meta(paths), 'vitl', mask='own')
    f1, f2 = frames()[1][1], frames()[2][1]
    assert not excluded and qa['frames_without_reference'] == 0
    assert f1 not in per[S1] and f1 in per[S0] and f2 not in per[S0] and f2 in per[S1]
    assert len(per[S1]) == len(per[S0]) == 11 and len(per['vitb']) == 12


def test_review_frame_without_a_teacher_row_gets_no_distance(tmp_path):
    """A frame the teacher row lacks gives no distance for any subject (counted in qa), and the other frames are
    unchanged."""
    _, paths = write_set(tmp_path)
    per0, _, _ = TD.frame_values(TE.read_rows(paths), TE.run_meta(paths), 'vitl')
    f3 = frames()[3][1]
    _edit_csv(paths[0], lambda r: None if r['id'] == f3 else r)
    per, excluded, qa = TD.frame_values(TE.read_rows(paths), TE.run_meta(paths), 'vitl')
    assert qa['frames_without_reference'] == 1 and f3 not in excluded
    for lab in (S0, S1, 'vitb'):
        assert f3 not in per[lab] and f3 in per0[lab]
        assert {k: v for k, v in per0[lab].items() if k != f3} == per[lab]


def test_review_pairs_short_form_needs_exactly_one_at():
    for bad in (['x@y@u0250,@u0000'], ['a@b@c,@u0001']):
        with pytest.raises(TD.Refused):
            TD.parse_pairs(bad)


def test_review_all_rows_unrecorded_or_resumed_identity_is_mixed(tmp_path):
    """Rows that all lack a code identity (no environment.json), or all carry the same 'mixed:' identity of a resumed
    row, are not 'one code identity': refused without --allow-mixed-code."""
    reads, paths = write_set(tmp_path / 'none')
    for p in paths:
        (p.parent / 'environment.json').unlink()
    base = ['--controls', str(reads), '--pairs', f'{S1},@u0000', '--draws', '100']
    assert run_cli('--rows', str(reads), *base, '--out', str(tmp_path / 'n')) == 2
    assert 'code identities' in _res(tmp_path / 'n')['error']
    reads2, paths2 = write_set(tmp_path / 'resumed')
    for p in paths2:
        (p.parent / 'initial_environment.json').write_text(json.dumps(dict(vodepth_sha256=dict(combined='older'))))
    base2 = ['--controls', str(reads2), '--pairs', f'{S1},@u0000', '--draws', '100']
    assert run_cli('--rows', str(reads2), *base2, '--out', str(tmp_path / 'm')) == 2
    assert run_cli('--rows', str(reads2), *base2, '--allow-mixed-code', '--out', str(tmp_path / 'm2')) == 0
    r = _res(tmp_path / 'm2')['result']
    assert set(r['source']['code_identities'].values()) == {'mixed:c0de,older'}
    assert r['source']['code_mixed'] is True and r['settings']['mechanics_registered'] is False


def test_review_mask_own_skips_frames_whose_teacher_row_failed(tmp_path):
    """--mask own: a frame whose teacher U row is not 'ok' gives no distance for any subject (counted in qa)."""
    _, paths = write_set(tmp_path)
    f4 = frames()[4][1]
    _edit_csv(paths[0], lambda r: dict(r, status='fail', reason='nan_prediction') if r['id'] == f4 else r)
    per, excluded, qa = TD.frame_values(TE.read_rows(paths), TE.run_meta(paths), 'vitl', mask='own')
    assert qa['frames_without_reference'] == 1 and not excluded
    assert all(f4 not in per[lab] for lab in per)
    assert len(per['vitb']) == 11


def test_review_stop_at_the_table_disk_check_and_interrupt_are_recorded(tmp_path, monkeypatch):
    """A cap excess at the disk check before the tables stops with exit 3 (status 'stopped', no table written); an
    interrupt during the analysis exits 130 (status 'interrupted'). Both leave a summary.json."""
    from research_reset.vodepth import assets as A
    from research_reset.vodepth import p1 as P
    reads, _ = write_set(tmp_path)
    scratch = tmp_path / 'scr'
    monkeypatch.setattr(P, 'SCRATCH', scratch / 'vod')
    monkeypatch.setattr(A, 'SCRATCH', scratch)
    calls = []

    def second_over(root, extra=0, **kw):
        calls.append(extra)
        if len(calls) > 1:
            raise A.CapExceeded('Temporary disk cap: test', 'disk')
        return 0
    monkeypatch.setattr(A, 'footprint', second_over)
    base = ['--rows', str(reads), '--controls', str(reads), '--pairs', f'{S1},@u0000', '--draws', '100']
    out = scratch / 'an'
    assert run_cli(*base, '--out', str(out)) == 3 and len(calls) == 2
    s = _res(out)
    assert s['status'] == 'stopped' and s['exit_code'] == 3 and 'disk cap' in s['error']
    assert not any((out / n).exists() for n in ('per_image.csv', 'subjects.csv', 'comparisons.csv', 'report.txt'))

    def interrupted(*a, **k):
        raise KeyboardInterrupt('test')
    monkeypatch.setattr(TD, 'frame_values', interrupted)
    out2 = tmp_path / 'int'
    assert run_cli(*base, '--out', str(out2)) == 130
    s = _res(out2)
    assert s['status'] == 'interrupted' and s['exit_code'] == 130
