"""X38a tests on made-up data (no weights, no GPU). usage: python -m pytest test_x38a.py -q"""
import json
import math
import os
import sys
import time

import numpy as np
import pytest

os.environ.setdefault('USER', 'nobody')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import x38a_common as xc  # noqa: E402
import shards  # noqa: E402
import targets  # noqa: E402
import readout  # noqa: E402
import train_tower as tt  # noqa: E402


# ---------------------------------------------------------------- target math
def test_worked_example(monkeypatch):
    monkeypatch.setattr(xc, 'MIN_PX', 1)
    s = xc.c_star(np.array([.2, .6, 1.3, 2.5]), np.array([1, 1, 1, 1]), np.array([0., .5, 1., 2.]), np.array([1, 1, 1, 0]))
    assert s['n'] == 3 and s['c'] == pytest.approx(.2) and s['al'] == pytest.approx(.066778, abs=1e-6) and -.1+s['c'] == pytest.approx(.1)


def test_consensus_and_crop_targets():
    """Shifted teacher copies: c* = mean shift - B's shift, on the whole photo and on a crop (B run on the crop, target = full map cropped)."""
    g = np.random.default_rng(0); h, w = 96, 128; Z = np.log(2+3*g.random((h, w))); V = np.ones((h, w), bool); V[:5] = False
    shift = dict(moge2=.10, unik3d=-.05, foundationgeo=.25); labels = {f'{t}_U': dict(logd=Z+d, valid=V, fov_x=60., own_mask=int(t != 'unik3d')) for t, d in shift.items()}
    tg = targets.build_target(labels, 'consensus', list(shift), k=2, min_common=64); VB = np.ones((h, w), bool); VB[-3:] = False
    s = xc.c_star(tg['logd'], tg['valid'], Z+.3, VB); assert s['c'] == pytest.approx(np.mean(list(shift.values()))-.3, abs=1e-6) and s['al'] < 1e-6
    y0, y1, x0, x1 = xc.crop_box('k', 1, h, w); assert (y0, y1, x0, x1) == xc.crop_box('k', 1, h, w) and 0 <= y0 < y1 <= h and 0 <= x0 < x1 <= w and xc.crop_box('k', 0, h, w) == (0, h, 0, w)
    s2 = xc.c_star(tg['logd'][y0:y1, x0:x1], tg['valid'][y0:y1, x0:x1], Z[y0:y1, x0:x1]-.2, VB[y0:y1, x0:x1]); assert s2['c'] == pytest.approx(np.mean(list(shift.values()))+.2, abs=1e-6)
    assert xc.photo_box((10, 20, 30, 40), 384, 512, 768, 1024) == (20, 40, 60, 80)


def test_crop_boxes_span_the_zoom_range():
    Z = [512/(b[3]-b[2]) for b in (xc.crop_box(f'p{i}', 1, 384, 512) for i in range(400))]
    assert 1.05 < min(Z) and max(Z) < 2.4 and np.median(Z) == pytest.approx(math.sqrt(1.2*2), rel=.1)


def test_absrel_from_quantiles():
    r = np.random.default_rng(1).normal(.05, .2, 200_000); q = xc.quantiles(r)
    for c in (-.2, 0., .3):
        assert xc.absrel_q(q, c)[0] == pytest.approx(np.mean(np.abs(np.exp(r+c)-1)), rel=2e-3)


def test_two_hot_mean():
    c = np.array([-1.2, -.5, 0., .013, .97]); y = xc.two_hot(c); u = xc.bin_centres()
    assert np.allclose(y.sum(1), 1) and np.allclose(y @ u, np.clip(c, u[0], u[-1])) and len(u) == 48


def test_k_own_weights():
    rows = [dict(src='c1', family='F1', part='F1', place='a', cstar=.0), dict(src='c1', family='F1', part='F1', place='a', cstar=.0), dict(src='c1', family='F1', part='F1', place='b', cstar=.1),
            dict(src='c1', family='F2', part='F2', place='c', cstar=.3)]
    w = xc.row_weights(rows); assert np.allclose(w, [.125, .125, .25, .5]) and xc.k_own(rows) == pytest.approx(.1)


def test_dev_scoring_pieces():
    import dev_score
    g = np.random.default_rng(2); t = 1+4*g.random((30, 40)); t[:3] = 0; p = (t*1.1).astype(np.float32); p[t == 0] = 5
    s, q = dev_score.score_b(p, t.astype(np.float32)); assert s['e'] == pytest.approx(math.log(1.1)) and s['n'] == int((t > 0).sum())
    assert xc.absrel_q(q, 0.)[0] == pytest.approx(s['rel'], rel=1e-3)
    bx = xc.centre_box(30, 40); y0, y1, x0, x1 = bx; assert (y1-y0, x1-x0) == (20, 27)
    assert dev_score.zoom_shift(p, None, p[y0:y1, x0:x1], None, bx) == pytest.approx(0.)                       # depth unchanged on the same pixels: follow 100%
    assert dev_score.zoom_shift(p, None, p[y0:y1, x0:x1]/1.5, None, bx) == pytest.approx(-math.log(1.5))       # read as 1.5x nearer: follow 0%


# ---------------------------------------------------------------- readout
def fake_dev(slopes, fams=4, places=30, photos=3, noise=.03, seed=0, role='rank', names=None, scale=1.):
    """rows with e_B (family offset + place + photo, times scale) and c per run = slope * needed + noise"""
    g = np.random.default_rng(seed); R = []
    for f, name in enumerate(names or [f'F{i}' for i in range(fams)]):
        off = g.normal(-.05, .1)
        for p in range(places):
            u = g.normal(0, .12)
            for k in range(photos):
                e = scale*(off+u+g.normal(0, .08)); R.append(dict(set=name, family=name, role=role, id=f'{f}_{p}_{k}', place=str(p), site=f'{name}/{p}', e_B=e, n=1000, n_truth=1000,
                                                                 c={n: s*(-e)+g.normal(0, noise) for n, s in slopes.items()}))
    return R


def test_slope_matches_c1_audit():
    D = readout.by_family(fake_dev(dict(x=.4)))
    p, d = readout.slope_draws(D, dict(x=lambda r: r['c']['x']), 300)['x']
    au = readout.c1_audit.audit({f: [dict(site=r['site'], old=r['e_B'], new=np.array([r['e_B']+r['c']['x']])) for r in R] for f, R in D.items()}, 10)
    assert p == pytest.approx(au['within_family']['slope'], abs=1e-9)


def test_slope_recovers_planted_and_pairs_seeds():
    D = readout.by_family(fake_dev(dict(x=.35, y=.0), fams=6, places=40, noise=.05))
    S = readout.slope_draws(D, {k: (lambda r, k=k: r['c'][k]) for k in 'xy'}, 1000)
    lo, hi = readout.ci(S['x'][1]); assert abs(S['x'][0]-.35) < .05 and lo < .35 < hi and readout.ci(S['y'][1])[1] < .15
    R = fake_dev(dict(a0=.3, a1=.3, a2=.3, c0=.5, c1=.5, c2=.5), fams=3, places=20); D = readout.by_family(R)       # seed-mean slope = mean of the seed slopes
    S = readout.slope_draws(D, {arm: (lambda r, arm=arm: np.array([r['c'][f'{arm}{s}'] for s in range(3)])) for arm in 'ac'}, 400)
    one = [readout.slope_draws(D, {'x': lambda r, n=n: r['c'][n]}, 10)['x'][0] for n in ('c0', 'c1', 'c2')]; assert S['c'][0] == pytest.approx(np.mean(one), abs=1e-9)
    assert readout.widen(.4, .3, .5, 3) == pytest.approx([.4-.1*math.sqrt(1.5), .4+.1*math.sqrt(1.5)]) and readout.widen(.4, .3, .5, 1) == pytest.approx([.3, .5])


def test_power_sees_a_planted_slope():
    D = readout.by_family(fake_dev({}, fams=5, places=40, photos=3))
    P = readout.power(D, betas=(0., .35), noise=(.5,), reps=40, draws=200)
    q, z = P['table']['noise 0.5, beta 0.35'], P['table']['noise 0.5, beta 0.0']
    assert abs(q['mean']-.35) < .05 and q['p_kill'] < .05 and q['p_lb_above_kill'] > .8 and z['p_kill'] > .8 and q['p_contrast_a0.11'] > .8


def test_calibration_reproduces_c1(tmp_path):
    """C1's stored Gate-1 records give its published .284 (DEV_TIER.md §5) and the frozen noise (frozen.json)"""
    runs = os.path.join(xc.CODE, '..', 'results', 'r4_C1', 'runs')
    if not os.path.exists(f'{runs}/b0/panel/FIORD.jsonl'):
        pytest.skip('C1 records not in this tree')
    o = readout.calibrate(sorted(f'{runs}/b{s}' for s in range(3)), ('ZEDD', 'RELLIS-3D', 'FIORD'), 300); F = xc.frozen()
    assert o['slope'] == pytest.approx(.284, abs=.001) and o['places'] == 55 and round(o['sigma_cal'], 3) == F['sigma_cal'] and round(o['place_share'], 3) == F['place_share']


def seeded(**arms):
    """{'a0': v, 'a1': v, 'a2': v, ...}: every seed of x38a_common.SEEDS"""
    return {f'{arm}{s}': v for arm, v in arms.items() for s in xc.SEEDS}


def run_meta(name, **over):
    """a run's meta as dev_score.load_runs stores it, consistent with train_tower.DEFAULTS"""
    arm = 'c48' if name.startswith('c48') else name[0]; tag = '_lr3' if name.endswith('_lr3') else ''
    m = dict(tt.DEFAULTS, arm=arm, seed=int(name[len(arm):len(name)-len(tag)]), step=tt.DEFAULTS['steps'], head=xc.ARMS[arm]['head'], k_own=0., params_used=22_000_000, bias0=.1,
             targets_sha256='t'*64, code_digest='c'*64, tower_weights_digest='w'*16, final_sha256=f'sha_{name}', lr=3e-5 if tag else tt.DEFAULTS['lr'])
    m.update(over); return m


def pin(monkeypatch, tmp, manifest):
    """a frozen.json that pins this test's manifest (the shipped one pins the cluster's)"""
    json.dump(dict(xc.frozen(), MANIFEST_SHA256=xc.file_sha256(str(manifest))), open(tmp/'frozen.json', 'w')); monkeypatch.setattr(xc, 'FROZEN', str(tmp/'frozen.json'))


def write_manifest(path, R):
    sets = {}
    for r in R:
        sets.setdefault(r['set'], dict(panel='/x', role=r['role'], family=r['family'], photos=[]))['photos'].append([r['id'], r['place']])
    json.dump(dict(x38_dev_manifest=1, sets=sets, exclude_from_training=dict(families=[], sites={})), open(path, 'w'))


def write_dev(tmp, R, runs, part=(0, 1), stem='m_runs0000'):
    """dev_score.py's output for made-up rows (one part) and the runs' meta"""
    i, n = part; p = f'{tmp}/dev_{stem}_{i}of{n}'
    for r in R:
        r.setdefault('rel_B', float(np.mean(np.abs(np.expm1(r['e_B']+np.linspace(-.1, .1, 64)))))); r.setdefault('ln_S0', .2); r.setdefault('ln_s_B', .1)
        r['zoom'] = dict(dz_B=-.1, e_B=r['e_B'], rel_B=r['rel_B'], n=r['n'], n_truth=r['n_truth'], c=dict(r['c']))
    q = np.array([xc.quantiles(r['e_B']+np.linspace(-.1, .1, 64)) for r in R], np.float32).reshape(len(R), xc.QN)
    np.savez(f'{p}.npz', set=np.array([r['set'] for r in R]), id=np.array([r['id'] for r in R]), q=q, qz=q, cls=np.zeros((len(R), 4), np.float16))
    json.dump(dict(runs=runs, b_params=104_000_000, part=f'{i}/{n}', finished=time.time()), open(f'{p}.meta.json', 'w'))
    open(f'{p}.jsonl', 'w').writelines(json.dumps({k: v for k, v in r.items() if k != 'site'})+'\n' for r in R)


def verdict_case(tmp, monkeypatch, sl, rank=None, home_a=.6, mutate=None, parts=None, power=True):
    """a dev dir, frozen manifest, decision file and power.json (written before the dev output, as RULES §7 requires) -> readout args"""
    rank = rank or fake_dev(sl, fams=4, places=40, noise=.01)
    R = rank + fake_dev(dict(sl, **seeded(a=home_a)), places=30, role='report', names=['ARKitScenes', 'MetricScenes-video'], seed=3) + fake_dev(sl, places=10, role='report', names=['other'], seed=4)
    write_manifest(tmp/'m.json', R); pin(monkeypatch, tmp, tmp/'m.json'); allr = [f'{a}{s}' for a in 'abcd' for s in xc.SEEDS]+['c480']
    json.dump(dict(run_tag='', cut=[n for n in allr if n not in sl]), open(tmp/'d.json', 'w'))
    if power:
        P = readout.power(readout.by_family([dict(r) for r in rank]), betas=(0., .35), noise=(1.,), reps=30, draws=200); json.dump(P, open(tmp/'power.json', 'w'))
    runs = {n: run_meta(n) for n in sl}; (mutate or (lambda x: None))(runs); time.sleep(.01)
    for k in (parts or [0]):
        write_dev(tmp, R[k::4] if parts else R, runs, (k, 4) if parts else (0, 1))
    return type('A', (), dict(dev=str(tmp), power=str(tmp/'power.json'), out=str(tmp/'o.json'), controls=None, targets=None, root=None, b_params=104_000_000,
                              manifest=str(tmp/'m.json'), decision=str(tmp/'d.json')))


@pytest.mark.parametrize('c_slope, a_slope, want, note', [(.45, .3, 'PASS', 'consensus'), (.6, .4, 'PASS', 'recipe'), (-.05, .3, 'KILL', None),
                                                          (.1, .3, 'UNCLEAR', 'between-family'), (.25, .3, 'UNCLEAR', 'not met')])
def test_verdict_marks(tmp_path, monkeypatch, c_slope, a_slope, want, note):
    sl = dict(seeded(a=a_slope, b=.3, c=c_slope), d0=.3)          # d with one seed: allowed (its seeds are the first cut)
    a = verdict_case(tmp_path, monkeypatch, sl); readout.verdict(a); o = json.load(open(tmp_path/'o.json')); v = o['verdict']
    assert v['mark'] == want, v
    assert (note or '') in (v['attributed_to'] if want == 'PASS' else (v['note'] or '')), v
    assert abs(o['rank']['slope']['c']['point']-c_slope) < .05 and v['slope_a_ranked']['point'] == pytest.approx(o['rank']['slope']['a']['point']) and o['home']['slope']['a']['point'] > .5
    assert o['params_within_cap'] and o['coverage']['rank']['share'] == 1 and not o['run_check'] and set(o['rank']['leave_one_family_out']) == {'F0', 'F1', 'F2', 'F3'}
    assert o['rank']['zoom_follow']['B']['mean'] == pytest.approx(1-.1/math.log(1.5), abs=1e-6) and set(o['home']['families']) == {'ARKitScenes', 'MetricScenes-video'} and set(o['report']['families']) == {'other'}
    assert {'S0_a', 'S0_c'} <= set(o['rank']['slope']) and 'over_B_dev_oracle_constant_diagnostic' in o['rank']['size']['c'] and 'equivalent_within_mde80' in o['rank']['effects']['label_b_over_a']['size']
    a.out = str(tmp_path/'rec'); readout.export(a); X = xc.read_jsonl(tmp_path/'rec'/'x38a_records.jsonl')
    assert {x['model'] for x in X} >= {'x38a_B', 'x38a_c0', 'x38a_Bk_c'} and {x['frame'] for x in X} == {'W', 'Z'} and all(x['n'] >= .99*x['n_truth'] for x in X)


def test_verdict_needs_every_family(tmp_path, monkeypatch):
    """the slope carried by one family with a wide spread of needed corrections: PASS conditions met, but not without that family -> UNCLEAR"""
    sl = dict(seeded(a=.3, b=.3, c=.1), d0=.3)
    rank = fake_dev(sl, fams=3, places=40, noise=.01) + fake_dev(dict(sl, **seeded(c=.7)), places=40, noise=.01, names=['BIG'], seed=5, scale=4.)
    a = verdict_case(tmp_path, monkeypatch, sl, rank=rank); readout.verdict(a); o = json.load(open(tmp_path/'o.json')); v = o['verdict']
    assert v['mark'] == 'UNCLEAR' and v['slope_c']['point'] > .35 and not v['conditions']['leave_one_family_out'] and all(c for k, c in v['conditions'].items() if k != 'leave_one_family_out')
    assert not o['rank']['leave_one_family_out']['BIG']['ok'] and o['rank']['leave_one_family_out']['F0']['ok'] and o['rank']['family_weight']['BIG'] > .8


def test_verdict_invalid_without_home_learning(tmp_path, monkeypatch):
    a = verdict_case(tmp_path, monkeypatch, seeded(a=.3, b=.3, c=.45, d=.3), home_a=0., power=False)
    json.dump(dict(positive_control_passes=True, kill_powered=True, created=0.), open(tmp_path/'power.json', 'w'))
    readout.verdict(a); o = json.load(open(tmp_path/'o.json')); assert o['verdict']['mark'] == 'INVALID' and o['b_params'] == 104_000_000 and o['params_within_cap']
    assert any('home slope' in w for w in o['verdict']['why']) and len(o['verdict']['why']) == 1


def test_missing_part_is_invalid_and_power_refuses(tmp_path, monkeypatch):
    """review B F3: parts 0, 1 and 3 of 4 -> ranked coverage 75% of the frozen manifest -> INVALID; power refuses the incomplete B-only pass"""
    sl = seeded(a=.3, b=.3, c=.45, d=.3); a = verdict_case(tmp_path, monkeypatch, sl, parts=[0, 1, 3])
    readout.verdict(a); o = json.load(open(tmp_path/'o.json'))
    assert o['verdict']['mark'] == 'INVALID' and o['coverage']['rank']['share'] == pytest.approx(.75, abs=.01) and 'ranked coverage' in o['verdict']['why'][0]
    B = tmp_path/'bonly'; B.mkdir(); R = [r for r in fake_dev({}, fams=4, places=40)]
    for k in (0, 1, 3):
        write_dev(B, R[k::4], {}, (k, 4), stem='m_Bonly')
    with pytest.raises(SystemExit) as e:
        readout.main(0, 'x', 'power', '--manifest', a.manifest, '--dev', str(B), '--out', str(tmp_path/'p.json'))
    assert e.value.code == 2 and not os.path.exists(tmp_path/'p.json')


def test_verdict_refuses_runs_that_differ(tmp_path, monkeypatch):
    """review B F6: one seed trained on other targets -> INVALID, and the readout exits 2"""
    a = verdict_case(tmp_path, monkeypatch, seeded(a=.3, b=.3, c=.45, d=.3), mutate=lambda R: R['b1'].update(targets_sha256='x'*64))
    with pytest.raises(SystemExit) as e:
        readout.verdict(a)
    o = json.load(open(tmp_path/'o.json')); assert e.value.code == 2 and o['verdict']['mark'] == 'INVALID' and 'targets_sha256' in o['run_check'][0]
    assert readout.run_check({'a0': run_meta('a0'), 'a1': run_meta('a1', lr=3e-5)}, '') and not readout.run_check({'a0_lr3': run_meta('a0_lr3')}, '_lr3')
    assert readout.run_check({'a0': run_meta('a0', step=1500)}, '') and readout.run_check({'a0': run_meta('a0', p_full=.3)}, '')


def test_controls_read_one_model_each(tmp_path):
    for m, e in (('moge2', .1), ('moge2_vitb', .3)):
        (tmp_path/f'{m}_0.jsonl').write_text(''.join(json.dumps(dict(model=m, set='S', id=str(i), frame=f, cam='U', level='top', e=e, rel=.2, rel_c=.19)) + '\n' for i in range(3) for f in ('W', 'L')))
    with pytest.raises(AssertionError, match='several models'):
        readout.load_controls(f'moge2={tmp_path}/moge2_*.jsonl')
    C = readout.load_controls(f'moge2={tmp_path}/moge2_[0-9]*.jsonl,moge2_vitb={tmp_path}/moge2_vitb_[0-9]*.jsonl')
    assert len(C['moge2']) == 3 and C['moge2']['S', '0']['e'] == .1 and C['moge2+.0407']['S', '0']['e'] == pytest.approx(.1407) and C['moge2_vitb']['S', '1']['e'] == .3


@pytest.mark.parametrize('tag, code', [('', 4), ('_lr3', 0)])
def test_early_validity_reads_the_decision_runs_and_home_only(tmp_path, monkeypatch, tag, code):
    """review B F2: a0-a2 (home slope .05) and the _lr3 reruns (.5) in one dev dir; the decision file's run tag picks which are read"""
    old, new = seeded(a=.05), {f'{n}_lr3': .5 for n in seeded(a=0)}
    R = fake_dev(dict(old, **new), places=30, role='report', names=['ARKitScenes', 'Hypersim'], seed=3) + fake_dev(dict(seeded(a=9.), **{n: 9. for n in new}), places=5, names=['CARLA'])
    write_manifest(tmp_path/'m.json', R); pin(monkeypatch, tmp_path, tmp_path/'m.json'); json.dump(dict(run_tag=tag, cut=[]), open(tmp_path/'d.json', 'w'))
    for runs, stem in ((old, 'm_runs1111'), (new, 'm_lr3_runs2222')):
        write_dev(tmp_path, [dict(r, c={n: r['c'][n] for n in runs}) for r in R], {n: run_meta(n) for n in runs}, stem=stem)
    a = type('A', (), dict(dev=str(tmp_path), out=str(tmp_path/'v.json'), manifest=str(tmp_path/'m.json'), decision=str(tmp_path/'d.json')))
    assert readout.validity(a) == code; o = json.load(open(tmp_path/'v.json'))
    assert abs(o['slope']['a']['point']-(.5 if tag else .05)) < .05 and set(o['families']) == {'ARKitScenes', 'Hypersim'} and o['runs'] == [f'a{s}{tag}' for s in xc.SEEDS]


def test_dev_parts_named_by_run_list(tmp_path):
    import dev_score
    for n in ('a0', 'a1', 'a0_lr3'):
        (tmp_path/n).mkdir(); (tmp_path/n/'final.pt').write_bytes(n.encode())
    one, two = (dev_score.run_list(','.join(str(tmp_path/n) for n in L)) for L in (('a0', 'a1'), ('a1', 'a0')))
    assert one == (one[0], two[1]) and one[1].startswith('_runs') and dev_score.run_list(str(tmp_path/'a0_lr3'), '_lr3')[1].startswith('_lr3_runs')
    assert dev_score.run_list(str(tmp_path/'a0'))[1] != dev_score.run_list(str(tmp_path/'a0_lr3'))[1] and dev_score.run_list('none') == ([], '_Bonly')
    (tmp_path/'a0'/'final.pt').write_bytes(b'retrained'); assert dev_score.run_list(f'{tmp_path}/a0,{tmp_path}/a1')[1] != one[1]


def test_manifest_pin(tmp_path, monkeypatch):
    assert xc.frozen()['MANIFEST_SHA256'] == '0c64d07b9aaae55a197d1da6afb9d0b8e7d2eb706c6b2bc4fd8863798c4c2174'
    m = tmp_path/'m.json'; m.write_text('{"x38_dev_manifest": 1, "sets": {}}'); pin(monkeypatch, tmp_path, m); assert xc.pinned_manifest(str(m)) == str(m)
    m.write_text('{"x38_dev_manifest": 1, "sets": {"X": {}}}')
    with pytest.raises(SystemExit):
        xc.pinned_manifest(str(m))
    json.dump(dict(xc.frozen(), MANIFEST_SHA256=xc.PLACEHOLDER), open(tmp_path/'frozen.json', 'w'))
    with pytest.raises(SystemExit):
        xc.pinned_manifest(str(m))


def test_exclusions(tmp_path):
    json.dump(dict(x38_dev_manifest=1, sets={}, exclude_from_training=dict(families=['CARLA'], sites={'ARKitScenes': ['s1']})), open(tmp_path/'m.json', 'w'))
    rows = [dict(key='k1', src='c1', family='ARKitScenes', part='ARKitScenes', place='ARKitScenes/s1'), dict(key='k2', src='c1', family='ARKitScenes', part='ARKitScenes', place='ARKitScenes/s2'),
            dict(key='k3', src='c1', family='CARLA', part='CARLA', place='CARLA/t'), dict(key='k4', src='web', family='web', part='web', place='oi/u1')]
    assert tt.excluded(rows, str(tmp_path/'m.json')) == ['k1', 'k3']
    (tmp_path/'x38a').mkdir(); C = [dict(part='ARKitScenes', place='s1', x38a_role='gate'), dict(part='MetricScenes-photo', place='p9', x38a_role='stop'), dict(part='ARKitScenes', place='s2', x38a_role='train')]
    (tmp_path/'x38a'/'c1_photos.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in C))
    assert '1 of 2' in tt.site_keys_check(str(tmp_path/'m.json'), str(tmp_path))                   # MetricScenes-photo/p9 not listed: keys do not match
    json.dump(dict(exclude_from_training=dict(sites={'ARKitScenes': ['s1'], 'MetricScenes-photo': ['p9'], 'CARLA': ['Town03']})), open(tmp_path/'m.json', 'w'))
    assert tt.site_keys_check(str(tmp_path/'m.json'), str(tmp_path)) is None


def test_targets_need_a_complete_merge(tmp_path):
    t = tmp_path/'targets.jsonl'; t.write_text('{"key": "k"}\n')
    with pytest.raises(SystemExit):
        tt.check_targets(str(t))
    json.dump(dict(complete=True, targets_sha256=xc.file_sha256(str(t))), open(tmp_path/'summary.json', 'w')); assert tt.check_targets(str(t)) == xc.file_sha256(str(t))
    t.write_text('{"key": "k2"}\n')
    with pytest.raises(SystemExit):
        tt.check_targets(str(t))


def write_pfm(path, a):
    h, w = a.shape
    with open(path, 'wb') as f:
        f.write(b'Pf\n'+f'{w} {h}\n'.encode()+b'-1.0\n'+np.flipud(a).astype('<f4').tobytes())


def test_dev_reads_npz_and_raw_panels(tmp_path):
    """lead fact 3: InSpaceType (jpg + pfm, no K, the makers' (.01, 10] m), Infinigen2 (16-bit PNG, mm) and ORAD-3D (16-bit PNG, value/256 m) rows name
    their own files; read with evaluate.read_raw as evaluate.py reads them (0 and 65535 = none)"""
    import dev_score
    import prep_dev
    from PIL import Image
    for kind, unit, d in (('infinigen2', 'mm', '111_0'), ('orad3d', 'm256', 'x2021_0222_1720')):
        f = tmp_path/kind/'frames'/d; f.mkdir(parents=True); Image.fromarray(np.full((12, 16, 3), 90, np.uint8)).save(f/'s.jpg')
        z = np.full((12, 16), 2000, np.uint16); z[0, 0] = 0; z[0, 1] = 65535; Image.fromarray(z).save(f/'s.png')
        json.dump(dict(K=[[10., 0, 8], [0, 10., 6], [0, 0, 1]], unit=unit, convention='planar z'), open(f/'s.json', 'w')); prep_dev.rawindex(kind, str(tmp_path/kind), str(tmp_path/'ix'/kind))
    ist = tmp_path/'ist'; ist.mkdir(); Image.fromarray(np.full((40, 64, 3), 120, np.uint8)).save(ist/'0001_L.jpg')
    dep = np.linspace(.005, 12, 20*32, dtype=np.float32).reshape(20, 32); dep[0, :3] = np.nan; write_pfm(ist/'0001.pfm', dep)
    (ist/'index.jsonl').write_text(json.dumps(dict(id='0001', family='InSpaceType', scene='run01', rgb=str(ist/'0001_L.jpg'), depth=str(ist/'0001.pfm'),
                                                   depth_min=prep_dev.IST_RANGE[0], depth_max=prep_dev.IST_RANGE[1], K=None))+'\n')
    npz = tmp_path/'npz'; npz.mkdir(); np.savez(npz/'p.npz', rgb=np.zeros((6, 8, 3), np.uint8), depth=np.full((6, 8), 3., np.float32), K=np.eye(3)); (npz/'index.jsonl').write_text('{"id": "p", "npz": "p.npz"}\n')
    read = dev_score.photo_reader()
    a = read((str(tmp_path/'ix'/'infinigen2'),), '111_0/s'); assert np.allclose(a['depth'][1:], 2.) and a['depth'][0, 0] == 0 and a['depth'][0, 1] == 0 and a['K'][0, 0] == 10 and a['rgb'].shape == (12, 16, 3)
    b = read((str(tmp_path/'ix'/'orad3d'),), 'x2021_0222_1720/s'); assert np.allclose(b['depth'][1:], 2000/256) and b['depth'][0, 1] == 0
    c = read((str(ist),), '0001'); v = np.nan_to_num(dep, nan=0.); keep = (v > .01) & (v <= 10)
    assert c['K'] is None and c['rgb'].shape == (40, 64, 3) and np.array_equal(c['depth'] > 0, keep) and np.allclose(c['depth'][keep], v[keep])
    n = read((str(npz),), 'p'); assert n['depth'].mean() == 3. and n['K'].shape == (3, 3)


def test_web_dedupe_against_dev_photos(tmp_path, monkeypatch):
    """review A F8: a re-encoded copy and a mirrored copy of dev photos are dropped; an unrelated photo is kept"""
    import acquire
    import build_targets
    from PIL import Image, ImageOps
    y, x = np.mgrid[:96, :128]; ims = [np.stack([x*2, y*2, (x*y) % 255], -1), np.stack([(x+2*y) % 255, 255-x, y*2], -1), np.random.default_rng(0).integers(0, 255, (96, 128, 3))]
    ims = [Image.fromarray(np.asarray(a, np.uint8)) for a in ims]; pan = tmp_path/'pan'; pan.mkdir()
    for k in (0, 1):
        np.savez(pan/f'd{k}.npz', rgb=np.asarray(ims[k]), depth=np.ones((96, 128), np.float32))
    (pan/'index.jsonl').write_text(''.join(json.dumps(dict(id=f'd{k}', npz=f'd{k}.npz'))+'\n' for k in (0, 1)))
    json.dump(dict(x38_dev_manifest=1, sets=dict(S=dict(panel=str(pan), role='rank', family='S', photos=[['d0', 'p0'], ['d1', 'p1']]))), open(tmp_path/'m.json', 'w')); pin(monkeypatch, tmp_path, tmp_path/'m.json')
    web = [('oi_copy', ims[0]), ('oi_mirror', ImageOps.mirror(ims[1])), ('oi_other', ims[2])]; P = []
    for key, im in web:
        import io
        b = io.BytesIO(); im.save(b, 'JPEG', quality=90); P.append((key, dict(key=key, source='openimages', phash=f'{acquire.phash(im):016x}'), b.getvalue()))
    shards.write_image_shard(shards.image_shard(str(tmp_path/'ng'), 0), P)
    assert build_targets.main(0, 'x', 'dedupe', '--manifest', str(tmp_path/'m.json'), '--root', str(tmp_path/'ng'), '--shards', '0:1', '--out', str(tmp_path/'dd.json')) == 0
    o = json.load(open(tmp_path/'dd.json')); assert o['drop'] == ['oi_copy', 'oi_mirror'] and o['web_photos'] == 3 and o['dev_photos'] == 2


# ---------------------------------------------------------------- trainer
def toy_parts():
    import torch

    class Enc(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.backbone = torch.nn.Sequential(torch.nn.Conv2d(3, 8, 3, padding=1), torch.nn.ReLU(), torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten())

        def forward(self, x, h, w, return_class_token=True):
            return None, self.backbone(x)
    torch.manual_seed(0); return Enc(), torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.ReLU(), torch.nn.Linear(16, 1))


def toy_rows(n=16, crops=True):
    """uniform-colour photos; c* is a fixed function of the colour, so crops share it"""
    g = np.random.default_rng(0); rows, ims = [], {}
    for i in range(n):
        col = g.integers(0, 256, 3); ims[f'p{i}'] = np.broadcast_to(col.astype(np.uint8), (24, 32, 3)).copy(); c = float(np.clip(1.4*col[0]/255-.7*col[2]/255, -.8, .8))
        views = [dict(j=0, pbox=None, h=24, w=32, t=c, cstar=c, ln_s_B=0.)] + ([dict(j=1, pbox=[2, 20, 4, 28], h=18, w=24, t=c, cstar=c, ln_s_B=0.)] if crops else [])
        rows.append(dict(key=f'p{i}', shard=0, src='web', family='web', part='web', place=f'p{i}', h=24, w=32, t=c, cstar=c, ln_s_B=0., views=views))
    return rows, (lambda r: ims[r['key']])


def toy_fit(tmp, head='reg', **kw):
    import cv2
    enc, sh = toy_parts(); tower = tt.set_head(tt.tower_class()(enc, sh), head); rows, reader = toy_rows()
    o = dict(tt.DEFAULTS, **dict(dict(steps=300, bs=8, accum=1, lr=3e-3, head_lr=3e-3, warm=10, hold=200, tail=20, ema=.9, workers=0, save_every=100, monitor_every=10**6, bias_n=16, aug=0, tokens=16), **kw))
    prep = lambda im: cv2.resize(im, (16, 16), interpolation=cv2.INTER_AREA)
    tt.fit(o, rows, rows[:4], str(tmp), tower, reader, prep, None, lambda v: (16, 16), 'cpu', meta=dict(arm='toy', k_own=0.))
    return tower, rows, reader, prep


@pytest.mark.parametrize('head, tol, kw', [('reg', .05, {}), ('cat48', .06, dict(steps=1500, hold=1300, tail=100))])
def test_trainer_overfits_toy(tmp_path, head, tol, kw):
    import torch
    tower, rows, reader, prep = toy_fit(tmp_path, head, **kw); ck = torch.load(tmp_path/'final.pt', weights_only=True); tower.load_state_dict(ck['ema'])
    V = tt.flatten(rows)[0]; c = tt.predict(tower, V, reader, prep, lambda v: (16, 16), 'cpu', 16, workers=0)
    assert np.mean(np.abs(c-np.array([v['cstar'] for v in V]))) < tol and ck['head'] == head and json.load(open(tmp_path/'DONE.json'))['crop_views'] == 16


def test_trainer_resumes_to_the_same_weights(tmp_path):
    import torch
    toy_fit(tmp_path/'once'); toy_fit(tmp_path/'twice', limit=100); toy_fit(tmp_path/'twice')
    a, b = (torch.load(p/'final.pt', weights_only=True)['ema'] for p in (tmp_path/'once', tmp_path/'twice'))
    assert all(torch.allclose(a[k], b[k], atol=1e-6) for k in a)
    c1, c2 = (json.load(open(p/'config.json')) for p in (tmp_path/'once', tmp_path/'twice'))           # review B F9: the bias fields survive a resume
    assert c2['before_bias'] == pytest.approx(c1['before_bias']) and c2['bias0'] == pytest.approx(c1['bias0'])


def test_trainer_done_is_a_no_op(tmp_path):
    toy_fit(tmp_path); t, n = os.path.getmtime(tmp_path/'final.pt'), len(open(tmp_path/'log.jsonl').readlines())
    toy_fit(tmp_path); assert os.path.getmtime(tmp_path/'final.pt') == t and len(open(tmp_path/'log.jsonl').readlines()) == n
    with pytest.raises(SystemExit):
        toy_fit(tmp_path, lr=1e-3)                                     # another configuration in a finished run dir


def test_timing_cap_and_steady_speed(tmp_path, monkeypatch):
    """review B F5: the steady speed leaves out the start (a 1 s monitor here); a second timing run never trains past the cap"""
    import torch
    slow = tt.site_mean; monkeypatch.setattr(tt, 'site_mean', lambda V, e: (time.sleep(1.), slow(V, e))[1])
    toy_fit(tmp_path, limit=60, time_from=20); L = [json.loads(x) for x in open(tmp_path/'log.jsonl')]
    assert L[-1]['step'] == 60 and L[-1]['steady_steps'] == 40 and L[-1]['img_s_steady'] > 2*L[-1]['img_s'] and 0 <= L[-1]['wait_frac'] < 1
    toy_fit(tmp_path, limit=60, time_from=20); assert len(open(tmp_path/'log.jsonl').readlines()) == len(L) and torch.load(tmp_path/'state.pt', weights_only=True)['step'] == 60
    assert not os.path.exists(tmp_path/'final.pt')


def test_sampler_mixture_and_shapes():
    rows = [dict(src='c1', family='F1', part='F1', place=f'a{i % 5}', views=[0, 1]) for i in range(50)] + [dict(src='c1', family='F2', part='F2', place=f'b{i}', views=[0]) for i in range(10)]
    rows += [dict(src='web', family='web', part='web', place=f'w{i}', views=[0, 1, 2]) for i in range(200)]
    first, crops, k = [], [], 0
    for r in rows:
        first.append(k); crops.append(list(range(k+1, k+len(r['views'])))); k += len(r['views'])
    owner = {f: i for i, r in enumerate(rows) for f in range(first[i], first[i]+len(r['views']))}; shape = lambda f: (f % 3,)
    B = list(tt.micro(rows, first, crops, 16, 400, 0, .5, .5, shape)); F = [f for b in B for f, _ in b]
    assert all(len({shape(f) for f, _ in b}) == 1 for b in B)
    src = np.array([rows[owner[f]]['src'] == 'web' for f in F]); assert abs(src.mean()-.5) < .03
    fam = np.array([rows[owner[f]]['family'] for f in F])[~src]; assert abs((fam == 'F1').mean()-.5) < .04
    wc = [f != first[owner[f]] for f in F if rows[owner[f]]['src'] == 'web']; assert abs(np.mean(wc)-.5) < .04


# ---------------------------------------------------------------- data path: ingest -> labels -> base -> targets -> arms
def test_ingest_base_targets_end_to_end(tmp_path):
    """Hypersim's truth is made sparse (1.6% of pixels, like lidar): it must stay usable (no coverage rule for the truth)."""
    import ingest_c1
    import base_run
    import build_targets
    beta, shift = .2, dict(moge2=.1, metricanything_pointmap=-.1, foundationgeo=.05, unik3d=0., unidepth_v2=.15)
    src, views, root = tmp_path/'src', tmp_path/'views', tmp_path/'ng'; src.mkdir(); views.mkdir(); S, Vw, dense = [], [], {}
    h, w = 96, 128; xx = np.tile(np.linspace(20, 235, w), (h, 1)); K = np.array([[100., 0, 64], [0, 100., 48], [0, 0, 1]])
    for fam in ('ARKitScenes', 'Hypersim', 'CARLA'):
        for s in range(12):
            for k in range(2):
                fid = f'{fam}/{s}/{k}'; rgb = np.stack([xx, np.full((h, w), 30.*k+40), np.full((h, w), 10.*s+5)], -1).astype(np.uint8); d = (1+4*rgb[..., 0]/255.).astype(np.float32); d[:4] = 0
                dense[fid] = d.copy()
                if fam == 'Hypersim':
                    sp = np.zeros_like(d); sp[::8, ::8] = d[::8, ::8]; d = sp
                p = f'{fam}_{s}_{k}.npz'; np.savez(src/p, rgb=rgb, depth=d, K=K); S.append(dict(id=fid, family=fam, scene=f's{s}', npz=p)); Vw.append(dict(id=fid, v=0, family=fam, scene=f's{s}', e=.01, al=.05))
    (src/'index.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in S)); (views/'index.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in Vw))
    assert ingest_c1.main(0, 'x', '--views', str(views), '--sources', str(src), '--root', str(root), '--per', '20', '--home-out', str(tmp_path/'home.json'), '--workers', '1') == 0
    P = xc.read_jsonl(root/'x38a'/'c1_photos.jsonl'); assert len(P) == 48 and {r['family'] for r in P} == {'ARKitScenes', 'Hypersim'}
    home = json.load(open(tmp_path/'home.json')); assert {v['family'] for v in home['sets'].values()} == {'home:ARKitScenes', 'home:Hypersim'}
    nums = sorted({r['shard'] for r in P}); assert {r['shard'] for r in P if r['x38a_role'] == 'train'} == {900000, 900001}
    assert {r['x38a_role'] for r in P if r['shard'] >= 950000} == {'gate', 'stop'}       # holdout shards far from the train shards
    fid = {r['key']: r['c1_id'] for r in P}

    def dense_label(key, hw):            # the dense depth at the label size, as a teacher would see it
        d = dense[fid[key]]; return shards.resize_log_depth(np.log(np.where(d > 0, d, 1)), d > 0, hw)

    def write_labels(lroot, t, i, add, keys=None, dtype=None, src=None):
        ld = shards.label_dir(str(lroot), t, 'U'); os.makedirs(ld, exist_ok=True)
        with shards.ShardWriter(shards.label_shard(str(lroot), t, 'U', i)) as wr:
            for key, lab in (q for j in (src or [i]) for q in shards.iter_labels(f'{root}/x38a/gt/shard-{j:06d}.tar')):
                if keys is None or key in keys:
                    L, V = dense_label(key, lab['logd'].shape)
                    wr.add(f'{key}.npz', xc.encode_label(logd=L+add(key), valid=V, own_mask=int(t not in ('unik3d', 'unidepth_v2')), fov_x=60., teacher=t, cam='U', tokens=-1, w=int(lab['w']), h=int(lab['h'])))
        shards.append_jsonl(f'{ld}/done.jsonl', [dict(shard=i, complete=keys is None, run='test', dtype=dtype or xc.TEACHER_DTYPE.get(t, 'fp32'))])
    for i in nums:                       # teachers: the dense truth shifted by a constant; B's label (moge2_vitb, as label.py writes it) for the b_check
        for t, d in dict(shift, moge2_vitb=beta).items():
            write_labels(root, t, i, lambda key, d=d: d)
    out = tmp_path/'tg'                  # review B F4: B has not run yet, so every shard waits: exit 6, nothing built
    assert build_targets.main(0, 'x', '--root', str(root), '--shards', f'{nums[0]}:{nums[-1]+1}', '--out', str(out), '--workers', '1') == 6 and not os.listdir(out/'parts')

    def fake_b(rgb, where):              # B reads depth from the red channel, scaled by exp(beta); its 'scale head' says ln s = .5
        d = ((1+4*rgb[..., 0]/255.)*math.exp(beta)).astype(np.float32); return d, np.ones(d.shape, bool), 60., .5, np.zeros(4, np.float32)
    for i in nums:
        ok, c, f = base_run.base_shard(i, str(root), fake_b); assert ok, f
        shards.append_jsonl(f'{root}/x38a/base/done.jsonl', [dict(shard=i, complete=True)])
    assert build_targets.main(0, 'x', '--root', str(root), '--shards', f'{nums[0]}:{nums[-1]+1}', '--out', str(out), '--workers', '1') == 0
    dd = tmp_path/'dd.json'; dd.write_text('{"drop": [], "manifest_sha256": "x"}'); merge = lambda: build_targets.main(0, 'x', 'merge', '--out', str(out), '--root', str(root), '--web', '0:0', '--dedupe', str(dd))
    first = out/'parts'/f'shard-{nums[0]:06d}.jsonl'; keep = first.read_text(); first.rename(out/'away')
    assert merge() == 2; (out/'away').rename(first)                                                  # a missing part
    for p in (out/'parts').iterdir():                                                              # the B check fails: median .05 > .01
        p.write_text(''.join(json.dumps(dict(r, b_check=.05))+'\n' for r in xc.read_jsonl(p)))
    assert merge() == 2 and json.load(open(out/'summary.json'))['complete'] is False
    with pytest.raises(SystemExit):
        tt.check_targets(str(out/'targets.jsonl'))
    for i in nums:
        assert build_targets.main(0, 'x', '--root', str(root), '--shards', f'{i}:{i+1}', '--out', str(out), '--workers', '1', '--redo') == 0
    assert first.read_text() == keep and merge() == 0 and tt.check_targets(str(out/'targets.jsonl')) == json.load(open(out/'summary.json'))['targets_sha256']
    R = xc.read_jsonl(out/'targets.jsonl'); tr = [r for r in R if r['role'] == 'train']; assert tr and len(R) == 48
    assert {r['family'] for r in tr if xc.usable(r, 'gt')} == {'ARKitScenes', 'Hypersim'} and all(r['b_check'] < .02 for r in R)
    for r in tr:
        assert r['gt']['c'] == pytest.approx(-beta, abs=.02) and r['cons']['c'] == pytest.approx(np.mean(list(shift.values()))-beta, abs=.02) and len(r['crops']) == xc.N_CROPS
        for v in r['crops']:
            assert v['gt']['c'] == pytest.approx(-beta, abs=.02) and v['cons']['c'] == pytest.approx(np.mean(list(shift.values()))-beta, abs=.02)
    A, Bb = xc.arm_rows(R, 'a'), xc.arm_rows(R, 'b')
    assert [r['key'] for r in A] == [r['key'] for r in Bb] and [len(r['views']) for r in A] == [len(r['views']) for r in Bb] == [3]*len(A)
    assert all(v['t'] == pytest.approx(.5-beta, abs=.02) for r in A for v in r['views']) and not xc.arm_rows(R, 'c')

    # the fp32 audit (RULES §12.3): a stratified list (6 train-site photos per family, seeded) in its own shard; fp32 labels equal to the bf16 ones
    # up to noise -> ACCEPT; 3% apart -> FLAG
    for name, off, want in (('same', 0., 0), ('apart', .03, 5)):
        assert build_targets.main(0, 'x', 'audit-list', '--root', str(root), '--out', str(tmp_path/name), '--per', '6', '--families', 'ARKitScenes,Hypersim') == 0
        L = json.load(open(tmp_path/name/'audit_keys.json'))['keys']; keys = [q['key'] for q in L]; g = np.random.default_rng(1); jitter = {k: g.normal(0, .002) for k in keys}
        assert [q['family'] for q in L].count('ARKitScenes') == 6 == [q['family'] for q in L].count('Hypersim') and {q['shard'] for q in L} <= {900000, 900001}
        assert sorted(shards.ImageShard(shards.image_shard(str(tmp_path/name), xc.AUDIT_SHARD)).keys()) == sorted(keys)
        for t in ('moge2', 'metricanything_pointmap', 'foundationgeo'):
            write_labels(tmp_path/name, t, xc.AUDIT_SHARD, lambda key, t=t, off=off: shift[t]+jitter[key]+off, keys=set(keys), dtype='fp32', src=sorted({q['shard'] for q in L}))
        assert build_targets.main(0, 'x', 'audit', '--root', str(root), '--fp32-root', str(tmp_path/name), '--out', str(tmp_path/f'{name}.json')) == want
        o = json.load(open(tmp_path/f'{name}.json')); assert o['photos'] == 12 and o['keys'] == keys and set(o['teachers']) == {'moge2', 'metricanything_pointmap', 'foundationgeo', 'consensus'}
    assert [q['key'] for q in json.load(open(tmp_path/'same'/'audit_keys.json'))['keys']] == keys                                       # seeded: the same list twice
    assert o['mark'] == 'FLAG' and o['teachers']['moge2']['flip_median'] == pytest.approx(.03, abs=.006) and o['families'] == {'ARKitScenes': 6, 'Hypersim': 6}

    shards.append_jsonl(f'{shards.label_dir(str(root), "moge2", "U")}/done.jsonl', [dict(shard=900000, complete=True, run='test', dtype='fp32')])
    assert build_targets.main(0, 'x', '--root', str(root), '--shards', '900000:900001', '--out', str(out), '--redo', '--workers', '1') == 2      # precision differs from RULES


def test_dev_panel_file_list(tmp_path, monkeypatch):
    import dev_score
    for d, ids in (('ilab1/train/src/pi', ['p1', 'p2', 'p3']), ('ilab1/train/src/ark', ['a1'])):
        (tmp_path/d).mkdir(parents=True)
        (tmp_path/d/'index.jsonl').write_text(''.join(json.dumps(dict(id=i, npz=f'{i}.npz'))+'\n' for i in ids))
        for i in ids:
            (tmp_path/d/f'{i}.npz').write_bytes(b'x'*10)
    M = dict(x38_dev_manifest=1, sets=dict(Infinigen=dict(panel=[str(tmp_path/'ilab1/train/src/pi'), '/elsewhere/inf2'], photos=[['p1', 'r1'], ['p3', 'r2'], ['q9', 'r3']], role='rank'),
                                           ARKitScenes=dict(panel=str(tmp_path/'ilab1/train/src/ark'), photos=[['a1', 's']], role='report'),
                                           ZEDD=dict(panel=str(tmp_path/'common/zedd'), photos=[['z1', 'z1']], role='rank')))
    json.dump(M, open(tmp_path/'m.json', 'w')); pin(monkeypatch, tmp_path, tmp_path/'m.json'); assert dev_score.main(0, 'x', 'files', '--manifests', str(tmp_path/'m.json'), '--base', str(tmp_path/'ilab1'), '--out', str(tmp_path/'l.txt')) == 0
    assert (tmp_path/'l.txt').read_text().split() == ['train/src/ark/a1.npz', 'train/src/ark/index.jsonl', 'train/src/pi/index.jsonl', 'train/src/pi/p1.npz', 'train/src/pi/p3.npz']


def test_slurm_seconds_multiline():
    import x38a_common as xc
    assert xc.slurm_seconds('1-02:03:04') == 93784
    assert xc.slurm_seconds('2:36:00\n3:00:00') == 9360       # array master id: squeue lists several tasks
    assert xc.slurm_seconds('45:00') == 2700
