"""X26: the fair retest of K44. X5.2 seed 0 trained to the home look, with controls. Rules: RULES.md in this folder.

Runs on ilab1. It imports the reviewed K44 code from $VO/code/ra unchanged (x5_lens.py md5 9fddb596...) and changes exactly three things:
  1. x5_lens's results folder OUT is X26's own ($VO/results/x26). Other paths it writes are fresh and asserted absent first:
     the new index /freespace/local/$USER/train/c1k, a copy frozen_<key>.npy in C1's runs folder, the run folder x52_0 (by train_c1);
  2. the gate check need('gate', 'GO') is lifted, because K44's gate said STOP and RULES.md reopens it. No other check is lifted;
  3. the depth guard, which predict.score already applies, is made explicit in the target step and names the view.

usage:
  python x26.py selftest           CPU  made-up data: controls and the reading end to end (no cluster files)
  python x26.py check              CPU  identities and inputs; copies K44's step-1 stop targets in (read-only)
  python x26.py controls           CPU  controls on C1's saved corrections; exit 1 unless "controls pass"
  python x26.py null               GPU  exact-recipe seed null: S0 seeds 0, 1, 2 at last.pt; exit 1 unless "null pass"
  python x26.py targets            GPU  e_K on C1's training views, then the new index c1k (x5_lens.targets('train'))
  python x26.py home S0_RUN X52_RUN GPU the one home look (x5_lens.home)
  python x26.py after              CPU  reading with the seed margin; site-level shuffled-focal readout
"""
import hashlib
import json
import os
import shutil
import sys
import tempfile

U = os.environ.get('USER', '')
VO = os.environ.get('VO', f'/common/users/{U}/vo')
CODE = f'{VO}/code/ra'
OUT = os.environ.get('X26_OUT', f'{VO}/results/x26')
K44_OUT = f'{VO}/results/x5/K44'
os.environ['K44'] = OUT                                  # change 1: x5_lens reads OUT from this at import
os.environ['K44_TMP'] = f'/freespace/local/{U}/x26'      # never written by the steps X26 uses
sys.path.insert(0, CODE)

import numpy as np                                        # noqa: E402

import x3_autopsy as x3                                   # noqa: E402
import x5_lens as x                                       # noqa: E402

EXPECT = {'x5_lens.py': '9fddb596a5c9296ca3abda6622252a14', 'x3_autopsy.py': '9cda56749562cf12fcd4296d008f5aac',
          'train_c1.py': 'c8873606b50cb3b99ee9eb98d4d53ab6', 'models.py': '2f354701c370f7705874b5406b68824f',
          'depth_guard.py': 'f70bc20016f38d4febc5305d6a13e14e', 'train_scale.py': '42fd4dc4f98a276c3ec4e9d474d9f9fa',
          'c1_panel.py': 'd80842c7fc56dbff0f31e63dd38cfcc8', 'predict.py': 'fd0311e966e3531b5038f857b45a7ca8',
          'x4_focal.py': '8087bd7d62fd994efe4161a402c29e31', 'c1_score.py': '9af5ce28075803135dc2903ce96a6102'}
BAR, PAIRS = .10, [(0, 1), (0, 2), (1, 2)]
SIZE_PLANTS, LENS_PLANT, PLANT_DRAWS, SHUFFLES = (0., .10, .15, .20), .40, 20, 200
ORDERED = [(i, j) for i in range(3) for j in range(3) if i != j]
S0 = ('s0_700_0', 's0_700_1', 's0_700_2')

_need, _cuts, CURRENT = x.need, x.cuts, ['']


def need(name, word):                                     # change 2
    if (name, word) == ('gate', 'GO'):
        print("X26: K44's gate said STOP; RULES.md reopens it (PA1 reopen item 2, approved by the team lead). No other check is lifted.", flush=True)
        return
    return _need(name, word)


def cuts(Q):                                              # change 3: remember which view is being solved
    for t in _cuts(Q):
        CURRENT[0] = f"{Q[t[0]]['id']} view {Q[t[0]]['v']}"
        yield t


def solve(m, im, d, fov=None):                            # change 3: x5_lens.solve with the guard explicit
    import torch

    import depth_guard
    from predict import score
    with torch.inference_mode():
        dep = m.infer(torch.from_numpy(im.copy()).cuda().permute(2, 0, 1).float()/255, num_tokens=2400, apply_mask=False, use_fp16=True, fov_x=fov)['depth'].float().cpu().numpy()
    return score(depth_guard.check(dep, im.shape[:2], 'moge2', CURRENT[0]), d)


x.need, x.cuts, x.solve = need, cuts, solve


def md5(p):
    return hashlib.md5(open(p, 'rb').read()).hexdigest()


def write_once(name, o):
    p = f'{OUT}/{name}.json'
    assert not os.path.exists(p), f'{p} exists: one run per rule'
    o['x26_sha256'] = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()
    s = json.dumps(o, indent=1)                           # serialise first, so a failure leaves no file
    open(p, 'x').write(s)
    return p


def runs_dir():
    return f'{x.C1}/runs'


def check():
    got = {f: md5(f'{CODE}/{f}') for f in EXPECT}
    bad = {f: (got[f], EXPECT[f]) for f in EXPECT if got[f] != EXPECT[f]}
    assert not bad, f'code differs from the rules: {bad}'
    assert x.OUT == OUT, (x.OUT, OUT)
    assert json.load(open(f'{K44_OUT}/gate.json'))['verdict'] == 'STOP'
    assert not os.path.exists(x.NEW), f'{x.NEW} exists: X26 needs a fresh index'
    assert not os.path.exists(f'{runs_dir()}/x52_0'), 'x52_0 exists'
    b0 = x.config(f'{runs_dir()}/b0')
    assert os.path.exists(f"{runs_dir()}/frozen_{b0['key']}.npy"), "C1's frozen ln S cache is missing; link() would fail after the target job"
    cfg = {}
    for i, r in enumerate(S0):
        c = x.config(f'{runs_dir()}/{r}')
        assert os.path.exists(f'{runs_dir()}/{r}/last.pt'), r
        q = x3.jl(f'{runs_dir()}/{r}/log.jsonl')[-1]
        assert q['step'] == c['steps'] == 700 and 'stop' in q, (r, q.get('step'))
        assert c['seed'] == i and c['dirs'] == ','.join(f'{x.C1}/{k}' for k in x.DIRS) and c['key'] == b0['key'] and (c['lr'], c['new']) == (4.5e-6, 0), r
        cfg[r] = c
    same = [{k: v for k, v in c.items() if k != 'seed'} for c in cfg.values()]
    assert all(s == same[0] for s in same), 'S0 seeds differ in more than the seed'
    os.makedirs(f'{OUT}/errors', exist_ok=True)
    assert not any(f.startswith('train_') for f in os.listdir(f'{OUT}/errors')), 'training targets exist already'
    copied = {}
    for k in x.DIRS:
        src, dst = f'{K44_OUT}/errors/stop_{k}.jsonl', f'{OUT}/errors/stop_{k}.jsonl'
        if not os.path.exists(dst):
            shutil.copyfile(src, dst)
            os.chmod(dst, 0o444)
        copied[k] = hashlib.sha256(open(dst, 'rb').read()).hexdigest()
        assert copied[k] == hashlib.sha256(open(src, 'rb').read()).hexdigest()
    E = x.stops()
    o = dict(code_md5=got, stop_targets_sha256=copied, stop_photos=len(E), home_photos=sum(r['home'] for r in E), s0=cfg)
    p = f'{OUT}/check.json'
    if os.path.exists(p):                                 # a rerun after a dropped session: same inputs, nothing new written
        old = json.load(open(p)); old.pop('x26_sha256', None)
        assert old == json.loads(json.dumps(o)), 'check.json exists with other content'
        print('check: done before, same content')
        return 0
    print(write_once('check', o))


def readout(E, A):
    """x5_lens.read on two arms -> b_lens and b_size of both, and the rises (arm 1 minus arm 0), each [value, 5%, 95%] (AMENDMENT_1's 90%)."""
    _, D = x.read(E, np.asarray(A))
    c = x.ci90
    return dict(b_lens=[c(D[:, 0, 0]), c(D[:, 0, 1])], b_size=[c(D[:, 1, 0]), c(D[:, 1, 1])],
                lens_rise=c(D[:, 0, 1]-D[:, 0, 0]), size_rise=c(D[:, 1, 1]-D[:, 1, 0]))


def go_on(r):
    return bool(r['size_rise'][0] >= BAR and r['size_rise'][1] > 0)


def seed_fail(r):
    """Seed noise alone reaches the bar, in either direction (which seed is called first is arbitrary)."""
    d = r['size_rise']
    return go_on(r) or bool(d[0] <= -BAR and d[2] < 0)


def reading(r, m):
    """go on (AMENDMENT_1) [report-only: 'within the seed margin' if rise - m < .10] / informative HOME STOP (a rise of .10 excluded at 90%,
    one seed, after the seed margin m) / borderline HOME STOP."""
    if go_on(r):
        return 'go on' if r['size_rise'][0]-m >= BAR else 'go on within the seed margin'
    return 'informative HOME STOP' if r['size_rise'][2] + m < BAR else 'borderline HOME STOP'


def home_sites(E, cols):
    H = [r for r in E if r['home']]
    i = [k for k, r in enumerate(E) if r['home']]
    return x3.sites(H, np.asarray(cols)[i])


def site_shuffled(E, seed):
    """L = e - e_K: the site-mean part permuted among sites within each family; each photo keeps its deviation from its site mean."""
    g = np.random.default_rng(seed)
    E = [dict(r) for r in E]
    for f in x3.FIVE:
        idx = {}
        for k, r in enumerate(E):
            if r['home'] and r['g'] == f:
                idx.setdefault(r['scene'], []).append(k)
        sc = sorted(idx)
        mean = {s: float(np.mean([E[k]['e']-E[k]['e_K'] for k in idx[s]])) for s in sc}
        perm = dict(zip(sc, [mean[s] for s in np.array(sc, dtype=object)[g.permutation(len(sc))]]))
        for s in sc:
            for k in idx[s]:
                E[k]['e'] = E[k]['e_K']+(E[k]['e']-E[k]['e_K']-mean[s])+perm[s]
    return E


def family_lens(E, a):
    """b_lens fitted in each family alone (x5_lens.slopes on one family) -> photo-wise b_lens of its family."""
    L = np.array([r['e']-r['e_K'] for r in E])
    eK = np.array([r['e_K'] for r in E])
    S = home_sites(E, np.c_[L, eK, a])
    b = {f: float(x.slopes({f: S[f]})[0, 0]) for f in S}
    return np.array([b.get(r['g'], 0.) for r in E]), b


def controls():
    p = f'{OUT}/controls.json'
    if os.path.exists(p):                                 # one run per rule: report the stored verdict, never recompute
        v = json.load(open(p))['verdict']
        print('controls: done before,', v)
        return 0 if v == 'controls pass' else 1
    E = x.stops()
    A = np.array([x.saved(b, E) for b in x3.RUNS]).T              # C1's saved corrections, photos x 3 seeds (K44's inputs)
    L = np.array([r['e']-r['e_K'] for r in E])
    eK = np.array([r['e_K'] for r in E])
    g = np.random.default_rng(26)
    diffs = [home_sites(E, A[:, j]-A[:, i]) for i, j in PAIRS]
    s = float(np.mean([np.std(np.concatenate([v - v.mean() for v in d.values()])) for d in diffs]))
    o = dict(pairs=[f'{x3.RUNS[i]}->{x3.RUNS[j]}' for i, j in PAIRS], site_sd_of_seed_differences=s)
    o['seed_null'] = [readout(E, np.c_[A[:, i], A[:, j]]) for i, j in PAIRS]
    o['m_C1'] = max(abs(r['size_rise'][0]) for r in o['seed_null'])
    o['size_plants'] = {}
    for c in SIZE_PLANTS:
        rs = [readout(E, np.c_[A[:, i], A[:, i]-c*eK+x3.noise(g, E, s*2**.5)]) for i in range(3) for _ in range(PLANT_DRAWS)]
        o['size_plants'][str(c)] = dict(go_on_share=float(np.mean([go_on(r) for r in rs])), rises=[r['size_rise'] for r in rs])
    lens = [readout(E, np.c_[A[:, i], A[:, i]-LENS_PLANT*L+x3.noise(g, E, s*2**.5)]) for i in range(3) for _ in range(PLANT_DRAWS)]
    o['lens_plant_coverage'] = float(np.mean([r['lens_rise'][1] <= LENS_PLANT <= r['lens_rise'][2] for r in lens]))
    bl, bf = family_lens(E, A.mean(1))
    o['family_b_lens_C1'] = bf
    o['lens_drop_leak'] = [readout(E, np.c_[A[:, i], A[:, j]+bl*L]) for i, j in ORDERED]
    a = A.mean(1)
    sh = [readout(site_shuffled(E, k), np.c_[a, a]) for k in range(SHUFFLES)]
    o['site_shuffle_b_lens_k44_arm'] = [r['b_lens'][0] for r in sh]
    o['site_shuffle_share_above0'] = float(np.mean([r['b_lens'][0][1] > 0 for r in sh]))
    S = home_sites(E, np.c_[L, eK])
    o['corr_L_eK_within_family'] = {f: float(np.corrcoef(v[:, 0], v[:, 1])[0, 1]) for f, v in S.items()}
    ok = dict(size_plant_20=bool(o['size_plants']['0.2']['go_on_share'] >= .80),
              seed_null=not any(seed_fail(r) for r in o['seed_null']),
              lens_drop_leak=not any(go_on(r) for r in o['lens_drop_leak']),
              site_shuffle=bool(o['site_shuffle_share_above0'] <= .10))
    o['passed'] = ok
    o['verdict'] = 'controls pass' if all(ok.values()) else 'CONTROLS FAIL'
    print(write_once('controls', o))
    print('site sd of seed differences %.4f; seed null size rises %s (m_C1 %.3f)' % (s, [round(r['size_rise'][0], 3) for r in o['seed_null']], o['m_C1']))
    print('size plants, go-on share:', {c: v['go_on_share'] for c, v in o['size_plants'].items()}, '| lens plant coverage %.2f' % o['lens_plant_coverage'])
    print('lens-drop leak, size rises:', [r['size_rise'] for r in o['lens_drop_leak']], '| family b_lens', {f: round(v, 3) for f, v in bf.items()})
    print('site-level shuffled focal, share of b_lens intervals above 0: %.3f' % o['site_shuffle_share_above0'], '| corr(L, e_K) within family', {f: round(v, 2) for f, v in o['corr_L_eK_within_family'].items()})
    print(ok, o['verdict'], flush=True)
    return 0 if o['verdict'] == 'controls pass' else 1


def null():
    """S0's own three seeds at last.pt, same recipe and target: what one seed of noise does to the home look."""
    from train_c1 import summary
    assert json.load(open(f'{OUT}/controls.json'))['verdict'] == 'controls pass', 'controls did not pass'
    p = f'{OUT}/null.json'
    assert not os.path.exists(p), 'one run per rule'
    runs = [f'{runs_dir()}/{r}' for r in S0]
    R, E = x.stop_views(), x.stops()
    assert [r['id'] for r in R] == [r['id'] for r in E]
    s, _ = x.lns(tuple(runs), 'last', R)
    A = s[:, 1:]-s[:, :1]
    gaps = {}
    for run, a in zip(runs, A.T):
        q = x3.jl(f'{run}/log.jsonl')[-1]
        w = summary(R, np.clip([r['e'] for r in E], -.999999, .999999)+a)
        gaps[run] = max(abs(q['stop'][f]-w[f]) for f in w)
        assert q['step'] == x.config(run)['steps'] and gaps[run] < .002, (run, gaps[run])
    x.put(f'{OUT}/null_records.jsonl', [dict(id=r['id'], **{S0[k]: float(A[n, k]) for k in range(3)}) for n, r in enumerate(E)])
    rs = [readout(E, np.c_[A[:, i], A[:, j]]) for i, j in PAIRS]
    o = dict(pairs=[f'{S0[i]}->{S0[j]}' for i, j in PAIRS], readouts=rs, repeat_gap=gaps, m_exact=max(abs(r['size_rise'][0]) for r in rs))
    o['verdict'] = 'null pass' if not any(seed_fail(r) for r in rs) else 'NULL FAILS'
    print(write_once('null', o))
    print('exact-recipe seed null, size rises:', [r['size_rise'] for r in rs], '| m_exact %.3f' % o['m_exact'], '|', o['verdict'], flush=True)
    return 0 if o['verdict'] == 'null pass' else 1


def gpu_gate():
    assert json.load(open(f'{OUT}/controls.json'))['verdict'] == 'controls pass', 'controls did not pass'
    assert json.load(open(f'{OUT}/null.json'))['verdict'] == 'null pass', 'the seed null did not pass'


def targets():
    gpu_gate()
    x.targets('train')
    return 0


def home(s0, x52):
    gpu_gate()
    x.home(s0, x52)
    return 0


def after():
    h = json.load(open(f'{OUT}/home.json'))
    m = json.load(open(f'{OUT}/null.json'))['m_exact']
    R = x3.jl(f'{OUT}/home_records.jsonl')
    E = x.stops()
    assert [r['id'] for r in R] == [r['id'] for r in E]
    A = np.c_[[r['a_s0'] for r in R], [r['a_x52'] for r in R]]
    r = readout(E, A)
    assert abs(r['size_rise'][0]-h['b_size_rise'][0]) < 1e-9 and go_on(r) == (h['verdict'] == 'go on'), 'readout does not repeat home.json'
    sh = [readout(site_shuffled(E, 1000+k), A) for k in range(SHUFFLES)]
    o = dict(amendment_verdict=h['verdict'], reading=reading(r, m), seed_margin_m_exact=m, readout=r,
             site_shuffle_share_above0=dict(s0=float(np.mean([q['b_lens'][0][1] > 0 for q in sh])), x52=float(np.mean([q['b_lens'][1][1] > 0 for q in sh]))))
    print(write_once('after', o))
    print('home look:', h['verdict'], '| reading:', o['reading'], '| size rise %.3f [%.3f, %.3f]' % tuple(r['size_rise']), '| seed margin %.3f' % m,
          '| b_lens S0 %.3f [%.3f, %.3f], X5.2 %.3f [%.3f, %.3f]' % (*r['b_lens'][0], *r['b_lens'][1]), '| site-shuffled focal, share above 0:', o['site_shuffle_share_above0'], flush=True)
    return 0


def selftest():
    """Made-up data with the real home structure (x5_lens.fake_home); no cluster file is read or written."""
    global OUT
    keep = OUT, x.OUT, x.stops, x.saved
    g = np.random.default_rng(7)
    E, L, eK = x.fake_home(g)
    A = {b: -.40*L-.30*eK+x3.noise(g, E, .02)+g.normal(0, .01, len(E)) for b in x3.RUNS}
    x.stops, x.saved = (lambda: [dict(r) for r in E]), (lambda b, R: list(A[b]))
    try:
        for name, rise, want in (('rise .30', .30, 'go on'), ('rise 0', 0., 'informative HOME STOP')):
            OUT = x.OUT = tempfile.mkdtemp(prefix='x26_selftest_')
            assert controls() == 0, 'controls should pass on a clean made-up world'
            try:
                write_once('controls', {})
                raise SystemExit('second write was not refused')
            except AssertionError:
                pass
            json.dump(dict(verdict='null pass', m_exact=.02), open(f'{OUT}/null.json', 'w'))
            a0 = A['b0']; a1 = A['b1']-rise*eK
            x.put(f'{OUT}/home_records.jsonl', [dict({k: r[k] for k in ('id', 'g', 'scene', 'home', 'e', 'e_K')}, a_s0=float(p), a_x52=float(q)) for r, p, q in zip(E, a0, a1)])
            _, D = x.read(E, np.c_[a0, a1]); d = x.ci90(D[:, 1, 1]-D[:, 1, 0])
            json.dump(dict(b_size_rise=d, verdict='go on' if d[0] >= .10 and d[1] > 0 else 'HOME STOP'), open(f'{OUT}/home.json', 'w'))
            after()
            got = json.load(open(f'{OUT}/after.json'))['reading']
            assert got == want, (name, got, want)
            print(f'selftest {name}: reading {got} as expected', flush=True)
            shutil.rmtree(OUT)
        for seed in ('b1', 'b0'):                                    # seeds that differ in size by more than the bar, either direction
            bad = dict(A); bad[seed] = A[seed]-.15*eK
            x.saved = lambda b, R, bad=bad: list(bad[b])
            OUT = x.OUT = tempfile.mkdtemp(prefix='x26_selftest_')
            assert controls() == 1, f'controls should fail when seed {seed} alone differs by .15'
            assert controls() == 1, 'a rerun must report the stored verdict'
            print(f'selftest: controls refuse when seed {seed} differs by .15 in size (and a rerun repeats the stored verdict)', flush=True)
            shutil.rmtree(OUT)
    finally:
        OUT, x.OUT, x.stops, x.saved = keep
    print('selftest passed', flush=True)
    return 0


def main(argc: int, *argv: str) -> int:
    cmd = argv[1] if argc > 1 else ''
    if cmd == 'home' and argc == 4:
        return home(argv[2], argv[3])
    f = dict(selftest=selftest, check=check, controls=controls, null=null, targets=targets, after=after).get(cmd)
    if f is None or argc != 2:
        print(__doc__)
        return 2
    r = f()
    return 0 if r is None else r


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
