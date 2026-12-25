"""Self test of rebuild.py on made-up rows whose answers are known by hand. usage: python -B rebuild_test.py"""
import contextlib
import io
import json
import math
import os
import tempfile

import rebuild as rb

D = 0.1                                      # spread of the made-up seeds: ln(work) = ln(c) +D, -D, +D, -D
W = 5 * 1000 * math.cosh(D)                  # median of 1000 e^D, 1000 e^-D (twice each) times 5
TA, TB = 0.900, 0.895


def curve(cross, W, split, T, h):
    """Crosses T at `cross`, T - 0.005 at cross/2, T - 0.010 at cross/4, all exactly (the target lies in the middle of two scorings)."""
    pts = [(5, T - .02), (cross / 4 - 10, T - .0115), (cross / 4 + 10, T - .0085), (cross / 2 - 10, T - .0065), (cross / 2 + 10, T - .0035), (cross - 10, T - h), (cross + 10, T + h)]
    pts = [p for p in pts if p[0] < W - 1]
    pts.append((W, pts[-1][1]))
    return [dict(u=u, updates=int(u), devA=[0.5, 0.5, y] if split == 'devA' else None, devB=[0.5, 0.5, y] if split == 'devB' else None) for u, y in pts]


HALVES = [dict(u=s * W, point=i + 1, own=1.0, other=0.9, agree=True) for i, s in enumerate((.02, .1, .25, .5))]


def row(arm, version, H, rate, batch, seed, cross, budget, outer=False, factor=None, split='devA', T=TA, h=.002, **more):
    r = dict(arm=arm, version=version, H=H, rate=rate, batch=batch, outer=outer, factor=factor, seed=seed, budget=budget, curve=curve(cross, budget, split, T, h),
             halves=HALVES if arm in ('CP', 'CP0', 'RI') else [], left_out=[], regrouped_at=[] if arm in ('OR', 'LS', 'LY') else [100.0],
             u_by_part=dict(steps=1.0, coupling=400.0 if arm == 'CP' else 0.0, grouping=0.0), broken_down=None)
    r.update(more)
    return r


def four(arm, version, H, rate, batch, c, budget, seeds=(1, 2, 3, 4), **more):
    return [row(arm, version, H, rate, batch, q, c * math.exp(D if q % 2 else -D), budget, **more) for q in seeds]


def world(cp_slow=1.0, r1_slow=1.0):
    """Ordinary: best batch 512 rate 1e-3 (1000 u). Seven settings are fast; (2048, 2e-3) must be left out for (128) and (8192)."""
    parts = {}
    fast = {(512, 1e-3): 1000, (512, 2e-3): 1300, (512, 5e-4): 1400, (2048, 1e-3): 1500, (2048, 2e-3): 1600, (128, 1e-3): 2500, (8192, 1e-3): 3000}
    o = []
    for b in (128, 512, 2048, 8192):
        for i in range(7):
            rate = 1.25e-4 * 2 ** i
            best = (b, rate) == (512, 1e-3)
            seeds = (1, 2, 3, 4) if (b, rate) in fast and (b, rate) != (2048, 2e-3) else (1,)
            o += four('OR', None, None, rate, b, fast.get((b, rate), 3200), 3900, seeds, h=.003 if best else .002, best_devB=[.1, .2, .898 if best else .897])
    parts['ordinary'] = o
    c = {('CP', 'V1', 32, 1e-3): 2400, ('CP', 'V1', 32, 3e-4): 2600, ('CP', 'V2', 128, 1e-3): 2000, ('CP', 'V2', 32, 1e-3): 2100, ('CP', 'V3', 128, 3e-4): 2200, ('CP', 'V3', 32, 1e-3): 2300,
         ('R1', 'V1', 32, 1e-3): 3000, ('R1', 'V1', 128, 1e-3): 3100, ('R1', 'V2', 8, 3e-3): 2500, ('R1', 'V2', 32, 1e-3): 2550, ('R1', 'V3', 32, 1e-3): 2400, ('R1', 'V3', 128, 1e-3): 2700,
         ('LY', 'V1', 8, 1e-3): 2000, ('LY', 'V1', 32, 1e-3): 2050, ('LY', 'V2', 32, 1e-3): 2800, ('LY', 'V2', 128, 1e-3): 2900, ('LY', 'V3', 32, 1e-3): 3000, ('LY', 'V3', 8, 1e-3): 3100}
    slow = dict(CP=cp_slow, R1=r1_slow, LY=1.0)
    t = []
    for arm in ('CP', 'R1', 'LY'):
        for v in ('V1', 'V2', 'V3'):
            for H in (8, 32, 128):
                for rate in (3e-4, 1e-3, 3e-3):
                    k = (arm, v, H, rate)
                    t += four(arm, v, H, rate, 512, c.get(k, 3900) * slow[arm], W, (1, 2, 3, 4) if k in c else (1,))
    ls = {(128, False, 8, 1e-3): 1200, (128, False, 32, 1e-3): 1300, (128, False, 8, 3e-4): 1400, (128, True, 32, 1e-3): 1500, (128, True, 8, 1e-3): 1600, (512, False, 8, 1e-3): 3000}
    for b, outer in ((128, False), (128, True), (512, False)):
        for H in (8, 32, 128):
            for rate in (3e-4, 1e-3, 3e-3):
                k = (b, outer, H, rate)
                t += four('LS', None, H, rate, b, ls.get(k, 3900), W, (1, 2, 3, 4) if k in ls else (1,), outer=outer)
    parts['tune'] = t
    return parts


def add_edges(parts):
    # the two fast ones go on to four seeds, the four slow ones stay on seed 1
    e = four('CP', 'V2', 512, 1e-3, 512, 1900, W) + four('CP', 'V3', 512, 3e-4, 512, 1700, W) + four('CP', 'V3', 128, 1e-4, 512, 3500, W, (1,))
    e += four('R1', 'V2', 2, 3e-3, 512, 3500, W, (1,)) + four('R1', 'V2', 8, 1e-2, 512, 3500, W, (1,)) + four('LS', None, 2, 1e-3, 128, 3500, W, (1,))
    parts['edges'] = e


def add_more(parts):
    m = []
    for H in (8, 32, 128):
        for rate in (3e-4, 1e-3, 3e-3):
            m += four('R2', 'V3', H, rate, 512, {(128, 1e-3): 2100, (32, 1e-3): 2200}.get((H, rate), 3900), W, (1, 2, 3, 4) if rate == 1e-3 and H > 8 else (1,))
    m += four('R2', 'V3', 512, 1e-3, 512, 3500, W, (1,))
    for arm, H, best in (('CP0', 512, (.5, 3e-3)), ('R0', 32, (.5, 1e-3))):
        for w in (.25, .5, 1.0):
            for rate in (3e-4, 1e-3, 3e-3):
                k = (w, rate)
                m += four(arm, 'V3', H, rate, 512, 2600 if k == best else 2700 if k == (1.0, 1e-3) else 3900, W, (1, 2, 3, 4) if k in (best, (1.0, 1e-3)) else (1,), factor=w)
    m += four('CP0', 'V3', 512, 1e-2, 512, 3500, W, (1,), factor=.5)
    parts['more'] = m


FROZEN = {'CP': ('V3', 512, 3e-4, 512), 'R1': ('V3', 32, 1e-3, 512), 'R2': ('V3', 128, 1e-3, 512), 'LY': ('V3', 32, 1e-3, 512), 'OR': (None, None, 1e-3, 512), 'LS': (None, 8, 1e-3, 128),
          'CP0': ('V3', 512, 3e-3, 512), 'R0': ('V3', 32, 1e-3, 512)}


def add_final(parts, ratio, cp_miss=(), n=23):
    """CP needs 1500 u; every rival ratio x 1500 with ln noise +0.05, -0.05, ..., 0 for seed 123"""
    f = []
    for arm, s in FROZEN.items():
        for q in range(101, 101 + (n if arm in rb.FULL_N_ARMS else 20)):
            noise = 0.0 if arm == 'CP' or q == 123 else (.05 if q % 2 else -.05)
            cross = 9000 if arm == 'CP' and q in cp_miss else 1500 * dict({'CP': 1.0}, **ratio).get(arm, 1.4) * math.exp(noise)
            f.append(row(arm, *s, q, cross, W, factor=.5 if arm in ('CP0', 'R0') else None, split='devB', T=TB, average=2))
    parts['final'] = f


def run(parts, notes=None, opt=None, picks=True):
    log = []
    res, fin = rb.everything(parts, notes or {}, {**rb.DEFAULT, **(opt or {})}, lambda kind, text, ok=None: log.append((kind, text, ok)))
    if not picks:                            # slowed worlds: on seed 1 many made-up settings tie, so the picks are not the ones laid down
        log = [x for x in log if 'went on to four seeds' not in x[1]]
    assert all(ok for kind, _, ok in log if kind == 'check'), [x for x in log if x[0] == 'check' and not x[2]]
    return res, fin, log


def near(a, b, tol=1e-6):
    assert abs(a - b) <= tol * max(1, abs(b)), (a, b)


def names(asks):
    return {k: sorted((s.version, s.H, s.rate) for s in v) for k, v in asks.items()}


def main(argc: int, *argv: str) -> int:
    # work to target
    c = [dict(u=u, devA=[a] * 3) for u, a in ((10, .5), (20, .85), (30, .7), (40, .9), (50, .9))]
    near(rb.work(c, 'devA', 0, .8, 100)[0], 35)                      # the single point at 20 does not count; .7 to .9 is half way
    assert rb.work(c[:4], 'devA', 0, .8, 100) == (100, True)         # above the target at the last scoring only
    assert rb.work(c, 'devA', 0, .4, 100) == (10, False)             # there from the first scoring on
    assert rb.work(c, 'devA', 0, .8, 34) == (34, True)               # crossed after W
    assert rb.work(c, 'devA', 0, .8, 100, end=34) == (100, True)     # crossed after the end of a shorter run (ordinary training): a miss, with work W
    # t values of the tables, and limits by hand: 0 and 0.2 have mean 0.1, spread 0.1414, half width 6.314 x 0.1
    for df, t in ((1, 6.3138), (3, 2.3534), (19, 1.7291), (39, 1.6849)):
        near(rb.t_quantile(.95, df), t, 1e-4)
    assert rb.limits([.883 - .88] * 20)[2] == .003                   # not .0030000000000000027
    m, lo, hi = rb.limits([0, .2])
    near(m, .1), near(lo, .1 - .63138, 1e-4), near(hi, .1 + .63138, 1e-4)
    # number of seeds: ln work +-d has pooled spread d sqrt(4/3); times sqrt 2, 1.73 / 0.06 gives (47.085 d)^2
    b = lambda d, miss=False: rb.Best(None, 0, 0, 0, [math.exp(x) for x in (5 + d, 5 - d, 5 + d, 5 - d)], [miss, False, False, False])
    assert [rb.final_seeds([b(d), b(9, True)])[0] for d in (.05, .1, .2)] == [20, 23, 40] and rb.final_seeds([b(9, True)])[0] == 40
    # target, budget, next values
    p = world()
    res, _, _ = run(p)
    near(res['TA'], TA), near(res['TB'], TB), near(res['W'], W)
    assert res['or_asks'] == [] and res['version'] == 'V2' and res['r1_version'] == 'V3'
    assert names(res['asks']) == {'CP': [('V2', 512, 1e-3)], 'R1': [('V2', 2, 3e-3), ('V2', 8, 1e-2)], 'R1b': [], "CP in R1b's version": [('V3', 128, 1e-4), ('V3', 512, 3e-4)], 'LS': [(None, 2, 1e-3)], 'LY': []}
    assert rb.reserve_count(res) == (0, 24, 0)
    assert names(run(p, opt={'LY_edges': 1})[0]['asks'])['LY'] == [('V1', 2, 1e-3)]
    # after the next values the version moves to V3, where R1 is best: no R1b
    add_edges(p)
    res, _, _ = run(p)
    assert res['version'] == 'V3' == res['r1_version'] and res['no_race'] is None and names(res['asks'])['CP'] == [('V2', 512, 1e-3)]
    add_more(p)
    res, _, _ = run(p)
    got = {a: (x.setting.version, x.setting.H, x.setting.rate, x.setting.batch) for a, x in res['settings'].items()}
    assert got == FROZEN and res['settings']['CP0'].setting.factor == .5 == res['settings']['R0'].setting.factor
    assert res['n'] == 23 and all(x.average == 2 for x in res['settings'].values()) and rb.reserve_count(res) == (0, 12, 2) and res['untried'] == []
    # final rows: mean ln ratio exactly ln 1.25; spread .05 (22 values of +-.05, one 0, 22 degrees); half width 1.7171 x .05 / sqrt 23
    add_final(p, {'R1': 1.25, 'R2': 1.2})
    res, fin, _ = run(p)
    x, h = fin['table']['R1'], 1.71714 * .05 / math.sqrt(23)
    near(x['ratio'], 1.25), near(x['lower'], 1.25 * math.exp(-h), 1e-5), near(x['upper'], 1.25 * math.exp(h), 1e-5)
    assert fin['work_part'] and fin['grouping'][0] == 'open' == fin['word']
    near(fin['other']['LY / CP'][0], 1.4)
    # measured four times for 400 u, three of them (at 2, 10, 25% of W = 100, 502, 1256 u) before 1500 u: 300 u go off CP's work
    near(fin['other']['R1 / CP without the cost of measuring and grouping'][0], 1.25 * 1500 / 1200)
    p['more_final'] = [row('RI', *FROZEN['CP'], q, 1650, W, split='devB', T=TB) for q in range(101, 121)]
    near(run(p)[1]['other']['RI / CP'][1], 1.1)                      # 1650 / 1500 on every seed: no spread
    del p['more_final']
    plan = dict(target=dict(devA=TA, devB=TB, lower_by=0), budget=W, seeds=23, version='V3', no_race=None,
                settings={a: dict(arm=a, version=s[0], H=s[1], rate=s[2], batch=s[3], outer=False, factor=.5 if a in ('CP0', 'R0') else None, average=2) for a, s in FROZEN.items()})
    seen = []
    rb.compare_plan(res, plan, 'freeze.1.json', lambda kind, text, ok: seen.append(ok))
    assert len(seen) == 8 + 8 and all(seen)
    plan['settings']['R1']['rate'], seen[:] = 3e-4, []
    rb.compare_plan(res, plan, 'freeze.1.json', lambda kind, text, ok: seen.append(ok))
    assert seen.count(False) == 1
    score = lambda **up: dict(score=dict(test={f'{r["arm"]} seed {r["seed"]}': .89 + up.get(r['arm'], 0) + .0001 * (r['seed'] % 2) for r in p['final']}))
    assert run(p, score())[1]['grouping'][0] == 'WORKS' and run(p, score())[1]['speed'][0] == 'open'
    assert run(p, score(R1=.005))[1]['grouping'][0] == 'UNCLEAR'                     # not shown to be as accurate as R1
    add_final(p, {'R1': 1.25, 'R2': 1.0})
    fin = run(p, score())[1]
    assert fin['grouping'][0] == 'FAILS' == fin['word'] and fin['speed'][0] == 'not tested'
    assert run(p, dict(score(), target=dict(measuring=dict(V3=dict(proven=False)), aim=dict(devA=TA, devB=TB))))[1]['grouping'][0] == 'UNCLEAR'      # Amendment 1, A5
    for r in p['final']:
        if r['arm'] == 'CP':
            r['halves'] = [dict(v, other=.7 if v['point'] == 2 else .9) for v in HALVES]
    fin = run(p, score())[1]
    assert fin['grouping'][0] == 'UNCLEAR' and fin['grouping'][1].startswith('By work alone')
    for r in p['final']:
        if r['arm'] == 'CP':
            r['halves'] = [dict(v, other=.7 if v['point'] == 4 else .9) for v in HALVES]      # 50% of W is after the target: does not count
    assert run(p, score())[1]['grouping'][0] == 'FAILS'
    add_final(p, {'R1': 2.2, 'R2': 2.2}, cp_miss=(101, 102))
    assert run(p, score())[1]['grouping'][0] == 'WORKS'                              # 2 misses of 23 are allowed
    add_final(p, {'R1': 2.2, 'R2': 2.2}, cp_miss=(101, 102, 103))
    assert run(p, score())[1]['grouping'][0] == 'UNCLEAR'                            # 3 are not
    p['final'].pop()
    assert 'word' not in run(p, score())[1]                                          # a row is missing: no answer
    # step 9.6. CP three times slower: best setting 6000 u, misses T everywhere; T - 0.5 points at half of it, 3000 e^0.1 = 3316 < 0.7 W = 3517
    res = run(world(cp_slow=3), picks=False)[0]
    assert res['no_race'] is True and res['lower'] == .005 and res['version'] == 'V2' and not res['impossible']
    res = run(world(cp_slow=3, r1_slow=3), picks=False)[0]                           # R1 in V2: 3750 e^0.1 too late, a quarter of 7500 is in time
    assert res['lower'] == .010
    res = run(world(cp_slow=3, r1_slow=3), opt={'lower_R1': 1}, picks=False)[0]      # R1 in V3: 3600 e^0.1 too late as well
    assert res['lower'] == .010
    res = run(world(cp_slow=8), picks=False)[0]                                      # 16000 / 4 = 4000 u is too late
    assert res['impossible'] and res['no_race'] is True
    p = world(cp_slow=8)
    for r in p['tune']:
        if r['arm'] == 'CP' and r['version'] == 'V1' and r['seed'] == 2:
            r['halves'] = [dict(v, other=.7) for v in HALVES]
    assert run(p, picks=False)[0]['no_race'] is True                                 # mean .85 of four runs is still above 0.8
    assert run(p, opt={'halves96': 1}, picks=False)[0]['no_race'] is False
    # halves: points 1 and 2 passed in one long round are one measurement; one run that broke down has no later ones; all broke down: not shown; nothing measured: not shown
    r = lambda *points, u=None, broken=None, **k: dict(budget=1000.0, left_out=[], broken_down=broken, halves=[dict(u=u or 1000 * rb.SHARES[q - 1], point=q, own=1.0, **{'other': .9, **k}) for q in points])
    ask = lambda runs, end=math.inf, **o: rb.halves([(x, end) for x in runs], {**rb.DEFAULT, **o})
    assert ask([r(2, 3, 4)] * 4) == (True, False) and ask([r(1, 2, 3, 4)] * 3 + [r(1, broken='x')]) == (True, False)
    assert ask([r(1, 2, broken='x')] * 4) == (False, False) == ask([r()] * 4) and ask([r(1, 2, 3, 4)] * 3 + [r(1, broken='x')], breakdown=1) == (False, False)
    late = [r(1, 2, 3)] * 2 + [r(3, u=400, other=.1)]                                 # due at 250 u, but measured at 400 u, after the target at 300 u
    assert ask(late, 300) == (True, False) and ask(late, 300, due=1) == (False, False)
    out = dict(r(1, 2, 3), left_out=[dict(u=500.0, point=4)])
    assert ask([out]) == (True, True) and ask([out], 450) == (True, False)
    # speed, seconds by hand
    sec = lambda **k: {a: {q: k[a] * math.exp(.01 * (-1) ** q) if a != 'CP' else 10.0 for q in range(20)} for a in k}
    no = {a: {q: False for q in range(20)} for a in ('CP', 'OR', 'DP', 'LS')}
    acc = lambda o: dict(CP={q: .89 + .0001 * (q % 2) for q in range(20)}, OR={q: .89 + o for q in range(20)})
    say = lambda s, o=0.0, m=no: rb.speed_word('WORKS', None, s, m, acc(o))[0]
    assert say(sec(CP=10, OR=30, DP=12, LS=11.2)) == 'WORKS' and say(sec(CP=10, OR=30, DP=12, LS=10.5)) == 'FAILS'
    assert say(sec(CP=10, OR=30, DP=12, LS=11.2), .002) == 'WORKS' and say(sec(CP=10, OR=30, DP=12, LS=11.2), .004) == 'FAILS'
    assert say(sec(CP=10, OR=30, DP=12, LS=11.2), m=dict(no, CP={q: q < 3 for q in range(20)})) == 'UNCLEAR'
    assert say(sec(CP=10, OR=30, DP=12, LS=10.5), m=dict(no, LS={q: q < 3 for q in range(20)})) == 'UNCLEAR'
    assert rb.speed_word('WORKS', None, sec(CP=10, OR=30, DP=12, LS=10.5), no, acc(0), proven=False)[0] == 'UNCLEAR'      # Amendment 1, A5: never FAILS
    assert say(sec(CP=10, OR=30, DP=12, LS=11.2), .00305 - .001) == 'WORKS' and rb.speed_word('WORKS', None, finished=False)[0] == 'stopped, not finished'
    assert rb.speed_word('UNCLEAR', True)[0] == 'FAILS' and rb.speed_word('UNCLEAR', False)[0] == 'UNCLEAR'
    assert [rb.one_word(*x) for x in (('WORKS', 'WORKS'), ('WORKS', 'FAILS'), ('UNCLEAR', 'not tested'), ('UNCLEAR', 'FAILS'), ('FAILS', 'stopped, not finished'))] == \
        ['WORKS', 'FAILS', 'UNCLEAR', 'FAILS', 'stopped, not finished']
    # the words that stage2.py prints
    p = world(cp_slow=8)
    res = run(p, picks=False)[0]
    seen = []
    note = lambda kind, text, ok=None: seen.append(ok)
    rb.compare_words(res, None, 'THE ONE WORD: FAILS | grouping: UNCLEAR | speed: FAILS\nSpeed: FAILS, "did not reach the target within the budget". There is no race.', note)
    assert seen == [True] * 4
    rb.compare_words(res, None, 'THE ONE WORD: UNCLEAR | grouping: UNCLEAR | speed: UNCLEAR', note)
    assert seen[4:] == [False, True, False, False]
    # from files, part after part, and with a half written last line; the printing must not fall over
    p = world()
    add_edges(p), add_more(p), add_final(p, {'R1': 1.25, 'R2': 1.2})
    with tempfile.TemporaryDirectory(dir=argv[1] if argc > 1 else None) as d, contextlib.redirect_stdout(io.StringIO()) as text:
        assert rb.main(2, 'x', d) == 0 == rb.main(3, 'x', d, 'checks')
        for part in ('ordinary', 'tune', 'edges', 'more', 'final'):
            lines = [json.dumps(r) + '\n' for r in p[part]]
            for cut in (len(lines) // 2, len(lines)):
                with open(os.path.join(d, part + '.1.jsonl'), 'w') as f:
                    f.writelines(lines[:cut] + (['{"arm": "C'] if cut < len(lines) else []))
                code = rb.main(4, 'x', d, 'open', 'readings')
            assert code == 0, part
        with open(os.path.join(d, 'score.1.json'), 'w') as f:
            json.dump(score()['score'], f)
        assert rb.main(2, 'x', d) == 0
    assert 'GROUPING: WORKS' in text.getvalue()
    print('all tests passed')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
