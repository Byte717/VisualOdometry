"""PU2: are NYUv2's neighbouring rooms related beyond their room type? (rules: RULES.md in this folder)

Run from this folder:  ~/.venvs/orin/bin/python -I -B pu2.py selftest | run
Uses PU1's frozen measure (../pu_lib.py: block_means, pair_test, LINES, N_PERM, LADDER_SEED).
Type and room ids: integer files in private scratch (env PU2_TYPES, PU2_ROOMS). Writes result.json (refuses to overwrite).
"""
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import pu_lib as L                                                    # noqa: E402

REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
NPZ = os.path.join(REPO, 'research_autonomy', 'results', 'dimed_errors', 'errors_44runs.npz')
PRIV = '/private/tmp/claude-501/s/183973490038/scratchpad/pu1_private'
TYPES = os.environ.get('PU2_TYPES', f'{PRIV}/nyu_type_ids.json')
ROOMS = os.environ.get('PU2_ROOMS', f'{PRIV}/nyu_room_ids.json')
EXPECT_TYPES = dict(types=16, stretches=37, single=8, single_photos=64)
PAPER_B, LADDER, ALPHA, N_PLANTS, PLANT_SEED = 8, (16, 32, 64, 128), .05, 200, 11


def ids(path, key):
    d = json.load(open(path))
    return dict(zip(d['photos'], d[key]))


def stretches(idx, t):
    o = np.argsort(idx)
    ts, n = t[o], {}
    for k, x in enumerate(ts):
        if k == 0 or ts[k-1] != x:
            n[int(x)] = n.get(int(x), 0)+1
    return n


def check_inputs(idx, t, room):
    n = stretches(idx, t)
    got = dict(types=len(n), stretches=sum(n.values()), single=sum(1 for v in n.values() if v == 1),
               single_photos=int(sum(np.isin(t, [x for x, v in n.items() if v == 1]))))
    if got != EXPECT_TYPES:
        raise SystemExit(f'type file does not reproduce the frozen counts: {got} vs {EXPECT_TYPES}')
    if len(idx) != 654 or len(np.unique(room)) != 215:
        raise SystemExit('room file: not our 654 photos in 215 rooms')
    for r in np.unique(room):
        if len(np.unique(t[room == r])) != 1:
            raise SystemExit(f'room {r} has more than one type')
    return n


def rooms_view(idx, y, room, t):
    """Room means (photos equal), rooms ordered by their first photo index; type of each room."""
    rs = np.unique(room)
    first = np.array([idx[room == r].min() for r in rs])
    o = np.argsort(first)
    rs = rs[o]
    m = np.array([y[room == r].mean() for r in rs])
    rt = np.array([t[room == r][0] for r in rs])
    return m, rt


def centre_units(m, ut, which):
    r = m.astype(float).copy()
    for x in which:
        k = ut == x
        r[k] = m[k]-m[k].mean()
    return r


def room_test(idx, y, room, t, which, rng):
    m, rt = rooms_view(idx, y, room, t)
    m = centre_units(m, rt, which)
    g = np.arange(len(m))//2
    return L.pair_test(m, g, rng, L.N_PERM)


def centre_photos(y, t, which):
    r = y.astype(float).copy()
    for x in which:
        k = t == x
        r[k] = y[k]-y[k].mean()
    return r


def block_test(idx, y, B, rng):
    m, g = L.block_means(idx, y, B)
    return L.pair_test(m, g, rng, L.N_PERM)


def load():
    z = np.load(NPZ)
    msk = z['ds'] == 'NYUv2'
    runs = [str(r) for r in z['runs']]
    idx = np.array([int(f) for f in z['fn'][msk].astype(str)])
    E = z['E'][msk]
    lines = {k: E[:, [runs.index(a) for a in v]].mean(1) for k, v in L.LINES.items()}
    tm, rm = ids(TYPES, 'type_id'), ids(ROOMS, 'room_id')
    return idx, lines, np.array([tm[i] for i in idx]), np.array([rm[i] for i in idx])


def controls(idx, t, room, n, rng):
    types, rooms = np.unique(t), np.unique(room)
    all_t, multi = list(types), [x for x, v in n.items() if v >= 2]
    su = np.unique(idx//256, return_inverse=True)[1]
    c = dict(C1_raw=0, C1_after=0, C2_after=0, C3_false_kill=0, b_rate_C1=0, b_rate_C3=0)
    for _ in range(N_PLANTS):
        u = dict(zip(types, rng.standard_normal(len(types))))
        ut = np.array([u[x] for x in t])
        y1 = .9*ut+np.sqrt(.19)*rng.standard_normal(len(t))
        c['C1_raw'] += room_test(idx, y1, room, t, [], rng)['p'] < ALPHA
        c['C1_after'] += room_test(idx, y1, room, t, all_t, rng)['p'] >= ALPHA
        c['b_rate_C1'] += room_test(idx, y1, room, t, multi, rng)['p'] < ALPHA
        v = rng.standard_normal(su.max()+1)
        y2 = np.sqrt(.30)*ut+np.sqrt(.47)*v[su]+np.sqrt(.23)*rng.standard_normal(len(t))
        c['C2_after'] += room_test(idx, y2, room, t, all_t, rng)['p'] < ALPHA
        w = dict(zip(rooms, rng.standard_normal(len(rooms))))
        wr = np.array([w[r] for r in room])
        ya, yb = (np.sqrt(.30)*ut+np.sqrt(.51)*wr+np.sqrt(.19)*rng.standard_normal(len(t)) for _ in range(2))
        c['C3_false_kill'] += min(room_test(idx, ya, room, t, all_t, rng)['p'], room_test(idx, yb, room, t, all_t, rng)['p']) < ALPHA
        c['b_rate_C3'] += room_test(idx, ya, room, t, multi, rng)['p'] < ALPHA
    r = {k: v/N_PLANTS for k, v in c.items()}
    r['C1_pass'] = bool(r['C1_raw'] >= .80 and r['C1_after'] >= .90)
    r['C2_pass'] = bool(r['C2_after'] >= .80)
    r['C3_pass'] = bool(r['C3_false_kill'] <= .10)
    return r


def mark(p_a, p_b, ctl):
    if not ctl['C1_pass']:
        return 'NOT READABLE: C1 failed'
    if min(p_a) < ALPHA:
        return 'KILL: neighbouring rooms are related beyond type (dependence beyond rooms)' if ctl['C3_pass'] else 'KILL NOT SEPARABLE FROM ROOM EFFECTS (C3 failed)'
    if min(p_b) >= ALPHA:
        return 'PASS: a room redraw is adequate' + ('' if ctl['C2_pass'] else ' (NOT READABLE: C2 failed)')
    return 'NOT SEPARABLE: (a) clears, (b) does not (expected under type order; no support for "about 10 places")'


def run():
    out = os.path.join(HERE, 'result.json')
    assert not os.path.exists(out), 'result.json exists: one run per rule'
    idx, lines, t, room = load()
    n = check_inputs(idx, t, room)
    all_t, multi = sorted(n), sorted(x for x, v in n.items() if v >= 2)
    rng = np.random.default_rng(L.LADDER_SEED)
    room_res = {v: {k: room_test(idx, y, room, t, w, rng) for k, y in lines.items()} for v, w in (('raw', []), ('a_all_types_centred', all_t), ('b_multi_stretch_types_centred', multi))}
    blk = {v: {f'B{B}': {k: block_test(idx, centre_photos(y, t, w), B, rng) for k, y in lines.items()} for B in (PAPER_B, *LADDER)}
           for v, w in (('raw', []), ('a_all_types_centred', all_t), ('b_multi_stretch_types_centred', multi))}
    ctl = controls(idx, t, room, n, np.random.default_rng(PLANT_SEED))
    p_a = [room_res['a_all_types_centred'][k]['p'] for k in L.LINES]
    p_b = [room_res['b_multi_stretch_types_centred'][k]['p'] for k in L.LINES]
    res = dict(rooms=room_res, blocks_report_only=blk, controls=ctl, mark=mark(p_a, p_b, ctl), counts=dict(EXPECT_TYPES, rooms=215, photos=654),
               inputs={os.path.basename(p): hashlib.sha256(open(p, 'rb').read()).hexdigest() for p in (NPZ, TYPES, ROOMS)},
               program_sha256=hashlib.sha256(open(__file__, 'rb').read()).hexdigest())
    open(out, 'x').write(json.dumps(res, indent=1, default=float))
    for v, d in room_res.items():
        print('rooms', v, ', '.join(f"{k[:4]} eta2 {d[k]['eta2']:.2f} p {d[k]['p']:.3f}" for k in L.LINES))
    for v, d in blk.items():
        print('blocks (report only)', v, f"B{PAPER_B}:", ', '.join(f"{k[:4]} p {d[f'B{PAPER_B}'][k]['p']:.3f}" for k in L.LINES))
    print('controls', {k: (round(x, 3) if isinstance(x, float) else x) for k, x in ctl.items()})
    print('MARK:', res['mark'])
    return 0


def selftest():
    g = np.random.default_rng(0)
    idx = np.arange(0, 1300, 2)
    t = np.tile(np.repeat(np.arange(4), 25), 7)[:650]
    room = np.arange(650)//3
    for r in np.unique(room):
        t[room == r] = t[room == r][0]
    n = stretches(idx, t)
    rng = np.random.default_rng(1)
    y = np.repeat(g.standard_normal(4), 1)[t]+.2*g.standard_normal(650)
    assert room_test(idx, y, room, t, [], rng)['p'] < .05
    m, rt = rooms_view(idx, y, room, t)
    c = centre_units(m, rt, list(np.unique(rt)))
    assert all(abs(c[rt == x].mean()) < 1e-9 for x in np.unique(rt))          # each type's room means centred
    ctl = controls(idx, t, room, n, np.random.default_rng(3))
    assert set(ctl) >= {'C1_pass', 'C2_pass', 'C3_pass'}
    assert mark([.2, .3], [.2, .3], dict(ctl, C1_pass=True, C2_pass=True)).startswith('PASS')
    assert mark([.01, .3], [.2, .3], dict(ctl, C1_pass=True, C3_pass=True)).startswith('KILL:')
    assert mark([.2, .3], [.01, .3], dict(ctl, C1_pass=True)).startswith('NOT SEPARABLE')
    print('selftest: passes (made-up data); controls on made-up structure:', {k: (round(v, 2) if isinstance(v, float) else v) for k, v in ctl.items()})
    return 0


def main(argc: int, *argv: str) -> int:
    cmd = argv[1] if argc > 1 else ''
    return {'selftest': selftest, 'run': run}.get(cmd, lambda: (print(__doc__), 2)[1])()


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
