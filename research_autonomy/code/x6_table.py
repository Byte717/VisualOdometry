"""Claim 1: the table of the scored photos. Plan: experiments/X6_claim1/PROTOCOL.md, sections 3 to 5. Opens lists, truth files and cells; opens no photo and no laser file, but takes the SHA-256 of every cut. Prints counts and names of lost photos only.
usage: python x6_table.py trucks <picked_places.json> <out json>                                          the committable list of scored truck scenes: scene, sample, area, xyz (UTM), without the three of truck_dropped.txt
       python x6_table.py list <out jsonl> <kind>=<work dir> (all five)                                   before the ruler error: every scored photo, for x6_tau.py. Asks kinds, scenes and photo names of all five kinds, while a cut can still be made again
       python x6_table.py make <out jsonl> [indoor=<json>] <kind>=<bands dir>,<work dir> (all five)       after "x6_tau.py bands": one row per photo and input, for x6_score.py and x6_predict.py
       python x6_table.py selftest
Kinds of cut, as in x6_truth.py: trucks, wide_trucks, wanderland, wide_wanderland, straight. Bands dir: truth.jsonl and <id>.npz (d, u, v). Work dir: photos.jsonl, <id>.png and missing_cut.csv. indoor: scene -> true or false; no such list exists today.
Row of make: photo, input (cut, wide, straightened), set, scene, unit, draw, motorway, area, truth, lost, cut, code, detector, stored and day (Wanderland only), bands (truth cells per distance band / 1728), distance (median, m), K, wh, image_sha256, cells_sha256, indoor.
unit = place: the 60-minute group, or the truck scene. draw = the group; the 5 x 5 km cell of the UTM grid from 0; on motorways the block of three neighbours (blocks() below, over the whole list, before any truth rule).
A place whose cuts all have no truth leaves the table (section 3). Its photos go to <out>.left.jsonl. Nothing else leaves. <out>.slots.json: the counts, for "x6_predict.py slots"."""
import collections
import csv
import hashlib
import json
import os
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); GROUPS = f'{ROOT}/experiments/X6_claim1/groups'
KINDS = {'trucks': ('TruckScenes', 'cut'), 'wide_trucks': ('TruckScenes', 'wide'), 'wanderland': ('Wanderland', 'cut'), 'wide_wanderland': ('Wanderland', 'wide'), 'straight': ('Wanderland', 'straightened')}
BANDS = {'Wanderland': (.5, 1, 2, 4, 8, 16, 30), 'TruckScenes': (2, 5, 10, 20, 40, 80)}
PHOTOS, CELLS, SMALL = {'Wanderland': 3, 'TruckScenes': 2}, 48*36, 760
COUNT = {'Wanderland': (166, 104), 'TruckScenes': (75, 55), 'motorway': (252, 84)}      # section 3 as the lead has counted it: scenes and draw units of the lists. Motorway: scenes and blocks
LEAST = {'Wanderland': 60, 'TruckScenes': 30}


def need(ok, why):
    if not ok:
        sys.exit('STOP: '+why)


def sha(path):
    return hashlib.sha256(open(path, 'rb').read()).hexdigest()


def rows_of(path):
    return [json.loads(x) for x in open(path)]


def put(path, R):
    with open(path, 'x') as f:
        f.writelines(json.dumps(r)+'\n' for r in R)


def blocks(X):
    """Three neighbours each: the most western place not yet in a block, then its two nearest. X: scene -> (east, north). Ties go by name."""
    left, B = sorted(X, key=lambda s: (*X[s], s)), {}
    while left:
        a = left[0]; near = sorted(left, key=lambda s: ((X[s][0]-X[a][0])**2+(X[s][1]-X[a][1])**2, s != a, s))[:3]; B.update(dict.fromkeys(near, f'm{len(B)//3:02d}')); left = [s for s in left if s not in near]
    return B


def lists(groups=GROUPS, count=COUNT):
    """The committed lists: scene -> what the table needs of it."""
    L, W = {}, json.load(open(f'{groups}/wanderland_scored166.json')); T = json.load(open(f'{groups}/truck_scored.json')); road = blocks({r['scene']: r['xyz'][:2] for r in T if r['area'] == 'highway'}); out = {x.split()[0] for x in open(f'{groups}/truck_dropped.txt') if x.strip()}|{x.split()[0] for x in open(f'{groups}/wanderland_seen.txt') if x.strip() and x[0] != '#'}
    ruler = {r['scene'] for r in csv.DictReader(open(f'{groups}/ruler_places.csv'))}
    for r in W:
        L[r['scene_id']] = dict(set='Wanderland', scene=r['scene_id'], unit=r['group60'], draw=r['group60'], motorway=False, area=None, stored=r['stored'], day=r['day_block'])
    for r in T:
        m = r['area'] == 'highway'; L[r['scene']] = dict(set='TruckScenes', scene=r['scene'], unit=r['scene'], draw=road[r['scene']] if m else '%d,%d' % (r['xyz'][0]//5000, r['xyz'][1]//5000), motorway=m, area=r['area'])
    need(len(L) == len(W)+len(T), 'a scene is listed twice'); bad = sorted(L.keys() & (out | ruler)); need(not bad, f'dropped, seen or ruler scenes in the scored lists: {bad}')
    for k, n in count.items():
        X = [r for r in L.values() if (r['motorway'] if k == 'motorway' else r['set'] == k and not r['motorway'])]; have = len(X), len({r['draw'] for r in X}); need(have == n, f'{k}: the list has {have} scenes and draw units, the plan {n}')
    return L


def truck_list(src, out, groups=GROUPS):
    """Names, places and tags only."""
    drop = {x.split()[0] for x in open(f'{groups}/truck_dropped.txt') if x.strip()}; R = json.load(open(src)); need(drop <= {r['scene'] for r in R}, 'a dropped scene is not in the list'); O = [dict(scene=r['scene'], sample=r['sample'], area=r['tags']['area'], xyz=r['xyz']) for r in R if r['scene'] not in drop]
    with open(out, 'x') as f:
        f.write('[\n'+',\n'.join(json.dumps(r) for r in sorted(O, key=lambda r: r['scene']))+'\n]\n')
    print(f"{len(O)} scenes, {sum(r['area'] == 'highway' for r in O)} of them motorway; {len(R)-len(O)} dropped; SHA-256 {sha(out)}")


def split(a, kinds, parts):
    """'kind=dir[,dir]' arguments -> kind -> dirs."""
    D = dict(x.split('=', 1) for x in a); need(set(D) == set(kinds) and len(D) == len(a), f'name each kind once: {", ".join(kinds)}'); D = {k: v.split(',') for k, v in D.items()}; need(all(len(v) == parts and all(map(os.path.isdir, v)) for v in D.values()), 'a folder is missing'); return D


def ours(kind, Q, L):
    """The photos of one kind that are scored; stops at a photo of another kind or in no list."""
    s = KINDS[kind][0]; odd = sorted({str(q.get('kind')) for q in Q}-{kind}); need(not odd, f'{kind}: the folder holds photos of another kind: {odd}'); bad = sorted({q['scene'] for q in Q if q['scene'] not in L or L[q['scene']]['set'] != s}); need(not bad, f'{kind}: scenes that are in no scored list: {bad}'); need(len({q['id'] for q in Q}) == len(Q), f'{kind}: a photo is there twice'); return Q


def full(kind, Q, work, L):
    """Every listed scene has all its photos, or is named in missing_cut.csv. Returns the number of photos named there."""
    want = [s for s, r in L.items() if r['set'] == KINDS[kind][0] and not (r['motorway'] and kind == 'wide_trucks')]; n = collections.Counter(q['scene'] for q in Q); named = {r['scene'] for r in csv.DictReader(open(f'{work}/missing_cut.csv'))}; m = PHOTOS[KINDS[kind][0]]
    bad = sorted(s for s in want if n[s] > m or n[s] < m and s not in named); need(not bad, f'{kind}: scenes without their {m} photos that are not named in missing_cut.csv: {bad}'); return sum(m-n[s] for s in want)


def taken(k, d, w, L):
    """The lines of one kind's truth.jsonl that are used: every listed scene complete or named, no motorway photo of the wide form."""
    T = ours(k, rows_of(f'{d}/truth.jsonl'), L); extra = [q for q in T if k == 'wide_trucks' and L[q['scene']]['motorway']]; T = [q for q in T if q not in extra]; lost = full(k, T, w, L); print(f'{k}: {len(T)} photos, {lost} named as missing'+(f', {len(extra)} motorway photos not used' if extra else '')); return T


def same_names(X, L):
    """X: (scene, photo) of all kinds. A scene has no more names over the kinds than it has photos."""
    n = collections.Counter(s for s, _ in set(X)); bad = sorted(s for s, k in n.items() if k > PHOTOS[L[s]['set']]); need(not bad, f'the kinds of cut have other photo names in: {bad}')


def early(out, *a, groups=GROUPS, count=COUNT):
    L = lists(groups, count); D = split(a, KINDS, 1); need(not os.path.exists(out), f'{out} exists'); Q = {k: taken(k, d, d, L) for k, (d,) in D.items()}; [ours(k, rows_of(f'{d}/photos.jsonl'), L) for k, (d,) in D.items()]; same_names([(q['scene'], q['id']) for T in Q.values() for q in T], L); O = [dict(photo=q['id'], **{f: L[q['scene']][f] for f in ('set', 'scene', 'unit', 'draw', 'motorway', 'area')}) for k in ('trucks', 'wanderland') for q in Q[k]]
    put(out, O); print('SHA-256', sha(out))


def make(out, *a, groups=GROUPS, count=COUNT):
    need(not any(os.path.exists(out+x) for x in ('', '.left.jsonl', '.slots.json')), f'{out} exists'); L = lists(groups, count); inside = {}
    if a and a[0][:7] == 'indoor=':
        inside, a = json.load(open(a[0][7:])), a[1:]; need(set(inside) <= set(L) and all(type(x) is bool for x in inside.values()), 'the indoor list names an unknown scene')
    D = split(a, KINDS, 2); O, cuts, codes, eyes, ids = [], {}, set(), set(), collections.defaultdict(dict)
    for k, (d, w) in D.items():
        s, inp = KINDS[k]; T = taken(k, d, w, L); P = {q['id']: q for q in ours(k, rows_of(f'{w}/photos.jsonl'), L)}
        need({q['id'] for q in T} <= P.keys(), f'{k}: photos.jsonl lacks a photo'); need(all('cut' in q for q in T), f'{k}: truth.jsonl has no cut bands. Run "x6_tau.py bands" first')
        for q in T:
            b = tuple(q['cut']); need(cuts.setdefault(s, b) == b, f'{s}: photos with different cut bands'); codes.add(q['code']); eyes.add(q['detector']); e = BANDS[s]; f = f"{d}/{q['id']}.npz"; r = dict(photo=q['id'], input=inp, **L[q['scene']], truth=bool(q['ok']), lost=q.get('lost') or ('' if q['ok'] else '10% after the cut'), cut=list(b), code=q['code'], detector=q['detector'], K=P[q['id']]['K'], wh=P[q['id']]['wh'], image_sha256=sha(f"{w}/{q['id']}.png"))
            need('stored' not in r or abs(P[q['id']]['raw_wh'][0]-(r['stored'] if inp == 'cut' else 0)) < 1 or inp != 'cut', f"{q['id']}: stored width differs from the list")
            if os.path.exists(f):
                with np.load(f) as z:
                    t, u, v = (z[x].astype(float).ravel() for x in 'duv')
                n = np.isfinite(t); gone = [(float(x.split('-')[0]), float(x.split('-')[1])) for x in b]; need(len(t) == CELLS and np.isfinite(u[n]).all() and np.isfinite(v[n]).all() and (t[n] >= e[0]).all() and (t[n] < e[-1]).all() and not any(((t >= x) & (t < y)).any() for x, y in gone), f"{q['id']}: cells out of range, in a cut band or without a pixel"); need(not q['ok'] or n.sum() >= .1*CELLS, f"{q['id']}: truth in under 10% of the cells")
                r.update(bands={f'{x:g}-{y:g}': int(((t >= x) & (t < y)).sum())/CELLS for x, y in zip(e, e[1:])}, distance=float(np.median(t[n])) if n.any() else None, cells_sha256=sha(f))
            need(not q['ok'] or 'cells_sha256' in r, f"{q['id']}: truth without a file of cells"); ids[q['id']][inp] = r
    need(len(codes) == 1, 'more than one version of x6_truth.py'); need(len(eyes) == 1, 'more than one detector')
    for i, x in ids.items():                                               # a photo that one kind of cut lacks still gets its row there
        r = next(iter(x.values()))
        for inp in ['cut', *['wide']*(not r['motorway']), *['straightened']*(r['set'] == 'Wanderland')]:
            y = x.get(inp) or dict(photo=i, input=inp, **L[r['scene']], truth=False, lost='missing', cut=list(cuts[r['set']]), code=r['code'], detector=r['detector'], K=None, wh=None); y.setdefault('distance', None); y.setdefault('bands', None); O.append(dict(y, **({'indoor': inside[r['scene']]} if r['scene'] in inside else {})))
    same_names([(r['scene'], r['photo']) for r in O], L)
    keep = {(r['set'], r['unit']) for r in O if r['input'] == 'cut' and r['truth']}; gone = [r for r in O if (r['set'], r['unit']) not in keep]; O = sorted((r for r in O if (r['set'], r['unit']) in keep), key=lambda r: (r['set'], r['motorway'], r['unit'], r['photo'], r['input'])); unseen = {r['unit'] for r in L.values()}-{r['unit'] for r in O}; put(out, O); put(out+'.left.jsonl', gone)
    S = {}
    for s, m in (('Wanderland', False), ('TruckScenes', False), ('TruckScenes', True)):
        X = [r for r in O if (r['set'], r['motorway']) == (s, m)]; C = [r for r in X if r['input'] == 'cut']; U = {r['unit'] for r in L.values() if (r['set'], r['motorway']) == (s, m)}; c = dict(places=len({r['unit'] for r in C}), draw_units=len({r['draw'] for r in C})); print(f"\n{s}{' motorway' if m else ''}: {len({r['scene'] for r in C})} scenes, {c['places']} of {len(U)} places, {c['draw_units']} draw units; {len(U & unseen)} places left"+(f'. UNDER THE MINIMUM of {LEAST[s]}: no run' if not m and c['draw_units'] < LEAST[s] else ''))
        [print(f"  {i}: {len(Y)} photos, {sum(r['truth'] for r in Y)} with truth; without, by reason: {dict(collections.Counter(r['lost'] for r in Y if not r['truth'])) or 'none'}") for i in ('cut', 'wide', 'straightened') for Y in [[r for r in X if r['input'] == i]] if Y]
        if s == 'Wanderland':
            t = [r for r in C if r['truth']]; w = {r['unit']: {q['stored'] for q in t if q['unit'] == r['unit']} for r in t}; c.update(quarter_groups=sum(x == {SMALL} for x in w.values()), day_blocks=len({r['day'] for r in C})); print(f"  groups with quarter-size photos only {c['quarter_groups']}, day blocks {c['day_blocks']}, scenes by stored width {dict(sorted(collections.Counter(q['stored'] for q in {r['scene']: r for r in t}.values()).items()))}")
        if not m:
            S[s] = dict(c, cut_bands=list(cuts[s]))
    print('\nPlaces that left the list:', ', '.join(sorted(unseen)) or 'none'); put(out+'.slots.json', [dict(table_sha256=sha(out), detector=eyes.pop(), truth_code=codes.pop(), sets=S)]); print('For the slots:', open(out+'.slots.json').read().strip()); return S


# ---- made-up data
def made(d, foot=(8, 2), cells=5, road=7, cut={'Wanderland': ['16-30'], 'TruckScenes': []}):
    """Lists and truth files of a small world: 8 groups (the first 2 have two scenes), 5 map cells with one or two places, 7 motorway places."""
    g = np.random.default_rng(0); G = f'{d}/groups'; os.makedirs(G); W = [dict(scene_id=f'w{i:03d}{k}', group60=f'g{i:03d}', stored=(760, 1520, 3040)[(i+(k == 'b')) % 3], lens='1', only_quarter_size=False, day_block=f'd{i//2:02d}') for i in range(foot[0]) for k in ('ab' if i < foot[1] else 'a')]
    T = [dict(scene=f't{i:03d}', sample='s', tags=dict(area='city' if i % 2 else 'rural'), xyz=[5000*(i % cells)+100+i, 5e6+100, 0]) for i in range(cells+4)]+[dict(scene=f'm{i:03d}', sample='s', tags=dict(area='highway'), xyz=[1e5+x, 0, 0]) for i, x in enumerate((0, 1, 2, 50, 51, 53, 99)[:road])]+[dict(scene='seen1', sample='s', tags=dict(area='city'), xyz=[0, 0, 0])]
    json.dump(W, open(f'{G}/wanderland_scored166.json', 'w')); json.dump(T, open(f'{d}/picked.json', 'w')); open(f'{G}/truck_dropped.txt', 'w').write('seen1 city\n'); open(f'{G}/wanderland_seen.txt', 'w').write('wseen\n'); open(f'{G}/ruler_places.csv', 'w').write('set,scene,place,area,use\ntrucks,r1,o000,city,bound\n'); truck_list(f'{d}/picked.json', f'{G}/truck_scored.json', G)
    L = lists(G, {}); C = {'Wanderland': (len(W), foot[0]), 'TruckScenes': (cells+4, cells), 'motorway': (road, 3)}
    for k, (s, inp) in KINDS.items():
        os.makedirs(f'{d}/{k}/bands'); os.makedirs(f'{d}/{k}/work'); P, Q = [], []
        for r in L.values():
            for j in range(PHOTOS[s] if r['set'] == s else 0):
                i = f"{r['scene']}__{j}"; e = BANDS[s]; t = np.exp(g.uniform(np.log(e[0]), np.log(e[-1]), (36, 48))).astype(np.float32); x = np.full(t.shape, 10., np.float32); t[g.random(t.shape) < .3] = np.nan
                for b in cut[s]:
                    lo, hi = map(float, b.split('-')); t[(t >= lo) & (t < hi)] = np.nan
                P.append(dict(id=i, set=s, kind=k, scene=r['scene'], K=[[50., 0, 31.5], [0, 50, 23.5], [0, 0, 1]], wh=[64, 48], raw_wh=[r.get('stored', 1980) if inp == 'cut' else 800, 600])); Q.append(dict(id=i, set=s, kind=k, scene=r['scene'], ok=True, cover=1, cut=cut[s], code='v1', detector='x', lost='')); np.savez(f'{d}/{k}/bands/{i}.npz', d=t, u=x, v=x, seen=x); open(f'{d}/{k}/work/{i}.png', 'w').write(i+k)
        for x, R in (('work/photos', P), ('bands/truth', Q), ('work/truth', Q)):
            put(f'{d}/{k}/{x}.jsonl', R)
        open(f'{d}/{k}/work/missing_cut.csv', 'w').write('set,scene,file,reason,message,photo\n')
    return G, C


def quiet(f, *a, **k):
    """Runs f without its lines; returns its answer and its lines, or the reason it stopped."""
    import contextlib
    import io
    o = io.StringIO()
    with contextlib.redirect_stdout(o):
        try:
            return f(*a, **k), o.getvalue()
        except SystemExit as x:
            return str(x), o.getvalue()


def selftest():
    import x6_score as score
    score.LEAST = {'Wanderland': 3, 'TruckScenes': 3}                       # a small world; opening many files is slow on a busy Mac
    assert blocks({'a': (0, 0), 'b': (10, 0), 'c': (1, 0), 'd': (2, 5), 'e': (11, 0), 'f': (3, 0), 'g': (99, 0)}) == dict(a='m00', c='m00', f='m00', d='m01', b='m01', e='m01', g='m02')
    with tempfile.TemporaryDirectory() as d:
        (G, C), _ = quiet(made, d); A = [f'{k}={d}/{k}/bands,{d}/{k}/work' for k in KINDS]; k = dict(groups=G, count=C); n = [0]

        def edit(kind, f, part='bands/truth'):
            p = f'{d}/{kind}/{part}.jsonl'; old = open(p).read(); R = [r for r in (f(json.loads(x)) for x in old.splitlines()) if r]; open(p, 'w').writelines(json.dumps(r)+'\n' for r in R); return lambda: open(p, 'w').write(old)

        def stops(why, *undo, args=A, **q):
            n[0] += 1; x, _ = quiet(make, f'{d}/bad{n[0]}', *args, **dict(k, **q)); assert isinstance(x, str) and why in x, (why, x); assert not os.path.exists(f'{d}/bad{n[0]}') and not os.path.exists(f'{d}/bad{n[0]}.slots.json'); [u() for u in undo]
        S, said = quiet(make, f'{d}/t', *A, **k); R = rows_of(f'{d}/t'); assert S == {'Wanderland': dict(places=8, draw_units=8, quarter_groups=2, day_blocks=4, cut_bands=['16-30']), 'TruckScenes': dict(places=9, draw_units=5, cut_bands=[])}, S
        assert json.load(open(f'{d}/t.slots.json')) == dict(table_sha256=sha(f'{d}/t'), detector='x', truth_code='v1', sets=S)
        assert len(R) == 3*3*10+2*2*9+2*7 and not rows_of(f'{d}/t.left.jsonl') and sha(f'{d}/t') in said and len({(r['photo'], r['input']) for r in R}) == len(R)
        r = next(r for r in R if r['photo'] == 'w001a__2' and r['input'] == 'cut')
        with np.load(f'{d}/wanderland/bands/w001a__2.npz') as z:
            t = z['d'][np.isfinite(z['d'])]
        assert r['distance'] == float(np.median(t.astype(float))) and r['bands']['16-30'] == 0 and np.isclose(sum(r['bands'].values()), len(t)/1728) and r['bands']['4-8'] == ((t >= 4) & (t < 8)).sum()/1728 and (r['stored'], r['day'], r['unit'], r['draw'], r['area']) == (1520, 'd00', 'g001', 'g001', None) and r['image_sha256'] == hashlib.sha256(b'w001a__2wanderland').hexdigest()
        q = {r['scene']: r for r in R if r['set'] == 'TruckScenes'}; assert q['t006']['draw'] == q['t001']['draw'] == '1,1000' and [q[f'm{i:03d}']['draw'] for i in range(7)] == ['m00']*3+['m01']*3+['m02'] and 'stored' not in q['t001'] and q['m000']['motorway'] and {r['input'] for r in R if r['motorway']} == {'cut'}
        # the table is what x6_score.py reads: counts, hash, distances; the slots are the printed ones
        def scored(t, S, extra=()):
            R = rows_of(t); N = [r for r in R if r['input'] == 'cut']; ok = {(r['photo'], r['input']): r['truth'] for r in R}; g = np.random.default_rng(1); P = [dict(photo=r['photo'], model=m, input=i, e=float(g.normal()) if ok[r['photo'], score.KIND[i]] else None, hash='x') for r in N for i in score.INPUTS for m in score.MODELS[:5] if (i == 'main' or not r['motorway']) and (i != 'straightened' or r['set'] == 'Wanderland') and (i != 'to40' or r['set'] != 'Wanderland')]
            tau = dict(verdict='RUN ALLOWED', detector='x', truth_code='v1', slots={s: dict(tau_total=.02, tau_place=.01, cut_bands=x['cut_bands'], **(dict(motorway_tau_total=.02, motorway_tau_place=.02) if s[0] == 'T' else {})) for s, x in S.items()}, sets=dict(trucks=dict(beside=dict(motorway_slots=dict(value_total=.01, value_place=.01, n=40))))); json.dump(tau, open(t+'.tau', 'w')); put(t+'.pred', P)
            json.dump(dict(registered='x', seed=score.SEED, detector='x', depth_pro_2_giant='left out', hashes=dict.fromkeys(score.MODELS[:5], 'x'), table_sha256=sha(t), tau_file=t+'.tau', tau_sha256=sha(t+'.tau'), sets={s: dict(tau['slots'][s], **x) for s, x in S.items()}), open(t+'.slots', 'w')); return score.load(t+'.slots', t, t+'.pred')
        _, T, _ = scored(f'{d}/t', S); assert len(T['photo']) == 30+18+14 and T['only_small'].sum() == 3*S['Wanderland']['quarter_groups'] and np.isfinite(T['distance']).all() and np.isnan(T['indoor']).all()
        # photos without truth: the place leaves only when its last cut goes; a wide photo without truth keeps its row
        undo = [edit('wanderland', lambda q: dict(q, ok=q['scene'] not in ('w006a', 'w000a') and q['id'] != 'w007a__0', lost='10%' if q['scene'] == 'w006a' else '')), edit('wide_trucks', lambda q: dict(q, ok=q['id'] != 't000__1')), edit('trucks', lambda q: dict(q, ok=q['scene'] not in ('t005', 't004', 'm006')))]; S, said = quiet(make, f'{d}/u', *A, **k); R = rows_of(f'{d}/u'); left = rows_of(f'{d}/u.left.jsonl'); [u() for u in undo]
        assert {r['scene'] for r in left} == {'w006a', 't005', 't004', 'm006'} and len(left) == 9+4+4+2 and S['Wanderland'] == dict(places=7, draw_units=7, quarter_groups=1, day_blocks=4, cut_bands=['16-30']) and S['TruckScenes'] == dict(places=7, draw_units=4, cut_bands=[]) and [r['truth'] for r in R if r['photo'] == 't000__1'] == [True, False] and 'g006' in said and sum(r['truth'] for r in R if r['scene'] == 'w000a' and r['input'] == 'cut') == 0; scored(f'{d}/u', S)
        # a photo that one kind lacks, named in missing_cut.csv; one that is not named; a whole scene
        p = f'{d}/straight/work/missing_cut.csv'; undo = [edit('straight', lambda q: q if q['id'] != 'w001a__2' else None)]; stops('straight: scenes without their 3 photos that are not named in missing_cut.csv: [\'w001a\']'); open(p, 'a').write('wanderland,w001a,f,r,m,p\n'); S, said = quiet(make, f'{d}/v', *A, **k); R = rows_of(f'{d}/v'); assert [(r['truth'], r['lost']) for r in R if r['photo'] == 'w001a__2' and r['input'] == 'straightened'] == [(False, 'missing')] and '1 named as missing' in said; scored(f'{d}/v', S); undo[0](); open(p, 'w').write('set,scene,file,reason,message,photo\n')
        json.dump({'w001a': True, 'w002a': False}, open(f'{d}/in.json', 'w')); S, _ = quiet(make, f'{d}/in', f'indoor={d}/in.json', *A, **k); assert {r.get('indoor') for r in rows_of(f'{d}/in') if r['scene'] in ('w001a', 'w002a', 'w003a')} == {True, False, None}
        # every stop
        stops('the plan', count=dict(C, Wanderland=(10, 7))); stops('name each kind once', args=A[:4]); stops('a folder is missing', args=A[:4]+['straight=/nowhere,/nowhere']); stops('in no scored list', edit('trucks', lambda q: dict(q, scene='new') if q['id'] == 't000__0' else q)); stops('is there twice', edit('trucks', lambda q: dict(q, id='t000__0') if q['id'] == 't000__1' else q)); stops('photos with different cut bands', edit('trucks', lambda q: dict(q, cut=['2-5']) if q['id'] == 't000__1' else q)); stops('photos with different cut bands', edit('wide_trucks', lambda q: dict(q, cut=['2-5'])))
        stops('has no cut bands', edit('trucks', lambda q: {a: b for a, b in q.items() if a != 'cut'})); stops('more than one version', edit('straight', lambda q: dict(q, code='v2'))); stops('more than one detector', edit('wanderland', lambda q: dict(q, detector='y') if q['id'] == 'w007a__0' else q)); stops('in a cut band', edit('trucks', lambda q: dict(q, cut=['2-5'])), edit('wide_trucks', lambda q: dict(q, cut=['2-5']))); stops('stored width differs', edit('wanderland', lambda q: dict(q, raw_wh=[1111, 9]) if q['id'] == 'w007a__0' else q, 'work/photos')); stops('trucks: the folder holds photos of another kind: [\'wide_trucks\']', args=[x.replace(f'{d}/trucks', f'{d}/wide_trucks') if x[:7] == 'trucks=' else x for x in A]); stops('wide_trucks: the folder holds photos of another kind: [\'trucks\']', args=[f'{x}={d}/{y}/bands,{d}/{y}/work' for x in KINDS for y in [dict(trucks='wide_trucks', wide_trucks='trucks').get(x, x)]][::-1]); stops('straight: the folder holds photos of another kind', edit('straight', lambda q: dict(q, kind='wide_wanderland'), 'work/photos')); other = lambda q: dict(q, id='w003a__9') if q['id'] == 'w003a__1' else q; [open(f'{d}/straight/{x.format(9)}', 'wb').write(open(f'{d}/straight/{x.format(1)}', 'rb').read()) for x in ('work/w003a__{}.png', 'bands/w003a__{}.npz')]; stops("other photo names in: ['w003a']", edit('straight', other), edit('straight', other, 'work/photos')); stops('photos.jsonl lacks', edit('trucks', lambda q: None if q['id'] == 't000__1' else q, 'work/photos'))
        f = f'{d}/trucks/bands/t000__0.npz'; b = open(f, 'rb').read(); os.remove(f); stops('without a file of cells'); x = np.full((36, 48), np.nan, np.float32); x[:3] = 9; np.savez(f, d=x, u=x, v=x); stops('under 10%'); np.savez(f, d=np.full((36, 48), 9.), u=x, v=x); stops('without a pixel'); open(f, 'wb').write(b)
        x, _ = quiet(make, f'{d}/t', *A, **k); assert 'exists' in x; x = json.load(open(f'{G}/wanderland_scored166.json')); json.dump(x+[dict(x[0], scene_id='r1')], open(f'{G}/wanderland_scored166.json', 'w')); stops('dropped, seen or ruler scenes'); json.dump(x, open(f'{G}/wanderland_scored166.json', 'w'))
        # the early table for x6_tau.py: every photo, also without truth
        u = edit('trucks', lambda q: dict(q, ok=q['scene'] != 't005'), 'work/truth'); E = [f'{x}={d}/{x}/work' for x in KINDS]; _, said = quiet(early, f'{d}/e', *E, **k); R = rows_of(f'{d}/e'); u(); assert len(R) == 30+18+14 and sum(r['scene'] == 't005' for r in R) == 2 and sha(f'{d}/e') in said and set(R[0]) == {'photo', 'set', 'scene', 'unit', 'draw', 'motorway', 'area'} and '14 motorway photos not used' in said
        def no(why, *undo, args=E):
            x, _ = quiet(early, f'{d}/no', *args, **k); assert isinstance(x, str) and why in x and not os.path.exists(f'{d}/no'), (why, x); [u() for u in undo]
        no('name each kind once', args=E[:4]); no('photos of another kind', args=[x.replace(f'{d}/straight', f'{d}/wide_wanderland') for x in E]); no("other photo names in: ['w003a']", edit('wide_wanderland', other, 'work/truth')); no("wide_trucks: scenes without their 2 photos that are not named in missing_cut.csv: ['t003']", edit('wide_trucks', lambda q: q if q['id'] != 't003__0' else None, 'work/truth')); assert 'exists' in quiet(early, f'{d}/e', *E, **k)[0]
    print('photo table: ok')


def main(argc, *argv):
    if argv[1:] == ('selftest',):
        selftest(); return 0
    need(argc > 3 and argv[1] in ('trucks', 'list', 'make'), 'see the usage lines at the top of this file'); {'trucks': truck_list, 'list': early, 'make': make}[argv[1]](*argv[2:]); return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
