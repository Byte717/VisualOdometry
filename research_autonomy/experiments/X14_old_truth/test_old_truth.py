"""Tests on made-up data, about a minute. No file of any data set is opened. usage: python test_old_truth.py"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

import count
import draw
import geo
import sample
import shift
import size

HERE = os.path.dirname(os.path.abspath(__file__))


def fake_index(root):
    """Index files with ids as in the real sets, the locked ETH3D scenes among them. No pictures yet."""
    I = {'NYUv2': [f'{i:05d}' for i in range(0, 400, 3)], 'KITTI': [f'2011_09_26_drive_{d:04d}/image_02/{i:010d}' for d in range(28) for i in range(5)], 'ETH3D': [f'{s}/DSC_{i:04d}' for s in ['delivery_area', 'pipes', 'terrace']+[f's{k}' for k in range(10)] for i in range(6)], 'iBims-1': [f'room_{i:02d}' for i in range(40)], 'DDAD': [f'val/{i:06d}/CAMERA_01' for i in range(0, 3000, 20)], 'DIODE': [f'val/indoors/scene_{a}/scan_{b}/x_{i}' for a in range(4) for b in range(5) for i in range(4)], 'HAMMER': [f'scene{a}_traj{b}/{i:06d}' for a in range(2, 9) for b in (1, 2) for i in range(4)], 'ZEDD': [f'val_{i:04d}' for i in range(46)], 'RELLIS-3D': [f'rellis_{a:05d}_{i:06d}' for a in range(5) for i in range(40)], 'FIORD': [f'{s}_{i:02d}' for s in ('Kitchen_In', 'Hall_In', 'Bridge_Out', 'Building_In') for i in range(20)]}
    for s, L in I.items():
        os.makedirs(f'{root}/{sample.DIRS[s]}'); scene = lambda x: x.rsplit('_', 1)[0] if s == 'FIORD' else f"{x[7:12]}_b{int(x[-6:])//10}" if s == 'RELLIS-3D' else x
        open(f'{root}/{sample.DIRS[s]}/index.jsonl', 'w').writelines(json.dumps(dict(id=x, family=s, scene=scene(x), npz=x.replace('/', '__')+'.npz'))+'\n' for x in L)


def t_sample(root):
    K = sample.make(root); real = {s: [k for k in K if k['set'] == s and k['role'] == 'real'] for s in sample.DIRS}
    yield 'counts', len(K) == 130 and all(len(real[s]) == sample.REAL[s] for s in real)
    yield 'one photo per place', all(len({k['place'] for k in q}) == len(q) for q in real.values())
    yield 'no locked scene', not any(x in k['id'] for k in K if k['set'] == 'ETH3D' for x in sample.LOCKED) and not any(r['id'].split('/')[0] in sample.LOCKED for r in sample.left_out(root, 'ETH3D'))
    yield 'each photo once, left-out photos apart', len({(k['set'], k['id']) for k in K}) == 130 and all(not {r['id'] for r in sample.left_out(root, s)} & {k['id'] for k in K if k['set'] == s} for s in sample.DIRS)
    yield 'each reader has numbers 1 to 130, in another order', all(sorted(k[r] for k in K) == [f'{i:03d}' for i in range(1, 131)] for r in ('r1', 'r2')) and sum(k['r1'] == k['r2'] for k in K) < 10
    yield 'four planted faults per set, two of each size', all(sorted(k['fault']['times'] for k in K if k['set'] == s and k['fault']) == [1, 1, 2, 2] for s in sample.DIRS)
    yield 'each kind and each size of planted fault once up, once down', all(len({(k['fault'][x], k['fault']['direction']) for k in K if k['set'] == s and k['fault']}) == 4 for s in sample.DIRS for x in ('kind', 'times'))


def t_planted(root):
    """A planted fault is made in the depth map, so its drawing carries no mark of its own."""
    d = np.full((240, 320), 5., np.float32); d[60:140, 100:180] = 2.; d[10:20, 40:60] = 0; f = dict(kind='turn', times=1, direction=90); e = geo.planted(d, False, f, 7.); yield 'dense map, turn 7 px down: the whole map 7 rows lower', np.array_equal(e[7:], d[:-7])
    e = geo.planted(d, False, dict(f, kind='shift', direction=270), 8.); near = np.nonzero(e == 2.)[0]; yield 'dense map, shift up: the near box moves by its own amount, what it uncovers is far, no new holes', near.min() == 60-round(8*min(geo_quarter(d)/2, 1.5)) and near.max()-near.min() == 79 and set(np.unique(e[30:-20])) == {2., 5.}
    rgb, r, _ = geo.picture('room', 41); F = [dict(kind=k, times=t, direction=a) for k in ('turn', 'shift') for t in (1, 2) for a in (90, 270)]; g = lambda m: draw.dots(m, False); w = r.shape[1]; ok, lost = [], []
    for q in F:
        X, _, a, b = g(geo.planted(r, False, q, 9.6)); ok.append(all((X[k] % s == s//2).all() for k, s in ((a, w//80), (b, w//160)))); m = geo.planted(r, False, q, 9.6)[39:-39] == 0; lost.append(m.mean()-(r[39:-39] == 0).mean())
    yield 'every dot of a planted dense drawing stands on the same straight grid, no more holes than as filed', all(ok) and max(lost) < .001
    o = [geo.outline(geo.planted(r, False, q, 9.6), False) for q in F[:2]]; z = geo.outline(r, False); yield 'outlines found in the planted map lie where the fault puts them', all(abs(np.median(a[0][abs(a[1][:, 1]) > .8][:, 1])-np.median(z[0][abs(z[1][:, 1]) > .8][:, 1])-m) < 2 and abs(len(a[0])/len(z[0])-1) < .1 for a, m in zip(o, (9.6, -9.6)))
    s = np.zeros((240, 320), np.float32); s[100, 50], s[110, 50], s[200, 9] = 9., 3., 4.; e = geo.planted(s, True, dict(f, kind='shift', times=2), 4.); yield 'laser points: whole pixels, near ones move more', sorted(zip(*map(list, np.nonzero(e)))) == sorted([(100+round(8*geo_quarter(s)/9), 50), (110+round(8*geo_quarter(s)/3), 50), (200+round(8*geo_quarter(s)/4), 9)]) and geo.planted(s, True, None, 0) is s


def geo_quarter(d):
    return float(np.quantile(d[d > 0], .25))


def t_geometry(root):
    X, z = np.array([[10., 10], [20, 20]]), np.array([2., 8]); f = dict(kind='turn', times=2, direction=90); yield 'turn moves all points alike', np.allclose(geo.moved(X, z, f, 3, 4)-X, [[0, 6], [0, 6]])
    yield 'shift moves near points more', np.allclose(geo.moved(X, z, dict(f, kind='shift', times=1, direction=0), 3, 4)-X, [[4.5, 0], [1.5, 0]])
    d = np.full((200, 300), 5.); d[60:140, 100:180] = 2.; q, n, a, b = geo.outline_dense(d); yield 'outline of a box', len(q) > 250 and abs(np.abs(q-[139.5, 99.5]).max(0)-[40, 40]).max() <= .5 and set(a) == {2.} and set(b) == {5.}
    v = np.mgrid[:480, :640][0]; g = np.where(v > 260, 900/np.maximum(v-240, 1), 0.); np.savez(f'{root}/{sample.DIRS["NYUv2"]}/ground.npz', depth=g.astype(np.float32), K=np.diag([600., 600, 1])); r = size.one((root, 'NYUv2', dict(id='g', npz='ground.npz')))['push']
    w = np.arange(261, 472); yield 'moving bare ground 8 px down: known answer', abs(r['turn 8 90'][1]-np.median(np.log((w+8-240)/(w-240)))) < .004 and abs(r['turn 8 0'][1]) < 1e-6 and r['turn 8 270'][1] < 0


def t_few_points(root):
    """Laser maps with fewer points than the program takes at most: a slope read at the same pixel must give the known answer, the unmoved map nought."""
    g = np.random.default_rng(5); v, u = g.integers(265, 470, 5000), g.integers(0, 640, 5000); d = np.zeros((480, 640), np.float32); d[v, u] = 900/(v-240); np.savez(f'{root}/{sample.DIRS["RELLIS-3D"]}/ground.npz', depth=d, K=np.diag([600., 600, 1])); r = size.one((root, 'RELLIS-3D', dict(id='g', npz='ground.npz')))['push']; k = np.nonzero(d)[0]; k = k[k < 455]
    yield 'the same with 5,000 laser points', abs(r['turn 8 90'][1]-np.median(np.log((k+8-240)/(k-240)))) < .006 and abs(r['turn 1 0'][1]) < .001 and abs(r['turn 1 0'][0]) < .001


def t_program(root):
    for kind, lim in (('room', 1), ('street', 2)):
        e, z = [], []
        for i in range(6):
            rgb, d, _ = geo.picture(kind, 40+i); r = [shift.read(rgb, d, kind == 'street', f, 9.6)['all']['move'] for f in (None, dict(kind='turn', times=1, direction=90), dict(kind='turn', times=2, direction=270))]
            z.append(np.abs(r[0]).max()); e += [abs(r[1][1]-r[0][1]+9.6), abs(r[2][1]-r[0][1]-19.2)]
        yield f'program on {kind}: unmoved within {lim} px in {sum(x <= lim for x in z)} of 6, planted faults found in {sum(x < 3 for x in e)} of 12', sum(x <= lim for x in z) >= 5 and sum(x < 3 for x in e) >= 10


def t_run(root):
    """The whole way: sample, 130 drawings from made-up pictures, answers of made-up readers, words."""
    K = sample.make(root); P = {k: [geo.picture(k, 70+i, (320, 240), 280.) for i in range(3)] for k in ('room', 'street')}
    for i, k in enumerate(K):
        if k['npz']:
            rgb, d, M = P['street' if k['set'] in geo.SPARSE else 'room'][i % 3]; np.savez(f"{root}/{k['npz']}", rgb=rgb, depth=d, K=M)
    key, out, py = f'{root}/key.json', f'{root}/drawings', sys.executable; call = lambda *a: subprocess.run([py, *a], cwd=HERE, check=True, stdout=subprocess.DEVNULL); call('sample.py', root, root); yield 'sample.py writes the same key', json.load(open(key)) == json.loads(json.dumps(K)); call('draw.py', root, key, out)
    A = {n: open(f'{out}/r1/{n}', 'rb').read() for n in os.listdir(f'{out}/r1')}; yield '130 drawings, the same for both readers', len(A) == 130 and all(open(f"{out}/r2/{k['r2']}.jpg", 'rb').read() == A[f"{k['r1']}.jpg"] for k in K)
    yield 'the files tell nothing: one time stamp, written in the order of the numbers', all(len({os.stat(f'{out}/{r}/{n}').st_mtime for n in os.listdir(f'{out}/{r}')}) == 1 and (lambda T: T == sorted(T))([getattr(os.stat(f'{out}/{r}/{i:03d}.jpg'), 'st_birthtime', i) for i in range(1, 131)]) for r in ('r1', 'r2'))
    name = {v: s for s, v in count.SIDE.items()}; get = lambda f: {r['set']: r for r in json.load(open(f'{HERE}/{f}'))}; U, T = get('units.json'), get('shift_test.json')

    def sheet(r, own={}, blind=(), parts=1):
        """A reader who sees everything. own: set -> (side, percent, how many of its photos as filed); blind: sets whose planted faults they miss."""
        L, seen = [], {}
        for k in K:
            s = k['set']; real = k['role'] == 'real'; seen[s] = seen.get(s, 0)+real; a = own[s][:2] if real and s in own and seen[s] <= own[s][2] else (name[k['fault']['direction']], 8) if k['fault'] and s not in blind else None; L.append(f"{k[r]},right,,," if a is None else f"{k[r]},wrong,{a[0]},{a[1]},N1")
        P = []
        for i in range(parts):
            P.append(f'{root}/{r}_{i}.csv'); open(P[-1], 'w').write('\n'.join(['number,verdict,side,size,where']+L[i::parts]))
        return ','.join(P)
    own = {'KITTI': ('up', 8, 13), 'DDAD': ('outward', 9, 6), 'NYUv2': ('down-right', 5, 4), 'DIODE': ('mixed', 6, 2), 'FIORD': ('left', 6, 1)}; subprocess.run([py, 'count.py', key, sheet('r1', own, ['ZEDD'], 5), sheet('r2', own), '-', f'{root}/o.json'], cwd=HERE, check=True, stdout=subprocess.DEVNULL); O = json.load(open(f'{root}/o.json')); W = {s: r['word'] for s, r in O.items() if s != 'notes'}; f, big, small, no = count.WORDS
    yield 'words: up-down and outward misfits on road sets matter, a small one on NYUv2 does not, the rest', W == {s: {'KITTI': big, 'DDAD': big, 'NYUv2': small, 'DIODE': no, 'FIORD': no, 'ZEDD': no}.get(s, f) for s in sample.DIRS}
    call('shift.py', 'sample', root, key, f'{root}/shift.json'); S = json.load(open(f'{root}/shift.json')); call('count.py', key, f'{root}/r1_0.csv,'+','.join(f'{root}/r1_{i}.csv' for i in range(1, 5)), f'{root}/r2_0.csv', f'{root}/shift.json', f'{root}/o2.json'); q = json.load(open(f'{root}/o2.json')); yield 'shift.py and count.py work together: near nought on made-up photos as filed, the same words', len(S['photos']) == 120 and max(abs(x) for x in S['common'].values()) <= 2 and 'RELLIS-3D' not in S['common'] and {s: r['word'] for s, r in q.items() if s != 'notes'} == W
    yield 'noted sizes are set against the planted ones', all(x['found'] >= 18 and .5 < x['noted_over_planted'] < 2 for x in O['notes'])
    R = [count.table(sheet(r)) for r in ('r1', 'r2')]; j = lambda R, p: {s: r['word'] for s, r in count.judge(K, R, p, U, T).items()}; yield 'a common move seen by the program takes "fits" away, a small one does not', j(R, dict(common={'DDAD': U['DDAD']['unit']['turn']}))['DDAD'] == no and j(R, dict(common={'DDAD': 1}))['DDAD'] == f
    Q = [count.table(sheet(r, {'ETH3D': ('up', 5, 5), 'KITTI': ('right', 4, 5)})) for r in ('r1', 'r2')]; photos = [dict(set=k['set'], id=k['id'], all=dict(move=[0, 40])) for k in K if k['set'] in ('ETH3D', 'KITTI')]; a, b = j(Q, {}), j(Q, dict(photos=photos)); yield 'a large move read by the program makes a small misfit one that matters, but not on road sets, where it cannot read single photos', (a['ETH3D'], b['ETH3D'], a['KITTI'], b['KITTI']) == (small, big, small, small)
    R[0] = {n: ('wrong', 0, 9.) for n in R[0]}; yield 'a reader who calls all wrong decides nothing', set(j(R, {}).values()) == {no}


def t_words(_):
    """The cases of the review, 13 photos of KITTI unless said."""
    r, c, w = ('right', None, None), ('cannot say', None, None), lambda a, x=8.: ('wrong', a, x); good = [(90, t, w(90), w(90)) for t in (1, 1, 2, 2)]; con = [(r, r)]*8; K, N = count.weigher('KITTI'), count.weigher('NYUv2'); f, big, small, no = count.WORDS; one = lambda real, pl=good, weigh=K, **a: count.word(real, pl, con, weigh, **a); o = lambda *a, **b: one(*a, **b)['word']
    yield 'no photo that both call wrong may stand in a set that fits', o([(w(None), w(None))]*5+[(r, r)]*8) == no and o([(w(270), w(180))]*5+[(r, r)]*8) == no and o([(w(90), w(90))]+[(r, r)]*12) == no and one([(w(None), w(None))]*13)['wrong_both_other_sides'] == 13 and o([(r, r)]*13) == f
    yield 'outward with outward is one side (it matters on DDAD, not on KITTI), outward with inward or with a direction is none', [o([(w('outward'), w('outward'))]*2+[(r, r)]*11, weigh=count.weigher(s)) for s in ('DDAD', 'KITTI')] == [big, small] and o([(w('outward'), w('inward'))]*2+[(r, r)]*11) == no and o([(w('outward'), w(0))]*2+[(r, r)]*11) == no
    some = lambda *h: [(90, t, w(90) if a else r, w(90) if b else r) for t, a, b in h]; yield 'fits needs size 1 in 3 of 4 readings', o([(r, r)]*13, some((1, 1, 0), (1, 0, 0), (2, 1, 1), (2, 1, 1))) == no and o([(r, r)]*13, some((1, 1, 1), (1, 1, 0), (2, 1, 1), (2, 0, 1))) == f
    yield 'does not fit needs 2 of 4 planted faults found by each reader', o([(w(270), w(270))]*2+[(c, c)]*11, some((1, 0, 0), (1, 0, 0), (2, 1, 1), (2, 1, 0))) == no and o([(w(270), w(270))]*2+[(c, c)]*11, some((1, 0, 0), (1, 0, 0), (2, 1, 1), (2, 1, 1))) == big
    q = one([(w(45, 5.5), w(90, 5.5))]*4+[(r, r)], weigh=N); yield f"NYUv2, 4 px beside the things: too little to matter (share {q['share']:.4f}, {q['px']:.1f} px)", q['word'] == small and q['share'] < .02 and 3.8 < q['px'] < 4
    q = {u['set']: (count.weigher(u['set'])[1](u['unit']['turn'], 0), count.weigher(u['set'])[1](0, u['unit']['turn'])) for u in json.load(open(f'{HERE}/units.json'))}; yield 'left-right by size 1 is too little on all ten sets, up-down is all of the place part on the road sets and less than .25 on the others', all(a < .07 and (b > .95 if s in geo.SPARSE else b < .25) for s, (a, b) in q.items())
    R, P = count.weigher('DDAD'); c1, c2, c3 = [float(np.sqrt(np.mean(np.sin(np.deg2rad(np.linspace(a-22.5, a+22.5, 2001)))**2))) for a in (90, 45, 0)]; yield 'a side word stands for the directions it covers; a left-right misfit of twice size 1 is too little on DDAD, an up-down one of size 1 is enough', all(abs(R(a, 9)[1]-P(10.22*k, 10.22*m)) < .01 for a, m, k in ((90, c1, c3), (270, c1, c3), (225, c2, c2), (180, c3, c1))) and R(0, 9.7)[1] < .25 < .9 < R(270, 4.85)[1]
    q = one([(r, c)]*7+[(r, r)]*2+[(r, w(0))]*2+[(c, c)]*2); yield 'who saw what is told apart', (q['right_both'], q['right_one_other_cannot_say'], q['wrong_one_only'], q['cannot_say_both'], q['wrong_both_same_side']) == (2, 7, 2, 2, 0)


def t_odds(_):
    o = lambda w, c, n: count.odds(n, *count.CASES[c], count.WHO[w], runs=600); a, b, c, d = o('careful', 'good', 13), o('careful', 'every place off by size 1', 13), o('careful', 'quarter off by size 2', 13), o('finds nothing, false alarms', 'good', 13); yield f'careful readers, 13 photos: good {a}, all off {b}, a quarter off {c}; readers who find nothing {d}', a[0] > .45 and b[1] > .9 and b[0]+b[3] < .05 and c[0] < .05 and d[3] > .99


def main(argc, *argv):
    bad = 0
    with tempfile.TemporaryDirectory() as root:
        fake_index(root)
        for t in (t_sample, t_geometry, t_planted, t_few_points, t_program, t_words, t_run, t_odds):
            for name, ok in t(root):
                print('ok  ' if ok else 'BAD ', name, flush=True); bad += not ok
    print('all ok' if not bad else f'{bad} BAD'); return int(bad > 0)


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
