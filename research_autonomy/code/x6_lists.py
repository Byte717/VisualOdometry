"""Claim 1: the Wanderland scene lists after D85 in experiments/X6_claim1/groups: ruler_places.csv, wanderland_ruler50.json, wanderland_scored166.json. Names, times and sizes from file headers only; no photo is opened.
usage: python x6_lists.py check               the lists against the committed tables they were made from
       python x6_lists.py stored <sizes.csv>  puts header sizes (columns scene_id, raw_width; one row per photo or per scene) into the column "stored" of the ruler lists; what is still marked "predicted" came from bytes per photo
       python x6_lists.py names <new dir>     the names for "x6_truth.py cut": trucks, wanderland, ruler_trucks, ruler_wanderland, dry_trucks, dry_wanderland (.txt)
       python x6_lists.py missing <cells dir> <trucks> <wanderland> <ruler trucks> <ruler wanderland>    the data faults of cut, truth and cells of these work dirs -> ruler_missing.csv, once
       python x6_lists.py selftest
Which scenes carry the tag pose_scale and which lens set a scene has is not in the committed tables; that part was checked against the public scene list v1.3 and the public lens tables (NOTES_tau.md)."""
import collections
import contextlib
import csv
import glob
import io
import json
import os
import shutil
import sys
import tempfile

GROUPS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../experiments/X6_claim1/groups'); WIDTHS = ('760', '1520', '3040'); LISTS = ('ruler_places.csv', 'wanderland_ruler50.json')


def need(ok, why):
    if not ok:
        raise SystemExit('STOP: '+why)


def table(path):
    return list(csv.DictReader(open(path)))


def write(path, rows):
    with open(path+'.part', 'w', newline='') as f:
        if path.endswith('.csv'):
            w = csv.DictWriter(f, list(rows[0]), lineterminator='\n'); w.writeheader(); w.writerows(rows)
        else:
            json.dump(rows, f, indent=1)
    os.replace(path+'.part', path)


def stored(sizes, at=GROUPS):
    """Header sizes replace the predictions. The list of scenes does not change with a size (it is fixed by lens set)."""
    W = collections.defaultdict(set); [W[r['scene_id']].add(r['raw_width']) for r in table(sizes)]; P, L = table(f'{at}/{LISTS[0]}'), json.load(open(f'{at}/{LISTS[1]}')); mine = {r['scene'] for r in P if r['set'] == 'wanderland'}
    need(mine & W.keys(), 'no ruler scene in this table'); odd = {s: sorted(W[s]) for s in mine & W.keys() if len(W[s]) != 1 or not W[s] <= set(WIDTHS)}; need(not odd, f'photos of one scene differ in width, or a width is none of {WIDTHS}: {odd}'); new = {s: min(W[s]) for s in mine & W.keys()}
    bad = [r['scene'] for r in P if r['scene'] in new and r['stored_from'] == 'header' and r['stored'] != new[r['scene']]]; need(not bad, f'an earlier header check gave another width: {bad}')
    for r, s, t in [(r, r['scene'], str) for r in P]+[(r, r['scene_id'], int) for r in L]:
        if s in new:
            if r['stored_from'] != 'header' and t is str:
                print(f"{s}: predicted {r['stored']}, header {new[s]}")
            r.update(stored=t(new[s]), stored_from='header')
    write(f'{at}/{LISTS[0]}', P); write(f'{at}/{LISTS[1]}', L); left = [r['scene'] for r in P if r['stored_from'] == 'predicted']; print(f'{len(new)} scenes with a header size, {len(W)-len(new)} other scenes in the table left alone; still predicted: {left or "none"}'); return 0


def names(out, at=GROUPS):
    """Trucks: scene and sample token. truck_dropped.txt has the area as its second word, so only the first counts."""
    J = lambda n: json.load(open(f'{at}/{n}')); first = lambda n: [x.split()[0] for x in open(f'{at}/{n}') if x.strip()]; R = table(f'{at}/{LISTS[0]}'); T = {r['scene']: r['sample'] for r in J('truck_ruler_scenes.json')}; need(T.keys() == {r['scene'] for r in R if r['set'] == 'trucks'}, 'the ruler truck scenes differ between two lists')
    N = dict(trucks=[f"{r['scene']} {r['sample']}" for r in J('truck_scored.json')], wanderland=[r['scene_id'] for r in J('wanderland_scored166.json')], ruler_trucks=[f'{s} {k}' for s, k in T.items()], ruler_wanderland=[r['scene'] for r in R if r['set'] == 'wanderland'], dry_trucks=first('truck_dropped.txt'), dry_wanderland=first('wanderland_seen.txt'))
    L = [x.split()[0] for v in N.values() for x in v]; need(len(set(L)) == len(L), 'a scene stands in two lists'); os.makedirs(out); [open(f'{out}/{k}.txt', 'w').write('\n'.join(v)+'\n') for k, v in N.items()]; print({k: len(v) for k, v in N.items()}); return 0


def missing(cells, *works, at=GROUPS):
    """One line per data fault, as x6_truth.py and "x6_tau.py cells" wrote it. Only the 65-degree cuts count: a photo that only a wide or straightened form lacks is no missing scene."""
    out, C = f'{at}/ruler_missing.csv', sorted(glob.glob(f'{cells}/missing_*.csv')); need(not os.path.exists(out), 'ruler_missing.csv exists'); K = [json.loads(open(f'{d}/photos.jsonl').readline())['kind'] for d in works]; need(sorted(K) == ['trucks']*2+['wanderland']*2, f'four work dirs of the 65-degree cuts are needed, not {K}'); need({os.path.basename(f).split('_')[1] for f in C} == {'trucks', 'wanderland'}, 'the cells of both sets come first')
    O = {tuple(r.items()): r for f in [f'{d}/missing_{x}.csv' for d in works for x in ('cut', 'truth')]+C for r in table(f)}.values()
    with open(out+'.part', 'w', newline='') as f:
        w = csv.DictWriter(f, ('set', 'scene', 'file', 'reason', 'message', 'photo'), lineterminator='\n'); w.writeheader(); w.writerows(O)
    os.replace(out+'.part', out); print(len(O), 'data faults in', len({(r['set'], r['scene']) for r in O}), 'scenes'); [print(' ', r['set'], r['scene'], r['photo'], r['message']) for r in O]; return 0


def check(at=GROUPS):
    """Every statement on the lists in PROTOCOL.md, sections 3 and 5, that the committed tables can answer. Returns the names of the wrong ones."""
    J = lambda n: json.load(open(f'{at}/{n}')); T = {r['scene_id']: r for r in J('wanderland_times335.json')['scenes']}; S = {r['scene_id']: r for r in table(f'{at}/wanderland_sizes335.csv')}; H = {r['scene_id']: r['raw_width'] for r in table(f'{at}/wanderland_photo_sizes.csv')}
    A, B, P, old, r40 = J('wanderland_scored166.json'), J('wanderland_ruler50.json'), table(f'{at}/ruler_places.csv'), table(f'{at}/ruler_places_before_D85.csv'), [r['scene_id'] for r in J('wanderland_ruler40.json')]; F = [r for r in P if r['set'] == 'wanderland']; a, b = [r['scene_id'] for r in A], [r['scene_id'] for r in B]; tag = [r['scene'] for r in F if r['use'] == 'printed beside']
    g, last, end = {}, -1, -1e18
    for r in sorted(T.values(), key=lambda r: r['first_photo_unix']):              # 60-minute groups made again from the times
        last += r['first_photo_unix']-end > 3600; end = max(end, r['last_photo_unix']); g[r['scene_id']] = last
    G = lambda L: {T[s]['group60'] for s in L}; plain = lambda R: [tuple(r[k] for k in ('set', 'scene', 'place', 'area', 'use')) for r in R if r['set'] == 'trucks']; per = collections.defaultdict(set); [per[r['group60']].add(r['stored']) for r in A]; lens = lambda L: {T[r['scene_id']]['group60'] for r in L if r['lens'] == 1191.57}
    size = lambda r, s: str(r['stored']) == (H.get(s) or (S[s]['width_from_bytes'] if r['stored_from'] == 'predicted' else str(r['stored']))) and str(r['stored']) in WIDTHS and (r['stored_from'] == 'header' or s not in H and r['stored_from'] == 'predicted'); seen, gone = open(f'{at}/wanderland_seen.txt').read().split(), [x.split()[0] for x in open(f'{at}/truck_dropped.txt') if x.strip()]
    X = {'60-minute groups made again from the times': len(set(g.values())) == len(set(zip(g.values(), (T[s]['group60'] for s in g)))) == len(G(T)),
         'scored: 166 scenes in 104 groups, all scored before, two fewer than then': len(set(a)) == len(a) == 166 and len(G(a)) == 104 and set(a) < {s for s in S if S[s]['use'] == 'scored'} and sum(x['use'] == 'scored' for x in S.values()) == 168, 'scored: group and header width': all(r['group60'] == T[r['scene_id']]['group60'] and str(r['stored']) == H[r['scene_id']] for r in A),
         'scored: 45 full, 71 half, 50 quarter; 29 groups with quarter only': sorted(collections.Counter(r['stored'] for r in A).items()) == [(760, 50), (1520, 71), (3040, 45)] and all(r['only_quarter_size'] == (per[r['group60']] == {760}) for r in A) and sum(v == {760} for v in per.values()) == 29, 'scored: 54 day blocks, one per group': len({r['day_block'] for r in A}) == 54 and len({(r['group60'], r['day_block']) for r in A}) == 104,
         'ruler: 50 scenes in 31 groups, none scored': len(set(b)) == len(b) == 50 and len(G(b)) == 31 and not set(a) & set(b+tag), 'ruler: 38 of the 40 plus 12 unpicked v1 scenes of one lens set': b[:38] == [s for s in r40 if s not in tag] and len(tag) == 2 and all(S[s]['use'] == 'none' and S[s]['release'] == 'v1' for s in b[38:]) and {(r['lens'], r['added']) for r in B[38:]} == {(1191.57, True)} and not any(r['added'] for r in B[:38]),
         'ruler: group, tier, size': all(r['group60'] == int(T[r['scene_id']]['group60'][1:]) and r['tier'] == T[r['scene_id']]['tier'] and size(r, r['scene_id']) for r in B), 'lens set 1191.57: 9 ruler groups, 28 scored groups': (len(lens(B)), len(lens(A))) == (9, 28),
         'place list: the 50 count, the two tagged stand beside': [r['scene'] for r in F if r['use'] == 'bound'] == b and set(tag) == set(r40)-set(b) and len(F) == 52, 'place list: group, size and lens as in the scene list': all(r['place'] == T[r['scene']]['group60'] and r['area'] == '' and size(r, r['scene']) and float(r['lens']) > 1000 for r in F) and [(int(r['stored']), float(r['lens']), r['stored_from']) for r in F[:50]] == [(r['stored'], r['lens'], r['stored_from']) for r in B],
         'truck rows as before': plain(P) == plain(old) and len(plain(P)) == 165 and all(r['stored'] == r['lens'] == r['stored_from'] == '' for r in P if r['set'] == 'trucks'), 'seen and dropped scenes in no list': len(seen) == 1 and seen[0] in T and not set(seen+gone) & {*a, *b, *(r['scene'] for r in P)}}
    [print('ok   ' if v else 'WRONG', k) for k, v in X.items()]; print('stored sizes still predicted:', sum(r['stored_from'] == 'predicted' for r in F)); return [k for k, v in X.items() if not v]


def selftest():
    def stops(why, f, *a):
        try:
            f(*a)
        except SystemExit as x:
            assert why in str(x), (why, str(x)); return
        assert False, 'did not stop: '+why
    with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()) as said:
        shutil.copytree(GROUPS, f'{d}/g'); at = f'{d}/g'; assert not check(at); P = table(f'{at}/ruler_places.csv'); L = json.load(open(f'{at}/wanderland_ruler50.json'))
        for i, r in enumerate(x for x in P if x['set'] == 'wanderland'):               # a made-up start: the 12 added scenes predicted, the rest from headers
            r['stored_from'] = 'predicted' if 38 <= i < 50 else 'header'
        [r.update(stored_from='predicted' if r['added'] else 'header') for r in L]; write(f'{at}/ruler_places.csv', P); write(f'{at}/wanderland_ruler50.json', L); new, first = [r for r in L if r['added']], L[0]
        def sizes(*R):
            write(f'{d}/s.csv', [dict(scene_id=s, photo=str(i), raw_width=str(w)) for i, (s, w) in enumerate(R)]); return f'{d}/s.csv'
        full = sizes(*[(r['scene_id'], r['stored'] if i else 3040) for i, r in enumerate(new[:-1]) for _ in range(3)], ('another scene', 5)); assert stored(full, at) == 0 and f"{new[0]['scene_id']}: predicted {new[0]['stored']}, header 3040" in said.getvalue() and f"11 scenes with a header size, 1 other scenes in the table left alone; still predicted: ['{new[-1]['scene_id']}']" in said.getvalue()
        Q, M = table(f'{at}/ruler_places.csv'), json.load(open(f'{at}/wanderland_ruler50.json')); assert [dict(r, stored=0, stored_from=0) for r in Q] == [dict(r, stored=0, stored_from=0) for r in P] and [r['scene'] for r in Q if r['stored_from'] == 'predicted'] == [new[-1]['scene_id']] and next(r for r in M if r['scene_id'] == new[0]['scene_id'])['stored'] == 3040 and [r['stored'] for r in Q if r['set'] == 'trucks'] == ['']*165 and list(Q[0]) == list(P[0])
        now = open(f'{at}/ruler_places.csv').read(); stops('no ruler scene', stored, sizes(('x', 760)), at); stops('differ in width', stored, sizes((new[-1]['scene_id'], 760), (new[-1]['scene_id'], 1520)), at); stops('none of', stored, sizes((new[-1]['scene_id'], 800)), at); stops('another width', stored, sizes((first['scene_id'], 760 if first['stored'] != 760 else 1520)), at); assert open(f'{at}/ruler_places.csv').read() == now
        assert stored(sizes((new[-1]['scene_id'], new[-1]['stored'])), at) == 0 and 'still predicted: none' in said.getvalue() and not check(at)          # another size changes nothing else, so "check" still passes
        P = table(f'{at}/ruler_places.csv'); a = json.load(open(f'{at}/wanderland_scored166.json')); F = [i for i, r in enumerate(P) if r['set'] == 'wanderland']
        for name, R, f, i in (('ruler_places.csv', P, dict(place='g000'), F[0]), ('ruler_places.csv', P, dict(use='printed beside'), F[3]), ('ruler_places.csv', P, dict(stored='760' if P[F[0]]['stored'] != '760' else '1520'), F[0]), ('ruler_places.csv', P, dict(place='o999'), 0), ('ruler_places.csv', P, dict(scene=a[0]['scene_id']), F[0]), ('wanderland_scored166.json', a, dict(group60='g001'), 0), ('wanderland_scored166.json', a, dict(scene_id=first['scene_id']), 0), ('wanderland_scored166.json', a, dict(stored=760), 0), ('wanderland_scored166.json', a, dict(day_block='d01'), 0), ('wanderland_scored166.json', a, dict(only_quarter_size=True), 0)):
            write(f'{at}/{name}', [dict(r, **f) if j == i else r for j, r in enumerate(R)]); assert check(at), f'not seen: {f}'; write(f'{at}/{name}', R)
        assert not check(at)
        # names: six files, no scene twice; the second word of truck_dropped.txt is no token
        names(f'{d}/n', at); N = {k: [x.split() for x in open(f'{d}/n/{k}.txt')] for k in ('trucks', 'wanderland', 'ruler_trucks', 'ruler_wanderland', 'dry_trucks', 'dry_wanderland')}; assert {k: len(v) for k, v in N.items()} == dict(trucks=327, wanderland=166, ruler_trucks=165, ruler_wanderland=52, dry_trucks=3, dry_wanderland=1) and all(len(x) == (2 if k in ('trucks', 'ruler_trucks') else 1) for k, v in N.items() for x in v)
        b = open(f'{at}/truck_dropped.txt').read(); open(f'{at}/truck_dropped.txt', 'a').write(N['trucks'][0][0]+' city\n'); stops('stands in two lists', names, f'{d}/n2', at); assert not os.path.exists(f'{d}/n2'); open(f'{at}/truck_dropped.txt', 'w').write(b)
        # missing: the faults of four work dirs and of the cells, each once; the wide and straightened kinds are refused
        C = 'set,scene,file,reason,message,photo\n'; D = []
        for k, s, cut_, truth in (('trucks', 't1', 'trucks,t1,f,r,"m, n",p\n', ''), ('wanderland', 'w1', '', 'wanderland,w1,f,r,m,p\n'), ('trucks', 't2', '', ''), ('wanderland', 'w2', '', ''), ('wide_trucks', 'w', 'trucks,no,f,r,m,p\n', '')):
            D.append(f'{d}/{k}{s}'); os.makedirs(D[-1]); open(D[-1]+'/photos.jsonl', 'w').write(json.dumps(dict(kind=k))+'\n'); open(D[-1]+'/missing_cut.csv', 'w').write(C+cut_); open(D[-1]+'/missing_truth.csv', 'w').write(C+truth)
        os.makedirs(f'{d}/c'); open(f'{d}/c/missing_trucks_1of2.csv', 'w').write(C+'trucks,t2,g,r,m,p\n'); open(f'{d}/c/missing_trucks_2of2.csv', 'w').write(C+'trucks,t2,g,r,m,p\n'); m = lambda *a: missing(f'{d}/c', *a, at=at); stops('the cells of both sets', m, *D[:4]); open(f'{d}/c/missing_wanderland_1of1.csv', 'w').write(C); stops('four work dirs', m, *D[1:]); stops('four work dirs', m, *D[:3]); m(*D[:4]); assert [tuple(r.values()) for r in table(f'{at}/ruler_missing.csv')] == [('trucks', 't1', 'f', 'r', 'm, n', 'p'), ('wanderland', 'w1', 'f', 'r', 'm', 'p'), ('trucks', 't2', 'g', 'r', 'm', 'p')]; stops('exists', m, *D[:4])
    print('lists, the commands "stored", "names" and "missing", their stops and 10 spoiled lists: ok'); return 0


def main(argc, *argv):
    m, a = (argv[1:2]+('',))[0], argv[2:]
    if m == 'check' and not a:
        return int(bool(check()))
    if m == 'selftest' and not a:
        return selftest()
    n, f = {'stored': (1, stored), 'names': (1, names), 'missing': (5, missing)}.get(m, (-1, 0)); need(len(a) == n, 'see the usage lines at the top of this file'); return f(*a)


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
