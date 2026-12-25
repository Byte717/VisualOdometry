"""HAMMER ruler checks from X28 per-pair (2a) and per-frame (2b) records."""
import sys, os, json, collections, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from data import *
HERE = os.path.dirname(os.path.abspath(__file__))
X28 = RA + '/experiments/X28_hammer_ruler/step2/'

def scene_of(i):
    return i.split('_')[0]

def main(argc, *argv):
    R = {}
    A = [json.loads(l) for l in open(X28 + 'step2_2a.jsonl')]
    print('2a runs', collections.Counter(r['run'] for r in A), 'naked', sum('naked' in r['a'] for r in A))
    for run in ['main', 'focal', 'desc']:
        for sub in ['all', 'table']:
            per = collections.defaultdict(list)
            for r in A:
                if r['run'] != run or r['ln_s'][sub] is None:
                    continue
                per[(scene_of(r['a']), 'naked' in r['a'])].append(r['ln_s'][sub])
            tab = {f'{k[0]}{"/naked" if k[1] else ""}': (len(v), float(np.median(v))) for k, v in sorted(per.items())}
            R[f'2a/{run}/{sub}'] = tab
            print(run, sub, {k: (n, round(m, 4)) for k, (n, m) in tab.items()})
    B = [json.loads(l) for l in open(X28 + 'step2_2b.jsonl')]
    per = collections.defaultdict(list); per_sv = collections.defaultdict(list)
    for r in B:
        k = (scene_of(r['id']), 'naked' in r['id'])
        per[k].append(r['ln']); per_sv[k].append(r['same_view'])
    tab = {}
    for sc in sorted(set(k[0] for k in per)):
        allv = per[(sc, False)] + per[(sc, True)]
        tab[sc] = {'objects': (len(per[(sc, False)]), float(np.median(per[(sc, False)])) if per[(sc, False)] else None),
                   'naked': (len(per[(sc, True)]), float(np.median(per[(sc, True)])) if per[(sc, True)] else None),
                   'all': (len(allv), float(np.median(allv)))}
    R['2b'] = tab
    print('2b', json.dumps(tab))
    # which scenes are the models farthest off on (published runs, unknown camera, cut; MoGe and Uni line members)
    fn, _, pl = published('HAMMER', 'moge2')
    E = np.mean([published('HAMMER', m)[1] for m in ['moge2', 'metricanything_pointmap', 'unidepth_v2', 'unik3d']], axis=0)
    off = {s: float(E[pl == s].mean()) for s in sorted(set(pl))}
    EK = np.mean([published('HAMMER', m + '_withK')[1] for m in ['moge2', 'metricanything_pointmap', 'unidepth_v2', 'unik3d']], axis=0)
    offK = {s: float(EK[pl == s].mean()) for s in sorted(set(pl))}
    R['model_offset_U'] = off; R['model_offset_K'] = offK
    print('offset U', {k: round(v, 3) for k, v in off.items()}); print('offset K', {k: round(v, 3) for k, v in offK.items()})
    json.dump(R, open(HERE + '/hammer_out.json', 'w'), indent=1)
    return 0

if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
