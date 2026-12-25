"""T00: X16 same_photos, constant over MoGe-2 (normals), camera unknown, cut photos, without DIODE: stored seed and 100 other seeds. Writes nothing."""
import json, os, sys
import numpy as np
RA = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../..')); sys.path.insert(0, RA+'/code/x12')
import e28_without_diode as D
def main(argc, *argv):
    os.chdir(RA); E, ds, pl, own, _ = D.read_public(); z = np.load('results/dimed_errors/errors_44runs.npz'); fn = z['fn'].astype(str); at = {k: i for i, k in enumerate(zip(ds, fn))}
    SET = dict(nyu='NYUv2', kitti='KITTI', eth3d='ETH3D', diode_indoor='DIODE', diode_outdoor='DIODE'); S4 = ('NYUv2', 'KITTI', 'ETH3D', 'DIODE')
    E020 = f'{RA}/../research_reset/experiments/E020_camera_consistency/records_'; MAN = f'{RA}/../DepthModelMax_Research/campaigns/v5_macos_20261216/manifests/cohort_v1.json'
    PAIR = ['moge2_vitl', 'metricanything', 'foundationgeo', 'unidepthv2', 'moge2_vitb']
    man = json.load(open(MAN))['domains']; src = {f'{d}_{e["index"]:03d}': (SET[d], e['source']) for d in man for e in man[d]['entries']}
    rec = {m: {src[r['sample_id']]: r for r in map(json.loads, open(f'{E020}{m}.jsonl'))} for m in PAIR}; keys = [k for k in rec['moge2_vitl'] if k in at and all(k in rec[m] for m in PAIR)]
    s = np.array([k[0] for k in keys]); p = pl[[at[k] for k in keys]]; x = np.array([E['moge2_vitl_normal'][at[k]] for k in keys])
    use = S4[:3]
    def g(seed, C):
        out = [0, 0]
        for i, q in enumerate(S4):
            if q not in use: continue
            u = np.unique(p[s == q]); n = len(u); W = np.vstack([np.ones(n), np.random.default_rng([seed, i]).multinomial(n, np.full(n, 1/n), 10000)])
            for j, y in enumerate((x+C, x)): out[j] = out[j]+W @ np.array([np.abs(y[(s == q) & (p == v)]).mean() for v in u])/n
        return 100*(1-out[0]/out[1])
    for C in (D.CONST, .0407):
        v = g(20261224, C); print(f'C={C:.6f} stored seed: {v[0]:.2f} [{np.percentile(v[1:], 2.5):.2f}, {np.percentile(v[1:], 97.5):.2f}]')
        pool = [v[1:]]+[g(9000+j, C)[1:] for j in range(100)]; a = np.concatenate(pool); lo = [np.percentile(q, 2.5) for q in pool]
        print(f'   pooled {len(a)}: [{np.percentile(a, 2.5):.2f}, {np.percentile(a, 97.5):.2f}], share<=0 {np.mean(a<=0)*100:.2f}%, seeds with lower end > 0: {sum(l > 0 for l in lo)} of {len(lo)}')
    return 0
if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
