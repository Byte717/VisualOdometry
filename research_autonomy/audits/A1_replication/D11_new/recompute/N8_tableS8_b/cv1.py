"""S9 line 758: each of eight models as the older one, with its own constant from the other six sets (cut, unknown camera).
Method: paper (sections 3.1, S9 line 758) + A3 CV1 pre-run RULES.md (definitions only)."""
import json, sys
import numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import common as C

EIGHT = ['depth_pro', 'depthpro2', 'foundationgeo', 'metricanything_pointmap', 'moge2', 'moge3', 'unidepth_v2', 'unik3d']
LARGEST = ['depth_pro', 'depthpro2_h', 'foundationgeo', 'metricanything_pointmap', 'moge2', 'moge3_vitg', 'unidepth_v2', 'unik3d']


class Data:
    def __init__(self, models):
        self.models = models
        self.sets = []
        for s in C.SEVEN:
            f, e = C.npz_set(s, models)
            inv, S = C.dense(C.unit_labels(s, f, 'paper'))
            n_p = np.bincount(inv, minlength=S).astype(float)
            self.sets.append(dict(name=s, e=e, inv=inv, S=S, n_p=n_p,
                                  ind=(np.eye(S)[inv] / n_p[inv][:, None])))  # (n, S): place-mean operator


def draw_counts(D, rng, B):
    return [C.draws(rng, st['S'], B) for st in D.sets]


def run(D, counts, with_point=True):
    """returns m (B,M) plain, mc (B,M) own-constant, per draw. counts: list per set of (B,S)."""
    Bn = counts[0].shape[0]
    M = len(D.models)
    m = np.zeros((Bn, M))
    for st, W in zip(D.sets, counts):
        pm = st['ind'].T @ np.abs(st['e'])          # (S, M) place means of |e|
        m += W @ pm / st['S']
    m /= len(D.sets)
    mc = np.zeros((Bn, M))
    for h, st in enumerate(D.sets):
        others = [j for j in range(len(D.sets)) if j != h]
        # pooled photos of the other six sets: weights per draw = c_p / (S n_p)
        for mi in range(M):
            x = np.concatenate([-D.sets[j]['e'][:, mi] for j in others])
            order = np.argsort(x, kind='stable'); xs = x[order]
            wcols = np.concatenate([(counts[j] / (D.sets[j]['S'] * D.sets[j]['n_p']))[:, D.sets[j]['inv']] for j in others], axis=1)
            ws = wcols[:, order]
            cs = np.cumsum(ws, axis=1)
            half = cs[:, -1:] / 2
            k = xs[np.argmax(cs >= half - 1e-15, axis=1)]   # lower weighted median of -e: minimises weighted mean |e + k|
            A = np.abs(st['e'][:, mi][None, :] + k[:, None])   # (B, n_h)
            pm = A @ st['ind']                                  # (B, S)
            mc[:, mi] += (pm * counts[h]).sum(1) / st['S']
    mc /= len(D.sets)
    return m, mc


def tables(m, mc, models):
    """dicts of arrays (B,) for raw leads, leads over b+c, own-constant gains."""
    M = len(models)
    raw = {}; ovc = {}; own = {}
    for b in range(M):
        own[models[b]] = 100 * (1 - mc[:, b] / m[:, b])
        for r in range(M):
            if r == b:
                continue
            raw[(models[r], models[b])] = 100 * (1 - m[:, r] / m[:, b])
            ovc[(models[r], models[b])] = 100 * (1 - m[:, r] / mc[:, b])
    return raw, ovc, own


def summarize(models, seeds, B):
    D = Data(models)
    one = [np.ones((1, st['S'])) for st in D.sets]
    m0, mc0 = run(D, one)
    raw0, ovc0, own0 = tables(m0, mc0, models)
    per = {'raw': {}, 'ovc': {}, 'own': {}}
    for sd in seeds:
        rng = np.random.default_rng(sd)
        cnt = draw_counts(D, rng, B)
        m, mc = run(D, cnt)
        raw, ovc, own = tables(m, mc, models)
        for name, tab in (('raw', raw), ('ovc', ovc), ('own', own)):
            for k, v in tab.items():
                lo, hi = C.pct(v)
                per[name].setdefault(k, []).append((lo, hi))
    out = {}
    for name, tab0 in (('raw', raw0), ('ovc', ovc0), ('own', own0)):
        out[name] = {}
        for k, v in tab0.items():
            arr = np.array(per[name][k])
            out[name][k] = dict(point=float(v[0]), lo=float(arr[:, 0].mean()), hi=float(arr[:, 1].mean()),
                                lo_sd=float(arr[:, 0].std(ddof=1)), hi_sd=float(arr[:, 1].std(ddof=1)),
                                seeds_lo_pos=int((arr[:, 0] > 0).sum()), seeds_hi_neg=int((arr[:, 1] < 0).sum()))
    return out, D


def main(argc, *argv):
    seeds = list(range(301, 311)); B = 1000
    res = {}
    for label, models in (('eight', EIGHT), ('largest', LARGEST)):
        out, D = summarize(models, seeds, B)
        res[label] = {n: {('%s>%s' % k if isinstance(k, tuple) else k): v for k, v in t.items()} for n, t in out.items()}
        print('==', label)
        for k, v in out['own'].items():
            print(' own', k, '%.2f [%.2f, %.2f] sd %.2f %.2f' % (v['point'], v['lo'], v['hi'], v['lo_sd'], v['hi_sd']))
        shown = [(k, v) for k, v in out['raw'].items() if v['lo'] > 0]
        for k, v in sorted(shown, key=lambda kv: kv[0][1]):
            o = out['ovc'][k]
            print(' lead %s over %s: raw %.2f [%.2f,%.2f] | over b+c %.2f [%.2f,%.2f] (lo sd %.2f; seeds lo>0 %d/10)' % (
                k[0], k[1], v['point'], v['lo'], v['hi'], o['point'], o['lo'], o['hi'], o['lo_sd'], o['seeds_lo_pos']))
        border = [(k, v) for k, v in out['raw'].items() if 0 < v['seeds_lo_pos'] < 10]
        print(' raw border memberships', [('%s>%s' % k, v['seeds_lo_pos']) for k, v in border])
    json.dump(res, open(__file__.rsplit('/', 1)[0] + '/cv1_out.json', 'w'), indent=1)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
