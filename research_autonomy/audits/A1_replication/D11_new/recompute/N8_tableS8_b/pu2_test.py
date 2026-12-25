"""S9 line 756: p values of the neighbouring-room test after room-type means are taken out (method: paper + PU2 pre-run RULES.md)."""
import json, sys
import numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import common as C

MOGE = ['moge2', 'metricanything_pointmap']; UNI = ['unidepth_v2', 'unik3d']


def eta2_pairs(v, g, G, cnt):
    # v: (R, K) columns of permutations; g pair index per room
    gm = C.place_means(v, g, G)
    grand = v.mean(0)
    ssb = (cnt[:, None] * (gm - grand) ** 2).sum(0)
    sst = ((v - grand) ** 2).sum(0)
    return ssb / sst


def main(argc, *argv):
    f, e = C.npz_set('NYUv2', MOGE + UNI)
    lines = {'MoGe': e[:, :2].mean(1), 'Uni': e[:, 2:].mean(1)}
    T = json.load(open(C.PRIV + '/nyu_type_ids.json'))
    tmap = dict(zip(T['photos'], T['type_id']))
    idx = np.array([int(x) for x in f])
    room = C.unit_labels('NYUv2', f, 'rooms')
    typ = np.array([tmap[i] for i in idx])
    rinv, R = C.dense(room)
    # checks: one type per room, 215 rooms, 654 photos
    rt = {}
    for r, t in zip(rinv, typ):
        rt.setdefault(r, set()).add(t)
    assert all(len(v) == 1 for v in rt.values()) and R == 215 and len(f) == 654
    rtype = np.array([next(iter(rt[r])) for r in range(R)])
    first = np.array([idx[rinv == r].min() for r in range(R)])
    order = np.argsort(first)
    rank = np.empty(R, int); rank[order] = np.arange(R)
    g = rank // 2; G = g.max() + 1; cnt = np.bincount(g, minlength=G).astype(float)
    # stretches of types along photo order (check 16 types, 37 stretches)
    so = typ[np.argsort(idx)]
    stretches = 1 + int((so[1:] != so[:-1]).sum())
    ntypes = len(set(typ))
    out = dict(rooms=R, types=ntypes, stretches=stretches)
    for name, le in lines.items():
        rm = C.place_means(le[:, None], rinv, R)[:, 0]
        tinv, TT = C.dense(rtype)
        tm = C.place_means(rm[:, None], tinv, TT)[:, 0]      # rooms weighted equally
        variants = {'raw': rm, 'a_all_types_centred': rm - tm[tinv]}
        # (b) only types in two or more stretches centred
        multi = set()
        for t in set(typ):
            pos = np.flatnonzero(so == t)
            if len(pos) and (np.diff(pos) > 1).any():
                multi.add(t)
        bvals = rm.copy()
        for r in range(R):
            if rtype[r] in multi:
                bvals[r] = rm[r] - tm[tinv[r]]
        variants['b_multi_stretch_centred'] = bvals
        out[name] = {}
        for vn, v in variants.items():
            obs = eta2_pairs(v[:, None], g, G, cnt)[0]
            res = []
            for sd in [1] + list(range(2001, 2010)):
                rng = np.random.default_rng(sd)
                perms = np.column_stack([rng.permutation(v) for _ in range(2000)])
                pe = eta2_pairs(perms, g, G, cnt)
                k = int((pe >= obs).sum())
                res.append(dict(seed=sd, k=k, p_plus1=(k + 1) / 2001, p_plain=k / 2000))
            out[name][vn] = dict(eta2=float(obs), perms=res,
                                 p_plus1_mean=float(np.mean([r['p_plus1'] for r in res])),
                                 p_plain_mean=float(np.mean([r['p_plain'] for r in res])),
                                 p_plus1_sd=float(np.std([r['p_plus1'] for r in res], ddof=1)))
            print(name, vn, 'eta2 %.3f' % obs, 'p(+1) mean %.4f sd %.4f' % (out[name][vn]['p_plus1_mean'], out[name][vn]['p_plus1_sd']),
                  'seed1 k', res[0]['k'], 'multi-stretch types', len(multi))
    json.dump(out, open(__file__.rsplit('/', 1)[0] + '/pu2_out.json', 'w'), indent=1)
    print(out['rooms'], out['types'], out['stretches'])
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
