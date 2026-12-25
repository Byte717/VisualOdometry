"""V5 verifier: share of views removed by the Amendment 2 drop rule, by family and by role.
Independent re-implementation from the raw iLab index copy and results/r4_C1/runs/*/gate.jsonl.
Reads only; writes v5_shares.json next to this file."""
import collections
import hashlib
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RA = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
IDX = os.path.join(RA, 'audits', 'A1_replication', 'recompute', 'G07_network', 'ilab_index')
RUNS = os.path.join(RA, 'results', 'r4_C1', 'runs')


def fam(f):
    return 'MetricScenes' if f.startswith('MetricScenes') else f


def keep(r):
    return r['al'] < .25 and abs(r['e']) < 1


def assign(rows):
    S = collections.defaultdict(set)
    for r in rows:
        S[fam(r['family'])].add(r['scene'])
    o = {}
    for f, s in S.items():
        q = sorted(s, key=lambda x: hashlib.sha256(('c1:%s:%s' % (f, x)).encode()).hexdigest())
        a = max(1, round(.10 * len(q))); b = max(1, round(.06 * len(q)))
        for i, x in enumerate(q):
            o[(f, x)] = 'gate' if i < a else 'stop' if i < a + b else 'train'
    return o


def main(argc, *argv):
    rows = []
    for fn in sorted(os.listdir(IDX)):
        rows += [json.loads(l) for l in open(os.path.join(IDX, fn))]
    out = {'n_index_rows': len(rows)}
    kept = [r for r in rows if keep(r)]
    roles_after = assign(kept)      # as train_c1.load does
    roles_before = assign(rows)     # alternative: roles over all scenes

    # cross-check with gate.jsonl roles and membership
    G = {}
    for b in ('b0', 'b1', 'b2'):
        g = [json.loads(l) for l in open(os.path.join(RUNS, b, 'gate.jsonl'))]
        G[b] = {(r['id'], r['v'], r['scene'], fam(r['family'])): r['role'] for r in g}
    out['gate_jsonl_same_keys_all_seeds'] = G['b0'].keys() == G['b1'].keys() == G['b2'].keys()
    gj = G['b0']
    mism = sum(1 for (i, v, s, f), ro in gj.items() if roles_after.get((f, s)) != ro)
    out['gate_jsonl_role_mismatch_vs_roles_after_drop'] = mism
    # which index views at gate/stop scenes are missing from gate.jsonl, vs the drop rule
    held = [r for r in rows if roles_after.get((fam(r['family']), r['scene'])) in ('gate', 'stop')]
    miss = [r for r in held if (r['id'], r['v'], r['scene'], fam(r['family'])) not in gj]
    out['held_index_views'] = len(held)
    out['gate_jsonl_rows'] = len(gj)
    out['missing_from_gate_jsonl'] = len(miss)
    out['missing_and_dropped_by_rule'] = sum(1 for r in miss if not keep(r))
    out['present_but_dropped_by_rule'] = sum(1 for r in held if not keep(r) and (r['id'], r['v'], r['scene'], fam(r['family'])) in gj)

    def tab(role_map, roles, views):
        T = collections.defaultdict(lambda: [0, 0])
        P = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0]))
        for r in rows:
            if r['v'] not in views:
                continue
            f = fam(r['family']); ro = role_map.get((f, r['scene']))
            if roles is not None and ro not in roles:
                continue
            T[f][0] += 1; T[f][1] += (not keep(r))
            P[f][r['scene']][0] += 1; P[f][r['scene']][1] += (not keep(r))
        res = {}
        for f in sorted(T):
            n, d = T[f]
            pe = [x[1] / x[0] for x in P[f].values()]
            res[f] = {'views': n, 'dropped': d, 'pct': round(100 * d / n, 2),
                      'places': len(P[f]), 'pct_place_equal': round(100 * sum(pe) / len(pe), 2)}
        return res

    for label, rm in (('roles_after_drop', roles_after), ('roles_before_drop', roles_before)):
        for rl, roles in (('gate', ('gate',)), ('gate+stop', ('gate', 'stop')), ('train', ('train',)), ('family_all', None)):
            for vl, views in (('full', (0,)), ('full+crop', (0, 1))):
                if label == 'roles_before_drop' and roles is None:
                    continue
                out['%s|%s|%s' % (label, rl, vl)] = tab(rm, roles, views)
    # reason split for dropped views family-wide (full views)
    R = collections.defaultdict(collections.Counter)
    for r in rows:
        if r['v'] == 0 and not keep(r):
            R[fam(r['family'])]['abs_e_ge_1' if abs(r['e']) >= 1 else 'al_only'] += 1
    out['drop_reason_full_views'] = {k: dict(v) for k, v in R.items()}
    # gate scenes with no kept full view (gate places not scored)
    sc = collections.defaultdict(lambda: collections.Counter())
    for r in kept:
        f = fam(r['family'])
        if roles_after[(f, r['scene'])] == 'gate':
            sc[f][r['scene']] += (r['v'] == 0)
    out['gate_places_after_drop'] = {f: len(v) for f, v in sc.items()}
    out['gate_places_without_full_view'] = {f: sum(1 for x in v.values() if x == 0) for f, v in sc.items()}
    json.dump(out, open(os.path.join(HERE, 'v5_shares.json'), 'w'), indent=1)
    for k, v in out.items():
        if isinstance(v, dict) and k.count('|') == 2:
            print(k, {f: (x['pct'], x['pct_place_equal'], '%d/%d' % (x['dropped'], x['views'])) for f, x in v.items()})
        else:
            print(k, v)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
