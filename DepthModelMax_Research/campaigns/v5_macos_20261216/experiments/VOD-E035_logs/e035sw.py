"""VOD-E035: the reallocation (SW).  Weights from the knock-in and the exact knapsack, with vodepth's public functions.

Units: rho is the allocator's predicted relative error of one item (dimensionless).  weight(class, pair) =
mean over families of [v_variant / v_all] / rho_variant, v = family mean of the per-frame variance (lp^2)."""
from __future__ import annotations

import collections
from pathlib import Path

import numpy as np

import e035lib as L

SPLIT = {'attn': ('qkv', 'proj'), 'mlp': ('fc1', 'fc2')}
FLOOR_PAIRS = ('1-2', '3-4')
UNTIE = 'untie'
TRUST = 2.0


def item_class(matrix: str) -> str:
    return 'attn' if matrix in SPLIT['attn'] else 'mlp'


def load_tables(P) -> dict:
    """The option grid of HYB221's allocation: rank items (pair, matrix) and one group per composed pair MLP."""
    from research_reset.vodepth import alloc as A
    L.check_sha(P.spectra, L.SPECTRA_SHA)
    L.check_sha(P.composed, L.COMPOSED_SHA)
    head, recs = A.load_spectra(P.spectra)
    comp = L.read_json(P.composed)
    groups = []
    for p, c in comp['pairs'].items():
        f = P.composed_pairs / f'{p.replace("-", "_")}.json'
        L.check_sha(f, L.COMPOSED_PAIR_SHA[p])
        groups.append(A.composed_group(p, L.read_json(f), c['rho_wf'], 'ho'))
    if int(comp['budget']) != L.BUDGET:
        raise L.CheckFailed('composed.json budget is not the registered one')
    return dict(geo=head['geometry'], recs=recs, groups=groups, comp=comp,
                spec=A.layout_spec('F9', 24, metric='ps', ps_eps=1e-4))


def options(tab: dict, weights: dict) -> list:
    """One entry per knapsack item: key (pair, matrix or 'mlp'), class, and options with choice, cost, rho (unweighted)
    and gain (from sigma2 / composed rho multiplied by the weights).  h0 = index of H0's choice."""
    from research_reset.vodepth import alloc as A
    geo, comp, gp = tab['geo'], tab['comp'], [g['pair'] for g in tab['groups']]
    skip = [(p, m) for p in gp for m in SPLIT['mlp']]
    wr = [dict(r, sigma2=np.asarray(r['sigma2']) * weights[(item_class(r['matrix']), r['pair'])]) for r in tab['recs']]
    items, plain = A._rank_options(tab['recs'], tab['spec'], geo['d'], geo['hidden'], skip)
    _, weighted = A._rank_options(wr, tab['spec'], geo['d'], geo['hidden'], skip)
    out = []
    for (pair, matrix), a, b in zip(items, plain, weighted):
        ops = [dict(choice=x['choice'], cost=int(x['cost']), rho=float(x['rho']), gain=float(y['gain']),
                    wrho=float(y['rho'])) for x, y in zip(a, b)]
        cur = comp['rank_map']['pairs'][pair][matrix]
        out.append(dict(pair=pair, matrix=matrix, cls=item_class(matrix), options=ops,
                        h0=next(i for i, o in enumerate(ops) if o['choice'] == cur)))
    for g in tab['groups']:
        w, plan = weights[('mlp', g['pair'])], comp['mlp_plan']['pairs'][g['pair']]
        ref = max(w * o['rho'] for o in g['options'])
        ops = [dict(choice=o['choice'], cost=int(o['cost']), rho=float(o['rho']), wrho=w * o['rho'],
                    gain=ref - w * o['rho'], rho_in=o['rho_in'], rho_ho=o['rho_ho']) for o in g['options']]
        cur = {k: plan[k] for k in ('kappa', 'r1', 'fc2')}
        i = next(i for i, o in enumerate(ops) if o['choice'] == cur)
        if abs(ops[i]['rho'] - comp['pairs'][g['pair']]['phi_ho']) > 1e-12:
            raise L.CheckFailed(f'pair {g["pair"]}: H0 option error differs from the recorded phi_ho')
        out.append(dict(pair=g['pair'], matrix='mlp', cls='mlp', options=ops, h0=i))
    return out


def allowed(item: dict, option: dict) -> bool:
    """Amendment 35 section 4 constraints on one option."""
    h0 = item['options'][item['h0']]
    c = option['choice']
    if option['rho'] > TRUST * h0['rho']:                               # trust region, unweighted, per item
        return False
    if item['matrix'] == 'mlp':
        return c['fc2'] == UNTIE                                        # composed pairs keep private fc2
    if (item['cls'], item['pair']) == ('attn', '17-18'):
        return c == UNTIE                                               # stays untied
    if item['pair'] in FLOOR_PAIRS and c != UNTIE:
        return h0['choice'] != UNTIE and c >= h0['choice'] / 2          # rank floor (untie is above any floor)
    return True


def solve(tab: dict, weights: dict, constrained: bool, budget: int) -> dict:
    """The exact knapsack; returns the composed.json document of the solution."""
    from research_reset.vodepth import alloc as A, tying as T
    items = options(tab, weights)
    comp, geo, spec = tab['comp'], tab['geo'], tab['spec']
    if constrained:
        for it in items:
            if not allowed(it, it['options'][it['h0']]):
                raise L.CheckFailed(f'{it["pair"]} {it["matrix"]}: H0 violates its own constraints')
            it['pool'] = [o for o in it['options'] if allowed(it, o)]
    else:
        for it in items:
            it['pool'] = it['options']
    dp = A.shifted_mckp([[o['cost'] for o in it['pool']] for it in items],
                        [[o['gain'] for o in it['pool']] for it in items], int(budget))
    if not dp['exact']:
        raise L.CheckFailed('the knapsack solution is not exact')
    pick = [it['pool'][k] for it, k in zip(items, dp['choice'])]
    entries, plan, pairs = {}, {}, {}
    for it, o in zip(items, pick):
        if it['matrix'] == 'mlp':
            q = comp['mlp_plan']['pairs'][it['pair']]
            plan[it['pair']] = dict(o['choice'], eps=q['eps'], damp=q['damp'])
            pairs[it['pair']] = dict(o['choice'], cost=o['cost'], phi_in=o['rho_in'], phi_ho=o['rho_ho'])
        else:
            entries.setdefault(it['pair'], {})[it['matrix']] = o['choice']
    rank_map = dict(default_rank=101, pairs=entries)
    _, canon = T.parse_rank_map(rank_map)
    mp = T.normalise_mlp_plan(plan)
    s = A._with_rank(spec, 101, canon, mp)
    T.check_rank_map_caps(s, geo['d'], geo['hidden'])
    T.check_mlp_plan(s, geo['d'], geo['hidden'])
    planned = T.spec_trunk_params(s, geo['d'], geo['hidden'], geo['n_pos'], geo['patch'])
    trunk0 = T.spec_trunk_params(A._with_rank(spec, 0), geo['d'], geo['hidden'], geo['n_pos'], geo['patch'])
    if planned - trunk0 != dp['cost'] or planned - L.WIDTH_CREDIT > L.TRUNK_CAP:
        raise L.CheckFailed(f'trunk accounting: {planned} - {trunk0} vs cost {dp["cost"]}')
    rho = sum(o['rho'] for o in pick)
    now, new = (sum(v) for v in zip(*((it['options'][it['h0']]['wrho'], o['wrho']) for it, o in zip(items, pick))))
    return dict(format=A.COMPOSED_FORMAT, mlp_plan=T.mlp_plan_doc(mp), rank_map=rank_map, pairs=pairs, phi=rho,
                phi_in=None, phi_ho=None, phi_note='phi: unweighted allocator error of this solution (VOD-E024 units)',
                group_error='ho', budget=int(budget), planned_trunk=planned, planned_trunk_net=planned - L.WIDTH_CREDIT,
                width_credit=L.WIDTH_CREDIT, trunk_rank0=trunk0, iso=None, label=s.label,
                mlp_plan_digest=T.mlp_plan_digest(mp), rank_map_digest=T.rank_map_digest(canon),
                e035=dict(constrained=constrained, dp_cost=dp['cost'], surrogate_h0=now, surrogate=new,
                          surrogate_change=new / now - 1,
                          items=[dict(pair=it['pair'], matrix=it['matrix'], h0=it['options'][it['h0']]['choice'],
                                      choice=o['choice'], rho_h0=it['options'][it['h0']]['rho'], rho=o['rho'])
                                 for it, o in zip(items, pick)]))


UNIT = {(c, p): 1.0 for c in SPLIT for p in L.PAIRS}


def regression(tab: dict) -> dict:
    """All weights 1 and no constraints must reproduce HYB221's composed plan and rank map."""
    r = solve(tab, UNIT, False, L.BUDGET)
    rec = dict(mlp_plan_digest=r['mlp_plan_digest'], rank_map_digest=r['rank_map_digest'],
               planned_trunk_net=r['planned_trunk_net'], dp_cost=r['e035']['dp_cost'])
    if (r['mlp_plan_digest'], r['rank_map_digest']) != (L.MLP_PLAN_DIGEST, L.RANK_MAP_DIGEST):
        raise L.CheckFailed(f'w = 1 regression: {rec} is not HYB221')
    return dict(rec, passed=True)


def component_rho(tab: dict) -> dict:
    """{(class, pair): allocator error at H0's choice}."""
    rho = collections.defaultdict(float)
    for it in options(tab, UNIT):
        rho[(it['cls'], it['pair'])] += it['options'][it['h0']]['rho']
    return dict(rho)


def family_means(rows) -> dict:
    """{(family, variant): family mean of the per-frame variance}."""
    v = collections.defaultdict(list)
    for r in rows:
        v[(r['family'], r['variant'])].append(float(r['var']))
    return {k: float(np.mean(x)) for k, x in v.items()}


def weights_from_rows(rows, rho: dict) -> dict:
    v, w = family_means(rows), {}
    for (cls, pair), e in rho.items():
        if (cls, pair) == ('attn', '17-18'):
            if e != 0:
                raise L.CheckFailed('attention of pair 17-18 is expected to be untied in H0')
            w[(cls, pair)] = 1.0                # unused: the item has one allowed option
            continue
        w[(cls, pair)] = float(np.mean([v[(f, cls + pair)] / v[(f, 'all')] for f in L.FAMILIES])) / e
        if not (np.isfinite(w[(cls, pair)]) and w[(cls, pair)] >= 0):
            raise L.CheckFailed(f'weight {cls}{pair} = {w[(cls, pair)]}')
    return w


def write_composed(path: Path, doc: dict, P) -> dict:
    """Write once, then check that vodepth's own HYB preflight accepts the file."""
    from research_reset.vodepth import scalefit as SF
    L.write_json(path, doc)
    X = P.wridge_plan
    s = SF.parse_subject(f'tied:{X}:ps:mlp={path}:wplan={X}:wname=Wobs-global+ridge:wblocks=0')
    label = SF.preflight_hyb(s, L.TOKENS, P.native, 'mps')['label']
    return dict(path=str(path), sha256=L.sha256_file(path), label=label, mlp_plan_digest=doc['mlp_plan_digest'],
                rank_map_digest=doc['rank_map_digest'], planned_trunk_net=doc['planned_trunk_net'],
                surrogate_change=doc['e035']['surrogate_change'])
