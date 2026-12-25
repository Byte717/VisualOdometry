"""Reviewer analysis (T3 round 2) of the K = 4 extra tests.

1. extra_k4.jsonl: HT8 at K = 4 for further near-tied stage-1 configurations (mlp_34_T2, mlp_12_T3, mlp_23_T2), each vs
   its plain-param control plain_d7 (the first run's K = 4 control rows: same nets, stream and stacks). Stage-2 picks by
   exact counts, ties as t3_r1.pick_s2.
2. All near-tied K = 4 configurations that have been through HT8 (builder's and reviewer's), seeds 0-9 / 10-19 / 0-19.
3. indep_s1.jsonl: the SPEC stage 1 at K = 4 under an unstacked implementation (torch.optim), compared with the
   builder's 9-net stacks and the round-1 reviewer's 6-net stacks.
Paired CIs with common.paired_ci; marks as SPEC section 0.

Run (from this folder): PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python analyze_extra.py
"""
from collections import defaultdict

import numpy as np

import vrec
from vrec import C

GRID = [('sgd', 0.01), ('sgd', 0.03), ('sgd', 0.1), ('adam', 0.001), ('adam', 0.003)]


def mark(c):
    return 'WORKS' if c['mean'] >= 0.5 and c['lo'] > 0 else ('FAILS' if c['hi'] < 0.5 else 'UNCLEAR')


def show(lab, L, Pp, seeds):
    c = C.paired_ci([100 * (L[s]['test'] - Pp[s]['test']) for s in seeds])
    print(f'  {lab:58s} {c["mean"]:+.2f} [{c["lo"]:+.2f}, {c["hi"]:+.2f}] {c["wins"]}/{c["n"]} {mark(c)}')
    return c


def s1_totals(rows, K=4, steps=20000):
    tot, n = defaultdict(int), defaultdict(int)
    for r in rows:
        if r['K'] == K and r['steps'] == steps:
            tot[r['cfg']] += int(round(r['val'] * 5000))
            n[r['cfg']] += 1
    return {c: t for c, t in tot.items() if n[c] == 3}


def macs(cid, w=64, d_in=42):
    v, ij, t = cid.split('_')
    i, j, TT = int(ij[0]), int(ij[1]), int(t[1:])
    dims = [d_in] + [w] * 5
    lay = [dims[k - 1] * dims[k] for k in range(1, 6)]
    d_u = d_in if i == 1 else w
    path = {'rep': 0, 'add': 0, 'lin': w * d_u, 'mlp': w * w + w * d_u}[v]
    return sum(lay[:i - 1]) + TT * sum(lay[i - 1:j]) + (TT - 1) * path + sum(lay[j:]) + w * 6


def main(argc: int, *argv: str) -> int:
    ex = vrec.mine('extra_k4')
    p0 = vrec.builder('t3_pointer') + vrec.builder('t3_pointer_fresh')
    r1 = vrec.builder('t3_pointer_r1')
    P7 = {r['seed']: r for r in p0 if r['stage'] in ('final', 'fresh') and r['width'] == 64 and r['K'] == 4
          and r['arm'] == 'sc-plain-param'}
    assert sorted(P7) == list(range(20)) and all(r['cfg'] == 'plain_d7' for r in P7.values())
    print('1. extra configurations through the SPEC stage-2 grid and HT8 (vs plain_d7, first-run K = 4 rows)')
    D = {}
    for cid in sorted({r['cfg'] for r in ex}):
        rows = [r for r in ex if r['cfg'] == cid]
        s2 = [r for r in rows if r['stage'] == 's2']
        assert len(s2) == 30 and not any('test' in r for r in s2)
        tot = defaultdict(int)
        for r in s2:
            tot[(r['opt'], r['lr'], r['steps'])] += int(round(r['val'] * 5000))
        cand = sorted(((tot[(o, lr, st)], -st, -gi, o, lr, st) for gi, (o, lr) in enumerate(GRID) for st in (5000, 20000)),
                      reverse=True)
        pick = cand[0][3:]
        fin = {r['seed']: r for r in rows if r['stage'] in ('final', 'fresh')}
        assert sorted(fin) == list(range(20))
        assert {(r['opt'], r['lr'], r['steps']) for r in fin.values()} == {pick}
        print(f'  {cid}: stage-2 pick {pick} ({cand[0][0]} of 15,000); diverged stage-2 rows '
              f'{sum(r["diverged"] for r in s2)}; diverged final/fresh {sum(r["diverged"] for r in fin.values())}; '
              f'codes {sorted({r["code"] for r in rows})}')
        for seeds, lab in ((range(10), '0-9'), (range(10, 20), '10-19')):
            xs = [100 * fin[s]['test'] for s in seeds]
            print(f'     test seeds {lab}: {np.mean(xs):.2f} +- {np.std(xs, ddof=1):.2f} (min {min(xs):.2f}, '
                  f'max {max(xs):.2f}; at 100.00%: {sum(x == 100 for x in xs)})')
        D[cid] = fin
    p7s2 = defaultdict(int)
    for r in vrec.builder('t3_pointer'):
        if r['stage'] == 's2' and r['width'] == 64 and r['K'] == 4 and r['arm'] == 'sc-plain-param':
            p7s2[(r['opt'], r['lr'], r['steps'])] += int(round(r['val'] * 5000))
    print('  plain_d7 K = 4: best stage-2 recipe', max(p7s2.items(), key=lambda kv: kv[1]), '; final recipe',
          {(r['opt'], r['lr'], r['steps']) for r in P7.values()})

    print('\n2. HT8 at K = 4 for every near-tied configuration run so far (loop - its plain-param control)')
    LIN = {r['seed']: r for r in r1 if r.get('protocol') == 's1-20k' and r['stage'] in ('final', 'fresh') and r['K'] == 4
           and r['arm'] == 'sc-loop'}
    P6 = {r['seed']: r for r in r1 if r.get('protocol') == 's1-20k' and r['stage'] in ('final', 'fresh') and r['K'] == 4
          and r['arm'] == 'sc-plain-param'}
    M2 = {r['seed']: r for r in p0 if r['stage'] in ('final', 'fresh') and r['width'] == 64 and r['K'] == 4
          and r['arm'] == 'sc-loop'}
    M5 = {r['seed']: r for r in r1 if r.get('protocol') == 's1-20k-rank' and r['stage'] in ('final', 'fresh')
          and r['K'] == 4}
    b9 = s1_totals(vrec.builder('t3_pointer_r1_s1'))
    r6 = s1_totals(vrec.r1('s1_20k_shard0') + vrec.r1('s1_20k_shard1'))
    un = defaultdict(int)
    nun = defaultdict(int)
    for r in vrec.mine('indep_s1'):
        un[r['cfg']] += int(round(r['val'] * 5000))
        nun[r['cfg']] += 1
    un = {c: t for c, t in un.items() if nun[c] == 3}
    rk9 = {c: i + 1 for i, c in enumerate(sorted(b9, key=lambda c: (-b9[c], macs(c), c)))}
    rk6 = {c: i + 1 for i, c in enumerate(sorted(r6, key=lambda c: (-r6[c], macs(c), c)))}
    full_un = len(un) == 128
    rku = {c: i + 1 for i, c in enumerate(sorted(un, key=lambda c: (-un[c], macs(c), c)))} if full_un else {}
    cands = [('lin_23_T2', LIN, P6), ('mlp_12_T2', M2, P7), ('mlp_12_T5', M5, P7)] + \
            [(c, D[c], P7) for c in sorted(D)]
    print(f'  {"config":10s} {"9-net":>12s} {"6-net":>12s} {"unstacked":>14s}')
    for cid, L, Pp in cands:
        print(f'  {cid:10s} {b9[cid]:6d} (#{rk9[cid]:2d}) {r6[cid]:6d} (#{rk6[cid]:2d}) '
              f'{un.get(cid, -1):6d} (#{rku.get(cid, 0):3d})')
        for seeds, lab in ((list(range(10)), 'seeds 0-9 (primary seeds)'), (list(range(10, 20)), 'seeds 10-19'),
                           (list(range(20)), 'seeds 0-19 (pooled, descriptive)')):
            show(f'   HT8 {cid} {lab}', L, Pp, seeds)

    print(f'\n3. SPEC stage 1 at K = 4, unstacked (torch.optim): {len(un)} of 128 configurations complete')
    if un:
        top = sorted(un, key=lambda c: (-un[c], macs(c), c))[:10]
        for c in top:
            print(f'   {c:10s} unstacked {un[c]:6d}   9-net {b9[c]:6d} (#{rk9[c]:3d})   6-net {r6[c]:6d} (#{rk6[c]:3d})')
        common = [c for c in un]
        d9 = np.array([abs(un[c] - b9[c]) for c in common])
        print(f'   |unstacked - 9-net| over {len(common)} configs: median {np.median(d9):.1f}, max {d9.max()}')
        if full_un:
            print(f'   unstacked pick: {top[0]} ({un[top[0]]}); builder 9-net pick lin_23_T2 ranks #{rku["lin_23_T2"]} '
                  f'({un["lin_23_T2"]}) here')
            sp = sorted(un.values(), reverse=True)
            print(f'   unstacked: top 6 span {sp[0] - sp[5]} of 15,000; builder 9-net top 6 span '
                  f'{sorted(b9.values(), reverse=True)[0] - sorted(b9.values(), reverse=True)[5]}')

    k4 = vrec.mine('indep_k4')
    if k4:
        print('\n4. HT8 at K = 4 under the SPEC protocol, fully unstacked (indep_k4.py; stage 1 = indep_s1.py pick)')
        for cfg in ('mlp_34_T2', 'plain_d7'):
            tot = defaultdict(int)
            for r in k4:
                if r['stage'] == 's2' and r['cfg'] == cfg:
                    tot[(r['opt'], r['lr'], r['steps'])] += int(round(r['val'] * 5000)) if r['val'] == r['val'] else 0
            best = max(tot.items(), key=lambda kv: (kv[1], -kv[0][2]))
            print(f'   {cfg}: stage-2 totals {dict(sorted(tot.items()))}')
            print(f'   {cfg}: best {best}; diverged stage-2 rows '
                  f'{sum(r["diverged"] for r in k4 if r["stage"] == "s2" and r["cfg"] == cfg)}')
        Lk = {r['seed']: r for r in k4 if r['stage'] in ('final', 'fresh') and r['cfg'] == 'mlp_34_T2'}
        Pk = {r['seed']: r for r in k4 if r['stage'] in ('final', 'fresh') and r['cfg'] == 'plain_d7'}
        for seeds, lab in ((list(range(10)), 'seeds 0-9 (primary seeds)'), (list(range(10, 20)), 'seeds 10-19'),
                           (list(range(20)), 'seeds 0-19 (pooled, descriptive)')):
            if all(s in Lk and s in Pk for s in seeds):
                xs = [100 * Lk[s]['test'] for s in seeds]
                ps = [100 * Pk[s]['test'] for s in seeds]
                print(f'   test {lab}: mlp_34_T2 {np.mean(xs):.2f} +- {np.std(xs, ddof=1):.2f}, plain_d7 '
                      f'{np.mean(ps):.2f} +- {np.std(ps, ddof=1):.2f}')
                show(f'   HT8 unstacked mlp_34_T2 - plain_d7, {lab}', Lk, Pk, seeds)
        print('   diverged final/fresh runs:', sum(r['diverged'] for r in k4 if r['stage'] in ('final', 'fresh')))
    print('EXIT=0')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
