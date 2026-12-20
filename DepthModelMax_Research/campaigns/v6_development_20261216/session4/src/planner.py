"""Pre-registered stage logic (see session4/PREREGISTRATION.md). Called by the supervisor whenever the queue is empty; appends jobs or returns 'COMPLETE'.
Every decision is appended to logs/planner_decisions.jsonl with the numbers it used."""
import json
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
S4 = HERE.parent
QUEUE = S4 / 'queue' / 'queue.jsonl'
DEC = S4 / 'logs' / 'planner_decisions.jsonl'
HARD_STOP = time.mktime(time.strptime('2026-12-18 08:30:00', '%Y-%m-%d %H:%M:%S'))
SEC = {'T2': 2.8, 'T2b': 5.3, 'T3': 6.5, 'T3u': 5.8, 'T4a': 7.5, 'T4b': 7.2, 'T4': 7.9, 'T5': 7.9, 'T2bc': 6.8}
FOLDS = ('arkit_ipad', 'av2_ring')
ALL5 = ('arkit_ipad', 'av2_ring', 'sun_kv2', 'sun_kv1', 'sun_realsense')


def est(arm, steps, eval_views=200):
    return SEC[arm] * steps / 60 * 1.08 + (steps // 50 + 1) * 0.6 + eval_views * 0.4 / 60 + 1.5


def mk(tag, arm, scheme, unit, steps, seed=0, eval_n=0, monitor_every=50, eval_views=200, fullmap=0):
    rid = f'{tag}_{arm}_{scheme}_{unit}_s{seed}'
    args = f'arm={arm} scheme={scheme} unit={unit} seed={seed} steps={steps} monitor_every={monitor_every} n_monitor=64 tag={tag}' + (f' eval_n={eval_n}' if eval_n else '') + (f' fullmap_n={fullmap}' if fullmap else '')
    return {'id': rid, 'run_id': rid, 'est_min': round(est(arm, steps, eval_views), 1), 'args': args}


def add(jobs, why, **numbers):
    have = {json.loads(l)['id'] for l in QUEUE.read_text().splitlines() if l.strip()}
    new = [j for j in jobs if j['id'] not in have]
    with open(QUEUE, 'a') as f:
        for j in new:
            f.write(json.dumps(j) + '\n')
    with open(DEC, 'a') as f:
        f.write(json.dumps({'t': time.strftime('%F %T'), 'why': why, 'added': [j['id'] for j in new], 'numbers': numbers}) + '\n')
    return new


def decided(key):
    if not DEC.exists():
        return False
    return any(key in json.loads(l)['why'] for l in DEC.read_text().splitlines())


def headline(rid):
    p = S4 / 'tables' / f'headline_{rid}.json'
    if p.exists():
        return json.loads(p.read_text())
    import s4analysis as A
    h = A.headline(rid, n_boot=300)
    p.parent.mkdir(exist_ok=True)
    p.write_text(json.dumps(h, indent=1))
    return h


def finished(state, rid):
    return rid in state['done']


def screen_row(arm, tag, state):
    rows = {}
    for u in FOLDS:
        rid = f'{tag}_{arm}_lofo_{u}_s0'
        if not finished(state, rid):
            return None
        h = headline(rid)
        rows[u] = {'rel_U': h['rel_U'][u], 'rel_K': h['rel_K'][u], 'al': h['rel_aligned_U'][u], 'si': h['rel_si_geom_U'][u], 'const_U': h.get('const_rel_U', {}).get(u), 't1_U': h.get('t1_rel_U', {}).get(u)}
    return rows


def promising(rows):
    return all(r['rel_U'] < 0 and r['rel_K'] <= 0.02 and r['al'] <= 0.03 and r['si'] <= 0.10 for r in rows.values())


def remaining_min():
    return (HARD_STOP - time.time()) / 60


def next_jobs(state, log):
    q = [json.loads(l) for l in QUEUE.read_text().splitlines() if l.strip()]
    qids = {j['id'] for j in q}
    # ---------------- S1 screening queue is static (written by hand); S1 results -> S2
    s1_arms = ('T2', 'T3', 'T2b', 'T3u')
    if not all(any(j == f'S1_{a}_lofo_{u}_s0' for j in list(state['done']) + list(state['failed']) + list(state['skipped'])) for a in s1_arms for u in FOLDS):
        return None
    scr = {a: screen_row(a, 'S1', state) for a in s1_arms}
    scr = {a: r for a, r in scr.items() if r is not None}
    prom = {a: r for a, r in scr.items() if promising(r)}
    mean_rel = {a: float(np.mean([x['rel_U'] for x in r.values()])) for a, r in scr.items()}
    if not decided('S2'):
        best = min(prom, key=lambda a: mean_rel[a]) if prom else None
        jobs = []
        if best in ('T3', 'T3u') or best is None:
            arms = ['T4a', 'T4b', 'T4'] if best else ['T4']
        elif best == 'T2b':
            arms = ['T2bc']
        else:
            arms = []
        for a in arms:
            for u in FOLDS:
                jobs.append(mk('S2', a, 'lofo', u, 150, eval_n=200))
        add(jobs, 'S2 camera-aware screening', screening=scr, promising=list(prom), mean_rel_U=mean_rel, best=best)
        return None
    # ---------------- S2 -> S3
    s2_arms = [a for a in ('T4a', 'T4b', 'T4', 'T2bc') if all(finished(state, f'S2_{a}_lofo_{u}_s0') for u in FOLDS)]
    pending_s2 = [j for j in qids if j.startswith('S2_') and j not in state['done'] and j not in state['failed'] and j not in state['skipped']]
    if pending_s2:
        return None
    if not decided('S3'):
        s2 = {a: screen_row(a, 'S2', state) for a in s2_arms}
        cand = dict(scr)
        cand.update({a: r for a, r in s2.items() if r})
        prom_all = {a: r for a, r in cand.items() if promising(r)}
        mean_all = {a: float(np.mean([x['rel_U'] for x in r.values()])) for a, r in cand.items()}
        rem = remaining_min()
        if not prom_all:
            # scaling check: does more training change the verdict? (T2 cheap, T3 once)
            SEC['T3o'] = 6.5; SEC['T2o'] = 2.8
            jobs = [mk('S4', 'T3o', 'lofo', 'arkit_ipad', 600, monitor_every=100, eval_n=200)]      # best-behaved architecture (see Addendum 4)
            add(jobs, 'S3 skipped: no promising candidate; scaling check only', candidates=cand, remaining_min=rem)
            return None
        best = min(prom_all, key=lambda a: mean_all[a])
        # largest step budget in {600,450,300,200} fitting 5 LOFO folds + 1 in-dist inside (remaining - 150 min reserve for S4/S5/analysis/report)
        steps = 200
        for s in (600, 450, 300, 200):
            tot = sum(est(best, s, 700) for _ in ALL5) + est(best, s, 910)
            if tot <= rem - 150:
                steps = s; break
        jobs = [mk('S3', best, 'lofo', u, steps, monitor_every=100, eval_views=700, fullmap=12) for u in ALL5] + [mk('S3', best, 'indist', 'all', steps, monitor_every=100, eval_views=910, fullmap=12)]
        add(jobs, 'S3 LOFO-5 + in-distribution', best=best, steps=steps, mean_rel_U_two_folds=mean_all, promising=list(prom_all), remaining_min=rem)
        return None
    return None if remaining_min() > 30 else 'COMPLETE'
