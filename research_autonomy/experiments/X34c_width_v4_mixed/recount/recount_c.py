"""Blind recount of X34c, written from RULES.md section 4 only."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

SETS = ['NYUv2', 'ETH3D', 'iBims-1', 'DDAD', 'HAMMER', 'DIODE']
ARMS = ['full', 'W-F+v4']


def main(argc: int, *argv: str) -> int:
    root = Path(__file__).resolve().parent.parent
    sample = json.loads((root / 'sample_b.json').read_text())['test']
    done_path = root / 'results/main1/done.json'
    done = json.loads(done_path.read_text())
    rec = {}
    for line in (root / 'results/main1/records.jsonl').read_text().splitlines():
        if not line.strip():
            continue
        x = json.loads(line)
        key = (x['arm'], x['set'], x['id'])
        assert key not in rec, f'duplicate record {key}'
        rec[key] = x
    want = {(s, p['id']): str(p['place']) for s in SETS for p in sample[s]}
    assert all(k[0] in ARMS and (k[1], k[2]) in want for k in rec), 'record outside sample'
    assert all(str(x['place']) == want[(x['set'], x['id'])] for x in rec.values()), 'place mismatch'
    present = [k for k in want if all((a, *k) in rec for a in ARMS)]
    excluded = [k for k in present if rec[('full', *k)]['K_n'] == 0]
    used = [k for k in present if k not in set(excluded)]
    print(f'records {len(rec)}; photos with both arms {len(present)}; excluded (full K_n==0): {excluded}')

    reasons = []
    for s in SETS:
        n = sum(k[0] == s for k in present)
        print(f'coverage {s}: {n}/{len(sample[s])}')
        if n < 0.5 * len(sample[s]):
            reasons.append(f'{s} under half')
    for a in ARMS:
        if not any(k[0] == a for k in rec):
            reasons.append(f'{a} missing')
    for m in ('K_absrel', 'U_absrel'):
        bad = [(a, *k) for a in ARMS for k in used
               if rec[(a, *k)][m] is None or not np.isfinite(rec[(a, *k)][m])]
        print(f'non-finite {m}: {len(bad)} {bad[:5]}')
        if bad:
            reasons.append(f'non-finite {m}')
    if not done.get('completed') or not done.get('evaluated'):
        reasons.append('job stopped before evaluation')
    gates = {a: done[a]['gate'] for a in ('F', 'W-F+v4')}
    print(f"gates: {gates}; completed {done.get('completed')}; evaluated {done.get('evaluated')}; "
          f"stopped_by_time {done.get('stopped_by_time')}; per_set_total {done.get('per_set_total')}")

    for m in ('K_absrel', 'U_absrel'):
        rng = np.random.default_rng(20261226)
        point, boot = {}, {}
        for s in SETS:
            groups = defaultdict(list)
            for k in used:
                if k[0] == s:
                    groups[want[k]].append(k)
            places = sorted(groups)
            n = len(places)
            means = {a: np.array([np.mean([rec[(a, *k)][m] for k in groups[p]]) for p in places]) for a in ARMS}
            point[s] = means['W-F+v4'].mean() / means['full'].mean()
            w = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(10000)]).astype(float)
            boot[s] = (w @ means['W-F+v4'] / w.sum(1)) / (w @ means['full'] / w.sum(1))
            lo, hi = np.percentile(boot[s], [2.5, 97.5])
            print(f"{m} {s}: places {n}, full {means['full'].mean():.6f}, W-F+v4 {means['W-F+v4'].mean():.6f}, "
                  f"r_s {point[s]:.6f} [{lo:.6f}, {hi:.6f}]")
        r = float(np.mean([point[s] for s in SETS]))
        lo, hi = np.percentile(np.mean([boot[s] for s in SETS], axis=0), [2.5, 97.5])
        if not all(gates.values()):
            verdict = 'NOT READ: RECIPE HARMS'
        elif reasons:
            verdict = f'NOT DECIDED ({"; ".join(reasons)})'
        elif r <= 1.05 and hi <= 1.10 and max(point.values()) <= 1.20:
            verdict = 'LITTLE LOSS'
        elif lo > 1.10:
            verdict = 'KILL'
        else:
            verdict = 'NOT SHOWN'
        role = 'primary' if m == 'K_absrel' else 'secondary, description only'
        print(f'{m} ({role}): r {r:.6f} [{lo:.6f}, {hi:.6f}]; mark applied: {verdict}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
