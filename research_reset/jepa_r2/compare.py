"""Table of finished runs on one split, with paired differences against a reference run.

  python -m research_reset.jepa_r2.compare --split dev --ref plain__scarce__s0 --match __scarce__
The difference is 100 x ln(absrel_run / absrel_ref) on group means (negative = better), with a 90 % interval from resampling groups
(places); one seed per run unless named otherwise, so it does not cover training randomness."""
from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import random

from research_reset.jepa_r2 import config


def load(path, metric):
    """-> (set of (group, id), {group: mean})."""
    keys, g = set(), collections.defaultdict(list)
    for r in csv.DictReader(open(path)):
        keys.add((r['group'], r['id']))
        g[r['group']].append(float(r[metric]))
    return keys, {k: sum(v) / len(v) for k, v in g.items()}


def interval(run, ref, draws=4000, seed=0):
    keys = sorted(run)
    rng = random.Random(seed)
    ratio = lambda pick: 100 * math.log(max(sum(run[k] for k in pick), 1e-12) / max(sum(ref[k] for k in pick), 1e-12))
    boot = sorted(ratio([keys[rng.randrange(len(keys))] for _ in keys]) for _ in range(draws))
    return ratio(keys), boot[int(0.05 * draws)], boot[int(0.95 * draws)]


MATCHED = ('protocol', 'labelled', 'steps', 'batch', 'pair_batch', 'encoder', 'data_digest')   # no difference is shown unless these agree


def table(split='dev', ref=None, match='', metric='absrel', across=()):
    runs, broken = {}, []
    for f in sorted((config.CAMPAIGN / 'experiments').glob('*/result.json')):
        r = json.loads(f.read_text())
        if 'arm' not in r:                      # a gate record, not a training run
            continue
        if r.get('status') != 'complete':
            broken.append((f.parent.name, r.get('error', r.get('status'))))
        elif (match in f.parent.name or f.parent.name == ref) and split in r['scores']:
            runs[f.parent.name] = (r, f.parent / f'per_image_{split}.csv')
    if ref is not None and ref not in runs:
        raise ValueError(f'reference run {ref!r} has no complete result for split {split}')
    base = (runs[ref][0], *load(runs[ref][1], metric)) if ref else None
    out = []
    for name, (r, path) in runs.items():
        s = r['scores'][split]
        row = {'run': name, 'protocol': r['protocol'], 'labelled': r['labelled'], **{k: s[k] for k in ('absrel', 'd1', 'size', 'absrel_oracle', 'photos', 'groups')}}
        if base:
            keys, means = load(path, metric)
            differ = [k for k in MATCHED if k not in across and r.get(k) != base[0].get(k)]
            if keys != base[1]:
                differ.append('photos scored')
            if differ:
                row['note'] = 'not comparable with ref: ' + ', '.join(differ)
            else:
                row['vs_ref'], row['lo'], row['hi'] = interval(means, base[2])
                row['gain'] = base[0]['scores'][split]['absrel'] - s['absrel']      # raw AbsRel; PREREG rule 3 needs >= 0.005
        out.append(row)
    return sorted(out, key=lambda x: x['absrel']), broken


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', default='dev')
    ap.add_argument('--ref', default=None)
    ap.add_argument('--match', default='')
    ap.add_argument('--across', action='append', default=[], choices=MATCHED, help='the one setting this table is about')
    a = ap.parse_args(argv)
    rows, broken = table(a.split, a.ref, a.match, across=a.across)
    print(f'split {a.split}; absrel and d1 raw metric, mean over places; U = no camera given, K = camera given; ref {a.ref}')
    for protocol, labelled in sorted({(r['protocol'], r['labelled']) for r in rows}, reverse=True):
        print(f"\nprotocol {protocol}, labels {labelled}\n{'run':38s} {'AbsRel':>7s} {'d1':>6s} {'size':>6s} {'oracle':>7s}  gain     vs ref (100 ln ratio, 90%)")
        for r in rows:
            if (r['protocol'], r['labelled']) == (protocol, labelled):
                diff = f"{r['gain']:+.4f}   {r['vs_ref']:+6.1f} [{r['lo']:+.1f}, {r['hi']:+.1f}]" if 'vs_ref' in r else r.get('note', '')
                print(f"{r['run']:38s} {r['absrel']:7.4f} {r['d1']:6.3f} {r['size']:6.3f} {r['absrel_oracle']:7.4f}  {diff}")
    for name, error in broken:
        print(f'FAILED  {name}: {str(error)[:120]}')
    queue = config.CAMPAIGN / 'manifests' / 'jobs.json'
    if queue.exists():
        done = {f.parent.name for f in (config.CAMPAIGN / 'experiments').glob('*/result.json')}
        missing = [j['name'] for j in json.loads(queue.read_text()) if j['name'] not in done]
        if missing:
            print(f'NOT RUN YET ({len(missing)}): ' + ' '.join(missing))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
