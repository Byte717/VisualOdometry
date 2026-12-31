"""The development verdict of PREREG stage 6: our design against the MoGe-2 copy over paired seeds.

    python -m research_reset.match.remote.verdict --folder CAMPAIGN/rtx4080/experiments \\
        --ours detail12_moge5_blur_all --copy moge_s_blur_all,reference_fit_blur_all --seeds 0,1

    ... --margin-share 0.05          # "matches" means within 5 % of the copy's mean raw, whatever its size
    ... --without ai_008_003,ai_037_008          # also leave out these rooms (their buildings have training rooms)

"beats" needs the room interval, a t-interval over rooms and every seed below zero.
Each seed takes whichever copy readout has the lower development raw AbsRel.  Differences (ours minus copy, camera
guessed) are averaged over seeds photo by photo, then by room or scene; the 95 % interval resamples rooms and scenes
within the real and the rendered set, whose means count equally.  Only reads saved per-photo scores.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy import stats

SPLITS = ('arkit_dev', 'hypersim_dev')
METRICS = ('absrel', 'absrel_si', 'size')
MARGIN = 0.011                                      # 5 % of 0.227, fixed in PREREG


def rows(folder: Path, design: str, seed: int, without: frozenset = frozenset()) -> dict:
    run = folder / (design + ('_s%d' % seed if seed else '') + '__long')
    return {s: {r['id']: r for r in csv.DictReader((run / ('per_image_%s_U.csv' % s)).open()) if r['group'] not in without}
            for s in SPLITS}


def raw(table: dict) -> float:
    return float(np.mean([np.mean([float(r['absrel']) for r in table[s].values()]) for s in SPLITS]))


def t_interval(sets: list) -> tuple:
    """95 % Welch t-interval of the mean of the sets' means, each set counting alike; rooms are the samples."""
    if min(len(x) for x in sets) < 2:
        return float('-inf'), float('inf')
    var = np.array([x.var(ddof=1) / len(x) for x in sets]) / len(sets) ** 2
    mean = float(np.mean([x.mean() for x in sets]))
    if var.sum() == 0:
        return mean, mean
    df = var.sum() ** 2 / sum(v ** 2 / (len(x) - 1) for v, x in zip(var, sets))
    half = float(stats.t.ppf(.975, df) * np.sqrt(var.sum()))
    return mean - half, mean + half


def verdict(folder: Path, ours: str, copies: list, seeds: list, draws: int = 20000, margin_share: float = None,
            without: frozenset = frozenset()) -> dict:
    mine = [rows(folder, ours, k, without) for k in seeds]
    theirs, readouts = [], []
    for k in seeds:
        options = {c: rows(folder, c, k, without) for c in copies}
        best = min(options, key=lambda c: raw(options[c]))
        theirs.append(options[best])
        readouts.append(best)
    out = {'ours': ours, 'seeds': seeds, 'copy_readout_by_seed': readouts,
           'ours_raw_by_seed': [raw(t) for t in mine], 'copy_raw_by_seed': [raw(t) for t in theirs]}
    for metric in METRICS:
        per_room, by_seed_room, per_seed = {}, {}, np.zeros(len(seeds))
        for split in SPLITS:
            ids = sorted(mine[0][split])
            assert all(set(t[split]) == set(ids) for t in mine + theirs), (split, 'runs scored different photos')
            diff = np.array([[float(a[split][i][metric]) - float(b[split][i][metric]) for i in ids] for a, b in zip(mine, theirs)])
            group = [mine[0][split][i]['group'] for i in ids]
            mean = diff.mean(0)                                                                      # over seeds, by photo
            per_room[split] = np.array([mean[[g == name for g in group]].mean() for name in sorted(set(group))])
            by_seed_room[split] = np.array([[d[[g == name for g in group]].mean() for name in sorted(set(group))] for d in diff])
            per_seed += np.array([np.mean([d[[g == name for g in group]].mean() for name in sorted(set(group))]) for d in diff]) / len(SPLITS)
        rng = np.random.default_rng(0)
        boot = [np.mean([rng.choice(per_room[s], len(per_room[s])).mean() for s in SPLITS]) for _ in range(draws)]
        both = []                                           # stage 16: seeds resampled with the rooms, reported beside
        for _ in range(draws):
            pick = rng.integers(0, len(seeds), len(seeds))
            both.append(np.mean([rng.choice(by_seed_room[s][pick].mean(0), len(per_room[s])).mean() for s in SPLITS]))
        low_t, high_t = t_interval([per_room[s] for s in SPLITS])
        out[metric] = {'difference': float(np.mean([per_room[s].mean() for s in SPLITS])),
                       'low': float(np.percentile(boot, 2.5)), 'high': float(np.percentile(boot, 97.5)),
                       't_low': low_t, 't_high': high_t,
                       'low_seeds': float(np.percentile(both, 2.5)), 'high_seeds': float(np.percentile(both, 97.5)),
                       'by_seed': [float(x) for x in per_seed]}
    a = out['absrel']
    margin = MARGIN if margin_share is None else margin_share * float(np.mean(out['copy_raw_by_seed']))
    out['margin'], out['left_out'] = margin, sorted(without)
    if a['high'] < 0 and a['t_high'] < 0 and max(a['by_seed']) < 0:                 # t-interval: added in stage 16
        out['verdict'] = 'beats'
    elif a['high'] < margin and max(a['by_seed']) < margin:
        out['verdict'] = 'matches'
    elif a['low'] > 0:
        out['verdict'] = 'behind'
    else:
        out['verdict'] = 'level, not proven within 5 %'
    out['seeds_enough'] = len(seeds) >= 2                        # one seed is a screen, not a result
    return out


def main(argc: int, *argv: str) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--folder', required=True)
    ap.add_argument('--ours', required=True)
    ap.add_argument('--copy', required=True, help='the copy readouts, comma separated')
    ap.add_argument('--seeds', default='0,1')
    ap.add_argument('--out', default=None)
    ap.add_argument('--margin-share', type=float, default=None)
    ap.add_argument('--without', default='', help='room or scene names to leave out, comma separated')
    a = ap.parse_args(argv[1:])
    result = verdict(Path(a.folder), a.ours, a.copy.split(','), [int(s) for s in a.seeds.split(',')],
                     margin_share=a.margin_share, without=frozenset(filter(None, a.without.split(','))))
    text = json.dumps(result, indent=1)
    if a.out:
        Path(a.out).write_text(text + '\n')
    print(text)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
