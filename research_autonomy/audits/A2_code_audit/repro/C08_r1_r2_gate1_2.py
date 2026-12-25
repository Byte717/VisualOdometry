"""C08_r1_r2_gate1 candidate 2: the 'plain average of five models' on the seven benchmarks (PAPER_DRAFT.md 5.1 line 152, S2 line 463)
is the mean of the five models' per-photo errors e (experiments/R1/r10_dimed.py:118, P['equal5'] = E[:, DISTINCT].mean(1)), not the
size error of a per-pixel average of their log-depth maps (the 'equal weights on log depth' of the four-model average, code/arms.py).
On the seven sets only per-photo errors are published, so the map version cannot be computed there. This script measures the analogue on
the only stored data that have both: the three Gate 1 sets (experiments/R2/gate1_records), where 'ensemble/<U|K>' is the per-pixel log
average of the four members and the mean of the four members' e is the per-photo version.
(a) original: gain of the map average over MetricAnything with code/paper_numbers.gain (seed 20261223, places redrawn), as in PN part 2;
(b) the same with the per-photo mean of e in place of the map average (same draws).
usage: py.sh C08_r1_r2_gate1_2.py"""
import sys

import numpy as np

RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path.insert(0, f'{RA}/code')
import paper_numbers as P  # noqa: E402

MODELS = [P.MA, P.FG, P.UD, P.UK, 'ensemble']


def main(argc: int, *argv: str) -> int:
    np.seterr(all='ignore')
    for arm in 'UK':
        T = {s: v for s, v in P.table(None, arm, MODELS, False).items() if v}
        T = {s: [np.c_[p, p[:, :4].mean(1)] for p in G] for s, G in T.items()}      # column 5: mean of the four members' e
        print({'U': 'unknown camera', 'K': 'true camera'}[arm])
        for s, G in T.items():
            X = np.concatenate(G); print(f'  {s}: photos {len(X)}, places {len(G)}; mean |e| (photos equal) map average {np.abs(X[:, 4]).mean():.4f}, mean of e {np.abs(X[:, 5]).mean():.4f}; '
                                         f'max |difference| per photo {np.abs(X[:, 4]-X[:, 5]).max():.4f}')
        a = P.gain(T, 4, 0, np.random.default_rng(20261223)); b = P.gain(T, 5, 0, np.random.default_rng(20261223))
        print(f'  (a) map average over MetricAnything: {P.ci(a)}   (b) mean of e over MetricAnything: {P.ci(b)}   difference of points {a[0]-b[0]:+.2f}')
    print('stored PN part 2: unknown camera, average over MetricAnything 16.5 [5.0, 27.4]; true camera 22.7 [17.3, 28.5] (other draw order)')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
