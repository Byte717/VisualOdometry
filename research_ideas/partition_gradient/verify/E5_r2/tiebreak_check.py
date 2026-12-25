"""Reviewer round 2 (E5), reviewer-exploratory sensitivity check, not a builder arm.

Planted realloc_path: the LR tuning table is an exact tie in correct counts (7296 / 9000 at LR 0.01 and 0.03),
and the documented rule says ties go to the smaller LR. Float32 averaging made 0.03 larger by 2e-8, so the
builder ran 0.03. This runs realloc_path at LR 0.01 (the documented tie-break) on final seeds 0-9 with the
verified copy's unchanged train() (verify/E5_r2/e5_training_verify.py; its rows reproduce the builder's exactly),
reads test once per seed for this configuration, and recomputes the exploratory comparisons that use realloc_path.

Usage: tiebreak_check.py run | report
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), 'code'))
sys.path.insert(0, HERE)
import common as C  # noqa: E402
import e5_training_verify as V  # noqa: E402

NAME = 'verify_E5_r2_tiebreak'
BUILDER = 'f68c8411cf2bff3e'


def run():
    rec = C.Recorder(NAME, V.CODE_PATHS + [os.path.abspath(__file__)])
    for s in range(10):
        r = V.train('planted', 'realloc_path', s, 0.01, 3000, None, read_test=True)
        rec.write(kind='reviewer_sensitivity', task='planted', arm='realloc_path', seed=s, lr=0.01, steps=3000, **r)
        print(f'planted realloc_path lr 0.01 seed {s} val {r["val_acc"]:.4f} test {r["test_acc"]:.4f} ({r["sec"]}s)', flush=True)
    return 0


def report():
    mine = {r['seed']: r for r in C.read_jsonl(NAME) if r.get('kind') == 'reviewer_sensitivity'}
    B = {}
    for r in C.read_jsonl('e5_training'):
        if r.get('kind') == 'final' and r.get('code') == BUILDER and r['task'] == 'planted':
            B.setdefault(r['arm'], {})[r['seed']] = r
    S = sorted(mine)

    def ci(a, b):
        c = C.paired_ci([100 * (a[s]['test_acc'] - b[s]['test_acc']) for s in S])
        v = 'WORKS' if c['mean'] >= 0.5 and c['lo'] > 0 else ('FAILS' if c['hi'] < 0.5 else 'UNCLEAR')
        return f"{c['mean']:+.2f} [{c['lo']:+.2f}, {c['hi']:+.2f}] {c['wins']}/{c['losses']} {v}"
    print(f'seeds {S}; mean test lr0.01 {100 * sum(mine[s]["test_acc"] for s in S) / len(S):.2f} '
          f'vs builder lr0.03 {100 * sum(B["realloc_path"][s]["test_acc"] for s in S) / len(S):.2f}')
    for label, a in (('lr 0.01 (documented tie-break)', mine), ('lr 0.03 (as run)', B['realloc_path'])):
        print(f'{label}: vs plain_tmg {ci(a, B["plain_tmg"])}; vs plain_full {ci(a, B["plain_full"])}; '
              f'minus realloc_inv_path {ci(a, B["realloc_inv_path"])}; vs realloc_rand {ci(a, B["realloc_rand"])}; '
              f'minus realloc {ci(a, B["realloc"])}')
        mv = sum(a[s]['moves'][0]['src'] == B['realloc'][s]['moves'][0]['src'] and
                 a[s]['moves'][0]['dst'] == B['realloc'][s]['moves'][0]['dst'] for s in S)
        print(f'   first move equal to chord realloc in {mv}/10 seeds (note: different LR means a different trajectory)')
    return 0


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    if argc >= 2 and argv[1] == 'run':
        return run()
    if argc >= 2 and argv[1] == 'report':
        return report()
    print(__doc__)
    return 1


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
