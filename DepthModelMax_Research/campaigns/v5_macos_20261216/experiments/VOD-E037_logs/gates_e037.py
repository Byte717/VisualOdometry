"""VOD-E037 gates G37a and G37c (Amendment 37 section 6), from written files only.

Usage: python -B gates_e037.py log OUT.json NEW_EXP REF_EXP       train_log rows 1-3, relative difference <= 1e-6
       python -B gates_e037.py weights OUT.json NEW_EXP REF_EXP   weights.json values equal
Exit 0 pass, 1 fail, 2 unreadable. OUT.json is replaced.
"""
import csv
import json
import math
import sys
from pathlib import Path

COLUMNS = ('loss', 'points', 'mask', 'scale', 'normal', 'grad_norm')
EXACT = ('update', 'samples', 'frames', 'lr')
TOL = 1e-6
WEIGHT_KEYS = ('mode', 'weights', 'rule', 'ratio', 'applied', 'terms_u0', 'present', 'reference_samples',
               'reference_frames', 'loss_version', 'ratio_limit')       # not time, seconds, config_sha256


def rel(a: float, b: float) -> float:
    if a == b:
        return 0.0
    d = abs(a - b) / max(abs(a), abs(b))
    return d if math.isfinite(d) else math.inf


def compare_logs(new: Path, ref: Path, rows: int = 3) -> dict:
    def read(p):
        with open(Path(p) / 'train_log.csv', newline='') as fh:
            return list(csv.DictReader(fh))[:rows]
    a, b = read(new), read(ref)
    if len(a) < rows or len(b) < rows:
        return dict(passed=False, reason=f'{len(a)} and {len(b)} rows, {rows} needed')
    diffs = [{c: rel(float(x[c]), float(y[c])) for c in COLUMNS} for x, y in zip(a, b)]
    exact = [c for c in EXACT if any(x[c] != y[c] for x, y in zip(a, b))]
    worst = max(max(d.values()) for d in diffs)
    return dict(passed=not exact and worst <= TOL, bit_identical=not exact and worst == 0.0, tolerance=TOL,
                max_relative_difference=worst, rows=diffs, exact_columns_differing=exact)


def compare_weights(new: Path, ref: Path) -> dict:
    a, b = (json.loads((Path(p) / 'weights.json').read_text()) for p in (new, ref))
    diff = [k for k in WEIGHT_KEYS if k not in a or k not in b or a[k] != b[k]]
    return dict(passed=not diff, differing=diff, compared=list(WEIGHT_KEYS))


def main(argc: int, *argv: str) -> int:
    if argc != 5 or argv[1] not in ('log', 'weights'):
        print(__doc__)
        return 2
    try:
        res = (compare_logs if argv[1] == 'log' else compare_weights)(Path(argv[3]), Path(argv[4]))
    except (OSError, ValueError, KeyError) as e:
        print(f'{type(e).__name__}: {e}')
        return 2
    res.update(new=argv[3], ref=argv[4])
    Path(argv[2]).write_text(json.dumps(res, indent=1))
    print(('PASS ' if res['passed'] else 'FAIL ') + json.dumps({k: v for k, v in res.items() if k != 'rows'}))
    return 0 if res['passed'] else 1


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
