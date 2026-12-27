"""Bit-identity of harness rows (VOD-PREREG Amendment 26 section 5 merge checks; G27b; Amendment 24 comparator).

usage: python rows_eq.py [--ignore-model] [--json OUT] NEW_ROW REF_ROW [NEW_ROW REF_ROW ...]

Each argument is a row folder holding per_image.csv (teacher_eval format). For every (NEW, REF) pair:
  - the header (column names and order) must be equal;
  - the line count and the (id, mode) key sequence must be equal;
  - every SCORED column must be equal as text (bit-identical floats print identically; 'nan' == 'nan'). Scored = every
    column except the five volatile ones: forward_s, readout_s, rss_max, mps_current_peak, mps_driver_peak.
    --ignore-model also drops 'model' (the row label: needed when the label differs by construction, e.g. G27b compares
    VOD-E027_...@u0000 with VOD-E022_b1_...@u0000; recorded in the output).
  - For any differing cell the numeric |diff| is reported (max per column), non-numeric mismatches are counted.
  - identity.json student_sha256 (heal / headfit reads) or harness_row.json identity.backbone_sha256 (harness eval rows)
    are printed side by side when present (informational: the per-image comparison decides).
Exit 0 iff every pair is identical; 1 otherwise; 2 on a usage or file error. Read-only.
"""
import csv
import json
import math
import sys  # noqa: F401  (main template)
from pathlib import Path

VOLATILE = ('forward_s', 'readout_s', 'rss_max', 'mps_current_peak', 'mps_driver_peak')


def _rows(d: Path):
    with (d / 'per_image.csv').open(newline='') as fh:
        r = csv.reader(fh)
        header = next(r)
        return header, [line for line in r]


def _backbone(d: Path):
    out = {}
    p = d / 'identity.json'
    if p.is_file():
        j = json.loads(p.read_text())
        out['student_sha256'] = j.get('student_sha256')
    p = d / 'harness_row.json'
    if p.is_file():
        j = json.loads(p.read_text())
        out['backbone_sha256'] = (j.get('identity') or {}).get('backbone_sha256')
    return out


def compare(new: Path, ref: Path, ignore_model: bool) -> dict:
    hn, rn = _rows(new)
    hr, rr = _rows(ref)
    res = dict(new=str(new), ref=str(ref), ignore_model=ignore_model, header_equal=hn == hr, n_new=len(rn),
               n_ref=len(rr), backbone_new=_backbone(new), backbone_ref=_backbone(ref))
    if hn != hr or len(rn) != len(rr):
        res.update(identical=False, reason='header or line count differs',
                   only_new=sorted(set(hn) - set(hr)), only_ref=sorted(set(hr) - set(hn)))
        return res
    skip = set(VOLATILE) | ({'model'} if ignore_model else set())
    cols = [i for i, c in enumerate(hn) if c not in skip]
    ki, km = hn.index('id'), hn.index('mode')
    keys_equal = [(a[ki], a[km]) for a in rn] == [(b[ki], b[km]) for b in rr]
    maxdiff, nonnum, ncells = {}, {}, 0
    for a, b in zip(rn, rr):
        for i in cols:
            if a[i] == b[i]:
                continue
            ncells += 1
            c = hn[i]
            try:
                x, y = float(a[i]), float(b[i])
                d = abs(x - y) if not (math.isnan(x) and math.isnan(y)) else 0.0
                if math.isnan(d):
                    raise ValueError
                maxdiff[c] = max(maxdiff.get(c, 0.0), d)
            except ValueError:
                nonnum[c] = nonnum.get(c, 0) + 1
    res.update(keys_equal=keys_equal, scored_columns=len(cols), skipped=sorted(skip), differing_cells=ncells,
               max_abs_diff=maxdiff, nonnumeric_mismatch=nonnum,
               identical=keys_equal and ncells == 0)
    return res


def main(argc: int, *argv: str) -> int:
    args = list(argv[1:])
    ignore_model = '--ignore-model' in args
    args = [a for a in args if a != '--ignore-model']
    out = None
    if '--json' in args:
        i = args.index('--json')
        out = Path(args[i + 1])
        del args[i:i + 2]
    if not args or len(args) % 2:
        print(__doc__)
        return 2
    try:
        res = [compare(Path(args[i]), Path(args[i + 1]), ignore_model) for i in range(0, len(args), 2)]
    except (OSError, StopIteration, ValueError) as e:
        print(f'rows_eq: {type(e).__name__}: {e}')
        return 2
    for r in res:
        print(('IDENTICAL ' if r['identical'] else 'DIFFERENT ') + f"{r['new']}  vs  {r['ref']}  "
              f"(lines {r['n_new']}/{r['n_ref']}, scored cols {r.get('scored_columns')}, differing cells "
              f"{r.get('differing_cells')}, max|diff| {r.get('max_abs_diff')}, nonnumeric {r.get('nonnumeric_mismatch')}"
              f"{', model ignored' if r['ignore_model'] else ''}; backbone {r['backbone_new']} / {r['backbone_ref']})")
    doc = dict(all_identical=all(r['identical'] for r in res), volatile=list(VOLATILE), pairs=res)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(doc, indent=1))
    print('ALL IDENTICAL' if doc['all_identical'] else 'NOT ALL IDENTICAL')
    return 0 if doc['all_identical'] else 1


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
