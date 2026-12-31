"""Read the VOD-E027 hypotheses (VOD-PREREG Amendment 26 section 6) from a `harness analyze --h17 A@u0250,B@u0250
--h17-early u0000 --h17-zero u0100` record and, optionally, a teacherdist record of A's own rows. Read-only.

usage: python read_h27.py <analysis dir> <A label base> <B label base> [<teacherdist dir>] [--ni 2.0]
  H27a  lp(A@u0250) - lp(B@u0250), U raw_absrel: supported iff UB < 0; refuted iff LB > 0 (else inconclusive)
  H27b  lp(A@u0250) - lp(A@u0000), U raw_absrel: supported iff UB < 0 (refuted iff LB > 0)
  H27c  the same in K raw_absrel
  descriptive: Kc raw, U oracle for both pairs; A levels vs vitl at u0 / u100 / u250 (U raw)
  falsifier (with the teacherdist dir): H27a point >= 0 AND teacherdist abs:dlms (A@u0250 - A@u0000) LB > 0
  --ni D: E027w reading instead: non-inferiority lp(A@u0250) - lp(B@u0250) UB <= +D lp in U and in K
lp = 100 x the pooled family-equal paired log ratio (comparisons.csv point / lb95 / ub95 x 100). The analysis' own
'registered' flag is printed; with --allow-mixed-code it is false, and the reads count as registered only if the
Amendment 24 control-equality gate (ctrl_eq.py) passed and was recorded first.
"""
import csv
import json
import sys  # noqa: F401  (main template)
from pathlib import Path


def _comp(d: Path) -> dict:
    out = {}
    for r in csv.DictReader((d / 'comparisons.csv').open()):
        out[(r['subject'], r['ref'], r['mode'], r['metric'])] = r
    return out


def _lp(r):
    if r is None or r.get('status') != 'ok':
        return None
    return {k: 100.0 * float(r[k]) for k in ('point', 'lb95', 'ub95')}


def _pair(c, a, b, mode, metric):
    """lp of a - b; a stored (b, a) row is negated with its bounds swapped (paired log ratios are antisymmetric)."""
    x = _lp(c.get((a, b, mode, metric)))
    if x is not None or c.get((b, a, mode, metric)) is None:
        return x
    y = _lp(c.get((b, a, mode, metric)))
    return None if y is None else dict(point=-y['point'], lb95=-y['ub95'], ub95=-y['lb95'], negated_from=f'{b} - {a}')


def _verdict(x):
    if x is None:
        return 'not_estimable'
    return 'supported' if x['ub95'] < 0 else 'refuted' if x['lb95'] > 0 else 'inconclusive'


def main(argc: int, *argv: str) -> int:
    args = list(argv[1:])
    ni = None
    if '--ni' in args:
        i = args.index('--ni')
        ni = float(args[i + 1])
        del args[i:i + 2]
    d, A, B = Path(args[0]), args[1], args[2]
    td = Path(args[3]) if len(args) > 3 else None
    c = _comp(d)
    s = json.loads((d / 'summary.json').read_text())
    res = s.get('result') or {}
    settings = res.get('settings') or {}
    a250, b250, a0 = f'{A}@u0250', f'{B}@u0250', f'{A}@u0000'
    out = dict(analysis=str(d), registered_flag=settings.get('registered', res.get('registered')),
               status=s.get('status'))
    pair_ab = {m: _pair(c, a250, b250, m, 'raw_absrel') for m in ('U', 'K', 'Kc')}
    pair_aa = {m: _pair(c, a250, a0, m, 'raw_absrel') for m in ('U', 'K', 'Kc')}
    if ni is None:
        out['H27a'] = dict(read=pair_ab['U'], verdict=_verdict(pair_ab['U']))
        out['H27b'] = dict(read=pair_aa['U'], verdict=_verdict(pair_aa['U']))
        out['H27c'] = dict(read=pair_aa['K'], verdict=_verdict(pair_aa['K']))
    else:
        out['E027w_noninferiority'] = {m: dict(read=pair_ab[m], margin=ni, verdict=(
            'not_estimable' if pair_ab[m] is None else 'supported' if pair_ab[m]['ub95'] <= ni else 'not_shown'))
            for m in ('U', 'K')}
    out['descriptive'] = dict(
        A_vs_B=dict(Kc=pair_ab['Kc'], U_oracle=_pair(c, a250, b250, 'U', 'oracle_absrel')),
        A_u250_vs_u0=dict(Kc=pair_aa['Kc'], U_oracle=_lp(c.get((a250, a0, 'U', 'oracle_absrel')))),
        A_levels_vs_vitl_U={u: _lp(c.get((f'{A}@{u}', 'vitl', 'U', 'raw_absrel'))) for u in ('u0000', 'u0100',
                                                                                              'u0250')})
    if td is not None:
        tdc = {(r['a'], r['b'], r['metric']): r for r in csv.DictReader((td / 'comparisons.csv').open())}
        dl = tdc.get((a250, a0, 'abs:dlms'))
        dphi = tdc.get((a250, a0, 'abs:dfoc'))
        tds = json.loads((td / 'summary.json').read_text()).get('result') or {}
        out['teacher_distance_change_u250_minus_u0'] = dict(
            abs_dl=None if dl is None else {k: float(dl[k]) for k in ('point_lp', 'lb95_lp', 'ub95_lp')},
            abs_dphi=None if dphi is None else {k: float(dphi[k]) for k in ('point_lp', 'lb95_lp', 'ub95_lp')},
            mechanics_registered=(tds.get('settings') or {}).get('mechanics_registered'))
        if ni is None and dl is not None and out['H27a']['read'] is not None:
            out['falsifier'] = dict(rule='H27a point >= 0 and abs:dlms (u250 - u0) LB > 0',
                                    fires=out['H27a']['read']['point'] >= 0 and float(dl['lb95_lp']) > 0)
            out['use_condition_dl_ub_le_0'] = float(dl['ub95_lp']) <= 0
    print(json.dumps(out, indent=1))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
