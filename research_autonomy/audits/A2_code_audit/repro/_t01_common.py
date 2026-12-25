"""T01 shared helpers: load PA1's unit list and extraction read-only, tally the six printed numbers of paper 5.6."""
import json
import os
import sys

sys.dont_write_bytecode = True  # never write a .pyc into power_audit/
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', '..'))
PA = os.path.join(ROOT, 'reasonedIdeas', 'other_directions_checks', 'power_audit')
RA = os.path.join(ROOT, 'research_autonomy')
sys.path.insert(0, PA)
from classify import cond_class, unit_class  # noqa: E402  (PA1's own, unchanged)


def load():
    meta = json.load(open(os.path.join(PA, 'units.json')))
    ext = {u['id']: u for b in json.load(open(os.path.join(PA, 'extraction.json'))) for u in b['units']}
    ids = [u['id'] for u in meta['kill_units']]
    gate = {u['id'] for u in meta['kill_units'] if u['gate_stop']}
    return ext, ids, gate


def tally(U: dict) -> str:
    """Same arithmetic as classify.py main(): proxy-limited = flagged and informative/borderline."""
    n = len(U)
    cls = {i: unit_class(u) for i, u in U.items()}
    cnt = {k: sum(c == k for c in cls.values()) for k in ('informative', 'borderline', 'unreadable', 'inconsistent')}
    inf = cnt['informative']
    stand = sum(cls[i] == 'informative' and bool(U[i].get('proxy_flags')) for i in U)
    return (f"N637 n={n}; N638 {inf}; {cnt['borderline']}; {cnt['unreadable']} (inconsistent {cnt['inconsistent']}); "
            f"N650 {100 * inf / n:.1f}% -> prints {round(100 * inf / n)}% -> {'PASS' if inf / n >= .8 else 'KILL'}; "
            f"N639 stand-in {stand}; N651 not stand-in {inf - stand}; 'other' {n - inf}")


def line(path: str, a: int, b: int = None, width: int = 220) -> None:
    rows = open(os.path.join(ROOT, path)).read().split('\n')
    for k in range(a, (b or a) + 1):
        print(f'    {path}:{k}: {rows[k - 1][:width]}')
