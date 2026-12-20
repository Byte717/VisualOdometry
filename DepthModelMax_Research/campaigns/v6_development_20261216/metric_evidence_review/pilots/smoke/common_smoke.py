"""Shared helpers for the smoke scripts. Every smoke script: plan-only unless --execute; --execute needs authorisation + preflight; results go to runs/smoke_*/; exit status is real."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from ..common import records, units, v6io
from ..launch import preflight as PF


def guard(execute, actions):
    if not execute:
        print('PLAN ONLY (nothing loaded, nothing run). Add --execute after authorisation.')
        return False
    ok, rep = PF.preflight(actions)
    if not ok:
        print(json.dumps(rep, indent=1))
        print('PREFLIGHT FAILED: nothing was run')
        raise SystemExit(2)
    return True


def pick_views(n, families=None):
    rows = units.read_view_table(v6io.CAMPAIGN / 'manifests')
    if families:
        rows = [r for r in rows if r['family'] in families]
    fams = sorted({r['family'] for r in rows})
    out = []
    for i in range(n):                                           # spread over families (deterministic)
        f = fams[i % len(fams)]
        cand = [r for r in rows if r['family'] == f]
        out.append(cand[(i // len(fams)) * max(1, len(cand) // (n + 1)) % len(cand)])
    return out


def report(name, payload):
    run = records.RunDir(f'smoke_{name}_{time.strftime("%Y%m%d_%H%M%S")}')
    run.write_config(kind=f'smoke_{name}')
    (run.path / 'result.json').write_text(json.dumps(payload, indent=1, default=str))
    print(json.dumps(payload, indent=1, default=str))
    return run
