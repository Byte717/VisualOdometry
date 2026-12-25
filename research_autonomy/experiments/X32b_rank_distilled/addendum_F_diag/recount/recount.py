"""Blind recount of the X32b addendum F-only diagnosis, from RULES §2-3 and diag.jsonl only."""
import json
import math
import os

TAU = 1e-3
ORDER = ['i', 'ii', 'iii', 'iv']
# RULES §2 table: (trains residual, trains small tensors, lr_res, lr_old, eps, amp)
TABLE = {
    'i': (True, False, 3e-4, None, 1e-8, True),
    'ii': (False, True, None, 3e-5, 1e-8, True),
    'iii': (True, True, 3e-5, 3e-5, 1e-8, True),
    'iv': (True, True, 3e-4, 3e-5, 1e-4, True),
}


def close(a, b):
    return a is not None and b is not None and abs(a - b) <= 1e-12 + 1e-9 * abs(b)


def check_cfg(v, cfg, expect):
    new, old, lr_new, lr_old, eps, amp = expect
    errs = []
    if cfg.get('new') != new: errs.append('new')
    if cfg.get('old') != old: errs.append('old')
    if new and not close(cfg.get('lr_new'), lr_new): errs.append('lr_new')
    if old and not close(cfg.get('lr_old'), lr_old): errs.append('lr_old')
    if not close(cfg.get('eps'), eps): errs.append('eps')
    if cfg.get('amp') != amp: errs.append('amp')
    return errs


def main(argc: int, *argv: str) -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, '..', 'results', 'diag1', 'diag.jsonl')
    rows = {}
    for line in open(path):
        if line.strip():
            d = json.loads(line)
            rows[d['variant']] = d
    print('variants in file:', list(rows))
    passes = {}
    for v in ORDER:
        d = rows.get(v)
        if d is None or 'not_run' in d:
            print(f'({v}) NOT RUN', (d or {}).get('not_run'))
            passes[v] = None
            continue
        errs = check_cfg(v, d['cfg'], TABLE[v])
        p = d.get('probe50')
        ok = p is not None and isinstance(p, (int, float)) and math.isfinite(p) and p <= TAU
        stored = d.get('gate')
        sanity = []
        if d.get('steps_run') != 50: sanity.append(f"steps_run={d.get('steps_run')}")
        if d.get('skipped', 0) != 0: sanity.append(f"skipped={d['skipped']}")
        if d.get('nonfinite', 0) != 0: sanity.append(f"nonfinite={d['nonfinite']}")
        if d.get('frozen_unchanged') is not True: sanity.append('frozen changed')
        nz = d.get('nonzero_grads_step1', {})
        if not TABLE[v][0] and (nz.get('B', 0) or d.get('residual_fro', 0) != 0): sanity.append('residual moved while frozen')
        if not TABLE[v][1] and (nz.get('old', 0) or d.get('old_rel_change', 0) != 0): sanity.append('small tensors moved while frozen')
        print(f'({v}) probe50={p:.6g} pass={ok} stored_gate={stored} agree={stored == ok if stored is not None else "n/a"} '
              f'settings={"OK" if not errs else "MISMATCH " + ",".join(errs)} '
              f'sanity={"OK" if not sanity else ";".join(sanity)} n_frozen={d.get("n_frozen")}')
        passes[v] = ok
    ran = [v for v in ORDER if passes[v] is not None]
    best = None
    for v in ran:
        p = rows[v]['probe50']
        if math.isfinite(p) and (best is None or p < rows[best]['probe50']):
            best = v
    print('best of (i)-(iv) for (v):', best, f"probe50={rows[best]['probe50']:.6g}" if best else '')
    for v in ('v1', 'v'):
        d = rows.get(v)
        if d is None:
            print(f'({v}) no line in diag.jsonl')
        else:
            exp = TABLE[best] if best else None
            cfgok = exp is not None and not check_cfg(v, d['cfg'], exp[:5] + (False,))
            print(f'({v}) ' + (f"NOT RUN ({d['not_run']})" if 'not_run' in d else 'ran')
                  + f'; cfg matches best={best} in fp32: {cfgok}')
    decision = None
    for v in ORDER:
        if passes[v] is None:
            decision = 'NOT DECIDED (' + v + ' did not run before any pass)'
            break
        if passes[v]:
            decision = f'v4 = ({v})'
            break
    if decision is None:
        decision = '"no do-no-harm recipe found at batch 1 within this budget"'
    print('(v) cannot be v4 (V_CAN_BE_V4 = False).')
    print('DECISION:', decision)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
