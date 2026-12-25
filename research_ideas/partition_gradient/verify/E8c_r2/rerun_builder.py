"""E8c review round 2: rerun the builder's own code paths from scratch and compare every row with the records.

  nets   : e8c_run.net_rows for the given (task, decay, seed) nets  -> rerun_builder_nets.jsonl
  nulls  : e8c_nulls.one_net for the given nets                     -> rerun_builder_nulls.jsonl
  curve  : e8c_run.net_rows(collect_curve=True), digits10 wd0.03     -> rerun_builder_curve.jsonl
Rows are written only to this folder (own append-only writer, flushed per line). Then every rerun row is compared
field by field with the builder's row of the same key (timing fields and the timestamp excluded).

Usage (from this folder): rerun_builder.py <nets|nulls|curve|compare> [stratified|all]
"""
import json
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
PG = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(PG, 'code'))
import common as C  # noqa: E402
import e8c_run as E  # noqa: E402
import e8c_nulls as N  # noqa: E402
from e6c_kfac import picked_recipes  # noqa: E402

TIMING = {'t', 'train_s', 'final_s', 'total_s'}


class Writer:
    def __init__(self, name, code):
        self.path = os.path.join(HERE, name + '.jsonl')
        self.code = code
        self.f = open(self.path, 'a', buffering=1)

    def write(self, **row):
        row.setdefault('code', self.code)
        row.setdefault('t', time.strftime('%Y-%m-%dT%H:%M:%S'))
        self.f.write(json.dumps(row) + '\n')
        self.f.flush()
        os.fsync(self.f.fileno())


def jobs(which):
    out = []
    for t in E.TASKS:
        for d in E.DECAY_IDS:
            seeds = list(range(10)) if which == 'all' else (
                list(range(10)) if (t, d) in (('digits10', 'wd0.03'), ('planted', 'wd0.03')) else [3, 7])
            out += [(t, d, s) for s in seeds]
    return out


def done(path, kind='net'):
    s = set()
    if os.path.exists(path):
        for l in open(path):
            if l.strip():
                r = json.loads(l)
                if r.get('kind') == kind:
                    s.add((r['task'], r['decay_id'], r['seed']))
    return s


def cmd_nets(which):
    w = Writer('rerun_builder_nets', C.code_identity(*E.CODE_PATHS))
    old = E.e8a_nets()
    dn = done(w.path)
    n_err = 0
    for t, d, s in jobs(which):
        if (t, d, s) in dn:
            continue
        eta, T, _ = picked_recipes()[t]
        lam, a_T = E.grid(t)[d]
        try:
            rows, _ = E.net_rows(t, d, lam, eta, T, a_T, s, C.TASKS[t](s), old.get((t, d, s)))
        except Exception as e:
            n_err += 1
            w.write(kind='net', task=t, decay_id=d, seed=s, error=repr(e), tb=traceback.format_exc())
            continue
        for r in rows:
            w.write(**r)
        print('net', t, d, s, flush=True)
    return n_err


def cmd_nulls(which):
    w = Writer('rerun_builder_nulls', C.code_identity(*N.CODE_PATHS))
    old = E.e8a_nets()
    dn = done(w.path)
    n_err = 0
    js = jobs(which)
    if which != 'all':  # 2 seeds per cell plus seeds 0, 5 of the two primary cells
        js = [j for j in js if j[2] in (3, 7) or (j[:2] in (('digits10', 'wd0.03'), ('planted', 'wd0.03'))
                                                  and j[2] in (0, 5))]
    for t, d, s in js:
        if (t, d, s) in dn:
            continue
        eta, T, _ = picked_recipes()[t]
        lam, a_T = E.grid(t)[d]
        try:
            rows = N.one_net(t, d, lam, eta, T, a_T, s, C.TASKS[t](s), old.get((t, d, s)))
        except Exception as e:
            n_err += 1
            w.write(kind='net', task=t, decay_id=d, seed=s, error=repr(e), tb=traceback.format_exc())
            continue
        for r in rows:
            w.write(**r)
        print('nulls', t, d, s, flush=True)
    return n_err


def cmd_curve():
    w = Writer('rerun_builder_curve', C.code_identity(*E.CODE_PATHS))
    old = E.e8a_nets()
    t, d = 'digits10', 'wd0.03'
    eta, T, _ = picked_recipes()[t]
    lam, a_T = E.grid(t)[d]
    n_err = 0
    for s in (0, 1, 2):
        try:
            rows, curve = E.net_rows(t, d, lam, eta, T, a_T, s, C.TASKS[t](s), old.get((t, d, s)),
                                     collect_curve=True)
        except Exception as e:
            n_err += 1
            w.write(kind='curve_net', seed=s, error=repr(e), tb=traceback.format_exc())
            continue
        for r in curve:
            w.write(**r)
        print('curve', s, len(curve), flush=True)
    return n_err


def rd(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def eq(a, b):
    if isinstance(a, float) and isinstance(b, float):
        return a == b or (a != a and b != b)
    return a == b


def compare_rows(mine, theirs, keyf, label):
    th = {}
    for r in theirs:
        th[keyf(r)] = r
    n, n_bad, fields, worst = 0, 0, 0, 0.0
    bad_examples = []
    for r in mine:
        k = keyf(r)
        if k not in th:
            n_bad += 1
            bad_examples.append(('missing', k))
            continue
        o = th[k]
        n += 1
        ks = (set(r) | set(o)) - TIMING
        diff = [f for f in ks if not eq(r.get(f), o.get(f))]
        fields += len(ks)
        if diff:
            n_bad += 1
            for f in diff:
                a, b = r.get(f), o.get(f)
                if isinstance(a, float) and isinstance(b, float):
                    worst = max(worst, abs(a - b) / max(abs(b), 1e-300))
            if len(bad_examples) < 10:
                bad_examples.append((k, diff[:5]))
    print(f'{label}: rerun rows {len(mine)}, matched by key {n}, rows with any field different {n_bad}, '
          f'fields compared {fields}, worst relative float diff {worst:.3g}')
    for b in bad_examples:
        print('   ', b)
    return n_bad


def cmd_compare():
    res = os.path.join(PG, 'results')
    bad = 0
    p = os.path.join(HERE, 'rerun_builder_nets.jsonl')
    if os.path.exists(p):
        mine = rd(p)
        theirs = rd(os.path.join(res, 'e8c_nets_a.jsonl')) + rd(os.path.join(res, 'e8c_nets_b.jsonl'))

        def kf(r):
            if r['kind'] == 'net':
                return ('net', r['task'], r['decay_id'], r['seed'])
            return ('c', r['task'], r['decay_id'], r['seed'], r['layer'], r['metric'], r['reference'], r['delta'],
                    r['window'])
        nets = {(r['task'], r['decay_id'], r['seed']) for r in mine if r['kind'] == 'net'}
        print('nets rerun', len(nets), 'errors', sum('error' in r and r['kind'] == 'net' for r in mine))
        bad += compare_rows(mine, theirs, kf, 'nets (net and metric rows)')
        # also: every builder row of a rerun net is present in the rerun
        th_keys = {kf(r) for r in theirs if (r['task'], r['decay_id'], r['seed']) in nets}
        print('   builder rows of the rerun nets', len(th_keys), 'present in rerun', len(th_keys & {kf(r) for r in mine}))
    p = os.path.join(HERE, 'rerun_builder_nulls.jsonl')
    if os.path.exists(p):
        mine = rd(p)
        theirs = rd(os.path.join(res, 'e8c_nulls_a.jsonl')) + rd(os.path.join(res, 'e8c_nulls_b.jsonl'))

        def kf(r):
            if r['kind'] == 'net':
                return ('net', r['task'], r['decay_id'], r['seed'])
            return ('c', r['task'], r['decay_id'], r['seed'], r['layer'], r['metric'], r['delta'], r['window'])
        print('null nets rerun', len({kf(r) for r in mine if r['kind'] == 'net'}))
        bad += compare_rows(mine, theirs, kf, 'null family')
    p = os.path.join(HERE, 'rerun_builder_curve.jsonl')
    if os.path.exists(p):
        mine = rd(p)
        theirs = [r for r in rd(os.path.join(res, 'e8c_curve.jsonl')) if r['kind'] == 'curve']

        def kf(r):
            return (r['seed'], r['step'], r['layer'], r['reference'])
        bad += compare_rows(mine, theirs, kf, 'curve')
    print('rows with differences in total', bad)
    return 0


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    cmd = argv[1]
    which = argv[2] if argc > 2 else 'stratified'
    if cmd == 'nets':
        rc = 1 if cmd_nets(which) else 0
    elif cmd == 'nulls':
        rc = 1 if cmd_nulls(which) else 0
    elif cmd == 'curve':
        rc = 1 if cmd_curve() else 0
    elif cmd == 'compare':
        rc = cmd_compare()
    else:
        raise SystemExit('unknown command')
    print('EXIT', rc, flush=True)
    return rc


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
