"""Review T1_r1: independent recomputation of the numbers in RESULT_T1.md from the T1 JSONL records.

Reads only results/t1_*.jsonl (backward_threading), partition_gradient/results/e6_lead_a.jsonl and
RESULT_T1.md. Does NOT import t1_lib or t1_analyze (selection, comparisons and HT1 statistics are
reimplemented here from SPEC.md). Uses common.paired_ci (the SPEC's statistic) and common.spearman.

Prints a report; the last section lists every table cell where my value differs from the RESULT's.
Usage: recompute.py
"""
import collections
import json
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BT = os.path.dirname(os.path.dirname(HERE))
RES = os.path.join(BT, 'results')
PG = os.path.join(os.path.dirname(BT), 'partition_gradient')
sys.path.insert(0, os.path.join(PG, 'code'))
sys.path.insert(0, os.path.join(BT, 'code'))
import common as C  # noqa: E402
import tcommon as TC  # noqa: E402  (frozen shared model definitions; used only to count params / MACs)

TASKS = ['planted', 'global', 'digits2', 'digits10']
TUNE = [100, 101, 102]
FINAL = list(range(10))
S1 = (0.01, 2000)
S2 = [(lr, st) for lr in (0.003, 0.01, 0.03) for st in (1000, 2000)]
P_PATH = {'rep': 0, 'add': 0, 'lin': 1, 'mlp': 2}
MISMATCH = []


def load(name, root=RES):
    with open(os.path.join(root, f'{name}.jsonl')) as f:
        return [json.loads(l) for l in f if l.strip()]


def pairs(v):
    lo = 2 if v in ('rep', 'add') else 1
    return [(i, j) for i in range(lo, 6) for j in range(i + 1, 6)]


def ci_str(ci):
    return f"{ci['mean']:+.2f} [{ci['lo']:+.2f}, {ci['hi']:+.2f}] {ci['wins']}/{ci['n']}"


def mark(ci):
    if ci['mean'] >= 0.5 and ci['lo'] > 0:
        return 'WORKS'
    if ci['hi'] < 0.5:
        return 'FAILS'
    return 'UNCLEAR'


def hurts(ci):
    return ci['mean'] >= 0.5 and (ci['lo'] > 0 or ci['hi'] < 0)


def sp(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or np.all(a == a[0]) or np.all(b == b[0]):
        return float('nan')
    return C.spearman(a, b)


def cfgname(v, i, j, t):
    return f'{v} ({i},{j}) T={t}'


def key_of(r):
    return f"variant={r.get('variant')}|i={r.get('i')}|j={r.get('j')}|T={r.get('T')}|kind={r.get('kind')}|n_new={r.get('n_new')}"


# ----------------------------------------------------------------------------- RESULT parsing

def result_tables():
    """heading -> list of tables (each a list of rows of stripped cells), from RESULT_T1.md."""
    out, head, cur = collections.OrderedDict(), None, None
    with open(os.path.join(BT, 'RESULT_T1.md')) as f:
        for line in f:
            line = line.rstrip('\n')
            if line.startswith('#'):
                head = line.lstrip('#').strip()
                out.setdefault(head, [])
                cur = None
                continue
            if line.startswith('|'):
                cells = [c.strip() for c in line.strip().strip('|').split('|')]
                if all(re.fullmatch(r'-+', c) for c in cells if c):
                    continue
                if cur is None:
                    cur = []
                    out[head].append(cur)
                cur.append(cells)
            else:
                cur = None
    return out


def compare_table(label, theirs, mine, key_cols=1):
    """theirs: parsed table incl. header row; mine: dict key-tuple -> list of cell strings (data cols)."""
    n_ok = n_bad = 0
    for row in theirs[1:]:
        k = tuple(row[:key_cols])
        if k not in mine:
            MISMATCH.append((label, k, 'row missing in my recomputation', row))
            n_bad += 1
            continue
        for c, (a, b) in enumerate(zip(row[key_cols:], mine[k])):
            if norm(a) != norm(b):
                MISMATCH.append((label, k, theirs[0][key_cols + c], f'RESULT {a!r} vs mine {b!r}'))
                n_bad += 1
            else:
                n_ok += 1
    print(f'  [{label}] cells equal: {n_ok}, different: {n_bad}')
    return n_ok, n_bad


def norm(s):
    s = s.replace('**', '').replace(' ', '').replace('−', '-')
    return s


# ----------------------------------------------------------------------------- main

def main(argc: int, *argv: str) -> int:
    base = load('t1_base')
    zs = load('t1_zs')
    st = {k: load(f't1_{k}') for k in ('s1', 's2', 'final', 'full')}
    e6 = load('e6_lead_a', os.path.join(PG, 'results'))
    RT = result_tables()
    tot_ok = tot_bad = 0

    def tally(x):
        nonlocal tot_ok, tot_bad
        tot_ok += x[0]
        tot_bad += x[1]

    # ------------------------------------------------------------------ records
    print('## Records')
    for name, rows in [('t1_base', base), ('t1_zs', zs)] + [(f't1_{k}', v) for k, v in st.items()]:
        codes = collections.Counter(r.get('code') for r in rows)
        errs = sum('error' in r for r in rows)
        if name == 't1_zs':
            keys = [(r['arch'], r['task'], r['seed'], r['variant'], r.get('i'), r.get('j'), r['T']) for r in rows]
        elif name == 't1_base':
            keys = [(r.get('kind'), r['arch'], r['task'], r.get('seed'), r['lr'], r['steps']) for r in rows]
        else:
            keys = [(r['stage'], r['arch'], r['task'], r['seed'], r['arm'], r['cfg'], r['lr'], r['steps']) for r in rows]
        dup = len(keys) - len(set(keys))
        print(f'- {name}: {len(rows)} rows, duplicates {dup}, errors {errs}, codes {dict(codes)}')
    for k in ('s1', 's2'):
        nt = sum(r.get('test') is not None for r in st[k])
        print(f'- {k}: rows with a test value: {nt} (must be 0: tuning seeds val only)')
        print(f'- {k}: seeds used: {sorted(set(r["seed"] for r in st[k]))}')
    print(f"- final seeds: {sorted(set(r['seed'] for r in st['final']))}; full seeds: "
          f"{sorted(set(r['seed'] for r in st['full']))}")
    for k in ('s1', 's2', 'final', 'full'):
        bad = [r for r in st[k] if r['stream_seed'] != 1000 + r['seed']]
        print(f'- {k}: rows whose fine-tuning stream seed is not 1000 + seed: {len(bad)}')
        bad = [r for r in st[k] if r.get('steps_done') != r['steps'] and not r.get('diverged')]
        print(f'- {k}: non-diverged rows with steps_done != steps: {len(bad)}')
        bad = [r for r in st[k] if r['train_macs'] != 3 * r['macs'] * 64 * r['steps']]
        print(f'- {k}: rows with train_macs != 3 x macs x 64 x steps: {len(bad)}')

    # ------------------------------------------------------------------ base nets
    print('\n## Base nets')
    picks = {(r['arch'], r['task']): (r['lr'], r['steps']) for r in base if r.get('kind') == 'pick'}
    # my own base recipe picks from the tune rows (mean val over tuning seeds; ties -> fewer steps, smaller lr)
    for (arch, task), (lr, stp) in sorted(picks.items()):
        g = collections.defaultdict(dict)
        for r in base:
            if r.get('kind') == 'tune' and r['arch'] == arch and r['task'] == task:
                g[(r['lr'], r['steps'])][r['seed']] = r['val']
        if not g:
            print(f'- {arch} {task}: pick {lr}/{stp} from E6a (no tune grid)')
            continue
        assert all(len(v) == 3 for v in g.values()) and len(g) == 6
        mx = max(np.mean(list(v.values())) for v in g.values())
        tie = [k for k in g if abs(np.mean(list(g[k].values())) - mx) < 1e-6]   # true ties (float32 noise only)
        sc = sorted(tie, key=lambda k: (k[1], k[0]))                             # fewer steps, then smaller lr
        ok = sc[0] == (lr, stp)
        print(f'- {arch} {task}: recorded pick {lr}/{stp}, my pick {sc[0][0]}/{sc[0][1]} '
              f'({np.mean(list(g[sc[0]].values())):.4f}) {"OK" if ok else "MISMATCH"}; tied at top: {tie}')
        if not ok:
            MISMATCH.append(('base pick', (arch, task), '', f'{lr}/{stp} vs {sc[0]}'))
    e6r = {(r['task'], r['seed']): r for r in e6 if r.get('kind') == 'full'}
    e6t = {}
    for r in e6:
        if r.get('kind') == 'tune':
            if r['task'] not in e6t or r['val'] > e6t[r['task']][2]:
                e6t[r['task']] = (r['lr'], r['steps'], r['val'])
    print('- E6a picked_recipes (recomputed): ' + ', '.join(f'{t} {v[0]}/{v[1]}' for t, v in e6t.items()))
    fb = [r for r in base if r.get('kind') == 'final']
    rep = [r for r in fb if r['arch'] == 'mlp64' and r['task'] in ('digits10', 'planted', 'global')]
    ok = sum((r['task'], r['seed']) in e6r and r['val'] == e6r[(r['task'], r['seed'])]['val']
             and r['test'] == e6r[(r['task'], r['seed'])]['test']
             and (r['lr'], r['steps']) == (e6r[(r['task'], r['seed'])]['lr'], e6r[(r['task'], r['seed'])]['steps'])
             for r in rep)
    print(f'- mlp64 final bases equal to E6a full rows (val, test, recipe; read from e6_lead_a.jsonl): {ok}/{len(rep)}')
    for r in fb:
        assert (r['lr'], r['steps']) == picks[(r['arch'], r['task'])]
    print(f'- final base rows: {len(fb)}; each uses its (arch, task) pick: yes')
    btest = {(r['arch'], r['task'], r['seed']): r['test'] for r in fb}
    bval = {(r['arch'], r['task'], r['seed']): r['val'] for r in fb}
    for arch in ('mlp64', 'mlp32', 'res64'):
        print(f'- {arch} base mean test: ' + ', '.join(
            f"{t} {np.mean([btest[(arch, t, s)] for s in FINAL]):.4f}" for t in TASKS)
            + ' | params/MACs/train MACs: ' + ', '.join(
            f"{t} {[r for r in fb if r['arch'] == arch and r['task'] == t][0]['params']}/"
            f"{[r for r in fb if r['arch'] == arch and r['task'] == t][0]['macs']}/"
            f"{[r for r in fb if r['arch'] == arch and r['task'] == t][0]['train_macs']:.3g}" for t in TASKS))
    runs = {}
    for r in base:
        if r.get('kind') in ('tune', 'tune-e6a', 'final'):
            k = (r['kind'], r['arch'], r['task'], r['seed'], r['lr'])
            runs[k] = runs.get(k, False) or bool(r.get('diverged'))
    print(f'- base training runs: {len(runs)}, diverged: {[k for k, v in runs.items() if v]}')
    picked_div = [r for r in base if r.get('kind') == 'final' and r.get('diverged')]
    print(f'- diverged final bases: {len(picked_div)}')

    # every fine-tune row's base_val equals the recorded base val (same base net used)
    allft = [r for k in st for r in st[k]]
    bvt = {}
    for r in base:
        if r.get('kind') in ('tune', 'tune-e6a', 'final'):
            bvt[(r['arch'], r['task'], r['seed'], r['lr'], r['steps'])] = r['val']
    bad = [r for r in allft if bvt.get((r['arch'], r['task'], r['seed'], r['base_lr'], r['base_steps'])) != r['base_val']]
    print(f'- fine-tune rows whose base_val differs from the recorded base net val: {len(bad)} of {len(allft)}')
    bad = [r for r in allft if (r['base_lr'], r['base_steps']) != picks[(r['arch'], r['task'])]]
    print(f'- fine-tune rows not using the picked base recipe: {len(bad)}')

    # ------------------------------------------------------------------ built-in checks
    print('\n## Built-in checks (section 2)')
    zero = [r for r in allft if r['arm'] in ('lo-loop', 'ft-adapter', 'lo-adapter', 'ft-noloop', 'ft-deeper')
            or (r['arm'] == 'ft-loop' and r['variant'] != 'rep')]
    print(f"- function preservation val0 == base_val: {sum(r['val0'] == r['base_val'] for r in zero)}/{len(zero)}")
    rr = [r for r in allft if r['arm'] == 'ft-loop-random' or (r['arm'] == 'ft-loop' and r['variant'] == 'rep')]
    print(f"- (for contrast) rep / random-path rows with val0 == base_val: "
          f"{sum(r['val0'] == r['base_val'] for r in rr)}/{len(rr)}")
    s1k = {(r['arch'], r['task'], r['seed'], r['arm'], r['cfg']): r for r in st['s1']}
    same = [(s1k[(r['arch'], r['task'], r['seed'], r['arm'], r['cfg'])]['val'], r['val']) for r in st['s2']
            if (r['lr'], r['steps']) == S1 and (r['arch'], r['task'], r['seed'], r['arm'], r['cfg']) in s1k]
    print(f'- stage-2 at 0.01/2000 equal to stage 1: {sum(a == b for a, b in same)}/{len(same)}')
    fullk = {(r['arch'], r['task'], r['arm'], r['cfg'], r['seed']): r for r in st['full']}
    fsame = [(fullk[(r['arch'], r['task'], r['arm'], r['cfg'], r['seed'])]['test'], r['test']) for r in st['final']
             if (r['lr'], r['steps']) == S1 and (r['arch'], r['task'], r['arm'], r['cfg'], r['seed']) in fullk]
    print(f'- final picks at 0.01/2000 equal to the full table: {sum(a == b for a, b in fsame)}/{len(fsame)}')

    # ------------------------------------------------------------------ stage 1 / stage 2 picks
    print('\n## Picks (my implementation: mean tuning val; stage 1 ties -> fewer MACs -> key; '
          'stage 2 ties -> fewer steps -> smaller lr)')
    s1 = st['s1']
    s2 = st['s2']
    fin = {(r['arch'], r['task'], r['arm'], r['seed']): r for r in st['final']}
    mypick = {}

    def stage1(arch, task, arm):
        g, macs = collections.defaultdict(dict), {}
        for r in s1:
            if r['arch'] == arch and r['task'] == task and r['arm'] == arm and (r['lr'], r['steps']) == S1 \
                    and r['seed'] in TUNE:
                g[r['cfg']][r['seed']] = r['val']
                macs[r['cfg']] = r['macs']
        if not g:
            return None
        assert all(len(v) == 3 for v in g.values())
        means = {k: float(np.mean(list(v.values()))) for k, v in g.items()}
        top = max(means.values())
        tied = sorted([k for k in means if abs(means[k] - top) < 1e-6], key=lambda k: (macs[k], k))
        tied7 = [k for k in means if round(means[k], 7) == round(top, 7)]
        cheapest = [k for k in tied if macs[k] == macs[tied[0]]]
        return dict(pick=tied[0], mean=top, n_cfg=len(g), tied=tied, n_tied7=len(tied7),
                    cheapest_tied=cheapest, macs=macs, means=means)

    def stage2(arch, task, arm):
        g, cfgs = collections.defaultdict(dict), set()
        for r in s2:
            if r['arch'] == arch and r['task'] == task and r['arm'] == arm:
                assert r['seed'] in TUNE
                g[(r['lr'], r['steps'])][r['seed']] = r['val']
                cfgs.add(r['cfg'])
        if not g:
            return None
        assert set(g) == set(S2) and all(len(v) == 3 for v in g.values()), (arch, task, arm)
        assert len(cfgs) == 1
        means = {k: float(np.mean(list(v.values()))) for k, v in g.items()}
        top = max(means.values())
        tied = sorted([k for k in means if abs(means[k] - top) < 1e-6], key=lambda k: (k[1], k[0]))
        return dict(pick=tied[0], mean=top, tied=tied, cfg=cfgs.pop(), means=means)

    def controls(cfgkey):
        d = dict(kv.split('=') for kv in cfgkey.split('|'))
        v, i, j, t = d['variant'], int(d['i']), int(d['j']), int(d['T'])
        return {
            'ft-loop': cfgkey,
            'ft-noloop': 'variant=None|i=None|j=None|T=None|kind=None|n_new=None',
            'ft-adapter': f"variant=None|i=None|j={j}|T=None|kind={v if v in ('lin', 'mlp') else 'lin'}|n_new=None",
            'ft-deeper': f'variant=None|i=None|j={j}|T=None|kind=None|n_new={(t - 1) * (j - i + 1 + P_PATH[v])}',
            'ft-loop-random': f"variant={v if v in ('lin', 'mlp') else 'rep'}|i={i}|j={j}|T={t}|kind=None|n_new=None",
        }

    def short(cfgkey):
        d = dict(kv.split('=') for kv in cfgkey.split('|'))
        if d['variant'] != 'None':
            return cfgname(d['variant'], d['i'], d['j'], d['T'])
        if d['kind'] != 'None':
            return f"j={d['j']} {d['kind']}"
        if d['n_new'] != 'None':
            return f"deeper j={d['j']} n_new={d['n_new']}"
        return 'noloop'

    pick_table = {}
    for arch in ('mlp64', 'mlp32', 'res64'):
        for task in TASKS:
            p_ft = stage1(arch, task, 'ft-loop')
            ctr = controls(p_ft['pick'])
            arms = ['ft-loop', 'ft-noloop', 'ft-adapter', 'ft-deeper', 'ft-loop-random'] if arch == 'mlp64' \
                else ['ft-loop', 'ft-noloop']
            want = {a: ctr[a] for a in arms}
            if arch == 'mlp64':
                p_lo = stage1(arch, task, 'lo-loop')
                p_la = stage1(arch, task, 'lo-adapter')
                want['lo-loop'] = p_lo['pick']
                want['lo-adapter'] = p_la['pick']
                print(f'- {arch} {task}: lo-loop pick {short(p_lo["pick"])} ({p_lo["mean"]:.4f}, {p_lo["n_cfg"]} cfgs, '
                      f'{len(p_lo["tied"])} tied at top); lo-adapter pick {short(p_la["pick"])} ({p_la["mean"]:.4f}, '
                      f'{p_la["n_cfg"]} cfgs, {len(p_la["tied"])} tied)')
            print(f'- {arch} {task}: ft-loop pick {short(p_ft["pick"])} ({p_ft["mean"]:.4f}) of {p_ft["n_cfg"]} cfgs; '
                  f'{len(p_ft["tied"])} tied at top (7-dec rounding: {p_ft["n_tied7"]}); tied with the same MACs: '
                  f'{[short(k) for k in p_ft["cheapest_tied"]]}')
            if len(p_ft['tied']) > 1:
                print(f'    tied set: {[(short(k), p_ft["macs"][k]) for k in p_ft["tied"]]}')
            rs = {}
            for arm, ck in want.items():
                p2 = stage2(arch, task, arm)
                if p2['cfg'] != ck:
                    MISMATCH.append(('stage-2 configuration', (arch, task, arm), '', f'{p2["cfg"]} vs SPEC {ck}'))
                rs[arm] = p2
                frs = [fin.get((arch, task, arm, s)) for s in FINAL]
                if any(x is None for x in frs):
                    MISMATCH.append(('final rows missing', (arch, task, arm), '', ''))
                    continue
                badf = [x for x in frs if (x['lr'], x['steps']) != p2['pick'] or x['cfg'] != ck]
                if badf:
                    MISMATCH.append(('final rows not at my picks', (arch, task, arm), '', len(badf)))
                tie = f' tied {p2["tied"]}' if len(p2['tied']) > 1 else ''
                print(f'    {arm}: {short(ck)}: stage 2 {p2["pick"][0]}/{p2["pick"][1]} ({p2["mean"]:.4f}){tie}')
            mypick[(arch, task)] = (p_ft, rs, want)
            if arch == 'mlp64':
                fl = [rs[a]['pick'] for a in ['ft-loop', 'ft-noloop', 'ft-adapter', 'ft-deeper', 'ft-loop-random']]
                fls = f'{fl[0][0]}/{fl[0][1]} for all five' if len(set(fl)) == 1 else ', '.join(f'{a}/{b}' for a, b in fl)
                pick_table[(task,)] = [f'{short(p_ft["pick"])} ({p_ft["mean"]:.4f})', fls,
                                       f'{short(p_lo["pick"])} ({p_lo["mean"]:.4f})',
                                       f'{short(p_la["pick"])} ({p_la["mean"]:.4f})',
                                       f"{rs['lo-loop']['pick'][0]}/{rs['lo-loop']['pick'][1]}, "
                                       f"{rs['lo-adapter']['pick'][0]}/{rs['lo-adapter']['pick'][1]}"]
    hdr = [h for h in RT if h.startswith('3. Pre-registered')][0]
    tally(compare_table('picks table (section 3)', RT[hdr][0], pick_table))

    # ------------------------------------------------------------------ comparisons
    print('\n## Paired comparisons (final seeds, test)')

    def comp(arch, task, a, b, seeds=FINAL, drop=()):
        d = [100.0 * (fin[(arch, task, a, s)]['test'] - fin[(arch, task, b, s)]['test']) for s in seeds if s not in drop]
        ma = np.mean([fin[(arch, task, a, s)]['test'] for s in seeds])
        mb = np.mean([fin[(arch, task, b, s)]['test'] for s in seeds])
        return C.paired_ci(d), ma, mb

    tabs = {}
    for lab, arch, a, b in [('3.1', 'mlp64', 'ft-loop', 'ft-noloop'), ('3.2', 'mlp64', 'lo-loop', 'lo-adapter'),
                            ('3.3', 'mlp64', 'ft-loop', 'ft-loop-random'), ('4.1a', 'mlp64', 'ft-loop', 'ft-adapter'),
                            ('4.1b', 'mlp64', 'ft-loop', 'ft-deeper'), ('4.2a', 'mlp32', 'ft-loop', 'ft-noloop'),
                            ('4.2b', 'res64', 'ft-loop', 'ft-noloop')]:
        tabs[lab] = {}
        for task in TASKS:
            ci, ma, mb = comp(arch, task, a, b)
            tabs[lab][task] = (ci, ma, mb)
            dv = [s for s in FINAL if fin[(arch, task, a, s)].get('diverged') or fin[(arch, task, b, s)].get('diverged')]
            extra = ''
            if dv:
                ci2, _, _ = comp(arch, task, a, b, drop=dv)
                extra = f' | diverged seeds {dv}; without them {ci_str(ci2)}'
            print(f'- {lab} {arch} {a} - {b} {task}: {ci_str(ci)} {mark(ci)} | {ma:.4f} {mb:.4f}{extra}')
    for lab, head in [('3.1', '3.1 HT2'), ('3.2', '3.2 HT3'), ('3.3', '3.3 HT4')]:
        h = [x for x in RT if x.startswith(head)][0]
        mine = {}
        for task in TASKS:
            ci, ma, mb = tabs[lab][task]
            mine[(task,)] = [ci_str(ci), mark(ci), f'{ma:.4f}', f'{mb:.4f}']
            if lab == '3.3':
                ctr = mypick[('mlp64', task)][2]['ft-loop-random']
                mine[(task,)].append(RT[h][0][[r[0] for r in RT[h][0]].index(task)][5])  # free text column
        tally(compare_table(lab, RT[h][0], mine))
    h = [x for x in RT if x.startswith('4.1')][0]
    mine = {(t,): [ci_str(tabs['4.1a'][t][0]), mark(tabs['4.1a'][t][0]), ci_str(tabs['4.1b'][t][0]),
                   mark(tabs['4.1b'][t][0])] for t in TASKS}
    tally(compare_table('4.1', RT[h][0], mine))
    h = [x for x in RT if x.startswith('4.2')][0]
    mine = {}
    for arch, lab in (('mlp32', '4.2a'), ('res64', '4.2b')):
        for t in TASKS:
            mine[(arch, t)] = [short(mypick[(arch, t)][0]['pick']), ci_str(tabs[lab][t][0]), mark(tabs[lab][t][0])]
    tally(compare_table('4.2', RT[h][0], mine, key_cols=2))

    # ------------------------------------------------------------------ HT1
    print('\n## HT1 zero-shot')
    basez = {(r['arch'], r['task'], r['seed']): r for r in zs if r['variant'] == 'none'}
    nb = sum(basez[k]['test'] != btest[k] or basez[k]['val'] != bval[k] for k in basez)
    print(f'- zero-shot base rows: {len(basez)}; base test/val differing from t1_base final rows: {nb}')
    nbad = sum(r['base_test'] != btest[(r['arch'], r['task'], r['seed'])] for r in zs)
    print(f'- zero-shot rows whose base_test differs from the base net record: {nbad}')
    cells = collections.defaultdict(dict)
    for r in zs:
        if r['variant'] == 'none':
            continue
        cells[(r['arch'], r['task'], r['variant'], r['i'], r['j'], r['T'])][r['seed']] = r
    cnt = collections.Counter((k[0], k[2]) for k in cells)
    print(f'- cells per (arch, variant) (x4 tasks): {dict(cnt)}; seeds per cell: {set(len(v) for v in cells.values())}')
    nz = collections.Counter()
    for r in zs:
        nz[(r['arch'], r['task'])] += r.get('ratio_n_zero', 0) or 0
    print(f"- non-finite test outputs: {sum(r.get('finite_test') is False for r in zs)}; ratio_n_zero total "
          f"{sum(nz.values())} (by arch/task, nonzero: {[(k, v) for k, v in nz.items() if v]}); rows with "
          f"non-finite ratio: {sum(r.get('ratio_finite') is False for r in zs)}")
    # check alpha / path init fields
    pi = collections.Counter((r['variant'], r.get('path_init')) for r in zs if r['variant'] != 'none')
    print(f'- path_init by variant: {dict(pi)}')
    cs = {}
    for k, v in cells.items():
        dr = [100.0 * (btest[(k[0], k[1], s)] - v[s]['test']) for s in FINAL]
        ci = C.paired_ci(dr)
        cs[k] = dict(ci=ci, drops=dr, ratio=[v[s]['ratio'] for s in FINAL], hurt=hurts(ci))

    ht1 = {}
    alt = {}
    for arch in ('mlp64', 'mlp32', 'res64'):
        for task in TASKS:
            ra = [k for k in cs if k[0] == arch and k[1] == task and k[2] in ('rep', 'add')]
            nh = sum(cs[k]['hurt'] for k in ra)
            md = np.mean([cs[k]['ci']['mean'] for k in ra])
            npos = 0
            for v in ('rep', 'add'):
                for (i, j) in pairs(v):
                    ds = [cs[(arch, task, v, i, j, t)]['ci']['mean'] for t in (2, 3, 4, 8)]
                    npos += int(sp([2, 3, 4, 8], ds) > 0)
            xs, ys, xm, ym = [], [], [], []
            xa, ya = [], []
            within = {}
            for v in ('rep', 'add'):
                wx, wy = [], []
                for (i, j) in pairs(v):
                    c = cs[(arch, task, v, i, j, 2)]
                    xs += c['ratio']
                    ys += c['drops']
                    wx += c['ratio']
                    wy += c['drops']
                    xm.append(np.mean(c['ratio']))
                    ym.append(c['ci']['mean'])
                    for t in (2, 3, 4, 8):
                        cc = cs[(arch, task, v, i, j, t)]
                        xa += cc['ratio']
                        ya += cc['drops']
                within[v] = sp(wx, wy)
            rho, rho_c, rho_all = sp(xs, ys), sp(xm, ym), sp(xa, ya)
            ht1[(arch, task)] = (nh, len(ra), md, npos, rho, rho_c)
            alt[(arch, task)] = (rho_all, within['rep'], within['add'])
            print(f'- {arch} {task}: HURT {nh}/{len(ra)}; mean drop {md:.1f}; (b) {npos}/12; (c) {rho:+.2f} (n={len(xs)}), '
                  f'cell means {rho_c:+.2f}; alternatives: all T pooled (n={len(xa)}) {rho_all:+.2f}, '
                  f'within rep {within["rep"]:+.2f}, within add {within["add"]:+.2f}')
    h = [x for x in RT if x.startswith('3.4 HT1')][0]
    yn = lambda c: 'held' if c else 'not held'
    mine = {}
    for t in TASKS:
        nh, n, md, npos, rho, rho_c = ht1[('mlp64', t)]
        mine[(t,)] = [f'{nh}/{n} ({100 * nh / n:.0f}%)', yn(nh / n >= 0.9), f'{md:.1f}', f'{npos}/12', yn(npos > 6),
                      f'{rho:+.2f}', yn(rho > 0.5), f'{rho_c:+.2f}']
    tally(compare_table('3.4 HT1 table', RT[h][0], mine))
    # (d)
    dtab = {}
    for task in TASKS:
        less = more = unc = 0
        ds = []
        for v in ('rep', 'add'):
            for (i, j) in pairs(v):
                for t in (2, 3, 4, 8):
                    a, b = cs[('mlp64', task, v, i, j, t)], cs[('res64', task, v, i, j, t)]
                    ci = C.paired_ci([x - y for x, y in zip(a['drops'], b['drops'])])
                    ds.append(ci['mean'])
                    less += ci['lo'] > 0
                    more += ci['hi'] < 0
                    unc += not (ci['lo'] > 0 or ci['hi'] < 0)
        dtab[(task,)] = [str(less), str(more), str(unc), f'{np.mean(ds):+.1f}']
        print(f'- (d) {task}: less {less}, more {more}, unclear {unc}, mean d {np.mean(ds):+.1f}')
    tally(compare_table('3.4 (d) table', RT[h][1], dtab))
    vt = {}
    for arch in ('mlp64', 'res64', 'mlp32'):
        for task in TASKS:
            vals = []
            for v in ('rep', 'add'):
                for t in (2, 3, 4, 8):
                    vals.append(f"{np.mean([cs[(arch, task, v, i, j, t)]['ci']['mean'] for (i, j) in pairs(v)]):.1f}")
            vt[(arch, task)] = vals
            # pooled over pairs and seeds directly (should equal the mean of cell means)
    tally(compare_table('3.4 drop by variant and T', RT[h][2], vt, key_cols=2))
    for arch in ('mlp64', 'res64'):
        for task in TASKS:
            ts = [np.mean([cs[(arch, task, v, i, j, t)]['ci']['mean'] for v in ('rep', 'add') for (i, j) in pairs(v)])
                  for t in (2, 3, 4, 8)]
            grow = sum(sp([2, 3, 4, 8], [cs[(arch, task, v, i, j, t)]['ci']['mean'] for t in (2, 3, 4, 8)]) > 0
                       for v in ('rep', 'add') for (i, j) in pairs(v))
            print(f'- {arch} {task}: (variant, pair) cells whose drop grows with T: {grow}/12')
    # base test text
    print('- base test means (text of 3.4): ' + '; '.join(
        f"{a} " + ', '.join(f"{np.mean([btest[(a, t, s)] for s in FINAL]):.4f}" for t in TASKS) for a in ('mlp64', 'res64')))
    # 4.4 lin / mlp random paths
    h = [x for x in RT if x.startswith('4.4')][0]
    mine = {}
    for arch, lab in (('mlp64', 'mlp64: cells that HURT / mean drop (pts)'), ('mlp32', 'mlp32'), ('res64', 'res64')):
        vals = []
        for task in TASKS:
            ra = [k for k in cs if k[0] == arch and k[1] == task and k[2] in ('lin', 'mlp')]
            vals.append(f"{sum(cs[k]['hurt'] for k in ra)}/{len(ra)}, {np.mean([cs[k]['ci']['mean'] for k in ra]):.1f}")
        mine[(lab,)] = vals
    tally(compare_table('4.4', RT[h][0], mine))
    for arch in ('mlp32', 'res64'):
        print(f'- 4.5 {arch}: (a) ' + ', '.join(f'{ht1[(arch, t)][0]}/48' for t in TASKS) + '; (b) '
              + ', '.join(f'{ht1[(arch, t)][3]}/12' for t in TASKS) + '; (c) '
              + ', '.join(f'{ht1[(arch, t)][4]:+.2f}' for t in TASKS))
    # global: which cells do not hurt
    nh_cells = [k for k in cs if k[0] == 'mlp64' and k[1] == 'global' and k[2] in ('rep', 'add') and not cs[k]['hurt']]
    print(f'- mlp64 global cells that do not HURT: {sorted((k[2], k[3], k[4], k[5]) for k in nh_cells)}')

    # ------------------------------------------------------------------ full table
    print('\n## Full 64-configuration table (descriptive)')
    full = st['full']
    ref = {(r['task'], r['seed']): r for r in full if r['arm'] == 'ft-noloop'}
    g = collections.defaultdict(dict)
    for r in full:
        if r['arm'] == 'ft-loop':
            g[(r['task'], r['cfg'])][r['seed']] = r
    assert all(len(v) == 10 for v in g.values()) and len(g) == 256, (len(g),)
    out = {}
    for (task, cfg), sr in g.items():
        d = [100.0 * (sr[s]['test'] - ref[(task, s)]['test']) for s in FINAL]
        out[(task, cfg)] = (C.paired_ci(d), sum(bool(x['diverged']) for x in sr.values()))
    ft = {}
    vtab = {}
    for task in TASKS:
        oo = {k[1]: v for k, v in out.items() if k[0] == task}
        best = max(oo, key=lambda k: oo[k][0]['mean'])
        worst = min(oo, key=lambda k: oo[k][0]['mean'])
        b, w = oo[best][0], oo[worst][0]
        ft[(task,)] = [f"{np.mean([ref[(task, s)]['test'] for s in FINAL]):.4f}",
                       str(sum(v[0]['lo'] > 0 for v in oo.values())), str(sum(v[0]['hi'] < 0 for v in oo.values())),
                       f"{short(best)}, {b['mean']:+.2f} [{b['lo']:+.2f}, {b['hi']:+.2f}]",
                       f"{short(worst)}, {w['mean']:+.2f} [{w['lo']:+.2f}, {w['hi']:+.2f}]",
                       str(sum(v[1] for v in oo.values()))]
        vtab[(task,)] = [f"{np.mean([v[0]['mean'] for k, v in oo.items() if k.startswith(f'variant={vv}|')]):+.2f}"
                         for vv in ('rep', 'add', 'lin', 'mlp')]
        top = sorted(oo, key=lambda k: -oo[k][0]['mean'])[:3]
        print(f'- {task}: ' + ' | '.join(ft[(task,)]) + ' | top3 ' + ', '.join(
            f"{short(k)} {oo[k][0]['mean']:+.2f}" for k in top) + f" | any mean >= 0.5: "
            f"{any(v[0]['mean'] >= 0.5 for v in oo.values())}")
    h = [x for x in RT if x.startswith('4.3')][0]
    tally(compare_table('4.3 full table', RT[h][0], ft))
    tally(compare_table('4.3 mean d by variant', RT[h][1], vtab))
    print(f"- full-table ft-noloop diverged: {sum(bool(r['diverged']) for r in ref.values())}")
    dv = collections.Counter((r['task'], short(r['cfg'])) for r in full if r.get('diverged'))
    print(f'- full-table diverged by (task, cfg): {dict(dv)} total {sum(dv.values())}')

    # ------------------------------------------------------------------ costs
    print('\n## Costs (section 5)')
    h = [x for x in RT if x.startswith('5. Parameters')][0]
    mine = {}
    nbadm = 0
    for (arch, task, arm, s), r in fin.items():
        if s != 0:
            continue
        b0 = fin[(arch, task, 'ft-noloop', 0)]
        d = dict(kv.split('=') for kv in r['cfg'].split('|'))
        parts = []
        if d['variant'] != 'None':
            parts = [f"v={d['variant']}", f"i={d['i']}", f"j={d['j']}", f"T={d['T']}"]
        elif d['kind'] != 'None':
            parts = [f"j={d['j']}", f"kind={d['kind']}"]
        elif d['n_new'] != 'None':
            parts = [f"j={d['j']}", f"n_new={d['n_new']}"]
        mine[(arch, task, arm)] = [' '.join(parts), str(r['params']), str(r['trainable']), str(r['path_params']),
                                   str(r['macs']), f"{r['macs'] / b0['macs']:.2f}x", f"{r['lr']} / {r['steps']}",
                                   f"{r['train_macs']:.3g}"]
        # independent count of params / MACs / trainable with the frozen tcommon classes
        D_in = 20 if task in ('planted', 'global') else 64
        n_out = 10 if task == 'digits10' else 1
        w = 32 if arch == 'mlp32' else 64
        bnet = TC.ResMLP(D_in, w, 5, n_out) if arch == 'res64' else C.MLP(D_in, [w] * 5, n_out)
        npar = lambda m: sum(p.numel() for p in m.parameters())
        if d['variant'] != 'None':
            m = TC.Looped(bnet, int(d['i']), int(d['j']), int(d['T']), d['variant'])
            ex_macs, ex_par = m.macs(), npar(m)
            path = sum(p.numel() for p in m.path_parameters())
            ex_tr = {'ft-loop': ex_par, 'ft-loop-random': ex_par - path, 'lo-loop': path}[arm]
        elif d['kind'] != 'None':
            m = TC.Adapted(bnet, int(d['j']), d['kind'])
            ex_macs, ex_par = m.macs(), npar(m)
            path = sum(p.numel() for p in m.path_parameters())
            ex_tr = ex_par if arm == 'ft-adapter' else path
        elif d['n_new'] != 'None':
            m = TC.deepen(bnet, int(d['j']), int(d['n_new']))
            ex_macs, ex_par = TC.plain_macs(m), npar(m)
            path, ex_tr = ex_par - npar(bnet), ex_par
        else:
            ex_macs, ex_par, path, ex_tr = TC.plain_macs(bnet), npar(bnet), 0, npar(bnet)
        if (ex_macs, ex_par, path, ex_tr) != (r['macs'], r['params'], r['path_params'], r['trainable']):
            nbadm += 1
            MISMATCH.append(('cost recount', (arch, task, arm), '', f"{(ex_macs, ex_par, path, ex_tr)} vs "
                             f"{(r['macs'], r['params'], r['path_params'], r['trainable'])}"))
    print(f'- final rows (seed 0) whose params / MACs / path params / trainable differ from my recount: {nbadm}')
    # all final rows: same params / macs across seeds
    vv = collections.defaultdict(set)
    for (arch, task, arm, s), r in fin.items():
        vv[(arch, task, arm)].add((r['params'], r['macs'], r['trainable'], r['cfg'], r['lr'], r['steps']))
    print(f'- (arch, task, arm) with differing params / MACs / cfg / recipe across final seeds: '
          f'{sum(len(x) > 1 for x in vv.values())}')
    tally(compare_table('5 costs table', RT[h][0], mine, key_cols=3))
    tot = collections.defaultdict(lambda: [0, 0])
    for k in ('s1', 's2'):
        for r in st[k]:
            tot[(r['arch'], r['arm'])][0] += 1
            tot[(r['arch'], r['arm'])][1] += r['train_macs']
    print('- selection compute: ' + '; '.join(f'{a} {arm} {n} runs {m:.3g}' for (a, arm), (n, m) in sorted(tot.items())))

    # ------------------------------------------------------------------ divergences
    print('\n## Divergences')
    for k in ('s1', 's2', 'final', 'full'):
        c = collections.Counter((r['arch'], r['arm']) for r in st[k] if r.get('diverged'))
        n = collections.Counter((r['arch'], r['arm']) for r in st[k])
        print(f'- {k}: ' + ', '.join(f'{a} {arm} {c[(a, arm)]}/{n[(a, arm)]}' for (a, arm) in sorted(n)))
        nf = [r for r in st[k] if r.get('diverged') and r.get('finite_val') is not False]
        print(f'  diverged rows with finite val predictions (scored with measured acc): {len(nf)}')
        ch = [r for r in st[k] if r.get('finite_val') is False and r['val'] != (0.1 if r['task'] == 'digits10' else 0.5)]
        print(f'  rows with non-finite val not scored as chance: {len(ch)}')
        nfd = [r for r in st[k] if r.get('finite_val') is False and not r.get('diverged')]
        print(f'  non-finite val predictions without a diverged flag: {len(nfd)}')
        if k in ('final', 'full'):
            ch = [r for r in st[k] if r.get('finite_test') is False and r['test'] != (0.1 if r['task'] == 'digits10' else 0.5)]
            print(f'  rows with non-finite test not scored as chance: {len(ch)}')
    for r in st['final']:
        if r.get('diverged'):
            print(f"  final diverged: {r['arch']} {r['task']} {r['arm']} seed {r['seed']} step {r['diverged_step']} "
                  f"lr {r['lr']} val {r['val']} test {r['test']}")
    c = collections.Counter((r['arch'], r['task'], short(r['cfg'])) for r in st['s1'] if r.get('diverged'))
    print(f'- s1 diverged by cfg: {dict(c)}')

    # ------------------------------------------------------------------ verdict summary
    print('\n## Mismatches beyond rounding (table cells), and other listed problems')
    print(f'cells compared: equal {tot_ok}, different {tot_bad}')
    for m in MISMATCH:
        print('- ' + ' | '.join(str(x) for x in m))
    if not MISMATCH:
        print('- none')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
