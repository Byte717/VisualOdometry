"""Reviewer reproduction (T3 round 1), part A: rerun builder rows from scratch with the BUILDER'S code
(t3_pointer / t3_extrap / t3_cnn training functions) and the SAME stack composition, and compare bit for bit.
Rows are written to verify/T3_r1/rerun_repro_<set>.jsonl with the original values and a match flag; nothing is
written outside this folder (CNN nets are not saved; the builder's saved CNN bases are only read).

Why the same stack composition: batched matmuls with a different number of stacked nets can round differently
(seen in s1_20k.py: 40 of 48 rows bit-equal with 6 instead of 9 nets), so a bit-for-bit check needs the
builder's stacks.

Usage (from this folder): OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python rerun_repro.py <set>
Sets: pfinal (pointer width 64, all arms, K 3, 4, 2, seeds 0-9), p128 (width 128 K 4 loop + plain-param),
      pfresh (K 3 loop + plain-param, seeds 10-19), ps1 (three stage-1 stacks at 5,000 steps),
      ps2 (stage-2 stacks: K 3 sc-loop, K 4 sc-plain-param), palt (alt final K 3),
      extrap (all five final arms + the stage-1 stack of mlp_12), cnn (base finals, all zero-shot rows,
      ft and sc finals).
"""
import os
import time

import torch

import vrec
from vrec import T, C
import t3_pointer as TP
import t3_extrap as TE
import t3_cnn as TC

CODE = [os.path.abspath(__file__), os.path.join(vrec.HERE, 'vrec.py')] + TP.CODE + [
    os.path.join(vrec.CODE_DIR, 't3_extrap.py'), os.path.join(vrec.CODE_DIR, 't3_cnn.py')]
FIELDS = ('val', 'val_loss', 'test', 'test_loss', 'check_maxdiff', 'params', 'macs', 'train_macs', 'diverged')


class CmpRec:
    """Recorder wrapper: finds the builder row with the same identity and records both values."""

    def __init__(self, name, originals, key):
        self.rec = vrec.VRec(name, CODE)
        self.orig = {}
        for r in originals:
            self.orig.setdefault(key(r), r)
        self.key = key
        self.n = self.eq = 0

    def write(self, **row):
        o = self.orig.get(self.key(row))
        flds = [f for f in row if f in FIELDS or f.startswith('test_K') or f.startswith('val_K')
                or f.startswith('test_fixT_K')]
        cmp = {}
        if o is None:
            row['repro_missing_original'] = True
        else:
            for f in flds:
                a, b = row[f], o.get(f)
                same = (a == b) or (a != a and b != b)
                cmp[f] = same
            row['orig'] = {f: o.get(f) for f in flds}
            row['bit_equal'] = all(cmp.values())
            self.n += 1
            self.eq += row['bit_equal']
        self.rec.write(**row)


def log(m):
    print(time.strftime('%H:%M:%S'), m, flush=True)


# ----------------------------------------------------------------------------- pointer

def pkey(r):
    return (r['stage'], r['width'], r['K'], r['arm'], r.get('cfg'), r['opt'], r['lr'], r['steps'], r['seed'])


def pointer_final(name, width, Ks, arms, seeds, stage='final', src='t3_pointer'):
    orig = vrec.builder(src)
    rec = CmpRec(name, orig, pkey)
    tasks = TP.Tasks()
    d_in = 42
    for K in Ks:
        for arm in arms:
            o0 = [r for r in orig if r.get('stage') == stage and r['width'] == width and r['K'] == K and r['arm'] == arm]
            o0 = sorted(o0, key=lambda r: r['seed'])
            o0 = [r for r in o0 if r['seed'] in seeds]
            cfg = TP.parse_cfg(o0[0]['matched_cfg'])
            o, lr, st = o0[0]['opt'], o0[0]['lr'], o0[0]['steps']
            meta0 = TP.arm_meta(arm, cfg, width, d_in, K, o0[0]['pick_width'], o0[0]['s1_steps'])
            metas = [dict(meta0, stage=stage, opt=o, lr=lr, seed=s, tuning_val=o0[0]['tuning_val']) for s in seeds]
            mods = [TP.make_net(arm, cfg, width, s, d_in) for s in seeds]
            t0 = time.time()
            TP.run_stack(rec, metas, mods, [o] * len(seeds), [lr] * len(seeds), [(K, s) for s in seeds], tasks,
                         st, [st], read_test=True)
            log(f'{name} w{width} K{K} {arm} {meta0["cfg"]} {o} {lr} {st}: {time.time() - t0:.0f}s; '
                f'bit-equal so far {rec.eq}/{rec.n}')


def pointer_s1(name):
    orig = vrec.builder('t3_pointer')
    rec = CmpRec(name, orig, pkey)
    tasks = TP.Tasks()
    for cid in ('mlp_12_T2', 'lin_23_T2', 'rep_45_T2'):
        cfg = TP.parse_cfg(cid)
        v, i, j, TT = cfg
        keys = [(K, s) for K in (2, 3, 4) for s in TP.TUNE]
        mods = [TP.make_loop(cfg, 64, s, 42) for K, s in keys]
        metas = [dict(item='pointer', stage='s1', arm='sc-loop', width=64, K=K, cfg=cid, variant=v, i=i, j=j, T=TT,
                      p=TP.S.p_of(v), depth=TP.L, opt='adam', lr=0.001, seed=s, task=f'pointer_n6_K{K}')
                 for K, s in keys]
        TP.run_stack(rec, metas, mods, ['adam'] * 9, [0.001] * 9, keys, tasks, 5000, [5000], read_test=False)
        log(f'{name} {cid}: bit-equal so far {rec.eq}/{rec.n}')


def pointer_s2(name):
    orig = vrec.builder('t3_pointer')
    rec = CmpRec(name, orig, pkey)
    tasks = TP.Tasks()
    cfg = TP.parse_cfg('mlp_12_T2')
    for K, arm in ((3, 'sc-loop'), (4, 'sc-plain-param')):
        meta0 = TP.arm_meta(arm, cfg, 64, 42, K, 64, 5000)
        keys, metas, kinds, lrs, mods = [], [], [], [], []
        for o, lr in TP.OPT_GRID:
            for s in TP.TUNE:
                keys.append((K, s)); kinds.append(o); lrs.append(lr)
                metas.append(dict(meta0, stage='s2', opt=o, lr=lr, seed=s))
                mods.append(TP.make_net(arm, cfg, 64, s, 42))
        t0 = time.time()
        TP.run_stack(rec, metas, mods, kinds, lrs, keys, tasks, 20000, TP.STEPS_GRID, read_test=False)
        log(f'{name} K{K} {arm}: {time.time() - t0:.0f}s; bit-equal so far {rec.eq}/{rec.n}')


def pointer_alt(name):
    orig = vrec.builder('t3_pointer_alt')
    rec = CmpRec(name, orig, pkey)
    tasks = TP.Tasks()
    o0 = sorted([r for r in orig if r['stage'] == 'final' and r['K'] == 3], key=lambda r: r['seed'])
    cfg = TP.parse_cfg(o0[0]['cfg'])
    v, i, j, TT = cfg
    keep = ('item', 'arm', 'width', 'K', 'task', 'cfg', 'variant', 'i', 'j', 'T', 'p', 'depth', 's1_steps', 's1_subset',
            's1_val', 'plain_param_depth', 'stage', 'opt', 'lr', 'tuning_val')
    metas = [dict({k: r[k] for k in keep}, seed=r['seed']) for r in o0]
    mods = [TP.make_loop(cfg, 64, r['seed'], 42) for r in o0]
    t0 = time.time()
    TP.run_stack(rec, metas, mods, [o0[0]['opt']] * 10, [o0[0]['lr']] * 10, [(3, r['seed']) for r in o0], tasks,
                 o0[0]['steps'], [o0[0]['steps']], True)
    log(f'{name}: {time.time() - t0:.0f}s; bit-equal {rec.eq}/{rec.n}')


# ----------------------------------------------------------------------------- extrapolation

def xkey(r):
    return (r['stage'], r['arm'], r['cfg'], r['c'], r['opt'], r['lr'], r['steps'], r['seed'])


def extrap(name):
    orig = vrec.builder('t3_extrap')
    rec = CmpRec(name, orig, xkey)
    data = TE.Data()
    # stage-1 stack of mlp_12 (c in {0, 1} x tuning seeds), as the builder
    metas, mods = [], []
    for c in (0, 1):
        for s in TE.TUNE:
            metas.append(dict(item='extrap', stage='s1', arm='ex-loop', cfg='mlp_12', variant='mlp', i=1, j=2, c=c,
                              p=2, depth=5, width=64, opt='adam', lr=0.001, seed=s))
            mods.append(TE.make_loop('mlp', 1, 2, 4, s, 50))
    TE.run_stack(rec, metas, mods, ['adam'] * 6, [0.001] * 6, data, 5000, [5000], read_test=False)
    log(f'{name} stage-1 mlp_12: bit-equal {rec.eq}/{rec.n}')
    for arm in TE.ARMS:
        o0 = sorted([r for r in orig if r['stage'] == 'final' and r['arm'] == arm], key=lambda r: r['seed'])
        mt0 = TE.arm_meta(arm, 'mlp', 1, 2, 0, 50)
        metas = [dict(mt0, stage='final', opt=r['opt'], lr=r['lr'], seed=r['seed'], tuning_val=r['tuning_val']) for r in o0]
        mods = [TE.make_net(arm, 'mlp', 1, 2, 0, r['seed'], 50) for r in o0]
        t0 = time.time()
        TE.run_stack(rec, metas, mods, [o0[0]['opt']] * 10, [o0[0]['lr']] * 10, data, o0[0]['steps'], [o0[0]['steps']],
                     read_test=True)
        log(f'{name} {arm}: {time.time() - t0:.0f}s; bit-equal so far {rec.eq}/{rec.n}')


# ----------------------------------------------------------------------------- CNN

def ckey(r):
    return (r['stage'], r['arm'], r.get('cfg'), r.get('variant'), r.get('i'), r.get('j'), r.get('T'), r['lr'] if 'lr' in r else None,
            r.get('steps'), r['seed'])


def cnn(name):
    orig = vrec.builder('t3_cnn')
    rec = CmpRec(name, orig, ckey)
    digits = TC.Digits()
    # base finals (lr 0.1 / 2000 steps, streams (s, s)); compare with the saved base nets too
    o0 = sorted([r for r in orig if r['stage'] == 'base-final'], key=lambda r: r['seed'])
    seeds = [r['seed'] for r in o0]
    metas = [dict(item='cnn', stage='base-final', arm='base', cfg='cnn4', lr=r['lr'], seed=r['seed'], opt='sgd',
                  tuning_val=r['tuning_val']) for r in o0]
    mods = [TC.CNN(seed=s) for s in seeds]
    TC.run(rec, metas, mods, [0.1] * len(seeds), [(s, s) for s in seeds], digits, 2000, [2000], True)
    same = []
    for s, m in zip(seeds, mods):
        ref = TC.load_base(s, 0.1, 2000)
        same.append(all(torch.equal(a, b) for a, b in zip(m.state_dict().values(), ref.state_dict().values())))
    log(f'{name} base finals: bit-equal rows {rec.eq}/{rec.n}; retrained weights == saved base .pt: {same}')
    # zero-shot rows (no training) on the builder's saved bases, all seeds and cells
    zs = [r for r in orig if r['stage'] == 'zs']
    n = eq = 0
    with torch.no_grad():
        for r in zs:
            s = r['seed']
            d = digits(s)
            base = TC.load_base(s, r['base_lr'], r['base_steps'])
            m = TC.LoopCNN(base, r['i'], r['j'], r['T'], r['variant'], path_init=r['path_init'], alpha0=r['alpha0'], seed=s)
            te = TC.S.score(m, d['Xte'], d['yte'], 10, 0.1)[0]
            va = TC.S.score(m, d['Xva'], d['yva'], 10, 0.1)[0]
            _, zz = m(d['Xte'], T=2, trace=True)
            z1, z2 = zz[0].flatten(1), zz[1].flatten(1)
            ratio = float(((z2 - z1).norm(dim=1) / z1.norm(dim=1).clamp_min(1e-12)).mean())
            ok = (te == r['test'] and va == r['val'] and ratio == r['fp_ratio'])
            n += 1; eq += ok
            rec.rec.write(stage='zs-repro', variant=r['variant'], i=r['i'], j=r['j'], T=r['T'], seed=s, val=va, test=te,
                          fp_ratio=ratio, orig=dict(val=r['val'], test=r['test'], fp_ratio=r['fp_ratio']), bit_equal=ok)
    log(f'{name} zero-shot rows recomputed: bit-equal {eq}/{n}')
    # ft finals and sc finals
    for stage in ('ft-final', 'sc-final'):
        for arm in sorted({r['arm'] for r in orig if r['stage'] == stage}):
            o0 = sorted([r for r in orig if r['stage'] == stage and r['arm'] == arm], key=lambda r: r['seed'])
            keep = [k for k in ('item', 'stage', 'arm', 'cfg', 'matched_cfg', 'lr', 'opt', 'tuning_val', 'variant', 'i',
                                'j', 'T') if k in o0[0]]
            metas = [dict({k: r[k] for k in keep}, seed=r['seed']) for r in o0]
            if stage == 'ft-final':
                cfg = None if arm == 'ft-noloop' else (o0[0]['variant'], o0[0]['i'], o0[0]['j'], o0[0]['T'])
                mods = [TC.make_ft(cfg, TC.load_base(r['seed'], 0.1, 2000)) for r in o0]
                streams = [(r['seed'], 1000 + r['seed']) for r in o0]
            else:
                if arm == 'sc-loop':
                    v, ij, t = o0[0]['cfg'].split('_')
                    cfg = (v, int(ij[0]), int(ij[1]), int(t[1:]))
                else:
                    cfg = 'plain-param-lin' if o0[0]['cfg'] == 'cnn4+1x1' else 'plain-same'
                mods = [TC.make_sc(cfg, r['seed']) for r in o0]
                streams = [(r['seed'], r['seed']) for r in o0]
            t0 = time.time()
            TC.run(rec, metas, mods, [o0[0]['lr']] * len(o0), streams, digits, o0[0]['steps'], [o0[0]['steps']], True)
            log(f'{name} {stage} {arm}: {time.time() - t0:.0f}s; bit-equal so far {rec.eq}/{rec.n}')


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    which = argv[1]
    name = f'rerun_repro_{which}'
    if which == 'pfinal':
        pointer_final(name, 64, (3, 4, 2), TP.ARMS, list(range(10)))
    elif which == 'p128':
        pointer_final(name, 128, (4,), ['sc-loop', 'sc-plain-param'], list(range(10)))
    elif which == 'pfresh':
        pointer_final(name, 64, (3,), ['sc-loop', 'sc-plain-param'], list(range(10, 20)), stage='fresh',
                      src='t3_pointer_fresh')
    elif which == 'ps1':
        pointer_s1(name)
    elif which == 'ps2':
        pointer_s2(name)
    elif which == 'palt':
        pointer_alt(name)
    elif which == 'extrap':
        extrap(name)
    elif which == 'cnn':
        cnn(name)
    else:
        raise SystemExit(f'unknown set {which}')
    log('finished')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
