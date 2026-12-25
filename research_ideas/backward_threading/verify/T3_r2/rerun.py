"""Reviewer reruns, T3 round 2: bit-for-bit reproduction of the repaired rows with the builder's code.

The builder's training code is imported unchanged (t3_pointer.run_stack, t3_r1.make_net / arm_meta, t3_extrap.run_stack)
and every stack is rebuilt with the SAME composition and order as in the builder's run (stage 1: 9 nets, K in 2,3,4
x tuning seeds; stage 2: 15 nets, optimiser grid x tuning seeds; finals / fresh: one stack of the 10 seeds). Bit
equality needs the same stack (round-1 review). Rows go to verify/T3_r2/rerun_<group>.jsonl; summarize.py compares
them with the builder's rows. Final recipes are read from the builder's final rows; recompute.py checks separately
that they are the stage-2 picks.

Usage (from this folder): OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python rerun.py A|B
"""
import os
import time

import vrec
from vrec import T, C
import t3_pointer as TP
import t3_r1 as R
import t3_extrap as E

W, D_IN = 64, 42
FRESH = list(range(10, 20))

# (kind, protocol, arm, K, cfg-of-the-loop-the-arm-is-matched-to)
JOBS = {
    'A': [('s1', None, 'sc-loop', None, 'lin_23_T2'), ('s1', None, 'sc-loop', None, 'mlp_12_T4'),
          ('s1', None, 'sc-loop', None, 'mlp_12_T5'),
          ('s2', 's1-20k', 'sc-loop', 4, 'lin_23_T2'), ('s2', 's1-20k', 'sc-plain-param', 4, 'lin_23_T2'),
          ('final', 's1-20k', 'sc-loop', 4, 'lin_23_T2'), ('final', 's1-20k', 'sc-plain-param', 4, 'lin_23_T2'),
          ('final', 's1-20k', 'sc-plain-same', 4, 'lin_23_T2'), ('final', 's1-20k', 'sc-plain-flop', 4, 'lin_23_T2'),
          ('fresh', 's1-20k', 'sc-loop', 4, 'lin_23_T2'), ('fresh', 's1-20k', 'sc-plain-param', 4, 'lin_23_T2'),
          ('final', 's1-20k-rank', 'sc-loop', 4, 'mlp_12_T5'),
          ('extrap_final', None, None, None, None)],
    'B': [('s1', None, 'sc-loop', None, 'mlp_12_T2'), ('s1', None, 'sc-loop', None, 'rep_45_T2'),
          ('s1', None, 'sc-loop', None, 'lin_14_T3'),
          ('s2', 's1-20k', 'sc-loop', 3, 'mlp_12_T4'),
          ('final', 's1-20k', 'sc-loop', 3, 'mlp_12_T4'), ('final', 's1-20k', 'sc-plain-param', 3, 'mlp_12_T4'),
          ('final', 's1-20k', 'sc-plain-same', 3, 'mlp_12_T4'), ('final', 's1-20k', 'sc-plain-flop', 3, 'mlp_12_T4'),
          ('final', 's1-20k', 'sc-loop', 2, 'rep_45_T2'), ('final', 's1-20k', 'sc-plain-param', 2, 'rep_45_T2'),
          ('final', 's1-20k', 'sc-plain-same', 2, 'rep_45_T2'), ('final', 's1-20k', 'sc-plain-flop', 2, 'rep_45_T2'),
          ('fresh', 's1-20k', 'sc-loop', 3, 'mlp_12_T4'), ('fresh', 's1-20k', 'sc-plain-param', 3, 'mlp_12_T4'),
          ('final', 's1-20k-rank', 'sc-loop', 3, 'lin_14_T3'), ('final', 's1-20k-rank', 'sc-plain-param', 3, 'lin_14_T3'),
          ('final', 's1-5k', 'sc-plain-flop', 4, 'mlp_12_T2'),
          ('w128_final', 's1-5k-w128', 'sc-plain-flop', 4, 'mlp_12_T2')],
}


def builder_recipe(rows, stage, protocol, arm, K, cfgname):
    rs = [r for r in rows if r.get('protocol') == protocol and r['stage'] == stage and r['arm'] == arm
          and r['K'] == K and r['cfg'] == cfgname]
    rec = {(r['opt'], r['lr'], r['steps'], r.get('tuning_val')) for r in rs}
    assert len(rec) == 1, (protocol, stage, arm, K, cfgname, rec)
    return rec.pop()


def main(argc: int, *argv: str) -> int:
    group = argv[1]
    C.setup(1)
    rec = vrec.VRec(f'rerun_{group}', [os.path.abspath(__file__), os.path.join(vrec.HERE, 'vrec.py')] + TP.CODE
                    + [os.path.join(vrec.CODE_DIR, 't3_r1.py'), os.path.join(vrec.CODE_DIR, 't3_extrap.py')])
    tasks = TP.Tasks()
    r1rows = vrec.builder('t3_pointer_r1')
    for kind, protocol, arm, K, cid in JOBS[group]:
        t0 = time.time()
        if kind == 's1':
            cfg = TP.parse_cfg(cid)
            v, i, j, TT = cfg
            keys = [(KK, s) for KK in (2, 3, 4) for s in TP.TUNE]
            mods = [TP.make_loop(cfg, W, s, D_IN) for KK, s in keys]
            metas = [dict(item='pointer', stage='s1', arm='sc-loop', width=W, K=KK, cfg=cid, variant=v, i=i, j=j,
                          T=TT, p=TP.S.p_of(v), depth=TP.L, opt='adam', lr=0.001, seed=s, task=f'pointer_n6_K{KK}',
                          repair='r1', rerun='r2') for KK, s in keys]
            TP.run_stack(rec, metas, mods, ['adam'] * 9, [0.001] * 9, keys, tasks, 20000, [5000, 20000],
                         read_test=False)
        elif kind == 's2':
            cfg = TP.parse_cfg(cid)
            meta0 = R.arm_meta(protocol, arm, cfg, K, 20000)
            keys, metas, kinds, lrs, mods = [], [], [], [], []
            for o, lr in TP.OPT_GRID:
                for s in TP.TUNE:
                    keys.append((K, s)); kinds.append(o); lrs.append(lr)
                    metas.append(dict(meta0, stage='s2', opt=o, lr=lr, seed=s, rerun='r2'))
                    mods.append(R.make_net(arm, cfg, s))
            TP.run_stack(rec, metas, mods, kinds, lrs, keys, tasks, 20000, [5000, 20000], read_test=False)
        elif kind in ('final', 'fresh'):
            cfg = TP.parse_cfg(cid)
            s1steps = 5000 if protocol == 's1-5k' else 20000
            meta0 = R.arm_meta(protocol, arm, cfg, K, s1steps)
            o, lr, st, tv = builder_recipe(r1rows, kind, protocol, arm, K, meta0['cfg'])
            seeds = TP.FINAL if kind == 'final' else FRESH
            metas = [dict(meta0, stage=kind, opt=o, lr=lr, seed=s, tuning_val=tv, rerun='r2') for s in seeds]
            mods = [R.make_net(arm, cfg, s) for s in seeds]
            TP.run_stack(rec, metas, mods, [o] * 10, [lr] * 10, [(K, s) for s in seeds], tasks, st, [st],
                         read_test=True)
        elif kind == 'w128_final':
            rows = vrec.builder('t3_pointer_r1_w128')
            o, lr, st, tv = builder_recipe(rows, 'final', protocol, arm, K, 'plain_d8')
            meta0 = dict(item='pointer', protocol=protocol, arm=arm, width=128, K=K, task=f'pointer_n6_K{K}',
                         matched_cfg=cid, cfg='plain_d8', variant='plain', depth=8, rerun='r2')
            metas = [dict(meta0, stage='final', opt=o, lr=lr, seed=s, tuning_val=tv) for s in TP.FINAL]
            mods = [C.MLP(D_IN, [128] * 8, TP.N, seed=s) for s in TP.FINAL]
            TP.run_stack(rec, metas, mods, [o] * 10, [lr] * 10, [(K, s) for s in TP.FINAL], tasks, st, [st],
                         read_test=True)
        elif kind == 'extrap_final':
            rows = vrec.builder('t3_extrap_r1')
            fr = [r for r in rows if r['stage'] == 'final']
            rec_set = {(r['opt'], r['lr'], r['steps'], r['tuning_val']) for r in fr}
            assert len(rec_set) == 1
            o, lr, st, tv = rec_set.pop()
            data = E.Data()
            d_in = data(TP.TUNE[0])['P']['d_in']
            mt0 = dict(item='extrap', arm='ex-plain-flop', width=E.W, c=0, matched_cfg='mlp_12', cfg='plain_d12',
                       variant='plain', depth=12, protocol='r1-flop-closest', rerun='r2')
            metas = [dict(mt0, stage='final', opt=o, lr=lr, seed=s, tuning_val=tv) for s in TP.FINAL]
            mods = [C.MLP(d_in, [E.W] * 12, E.N, seed=s) for s in TP.FINAL]
            E.run_stack(rec, metas, mods, [o] * 10, [lr] * 10, data, st, [st], read_test=True)
        TP.log(f'{group}: {kind} {protocol} {arm} K {K} {cid} done in {time.time() - t0:.0f}s')
    TP.log(f'group {group} finished')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
