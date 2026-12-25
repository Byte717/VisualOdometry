"""T4d exploratory follow-ups, decided AFTER seeing the T4d finals (not pre-registered; labelled as such).

Usage (from code/):  t4cd_hard_extra.py fresh | long
  fresh  the best loop (mlp_23_T6), plain-param (plain_d7) and plain-same (plain_d5) at their picked recipes on
         fresh seeds 10-19 (T3 ran the same kind of check for its small HT8 effects).
  long   the same three arms at their picked recipes (all Adam 0.003) for 80,000 steps instead of 20,000, seeds 0-9,
         because every one of them picked the largest step count of the grid; val at 20,000, 40,000 and 80,000
         steps, test at 80,000 only. Built-in check: the 20,000-step checkpoint equals the recorded 20,000-step final
         (same stack, constant lr), val compared exactly.
Rows: results/t4cd_hard_extra.jsonl. Everything else is t4cd_hard.py (imported).
"""
import os
import time

import tcommon as T
from tcommon import C
import t4cd_lib as LB
import t4cd_hard as H

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = H.CODE + [os.path.abspath(__file__)]
REC = 't4cd_hard_extra'
FRESH = list(range(10, 20))
log = H.log


def arms():
    v, picks, deps = H.pick_mode()
    out = [(H.loop_cfg(v), (lambda s, v=v: H.make_loop(v, s)), (lambda v=v, **kw: H.meta_loop(v, **kw)))]
    for arm in ('hd-plain-param', 'hd-plain-same'):
        d = deps[arm]
        out.append((f'plain_d{d}', (lambda s, d=d: H.make_plain(d, s)),
                    (lambda d=d, arm=arm, **kw: H.meta_plain(d, arms=[arm], matched_loop=H.loop_cfg(v), **kw))))
    return out


def run(protocol):
    rec = T.Recorder(REC, CODE)
    tasks = H.Tasks()
    done = {(r['protocol'], r['cfg'], r['seed']) for r in LB.read(REC) if 'error' not in r}
    for cfg, model_fn, meta_fn in arms():
        o, lr, st, tot, _ = H.pick_cfg(cfg)
        seeds = FRESH if protocol == 'fresh' else LB.FINAL
        steps = st if protocol == 'fresh' else 4 * st
        ckpts = [st] if protocol == 'fresh' else [st, 2 * st, 4 * st]
        seeds = [s for s in seeds if (protocol, cfg, s) not in done]
        if not seeds:
            continue
        metas = [meta_fn(stage=protocol, protocol=protocol, opt=o, lr=lr, seed=s, tuning_val_count=tot,
                         picked_steps=st) for s in seeds]
        mods = [model_fn(s) for s in seeds]
        t0 = time.time()
        H.run_stack(rec, metas, mods, [o] * len(seeds), [lr] * len(seeds), [(H.KK, s) for s in seeds], tasks, steps,
                    ckpts, read_test=True)
        log(f'{protocol} {cfg} {o} {lr} {steps} steps: {time.time() - t0:.0f}s')


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    if argv[1] not in ('fresh', 'long'):
        raise SystemExit('mode: fresh | long')
    run(argv[1])
    log('done')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
