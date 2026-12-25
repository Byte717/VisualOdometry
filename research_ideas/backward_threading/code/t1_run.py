"""T1.2-T1.4: fine-tuning with a loop, its controls, and loop-only training (SPEC.md T1).
Usage: t1_run.py <stage> <arch> <regime> <worker> <n_workers> [arm ...]
  stage   s1     stage 1 on the tuning seeds at lr 0.01 / 2000 steps (val only):
                 ft: 'ft-loop' over the 64 configurations; lo: 'lo-loop' over 52 and 'lo-adapter' over 8
          s2     stage 2 grid lr {0.003, 0.01, 0.03} x steps {1000, 2000} on the tuning seeds (val only) for the
                 stage-1 pick and its controls (same grid for every arm)
          final  every arm at its stage-2 pick on the final seeds 0-9 (val and test, test read once)
          full   (descriptive, mlp64) ft-loop, all 64 configurations, final seeds, lr 0.01 / 2000 steps, plus
                 ft-noloop at the same lr / steps as its reference
          fresh  the given arms at their final picks on fresh seeds 10-19 (val and test)
  regime  ft | lo | all (mlp32 / res64: ft only, arms ft-loop and ft-noloop: the HT2 repeat)
Rows go to results/t1_<stage>.jsonl, one per run.
"""
import tcommon as T
from tcommon import C
import t1_lib as L

SCRIPT = 't1_run.py'


def arms_for(arch, task, regime, s1rows):
    """[(arm, cfg, extra)] for stage 2 / final, from the stage-1 picks."""
    out = []
    if regime in ('ft', 'all'):
        cfg, mean = L.pick_config(s1rows, arch, task, 'ft-loop', L.ft_configs())
        ctr = L.controls_from_pick(cfg)
        names = L.FT_ARMS if arch == 'mlp64' else ['ft-loop', 'ft-noloop']
        for a in names:
            out.append((a, ctr[a], dict(picked=L.cfg_key(cfg), picked_s1_val=mean)))
    if regime in ('lo', 'all') and arch == 'mlp64':
        cfg, mean = L.pick_config(s1rows, arch, task, 'lo-loop', L.lo_configs())
        out.append(('lo-loop', cfg, dict(picked=L.cfg_key(cfg), picked_s1_val=mean)))
        cfg, mean = L.pick_config(s1rows, arch, task, 'lo-adapter', L.lo_adapter_configs())
        out.append(('lo-adapter', cfg, dict(picked=L.cfg_key(cfg), picked_s1_val=mean)))
    return out


def items(stage, arch, regime, arm_filter):
    rec = L.base_recipes()
    its = []
    if stage == 's1':
        for task in L.TASKS:
            for s in L.TUNE:
                if regime in ('ft', 'all'):
                    its += [(task, s, 'ft-loop', c, None) for c in L.ft_configs()]
                if regime in ('lo', 'all') and arch == 'mlp64':
                    its += [(task, s, 'lo-loop', c, None) for c in L.lo_configs()]
                    its += [(task, s, 'lo-adapter', c, None) for c in L.lo_adapter_configs()]
        return [(t, s, a, c, L.S1_RECIPE, e, rec[(arch, t)], False) for (t, s, a, c, e) in its]
    if stage == 'full':
        # descriptive table; ft-noloop at the same lr / steps is its same-recipe reference
        assert arch == 'mlp64'
        return [(t, s, a, c, L.S1_RECIPE, None, rec[(arch, t)], True)
                for t in L.TASKS for s in L.FINAL for (a, c) in [('ft-noloop', {})] + [('ft-loop', c) for c in
                                                                                     L.ft_configs()]]
    s1rows = L.read_rows('t1_s1')
    s2rows = L.read_rows('t1_s2') if stage in ('final', 'fresh') else []
    out = []
    for task in L.TASKS:
        for arm, cfg, extra in arms_for(arch, task, regime, s1rows):
            if arm_filter and arm not in arm_filter:
                continue
            if stage == 's2':
                out += [(task, s, arm, cfg, g, extra, rec[(arch, task)], False) for g in L.S2_GRID for s in L.TUNE]
            else:
                (lr, st), mean, ckey = L.pick_recipe(s2rows, arch, task, arm)
                assert ckey == L.cfg_key(cfg), (ckey, L.cfg_key(cfg))
                ex = dict(extra, picked_lr=lr, picked_steps=st, picked_s2_val=mean)
                seeds = L.FINAL if stage == 'final' else L.FRESH
                out += [(task, s, arm, cfg, (lr, st), ex, rec[(arch, task)], True) for s in seeds]
    return out


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    stage, arch, regime, w, n = argv[1], argv[2], argv[3], int(argv[4]), int(argv[5])
    arm_filter = set(argv[6:])
    rec = T.Recorder(f't1_{stage}', L.code_paths(SCRIPT))
    have = L.done_keys(L.read_rows(f't1_{stage}'))
    its = items(stage, arch, regime, arm_filter)
    print(f'{stage} {arch} {regime}: {len(its)} items, worker {w}/{n}', flush=True)
    k_run = 0
    for k, (task, s, arm, cfg, (lr, st), extra, recipe, read_test) in enumerate(its):
        if k % n != w or L.row_key(stage, arch, task, s, arm, cfg, lr, st) in have:
            continue
        r = L.run_arm(rec, stage, arch, task, s, arm, cfg, lr, st, recipe, read_test, extra)
        k_run += 1
        if 'error' in r:
            print('ERROR', task, s, arm, L.cfg_key(cfg), r['error'], flush=True)
        if k_run % 25 == 0:
            print(f'{k_run} done; last {task} {s} {arm} {L.cfg_key(cfg)} lr={lr} st={st} val={r.get("val")} '
                  f'{r["train_s"]}s', flush=True)
    print(f'EXIT {stage} {arch} {regime} worker {w}: {k_run} runs', flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
