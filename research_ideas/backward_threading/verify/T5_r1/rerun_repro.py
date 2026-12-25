"""Reviewer T5 round 1: rerun with the BUILDER's code (code/t5_run.py, imported, unchanged), same 10-net stack
layout, records written only inside verify/T5_r1/. Nets are not saved (save=False).

Usage (from verify/T5_r1/):
  rerun_repro.py main     multiT and randT for add, lin, mlp at the T4c picks, seeds 0-9 (rerun_main.jsonl)
  rerun_repro.py extra    check-randT-e0 lin, check-multiT-w0 mlp, scalarK-randT lin, scalarK-multiT mlp
                          (rerun_extra.jsonl)
  rerun_repro.py long     post-hoc long20k-multiT mlp (20,000 steps, checkpoint at 5,000) (rerun_long.jsonl)
  rerun_repro.py alt      NOT in the SPEC (reviewer robustness test): multiT and randT at T4c's best-extrapolating
                          near-tied recipes, Adam 0.003 / 20,000 steps, for add, lin, mlp (alt_recipe.jsonl).
                          Question: is "extrapolation is lost" specific to the T4c picks?
  rerun_repro.py alt2     the same for mlp at Adam 0.003 / 5,000 (the unstacked T4c pick of verify/T4cd_r1).
Compare with compare_repro.py.
"""
import os
import sys

import vrec as V  # sets sys.path to the builder's code
import t5_run as R
import t3_extrap as E

HERE = V.HERE
CODE = R.CODE + [os.path.abspath(__file__), os.path.join(HERE, 'vrec.py')]


def main(argc: int, *argv: str) -> int:
    mode = argv[1]
    R.C.setup(1)
    data = R.X4.Data()
    if mode == 'main':
        rec = V.VRec('rerun_main', CODE)
        for scheme in ('randT', 'multiT'):
            for v in R.VARIANTS:
                R.run_variant(rec, data, scheme, scheme, v, False,
                              weights=(1.0 / R.N_READ,) * R.N_READ if scheme == 'multiT' else None, save=False)
    elif mode == 'extra':
        rec = V.VRec('rerun_extra', CODE)
        R.run_variant(rec, data, 'check-randT-e0', 'randT', 'lin', False, e_zero=True, save=False)
        R.run_variant(rec, data, 'check-multiT-w0', 'multiT', 'mlp', False, weights=(1.0, 0.0, 0.0, 0.0, 0.0),
                      save=False)
        R.run_variant(rec, data, 'scalarK-randT', 'randT', 'lin', True, save=False)
        R.run_variant(rec, data, 'scalarK-multiT', 'multiT', 'mlp', True, weights=(0.2,) * 5, save=False)
    elif mode == 'long':
        rec = V.VRec('rerun_long', CODE)
        R.STEPS_OVERRIDE = 20_000
        orig_tm = R.train_stack_multi

        def tm(mods, kinds, lrs, bf, steps, ckpts, *a, **kw):
            return orig_tm(mods, kinds, lrs, bf, steps, set(ckpts) | {5_000}, *a, **kw)
        R.train_stack_multi = tm
        R.run_variant(rec, data, 'long20k-multiT', 'multiT', 'mlp', False, weights=(0.2,) * 5, save=False)
    elif mode == 'alt':
        rec = V.VRec('alt_recipe', CODE)
        alt = ('adam', 0.003, 20000)
        R.t4c_recipe = lambda v: alt
        for scheme in ('multiT', 'randT'):
            for v in R.VARIANTS:
                R.run_variant(rec, data, f'alt-adam0.003-20k-{scheme}', scheme, v, False,
                              weights=(0.2,) * 5 if scheme == 'multiT' else None, save=False)
    elif mode == 'alt2':
        # mlp at Adam 0.003 / 5,000: the recipe an unstacked rerun of T4c picks for mlp (verify/T4cd_r1 B1)
        rec = V.VRec('alt_recipe', CODE)
        alt = ('adam', 0.003, 5000)
        R.t4c_recipe = lambda v: alt
        for scheme in ('multiT', 'randT'):
            R.run_variant(rec, data, f'alt-adam0.003-5k-{scheme}', scheme, 'mlp', False,
                          weights=(0.2,) * 5 if scheme == 'multiT' else None, save=False)
    else:
        raise SystemExit('mode: main | extra | long | alt | alt2')
    E.log('done')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
