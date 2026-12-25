"""Review T1_r1: summary of rerun_w*.jsonl (from-scratch reruns) and alt_lo_adapter_w*.jsonl (HT3 sensitivity).
Usage: summarize_rerun.py
"""
import collections
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(os.path.dirname(BT), 'partition_gradient', 'code'))
import common as C  # noqa: E402


def jl(p):
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def main(argc: int, *argv: str) -> int:
    rows = jl(os.path.join(HERE, 'rerun_w0.jsonl')) + jl(os.path.join(HERE, 'rerun_w1.jsonl'))
    print('## Reruns from scratch')
    print('errors:', sum(r['kind'] == 'error' for r in rows))
    b = [r for r in rows if r['kind'] == 'base']
    print(f"base nets retrained: {len(b)}; weights bit-equal to cached .pt: {sum(r['weights_bit_equal'] for r in b)}; "
          f"val equal to record: {sum(bool(r['eq_val']) for r in b)}; test equal (final bases): "
          f"{sum(bool(r['eq_test']) for r in b if r['eq_test'] is not None)}/{sum(r['eq_test'] is not None for r in b)}")
    f = [r for r in rows if r['kind'] == 'ft']
    by = collections.Counter((r['stage'], r['arch']) for r in f)
    print(f'fine-tune runs: {len(f)} {dict(by)}')
    for k in ('eq_val', 'eq_test', 'eq_val0', 'eq_base_val'):
        print(f'  {k}: {sum(bool(r[k]) for r in f)}/{len(f)}')
    print(f"  params / trainable / MACs equal to record: "
          f"{sum(r['params'] == r['b_params'] and r['trainable'] == r['b_trainable'] and r['macs'] == r['b_macs'] for r in f)}/{len(f)}")
    arms = collections.Counter((r['arch'], r['arm']) for r in f if r['stage'] == 'final')
    tasks = collections.Counter((r['arch'], r['arm'], r['task']) for r in f if r['stage'] == 'final')
    print(f'  final runs per (arch, arm): {dict(arms)}; min per (arm, task) for mlp64: '
          f"{min(v for k, v in tasks.items() if k[0] == 'mlp64')}")
    zp = [r for r in f if r['arm'] in ('lo-loop', 'ft-adapter', 'lo-adapter', 'ft-noloop', 'ft-deeper')
          or (r['arm'] == 'ft-loop' and not r['cfg'].startswith('variant=rep'))]
    print(f"  zero-path arms: step-0 max |logit - base logit| over val: max {max(r['step0_max_logit_diff'] for r in zp):.3g} "
          f"(n = {len(zp)}); val0 == base val: {sum(r['val0'] == r['base_val'] for r in zp)}/{len(zp)}")
    nz = [r for r in f if r not in zp]
    print(f"  rep / random-path arms: step-0 max logit diff min {min(r['step0_max_logit_diff'] for r in nz):.3g} (n = {len(nz)})")
    rp = [r for r in f if r['arm'] == 'ft-loop-random' and 'variant=mlp' in r['cfg']]
    print(f"  ft-loop-random (mlp path): path bit-identical after training: {sum(bool(r['random_path_frozen']) for r in rp)}/{len(rp)}")
    lo = [r for r in f if r['arm'].startswith('lo-')]
    print(f"  lo- arms: base bit-identical after training: {sum(bool(r['lo_base_frozen']) for r in lo)}/{len(lo)}")
    dv = [r for r in f if r['b_diverged']]
    print(f"  builder-diverged runs reproduced: {[(r['stage'], r['arch'], r['task'], r['seed'], r['cfg'][:24], r['val'], r['test'], r['eq_val']) for r in dv]}")
    z = [r for r in rows if r['kind'] == 'zs']
    print(f"zero-shot evaluations: {len(z)}; val and test equal: {sum(r['eq_acc'] for r in z)}; max ratio rel diff "
          f"{max(r['ratio_rel_diff'] for r in z):.2e}; base test equal: {sum(r['base_test'] == r['b_base_test'] for r in z)}")

    alt = jl(os.path.join(HERE, 'alt_lo_adapter_w0.jsonl')) + jl(os.path.join(HERE, 'alt_lo_adapter_w1.jsonl'))
    if alt:
        print('\n## HT3 sensitivity: lo-adapter with the lo-loop pick\'s j and kind (j = 5, lin)')
        fin = {}
        for l in open(os.path.join(BT, 'results', 't1_final.jsonl')):
            r = json.loads(l)
            fin[(r['arch'], r['task'], r['arm'], r['seed'])] = r
        for task in ('global', 'digits2', 'digits10'):
            fa = {r['seed']: r for r in alt if r['phase'] == 'final' and r['task'] == task}
            if len(fa) < 10:
                print(f'- {task}: final incomplete ({len(fa)})')
                continue
            r0 = fa[0]
            d = [100 * (fin[('mlp64', task, 'lo-loop', s)]['test'] - fa[s]['test']) for s in range(10)]
            d_b = [100 * (fin[('mlp64', task, 'lo-loop', s)]['test'] - fin[('mlp64', task, 'lo-adapter', s)]['test'])
                   for s in range(10)]
            ci, cib = C.paired_ci(d), C.paired_ci(d_b)
            mk = lambda c: 'WORKS' if c['mean'] >= 0.5 and c['lo'] > 0 else ('FAILS' if c['hi'] < 0.5 else 'UNCLEAR')
            print(f"- {task}: alt adapter stage-2 pick {r0['lr']}/{r0['steps']} (mean val {r0['picked_s2_val']:.4f}); "
                  f"lo-loop - alt adapter: {ci['mean']:+.2f} [{ci['lo']:+.2f}, {ci['hi']:+.2f}] {ci['wins']}/10 {mk(ci)}; "
                  f"alt adapter mean test {np.mean([fa[s]['test'] for s in range(10)]):.4f}; builder's: "
                  f"{cib['mean']:+.2f} [{cib['lo']:+.2f}, {cib['hi']:+.2f}] {mk(cib)}")
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
