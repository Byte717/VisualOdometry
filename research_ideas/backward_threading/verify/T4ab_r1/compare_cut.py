"""Review T4ab round 1: compare my T4b rebuilds and probes (rerun_cut_w*.jsonl, rerun_fresh.jsonl,
rerun_tune.jsonl) with the builder's rows (results/t4ab_cut.jsonl, t4ab_fresh.jsonl, t4ab_curve.jsonl), and print
the HT12 confound measurements. Usage: compare_cut.py"""
import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
RES = os.path.join(ROOT, 'results')


def load(p):
    out = []
    for q in sorted(glob.glob(p)):
        with open(q) as f:
            out += [json.loads(l) for l in f if l.strip()]
    return out


def rel(a, b):
    a, b = np.atleast_1d(np.array(a, float)), np.atleast_1d(np.array(b, float))
    if a.shape != b.shape:
        return float('inf')
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-12))) if a.size else 0.0


def compare(mine, theirs, curve, label, fresh=False):
    th = {(r['source'] if not fresh else 'T2', r['arm'], r['task'], r['seed']): r for r in theirs}
    cv = {(r['source'], r['arm'], r['task'], r['seed']): r for r in curve}
    n = dict(rows=0, errors=0, match_rec=0, weights_eq=0, acc_eq=0, acc_n=0, val_eq=0, val_n=0, curve_eq=0, curve_n=0,
             T1_plain=0)
    worst = {k: 0.0 for k in ('fp_ratio', 'fb_ratio', 'znorm', 'zstep_rel', 'path')}
    for r in mine:
        n['rows'] += 1
        if 'error' in r:
            n['errors'] += 1
            continue
        key = (r['src'], r['arm'], r['task'], r['seed'])
        t = th[key]
        n['match_rec'] += int(r['match_rec'])
        n['weights_eq'] += int(bool(r['weights_eq_builder']))
        for T, a in t['test_by_T'].items():
            n['acc_n'] += 1
            n['acc_eq'] += int(r['test_by_T'][T] == a)
        for T, a in (t.get('val_by_T', {}) if 'val_by_T' in r else {}).items():
            n['val_n'] += 1
            n['val_eq'] += int(r['val_by_T'][T] == a)
        c = cv.get(('T2fresh' if fresh else r['src'], r['arm'], r['task'], r['seed']))
        if c is not None:
            for T, a in c['test_by_T'].items():
                n['curve_n'] += 1
                n['curve_eq'] += int(r['test_by_T'][T] == a)
        n['T1_plain'] += int(r.get('T1_eq_plain_base', False))
        if 'fp_ratio' in r and 'fp_ratio' in t:
            worst['fp_ratio'] = max(worst['fp_ratio'], rel(r['fp_ratio'], t['fp_ratio']))
            worst['fb_ratio'] = max(worst['fb_ratio'], rel(r['fb_ratio'], t['fb_ratio']))
            worst['znorm'] = max(worst['znorm'], rel(r['znorm'], t['znorm']))
            worst['zstep_rel'] = max(worst['zstep_rel'], rel(r['zstep_rel'], t['zstep_rel']))
            for k, v in r['path'].items():
                worst['path'] = max(worst['path'], rel(v, t['path'][k]))
    print(label, n)
    print('   max relative difference of my probes vs the builder:', {k: f'{v:.3g}' for k, v in worst.items()})


def main(argc: int, *argv: str) -> int:
    curve = load(os.path.join(RES, 't4ab_curve.jsonl'))
    mine = load(os.path.join(HERE, 'rerun_cut_w*.jsonl'))
    compare(mine, load(os.path.join(RES, 't4ab_cut.jsonl')), curve, 'final (120 nets)')
    fr = load(os.path.join(HERE, 'rerun_fresh.jsonl'))
    if fr:
        compare(fr, load(os.path.join(RES, 't4ab_fresh.jsonl')), curve, 'fresh (40 nets)', fresh=True)
        for r in fr:
            if r.get('diverged'):
                print('   diverged fresh net', r['task'], r['seed'], r.get('diverged_step'), r['test_by_T'])
    tu = load(os.path.join(HERE, 'rerun_tune.jsonl'))
    if tu:
        print('tuning-stage rows:', len(tu), 'val equal', sum(r['match_val'] for r in tu),
              'train equal (T2)', sum(r.get('match_train', False) for r in tu if r['src'] == 'T2tune'), 'of',
              sum(r['src'] == 'T2tune' for r in tu))
        for r in tu:
            print('  ', r['src'], r['arm'], r['task'], r['seed'], r['lr'], r['steps'], r['match_val'])
    # HT12 confound: how far did fine-tuning move anything?
    print('\nHT12 context (T1 ft-loop, mean over seeds 0-9):')
    print('| task | variant | base train acc before | loss at step 0 | |grad path| | |grad base| | base weights rel. change | final loss |')
    for task in ('planted', 'global', 'digits2', 'digits10'):
        rs = [r for r in mine if r['src'] == 'T1' and r['arm'] == 'ft-loop' and r['task'] == task]
        gp = [r['grad_path0'] for r in rs if r['grad_path0'] is not None]
        print(f"| {task} | {rs[0]['cfg']['variant']} | {np.mean([r['base_train_acc'] for r in rs]):.4f} | "
              f"{np.mean([r['loss0'] for r in rs]):.3g} | {np.mean(gp) if gp else float('nan'):.3g} | "
              f"{np.mean([r['grad_base0'] for r in rs]):.3g} | {np.mean([r['base_rel_change'] for r in rs]):.4f} | "
              f"{np.mean([r['final_loss'] for r in rs]):.3g} |")
    print('lo-loop base weights rel. change (must be 0):',
          sorted({round(r['base_rel_change'], 12) for r in mine if r['src'] == 'T1' and r['arm'] == 'lo-loop'}))
    print('EXIT compare_cut 0')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
