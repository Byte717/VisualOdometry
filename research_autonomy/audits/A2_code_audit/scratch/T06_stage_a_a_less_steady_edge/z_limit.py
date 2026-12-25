"""T06: many-draw / other-key limit of the Z interval of the five fixes (stage_a_a.py), MoGe-2 ViT-L. Read-only."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT / 'research_autonomy/code/x12'))
import numpy as np
import stage_a_a as A


def main(argc: int, *argv: str) -> int:
    model = argv[1] if argc > 1 else 'moge2_vitl'
    draws = int(argv[2]) if argc > 2 else 10000
    seeds = [int(s) for s in argv[3].split(',')] if argc > 3 else [A.SEED]
    e020 = ROOT / 'research_reset/experiments/E020_camera_consistency'
    leave = {i for m in A.MODELS for i in A.read_records(e020 / f'records_{m}.jsonl')[2]}
    t = A.read_records(e020 / f'records_{model}.jsonl', leave)[0]
    sc = [t.S[f] for f in A.FAMS]
    for seed in seeds:
        sep = {f: A.draw_counts(t.S[f], draws, [seed, 0, i]) for i, f in enumerate(A.FAMS)}
        point, var, _ = A.fix_draws(t, sep, None, absrel=False)
        lo, hi, df = A.interval(point['Zmean'], var['Zmean'], sc, 95)
        dlo, dhi, _ = A.interval(point['Dmean'], var['Dmean'], sc, 95)
        print(f'seed {seed} draws {draws}')
        for j, name in enumerate(A.FIXES):
            w = hi[j] - lo[j]
            print(f'  {name:15s} Z {point["Zmean"][j]:+.5f} [{lo[j]:+.5f}, {hi[j]:+.5f}] df {df[j]:.1f}  hi+5%w {hi[j] + .05 * w:+.5f}'
                  f'  var/fam ' + ' '.join(f'{v:.2e}' for v in var['Zmean'][:, j]))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
