"""T06: Z of the five fixes without NYU (mean of the other four families), rule-5 interval, seed of the run. Read-only."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT / 'research_autonomy/code/x12'))
import numpy as np
import stage_a_a as A


def main(argc: int, *argv: str) -> int:
    e020 = ROOT / 'research_reset/experiments/E020_camera_consistency'
    t = A.read_records(e020 / 'records_moge2_vitl.jsonl')[0]
    one, draws = t.ones(), 10000
    sep = {f: A.draw_counts(t.S[f], draws, [A.SEED, 0, i]) for i, f in enumerate(A.FAMS)}
    keep = [i for i, f in enumerate(A.FAMS) if f != 'nyu']
    q = A.read_fixes(t, one, False)['Z'][keep].mean(0)[:, 0]
    var = []
    for h in A.FAMS:
        blocks = [A.read_fixes(t, {**one, h: sep[h][s:s + A.BLOCK]}, False)['Z'][keep].mean(0) for s in range(0, draws, A.BLOCK)]
        var.append(np.concatenate([np.broadcast_to(b, (len(A.FIXES), b.shape[1])) for b in blocks], -1).var(-1))
    lo, hi, df = A.interval(q, np.stack(var), [t.S[f] for f in A.FAMS], 95)
    for j, n in enumerate(A.FIXES):
        print(f'{n:15s} Z without NYU {q[j]:+.4f} [{lo[j]:+.4f}, {hi[j]:+.4f}]')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
