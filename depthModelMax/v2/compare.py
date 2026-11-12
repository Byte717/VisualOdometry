"""Side-by-side comparison of finished V2 runs (written by ./scripts/max ablate, usable on any run dirs).

  python -m depthModelMax.v2.compare --out comparison.md RUN_A RUN_B ...

Reads each run's ``config.json`` (head, schedule timings, training peak VRAM),
``eval/eval_v2_refined.json`` (official held-out splits, written by
``--final-eval``) and, when present, ``eval_sweep/eval_v2_refined.json``
(accuracy vs number of queries). Prints and writes one Markdown report. It
only reports measurements; it does not rank the methods.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SPLITS = ('nyu/test', 'diode/val_indoor', 'diode/val_outdoor', 'hypersim/test', 'vkitti2/val')


def _load(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def _f(v, digits=4):
    return f'{v:.{digits}f}' if isinstance(v, (int, float)) else '-'


def summarize(run: Path) -> dict:
    cfg = _load(run / 'config.json') or {}
    ev = _load(run / 'eval' / 'eval_v2_refined.json') or {}
    sweep = _load(run / 'eval_sweep' / 'eval_v2_refined.json') or {}
    timings = (cfg.get('schedule') or {}).get('timings', {})
    t3 = timings.get('3') or timings.get(3) or timings.get('2') or timings.get(2) or {}
    best = None
    vpath = run / 'logs' / 'validation.jsonl'
    if vpath.exists():
        rows = [json.loads(line) for line in vpath.read_text().splitlines() if line.strip()]
        rows = [r for r in rows if 'score' in r]
        best = min(rows, key=lambda r: r['score']) if rows else None
    return {'run': run.name, 'head': (cfg.get('model_config') or {}).get('head'), 'ablation': (cfg.get('args') or {}).get('ablation'),
            'params': ev.get('params'), 'train_step_s': t3.get('step_s'), 'train_peak_gib': t3.get('peak_gib'),
            'splits': ev.get('splits', {}), 'sweep': sweep.get('query_sweep'), 'best_val': best}


def markdown(rows: list[dict]) -> str:
    lines = ['# V2 head comparison', '',
             'Same backbone, data, crop, batch, init, and step budget per run (see each run\'s config.json). '
             'Measurements only; differences within run-to-run noise have not been estimated (single seed).', '',
             '| run | head | params | train s/step | train peak GiB | best val score (mean AbsRel) |',
             '|---|---|---:|---:|---:|---:|']
    for r in rows:
        bv = r['best_val']
        params = f'{r["params"]:,}' if isinstance(r['params'], int) else '-'
        lines.append(f'| {r["run"]} | {r["head"]} | {params} | {_f(r["train_step_s"], 3)} | '
                     f'{_f(r["train_peak_gib"], 1)} | {_f(bv["score"]) if bv else "-"} |')
    for split in SPLITS:
        if not any(isinstance(r['splits'].get(split), dict) for r in rows):
            continue
        lines += ['', f'## {split}', '',
                  '| run | AbsRel | RMSE m | d1 | edge AbsRel | edge F1 | ratio-map MSE | fit AbsRel (soft) | fit AbsRel (hard) | ms/img | VRAM GiB |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for r in rows:
            s = r['splits'].get(split)
            if not isinstance(s, dict):
                continue
            m, b = s.get('metric', {}), s.get('boundary', {})
            dec = s.get('metric_by_decode', {})
            lines.append(f'| {r["run"]} | {_f(m.get("abs_rel"))} | {_f(m.get("rmse"), 3)} | {_f(m.get("d1"))} | '
                         f'{_f(b.get("edge_abs_rel"))} | {_f(b.get("edge_f1"), 3)} | {_f(s.get("ratio_mse"), 5)} | '
                         f'{_f(dec.get("soft", {}).get("abs_rel"))} | {_f(dec.get("hard", {}).get("abs_rel"))} | '
                         f'{_f(s.get("latency_ms_median"), 1)} | {_f(s.get("peak_inference_vram_gib"), 2)} |')
    swept = [r for r in rows if r['sweep']]
    if swept:
        lines += ['', '## Accuracy vs number of queries (first 100 images per split; soft fit before refiner / refined)', '',
                  '| run | split | queries | fit AbsRel | refined AbsRel | refined d1 | ratio MSE | ms/img |',
                  '|---|---|---:|---:|---:|---:|---:|---:|']
        for r in swept:
            for split, by_q in r['sweep'].items():
                for q, v in sorted(by_q.items(), key=lambda kv: int(kv[0])):
                    lines.append(f'| {r["run"]} | {split} | {q} | {_f(v.get("soft", {}).get("abs_rel"))} | '
                                 f'{_f(v.get("refined", {}).get("abs_rel"))} | {_f(v.get("refined", {}).get("d1"))} | '
                                 f'{_f(v.get("ratio_mse"), 5)} | {_f(v.get("latency_ms_median"), 1)} |')
    return '\n'.join(lines) + '\n'


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('runs', nargs='+', type=Path)
    p.add_argument('--out', type=Path)
    a = p.parse_args(argv)
    text = markdown([summarize(r) for r in a.runs])
    print(text)
    if a.out:
        a.out.write_text(text)
    return 0


if __name__ == '__main__':
    sys.exit(main())
