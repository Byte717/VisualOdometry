"""Analysis of the E010-series screening runs: per-arm composites, paired per-image comparisons against B1 with
scene-clustered bootstrap CIs (each cohort image is its own scene), per-domain tables, zoom consistency, seeds,
and figures (comparison bars + training-loss curves).  Usage: screen_analysis.py exp=E010_screen_vitb scheme=scene5"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DOMAINS = ['nyu', 'diode_indoor', 'eth3d', 'kitti', 'diode_outdoor']
ARM_LABEL = {'B0': 'B0 pretrained', 'B1': 'B1 fine-tune', 'B1L': 'B1L fine-tune 2x steps', 'B2': 'B2 param-matched local', 'C1': 'C1 GLX full',
             'C2': 'C2 GLX no scale readout', 'C2b': 'C2b scale readout only', 'C3': 'C3 regional field', 'C4': 'C4 zoom-consistency',
             'C5': 'C5 GLX + zoom-consistency'}


def load(exp, scheme):
    p = ROOT / 'research_reset' / 'experiments' / exp / f'per_image_{scheme}.jsonl'
    runs = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    return runs


def domain_of(sid):
    return sid.rsplit('_', 1)[0]


def gather(runs):
    """arm -> seed -> sid -> row (each sid appears in exactly one fold)."""
    out = defaultdict(lambda: defaultdict(dict))
    meta = defaultdict(lambda: defaultdict(list))
    for r in runs:
        for sid, row in r['per_image'].items():
            out[r['arm']][r['seed']][sid] = row
        meta[r['arm']][r['seed']].append({'fold': r['fold'], 'train_s': r['train_s'], 'new_params': r['new_params'], 'curve': r['curve']})
    return out, meta


def comp(rows, key, cam):
    per = {}
    for d in DOMAINS:
        v = [r[cam][key] for sid, r in rows.items() if domain_of(sid) == d and r.get(cam) and key in r[cam]]
        if v:
            per[d] = float(np.mean(v))
    return float(math.exp(np.mean([math.log(x) for x in per.values()]))), per


SCENE = {}


def scene_of(sid):
    if not SCENE:
        sys.path.insert(0, str(ROOT))
        from research_reset.data import interface as DI
        for d, i, sc in DI.V5Cohort(exclude_locked=False).index():
            SCENE[f'{d}_{i:03d}'] = f'{d}/{sc}'
    return SCENE[sid]


def boot_rel(a, b, sids, n=4000, seed=0):
    """Relative change of the domain-balanced composite (geometric mean of per-domain means) of a vs b, with a
    scene-clustered bootstrap stratified by domain (scenes are resampled, all images of a scene move together)."""
    rng = np.random.default_rng(seed)
    dom = np.array([domain_of(s) for s in sids]); a = np.asarray(a); b = np.asarray(b)
    scn = np.array([scene_of(s) for s in sids])
    groups = {d: [np.where(scn == g)[0] for g in sorted(set(scn[dom == d]))] for d in DOMAINS}
    def stat(idx):
        ra, rb = [], []
        for d in DOMAINS:
            k = idx[dom[idx] == d]
            if len(k):
                ra.append(math.log(a[k].mean())); rb.append(math.log(b[k].mean()))
        return math.exp(np.mean(ra) - np.mean(rb)) - 1
    base = stat(np.arange(len(sids)))
    bs = []
    for _ in range(n):
        # stratified resampling within domain (scene-clustered: one image per scene)
        idx = np.concatenate([np.concatenate([groups[d][j] for j in rng.integers(len(groups[d]), size=len(groups[d]))])
                              for d in DOMAINS if groups[d]])
        bs.append(stat(idx))
    return base, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def main(argc: int, *argv: str) -> int:
    opts = dict(a.split('=', 1) for a in argv[1:] if '=' in a)
    exp, scheme = opts.get('exp', 'E010_screen_vitb'), opts.get('scheme', 'scene5')
    ref = opts.get('ref', 'B1')
    runs = load(exp, scheme)
    data, meta = gather(runs)
    out_dir = ROOT / 'research_reset' / 'experiments' / exp
    lines, table = [], {}
    arms = [a for a in ['B0', 'B1', 'B1L', 'B2', 'C1', 'C2', 'C2b', 'C3', 'C4', 'C5'] if a in data]
    for arm in arms:
        for seed, rows in sorted(data[arm].items()):
            n = len(rows)
            cu, pu = comp(rows, 'abs_rel', 'U'); ck, pk = comp(rows, 'abs_rel', 'K')
            co, _ = comp(rows, 'absrel_opt', 'U'); cd1 = comp(rows, 'd1', 'U')[0]
            z = [abs(r['zoom_delta']) for r in rows.values() if 'zoom_delta' in r]
            rec = {'n': n, 'composite_U': cu, 'composite_K': ck, 'composite_shape_U': co, 'composite_d1_U': cd1,
                   'zoom_abs_delta': float(np.mean(z)) if z else None, 'per_domain_U': pu, 'per_domain_K': pk,
                   'new_params': meta[arm][seed][0]['new_params'], 'train_s_mean': float(np.mean([m['train_s'] for m in meta[arm][seed]]))}
            if arm != ref and ref in data and seed in data[ref]:
                sids = sorted(set(rows) & set(data[ref][seed]))
                for cam in ('U', 'K'):
                    a = [rows[s][cam]['abs_rel'] for s in sids]; b = [data[ref][seed][s][cam]['abs_rel'] for s in sids]
                    rec[f'vs_{ref}_{cam}'] = boot_rel(a, b, sids)
                    rec[f'frac_images_improved_{cam}'] = float(np.mean(np.array(a) < np.array(b)))
                a = [rows[s]['U']['absrel_opt'] for s in sids]; b = [data[ref][seed][s]['U']['absrel_opt'] for s in sids]
                rec[f'vs_{ref}_shape_U'] = boot_rel(a, b, sids)
                zs = [s for s in sids if 'zoom_delta' in rows[s] and 'zoom_delta' in data[ref][seed][s]]
                za = np.array([abs(rows[s]['zoom_delta']) for s in zs]); zb = np.array([abs(data[ref][seed][s]['zoom_delta']) for s in zs])
                rec[f'paired_zoom_abs_delta_rel_vs_{ref}'] = float(za.mean() / zb.mean() - 1) if len(zs) else None
                worst = {}
                for d in DOMAINS:
                    ks = [s for s in sids if domain_of(s) == d]
                    worst[d] = float(np.mean([rows[s]['U']['abs_rel'] for s in ks]) / np.mean([data[ref][seed][s]['U']['abs_rel'] for s in ks]) - 1)
                rec[f'per_domain_rel_vs_{ref}_U'] = worst
            table[f'{arm}/s{seed}'] = rec
            s = (f"{ARM_LABEL.get(arm, arm):28s} s{seed} n={n} U {cu:.4f} K {ck:.4f} shape {co:.4f} zoom|Δ| {rec['zoom_abs_delta'] or float('nan'):.3f}"
                 f" params {rec['new_params']:>8d}")
            if f'vs_{ref}_U' in rec:
                u, k, sh = rec[f'vs_{ref}_U'], rec[f'vs_{ref}_K'], rec[f'vs_{ref}_shape_U']
                s += (f" | vs {ref}: U {u[0]:+.1%} [{u[1]:+.1%},{u[2]:+.1%}] K {k[0]:+.1%} [{k[1]:+.1%},{k[2]:+.1%}]"
                      f" shape {sh[0]:+.1%} | paired zoom|Δ| {rec[f'paired_zoom_abs_delta_rel_vs_{ref}']:+.1%} | worst domain {max(rec[f'per_domain_rel_vs_{ref}_U'].values()):+.1%}")
            lines.append(s)
    (out_dir / f'summary_{scheme}.json').write_text(json.dumps(table, indent=1))
    (out_dir / f'summary_{scheme}.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    # Figures
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    labels = [a for a in arms]
    for ax, key, title in zip(axes, ('composite_U', 'composite_K', 'zoom_abs_delta'),
                              ('composite raw AbsRel, unknown K', 'composite raw AbsRel, known focal', 'held-out mean |Δ| under 1.5x zoom (log)')):
        vals = [[table[k][key] for k in table if k.startswith(a + '/')] for a in labels]
        means = [np.mean(v) for v in vals]
        ax.bar(range(len(labels)), means, color=['grey' if a.startswith('B') else 'tab:blue' for a in labels])
        for i, v in enumerate(vals):
            ax.scatter([i] * len(v), v, color='k', s=10, zorder=3)
        ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels); ax.set_title(title, fontsize=9)
        lo = min(min(v) for v in vals); hi = max(max(v) for v in vals)
        ax.set_ylim(lo - 0.15 * (hi - lo + 1e-9), hi + 0.15 * (hi - lo + 1e-9))
    fig.suptitle(f'{exp} {scheme}: MEASURED on {len(next(iter(data[arms[0]].values())))} exposed images (MacBook; frozen ViT-B encoder; dots = seeds; y-axes truncated)')
    fig.savefig(ROOT / 'research_reset' / 'figures' / f'fig_{exp}_{scheme}_comparison.png', dpi=130, bbox_inches='tight')
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4))
    curves = {}
    for arm in arms:
        if arm == 'B0':
            continue
        cs = [np.array(m['curve']) for seed in meta[arm] for m in meta[arm][seed] if m['curve']]
        if cs:
            L = min(len(c) for c in cs)
            mean = np.mean([c[:L] for c in cs], axis=0)
            k = 5
            sm = np.convolve(mean, np.ones(k) / k, mode='valid')
            ax.plot(sm, label=arm); curves[arm] = mean.tolist()
    ax.set_xlabel('optimiser step'); ax.set_ylabel('training loss (mean over folds/seeds, smoothed)'); ax.legend(fontsize=8)
    ax.set_title(f'{exp} {scheme}: training loss (MEASURED)')
    fig.savefig(ROOT / 'research_reset' / 'figures' / f'fig_{exp}_{scheme}_loss_curves.png', dpi=130, bbox_inches='tight')
    plt.close(fig)
    (ROOT / 'research_reset' / 'figures' / f'fig_{exp}_{scheme}_data.json').write_text(json.dumps({'table': table, 'curves': curves}))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
