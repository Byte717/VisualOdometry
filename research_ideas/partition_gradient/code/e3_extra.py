"""E3 extra diagnostics (NOT pre-registered; read-only on results/e3_importance.jsonl, final seeds only).

1. Per-net mean profiles across layers of the main scores and truths.
2. LCA bookkeeping: completeness of the 10-step val-gradient integral (whole run and after 10% of training)
   and the share of U_va that was earned in the first 10% of training.
3. Depth-free test: within each layer, z-score a score and G across the final seeds, then Spearman over all
   (layer, seed) pairs. This asks whether a seed in which layer l looks more "useful" also has a less /
   more compressible layer l, with the depth / size pattern removed. CI: bootstrap over seeds.
"""
import numpy as np

import common as C
import e3_importance as E3


def zs(a):
    a = np.asarray(a, float)
    sd = a.std(0)
    sd[sd == 0] = 1.0
    return (a - a.mean(0)) / sd


def main(argc: int, *argv: str) -> int:
    rows = [r for r in C.read_jsonl('e3_importance') if r.get('kind') == 'score']
    by = {}
    for r in rows:
        by[(r['net'], r['seed'])] = r
    nets = list(E3.NETS)
    seeds = list(E3.FINAL_SEEDS)
    print('## Mean per-layer profiles (final seeds 0-9)\n')
    for net in nets:
        fr = [by[(net, s)] for s in seeds]
        print(f'**{net}** layer shapes {fr[0]["layer_shapes"]}\n')
        print('| quantity | ' + ' | '.join(f'L{l}' for l in range(len(fr[0]['layer_shapes']))) + ' |')
        print('|---|' + '---|' * len(fr[0]['layer_shapes']))
        for k in ('U_va', 'U_va_late', 'U_tr', 'gn', 'taylor', 'fisher', 'gsnr'):
            v = np.mean([r['scores'][k] for r in fr], 0)
            print(f'| {k} | ' + ' | '.join(f'{x:.3g}' for x in v) + ' |')
        for k in ('G_rank', 'G_prune'):
            v = np.mean([r['truth'][k] for r in fr], 0)
            print(f'| {k} (acc drop) | ' + ' | '.join(f'{x:.3f}' for x in v) + ' |')
        for k in ('erank', 'srank'):
            v = np.mean([r['baselines'][k] for r in fr], 0)
            print(f'| {k} | ' + ' | '.join(f'{x:.3g}' for x in v) + ' |')
        print()
    print('## LCA bookkeeping (final seeds; median over seeds)\n')
    print('| net | dL_val whole run | sum U_va_trap_b err (rel) | dL_val after 10% | late err (rel) | '
          'share of sum U_va earned in first 10% |')
    print('|---|---|---|---|---|---|')
    for net in nets:
        fr = [by[(net, s)] for s in seeds]
        dl = [r['info']['val_loss_end'] - r['info']['val_loss_start'] for r in fr]
        dll = [r['info']['val_loss_end'] - r['info']['val_loss_at_late_start'] for r in fr]
        e = [r['completeness_rel_err'] for r in fr]
        el = [r['info']['completeness_late_rel_err'] for r in fr]
        share = [(sum(r['scores']['U_va']) - sum(r['scores']['U_va_late'])) / sum(r['scores']['U_va']) for r in fr]
        print(f'| {net} | {np.median(dl):+.3f} | {np.median(e):.2f} | {np.median(dll):+.4f} | {np.median(el):.3f} | '
              f'{np.median(share):.2f} |')
    print()
    print('## Depth-free (within-layer, across-seed) Spearman, final seeds\n')
    print('| net | score | vs G_rank [95% CI] | vs G_prune [95% CI] |')
    print('|---|---|---|---|')
    rng = np.random.default_rng(0)
    for net in nets:
        fr = [by[(net, s)] for s in seeds]
        for k in ('U_va', 'U_va_late', 'U_tr', 'taylor', 'gn', 'fisher'):
            cells = []
            for t in ('G_rank', 'G_prune'):
                S = zs([r['scores'][k] for r in fr])  # (seeds, layers)
                G = zs([r['truth'][t] for r in fr])
                L = S.shape[1]
                keep = [l for l in range(L) if np.std([r['truth'][t][l] for r in fr]) > 0]
                S, G = S[:, keep], G[:, keep]
                rho = C.spearman(S.flatten(), G.flatten())
                boots = []
                for _ in range(2000):
                    idx = rng.integers(0, len(fr), len(fr))
                    a, b = S[idx].flatten(), G[idx].flatten()
                    if np.all(a == a[0]) or np.all(b == b[0]):
                        continue
                    boots.append(C.spearman(a, b))
                lo, hi = np.quantile(boots, [0.025, 0.975])
                cells.append(f'{rho:+.3f} [{lo:+.3f}, {hi:+.3f}] (n={S.size})')
            print(f'| {net} | {k} | ' + ' | '.join(cells) + ' |')
    print()
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
