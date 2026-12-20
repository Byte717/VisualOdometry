"""Training-curve figures with their data (csv) for session-4 runs. Usage: make_figures.py run_id [run_id ...]  -> figures/curves_<run>.png + .csv"""
import json
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

S4 = Path(__file__).resolve().parents[1]


def smooth(x, k=10):
    x = np.asarray(x, float)
    if len(x) < k:
        return x
    return np.convolve(np.pad(x, (k // 2, k - 1 - k // 2), mode='edge'), np.ones(k) / k, mode='valid')


def curves(run_id):
    rows = [json.loads(l) for l in (S4 / 'experiments' / run_id / 'metrics.jsonl').read_text().splitlines()]
    tr = {}
    for r in rows:
        if r['kind'] == 'train':
            tr[r['step']] = r
    tr = [tr[k] for k in sorted(tr)]
    mon = {}
    for r in rows:
        if r['kind'] == 'monitor':
            mon[r['step']] = r
    mon = [mon[k] for k in sorted(mon)]
    fig, ax = plt.subplots(2, 3, figsize=(16, 8))
    st = [r['step'] for r in tr]
    ax[0, 0].plot(st, [r.get('loss', np.nan) for r in tr], alpha=.3); ax[0, 0].plot(st, smooth([r.get('loss', np.nan) for r in tr]), label='loss')
    ax[0, 0].plot(st, smooth([r.get('metric', np.nan) for r in tr]), label='L_metric'); ax[0, 0].plot(st, smooth([r.get('rel', np.nan) for r in tr]), label='L_rel (SI)')
    for k in ('distill', 'pts', 'cons', 'cam'):
        if any(k in r for r in tr):
            ax[0, 0].plot(st, smooth([r.get(k, np.nan) for r in tr]), label=k)
    ax[0, 0].set_yscale('log'); ax[0, 0].legend(fontsize=7); ax[0, 0].set_title('training loss terms (smoothed 10)')
    ms = [r['step'] for r in mon]
    for k, lab in (('rel_U', 'AbsRel U'), ('rel_K', 'AbsRel K'), ('rel_aligned_U', 'aligned AbsRel U'), ('rel_si_geom_U', 'SI geometry U')):
        ax[0, 1].plot(ms, [100 * r[k] for r in mon], 'o-', label=lab)
    ax[0, 1].plot(ms, [100 * r['worst_family_rel_U'] for r in mon], 's--', label='worst family (U)')
    ax[0, 1].axhline(0, c='k', lw=.5); ax[0, 1].set_ylabel('% vs T0 on held-in monitor groups'); ax[0, 1].legend(fontsize=7); ax[0, 1].set_title('monitor (fit-family groups withheld from fitting)')
    gk = sorted({k for r in tr for k in r['grad'] if k not in ('gmax', 'nonfinite_tensors')})
    for k in gk:
        ax[0, 2].plot(st, smooth([r['grad'].get(k, np.nan) for r in tr]), label=k)
    ax[0, 2].set_yscale('log'); ax[0, 2].legend(fontsize=7); ax[0, 2].set_title('gradient norm by module (pre-clip)')
    ur = [(r['step'], r['update_ratio']) for r in tr if r.get('update_ratio')]
    for k in sorted({k for _, u in ur for k in u}):
        ax[1, 0].plot([s for s, _ in ur], [u.get(k, np.nan) for _, u in ur], label=k)
    ax[1, 0].set_yscale('log'); ax[1, 0].legend(fontsize=7); ax[1, 0].set_title('||dtheta||/||theta|| per optimizer step')
    ax[1, 1].plot(st, [r['lr'] for r in tr]); ax[1, 1].set_title('learning rate (first group)')
    ax2 = ax[1, 1].twinx(); ax2.plot(st, smooth([r['sec'] for r in tr]), c='r'); ax2.set_ylabel('s / step', color='r')
    ax[1, 2].plot(st, [r.get('mps_driver_gb', np.nan) for r in tr], label='MPS driver GB'); ax[1, 2].plot(st, [r['rss_mb'] / 1e3 for r in tr], label='peak RSS GB')
    ax[1, 2].plot(st, [r['swap_mb'] / 1e3 for r in tr], label='swap GB'); ax[1, 2].legend(fontsize=7); ax[1, 2].set_title('memory')
    for a in ax.ravel():
        a.set_xlabel('optimizer step')
    fig.suptitle(run_id); fig.tight_layout()
    (S4 / 'figures').mkdir(exist_ok=True)
    fig.savefig(S4 / 'figures' / f'curves_{run_id}.png', dpi=110); plt.close(fig)
    with open(S4 / 'figures' / f'curves_{run_id}.csv', 'w') as f:
        f.write('step,loss,metric,rel,gnorm,lr,sec,images_total\n')
        for r in tr:
            f.write(f'{r["step"]},{r.get("loss","")},{r.get("metric","")},{r.get("rel","")},{r["grad"]["total"]},{r["lr"]},{r["sec"]},{r["images_total"]}\n')
    with open(S4 / 'figures' / f'monitor_{run_id}.json', 'w') as f:
        json.dump(mon, f, indent=1)


if __name__ == '__main__':
    for r in sys.argv[1:]:
        curves(r)
