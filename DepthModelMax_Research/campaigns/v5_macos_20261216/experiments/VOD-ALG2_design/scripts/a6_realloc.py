"""Reconstruct the W-ridge global OBS allocation from the stored per-unit increments (score_obs) and the per-block
currency (obs_blocks.csv energy), then re-run the merge under alternative currencies at the SAME budget."""
import json, sys, numpy as np, pandas as pd, heapq
H = '/Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/.scratch/v5_macos_20261216/vod/harness/VOD-E018_wridge_plan/'
E = '/Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/VOD-E018_wridge_plan/'
z = np.load(H + 'neuron_stats.npz'); S = z['score_obs']                      # (24, 4096), inf = never removed
ob = pd.read_csv(E + 'obs_blocks.csv'); energy = dict(zip(ob.block, ob.energy))
bk = pd.read_csv(E + 'block_keep.csv'); ref = bk[bk.name == 'Wobs-global+ridge'].sort_values('block').mlp_keep.values
paths = {}
for k in range(24):
    fin = np.isfinite(S[k]); idx = np.where(fin)[0]; o = np.argsort(S[k, idx], kind='stable'); paths[k] = (idx[o], S[k, idx[o]])
def merge(scale, n_total=24 * 1695):
    ptr = {k: 0 for k in paths}; heap = [(paths[k][1][0] / scale[k], k) for k in range(24)]; heapq.heapify(heap)
    keep = np.full(24, 4096); left = n_total
    while left > 0 and heap:
        _, k = heapq.heappop(heap); keep[k] -= 1; ptr[k] += 1; left -= 1
        if ptr[k] < len(paths[k][0]): heapq.heappush(heap, (paths[k][1][ptr[k]] / scale[k], k))
    return keep
rec = merge({k: energy[k] for k in range(24)})
print('reconstructed == registered:', bool((rec == ref).all()), 'max diff', int(np.abs(rec - ref).max()))
mono = [bool(np.all(np.diff(paths[k][1]) >= -1e-12)) for k in range(24)]
print('paths monotone:', sum(mono), '/ 24')
ls = json.load(open('/private/tmp/claude-502/s/825626827942/scratchpad/alg2/ls_rows.json'))
ls2 = np.array([r[2] for r in ls])                                              # MoGe ls2^2 mean, block 1..24
cur = {}
cur['relative (registered global)'] = {k: energy[k] for k in range(24)}
cur['absolute, unweighted (global_raw)'] = {k: 1.0 for k in range(24)}
cur['absolute x ls2^2 (residual write)'] = {k: 1.0 / ls2[k] for k in range(24)}
extra = {}
if len(sys.argv) > 1:      # per-block GN weights from the pilot: json {block(1-based): weight}
    w = json.load(open(sys.argv[1]))
    for name, ww in w.items():
        cur[name] = {k: 1.0 / (ls2[k] * ww[str(k + 1)]) for k in range(24)}
out = {}
for name, sc in cur.items():
    keep = merge(sc); out[name] = keep.tolist()
    print(f'{name:45s}', ' '.join(f'{v:4d}' for v in keep), ' sum', keep.sum())
print('registered global                            ', ' '.join(f'{v:4d}' for v in ref))
json.dump(out, open('/private/tmp/claude-502/s/825626827942/scratchpad/alg2/a6_realloc.json', 'w'))
# parameter accounting
emb, norm, blk = 2_008_064, 2_048, 12_598_272
mlp = lambda m: 2049 * m + 1024
for name, keep in [('registered', ref)] + list(out.items()):
    trunk = emb + norm + sum(blk - mlp(4096) + mlp(int(m)) for m in keep)
    print(f'trunk params {name:40s} {trunk:,}')
# W-ridge-L6 control: blocks 19-24 (1-based) kept at full width, the same total removals merged over blocks 1-18
def merge_subset(scale, blocks, n_total=24 * 1695):
    ptr = {k: 0 for k in blocks}; heap = [(paths[k][1][0] / scale[k], k) for k in blocks]; heapq.heapify(heap)
    keep = np.full(24, 4096); left = n_total
    while left > 0 and heap:
        _, k = heapq.heappop(heap); keep[k] -= 1; ptr[k] += 1; left -= 1
        if ptr[k] < len(paths[k][0]): heapq.heappush(heap, (paths[k][1][ptr[k]] / scale[k], k))
    assert left == 0
    return keep
k6 = merge_subset({k: energy[k] for k in range(24)}, list(range(18)))
print('L6 (relative currency, blocks 1-18 only)    ', ' '.join(f'{v:4d}' for v in k6), ' sum', k6.sum())
trunk = emb + norm + sum(blk - mlp(4096) + mlp(int(m)) for m in k6); print(f'trunk params L6 {trunk:,}')
out['L6'] = k6.tolist(); json.dump(out, open('/private/tmp/claude-502/s/825626827942/scratchpad/alg2/a6_realloc.json', 'w'))
