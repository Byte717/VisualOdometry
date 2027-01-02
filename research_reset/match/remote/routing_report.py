"""How a trained expert model (remote/experts.py) routes the development photos: usage, collapse, divergence, and what the
routing follows (LIT_MOE.md section 5).  Evaluation only; nothing is trained.

    python -m research_reset.match.remote.routing_report --run NAME --source TRAINED_RUN [--limit N] [--permutations 200]

Loads the last weights of TRAINED_RUN, builds the model named in its result.json config, scores arkit_dev and hypersim_dev with
the camera estimated (protocol U) and records the routing of every routed module per photo.  Writes experiments/NAME/:
  result.json   status, identity, accounting (total / active parameters, approximate GFLOP), dev scores (U), file list
  routing.json  per module: usage (mean router probability and share of top-k assignments), entropy and effective number of the
                mean usage (exp of its entropy), mean per-token entropy, collapse indicator (largest expert share), expert weight
                divergence from the shared initialisation (relative distance ||W_e - W_0|| / ||W_0||, pairwise relative distance
                and cosine of the deltas W_e - W_0), mean pairwise cosine of expert outputs on the same tokens (C arms), and
                usage by dataset, by bins of the true fx / W, the median true depth and the image's edge density (terciles over
                the pooled dev photos; edges recorded), and by image region (thirds, centre vs border) for token / pixel routing;
                for every breakdown the mutual information between bin and expert (nats), within each dataset and pooled, with a
                label-permutation null (p-value; LIT_MOE.md section 5: routing that separates the datasets alone is not evidence)
  routing_<module>.csv   one row per photo: id, split, group, fx_over_w, median_depth, edge_density, scores, usage, regions
The initialisation is rebuilt as train.py built it (torch.manual_seed(seed), then the model, then the pretrained encoder), so
W_0 is exact for copies of pretrained FFNs and for copies of the randomly started scene MLP / head; if the pretrained file is
missing, divergence is left out and the reason recorded.  bench and train are imported inside main (they pull the data stack).
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

SPLITS = ('arkit_dev', 'hypersim_dev')
BIN_NAMES = ('low', 'mid', 'high')


# ---------------------------------------------------------------------------------------------------------------- pure helpers
def entropy(p, axis: int = -1):
    """Shannon entropy in nats along `axis` of a (batch of) distribution(s); zeros count as 0 log 0 = 0."""
    p = np.asarray(p, np.float64)
    p = p / np.clip(p.sum(axis, keepdims=True), 1e-300, None)
    with np.errstate(divide='ignore', invalid='ignore'):
        terms = np.where(p > 0, -p * np.log(p), 0.0)
    out = terms.sum(axis)
    return float(out) if np.ndim(out) == 0 else out


def effective_number(p) -> float:
    """exp(entropy): 1 when one expert takes everything, E when usage is uniform."""
    return float(np.exp(entropy(p)))


def usage_summary(weights) -> Dict:
    w = np.asarray(weights, np.float64)
    share = w / max(w.sum(), 1e-300)
    return {'share': share.tolist(), 'entropy': entropy(share), 'effective': effective_number(share), 'max_share': float(share.max())}


def tercile_edges(values) -> List[float]:
    v = np.asarray(values, np.float64)
    v = v[np.isfinite(v)]
    return [float(x) for x in np.quantile(v, [1 / 3, 2 / 3])] if v.size else [float('nan')] * 2


def bin_of(value: float, edges: Sequence[float]) -> str:
    if not np.isfinite(value) or not all(np.isfinite(edges)):
        return 'unknown'
    return BIN_NAMES[int(value > edges[0]) + int(value > edges[1])]


def region_masks(rows: int, cols: int) -> Dict[str, np.ndarray]:
    """Boolean rows x cols masks: horizontal thirds (top, middle, bottom), vertical thirds (left, centre_col, right), the centre
    cell of the 3 x 3 partition and its complement (border)."""
    r = (3 * np.arange(rows)) // rows
    c = (3 * np.arange(cols)) // cols
    R, C = np.meshgrid(r, c, indexing='ij')
    out = {name: R == i for i, name in enumerate(('top', 'middle', 'bottom'))}
    out.update({name: C == i for i, name in enumerate(('left', 'centre_col', 'right'))})
    out['centre'] = (R == 1) & (C == 1)
    out['border'] = ~out['centre']
    return out


def edge_density(image: np.ndarray, threshold: float = 0.1) -> float:
    """Share of pixels whose grey-level gradient magnitude (central differences, grey in [0, 1]) exceeds `threshold`."""
    grey = np.asarray(image, np.float64).mean(-1) / 255.0
    gy, gx = np.gradient(grey)
    return float((np.hypot(gx, gy) > threshold).mean())


def mutual_information(table) -> float:
    """I(bin; expert) in nats from a (bins x experts) table of non-negative weights."""
    t = np.asarray(table, np.float64)
    total = t.sum()
    if total <= 0:
        return 0.0
    p = t / total
    a, b = p.sum(1, keepdims=True), p.sum(0, keepdims=True)
    with np.errstate(divide='ignore', invalid='ignore'):
        terms = np.where(p > 0, p * np.log(p / (a * b)), 0.0)
    return float(max(terms.sum(), 0.0))


def _table(labels, usage) -> np.ndarray:
    names = sorted(set(labels))
    index = {n: i for i, n in enumerate(names)}
    t = np.zeros((len(names), usage.shape[1]))
    for lab, u in zip(labels, usage):
        t[index[lab]] += u
    return t


def mi_with_null(labels, usage, permutations: int = 200, seed: int = 0) -> Tuple[float, float]:
    """MI between per-photo labels and per-photo expert usage (photos x experts, rows summing to 1), and the p-value of a
    label-permutation null: (1 + #null >= observed) / (1 + permutations)."""
    labels, usage = np.asarray(labels), np.asarray(usage, np.float64)
    observed = mutual_information(_table(labels, usage))
    rng = np.random.default_rng(seed)
    null = [mutual_information(_table(rng.permutation(labels), usage)) for _ in range(permutations)]
    return observed, float((1 + sum(x >= observed - 1e-12 for x in null)) / (1 + permutations))


def divergence(weights: Sequence[torch.Tensor], initial: torch.Tensor) -> Dict:
    """Experts' flattened weights against their common initialisation W_0."""
    w0 = initial.detach().double().flatten()
    ws = [w.detach().double().flatten() for w in weights]
    norm = float(w0.norm()) or 1.0
    deltas = [w - w0 for w in ws]
    rel = [float(d.norm()) / norm for d in deltas]
    n = len(ws)
    dist = [[float((ws[i] - ws[j]).norm()) / norm for j in range(n)] for i in range(n)]

    def cos(a, b):
        den = float(a.norm() * b.norm())
        return float(a @ b) / den if den > 0 else 0.0
    return {'relative_distance': rel, 'pairwise_relative_distance': dist,
            'pairwise_delta_cosine': [[cos(deltas[i], deltas[j]) for j in range(n)] for i in range(n)]}


def routing_row(routing: Dict, grid: Optional[Tuple[int, int]] = None) -> Dict[str, float]:
    """Per-photo summary of one module's `last_routing` (batch of one photo): usage_e (mean probability), top_e (share of the
    top-k assignments), entropies, largest share, and top_<region>_e for token (class token left out) or pixel routing."""
    probs, ids, level = routing['probs'][0].double().numpy(), routing['ids'][0].numpy(), routing['level']
    e = probs.shape[-1]
    if level == 'token':
        probs, ids = probs[1:], ids[1:]                              # the class token has no place in the picture
        rows, cols = grid
        probs, ids = probs.reshape(rows, cols, e), ids.reshape(rows, cols, -1)
    flat_p, flat_i = probs.reshape(-1, e), ids.reshape(-1, ids.shape[-1])
    counts = np.stack([(flat_i == k).sum() for k in range(e)]).astype(np.float64) / flat_i.size
    usage = flat_p.mean(0)
    row = {'level': level, 'entropy_usage': entropy(usage), 'effective_usage': effective_number(usage),
           'entropy_token': float(np.mean(entropy(flat_p))), 'max_share': float(counts.max())}
    row.update({'usage_e%d' % k: float(usage[k]) for k in range(e)})
    row.update({'top_e%d' % k: float(counts[k]) for k in range(e)})
    if level in ('token', 'pixel'):
        for name, mask in region_masks(*probs.shape[:2]).items():
            sel = ids[mask].reshape(-1)
            for k in range(e):
                row['top_%s_e%d' % (name, k)] = float((sel == k).mean()) if sel.size else float('nan')
    return row


def breakdown(rows: List[Dict], key: str, experts: int, permutations: int) -> Dict:
    """Usage (top-k share) per value of rows[key], pooled and within each split, with MI and its permutation p-value."""
    out = {}
    for scope in ('pooled',) + SPLITS:
        chosen = [r for r in rows if scope == 'pooled' or r['split'] == scope]
        if not chosen:
            continue
        usage = np.array([[r['top_e%d' % k] for k in range(experts)] for r in chosen])
        labels = [str(r[key]) for r in chosen]
        per = defaultdict(lambda: np.zeros(experts))
        counts = defaultdict(int)
        for lab, u in zip(labels, usage):
            per[lab] += u
            counts[lab] += 1
        entry = {'photos': dict(counts), 'usage': {lab: (v / counts[lab]).tolist() for lab, v in per.items()}}
        if len(set(labels)) > 1:
            entry['mi_nats'], entry['p_permutation'] = mi_with_null(labels, usage, permutations)
        out[scope] = entry
    return out


def _regions(rows: List[Dict], experts: int) -> Dict:
    names = sorted({'_'.join(k.split('_')[1:-1]) for r in rows for k in r if k.startswith('top_') and k.count('_') >= 2})
    table = {n: [float(np.nanmean([r['top_%s_e%d' % (n, k)] for r in rows])) for k in range(experts)] for n in names}
    pairs = {'thirds_rows': ('top', 'middle', 'bottom'), 'thirds_cols': ('left', 'centre_col', 'right'),
             'centre_border': ('centre', 'border')}
    mi = {p: mutual_information(np.array([table[n] for n in ns])) for p, ns in pairs.items() if all(n in table for n in ns)}
    return {'usage': table, 'mi_nats_equal_weight': mi}


# ---------------------------------------------------------------------------------------------------------------- the job
def _expert_weights(model, name: str, module) -> List[Tuple[str, List[torch.Tensor]]]:
    """(part, one flat tensor per expert) for the parameters that the experts were copied into."""
    from research_reset.match.remote import experts as ex
    flat = lambda m: torch.cat([p.detach().flatten().cpu() for p in m.parameters()])
    if isinstance(module, ex.ExpertFFN):
        i = model.spec.blocks[[n for n, _ in model.routed_modules()].index(name)]
        listed = module.experts(model.backbone().blocks[i].mlp)
        return [('ffn', [flat(m) for m in listed])] if listed else []
    listed = list(getattr(module, 'experts', []))
    return [('branch', [flat(m) for m in listed])] if listed else []


def main(argc: int, *argv: str) -> int:
    from research_reset.match import bench, candidates as c, train, variants
    from research_reset.match.remote import experts as ex

    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--run', required=True)
    ap.add_argument('--source', required=True)
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--permutations', type=int, default=200)
    a = ap.parse_args(argv[1:])
    variants.BUILD.update(ex.BUILDERS)
    out = train.CAMPAIGN / 'experiments' / a.run
    out.mkdir(parents=True, exist_ok=True)
    trained = json.loads((train.CAMPAIGN / 'experiments' / a.source / 'result.json').read_text())
    cfg = trained['config']
    name = cfg['model']
    model = variants.BUILD[name]()
    saved = torch.load(train.RUNS / a.source / 'last.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(saved['model'])
    result = {'status': 'scoring', 'config': {'model': name, 'weights_of': a.source, 'seed': cfg.get('seed'), 'limit': a.limit,
                                              'protocol': 'dev photos, camera estimated (U)'},
              'code_sha256': train.code_digest(), 'accounting': ex.accounting(model), 'splits': {}, 'files': []}

    # the initialisation, rebuilt as train.py built it
    init_weights, init_note = {}, None
    try:
        torch.manual_seed(cfg.get('seed', 0))
        start = variants.BUILD[name]()
        path = train.RUNS / cfg['encoder'] if cfg.get('encoder') else train.DINO
        start.load_encoder(torch.load(path, map_location='cpu', weights_only=True))
        for mname, m in start.routed_modules():
            for part, ws in _expert_weights(start, mname, m):
                init_weights[(mname, part)] = ws[0]                 # every expert starts as the same copy
        del start
    except (FileNotFoundError, KeyError, RuntimeError) as err:
        init_note = 'initialisation not rebuilt: %s' % err

    device = bench.pick_device(None)
    model.to(device).eval()
    model.record_routing(True, probe=True)
    predict = train.predictor(model, device)
    modules = model.routed_modules()
    rows: Dict[str, List[Dict]] = {mname: [] for mname, _ in modules}
    cosines: Dict[str, List[np.ndarray]] = defaultdict(list)
    gates: Dict[str, float] = {}
    for split in SPLITS:
        scored = []
        for n, item in enumerate(bench.items(split, a.limit)):
            image, depth, K = item['image'], item['depth'], item['K']
            pred = predict(image, None)
            metrics = bench.image_metrics(pred, depth)
            valid = (depth >= bench.MIN_DEPTH) & (depth <= bench.MAX_DEPTH)
            photo = {'id': item['id'], 'split': split, 'group': item['group'], 'fx_over_w': float(K[0, 0] / image.shape[1]),
                     'median_depth': float(np.median(depth[valid])) if valid.any() else float('nan'),
                     'edge_density': edge_density(image)}
            if metrics is not None:
                scored.append({'id': item['id'], 'group': item['group'], **metrics})
                photo.update(metrics)
            grid = c._grid(torch.empty(1, 3, *image.shape[:2]), 1200)
            for mname, m in modules:
                r = m.last_routing
                rows[mname].append({**photo, **routing_row(r, grid)})
                if 'expert_cosine' in r:
                    cosines[mname].append(r['expert_cosine'].numpy())
                if 'gate' in r:
                    gates[mname] = float(r['gate'])
            if n % 50 == 0:
                print(a.run, split, n, flush=True)
        if scored:
            result['splits']['%s_U' % split] = {**bench.summarise(scored), 'protocol': 'U'}
        train.write(out / 'result.json', result)

    # bins over the pooled dev photos
    any_rows = next(iter(rows.values())) if rows else []
    edges = {key: tercile_edges([r[key] for r in any_rows]) for key in ('fx_over_w', 'median_depth', 'edge_density')}
    report = {'model': name, 'weights_of': a.source, 'bin_edges_terciles': edges,
              'fx_over_w_range': [float(np.nanmin([r['fx_over_w'] for r in any_rows])), float(np.nanmax([r['fx_over_w'] for r in any_rows]))]
              if any_rows else None, 'init_note': init_note, 'modules': {}}
    for mname, m in modules:
        mrows = rows[mname]
        for r in mrows:
            for key in edges:
                r[key + '_bin'] = bin_of(r[key], edges[key])
        experts = len([k for k in mrows[0] if k.startswith('usage_e')]) if mrows else 0
        top = np.array([[r['top_e%d' % k] for k in range(experts)] for r in mrows]) if mrows else np.zeros((0, experts))
        prob = np.array([[r['usage_e%d' % k] for k in range(experts)] for r in mrows]) if mrows else np.zeros((0, experts))
        entry = {'level': mrows[0]['level'] if mrows else None, 'photos': len(mrows),
                 'usage_top': usage_summary(top.sum(0)) if len(top) else None,
                 'usage_prob': usage_summary(prob.sum(0)) if len(prob) else None,
                 'entropy_token_mean': float(np.mean([r['entropy_token'] for r in mrows])) if mrows else None,
                 'collapse_max_share': float(top.mean(0).max()) if len(top) else None,
                 'by_dataset': breakdown(mrows, 'split', experts, a.permutations)['pooled'] if mrows else None,
                 'by_focal_bin': breakdown(mrows, 'fx_over_w_bin', experts, a.permutations),
                 'by_depth_bin': breakdown(mrows, 'median_depth_bin', experts, a.permutations),
                 'by_complexity_bin': breakdown(mrows, 'edge_density_bin', experts, a.permutations)}
        if mrows and entry['level'] in ('token', 'pixel'):
            entry['by_region'] = _regions(mrows, experts)
        if cosines.get(mname):
            entry['expert_output_cosine_mean'] = np.mean(cosines[mname], 0).tolist()
        if mname in gates:
            entry['soft_moe_gate'] = gates[mname]
        entry['divergence'] = {}
        for part, ws in _expert_weights(model, mname, m):
            if (mname, part) in init_weights:
                entry['divergence'][part] = divergence(ws, init_weights[(mname, part)])
        report['modules'][mname] = entry
        path = out / ('routing_%s.csv' % mname)
        keys = sorted({k for r in mrows for k in r}, key=lambda k: (k not in ('id', 'split', 'group'), k))
        with path.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(mrows)
        result['files'].append(path.name)
    train.write(out / 'routing.json', report)
    result['files'].append('routing.json')
    result['status'] = 'complete'
    train.write(out / 'result.json', result)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
