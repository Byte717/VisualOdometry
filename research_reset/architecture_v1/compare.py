"""Matched, single-RGB endpoint comparison on the prepared development split only.

Pass the run root, prepared/ parent, device and completed arm directory names (one seed).
Keep depths in host memory, only one model on device. Reuse the same masks across arms.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from research_reset.evaluation import dev_eval
from research_reset.evaluation.metrics import score, composite
from research_reset.training.run_experiment import load_data_config
from research_reset.training.trainer import build_model
from .branches import verify_moge
from .model import ma


def matched(samples, predictions):
    rows = []
    for idx, sample in enumerate(samples):
        gt = torch.from_numpy(sample.depth)
        valid = torch.from_numpy(sample.valid)
        masks = {k: valid & ps[idx].isfinite() & (ps[idx] > 0) for k, ps in predictions.items()}
        common = torch.stack(list(masks.values())).all(0)
        for name, ps in predictions.items():
            metrics = score(ps[idx], common, gt, valid)
            if metrics:
                ratio = ps[idx][common].double()/gt[common].double()
                metrics['abs_log_scale'] = float(abs(np.median(ratio.log().numpy())))
            if metrics and sample.dataset == 'Argoverse2':
                metrics['edge_f1'] = None   # no dense discontinuity labels
            rows.append(dict(arm=name, dataset=sample.dataset, scene=sample.scene, sample_id=sample.sample_id,
                             native_valid=int(masks[name].sum()), gt_valid=int(valid.sum()),
                             common_valid=int(common.sum()), failed=metrics is None,
                             **{k: (metrics or {}).get(k) for k in ('abs_rel', 'aligned_abs_rel', 'edge_f1', 'abs_log_scale')}))
    return rows


def main(argc: int, *argv: str) -> int:
    if argc < 6:
        raise SystemExit('Usage: -m research_reset.architecture_v1.compare RUN DATA DEVICE OUTPUT.json B1_s0 [ARM_s0 ...]')
    run, data = Path(argv[1]), Path(argv[2])
    device, output, names = argv[3], Path(argv[4]), argv[5:]
    if output.exists():
        raise FileExistsError(output)
    families = [d['name'] for d in load_data_config(data)['datasets']]
    prepared = data/'prepared'
    run_plan = json.loads((run/'plan.json').read_text())
    primary = 'moge2_'+run_plan.get('backbone', 'vitb')
    plan = run_plan.get('eval', {})
    frames = dev_eval.dev_frames(prepared, families, plan.get('n_per_dataset', 12),
                                 exclude_groups=plan.get('exclude_groups', ()))
    samples = [dev_eval._prep(dev_eval.load_instance(prepared, f), plan.get('max_area', 400_000)) for f in frames]
    if {s.dataset for s in samples} != set(families):
        raise ValueError('Missing dev family; stage the complete registered cohort first')
    precision = 'mixed_bf16' if device.startswith('cuda') else 'fp32'
    predictions = {}
    for name in ('vitb', 'vitl', *names):
        if name in ('vitb', 'vitl'):
            path = ma.CHECKPOINTS['moge2_'+name]
            verify_moge(path, name)
            cfg = {'research': {'init_checkpoint': str(path), 'precision': precision}}
        else:
            root = run/'arms'/name
            if json.loads((root/'done.json').read_text())['state'] != 'completed':
                raise ValueError(f'{name} incomplete')
            cfg = json.loads((root/'config.json').read_text())
            cfg['research'].update(init_checkpoint=str(ma.CHECKPOINTS[primary]),
                                   gradient_checkpointing=False, precision=precision)
        model, _ = build_model(cfg, device)
        if name in names:
            model.load_state_dict(torch.load(root/'final_model.pt', weights_only=True, map_location='cpu'), strict=True)
        model.eval()
        tokens = plan.get('tokens', 1800) * cfg['research'].get('token_factor', 1)
        predictions[name] = [torch.from_numpy(dev_eval._infer(model, s, tokens, device)[0]) for s in samples]
        del model
    predictions['ensemble'] = [torch.where((a > 0) & (b > 0), (a*b).sqrt(), torch.inf)
                               for a, b in zip(predictions['vitb'], predictions['vitl'])]
    rows = matched(samples, predictions)
    report = dict(protocol='common U raw planar metres; aligned_abs_rel is oracle median only',
                  frames=frames, device=device, precision=precision, rows=rows, raw_composite={})
    if not any(r['failed'] for r in rows):
        for name in predictions:
            means = {f: np.mean([r['abs_rel'] for r in rows if r['arm'] == name and r['dataset'] == f])
                     for f in families}
            report['raw_composite'][name] = composite(means)
    with output.open('x') as fh:
        json.dump(report, fh, allow_nan=False, indent=1)
    return 0 if report['raw_composite'] else 1


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
