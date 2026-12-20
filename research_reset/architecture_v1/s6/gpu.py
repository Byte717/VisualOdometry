"""Materialize one S6 configuration for the existing detached preflight/budget runner.

This only writes JSON. No network access, device allocation, data loading or training.
"""
from __future__ import annotations

import json
from pathlib import Path

from .assets import HERE
from .learn import ARMS


def build(stage, spec):
    """Strict subset of the S6 screen; keep all ordinary controls in the original trainer."""
    if stage not in ('short', 'extend'):
        raise ValueError(stage)
    cfg = json.loads((HERE.parents[1]/'configs/experiment_E1.json').read_text())
    tier = spec[stage]
    targets = tier['targets']
    if not 1 <= len(targets) <= 2 or not set(targets) <= set(spec['selected']) or len(spec['selected']) > 2:
        raise ValueError('Only screen the shortlisted candidates')
    arms = {'B1': cfg['arms']['B1'], 'L_high': {'research': {'token_factor': 2}}}
    for arm in tier['controls'] + targets:
        kwargs = ARMS[arm]
        if not kwargs or arm in arms:
            raise ValueError(arm)
        research = dict(variant='architecture_v1', backbone='vitl',
                        variant_kwargs=dict(kwargs, tune_blocks=4, tune_heads=True))
        if kwargs['mode'] == 'ordered':
            research['distribution_weight'] = .05
        arms[arm] = {'research': research}
    for arm in targets:
        arms['equal_'+arm] = {'research': {}, 'time_match': arm}
    training = cfg['training']
    training['freeze'] = ['encoder.backbone.'+part for part in (
        'patch_embed.*', 'cls_token', 'pos_embed', 'mask_token', 'blocks.[0-9].*', 'blocks.1[0-9].*')]
    training.update(global_batch=spec['global_batch'], num_tokens_range=[1728, 1728],
                    trainable='ViT-L blocks 20–23, final norm, projections, neck, all heads and any new adapter',
                    warmup_steps=min(40, tier['steps']//10))
    blocked = [r['dataset']+'/'+r['scene'] for r in json.loads((HERE/'groups.json').read_text())]
    evaluation = dict(cfg['eval'], zooms=[1.], n_per_dataset=tier['n_dev'], tokens=1728,
                      max_area=800000, exclude_groups=sorted(blocked))
    early = cfg['early_termination']
    early['futility']['applies_to'] = targets
    return dict(id='S6_'+stage, architecture_v1=True, backbone='vitl', seeds=tier['seeds'], training=training,
                arms=arms, tiers={stage: dict(steps=tier['steps'], eval_every=tier['every'], arms=list(arms))},
                eval=evaluation, early_termination=early, probe_arm='L_high', eval_probes=['L_high', *targets],
                budget=dict(cfg['budget'], reserve_fraction=.2, checkpoint_every=tier['every'],
                            max_hours=tier['max_hours']))


def main(argc: int, *argv: str) -> int:
    if argc != 3:
        raise SystemExit('Usage: -m research_reset.architecture_v1.s6.gpu short|extend NEW_CONFIG.json')
    cfg = build(argv[1], json.loads((HERE/'gpu.json').read_text()))
    with Path(argv[2]).open('x') as f:
        json.dump(cfg, f, indent=1)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
