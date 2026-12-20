"""Materialize one explicit architecture stage for the existing preflight and budget runner."""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).parent


def experiment(stage, fusion='gate'):
    plan = json.loads((HERE/'screen.json').read_text())
    tier = plan['stages'][stage]
    if fusion not in ('gate', 'attention'):
        raise ValueError(fusion)
    if stage == 'fusion' and fusion == 'attention':
        tier['arms'][-1] = 'attention'
        for arm in ('matched', 'Btiles', 'shared', 'coarse', 'no_scale'):
            plan['variants'][arm]['mode'] = fusion
    base = json.loads((HERE.parent/'configs/experiment_E1.json').read_text())
    arms = {'B1': base['arms']['B1']}
    for name in tier['arms'][1:]:
        if name == 'equal':
            arms[name] = {'research': {}, 'time_match': tier['arms'][-1]}
            continue
        opts = plan['variants'][name]
        r = {'variant': 'architecture_v1', 'variant_kwargs': dict(opts, tune_blocks=4, tune_heads=True)}
        if opts['mode'] == 'ordered' and name != 'no_ce':
            r['distribution_weight'] = .05
        arms[name] = {'research': r}
    early = base['early_termination']
    early['futility']['applies_to'] = [k for k in arms if k not in ('B1', 'equal')]
    tr = base['training']
    tr.update(num_tokens_range=[1200, 1200], warmup_steps=40)
    return dict(id=f'S5_{stage}_{tier["arms"][-1]}', architecture_v1=True,
                seeds=plan['seeds'], training=tr, arms=arms, tiers={stage: tier},
                budget=dict(base['budget'], checkpoint_every=tier['eval_every'], reserve_fraction=.2),
                early_termination=early, eval=dict(base['eval'], zooms=[1.0], n_per_dataset=12),
                probe_arm=tier['arms'][-1] if stage != 'screen' else 'attention')


def main(argc: int, *argv: str) -> int:
    if argc not in (3, 4):
        raise SystemExit('Usage: -m research_reset.architecture_v1.config STAGE OUTPUT.json [gate|attention]')
    cfg = experiment(argv[1], *argv[3:])
    with Path(argv[2]).open('x') as f:
        json.dump(cfg, f, indent=2)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
