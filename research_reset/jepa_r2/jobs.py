"""Write the queue for runqueue.py from the gate results.

  python -m research_reset.jepa_r2.jobs
Order: the screen (scarce labels, one seed; PREREG.md rule 1) with the decisive comparisons first, then the separate tables:
all labels for plain and the established designs, and DINOv2-B against V-JEPA 2.1 ViT-B."""
from __future__ import annotations

import json

from research_reset.jepa_r2 import config, data
from research_reset.jepa_r2.arms import registry

FIRST = ['plain', 'photo_warp', 'ema_view_depth', 'stereo_pseudo_depth', 'jepa_motion', 'jepa_dir', 'jepa_render', 'latent_warp',
         'sweep_agree', 'masked_transport', 'plane_votes', 'match_scale', 'moge_like', 'distcond', 'metric3d_like']
ALL_LABELS = ['plain', 'da2metric', 'moge_like', 'metric3d_like', 'unidepth_like', 'bins', 'distcond']
ENCODERS = [('dinov2-base', 'dinob'), ('vjepa21-base', 'vjepa21b'), ('dinov2-base+balanced', 'dinob_bal'), ('vjepa21-base+balanced', 'vjepa21b_bal')]


def main() -> int:
    exp = config.CAMPAIGN / 'experiments'
    gate = json.loads((exp / 'JEPA-G2_overfit' / 'result.json').read_text())['arms']
    g3 = json.loads((exp / 'JEPA-G3_weights' / 'result.json').read_text())
    if g3['data_digest'] != data.manifest_digest():
        raise SystemExit('G3 was measured on other data: run calibrate again')
    weights = g3['arms']
    if not gate.get('plain', {}).get('pass') or 'plain' in g3['failed']:
        raise SystemExit('plain, the reference, did not pass its checks')
    arms = registry()
    order = FIRST + sorted(n for n in arms if n not in FIRST)
    jobs, left_out = [], {}

    def add(arm, name, labelled, *more):
        args = ['--labelled', labelled, *more]
        if arms[arm].needs_pairs:
            args += ['--weight', f"{weights[arm]['weight']:.6g}"]
        jobs.append({'name': name, 'arm': arm, 'args': args})

    for arm in order:
        if arm in g3['failed']:
            left_out[arm] = g3['failed'][arm]
        elif not gate.get(arm, {}).get('pass'):
            left_out[arm] = 'failed or missed the learning check (G2)'
        elif arms[arm].needs_pairs and arm not in weights:
            left_out[arm] = 'no weight from G3'
        else:
            add(arm, f'{arm}__scarce__s0', 'train_scarce')
    for arm in ALL_LABELS:
        if arm not in left_out:
            add(arm, f'{arm}__all__s0', 'train')
    for encoder, tag in ENCODERS:
        add('plain', f'plain__scarce__s0__{tag}', 'train_scarce', '--encoder', encoder)

    (config.CAMPAIGN / 'manifests').mkdir(parents=True, exist_ok=True)
    (config.CAMPAIGN / 'manifests' / 'jobs.json').write_text(json.dumps(jobs, indent=1))
    (config.CAMPAIGN / 'manifests' / 'left_out.json').write_text(json.dumps(left_out, indent=1))
    print(len(jobs), 'jobs;', len(left_out), 'arms left out', left_out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
