"""Model-free dry check of the E030 (HYB221) and TB0 command lines: heal.build_parser + check_x_args only (reads the
campaign records read-only; loads no model; writes nothing)."""
import json
import sys


def main(argc: int, *argv: str) -> int:
    from research_reset.vodepth import heal as H
    R = '/Users/Shared/Code/Projects/VisualOdometry'
    X = f'{R}/DepthModelMax_Research/campaigns/v5_macos_20261216/experiments'
    common = ['--manifest', f'{R}/DepthModelMax_Research/.scratch/v5_macos_20261216/vod/data/native/frames.jsonl',
              '--trunk-source', 'moge-vitl', '--layout', 'X', '--objective', 'heads', '--mask-weight-max', '1',
              '--lr', '2e-5', '--warmup', '50', '--accum', '4', '--updates', '250', '--reads', '0,100,250',
              '--harness-reads', '--no-probe-reads', '--seed', '0', '--device', 'mps']
    runs = dict(
        HYB221=['--student-spec', f'tied:{X}/VOD-E018_wridge_plan:ps:mlp={X}/VOD-E024_composed_cap/composed.json:'
                f'wplan={X}/VOD-E018_wridge_plan:wname=Wobs-global+ridge:wblocks=0',
                '--student-ref', f'{X}/VOD-E024_eval/vitl-F9r101w+ps+rm1d9abaa5e2+mp4236ae27d8+wb0_dev',
                '--match-trainable', '27965440'],
        TB0=['--student-spec', f'tied:{X}/VOD-E014_harness_plan:ps:map={X}/VOD-E020_wf_ps/rank_map.json:'
             f'wplan={X}/VOD-E018_wridge_plan:wname=Wobs-global+ridge:wblocks=0',
             '--student-ref', f'{X}/VOD-E023_eval/vitl-F9r101w+ps+rma7b4c1693e+wb0_dev', '--adapter-rank', '0'],
        TB0_match=['--student-spec', f'tied:{X}/VOD-E014_harness_plan:ps:map={X}/VOD-E020_wf_ps/rank_map.json:'
                   f'wplan={X}/VOD-E018_wridge_plan:wname=Wobs-global+ridge:wblocks=0',
                   '--student-ref', f'{X}/VOD-E023_eval/vitl-F9r101w+ps+rma7b4c1693e+wb0_dev',
                   '--match-trainable', '27965440'])
    out = {}
    for name, extra in runs.items():
        a = H.build_parser().parse_args(['run', '--exp-dir', '/nonexistent/VOD-E030_dry', *common, *extra])
        try:
            i = H.check_x_args(a)
            out[name] = dict(role=i['role'], label=i['spec'].label, ref_sha=i['ref_backbone_sha256'][:16],
                             sizing={k: i['sizing'][k] for k in ('rule', 'rank', 'F', 'P', 'trainable', 'next_trainable')},
                             config_keys=sorted(k for k in H.core_config(a) if k in ('student_spec', 'student_ref',
                                                                                     'adapter_rank', 'match_trainable')))
        except ValueError as e:
            out[name] = f'refused: {e}'[:200]
    print(json.dumps(out, indent=1))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
