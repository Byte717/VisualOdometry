"""A30 dry parse of the E030 commands with the STAGED (vodstage6) heal parser and pre-run validators (build_parser,
check_x_args, core_config). No model, no image read, no write. cwd = live repository root; PYTHONPATH = vodstage6 first."""
import json
import shlex

X = 'DepthModelMax_Research/campaigns/v5_macos_20261216/experiments'
M = 'DepthModelMax_Research/.scratch/v5_macos_20261216/vod/data/native/frames.jsonl'
HYB = (f'--student-spec tied:{X}/VOD-E018_wridge_plan:ps:mlp={X}/VOD-E024_composed_cap/composed.json:'
       f'wplan={X}/VOD-E018_wridge_plan:wname=Wobs-global+ridge:wblocks=0 '
       f'--student-ref {X}/VOD-E024_eval/vitl-F9r101w+ps+rm1d9abaa5e2+mp4236ae27d8+wb0_dev --match-trainable 27965440')
TB0 = (f'--student-spec tied:{X}/VOD-E014_harness_plan:ps:map={X}/VOD-E020_wf_ps/rank_map.json:wplan={X}/VOD-E018_wridge_plan:'
       f'wname=Wobs-global+ridge:wblocks=0 --student-ref {X}/VOD-E023_eval/vitl-F9r101w+ps+rma7b4c1693e+wb0_dev --adapter-rank 0')


def cmd(exp, student, lr, cap=''):
    return (f'run --exp-dir {X}/{exp} --manifest {M} --trunk-source moge-vitl --layout X {student} --objective heads{cap} '
            f'--lr {lr} --warmup 50 --accum 4 --updates 250 --reads 0,100,250 --harness-reads --no-probe-reads --seed 0 --device mps')


RUNS = {'E030_recommended_lr4e6_nocap': cmd('VOD-E030_hyb221_heal_heads', HYB, '4e-6'),
        'E030_alt_lr2e5_nocap': cmd('VOD-E030_hyb221_heal_heads', HYB, '2e-5'),
        'E030_alt_lr4e6_cap1': cmd('VOD-E030_hyb221_heal_heads', HYB, '4e-6', ' --mask-weight-max 1'),
        'TB0_variant_lr4e6': cmd('VOD-E030b_tb0_heal_heads', TB0, '4e-6')}


def main(argc: int, *argv: str) -> int:
    from research_reset.vodepth import heal as H
    print('heal from', H.__file__)
    ok, cfgs = True, {}
    for name, c in RUNS.items():
        try:
            a = H.build_parser().parse_args(shlex.split(c))
            i = H.check_x_args(a)
            cfgs[name] = H.core_config(a)
            s = i['sizing']
            print(name, 'OK', i['role'], i['ref_backbone_sha256'][:12], 'F', s['F'], 'P', s['P'], 'r', s['rank'], 'trainable', s['trainable'],
                  'lr', cfgs[name]['lr'], 'mask_weight_max', cfgs[name].get('mask_weight_max'))
        except (ValueError, SystemExit) as e:
            ok = False
            print(name, 'REFUSED', e)
    b1 = json.load(open(f'{X}/VOD-E031_b1_heal_tied_heads_lr4e6/config.json'))
    c = json.loads(json.dumps(cfgs['E030_recommended_lr4e6_nocap'], default=str))
    print('config keys differing from E031 (b1 at 4e-6):', sorted(k for k in set(b1) | set(c) if b1.get(k) != c.get(k)))
    print('ALL OK' if ok else 'FAILED')
    return 0 if ok else 1


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
