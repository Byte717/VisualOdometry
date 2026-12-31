import dataclasses
import json
from pathlib import Path


def main(argc: int, *argv: str) -> int:
    from research_reset.vodepth import tying as T
    from research_reset.vodepth import heal as H
    print('heal from', H.__file__)
    X = Path('/Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/campaigns/v5_macos_20261216/experiments')
    d, h, k0 = 1024, 4096, 512
    keep0 = [r for r in (X / 'VOD-E018_wridge_plan/block_keep.csv').read_text().splitlines()
             if r.startswith('Wobs-global+ridge,0,')]
    assert keep0 == ['Wobs-global+ridge,0,512'], keep0
    comp = json.loads((X / 'VOD-E024_composed_cap/composed.json').read_text())
    _, rm = T.parse_rank_map(comp['rank_map'])
    spec = dataclasses.replace(T.variant('F9', 24, rank=101, mode='i3split', whiten=True, tie_metric='ps',
                                         rank_map=rm), mlp_plan=T.parse_mlp_plan(comp))
    lora = sum(T.spec_lora_params(spec, d, h).values())
    sh = T.matrix_shapes(d, h)
    vec = 0
    priv = []          # (app, matrix, out, in)
    shared = 0
    rank0 = []
    for a, b in spec.pairs:
        e = spec.mlp_entry(a, b)
        ranks = spec.pair_ranks(a, b)
        for u in (a, b):
            vec += 3 * d + d + (e.kappa if e else h) + d + 4 * d + 2 * d
        for m in T.MATRICES:
            o, i = sh[m]
            r = ranks.get(m, spec.rank) if ranks else spec.rank
            if e is not None and m in ('fc1', 'fc2'):
                o, i = (e.kappa, d) if m == 'fc1' else (d, e.kappa)
                r = e.r1 if m == 'fc1' else e.fc2
            if r == T.UNTIE:
                priv += [(a, m, o, i), (b, m, o, i)]
            else:
                shared += o * i
                if r == 0:
                    rank0.append((a, b, m))
    b0_vec = 3 * d + d + k0 + d + 4 * d + 2 * d
    F = lora + vec + b0_vec
    attn = [p for p in priv if p[1] in ('qkv', 'proj')]
    mlp = [p for p in priv if p[1] in ('fc1', 'fc2')]
    per = lambda L: sum(o + i for _, _, o, i in L)
    P_mlp = per(mlp) + 2 * (d + k0)
    P_all = per(priv) + 2 * (d + k0) + (3 * d + d) + (d + d)
    N = 27965440
    out = dict(lora=lora, vectors_tied=vec, b0_vectors=b0_vec, F=F, shared=shared, rank0_tied=rank0,
               n_priv=len(priv), priv_attn=sum(o * i for *_, o, i in attn), priv_mlp=sum(o * i for *_, o, i in mlp),
               P_mlp=P_mlp, P_all=P_all)
    trunk = T.spec_trunk_params(spec, d, h) - (h - k0) * (2 * d + 1)
    out['trunk'] = trunk
    for name, P in (('mlp_only', P_mlp), ('all_private', P_all)):
        r = (N - F) // P
        out[name] = dict(rank=r, trainable=F + r * P, next=F + (r + 1) * P, slack=N - F - r * P,
                         unique_training=trunk + r * P)
    # attention / MLP trainable split, for comparability with b1
    lora_by = {}
    for (a, b), (o, i, r_a, r_b, m) in []:
        pass
    out['note'] = 'b1 by_kind (recorded): lora 27,688,960; untied 4,194,304 frozen'
    # T0 / TB0
    _, rm0 = T.parse_rank_map(json.loads((X / 'VOD-E020_wf_ps/rank_map.json').read_text()))
    s0 = dataclasses.replace(T.variant('F9', 24, rank=101, mode='i3split', whiten=True, tie_metric='ps', rank_map=rm0))
    b1 = H.expected_trainable_spec(s0, d, h)
    out['b1_rule_T0'] = b1
    out['TB0_trunk'] = T.spec_trunk_params(s0, d, h) - (h - k0) * (2 * d + 1)
    out['TB0_F_with_b0_vectors'] = b1 + b0_vec
    out['TB0_rank116_b0mlp'] = b1 + b0_vec + 116 * 2 * (d + k0)
    out['heal_expected_trainable_spec_on_HYB'] = H.expected_trainable_spec(spec, d, h)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
