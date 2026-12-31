import json, dataclasses, sys
from research_reset.vodepth import tying as T
from research_reset.vodepth import heal as H
print('heal from', H.__file__)
X = '/Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/campaigns/v5_macos_20261216/experiments'
doc = json.load(open(f'{X}/VOD-E024_composed_cap/composed.json'))
default, rm = T.parse_rank_map(doc['rank_map'])
mp = T.parse_mlp_plan(doc)
base = T.variant('F9', 24)
spec = dataclasses.replace(base, rank=101, mode='i3split', whiten=True, tie_metric='ps', rank_map=rm, mlp_plan=mp)
print(spec.label)
d, h = 1024, 4096
lora = T.spec_lora_params(spec, d, h)
trunk = T.spec_trunk_params(spec, d, h)
print('lora per app', lora, 'sum', sum(lora.values()))
print('spec_trunk_params', trunk, 'net (-B0 credit)', trunk - (4096-512)*(2*d+1))
# vectors per tied app: biases qkv 3d, proj d, fc1 kappa or h, fc2 d; norms 4d; LS 2d
bias = norm = ls = 0
for a, b in spec.pairs:
    e = spec.mlp_entry(a, b)
    hk = e.kappa if e else h
    bias += 2 * (3*d + d + hk + d); norm += 2*4*d; ls += 2*2*d
print('bias', bias, 'norm', norm, 'ls', ls, 'b1-rule trainable', sum(lora.values()) + bias + norm + ls)
print('expected_trainable_spec (assumes h for fc1 bias)', H.expected_trainable_spec(spec, d, h))
# untied private matrices
sh = T.matrix_shapes(d, h)
untied = {}
for a, b in spec.pairs:
    e = spec.mlp_entry(a, b)
    ranks = spec.pair_ranks(a, b)
    for m in T.MATRICES:
        if e is not None and m in ('fc1', 'fc2'):
            r = e.r1 if m == 'fc1' else e.fc2
            o, i = (e.kappa, d) if m == 'fc1' else (d, e.kappa)
        else:
            r = ranks[m]; o, i = sh[m]
        if r == T.UNTIE:
            untied.setdefault(m, []).append((a, b, o, i))
tot = 0
per_rank = {}
for m, L in untied.items():
    n = sum(2*o*i for _, _, o, i in L); tot += n
    per_rank[m] = sum(2*(o+i) for _, _, o, i in L)
    print('untied', m, [(f'{a}-{b}', o, i) for a, b, o, i in L], 'params', n, 'adapter per rank', per_rank[m])
print('untied total', tot)
# T0 (b1) for reference
doc0 = json.load(open(f'{X}/VOD-E020_wf_ps/rank_map.json'))
_, rm0 = T.parse_rank_map(doc0)
spec0 = dataclasses.replace(base, rank=101, mode='i3split', whiten=True, tie_metric='ps', rank_map=rm0)
print('T0 trunk', T.spec_trunk_params(spec0, d, h), 'T0 trainable', H.expected_trainable_spec(spec0, d, h))
# HYB adapter rule
B0_vec = 3*d + d + 512 + d + 4*d + 2*d
B0_rank = (512 + d) * 2
comp_fc2 = per_rank.get('fc2', 0); comp_fc1 = per_rank.get('fc1', 0)
fixed = sum(lora.values()) + bias + norm + ls + B0_vec
per = comp_fc2 + comp_fc1 + B0_rank
N = 27965440
r = (N - fixed) // per
print('B0 vectors', B0_vec, 'per-rank: fc2', comp_fc2, 'fc1', comp_fc1, 'B0', B0_rank, 'total', per)
print('fixed', fixed, 'r_z', r, 'trainable', fixed + r*per, 'slack', N - fixed - r*per, 'next', fixed + (r+1)*per)
# alternative: adapters on ALL untied incl attention
per_all = sum(per_rank.values()) + B0_rank
r2 = (N - fixed) // per_all
print('ALL-untied adapters: per rank', per_all, 'r', r2, 'trainable', fixed + r2*per_all)
# TB0
print('TB0 trainable with B0 rank 116:', H.expected_trainable_spec(spec0, d, h) + B0_vec + 116*B0_rank)
