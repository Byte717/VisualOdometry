"""Independent parameter accounting (verifier). Own formulas, cross-checked against tying.spec_trunk_params where the
repository can express the plan. Read-only."""
import csv, json, sys
from pathlib import Path
REPO = Path('/Users/Shared/Code/Projects/VisualOdometry')
EXP = REPO / 'DepthModelMax_Research/campaigns/v5_macos_20261216/experiments'
d, H, h = 1024, 16, 64


def block_params(kappa=4096, heads=16):
    # explicit list: norm1 w,b; attn.qkv W,b; attn.proj W,b; ls1; norm2 w,b; fc1 W,b; fc2 W,b; ls2
    hd = heads * h
    return (2*d) + (3*hd*d + 3*hd) + (d*hd + d) + d + (2*d) + (kappa*d + kappa) + (d*kappa + d) + d


def pair_params(kappa=4096, heads=16, ranks=None):
    ranks = ranks or {}
    hd = heads * h
    shapes = {'qkv': (3*hd, d), 'proj': (d, hd), 'fc1': (kappa, d), 'fc2': (d, kappa)}
    priv = 2*d + 3*hd + d + d + 2*d + kappa + d + d   # norm1, qkv b, proj b, ls1, norm2, fc1 b, fc2 b, ls2
    tot = 2*priv
    for x, (o, i) in shapes.items():
        r = ranks.get(x, 0)
        if r == 'untie':
            tot += 2*o*i
        else:
            k = min(o, i); ra = min(r, k); rb = min(2*r, k) - ra
            tot += o*i + (ra+rb)*(o+i)
    return tot


EMB = 3*14*14*d + d + d + 1370*d + d + 2*d   # patch W, patch b, cls, pos, mask, final norm
res = {}
res['block_full'] = block_params()
res['EMB'] = EMB
res['L'] = EMB + 24*block_params()
wf = json.load(open(EXP/'VOD-E020_wf_ps/rank_map.json'))['pairs']
pairs = [f'{a}-{a+1}' for a in range(1, 19, 2)]
res['F9_r0'] = EMB + 6*block_params() + 9*pair_params()
res['T-ps+wf'] = EMB + 6*block_params() + sum(pair_params(ranks=wf[p]) for p in pairs)
res['T-ps+wf_lora_bytes'] = res['T-ps+wf'] - res['F9_r0']
sys.path.insert(0, str(REPO))
from research_reset.vodepth import tying as T, alloc as A
_, canon = T.parse_rank_map(json.load(open(EXP/'VOD-E020_wf_ps/rank_map.json')))
res['T-ps+wf_repo'] = T.spec_trunk_params(A._with_rank(T.variant('F9', 24), 101, canon), d, 4096)
res['L_repo'] = T.spec_trunk_params(T.variant('L', 24), d, 4096)
keep = {int(r['block']): int(r['mlp_keep']) for r in csv.DictReader(open(EXP/'VOD-E018_wridge_plan/block_keep.csv'))
        if r['name'] == 'Wobs-global+ridge'}
res['W-ridge'] = EMB + sum(block_params(kappa=keep[k]) for k in range(24))
res['W-ridge_neurons_removed'] = sum(4096-keep[k] for k in range(24))


def mlp_cost(k, r1, r2):
    c1 = 2*(k*d + k) if r1 == 'untie' else k*d + 2*k + 2*min(r1, 512)*(k+d)
    c2 = 2*(d*k + d) if r2 == 'untie' else d*k + 2*d + 2*min(r2, 512)*(d+k)
    return c1 + c2


res['wf_pair_mlp'] = {p: mlp_cost(4096, wf[p]['fc1'], wf[p]['fc2']) for p in pairs}
swaps = {'5-6': (2560, 206, 'untie'), '11-12': (3072, 206, 'untie'), '17-18': (3072, 250, 'untie')}
res['swap_cost'] = {p: mlp_cost(*v) for p, v in swaps.items()}


def plan(mlp_opt=None, swaps=None, b0=4096):
    tot = EMB + block_params(kappa=b0) + 5*block_params()
    for p in pairs:
        r = dict(wf[p]); k = 4096
        o = (swaps or {}).get(p) or mlp_opt
        if o:
            k, r['fc1'], r['fc2'] = o
        tot += pair_params(kappa=k, ranks=r)
    return tot


res['HYB-dom'] = plan(swaps=swaps)
res['uni_3072_206_untie'] = plan(mlp_opt=(3072, 206, 'untie'))
res['HYB-203'] = plan(mlp_opt=(2560, 206, 'untie'))
res['HYB-194'] = plan(mlp_opt=(2048, 206, 'untie'))
res['HYB-184'] = plan(mlp_opt=(1536, 206, 'untie'))
res['2048_150_untie_B0_512'] = plan(mlp_opt=(2048, 150, 'untie'), b0=512)
res['uniform_2048_206_untie_pair_delta_vs_wf'] = {p: mlp_cost(2048, 206, 'untie') - res['wf_pair_mlp'][p] for p in pairs}
NT, CAP, MOGE = 27_154_319, 248_176_158, 330_901_544
for k in ('HYB-dom', 'HYB-203', 'HYB-194', 'HYB-184', '2048_150_untie_B0_512', 'uni_3072_206_untie'):
    v = res[k]
    res[k + '_derived'] = dict(total=v+NT, headroom=CAP-(v+NT), trunk_vs_L=v/res['L']-1, total_vs_moge=(v+NT)/MOGE-1)
# derived single-move values
res['prune_untied'] = 2*d+1
res['prune_tied_17_18'] = 2*d + 2 + 2*206 + 2*101
res['prune_tied_fc2_untied'] = 3*d + 2 + 2*206
res['head_untied'] = h*(4*d+3)
res['rstar'] = {k: (k*d)//(2*(k+d)) for k in (4096, 3072, 2048)}
print(json.dumps(res, indent=1))
json.dump(res, open(Path(__file__).parent/'v1_account.json', 'w'), indent=1)
