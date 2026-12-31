import dataclasses, json
from pathlib import Path


def main(argc: int, *argv: str) -> int:
    from research_reset.vodepth import tying as T
    X = Path('/Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/campaigns/v5_macos_20261216/experiments')
    d, h = 1024, 4096
    comp = json.loads((X / 'VOD-E024_composed_cap/composed.json').read_text())
    _, rm = T.parse_rank_map(comp['rank_map'])
    spec = dataclasses.replace(T.variant('F9', 24, rank=101, mode='i3split', whiten=True, tie_metric='ps', rank_map=rm),
                               mlp_plan=T.parse_mlp_plan(comp))
    sh = T.matrix_shapes(d, h)
    shared = {m: 0 for m in T.MATRICES}
    for a, b in spec.pairs:
        e = spec.mlp_entry(a, b)
        ranks = spec.pair_ranks(a, b)
        for m in T.MATRICES:
            o, i = sh[m]
            r = ranks.get(m, spec.rank)
            if e is not None and m in ('fc1', 'fc2'):
                o, i = (e.kappa, d) if m == 'fc1' else (d, e.kappa)
                r = e.r1 if m == 'fc1' else e.fc2
            if r != T.UNTIE:
                shared[m] += o * i
    print(shared, sum(shared.values()))
    print('composed shared fc1', sum(e.kappa * d for e in spec.mlp_plan if e.r1 != T.UNTIE))
    print('trunk', T.spec_trunk_params(spec, d, h) - (h - 512) * (2 * d + 1))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
