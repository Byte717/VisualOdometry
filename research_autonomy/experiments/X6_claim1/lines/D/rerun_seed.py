"""Agent A's own code and line tables, agent B's seed. usage: python rerun_seed.py <seed> <out.json>"""
import json, sys, time
sys.dont_write_bytecode = True
sys.path.insert(0, '/private/tmp/claude-501/s/926784174036/scratchpad/lines_A')
import numpy as np
import core, run_lines as R


def main(argc, *argv):
    t = time.time(); z = np.load('/private/tmp/claude-501/s/926784174036/scratchpad/lines_A/e.npz'); runs = z['runs'].tolist(); E = z['E']
    W = core.Weights(z['sets'], z['places'], 2000, int(argv[1]), R.SETS); col = lambda rs: E[:, [runs.index(r) for r in rs]].mean(1)
    out = {'lines_K_and_U': {}, 'variants': {}, 'models_K_and_U': {}}
    for part, key in (('main', 'lines_K_and_U'), ('variants', 'variants')):
        for c, L in R.LINES[part].items():
            if c in ('K_metricanything_depthmap_in_moge_line', 'K_metric3d_plain_run_vitl', 'K_extra_without_depthvlm'):
                continue                                          # agent B has no twin of these
            a = np.stack([col(v) for v in L.values()], 1); b = np.stack([col([R.one_member(k, v)]) for k, v in L.items()], 1); S = core.all_subsets(a.shape[1])
            out[key][c] = {'line_average': core.analyse(a, W, S), 'one_member_per_line': core.analyse(b, W, S)}
    for c in 'KU':
        L = np.stack([col([m+('_withK' if c == 'K' else '')]) for m in R.MODELS], 1)
        out['models_K_and_U'][c] = {'frozen_order': core.analyse(L, W, core.prefixes(5)), 'extra_all_subsets': core.analyse(L, W, core.all_subsets(5))}
    json.dump(out, open(argv[2], 'w')); print('seconds', round(time.time()-t, 1))
    return 0


if __name__ == '__main__':
    exit(main(len(sys.argv), *sys.argv))
