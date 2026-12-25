"""L09: own bootstrap (places redrawn uniformly within sets, sets fixed, other seed) for a few X22 intervals, from the arrays saved by indep.py.
usage: python boot.py <RA root>"""
import sys
import numpy as np
SEVEN = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']; C = .0407
def main(argc, *argv):
    z = np.load('/private/tmp/claude-501/s/696709316433/scratchpad/l09_whole.npz'); ds, pl = z['ds'], z['place']; w = lambda m, c: z[f'{m}|{c}']
    rng = np.random.default_rng(99); B = 4000; draws = {}
    for s in SEVEN:
        u = np.unique(pl[ds == s]); draws[s] = (u, rng.integers(0, len(u), (B, len(u))))
    def setmeans(x, s):
        u, I = draws[s]; pm = np.array([x[(ds == s) & (pl == g)].mean() for g in u]); return np.r_[pm.mean(), pm[I].mean(1)]
    def gain(a, b, sets): A = np.mean([setmeans(np.abs(a), s) for s in sets], 0); Bm = np.mean([setmeans(np.abs(b), s) for s in sets], 0); g = 100*(1-A/Bm); return f'{g[0]:.1f} [{np.percentile(g[1:], 2.5):.1f}, {np.percentile(g[1:], 97.5):.1f}]'
    noH = [s for s in SEVEN if s != 'HAMMER']; noE = [s for s in SEVEN if s != 'ETH3D']
    print('K const whole 7:', gain(w('moge2', 'K')+C, w('moge2', 'K'), SEVEN), ' printed -6.7 [-9.7, -4.0]')
    print('K const whole noHAMMER:', gain(w('moge2', 'K')+C, w('moge2', 'K'), noH), ' printed -1.9 [-5.4, 1.7]')
    print('U MA whole 7:', gain(w('metricanything_pointmap', 'U'), w('moge2', 'U'), SEVEN), ' printed 14.9 [9.5, 20.2]')
    print('U UK whole 7:', gain(w('unik3d', 'U'), w('moge2', 'U'), SEVEN), ' printed 9.5 [-0.0, 18.1]')
    print('U FG whole noETH3D:', gain(w('foundationgeo', 'U'), w('moge2', 'U'), noE), ' printed 12.6 [3.2, 20.9]')
    print('K UK whole noHAMMER:', gain(w('unik3d', 'K'), w('moge2', 'K'), noH), ' printed 17.7 [11.0, 23.8]')
    print('U UD whole 6:', gain(w('unidepth_v2', 'U'), w('moge2', 'U'), [s for s in SEVEN if s != 'DIODE']), ' printed -10.6 [-23.6, 1.2]')
    return 0
if __name__ == '__main__':
    argv = sys.argv; exit(main(len(argv), *argv))
