"""Dev-only sensitivity: the sensor returns ONE random truth point of the window (full within-window spread), plus sd .05 noise."""
import json, sys
import numpy as np
import test as T


def main(argc: int, *argv: str) -> int:
    out = {}
    for name, d in (('ETH3D', 'eth3d'), ('ARKit', 'arkv')):
        r = []
        for im in T.load(d, 'dev'):
            m = (np.abs(im['uv'][:, 0]-.5) <= T.WIN/2) & (np.abs(im['uv'][:, 1]-.5) <= T.WIN/2)
            if m.sum() < T.MINPTS:
                continue
            rng = np.random.default_rng(int(T.lib._h(im['key'][2])[:12], 16))
            lt = rng.choice(im['lz'][m])+T.noise(im, T.SD)
            r.append(np.median(im['U'][m])-lt-T.e_of(im['U'], im))
        r = np.array(r)
        out[name] = dict(n=len(r), mean=float(r.mean()), sd=float(r.std(ddof=1)), robust_sd=float(1.4826*np.median(np.abs(r-np.median(r)))))
    (T.HERE/'sens_dev.json').write_text(json.dumps(out, indent=1)); print(out)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
