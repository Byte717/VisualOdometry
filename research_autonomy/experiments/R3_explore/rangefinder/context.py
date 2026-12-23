"""Post-hoc context for weak-supervision-1 (no method change): spread of the true scale itself, i.e. what there is to fix."""
import json, sys
import numpy as np
import test as T


def main(argc: int, *argv: str) -> int:
    out = {}
    for half in ('dev', 'judge'):
        for name, d, fam in (('ARKit', 'arkv', 'ARKitScenes-video'), ('ETH3D-indoor', 'eth3d', 'ETH3D-indoor')):
            e = np.array([T.e_of(i['K'], i) for i in T.load(d, half) if i['fam'] == fam])
            out[f'{half} {name}'] = dict(n=len(e), mean_e_K=float(e.mean()), sd_e_K=float(e.std(ddof=1)), mean_abs_e_K=float(np.abs(e).mean()))
    (T.HERE/'context.json').write_text(json.dumps(out, indent=1)); print(json.dumps(out))
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
