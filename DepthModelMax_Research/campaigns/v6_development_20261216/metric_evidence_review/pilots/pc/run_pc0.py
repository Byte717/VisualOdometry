"""PC-0 driver (stage id `pc0`): cached Depth Pro 2 complementary-evidence analysis (CPU, reads cache arrays; no model, no download). Plan unless --execute (cpu_analysis + preflight)."""
from __future__ import annotations

import argparse
import json
import sys

from ..common import runtime as RT, stage as ST
from ..launch import preflight as PF
from . import dp2_cached


def main(argc, *argv):
    sys.dont_write_bytecode = True
    ap = argparse.ArgumentParser()
    ap.add_argument('--execute', action='store_true')
    ap.add_argument('--n-boot', type=int, default=1000)
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args(argv[1:argc])
    if not a.execute:
        print('PLAN: load the cached dev views (ViT-L, FoundationGeo, Depth Pro 2), ensemble baseline, cue variants, error structure, LOFO coefficient fusion, controls. Not executed.')
        return 0
    ok, rep = PF.preflight(['cpu_analysis'])
    if not ok:
        print(json.dumps(rep, indent=1)); print('PREFLIGHT FAILED'); return 2
    man = RT.campaign() / 'manifests'
    h = ST.begin('pc0', {f'manifest_{f}': man / f'cache_{f}.jsonl' for f in ('A.vitl', 'foundationgeo', 'depthpro2-l')} | {'n_boot': a.n_boot}, force=a.force,
                 config={'kind': 'pc0_cached_dp2', 'deployability': dp2_cached.NON_DEPLOYABLE, 'mock': RT.is_mock()})
    if h.skip:
        print('pc0: already complete; nothing recomputed')
        return 0
    try:
        res = dp2_cached.run(RT.campaign(), RT.scratch(), a.n_boot)
        ST.atomic_write_text(h.path / 'results.json', json.dumps(res, indent=1, default=float))
        h.finish(n_used=res['n_used'])
    except BaseException as e:
        h.fail(f'{type(e).__name__}: {e}')
        raise
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
