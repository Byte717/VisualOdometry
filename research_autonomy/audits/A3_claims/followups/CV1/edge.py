"""A3-CV1, D163 edge check (team lead, 2026-12-25): the primary class of CV1 under 20 seeds of the place redraws, each with CV1's
10,000 draws. Seed k uses 20261223 + k for k = 0..19 (k = 0 is the registered run) in both e28_without_diode.means and own_constant.
The class is "on the edge" if fewer than 19 of 20 seeds give it. The absorption controls use point values only and do not depend on the seed.
usage: python edge.py"""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main(argc: int, *argv: str) -> int:
    spec = importlib.util.spec_from_file_location('cv1', f'{HERE}/cv1.py'); cv = importlib.util.module_from_spec(spec); spec.loader.exec_module(cv)
    sys.path.insert(0, f'{cv.RA}/code/x12'); import e28_without_diode as D; import e28_without_diode_2 as D2
    P, ds, blk, pl, lost = D.read_public(); assert lost == 0; sets = list(D.SEVEN); E = {r: P[r] for r in cv.EIGHT}; base = D.SEED; out = []
    for k in range(20):
        D.SEED = base+k
        res, _, _ = cv.table(E, ds, blk, sets, D, D2.own_constant, out=lambda *_: None); cls = cv.classify(res, out=lambda *_: None)
        mo = res['moge2']; line = (f'seed {base+k}: {cls.split(":")[0]}; MoGe-2 shown {len(mo["shown"])}, absorbed {[cv.nm(r) for r in mo["absorbed"]]}, '
                                   f'unresolved {[cv.nm(r) for r in mo["unresolved"]]}; baselines with an absorbed lead '
                                   f'{[cv.nm(b) for b in res if res[b]["absorbed"]]}')
        print(line, flush=True); out.append(cls.split(':')[0])
    D.SEED = base; n = sum(c == 'NARROW' for c in out)
    print(f'\nNARROW in {n} of 20 seeds -> {"not on the edge" if n >= 19 else "ON THE EDGE"} (D163: fewer than 19 of 20 is on the edge); other classes: '
          f'{sorted(set(out) - {"NARROW"}) or "none"}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
