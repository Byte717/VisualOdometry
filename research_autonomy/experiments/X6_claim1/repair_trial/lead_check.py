"""Lead's own check of the gate for the repair trial (2026-12-24). Made-up places only; the bound is the plan's own `tau` of code/x6_tau.py.
Question: how often is tau_total <= .025 if the repair is PERFECT?
strict     = .025 asked of the makers' truth and of the repaired truth, full size of the repair is a part of its own (condition 3)
repaired   = .025 asked of the repaired truth only, full size of the repair still a part of its own
friendly   = .025 asked of the repaired truth only; foot: only the leftover error of the repair counts (the laser is a separate check there); trucks: full size (nothing separate confirms the height)
soft       = as friendly, but on trucks only the leftover error counts too
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]/'code'))
import numpy as np, x6_tau


def world(g, n, rest, size, left, share):
    """n places with one value each. rest: root mean square of (a), (b), (c) together, scattered from place to place; size: (low, high) of the fault in ln depth where it is; left: error left by the repair."""
    r = rest*np.abs(g.standard_normal(n)); s = g.uniform(*size, n)*(g.random(n) < share); l = left*np.abs(g.standard_normal(n))
    return r, s, l


def ok(*parts):
    A = np.column_stack(parts); return x6_tau.tau(A, np.arange(len(A)))['tau'][0] <= .025


def main(argc: int, *argv: str) -> int:
    worlds = int(argv[1]) if argc > 1 else 300; g = np.random.default_rng(12); z = lambda r: np.zeros_like(r)
    print(f'{worlds} worlds each; share of worlds in which the run is allowed, repair perfect')
    for name, n, size, left, rests in (('foot, sizes .012 to .030', 31, (.012, .030), .010, (.012, .015, .021)), ('foot, sizes like the open walk .025 to .037', 31, (.025, .037), .010, (.012, .015, .021)),
                                       ('trucks, 4.4 cm', 26, (.011, .019), .004, (.009, .012, .015)), ('trucks, 5.1 cm', 26, (.0128, .022), .004, (.009, .012, .015))):
        for share in (.5, 1.):
            for rest in rests:
                H = np.zeros(4)
                for _ in range(worlds):
                    r, s, l = world(g, n, rest, size, left, share); foot = name[0] == 'f'
                    full, small = ok(r, s, l), ok(r, l, z(r)); H += [full and ok(r, s, z(r)), full, small if foot else full, small]
                print(f'{name:45s} fault in {share:4.0%} of places, rest {rest:.3f}: strict {H[0]/worlds:.2f}  repaired {H[1]/worlds:.2f}  friendly {H[2]/worlds:.2f}  soft {H[3]/worlds:.2f}', flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
