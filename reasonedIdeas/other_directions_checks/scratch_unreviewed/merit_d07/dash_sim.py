def main(argc: int, *argv: str) -> int:
    # Synthetic sensitivity of the lane-dash ruler: rows y = y_h + k/(Z0 + s), s known offsets (period L, dash D).
    # Unknowns fitted: y_h, k (= f*h), Z0. Truth: f 721 px, h 1.65 m (KITTI-like), horizon row 175, image 375 rows.
    import numpy as np
    from scipy.optimize import least_squares
    rng = np.random.default_rng(0)
    f, h, yh = 721.0, 1.65, 175.0
    for (L, D, nd) in [(9.0, 3.0, 3), (9.0, 3.0, 4), (12.0, 4.0, 3), (18.0, 6.0, 3)]:
        for sig in (0.5, 1.0, 2.0):
            errs_near = []; errs_all = []; fails = 0
            for _ in range(2000):
                Z0 = rng.uniform(6.5, 12.0)
                s = np.array([n * L + o for n in range(nd) for o in (0.0, D)])
                Z = Z0 + s
                y = yh + f * h / Z + rng.normal(0, sig, Z.size)
                def r(p):
                    return p[0] + p[1] / (p[2] + s) - y
                try:
                    sol = least_squares(r, x0=[yh + 5, f * h * 1.2, Z0 * 1.2], bounds=([0, 1, 0.5], [375, 1e5, 200]))
                    Zh = sol.x[2] + s
                    errs_near.append(np.log(Zh[0] / Z[0])); errs_all.append(np.median(np.log(Zh / Z)))
                except Exception:
                    fails += 1
            en = np.array(errs_near); ea = np.array(errs_all)
            print(f'L {L:4.1f} dash {D:3.1f} dashes {nd} noise {sig:3.1f}px | far end {Z0+s[-1]:.0f}m approx | sd ln Z nearest {en.std():.3f} (MAD {1.4826*np.median(np.abs(en-np.median(en))):.3f}) | sd median ln Z {ea.std():.3f} (MAD {1.4826*np.median(np.abs(ea-np.median(ea))):.3f}) | fails {fails}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
