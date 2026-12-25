def main(argc: int, *argv: str) -> int:
    # Focal from one square lattice in one photo (Zhang-style, principal point at centre, square pixels).
    # 640x480 photo, true focal 518 px (about 63 deg wide). Hand-marked corners with Gaussian noise.
    import numpy as np
    rng = np.random.default_rng(0)
    W, H, f = 640, 480, 518.0
    def rot(ax, t):
        c, s = np.cos(t), np.sin(t)
        if ax == 'x': return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
        if ax == 'y': return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    def dlt(X, x):
        A = []
        for (u, v), (p, q) in zip(X, x):
            A.append([u, v, 1, 0, 0, 0, -p * u, -p * v, -p]); A.append([0, 0, 0, u, v, 1, -q * u, -q * v, -q])
        _, _, Vt = np.linalg.svd(np.array(A)); return Vt[-1].reshape(3, 3)
    for ncor in (3, 5):
        for tilt_lo, tilt_hi in ((20, 45), (45, 75)):
            for sig in (0.5, 1.0, 2.0):
                errs = []; bad = 0; tried = 0
                while len(errs) < 1500 and tried < 20000:
                    tried += 1
                    cell = rng.uniform(0.3, 0.6); dist = rng.uniform(1.5, 4.0)
                    tilt = np.deg2rad(rng.uniform(tilt_lo, tilt_hi)); spin = rng.uniform(0, 2 * np.pi)
                    R = rot('x', tilt) @ rot('z', spin)
                    g = (np.arange(ncor) - (ncor - 1) / 2) * cell
                    P = np.array([[a, b, 0.0] for a in g for b in g])
                    off = rng.uniform(-0.3, 0.3, 2)
                    Xc = (R @ P.T).T + np.array([off[0], off[1], dist])
                    if np.any(Xc[:, 2] < 0.3): continue
                    x = f * Xc[:, :2] / Xc[:, 2:3]
                    if np.any(np.abs(x[:, 0]) > W / 2 - 5) or np.any(np.abs(x[:, 1]) > H / 2 - 5): continue
                    xn = x + rng.normal(0, sig, x.shape)
                    Hm = dlt(P[:, :2] / cell, xn)
                    h1, h2 = Hm[:, 0], Hm[:, 1]
                    A = np.array([h1[0] * h2[0] + h1[1] * h2[1], h1[0] ** 2 + h1[1] ** 2 - h2[0] ** 2 - h2[1] ** 2])
                    b = -np.array([h1[2] * h2[2], h1[2] ** 2 - h2[2] ** 2])
                    a = float(A @ b / (A @ A))
                    if a <= 0: bad += 1; errs.append(np.nan); continue
                    errs.append(np.log(1 / np.sqrt(a) / f))
                e = np.array(errs); ok = e[np.isfinite(e)]
                print(f'corners {ncor}x{ncor} tilt {tilt_lo}-{tilt_hi} deg noise {sig}px | median |ln f err| {np.median(np.abs(ok)):.3f} | p90 {np.quantile(np.abs(ok),.9):.3f} | share |err|<.05 {np.mean(np.abs(ok)<.05):.2f} | no solution {bad/len(e):.2f}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
