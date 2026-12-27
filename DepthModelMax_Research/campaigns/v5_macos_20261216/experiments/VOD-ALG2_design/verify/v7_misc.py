"""Verifier V7: (a) Theorem 2 interlacing on random row-submatrices; (b) the section-4.1 second-order AbsRel expansion
on synthetic data: exact Delta AbsRel vs the HYB approximation and vs the approximation plus the omitted
E[sgn(e) q delta^2 / 2] term (from e^delta = 1 + delta + delta^2/2)."""
import numpy as np, json
rng = np.random.default_rng(1)
out = {}
viol = 0
for t in range(200):
    m, n = rng.integers(20, 60), rng.integers(10, 40)
    A = rng.standard_normal((m, n)) * rng.gamma(1, 1, size=(1, n))
    K = rng.choice(m, size=rng.integers(1, m), replace=False)
    s, sK = np.linalg.svd(A, compute_uv=False)**2, np.linalg.svd(A[K], compute_uv=False)**2
    for r in range(len(sK)):
        if sK[r:].sum() > s[r:].sum() + 1e-9: viol += 1
out['thm2_violations_of_200_random'] = viol
# (b) synthetic: teacher log error ~ per-image bias + pixel noise; variant delta = per-image b + shape eta
res = []
for trial in range(6):
    Ni, Np = 400, 4000
    bL = rng.normal(0.05, 0.08, Ni)                       # teacher per-image log-scale error (biased)
    eps = rng.normal(0, 0.06, (Ni, Np))
    q = np.exp(bL[:, None] + eps)                         # q = zhat/z
    e = q - 1
    bv = rng.normal(-0.02, 0.05, Ni) * (trial % 3)        # variant scale shift (0, 1x, 2x)
    eta = rng.normal(0, 0.03 * (1 + trial // 3), (Ni, Np))
    dl = bv[:, None] + eta
    exact = np.abs(q * np.exp(dl) - 1).mean() - np.abs(e).mean()
    # f_e(0): density of e at 0 (histogram estimate)
    h = 0.005; f0 = np.mean(np.abs(e) < h) / (2 * h)
    hyb = np.mean(np.sign(e) * q * dl) + f0 * np.mean(q**2 * dl**2)
    plus = hyb + np.mean(np.sign(e) * q * dl**2 / 2)
    res.append(dict(exact=float(exact), hyb=float(hyb), hyb_plus_omitted=float(plus),
                    omitted=float(np.mean(np.sign(e) * q * dl**2 / 2))))
out['absrel_expansion'] = res
print(json.dumps(out, indent=1))
json.dump(out, open('v7_misc.json', 'w'), indent=1)
