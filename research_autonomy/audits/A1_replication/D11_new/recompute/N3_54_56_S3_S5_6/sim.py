"""M370.5: false-alarm rate of single 95% place intervals when the errors of each run and of MoGe-2 are
swapped by chance (no run truly ahead). Reading: swap unit = place (whole place), independent coin per run and
place, the 18 runs of section 5.5 over MoGe-2, unknown camera, cut photos, seven sets, places equal in a set and
sets equal; percentile interval from B redraws of places. Writes out_sim.json"""
import sys, json
sys.path.insert(0, '.')
from lib import *

RUNS18 = ['depthpro2_h', 'metricanything_pointmap', 'unik3d', 'foundationgeo', 'depthpro2', 'unidepth_v2',
          'moge2_vitl_normal', 'moge3', 'moge3_vitg', 'depth_pro', 'depthpro2_b', 'depthpro2_s', 'moge2_vitb',
          'moge2_vits', 'unidepth_v2_vitb', 'unidepth_v2_vits', 'unik3d_vitb', 'unik3d_vits']
b, z = load_npz()
A = {s: np.stack([b.sets[s].place_mean(np.abs(b.err[r][s])) for r in RUNS18], 1) for s in SEVEN}  # P x 18
M = {s: b.sets[s].place_mean(np.abs(b.err['moge2'][s]))[:, None] * np.ones((1, 18)) for s in SEVEN}


def run(cases, B, seed, unit_photo=False):
    rng = np.random.default_rng(seed)
    alarms = 0
    for k in range(cases):
        W = {s: rng.multinomial(b.sets[s].P, np.full(b.sets[s].P, 1 / b.sets[s].P), size=B).astype(float) for s in SEVEN}
        Mx = 0
        Mr = 0
        for s in SEVEN:
            flip = rng.random(A[s].shape) < 0.5
            Ax = np.where(flip, M[s], A[s])
            Ar = np.where(flip, A[s], M[s])
            Mx = Mx + (W[s] @ Ax) / b.sets[s].P
            Mr = Mr + (W[s] @ Ar) / b.sets[s].P
        g = 100 * (1 - Mx / Mr)  # B x 18
        lo, hi = np.percentile(g, 2.5, axis=0), np.percentile(g, 97.5, axis=0)
        alarms += int(((lo > 0) | (hi < 0)).sum())
    return alarms / (cases * 18)

rates = [run(400, 1000, 500 + i) for i in range(5)]
out = dict(rates_400cases_B1000=rates, mean=float(np.mean(rates)), sd=float(np.std(rates, ddof=1)))
out['rate_400cases_B4000_seed0'] = run(400, 4000, 900)
json.dump(out, open('out_sim.json', 'w'), indent=1)
print(json.dumps(out))
