"""Summarise the FD pilot (a5b) + exact scale VJP (a5): per state j, per-token GN traces of the GT-free loss
L = mean_p (l_p - l^T_p)^2, split into global (delta-bar^2) and shape channels, for patch tokens and the CLS.
Readouts: U (MoGe focal/shift solver) and FX (fixed teacher shift t0: the network Jacobian without solver noise)."""
import json, numpy as np
A = {json.loads(l)['frame']: json.loads(l) for l in open('/private/tmp/claude-502/s/825626827942/scratchpad/alg2/a5_gn_pilot.jsonl')}
B = [json.loads(l) for l in open('/private/tmp/claude-502/s/825626827942/scratchpad/alg2/a5b_gn_fd.jsonl')]
ls = json.load(open('/private/tmp/claude-502/s/825626827942/scratchpad/alg2/ls_rows.json'))
ls1 = np.array([r[1] for r in ls]); ls2 = np.array([r[2] for r in ls])
print('frames', [r['frame'] for r in B])
gm = lambda v: float(np.exp(np.mean(np.log(np.maximum(np.asarray(v, float), 1e-30)))))
tab = {}
for j in range(1, 25):
    per = []
    for r in B:
        s = r['states'][str(j)]; Np = r['n_tok'] - 1
        P = [p for p in s['fd_patch'] if p['eps'] == 0.1]; C = [p for p in s['fd_cls'] if p['eps'] == 0.3]
        P2 = [p for p in s['fd_patch'] if p['eps'] == 0.2]; C2 = [p for p in s['fd_cls'] if p['eps'] == 0.6]
        m = lambda L, k: float(np.mean([p[k] for p in L]))
        q = lambda L, k: float(np.mean([p[k] ** 2 for p in L]))
        sigP, sigC = P[0]['sig'], C[0]['sig']
        d = dict(GgU_p=q(P, 'dglob') / sigP**2 / Np, GhU_p=m(P, 'shape_mse') / sigP**2 / Np,
                 GgF_p=q(P, 'fx_glob') / sigP**2 / Np, GhF_p=m(P, 'fx_shape_mse') / sigP**2 / Np,
                 GgU_c=q(C, 'dglob') / sigC**2, GhU_c=m(C, 'shape_mse') / sigC**2,
                 GgF_c=q(C, 'fx_glob') / sigC**2, GhF_c=m(C, 'fx_shape_mse') / sigC**2,
                 Gs_c=A[r['frame']]['states'][str(j)]['gs_cls'] if r['frame'] in A else np.nan,
                 Gs_p=A[r['frame']]['states'][str(j)]['gs_patch_sum'] / Np if r['frame'] in A else np.nan)
        d['GU_p'] = d['GgU_p'] + d['GhU_p']; d['GU_c'] = d['GgU_c'] + d['GhU_c']
        d['GF_p'] = d['GgF_p'] + d['GhF_p']; d['GF_c'] = d['GgF_c'] + d['GhF_c']
        d['omegaU'] = d['GU_c'] / d['GU_p']; d['omegaF'] = d['GF_c'] / d['GF_p']
        if P2: d['linP'] = m(P2, 'fx_shape_mse') / m(P, 'fx_shape_mse'); d['linPU'] = m(P2, 'shape_mse') / m(P, 'shape_mse')
        if C2: d['linC'] = q(C2, 'fx_glob') / q(C, 'fx_glob')
        per.append(d)
    tab[j] = {k: gm([x[k] for x in per]) for k in per[0] if not k.startswith('lin')}
    for k in ('linP', 'linPU', 'linC'):
        if k in per[0]: tab[j][k] = [round(x[k], 2) for x in per]
    tab[j]['omegaU_range'] = [min(x['omegaU'] for x in per), max(x['omegaU'] for x in per)]
print(' j | per-token GN (lp^2-free units: loss per unit^2 of residual), U readout      | FX readout (fixed shift)       | omega U [range]   omega FX')
print('   |  patch glob   patch shape   CLS glob     CLS shape |  patch tot   CLS tot  |')
for j in range(1, 25):
    t = tab[j]
    print(f"{j:2d} | {t['GgU_p']:.2e} {t['GhU_p']:.2e} {t['GgU_c']:.2e} {t['GhU_c']:.2e} | {t['GF_p']:.2e} {t['GF_c']:.2e} | {t['omegaU']:9.1f} [{t['omegaU_range'][0]:.0f},{t['omegaU_range'][1]:.0f}] {t['omegaF']:9.1f}"
          + (f"  lin P(FX) {t.get('linP')} P(U) {t.get('linPU')} C {t.get('linC')}" if 'linP' in t else ''))
# block weights per unit ABSOLUTE output error of the residual writers: mu = ls^2 * G (patch, CLS), U readout
w = {b: dict(mu_fc2_p=ls2[b-1] * tab[b]['GU_p'], mu_fc2_c=ls2[b-1] * tab[b]['GU_c'], mu_proj_p=ls1[b-1] * tab[b]['GU_p'],
             mu_proj_c=ls1[b-1] * tab[b]['GU_c'], omega=tab[b]['omegaU']) for b in range(1, 25)}
print('\nblock  mu_fc2(patch)  mu_fc2(CLS)  mu_proj(patch)  omega_U')
for b in range(1, 25): print(f"{b:2d}  {w[b]['mu_fc2_p']:.3e}  {w[b]['mu_fc2_c']:.3e}  {w[b]['mu_proj_p']:.3e}  {w[b]['omega']:.0f}")
pairs = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18)]
print('\npair  kappa(fc1/fc2: ls2*G)  kappa(qkv/proj: ls1*G)   [G only]')
for a, b in pairs: print(f"({a},{b})  {w[a]['mu_fc2_p']/w[b]['mu_fc2_p']:.2f}  {w[a]['mu_proj_p']/w[b]['mu_proj_p']:.2f}  [{tab[a]['GU_p']/tab[b]['GU_p']:.2f}]")
json.dump(dict(tab={str(k): v for k, v in tab.items()}, w={str(k): v for k, v in w.items()}),
          open('/private/tmp/claude-502/s/825626827942/scratchpad/alg2/a8_pilot_summary.json', 'w'), indent=1, default=float)
gnw = {'GN pilot, patch tokens (U)': {str(b): float(tab[b]['GU_p']) for b in range(1, 25)},
       'GN pilot, patch + CLS (U)': {str(b): float(tab[b]['GU_p'] * (1 + tab[b]['omegaU'] / 1200.0)) for b in range(1, 25)}}
json.dump(gnw, open('/private/tmp/claude-502/s/825626827942/scratchpad/alg2/a8_gn_weights.json', 'w'))
# markdown rows for the note
print('\nMD')
for j in (1, 3, 6, 9, 12, 15, 18, 20, 21, 22, 23, 24):
    t = tab[j]; ww = w[j]
    print(f"| {j} | {t['GhU_p']:.1e} | {t['GgU_p']:.1e} | {t['Gs_p']:.1e} | {t['GU_c']:.1e} | {t['Gs_c']:.1e} | {t['omegaU']:.0f} | {ww['mu_fc2_c'] / (1200 * ww['mu_fc2_p']):.2g} |")
