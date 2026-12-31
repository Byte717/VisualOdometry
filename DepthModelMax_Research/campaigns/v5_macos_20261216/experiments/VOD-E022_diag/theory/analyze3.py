import csv, math, collections, numpy as np, sys
OUT = '/private/tmp/claude-502/s/825626827942/scratchpad/e022diag/theory'
R = list(csv.DictReader(open(f'{OUT}/per_frame.csv')))
for r in R:
    for k in list(r):
        if k not in ('id', 'family', 'group'):
            r[k] = float(r[k])
fams = sorted({r['family'] for r in R})
print('== per family (U): teacher mean raw / oracle / mean|G| / mean G ; subject log ratio vs L (raw, oracle) and rms/mean of DG^U, Dl, Dphi')
for f in fams:
    rr = [r for r in R if r['family'] == f]
    m = lambda c: np.mean([r[c] for r in rr])
    print(f"{f:12s} n={len(rr)} L: raw {m('L_U_raw'):.4f} orc {m('L_U_orc'):.4f} |G| {np.mean([abs(r['L_U_s']) for r in rr])*100:.2f} G {-m('L_U_s')*100:+.2f} phi {m('L_phi')*100:+.2f} sd_shape {m('L_U_sd')*100:.1f}")
    for s in ['Wu0', 'b2u100', 'b2u250', 'a2u250', 'Tu0', 'b1u250', 'au250']:
        DG = np.array([-(r[f'{s}_U_s'] - r['L_U_s']) for r in rr]); Dl = np.array([r[f'{s}_ell'] - r['L_ell'] for r in rr]); Dp = np.array([r[f'{s}_phi'] - r['L_phi'] for r in rr])
        GL = np.array([-r['L_U_s'] for r in rr])
        print(f"   {s:7s} U raw {100*math.log(m(f'{s}_U_raw')/m('L_U_raw')):+6.2f} orc {100*math.log(m(f'{s}_U_orc')/m('L_U_orc')):+6.2f} | K raw {100*math.log(m(f'{s}_K_raw')/m('L_K_raw')):+6.2f} Kc raw {100*math.log(m(f'{s}_Kc_raw')/m('L_Kc_raw')):+6.2f}"
              f" | DGU mean {100*DG.mean():+5.2f} rms {100*np.sqrt((DG**2).mean()):5.2f} corr(GL,DGU) {np.corrcoef(GL,DG)[0,1]:+.2f} | Dl mean {100*Dl.mean():+5.2f} rms {100*np.sqrt((Dl**2).mean()):5.2f} | Dphi mean {100*Dp.mean():+5.2f} rms {100*np.sqrt((Dp**2).mean()):5.2f}")
