"""Independent re-check of design-note F5/F8/C4/H-alpha train-log claims (CPU, read-only)."""
import csv, json, statistics as st, datetime as dt
E='/Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/'
fam={}
for l in open('/Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/.scratch/v5_macos_20261216/vod/data/native/frames.jsonl'):
    r=json.loads(l); fam[r['id']]=r['family']
K=('points','mask','scale','normal')
for arm in ('VOD-E022_b1_heal_tied_heads','VOD-E022_b2_heal_width_heads'):
    W=json.load(open(E+arm+'/weights.json'))
    w=W['weights']
    raw=list(csv.DictReader(open(E+arm+'/train_log.csv')))
    d={int(r['update']):r for r in raw}
    ups=sorted(d); assert ups==list(range(1,251)), (len(ups), ups[:3], ups[-3:])
    print('==',arm,'rows',len(raw),'unique',len(ups))
    print(' weights',w,' terms_u0',W['terms_u0'])
    tot={k:0.0 for k in K}; share=[]; gn=[]; mk=[]; n50=0; n_w1_gt=0; tot1={k:0.0 for k in K}
    for u in ups:
        r=d[u]; wt={k:w[k]*float(r[k]) for k in K}; s=sum(wt.values())
        for k in K: tot[k]+=wt[k]
        if wt['mask']>0.5*s: n50+=1
        w1=dict(w,mask=1.0); wt1={k:w1[k]*float(r[k]) for k in K}
        for k in K: tot1[k]+=wt1[k]
        if wt1['mask']>wt1['points']: n_w1_gt+=1
        gn.append(float(r['grad_norm'])); mk.append(float(r['mask']))
    T=sum(tot.values()); T1=sum(tot1.values())
    print(' share of summed weighted loss', {k:round(100*tot[k]/T,1) for k in K}, '| updates with mask >50%:', n50)
    print(' with w_mask=1: mask share %.1f%%; updates where w*mask > points: %d/250'%(100*tot1['mask']/T1, n_w1_gt))
    i=gn.index(max(gn)); print(' grad norm median %.2f max %.1f at u%d; max/median %.0f'%(st.median(gn), max(gn), ups[i], max(gn)/st.median(gn)))
    quiet=[g for g,m in zip(gn,mk) if m<=1e-4]; loud=[g for g,m in zip(gn,mk) if m>1e-4]
    print(' grad norm mean on mask-quiet (KL<=1e-4) n=%d %.2f (median %.2f); mask-loud n=%d %.2f'%(len(quiet),st.mean(quiet),st.median(quiet),len(loud),st.mean(loud)))
    for e in range(8):
        sel=[d[u] for u in ups if e*33<u<=(e+1)*33]
        if sel: print('  ep%d n=%d mask mean %.2e | points %.4f'%(e+1,len(sel),st.mean(float(r['mask']) for r in sel), st.mean(float(r['points']) for r in sel)))
    e1=[d[u] for u in ups if u<=33]
    mp=st.mean(float(r['points']) for r in e1); mm=st.mean(float(r['mask']) for r in e1)
    print(' epoch1 mean points/mask %.1f; median points/median mask %.1f'%(mp/mm, st.median(float(r['points']) for r in e1)/st.median(float(r['mask']) for r in e1)))
    allm=st.mean(mk); print(' all-update mean mask KL %.2e median %.2e; points/mean-mask %.1f'%(allm, st.median(mk), st.mean(float(d[u]['points']) for u in ups)/allm))
    print(' ref batch families', [fam[f] for f in d[1]['frames'].split(';')])
    # timing
    s=[float(d[u]['s_update']) for u in ups]
    print(' median s_update last 50: %.2f; overall median %.2f'%(st.median(s[-50:]), st.median(s)))
    print(' max driver %.2f GB, max phys %.2f GB, max rss %.2f GB'%(max(float(d[u]['mps_driver_max_bytes']) for u in ups)/1e9, max(float(d[u]['phys_footprint_bytes']) for u in ups)/1e9, max(float(d[u]['rss_max_bytes']) for u in ups)/1e9))
    # elapsed after resume
    el=[float(d[u]['elapsed_s']) for u in ups]
    br=[u for u in ups[1:] if el[u-1]<el[u-2]]
    print(' elapsed resets at', br, 'elapsed at end', el[-1])
    if br:
        b=br[0]; print('  updates after resume %d; elapsed at u250 %.0f s; first elapsed after resume %.0f'%(250-b+1, el[-1], el[b-1]))
    s0=json.load(open(E+arm+'/summary.json'))
    print(' summary.optimiser', (s0.get('result') or s0).get('optimiser') if isinstance(s0,dict) else None)
