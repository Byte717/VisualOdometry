import csv, json, sys, statistics as st
E='/Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/'
fr={}
for l in open('/Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/.scratch/v5_macos_20261216/vod/data/native/frames.jsonl'):
    r=json.loads(l); fr[r['id']]=r['dataset']
for arm in ('VOD-E022_b1_heal_tied_heads','VOD-E022_b2_heal_width_heads'):
    w=json.load(open(E+arm+'/weights.json'))['weights']
    rows=list(csv.DictReader(open(E+arm+'/train_log.csv')))
    # dedupe by update (resume may duplicate)
    d={}
    for r in rows: d[int(r['update'])]=r
    ups=sorted(d)
    print('==',arm,'n updates',len(ups),'min',ups[0],'max',ups[-1],'dupes',len(rows)-len(ups))
    tot={k:0.0 for k in w}; gn=[]; share=[]; mk=[]; big=0
    for u in ups:
        r=d[u]
        wt={k:w[k]*float(r[k]) for k in w}
        s=sum(wt.values())
        for k in w: tot[k]+=wt[k]
        share.append(wt['mask']/s); gn.append(float(r['grad_norm'])); mk.append(float(r['mask']))
        if wt['mask']/s>0.5: big+=1
    T=sum(tot.values())
    print(' weighted share of summed loss', {k:round(tot[k]/T,3) for k in tot})
    print(' updates mask>50%%: %d; grad norm median %.2f max %.1f at u%d'%(big, st.median(gn), max(gn), ups[gn.index(max(gn))]))
    hi=[g for g,m in zip(gn,mk) if m>1e-4]; lo=[g for g,m in zip(gn,mk) if m<=1e-4]
    print(' mask KL>1e-4: %d updates, mean gn %.2f vs %.2f'%(len(hi), sum(hi)/len(hi), sum(lo)/len(lo)))
    # mask KL by whether the batch has any non-Taskonomy frame
    tk=[float(d[u]['mask']) for u in ups if all(fr[f]=='Taskonomy' for f in d[u]['frames'].split(';'))]
    nt=[float(d[u]['mask']) for u in ups if not all(fr[f]=='Taskonomy' for f in d[u]['frames'].split(';'))]
    print(' mask KL all-Taskonomy batches n=%d median %.2e ; others n=%d median %.2e'%(len(tk), st.median(tk) if tk else float('nan'), len(nt), st.median(nt)))
    # first 33 updates (epoch 1) mean of raw terms
    e1=[d[u] for u in ups if u<=33]
    print(' epoch1 mean raw terms', {k: '%.3e'%(sum(float(r[k]) for r in e1)/len(e1)) for k in w}, 'ratio points/mask(mean) %.1f'%( (sum(float(r['points']) for r in e1)/len(e1)) / (sum(float(r['mask']) for r in e1)/len(e1)) ))
    print(' epoch1 median mask %.2e, points/median mask %.1f'%(st.median([float(r['mask']) for r in e1]), st.median([float(r['points']) for r in e1])/st.median([float(r['mask']) for r in e1])))
    # per epoch weighted loss
    ep=[]
    for e in range(8):
        sel=[d[u] for u in ups if e*33< u <= (e+1)*33]
        if sel: ep.append(round(100*sum(sum(w[k]*float(r[k]) for k in w) for r in sel)/len(sel),2))
    print(' weighted loss x100 per epoch', ep)
    print(' max driver GB %.2f, max rss GB %.2f, mean s/update %.2f'%(max(float(d[u]['mps_driver_max_bytes']) for u in ups)/1e9, max(float(d[u]['rss_max_bytes']) for u in ups)/1e9, st.mean(float(d[u]['s_update']) for u in ups)))
print()
for arm in ('VOD-E022_b1_heal_tied_heads','VOD-E022_b2_heal_width_heads'):
    rows=list(csv.DictReader(open(E+arm+'/train_log.csv')))
    mk=sorted(float(r['mask']) for r in rows)
    q=lambda p: mk[int(p*(len(mk)-1))]
    print(arm[:22],'mask KL quantiles 10/50/90/99/max: %.1e %.1e %.1e %.1e %.1e'%(q(.1),q(.5),q(.9),q(.99),mk[-1]))
    for e in range(8):
        sel=[r for r in rows if e*33< int(r['update']) <= (e+1)*33]
        if sel:
            print('  ep%d mask mean %.2e median %.2e | points %.4f scale %.4f normal %.5f | gn median %.2f'%(e+1, st.mean(float(r['mask']) for r in sel), st.median(float(r['mask']) for r in sel), st.mean(float(r['points']) for r in sel), st.mean(float(r['scale']) for r in sel), st.mean(float(r['normal']) for r in sel), st.median(float(r['grad_norm']) for r in sel)))
    s=json.load(open(E+arm+'/summary.json'))
    print('  summary keys', list(s)[:30])
