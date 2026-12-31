import csv,sys,json
# usage: ctrl_eq.py DIR_A DIR_B ... ; compares L1200_dev and B1200_dev per_image.csv across dirs in every scored column
SKIP={'forward_s','readout_s','rss_max','mps_current_peak','mps_driver_peak','seconds','time','t','wall_s','latency_s'}
dirs=sys.argv[1:]; out={}
for row in ['L1200_dev','B1200_dev']:
    ref=list(csv.DictReader(open(f'{dirs[0]}/{row}/per_image.csv')))
    cols=[c for c in ref[0] if c not in SKIP and not c.endswith('_s') and 'rss' not in c and 'time' not in c]
    res=[]
    for d in dirs[1:]:
        oth=list(csv.DictReader(open(f'{d}/{row}/per_image.csv')))
        assert len(oth)==len(ref), (d,len(oth),len(ref))
        mx=0.0; mism=0
        for a,b in zip(ref,oth):
            for c in cols:
                x,y=a.get(c),b.get(c)
                if x==y: continue
                try: mx=max(mx,abs(float(x)-float(y)))
                except: mism+=1
        res.append({'dir':d,'max_abs_diff':mx,'nonnumeric_mismatch':mism,'identical':mx==0.0 and mism==0})
    out[row]={'n':len(ref),'cols':len(cols),'vs':res}
print(json.dumps(out,indent=1))
