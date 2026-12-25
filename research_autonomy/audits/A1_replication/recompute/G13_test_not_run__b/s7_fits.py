"""L512.w3: number of the ten sets whose S7 outcome is 'fits', recounted from the raw answers
(experiments/X14_old_truth/answers/*.csv) and key (result/key.json), with the rule of paper S7
and X14 SPEC section 5/6. Fault direction convention is read from the data (see below)."""
import csv, json, glob, collections
X='/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/experiments/X14_old_truth/'
key=json.load(open(X+'result/key.json'))
shift=json.load(open(X+'result/shift.json'))['common']
def load(prefix):
    a={}
    for f in sorted(glob.glob(X+f'answers/{prefix}*.csv')):
        for r in csv.DictReader(open(f)):
            a[r['number'].strip()]={k:(v or '').strip() for k,v in r.items()}
    return a
ans={'r1':load('a'),'r2':load('b')}
print('answers per reader', {k:len(v) for k,v in ans.items()})
ANG={'right':0,'up-right':45,'up':90,'up-left':135,'left':180,'down-left':225,'down':270,'down-right':315}
def same_side(side,direction,conv):
    if side not in ANG: return False
    d=direction if conv=='math' else (360-direction)%360   # 'image': 90 = down
    diff=abs((ANG[side]-d+180)%360-180)
    return diff<=45
# convention check on all planted faults (made-up planted included)
for conv in ('math','image'):
    hits=0; tot=0
    for k in key:
        if k['role']!='plant': continue
        for r in ('r1','r2'):
            a=ans[r][k[r]]; tot+=1
            hits+= a['verdict']=='wrong' and same_side(a['side'],k['fault']['direction'],conv)
    print('convention',conv,'found',hits,'of',tot)

CONV='image'   # chosen above: 84 of 84 planted readings are consistent only with this convention's sides
SIZE1={'NYUv2':9.6,'iBims-1':9.6,'DIODE':15.4,'KITTI':5.9,'DDAD':5.5,'RELLIS-3D':8.5,'ETH3D':15.4,'HAMMER':15.3,'ZEDD':15.4,'FIORD':15.4}  # paper Table S4 parameter column
found=lambda a,k: a['verdict']=='wrong' and same_side(a['side'],k['fault']['direction'],CONV)
mk=[k for k in key if k['set']=='made-up' and k['role']=='real']
exact_wrong={r:sum(ans[r][k[r]]['verdict']=='wrong' for k in mk) for r in ('r1','r2')}
print('made-up exact pictures:',len(mk),'called wrong per reader:',exact_wrong)
sets=['NYUv2','iBims-1','DIODE','KITTI','DDAD','RELLIS-3D','ETH3D','HAMMER','ZEDD','FIORD']
fits=[]; rows={}
for s in sets:
    real=[k for k in key if k['set']==s and k['role']=='real']
    pl=[k for k in key if k['set']==s and k['role']=='plant']
    f_r={r:sum(found(ans[r][k[r]],k) for k in pl) for r in ('r1','r2')}
    proof=all(exact_wrong[r]<=2 for r in exact_wrong) and all(f_r[r]>=2 for r in f_r)
    v=lambda k,r: ans[r][k[r]]['verdict']
    both_wrong=sum(v(k,'r1')=='wrong' and v(k,'r2')=='wrong' for k in real)
    ok60=sum((v(k,'r1')=='right' and v(k,'r2') in ('right','cannot say')) or (v(k,'r2')=='right' and v(k,'r1') in ('right','cannot say')) for k in real)
    all_found=sum(found(ans[r][k[r]],k) for k in pl for r in ('r1','r2'))
    s1=sum(found(ans[r][k[r]],k) for k in pl if k['fault']['times']==1 for r in ('r1','r2'))
    s2=sum(found(ans[r][k[r]],k) for k in pl if k['fault']['times']==2 for r in ('r1','r2'))
    sec6_ok = (s=='RELLIS-3D') or (abs(shift.get(s,0)) < SIZE1[s]/2)
    is_fit = proof and both_wrong==0 and ok60>=0.6*len(real) and all_found>=5 and s1>=3 and sec6_ok
    cats=collections.Counter()
    for k in real:
        a,b=v(k,'r1'),v(k,'r2')
        if a==b=='right': cats['right both']+=1
        elif a==b=='cannot say': cats['cannot both']+=1
        elif a==b=='wrong': cats['wrong both']+=1
        elif {a,b}=={'wrong','cannot say'}: cats['wrong one, cannot other']+=1
        else: cats['other']+=1
    rows[s]=dict(photos=len(real),found_per_reader=f_r,size1_found=s1,double_found=s2,both_wrong=both_wrong,ok60=ok60,proof=proof,sec6_ok=sec6_ok,fits=is_fit,cats=dict(cats))
    print(s, rows[s])
    if is_fit: fits.append(s)
print('FITS:',fits,len(fits))
json.dump(dict(convention=CONV,exact_wrong=exact_wrong,rows=rows,fits=fits,count=len(fits)),open('s7_fits.json','w'),indent=1)
