# descriptive decomposition of U error: raw vs oracle (scale-aligned) vs medalign, |s_i|, |focal_log_err|, per family-mean
import csv,math,collections,sys,glob,os
X='DepthModelMax_Research/campaigns/v5_macos_20261216/experiments'
def load(d,mode):
    r={}
    for x in csv.DictReader(open(d+'/per_image.csv')):
        if x['mode']==mode and x['status']=='ok': r[x['id']]=x
    return r
def fam_mean(rows,col,f=float):
    fam=collections.defaultdict(list)
    for x in rows.values():
        try: fam[x['family']].append(f(x[col]))
        except: pass
    return {k:sum(v)/len(v) for k,v in fam.items()}
def lr(a,b,col):
    A,B=fam_mean(a,col),fam_mean(b,col); ks=[k for k in A if k in B]
    return 100*sum(math.log(A[k]/B[k]) for k in ks)/len(ks)
def absmean(a,col):
    A=fam_mean(a,col,lambda v:abs(float(v))); return sum(A.values())/len(A)
specs=[(f'{X}/VOD-E022_b1_heal_tied_heads/harness_reads','L1200_dev','teacher L'),(f'{X}/VOD-E022_b1_heal_tied_heads/harness_reads','B1200_dev','ViT-B')]
for arm in ['VOD-E022_a_heal_tied_lr2e5','VOD-E022_b1_heal_tied_heads','VOD-E022_a2_heal_width_lr2e5','VOD-E022_b2_heal_width_heads']:
    for u in ['u0000','u0100','u0250']: specs.append((f'{X}/{arm}/harness_reads',f'{arm}@{u}_dev',arm.replace('VOD-E022_','')+'@'+u))
L={m:load(f'{X}/VOD-E022_b1_heal_tied_heads/harness_reads/L1200_dev',m) for m in ['U','K','Kc']}
print(f"{'row':34s} {'U raw':>6s} {'U orac':>6s} {'U med':>6s} {'K raw':>6s} {'Kc raw':>6s} | {'|s_i|':>6s} {'|flog|':>6s} {'d1 U':>6s}")
for d,sub,lab in specs:
    R={m:load(f'{d}/{sub}',m) for m in ['U','K','Kc']}
    print(f"{lab:34s} {lr(R['U'],L['U'],'raw_absrel'):6.1f} {lr(R['U'],L['U'],'oracle_absrel'):6.1f} {lr(R['U'],L['U'],'medalign_absrel'):6.1f} {lr(R['K'],L['K'],'raw_absrel'):6.1f} {lr(R['Kc'],L['Kc'],'raw_absrel'):6.1f} | {absmean(R['U'],'s_i'):6.3f} {absmean(R['U'],'focal_log_err'):6.3f} {sum(fam_mean(R['U'],'delta1').values())/3:6.3f}")
