import json,math,statistics as st,itertools,sys
T={(r,d):v for r,d,v in json.load(open(sys.argv[1]))}
S=sorted({d for _,d in T})
tq={6:2.447,5:2.571,9:2.262}
def an(ms,name,suf):
    P=list(itertools.combinations(ms,2)); fx=nw=0; sds=[]; hit={x:[0,0] for x in (0,.1,.2)}; per={d:[0,0] for d in S}; same=0
    for a,b in P:
        v=[math.log(T[a+suf,d]/T[b+suf,d]) for d in S]; m=st.mean(v); s=st.stdev(v); k=len(v); sds.append(s)
        fx+=abs(m)>tq[6]*s/math.sqrt(k); nw+=abs(m)>tq[6]*s*math.sqrt(1+1/k); same+=len({x>0 for x in v})==1
        for i,d in enumerate(S):
            A=sum(T[a+suf,e] for e in S if e!=d); B=sum(T[b+suf,e] for e in S if e!=d); r=abs(math.log(A/B)); ok=(A<B)==(v[i]<0)
            for x in hit:
                if r>=x: hit[x][0]+=ok; hit[x][1]+=1
            if r>=.1: per[d][0]+=ok; per[d][1]+=1
    print(name,suf or 'noK','pairs',len(P),'t-mean decided',fx,'new-set decided',nw,'same sign all 7',same,'median sd %.2f'%st.median(sds)); print('  held-out hits by min lead',hit,' per held-out set (10%)',per)
    best=[ (min(ms,key=lambda m:sum(T[m+suf,e] for e in S if e!=d)), min(ms,key=lambda m:T[m+suf,d])) for d in S]
    print('  best of six = best on seventh',sum(x==y for x,y in best))
M8=['moge2','moge3','metricanything_pointmap','foundationgeo','unik3d','unidepth_v2','depthpro2','depth_pro']
M7=M8[:7]
for suf in ('','_withK'):
    an(M8,'eight',suf); an(M7,'seven, no Depth Pro',suf)
def pair(a,b):
    v=[math.log(T[a,d]/T[b,d]) for d in S]; m=st.mean(v); s=st.stdev(v)
    print('%-28s %-28s mean %.2f sd %.2f fixed+-%.2f new+-%.2f signs %d/7'%(a,b,m,s,tq[6]*s/7**.5,tq[6]*s*(8/7)**.5,sum((x>0)==(m>0) for x in v)))
print('CONTROL same family, large against small')
for f in (('moge2','moge2_vits'),('moge2','moge2_vitb'),('unik3d','unik3d_vits'),('unik3d','unik3d_vitb'),('unidepth_v2','unidepth_v2_vits'),('unidepth_v2','unidepth_v2_vitb'),('depthpro2','depthpro2_s'),('depthpro2_h','depthpro2_s')):
    pair(*f); pair(f[0]+'_withK',f[1]+'_withK')
print('KEY'); pair('metricanything_pointmap','moge2'); pair('metricanything_pointmap_withK','moge2_withK'); pair('moge2','moge3'); pair('moge2_withK','moge3_withK')
