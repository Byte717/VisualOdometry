import statistics as st,math
N=st.NormalDist()
for R,d,h,u in ((1.54,.127,.100,.57),(2.36,.245,.206,.58),(4.57,.498,.436,.56)):
    s=math.sqrt(u*u-1/12); p=s*N.inv_cdf(R/(1+R)); print(R,'s %.2f predicted %.3f measured %.3f ratio %.2f; 1/depth midpoint ratio %.2f'%(s,p,d,d/p,h/p))
print('H2 share',.112**2/(.112**2+.095**2))
