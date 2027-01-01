"""Does a second, independently controlled port recover PV energy lost while a battery tapers in CV mode?
12S x 275 W string, 3 kW PSFB (loss fitted from Fig.18a), 48 V 100 Ah 13s Li-ion packs (ASSUMED OCV curve, R). Synthetic sun/building/cloud."""
import numpy as np, itertools
from multiprocessing import Pool
from check_gain import a,Rs,I0,Isc,VBY,loss,X
from switch_placement import sun,shaded
AH=100.; VCV=54.6
SOC=np.arange(0,1.01,.1); OCV=13*np.array([3.0,3.45,3.55,3.60,3.65,3.70,3.80,3.90,4.00,4.08,4.18])
ocv=lambda s:np.interp(s,SOC,OCV)
BLD=[(-9,-2,1,6.5,7)]
def pvday(seed,shade):
    r=np.random.default_rng(seed); d=r.integers(1,366); h=np.arange(7,17.5,1/12); P=[]
    cl=1.
    for t in h:
        s=sun(d,t)
        if s[2]<.08: P.append(0); continue
        f=1-shaded(s,BLD)[:6,:2].ravel() if shade else np.ones(12)
        if shade:
            if r.random()<.15: cl=r.choice([1,1,1,.7,.45])     # cloud state, changes about every 30 min
        g=np.clip((.9*np.exp(-.14/s[2])*s[2]*f+.12*s[2]**.5)*cl,.01,None)
        i=np.linspace(.02,1,150)*g.max()*Isc*.9999; x=(g[:,None]*Isc-i)/I0+1
        v=np.where(x>1e-9,a*np.log(np.maximum(x,1e-9))-Rs*i,-9); V=np.maximum(v,-VBY).sum(0)
        P.append(np.where(V>=100,V*i,0).max())
    m=np.arange(7,17.4,1/60); p=np.minimum(np.interp(m,h,P),3100)
    o=p*.92
    for _ in range(8): o=np.maximum(p-loss(o/50,X),0)
    return o
def run(Pav,mode,R,port,delay,nveh,seed,cmax=1.0,cut=.05):
    r=np.random.default_rng(seed+10**6); soc0=list(r.uniform(.2,.5,60)); left=nveh
    nb=1 if mode in("single","single80") else 2
    S=[None]*nb; wait=[0]*nb; E=0.; done=0
    for P in Pav:
        for k in range(nb):
            if S[k] is None:
                if wait[k]>0: wait[k]-=1
                elif left>0: S[k]=soc0.pop(); left-=1
        cap=np.zeros(nb); ov=np.zeros(nb); ic=np.zeros(nb)
        for k in range(nb):
            if S[k] is not None:
                ov[k]=ocv(S[k]); ic[k]=max((VCV-ov[k])/R,0); im=min(ic[k],port,cmax*AH); cap[k]=im*(ov[k]+im*R)
        al=np.zeros(nb)
        if mode=="split": al=np.minimum(P/2,cap)
        elif mode=="relay": k=cap.argmax() if cap.max()<P else max(range(2),key=lambda j:(cap[j]>=P,S[j] or 0)); al[k]=min(P,cap[k])
        else:
            q=P
            for k in sorted(range(nb),key=lambda j:-(S[j] or 0)): al[k]=min(q,cap[k]); q-=al[k]
        for k in range(nb):
            if S[k] is None: continue
            I=(-ov[k]+np.sqrt(ov[k]**2+4*R*al[k]))/(2*R); S[k]+=I/60/AH; E+=al[k]/60
            if ic[k]<cut*AH or (mode=="single80" and S[k]>=.8) or S[k]>=.999: S[k]=None; done+=1; wait[k]=delay
    return E/1000,done
MODES=[("single",62.5),("single80",62.5),("relay",62.5),("split",31.25),("share",31.25),("share",62.5)]
CASES=[(sh,R,dl,nv) for sh in(0,1) for R,dl,nv in((.05,0,99),(.05,10,99),(.1,10,99),(.03,10,99),(.05,10,2),(.05,10,3),(.05,10,4))]
def task(seed):
    pv=[pvday(seed,0),pvday(seed,1)]
    return [[pv[c[0]].sum()/60000]+[run(pv[c[0]],m,c[1],p,c[2],c[3],seed)[0] for m,p in MODES] for c in CASES]
if __name__=="__main__":
    with Pool(4) as p: Z=np.array(p.map(task,range(120),chunksize=3)).mean(0)
    print("case(shade,R,swap delay min,vehicles) | avail kWh/day |"," ".join(f"{m}{p:.0f}A" for m,p in MODES))
    for c,z in zip(CASES,Z): print(c,"| %.2f |"%z[0]," ".join("%.2f"%q for q in z[1:]),"| share62 vs single %+.1f%% vs relay %+.1f%% vs split %+.1f%% vs single80 %+.1f%%"%tuple(100*(z[6]/z[j]-1) for j in(1,3,4,2)))
