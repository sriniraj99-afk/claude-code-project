"""Port rating sweep with per-port loss. Each port: fixed loss k0 + k1*I + k2*I^2, scaled with port rating (ASSUMED split: 40% of fixed loss in shared primary, rest in ports)."""
import numpy as np
from multiprocessing import Pool
import two_ev_cv as T
from check_gain import loss,X
I=np.linspace(2,62.5,60); A=np.c_[np.ones(60),I,I**2]; c=np.linalg.lstsq(A,loss(I,X),rcond=None)[0]
SH=.4
def plosses(i,r):  # secondary-side loss of one port of rating r carrying i
    s=r/62.5; return (1-SH)*(max(c[0],0)*s+c[1]*i+c[2]*i*i/s) if i>.01 else 0.
def ploss_pri(i): return SH*(max(c[0],0)+c[1]*i+c[2]*i*i) if i>.01 else 0.
RAT=[(62.5,),(15,15),(20,20),(25,25),(31.25,31.25),(40,40),(62.5,62.5),(42.5,20),(20.8,20.8,20.8)]
def run(Pin,rat,AHv,R,delay,nveh,seed,policy="share"):
    r=np.random.default_rng(seed+10**6); soc0=list(r.uniform(.2,.5,80)); n=len(rat); S=[None]*n; w=[0]*n; E=0; left=nveh
    for P0 in Pin:
        for k in range(n):
            if S[k] is None:
                if w[k]>0: w[k]-=1
                elif left>0: S[k]=soc0.pop(); left-=1
        on=[k for k in range(n) if S[k] is not None]
        if not on or P0<20: continue
        ov={k:T.ocv(S[k]) for k in on}; cap={}
        for k in on:
            im=min(max((54.6-ov[k])/R,0),rat[k],AHv); cap[k]=im*(ov[k]+im*R)
        P=P0
        for _ in range(3):
            q=min(P,62.5*54.6); al=dict.fromkeys(on,0.)
            if policy=="split":
                for k in on: al[k]=min(q/n,cap[k])
            else:
                for k in sorted(on,key=lambda j:-S[j]): al[k]=min(q,cap[k]); q-=al[k]
            it=[al[k]/52 for k in on]; P=max(P0-ploss_pri(sum(it))-sum(plosses(i,rat[k]) for i,k in zip(it,on)),0)
        for k in on:
            i=(-ov[k]+np.sqrt(ov[k]**2+4*R*al[k]))/(2*R); S[k]+=i/60/AHv; E+=al[k]/60000
            if (54.6-ov[k])/R<.05*AHv or S[k]>=.999: S[k]=None; w[k]=delay
    return E
def raw(seed,sh):
    keep=T.loss; T.loss=lambda i,x:0*i
    try: return T.pvday(seed,sh)   # T.pvday then returns PV power before converter loss
    finally: T.loss=keep
CASES=[(1,100,.05,99),(1,100,.1,99),(1,60,.08,99),(1,150,.035,99),(1,100,.05,4),(0,100,.05,99)]
def task(s):
    pv=[raw(s,0),raw(s,1)]
    return [[run(pv[a],r,ah,R,10,nv,s) for r in RAT]+[run(pv[a],(31.25,31.25),ah,R,10,nv,s,"split")] for a,ah,R,nv in CASES]
if __name__=="__main__":
    print("loss fit",c,"check W at 10,31,62 A",[round(float(loss(np.array(x),X)),1) for x in(10,31,62)],[round(float(np.dot(c,[1,x,x*x])),1) for x in(10,31,62)])
    with Pool(4) as p: Z=np.array(p.map(task,range(80),chunksize=2)).mean(0)
    print("shade,Ah,R,veh | ratings:",RAT,"+split31; kWh/day, then % vs 2x62.5")
    for k,z in zip(CASES,Z): print(k,np.round(z,2),np.round(100*(z/z[6]-1),1))
