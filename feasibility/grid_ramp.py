"""Grid side: does reconfiguration shrink the battery needed for a 10 %/min grid ramp limit when clouds pass?
6x6 TCT of blocks; array size varied. Synthetic clouds (band, linear edge), 1 s steps, ideal instant full reconfiguration, lossless battery/inverter."""
import numpy as np
from multiprocessing import Pool
from switch_placement import power,rowsum,energy,HOME
def reconf(G):
    n=len(G); g=-np.sort(-G,1); S=np.zeros((n,6)); f=np.full((n,6),6); r=np.arange(n)
    for k in range(36):
        j=np.where(f>0,S,1e9).argmin(1); S[r,j]+=g[:,k]; f[r,j]-=1
    return np.maximum(power(S),power(rowsum(G)))
PR=power(np.full((1,6),6.))[0]
def batt(p,lim=.10/60):
    g=np.empty_like(p); g[0]=p[0]
    for t in range(1,len(p)): g[t]=g[t-1]+np.clip(p[t]-g[t-1],-lim,lim)
    e=np.cumsum(g-p)/60                  # rated-power minutes
    return e.max()-min(e.min(),0)
def one(a):
    L,seed=a; r=np.random.default_rng(seed)
    th=r.uniform(0,2*np.pi); v=r.uniform(3,15); W=r.uniform(50,600); w=r.uniform(10,150); d=r.uniform(.3,.8)
    c=(np.arange(6)-2.5)/6*L; X,Y=np.meshgrid(c,c); s=(X*np.cos(th)+Y*np.sin(th)).ravel()
    T=int((W+2*w+2*L)/v)+1; t=np.arange(-30,T+900)[:,None]
    x=v*t-L-s; G=1-d*np.clip(np.minimum(x/w,(W+2*w-x)/w),0,1)
    ps=power(rowsum(G))/PR; pr=reconf(G)/PR
    part=(np.ptp(G,1)>.1).sum()
    return batt(ps),batt(pr),(ps.sum()),(pr.sum()),part,60*np.abs(np.diff(ps)).max(),60*np.abs(np.diff(pr)).max()
if __name__=="__main__":
    with Pool(4) as p:
        for L in(10,50,200,500):
            R=np.array(p.map(one,[(L,s) for s in range(400)],chunksize=20)); m=R.mean(0)
            print(f"L={L} m: partial-shade time {np.median(R[:,4]):.0f}s median | battery static {m[0]:.3f} reconf {m[1]:.3f} rated-min ({100*(m[1]/m[0]-1):+.1f}%) | p95 {np.percentile(R[:,0],95):.3f}->{np.percentile(R[:,1],95):.3f} | energy {100*(m[3]/m[2]-1):+.2f}% | max ramp %/min {100*m[5]:.0f}->{100*m[6]:.0f}")
