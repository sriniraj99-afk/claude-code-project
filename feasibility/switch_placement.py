"""6x6 TCT: which K panels get switches? Train SGO on ONE day vs the WHOLE YEAR + random clouds; test on unseen days,
and on a changed site (new building on the other side). Runtime wiring always reacts to the actual irradiance.
Synthetic geometry (lat 12.8N, flat array, box buildings) and a simple clear-sky model: not measured data."""
import numpy as np, time
from multiprocessing import Pool
from check_gain import a,Rs,I0,Isc,VBY
N=6; PX,PY=1.0,1.8                       # panel E-W, N-S size (m)
LAT=np.radians(12.8)
off=(np.arange(4)+.5)/4
X=((np.arange(N)[None,:,None,None]+off[None,None,:,None])*PX)*np.ones((N,N,4,4))
Y=((np.arange(N)[:,None,None,None]+off[None,None,None,:])*PY)*np.ones((N,N,4,4))
# box building: x0,x1,y0,y1,h (array spans x 0..6, y 0..10.8; +x east, +y north)
SITE={"west":[(-9,-2,1,6.5,7)],"southwest":[(-8,-2,-4,4,8),(2,3.2,-3,-1.8,5)],"east(new)":[(8,14,4,11,8)]}
def sun(day,h):
    d=np.radians(23.45)*np.sin(2*np.pi*(284+day)/365); w=np.radians(15*(h-12))
    return np.array([-np.cos(d)*np.sin(w), np.sin(d)*np.cos(LAT)-np.cos(d)*np.sin(LAT)*np.cos(w), np.sin(LAT)*np.sin(d)+np.cos(LAT)*np.cos(d)*np.cos(w)])
def shaded(s,boxes):
    sh=np.zeros(X.shape,bool)
    for x0,x1,y0,y1,h in boxes:
        lo=np.zeros(X.shape); hi=np.full(X.shape,h/s[2])
        for P,u,b0,b1 in((X,s[0],x0,x1),(Y,s[1],y0,y1)):
            u=u if abs(u)>1e-9 else 1e-9; t1=(b0-P)/u; t2=(b1-P)/u
            lo=np.maximum(lo,np.minimum(t1,t2)); hi=np.minimum(hi,np.maximum(t1,t2))
        sh|=hi>lo
    return sh.mean((2,3))
def scen(days,site,rng,cloud):
    o=[]
    for d in days:
        for h in np.arange(7.5,17,.5):
            s=sun(d,h)
            if s[2]<.1: continue
            dni=.9*np.exp(-.14/s[2]); dif=.12*s[2]**.5; f=1-shaded(s,SITE[site])
            if cloud and rng.random()<.4:   # moving cloud edge with random direction, position, depth
                th=rng.uniform(0,2*np.pi); c=(np.arange(N)-2.5)[None,:]*np.cos(th)+(np.arange(N)-2.5)[:,None]*np.sin(th)
                f=f*(1-rng.uniform(.3,.9)*(np.abs(c-rng.uniform(-3,3))<rng.uniform(.5,3)))
            o.append((dni*s[2]*f+dif).ravel())
    return np.array(o)
HOME=np.arange(36)//6; IG=np.linspace(.04,1,70)
def power(S):                             # S: row irradiance sums (n,6)
    i=IG[None]*S.max(1)[:,None]*Isc*.9999; x=(S[:,:,None]*Isc-i[:,None])/(6*I0)+1
    v=np.where(x>1e-9,a*np.log(np.maximum(x,1e-9))-Rs*i[:,None]/6,-9)
    return (np.maximum(v,-VBY).sum(1)*i).max(1)
def rowsum(G): return G.reshape(-1,6,6).sum(2)
def energy(G,sel,P0):                     # runtime: brightest switchable panel -> weakest row having a free slot
    sel=np.asarray(sel); n=len(G); fx=np.setdiff1d(np.arange(36),sel)
    S=np.zeros((n,6)); 
    for p in fx: S[:,HOME[p]]+=G[:,p]
    free=np.tile(np.bincount(HOME[sel],minlength=6),(n,1)); g=-np.sort(-G[:,sel],1); r=np.arange(n)
    for k in range(len(sel)):
        j=np.where(free>0,S,1e9).argmin(1); S[r,j]+=g[:,k]; free[r,j]-=1
    return np.maximum(power(S),P0).sum()
def sgo(G,K,seed,pop=20,it=30,c=.2):
    r=np.random.default_rng(seed); P0=power(rowsum(G)); f=lambda x:energy(G,np.argsort(-x)[:K],P0)
    Z=r.random((pop,36)); F=np.array([f(z) for z in Z])
    for _ in range(it):
        b=Z[F.argmax()].copy()
        for i in range(pop):              # improving phase
            z=np.clip(c*Z[i]+r.random(36)*(b-Z[i]),0,1); q=f(z)
            if q>F[i]: Z[i],F[i]=z,q
        b=Z[F.argmax()].copy()
        for i in range(pop):              # acquiring phase
            j=r.integers(pop); s=1 if F[i]>F[j] else -1
            z=np.clip(Z[i]+s*r.random(36)*(Z[i]-Z[j])+r.random(36)*(b-Z[i]),0,1); q=f(z)
            if q>F[i]: Z[i],F[i]=z,q
    return np.argsort(-Z[F.argmax()])[:K]
def task(t):
    site,K,seed=t; rg=np.random.default_rng(100+seed)
    one=scen([355],site,rg,False); yr=scen(range(5,365,40),site,rg,True)
    te={"same site, unseen days+clouds":scen(range(18,365,24),site,np.random.default_rng(999),True),
        "changed site":scen(range(18,365,24),"east(new)",np.random.default_rng(998),True)}
    m=K//6; pl={"block (first cols)":[[r*6+c for r in range(6) for c in range(m)]],
        "spread (diagonal)":[[r*6+(r+c*(6//m))%6 for r in range(6) for c in range(m)]],
        "random":[rg.choice(36,K,replace=False) for _ in range(30)],
        "SGO one day":[sgo(one,K,seed)],"SGO year+clouds":[sgo(yr,K,seed)]}
    out={}
    for tn,G in te.items():
        P0=power(rowsum(G)); E0=P0.sum(); full=energy(G,np.arange(36),P0)
        out[tn]=(100*(full/E0-1),{n:np.mean([100*(energy(G,s,P0)/E0-1) for s in ss]) for n,ss in pl.items()})
    return t,out
if __name__=="__main__":
    t0=time.time(); T=[(s,K,sd) for s in("west","southwest") for K in(6,12,18) for sd in range(4)]
    with Pool(4) as p: R=p.map(task,T,chunksize=1)
    for s in("west","southwest"):
        for tn in("same site, unseen days+clouds","changed site"):
            print(f"\n{s} | {tn} | full reconfig gain {R[[t for t,_ in R].index((s,6,0))][1][tn][0]:.2f}%")
            for K in(6,12,18):
                q=[o[tn][1] for t,o in R if t[0]==s and t[1]==K]
                print("  K=%2d "%K+"  ".join(f"{n}: {np.mean([x[n] for x in q]):.2f}±{np.std([x[n] for x in q]):.2f}" for n in q[0]))
    print("time",round(time.time()-t0))
