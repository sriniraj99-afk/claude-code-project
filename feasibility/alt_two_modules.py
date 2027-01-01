"""Alternative: one 3 kW PSFB vs two 1.5 kW PSFB modules. Same panel model / shading set as check_gain.py.
Half module loss = 0.5*loss(2P) (ideal scaling assumption)."""
import numpy as np, itertools, sys
from check_gain import *
# calibration B: Fig. 19, read by eye (load % of 3 kW taken as output power)
Pb=3000*np.array([.1,.2,.4,.5,.75,.9]); eb=np.array([.77,.873,.932,.944,.96,.968])
cA=lambda Pout: loss(Pout/48,X)
def cB(Pout): return np.interp(Pout,Pb,Pb/eb-Pb)   # flat outside range
def out(P,c,mod=1.):
    P=np.maximum(P,0); o=P*.9
    for _ in range(12): o=np.maximum(P-mod*c(o/mod),0)
    return o
GR=np.array([(0,)+c for c in itertools.combinations(range(1,12),5)])
CO=np.array([[x for x in range(12) if x not in g] for g in GR])
def stringP(G):   # 6S string with bypass: GMPP per row of G (n,6), V window 90..450
    i=np.linspace(.02,1,220)[None,:]*G.max(1)[:,None]*Isc*.9999
    x=(G[:,:,None]*Isc-i[:,None,:])/I0+1
    V=np.maximum(np.where(x>1e-9,a*np.log(np.maximum(x,1e-9))-Rs*i[:,None,:],-9),-VBY).sum(1)-RCAB*i
    return np.where(V>=90,i*V,0).max(1)
def one2(seed):
    r=np.random.default_rng(seed); g=np.full(12,1.0)
    k=r.integers(2,10); lv=r.choice(np.arange(.2,.95,.1),r.integers(1,4),replace=False)
    g[r.choice(12,k,replace=False)]=r.choice(lv,k)
    def best(s,G=None):
        P,V=curves(g,s); return np.where((V>=90)&(V<=VMAX),P,0).max()
    Pst=None
    S=g.reshape(6,2).sum(1)[None]; 
    i=np.linspace(.02,1,220)*S.max()*Isc*.9999; x=(S[0][:,None]/2*Isc-i/2)/I0+1
    V=np.maximum(np.where(x>1e-9,a*np.log(np.maximum(x,1e-9))-Rs*i/2,-9),-VBY).sum(0)-RCAB*i
    Pst=np.where(V>=90,i*V,0).max()
    Pre=max(best(s) for s in SH); P62=best((6,2))
    p1=stringP(g[GR]); p2=stringP(g[CO]); res=[g.mean()]
    for c in (cA,cB):
        shed=lambda P: max(2*out(np.array(P/2),c,.5),out(np.array(P),c,.5) if P<=1650 else 0)
        two=out(p1,c,.5)+out(p2,c,.5)
        # static wiring: panels 0,2,4.. / 1,3,5..
        ss=stringP(np.array([g[0::2],g[1::2]])); st2=out(ss,c,.5).sum()
        res+=[out(np.array(Pst),c),out(np.array(Pre),c),shed(Pst),shed(Pre),st2,two.max(),max(two.max(),shed(Pre))]
    return res
if __name__=="__main__":
    with Pool(4) as p: R=np.array(p.map(one2,range(int(sys.argv[1]))))
    nm=["static TCT,1 conv","reconfig,1 conv","static TCT+shedding","reconfig+shedding","static 2 strings,2 conv","regrouped 2 strings,2 conv","JOINT best of both"]
    for q,t in enumerate(("Fig18a loss","Fig19 loss")):
        Y=R[:,1+7*q:8+7*q]; print(t)
        for n,y in zip(nm,Y.T): print(f"  {n:28s} {y.mean():7.1f} W")
        g=100*(Y[:,6]/Y[:,3]-1); print("  JOINT vs reconfig+shedding: total %.2f%% mean %.2f p95 %.2f max %.2f share>2%% %.3f"%(100*(Y[:,6].sum()/Y[:,3].sum()-1),g.mean(),np.percentile(g,95),g.max(),(g>2).mean()))
        print("  reconfig+shedding vs reconfig 1 conv: %.2f%%"%(100*(Y[:,3].sum()/Y[:,1].sum()-1)))
        for lo,hi in((0,.5),(.5,.7),(.7,1)):
            m=(R[:,0]>=lo)&(R[:,0]<hi)
            print("   meanG",lo,hi,"n",m.sum(),"shed gain %.1f%% joint extra %.2f%%"%(100*(Y[m,3].sum()/Y[m,1].sum()-1),100*(Y[m,6].sum()/Y[m,3].sum()-1)))
