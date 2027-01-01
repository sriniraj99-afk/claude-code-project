"""Feasibility: does choosing the PV pattern by battery power beat choosing by PV power?
12 x 275 W (Vmp 32.5, Voc 39 from the Sci. Rep. 2026 paper), variable-shape TCT, exhaustive search.
Converter loss is a lumped model fitted to 4 points read by eye from Fig. 18(a)."""
import numpy as np, itertools, sys
from scipy.optimize import least_squares, brentq
from multiprocessing import Pool
# ---- panel: explicit single-diode model (no Rsh) fitted to Vmp,Imp,Voc; Isc assumed 1.07*Imp
Vmp,Voc,Pm=32.5,39.0,275.; Imp=Pm/Vmp; Isc=1.07*Imp
def rs(a): return (a*np.log(1-Imp/Isc+1e-12)+Voc-Vmp)/Imp
def dpdv(a):
    f=lambda i:(Voc+a*np.log(1-i/Isc)-rs(a)*i)*i
    return (f(Imp+1e-4)-f(Imp-1e-4))/2e-4
a=brentq(dpdv,0.3,2.4); Rs=rs(a); I0=Isc/(np.exp(Voc/a)-1)
VBY=0.5; RCAB=0.05
# ---- partitions of 12 panels into m rows of p
def parts(items,p):
    if not items: yield (); return
    f=items[0]
    for c in itertools.combinations(items[1:],p-1):
        g=(f,)+c; rest=[x for x in items[1:] if x not in c]
        for r in parts(rest,p): yield (g,)+r
SH=[(12,1),(6,2),(4,3),(3,4)]
PART={s:np.array(list(parts(list(range(12)),s[1]))) for s in SH}
# ---- converter loss fit
Po=np.array([1150,1710,2290,2870.]); eta=np.array([.86,.92,.935,.951]); Io=Po/48; L=Po/eta-Po
def loss(I,x,V=390.,al=0): return (x[0]+x[1]*np.maximum(0,1-I/x[2]))*(V/390.)**al+0.7*I+x[3]*I*I
fit=least_squares(lambda x:loss(Io,x)-L,[80,150,45,.005],bounds=([0,0,25,0],[200,900,80,.05])); X=fit.x
VMAX=450.
def pbat(P,V,Vb,al,vmin):
    Pin=np.maximum(P,0); I=Pin/Vb
    for _ in range(6): I=np.maximum(Pin-loss(I,X,V,al),0)/Vb
    return np.where((V>=vmin)&(V<=VMAX),I*Vb,0)
def curves(G,s):
    m,p=s; S=np.sort(G[PART[s]].sum(2).round(4),1); S=np.unique(S,axis=0)
    i=np.linspace(.02,1,220)[None,:]*S.max(1)[:,None]*Isc*.9999
    x=(S[:,:,None]/p*Isc-i[:,None,:]/p)/I0+1
    v=np.where(x>1e-9,a*np.log(np.maximum(x,1e-9))-Rs*i[:,None,:]/p,-9)
    V=np.maximum(v,-VBY).sum(1)-RCAB*i
    return i*V,V
def one(seed):
    r=np.random.default_rng(seed); g=np.full(12,1.0)
    k=r.integers(2,10); lv=r.choice(np.arange(.2,.95,.1),r.integers(1,4),replace=False)
    g[r.choice(12,k,replace=False)]=r.choice(lv,k)
    C={s:curves(g,s) for s in SH}; out=[]
    for al in (0,1,2):
      for vmin in (90,170,270):
        for Vb in (44.,48.,54.6):
          vm=vmin*(Vb+.7)/(54.6+.7); conv={};aware={}
          for s in SH:
            P,V=C[s]; ok=(V>=vm)&(V<=VMAX); PP=np.where(ok,P,0); B=pbat(P,V,Vb,al,vm)
            j=np.unravel_index(PP.argmax(),PP.shape); conv[s]=(PP[j],B[j]); aware[s]=B.max()
          cv=max(conv.values()); out.append((al,vmin,Vb,cv[0],cv[1],max(aware.values()),
              *[conv[s][1] for s in SH],*[aware[s] for s in SH], SH.index(max(aware,key=aware.get))))
    return out
if __name__=="__main__":
    print("panel check",a,Rs,"Pmp",max((Voc+a*np.log(1-i/Isc)-Rs*i)*i for i in np.linspace(0,Isc*.999,5000)))
    print("patterns",{s:len(PART[s]) for s in SH},"fit",X.round(4),"fit eta",(Po/(Po+loss(Io,X))).round(3),"vs",eta)
    N=int(sys.argv[1])
    with Pool(4) as p: R=np.array(p.map(one,range(N)))
    np.save("R.npy",R)
    print("al vmin | aware vs PV-objective(any shape): mean  p95  max  share>2% | vs best single fixed shape(PV obj): mean p95 | aware fixed shape best | aware shape share")
    for k,al in enumerate((0,1,2)):
      for l,vm in enumerate((90,170,270)):
        q=R[:,k*9+l*3:k*9+l*3+3].reshape(-1,R.shape[2]); g=100*(q[:,5]/q[:,4]-1)
        fx=q[:,6:10]; b=fx.mean(0).argmax(); h=100*(q[:,5]/np.maximum(fx[:,b],1)-1)
        fa=q[:,10:14]; c=fa.mean(0).argmax()
        tot=100*(q[:,5].mean()/fx[:,b].mean()-1); tota=100*(q[:,5].mean()/fa[:,c].mean()-1)
        sh=np.bincount(q[:,14].astype(int),minlength=4)/len(q)
        print(al,vm,"|",g.mean().round(2),np.percentile(g,95).round(2),g.max().round(2),(g>2).mean().round(3),"|",SH[b],tot.round(2),np.percentile(h,95).round(2),"|",SH[c],tota.round(2),"|",sh.round(2))
