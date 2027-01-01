"""How much of full 4S3P-TCT reconfiguration gain survives if only K of 12 panels are switchable?"""
import numpy as np, itertools, sys
import check_gain as c
from multiprocessing import Pool
home=np.arange(12)//3
def assigns(K):
    mv=[r*3+j for j in range(3) for r in range(4)][:K]
    rows=sorted(home[mv]); seen=set()
    def rec(cnt,cur):
        if len(cur)==K: seen.add(tuple(cur)); return
        for r in range(4):
            if cnt[r]: cnt[r]-=1; rec(cnt,cur+[r]); cnt[r]+=1
    rec([rows.count(r) for r in range(4)],[])
    A=np.tile(home,(len(seen),1)); A[:,mv]=np.array(list(seen)).reshape(len(seen),K); return A
AS={}
for K in (0,2,4,6,8):
    A=assigns(K) if K else home[None]; AS[K]=np.array([[np.where(x==r)[0] for r in range(4)] for x in A])
AS[12]=c.PART[(4,3)]
def shade(r,kind):
    g=np.full(12,1.0)
    if kind=="random":
        k=r.integers(2,10); lv=r.choice(np.arange(.2,.95,.1),r.integers(1,4),replace=False); g[r.choice(12,k,replace=False)]=r.choice(lv,k)
    else: # contiguous shadow block on 4x3 physical layout
        G=g.reshape(4,3); h=r.integers(1,4); w=r.integers(1,4); y=r.integers(0,5-h); x=r.integers(0,4-w); G[y:y+h,x:x+w]=r.choice(np.arange(.2,.9,.1))
    return g
def one(a):
    seed,kind=a; g=shade(np.random.default_rng(seed),kind); o=[]
    for K in AS:
        c.PART[(4,3)]=AS[K]; P,V=c.curves(g,(4,3)); o.append(np.where(V>=90,P,0).max())
    return o
if __name__=="__main__":
    N=int(sys.argv[1]); print({k:len(v) for k,v in AS.items()})
    with Pool(4) as p:
        for kind in("random","block"):
            m=np.array(p.map(one,[(s,kind) for s in range(N)])).sum(0); print(kind,"gain over static %",dict(zip(AS,(100*(m/m[0]-1)).round(2))),"share of full gain",((m-m[0])/(m[-1]-m[0])).round(2))
