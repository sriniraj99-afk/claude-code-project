"""SGO / PSO / P&O on the dual-output PSFB. SIMULATED. usage: run_mppt.py OUT nseeds H"""
import sys,subprocess,os; sys.path.insert(0,'..')
import numpy as np
from multiprocessing.pool import ThreadPool
from check_gain import a,Rs,I0,Isc,VBY
from two_ev_cv import ocv
W,NS,H=sys.argv[1],int(sys.argv[2]),sys.argv[3]; os.makedirs(W,exist_ok=True)
def pv(g):
    g=np.array(g,float); i=np.linspace(1e-4,1,20000)*g.max()*Isc*.99999
    x=(g[:,None]*Isc-i)/I0+1; V=np.maximum(np.where(x>1e-9,a*np.log(np.maximum(x,1e-9))-Rs*i,-9),-VBY).sum(0)
    vv=np.linspace(0,480,2001); I=np.interp(vv,V[::-1],i[::-1],right=0); P=vv*I; k=P.argmax()
    pk=[(round(vv[j]),round(P[j])) for j in range(1,2000) if P[j]>P[j-1] and P[j]>=P[j+1]]; return I,vv[k],P[k],pk
SUN=[1]*12; P2=[.62]*8+[.2]*4; P3=[1]*4+[.7]*4+[.5]*4
def wr(name,pats):
    c=[pv(p) for p in pats]; open(f'{W}/{name}.txt','w').write('\n'.join('%.6f'%x for x in np.concatenate([q[0] for q in c]))); return [q[2] for q in c],[q[3] for q in c]
G,PK=wr('shade',[SUN,P2,P3]); print('peaks (V,W):',PK); wr('sun',[SUN]*3)
T=.7
def go(j):
    name,pvf,alg,seed,guard,tu,tp,tend=j; f=f'{W}/{name}_{alg}_{seed}_{guard}.csv'
    subprocess.run(['./dual_mppt',f'{W}/{pvf}.txt',f,str(tend),'1',str(ocv(.8)),str(ocv(.3)),str(T),'0',str(tu),'0.32',H,str(alg),str(seed),str(guard),str(tp)],check=True)
    return j,np.genfromtxt(f,delimiter=',',names=True)
J=[('shade','shade',al,s,1,9,9,3*T) for al in(1,3,2) for s in range(NS)]+[('shade','shade',0,0,1,9,9,3*T)]+[('plug','sun',1,s,g,.7,1.1,1.6) for g in(0,1) for s in range(min(NS,10))]
R=ThreadPool(4).map(go,J); nm={0:'P&O',1:'SGO',2:'PSO',3:'SGO1'}
for al in(1,3,2,0):
    for k,lab in enumerate(['sun','shade-2','shade-3']):
        e=[];tt=[];en=[]
        for j,d in R:
            if j[0]!='shade' or j[2]!=al: continue
            m=(d['t']>=k*T)&(d['t']<(k+1)*T); p=d['ppv'][m]/G[k]; t=d['t'][m]-k*T; e.append(p[-100:].mean()*100); en.append(p.mean()*100)
            ok=p>=.95*p[-100:].mean(); b=np.where(~ok)[0]; tt.append((t[b[-1]] if len(b) else 0)*1e3)
        e,tt,en=map(np.array,(e,tt,en)); print(f"{nm[al]:4s} {lab:8s} runs {len(e):2d} final {e.mean():6.2f}% (min {e.min():6.2f}, sd {e.std():4.2f}) hits>=98%: {(e>=98).sum()}/{len(e)}  settle {tt.mean():4.0f} ms (max {tt.max():4.0f})  energy over 0.7 s {en.mean():5.1f}%")
for g in(0,1):
    q=[d for j,d in R if j[0]=='plug' and j[4]==g]; f=lambda d,a,b:d['ppv'][(d['t']>=a)&(d['t']<b)].mean()
    print('guard',g,'EV1 away 0.7-1.1 s: P',*(f"{np.mean([f(d,a,b) for d in q]):.0f}" for a,b in((.6,.7),(.72,1.1),(1.12,1.5),(1.5,1.6))),'min last',round(min(f(d,1.5,1.6) for d in q)),'restarts',np.mean([d['nre'][-1] for d in q]),'(windows before/away/back/last)')
pk=max(max(d['i1'].max(),d['i2'].max()) for _,d in R); [print('  over 41 A:',j[:5],'t=%.3f'%d['t'][np.maximum(d['i1'],d['i2']).argmax()],'%.1f'%max(d['i1'].max(),d['i2'].max())) for j,d in R[:] if max(d['i1'].max(),d['i2'].max())>44][:0]; w=max(R,key=lambda q:max(q[1]['i1'].max(),q[1]['i2'].max())); print('worst at',w[0][:5],w[1]['t'][np.maximum(w[1]['i1'],w[1]['i2']).argmax()]); print('max port current %.1f A'%pk)
