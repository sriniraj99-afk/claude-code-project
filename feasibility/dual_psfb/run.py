"""Runs the dual-output PSFB cases. All results are SIMULATED. n, Vf, DCR, Rp, Rb and the battery OCV curve are design choices or assumptions."""
import sys,subprocess,os; sys.path.insert(0,'..')
import numpy as np
from check_gain import a,Rs,I0,Isc,VBY
from two_ev_cv import ocv
W=os.environ.get('OUT','.')
def pv(g):
    g=np.array(g,float); i=np.linspace(1e-4,1,20000)*g.max()*Isc*.99999
    x=(g[:,None]*Isc-i)/I0+1; V=np.maximum(np.where(x>1e-9,a*np.log(np.maximum(x,1e-9))-Rs*i,-9),-VBY).sum(0)
    vv=np.linspace(0,480,2001); I=np.interp(vv,V[::-1],i[::-1],right=0); P=vv*I; k=P.argmax(); return I,vv[k],P[k]
SUN=[1]*12; SHD=[.62]*8+[.2]*4
A,B=pv(SUN),pv(SHD); open(W+'/pv.txt','w').write('\n'.join('%.6f'%x for x in np.r_[A[0],B[0]])+'\n%.4f %.4f\n'%(A[1],B[1]))
print('GMPP sun %.0f W @%.0f V; shaded %.0f W @%.0f V'%(A[2],A[1],B[2],B[1]))
n=os.environ.get('N','0.32'); X='9'; H=os.environ.get('H','500')
CASES={'A_noSSPR':(.06,0,.8,.3,X,X,X),'B_SSPR_shade':(.16,1,.8,.3,'.05','.11',X),'C_CV':(.06,1,.97,.3,X,X,X),'D_unplug':(.1,1,.8,.3,X,X,'.05'),'E_equal_noSSPR':(.06,0,.5,.5,X,X,X)}
ps=[subprocess.Popen(['./dual',W+'/pv.txt',f'{W}/{k}.csv',str(c[0]),str(c[1]),str(ocv(c[2])),str(ocv(c[3])),*c[4:],n,H]) for k,c in CASES.items()]
[p.wait() for p in ps]
def rep(k,t0,t1,tag,gm):
    d=np.genfromtxt(f'{W}/{k}.csv',delimiter=',',names=True); m=(d['t']>=t0)&(d['t']<t1); q=lambda c:d[c][m].mean()
    print(f"{k:15s}{tag:10s} Vpv {q('vpv'):5.0f} Ppv {q('ppv'):6.0f} ({100*q('ppv')/gm:5.1f}% GMPP) I1 {q('i1'):5.1f}/{q('ref1'):4.1f} I2 {q('i2'):5.1f}/{q('ref2'):4.1f} V {q('v1'):.1f}/{q('v2'):.1f} ph {q('ph'):.2f} d {q('d1'):.2f}/{q('d2'):.2f} dI {q('ripple1'):.1f}/{q('ripple2'):.1f} bal {100*q('psum')/q('ppv'):.1f}% ip_fw {q('ip_end'):.1f} iprms {q('ip_rms'):.1f} sdI {d['i1'][m].std():.2f}/{d['i2'][m].std():.2f}")
S,H=A[2],B[2]
rep('E_equal_noSSPR',.05,.06,'equal SoC',S); rep('A_noSSPR',.05,.06,'80/30%',S)
rep('B_SSPR_shade',.04,.05,'sun',S); rep('B_SSPR_shade',.1,.11,'shaded',H); rep('B_SSPR_shade',.15,.16,'recovered',S)
rep('C_CV',.05,.06,'97/30%',S); rep('D_unplug',.04,.05,'both',S); rep('D_unplug',.09,.1,'EV1 out',S)
for k in ('B_SSPR_shade','D_unplug'):
    d=np.genfromtxt(f'{W}/{k}.csv',delimiter=',',names=True); t=d['t']; e=.05
    for c in('i1','i2'): print(k,c,'peak after event %.1f A'%d[c][t>.03].max())
    f=d['ppv'][(t>.08)&(t<.1)].mean(); print('  Vpv range',d['vpv'][t>.03].min(),d['vpv'][t>.03].max())
    if k[0]=='B':
        for t0,g in((.05,H),(.11,S)):
            m=(t>=t0)&(t<t0+.05 if t0>.1 else t<.11); bad=np.where(abs(d['ppv'][m]/float([A[2],B[2]][t0<.1])-1)>.02)[0]; print('  settle to 2%% of GMPP after %.3f s: %.1f ms'%(t0,1e3*(t[m][bad[-1]]-t0) if len(bad) else 0))
