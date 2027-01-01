/* MPPT supervisor: outputs a PV voltage reference. algo 0 = P&O, 1 = SGO (eqs. 8-10 of Sci. Rep. 16:9596 applied to Vref, gamma = 0.2 (ASSUMED, not in the paper), sigma1 = 0.1, sigma2 = 0.9 from its Table 3), 2 = PSO (Table 3), 3 = SGO with gamma = 1.
   Same population, same initial positions, same sampling rule, same stop rule for SGO and PSO. */
#define NP 5
#define VLO 200.  /* lowest voltage from which n=0.32 can still feed a 54.6 V battery */
#define VHI 440.
#define EVMAX 60   /* same budget of power samples for SGO and PSO */
#define TOL 6.0   /* population spread (V) that ends the search */
static struct { int algo,ne,guard,state,nre,phase,j,it; double x[NP],f[NP],y,vel[NP],pbx[NP],gx,gf,hold; double t,tin,acc; int na; double tdev,po_v,po_p,po_d; double newx[NP],newf[NP]; } M;
static double clampv(double v){return v<VLO?VLO:v>VHI?VHI:v;}
static void mppt_init(void){ M.state=1;M.ne=0;M.phase=0;M.j=0;M.it=0;M.gf=-1;M.t=M.tin=M.acc=0;M.na=0;M.tdev=0;
 for(int j=0;j<NP;j++){M.x[j]=VLO+(VHI-VLO)*(j+drand48())/NP;M.f[j]=-1;M.vel[j]=0;} M.y=M.x[0]; M.po_v=390;M.po_p=0;M.po_d=-4; if(M.algo==0){M.state=2;M.y=390;} }
static void propose(void){ int j=M.j; double x=M.x[j];
 if(M.algo!=2){ if(M.phase==1) M.y=clampv((M.algo==1?.2:1.)*x+drand48()*(M.gx-x));
  else { int r; do r=(int)(drand48()*NP); while(r==j||r==NP); double s=M.f[j]>M.f[r]?1:-1; M.y=clampv(x+s*.1*(x-M.x[r])+.9*(M.gx-x)); } }
 else { double q=(double)M.ne/EVMAX,w=1-.9*q,c1=2-q,c2=1+q; M.vel[j]=w*M.vel[j]+c1*drand48()*(M.pbx[j]-x)+c2*drand48()*(M.gx-x); M.y=clampv(x+M.vel[j]); } }
static double mppt(double v,double p,int lim,double dt){
 M.t+=dt;
 if(M.algo==0){ if(M.t>4e-3){M.acc+=p;M.na++;} if(M.t>=5e-3){ double P=M.acc/M.na; if(P<M.po_p)M.po_d=-M.po_d; M.po_p=P; M.y=clampv(M.y+M.po_d); M.t=0;M.acc=0;M.na=0; } return M.y; }
 if(M.state==2){ /* hold */
  int dev=fabs(p-M.gf)>.05*M.gf; if(M.guard&&lim)dev=0; M.tdev=dev?M.tdev+dt:0;
  if(M.tdev>10e-3){ M.nre++; mppt_init(); } return M.y; }
 /* sampling: accept after 1 ms inside 1.5 % of the reference (or 15 ms timeout), average the last 1 ms */
 int in=fabs(v-M.y)<.015*M.y; if(in){M.tin+=dt;M.acc+=p;M.na++;} else {M.tin=0;M.acc=0;M.na=0;}
 if(M.tin<1e-3&&M.t<15e-3) return M.y;
 double P=M.na?M.acc/M.na:p; int j=M.j; M.ne++; double ym=M.y; if(!in) ym=clampv(v); /* store the voltage really reached */ M.t=M.tin=M.acc=0;M.na=0;
 if(M.phase==0){ M.f[j]=P; M.x[j]=ym; M.pbx[j]=ym; if(P>M.gf){M.gf=P;M.gx=M.x[j];} }
 else if(M.algo!=2){ if(P>M.f[j]){M.f[j]=P;M.x[j]=ym;} if(P>M.gf){M.gf=P;M.gx=ym;} }
 else { M.x[j]=ym; if(P>M.f[j]){M.f[j]=P;M.pbx[j]=ym;} if(P>M.gf){M.gf=P;M.gx=ym;} }
 if(++M.j==NP){ M.j=0; if(M.phase==0)M.phase=1; else if(M.algo!=2&&M.phase==1)M.phase=2; else {M.phase=1;M.it++;}
  double lo=1e9,hi=-1e9; for(int k=0;k<NP;k++){lo=fmin(lo,M.x[k]);hi=fmax(hi,M.x[k]);}
  if(hi-lo<TOL||M.ne>=EVMAX){ M.state=2;M.y=M.gx;M.tdev=-15e-3; return M.y; } }
 if(M.phase==0)M.y=M.x[M.j]; else propose(); return M.y; }
