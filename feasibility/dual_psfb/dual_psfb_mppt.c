/* Switching-level model of a dual-output PSFB (centre-tapped secondaries, ideal coupling, leakage/shim Ls on primary).
   Fixed step 10 ns. Each port has a secondary-side switch (SSPR) that can delay its conduction.
   Not modelled: dead time, Coss resonance/ringing, magnetising current, switching and core loss. */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#define NT 2001
static double tab[4][NT];
#include "mppt.h"
int main(int c,char**a){ /* args: pvfile out tend sspr E1 E2 tseg - tunplug n H algo seed guard treplug ; three PV segments, each tseg long */
 FILE*f=fopen(a[1],"r"); for(int k=0;k<3;k++)for(int j=0;j<NT;j++) if(fscanf(f,"%lf",&tab[k][j])!=1)return 1;
  fclose(f);
 FILE*o=fopen(a[2],"w"); double tend=atof(a[3]); int sspr=atoi(a[4]); double E[2]={atof(a[5]),atof(a[6])};
 double ts=atof(a[7]),tu=atof(a[9]),n=atof(a[10]),tp=atof(a[15]); M.algo=atoi(a[12]); M.guard=atoi(a[14]); srand48(atoi(a[13])); mppt_init();
 const int H=a[11]?atoi(a[11]):500; const double dt=5e-6/H,Ls=16e-6,Lo=32.5e-6,Co=325.52e-6,Cin=470e-6,Rb=.05,rL=.005,Vf=.8,Rp=.1,VCV=54.6,IP=40,IT=62.5;
 long N=(long)(tend/dt);
 double v=390,ip=0,i[2]={0,0},vo[2]={E[0],E[1]},d[2]={.3,.3},ph=.3,xi[2]={0,0},xv=0,xc[2]={0,0},cap[2]={0,0},ref[2]={0,0},vref=390,IT_=0;
 double av[2]={0,0},avv[2]={0,0},avin=0,aip=0,am[2]={0,0},mx[2]={-1,-1},mn[2]={1e9,1e9},pv=0; int s[2]={1,1},pol=1,wasneg=0,com=1;
 double iz=0,pb=0; /* primary current at the end of the freewheel: available for lagging/leading leg ZVS */
 fprintf(o,"t,vpv,ppv,i1,i2,v1,v2,ref1,ref2,ph,d1,d2,ripple1,ripple2,ip_end,ip_rms,psum,state,nre\n");
 for(long k=0;k<N;k++){ double t=k*dt; int h=k%H;
  if(h==0){ /* control once per half period */
   double en0=t<tu||t>=tp;
   for(int j=0;j<2;j++){am[j]=av[j]/H;avv[j]/=H;} double vm=k?avin/H:v;
   static int limited=0; static long nlim=0; if(k) vref+=(mppt(vm,pv/H,limited,5e-6)-vref)*.005;
   if(k&&(k/H)%40==0) fprintf(o,"%.6f,%.2f,%.1f,%.3f,%.3f,%.3f,%.3f,%.2f,%.2f,%.4f,%.4f,%.4f,%.2f,%.2f,%.2f,%.2f,%.1f,%d,%d\n",t,vm,pv/H,am[0],am[1],avv[0],avv[1],ref[0],ref[1],ph,d[0],d[1],mx[0]-mn[0],mx[1]-mn[1],iz,sqrt(aip/H),pb/H,M.state,M.nre);
   double soft=fmin(1,t/5e-3);
   for(int j=0;j<2;j++){ double e=VCV-(k?avv[j]:vo[j]); double u=20*e+xc[j]; cap[j]=fmin(fmax(u,0),IP*soft); if(u<IP||e<0) xc[j]=fmin(fmax(xc[j]+.02*e,-IP),IP);}
   if(!en0)cap[0]=0;
   double ev=vm-vref,lim=fmin(IT*soft,cap[0]+cap[1]),u=1.0*ev+xv; IT_=fmin(fmax(u,0),lim); if((u<lim||ev<0)&&(u>0||ev>0)) xv+=.004*ev;
   nlim=(u>=lim&&ev>.005*vref)?nlim+1:0; limited=nlim>100; ref[0]=fmin(IT_,cap[0]); ref[1]=fmin(IT_-ref[0],cap[1]);
   if(sspr){ for(int j=0;j<2;j++){ double e=ref[j]-am[j],ff=(avv[j]+Vf)/(n*vm); if(k==0)ff=.3; double w=ff+.004*e+xi[j]; d[j]=fmin(fmax(w,0),.95); if(w==d[j])xi[j]+=.0004*e; if(ref[j]<.05){d[j]=0;xi[j]=0;} } ph=fmax(d[0],d[1]); }
   else { double e=ref[0]+ref[1]-am[0]-am[1],ff=(fmin(avv[0],avv[1])+Vf)/(n*vm); if(k==0)ff=.3; double w=ff+.002*e+xi[0]; ph=fmin(fmax(w,0),.95); if(w==ph)xi[0]+=.0002*e; d[0]=d[1]=ph; }
   for(int j=0;j<2;j++){av[j]=avv[j]=0;mx[j]=-1;mn[j]=1e9;} avin=aip=pv=pb=0; pol=-pol; wasneg=1; com=1; iz=fabs(ip);
  }
  int act=h<ph*H; double vab=act?pol*v:0, x=ip*pol; /* x: current in the direction of this half cycle */
  if(act&&wasneg&&x>=0){wasneg=0; if(sspr)s[0]=s[1]=0;}
  if(sspr&&act&&!wasneg) for(int j=0;j<2;j++) if(d[j]>0&&h>=(ph-d[j])*H&&!s[j]){ s[j]=1; com=1; }
  if(!sspr)s[0]=s[1]=1;
  double need=n*(s[0]*i[0]+s[1]*i[1]), vr[2]={0,0}; 
  if(act){
   if(com){ x+=(v-Rp*x)/Ls*dt; if(!wasneg&&x>=need){x=need;com=0;} }
   else { double vs=n*(v-Rp*x); double g=0; for(int j=0;j<2;j++)g+=s[j]*n*n/Lo; double r=1/(1+Ls*g); /* inductive divider */
     double back=0; for(int j=0;j<2;j++)back+=s[j]*n*(vo[j]+Vf)/Lo*Ls*n; vs=r*(vs+back); for(int j=0;j<2;j++)if(s[j])vr[j]=vs; x=need; }
  } else { x-=Rp*x/Ls*dt; /* both rectifier halves conduct, so ip just circulates */ }
  ip=x*pol;
  double ib,iin=vab*ip/v;
  for(int j=0;j<2;j++){ i[j]+=(vr[j]-Vf-rL*i[j]-vo[j])/Lo*dt; if(i[j]<0)i[j]=0; ib=(vo[j]-E[j])/Rb; if(ib<0)ib=0; vo[j]+=(i[j]-ib)/Co*dt; pb+=i[j]*(vo[j]+Vf+rL*i[j]);
   av[j]+=i[j];avv[j]+=vo[j]; if(i[j]>mx[j])mx[j]=i[j]; if(i[j]<mn[j])mn[j]=i[j]; }
  int sh=t<ts?0:t<2*ts?1:2; double q=v/480*(NT-1); int z=q<0?0:q>NT-2?NT-2:(int)q; double ipv=tab[sh][z]+(q-z)*(tab[sh][z+1]-tab[sh][z]);
  v+=(ipv-iin)/Cin*dt; avin+=v; pv+=v*ipv; pb+=Rp*ip*ip; aip+=ip*ip;
 } fclose(o); return 0; }
