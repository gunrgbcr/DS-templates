// ./dec CASE [max_shots] [pred_out] ; env: HAND SURE JOINT ENOUGH AGREE BACK LOST WORK GEPS A=delta,eps,K,alpha B=delta,eps,K,alpha REPS FIRST IDX NOTAIL
#include "cascade.hpp"
#include <time.h>
static double now(clockid_t c=CLOCK_THREAD_CPUTIME_ID){timespec t;clock_gettime(c,&t);return t.tv_sec*1e6+t.tv_nsec*1e-3;}
static std::vector<uint8_t> rd(const std::string&f){std::ifstream i(f,std::ios::binary);return {(std::istreambuf_iterator<char>(i)),{}};}
int main(int c,char**a){
  std::string d=a[1]; static cascade::Decoder D; auto g=[&](const char*n,double x){const char*s=getenv(n);return s?atof(s):x;};
  D.P.hand=g("HAND",D.P.hand);D.P.sure=g("SURE",D.P.sure);D.P.joint=g("JOINT",D.P.joint);D.P.enough=g("ENOUGH",D.P.enough);D.P.agree=g("AGREE",D.P.agree);D.P.back=g("BACK",D.P.back);D.P.lost=g("LOST",D.P.lost);D.P.work=g("WORK",D.P.work);if(getenv("GEPS"))D.H.geps=atof(getenv("GEPS"));
  auto sw=[&](const char*n,cascade::Sweep&s){const char*e=getenv(n); if(e)sscanf(e,"%f,%f,%d,%f",&s.delta,&s.eps,&s.K,&s.alpha);}; sw("A",D.P.a);sw("B",D.P.b);sw("C",D.P.c);sw("T",D.P.e);
  double t=now(); D.load(d+"/model.dem"); double setup=now()-t;
  auto X=rd(d+"/dets.b8"); long first=g("FIRST",0),n=(long)X.size()/D.nbytes-first; X.resize(X.size()+64); if(c>2)n=std::min(n,atol(a[2])); const uint8_t*x=&X[first*D.nbytes];
  std::vector<uint8_t> p(n); std::vector<float> cf(n),us(n); double best=1e18; int reps=g("REPS",1);
  for(int q=0;q<reps;q++){ D.shots=D.look=D.handed=D.wide=D.fell=D.none=D.capped=D.full=D.peek=0; t=now(); for(long i=0;i<n;i++){p[i]=D.decode(x+i*D.nbytes);cf[i]=D.confidence;} best=std::min(best,now()-t);} 
  if(getenv("PROF")){ double T=0; for(int i=0;i<3;i++)T+=D.H.tm[i]; uint64_t q0=__rdtsc(); double w=now(CLOCK_MONOTONIC); while(now(CLOCK_MONOTONIC)-w<10000); double f=(__rdtsc()-q0)/(now(CLOCK_MONOTONIC)-w); double h=D.H.s_n; fprintf(stderr,"per handed shot: dual %.1f F %.1f E %.1f lists %.1f sweep %.1f us; cand %.0f states %.0f\n",D.H.tm[3]/f/h,D.H.tm[4]/f/h,D.H.tm[5]/f/h,D.H.tm[1]/f/h,D.H.tm[2]/f/h,D.H.s_cand/h,D.H.s_states/h); }
  double hs=(double)D.handed/n,ws=(double)D.wide/n,ls=(double)D.look/n; long fl=D.fell,cp=D.capped,no=D.none,gr=D.full; double pk=(double)D.peek/n;
  if(!getenv("NOTAIL")){ for(long i=0;i<n;i++){ double u=now(CLOCK_MONOTONIC); D.decode(x+i*D.nbytes); us[i]=now(CLOCK_MONOTONIC)-u; } std::sort(us.begin(),us.end()); }
  auto O=rd(d+"/obs.b8"); long f=0; for(long i=0;i<n;i++)f+=p[i]!=(O[first+i]&1);
  auto m=rd(d+"/meta.json"); m.push_back(0); int R=atoi(strstr((char*)m.data(),"\"rounds\":")+9);
  printf("{\"shots\": %ld, \"failures\": %ld, \"us_per_shot\": %.3f, \"us_per_round\": %.3f, \"p99\": %.2f, \"p99.9\": %.2f, \"max\": %.0f, \"looked\": %.5f, \"quick\": %.5f, \"handed\": %.5f, \"wide\": %.5f, \"fell_back\": %ld, \"none\": %ld, \"capped\": %ld, \"greedy\": %ld, \"setup_ms\": %.0f}\n",n,f,best/n,best/n/R,us[n*99/100],us[n*999/1000],us[n-1],ls,pk,hs,ws,fl,no,cp,gr,setup/1e3);
  if(c>3){std::ofstream o(a[3],std::ios::binary);o.write((char*)p.data(),n);std::ofstream q(std::string(a[3])+".conf",std::ios::binary);q.write((char*)cf.data(),4*n);} }
