// ./robust shots CASE... : real shots, then all-on, garbage at several densities, single detectors, with two decoder objects per case that must agree. Prints slowest shot per kind.
#include "cascade.hpp"
#include <time.h>
#include <memory>
#include <random>
static double now(){timespec t;clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t);return t.tv_sec*1e6+t.tv_nsec*1e-3;}
static std::vector<uint8_t> rd(const std::string&f){std::ifstream i(f,std::ios::binary);return {(std::istreambuf_iterator<char>(i)),{}};}
int main(int c,char**a){ long want=atol(a[1]); std::mt19937_64 g(1234); int bad=0;
  for(int q=2;q<c;q++){ std::string d=a[q]; auto A=std::make_unique<cascade::Decoder>(),B=std::make_unique<cascade::Decoder>(); A->load(d+"/model.dem");B->load(d+"/model.dem"); int nb=A->nbytes,nd=A->F.D; auto X=rd(d+"/dets.b8"); auto O=rd(d+"/obs.b8"); long n=std::min<long>(want,X.size()/nb);
    auto go=[&](const char*name,long m,auto make,bool ref){ double mx=0,t0=now(); long f=0,low=0,dis=0; for(long i=0;i<m;i++){ std::vector<uint8_t> s=make(i); /* exact size: a read past the end is caught */ double t=now(); bool r=A->decode(s.data()); t=now()-t; mx=std::max(mx,t); float cf=A->confidence; low+=cf<=1; bool r2=B->decode(s.data()); dis+=r!=r2||cf!=B->confidence; if(ref)f+=r!=(O[i]&1);} bad+=dis; printf("%s %-10s %6ld shots: failures %ld, confidence<=1: %ld, two decoders differ %ld, mean %.0f us, slowest %.1f ms\n",d.c_str()+std::max(0,(int)d.size()-8),name,m,f,low,dis,(now()-t0)/m/2,mx/1e3); fflush(stdout); };
    go("real",n,[&](long i){return std::vector<uint8_t>(X.begin()+i*nb,X.begin()+(i+1)*nb);},true);
    go("empty",1,[&](long){return std::vector<uint8_t>(nb,0);},false);
    go("all on",2,[&](long){std::vector<uint8_t> s(nb,255); if(nd&7)s[nb-1]=(1<<(nd&7))-1; return s;},false);
    go("one on",nd,[&](long i){std::vector<uint8_t> s(nb,0); s[i>>3]=1<<(i&7); return s;},false);
    for(double p:{.02,.05,.1,.2,.5,.9}){ char nm[20]; sprintf(nm,"noise %.2f",p); go(nm,std::max(10l,want/200),[&](long){std::vector<uint8_t> s(nb,0); for(int k=0;k<nd;k++)if(g()%1000<p*1000)s[k>>3]|=1<<(k&7); return s;},false); }
    printf("  greedy %ld, capped %ld, slow tier %ld, handed %ld\n",A->full,A->capped,A->none,A->handed); }
  printf("%s\n",bad?"DISAGREE":"ok"); }
