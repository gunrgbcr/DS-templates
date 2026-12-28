// ./robust shots CASE... : real shots, then empty, all on, single detections and garbage at several densities, exact-size inputs, two decoders that must agree, whole-memory and live. Build with -fsanitize=address,undefined.
#include "small.hpp"
#include <random>
#include <time.h>
static double now(){timespec t;clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t);return t.tv_sec*1e6+t.tv_nsec*1e-3;}
static std::vector<uint8_t> rd(const std::string&f){std::ifstream i(f,std::ios::binary);return {(std::istreambuf_iterator<char>(i)),{}};}
int main(int c,char**a){ long want=atol(a[1]); std::mt19937_64 g(1234); long bad=0;
  for(int q=2;q<c;q++){ std::string d=a[q]; auto A=std::make_unique<stream::Decoder>(),B=std::make_unique<stream::Decoder>(); if(getenv("CAREFUL"))A->P=B->P=stream::Params::careful(); for(auto*D:{A.get(),B.get()}){ auto u=std::make_unique<stream::Small>(D->P); if(getenv("MIDDLE"))u->middle(); D->T=std::move(u); } A->load(d+"/model.dem");B->load(d+"/model.dem"); int nb=A->nbytes,nd=A->M.D; auto X=rd(d+"/dets.b8"); long n=std::min<long>(want,X.size()/nb);
    auto go=[&](const char*name,long m,auto make){ double mx=0,t0=now(); long low=0,dis=0,df=0; for(long i=0;i<m;i++){ std::vector<uint8_t> s=make(i); double t=now(); bool r=A->decode(s.data()); mx=std::max(mx,now()-t); float cf=A->confidence; low+=cf<=1; if(!(cf>=0&&cf<=100))bad++; bool r2=B->decode(s.data()); dis+=r!=r2||cf!=B->confidence; t=now(); bool l=A->live(s.data()); mx=std::max(mx,now()-t); if(!(A->confidence>=0&&A->confidence<=100))bad++; dis+=l!=B->live(s.data()); df+=l!=r;} bad+=dis; printf("%s %-10s %5ld shots: unsure %ld, live answers otherwise %ld, two decoders differ %ld, slowest %.1f ms\n",d.c_str()+std::max(0,(int)d.size()-8),name,m,low,df,dis,mx/1e3); fflush(stdout); };
    go("real",n,[&](long i){return std::vector<uint8_t>(X.begin()+i*nb,X.begin()+(i+1)*nb);});
    go("empty",1,[&](long){return std::vector<uint8_t>(nb,0);});
    go("all on",2,[&](long){std::vector<uint8_t> s(nb,255); if(nd&7)s[nb-1]=(1<<(nd&7))-1; return s;});
    go("one on",std::min(nd,600),[&](long i){std::vector<uint8_t> s(nb,0); s[i>>3]=1<<(i&7); return s;});
    for(double p:{.02,.05,.1,.15,.2,.5,.9}){ char nm[20]; sprintf(nm,"noise %.2f",p); go(nm,std::max(10l,want/20),[&](long){std::vector<uint8_t> s(nb,0); for(int k=0;k<nd;k++)if(g()%1000<p*1000)s[k>>3]|=1<<(k&7); return s;}); }
    printf("  gave up %ld, capped %ld, missed %ld, split %ld, blocks %ld, forced %ld\n",A->ngave,A->T->capped(),A->nmiss,A->nsplit,A->nblock,A->nforced); }
  printf("%s\n",bad?"DISAGREE":"ok"); }
