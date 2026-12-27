// hard.hpp - approximate maximum-likelihood specialist for ambiguous shots.
// 1) all-pairs distances (set-up), 2) per shot: feasible matching duals -> reduced cost of every hyperedge,
// 3) keep hyperedges with reduced cost < delta, 4) sweep over them summing probabilities per (open syndrome, logical).
#pragma once
#include <vector>
#include <string>
#include <fstream>
#include <map>
#include <queue>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstdio>
#include <immintrin.h>
struct HardDecoder {
  struct Params { float delta=7, eps=1e-3f; int K=100; float alpha=.9; int greedy=1; float mid=1; float geps=1e-7f; int cls=0; int ord=1; int dual=2; } P;
  struct Err { float w, r; int nd; int d[6]; int nc; int c[4]; uint8_t obs; };
  struct Edge { int u, v; float w; double p; int obs=0; }; std::vector<uint8_t> BL;
  int nd=0; std::vector<Err> E; std::vector<Edge> C; std::vector<std::vector<int>> D2E;
  std::vector<float> dist, B; std::vector<int> graph; std::vector<std::array<float,3>> pos;
  static constexpr float INF=1e9f;
  // stats
  double s_cand=0, s_states=0, s_open=0; long s_n=0;
  float confidence=0; bool Lint=false;
  bool load(const std::string& f){
    std::ifstream in(f); if(!in) return false; std::string l;
    std::map<std::vector<int>,int> em; std::map<std::array<int,3>,int> cm;
    std::vector<double> ep; 
    while(std::getline(in,l)){
      if(l.rfind("error(",0)==0){
        double p=atof(l.c_str()+6); size_t q=l.find(')'); const char*s=l.c_str()+q+1;
        std::vector<std::vector<int>> comps(1); 
        while(*s){ while(*s==' ')s++; if(!*s)break; if(*s=='^'){comps.emplace_back();s++;}
          else if(*s=='D'){int x=strtol(s+1,(char**)&s,10);comps.back().push_back(x);nd=std::max(nd,x+1);}
          else if(*s=='L'){strtol(s+1,(char**)&s,10);comps.back().push_back(-1);} else s++; }
        std::map<int,int> cnt; std::vector<int> cs;
        for(auto&c:comps){ std::array<int,3> k{-1,-1,0}; int m=0; for(int x:c){cnt[x]^=1; if(x<0)k[2]^=1; else k[m++]=x;}
          if(m==2&&k[0]>k[1])std::swap(k[0],k[1]);
          if(!cm.count(k)){cm[k]=C.size();C.push_back({k[0],k[1],0,0,k[2]}); if(k[2]&&k[1]>=0)Lint=true;}
          int id=cm[k]; C[id].p=C[id].p*(1-p)+p*(1-C[id].p); cs.push_back(id);}
        std::vector<int> key; for(auto&x:cnt) if(x.second) key.push_back(x.first);
        if(!em.count(key)){ em[key]=E.size(); Err e{}; e.obs=0;e.nd=0; for(int x:key){ if(x<0)e.obs=1; else e.d[e.nd++]=x;} e.nc=cs.size(); for(size_t i=0;i<cs.size()&&i<4;i++)e.c[i]=cs[i]; E.push_back(e); ep.push_back(p);} 
        else { double&q0=ep[em[key]]; q0=q0*(1-p)+p*(1-q0);} }
      else if(l.rfind("detector(",0)==0){ float x,y,t;int id; if(sscanf(l.c_str(),"detector(%f, %f, %f) D%d",&x,&y,&t,&id)==4){ if((int)pos.size()<=id)pos.resize(id+1); pos[id]={x,y,t}; nd=std::max(nd,id+1);} }
    }
    for(size_t i=0;i<E.size();i++){E[i].r=ep[i]/(1-ep[i]);E[i].w=-log(E[i].r);}
    for(auto&c:C)c.w=-log(c.p/(1-c.p));
    D2E.resize(nd); for(size_t i=0;i<E.size();i++)for(int j=0;j<E[i].nd;j++)D2E[E[i].d[j]].push_back(i);
    // distances
    std::vector<std::vector<std::pair<int,float>>> adj(nd); B.assign(nd,INF);
    BL.assign(nd,0); std::vector<float> BO(nd,INF); for(auto&c:C) if(c.v<0&&c.obs)BO[c.u]=std::min(BO[c.u],c.w);
    for(auto&c:C){ if(c.v<0)B[c.u]=std::min(B[c.u],c.w); else {adj[c.u].push_back({c.v,c.w});adj[c.v].push_back({c.u,c.w});} }
    dist.assign((size_t)nd*nd+16,INF); graph.assign(nd,-1);
    typedef std::pair<float,int> Q;
    auto run=[&](float*d,std::priority_queue<Q,std::vector<Q>,std::greater<Q>>&q){ while(!q.empty()){auto [x,u]=q.top();q.pop(); if(x>d[u])continue; for(auto&[v,w]:adj[u]) if(x+w<d[v]){d[v]=x+w;q.push({d[v],v});}} };
    for(int s=0;s<nd;s++){ std::priority_queue<Q,std::vector<Q>,std::greater<Q>> q; float*d=&dist[(size_t)s*nd]; d[s]=0; q.push({0,s}); run(d,q); }
    { std::priority_queue<Q,std::vector<Q>,std::greater<Q>> q; for(int i=0;i<nd;i++) if(B[i]<INF)q.push({B[i],i}); run(B.data(),q); std::priority_queue<Q,std::vector<Q>,std::greater<Q>> q2; for(int i=0;i<nd;i++) if(BO[i]<INF)q2.push({BO[i],i}); run(BO.data(),q2); for(int i=0;i<nd;i++)BL[i]=BO[i]<INF&&BO[i]<=B[i]+1e-4f; if(Lint)fprintf(stderr,"warning: L on interior edges\n"); }
    m1.resize(nd+1);m2.resize(nd+1);s1.resize(nd+1);ex.resize(C.size());cand.resize(E.size());red.resize(E.size());
    slot.assign(nd,-1);seen.assign(E.size(),0);isdet.assign(nd,0);remd.assign(nd,0);
    basis.resize(nd); for(int i=0;i<nd;i++)basis[i]=dist[i]>=INF; prep(); return true; }
  std::vector<float> m1,m2,ex,red; std::vector<int> s1,cand,slot,remd; std::vector<uint8_t> seen,isdet;
  std::vector<int> S; std::vector<float> y;
  // state arrays
  struct St{uint64_t k;float p,q,f[2];}; struct Mem{uint64_t k;uint32_t ep;float f;}; std::vector<Mem> mem=std::vector<Mem>(8192); uint32_t mep=1; uint64_t MB[2],usedever; std::vector<uint8_t> basis; uint64_t lam=0; float H[64]; int sdet[64]; int harg[64]; std::vector<uint8_t> gone; // q = p * lookahead
  void lookahead(int b){ int u=sdet[b]; float x=B[u]; int g=-1; const float*d=&dist[(size_t)u*nd]; for(size_t j=0;j<S.size();j++) if(!gone[j]&&S[j]!=u){ float z=d[S[j]]-y[j]; if(z<x){x=z;g=j;} } harg[b]=g; if(g<0&&BL[u])lam|=1ull<<b; else lam&=~(1ull<<b); H[b]=std::exp(-P.alpha*x); }
  void rescore(uint64_t used){ for(auto&s:A){ float q=s.p; uint64_t k=s.k&used; while(k){q*=H[__builtin_ctzll(k)];k&=k-1;} s.q=q; } }
  struct Buf{ std::vector<St> v; size_t n=0; size_t size()const{return n;} void clear(){n=0;} void resize(size_t m){ if(v.size()<m)v.resize(m*2); n=m; } void push_back(const St&s){resize(n+1);v[n-1]=s;} St&operator[](size_t i){return v[i];} St*begin(){return v.data();} St*end(){return v.data()+n;} bool empty()const{return !n;} void swap(Buf&o){v.swap(o.v);std::swap(n,o.n);} } A,A2; std::vector<int> ht; 
  std::vector<float> tmp,tmq;
  void prune(float eps,int K){
    float mx=0; for(auto&s:A)mx=std::max(mx,s.q); float th=mx*eps;
    size_t j=0; for(size_t i=0;i<A.size();i++) if(A[i].q>=th)A[j++]=A[i]; A.resize(j);
    if((int)j>K){ tmp.resize(j); for(size_t i=0;i<j;i++)tmp[i]=A[i].q; std::nth_element(tmp.begin(),tmp.begin()+(j-K),tmp.end()); th=tmp[j-K]; j=0; for(size_t i=0;i<A.size();i++) if(A[i].q>=th)A[j++]=A[i]; A.resize(j);} 
    if(mx>0&&(mx<1e-12f)){for(auto&s:A){s.p*=1e12f;s.q*=1e12f;}}
  }

  // ---- decode ----
  static inline uint64_t tsc(){return __rdtsc();}
  double tm[6]={0,0,0,0,0,0}; long esc=0,n_look=0;
  std::vector<int> pc[4]; std::vector<float> EW; int NC=0;   // padded component index, SoA
  static constexpr int W=16; struct Mask{uint64_t w[W];};
  std::vector<int> loc, dl; std::vector<Mask> nbm; std::vector<std::vector<int>> L; std::vector<uint8_t> done;
  void prep(){ int m=C.size(); NC=m; ex.resize(m+1); for(int j=0;j<4;j++){pc[j].resize(E.size());for(size_t e=0;e<E.size();e++)pc[j][e]=j<E[e].nc?E[e].c[j]:m;} EW.resize(E.size()); for(size_t e=0;e<E.size();e++)EW[e]=E[e].w; loc.assign(nd,-1); L.resize(W*64); nbm.resize(W*64); cu.resize(m);cv.resize(m); for(int i=0;i<m;i++){cu[i]=C[i].u;cv[i]=C[i].v<0?nd:C[i].v;} for(int b=0;b<nd;b++)tag.push_back(0); }
  std::vector<int> cu,cv,tag;
  void reduced(){ uint64_t tt0=tsc();
    int n=S.size(); y.resize(n); std::vector<float>& Dn=dn; Dn.resize(n*n); by.resize(n);
    for(int i=0;i<n;i++){ const float*d=&dist[(size_t)S[i]*nd]; by[i]=B[S[i]]; for(int j=0;j<n;j++)Dn[i*n+j]=d[S[j]]; Dn[i*n+i]=2*INF; }
    for(int i=0;i<n;i++){ float b=INF; for(int j=0;j<n;j++)b=std::min(b,Dn[i*n+j]); y[i]=std::min(by[i],b*0.5f); }
    for(int it=0;it<3;it++) for(int i=0;i<n;i++){ float b=by[i]; const float*d=&Dn[i*n]; for(int j=0;j<n;j++) b=std::min(b,d[j]-y[j]); y[i]=b; }
    if(P.dual){ float sum=0; for(float v:y)sum+=v; y2.resize(n); sum0+=sum;
      auto relax=[&](std::vector<float>&z,int skip){ float t=0; for(int i=0;i<n;i++) if(i!=skip){ float b=by[i]; const float*d=&Dn[i*n]; for(int j=0;j<n;j++) b=std::min(b,d[j]-z[j]); z[i]=b; t+=b; } {int i=skip; float b=by[i]; const float*d=&Dn[i*n]; for(int j=0;j<n;j++) b=std::min(b,d[j]-z[j]); z[i]=b; t+=b;} return t; };
      for(int it=0;it<P.dual;it++){ bool any=false; for(int i=0;i<n;i++){ int tight=0; const float*d=&Dn[i*n]; for(int j=0;j<n;j++)tight+=d[j]-y[j]-y[i]<1e-3f; if(tight<2)continue; for(float dl:{1.f,3.f}){ y2=y; y2[i]-=dl; float t=relax(y2,i); if(t>sum+1e-3f){sum=t;y.swap(y2);any=true;break;} } } if(!any)break; } sum1+=sum; }
    float*a=m1.data(),*b=m2.data(); int*s=s1.data(); const int N=nd;
    for(int u=0;u<N;u++){a[u]=B[u];s[u]=-1;b[u]=INF;}
    tm[3]+=tsc()-tt0; tt0=tsc();
    { const int NV=(N+15)/16; __m512 A5[NV],B5[NV]; __m512i S5[NV]; for(int q=0;q<NV;q++){A5[q]=_mm512_maskz_loadu_ps(q*16+16<=N?0xffff:(1<<(N&15))-1,a+q*16);B5[q]=_mm512_set1_ps(INF);S5[q]=_mm512_set1_epi32(-1);}
      for(int i=0;i<n;i++){ const float*d=&dist[(size_t)S[i]*nd]; const __m512 yi=_mm512_set1_ps(y[i]); const __m512i ii=_mm512_set1_epi32(i);
        for(int q=0;q<NV;q++){ __m512 x=_mm512_sub_ps(_mm512_loadu_ps(d+q*16),yi); __mmask16 lt=_mm512_cmp_ps_mask(x,A5[q],_CMP_LT_OQ); B5[q]=_mm512_mask_mov_ps(_mm512_min_ps(B5[q],x),lt,A5[q]); A5[q]=_mm512_mask_mov_ps(A5[q],lt,x); S5[q]=_mm512_mask_mov_epi32(S5[q],lt,ii); } }
      for(int q=0;q<NV;q++){ __mmask16 k=q*16+16<=N?0xffff:(1<<(N&15))-1; _mm512_mask_storeu_ps(a+q*16,k,A5[q]);_mm512_mask_storeu_ps(b+q*16,k,B5[q]);_mm512_mask_storeu_epi32(s+q*16,k,S5[q]); } }
    // edges: cv for boundary points at the extra node nd (a=b=0, s=-2)
    a[N]=0;b[N]=0;s[N]=-2;
    { int c=0; const __m512i m0=_mm512_setzero_si512(); for(;c+16<=NC;c+=16){ __m512i u=_mm512_loadu_si512(&cu[c]),v=_mm512_loadu_si512(&cv[c]); __m512 au=_mm512_i32gather_ps(u,a,4),av=_mm512_i32gather_ps(v,a,4); __m512i su=_mm512_i32gather_epi32(u,s,4),sv=_mm512_i32gather_epi32(v,s,4);
        __m512 x=_mm512_add_ps(au,av); __mmask16 same=_mm512_cmpeq_epi32_mask(su,sv)&_mm512_cmpge_epi32_mask(su,m0);
        if(same){ __m512 bu=_mm512_i32gather_ps(u,b,4),bv=_mm512_i32gather_ps(v,b,4); x=_mm512_mask_min_ps(x,same,_mm512_add_ps(au,bv),_mm512_add_ps(bu,av)); } _mm512_storeu_ps(&ex[c],x); }
      for(;c<NC;c++){ int u=cu[c],v=cv[c]; float x=a[u]+a[v],z=std::min(a[u]+b[v],b[u]+a[v]); ex[c]=(s[u]!=s[v]||s[u]<0)?x:z; } }
    tm[4]+=tsc()-tt0; tt0=tsc();
    ex[NC]=0; const int M=E.size(); const float* __restrict X=ex.data(); float* __restrict R=red.data(); const int*p0=pc[0].data(),*p1=pc[1].data(),*p2=pc[2].data(),*p3=pc[3].data(); const float*w=EW.data();
    #pragma GCC ivdep
    for(int e=0;e<M;e++)R[e]=w[e]+X[p0[e]]+X[p1[e]]+X[p2[e]]+X[p3[e]];
    tm[5]+=tsc()-tt0; }
  std::vector<float> dn,by,y2; double sum0=0,sum1=0;
  void prune2(float eps,int K,uint64_t lm){
    float mx[2]={0,0}; for(auto&s:A){int c=__builtin_popcountll(s.k&lm)&1; mx[c]=std::max(mx[c],s.q);} float g=std::max(mx[0],mx[1]); if(!(g>0)){A.clear();return;}
    float th[2]; for(int c=0;c<2;c++)th[c]=std::max(mx[c]*eps,g*P.geps);
    size_t j=0; int ct[2]={0,0}; for(auto&s:A){int c=__builtin_popcountll(s.k&lm)&1; if(s.q>=th[c]){ct[c]++;A[j++]=s;}} A.resize(j);
    for(int c=0;c<2;c++) if(ct[c]>K){ tmp.clear(); for(auto&s:A) if((__builtin_popcountll(s.k&lm)&1)==c)tmp.push_back(s.q); std::nth_element(tmp.begin(),tmp.begin()+(tmp.size()-K),tmp.end()); float t=tmp[tmp.size()-K]; j=0; for(auto&s:A) if((__builtin_popcountll(s.k&lm)&1)!=c||s.q>=t)A[j++]=s; A.resize(j);} 
    if(g<1e-12f)for(auto&s:A){s.p*=1e12f;s.q*=1e12f;} }
  // state lookahead: min-weight pairing of the open residual bits with each other, unopened detections or the boundary
  float hc[64],G[64][64]; uint64_t nbg[64];
  static inline float fexp(float x){ x*=1.44269504f; if(x<-120)return 0; if(x>120)x=120; float f=std::floor(x); float t=x-f; union{int32_t i;float g;}u; u.i=((int)f+127)<<23; return u.g*(1.f+t*(0.6951f+t*(0.2276f+t*0.0773f))); }
  alignas(64) float yg[1024]; alignas(64) int Sp[1024]; int nS16=0;   // yg = dual or -INF once opened
  void setbit(int b,uint64_t used){ int u=sdet[b]; const float*d=&dist[(size_t)u*nd]; __m512 best=_mm512_set1_ps(B[u]); __m512i bi=_mm512_set1_epi32(-1),id=_mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
    for(int j=0;j<nS16;j+=16){ __m512 z=_mm512_sub_ps(_mm512_i32gather_ps(_mm512_load_si512(Sp+j),d,4),_mm512_load_ps(yg+j)); __mmask16 lt=_mm512_cmp_ps_mask(z,best,_CMP_LT_OQ); best=_mm512_mask_mov_ps(best,lt,z); bi=_mm512_mask_mov_epi32(bi,lt,_mm512_add_epi32(id,_mm512_set1_epi32(j))); }
    float x=_mm512_reduce_min_ps(best); __mmask16 eq=_mm512_cmp_ps_mask(best,_mm512_set1_ps(x),_CMP_LE_OQ); alignas(64) int bs[16]; _mm512_store_si512(bs,bi); int g=eq?bs[__builtin_ctz(eq)]:-1;
    harg[b]=g; hc[b]=x;
    uint64_t oth=used&~(1ull<<b)&MB[basis[u]], drop=nbg[b]&used; uint64_t nw=0; const __m512 hb=_mm512_set1_ps(x);
    for(int q=0;q<4;q++){ __mmask16 k=(__mmask16)(oth>>(16*q)); if(!k)continue; __m512 z=_mm512_mask_i32gather_ps(_mm512_setzero_ps(),k,_mm512_loadu_si512(sdet+16*q),d,4); z=_mm512_sub_ps(_mm512_sub_ps(z,hb),_mm512_loadu_ps(hc+16*q)); k=_mm512_mask_cmp_ps_mask(k,z,_mm512_set1_ps(-1e-3f),_CMP_LT_OQ); nw|=(uint64_t)k<<(16*q); _mm512_mask_storeu_ps(G[b]+16*q,k,z); }
    (void)drop; for(uint64_t o=used&~(1ull<<b)&~nw;o;o&=o-1)nbg[__builtin_ctzll(o)]&=~(1ull<<b);
    nbg[b]=nw; for(uint64_t o=nw;o;o&=o-1){int c=__builtin_ctzll(o); G[c][b]=G[b][c]; nbg[c]|=1ull<<b;} }
  float rec(uint64_t k){ while(k){ int b=__builtin_ctzll(k); k&=k-1; uint64_t o=nbg[b]&k; if(!o)continue; float r=rec(k); for(;o;o&=o-1){ int c=__builtin_ctzll(o); r=std::min(r,G[b][c]+rec(k&~(1ull<<c))); } return r; } return 0; }
  float greedyg(uint64_t k){ float t=0; while(1){ float best=0;int bb=0,bc=0; for(uint64_t o=k;o;o&=o-1){int b=__builtin_ctzll(o); for(uint64_t z=nbg[b]&k;z;z&=z-1){int c=__builtin_ctzll(z); if(G[b][c]<best){best=G[b][c];bb=b;bc=c;}}} if(best>=0)return t; t+=best; k&=~((1ull<<bb)|(1ull<<bc)); } }
  int hm=0;
  float cost(uint64_t k){ k&=~(1ull<<63); if(hm){ float t=0,g=0; for(uint64_t o=k;o;o&=o-1){ int b=__builtin_ctzll(o); t+=hc[b]; uint64_t z=nbg[b]&k; if(!z)continue; __m512 m=_mm512_setzero_ps(); for(int q=0;z;q++,z>>=16) if(z&0xffff) m=_mm512_mask_min_ps(m,(__mmask16)z,m,_mm512_loadu_ps(G[b]+16*q)); __m256 v=_mm256_min_ps(_mm512_castps512_ps256(m),_mm512_extractf32x8_ps(m,1)); __m128 w=_mm_min_ps(_mm256_castps256_ps128(v),_mm256_extractf128_ps(v,1)); w=_mm_min_ps(w,_mm_movehl_ps(w,w)); w=_mm_min_ss(w,_mm_shuffle_ps(w,w,1)); g+=_mm_cvtss_f32(w); } return t+0.5f*g; }
     float t=0; uint64_t kk=0; for(uint64_t o=k;o;o&=o-1){int b=__builtin_ctzll(o); t+=hc[b]; if(nbg[b]&k)kk|=1ull<<b;} if(kk)t+=__builtin_popcountll(kk)<=6?rec(kk):greedyg(kk); return t; }
  float base[2]={0,0};  // running offset so that the leading state has factor about 1
  float look(uint64_t k,int t){ if(!k)return fexp(P.alpha*base[t]); if(!(k&(k-1)))return fexp(P.alpha*(base[t]-hc[__builtin_ctzll(k)])); Mem&m=mem[(k*0x9E3779B97F4A7C15ull)>>51]; if(m.k==k&&m.ep==mep)return m.f; n_look++; m.k=k;m.ep=mep; return m.f=fexp(P.alpha*(base[t]-cost(k))); }
  void begin(const uint8_t* bits){ S.clear(); for(int i=0;i<nd;i+=8){ unsigned v=bits[i>>3]; while(v){S.push_back(i+__builtin_ctz(v));v&=v-1;} } s_n++; reduced(); }  // then sweep() as often as wanted
  int decode(const uint8_t* bits){
    uint64_t t0=tsc(); S.clear();
    for(int i=0;i<nd;i+=8){ unsigned v=bits[i>>3]; while(v){S.push_back(i+__builtin_ctz(v));v&=v-1;} }
    s_n++; reduced(); tm[0]+=tsc()-t0;
    int r=sweep(P.delta,P.eps,P.K); if(r<0){esc++; r=sweep(P.delta+2,P.eps*0.03f,P.K*10);} if(r<0)r=sweep(P.delta+4,P.eps*0.01f,P.K*20); if(r<0)r=sweep(P.delta+5,P.eps*0.001f,P.K*50);
    return r; }
  // ---- state tables: structure of arrays; the true key of state i is K[i]^gx; ht maps stored key -> index
  struct Tab { std::vector<uint64_t> k; std::vector<float> p,q,f0,f1,pn; std::vector<int> z; size_t cap=0; void need(size_t m){ if(m+16>cap){ cap=m*2+64; k.resize(cap);p.resize(cap);q.resize(cap);f0.resize(cap);f1.resize(cap);pn.resize(cap);z.resize(cap);} } } T; size_t tn=0; uint64_t gx=0; size_t HN=0; int hsh=0; bool stale=true;
  static inline uint64_t hv(uint64_t k){return k*0x9E3779B97F4A7C15ull;}
  void rehash(size_t m){ HN=64; while(HN<m*2)HN*=2; if(ht.size()<HN)ht.resize(HN); std::memset(ht.data(),255,HN*4); hsh=64-__builtin_ctzll(HN); stale=false; for(size_t i=0;i<tn;i++)ins(i); }
  inline void ins(size_t i){ size_t h=hv(T.k[i])>>hsh; while(ht[h]>=0)h=(h+1)&(HN-1); ht[h]=i; }
  // class of a state: logical parity so far, completed by sending every open bit to its nearest boundary (lam = open bits whose nearest boundary carries L)
  static constexpr uint64_t LB=1ull<<63;
  static inline unsigned cls8(__m512i k,__m512i CL,bool gp){ return (uint8_t)(_mm512_test_epi64_mask(_mm512_popcnt_epi64(_mm512_and_si512(k,CL)),_mm512_set1_epi64(1))^(gp?0xff:0)); }
  inline int cls1(uint64_t k)const{ return __builtin_popcountll(k&(LB|lam))&1; }
  // keep states with q>=th[class] and none of the (true) bits db; no hash update
  void compact(const float th[2],uint64_t db){ size_t j=0; const uint64_t want=gx&db; const __m512i D=_mm512_set1_epi64(db),Wt=_mm512_set1_epi64(want); const __m512 t0=_mm512_set1_ps(th[0]),t1=_mm512_set1_ps(th[1]); const __m512i CL=_mm512_set1_epi64(LB|lam); const bool gp=__builtin_popcountll(gx&(LB|lam))&1; uint64_t*k=T.k.data(); float*p=T.p.data(),*q=T.q.data(),*f0=T.f0.data(),*f1=T.f1.data();
    for(size_t i=0;i<tn;i+=16){ __mmask16 m=tn-i>=16?0xffff:(1<<(tn-i))-1; __m512i a=_mm512_loadu_si512(k+i),b=_mm512_loadu_si512(k+i+8); __m512 Q=_mm512_loadu_ps(q+i);
      if(db)m&=_mm512_cmpeq_epi64_mask(_mm512_and_si512(a,D),Wt)|_mm512_cmpeq_epi64_mask(_mm512_and_si512(b,D),Wt)<<8; m=_mm512_mask_cmp_ps_mask(m,Q,_mm512_mask_mov_ps(t0,cls8(a,CL,gp)|cls8(b,CL,gp)<<8,t1),_CMP_GE_OQ);
      __m512 P0=_mm512_loadu_ps(p+i),X0=_mm512_loadu_ps(f0+i),X1=_mm512_loadu_ps(f1+i); int c0=__builtin_popcount(m&255),c=__builtin_popcount(m);
      _mm512_storeu_si512(k+j,_mm512_maskz_compress_epi64(m&255,a)); _mm512_storeu_si512(k+j+c0,_mm512_maskz_compress_epi64(m>>8,b)); _mm512_storeu_ps(p+j,_mm512_maskz_compress_ps(m,P0)); _mm512_storeu_ps(q+j,_mm512_maskz_compress_ps(m,Q)); _mm512_storeu_ps(f0+j,_mm512_maskz_compress_ps(m,X0)); _mm512_storeu_ps(f1+j,_mm512_maskz_compress_ps(m,X1)); j+=c; }
    tn=j; }
  float mxc[2]; // best score per class
  float maxq(){ __m512 m0=_mm512_setzero_ps(),m1=m0; const __m512i CL=_mm512_set1_epi64(LB|lam); const bool gp=cls1(gx); for(size_t i=0;i<tn;i+=16){ __mmask16 al=tn-i>=16?0xffff:(1<<(tn-i))-1,c=cls8(_mm512_loadu_si512(&T.k[i]),CL,gp)|cls8(_mm512_loadu_si512(&T.k[i+8]),CL,gp)<<8; __m512 q=_mm512_loadu_ps(&T.q[i]); m0=_mm512_mask_max_ps(m0,al&~c,m0,q); m1=_mm512_mask_max_ps(m1,al&c,m1,q); } mxc[0]=_mm512_reduce_max_ps(m0);mxc[1]=_mm512_reduce_max_ps(m1); return std::max(mxc[0],mxc[1]); }
  float geps=1e-6f;
  void thr(float eps,float th[2]){ float g=std::max(mxc[0],mxc[1])*std::min(geps,eps); for(int c=0;c<2;c++)th[c]=std::max(mxc[c]*eps,g); }
  void topk(int K,float th[2]){ for(int c=0;c<2;c++){ tmp.clear(); for(size_t i=0;i<tn;i++)if(cls1(T.k[i]^gx)==c)tmp.push_back(T.q[i]); if((int)tmp.size()>K){ std::nth_element(tmp.begin(),tmp.begin()+(tmp.size()-K),tmp.end()); th[c]=std::max(th[c],tmp[tmp.size()-K]); } } }
  long maxStates=1l<<40, work=0; bool capped=false; double s_edges=0;
  float lm[2]; bool rev=false;   // log probability found per logical class (a lower bound: comparable between sweeps of one shot); rev = start from the other end
  int sweep(float delta,float eps,int K){ int scaled=0; lm[0]=lm[1]=-1e9f;
    uint64_t t0=tsc(); const int n=S.size(); int nc=0; const int M=E.size(); const long w0=work; capped=false;
    { const __m512 dv=_mm512_set1_ps(delta); __m512i id=_mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15); int e=0; for(;e+16<=M;e+=16){ __mmask16 m=_mm512_cmp_ps_mask(_mm512_loadu_ps(&red[e]),dv,_CMP_LT_OQ); if(m){ alignas(64) int t[16]; _mm512_store_si512(t,_mm512_maskz_compress_epi32(m,_mm512_add_epi32(id,_mm512_set1_epi32(e)))); int c=__builtin_popcount(m); for(int i=0;i<c;i++)cand[nc++]=t[i]; } } for(;e<M;e++)if(red[e]<delta)cand[nc++]=e; } s_cand+=nc;
    dl.clear(); bool bad=false;
    for(int i=0;i<nc;i++){ const Err&e=E[cand[i]]; seen[cand[i]]=0; int ls[6]; 
      for(int j=0;j<e.nd;j++){ int x=e.d[j]; int l=loc[x]; if(l<0){ if((int)dl.size()>=W*64){bad=true;} else {l=loc[x]=dl.size();dl.push_back(x);L[l].clear();nbm[l]=Mask{};} } ls[j]=l; }
      for(int j=0;j<e.nd;j++){ int l=ls[j]; if(l<0)continue; L[l].push_back(cand[i]); for(int q=0;q<e.nd;q++)if(ls[q]>=0)nbm[l].w[ls[q]>>6]|=1ull<<(ls[q]&63); } }
    const int nl=dl.size(), nw=(nl+63)/64;
    for(int s:S){ if(loc[s]<0)bad=true; isdet[s]=1; }
    uint64_t t1=tsc(); tm[1]+=t1-t0;
    confidence=-1; int res=-1;
    if(n>1000)bad=true;
    if(!bad){
    T.need(64); tn=1; gx=0; T.k[0]=0;T.p[0]=T.q[0]=T.f0[0]=T.f1[0]=1; rehash(16); MB[0]=MB[1]=0; base[0]=base[1]=0; usedever=0; lam=0; mep++; gone.assign(n,0); nS16=(n+15)&~15; for(int j=0;j<nS16;j++){yg[j]=j<n?y[j]:-INF;Sp[j]=j<n?S[j]:0;} uint64_t used=0, freeS=~0ull>>1;
    Mask nt; for(int q=0;q<W;q++)nt.w[q]=~0ull; done.assign(nl,0);
    for(int step=0;step<nl&&!bad;step++){
      int bs=1<<30,l=-1; auto sco=[&](int x){ int c=0; for(int q=0;q<nw;q++)c+=__builtin_popcountll(nbm[x].w[q]&nt.w[q]); int sc=c*4096+(rev?4095-x:x); if(sc<bs){bs=sc;l=x;} };
      if(used){ for(uint64_t o=used;o;o&=o-1)sco(loc[sdet[__builtin_ctzll(o)]]); } else for(int x=0;x<nl;x++) if(!done[x])sco(x);
      int d=dl[l]; done[l]=1; for(int q=0;q<nw;q++)nt.w[q]&=~nbm[l].w[q];
      auto&LL=L[l]; int last=-1; { int k=0; for(int e:LL) if(!seen[e])LL[k++]=e; LL.resize(k); std::sort(LL.begin(),LL.end(),[&](int a,int b){return red[a]<red[b];}); last=k?LL[k-1]:-1; }
      for(int e:LL){ seen[e]=1; uint64_t m=E[e].obs?LB:0, open=0; bool novel=false; const Err&ee=E[e]; bool fresh=false;
        for(int j=0;j<ee.nd;j++){ int x=ee.d[j]; if(slot[x]<0){ if(!freeS){bad=true;break;} uint64_t fr=freeS&~usedever; if(!fr){usedever=0;mep++;fr=freeS;} int b=__builtin_ctzll(fr); freeS&=~(1ull<<b); usedever|=1ull<<b; { int t=basis[x]; MB[t]|=1ull<<b; MB[1-t]&=~(1ull<<b); } slot[x]=b; sdet[b]=x; if(BL[x])lam|=1ull<<b; else lam&=~(1ull<<b); used|=1ull<<b; novel=true; if(isdet[x]){open|=1ull<<b; int j=std::lower_bound(S.begin(),S.end(),x)-S.begin(); gone[j]=1; yg[j]=-INF; for(uint64_t o=used&~(1ull<<b);o;o&=o-1){int c=__builtin_ctzll(o); if(harg[c]==j)setbit(c,used&~(1ull<<b));}} setbit(b,used); fresh|=isdet[x]; } m|=1ull<<slot[x]; }
        if(bad)break;
        float mx=maxq(); s_edges++;
        if(fresh){ if(tn>32){ size_t o=tn; float t2[2]; thr(eps,t2); compact(t2,0); if(tn<o)stale=true; } gx^=open; mep++; size_t bi=0; for(size_t i=1;i<tn;i++) if(T.q[i]>T.q[bi])bi=i; uint64_t k=T.k[bi]^gx; base[0]=cost(k&MB[0]); base[1]=cost(k&MB[1]);
          for(size_t i=0;i<tn;i++){ uint64_t k=T.k[i]^gx; float a=look(k&MB[0],0),b=look(k&MB[1],1); T.f0[i]=a;T.f1[i]=b;T.q[i]=T.p[i]*a*b; } mx=maxq(); }
        const bool mx0=m&MB[0],mx1=m&MB[1]; const uint64_t db=e==last?1ull<<slot[d]:0; const float r=ee.r; const size_t N=tn;
        float th[2],thp[2]; thr(eps,th); { float f=fexp(-P.alpha*(base[0]+base[1])); thp[0]=th[0]*f;thp[1]=th[1]*f; } const __m512i CL=_mm512_set1_epi64(LB|lam); const bool gp=cls1(gx^m);   // children below th are never made
        T.need(2*N+16); if(!novel&&(stale||HN<N*3))rehash(N*2);
        uint64_t*Ka=T.k.data(); float*Pa=T.p.data(),*Pn=T.pn.data(),*Qa=T.q.data(),*F0=T.f0.data(),*F1=T.f1.data(); const int*HT=ht.data(); int*zl=T.z.data(); size_t nz=0;   // zl: states whose partner is missing and may be worth making
        { const __m512i mv=_mm512_set1_epi64(m),mul=_mm512_set1_epi64(0x9E3779B97F4A7C15ull),hm1=_mm512_set1_epi64(HN-1),one=_mm512_set1_epi64(1),D=_mm512_set1_epi64(db),Wt=_mm512_set1_epi64((gx^m)&db); const __m256 rv=_mm256_set1_ps(r),tp=_mm256_set1_ps(thp[0]),tp1=_mm256_set1_ps(thp[1]); const __m128i sc=_mm_cvtsi32_si128(hsh);
          if(novel){ const __m512 R=_mm512_set1_ps(r),TP=_mm512_set1_ps(thp[0]),TP1=_mm512_set1_ps(thp[1]); for(size_t i=0;i<N;i+=16){ __mmask16 all=N-i>=16?0xffff:(1<<(N-i))-1; __m512 p=_mm512_loadu_ps(Pa+i); _mm512_storeu_ps(Pn+i,p); all=_mm512_mask_cmp_ps_mask(all,_mm512_mul_ps(p,R),_mm512_mask_mov_ps(TP,cls8(_mm512_loadu_si512(Ka+i),CL,gp)|cls8(_mm512_loadu_si512(Ka+i+8),CL,gp)<<8,TP1),_CMP_GE_OQ); if(db)all&=_mm512_cmpeq_epi64_mask(_mm512_and_si512(_mm512_loadu_si512(Ka+i),D),Wt)|_mm512_cmpeq_epi64_mask(_mm512_and_si512(_mm512_loadu_si512(Ka+i+8),D),Wt)<<8; for(unsigned w=all;w;w&=w-1)zl[nz++]=i+__builtin_ctz(w); } }
          else
          for(size_t i=0;i<N;i+=8){ __mmask8 all=N-i>=8?0xff:(1<<(N-i))-1,todo=all,hit=0; __m512i k=_mm512_xor_si512(_mm512_loadu_si512(Ka+i),mv),h=_mm512_srl_epi64(_mm512_mullo_epi64(k,mul),sc); __m256i z=_mm256_set1_epi32(-1);
            while(todo){ __m256i c=_mm512_mask_i64gather_epi32(_mm256_set1_epi32(-1),todo,h,HT,4); __mmask8 ne=_mm256_mask_cmpge_epi32_mask(todo,c,_mm256_setzero_si256()); __m512i kk=_mm512_mask_i32gather_epi64(k,ne,c,Ka,8); __mmask8 eq=_mm512_mask_cmpeq_epi64_mask(ne,kk,k); z=_mm256_mask_mov_epi32(z,eq,c); hit|=eq; todo=ne&~eq; if(todo)h=_mm512_and_si512(_mm512_add_epi64(h,one),hm1); }
            __m256 p=_mm256_loadu_ps(Pa+i), o=_mm256_mmask_i32gather_ps(_mm256_setzero_ps(),hit,z,Pa,4); __m256 nw=_mm256_fmadd_ps(o,rv,p); _mm256_storeu_ps(Pn+i,nw); _mm256_storeu_ps(Qa+i,_mm256_mul_ps(nw,_mm256_mul_ps(_mm256_loadu_ps(F0+i),_mm256_loadu_ps(F1+i))));
            __mmask8 mk=_mm256_mask_cmp_ps_mask(all&~hit,_mm256_mul_ps(p,rv),_mm256_mask_mov_ps(tp,cls8(_mm512_loadu_si512(Ka+i),CL,gp),tp1),_CMP_GE_OQ); if(db)mk&=_mm512_cmpeq_epi64_mask(_mm512_and_si512(_mm512_loadu_si512(Ka+i),D),Wt);
            for(unsigned w=mk;w;w&=w-1)zl[nz++]=i+__builtin_ctz(w); } }
        size_t o=N; for(size_t j=0;j<nz;j++){ int i=zl[j]; uint64_t ks=Ka[i]^m,k=ks^gx; float pp=Pa[i]*r,f0=mx0?look(k&MB[0],0):F0[i],f1=mx1?look(k&MB[1],1):F1[i],q=pp*f0*f1; if(q>=th[cls1(k)]){ Ka[o]=ks;Pn[o]=pp;Qa[o]=q;F0[o]=f0;F1[o]=f1;o++; } }
        T.p.swap(T.pn); tn=o; s_states+=N; work+=N+64; if(work-w0>maxStates){bad=capped=true;break;}
        if(db||tn>(size_t)K+K/2){ float t2[2]={th[0],th[1]}; if(db){ compact(th,db); if(!tn){bad=true;break;} maxq(); thr(eps,t2); } if(tn>(size_t)K)topk(K,t2); compact(t2,0);
          if(mx<1e-12f)scaled++; if(mx<1e-12f)for(size_t i=0;i<tn;i++){T.p[i]*=1e12f;T.q[i]*=1e12f;} stale=true; }
        else if(tn>N){ if(stale||HN<tn*2)stale=true; else for(size_t i=N;i<tn;i++)ins(i); }
        if(!tn){bad=true;break;}
      }
      if(slot[d]>=0){ uint64_t b=1ull<<slot[d]; if(last<0){ const float z2[2]={0,0}; compact(z2,b); if(!tn)bad=true; } gx&=~b; lam&=~b; for(size_t i=0;i<tn;i++)T.k[i]&=~b; stale=true; freeS|=b; used&=~b; slot[d]=-1; }
    }
    if(!bad){ float p0=0,p1=0; for(size_t i=0;i<tn;i++){ if((T.k[i]^gx)>>63)p1+=T.p[i]; else p0+=T.p[i]; } if(p0+p1>0){ confidence=std::fabs(std::log((p0+1e-30f)/(p1+1e-30f))); res=p1>p0; for(int c=0;c<2;c++){ float p=c?p1:p0; if(p>0)lm[c]=std::log(p)-scaled*27.631021f; } } }
    }
    for(int d:dl){slot[d]=-1;loc[d]=-1;} for(int s:S)isdet[s]=0; tm[2]+=tsc()-t1; return res; }
};
