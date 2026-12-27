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
    { std::priority_queue<Q,std::vector<Q>,std::greater<Q>> q; for(int i=0;i<nd;i++) if(B[i]<INF)q.push({B[i],i}); run(B.data(),q); std::priority_queue<Q,std::vector<Q>,std::greater<Q>> q2; for(int i=0;i<nd;i++) if(BO[i]<INF)q2.push({BO[i],i}); run(BO.data(),q2); for(int i=0;i<nd;i++)BL[i]=BO[i]<INF&&BO[i]<=B[i]+1e-4f; BLd=BO; BRd.assign(nd,INF); { std::priority_queue<Q,std::vector<Q>,std::greater<Q>> q3; for(auto&c:C)if(c.v<0&&!c.obs)BRd[c.u]=std::min(BRd[c.u],c.w); for(int i=0;i<nd;i++)if(BRd[i]<INF)q3.push({BRd[i],i}); run(BRd.data(),q3); } if(Lint)fprintf(stderr,"warning: L on interior edges\n"); }
    m1.resize(nd+1);m2.resize(nd+1);s1.resize(nd+1);ex.resize(C.size());cand.resize(E.size());red.resize(E.size());
    slot.assign(nd,-1);seen.assign(E.size(),0);isdet.assign(nd,0);remd.assign(nd,0);
    basis.resize(nd); for(int i=0;i<nd;i++)basis[i]=dist[i]>=INF; for(int i=0;i<nd;i++)if(BLd[i]<INF){Lb=basis[i];break;} prep(); return true; }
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
    int n=S.size(); std::vector<float>& Dn=dn; by.resize(n);
    const int sn=(n+15)&~15; Dn.resize(n*sn+16); y.assign(sn+16,0); y2.assign(sn+16,0);
    for(int i=0;i<n;i++){ const float*d=&dist[(size_t)S[i]*nd]; by[i]=B[S[i]]; for(int j=0;j<n;j++)Dn[i*sn+j]=d[S[j]]; for(int j=n;j<sn;j++)Dn[i*sn+j]=2*INF; Dn[i*sn+i]=2*INF; }
    auto low=[&](int i,const float*z){ const float*d=&Dn[i*sn]; __m512 m=_mm512_set1_ps(by[i]); for(int j=0;j<sn;j+=16)m=_mm512_min_ps(m,_mm512_sub_ps(_mm512_loadu_ps(d+j),_mm512_loadu_ps(z+j))); return _mm512_reduce_min_ps(m); };
    { for(int i=0;i<n;i++){ float b=INF; for(int j=0;j<n;j++)b=std::min(b,Dn[i*sn+j]); y2[i]=std::min(by[i],b*0.5f); } y=y2; }
    for(int it=0;it<3;it++) for(int i=0;i<n;i++)y[i]=low(i,y.data());
    if(P.dual){ float sum=0; for(int i=0;i<n;i++)sum+=y[i]; sum0+=sum; const __m512 tg=_mm512_set1_ps(1e-3f);
      for(int it=0;it<P.dual;it++){ bool any=false; for(int i=0;i<n;i++){ int tight=0; const float*d=&Dn[i*sn]; const __m512 yi=_mm512_set1_ps(y[i]); for(int j=0;j<sn;j+=16)tight+=__builtin_popcount(_mm512_cmp_ps_mask(_mm512_sub_ps(_mm512_sub_ps(_mm512_loadu_ps(d+j),_mm512_loadu_ps(&y[j])),yi),tg,_CMP_LT_OQ)); if(tight<2)continue;
        for(float dl:{1.f,3.f}){ std::memcpy(y2.data(),y.data(),4*n); y2[i]-=dl; float t=0; float*z=y2.data(); for(int q=0;q<n;q++)if(q!=i)t+=z[q]=low(q,z); t+=z[i]=low(i,z); if(t>sum+1e-3f){sum=t;y.swap(y2);any=true;break;} } } if(!any)break; } sum1+=sum; }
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
  float geps=1e-8f;
  void thr(float eps,float th[2]){ float g=std::max(mxc[0],mxc[1])*std::min(geps,eps); for(int c=0;c<2;c++)th[c]=std::max(mxc[c]*eps,g); }
  void topk(int K,float th[2]){ for(int c=0;c<2;c++){ tmp.clear(); for(size_t i=0;i<tn;i++)if(cls1(T.k[i]^gx)==c)tmp.push_back(T.q[i]); if((int)tmp.size()>K){ std::nth_element(tmp.begin(),tmp.begin()+(tmp.size()-K),tmp.end()); th[c]=std::max(th[c],tmp[tmp.size()-K]); } } }
  // ---- sweep with a matching lookahead: the cost still to come for a state is the cheapest pairing of its open bits with each other or with either
  // boundary, along chains through the detections not yet reached (shortest paths in the dual-reduced metric), once per final class.
  static constexpr int MD=128; static constexpr float BIG=1e8f;
  std::vector<float> BLd,BRd; int Lb=0;                       // distance to the boundary with / without L; basis that carries L
  struct Side { int m=0,u=0; int id[MD],of[MD],pr[MD],vs[MD]; alignas(64) float y[MD]; std::vector<float> R,RS; std::vector<size_t> off; std::vector<float> dL,dR; float phi[MD+1]; } sd[2];
  alignas(64) float V[64][MD], PD[64][64]; float hL[64],hR[64]; std::vector<int> ordS,xs,cn; std::vector<uint8_t> tch; struct Stp{int d,b,n;}; std::vector<Stp> stp; std::vector<int> el;
  static inline int r16(int n){return (n+15)&~15;}
  // reference pairing with (near) zero reduced cost: depth-first with a cost bound and a node cap
  struct { float best; int nodes; int cur[MD]; } mt;
  void mrec(Side&s,int st,int i,float c){ const int m=s.m; while(i<m&&mt.cur[i]!=-2)i++; if(c>=mt.best-1e-3f)return; if(i==m){mt.best=c;std::copy_n(mt.cur,m,s.pr);return;}
    float bd=std::max(0.f,std::min(BLd[s.id[i]],BRd[s.id[i]])-s.y[i]); const float*q=&s.R[i*st]; float lo=-1; int lj=-9;
    for(;;){ // next option in increasing cost
      float x=BIG; int xj=-9; if(bd>lo||(bd==lo&&lj<-1)){x=bd;xj=-1;} for(int j=i+1;j<m;j++)if(mt.cur[j]==-2&&(q[j]>lo||(q[j]==lo&&j>lj))&&q[j]<x){x=q[j];xj=j;} if(xj==-9||c+x>=mt.best-1e-3f||(mt.nodes>3000&&mt.best<BIG/2))break; mt.nodes++;
      mt.cur[i]=xj; if(xj>=0)mt.cur[xj]=i; mrec(s,st,i+1,c+x); mt.cur[i]=-2; if(xj>=0)mt.cur[xj]=-2; lo=x;lj=xj; } }
  void refpair(Side&s){ mt.best=BIG;mt.nodes=0; std::fill_n(mt.cur,s.m,-2); std::fill_n(s.pr,s.m,-1); std::fill_n(s.vs,s.m,-1); mrec(s,r16(s.m),0,0); s_mc+=mt.best;s_mn+=mt.nodes; }
  uint64_t VX[2]={0,0}; double s_mc=0,s_mn=0;
  // closure over prefixes: the detections are indexed so that the ones still unreached are always 0..u-1
  void snaps(int t){ Side&s=sd[t]; const int m=s.m,st=r16(m); s.R.resize(m*st+16); for(int i=0;i<m;i++){ const float*d=&dist[(size_t)s.id[i]*nd]; for(int j=0;j<m;j++)s.R[i*st+j]=std::max(0.f,d[s.id[j]]-s.y[i]-s.y[j]); }
    s.off.resize(m+1); size_t o=0; for(int u=0;u<=m;u++){s.off[u]=o;o+=(size_t)u*r16(u)+16;} if(s.RS.size()<o)s.RS.resize(o); s.dL.resize((m+1)*(st+16));s.dR.resize((m+1)*(st+16)); s.phi[0]=BIG;
    alignas(64) float c[MD]; for(int u=0;u<m;u++){ const int a=r16(u),b=r16(u+1); const float*A=&s.RS[s.off[u]]; float*Bq=&s.RS[s.off[u+1]]; const float*r=&s.R[u*st];   // insert vertex u
      for(int j=0;j<b;j++)c[j]=j<u?r[j]:BIG; for(int i=0;i<u;i++){ __m512 ri=_mm512_set1_ps(r[i]); for(int j=0;j<a;j+=16)_mm512_store_ps(c+j,_mm512_min_ps(_mm512_load_ps(c+j),_mm512_add_ps(ri,_mm512_loadu_ps(A+i*a+j)))); } c[u]=0;
      const float*l0=&s.dL[u*(st+16)],*q0=&s.dR[u*(st+16)]; float*l1=&s.dL[(u+1)*(st+16)],*q1=&s.dR[(u+1)*(st+16)]; float lu=std::max(0.f,BLd[s.id[u]]-s.y[u]),ru=std::max(0.f,BRd[s.id[u]]-s.y[u]); for(int j=0;j<u;j++){lu=std::min(lu,r[j]+l0[j]);ru=std::min(ru,r[j]+q0[j]);}
      for(int i=0;i<=u;i++){ __m512 ci=_mm512_set1_ps(c[i]); for(int j=0;j<b;j+=16){ __m512 x=_mm512_add_ps(ci,_mm512_load_ps(c+j)); if(i<u&&j<a)x=_mm512_min_ps(x,_mm512_loadu_ps(A+i*a+j)); _mm512_storeu_ps(Bq+i*b+j,x); } }
      for(int j=0;j<b;j++){ l1[j]=std::min(j<u?l0[j]:BIG,c[j]+lu); q1[j]=std::min(j<u?q0[j]:BIG,c[j]+ru); if(j>u)l1[j]=q1[j]=BIG; } s.phi[u+1]=std::min(s.phi[u],lu+ru); } }
  // distances of open bit b along chains (after opening it, or after the set of unreached detections changed)
  alignas(64) float Vt[MD][64],DD[64][64];
  void link(int b,uint64_t act){ const int x=sdet[b],t=basis[x]; Side&s=sd[t]; const int u=s.u,a=r16(u),st=r16(s.m)+16; const float*v=V[b],*A=&s.RS[s.off[u]],*l=&s.dL[u*st],*r=&s.dR[u*st]; const __m512 bg=_mm512_set1_ps(BIG); alignas(64) float Qa[MD]; __m512 Q[MD/16]; for(int j=0;j<a;j+=16)Q[j/16]=bg;
    __m512 ml=_mm512_set1_ps(BLd[x]),mr=_mm512_set1_ps(BRd[x]); for(int j=0;j<a;j+=16){ __mmask16 k=u-j>=16?0xffff:(1<<(u-j))-1; __m512 vj=_mm512_load_ps(v+j); ml=_mm512_mask_min_ps(ml,k,ml,_mm512_add_ps(vj,_mm512_loadu_ps(l+j))); mr=_mm512_mask_min_ps(mr,k,mr,_mm512_add_ps(vj,_mm512_loadu_ps(r+j))); }
    const float hl=std::max(0.f,_mm512_reduce_min_ps(ml)),hr=std::max(0.f,_mm512_reduce_min_ps(mr)); hL[b]=hl;hR[b]=hr;
    for(int i=0;i<u;i++){ if(v[i]>30)continue; __m512 vi=_mm512_set1_ps(v[i]); for(int j=0;j<a;j+=16)Q[j/16]=_mm512_min_ps(Q[j/16],_mm512_add_ps(vi,_mm512_loadu_ps(A+i*a+j))); } for(int j=0;j<a;j+=16)_mm512_store_ps(Qa+j,Q[j/16]);
    for(int q=0;q<4;q++){ __mmask16 k=(__mmask16)(act>>(16*q)); if(!k)continue; __m512 z=_mm512_load_ps(DD[b]+16*q); for(int j=0;j<u;j++)if(Qa[j]<30)z=_mm512_min_ps(z,_mm512_add_ps(_mm512_set1_ps(Qa[j]),_mm512_load_ps(Vt[j]+16*q))); _mm512_store_ps(PD[b]+16*q,_mm512_max_ps(z,_mm512_setzero_ps())); } }
  inline uint64_t nbv(int b,uint64_t act)const{ uint64_t n=0; const __m512 hl=_mm512_set1_ps(hL[b]-1e-3f),hr=_mm512_set1_ps(hR[b]-1e-3f); for(int q=0;q<4;q++){ __mmask16 k=(__mmask16)(act>>(16*q)); if(k)n|=(uint64_t)_mm512_mask_cmp_ps_mask(k,_mm512_load_ps(PD[b]+16*q),_mm512_min_ps(_mm512_add_ps(hl,_mm512_loadu_ps(hL+16*q)),_mm512_add_ps(hr,_mm512_loadu_ps(hR+16*q))),_CMP_LT_OQ)<<(16*q); } return n&~(1ull<<b); }
  struct C2{float a,b;};
  static inline C2 mn(C2 x,C2 y,float d){ return {std::min(x.a,y.a+d),std::min(x.b,y.b+d)}; }
  inline C2 plus(C2 r,int b)const{ return {std::min(r.a+hR[b],r.b+hL[b]),std::min(r.b+hR[b],r.a+hL[b])}; }
  inline C2 rec_2(int b,int c)const{ C2 z=plus({hR[c],hL[c]},b); return {std::min(z.a,PD[b][c]),z.b}; }
  C2 rec2(uint64_t k)const{ int b=__builtin_ctzll(k); k&=k-1; if(!k)return {hR[b],hL[b]}; uint64_t k2=k&(k-1); int c=__builtin_ctzll(k); if(!k2)return rec_2(b,c);
    uint64_t k3=k2&(k2-1); uint64_t o=nbg[b]&k; if(!k3){ int d=__builtin_ctzll(k2); C2 z=plus(rec_2(c,d),b); if(o>>c&1)z=mn(z,{hR[d],hL[d]},PD[b][c]); if(o>>d&1)z=mn(z,{hR[c],hL[c]},PD[b][d]); return z; }
    C2 z=plus(rec2(k),b); for(;o;o&=o-1){ int c=__builtin_ctzll(o); z=mn(z,rec2(k&~(1ull<<c)),PD[b][c]); } return z; }
  int RM=6;
  C2 cost2(uint64_t k,int t){ C2 z{0,sd[t].phi[sd[t].u]}; uint64_t kk=0; auto one=[&](int b){ z={std::min(z.a+hR[b],z.b+hL[b]),std::min(z.b+hR[b],z.a+hL[b])}; }; k|=VX[t]; for(uint64_t o=k;o;o&=o-1){ int b=__builtin_ctzll(o); if(nbg[b]&k)kk|=1ull<<b; else one(b); }
    while(__builtin_popcountll(kk)>RM){ float best=BIG;int bb=0,bc=0; for(uint64_t o=kk;o;o&=o-1){int b=__builtin_ctzll(o); for(uint64_t q=nbg[b]&(o&(o-1));q;q&=q-1){int c=__builtin_ctzll(q); float g=PD[b][c]-std::min(hL[b],hR[b])-std::min(hL[c],hR[c]); if(g<best){best=g;bb=b;bc=c;}}} if(best>=BIG){int b=__builtin_ctzll(kk);one(b);kk&=kk-1;continue;} float d=PD[bb][bc]; z.a+=d;z.b+=d; kk&=~((1ull<<bb)|(1ull<<bc)); }
    if(kk){ C2 r=rec2(kk); z={std::min(z.a+r.a,z.b+r.b),std::min(z.a+r.b,z.b+r.a)}; } return z; }
  struct M2{uint64_t k;uint32_t ep;float a,b;}; std::vector<M2> me=std::vector<M2>(4096); uint32_t epo[2]={1,2},epn=2;
  inline C2 lk(uint64_t k,int t){ M2&m=me[((k^(uint64_t)t<<62)*0x9E3779B97F4A7C15ull)>>52]; if(m.k==k&&m.ep==epo[t])return {m.a,m.b}; n_look++; C2 c=cost2(k,t); m.k=k;m.ep=epo[t]; m.a=fexp(P.alpha*(base[t]-c.a)); m.b=t==Lb?fexp(P.alpha*(base[t]-c.b)):0; return {m.a,m.b}; }
  // states: k key, p mass, f0/f1 = factor to finish in class 0/1 (basis Lb), g = factor of the other basis
  struct Tb { std::vector<uint64_t> k; std::vector<float> p,f0,f1,g,s,pn; std::vector<int> z; size_t cap=0; void need(size_t m){ if(m+16>cap){ cap=m*2+64; k.resize(cap);p.resize(cap);f0.resize(cap);f1.resize(cap);g.resize(cap);s.resize(cap);pn.resize(cap);z.resize(cap);} } } U;
  // lower bound on what flipping these detectors adds: each goes to its nearest detection (every detection serves one of them only) or to a boundary
  float need1(const int*x,int n,int without){ float t=0; int id[16];float g[16];int c=0; for(int i=0;i<n;i++){ int q=s1[x[i]]; float a=m1[x[i]]; if(q<0){t+=a;continue;} float b=m2[x[i]]; t+=b; if(q==without||c>=16)continue; int j=0; while(j<c&&id[j]!=q)j++; if(j==c){id[c]=q;g[c++]=0;} g[j]=std::max(g[j],b-a); } for(int j=0;j<c;j++)t-=g[j]; return t; }
  double s_c0=0;
  float Mc[2],iM[2]; struct Mv{uint64_t m;float r,up;}; std::vector<std::pair<float,int>> zs; std::vector<float> eup; std::vector<Mv> mv; std::vector<uint64_t> em; uint64_t nw=0; Tb O; float slk=.2f; double s_mv=0,s_tr=0,s_qd=0; int QD=0,CF=0; float MG=0,D1=99,D2=99;
  // class maxima, then s = best of (score / class maximum); returns the overall maximum
  void score(float eps){ __m512 a=_mm512_setzero_ps(),b=a; for(size_t i=0;i<tn;i+=16){ __mmask16 k=tn-i>=16?0xffff:(1<<(tn-i))-1; __m512 q=_mm512_mul_ps(_mm512_loadu_ps(&U.p[i]),_mm512_loadu_ps(&U.g[i])); a=_mm512_mask_max_ps(a,k,a,_mm512_mul_ps(q,_mm512_loadu_ps(&U.f0[i]))); b=_mm512_mask_max_ps(b,k,b,_mm512_mul_ps(q,_mm512_loadu_ps(&U.f1[i]))); }
    Mc[0]=_mm512_reduce_max_ps(a);Mc[1]=_mm512_reduce_max_ps(b); float g=std::max(Mc[0],Mc[1]),fl=g*std::min(geps/eps,1.f); for(int c=0;c<2;c++)iM[c]=1/std::max(std::max(Mc[c],fl),1e-37f); const __m512 i0=_mm512_set1_ps(iM[0]),i1=_mm512_set1_ps(iM[1]);
    for(size_t i=0;i<tn;i+=16){ __m512 q=_mm512_mul_ps(_mm512_loadu_ps(&U.p[i]),_mm512_loadu_ps(&U.g[i])); _mm512_storeu_ps(&U.s[i],_mm512_mul_ps(q,_mm512_max_ps(_mm512_mul_ps(i0,_mm512_loadu_ps(&U.f0[i])),_mm512_mul_ps(i1,_mm512_loadu_ps(&U.f1[i]))))); } }
  void squeeze(float th,uint64_t db){ size_t j=0; const __m512i D=_mm512_set1_epi64(db),Wt=_mm512_set1_epi64(gx&db); const __m512 t0=_mm512_set1_ps(th);
    for(size_t i=0;i<tn;i+=16){ __mmask16 m=tn-i>=16?0xffff:(1<<(tn-i))-1; __m512i a=_mm512_loadu_si512(&U.k[i]),b=_mm512_loadu_si512(&U.k[i+8]); if(db)m&=_mm512_cmpeq_epi64_mask(_mm512_and_si512(a,D),Wt)|_mm512_cmpeq_epi64_mask(_mm512_and_si512(b,D),Wt)<<8; m=_mm512_mask_cmp_ps_mask(m,_mm512_loadu_ps(&U.s[i]),t0,_CMP_GE_OQ);
      int c0=__builtin_popcount(m&255); __m512 x[5]={_mm512_loadu_ps(&U.p[i]),_mm512_loadu_ps(&U.f0[i]),_mm512_loadu_ps(&U.f1[i]),_mm512_loadu_ps(&U.g[i]),_mm512_loadu_ps(&U.s[i])}; float*o[5]={&U.p[j],&U.f0[j],&U.f1[j],&U.g[j],&U.s[j]}; _mm512_storeu_si512(&U.k[j],_mm512_maskz_compress_epi64(m&255,a)); _mm512_storeu_si512(&U.k[j+c0],_mm512_maskz_compress_epi64(m>>8,b)); for(int q=0;q<5;q++)_mm512_storeu_ps(o[q],_mm512_maskz_compress_ps(m,x[q])); j+=__builtin_popcount(m); }
    tn=j; }
  void rehash2(size_t m){ HN=64; while(HN<m*2)HN*=2; if(ht.size()<HN)ht.resize(HN); std::memset(ht.data(),255,HN*4); hsh=64-__builtin_ctzll(HN); for(size_t i=0;i<tn;i++){ size_t h=hv(U.k[i])>>hsh; while(ht[h]>=0)h=(h+1)&(HN-1); ht[h]=i; } }
  long maxStates=1l<<40, work=0; bool capped=false; double s_edges=0,s_skip=0; double pt[8]={0}; uint64_t pl=0; inline void pp(int i){
#ifdef PROFS
    uint64_t t=tsc(); pt[i]+=t-pl; pl=t;
#endif
    (void)i; }
  float lm[2]; bool rev=false,rev0=false; 
  int sweep(float delta,float eps,int K){ int scaled=0; lm[0]=lm[1]=-1e9f; uint64_t t0=tsc(); pl=t0; const int n=S.size(); int nc=0; const int M=E.size(); const long w0=work; capped=false;
    { const __m512 dv=_mm512_set1_ps(delta); __m512i id=_mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15); int e=0; for(;e+16<=M;e+=16){ __mmask16 m=_mm512_cmp_ps_mask(_mm512_loadu_ps(&red[e]),dv,_CMP_LT_OQ); if(m){ alignas(64) int t[16]; _mm512_store_si512(t,_mm512_maskz_compress_epi32(m,_mm512_add_epi32(id,_mm512_set1_epi32(e)))); int c=__builtin_popcount(m); for(int i=0;i<c;i++)cand[nc++]=t[i]; } } for(;e<M;e++)if(red[e]<delta)cand[nc++]=e; } if(D1<99||D2<99){ int k=0; for(int i=0;i<nc;i++)if(red[cand[i]]<(E[cand[i]].nc>1?D2:D1))cand[k++]=cand[i]; nc=k; } s_c0+=nc; if(CF){ int k=0; for(int i=0;i<nc;i++){ const Err&e=E[cand[i]]; if(e.nd<2||e.w+need1(e.d,e.nd,-5)<delta)cand[k++]=cand[i]; } nc=k; } s_cand+=nc;
    dl.clear(); bool bad=false;
    for(int i=0;i<nc;i++){ const Err&e=E[cand[i]]; seen[cand[i]]=0; int ls[6]; 
      for(int j=0;j<e.nd;j++){ int x=e.d[j]; int l=loc[x]; if(l<0){ if((int)dl.size()>=W*64){bad=true;} else {l=loc[x]=dl.size();dl.push_back(x);L[l].clear();nbm[l]=Mask{};} } ls[j]=l; }
      for(int j=0;j<e.nd;j++){ int l=ls[j]; if(l<0)continue; L[l].push_back(cand[i]); for(int q=0;q<e.nd;q++)if(ls[q]>=0)nbm[l].w[ls[q]>>6]|=1ull<<(ls[q]&63); } }
    const int nl=dl.size(), nw_=(nl+63)/64; for(int s:S){ if(loc[s]<0)bad=true; isdet[s]=1; } if(n>1000)bad=true;
    uint64_t t1=tsc(); tm[1]+=t1-t0; confidence=-1; int res=-1;
    // order of detectors and edges first: it does not depend on the states
    stp.clear(); el.clear(); ordS.clear(); if(!bad){ Mask nt; for(int q=0;q<W;q++)nt.w[q]=~0ull; done.assign(nl,0); tch.assign(nl,0); xs.clear();
      const int nv=(nl+15)/16; cn.assign(nv*16,1<<30); for(int x=0;x<nl;x++){ int c=0; for(int q=0;q<nw_;q++)c+=__builtin_popcountll(nbm[x].w[q]); cn[x]=c*4096+(rev!=rev0?4095-x:x); }
      Mask fr{}; int nfr=0; const __m512i dec=_mm512_set1_epi32(4096),top=_mm512_set1_epi32(1<<30);   // fr = touched, not yet closed
      for(int step=0;step<nl;step++){ __m512i m=top; const uint16_t*f=(const uint16_t*)fr.w; if(nfr)for(int v=0;v<nv;v++)m=_mm512_mask_min_epi32(m,f[v],m,_mm512_loadu_si512(&cn[v*16])); else for(int v=0;v<nv;v++)m=_mm512_min_epi32(m,_mm512_loadu_si512(&cn[v*16]));
        const int bs=_mm512_reduce_min_epi32(m); int l=bs&4095; if(rev!=rev0)l=4095-l; if(fr.w[l>>6]>>(l&63)&1){fr.w[l>>6]&=~(1ull<<(l&63));nfr--;}
        done[l]=1; for(int q=0;q<nw_;q++){ uint64_t nwt=nt.w[q]&nbm[l].w[q]; nt.w[q]&=~nwt; for(;nwt;nwt&=nwt-1){ const uint16_t*k=(const uint16_t*)nbm[q*64+__builtin_ctzll(nwt)].w; for(int v=0;v<nv;v++)if(k[v]){ __m512i c=_mm512_loadu_si512(&cn[v*16]); _mm512_storeu_si512(&cn[v*16],_mm512_mask_sub_epi32(c,k[v],c,dec)); } } } cn[l]=1<<30;
        int b=el.size(); for(int e:L[l])if(!seen[e]){seen[e]=1;el.push_back(e);} stp.push_back({dl[l],b,(int)el.size()-b});
        for(size_t i=b;i<el.size();i++)for(int j=0;j<E[el[i]].nd;j++){ int x=E[el[i]].d[j],q=loc[x]; if(!tch[q]){tch[q]=1; if(!done[q]){fr.w[q>>6]|=1ull<<(q&63);nfr++;} if(isdet[x])ordS.push_back(x);} } } if((int)ordS.size()!=n)bad=true; }
    pp(0);
    if(!bad){ sd[0].m=sd[1].m=0; for(int i=n;i--;){ int x=ordS[i]; Side&s=sd[basis[x]]; if(s.m>=MD){bad=true;break;} s.y[s.m]=y[std::lower_bound(S.begin(),S.end(),x)-S.begin()]; s.of[s.m]=x*nd; s.id[s.m++]=x; } if(!bad)for(int t=0;t<2;t++){sd[t].u=sd[t].m;snaps(t);refpair(sd[t]);} }
    pp(1);
    if(!bad){
    U.need(64); tn=1; gx=0; U.k[0]=0;U.p[0]=U.g[0]=U.s[0]=1; MB[0]=MB[1]=0; VX[0]=VX[1]=0; base[0]=base[1]=0; usedever=0; epo[0]=++epn;epo[1]=++epn; uint64_t used=0, freeS=~0ull>>1; { C2 c=lk(0,Lb); U.f0[0]=c.a;U.f1[0]=c.b; score(eps); }
    // one detector at a time: open everything its edges touch, then every state either leaves it alone (even number of its edges: none or two) or closes it (one edge)
    for(const Stp&sp:stp){ if(bad)break; const int d=sp.d; int fresh=0;
      auto open=[&](int x){ if(slot[x]>=0)return; const int t=basis[x]; Side&s=sd[t]; int b;
          auto grab=[&](int x)->int{ if(!freeS)return -1; uint64_t fr=freeS&~usedever&0xffffffffull; if(!fr){usedever=0;epo[0]=++epn;epo[1]=++epn;fr=freeS;} int b=__builtin_ctzll(fr); freeS&=~(1ull<<b); usedever|=1ull<<b; MB[t]|=1ull<<b; MB[1-t]&=~(1ull<<b); sdet[b]=x; used|=1ull<<b; nbg[b]=0;
            const float*dr=&dist[x]; __m512 bg=_mm512_set1_ps(BIG); for(int i=0;i<s.u;i+=16){ __mmask16 k=s.u-i>=16?0xffff:(1<<(s.u-i))-1; _mm512_store_ps(V[b]+i,_mm512_mask_sub_ps(bg,k,_mm512_mask_i32gather_ps(bg,k,_mm512_maskz_loadu_epi32(k,s.of+i),dr,4),_mm512_load_ps(s.y+i))); } for(int i=0;i<s.u;i++)Vt[i][b]=V[b][i];
            const uint64_t act=used&MB[t]; const float*dx=&dist[(size_t)x*nd]; for(uint64_t o=act;o;o&=o-1){int c=__builtin_ctzll(o); DD[b][c]=DD[c][b]=dx[sdet[c]];} return b; };
          if(isdet[x]){ const int me_=s.u-1; if(me_<0||s.id[me_]!=x){bad=true;return;} b=s.vs[me_]; if(b>=0)VX[t]&=~(1ull<<b); else { b=grab(x); if(b<0){bad=true;return;} int p=s.pr[me_]; if(p>=0&&p<me_){ int c=grab(s.id[p]); if(c<0){bad=true;return;} V[c][p]=Vt[p][c]=BIG; s.vs[p]=c; VX[t]|=1ull<<c; nw|=1ull<<c; } } gx^=1ull<<b; s.u--; fresh|=1<<t; }
          else { b=grab(x); if(b<0){bad=true;return;} }
          nw|=1ull<<b; slot[x]=b; };
      nw=0; for(int ie=0;ie<sp.n&&!bad;ie++){ const Err&ee=E[el[sp.b+ie]]; for(int j=0;j<ee.nd;j++)open(ee.d[j]); s_edges++; } if(!bad)open(d); if(bad)break;
      for(int t=0;t<2;t++){ if(fresh>>t&1){ const uint64_t act=used&MB[t]; for(uint64_t o=act;o;o&=o-1)link(__builtin_ctzll(o),act); for(uint64_t o=act;o;o&=o-1){int b=__builtin_ctzll(o);nbg[b]=nbv(b,act);} } else { uint64_t old=used&MB[t]&~nw; for(uint64_t o=nw&MB[t];o;o&=o-1){ int b=__builtin_ctzll(o); link(b,old); for(uint64_t w=old;w;w&=w-1){int c=__builtin_ctzll(w);PD[c][b]=PD[b][c];} nbg[b]=nbv(b,old); for(uint64_t w=nbg[b];w;w&=w-1)nbg[__builtin_ctzll(w)]|=1ull<<b; old|=1ull<<b; } } } pp(2);
      if(fresh){ size_t bi=0; for(size_t i=1;i<tn;i++)if(U.s[i]>U.s[bi])bi=i; for(int t=0;t<2;t++)if(fresh>>t&1){ epo[t]=++epn; C2 c=cost2((U.k[bi]^gx)&MB[t],t); base[t]=t==Lb?std::min(c.a,c.b):c.a;
          for(size_t i=0;i<tn;i++){ uint64_t k=U.k[i]^gx; C2 c=lk(k&MB[t],t); if(t==Lb){ if(k>>63)std::swap(c.a,c.b); U.f0[i]=c.a;U.f1[i]=c.b; } else U.g[i]=c.a; } }
        score(eps); } pp(3);
      const uint64_t bd=1ull<<slot[d], ML=MB[Lb], MO=MB[1-Lb]; const uint64_t gd=gx&bd; size_t N=tn; bool one=false,even=false; { size_t c=0; for(size_t i=0;i<N;i++)c+=(U.k[i]&bd)!=gd; one=c>0; even=c<N; }
      // moves
      mv.clear(); size_t n1=0; eup.clear(); auto add2=[&](uint64_t m,float r,float up){ if(up>=eps*slk)mv.push_back({m,r,up}); }; auto ed=[&](uint64_t m,float r){ C2 c0=m&ML?cost2(m&ML,Lb):C2{0,BIG}; float c1=m&MO?cost2(m&MO,1-Lb).a:0; float up=r*fexp(P.alpha*(std::min(m>>63?c0.b:c0.a,30.f)+c1))*1.01f; return up; };
      const uint64_t v0=VX[0],v1=VX[1]; { VX[0]=VX[1]=0; em.clear(); for(int ie=0;ie<sp.n;ie++){ const Err&ee=E[el[sp.b+ie]]; uint64_t m=ee.obs?LB:0; for(int j=0;j<ee.nd;j++)m|=1ull<<slot[ee.d[j]]; em.push_back(m); }
        const int ne=sp.n; auto E_=[&](int i)->const Err&{return E[el[sp.b+i]];}; const int di=isdet[d]?(int)(std::lower_bound(S.begin(),S.end(),d)-S.begin()):-5; const float wd=isdet[d]?-y[di]:0; auto lb=[&](uint64_t m,float w){ int x[16],c=0; const bool h=m&bd; if(h&&di>=0){w+=wd;m&=~bd;} for(uint64_t o=m&~LB;o&&c<16;o&=o-1)x[c++]=sdet[__builtin_ctzll(o)]; return w+need1(x,c,h?di:-5)<delta; };
        for(int i=0;i<ne;i++)eup.push_back(ed(em[i],E_(i).r)); if(one)for(int i=0;i<ne;i++)add2(em[i],E_(i).r,eup[i]);
        pp(7); zs.clear(); for(int i=0;i<ne;i++){ const Err&e=E_(i); float z=e.w; for(int j=0;j<e.nd;j++){ int x=e.d[j]; if(x!=d)z+=s1[x]==di&&di>=0?m2[x]:m1[x]; } zs.push_back({z,i}); } std::sort(zs.begin(),zs.end()); const float lim=delta+MG,cu=eps*slk; const uint64_t nb=~(LB|bd);
        if(one)for(int i=0;i<ne;i++)for(int j=i+1;j<ne;j++){ const float zz=zs[i].first+zs[j].first+wd; if(zz+zs[j].first>=lim)break; const int a=zs[i].second,b=zs[j].second; for(int k=j+1;k<ne&&zz+zs[k].first<lim;k++){ const int c=zs[k].second; if(eup[a]*eup[b]*eup[c]<cu||(zz+zs[k].first>=delta&&!(((em[a]|em[b])&em[c]|em[a]&em[b])&nb)))continue; uint64_t m=em[a]^em[b]^em[c]; if(lb(m,E_(a).w+E_(b).w+E_(c).w)){add2(m,E_(a).r*E_(b).r*E_(c).r,eup[a]*eup[b]*eup[c]);s_tr++;} } } n1=mv.size();
        if(even)for(int i=0;i<ne;i++)for(int j=i+1;j<ne&&zs[i].first+zs[j].first<lim;j++){ const int a=zs[i].second,b=zs[j].second; if(eup[a]*eup[b]<cu||(zs[i].first+zs[j].first>=delta&&!(em[a]&em[b]&nb)))continue; uint64_t m=em[a]^em[b]; if(lb(m,E_(a).w+E_(b).w))add2(m,E_(a).r*E_(b).r,eup[a]*eup[b]); } }
        { VX[0]=v0;VX[1]=v1; std::sort(mv.begin(),mv.begin()+n1,[](const Mv&a,const Mv&b){return a.up>b.up;}); std::sort(mv.begin()+n1,mv.end(),[](const Mv&a,const Mv&b){return a.up>b.up;}); }
      const size_t nm=mv.size(); s_mv+=nm; pp(4);
      if(one||nm>n1){ // parents are copied aside, survivors compacted, children merged in
        O.k.assign(U.k.begin(),U.k.begin()+N); O.p.assign(U.p.begin(),U.p.begin()+N); O.f0.assign(U.f0.begin(),U.f0.begin()+N); O.f1.assign(U.f1.begin(),U.f1.begin()+N); O.g.assign(U.g.begin(),U.g.begin()+N); O.s.assign(U.s.begin(),U.s.begin()+N);
        if(one)squeeze(0,bd); bool hashed=false; const float cut=eps*slk; size_t nc=0;
        for(size_t i=0;i<N;i++){ const uint64_t k0=O.k[i]; const bool odd=(k0&bd)!=gd; const float si=O.s[i]; const Mv*a=&mv[0]+(odd?0:n1),*b=&mv[0]+(odd?n1:nm);
          for(;a<b;a++){ if(si*a->up<cut)break; nc++; const uint64_t ks=k0^a->m,k=ks^gx; const float q=O.p[i]*a->r; 
            float f0=O.f0[i],f1=O.f1[i],g=O.g[i]; if(a->m&(ML|LB)){ C2 c=lk(k&ML,Lb); if(k>>63)std::swap(c.a,c.b); f0=c.a;f1=c.b; } if(a->m&MO)g=lk(k&MO,1-Lb).a;
            if(q*g*std::max(f0*iM[0],f1*iM[1])<cut)continue; long f=-1;
            if(tn<=48){ const __m512i x=_mm512_set1_epi64(ks); for(size_t j=0;j<tn;j+=8){ __mmask8 h=_mm512_cmpeq_epi64_mask(x,_mm512_loadu_si512(&U.k[j])); if(tn-j<8)h&=(1<<(tn-j))-1; if(h){f=j+__builtin_ctz(h);break;} } }
            else { if(!hashed){ rehash2(2*tn+64); hashed=true; } size_t h=hv(ks)>>hsh; while(ht[h]>=0){ if(U.k[ht[h]]==ks){f=ht[h];break;} h=(h+1)&(HN-1); } }
            if(f>=0){ U.p[f]+=q; continue; }
            U.need(tn+17); U.k[tn]=ks;U.p[tn]=q;U.f0[tn]=f0;U.f1[tn]=f1;U.g[tn]=g; if(hashed){ size_t h=hv(ks)>>hsh; while(ht[h]>=0)h=(h+1)&(HN-1); ht[h]=tn; if((tn+2)*2>HN)hashed=false; } tn++; } }
        s_states+=nc; work+=2*nc; if(!tn){bad=true;break;} score(eps); float th=eps; if(tn>(size_t)K){ tmp.assign(U.s.begin(),U.s.begin()+tn); std::nth_element(tmp.begin(),tmp.begin()+(tn-K),tmp.end()); th=std::max(th,tmp[tn-K]); } squeeze(th,0);
        if(std::max(Mc[0],Mc[1])<1e-12f){ scaled++; for(size_t i=0;i<tn;i++)U.p[i]*=1e12f; score(eps); } }
      pp(5); work+=N+64+nm; if(work-w0>maxStates){bad=capped=true;break;}
      gx&=~bd; for(size_t i=0;i<tn;i++)U.k[i]&=~bd; freeS|=bd; used&=~bd; slot[d]=-1; pp(6); }
    if(!bad){ float p0=0,p1=0; for(size_t i=0;i<tn;i++){ if((U.k[i]^gx)>>63)p1+=U.p[i]; else p0+=U.p[i]; } if(p0+p1>0){ confidence=std::fabs(std::log((p0+1e-30f)/(p1+1e-30f))); res=p1>p0; for(int c=0;c<2;c++){ float p=c?p1:p0; if(p>0)lm[c]=std::log(p)-scaled*27.631021f; } } }
    }
    for(int d:dl){slot[d]=-1;loc[d]=-1;} for(int s:S)isdet[s]=0; tm[2]+=tsc()-t1; return res; }
};
