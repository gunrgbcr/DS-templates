// band.hpp : first matching (graph 1, then graph 0 re-weighted by it) for any number of rounds. Same exact matching as fast.hpp, but every detection
// only sees detections at most W layers away, tables exist once for all bulk rounds, and a search only touches the part of the shot it reaches.
#pragma once
#include <memory>
#include "fast.hpp"
#include "model.hpp"
namespace stream {
using fast::i16; using fast::u32; using fast::hmin; using fast::BND; using fast::FREE; using fast::INF;
constexpr int NM = 2048, LV = NM / 32, RW = 4, HB = 48, KM = 512;   // most detections per graph; lanes; lanes per row; reach in detections; kids per blossom
struct Band {  // row i holds columns 32*kb[i] ... +127
  alignas(64) i16 a[NM][32 * RW]; int kb[NM];
  i16& at(int i, int j) { return a[i][j - 32 * kb[i]]; }
};
struct BSolver {
  int n, nv, lo, hi; const Band* D; const i16* b;
  alignas(64) i16 r[NM], sl[NM], arg[NM], top[NM];
  u32 val[LV], S[LV], T[LV], bm[NM][LV]; int bl[NM], bh[NM];
  int z[2 * NM], base[2 * NM], mate[2 * NM], pu[2 * NM], pv[2 * NM], lab[2 * NM], seen[2 * NM] = {}, stamp = 0;
  int nk[NM]; i16 kid_[NM][KM], eu_[NM][KM], ev_[NM][KM];
  int freeIds[NM], nfree = 0, fresh = 0; std::vector<int> tree; bool bad = false; long steps = 0;
  bool in(int nd, int v) const { if (nd < NM) return nd == v; int q = nd - NM, k = v >> 5; return k >= bl[q] && k < bh[q] && (bm[q][k] >> (v & 31) & 1); }
  static __m512i ld(const i16* p, int k) { return _mm512_load_si512(p + 32 * k); }
  static void st(i16* p, int k, __m512i v) { _mm512_store_si512(p + 32 * k, v); }
  template <class F> int argmin(const u32* m, int k0, int k1, F f, int& idx) const {
    int best = INF; const __m512i inf = _mm512_set1_epi16(INF);
    for (int k = k0; k < k1; k++) if (m[k]) { __m512i v = _mm512_mask_mov_epi16(inf, m[k], f(k)); int h = hmin(v); if (h < best) { best = h; idx = 32 * k + __builtin_ctz(_mm512_cmpeq_epi16_mask(v, _mm512_set1_epi16(h))); } }
    return best;
  }
  int r1(int i) const { return std::min(D->kb[i] + RW, nv); }
  __m512i row(int i, int k) const { return _mm512_load_si512(D->a[i] + 32 * (k - D->kb[i])); }
  template <class F> static void bits(u32 w, int k, F f) { for (; w; w &= w - 1) f(32 * k + __builtin_ctz(w)); }
  template <class F> void each(int nd, F f) const { if (nd < NM) f(nd); else { int q = nd - NM; for (int k = bl[q]; k < bh[q]; k++) bits(bm[q][k], k, f); } }
  void put(u32* m, int nd, bool on) { if (nd < NM) { u32 w = 1u << (nd & 31); if (on) m[nd >> 5] |= w; else m[nd >> 5] &= ~w; } else { int q = nd - NM; for (int k = bl[q]; k < bh[q]; k++) if (on) m[k] |= bm[q][k]; else m[k] &= ~bm[q][k]; } }
  void reach(int k0, int k1) { while (lo > k0) lo--, S[lo] = T[lo] = 0, st(sl, lo, _mm512_set1_epi16(INF)); while (hi < k1) S[hi] = T[hi] = 0, st(sl, hi, _mm512_set1_epi16(INF)), hi++; }
  void source(int i, int nd) {
    int k0 = D->kb[i], k1 = r1(i); reach(k0, k1); __m512i ri = _mm512_set1_epi16(r[i]), ii = _mm512_set1_epi16(i);
    for (int k = k0; k < k1; k++) {
      u32 self = nd < NM ? (k == nd >> 5 ? 1u << (nd & 31) : 0) : (k >= bl[nd - NM] && k < bh[nd - NM] ? bm[nd - NM][k] : 0);
      __m512i c = _mm512_subs_epi16(_mm512_subs_epi16(row(i, k), ri), ld(r, k)), o = ld(sl, k); __mmask32 m = _mm512_mask_cmplt_epi16_mask(val[k] & ~self, c, o);
      st(sl, k, _mm512_mask_mov_epi16(o, m, c)); st(arg, k, _mm512_mask_mov_epi16(ld(arg, k), m, ii));
    }
  }
  void span(int nd) { if (nd < NM) reach(nd >> 5, (nd >> 5) + 1); else reach(bl[nd - NM], bh[nd - NM]); }
  void addS(int nd) { lab[nd] = 1; tree.push_back(nd); span(nd); put(S, nd, true); each(nd, [&](int i) { source(i, nd); }); }
  void addT(int nd, int u, int v) { lab[nd] = 2; pu[nd] = u; pv[nd] = v; tree.push_back(nd); span(nd); put(T, nd, true); }
  void drop(int nd) { lab[nd] = 0; for (size_t i = 0; i < tree.size(); i++) if (tree[i] == nd) { tree[i] = tree.back(); tree.pop_back(); return; } }
  void augment(int i, int to) {
    for (;;) { int nd = top[i], om = mate[nd]; base[nd] = i; mate[nd] = to; if (om == FREE) return; int t = top[om]; base[t] = pv[t]; mate[t] = pu[t]; i = pu[t]; to = pv[t]; }
  }
  void blossom(int i, int j) {
    int a = top[i], c = top[j], x = a, y = c, l; stamp++;
    for (;;) { if (x >= 0) { if (seen[x] == stamp) { l = x; break; } seen[x] = stamp; x = mate[x] == FREE ? -1 : top[pu[top[mate[x]]]]; } std::swap(x, y); }
    int len = 1; for (int s = 0; s < 2; s++) for (x = s ? c : a; x != l; x = top[pu[top[mate[x]]]]) len += 2;
    if (len > KM || (!nfree && fresh >= NM)) { bad = true; return; }
    int Q = nfree ? freeIds[--nfree] : fresh++, B = Q + NM, L = 0; i16 *K = kid_[Q], *EU = eu_[Q], *EV = ev_[Q]; i16 tk[KM], tu[KM], tv[KM]; int m = 0;
    for (x = a; x != l;) { int t = top[mate[x]]; tk[m] = x; tu[m] = base[x]; tv[m++] = mate[x]; tk[m] = t; tu[m] = pv[t]; tv[m++] = pu[t]; x = top[pu[t]]; }
    K[L++] = l; for (int q = m; q--;) { EU[L - 1] = tv[q]; EV[L - 1] = tu[q]; K[L++] = tk[q]; }
    EU[L - 1] = i; EV[L - 1] = j;
    for (x = c; x != l;) { int t = top[mate[x]]; K[L] = x; EU[L] = base[x]; EV[L++] = mate[x]; K[L] = t; EU[L] = pv[t]; EV[L++] = pu[t]; x = top[pu[t]]; }
    nk[Q] = L; base[B] = base[l]; mate[B] = mate[l]; z[B] = 0; int k0 = LV, k1 = 0;
    for (int q = 0; q < L; q++) { int d = K[q]; k0 = std::min(k0, d < NM ? d >> 5 : bl[d - NM]); k1 = std::max(k1, d < NM ? (d >> 5) + 1 : bh[d - NM]); }
    bl[Q] = k0; bh[Q] = k1; for (int k = k0; k < k1; k++) bm[Q][k] = 0; for (int q = 0; q < L; q++) put(bm[Q], K[q], true);
    u32 nw[LV]; for (int k = k0; k < k1; k++) nw[k] = bm[Q][k] & T[k], T[k] &= ~bm[Q][k], S[k] |= bm[Q][k];
    for (int q = 0; q < L; q++) drop(K[q]);
    lab[B] = 1; tree.push_back(B); each(B, [&](int v) { top[v] = B; }); for (int k = k0; k < k1; k++) bits(nw[k], k, [&](int v) { source(v, B); });
    u32 o[LV]; for (int k = lo; k < hi; k++) o[k] = S[k]; for (int k = k0; k < k1; k++) o[k] &= ~bm[Q][k];
    each(B, [&](int v) { int id = 0; __m512i rv = _mm512_set1_epi16(r[v]); sl[v] = argmin(o, std::max(lo, D->kb[v]), std::min(hi, r1(v)), [&](int k) { return _mm512_subs_epi16(_mm512_subs_epi16(row(v, k), rv), ld(r, k)); }, id); arg[v] = id; });
  }
  void expand(int B) {
    int Q = B - NM, L = nk[Q], ci = 0, cb = 0; i16 *kid = kid_[Q], *eu = eu_[Q], *ev = ev_[Q];
    for (int q = 0; q < L; q++) { int c = kid[q]; if (in(c, pv[B])) ci = q; if (in(c, base[B])) cb = q; each(c, [&](int v) { top[v] = c; }); }
    drop(B); put(T, B, false); int f = (cb - ci + L) % L, dir = (f & 1) ? L - 1 : 1; if (f & 1) f = L - f;
    auto edge = [&](int q, int& u, int& v) { if (dir == 1) { u = eu[q]; v = ev[q]; } else { int p = (q + L - 1) % L; u = ev[p]; v = eu[p]; } };
    int q = ci, u = pu[B], v = pv[B], ns = 0; i16 ss[KM];
    for (int s = 0; s < f; s += 2) { int c0 = kid[q], q1 = (q + dir) % L, c1 = kid[q1], x, y; addT(c0, u, v); edge(q, x, y); base[c0] = x; mate[c0] = y; base[c1] = y; mate[c1] = x; ss[ns++] = c1; edge(q1, u, v); q = (q1 + dir) % L; }
    int cl = kid[q]; addT(cl, u, v); base[cl] = base[B]; mate[cl] = mate[B];
    for (int s = f + 1; s < L; s += 2) { q = (q + dir) % L; int q1 = (q + dir) % L, x, y; edge(q, x, y); int c0 = kid[q], c1 = kid[q1]; lab[c0] = lab[c1] = 0; base[c0] = x; mate[c0] = y; base[c1] = y; mate[c1] = x; q = q1; }
    freeIds[nfree++] = Q; for (int s = 0; s < ns; s++) addS(ss[s]);
  }
  void search(int root) {
    tree.clear(); lo = hi = root >> 5; addS(top[root]);
    for (;;) {
      steps++; int ib = 0, jo = 0, js = 0, tb = -1; u32 o[LV]; for (int k = lo; k < hi; k++) o[k] = val[k] & ~(S[k] | T[k]);
      int db = argmin(S, lo, hi, [&](int k) { return _mm512_subs_epi16(ld(b, k), ld(r, k)); }, ib);
      int dO = argmin(o, lo, hi, [&](int k) { return ld(sl, k); }, jo), ds = argmin(S, lo, hi, [&](int k) { return ld(sl, k); }, js) >> 1;
      int dt = INF; for (int t : tree) if (t >= NM && lab[t] == 2 && z[t] < dt) { dt = z[t]; tb = t; }
      int d = std::max(0, std::min(std::min(db, dO), std::min(ds, dt)));
      if (d) {
        __m512i dv = _mm512_set1_epi16(d);
        for (int k = lo; k < hi; k++) { __m512i R = ld(r, k); R = _mm512_mask_add_epi16(R, S[k], R, dv); R = _mm512_mask_sub_epi16(R, T[k], R, dv); st(r, k, R);
          __m512i s = ld(sl, k); s = _mm512_mask_subs_epi16(s, S[k] | o[k], s, dv); s = _mm512_mask_subs_epi16(s, S[k], s, dv); st(sl, k, s); }
        for (int t : tree) if (t >= NM) z[t] += lab[t] == 1 ? d : -d;
      }
      if (db <= d) { augment(ib, BND); break; }
      if (dO <= d) { int i = arg[jo], q = top[jo]; if (mate[q] < 0) { augment(i, jo); base[q] = jo; mate[q] = i; break; } int s = top[mate[q]]; addT(q, i, jo); addS(s); continue; }
      if (dt <= d) { expand(tb); continue; }
      blossom(arg[js], js); if (bad) return;
    }
    for (int t : tree) lab[t] = 0;
  }
  void resolve(int nd, int v, int to, int* out) {
    if (nd < NM) { out[nd] = to; return; }
    int Q = nd - NM, L = nk[Q], c = 0; while (!in(kid_[Q][c], v)) c++; resolve(kid_[Q][c], v, to, out);
    for (int s = 1; s < L; s += 2) { int q = (c + s) % L, q1 = (q + 1) % L, x = eu_[Q][q], y = ev_[Q][q]; resolve(kid_[Q][q], x, y, out); resolve(kid_[Q][q1], y, x, out); }
  }
  bool solve(int n_, const Band* D_, const i16* b_, int* out) {  // out[i] = partner or BND; false = gave up
    n = n_; D = D_; b = b_; nv = (n + 31) >> 5; bad = false; nfree = fresh = 0; if (!n) return true;
    for (int k = 0; k < nv; k++) val[k] = k < n >> 5 ? ~0u : (n & 31) ? (1u << (n & 31)) - 1 : 0;
    for (int i = 0; i < n; i++) { int id; int m = argmin(val, D->kb[i], r1(i), [&](int k) { return row(i, k); }, id); r[i] = std::min<int>(b[i], m >> 1); top[i] = i; base[i] = i; mate[i] = FREE; lab[i] = 0; }
    for (int i = n; i < 32 * nv; i++) r[i] = 0;
    static thread_local int left[NM]; int nl = 0;
    for (int i = 0; i < n; i++) if (mate[i] == FREE) { int j = 0, m = argmin(val, D->kb[i], r1(i), [&](int k) { return _mm512_subs_epi16(row(i, k), ld(r, k)); }, j);
      if (b[i] <= m) { r[i] = b[i]; mate[i] = BND; } else { r[i] = m; if (mate[j] < 0) { mate[i] = j; mate[j] = i; } else left[nl++] = i; } }
    for (int q = 0; q < nl; q++) if (mate[top[left[q]]] == FREE) { search(left[q]); if (bad) return false; }
    for (int i = 0; i < n; i++) { int t = top[i]; if (t < NM) out[i] = mate[t]; else if (base[t] == i) resolve(t, i, mate[t], out); }
    return true;
  }
};
struct First {
  static constexpr int W = 8, H = W + 3, NC = (2 * W + 1) * SL;
  struct Tab { std::vector<i16> T, b[2]; std::vector<uint16_t> nx, nb; std::vector<std::array<int, 4>> E; };  // E: u, v (32*layer+pos, v = -1 boundary), lowest layer, type
  struct alignas(64) Ball { u32 m[16]; int w, n, hasB; uint32_t off; uint8_t pre[16]; };
  Tab G[2]; int L = 0, Lt = 0, cut = 1 << 30, skip = 0; std::vector<int> byType, node, layerOf; int ntype = 0; std::vector<Ball> em; std::vector<i16> tab; double scale = 100; int D = 0, nbytes = 0;
  int tl(int l) const { return l < cut ? l : l >= cut + skip ? l - skip : cut; }
  void load(const Model& M) {
    L = M.L; D = M.D; nbytes = (D + 7) / 8; if (L > 2 * H + 1) { int a, b; M.bulk(a, b); if (a <= H - W && b >= L - 1 - (H - W)) cut = H, skip = L - (2 * H + 1); else fprintf(stderr, "band: rounds differ, full tables\n"); }
    Lt = L - skip; auto F = std::make_unique<fast::Decoder>(); F->load(M.piece(0, Lt, cut, skip)); scale = F->P.scale;
    std::vector<int> nid(F->D); { int k = 0; for (int t = 0; t < Lt; t++) for (int d : M.inLayer[skip && t >= cut ? t + skip : t]) nid[k++] = t * SL + M.pos[d]; }
    if (skip) { int k = 0; for (int t = 0; t < Lt; t++) for (int d : M.inLayer[t >= cut ? t + skip : t]) if (F->side[k++] != M.side[d]) throw std::runtime_error("band: graphs swapped"); }
    for (int g = 0; g < 2; g++) {
      auto& A = F->G[g]; auto& B = G[g]; int n = A.n; std::vector<int> id(n); for (int i = 0; i < n; i++) id[i] = nid[A.glob[i]];
      B.T.assign(Lt * SL * NC + 64, INF); B.nx.assign(Lt * SL * NC, 0); B.nb.assign(Lt * SL, 0); for (int p = 0; p < 2; p++) B.b[p].assign(Lt * SL, INF);
      for (int i = 0; i < n; i++) { for (int p = 0; p < 2; p++) B.b[p][id[i]] = A.b[p][i]; B.nb[id[i]] = A.nb[i];
        for (int j = 0; j < n; j++) { int dl = id[j] / SL - id[i] / SL; if (std::abs(dl) > W) continue; size_t q = (size_t)id[i] * NC + (dl + W) * SL + id[j] % SL; B.T[q] = i == j ? INF : A.row(i)[j]; B.nx[q] = A.nx[(size_t)i * n + j]; } }
      for (auto& e : A.E) B.E.push_back(std::array<int, 4>{id[e.u], e.v < 0 ? -1 : id[e.v], std::min(id[e.u], e.v < 0 ? 1 << 30 : id[e.v]) / SL, 0});
    }
    std::map<std::array<int, 3>, int> ty; for (auto& e : G[1].E) { std::array<int, 3> k{e[0] - e[2] * SL, e[1] < 0 ? -1 : e[1] - e[2] * SL, 0}; auto [it, f] = ty.insert({k, ntype}); if (f) ntype++; e[3] = it->second; }
    byType.assign(Lt * ntype, -1); for (size_t e = 0; e < G[1].E.size(); e++) { int& q = byType[G[1].E[e][2] * ntype + G[1].E[e][3]]; if (q < 0) q = e; }
    tab = F->tab; em.resize(F->em.size()); auto& A = F->G[0]; over = 0;
    for (size_t e = 0; e < em.size(); e++) { const auto& o = F->em[e]; Ball& b = em[e]; memset(&b, 0, sizeof b); b.n = o.n; b.hasB = o.hasB; b.off = o.off; bool first = true; 
      for (int k = 0; k < 8; k++) for (uint64_t w = o.m[k]; w; w &= w - 1) { int v = nid[A.glob[64 * (o.w + k) + __builtin_ctzll(w)]]; if (first) b.w = v / SL, first = false; int q = v / SL - b.w; if (q < 16) b.m[q] |= 1u << (v % SL); else over++; }
      int c = 0; for (int q = 0; q < 16; q++) b.pre[q] = c, c += __builtin_popcount(b.m[q]); }
    if (over) fprintf(stderr, "band: ball overflow %d\n", over);
    std::vector<int> K; layerOf = M.layer; node.resize(D); for (int d = 0; d < D; d++) node[d] = M.side[d] << 30 | (M.layer[d] * SL + M.pos[d]); sorted = std::is_sorted(layerOf.begin(), layerOf.end());
    for (int k = 0; k < D; k++) if (k && (node[k] & ~(1 << 30)) / SL < (node[k - 1] & ~(1 << 30)) / SL) sorted = false;
    if (!sorted) throw std::runtime_error("band: detectors are not in the order of the rounds"); start.assign(L + 1, D); for (int d = D; d--;) start[layerOf[d]] = d; for (int l = L; l--;) start[l] = std::min(start[l], start[l + 1]);
    bits.assign(L + 40, 0); pre0.assign(L + 40, 0); fprintf(stderr, "band: %d layers, tables for %d, bulk row data %d KB per graph\n", L, Lt, SL * NC * 2 / 1024);
  }
  int over = 0; bool sorted = true; std::vector<int> start;
  Band M; BSolver sv; int nd[2]; alignas(64) int X[2][NM + 16]; int lo_[NM], hi_[NM]; alignas(64) i16 B0[NM], B1[NM], B[NM]; int mt[2][NM]; std::vector<u32> bits; std::vector<int> pre0;
  struct Used { int e, s; }; std::vector<Used> used; bool full = false; int par = 0; bool pairPar[NM];
  uint64_t tick[8] = {}, tl0 = 0;
#ifdef PROF
  void lap(int i) { uint64_t x = __rdtsc(); tick[i] += x - tl0; tl0 = x; }
#else
  void lap(int) {}
#endif
  void fill(int g) {
    const int n = nd[g]; const int* x = X[g]; const Tab& t = G[g]; const __m512i inf = _mm512_set1_epi16(INF); for (int j = n; j & 15; j++) X[g][j] = 0;
    for (int i = 0, a = 0, b = 0; i < n; i++) {
      int l = x[i] / SL, w0 = (l - W) * SL, w1 = (l + W + 1) * SL; while (x[a] < w0) a++; while (b < n && x[b] < w1) b++;
      int lo = std::max(a, i - HB), hi = std::min(b, i + HB + 1), kb = std::max(0, i - HB) >> 5; M.kb[i] = kb; i16* m = M.a[i] - 32 * kb; for (int k = 0; k < RW; k++) _mm512_store_si512(M.a[i] + 32 * k, inf);
      int c = tl(l) * SL + x[i] % SL; const i16* p = &t.T[(size_t)c * NC]; const __m512i o = _mm512_set1_epi32(w0);
      for (int j = lo & ~15; j < hi; j += 16) { __mmask16 k = 0xffff; if (j < lo) k &= 0xffff << (lo - j); if (j + 16 > hi) k &= 0xffff >> (j + 16 - hi);
        _mm256_mask_storeu_epi16(m + j, k, _mm512_cvtepi32_epi16(_mm512_mask_i32gather_epi32(_mm512_setzero_si512(), k, _mm512_sub_epi32(_mm512_load_si512(x + j), o), p, 2))); }
      B0[i] = t.b[0][c]; B1[i] = t.b[1][c]; B[i] = std::min(B0[i], B1[i]);
    }
    for (int i = n; i & 31; i++) B0[i] = B1[i] = B[i] = INF;
  }
  void note(int e, int s) { if (skip) { const auto& E = G[1].E[e]; int la = E[2] + s, t = tl(la), q = byType[t * ntype + E[3]]; if (q >= 0) e = q, s = la - t; } used.push_back({e, s}); }
  void walkB(int x) { const Tab& t = G[1]; int l = x / SL, c = tl(l), s = l - c; x -= s * SL; for (;;) { int e = t.nb[x]; note(e, s); const auto& E = t.E[e]; if (E[1] < 0) return; x ^= E[0] ^ E[1]; } }
  void walk(int x, int y) { const Tab& t = G[1]; int l = y / SL, c = tl(l), s = l - c; x -= s * SL; y -= s * SL; const uint16_t* p = &t.nx[(size_t)y * NC] - (c - W) * SL; while (x != y) { int e = p[x]; note(e, s); const auto& E = t.E[e]; x ^= E[0] ^ E[1]; } }
  void apply(const Used& u) {
    const Ball& b = em[u.e]; int w0 = b.w + u.s; if (w0 < 0 || w0 >= L) return; __mmask16 h = _mm512_test_epi32_mask(_mm512_load_si512(b.m), _mm512_loadu_si512(&bits[w0])); if (!h) return;
    int id[64], rk[64], k = 0; for (unsigned q0 = h; q0; q0 &= q0 - 1) { int q = __builtin_ctz(q0); u32 all = bits[w0 + q], m = b.m[q]; for (u32 w = m & all; w && k < 64; w &= w - 1) { u32 low = (w & -w) - 1; id[k] = pre0[w0 + q] + __builtin_popcount(all & low); rk[k++] = b.pre[q] + __builtin_popcount(m & low); } }
    if (k < 2 && !b.hasB) return; const i16* t = &tab[b.off]; int st = b.n + 2;
    for (int i = 0; i < k; i++) { const i16* r = t + rk[i] * st; int x = id[i]; i16* m = M.a[x] - 32 * M.kb[x]; for (int j = 0; j < i; j++) { int y = id[j]; if (x - y > HB) continue; i16 v = r[rk[j]]; if (v < m[y]) m[y] = M.at(y, x) = v; } B0[x] = std::min(B0[x], r[b.n]); B1[x] = std::min(B1[x], r[b.n + 1]); }
  }
  bool decode(const uint8_t* s) {  // false: too many detections or given up (par = 0)
    nd[0] = nd[1] = 0; return scan(s, 0, L) && match(0, L);
  }
  bool scan(const uint8_t* s, int l0, int l1) {  // appends the detections of layers l0 .. l1-1
    lap(7); full = false; par = 0; const int d0 = start[l0], d1 = start[l1];
    for (int o = d0 >> 3; 8 * o < d1; o += 8) { uint64_t w = 0; memcpy(&w, s + o, std::min(8, nbytes - o)); if (8 * o < d0) w &= ~0ull << (d0 - 8 * o); for (; w; w &= w - 1) { int k = 8 * o + __builtin_ctzll(w); if (k >= d1) break; int g = node[k] >> 30; if (nd[g] >= NM - 32) { full = true; return false; } X[g][nd[g]++] = node[k] & ((1 << 30) - 1); } }
    return true;
  }
  bool match(int l0, int l1) {  // detections X, all in layers l0 .. l1-1
    memset(&bits[l0], 0, (l1 - l0 + 20) * 4);
    for (int g = 0; g < 2; g++) for (int i = 1; i < nd[g]; i++) { int v = X[g][i], j = i; while (j && X[g][j - 1] > v) X[g][j] = X[g][j - 1], j--; X[g][j] = v; }
    lap(0); used.clear(); int n = nd[1]; if (n) { fill(1); lap(1); if (!sv.solve(n, &M, B, mt[1])) { full = true; return false; } lap(2); for (int i = 0; i < n; i++) { if (mt[1][i] == BND) walkB(X[1][i]); else if (mt[1][i] > i) walk(X[1][i], X[1][mt[1][i]]); } }
    lap(3); n = nd[0]; if (!n) return true; for (int i = 0; i < n; i++) bits[X[0][i] / SL] |= 1u << (X[0][i] % SL); for (int k = l0, c = 0; k < l1 + 18; k++) pre0[k] = c, c += __builtin_popcount(bits[k]);
    fill(0); lap(4); for (auto& u : used) apply(u); for (int k = 0; k < n; k += 32) _mm512_store_si512(B + k, _mm512_min_epi16(_mm512_load_si512(B0 + k), _mm512_load_si512(B1 + k)));
    lap(5); if (!sv.solve(n, &M, B, mt[0])) { full = true; return false; }
    for (int i = 0; i < n; i++) { int j = mt[0][i]; if (j == BND) pairPar[i] = B[i] & 1, par ^= pairPar[i]; else if (j > i) pairPar[i] = pairPar[j] = M.at(i, j) & 1, par ^= pairPar[i]; }
    lap(6); return true;
  }
  // through[i]: least extra weight of a left-right walk that passes detection i (outside the dual balls); returns the least, at most lim.
  alignas(64) i16 dL[NM], dR[NM], dz[NM]; int through[NM];
  int reachFrom(const i16* A, const i16* Z, i16* ds, int lim, bool stop) {
    const int n = nd[0], nv = (n + 31) >> 5; u32 open[LV]; const __m512i zero = _mm512_setzero_si512(); int best = lim;
    for (int k = 0; k < nv; k++) { open[k] = sv.val[k]; _mm512_store_si512(ds + 32 * k, _mm512_max_epi16(zero, _mm512_subs_epi16(_mm512_load_si512(A + 32 * k), _mm512_load_si512(sv.r + 32 * k)))); }
    for (;;) { int i = 0, d = sv.argmin(open, 0, nv, [&](int k) { return _mm512_load_si512(ds + 32 * k); }, i); if (d >= (stop ? best : lim)) return best;
      open[i >> 5] &= ~(1u << (i & 31)); best = std::min(best, d + std::max(0, Z[i] - sv.r[i])); __m512i ri = _mm512_set1_epi16(sv.r[i]), dv = _mm512_set1_epi16(d);
      for (int k = M.kb[i], e = std::min(k + RW, nv); k < e; k++) { __m512i l = _mm512_max_epi16(zero, _mm512_subs_epi16(_mm512_subs_epi16(sv.row(i, k), ri), _mm512_load_si512(sv.r + 32 * k))); _mm512_store_si512(ds + 32 * k, _mm512_min_epi16(_mm512_load_si512(ds + 32 * k), _mm512_adds_epi16(l, dv))); } }
  }
  int locate(int lim) { if (!nd[0]) return lim; int g = reachFrom(B0, B1, dL, lim, true); if (g < lim) { reachFrom(B0, B1, dL, lim, false); reachFrom(B1, B0, dR, lim, false); for (int i = 0; i < nd[0]; i++) through[i] = dL[i] + dR[i]; } lap(7); return g; }
};
}
