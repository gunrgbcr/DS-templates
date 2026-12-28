// fast.hpp : two-graph exact matching with a correlation step. Needs AVX-512BW.
// Values are int16 v = 2*weight + parity, so sums carry the observable parity in bit 0.
#pragma once
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <queue>
#include <sstream>
#include <string>
#include <vector>
namespace efast {
using i16 = int16_t; using u32 = uint32_t;
constexpr int N = 512, MV = N / 32, BND = -1, FREE = -2;  // N: max nodes in one matrix
constexpr i16 INF = 32767;

static inline int hmin(__m512i v) {
  __m256i a = _mm256_min_epi16(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64(v, 1));
  __m128i b = _mm_min_epi16(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1));
  return (int)(i16)((_mm_cvtsi128_si32(_mm_minpos_epu16(_mm_xor_si128(b, _mm_set1_epi16((short)0x8000)))) & 0xffff) ^ 0x8000);
}

struct alignas(64) Mat { i16 a[N][N]; };

// Exact minimum-weight matching with boundary: single-tree primal-dual blossom search on a dense int16 matrix.
struct Solver {
  int n, nv; const Mat* D; const i16* b;
  alignas(64) i16 r[N], sl[N], arg[N], top[N];
  u32 val[MV], S[MV], T[MV], mem[2 * N][MV];
  int z[2 * N], base[2 * N], mate[2 * N], pu[2 * N], pv[2 * N], lab[2 * N], seen[2 * N] = {}, stamp = 0;
  int nk[2 * N]; i16 kid[2 * N][N / 2], eu[2 * N][N / 2], ev[2 * N][N / 2];
  int freeIds[N], nfree; std::vector<int> tree;
  long nsearch = 0, nsteps = 0;
  bool in(int nd, int v) const { return mem[nd][v >> 5] >> (v & 31) & 1; }
  __m512i row(int i, int k) const { return _mm512_load_si512(D->a[i] + 32 * k); }
  static __m512i ld(const i16* p, int k) { return _mm512_load_si512(p + 32 * k); }
  static void st(i16* p, int k, __m512i v) { _mm512_store_si512(p + 32 * k, v); }
  // min over masked lanes, returns value and index
  template <class F> int argmin(const u32* m, F f, int& idx) const {
    int best = INF; const __m512i inf = _mm512_set1_epi16(INF);
    for (int k = 0; k < nv; k++) if (m[k]) {
      __m512i v = _mm512_mask_mov_epi16(inf, m[k], f(k)); int h = hmin(v);
      if (h < best) { best = h; idx = 32 * k + __builtin_ctz(_mm512_cmpeq_epi16_mask(v, _mm512_set1_epi16(h))); }
    }
    return best;
  }
  template <class F> void each(const u32* m, F f) const { for (int k = 0; k < nv; k++) for (u32 w = m[k]; w; w &= w - 1) f(32 * k + __builtin_ctz(w)); }
  void source(int i, const u32* self) {
    __m512i ri = _mm512_set1_epi16(r[i]), ii = _mm512_set1_epi16(i);
    for (int k = 0; k < nv; k++) {
      __m512i c = _mm512_subs_epi16(_mm512_subs_epi16(row(i, k), ri), ld(r, k)), o = ld(sl, k);
      __mmask32 m = _mm512_mask_cmplt_epi16_mask(val[k] & ~self[k], c, o);
      st(sl, k, _mm512_mask_mov_epi16(o, m, c)); st(arg, k, _mm512_mask_mov_epi16(ld(arg, k), m, ii));
    }
  }
  void addS(int nd) {
    lab[nd] = 1; tree.push_back(nd);
    for (int k = 0; k < nv; k++) S[k] |= mem[nd][k];
    if (nd < n) source(nd, mem[nd]); else each(mem[nd], [&](int i) { source(i, mem[nd]); });
  }
  void addT(int nd, int u, int v) {
    lab[nd] = 2; pu[nd] = u; pv[nd] = v; tree.push_back(nd);
    for (int k = 0; k < nv; k++) T[k] |= mem[nd][k];
  }
  void drop(int nd) { lab[nd] = 0; for (size_t i = 0; i < tree.size(); i++) if (tree[i] == nd) { tree[i] = tree.back(); tree.pop_back(); return; } }
  void augment(int i, int to) {
    for (;;) {
      int nd = top[i], om = mate[nd]; base[nd] = i; mate[nd] = to;
      if (om == FREE) return;
      int t = top[om]; base[t] = pv[t]; mate[t] = pu[t]; i = pu[t]; to = pv[t];
    }
  }
  void blossom(int i, int j) {
    int a = top[i], c = top[j], x = a, y = c, l; stamp++;
    for (;;) {  // lowest common ancestor
      if (x >= 0) { if (seen[x] == stamp) { l = x; break; } seen[x] = stamp; x = mate[x] == FREE ? -1 : top[pu[top[mate[x]]]]; }
      std::swap(x, y);
    }
    int B = freeIds[--nfree], L = 0; i16 *K = kid[B], *EU = eu[B], *EV = ev[B];
    i16 tk[N], tu[N], tv[N]; int m = 0;
    for (x = a; x != l;) { int t = top[mate[x]]; tk[m] = x; tu[m] = base[x]; tv[m++] = mate[x]; tk[m] = t; tu[m] = pv[t]; tv[m++] = pu[t]; x = top[pu[t]]; }
    K[L++] = l; for (int q = m; q--;) { EU[L - 1] = tv[q]; EV[L - 1] = tu[q]; K[L++] = tk[q]; }
    EU[L - 1] = i; EV[L - 1] = j;
    for (x = c; x != l;) { int t = top[mate[x]]; K[L] = x; EU[L] = base[x]; EV[L++] = mate[x]; K[L] = t; EU[L] = pv[t]; EV[L++] = pu[t]; x = top[pu[t]]; }
    nk[B] = L; base[B] = base[l]; mate[B] = mate[l]; z[B] = 0;
    u32 nw[MV]; for (int k = 0; k < nv; k++) { u32 o = 0; for (int q = 0; q < L; q++) o |= mem[K[q]][k]; mem[B][k] = o; nw[k] = o & T[k]; T[k] &= ~o; S[k] |= o; }
    for (int q = 0; q < L; q++) drop(K[q]);
    lab[B] = 1; tree.push_back(B);
    each(mem[B], [&](int v) { top[v] = B; });
    each(nw, [&](int v) { source(v, mem[B]); });
    u32 o[MV]; for (int k = 0; k < nv; k++) o[k] = S[k] & ~mem[B][k];
    each(mem[B], [&](int v) { int id = 0; __m512i rv = _mm512_set1_epi16(r[v]);
      sl[v] = argmin(o, [&](int k) { return _mm512_subs_epi16(_mm512_subs_epi16(row(v, k), rv), ld(r, k)); }, id); arg[v] = id; });
  }
  void expand(int B) {
    int L = nk[B], ci = 0, cb = 0;
    for (int q = 0; q < L; q++) { int c = kid[B][q]; if (in(c, pv[B])) ci = q; if (in(c, base[B])) cb = q; each(mem[c], [&](int v) { top[v] = c; }); }
    drop(B); for (int k = 0; k < nv; k++) T[k] &= ~mem[B][k];
    int f = (cb - ci + L) % L, dir = (f & 1) ? L - 1 : 1; if (f & 1) f = L - f;
    auto edge = [&](int q, int& u, int& v) { if (dir == 1) { u = eu[B][q]; v = ev[B][q]; } else { int p = (q + L - 1) % L; u = ev[B][p]; v = eu[B][p]; } };
    int q = ci, u = pu[B], v = pv[B], ns = 0; i16 ss[N];
    for (int s = 0; s < f; s += 2) {
      int c0 = kid[B][q], q1 = (q + dir) % L, c1 = kid[B][q1], x, y;
      addT(c0, u, v); edge(q, x, y); base[c0] = x; mate[c0] = y; base[c1] = y; mate[c1] = x; ss[ns++] = c1;
      edge(q1, u, v); q = (q1 + dir) % L;
    }
    int cl = kid[B][q]; addT(cl, u, v); base[cl] = base[B]; mate[cl] = mate[B];
    for (int s = f + 1; s < L; s += 2) {
      q = (q + dir) % L; int q1 = (q + dir) % L, x, y; edge(q, x, y);
      int c0 = kid[B][q], c1 = kid[B][q1]; lab[c0] = lab[c1] = 0; base[c0] = x; mate[c0] = y; base[c1] = y; mate[c1] = x; q = q1;
    }
    freeIds[nfree++] = B;
    for (int s = 0; s < ns; s++) addS(ss[s]);
  }
  void search(int root) {
    nsearch++; tree.clear();
    for (int k = 0; k < nv; k++) { S[k] = T[k] = 0; st(sl, k, _mm512_set1_epi16(INF)); }
    addS(top[root]);
    for (;;) {
      nsteps++;
      int ib = 0, jo = 0, js = 0, tb = -1; u32 o[MV]; for (int k = 0; k < nv; k++) o[k] = val[k] & ~(S[k] | T[k]);
      int db = argmin(S, [&](int k) { return _mm512_subs_epi16(ld(b, k), ld(r, k)); }, ib);
      int dO = argmin(o, [&](int k) { return ld(sl, k); }, jo);
      int ds = argmin(S, [&](int k) { return ld(sl, k); }, js) >> 1;
      int dt = INF; for (int t : tree) if (t >= n && lab[t] == 2 && z[t] < dt) { dt = z[t]; tb = t; }
      int d = std::max(0, std::min(std::min(db, dO), std::min(ds, dt)));
      if (d) {
        __m512i dv = _mm512_set1_epi16(d);
        for (int k = 0; k < nv; k++) {
          __m512i R = ld(r, k); R = _mm512_mask_add_epi16(R, S[k], R, dv); R = _mm512_mask_sub_epi16(R, T[k], R, dv); st(r, k, R);
          __m512i s = ld(sl, k); s = _mm512_mask_subs_epi16(s, S[k] | o[k], s, dv); s = _mm512_mask_subs_epi16(s, S[k], s, dv); st(sl, k, s);
        }
        for (int t : tree) if (t >= n) z[t] += lab[t] == 1 ? d : -d;
      }
      if (db <= d) { augment(ib, BND); break; }
      if (dO <= d) {
        int i = arg[jo], q = top[jo];
        if (mate[q] < 0) { augment(i, jo); base[q] = jo; mate[q] = i; break; }
        int s = top[mate[q]]; addT(q, i, jo); addS(s); continue;
      }
      if (dt <= d) { expand(tb); continue; }
      blossom(arg[js], js);
    }
    for (int t : tree) lab[t] = 0;
  }
  void resolve(int nd, int v, int to, int* out) {
    if (nd < n) { out[nd] = to; return; }
    int L = nk[nd], c = 0; while (!in(kid[nd][c], v)) c++;
    resolve(kid[nd][c], v, to, out);
    for (int s = 1; s < L; s += 2) { int q = (c + s) % L, q1 = (q + 1) % L, x = eu[nd][q], y = ev[nd][q]; resolve(kid[nd][q], x, y, out); resolve(kid[nd][q1], y, x, out); }
  }
  // out[i] = partner index or BND
  void solve(int n_, const Mat* D_, const i16* b_, int* out) {
    n = n_; D = D_; b = b_; nv = (n + 31) >> 5; if (!n) return;
    for (int k = 0; k < nv; k++) val[k] = k < n >> 5 ? ~0u : (n & 31) ? (1u << (n & 31)) - 1 : 0;
    nfree = 0; for (int i = 2 * n; i-- > n;) freeIds[nfree++] = i, lab[i] = 0;
    for (int i = 0; i < n; i++) {
      int id; int m = argmin(val, [&](int k) { return row(i, k); }, id);
      r[i] = std::min<int>(b[i], m >> 1); top[i] = i; base[i] = i; mate[i] = FREE; lab[i] = 0;
      for (int k = 0; k < nv; k++) mem[i][k] = 0; mem[i][i >> 5] = 1u << (i & 31);
    }
    for (int i = n; i < ((n + 31) & ~31); i++) r[i] = 0;
    int left[N], nl = 0;
    for (int i = 0; i < n; i++) if (mate[i] == FREE) {
      int j = 0, m = argmin(val, [&](int k) { return _mm512_subs_epi16(row(i, k), ld(r, k)); }, j);
      if (b[i] <= m) { r[i] = b[i]; mate[i] = BND; }
      else { r[i] = m; if (mate[j] < 0) { mate[i] = j; mate[j] = i; } else left[nl++] = i; }
    }
    for (int q = 0; q < nl; q++) if (mate[top[left[q]]] == FREE) search(left[q]);
    int seenTop = 0; (void)seenTop;
    for (int i = 0; i < n; i++) { int t = top[i]; if (t < n) out[i] = mate[t]; else if (base[t] == i) resolve(t, i, mate[t], out); }
  }
};

struct Edge { int u, v; double p; int par; i16 val; };   // v = -1: boundary
struct Short { i16 u, v; i16 val, e; };                      // implied edge in graph A
struct Graph {
  int n = 0; std::vector<Edge> E; std::vector<int> glob;
  std::vector<i16> T; std::vector<uint16_t> nx; std::vector<i16> b[2]; std::vector<uint16_t> nb, nbp[2];   // nb: first edge towards boundary
  const i16* row(int i) const { return &T[(size_t)i * n]; }
};

struct Params { int perturb = 1, margin = 400; double scale = 100; double minGain = 0; int r1 = 1400, r2 = 1700, solo = 1, thr = 800, iters = 12; };

struct Decoder {
  double soft = getenv("SOFT") ? atof(getenv("SOFT")) : 0;
  Params P; int D = 0, nbytes = 0; Graph G[2];  // 0: carries the observable, 1: the other
  std::vector<i16> side, loc;
  std::vector<std::vector<Short>> imp[2];  // imp[g][edge of g] -> implied edges in the other graph
  Mat* M; Solver* sv; float confidence = 0; double nB = 0; int next = 0;
  Decoder() { M = (Mat*)aligned_alloc(64, sizeof(Mat)); sv = new Solver; }
  ~Decoder() { free(M); free(M2); delete sv; }
  Decoder(const Decoder&) = delete; Decoder& operator=(const Decoder&) = delete;
  static double comb(double a, double b) { return a * (1 - b) + b * (1 - a); }
  i16 val(double p, int par) const { p = std::min(p, 0.5 - 1e-9); return (i16)std::min(32000L, 2 * lround(P.scale * log((1 - p) / p)) + par); }

  void load(const std::string& file) {
    std::ifstream f(file); std::string line;
    struct C { int u, v, par; bool operator<(const C& o) const { return std::tie(u, v, par) < std::tie(o.u, o.v, o.par); } };
    std::vector<std::pair<double, std::vector<C>>> H;
    while (std::getline(f, line)) {
      if (line.compare(0, 8, "detector") == 0) { size_t q = line.rfind('D'); D = std::max(D, atoi(line.c_str() + q + 1) + 1); continue; }
      if (line.compare(0, 6, "error(")) continue;
      double p = atof(line.c_str() + 6); std::istringstream is(line.substr(line.find(')') + 1)); std::string t; std::vector<C> cs; C c{-1, -1, 0};
      auto push = [&] { if (c.u > c.v && c.v >= 0) std::swap(c.u, c.v); if (c.u >= 0) cs.push_back(c); c = C{-1, -1, 0}; };
      while (is >> t) { if (t == "^") push(); else if (t[0] == 'L') c.par ^= 1; else { int x = atoi(t.c_str() + 1); D = std::max(D, x + 1); (c.u < 0 ? c.u : c.v) = x; } }
      push(); H.push_back({p, cs});
    }
    nbytes = (D + 7) / 8;
    std::vector<int> uf(D); for (int i = 0; i < D; i++) uf[i] = i;
    auto find = [&](int x) { while (uf[x] != x) x = uf[x] = uf[uf[x]]; return x; };
    std::map<C, double> pr; std::map<std::pair<C, C>, double> jt;
    for (auto& h : H) for (auto& c : h.second) { if (c.v >= 0) uf[find(c.u)] = find(c.v); double& q = pr[c]; q = comb(q, h.first); }
    int ra = -1; for (auto& [c, p] : pr) if (c.par) { ra = find(c.u); break; }
    side.assign(D, 0); loc.assign(D, 0);
    for (int i = 0; i < D; i++) { int g = find(i) == ra ? 0 : 1; side[i] = g; loc[i] = G[g].n++; G[g].glob.push_back(i); }
    std::map<C, double> solo;  // probability of the component alone, without any partner in the other graph
    for (auto& h : H) { bool x = false; for (auto& c : h.second) x |= side[c.u] != side[h.second[0].u]; if (!x) for (auto& c : h.second) { double& q = solo[c]; q = comb(q, h.first); } }
    std::map<C, int> id; auto sd = [&](const C& c) { return (int)side[c.u]; };
    for (auto& [c, p] : pr) { Graph& g = G[sd(c)]; id[c] = g.E.size(); double w = P.solo && sd(c) == 0 ? std::max(solo[c], 1e-7) : p; g.E.push_back({loc[c.u], c.v < 0 ? -1 : loc[c.v], w, c.par, val(w, c.par)}); }
    for (auto& h : H) for (auto& x : h.second) for (auto& y : h.second) if (sd(x) != sd(y)) { double& q = jt[{x, y}]; q = comb(q, h.first); }
    for (int g = 0; g < 2; g++) build(G[g]);
    for (int g = 0; g < 2; g++) imp[g].resize(G[g].E.size());
    size_t kept = 0;     for (auto& [k, p] : jt) {
      int g = sd(k.first); const Edge& y = G[1 - g].E[id[k.second]]; double q = P.solo ? std::min(0.5, comb(p / pr[k.first], k.second.u >= 0 && sd(k.second) == 0 ? solo[k.second] : 0)) : std::min(0.5, p / pr[k.first]); i16 v = val(q, y.par);
      int old = y.v >= 0 ? G[1 - g].row(y.u)[y.v] : std::min(G[1 - g].b[0][y.u], G[1 - g].b[1][y.u]);
      if (v + 2 * P.scale * P.minGain >= old) continue;
      imp[g][id[k.first]].push_back({(i16)y.u, (i16)y.v, v, (i16)id[k.second]}); kept++;
    }
    // flat copies for the hot path
    for (int g = 0; g < 2; g++) G[g].T.resize(G[g].T.size() + 64);
    for (int S = 0; S < 2; S++) { auto& em = emg[S]; auto& tab = tabg[S]; em.resize(G[S].E.size());
    auto mask = [&](Ball& m, const std::vector<int>& us) {
      int lo = 1 << 30; for (int u : us) for (int j = 0; j < G[1 - S].n; j++) if (G[1 - S].row(u)[j] <= P.r1) lo = std::min(lo, j);
      if (lo == 1 << 30) lo = 0; memset(m.m, 0, 64); m.w = lo >> 6;
      for (int u : us) for (int j = 0; j < G[1 - S].n; j++) if (G[1 - S].row(u)[j] <= P.r1) { int k = (j >> 6) - m.w; if (k < 8) m.m[k] |= 1ull << (j & 63); else overflow++; }
      m.n = 0; for (int k = 0; k < 8; k++) m.pre[k] = m.n, m.n += __builtin_popcountll(m.m[k]);
    };
    std::map<std::vector<i16>, uint32_t> uniq; const Graph& A = G[1 - S];
    for (size_t e = 0; e < em.size(); e++) {
      std::vector<int> K; for (auto& q : imp[S][e]) { K.push_back(q.u); if (q.v >= 0) K.push_back(q.v); }
      std::sort(K.begin(), K.end()); K.erase(std::unique(K.begin(), K.end()), K.end()); mask(em[e], K);
      std::vector<int> V; for (int k = 0; k < 8; k++) for (uint64_t w = em[e].m[k]; w; w &= w - 1) V.push_back(64 * (em[e].w + k) + __builtin_ctzll(w));
      int nk = K.size(), nv = V.size(); auto at = [&](int v) { return int(std::lower_bound(K.begin(), K.end(), v) - K.begin()); };
      std::vector<int> d(nk * nk), kb(nk * 2), h(nv * nk); const int big = 32000;
      for (int a = 0; a < nk; a++) { for (int b = 0; b < nk; b++) d[a * nk + b] = A.row(K[a])[K[b]]; for (int p = 0; p < 2; p++) kb[2 * a + p] = A.b[p][K[a]]; }
      for (auto& q : imp[S][e]) if (q.v >= 0) for (int s = 0, u = at(q.u), v = at(q.v); s < 2; s++, std::swap(u, v)) for (int a = 0; a < nk; a++) { int c = d[a * nk + u] + q.val; for (int b = 0; b < nk; b++) d[a * nk + b] = std::min(d[a * nk + b], c + d[v * nk + b]); }
      for (auto& q : imp[S][e]) if (q.v < 0) { int u = at(q.u); int& t = kb[2 * u + (q.val & 1)]; t = std::min<int>(t, q.val); }
      std::vector<int> kb2 = kb; for (int a = 0; a < nk; a++) for (int b = 0; b < nk; b++) for (int p = 0; p < 2; p++) { int c = d[a * nk + b] + kb[2 * b + p]; int& t = kb2[2 * a + (c & 1)]; t = std::min(t, c); }
      for (int x = 0; x < nv; x++) for (int b = 0; b < nk; b++) { int m = big; for (int a = 0; a < nk; a++) m = std::min(m, A.row(V[x])[K[a]] + d[a * nk + b]); h[x * nk + b] = m; }
      std::vector<i16> t(nv * (nv + 2), INF); int hb = 0;
      for (int x = 0; x < nv; x++) {
        for (int y = 0; y < nv; y++) if (x != y) { int m = big; for (int b = 0; b < nk; b++) m = std::min(m, h[x * nk + b] + A.row(K[b])[V[y]]); if (m < A.row(V[x])[V[y]] - 4) t[x * (nv + 2) + y] = m; }
        for (int b = 0; b < nk; b++) for (int p = 0; p < 2; p++) { int c = h[x * nk + b] + kb2[2 * b + p], q = c & 1; if (c < A.b[q][V[x]] - 4) { i16& z = t[x * (nv + 2) + nv + q]; if (c < z) z = c; hb = 1; } }
      }
      em[e].hasB = hb; auto [it, fresh] = uniq.insert({t, (uint32_t)tab.size()}); em[e].off = it->second; if (fresh) tab.insert(tab.end(), t.begin(), t.end());
    }
    if (S) fprintf(stderr, "nodes: pair tables %zu for %zu edges, %.0f KB\n", uniq.size(), em.size(), tab.size() * 2 / 1024.); }
    if (overflow) fprintf(stderr, "ball overflow %d\n", overflow);
    fprintf(stderr, "nodes %d %d edges %zu %zu implied %zu kept %zu\n", G[0].n, G[1].n, G[0].E.size(), G[1].E.size(), jt.size(), kept);
  }
  void build(Graph& g) {
    int n = g.n; std::vector<std::vector<int>> adj(n); for (size_t e = 0; e < g.E.size(); e++) { adj[g.E[e].u].push_back(e); if (g.E[e].v >= 0) adj[g.E[e].v].push_back(e); }
    g.T.assign((size_t)n * n, INF); g.nx.assign((size_t)n * n, 0); g.nb.assign(n, 0); g.nbp[0].assign(n, 0); g.nbp[1].assign(n, 0); g.b[0].assign(n, INF); g.b[1].assign(n, INF);
    using Q = std::pair<int, int>; std::vector<int> dist(2 * n);
    for (int s = 0; s <= n; s++) {  // s == n: from the boundary, by parity
      std::fill(dist.begin(), dist.end(), 1 << 29); std::priority_queue<Q, std::vector<Q>, std::greater<Q>> q; std::vector<int> pe(2 * n, 0);
      if (s < n) { dist[2 * s] = 0; q.push({0, 2 * s}); }
      else for (size_t e = 0; e < g.E.size(); e++) if (g.E[e].v < 0) { int x = 2 * g.E[e].u + g.E[e].par, d = g.E[e].val >> 1; if (d < dist[x]) { dist[x] = d; pe[x] = e; q.push({d, x}); } }
      std::vector<int> ord; std::vector<char> done(2 * n, 0);
      while (!q.empty()) { auto [d, x] = q.top(); q.pop(); if (d > dist[x] || done[x]) continue; done[x] = 1; ord.push_back(x);
        for (int e : adj[x >> 1]) { const Edge& E = g.E[e]; if (E.v < 0) continue; int y = 2 * (E.u ^ E.v ^ (x >> 1)) + ((x & 1) ^ E.par), nd = d + (E.val >> 1); if (nd < dist[y]) { dist[y] = nd; pe[y] = e; q.push({nd, y}); } } }
      if (soft) {  // sum over all paths of increasing distance instead of the best one
        std::vector<double> z(2 * n, 0); std::fill(done.begin(), done.end(), 0); if (s < n) z[2 * s] = 1; else for (auto& E : g.E) if (E.v < 0) z[2 * E.u + E.par] += exp(-(E.val >> 1) / P.scale);
        for (int x : ord) { done[x] = 1; for (int e : adj[x >> 1]) { const Edge& E = g.E[e]; if (E.v < 0) continue; int y = 2 * (E.u ^ E.v ^ (x >> 1)) + ((x & 1) ^ E.par); if (!done[y]) z[y] += z[x] * exp(-(E.val >> 1) / P.scale); } }
        for (int x : ord) dist[x] = std::max(0l, std::min<long>(dist[x], lround(-P.scale * log(z[x]) * soft + (1 - soft) * dist[x])));
      }
      for (int i = 0; i < n; i++) {
        int k = dist[2 * i + 1] < dist[2 * i];
        if (s < n) { g.T[(size_t)s * n + i] = std::min(32000, 2 * dist[2 * i + k] + k); g.nx[(size_t)s * n + i] = pe[2 * i + k]; }
        else { for (int p = 0; p < 2; p++) g.b[p][i] = std::min(32000, 2 * dist[2 * i + p] + p), g.nbp[p][i] = pe[2 * i + p]; g.nb[i] = pe[2 * i + k]; }
      }
    }
  }
  struct alignas(64) Ball { uint64_t m[8]; int w, n, hasB; uint32_t off; uint8_t pre[8]; };
  std::vector<i16> tabg[2];  // per edge of graph 1: n x (n+2) best new distances between nearby nodes, then to the two boundaries; INF = no gain
  struct List { int n; i16 id[15], d[15]; };
  std::vector<int> st0; std::vector<Short> flat; std::vector<Ball> emg[2]; int overflow = 0;
  alignas(64) uint64_t bits[256];
  uint64_t tick[8] = {}, tl = 0;
#ifdef PROF
  void lap(int i) { uint64_t x = __rdtsc(); tick[i] += x - tl; tl = x; }
#else
  void lap(int) {}
#endif
  int nd = 0; alignas(64) int X[N + 16] = {}; alignas(64) i16 B0[N] = {}, B1[N] = {}, B[N] = {};
  int dl[2][N], dn[2]; std::vector<int> used;
  void fill(const Graph& g) {
    for (int j = nd; j & 15; j++) X[j] = 0;
    for (int i = 0; i < nd; i++) {
      const i16* t = g.row(X[i]); i16* m = M->a[i];
      for (int j = 0; j < nd; j += 16) _mm256_store_si256((__m256i*)(m + j), _mm512_cvtepi32_epi16(_mm512_i32gather_epi32(_mm512_load_si512(X + j), t, 2)));
      m[i] = INF; B0[i] = g.b[0][X[i]]; B1[i] = g.b[1][X[i]];
    }
  }
  void minB() { for (int i = 0; i < nd; i++) B[i] = std::min(B0[i], B1[i]); }
  void putB(int x, int v) { i16& t = (v & 1) ? B1[x] : B0[x]; if (v < t) t = v; }
  void apply(int e) {  // edge e of graph 1 fired: shorten the distances between the defects around it
    const Ball& b = emg[1][e]; unsigned h = _mm512_test_epi64_mask(_mm512_load_si512(b.m), _mm512_loadu_si512(bits + b.w));
    if (!h) return;
    int id[64], rk[64], k = 0;
    for (; h; h &= h - 1) { int q = __builtin_ctz(h); uint64_t m = b.m[q], w = m & bits[b.w + q]; int ps = pre0[b.w + q]; uint64_t all = bits[b.w + q];
      for (; w && k < 64; w &= w - 1) { uint64_t low = (w & -w) - 1; id[k] = ps + __builtin_popcountll(all & low); rk[k++] = b.pre[q] + __builtin_popcountll(m & low); } }
    if (k < 2 && !b.hasB) return;
    const i16* t = &tabg[1][b.off]; int st = b.n + 2;
    for (int i = 0; i < k; i++) {
      const i16* r = t + rk[i] * st; int x = id[i]; i16* m = M->a[x];
      for (int j = 0; j < i; j++) { int y = id[j]; i16 v = r[rk[j]]; if (v < m[y]) m[y] = M->a[y][x] = v; }
      B0[x] = std::min(B0[x], r[b.n]); B1[x] = std::min(B1[x], r[b.n + 1]);
    }
  }
  int pre0[256]; int mt[N]; std::vector<int> at;
  static constexpr int MAXD = N - 32;  // more detections than this in one graph: greedy answer without any certainty
  bool full = false;                   // set when the last answer came from greedy()
  bool greedy(const uint8_t* s) {      // nearest free partner or boundary, graph 0 only
    full = true; confidence = 0; dn[0] = dn[1] = 0; const Graph& g = G[0]; std::vector<int> v; int par = 0;
    for (int k = 0; k < D; k++) if ((s[k >> 3] >> (k & 7) & 1) && side[k] == 0) v.push_back(loc[k]);
    while (!v.empty()) {
      int u = v.back(); v.pop_back(); const i16* t = g.row(u); int b = std::min(g.b[0][u], g.b[1][u]), at = -1;
      for (size_t j = 0; j < v.size(); j++) if (t[v[j]] < b) b = t[v[j]], at = j;
      par ^= b & 1; if (at >= 0) { v[at] = v.back(); v.pop_back(); }
    }
    return par;
  }
  bool decode(const uint8_t* s) {
    lap(7); full = false; dn[0] = dn[1] = 0; memset(bits, 0, ((G[0].n >> 6) + 9) * 8);
    for (int o = 0; o < nbytes; o += 8) { uint64_t w = 0; memcpy(&w, s + o, std::min(8, nbytes - o)); for (; w; w &= w - 1) { int k = 8 * o + __builtin_ctzll(w); if (k >= D) break; int g = side[k]; if (dn[g] >= MAXD) return greedy(s); dl[g][dn[g]++] = loc[k]; } }
    lap(0); used.clear(); nd = dn[1];
    if (nd) {
      const Graph& g = G[1]; memcpy(X, dl[1], 4 * nd); fill(g); minB(); lap(1); sv->solve(nd, M, B, mt); lap(2);
      for (int i = 0; i < nd; i++) {
        if (mt[i] == BND) { int x = X[i]; for (;;) { int e = g.nb[x]; used.push_back(e); if (g.E[e].v < 0) break; x ^= g.E[e].u ^ g.E[e].v; } }
        else if (mt[i] > i) { int x = X[i], y = X[mt[i]]; while (x != y) { int e = g.nx[(size_t)y * g.n + x]; used.push_back(e); x ^= g.E[e].u ^ g.E[e].v; } }
      }
    }
    lap(3); const Graph& g = G[0]; nd = dn[0]; if (!nd) { confidence = P.thr / (2 * P.scale); return false; }
    memcpy(X, dl[0], 4 * nd); for (int i = 0; i < nd; i++) { bits[X[i] >> 6] |= 1ull << (X[i] & 63); }
    for (int k = 0, c = 0; k <= (g.n >> 6) + 8; k++) pre0[k] = c, c += __builtin_popcountll(bits[k]);
    fill(g); lap(4); 
    for (int e : used) apply(e);
    minB(); lap(5); sv->solve(nd, M, B, mt); 
    int par = parity(mt); nB += used.size(); lap(6);
    int c = conf(P.thr); confidence = c / (2 * P.scale);
    par0 = par; 
    lap(3);
    return par;
  }
  // ---- quick re-weighting with the pair tables, remembering which fired edge shortened which pair (for the walks) ----
  alignas(64) i16 own[N][N]; i16 ownB[2][N]; const int* fired = nullptr;
  bool quickPrep(int gi, const int* F, int nf) {  // graph gi given the fired edges F of the other graph
    const Graph& g = G[gi]; int n = dn[gi]; if (n > MAXD) return false; nd = n; memcpy(X, dl[gi], 4 * n); fired = F; int nw = (g.n >> 6) + 9; memset(bits, 0, nw * 8);
    for (int i = 0; i < n; i++) bits[X[i] >> 6] |= 1ull << (X[i] & 63);
    for (int k = 0, c = 0; k < nw; k++) pre0[k] = c, c += __builtin_popcountll(bits[k]);
    fill(g); for (int i = 0; i < n; i++) memset(own[i], 0xff, 2 * ((n + 31) & ~31)), ownB[0][i] = ownB[1][i] = -1;
    const auto& em = emg[1 - gi]; const auto& tab = tabg[1 - gi];
    for (int f = 0; f < nf; f++) {
      const Ball& b = em[F[f]]; unsigned h = _mm512_test_epi64_mask(_mm512_load_si512(b.m), _mm512_loadu_si512(bits + b.w)); if (!h) continue;
      int id[64], rk[64], k = 0;
      for (; h; h &= h - 1) { int q = __builtin_ctz(h); uint64_t m = b.m[q], all = bits[b.w + q], w = m & all; int ps = pre0[b.w + q];
        for (; w && k < 64; w &= w - 1) { uint64_t low = (w & -w) - 1; id[k] = ps + __builtin_popcountll(all & low); rk[k++] = b.pre[q] + __builtin_popcountll(m & low); } }
      if (k < 2 && !b.hasB) continue;
      const i16* t = &tab[b.off]; int st = b.n + 2;
      for (int i = 0; i < k; i++) {
        const i16* r = t + rk[i] * st; int x = id[i]; i16* m = M->a[x];
        for (int j = 0; j < i; j++) { int y = id[j]; i16 v = r[rk[j]]; if (v < m[y]) m[y] = M->a[y][x] = v, own[x][y] = own[y][x] = f; }
        if (r[b.n] < B0[x]) B0[x] = r[b.n], ownB[0][x] = f; if (r[b.n + 1] < B1[x]) B1[x] = r[b.n + 1], ownB[1][x] = f;
      }
    }
    minB(); return true;
  }
  void baseW(const Graph& g, int a, int b, std::vector<int>& o) { while (a != b) { int e = g.nx[(size_t)b * g.n + a]; o.push_back(e); a ^= g.E[e].u ^ g.E[e].v; } }
  void baseWB(const Graph& g, int a, int p, std::vector<int>& o) { for (;;) { int e = g.nbp[p][a]; o.push_back(e); p ^= g.E[e].par; if (g.E[e].v < 0) return; a ^= g.E[e].u ^ g.E[e].v; } }
  void walk(int gi, int i, int j, std::vector<int>& o) {
    const Graph& g = G[gi]; int a = X[i], b = X[j]; if (own[i][j] < 0) return baseW(g, a, b, o);
    const auto& L = imp[1 - gi][fired[own[i][j]]]; int bd = 1 << 30, m = M->a[i][j]; const i16 *ra = g.row(a), *rb = g.row(b); const Short *b1 = nullptr, *b2 = nullptr; int f1 = 0, f2 = 0;
    for (auto& q : L) if (q.v >= 0) for (int s = 0; s < 2; s++) { int u = s ? q.v : q.u, v = s ? q.u : q.v, d = (u == a ? 0 : ra[u]) + q.val + (v == b ? 0 : rb[v]); if (d < bd) bd = d, b1 = &q, f1 = s; }
    if (bd > m + 4) for (auto& q : L) if (q.v >= 0) for (int s = 0; s < 2; s++) { int u = s ? q.v : q.u, v = s ? q.u : q.v, d0 = (u == a ? 0 : ra[u]) + q.val; if (d0 >= bd) continue;
      for (auto& r : L) if (r.v >= 0 && &r != &q) for (int t = 0; t < 2; t++) { int u2 = t ? r.v : r.u, v2 = t ? r.u : r.v, d = d0 + (v == u2 ? 0 : g.row(v)[u2]) + r.val + (v2 == b ? 0 : rb[v2]); if (d < bd) bd = d, b1 = &q, f1 = s, b2 = &r, f2 = t; } }
    if (!b1) return baseW(g, a, b, o);
    baseW(g, a, f1 ? b1->v : b1->u, o); o.push_back(b1->e); int at = f1 ? b1->u : b1->v; if (b2) { baseW(g, at, f2 ? b2->v : b2->u, o); o.push_back(b2->e); at = f2 ? b2->u : b2->v; } baseW(g, at, b, o);
  }
  void walkB(int gi, int i, int p, std::vector<int>& o) {
    const Graph& g = G[gi]; int a = X[i]; if (ownB[p][i] < 0) return baseWB(g, a, p, o);
    const auto& L = imp[1 - gi][fired[ownB[p][i]]]; int bd = 1 << 30; const i16* ra = g.row(a); const Short* b1 = nullptr; int f1 = 0, bp = 0;
    for (auto& q : L) { if (q.v < 0) { int d = (q.u == a ? 0 : ra[q.u]) + q.val; if ((d & 1) == p && d < bd) bd = d, b1 = &q; }
      else for (int s = 0; s < 2; s++) { int u = s ? q.v : q.u, v = s ? q.u : q.v, d = (u == a ? 0 : ra[u]) + q.val; for (int r = 0; r < 2; r++) { int z = d + g.b[r][v]; if ((z & 1) == p && z < bd) bd = z, b1 = &q, f1 = s, bp = r; } } }
    if (!b1) return baseWB(g, a, p, o);
    if (b1->v < 0) { baseW(g, a, b1->u, o); o.push_back(b1->e); return; }
    baseW(g, a, f1 ? b1->v : b1->u, o); o.push_back(b1->e); baseWB(g, f1 ? b1->u : b1->v, bp, o);
  }
  int bu = -1;
  void classWalk(int c, std::vector<int>& o) {  // best matching of graph 0 with parity c on the current matrix; edges into o
    int n = nd, nv = (n + 31) >> 5; alignas(64) i16 L[N]; if (!LR) { LR = 32000; for (int u = 0; u < G[0].n; u++) LR = std::min<int>(LR, G[0].b[0][u] + G[0].b[1][u]); } if (bu < 0) { bu = 0; for (int u = 0; u < G[0].n; u++) if (G[0].b[0][u] + G[0].b[1][u] < G[0].b[0][bu] + G[0].b[1][bu]) bu = u; }
    for (int i = 0; i < n; i++) { const __m512i bi = _mm512_set1_epi16(B1[i]), mx = _mm512_set1_epi16(32000); L[i] = B0[i]; for (int k = 0; k < nv; k++) _mm512_store_si512(M2->a[i] + 32 * k, _mm512_min_epi16(_mm512_load_si512(M->a[i] + 32 * k), _mm512_min_epi16(mx, _mm512_adds_epi16(bi, _mm512_load_si512(B1 + 32 * k))))); M2->a[i][i] = INF; }
    if (c) { for (int i = 0; i < n; i++) M2->a[i][n] = M2->a[n][i] = B1[i]; M2->a[n][n] = INF; L[n] = LR; }
    if (nz) noisy(n + c, L);
    sv->solve(n + c, M2, L, mt); o.clear(); const Graph& g = G[0];
    for (int i = 0; i < n + c; i++) { int j = mt[i];
      if (j == BND) { if (i < n) walkB(0, i, 0, o); else baseWB(g, bu, 0, o), baseWB(g, bu, 1, o); } else if (j == n) walkB(0, i, 1, o);
      else if (j > i && j < n) { if (B1[i] + B1[j] < M->a[i][j]) walkB(0, i, 1, o), walkB(0, j, 1, o); else walk(0, i, j, o); } }
  }
  void otherWalk(std::vector<int>& o) { if (nz) solveNoisy(mt); else sv->solve(nd, M, B, mt); o.clear(); for (int i = 0; i < nd; i++) { if (mt[i] == BND) walkB(1, i, B[i] & 1, o); else if (mt[i] > i) walk(1, i, mt[i], o); } }
  long nstrong = 0; int par0 = 0;
  int parity(const int* mt) { int par = 0; for (int i = 0; i < nd; i++) { if (mt[i] == BND) par ^= B[i] & 1; else if (mt[i] > i) par ^= M->a[i][mt[i]] & 1; } return par; }
  // Lower bound on the extra weight needed to flip the observable: shortest left-right walk outside the dual balls, cut off at lim.
  int conf(int lim) {
    int nv = (nd + 31) >> 5, best = lim; alignas(64) i16 ds[N]; u32 open[MV]; const __m512i zero = _mm512_setzero_si512();
    for (int k = 0; k < nv; k++) { open[k] = sv->val[k]; _mm512_store_si512(ds + 32 * k, _mm512_max_epi16(zero, _mm512_sub_epi16(_mm512_load_si512(B0 + 32 * k), _mm512_load_si512(sv->r + 32 * k)))); }
    for (;;) {
      int i = 0, d = sv->argmin(open, [&](int k) { return _mm512_load_si512(ds + 32 * k); }, i);
      if (d >= best) return best;
      open[i >> 5] &= ~(1u << (i & 31)); best = std::min(best, d + std::max(0, B1[i] - sv->r[i]));
      __m512i ri = _mm512_set1_epi16(sv->r[i]), dv = _mm512_set1_epi16(d);
      for (int k = 0; k < nv; k++) {
        __m512i l = _mm512_max_epi16(zero, _mm512_subs_epi16(_mm512_subs_epi16(_mm512_load_si512(M->a[i] + 32 * k), ri), _mm512_load_si512(sv->r + 32 * k)));
        _mm512_store_si512(ds + 32 * k, _mm512_min_epi16(_mm512_load_si512(ds + 32 * k), _mm512_adds_epi16(l, dv)));
      }
    }
  }
  // ---- slower path for the few ambiguous shots: exact re-weighting on the defects plus all touched nodes, repeated both ways ----
  std::vector<Short> sh; std::vector<int> used2; long budget = 0;  // vector operations left for strong(); set by the caller of the slow tier
  void solveWith(int gi, const std::vector<int>& other, int* mt) { prep(gi, other); sv->solve(nd, M, B, mt); }
  void prep(int gi, const std::vector<int>& other) {  // exact distances of graph gi, given that the edges `other` of the other graph fired
    const Graph& g = G[gi]; int n = dn[gi]; nd = n; memcpy(X, dl[gi], 4 * n); at.assign(g.n, -1); for (int i = 0; i < n; i++) at[X[i]] = i;
    auto id = [&](int v) { if (at[v] < 0) { if (nd >= N - 16) return -1; X[nd] = v; at[v] = nd++; } return at[v]; };
    sh.clear(); for (int e : other) for (auto q : imp[1 - gi][e]) { q.u = id(q.u); if (q.u < 0) continue; if (q.v >= 0) { q.v = id(q.v); if (q.v < 0) continue; } sh.push_back(q); }
    fill(g); int nv = (nd + 31) >> 5; auto lanes = [&](int k) { return k < nd >> 5 ? ~0u : (nd & 31) ? (1u << (nd & 31)) - 1 : 0u; };
    for (int i = 0; i < nd; i++) M->a[i][i] = 0;
    alignas(64) i16 cu[N], cv[N];  // the matrix is symmetric: columns u and v are read as rows, as they were before this link
    for (auto& q : sh) if (q.v >= 0) {
      memcpy(cu, M->a[q.u], 64 * nv); memcpy(cv, M->a[q.v], 64 * nv); const __m512i w = _mm512_set1_epi16(q.val);
      for (int s = 0; s < 2; s++) {
        const i16 *from = s ? cv : cu, *to = s ? cu : cv; int v = s ? q.u : q.v;
        for (int k = 0; k < nv; k++) for (u32 m = _mm512_mask_cmplt_epi16_mask(lanes(k), _mm512_adds_epi16(_mm512_load_si512(from + 32 * k), w), _mm512_load_si512(to + 32 * k)); m; m &= m - 1) {
          int x = 32 * k + __builtin_ctz(m), c = from[x] + q.val; i16* r = M->a[x]; const __m512i cw = _mm512_set1_epi16(c);
          for (int j = 0; j < nv; j++) _mm512_store_si512(r + 32 * j, _mm512_min_epi16(_mm512_load_si512(r + 32 * j), _mm512_adds_epi16(cw, _mm512_load_si512(M->a[v] + 32 * j))));
          putB(x, std::min(32000, c + B0[v])); putB(x, std::min(32000, c + B1[v]));
        }
      }
    }
    for (auto& q : sh) if (q.v < 0) for (int k = 0; k < nv; k++) {
      __m512i t = _mm512_min_epi16(_mm512_adds_epi16(_mm512_load_si512(M->a[q.u] + 32 * k), _mm512_set1_epi16(q.val)), _mm512_set1_epi16(32000)), b0 = _mm512_load_si512(B0 + 32 * k), b1 = _mm512_load_si512(B1 + 32 * k);
      __mmask32 odd = _mm512_test_epi16_mask(t, _mm512_set1_epi16(1)), l = lanes(k);
      _mm512_store_si512(B0 + 32 * k, _mm512_mask_min_epi16(b0, l & ~odd, b0, t)); _mm512_store_si512(B1 + 32 * k, _mm512_mask_min_epi16(b1, l & odd, b1, t));
    }
    for (int i = 0; i < nd; i++) M->a[i][i] = INF;
    budget -= (long)sh.size() * nd + (long)n * n * n / 32; minB(); next = nd; nd = n;
  }
  // Joint gap: the best explanation of each class, weight of graph 1 plus weight of graph 0 given graph 1, each class allowed its own re-weighted
  // matching of graph 1. Stops after one exact re-weighting (quick = true) when that names p0 again with a gap of `sure` or more. Fixed amount of work (three re-weightings of graph 0, two of graph 1). Call right after decode(); sets confidence.
  std::vector<int> jU, jN[2], jE[2]; bool quick = false; int joint(int* mt, int p0, float sure, float enough) {
    if (!LR) { LR = 32000; for (int u = 0; u < G[0].n; u++) LR = std::min(LR, G[0].b[0][u] + G[0].b[1][u]); }
    int best[2] = {1 << 30, 1 << 30}; jU = used; std::sort(jU.begin(), jU.end());
    prep(0, jU); sv->solve(nd, M, B, mt); { int c = conf(P.thr); quick = c >= sure * 2 * P.scale && parity(mt) == p0; if (quick) { confidence = c / (2 * P.scale); return p0; } }
    auto eval = [&](const std::vector<int>& b, bool keep) { if (!keep) prep(0, b); int cb = 0; for (int e : b) cb += G[1].E[e].val; for (int c = 0; c < 2; c++) { best[c] = std::min(best[c], solveClass(c, mt, keep) + cb); if (keep) jE[c] = used2; } };
    eval(jU, true); int first = best[0] - best[1];
    if (std::abs(first) < enough * 2 * P.scale) for (int c = 0; c < 2; c++) {
      solveWith(1, jE[c], mt); edges(1, mt); jN[c] = used2; std::sort(jN[c].begin(), jN[c].end());
      if (jN[c] != jU && !(c && jN[1] == jN[0])) eval(jN[c], false);
    }
    confidence = std::abs(best[1] - best[0]) / (2 * P.scale); return best[1] < best[0];
  }
  long pwork = 0;  // calls of path() since edges()/solveClass() began; beyond the cap the plain shortest path is used
  void path(const Graph& g, int x, int y, int dep) {
    int m = M->a[x][y];
    if (m >= g.row(X[y])[X[x]] - 1 || dep > 40 || ++pwork > 4000) { int a = X[x], b = X[y]; while (a != b) { int e = g.nx[(size_t)b * g.n + a]; used2.push_back(e); a ^= g.E[e].u ^ g.E[e].v; } return; }
    for (auto& q : sh) if (((q.u == x && q.v == y) || (q.u == y && q.v == x)) && q.val <= m + 1) { used2.push_back(q.e); return; }
    int bk = -1, bd = 1 << 30; for (int k = 0; k < next; k++) if (k != x && k != y) { int d = M->a[x][k] + M->a[k][y]; if (d < bd) bd = d, bk = k; }
    if (bk < 0) { pwork = 1 << 30; path(g, x, y, dep); return; }
    path(g, x, bk, dep + 1); path(g, bk, y, dep + 1);
  }
  void baseB(const Graph& g, int a, int p) { for (;;) { int e = g.nbp[p][a]; used2.push_back(e); p ^= g.E[e].par; if (g.E[e].v < 0) return; a ^= g.E[e].u ^ g.E[e].v; } }
  void pathB(const Graph& g, int x, int p) {  // shortest path from node x to the boundary with parity p
    int m = p ? B1[x] : B0[x];
    if (m >= g.b[p][X[x]] - 1) { baseB(g, X[x], p); return; }
    int bk = -1, bd = 1 << 30; const Short* bs = nullptr;
    for (auto& q : sh) if (q.v < 0 && (q.val & 1) == p) { int d = (q.u == x ? 0 : M->a[x][q.u]) + q.val; if (d < bd) bd = d, bk = q.u, bs = &q; }
    for (int k = 0; k < next; k++) if (k != x) { int d = M->a[x][k] + g.b[p][X[k]]; if (d < bd) bd = d, bk = k, bs = nullptr; }
    if (bk < 0) { baseB(g, X[x], p); return; }
    if (bk != x) path(g, x, bk, 0);
    if (bs) used2.push_back(bs->e); else baseB(g, X[bk], p);
  }
  void edges(int gi, const int* mt) { used2.clear(); pwork = 0; for (int i = 0; i < nd; i++) { if (mt[i] == BND) pathB(G[gi], i, B[i] & 1); else if (mt[i] > i) path(G[gi], i, mt[i], 0); } }
  // best matching of graph 0 with the observable forced to c, on the current re-weighted matrix; edges into used2
  Mat* M2 = (Mat*)aligned_alloc(64, sizeof(Mat)); int LR = 0;
  const i16* nz = nullptr;  // perturbation of the matrix entries, only for choosing the matching
  static constexpr int NW = 1024;  // nz points into a symmetric NW x NW table, on its diagonal
  void noisy(int n, i16* L) {
    const int nv = (n + 31) >> 5; const __m512i lo = _mm512_setzero_si512(), hi = _mm512_set1_epi16(32000);
    for (int i = 0; i < n; i++) { const i16* z = nz + i * NW; for (int k = 0; k < nv; k++) _mm512_store_si512(M2->a[i] + 32 * k, _mm512_max_epi16(lo, _mm512_min_epi16(hi, _mm512_adds_epi16(_mm512_load_si512(M2->a[i] + 32 * k), _mm512_loadu_si512(z + 32 * k))))); M2->a[i][i] = INF; L[i] = std::max(0, std::min<int>(32000, L[i] + z[i])); }
  }
  void solveNoisy(int* mt) { alignas(64) i16 L[N]; for (int i = 0; i < nd; i++) { L[i] = B[i]; memcpy(M2->a[i], M->a[i], 2 * nd); M2->a[i][i] = INF; } if (nz) noisy(nd, L); for (int i = 0; i < nd; i++) M2->a[i][i] = INF; sv->solve(nd, M2, L, mt); }
  int solveClass(int c, int* mt, bool walk = true) {
    int n = nd; alignas(64) i16 L[N];
    for (int i = 0; i < n; i++) { L[i] = B0[i]; for (int j = 0; j < n; j++) M2->a[i][j] = i == j ? INF : std::min<int>(M->a[i][j], std::min(32000, B1[i] + B1[j])); }
    if (c) { for (int i = 0; i < n; i++) M2->a[i][n] = M2->a[n][i] = B1[i]; M2->a[n][n] = INF; L[n] = LR; }
    if (nz) noisy(n + c, L);
    sv->solve(n + c, M2, L, mt); int cost = 0; used2.clear(); pwork = 0; const Graph& g = G[0];
    for (int i = 0; i < n + c; i++) {
      int j = mt[i];
      if (j == BND) { cost += L[i]; if (!walk) continue; if (i < n) pathB(g, i, 0); else { int bu = 0; for (int u = 0; u < g.n; u++) if (g.b[0][u] + g.b[1][u] < g.b[0][bu] + g.b[1][bu]) bu = u; baseB(g, bu, 0); baseB(g, bu, 1); } }
      else if (j == n) { cost += B1[i]; if (walk) pathB(g, i, 1); }
      else if (j > i) { cost += M2->a[i][j]; if (!walk) continue; if (B1[i] + B1[j] < M->a[i][j]) { pathB(g, i, 1); pathB(g, j, 1); } else path(g, i, j, 0); }
    }
    return cost;
  }
  int strong(int* mt, int it) {
    if (it < 10) {
      solveWith(0, used, mt); int par = parity(mt);
      for (int k = 1; k < it; k++) { edges(0, mt); used = used2; solveWith(1, used, mt); edges(1, mt); used = used2; solveWith(0, used, mt); par = parity(mt); }
      return par;
    }
    // compare the two logical classes by joint weight -log P(B) P(A|B), alternating between the graphs
    if (!LR) { LR = 32000; for (int u = 0; u < G[0].n; u++) LR = std::min(LR, G[0].b[0][u] + G[0].b[1][u]); }
    int best[2] = {1 << 30, 1 << 30}; std::vector<int> Ed[2], U0 = used, U, start[2], bestE[2]; std::vector<std::vector<int>> tried;
    auto eval = [&](const std::vector<int>& b) { solveWith(0, b, mt); int cb = 0; for (int e : b) cb += G[1].E[e].val; for (int c = 0; c < 2; c++) { int k = solveClass(c, mt) + cb; Ed[c] = used2; if (k < best[c]) best[c] = k, bestE[c] = used2; } };
    
    eval(U0); start[0] = Ed[0]; start[1] = Ed[1];
    for (int c = 0; c < 2; c++) { Ed[c] = start[c]; U = U0;
      for (int k = 10; k < it; k++) { solveWith(1, Ed[c], mt); edges(1, mt); std::vector<int> nu = used2; std::sort(nu.begin(), nu.end()); if (nu == U || budget < 0) break; U = nu; eval(U); } }
    // local search: forbid one pair of the graph-1 matching at a time
    if (std::abs(best[1] - best[0]) < P.margin && budget > 0) for (int r = 0; r < P.perturb; r++) for (int c = 0; c < 2; c++) {
      int before = best[0] + best[1]; std::vector<int> E = bestE[c]; solveWith(1, E, mt); int n = nd; std::vector<int> m0(mt, mt + n); std::vector<std::vector<int>> cand;
      for (int i = 0; i < n && budget > 0; i++) if (m0[i] == BND || m0[i] > i) {
        budget -= (long)n * n * n / 32;
        int j = m0[i]; i16 sv0; if (j == BND) sv0 = B[i], B[i] = 30000; else sv0 = M->a[i][j], M->a[i][j] = M->a[j][i] = INF;
        sv->solve(n, M, B, mt); bool ok = true;  // a graph with no other way out answers with a forbidden link (for one detection: with itself)
        for (int x = 0; x < n; x++) if (mt[x] == x || (mt[x] == BND ? B[x] : M->a[x][mt[x]]) >= 30000) ok = false;
        if (j == BND) B[i] = sv0; else M->a[i][j] = M->a[j][i] = sv0;
        if (!ok) continue;
        edges(1, mt); std::vector<int> nu = used2; std::sort(nu.begin(), nu.end()); int cb = 0; for (int e : nu) cb += G[1].E[e].val;
        if (cb < std::max(best[0], best[1]) && std::find(tried.begin(), tried.end(), nu) == tried.end()) tried.push_back(nu), cand.push_back(nu);
      }
      for (auto& u : cand) { if (budget < 0) break; eval(u); }
      if (r && best[0] + best[1] == before) break;
    }
    confidence = std::abs(best[1] - best[0]) / (2 * P.scale);
    return best[1] < best[0];
  }
};
}  // namespace efast
