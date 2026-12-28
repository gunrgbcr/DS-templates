// ens.hpp : a few cheap correlated matchings per class, pieced together, scored with the true mechanism probabilities,
// plus the closed-form weight of all short cycles (length 3 and 4) around the best explanation of each class.
#pragma once
#include "efast.hpp"
#include <array>
#include <functional>
#include <set>
namespace ens {
constexpr int MX = 1400;  // items in one explanation; beyond this the caller keeps its earlier answer
struct Expl { int n = 0, par = 0; double s = -1e9; int it[MX]; };
struct Ens {
  int n1 = 0, nI = 0, nn = 0; int maxlen = 5;  // items: edge e of graph 1 -> e, edge e of graph 0 -> n1 + e
  std::vector<uint64_t> ball; int bw = 0; bool local = true;
  std::vector<float> solo, w, base, lb; std::vector<int> lp, lp0;  // w: odds of adding an item now; lp: the item it would mostly pair with
  std::vector<std::array<int, 2>> dt; std::vector<uint8_t> par, mk; std::vector<int> ps, pi, pos, down, stamp; std::vector<float> pq; int tick = 0;
  std::vector<int> cs; std::vector<uint16_t> ca, cb, cc, ce;
  efast::Decoder* F = nullptr; Expl best[2], cur, tmp; std::vector<int> U0, V[2], U, W; bool overflow = false; uint64_t tk[8] = {};
  std::vector<efast::i16> noise;
  void load(const std::string& f, efast::Decoder& Fd) {
    F = &Fd; auto& G = Fd.G; n1 = G[1].E.size(); nI = n1 + G[0].E.size(); solo.assign(nI + 1, 0); dt.resize(nI); par.assign(nI, 0); mk.assign(nI, 0); pos.assign(nI, 0); std::map<std::array<int, 4>, int> id;
    std::vector<double> so(nI, 0); std::map<std::pair<int, int>, double> pp;
    for (int g = 0; g < 2; g++) for (size_t e = 0; e < G[g].E.size(); e++) { auto& E = G[g].E[e]; int k = g ? e : n1 + e, a = E.u, b = E.v; dt[k] = {G[g].glob[a], b < 0 ? -1 : G[g].glob[b]}; par[k] = E.par; nn = std::max(nn, std::max(dt[k][0], dt[k][1]) + 1); if (b >= 0 && a > b) std::swap(a, b); id[{g, a, b, E.par}] = k; }
    std::ifstream in(f); std::string line;
    while (std::getline(in, line)) if (line.compare(0, 6, "error(") == 0) {
      double p = atof(line.c_str() + 6); std::istringstream is(line.substr(line.find(')') + 1)); std::string t; int d[2] = {-1, -1}, k = 0, pa = 0; std::vector<int> it;
      auto push = [&] { if (!k) { pa = 0; return; } int g = Fd.side[d[0]], a = Fd.loc[d[0]], b = k > 1 ? Fd.loc[d[1]] : -1; if (b >= 0 && a > b) std::swap(a, b); auto q = id.find({g, a, b, pa}); if (q != id.end()) it.push_back(q->second); k = pa = 0; d[0] = d[1] = -1; };
      while (is >> t) { if (t == "^") push(); else if (t[0] == 'L') pa ^= 1; else if (k < 2) d[k++] = atoi(t.c_str() + 1); } push();
      if (it.size() == 2 && (it[0] < n1) != (it[1] < n1)) { if (it[0] > it[1]) std::swap(it[0], it[1]); double& q = pp[{it[0], it[1]}]; q = Fd.comb(q, p); } else for (int x : it) so[x] = Fd.comb(so[x], p);
    }
    std::vector<std::vector<std::pair<int, float>>> pr(nI); for (auto& [k, p] : pp) { float q = p / (1 - p); pr[k.first].push_back({k.second, q}); pr[k.second].push_back({k.first, q}); }
    ps.push_back(0); for (int i = 0; i < nI; i++) { double p = std::max(so[i], 1e-9); solo[i] = p / (1 - p); for (auto& [x, q] : pr[i]) pi.push_back(x), pq.push_back(q); ps.push_back(pi.size()); }
    bw = (nn + 511) / 512 * 8; if (bw > 256) local = false; ball.assign((size_t)nn * bw, 0);
    { std::vector<std::vector<int>> nb(nn); for (int i = 0; i < nI; i++) for (int a : dt[i]) if (a >= 0) { for (int b : dt[i]) if (b >= 0) nb[a].push_back(b); for (int k = ps[i]; k < ps[i + 1]; k++) for (int b : dt[pi[k]]) if (b >= 0) nb[a].push_back(b); }
      for (int a = 0; a < nn; a++) { std::sort(nb[a].begin(), nb[a].end()); nb[a].erase(std::unique(nb[a].begin(), nb[a].end()), nb[a].end()); } for (int a = 0; a < nn; a++) { auto set = [&](int b) { ball[(size_t)a * bw + (b >> 6)] |= 1ull << (b & 63); }; set(a); for (int b : nb[a]) { set(b); if (hops > 1) for (int c : nb[b]) set(c); } } }
    solo[nI] = 1; w = solo; down.assign(nn, 0); stamp.assign(nn, 0); cycles();
    uint64_t z = 88172645463325252ull; auto u = [&] { z ^= z << 13; z ^= z >> 7; z ^= z << 17; return (z >> 11) * 0x1p-53; }; constexpr int W = efast::Decoder::NW; noise.resize(4 * W * W); for (int t = 0; t < 4; t++) for (int i = 0; i < W; i++) for (int j = 0; j <= i; j++) noise[(t * W + i) * W + j] = noise[(t * W + j) * W + i] = 2 * (efast::i16)lround(100 * sig * sqrt(-2 * log(u() + 1e-12)) * cos(6.283185 * u()));
  }
  const efast::i16* draw() { constexpr int W = efast::Decoder::NW; rnd = rnd * 1664525u + 1013904223u; int t = rnd >> 30, o = (rnd >> 12) % (W - efast::N); return &noise[(size_t)(t * W + o) * W + o]; }
  void cycles() {
    std::vector<std::vector<int>> inc(nn + 2); auto nd = [&](int e, int k) { int x = dt[e][k]; return x < 0 ? nn + (e < n1) : x; };
    for (int e = 0; e < nI; e++) for (int k = 0; k < 2; k++) inc[nd(e, k)].push_back(e);
    std::set<std::array<int, 5>> all; std::array<int, 5> c; std::vector<std::vector<std::array<int, 4>>> at(nI);
    for (int e = 0; e < nI; e++) { int a = nd(e, 0), b = nd(e, 1); int path[5], vis[6];
      std::function<void(int, int, int)> go = [&](int x, int k, int p) { for (int f : inc[x]) if (f > e) { bool rep = false; for (int i = 0; i < k; i++) rep |= path[i] == f; if (rep) continue; int y = nd(f, 0) ^ nd(f, 1) ^ x; path[k] = f; 
        if (y == b) { if (k && !(p ^ par[f])) { c.fill(nI); c[0] = e; for (int i = 0; i <= k; i++) c[i + 1] = path[i]; std::sort(c.begin(), c.end()); all.insert(c); } continue; }
        if (y == a || k + 2 >= maxlen) continue; for (int i = 0; i < k; i++) rep |= vis[i] == y; if (rep) continue; vis[k] = y; go(y, k + 1, p ^ par[f]); } };
      go(a, 0, par[e]); }
    for (auto& c : all) for (int i = 0; i < 5; i++) if (c[i] < nI) { std::array<int, 4> o; int m = 0; for (int j = 0; j < 5; j++) if (j != i) o[m++] = c[j]; at[c[i]].push_back(o); }
    cs.assign(1, 0); for (int e = 0; e < nI; e++) { while (at[e].size() & 15) at[e].push_back({nI + 1, nI + 1, nI + 1, nI + 1}); for (auto& o : at[e]) ca.push_back(o[0]), cb.push_back(o[1]), cc.push_back(o[2]), ce.push_back(o[3]); cs.push_back(ca.size()); }
    solo.push_back(0); fprintf(stderr, "cycles %zu, lanes %zu, items %d\n", all.size(), ca.size(), nI); w = base = lb = solo; inA.assign(nI, 0); lp.assign(nI + 2, -1); lp0 = lp; 
  }
  // ---- score: log of the summed odds of all covers of the items by single and paired mechanisms; keeps the removal ratios if asked ----
  double rr[MX]; int nd[MX], up[MX]; float uq[MX]; double Z[MX], Z0[MX], Dn[MX], D0[MX], sb[MX]; struct Lk { int a, b; float q; }; std::vector<Lk> lk, adj;  // adj: once a is taken out, the removal ratio of its partner b becomes q 
  double rec(const int* it, const int* C, int m, uint32_t used, int at, const Lk* L, int nl, int& st) {
    while (at < m && used >> at & 1) at++; if (at >= m) return 1; used |= 1u << at; double z = solo[it[C[at]]] * rec(it, C, m, used, at + 1, L, nl, st);
    if (++st < 1000) for (int i = 0; i < nl; i++) { int o = L[i].a == at ? L[i].b : L[i].b == at ? L[i].a : -1; if (o >= 0 && !(used >> o & 1)) z += L[i].q * rec(it, C, m, used | 1u << o, at + 1, L, nl, st); } return z;
  }
  double score(const int* it, int n, bool ratios) {
    for (int i = 0; i < n; i++) pos[it[i]] = i + 1, up[i] = -2; double L = 0; int order[MX], C[MX]; if (ratios) adj.clear();
    for (int s = 0; s < n; s++) if (up[s] == -2) {
      int m = 0; C[m++] = s; up[s] = -1; uq[s] = 0; bool loop = false;
      for (int h = 0; h < m; h++) { int v = C[h], x = it[v]; for (int k = ps[x]; k < ps[x + 1]; k++) { int j = pos[pi[k]] - 1; if (j < 0 || j == up[v]) continue; if (up[j] == -2) up[j] = v, uq[j] = pq[k], C[m++] = j; else loop = true; } }
      if (m == 1) { double z = solo[it[s]]; L += log(z); if (ratios) rr[s] = 1 / z; continue; }
      if (loop && m <= 20) {
        for (int i = 0; i < m; i++) order[C[i]] = i; lk.clear(); for (int i = 0; i < m; i++) { int x = it[C[i]]; for (int k = ps[x]; k < ps[x + 1]; k++) { int j = pos[pi[k]] - 1; if (j >= 0 && order[j] > i) lk.push_back({i, order[j], pq[k]}); } }
        int st = 0; double z = rec(it, C, m, 0, 0, lk.data(), lk.size(), st); L += log(z); if (ratios) for (int i = 0; i < m; i++) { st = 0; rr[C[i]] = rec(it, C, m, 1u << i, 0, lk.data(), lk.size(), st) / z; }
        if (ratios) for (auto& l : lk) { st = 0; double b = rec(it, C, m, 1u << l.a | 1u << l.b, 0, lk.data(), lk.size(), st) / z; adj.push_back({C[l.a], C[l.b], (float)(b / rr[C[l.a]])}); adj.push_back({C[l.b], C[l.a], (float)(b / rr[C[l.b]])}); } continue; }
      for (int i = 0; i < m; i++) Z0[C[i]] = 1, sb[C[i]] = solo[it[C[i]]];
      double lz = 0; for (int i = m; i--;) { int v = C[i], p = up[v]; Z[v] = Z0[v] * sb[v]; double c = 1 / Z[v]; lz -= log(c); Z0[v] *= c; Z[v] = 1; if (p >= 0) sb[p] += uq[v] * Z0[v]; }  // every subtree scaled to 1
      L += lz;
      if (ratios) for (int i = 0; i < m; i++) { int v = C[i], p = up[v]; if (p < 0) Dn[v] = 1, D0[v] = 0; else { double e = uq[p] * D0[p], r = (sb[p] - uq[v] * Z0[v]) * Dn[p] + e, sc = Z0[p]; Dn[v] = std::max(0., r) * sc; D0[v] = Dn[p] * sc; } rr[v] = Z0[v] * Dn[v]; if (p >= 0) { adj.push_back({p, v, (float)Z0[v]}); adj.push_back({v, p, (float)(D0[v] / std::max(Dn[v], 1e-300))}); } }
    }
    for (int i = 0; i < n; i++) pos[it[i]] = 0; return L;
  }
  // the parts of two explanations near their differences: everything else counts the same in both
  uint64_t near[256]; int hops = getenv("HOPS") ? atoi(getenv("HOPS")) : 2; bool reuse = !getenv("NOREUSE");
  void reduce(const Expl& A, const Expl& B, Expl& a, Expl& b) {
    split0(A, B); memset(near, 0, 8 * bw); for (int i = 0; i < nD; i++) for (int d : dt[D[i]]) if (d >= 0) { const uint64_t* q = &ball[(size_t)d * bw]; for (int k = 0; k < bw; k++) near[k] |= q[k]; }
    auto sub = [&](const Expl& S, Expl& o) { o.n = 0; o.par = S.par; o.s = S.s; for (int i = 0; i < S.n; i++) { int x = S.it[i]; bool t = false; for (int d : dt[x]) if (d >= 0) t |= near[d >> 6] >> (d & 63) & 1; if (t) o.it[o.n++] = x; } }; sub(A, a); sub(B, b);
  }
  void split0(const Expl& A, const Expl& B) { int m = 0; for (int i = 0; i < B.n; i++) mk[B.it[i]] = 1; for (int i = 0; i < A.n; i++) { int x = A.it[i]; if (mk[x]) mk[x] = 0; else D[m++] = x; } for (int i = 0; i < B.n; i++) { int x = B.it[i]; if (mk[x]) D[m++] = x, mk[x] = 0; } nD = m; }
  // ---- short cycles around an explanation ----
  std::vector<Lk> two; double Zs[MX];
  double entropy(const Expl& S) {
    score(S.it, S.n, true); for (int i = 0; i < S.n; i++) mk[S.it[i]] = 1;
    for (int i = 0; i < S.n; i++) { int x = S.it[i]; float r = rr[i]; for (int k = ps[x]; k < ps[x + 1]; k++) if (!mk[pi[k]]) { int f = pi[k]; float c = pq[k] * r; if (w[f] == solo[f] || c > lb[f]) lb[f] = c, lp[f] = x; w[f] += c; } }
    for (int i = 0; i < S.n; i++) w[S.it[i]] = -(float)rr[i], pos[S.it[i]] = i + 1;
    for (int i = 0; i < S.n; i++) { int x = S.it[i]; for (int k = ps[x]; k < ps[x + 1]; k++) base[pi[k]] = w[pi[k]], lp0[pi[k]] = lp[pi[k]]; }
    std::sort(adj.begin(), adj.end(), [](const Lk& a, const Lk& b) { return a.a < b.a; }); adj.push_back({1 << 30, 0, 0}); const Lk* aj = adj.data();
    two.clear(); double H = 1; double lg = 0; const float* W = w.data();
    for (int i = 0; i < S.n; i++) { int e = S.it[i]; float extra = 0; __m512 a = _mm512_setzero_ps(), we = _mm512_set1_ps((float)rr[i]); const Lk* a0 = aj;
      for (; aj->a == i; aj++) { int x = S.it[aj->b]; float dl = aj->q - (float)rr[aj->b]; for (int k = ps[x]; k < ps[x + 1]; k++) if (!mk[pi[k]]) { int f = pi[k]; w[f] += pq[k] * dl; if (pq[k] * aj->q > .5f * w[f]) lp[f] = x; } }
      for (int k = cs[e]; k < cs[e + 1]; k += 16) {
        auto g = [&](const std::vector<uint16_t>& v) { return _mm512_i32gather_ps(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)&v[k])), W, 4); };
        __m512 x = g(ca), y = g(cb), z = g(cc), q = _mm512_mul_ps(_mm512_mul_ps(we, x), _mm512_mul_ps(y, z)); if (maxlen > 4) { __m512 u = g(ce); q = _mm512_mul_ps(q, u); z = _mm512_or_ps(z, u); } __mmask16 ng = _mm512_movepi32_mask(_mm512_castps_si512(_mm512_or_ps(_mm512_or_ps(x, y), z)));
        q = _mm512_abs_ps(q); unsigned hv = _mm512_cmp_ps_mask(q, _mm512_set1_ps(3e-3f), _CMP_GT_OQ);
        a = _mm512_mask_add_ps(a, (__mmask16) ~(ng | hv), a, q);
        if (hv) { alignas(64) float Q[16]; _mm512_store_ps(Q, q);
          for (unsigned m = hv; m; m &= m - 1) { int t = __builtin_ctz(m), o[4], c = 0, fr[4], nf = 0; bool first = true;
            for (int id : {(int)ca[k + t], (int)cb[k + t], (int)cc[k + t], (int)ce[k + t]}) if (id < nI) { if (pos[id]) { if (pos[id] - 1 < i) first = false; o[c++] = pos[id] - 1; } else fr[nf++] = id; }
            float v = Q[t]; for (int x = 0; x < nf; x++) for (int y = 0; y < x; y++) if (lp[fr[x]] == lp[fr[y]]) { float l1 = w[fr[x]] - solo[fr[x]], l2 = w[fr[y]] - solo[fr[y]]; if (l1 > 0 && l2 > 0) v *= std::max(0.f, 1 - l1 * l2 / (w[fr[x]] * w[fr[y]])); }
            if (!c) extra += v; else if (first) two.push_back({i, c > 1 ? o[0] | o[1] << 16 : o[0], v}); } }
      }
      for (const Lk* q = a0; q != aj; q++) { int x = S.it[q->b]; for (int k = ps[x]; k < ps[x + 1]; k++) if (!mk[pi[k]]) w[pi[k]] = base[pi[k]], lp[pi[k]] = lp0[pi[k]]; }
      Zs[i] = 1 + extra + _mm512_reduce_add_ps(a); H *= Zs[i]; if (H > 1e200) lg += log(H), H = 1;
    }
    for (auto& t : two) { int p = t.b & 0xffff, r = t.b >> 16; double d = Zs[t.a] * Zs[p] * (r ? Zs[r] : 1), x = 1 + t.q / d; Zs[t.a] *= x; Zs[p] *= x; if (r) Zs[r] *= x; H *= x; if (H > 1e200) lg += log(H), H = 1; }
    for (int i = 0; i < S.n; i++) { int x = S.it[i]; for (int k = ps[x]; k < ps[x + 1]; k++) w[pi[k]] = solo[pi[k]], lp[pi[k]] = -1; w[x] = solo[x]; mk[x] = 0; pos[x] = 0; }
    return lg + log(H);
  }
  // ---- pool ----
  bool make(const std::vector<int>& A, const std::vector<int>& B, Expl& o) {  // edges of graph 1, edges of graph 0, repeated ones cancel
    if (A.size() + B.size() > (size_t)MX) return false; for (int e : A) mk[e] ^= 1; for (int e : B) mk[n1 + e] ^= 1; o.n = o.par = 0;
    auto take = [&](int x) { if (mk[x]) mk[x] = 0, o.it[o.n++] = x, o.par ^= par[x]; }; for (int e : A) take(e); for (int e : B) take(n1 + e); return true;
  }
  int D[2 * MX], uf[2 * MX], pc[2 * MX]; int fd(int x) { while (uf[x] != x) x = uf[x] = uf[uf[x]]; return x; }
  int split(const Expl& A, const Expl& B) {  // connected pieces of the difference; returns their number, D/pc hold items and piece ids
    int m = 0; for (int i = 0; i < B.n; i++) mk[B.it[i]] = 1; for (int i = 0; i < A.n; i++) { int x = A.it[i]; if (mk[x]) mk[x] = 0; else D[m++] = x; } for (int i = 0; i < B.n; i++) { int x = B.it[i]; if (mk[x]) D[m++] = x, mk[x] = 0; }
    nD = m; tick++; for (int i = 0; i < m; i++) uf[i] = i, pos[D[i]] = i + 1;
    for (int i = 0; i < m; i++) { for (int d : dt[D[i]]) if (d >= 0) { if (stamp[d] != tick) stamp[d] = tick, down[d] = i; else uf[fd(i)] = fd(down[d]); } if (D[i] < n1) for (int k = ps[D[i]]; k < ps[D[i] + 1]; k++) if (pos[pi[k]]) uf[fd(i)] = fd(pos[pi[k]] - 1); }
    int c = 0; for (int i = 0; i < m; i++) pos[D[i]] = 0; for (int i = 0; i < m; i++) if (fd(i) == i) pc[i] = c++; for (int i = m; i--;) if (uf[i] != i) pc[i] = -1; for (int i = 0; i < m; i++) if (pc[i] < 0) pc[i] = pc[fd(i)]; return c;
  }
  int nD = 0;
  // log odds change of `A` when the marked pieces are swapped; inA must hold A. o receives the new explanation only through apply().
  std::vector<uint8_t> inA; std::vector<int> bq, l0, l1;
  double delta(int piece, bool odd, const uint8_t* oddp) {
    bq.clear(); auto on = [&](int i) { return odd ? (bool)oddp[pc[i]] : pc[i] == piece; };
    for (int i = 0; i < nD; i++) if (on(i)) inA[D[i]] |= 6, bq.push_back(D[i]);   // 1 in A, 2 swapped, 4 visited
    for (size_t h = 0; h < bq.size(); h++) { int x = bq[h]; for (int k = ps[x]; k < ps[x + 1]; k++) { int y = pi[k]; if (inA[y] == 1) inA[y] = 5, bq.push_back(y); } }
    l0.clear(); l1.clear(); for (int x : bq) { int f = inA[x]; if (f & 1) l0.push_back(x); if (((f >> 1) ^ f) & 1) l1.push_back(x); inA[x] &= 1; }
    if (l0.size() > (size_t)MX || l1.size() > (size_t)MX) return -1e9; return score(l1.data(), l1.size(), false) - score(l0.data(), l0.size(), false);
  }
  void apply(Expl& A, int piece, bool odd, const uint8_t* oddp, double dl) {
    int m = 0; for (int i = 0; i < nD; i++) if (odd ? oddp[pc[i]] : pc[i] == piece) { int x = D[i]; A.par ^= par[x]; inA[x] ^= 1; if (!inA[x]) mk[x] = 1, m++; }
    if (m) { int n = 0; for (int i = 0; i < A.n; i++) { int x = A.it[i]; if (mk[x]) mk[x] = 0; else A.it[n++] = x; } A.n = n; }
    for (int i = 0; i < nD; i++) if ((odd ? oddp[pc[i]] : pc[i] == piece) && inA[D[i]] && A.n < MX) A.it[A.n++] = D[i]; A.s += dl;
  }
  static void copy(Expl& a, const Expl& b) { a.n = b.n; a.par = b.par; a.s = b.s; memcpy(a.it, b.it, 4 * b.n); }
  struct Cyc { uint64_t h; int n; int it[48]; }; std::vector<Cyc> mem; int maxCyc = 30;  // longer cycles seen on the way, tried again around the final explanations
  void remember(int piece) {
    int n = 0, a = 0; uint64_t h = 0; Cyc c; for (int i = 0; i < nD; i++) if (piece < 0 || pc[i] == piece) { if (n == 48) return; c.it[n++] = D[i]; a += D[i] < n1; uint64_t x = (D[i] + 1) * 0x9E3779B97F4A7C15ull; h += x ^ x >> 29; }
    if (n <= maxlen && (a == 0 || a == n)) return; for (auto& q : mem) if (q.h == h) return; if ((int)mem.size() >= maxCyc) return; c.h = h; c.n = n; mem.push_back(c);
  }
  double longer(const Expl& S, bool full = false) {  // call right after entropy(S): Zs holds the local sums
    for (int i = 0; i < S.n; i++) inA[S.it[i]] = 1; struct Ex { double w; int id; }; Ex L[64]; int m = 0; for (size_t j = 0; j < mem.size(); j++) { nD = mem[j].n; for (int i = 0; i < nD; i++) D[i] = mem[j].it[i], pc[i] = 0; double d = delta(0, false, nullptr); if (d > -6) L[m++] = {exp(std::min(5., d)), (int)j}; }
    for (int i = 0; i < S.n; i++) inA[S.it[i]] = 0;
    std::sort(L, L + m, [](const Ex& a, const Ex& b) { return a.w > b.w; }); double H = 0, x[64];
    if (full) { for (int t = 0; t < m && t < climb; t++) { if (reuse && known[L[t].id] < 90) { L[t].w = exp(known[L[t].id]); continue; } move(S, L[t].id, 0); reduce(S, alt, r0, r1); L[t].w *= exp(ew * (entropy(r1) - entropy(r0))); } std::sort(L, L + m, [](const Ex& a, const Ex& b) { return a.w > b.w; }); }

    for (int i = 0; i < m; i++) { double w = L[i].w; const Cyc& a = mem[L[i].id]; for (int j = 0; j < i; j++) { const Cyc& b = mem[L[j].id]; bool ov = false; for (int p = 0; p < a.n && !ov; p++) for (int q = 0; q < b.n; q++) if (a.it[p] == b.it[q]) { ov = true; break; } if (ov) w /= x[j]; } x[i] = 1 + w; H += log(x[i]); }
    return H;
  }
  void improve(int k, const Expl& S) {
    Expl& A = best[k]; int c = split(A, S); if (!c || A.n + nD >= MX) return; uint8_t pp[2 * MX]; memset(pp, 0, c); for (int i = 0; i < nD; i++) pp[pc[i]] ^= par[D[i]]; int odd = 0; for (int p = 0; p < c; p++) odd += pp[p];
    for (int i = 0; i < A.n; i++) inA[A.it[i]] = 1;
    if (odd && ((odd & 1) || odd == 2)) { double d = delta(0, true, pp); if (odd & 1) { if (A.s + d > best[!k].s) { for (int i = 0; i < A.n; i++) inA[A.it[i]] = 0; copy(best[!k], A); for (int i = 0; i < A.n; i++) inA[A.it[i]] = 1; Expl& B = best[!k]; apply(B, 0, true, pp, d); for (int i = 0; i < B.n; i++) inA[B.it[i]] = 0; for (int i = 0; i < nD; i++) inA[D[i]] = 0; for (int i = 0; i < A.n; i++) inA[A.it[i]] = 1; } } else if (d > 0) apply(A, 0, true, pp, d); }
    for (int p = 0; p < c; p++) if (!pp[p]) { double d = delta(p, false, pp); if (d > -6) remember(p); if (d > 0) apply(A, p, false, pp, d); }
    for (int i = 0; i < A.n; i++) inA[A.it[i]] = 0; for (int i = 0; i < nD; i++) inA[D[i]] = 0;
  }
  std::vector<uint64_t> seen; long ndup = 0;
  void add(const std::vector<int>& A, const std::vector<int>& B) {
    if (!make(A, B, cur)) { overflow = true; return; } uint64_t h = 0; for (int i = 0; i < cur.n; i++) { uint64_t x = (cur.it[i] + 1) * 0x9E3779B97F4A7C15ull; h += x ^ x >> 29; } for (uint64_t q : seen) if (q == h) { ndup++; return; } seen.push_back(h); int c = cur.par; if (best[c].s < -1e8) cur.s = score(cur.it, cur.n, false), copy(best[c], cur); for (int k = 0; k < 2; k++) if (best[k].s > -1e8) improve(k, cur);
  }
#ifdef PROF
  void lap(int i) { static uint64_t t0 = 0; uint64_t t = __rdtsc(); tk[i] += t - t0; t0 = t; }
#else
  void lap(int) {}
#endif
  float g = 0, e = 0, lw = .65f, ew = .8f; long ncalls = 0; int members = 28; float sig = 1;
  // log odds of class 1 against class 0; call right after F->decode(). Returns false when the shot is too large for it.
  bool run(double& out) {
    ncalls++; mem.clear(); seen.clear(); rnd = 12345; lap(7); best[0].s = best[1].s = -1e9; overflow = false; U0 = F->used; F->nz = nullptr; if (!F->quickPrep(0, U0.data(), U0.size())) return false; lap(0);
    for (int k = 0; k < 2; k++) F->classWalk(k, V[k]); lap(1); for (int k = 0; k < 2; k++) add(U0, V[k]); lap(2);
    for (int k = 0; k < 2; k++) { if (!F->quickPrep(1, V[k].data(), V[k].size())) return false; lap(0); F->otherWalk(U); lap(1); if (U == U0) continue; round(U, one & 1 ? k : -1); }
    if (!value(!members)) return false;
    for (int m = 0, st = 0; m < members && std::fabs(g + e) < stop[st]; st = std::min(st + 1, 3)) {
      for (int to = std::min(members, m ? 2 * m : first); m < to; m++) {
        const Expl& b = best[m & 1]; W.clear(); for (int i = 0; i < b.n; i++) if (b.it[i] >= n1) W.push_back(b.it[i] - n1); if (!F->quickPrep(1, W.data(), W.size())) return false; F->nz = draw(); F->otherWalk(U); lap(1);
        F->nz = draw(); round(U, one & 2 ? m & 1 : -1); F->nz = nullptr; used++; }
      if (!value(m >= members)) return false; }
    out = g + e; return true;
  }
  Expl r0, r1, fb[2], alt; int climb = 6; long nclimb = 0;
  double move(const Expl& S, int j, bool sc) {
    copy(alt, S); nD = mem[j].n; for (int i = 0; i < nD; i++) D[i] = mem[j].it[i], pc[i] = 0; for (int i = 0; i < alt.n; i++) inA[alt.it[i]] = 1; double d = sc ? delta(0, false, nullptr) : 0; if (alt.n + nD < MX) apply(alt, 0, false, nullptr, d);
    for (int i = 0; i < alt.n; i++) inA[alt.it[i]] = 0; for (int i = 0; i < nD; i++) inA[D[i]] = 0; return d;
  }
  double known[64];  // log ratio, local sums included, of swapping remembered cycle i in the explanation left by rise()
  void rise(Expl& S) {  // every local sum misses something: the explanation with the largest one is the best starting point
    struct Ex { double d; int id; }; Ex L[64]; int m = 0; for (int i = 0; i < S.n; i++) inA[S.it[i]] = 1;
    auto put = [&](int j) { nD = mem[j].n; for (int i = 0; i < nD; i++) D[i] = mem[j].it[i], pc[i] = 0; };
    for (size_t j = 0; j < mem.size(); j++) { put(j); double d = delta(0, false, nullptr); if (d > -3) L[m++] = {d, (int)j}; } for (int i = 0; i < S.n; i++) inA[S.it[i]] = 0;
    for (int i = 0; i < 64; i++) known[i] = 99; std::sort(L, L + m, [](const Ex& a, const Ex& b) { return a.d > b.d; });
    for (int t = 0; t < m && t < climb; t++) { double d = move(S, L[t].id, 1);
      reduce(S, alt, r0, r1); double q = d + ew * (entropy(r1) - entropy(r0)); if (q > 0) { copy(S, alt), nclimb++; for (int i = 0; i < 64; i++) known[i] = 99; known[L[t].id] = -q; } else known[L[t].id] = q; }
  }
  bool value(bool last = false) {
    if (climb && last && local && !(best[0].s < -1e8 || best[1].s < -1e8 || overflow)) { double lg[2]; for (int k = 0; k < 2; k++) copy(fb[k], best[k]), rise(fb[k]), lg[k] = maxCyc ? longer(fb[k], true) : 0; g = fb[1].s - fb[0].s; reduce(fb[0], fb[1], r0, r1); e = ew * (entropy(r1) - entropy(r0)); e += lw * (lg[1] - lg[0]); lap(3); return true; }
    if (overflow || best[0].s < -1e8 || best[1].s < -1e8) return false; g = best[1].s - best[0].s; const Expl *a = &best[0], *b = &best[1]; if (local) reduce(*a, *b, r0, r1), a = &r0, b = &r1;
    e = ew * (entropy(*b) - entropy(*a)); if (maxCyc) e += lw * (longer(best[1]) - longer(best[0])); lap(3); return true; }
  uint32_t rnd = 1; int first = 4; float stop[4] = {2.5f, 2, 1.5f, 1.2f}; long used = 0;
  int one = 0; void round(const std::vector<int>& u, int only) { if (!F->quickPrep(0, u.data(), u.size())) { overflow = true; return; } lap(0); for (int c = 0; c < 2; c++) if (only < 0 || c == only) F->classWalk(c, V2[c]); lap(1); for (int c = 0; c < 2; c++) if (only < 0 || c == only) add(u, V2[c]); lap(2); }
  std::vector<int> V2[2];
};
}
