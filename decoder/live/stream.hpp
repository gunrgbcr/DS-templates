// stream.hpp : decoder for any number of rounds. First matching over the whole memory in time linear in the rounds (band.hpp); then every place where
// a left-right walk is cheap (a core) becomes a window in time with its own detections, joint gap, and, if still unsure, thorough step.
// The answer is the first matching's, flipped once for every window that disagrees with it.
#pragma once
#include "band.hpp"
#include "cascade.hpp"
namespace stream {
constexpr int NS = 6;
struct Params {
  float hand = 5;      // a core: places where a left-right walk past the first matching costs less than this (nats)
  float joint = 1.8f;  // thorough step when the joint gap of the window is below this
  float sure = 4, enough = 5, near = 5;  // inside the joint gap: stop early when this sure; skip its second half above this gap; drop links that cost more than this
  float tight = 3;     // the thorough step sees only the layers where the walk costs less than this (0 = the whole core)
  int merge = 2, buf = 1;  // cores at most this many layers apart are one; layers of detections added on each side
  int sizes[NS] = {10, 16, 24, 99999, 99999, 99999};  // window models (layers)
  float dense = 3;     // more detections than this many times the mean (plus 40): first matching only, no certainty
  cascade::Sweep a{5, 3e-3f, 14, .8f}, b{8, 1e-3f, 18, .9f}; float agree = .3f; long work = 100000;
  static Params lean() { Params p; p.hand = 3.5f; p.joint = 1; return p; }
  static Params careful() { Params p; p.hand = 7; p.joint = 3; p.sure = 5; p.enough = 7; p.a = {6, 3e-3f, 20, .8f}; p.b = {9, 1e-3f, 30, .9f}; p.agree = .5f; p.work = 1000000; return p; }
};
struct Window { int model = 0, first = 0; const uint8_t* bits = nullptr; int nbytes = 0, ndet = 0; bool answer = false; float gap = 0; };  // model number, first layer in the memory, detections (layer-major), joint matching's answer and gap (nats)
// The plug-in: log-probabilities of the two classes of a window (closed in time: detections paired across its ends were taken out). false = no result.
struct Thorough {
  virtual ~Thorough() = default;
  virtual void load(int model, const std::string& file) = 0;   // once per window model
  virtual bool run(const Window& w, float lp[2]) = 0;
  virtual long capped() const { return 0; }
};
struct Sweeps : Thorough {  // frozen3's pruned sweeps
  std::vector<std::unique_ptr<cascade::Decoder>> C; const Params& P; long cap = 0; Sweeps(const Params& p) : P(p) {}
  void load(int m, const std::string& f) override { if ((int)C.size() <= m) C.resize(m + 1); C[m] = std::make_unique<cascade::Decoder>(); auto& c = *C[m]; c.H.load(f); c.setMost(); c.nbytes = (c.H.nd + 7) / 8; if (c.P.hand <= 0) c.P.hand = 12; c.P.work = P.work; c.P.a = P.a; c.P.b = P.b; c.P.agree = P.agree; c.P.back = 0; }
  bool run(const Window& w, float lp[2]) override { auto& c = *C[w.model]; long n0 = c.none; long k = c.capped; int a = c.harder(w.bits, w.answer, w.gap); cap += c.capped - k; if (c.none != n0) return false; lp[a] = 0; lp[!a] = -c.confidence; return true; }
  long capped() const override { return cap; }
};
struct Decoder {
  Params P; Model M; First F; std::unique_ptr<Thorough> T; int nbytes = 0; float confidence = 0;
  struct Piece { int n, a0, a1, kind; std::unique_ptr<fast::Decoder> J; std::vector<int> id; int nb, bulkBase; std::vector<uint8_t> bits; }; std::vector<Piece> W; int most = 1 << 30, ba = 0, bb = 0;
  // stage counters: ticks of first matching + location, windows + joint, thorough; numbers of windows
  uint64_t tick[3] = {}; long nwin = 0, nthor = 0, ngave = 0, nsplit = 0, nquick = 0, nmiss = 0; long hist[NS] = {};
  void load(const std::string& f) {
    if (!T) T = std::make_unique<Sweeps>(P);
    if (!M.load(f)) throw std::runtime_error("cannot read the model"); F.load(M); nbytes = F.nbytes; M.bulk(ba, bb); most = 0; { std::vector<double> z(M.D, 1); for (auto& e : M.E) for (auto& c : e.c) for (int d : c) if (d >= 0) z[d] *= 1 - 2 * e.p; double m = 0; for (double q : z) m += (1 - q) / 2; most = P.dense * m + 40; }
    for (int s : P.sizes) { if (s == 99999) break; if (s >= M.L) { add(0, 0, M.L); break; } add(0, 0, s); if (bb - s + 1 >= ba) add(ba, bb - s + 1, s); add(M.L - s, M.L - s, s); }
  }
  void add(int a0, int a1, int n) {
    Piece p; p.n = n; p.a0 = a0; p.a1 = a1; std::string f = M.piece(a0, n); p.J = std::make_unique<fast::Decoder>(); p.J->load(f); p.J->P.iters = 0; p.J->near = (int)lround(P.near * 2 * p.J->P.scale); p.J->P.thr = (int)lround(P.hand * 2 * p.J->P.scale); T->load(W.size(), f);
    p.id.assign(n * 2 * SL, -1); int k = 0; for (int t = 0; t < n; t++) for (int d : M.inLayer[a0 + t]) p.id[t * 2 * SL + M.side[d] * SL + M.pos[d]] = k++; p.nb = p.J->nbytes; p.bits.assign(p.nb + 64, 0); W.push_back(std::move(p));
  }
  struct Core { int a, b, m, lo, hi, w, at; }; std::vector<Core> cores;  // layers a..b, least through value, detections taken from lo..hi, piece, its first layer
  bool pick(Core& c) {  // smallest piece that holds lo-1 .. hi+1
    int lo = std::max(0, c.lo - 1), hi = std::min(M.L - 1, c.hi + 1); c.w = -1; 
    for (size_t i = 0; i < W.size() && c.w < 0; i++) { int a = std::clamp(lo - (W[i].n - (hi - lo + 1)) / 2, W[i].a0, W[i].a1); if (a <= lo && a + W[i].n > hi) c.w = i, c.at = a; }
    return c.w >= 0;
  }
  void find(int lim) {
    cores.clear(); const int n = F.nd[0]; int s = -1, e = -1, m = lim; auto put = [&] { if (s >= 0) cores.push_back({s, e, m, 0, 0, 0, 0}); };
    for (int i = 0; i < n; i++) if (F.through[i] < lim) { int l = F.X[0][i] / SL; if (s >= 0 && l - e <= P.merge) e = l, m = std::min(m, F.through[i]); else put(), s = e = l, m = F.through[i]; } put();
    // a core too long for the largest piece is cut where the cheapest walk through a layer is dearest
    const int big = W.back().n - 2; for (size_t q = 0; q < cores.size(); q++) while (cores[q].b - cores[q].a + 1 > big) {
      Core c = cores[q]; int bl = -1, bv = -1; int lo = c.a + 3, hi = c.b - 3; std::vector<int> v(c.b - c.a + 1, lim); for (int i = 0; i < n; i++) { int l = F.X[0][i] / SL; if (l >= c.a && l <= c.b) v[l - c.a] = std::min(v[l - c.a], F.through[i]); }
      for (int l = lo; l <= hi && l - c.a + 1 <= big; l++) { int z = v[l - c.a] + v[l + 1 - c.a]; if (z > bv) bv = z, bl = l; } nsplit++; Core d = c; cores[q].b = bl; d.a = bl + 1; cores.insert(cores.begin() + q + 1, d); }
    for (size_t q = 0; q < cores.size(); q++) { auto& c = cores[q]; c.lo = std::max(0, c.a - P.buf); c.hi = std::min(M.L - 1, c.b + P.buf); if (q) { int mid = (cores[q - 1].b + c.a) / 2; c.lo = std::max(c.lo, mid + 1); cores[q - 1].hi = std::min(cores[q - 1].hi, mid); } }
  }
  int gather(const Core& c, int& ndet) {  // detections of the window (whole pairs of the first matching only); returns their parity in the first matching
    Piece& p = W[c.w]; std::fill(p.bits.begin(), p.bits.end(), 0); int par = 0; ndet = 0;
    for (int g = 0; g < 2; g++) { const int* x = F.X[g]; const int* mt = F.mt[g]; int i = std::lower_bound(x, x + F.nd[g], c.at * SL) - x;
      for (; i < F.nd[g]; i++) { int l = x[i] / SL; if (l > c.hi) break; int j = mt[i], l2 = l; if (j != BND) { if (j < i) continue; l2 = x[j] / SL; if (l2 >= c.at + p.n) continue; } int mid = (l + l2) / 2; if (mid < c.lo || mid > c.hi) continue;
        if (g == 0) par ^= F.pairPar[i]; for (int q : {i, j}) if (q >= 0) { int k = p.id[(x[q] / SL - c.at) * 2 * SL + g * SL + x[q] % SL]; if (k >= 0) p.bits[k >> 3] ^= 1 << (k & 7), ndet++; } } }
    return par;
  }
  int tmp[fast::N];
  float joint(Core& c, bool& flip, Window& w) {   // gap in nats; flip = other answer than the first matching
    Piece& p = W[c.w]; hist[std::min(NS - 1, c.w / 3)]++; int n; int base = gather(c, n); bool p0 = p.J->decode(p.bits.data()); float cf = p.J->confidence; if (p.J->full) { flip = false; return 0.5f; }
    bool r = p0; if (cf < P.hand && p.J->dn[0]) { r = p.J->joint(tmp, p0, P.sure, P.enough); cf = p.J->confidence; if (p.J->quick) nquick++, cf = std::max(cf, P.joint); }
    flip = r != (bool)base; w = {c.w, c.at, p.bits.data(), p.nb, n, r, cf}; return cf;
  }
  void narrow(const Core& c, Window& w, bool flip) {  // the thorough step only sees the layers where the walk costs less than `tight`
    int lim = std::max((int)lround(P.tight * 2 * F.scale), c.m + 200), a = 1 << 30, b = -1; for (int i = 0; i < F.nd[0]; i++) { int l = F.X[0][i] / SL; if (l >= c.a && l <= c.b && F.through[i] < lim) a = std::min(a, l), b = std::max(b, l); }
    if (b < 0 || (a == c.a && b == c.b)) return; Core d = c; d.a = a; d.b = b; d.lo = std::max(c.lo, a - P.buf); d.hi = std::min(c.hi, b + P.buf); if (!pick(d)) return; int n; const bool base = gather(d, n); w = {d.w, d.at, W[d.w].bits.data(), W[d.w].nb, n, (bool)(base ^ flip), w.gap};
  }
  // --- live: rounds arrive, blocks of `step` layers are settled once `ahead` more layers are there; memory use does not depend on the length ---
  int step = 20, ahead = 7, back1 = 3;  // back1: graph 1 carries no answer, so its pairs of the last layers stay and re-weight graph 0 of the next block
  uint64_t lastBlock = 0; int cur[2][NM]; long nblock = 0, nforced = 0;
  bool live(const uint8_t* s) {
    bool out = false; double keep = 1; const int lim = (int)lround(P.hand * 2 * F.scale); int c = 0, seen = 0; F.nd[0] = F.nd[1] = 0; confidence = 0;
    for (;;) {
      uint64_t t0 = __rdtsc(); int e = std::min(M.L, c + step + ahead); if (M.L - e < step / 2) e = M.L; const bool last = e == M.L; nblock++;
      const bool ok = F.scan(s, seen, e) && F.match(c, e); seen = e; if (!ok || F.nd[0] + F.nd[1] > 40 + most * (long)(e - c) / M.L * 2) { ngave++; tick[0] += __rdtsc() - t0; return out; }
      const int g = F.locate(lim); cores.clear(); if (g < lim) find(lim);
      int q = e; if (!last) { q = c + step; for (size_t i = cores.size(); i--;) if (cores[i].a - 1 <= q && cores[i].b + 1 >= q) q = cores[i].a - 1; if (q < c + step / 3) q = c + step, nforced++; }
      // whole pairs with their middle before layer q are settled now; the detections of the others stay
      for (int i = 0; i < F.nd[0]; i++) { int j = F.mt[0][i]; if (j != BND && j < i) continue; int l = F.X[0][i] / SL, l2 = j == BND ? l : F.X[0][j] / SL; if ((l + l2) / 2 < q) out ^= F.pairPar[i]; }
      uint64_t t1 = __rdtsc(); tick[0] += t1 - t0;
      for (auto& k : cores) if (k.b < q || (k.a < q && last)) { k.hi = std::min(k.hi, q - 1); out ^= window(k, keep, t1); }
      tick[1] += __rdtsc() - t1; if (last) { lastBlock = __rdtsc() - t0; break; }
      int n2[2]; for (int g2 = 0; g2 < 2; g2++) { int n = 0; for (int i = 0; i < F.nd[g2]; i++) { int j = F.mt[g2][i], l = F.X[g2][i] / SL, l2 = j == BND ? l : F.X[g2][j] / SL; if ((l + l2) / 2 >= q - (g2 ? back1 : 0)) cur[g2][n++] = F.X[g2][i]; } n2[g2] = n; }
      c = q; for (int g2 = 0; g2 < 2; g2++) { std::copy_n(cur[g2], n2[g2], F.X[g2]); F.nd[g2] = n2[g2]; if (n2[g2]) c = std::min(c, cur[g2][0] / SL); }
    }
    confidence = std::min(P.hand, (float)std::log((1 + keep) / std::max(1e-7, 1 - keep))); return out;
  }
  bool window(Core& c, double& keep, uint64_t& t1) {  // settles one core; true = flip the answer
    if (!pick(c)) { c.lo = std::max(c.lo, c.a); c.hi = std::min(c.hi, c.b); if (!pick(c)) { nmiss++; keep *= std::tanh(c.m / (4 * F.scale)); return false; } }
    nwin++; bool flip; Window w; float cf = joint(c, flip, w);
    if (cf < P.joint && w.bits) { uint64_t t2 = __rdtsc(); tick[1] += t2 - t1; nthor++; float lp[2]; const bool other = flip; if (P.tight > 0) narrow(c, w, other); if (T->run(w, lp)) { bool a = lp[1] > lp[0]; flip = other ^ (a != w.answer); cf = std::fabs(lp[1] - lp[0]); } else cf = std::min(cf, 1.f); t1 = __rdtsc(); tick[2] += t1 - t2; }
    keep *= std::tanh(cf / 2); return flip;
  }
  bool decode(const uint8_t* s) {
    uint64_t t0 = __rdtsc(); int lim = (int)lround(P.hand * 2 * F.scale); confidence = 0;
    if (!F.decode(s)) { ngave++; tick[0] += __rdtsc() - t0; return F.par; }
    int g = F.locate(lim); if (F.nd[0] + F.nd[1] > most) { confidence = std::min(0.5f, g / (2 * (float)F.scale)); ngave++; tick[0] += __rdtsc() - t0; return F.par; }
    confidence = g / (2 * (float)F.scale); if (g >= lim) { tick[0] += __rdtsc() - t0; return F.par; }
    find(lim); uint64_t t1 = __rdtsc(); tick[0] += t1 - t0; bool out = F.par; double keep = 1;  // keep = product of (1 - 2 P(window wrong))
    for (auto& c : cores) out ^= window(c, keep, t1);
    tick[1] += __rdtsc() - t1; confidence = std::min(P.hand, (float)std::log((1 + keep) / std::max(1e-7, 1 - keep))); return out;
  }
};
}
