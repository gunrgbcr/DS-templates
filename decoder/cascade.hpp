// cascade.hpp : fast two-graph matching for every shot, pruned probability sweep (hard.hpp) for the ambiguous few.
#pragma once
#include "fast.hpp"
#include "hard.hpp"
namespace cascade {
struct Sweep { float delta, eps; int K; };
struct Params {
  float hand = 0;       // look closer when the gap (nats) of the first matching is below this; 0 = set from the model: 6 for small ones, 8 from 600 detectors up
  float hand2 = 4.5;              // sweep when the gap on fully re-weighted distances is below this, or when that answer differs
  float hand3 = 0;                // when both answers agree, still one sweep below this gap (its verdict is taken if it agrees or lost a class); 0 = from the model: 4.5 / 5.5
  Sweep a{7, 1e-3f, 100}, b{9, 3e-4f, 300}, c{11, 1e-5f, 6000};  // first, wider, last resort
  float back = 3;                 // sweep again from the other end when less sure than this (nats), or when a class was lost
  float again = 2;                // then sweep wider when still less sure than this
  float lost = 20;                // confidence above this = one class was pruned away
  long work = 400000;             // hard cap per shot on state updates over all sweeps (about 10 ns each)
  long slow = 4000000;            // hard cap on vector operations of the last-resort matching tier
};
struct Decoder {
  Params P; fast::Decoder F; HardDecoder H; int nbytes = 0; float confidence = 0; int mt[fast::N];
  long shots = 0, look = 0, handed = 0, wide = 0, fell = 0, none = 0, capped = 0, full = 0;
  void load(const std::string& f) { F.load(f); H.load(f); nbytes = F.nbytes; F.P.iters = 0; bool big = H.nd >= 600; if (P.hand <= 0) P.hand = big ? 8 : 6; if (P.hand3 <= 0) P.hand3 = big ? 5.5f : 4.5f; setHand(P.hand); setMost(); }
  int most = 0;  // more detections than this (three times the model's mean, plus 40) is not a shot this model makes: no close look
  void setMost() { std::vector<double> z(H.nd, 1); for (auto& e : H.E) for (int j = 0; j < e.nd; j++) z[e.d[j]] *= 1 - 2 * e.r / (1 + e.r); double m = 0; for (double q : z) m += (1 - q) / 2; most = 3 * m + 40; }
  void setHand(float h) { P.hand = h; F.P.thr = (int)lround(h * 2 * F.P.scale); }
  // Each sweep gives a lower bound on the probability of each class (same scale), so sweeps are joined by the larger one per class.
  float lm[2]; long left = 0; int ans = -1; float cf = 0;
  void run(const Sweep& s, bool rev) {
    if (left <= 0) return;
    H.rev = rev; H.maxStates = left; long w = H.work; H.sweep(s.delta, s.eps, s.K); left -= H.work - w; if (H.capped) { capped++; left = 0; return; }
    for (int c = 0; c < 2; c++) lm[c] = std::max(lm[c], H.lm[c]);
    ans = std::max(lm[0], lm[1]) < -1e8f ? -1 : lm[1] > lm[0]; cf = ans < 0 ? -1 : std::fabs(lm[0] - lm[1]);
  }
  bool unsure(float t) const { return ans < 0 || cf < t || cf > P.lost; }
  bool harder(const uint8_t* s, bool p1, float c1, bool easy = false) {   // the sweeps; p1, c1 = answer and gap to use when nothing is found within the caps
    H.begin(s); lm[0] = lm[1] = -1e9f; left = P.work; ans = -1; cf = -1;
    run(P.a, false); if (easy && ans == (int)p1 && cf >= P.back) { confidence = std::min(c1, cf); return ans; }
    if (unsure(P.back)) run(P.a, true);
    if (unsure(P.again)) { wide++; run(P.b, false); if (unsure(P.back)) run(P.b, true); }
    if (ans < 0) { fell++; run(P.c, false); if (ans < 0) run(P.c, true); }
    if (ans < 0) {  // nothing found: fast's slow tier, itself capped
      none++; F.budget = P.slow; F.P.thr = 800; F.P.iters = 12; F.decode(s); int r = F.strong(mt, 12); F.P.iters = 0; setHand(P.hand);
      confidence = std::min(F.confidence, 1.f); (void)p1; (void)c1; return r;
    }
    confidence = cf > P.lost ? P.hand : cf; return ans;
  }
  bool decode(const uint8_t* s) {
    shots++; bool p0 = F.decode(s); confidence = F.confidence; if (F.full || F.dn[0] + F.dn[1] > most) { full++; confidence = std::min(confidence, 0.5f); return p0; }
    if (confidence >= P.hand || !F.dn[0]) return p0;
    look++; bool p1 = F.strong(mt, 1); float c1 = F.conf(F.P.thr) / (2 * F.P.scale); if (p1 == p0 && c1 >= P.hand3) { confidence = c1; return p0; }
    handed++; return harder(s, p1, c1, p1 == p0 && c1 >= P.hand2);
  }
};
}
