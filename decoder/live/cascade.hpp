// cascade.hpp : fast two-graph matching for every shot, pruned probability sweep (hard.hpp) for the ambiguous few.
#pragma once
#include "fast.hpp"
#include "hard.hpp"
namespace cascade {
struct Sweep { float delta, eps; int K; float alpha = .9f; };
struct Params {
  float hand = 0;                 // look closer when the gap (nats) of the first matching is below this; 0 = set from the model: 9 for small ones, 12 from 600 detectors up
  float sure = 7.5f;              // ... and stop there when one exact re-weighting names the same answer with at least this gap; else the joint gap
  float joint = 0;                // sweep when the joint gap (both classes, each with its own re-weighting in both graphs) is below this; 0 = 5
  float enough = 10;              // skip the second half of the joint gap when its first half is above this
  Sweep a{7, 3e-3f, 30, .8f}, b{11, 1e-3f, 50, .9f}, e{11, 1e-4f, 1000, .9f}, c{5, 1e-3f, 100, .8f};     // first; from the other end; when still unsure; when crowded shots overflow the 63 open bits
  float agree = 2;                // the first sweep settles the shot when it names the joint matching's answer and is at least this sure (nats)
  float back = 2;                 // sweep once more when both together are less sure than this
  float lost = 20;                // confidence above this = one class was never reached: reported as `hand`
  long work = 1000000;             // hard cap per shot on state updates over all sweeps (12 to 30 ns each)
};
struct Decoder {
  Params P; fast::Decoder F; HardDecoder H; int nbytes = 0; float confidence = 0; int mt[fast::N];
  long shots = 0, look = 0, handed = 0, wide = 0, fell = 0, none = 0, capped = 0, full = 0, peek = 0;
  void load(const std::string& f) { F.load(f); H.load(f); nbytes = F.nbytes; F.P.iters = 0; bool big = H.nd >= 600; if (P.hand <= 0) P.hand = big ? 12 : 9; if (P.joint <= 0) P.joint = 5; setHand(P.hand); setMost(); }
  int most = 0;  // more detections than this (three times the model's mean, plus 40) is not a shot this model makes: no close look
  void setMost() { std::vector<double> z(H.nd, 1); for (auto& e : H.E) for (int j = 0; j < e.nd; j++) z[e.d[j]] *= 1 - 2 * e.r / (1 + e.r); double m = 0; for (double q : z) m += (1 - q) / 2; most = 3 * m + 40; }
  void setHand(float h) { P.hand = h; F.P.thr = (int)lround(h * 2 * F.P.scale); }
  // Each sweep gives a lower bound on the probability of each class (same scale), so sweeps are joined by the larger one per class.
  float lm[2]; long left = 0; int ans = -1; float cf = 0;
  void run(const Sweep& s, bool rev) {
    if (left <= 0) return;
    H.rev = rev; H.P.alpha = s.alpha; H.maxStates = left; long w = H.work; H.sweep(s.delta, s.eps, s.K); left -= H.work - w; if (H.capped) { capped++; left = 0; return; }
    for (int c = 0; c < 2; c++) lm[c] = std::max(lm[c], H.lm[c]);
    ans = std::max(lm[0], lm[1]) < -1e8f ? -1 : lm[1] > lm[0]; cf = ans < 0 ? -1 : std::fabs(lm[0] - lm[1]);
  }
  bool unsure(float t) const { return ans < 0 || cf < t || cf > P.lost; }
  bool harder(const uint8_t* s, bool p1, float c1) {   // the sweeps; p1, c1 = answer and joint gap of the matching
    H.begin(s); lm[0] = lm[1] = -1e9f; left = P.work; ans = -1; cf = -1;
    run(P.a, false); if (unsure(P.agree) || ans != (int)p1) { wide++; run(P.b, true); if (ans < 0 || cf < P.back) run(P.e, false); }
    if (ans < 0) { fell++; run(P.c, false); if (ans < 0) run(P.c, true); }
    if (ans < 0) { none++; confidence = std::min(c1, 1.f); return p1; }  // nothing found within the caps: the joint matching's answer
    confidence = cf > P.lost ? P.hand : cf; return ans;
  }
  bool decode(const uint8_t* s) {
    shots++; bool p0 = F.decode(s); confidence = F.confidence; if (F.full || F.dn[0] + F.dn[1] > most) { full++; confidence = std::min(confidence, 0.5f); return p0; }
    if (confidence >= P.hand || !F.dn[0]) return p0;
    look++; bool p1 = F.joint(mt, p0, P.sure, P.enough); float c1 = F.confidence; if (F.quick) { peek++; confidence = c1; return p1; } if (c1 >= P.joint) { confidence = c1; return p1; }
    handed++; return harder(s, p1, c1);
  }
};
}
