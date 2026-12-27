// cascade.hpp : fast two-graph matching for every shot, pruned probability sweep (hard.hpp) for the ambiguous few.
#pragma once
#include "fast.hpp"
#include "hard.hpp"
namespace cascade {
struct Sweep { float delta, eps; int K; };
struct Params {
  float hand = 6;                 // look closer when the gap (nats) of the first matching is below this
  float hand2 = 4.5;               // sweep when the gap on fully re-weighted distances is below this, or when that answer differs
  Sweep a{8, 1e-3f, 100}, b{9, 3e-5f, 3000}, c{11, 1e-5f, 6000};  // first, wider, last resort
  float again = 3;                // second, wider sweep when the first is less sure than this (nats)
  float lost = 20;                // confidence above this = one class was pruned away: only trusted if it agrees with fast
};
struct Decoder {
  Params P; fast::Decoder F; HardDecoder H; int nbytes = 0; float confidence = 0;
  long shots = 0, look = 0, handed = 0, wide = 0, fell = 0, none = 0;
  void load(const std::string& f) { F.load(f); H.load(f); nbytes = F.nbytes; F.P.iters = 0; setHand(P.hand); }
  void setHand(float h) { P.hand = h; F.P.thr = (int)lround(h * 2 * F.P.scale); }
  int run(const Sweep& s) { return H.sweep(s.delta, s.eps, s.K); }
  bool decode(const uint8_t* s) {
    shots++; bool p0 = F.decode(s); confidence = F.confidence; if (confidence >= P.hand || !F.dn[0]) return p0;
    look++; { static int mt[fast::N]; bool p1 = F.strong(mt, 1); float c1 = F.conf(F.P.thr) / (2 * F.P.scale); if (p1 == p0 && c1 >= P.hand2) { confidence = c1; return p0; } }
    handed++; H.begin(s); int r = run(P.a); float c = H.confidence;
    bool lost = r >= 0 && c > P.lost;
    if (r < 0 || c < P.again || (lost && r != p0)) {
      wide++; int r2 = run(P.b); float c2 = H.confidence;
      if (r2 >= 0) { r = r2; c = c2; lost = c > P.lost; }
    }
    if (r < 0) { fell++; r = run(P.c); c = H.confidence; lost = c > P.lost; }
    if (r < 0) { none++; static int mt[fast::N]; F.P.thr = 800; F.P.iters = 12; r = F.decode(s); F.P.iters = 0; setHand(P.hand); confidence = F.confidence; return r; }  // no solution within reach: fast's slow tier
    confidence = lost ? P.hand : c; return r;
  }
};
}
