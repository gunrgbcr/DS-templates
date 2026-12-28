// small.hpp : plug-in for stream.hpp - settles a window with a few pieced-together matchings (ens.hpp); what stays close goes to the sweep.
#pragma once
#include "stream.hpp"
#include "ens.hpp"
namespace stream {
struct Small : Thorough {
  struct One { efast::Decoder F; ens::Ens N; std::vector<uint8_t> b; }; std::vector<std::unique_ptr<One>> C; Sweeps S;
  int members = 28, climb = 6; float stop[4] = {2.5f, 2, 1.5f, 1.2f}, settle = 0; long n = 0, swept = 0, none = 0; uint64_t t[2] = {};
  void middle() { members = 0; climb = 0; settle = 2; }  // only settles the clear windows; the sweep keeps the rest (use with careful gates)
  Small(const Params& p) : S(p) {}
  void load(int m, const std::string& f) override {
    if ((int)C.size() <= m) C.resize(m + 1); C[m] = std::make_unique<One>(); auto& c = *C[m]; c.F.P.iters = 0; c.F.P.thr = 1600; c.F.load(f); c.N.load(f, c.F); c.N.members = members; c.N.climb = climb; std::copy_n(stop, 4, c.N.stop); c.b.assign(c.F.nbytes + 64, 0); S.load(m, f);
  }
  bool run(const Window& w, float lp[2]) override {
    auto& c = *C[w.model]; uint64_t t0 = __rdtsc(); n++; memcpy(c.b.data(), w.bits, w.nbytes); c.F.decode(c.b.data()); double z = 0; bool ok = !c.F.full && c.N.run(z); t[0] += __rdtsc() - t0; none += !ok;
    if (ok && std::fabs(z) >= settle) { lp[0] = 0; lp[1] = z; return true; }
    swept++; if (ok) { Window v = w; v.answer = z > 0; v.gap = std::fabs(z); return S.run(v, lp); } return S.run(w, lp);
  }
  long capped() const override { return S.cap; }
};
}
