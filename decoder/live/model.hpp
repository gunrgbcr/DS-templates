// model.hpp : reads a detector error model that repeats from round to round and hands out short pieces of it (layers kept, bulk folded).
#pragma once
#include <sys/mman.h>
#include <unistd.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
namespace stream {
constexpr int SL = 32;  // node slots per layer and graph
struct Model {
  struct Err { double p; int lo, hi; std::vector<std::vector<int>> c; };  // components: detectors, -1 = the observable
  std::vector<Err> E; int D = 0, L = 0; std::vector<int> layer, side, pos; std::vector<double> x, y; int width[2] = {0, 0}, folds = 0;
  std::vector<std::vector<int>> inLayer;   // detectors of a layer in the order (graph, position): the order used by every piece
  bool load(const std::string& f) {
    std::ifstream in(f); if (!in) return false; std::string l; std::map<int, std::array<double, 3>> co;
    while (std::getline(in, l)) {
      if (l.compare(0, 9, "detector(") == 0) { std::array<double, 3> a{0, 0, 0}; const char* s = l.c_str() + 9; char* e; std::vector<double> v; for (;;) { double z = strtod(s, &e); if (e == s) break; v.push_back(z); s = e; while (*s == ',' || *s == ' ') s++; } size_t n = v.size(); if (n >= 3) a = n % 3 ? std::array<double, 3>{v[0], v[1], v[2]} : std::array<double, 3>{v[n - 3], v[n - 2], v[2]}; /* the last triple is the check qubit itself; the first one has the round */ co[atoi(l.c_str() + l.rfind('D') + 1)] = a; continue; }
      if (l.compare(0, 6, "error(")) continue;
      Err e; e.p = atof(l.c_str() + 6); e.c.emplace_back(); const char* s = l.c_str() + l.find(')') + 1;
      while (*s) { if (*s == '^') e.c.emplace_back(), s++; else if (*s == 'D') e.c.back().push_back((int)strtol(s + 1, (char**)&s, 10)); else if (*s == 'L') strtol(s + 1, (char**)&s, 10), e.c.back().push_back(-1); else s++; }
      E.push_back(e);
    }
    for (auto& e : E) for (auto& c : e.c) for (int d : c) D = std::max(D, d + 1);
    if (!co.empty()) D = std::max(D, co.rbegin()->first + 1);
    if ((int)co.size() != D) { fprintf(stderr, "model: detectors without coordinates\n"); return false; }
    layer.resize(D); side.assign(D, 1); pos.assign(D, 0); for (auto& [d, a] : co) layer[d] = (int)lround(a[2]), x.push_back(a[0]), y.push_back(a[1]);
    int t0 = *std::min_element(layer.begin(), layer.end()); for (int& t : layer) t -= t0, L = std::max(L, t + 1);
    std::vector<int> uf(D); std::iota(uf.begin(), uf.end(), 0); auto find = [&](int v) { while (uf[v] != v) v = uf[v] = uf[uf[v]]; return v; };
    int ra = -1; for (auto& e : E) { e.lo = 1 << 30; e.hi = -1; for (auto& c : e.c) { int a = -1; for (int d : c) if (d >= 0) { e.lo = std::min(e.lo, layer[d]); e.hi = std::max(e.hi, layer[d]); if (a >= 0) uf[find(a)] = find(d); a = d; } if (a >= 0 && std::count(c.begin(), c.end(), -1) % 2) ra = a; } }
    if (ra >= 0) for (int d = 0; d < D; d++) side[d] = find(d) != find(ra);
    std::map<std::pair<double, double>, int> pm[2]; for (int d = 0; d < D; d++) pm[side[d]][{x[d], y[d]}] = 0;
    for (int g = 0; g < 2; g++) { for (auto& q : pm[g]) q.second = width[g]++; if (width[g] > SL) { fprintf(stderr, "model: too wide\n"); return false; } }
    inLayer.resize(L); for (int d = 0; d < D; d++) pos[d] = pm[side[d]][{x[d], y[d]}], inLayer[layer[d]].push_back(d);
    for (auto& v : inLayer) std::sort(v.begin(), v.end(), [&](int a, int b) { return side[a] * SL + pos[a] < side[b] * SL + pos[b]; });
    return true;
  }
  std::string key(const Err& e, bool withP) const { std::string s; char b[64]; for (auto& c : e.c) { for (int d : c) { if (d < 0) s += "L "; else snprintf(b, 64, "%d,%d,%d ", layer[d] - e.lo, side[d], pos[d]), s += b; } s += "^"; } if (withP) snprintf(b, 64, " %.9g", e.p), s += b; return s; }
  // first and last layer between which every layer has exactly the same errors as the middle one
  void bulk(int& a, int& b) const {
    std::vector<std::vector<std::string>> k(L); for (auto& e : E) if (e.hi >= 0) k[e.lo].push_back(key(e, true)); for (auto& v : k) std::sort(v.begin(), v.end());
    int m = L / 2; a = b = m; while (a > 0 && k[a - 1] == k[m]) a--; while (b + 1 < L && k[b + 1] == k[m]) b++;
  }
  // A piece as a model file: layers [a, a+n) of the memory in which `skip` layers from layer `cut` on are left out. Errors reaching outside are dropped.
  // map[piece layer] = layer of the full model. Returns a path that stays valid while the process lives.
  std::string piece(int a, int n, int cut = 0, int skip = 0) const {
    int fd = memfd_create("piece", 0); FILE* f = fdopen(dup(fd), "w"); std::vector<int> id(D, -1); int k = 0; auto full = [&](int t) { t += a; return skip && t >= cut ? t + skip : t; };
    std::map<int, int> back; for (int t = 0; t < n; t++) back[full(t)] = t;
    std::vector<std::vector<int>> ids(n); for (int t = 0; t < n; t++) for (int d : inLayer[full(t)]) ids[t].push_back(k++);
    auto num = [&](int d, int sh) { int t = layer[d] - sh; auto& v = inLayer[full(t - a)]; for (size_t i = 0; i < v.size(); i++) if (side[v[i]] == side[d] && pos[v[i]] == pos[d]) return ids[t - a][i]; return -1; };
    for (auto& e : E) {
      if (e.hi < 0) continue; int sh = 0; if (skip && e.lo >= cut) { if (e.lo < cut + skip) continue; sh = skip; }
      if (e.lo - sh < a || e.hi - sh >= a + n) continue;
      fprintf(f, "error(%.12g)", e.p); bool first = true; for (auto& c : e.c) { if (!first) fprintf(f, " ^"); first = false; for (int d : c) { if (d < 0) fprintf(f, " L0"); else { int q = num(d, sh); if (q < 0) throw std::runtime_error("piece: the model does not repeat"); fprintf(f, " D%d", q); } } } fprintf(f, "\n");
    }
    for (int t = 0; t < n; t++) for (size_t i = 0; i < ids[t].size(); i++) { int d = inLayer[full(t)][i]; fprintf(f, "detector(%g, %g, %d) D%d\n", x[d], y[d], t, ids[t][i]); }
    fclose(f); return "/proc/self/fd/" + std::to_string(fd);
  }
};
}
