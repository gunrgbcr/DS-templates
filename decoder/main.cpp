#include "fast.hpp"
#include <time.h>
#include <sys/stat.h>
static double now(clockid_t c = CLOCK_THREAD_CPUTIME_ID) { timespec t; clock_gettime(c, &t); return t.tv_sec * 1e6 + t.tv_nsec * 1e-3; }
static std::vector<uint8_t> slurp(const std::string& f) { FILE* h = fopen(f.c_str(), "rb"); if (!h) { perror(f.c_str()); exit(1); } struct stat s; fstat(fileno(h), &s); std::vector<uint8_t> v(s.st_size + 64); if (fread(v.data(), 1, s.st_size, h) != (size_t)s.st_size) exit(1); fclose(h); v.resize(s.st_size + 64); return v; }
int main(int c, char** a) {
  std::string dir = a[1]; long mx = c > 2 ? atol(a[2]) : 1L << 60; double t0 = now();
  static fast::Decoder dec; if (getenv("GAIN")) dec.P.minGain = atof(getenv("GAIN")); if (getenv("R1")) dec.P.r1 = atoi(getenv("R1")); if (getenv("R2")) dec.P.r2 = atoi(getenv("R2")); if (getenv("SOLO")) dec.P.solo = atoi(getenv("SOLO")); if (getenv("THR")) dec.P.thr = atoi(getenv("THR")); if (getenv("ITERS")) dec.P.iters = atoi(getenv("ITERS")); if (getenv("PERT")) dec.P.perturb = atoi(getenv("PERT")); if (getenv("MARGIN")) dec.P.margin = atoi(getenv("MARGIN")); dec.load(dir + "/model.dem"); double ts = now() - t0;
  auto dets = slurp(dir + "/dets.b8"); long n = std::min<long>(mx, (dets.size() - 64) / dec.nbytes);
  std::vector<uint8_t> pred(n); std::vector<float> conf(n), us(n);
  double best = 1e18;
  int reps = getenv("REPS") ? atoi(getenv("REPS")) : 1;
  for (int q = 0; q < reps; q++) { double t = now(); for (long i = 0; i < n; i++) { pred[i] = dec.decode(&dets[i * dec.nbytes]); conf[i] = dec.confidence; } best = std::min(best, now() - t); }
  double f = 0; { double w = now(CLOCK_MONOTONIC); uint64_t x = __rdtsc(); while (now(CLOCK_MONOTONIC) - w < 20000); f = (__rdtsc() - x) / (now(CLOCK_MONOTONIC) - w); }
  if (!getenv("NOTAIL")) for (long i = 0; i < n; i++) { uint64_t x = __rdtsc(); volatile bool p = dec.decode(&dets[i * dec.nbytes]); (void)p; us[i] = (__rdtsc() - x) / f; }
  std::sort(us.begin(), us.end());
  auto obs = slurp(dir + "/obs.b8"); long fail = 0; for (long i = 0; i < n; i++) fail += pred[i] != (obs[i] & 1);
  auto mj = slurp(dir + "/meta.json"); std::string m((char*)mj.data(), mj.size()); int rounds = atoi(m.c_str() + m.find("\"rounds\":") + 9);
  double u = best / n;
  printf("{\"shots\": %ld, \"failures\": %ld, \"us_per_shot\": %.3f, \"us_per_round\": %.3f, \"p99\": %.2f, \"p99.9\": %.2f, \"setup_ms\": %.0f}\n", n, fail, u, u / rounds, us[n * 99 / 100], us[n * 999 / 1000], ts / 1000);
  fprintf(stderr, "strong %.4f\n", (double)dec.nstrong / n / (reps + !getenv("NOTAIL")));
#ifdef PROF
  const char* nm[] = {"extract", "fillB", "solveB", "walk+near", "fillA", "relax", "solveA", "rest"}; for (int i = 0; i < 8; i++) fprintf(stderr, "%s %.3f  ", nm[i], dec.tick[i] / f / n); fprintf(stderr, "\n");
#endif
  if (c > 3) { FILE* h = fopen(a[3], "wb"); fwrite(pred.data(), 1, n, h); fclose(h); h = fopen((std::string(a[3]) + ".conf").c_str(), "wb"); fwrite(conf.data(), 4, n, h); fclose(h); }
}
