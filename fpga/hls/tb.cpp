// tb.cpp - C simulation test bench: runs sv_hls on a job directory and writes pass.bin (same format as svcpu).
#include "../../core/sgp4vis.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
extern "C" void sv_hls(const u64*, const u64*, const u32*, const u32*, u32, u32, u32, u32, u32, u64*, u32, u32*);
template <class T> std::vector<T> rd(const char* d, const char* n, size_t min) {   // min: the m_axi depth for co-simulation
  char p[1024]; snprintf(p, sizeof p, "%s/%s", d, n); FILE* f = fopen(p, "rb");
  if (!f) { fprintf(stderr, "cannot open %s\n", p); exit(1); }
  fseek(f, 0, SEEK_END); size_t z = ftell(f) / sizeof(T); fseek(f, 0, SEEK_SET);
  std::vector<T> v(z > min ? z : min); fread(v.data(), sizeof(T), z, f); fclose(f); return v; }
int main(int argc, char** argv) {   // tb IN_DIR OUT_FILE [LAUNCH_STEPS]
  auto job = rd<u64>(argv[1], "job.bin", 5); auto sat = rd<u64>(argv[1], "sat.bin", 1344);
  auto grp = rd<u32>(argv[1], "grp.bin", 47872); auto tab = rd<u32>(argv[1], "tab.bin", 129600);
  u32 n_sat = (u32)job[0], n_grp = (u32)(job[0] >> 32), n_step = (u32)job[1], L = argc > 3 ? atoi(argv[3]) : 86400;
  u32 cap = 1u << 24; std::vector<u64> out(cap); FILE* f = fopen(argv[2], "wb");
  for (u32 g = 0; g < n_grp; g++)
    for (u32 K0 = 0; K0 < n_step; K0 += L) {
      u32 K1 = K0 + L < n_step ? K0 + L : n_step;
      for (u32 s0 = 0, s1; s0 < n_sat; s0 = s1) {              // one call per band (Rec.band: word 20 of 21)
        for (s1 = s0 + 1; s1 < n_sat && (u32)sat[s1 * 21 + 20] == (u32)sat[s0 * 21 + 20]; s1++) {}
        u32 n = 0; sv_hls(job.data(), sat.data(), grp.data(), tab.data(), s0, s1, g, K0, K1, out.data(), cap, &n);
        if (n > cap) { fprintf(stderr, "%u passes > cap %u\n", n, cap); return 1; }
        u64 hd[2] = {K0, n}; fwrite(hd, 8, 2, f); fwrite(out.data(), 8, n, f);
      }
    }
  fclose(f);
}
