// cpu.cpp - C ABI shim over sgp4vis.h for the Rust host. One call = one satellite, one launch.
#include "sgp4vis.h"
#include <cstddef>
struct CapSink { u64* p; size_t n, cap; void push(u64 x) { if (n < cap) p[n] = x; n++; } };
// Returns the pass count. If the count is more than cap, the caller grows the buffer and calls again.
extern "C" size_t sv_cpu(const Job* jb, const Rec* sat, const Grp* grp, const Tab* tab, u32 s, u32 g, u32 k0, u32 k1,
                         u64* out, size_t cap) {
  CapSink o{out, 0, cap};
  u32 kmax = k1 + jb->tail < jb->n_step ? k1 + jb->tail : jb->n_step;
  sv_window(jb, sat, grp, tab, s, g, k0, k1, kmax, k0, o);
  return o.n;
}

// Test hook: one SGP4 position (TEME km). Used by py/tests/test_pos.py through ctypes.
extern "C" int sv_pos_c(const Rec* r, u32 k, float dt_min, float* p) { return sv_pos(r, k, dt_min, p); }
