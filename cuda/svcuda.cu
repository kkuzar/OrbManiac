// svcuda.cu - run the input contract on an NVIDIA GPU. Writes the same pass.bin as svcpu.
// Build on Windows: build.bat (vcvars64.bat, then nvcc -O3 -std=c++17 -arch=sm_86 -o svcuda.exe svcuda.cu)
// Run: svcuda IN_DIR OUT_FILE [LAUNCH_STEPS]
#include "../core/sgp4vis.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>
#define DIE(...) do { fprintf(stderr, __VA_ARGS__); exit(1); } while (0)
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) DIE("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); } while (0)

struct AtomSink { u64* o; u32* n; u32 cap;
  __device__ void push(u64 x) { u32 i = atomicAdd(n, 1u); if (i < cap) o[i] = x; } };

__global__ void sv_kernel(const Job* jb, const Rec* sat, const Grp* grp, const Tab* tab, u32 g, u32 K0, u32 K1,
                          u32 win, u64* o, u32* n, u32 cap) {
  u32 t = blockIdx.x * blockDim.x + threadIdx.x, s = t % jb->n_sat, k0 = K0 + (t / jb->n_sat) * win;
  if (k0 >= K1) return;                               // neighbour threads = neighbour sats (same band)
  u32 k1 = min(k0 + win, K1), kmax = min(k1 + jb->tail, jb->n_step);
  AtomSink sk{o, n, cap};
  sv_window(jb, sat, grp, tab, s, g, k0, k1, kmax, K0, sk);
}

template <class T> std::vector<T> rd(const char* d, const char* name) {
  char p[1024]; snprintf(p, sizeof p, "%s/%s", d, name); FILE* f = fopen(p, "rb");
  if (!f) DIE("cannot open %s\n", p);
  fseek(f, 0, SEEK_END); long z = ftell(f); fseek(f, 0, SEEK_SET);
  if (z % sizeof(T)) DIE("%s: the size is not a multiple of %d B\n", p, (int)sizeof(T));
  std::vector<T> v(z / sizeof(T)); fread(v.data(), sizeof(T), v.size(), f); fclose(f); return v;
}
template <class T> T* up(const std::vector<T>& v) {
  T* p; CK(cudaMalloc((void**)&p, v.size() * sizeof(T)));
  CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p;
}

int main(int argc, char** argv) {
  if (argc < 3) DIE("usage: svcuda IN_DIR OUT_FILE [LAUNCH_STEPS]\n");
  const u32 LAUNCH = argc > 3 ? atoi(argv[3]) : 86400, WIN = 3600;   // a launch must be shorter than the Windows TDR limit (2 s)
  auto job = rd<Job>(argv[1], "job.bin"); auto sat = rd<Rec>(argv[1], "sat.bin");
  auto grp = rd<Grp>(argv[1], "grp.bin"); auto tab = rd<Tab>(argv[1], "tab.bin"); FILE* f = fopen(argv[2], "wb");
  if (!f || LAUNCH < 1 || LAUNCH > 131072) DIE("cannot open %s, or LAUNCH_STEPS is not 1..131072\n", argv[2]);
  if (job.size() != 1 || sat.size() != job[0].n_sat || grp.size() != job[0].n_grp ||
      tab.size() != (size_t)job[0].n_band * job[0].n_grp) DIE("the file sizes do not agree with job.bin\n");
  const Job& J = job[0]; Job* dj = up(job); Rec* ds = up(sat); Grp* dg = up(grp); Tab* dt = up(tab);
  u32 cap = 1u << 24, n = 0, *dn; u64* dout;
  CK(cudaMalloc((void**)&dn, 4)); CK(cudaMalloc((void**)&dout, cap * 8ull));
  std::vector<u64> h;
  for (u32 g = 0; g < J.n_grp; g++)
    for (u32 K0 = 0; K0 < J.n_step; K0 += LAUNCH) {
      u32 K1 = std::min(K0 + LAUNCH, J.n_step), nt = J.n_sat * ((K1 - K0 + WIN - 1) / WIN);
      for (;;) {
        CK(cudaMemset(dn, 0, 4));
        sv_kernel<<<(nt + 127) / 128, 128>>>(dj, ds, dg, dt, g, K0, K1, WIN, dout, dn, cap);
        CK(cudaGetLastError()); CK(cudaMemcpy(&n, dn, 4, cudaMemcpyDeviceToHost));
        if (n <= cap) break;
        CK(cudaFree(dout)); cap = n + n / 8; CK(cudaMalloc((void**)&dout, cap * 8ull));   // buffer too small: run again
      }
      h.resize(n); CK(cudaMemcpy(h.data(), dout, n * 8ull, cudaMemcpyDeviceToHost));
      u64 hd[2] = {K0, n}; fwrite(hd, 8, 2, f); fwrite(h.data(), 8, n, f);
    }
  fclose(f);
}
