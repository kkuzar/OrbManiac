// Mac-only CPU stand-in for the CUDA runtime (like fpga/hls/mock/hls_stream.h for HLS).
// py/tests/test_pass.py::test_cuda_emu replaces each `k<<<g, b>>>(args);` in svcuda.cu with SV_LAUNCH(g, b, k(args));
// then compiles it as C++ with -include this file. Threads run one after the other. It checks logic, not speed.
#pragma once
#include <cmath>
#include <cstdlib>
#include <cstring>
#define __CUDACC__ 1          // use the CUDA path of core/sgp4vis.h
#define __device__
#define __global__
typedef int cudaError_t;
enum { cudaSuccess = 0, cudaErrorMemoryAllocation = 2, cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2 };
struct sv_dim { unsigned x, y, z; };
static sv_dim blockIdx, blockDim, threadIdx;
#define SV_LAUNCH(g, b, call) for (blockDim.x = (b), blockIdx.x = 0; blockIdx.x < (unsigned)(g); blockIdx.x++) \
                                for (threadIdx.x = 0; threadIdx.x < blockDim.x; threadIdx.x++) call
static cudaError_t cudaMalloc(void** p, size_t n) { *p = malloc(n); return *p ? cudaSuccess : cudaErrorMemoryAllocation; }
static cudaError_t cudaFree(void* p) { free(p); return cudaSuccess; }
static cudaError_t cudaMemset(void* p, int v, size_t n) { memset(p, v, n); return cudaSuccess; }
static cudaError_t cudaMemcpy(void* d, const void* s, size_t n, int) { memcpy(d, s, n); return cudaSuccess; }
static cudaError_t cudaGetLastError() { return cudaSuccess; }
static const char* cudaGetErrorString(cudaError_t) { return "cuda_emu error"; }
static unsigned atomicAdd(unsigned* a, unsigned v) { unsigned o = *a; *a += v; return o; }
static unsigned min(unsigned a, unsigned b) { return a < b ? a : b; }
static void sincosf(float x, float* s, float* c) { *s = sinf(x); *c = cosf(x); }
static int __ffs(int m) { return __builtin_ffs(m); }
static void __syncwarp() {}   // threads run one after the other: nothing to wait for
