// sgp4vis.h - the only math source. Compiles as C++14 or newer (CPU, Vitis HLS), CUDA C++, and Metal.
// float32 + uint64 only (Metal has no double). Units: km, minutes, radians.
#pragma once
#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;
typedef ulong u64; typedef uint u32; typedef long i64;
#define SV_FN inline
#define SV_G device
#define SV_T thread
#define SV_SINCOS(x, s, c) (s = sincos((x), c))
#define SV_CTZ(m) ctz(m)
#define sinf sin
#define cosf cos
#define sqrtf sqrt
#define atan2f atan2
#define rintf rint
#elif defined(__CUDACC__)
typedef unsigned long long u64; typedef unsigned int u32; typedef long long i64;
#define SV_FN __device__ inline
#define SV_G
#define SV_T
#define SV_SINCOS(x, s, c) sincosf((x), &(s), &(c))
#define SV_CTZ(m) (__ffs(m) - 1)
#else
#include <cmath>
#include <cstdint>
typedef uint64_t u64; typedef uint32_t u32; typedef int64_t i64;
#define SV_FN static inline
#define SV_G
#define SV_T
#define SV_SINCOS(x, s, c) ((s) = sinf(x), (c) = cosf(x))
#if defined(__SYNTHESIS__) || defined(_MSC_VER)   // Vitis HLS, MSVC: no __builtin_ctz, a fixed 32-step scan
static inline int sv_ctz(u32 m) { int n = 32; for (int i = 31; i >= 0; i--) {
#pragma HLS UNROLL
  if ((m >> i) & 1u) n = i; } return n; }
#define SV_CTZ(m) sv_ctz(m)
#else
#define SV_CTZ(m) __builtin_ctz(m)
#endif
#endif
#if defined(__CUDACC__) && defined(SV_SYNCWARP)   // P4 variant svcuda_sync: the 32 lanes of a warp stay at the same k
#define SV_WARP_SYNC() __syncwarp()
#else
#define SV_WARP_SYNC()
#endif

#define SV_KITER 5    // fixed Kepler Newton passes
#define SV_NB 90      // geocentric latitude bins, 2 deg
#define SV_NL 180     // longitude bins, 2 deg
#define SV_NS 128     // stations per group
#define SV_W 4        // 32-bit words per station bit set

// Input contract (little-endian, packed by py/sv/prep.py). Angles in BAM: 2^64 = 2*pi.
enum { T0, NODECF, CC1, BC4, BC5, T2COF, T3COF, T4COF, T5COF, OMGCOF, ETA, XMCOF, DELMO,
       D2, D3, D4, SINMAO, NO, AO, ECCO, INCLO, SINIO, COSIO, AYCOF, XLCOF, CON41, X1MTH2,
       X7THM1, NF };
struct Job { u32 n_sat, n_grp, n_step, tail; float dt_min; u32 n_band; u64 gmst0, dgmst; };  // 40 B
struct Rec { u64 a0[3], da[3]; float f[NF]; u32 band, pad; };  // 168 B. a: mean anomaly, argp, node
struct Sta { float g[3], e[3], n[3], u[3], smin, smax; };   // 56 B. ECEF km, ENU unit vectors
struct Grp { Sta sta[SV_NS]; float mask[SV_NS][360]; };     // per station group. mask = sin(min el)
struct Tab { u32 in[SV_NB * SV_NL][SV_W], mb[SV_NB * SV_NL][SV_W]; };  // per (band, group): sure, maybe

static_assert(sizeof(Job) == 40 && sizeof(Rec) == 168 && sizeof(Sta) == 56, "contract layout");
static_assert(sizeof(Grp) == 191488 && sizeof(Tab) == 518400, "contract layout");

SV_FN float sv_bam(u64 b) { return (float)(i64)b * 3.40612158e-19f; }      // [-pi, pi)
SV_FN float sv_wrap(float x) { return x - 6.28318531f * rintf(x * 0.159154943f); }

// SGP4 near-earth (Vallado 2006), TEME km at step k. Returns the Vallado error code (0 = ok).
SV_FN int sv_pos(SV_G const Rec* r, u32 k, float dt_min, SV_T float* p) {
  SV_G const float* f = r->f;
  float t = f[T0] + (float)k * dt_min, t2 = t * t, t3 = t2 * t, t4 = t3 * t;
  float xmdf = sv_bam(r->a0[0] + (u64)k * r->da[0]);
  float argpdf = sv_bam(r->a0[1] + (u64)k * r->da[1]);
  float nodem = sv_bam(r->a0[2] + (u64)k * r->da[2]) + f[NODECF] * t2;
  float dmt = 1.0f + f[ETA] * cosf(xmdf);
  float tmp = f[OMGCOF] * t + f[XMCOF] * (dmt * dmt * dmt - f[DELMO]);   // 0 if isimp
  float mm = xmdf + tmp, argpm = argpdf - tmp;
  float tempa = 1.0f - f[CC1] * t - f[D2] * t2 - f[D3] * t3 - f[D4] * t4;
  float tempe = f[BC4] * t + f[BC5] * (sinf(mm) - f[SINMAO]);
  float templ = f[T2COF] * t2 + f[T3COF] * t3 + t4 * (f[T4COF] + t * f[T5COF]);
  float am = f[AO] * tempa * tempa, em = f[ECCO] - tempe;
  if (!(tempa > 0.0f && am * (1.0f + f[ECCO]) >= 1.0f)) return 2;   // no orbit: mean apogee below the ground
  if (!(em < 1.0f && em >= -0.001f)) return 1;
  em = em < 1e-6f ? 1e-6f : em;
  mm += f[NO] * templ;
  float sa, ca; SV_SINCOS(sv_wrap(argpm), sa, ca);
  float axnl = em * ca, it = 1.0f / (am * (1.0f - em * em)), aynl = em * sa + it * f[AYCOF];
  float u = sv_wrap(mm + argpm + it * f[XLCOF] * axnl), eo1 = u, s = 0.0f, c = 1.0f;
  for (int i = 0; i < SV_KITER; i++) {        // s, c keep sin/cos of the last pass start (Vallado)
    SV_SINCOS(eo1, s, c);
    float d = (u - aynl * c + axnl * s - eo1) / (1.0f - c * axnl - s * aynl);
    eo1 += d > 0.95f ? 0.95f : (d < -0.95f ? -0.95f : d);
  }
  float ecose = axnl * c + aynl * s, esine = axnl * s - aynl * c, el2 = axnl * axnl + aynl * aynl;
  float pl = am * (1.0f - el2);
  if (pl < 0.0f) return 4;
  float rl = am * (1.0f - ecose), betal = sqrtf(1.0f - el2), q = esine / (1.0f + betal);
  float sinu = am / rl * (s - aynl - axnl * q), cosu = am / rl * (c - axnl + aynl * q);
  float su = atan2f(sinu, cosu), sin2u = (cosu + cosu) * sinu, cos2u = 1.0f - 2.0f * sinu * sinu;
  float t1 = 0.000541308f / pl, t2p = t1 / pl;                         // 0.5 * J2 (WGS-72)
  float mrt = rl * (1.0f - 1.5f * t2p * betal * f[CON41]) + 0.5f * t1 * f[X1MTH2] * cos2u;
  su -= 0.25f * t2p * f[X7THM1] * sin2u;
  float xnode = sv_wrap(nodem) + 1.5f * t2p * f[COSIO] * sin2u;
  float xinc = f[INCLO] + 1.5f * t2p * f[COSIO] * f[SINIO] * cos2u;
  float ss, cs, sn, cn, si, ci;
  SV_SINCOS(su, ss, cs); SV_SINCOS(xnode, sn, cn); SV_SINCOS(xinc, si, ci);
  float rk = mrt * 6378.135f;
  p[0] = rk * (-sn * ci * ss + cn * cs);
  p[1] = rk * (cn * ci * ss + sn * cs);
  p[2] = rk * (si * ss);
  return mrt >= 1.0f ? 0 : 6;                      // a NaN radius is also error 6
}

// Elevation test against the azimuth mask. p is ITRS km.
SV_FN bool sv_test(SV_G const Sta* st, SV_G const float* mask, SV_T const float* p) {
  float d0 = p[0] - st->g[0], d1 = p[1] - st->g[1], d2 = p[2] - st->g[2];
  float uu = st->u[0] * d0 + st->u[1] * d1 + st->u[2] * d2, dd = d0 * d0 + d1 * d1 + d2 * d2;
  if (uu <= 0.0f || uu * uu < st->smin * st->smin * dd) return false;
  if (uu * uu >= st->smax * st->smax * dd) return true;
  float az = atan2f(st->e[0] * d0 + st->e[1] * d1 + st->e[2] * d2,
                   st->n[0] * d0 + st->n[1] * d1 + st->n[2] * d2);
  int bin = (int)((az < 0.0f ? az + 6.28318531f : az) * 57.2957795f);
  float sm = mask[bin > 359 ? 359 : bin];
  return uu * uu >= sm * sm * dd;
}

// ITRS position (km) and table cell of one satellite at step k. Returns false on any SGP4 error.
SV_FN bool sv_itrs(SV_G const Rec* r, u32 k, SV_G const Job* jb, SV_T float* p, SV_T u32* cell) {
  if (sv_pos(r, k, jb->dt_min, p) != 0) return false;
  float sg, cg; SV_SINCOS(sv_bam(jb->gmst0 + (u64)k * jb->dgmst), sg, cg);
  float x = cg * p[0] + sg * p[1];                          // TEME -> ITRS (GMST82, no polar motion)
  p[1] = -sg * p[0] + cg * p[1]; p[0] = x;
  int b = (int)((atan2f(p[2], sqrtf(p[0] * p[0] + p[1] * p[1])) + 1.57079633f) * 28.6478898f);
  int l = (int)((atan2f(p[1], p[0]) + 3.14159265f) * 28.6478898f);
  *cell = (u32)((b < 0 ? 0 : (b >= SV_NB ? SV_NB - 1 : b)) * SV_NL + (l < 0 ? 0 : (l >= SV_NL ? SV_NL - 1 : l)));
  return true;
}

// Visible-station bits of one satellite at step k for one station group.
SV_FN void sv_bits(SV_G const Rec* r, u32 k, SV_G const Job* jb, SV_G const Grp* gp, SV_G const Tab* tb,
                   SV_T u32* bits) {
  for (int w = 0; w < SV_W; w++) bits[w] = 0u;
  float p[3]; u32 cell;
  if (!sv_itrs(r, k, jb, p, &cell)) return;                 // any SGP4 error => not visible
  for (int w = 0; w < SV_W; w++) {
    bits[w] = tb->in[cell][w];
    for (u32 m = tb->mb[cell][w]; m != 0u; m &= m - 1u) {
      int j = w * 32 + SV_CTZ(m);
      if (sv_test(&gp->sta[j], gp->mask[j], p)) bits[w] |= 1u << (j & 31);
    }
  }
}

// Output contract: one u64 per pass = sat:20 | station:14 | aos-kbase:17 | duration:13 (steps).
// aos = first visible step, duration = visible step count. This call owns the passes with aos
// in [k0, k1). It follows them to their set, but not past kmax. kbase is the launch start step.
SV_FN u64 sv_rec(u32 s, u32 sta, u32 aos, u32 dur) {
  return ((u64)s << 44) | ((u64)sta << 30) | ((u64)aos << 13) | (u64)(dur < 8191u ? dur : 8191u);
}

template <class Sink>
SV_FN void sv_window(SV_G const Job* jb, SV_G const Rec* sat, SV_G const Grp* grp, SV_G const Tab* tab,
                     u32 s, u32 g, u32 k0, u32 k1, u32 kmax, u32 kbase, SV_T Sink& out) {
  SV_G const Rec* r = sat + s;
  SV_G const Grp* gp = grp + g;
  SV_G const Tab* tb = tab + r->band * jb->n_grp + g;
  u32 prev[SV_W] = {0u, 0u, 0u, 0u}, own[SV_W] = {0u, 0u, 0u, 0u}, cur[SV_W], aos[SV_NS], sta0 = g * SV_NS;
  if (k0 > 0u) sv_bits(r, k0 - 1u, jb, gp, tb, prev);
  for (u32 k = k0; k <= kmax; k++) {
    SV_WARP_SYNC();
    if (k >= k1 && (own[0] | own[1] | own[2] | own[3]) == 0u) break;
    if (k < kmax) sv_bits(r, k, jb, gp, tb, cur);
    else for (int w = 0; w < SV_W; w++) cur[w] = 0u;       // close owned passes at kmax
    for (int w = 0; w < SV_W; w++) {
      u32 up = k < k1 ? cur[w] & ~prev[w] : 0u, dn = prev[w] & ~cur[w] & own[w];
      for (u32 m = up; m != 0u; m &= m - 1u) aos[w * 32 + SV_CTZ(m)] = k;
      for (u32 m = dn; m != 0u; m &= m - 1u) {
        u32 j = w * 32 + SV_CTZ(m), dur = k - aos[j];
        out.push(sv_rec(s, sta0 + j, aos[j] - kbase, dur));
      }
      own[w] = (own[w] | up) & ~dn;
      prev[w] = cur[w];
    }
  }
}
