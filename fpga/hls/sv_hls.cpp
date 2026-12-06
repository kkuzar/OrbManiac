// sv_hls.cpp - ZCU104 PL kernel (Vitis HLS). One call: sats [s0, s1) of ONE band, station group g,
// launch [K0, K1). It writes the same u64 pass records as sv_window in sgp4vis.h, in another order.
// The ports are raw words of the contract files: job.bin and sat.bin as u64, grp.bin and tab.bin as u32.
#include "../../core/sgp4vis.h"
#include <hls_stream.h>
#define B 16                           // sats in flight; must be more than the latency of stage bits
#define NC (SV_NB * SV_NL)             // cells in one table
#define LAST 0xFFFFFFFFFFFFFFFFull     // end token of the record stream (sat index 2^20-1 is reserved)

struct Item { float p[3]; u32 sure[SV_W], mb[SV_W], i, k, n; bool last; };   // one (sat, step) + table row; n = maybe count
struct Tok { u32 sure[SV_W], i, k, j; bool v, first, end, last; };       // one maybe test, or one empty item
struct Edge { u32 up[SV_W], dn[SV_W], i, k; bool last; };                // visibility change

static float f32(u32 u) { union { u32 u; float f; } c; c.u = u; return c.f; }   // raw bits -> float

static void pos(const Rec* rb, const Job* jb, const u32 tin[NC][SV_W], const u32 tmb[NC][SV_W], u32 nb,
                u32 ka, u32 kmax, hls::stream<Item>& out) {
  for (u32 k = ka; k <= kmax; k++)
    for (u32 i = 0; i < B; i++) {
#pragma HLS PIPELINE II=2
      Item it; u32 cell = 0; it.i = i; it.k = k; it.last = false;   // k == kmax: all off => owned passes close
      bool ok = i < nb && k < kmax && sv_itrs(&rb[i], k, jb, it.p, &cell);
      it.n = 0u;
      for (int w = 0; w < SV_W; w++) {
        it.sure[w] = ok ? tin[cell][w] : 0u; it.mb[w] = ok ? tmb[cell][w] : 0u;
        for (int b = 0; b < 32; b++) it.n += it.mb[w] >> b & 1u;
      }
      out.write(it);
    }
  Item e; e.last = true; out.write(e);
}

static void scan(const Sta* sta, const float mask[SV_NS][360], hls::stream<Item>& in, hls::stream<Tok>& out) {
  Item it; u32 m[SV_W] = {0u, 0u, 0u, 0u}, left = 0u;
  for (bool more = false;;) {                                   // one cycle per maybe test, or per empty item
#pragma HLS PIPELINE II=1
    bool first = !more;
    if (first) {
      it = in.read();
      if (it.last) { Tok t; t.last = true; out.write(t); break; }
      for (int w = 0; w < SV_W; w++) m[w] = it.mb[w];
      left = it.n;
    }
    int w = m[0] ? 0 : (m[1] ? 1 : (m[2] ? 2 : 3));
    Tok t; t.i = it.i; t.k = it.k; t.first = first; t.last = false; t.j = m[w] ? w * 32 + SV_CTZ(m[w]) : 0u;
    for (int x = 0; x < SV_W; x++) t.sure[x] = it.sure[x];
    t.v = m[w] != 0u && sv_test(&sta[t.j], mask[t.j], it.p);
    bool z0 = m[0] == 0u, z1 = z0 && m[1] == 0u, z2 = z1 && m[2] == 0u;   // clear the lowest set bit of m: a short path
    m[0] &= m[0] - 1u; if (z0) m[1] &= m[1] - 1u; if (z1) m[2] &= m[2] - 1u; if (z2) m[3] &= m[3] - 1u;
    more = left > 1u; left = left ? left - 1u : 0u; t.end = !more;        // the loop decision uses only the counter
    out.write(t);
  }
}

static void bits(hls::stream<Tok>& in, hls::stream<Edge>& es) {
  u32 prev[B][SV_W], cur[SV_W];
#pragma HLS ARRAY_PARTITION variable=prev type=complete dim=2
  for (int i = 0; i < B; i++) for (int w = 0; w < SV_W; w++) prev[i][w] = 0u;
  for (;;) {
#pragma HLS PIPELINE II=1
#pragma HLS DEPENDENCE variable=prev type=inter dependent=false
    Tok t = in.read();
    if (t.last) { Edge e; e.last = true; es.write(e); break; }
    for (int w = 0; w < SV_W; w++)
      cur[w] = (t.first ? t.sure[w] : cur[w]) | (t.v && (int)(t.j >> 5) == w ? 1u << (t.j & 31) : 0u);
    if (t.end) {
      Edge e; u32 any = 0u; e.i = t.i; e.k = t.k; e.last = false;
      for (int w = 0; w < SV_W; w++) {
        e.up[w] = cur[w] & ~prev[t.i][w]; e.dn[w] = prev[t.i][w] & ~cur[w];
        any |= e.up[w] | e.dn[w]; prev[t.i][w] = cur[w];
      }
      if (any) es.write(e);
    }
  }
}

static void edge(u32 s, u32 g, u32 K0, u32 K1, hls::stream<Edge>& es, hls::stream<u64>& out) {
  u32 own[B][SV_W], aos[B][SV_NS];                               // same rules as sv_window
  for (int i = 0; i < B; i++) for (int w = 0; w < SV_W; w++) own[i][w] = 0u;
  for (;;) {
    Edge e = es.read();
    if (e.last) break;
    for (int w = 0; w < SV_W; w++) {
      u32 up = (e.k >= K0 && e.k < K1) ? e.up[w] : 0u, dn = e.dn[w] & own[e.i][w];
      for (u32 m = up; m != 0u; m &= m - 1u) aos[e.i][w * 32 + SV_CTZ(m)] = e.k;
      for (u32 m = dn; m != 0u; m &= m - 1u) {
        u32 j = w * 32 + SV_CTZ(m);
        out.write(sv_rec(s + e.i, g * SV_NS + j, aos[e.i][j] - K0, e.k - aos[e.i][j]));
      }
      own[e.i][w] = (own[e.i][w] | up) & ~dn;
    }
  }
  out.write(LAST);
}

static void store(hls::stream<u64>& in, u64* out, u32 cap, u32* n) {
  for (u32 c = *n;;) {
#pragma HLS PIPELINE II=1
    u64 x = in.read();
    if (x == LAST) { *n = c; break; }
    if (c < cap) out[c] = x;
    c++;
  }
}

static void batch(const Rec* rb, const Job* jb, const Sta* sta, const float mask[SV_NS][360],
                  const u32 tin[NC][SV_W], const u32 tmb[NC][SV_W], u32 nb, u32 s, u32 g, u32 K0, u32 K1,
                  u32 ka, u32 kmax, u64* out, u32 cap, u32* n) {
#pragma HLS DATAFLOW
  hls::stream<Item> a("a"); hls::stream<Tok> t("t"); hls::stream<Edge> e("e"); hls::stream<u64> o("o");
#pragma HLS STREAM variable=a depth=16
#pragma HLS STREAM variable=e depth=64
  pos(rb, jb, tin, tmb, nb, ka, kmax, a);                         // linear chain: no fork, no join
  scan(sta, mask, a, t);
  bits(t, e);
  edge(s, g, K0, K1, e, o);
  store(o, out, cap, n);
}

// Precondition: all sats in [s0, s1) have the same band (sat.bin is sorted by band).
// Argument names are lower case and not HDL keywords, so the register names stay the same in PYNQ.
// The depth values are for co-simulation only: a job with 1 group, 1 band, and not more than 64 sats.
extern "C" void sv_hls(const u64* job, const u64* sat, const u32* grp, const u32* tab, u32 s0, u32 s1,
                       u32 g, u32 k0, u32 k1, u64* recs, u32 cap, u32* n_out) {
#pragma HLS INTERFACE m_axi port=job offset=slave bundle=gmem0 depth=5
#pragma HLS INTERFACE m_axi port=sat offset=slave bundle=gmem0 depth=1344
#pragma HLS INTERFACE m_axi port=recs offset=slave bundle=gmem0 depth=65536
#pragma HLS INTERFACE m_axi port=grp offset=slave bundle=gmem1 depth=47872
#pragma HLS INTERFACE m_axi port=tab offset=slave bundle=gmem1 depth=129600
#pragma HLS INTERFACE s_axilite port=s0
#pragma HLS INTERFACE s_axilite port=s1
#pragma HLS INTERFACE s_axilite port=g
#pragma HLS INTERFACE s_axilite port=k0
#pragma HLS INTERFACE s_axilite port=k1
#pragma HLS INTERFACE s_axilite port=cap
#pragma HLS INTERFACE s_axilite port=n_out
#pragma HLS INTERFACE s_axilite port=return
  static Job jb; static Rec rb[B]; static Sta sta[SV_NS]; static float mask[SV_NS][360];
  u32 tin[NC][SV_W], tmb[NC][SV_W];    // 2 x 16,200 x 128 bit -> 16 URAM. Not static: a URAM cannot have start values
#pragma HLS AGGREGATE variable=rb
#pragma HLS BIND_STORAGE variable=rb type=ram_1p impl=lutram
#pragma HLS AGGREGATE variable=sta
#pragma HLS ARRAY_RESHAPE variable=tin type=complete dim=2
#pragma HLS ARRAY_RESHAPE variable=tmb type=complete dim=2
#pragma HLS BIND_STORAGE variable=tin type=ram_1p impl=uram
#pragma HLS BIND_STORAGE variable=tmb type=ram_1p impl=uram
  u64 j0 = job[0], j1 = job[1], j2 = job[2];
  jb.n_sat = (u32)j0; jb.n_grp = (u32)(j0 >> 32); jb.n_step = (u32)j1; jb.tail = (u32)(j1 >> 32);
  jb.dt_min = f32((u32)j2); jb.n_band = (u32)(j2 >> 32); jb.gmst0 = job[3]; jb.dgmst = job[4];
  const u32* gw = grp + g * (SV_NS * 374);                      // Grp: 128 x 14 words Sta, 128 x 360 words mask
  for (u32 j = 0; j < SV_NS; j++) {
    float v[14]; Sta t;
    for (u32 x = 0; x < 14; x++) v[x] = f32(gw[j * 14 + x]);
    for (u32 x = 0; x < 3; x++) { t.g[x] = v[x]; t.e[x] = v[3 + x]; t.n[x] = v[6 + x]; t.u[x] = v[9 + x]; }
    t.smin = v[12]; t.smax = v[13]; sta[j] = t;
  }
  for (u32 j = 0; j < SV_NS; j++)
    for (u32 x = 0; x < 360; x++) mask[j][x] = f32(gw[SV_NS * 14 + j * 360 + x]);
  const u32* tw = tab + ((u32)sat[s0 * 21 + 20] * jb.n_grp + g) * (2 * NC * SV_W);   // Rec.band: word 20 of 21
  for (u32 c = 0; c < 2 * NC; c++) {                            // Tab: NC rows of sure bits, NC rows of maybe bits
#pragma HLS PIPELINE
    for (u32 w = 0; w < SV_W; w++) { u32 v = tw[c * SV_W + w]; if (c < NC) tin[c][w] = v; else tmb[c - NC][w] = v; }
  }
  u32 kmax = k1 + jb.tail < jb.n_step ? k1 + jb.tail : jb.n_step, ka = k0 ? k0 - 1u : 0u, n = 0;
  for (u32 s = s0; s < s1; s += B) {
    u32 nb = s1 - s < B ? s1 - s : B;
    for (u32 i = 0; i < nb; i++) {
      const u64* q = sat + (s + i) * 21; Rec r;
      for (u32 x = 0; x < 3; x++) { r.a0[x] = q[x]; r.da[x] = q[3 + x]; }
      for (u32 x = 0; x < NF / 2; x++) { u64 v = q[6 + x]; r.f[2 * x] = f32((u32)v); r.f[2 * x + 1] = f32((u32)(v >> 32)); }
      r.band = (u32)q[20]; r.pad = 0u; rb[i] = r;
    }
    batch(rb, &jb, sta, mask, tin, tmb, nb, s, g, k0, k1, ka, kmax, recs, cap, &n);
  }
  *n_out = n;
}
