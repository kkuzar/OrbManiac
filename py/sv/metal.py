"""metal: run the input contract on the Apple GPU (MLX). Writes the same pass.bin as svcpu."""
from pathlib import Path
import numpy as np
import mlx.core as mx

SINK = '''
struct AtomSink { device atomic_uint* o; uint cap;
  void push(ulong x) { uint i = atomic_fetch_add_explicit(&o[0], 1u, memory_order_relaxed);
    if (i < cap) { atomic_store_explicit(&o[2 + 2 * i], (uint)x, memory_order_relaxed);
                   atomic_store_explicit(&o[3 + 2 * i], (uint)(x >> 32), memory_order_relaxed); } } };
'''
SRC = '''
  const device Job* jb = (const device Job*)job;
  uint t = thread_position_in_grid.x, g = prm[0], K0 = prm[1], K1 = prm[2], win = prm[3];
  uint s = t % jb->n_sat, k0 = K0 + (t / jb->n_sat) * win;   // neighbour threads: neighbour sats
  if (k0 >= K1) return;
  uint k1 = min(k0 + win, K1), kmax = min(k1 + jb->tail, jb->n_step);
  AtomSink o{out, prm[4]};
  sv_window(jb, (const device Rec*)sat, (const device Grp*)grp, (const device Tab*)tab, s, g, k0, k1, kmax, K0, o);
'''
KERNEL = mx.fast.metal_kernel(name='sv', input_names=['job', 'sat', 'grp', 'tab', 'prm'], output_names=['out'],
                              header=(Path(__file__).parents[2] / 'core/sgp4vis.h').read_text() + SINK,
                              source=SRC, atomic_outputs=True)


def run(d, out, launch=86400, win=3600, cap=1 << 24):
    rd = lambda n: mx.array(np.fromfile(f'{d}/{n}.bin', np.uint32))
    job, sat, grp, tab = rd('job'), rd('sat'), rd('grp'), rd('tab')
    n_sat, n_grp, n_step, n_band = (int(x) for x in np.fromfile(f'{d}/job.bin', np.uint32)[[0, 1, 2, 5]])
    assert (job.size, sat.size, grp.size, tab.size) == (10, 42 * n_sat, 47872 * n_grp, 129600 * n_band * n_grp), \
        'file sizes do not agree with job.bin'
    with open(out, 'wb') as f:
        for g in range(n_grp):
            for K0 in range(0, n_step, launch):
                K1 = min(K0 + launch, n_step)
                while True:
                    o = KERNEL(inputs=[job, sat, grp, tab, mx.array([g, K0, K1, win, cap], mx.uint32)],
                               grid=(n_sat * -(-(K1 - K0) // win), 1, 1), threadgroup=(64, 1, 1),
                               output_shapes=[(2 + 2 * cap,)], output_dtypes=[mx.uint32], init_value=0)[0]
                    n = int(o[0].item())
                    if n <= cap: break
                    cap = n + n // 8                                  # buffer too small: run again
                np.array([K0, n], '<u8').tofile(f)
                np.array(o[2:2 + 2 * n]).view('<u8').tofile(f)
