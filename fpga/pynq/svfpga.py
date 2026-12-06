"""svfpga: run the input contract on the ZCU104 PL with PYNQ. Writes the same pass.bin as svcpu.
Run as root in the PYNQ venv: python3 svfpga.py IN_DIR OUT_FILE   (OUT_FILE = /dev/null gives the compute time)"""
import sys, time
import numpy as np
from pynq import Overlay, allocate


def run(d, out, bit='sv.bit', launch=86400, chunk=1024, cap=1 << 21):
    ol = Overlay(bit)                                         # sv.hwh must be next to sv.bit
    lanes = [getattr(ol, k) for k in sorted(ol.ip_dict) if k.startswith('sv_hls')]
    def put(ip, name, v):                                     # a 64-bit buffer address uses two registers: _1 low, _2 high
        if hasattr(v, 'device_address'):
            setattr(ip.register_map, name + '_1', v.device_address & 0xFFFFFFFF)
            setattr(ip.register_map, name + '_2', v.device_address >> 32)
        else: setattr(ip.register_map, name, int(v))
    raw = {k: np.fromfile(f'{d}/{k}.bin', np.uint8) for k in ('job', 'sat', 'grp', 'tab')}
    for k, a in raw.items():
        b = allocate(a.shape, np.uint8); b[:] = a; b.sync_to_device(); raw[k] = b
    recs = [allocate((cap,), np.uint64) for _ in lanes]       # one output buffer for each lane
    for ip, r in zip(lanes, recs):
        for k, v in dict(raw, recs=r, cap=cap).items(): put(ip, k, v)
    n_sat, n_grp, n_step = (int(x) for x in raw['job'].view(np.uint32)[:3])
    band = raw['sat'].view(np.uint32).reshape(n_sat, 42)[:, 40]     # Rec.band: word 40 of 42
    cuts = np.flatnonzero(np.diff(band)) + 1
    calls = [dict(s0=s0, s1=min(s0 + chunk, b), g=g, k0=k0, k1=min(k0 + launch, n_step))
             for g in range(n_grp) for k0 in range(0, n_step, launch)                # one call: one launch block and
             for a, b in zip(np.r_[0, cuts], np.r_[cuts, n_sat]) for s0 in range(a, b, chunk)]   # <= chunk sats of one band
    busy, t0 = [None] * len(lanes), time.time()               # the call that each lane does
    with open(out, 'wb') as f:
        while calls or any(busy):
            for i, ip in enumerate(lanes):                    # control register 0: bit 0 = ap_start, bit 2 = ap_idle
                if not ip.read(0) & 4: continue               # this lane is not idle
                if busy[i]:                                   # the call is done: write its block
                    n = int(ip.register_map.n_out)
                    if n > cap: raise RuntimeError(f'{n} passes > cap {cap}: use a larger cap or a smaller chunk')
                    recs[i].sync_from_device()
                    np.array([busy[i]['k0'], n], '<u8').tofile(f); np.asarray(recs[i][:n]).tofile(f)
                busy[i] = calls.pop() if calls else None      # any idle lane takes the next call
                if busy[i]:
                    for k, v in busy[i].items(): put(ip, k, v)
                    ip.write(0, 1)
                    while ip.read(0) & 4: pass                # wait until the call has started
    print(f'{len(lanes)} lanes, {time.time() - t0:.1f} s')


if __name__ == '__main__':
    run(sys.argv[1], sys.argv[2])
