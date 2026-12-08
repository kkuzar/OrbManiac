"""Mac-only stand-in for PYNQ (like fpga/hls/mock/hls_stream.h for HLS). Used by py/tests/test_pass.py::test_fpga_host.
Each sv_hls lane runs the HLS C simulation kernel (fpga/hls/sv_hls.cpp as the shared library $SV_HLS_LIB) when the
host sets ap_start. Buffer addresses are host addresses. It checks the logic of svfpga.py, not speed."""
import ctypes, os
import numpy as np

PTR, U32 = ('job', 'sat', 'grp', 'tab'), ('s0', 's1', 'g', 'k0', 'k1')


class Buf(np.ndarray):                                  # pynq.allocate buffer: device address = host address
    device_address = property(lambda self: self.ctypes.data)
    def sync_to_device(self): pass
    def sync_from_device(self): pass


def allocate(shape, dtype):
    return np.zeros(shape, dtype).view(Buf)


class Lane:
    def __init__(self, lib):
        self.lib, self.register_map, self.started = lib, type('RegisterMap', (), {})(), False
        self.register_map.n_out = 0

    def read(self, off):                                # control register: not idle once after a start, then idle
        assert off == 0
        busy, self.started = self.started, False
        return 0 if busy else 4

    def write(self, off, v):                            # ap_start: run the call now
        assert (off, v) == (0, 1)
        r, n = vars(self.register_map), ctypes.c_uint32(0)
        adr = lambda k: ctypes.c_void_p(r[k + '_1'] | r[k + '_2'] << 32)
        self.lib.sv_hls(*map(adr, PTR), *(ctypes.c_uint32(r[k]) for k in U32), adr('recs'), ctypes.c_uint32(r['cap']),
                        ctypes.byref(n))
        self.register_map.n_out, self.started = n.value, True


class Overlay:
    def __init__(self, bit, lanes=2):
        lib = ctypes.CDLL(os.environ['SV_HLS_LIB'])
        self.ip_dict = {f'sv_hls_{i}': {} for i in range(lanes)}
        for k in self.ip_dict: setattr(self, k, Lane(lib))
