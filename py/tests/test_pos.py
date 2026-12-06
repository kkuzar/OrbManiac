"""Core and host checks without a backend: float32 position error, radius bounds, catalog formats."""
import ctypes, json
import numpy as np
from sgp4 import exporter
from sgp4.api import Satrec, jday
from sv.prep import REC, alive, bounds, is_leo, load_sats, pack
from conftest import CAT, T0

JD, FR = jday(*T0)


def leo():   # (pure-Python Satrec for the host, C++ Satrec for the float64 reference) for each LEO record
    return [(m, c) for (_, m), (_, c) in zip(load_sats(CAT), load_sats(CAT, Satrec)) if is_leo(m)]


def age(m, days=0.0):   # minutes from the epoch of m to the job start + days
    return ((JD - m.jdsatepoch) + (FR - m.jdsatepochF) + days) * 1440


def test_position_error(lib):   # float32 core vs float64 python-sgp4 over 15 days
    dt, pairs = 1 / 60.0, leo()
    err, p = [], (ctypes.c_float * 3)()
    for m, c in pairs[::50] + [x for x in pairs if x[0].isimp][:1]:         # + one isimp record (short drag model)
        r = np.zeros(1, REC); r[0] = (*pack(m, age(m), dt), 0, 0)
        for k in range(0, 15 * 86400, 86400 // 8):
            e = lib.sv_pos_c(r.ctypes.data_as(ctypes.c_void_p), ctypes.c_uint32(k), ctypes.c_float(dt), p)
            e64, p64, _ = c.sgp4(JD, FR + k / 86400)
            if not alive(m, age(m, k / 86400)): e64 = 2                     # the core rule for error 2
            assert (e == 0) == (e64 == 0)
            if e == 0: err.append(np.linalg.norm(np.array(p64) - np.array(p[:])))
    err = np.array(err)
    assert len(err) > 1000 and np.median(err) < 0.01 and err.max() < 0.2      # km


def test_radius_bounds():   # prep bounds vs the float64 radius each 60 s over 15 days
    pairs, dd = sorted(leo(), key=lambda x: x[0].bstar), np.arange(0, 15, 60 / 86400)
    for m, c in pairs[:20] + pairs[-20:] + pairs[::500]:                    # orbits that grow, that decay, and others
        lo, hi, _ = bounds(m, JD, FR, 15)
        e, r, _ = c.sgp4_array(np.full(dd.size, JD), FR + dd)
        rn = np.linalg.norm(r[(e == 0) & alive(m, age(m, dd))], axis=1)
        assert rn.size == 0 or (lo <= rn.min() and rn.max() <= hi)


def test_catalog_formats(tmp_path):   # OMM JSON and 3LE give the same satellites. A bad OMM record is skipped.
    ms = [m for m, _ in leo()[::50]]
    (tmp_path / 'c.json').write_text(json.dumps([exporter.export_omm(m, 'X') for m in ms] + [{'NORAD_CAT_ID': 1}]))
    (tmp_path / 'c.tle').write_text(''.join('X\n%s\n%s\n' % exporter.export_tle(m) for m in ms))
    for name in ('c.json', 'c.tle'):
        out = load_sats(tmp_path / name)
        assert [i for i, _ in out] == [m.satnum for m in ms]
        for (_, a), m in zip(out, ms): assert np.allclose(a.sgp4(JD, FR)[1], m.sgp4(JD, FR)[1], atol=0.02)   # km
