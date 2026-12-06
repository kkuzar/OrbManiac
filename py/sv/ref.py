"""ref: float64 golden passes from the catalog (not from sat.bin). No cell tables, no float32, no windows."""
import json
import numpy as np
from sgp4.api import Satrec, jday
from skyfield.api import load
from skyfield.sgp4lib import theta_GMST1982
from .post import PASS
from .prep import alive, load_masks, load_sats, load_stations, station


def ref(cat, station_files, mask_file, out_dir):
    m = json.loads(open(f'{out_dir}/meta.json').read())
    t0 = load.timescale(builtin=True).utc(*m['t0_utc'])
    jd, fr = jday(*m['t0_utc'])
    dd = np.arange(m['n_step']) * m['dt_s'] / 86400.0
    th = theta_GMST1982(t0.ut1 + dd)[0]; c, s = np.cos(th), np.sin(th)
    fast, slow, st = dict(load_sats(cat, Satrec)), dict(load_sats(cat)), load_stations(station_files)
    sts = [(*station(lat, lon, alt)[:4], np.sin(np.radians(md)))
           for (_, lat, lon, alt), md in zip(st, load_masks(mask_file, st))]
    key, dur = [np.zeros(0, '<u8')], [np.zeros(0, '<u2')]
    for si, sid in enumerate(m['sat_ids']):
        err, r, _ = fast[sid].sgp4_array(np.full(dd.size, jd), fr + dd)
        q = slow[sid]                                           # python-sgp4 has no stop after decay: see alive()
        ok = (err == 0) & alive(q, (jd - q.jdsatepoch + fr - q.jdsatepochF + dd) * 1440)
        r = np.where(ok[:, None], r, 0.0)
        p = np.stack([c * r[:, 0] + s * r[:, 1], -s * r[:, 0] + c * r[:, 1], r[:, 2]], 1)
        for j, (g, e, n, u, sm) in enumerate(sts):
            d = p - g; uu = d @ u; d2 = (d * d).sum(1)
            az = np.degrees(np.arctan2(d @ e, d @ n)) % 360.0
            vis = ok & (uu > 0) & (uu * uu >= sm[np.minimum(az.astype(int), 359)] ** 2 * d2)
            x = np.diff(np.concatenate([[0], vis.view(np.int8), [0]]))
            a, b = np.flatnonzero(x == 1), np.flatnonzero(x == -1)
            key.append((si << 44 | j << 30) + a.astype('<u8')); dur.append((b - a).astype('<u2'))
    x = np.zeros(sum(map(len, key)), PASS); x['key'], x['dur'] = np.concatenate(key), np.concatenate(dur)
    return x                                                    # sorted by key: the loops go up in sat, station, AOS
