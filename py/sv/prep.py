"""prep: catalog + stations + masks -> job.bin, sat.bin, grp.bin, tab.bin, meta.json (the input contract)."""
import json, math
from pathlib import Path
import numpy as np
from sgp4 import omm
from sgp4.api import jday
from sgp4.model import Satrec
from skyfield.api import load
from skyfield.sgp4lib import theta_GMST1982

TAU, RE, NB, NL, NS, W = 2 * math.pi, 6378.135, 90, 180, 128, 4
F = ('T0 NODECF CC1 BC4 BC5 T2COF T3COF T4COF T5COF OMGCOF ETA XMCOF DELMO D2 D3 D4 SINMAO '
     'NO AO ECCO INCLO SINIO COSIO AYCOF XLCOF CON41 X1MTH2 X7THM1').split()
REC = np.dtype([('a0', '<u8', 3), ('da', '<u8', 3), ('f', '<f4', len(F)), ('band', '<u4'), ('pad', '<u4')])  # 168 B
STA = np.dtype([(k, '<f4', 3) for k in 'genu'] + [('smin', '<f4'), ('smax', '<f4')])       # 56 B
GRP = np.dtype([('sta', STA, NS), ('mask', '<f4', (NS, 360))])                            # 191,488 B
TAB = np.dtype([('in', '<u4', (NB * NL, W)), ('mb', '<u4', (NB * NL, W))])                 # 518,400 B
JOB = np.dtype([('n_sat', '<u4'), ('n_grp', '<u4'), ('n_step', '<u4'), ('tail', '<u4'),
                ('dt_min', '<f4'), ('n_band', '<u4'), ('gmst0', '<u8'), ('dgmst', '<u8')])  # 40 B


def bam(x):  # radians -> binary angle (2^64 = 2*pi)
    return int((x / TAU) % 1.0 * 2.0**64) & (2**64 - 1)


def load_sats(path, cls=Satrec):
    """OMM JSON (CelesTrak or Space-Track) or 3-line TLE (3LE) -> list of (norad_id, Satrec)."""
    text = Path(path).read_text()
    if not text.lstrip().startswith('['):                           # 3LE: name, line 1, line 2
        L = [x for x in text.splitlines() if x.strip()]
        return [(s.satnum, s) for s in (cls.twoline2rv(L[i + 1], L[i + 2]) for i in range(0, len(L), 3))]
    out, rows = [], json.loads(text)
    for f in rows:
        try: s = cls(); omm.initialize(s, f); out.append((int(f['NORAD_CAT_ID']), s))
        except (KeyError, TypeError, ValueError): pass              # a field is missing, null, or malformed
    if len(out) < len(rows): print(f'load_sats: skipped {len(rows) - len(out)} bad OMM records of {len(rows)}')
    return out


def is_leo(s):  # LEO rule of this tool: > 11.25 rev/day and e < 0.25; near-earth SGP4 only
    return s.no_kozai * 1440 / TAU > 11.25 and s.ecco < 0.25 and s.method == 'n' and s.error == 0


def alive(s, t):
    """False if the SGP4 drag model has put the mean apogee below the ground at t minutes from the epoch.
    The core returns error 2 for such a step. Vallado SGP4 does not stop there, but its positions have no meaning."""
    x = 1 - s.cc1 * t - s.d2 * t**2 - s.d3 * t**3 - s.d4 * t**4
    return (x > 0) & ((s.xke / s.no_unkozai) ** (2 / 3) * x * x * (1 + s.ecco) >= 1)


def bounds(s, jd, fr, days):
    """One satellite in the job: lowest radius, highest radius (km), lowest angular rate at apogee (rad/min).
    Source: SGP4 mean elements at the epoch and about once a day in the job. 30 km covers the periodic terms."""
    q, err = [((s.xke / s.no_unkozai) ** (2 / 3), s.ecco, s.no_unkozai)], False
    for x in np.linspace(0, days, int(days) + 2):
        err = not alive(s, (jd - s.jdsatepoch + fr - s.jdsatepochF + x) * 1440) or s.sgp4(jd, fr + x)[0] != 0
        if err: break                                      # decay: the radius can go down to the ground
        q.append((s.am, s.em, s.nm))
    a, e, n = np.array(q).T
    return (RE if err else RE * (a * (1 - e)).min() - 30, RE * (a * (1 + e)).max() + 30,
            (n * np.sqrt(1 - e) / (1 + e) ** 1.5).min())


def pack(s, t0_min, dt_min):
    g = lambda k: 0.0 if s.isimp else getattr(s, k)       # terms Vallado skips when isimp == 1
    v = dict(T0=t0_min, NODECF=s.nodecf, CC1=s.cc1, BC4=s.bstar * s.cc4, BC5=s.bstar * g('cc5'),
             T2COF=s.t2cof, T3COF=g('t3cof'), T4COF=g('t4cof'), T5COF=g('t5cof'),
             OMGCOF=g('omgcof'), ETA=s.eta, XMCOF=g('xmcof'), DELMO=s.delmo, D2=g('d2'),
             D3=g('d3'), D4=g('d4'), SINMAO=s.sinmao, NO=s.no_unkozai,
             AO=(s.xke / s.no_unkozai) ** (2 / 3), ECCO=s.ecco, INCLO=s.inclo,
             SINIO=math.sin(s.inclo), COSIO=math.cos(s.inclo), AYCOF=s.aycof, XLCOF=s.xlcof,
             CON41=s.con41, X1MTH2=s.x1mth2, X7THM1=s.x7thm1)
    a = [(s.mo, s.mdot), (s.argpo, s.argpdot), (s.nodeo, s.nodedot)]
    return ([bam(x + r * t0_min) for x, r in a], [bam(r * dt_min) for _, r in a], [v[k] for k in F])


def load_stations(paths):
    """Brahe-style GeoJSON points [lon, lat, height above the WGS-84 ellipsoid in m] -> (key, lat_deg, lon_deg, alt_km)."""
    out = []
    for p in paths:
        for ft in json.loads(Path(p).read_text())['features']:
            c = ft['geometry']['coordinates']
            out.append((ft['properties'].get('provider', Path(p).stem) + ':' + ft['properties']['name'],
                        c[1], c[0], (c[2] if len(c) > 2 else 0.0) / 1000.0))
    return out


def load_masks(path, st):
    """masks.json -> one array of 360 minimum elevations (degrees) for each station. Default: 5 degrees."""
    m = json.loads(Path(path).read_text()) if path else {}
    assert set(m) <= {s[0] for s in st}, f'masks: unknown station keys {sorted(set(m) - {s[0] for s in st})}'
    out = [np.asarray(m.get(s[0], 5.0), float) for s in st]
    for s, v in zip(st, out):
        assert v.shape in ((), (360,)) and (v >= 0).all() and (v <= 90).all(), f'mask {s[0]}: 1 or 360 numbers in [0, 90]'
    return [np.broadcast_to(v, (360,)) for v in out]


def station(lat, lon, alt):
    """WGS-84 geodetic -> ECEF km, ENU unit vectors, geocentric unit vector, radius, up tilt."""
    a, e2 = 6378.137, 0.00669437999014
    p, l = math.radians(lat), math.radians(lon)
    N = a / math.sqrt(1 - e2 * math.sin(p) ** 2)
    g = np.array([(N + alt) * math.cos(p) * math.cos(l), (N + alt) * math.cos(p) * math.sin(l),
                  (N * (1 - e2) + alt) * math.sin(p)])
    u = np.array([math.cos(p) * math.cos(l), math.cos(p) * math.sin(l), math.sin(p)])
    e = np.array([-math.sin(l), math.cos(l), 0.0])
    rho = np.linalg.norm(g)
    return g, e, np.cross(u, e), u, g / rho, rho, math.acos(min(1.0, float(u @ g / rho)))


def tables(geo, rho, tilt, el_min, el_max, r_min, r_max):
    """Conservative cell tables. sure: visible from every point of the cell; maybe: test needed."""
    bl = np.radians(np.arange(NB) * 2 - 89.0)[:, None]
    ll = np.radians(np.arange(NL) * 2 - 179.0)[None, :]
    c = np.stack([np.cos(bl) * np.cos(ll), np.cos(bl) * np.sin(ll), np.sin(bl) + 0 * ll], -1).reshape(-1, 3)
    th = np.arccos(np.clip(c @ geo.T, -1, 1))                    # cell centre -> station angle
    hd, m = math.radians(1.42), tilt + math.radians(0.01)         # cell half-diagonal, margin
    lam = lambda r, el: np.arccos(np.clip(rho * np.cos(el) / r, -1, 1)) - el
    sure = th + hd <= lam(r_min, el_max + m)
    maybe = (th - hd <= lam(r_max, el_min - m)) & ~sure
    bits = lambda b: np.packbits(np.pad(b, ((0, 0), (0, NS - b.shape[1]))), axis=1,
                                 bitorder='little').view('<u4')
    return bits(sure), bits(maybe)


def prep(cat, station_files, mask_file, t0_utc, days, dt_s, out, keep=lambda i: True, band_km=200.0, band_min=64):
    t0 = load.timescale(builtin=True).utc(*t0_utc)       # t0_utc = (y, m, d, h, mi, s), UTC
    jd, fr = jday(*t0_utc)
    dt_min, n_step = dt_s / 60.0, int(round(days * 86400 / dt_s))
    sats = [(i, s) for i, s in load_sats(cat) if is_leo(s) and keep(i)]
    st = load_stations(station_files)
    assert sats and st, 'no LEO satellites or no stations: check the catalog and the station files'
    assert len(sats) < 2**20 - 1 and len(st) <= 16384 and n_step < 2**30, \
        'contract limits: satellites < 1,048,575, stations <= 16,384, steps < 2^30'
    lo, hi, rate = np.array([bounds(s, jd, fr, days) for _, s in sats]).T    # radius bounds over the job (km)
    # tail >= longest possible pass: horizon arc (polar radius, 0 deg mask) / slowest rate against the earth
    tail = int(np.ceil((2 * (np.arccos(6356.0 / hi) + 0.004) / (rate - TAU / 1436.07)).max() / dt_min)) + 2
    assert tail <= 8191, f'the longest possible pass is {tail} steps, the limit is 8191: use a larger step'
    sats_o = np.argsort(lo, kind='stable'); band, b0 = np.zeros(len(sats), int), 0
    for n in range(1, len(sats_o)):     # greedy altitude bands: width <= band_km, size >= band_min
        if max(hi[sats_o[b0:n + 1]]) - lo[sats_o[b0]] > band_km and n - b0 >= band_min:
            b0 = n; band[n] = band[n - 1] + 1
        else: band[n] = band[n - 1]
    sats, lo, hi, n_band = [sats[k] for k in sats_o], lo[sats_o], hi[sats_o], int(band[-1]) + 1
    recs = np.zeros(len(sats), REC)
    for n, (_, s) in enumerate(sats):
        a0, da, f = pack(s, ((jd - s.jdsatepoch) + (fr - s.jdsatepochF)) * 1440, dt_min)
        recs[n] = (a0, da, f, band[n], 0)
    masks, n_grp = load_masks(mask_file, st), (len(st) + NS - 1) // NS
    grps, tabs = np.zeros(n_grp, GRP), np.zeros((n_band, n_grp), TAB)
    for gi in range(n_grp):
        geo, rho, tilt, emin, emax = [], [], [], [], []
        for j, (_, lat, lon, alt) in enumerate(st[gi * NS:(gi + 1) * NS]):
            g, e, n_, u, gc, r, tl = station(lat, lon, alt)
            md = masks[gi * NS + j]; sm = np.sin(np.radians(md))
            grps[gi]['sta'][j] = (g, e, n_, u, sm.min(), sm.max())
            grps[gi]['mask'][j] = sm
            geo.append(gc); rho.append(r); tilt.append(tl)
            emin.append(math.radians(md.min())); emax.append(math.radians(md.max()))
        for b in range(n_band):
            m = band == b
            tabs[b, gi]['in'], tabs[b, gi]['mb'] = tables(*map(np.array, (geo, rho, tilt, emin, emax)),
                                                          lo[m].min(), hi[m].max())
    th, thd = theta_GMST1982(t0.ut1)
    job = np.array([(len(sats), n_grp, n_step, tail, dt_min, n_band, bam(th), bam(thd * dt_min / 1440))], JOB)
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    for name, a in [('job', job), ('sat', recs), ('grp', grps), ('tab', tabs)]: a.tofile(out / f'{name}.bin')
    (out / 'meta.json').write_text(json.dumps(dict(
        t0_utc=list(t0_utc), dt_s=dt_s, n_step=n_step, sat_ids=[i for i, _ in sats], stations=[s[0] for s in st])))
    return job[0]
