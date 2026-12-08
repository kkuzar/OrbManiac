"""post: decode pass.bin, compare two pass sets, write passes.csv."""
import csv
from datetime import datetime, timedelta
import numpy as np

PASS = np.dtype([('key', '<u8'), ('dur', '<u2')])   # key = sat << 44 | station << 30 | AOS step (30 bits)


def blocks(path):
    """pass.bin -> (kbase, sorted records) for each block."""
    with open(path, 'rb') as f:
        while (h := np.fromfile(f, '<u8', 2)).size:
            yield int(h[0]), np.sort(np.fromfile(f, '<u8', int(h[1])))


def decode(path):
    """pass.bin -> PASS array, sorted by key (satellite, station, AOS step)."""
    k, d = [np.zeros(0, '<u8')], [np.zeros(0, '<u2')]
    for kb, r in blocks(path):
        k.append((r >> 30 << 30) | ((r >> 13 & 0x1FFFF) + kb)); d.append((r & 0x1FFF).astype('<u2'))
    x = np.zeros(sum(map(len, k)), PASS); x['key'], x['dur'] = np.concatenate(k), np.concatenate(d)
    return x[np.argsort(x['key'], kind='stable')]


def compare(a, b, tol=1):
    """a, b: sorted PASS arrays. A pass of a has a match if b has a pass of the same satellite and station
    with AOS and LOS within tol steps. ok: >= 99.99 % in both directions, counts within 0.01 %, no duplicates."""
    def pct(x, y):
        if not len(y): return 0.0
        i, hit = np.searchsorted(y['key'], x['key']), np.zeros(len(x), bool)
        for j in (i - 1, i):                                    # the two nearest keys in y
            j = np.clip(j, 0, len(y) - 1); d = (y['key'][j] - x['key']).astype(np.int64)
            hit |= (np.abs(d) <= tol) & (np.abs(d + y['dur'][j] - x['dur'].astype(np.int64)) <= tol)
        return 100.0 * int(hit.sum()) / max(len(x), 1)
    c = dict(n_a=len(a), n_b=len(b), pct_a_in_b=pct(a, b), pct_b_in_a=pct(b, a),
             dup_a=int((np.diff(a['key']) == 0).sum()), dup_b=int((np.diff(b['key']) == 0).sum()))
    c['ok'] = (min(c['pct_a_in_b'], c['pct_b_in_a']) >= 99.99 and abs(len(a) - len(b)) <= 1e-4 * len(b)
               and c['dup_a'] + c['dup_b'] == 0)
    return c


def to_csv(pass_bin, meta, out):
    """Rows: norad_id, station, aos_utc, los_utc, duration_s. AOS = first visible step, LOS = first step after."""
    ids, names, dt = np.array(meta['sat_ids']), np.array(meta['stations']), meta['dt_s']
    t0 = np.datetime64(datetime(*meta['t0_utc'][:5]) + timedelta(seconds=meta['t0_utc'][5]), 'ms')
    utc = lambda k: np.datetime_as_string(t0 + np.round(k * (dt * 1e3)).astype('timedelta64[ms]'))
    with open(out, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['norad_id', 'station', 'aos_utc', 'los_utc', 'duration_s'])
        for kb, b in blocks(pass_bin):
            for r in np.array_split(b, len(b) // 1000000 + 1):  # 1 million rows at a time: the memory use stays small
                k, n = (r >> 13 & 0x1FFFF) + kb, r & 0x1FFF
                w.writerows(zip(ids[r >> 44], names[r >> 30 & 0x3FFF], utc(k), utc(k + n), n * dt))
