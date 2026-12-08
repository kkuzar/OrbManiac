"""fetch: download the OMM catalog and the station files. Rate rules: docs/impl/IMPLEMENTATION_PLAN.md section 10.1."""
import os, time, urllib.request, urllib.parse, http.cookiejar
from pathlib import Path

BRAHE = 'https://raw.githubusercontent.com/duncaneddy/brahe/88fc718c409fc424df4218694dab2478f6a39ab0/data/groundstations/'
PROVIDERS = ['atlas', 'aws', 'dsn', 'ksat', 'leaf', 'nen', 'ssc', 'viasat']


def save(out, source, read):
    """Download one catalog with read(). Write it and a sidecar .txt file (source, UTC time)."""
    p = Path(out); p.parent.mkdir(parents=True, exist_ok=True)
    assert not p.exists() or time.time() - p.stat().st_mtime > 7200, f'{p} is less than 2 h old: do not download again'
    data = read()
    assert data.lstrip().startswith(b'[{'), f'{source}: the reply is not an OMM JSON list: {data[:200]!r}'
    p.write_bytes(data); p.with_suffix('.txt').write_text(f'{source} {time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}\n')


def celestrak(out):                            # no account. Active satellites, all orbits (16,927 on 2026-12-05)
    url = 'https://celestrak.org/NORAD/elements/gp.php?GROUP=active&FORMAT=json'
    save(out, 'celestrak active', lambda: urllib.request.urlopen(url).read())


def spacetrack(out):                           # account needed. All on-orbit LEO objects (about 29,000)
    q = ('https://www.space-track.org/basicspacedata/query/class/gp/decay_date/null-val/epoch/%3Enow-10/'
         'MEAN_MOTION/%3E11.25/ECCENTRICITY/%3C0.25/format/json')
    op = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
    def read():
        r = op.open('https://www.space-track.org/ajaxauth/login', urllib.parse.urlencode(
            {'identity': os.environ['SPACETRACK_USER'], 'password': os.environ['SPACETRACK_PASS']}).encode()).read()
        assert b'Failed' not in r, 'Space-Track login failed: check SPACETRACK_USER and SPACETRACK_PASS'
        return op.open(q).read()
    save(out, 'spacetrack leo', read)


def stations(out_dir):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for p in PROVIDERS: urllib.request.urlretrieve(BRAHE + p + '.json', f'{out_dir}/{p}.json')
