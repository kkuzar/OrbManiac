"""End to end: prep -> backends -> pass sets vs the float64 golden reference (+-1 step)."""
import json, math, os, re, subprocess
import numpy as np
import pytest
from sgp4 import exporter
from sgp4.api import Satrec, WGS72, jday
from skyfield.api import EarthSatellite, load, wgs84
from sv.post import compare, decode
from sv.prep import GRP, JOB, REC, STA, TAB, is_leo, load_masks, load_sats, load_stations, prep
from sv.ref import ref
from conftest import CAT, ROOT, STATIONS, T0

SVCPU = os.environ.get('SV_CPU', str(ROOT / 'rust/target/release/svcpu'))
LAUNCH = 20000                                     # steps per launch block: each test job has 3 or more blocks


def test_contract_sizes():
    assert (JOB.itemsize, REC.itemsize, STA.itemsize, GRP.itemsize, TAB.itemsize) == (40, 168, 56, 191488, 518400)


def eccentric(path):   # 3 synthetic objects at the edge of the LEO filter (longest passes: 44 to 49 min) and 1 in 1000
    jd, fr = jday(*T0)  # real satellites. Then the job has more than 20,000 passes: 99.99 % permits 2 with no match.
    out = [x for i, s in load_sats(CAT, Satrec) if i % 1000 == 1 for x in ('REAL', *exporter.export_tle(s))]
    for n, (e, rev, inc) in enumerate([(0.192, 11.29, 33.0), (0.205, 11.6, 51.0), (0.22, 11.26, 5.0)]):
        s = Satrec(); s.sgp4init(WGS72, 'i', 99001 + n, jd + fr - 2433283.0, 1e-5, 0.0, 0.0, e, math.radians(50),
                                 math.radians(inc), 0.0, rev * math.tau / 1440, math.radians(100))   # epoch: T0 - 1.5 d
        out += ['ECC', *exporter.export_tle(s)]
    path.write_text('\n'.join(out) + '\n'); return str(path)


@pytest.fixture(scope='module', params=['mixed', 'eccentric'])
def job(request, tmp_path_factory):
    d = tmp_path_factory.mktemp(request.param)
    if request.param == 'eccentric':               # 117 stations, default masks, 3 days
        cat, st, masks, days, keep = eccentric(d / 'ecc.tle'), STATIONS, None, 3, lambda i: True
    else:                                          # 2 station groups, 1 jagged mask, 1 flat mask, 1 isimp satellite
        cat, st, masks, days = CAT, STATIONS * 2, str(d / 'masks.json'), 0.5
        open(masks, 'w').write('{"KSAT:Svalbard": [%s], "Aws:Ohio": 10}' % ','.join(str(5 + 10 * (a // 90 % 2)) for a in range(360)))
        isimp = next((i for i, s in load_sats(CAT) if is_leo(s) and s.isimp), 0)
        keep = lambda i: i % 197 == 1 or i == isimp
    prep(cat, st, masks, T0, days, 1.0, d, keep=keep)
    assert request.param == 'mixed' or {99001, 99002, 99003} <= set(json.load(open(d / 'meta.json'))['sat_ids'])
    return d, ref(cat, st, masks, d), cat, st, masks


def check(out, gold):
    c = compare(decode(out), gold)
    assert c['n_a'] > 20000 and c['ok'], c


@pytest.mark.skipif(not os.path.exists(SVCPU), reason='build rust first')
def test_cpu(job):
    d, gold = job[:2]; subprocess.run([SVCPU, d, d / 'cpu.bin', str(LAUNCH)], check=True); check(d / 'cpu.bin', gold)


def test_metal(job):
    pytest.importorskip('mlx.core')
    from sv.metal import run
    d, gold = job[:2]; run(d, d / 'metal.bin', launch=LAUNCH); check(d / 'metal.bin', gold)


@pytest.mark.parametrize('flag', ['-DSV_VANILLA', '-DSV_SYNCWARP'])   # svcuda.exe and svcuda_sync.exe (cuda/build.bat)
def test_cuda_emu(job, tmp_path, flag):   # cuda/svcuda.cu (host and kernel code) on the CPU through cuda/mock/cuda_emu.h
    d, gold = job[:2]; src, exe = tmp_path / 'svcuda.cpp', tmp_path / 'svcuda'
    src.write_text(re.sub(r'(\w+)<<<(.+?), (.+?)>>>\((.*)\);', r'SV_LAUNCH(\2, \3, \1(\4));', (ROOT / 'cuda/svcuda.cu').read_text()))
    subprocess.run(['c++', '-std=c++17', '-O2', flag, '-x', 'c++', '-include', str(ROOT / 'cuda/mock/cuda_emu.h'),
                    '-I', str(ROOT / 'cuda'), str(src), '-o', str(exe)], check=True)
    subprocess.run([exe, d, d / 'cuda.bin', str(LAUNCH)], check=True); check(d / 'cuda.bin', gold)


def test_fpga_host(job, tmp_path, monkeypatch):   # fpga/pynq/svfpga.py on 2 mock PYNQ lanes that run the HLS C simulation
    d, gold = job[:2]; lib = tmp_path / 'libsvhls.so'
    subprocess.run(['c++', '-std=c++14', '-O2', '-shared', '-fPIC', '-Wno-unknown-pragmas', '-I', str(ROOT / 'fpga/hls/mock'),
                    str(ROOT / 'fpga/hls/sv_hls.cpp'), '-o', str(lib)], check=True)
    monkeypatch.setenv('SV_HLS_LIB', str(lib))
    monkeypatch.syspath_prepend(str(ROOT / 'fpga/pynq/mock')); monkeypatch.syspath_prepend(str(ROOT / 'fpga/pynq'))
    from svfpga import run
    run(d, d / 'fpga.bin', launch=LAUNCH, chunk=16); check(d / 'fpga.bin', gold)   # chunk 16: many calls for each lane


def test_golden(job):   # golden pass edges vs Skyfield altaz (other geometry code). Longest pass vs tail.
    d, gold, cat, st, masks = job; m = json.load(open(d / 'meta.json')); ts = load.timescale(builtin=True)
    assert gold['dur'].max() <= np.fromfile(d / 'job.bin', JOB)['tail'][0]
    sats, st = dict(load_sats(cat, Satrec)), load_stations(st); md = load_masks(masks, st)
    jag = gold[(gold['key'] >> 30 & 0x3FFF) == m['stations'].index('KSAT:Svalbard')][:150]
    for key, dur in np.concatenate([gold[np.random.default_rng(1).choice(len(gold), 150, replace=False)], jag]):
        s, j, k, dur = int(key) >> 44, int(key) >> 30 & 0x3FFF, int(key) & 0x3FFFFFFF, int(dur)
        if k == 0 or k + dur >= m['n_step']: continue                       # a pass that the job start or end cuts
        t = ts.utc(*m['t0_utc'][:5], m['t0_utc'][5] + np.array([k - 1, k, k + dur - 1, k + dur]) * m['dt_s'])
        alt, az, _ = (EarthSatellite.from_satrec(sats[m['sat_ids'][s]], ts) - wgs84.latlon(st[j][1], st[j][2], st[j][3] * 1000)).at(t).altaz()
        near = np.array([md[j][(az.degrees.astype(int) + o) % 360] for o in (-1, 0, 1)])   # mask bins around the azimuth
        hi, lo = alt.degrees - near.min(0), alt.degrees - near.max(0)
        assert lo[0] < 0.02 and hi[1] > -0.02 and hi[2] > -0.02 and lo[3] < 0.02           # degrees
