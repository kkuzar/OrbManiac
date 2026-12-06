import ctypes, glob, os, subprocess
from datetime import timedelta
from pathlib import Path
import pytest
from sgp4.api import Satrec
from sgp4.conveniences import sat_epoch_datetime
from sv.prep import load_sats

ROOT = Path(__file__).resolve().parents[2]
(ROOT / 'runs').mkdir(exist_ok=True)                                     # for --basetemp in pyproject.toml
CAT = os.environ.get('SV_CAT', str(ROOT / 'data/catalog.json'))          # OMM JSON or 3LE
STATIONS = sorted(glob.glob(str(ROOT / 'data/groundstations/*.json')))
_e = sorted(sat_epoch_datetime(s) for _, s in load_sats(CAT, Satrec))
_d = _e[len(_e) // 2].date() + timedelta(days=2)
T0 = (_d.year, _d.month, _d.day, 0, 0, 0)        # test job start: 00:00 UTC, 2 days after the median epoch


@pytest.fixture(scope='session')
def lib(tmp_path_factory):        # core/cpu.cpp as a shared library, for direct calls from Python
    so = tmp_path_factory.mktemp('lib') / 'libsv.so'
    subprocess.run(['c++', '-std=c++17', '-O2', '-shared', '-fPIC', str(ROOT / 'core/cpu.cpp'), '-o', str(so)], check=True)
    return ctypes.CDLL(str(so))
