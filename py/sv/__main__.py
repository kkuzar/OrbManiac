"""python -m sv fetch|prep|ref|csv|cmp|metal ... Run it in py/. See docs/impl/IMPLEMENTATION_PLAN.md section 7."""
import argparse, glob, json, sys
from datetime import datetime, timezone
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / 'data'
a = argparse.ArgumentParser(prog='sv'); c = a.add_subparsers(dest='cmd', required=True)
f = c.add_parser('fetch'); f.add_argument('--source', choices=['celestrak', 'spacetrack'], default='celestrak')
for name in ('prep', 'ref'):
    p = c.add_parser(name); p.add_argument('--cat', required=True); p.add_argument('--masks')
    p.add_argument('--stations', default=str(DATA / 'groundstations/*.json')); p.add_argument('--out', required=True)
    if name == 'prep':
        p.add_argument('--start', required=True, help='UTC, e.g. 2026-12-06T00:00:00')
        p.add_argument('--days', type=float, required=True); p.add_argument('--step', type=float, default=1.0)
        p.add_argument('--every', type=int, default=1, help='keep only NORAD ids that are multiples of N')
c.add_parser('csv').add_argument('run'); m = c.add_parser('cmp'); m.add_argument('a'); m.add_argument('b')
c.add_parser('metal').add_argument('run')
x = a.parse_args()
if x.cmd == 'fetch':
    from . import fetch
    getattr(fetch, x.source)(DATA / 'catalog.json'); fetch.stations(DATA / 'groundstations')
elif x.cmd == 'prep':
    from .prep import prep
    assert x.every > 0 and x.days > 0 and x.step > 0, '--every, --days, and --step must be > 0'
    t = datetime.fromisoformat(x.start)
    if t.tzinfo: t = t.astimezone(timezone.utc)                   # a time with a UTC offset becomes UTC
    j = prep(x.cat, sorted(glob.glob(x.stations)), x.masks, (t.year, t.month, t.day, t.hour, t.minute,
             t.second + t.microsecond / 1e6), x.days, x.step, x.out, keep=lambda i: i % x.every == 0)
    print({k: j[k].item() for k in ('n_sat', 'n_grp', 'n_step', 'tail', 'n_band')})
elif x.cmd == 'ref':
    import numpy as np
    from .ref import ref
    r = ref(x.cat, sorted(glob.glob(x.stations)), x.masks, x.out); np.save(f'{x.out}/ref.npy', r); print(len(r), 'passes')
elif x.cmd == 'csv':
    from .post import to_csv
    to_csv(f'{x.run}/pass.bin', json.load(open(f'{x.run}/meta.json')), f'{x.run}/passes.csv')
elif x.cmd == 'cmp':
    import numpy as np
    from .post import decode, compare
    r = compare(*(np.load(p) if p.endswith('.npy') else decode(p) for p in (x.a, x.b)))
    print(r); sys.exit(not r['ok'])                               # exit code 1: the pass sets do not agree
elif x.cmd == 'metal':
    from .metal import run
    run(x.run, f'{x.run}/pass_metal.bin')
