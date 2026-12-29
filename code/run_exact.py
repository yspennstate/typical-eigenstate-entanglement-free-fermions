"""Exact moments mu_{2m}(f) at rational f, and the small-f polynomials.
Writes one JSON line per finished item, so a stopped run keeps its results."""
import sys, json, time
from fractions import Fraction
from flowvol import small_f_moment, moment_at

out = open(sys.argv[1], 'a', encoding='utf-8')
for item in sys.argv[2:]:
    kind, m, *frac = item.split(':')
    m = int(m)
    t = time.time()
    if kind == 'series':
        poly = small_f_moment(m)
        rec = {'kind': kind, 'm': m, 'poly': {str(k): str(v) for k, v in sorted(poly.items())}}
    else:
        p, q = map(int, frac[0].split('/'))
        rec = {'kind': kind, 'm': m, 'f': frac[0], 'value': str(moment_at(m, p, q))}
    rec['seconds'] = round(time.time() - t, 1)
    out.write(json.dumps(rec) + '\n')
    out.flush()
    print(rec, flush=True)
