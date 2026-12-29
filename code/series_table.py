"""Assemble ln2 - S/|A| = sum_k c_k f^k from the stored moment polynomials.
The f^7 term of mu_14 is pairings only, i.e. the random Toeplitz moment 325719/10."""
import json
from fractions import Fraction as F
poly = {}
for line in open('../data/moments.jsonl', encoding='utf-8'):
    r = json.loads(line)
    if r['kind'] == 'series':
        poly[r['m']] = {int(k): F(v) for k, v in r['poly'].items()}
poly.setdefault(1, {1: F(1, 4)})
for m, p in [(2, {2: F(1, 6), 3: F(-1, 8)}),
             (3, {3: F(11, 64), 4: F(-3, 8), 5: F(1, 4)}),
             (4, {4: F(227, 960), 5: F(-81, 80), 6: F(3415, 2016), 7: F(-17, 16)}),
             (5, {5: F(415, 1024), 6: F(-5123, 1792), 7: F(123693, 14336), 8: F(-12925, 1008), 9: F(31, 4)})]:
    poly.setdefault(m, p)
poly[7] = {7: F(325719, 10) / 4 ** 7}
toeplitz = {1: F(1), 2: F(8, 3), 3: F(11), 4: F(908, 15), 5: F(415), 6: F(23840, 7)}
for m, g in toeplitz.items():
    assert poly[m][m] == g / 4 ** m, (m, poly[m][m])
for k in range(1, 8):
    c = sum(F(4 ** m, 2 * m * (2 * m - 1)) * poly[m].get(k, 0) for m in range(1, k + 1))
    haar = F(1, k * (k + 1))
    print(f"f^{k}:  XX {str(c):>14} = {float(c):.6f}   random state {str(haar):>6} = {float(haar):.6f}")
