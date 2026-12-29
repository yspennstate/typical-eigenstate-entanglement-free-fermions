"""The 1/V^4 term of the variance for any finite set of integers, by contracting momenta.

For a pairing pi of the m + n positions of two cycles, the number of choices of sites with the differences in
every block adding to zero is
    N_pi = P^(-blocks) sum_k prod_positions F(k_block(i) - k_block(i-1)),   F(q) = sum_{x in A} e(qx/P),
for any modulus P above every possible block sum. One momentum can be set to zero by translation, so eight
positions need sums over three momenta only: seconds instead of |A|^8 terms.
"""
from fractions import Fraction

import numpy as np


def pairings(items):
    if not items:
        yield []
        return
    first = items[0]
    for k in range(1, len(items)):
        rest = items[1:k] + items[k + 1:]
        for tail in pairings(rest):
            yield [(first, items[k])] + tail


def joining(m, n):
    return [p for p in pairings(list(range(m + n))) if any(min(b) < m <= max(b) for b in p)]


def count(K, part, m, n):
    """N_pi for one pairing; K[a, b] = F(b - a)."""
    P = len(K)
    block = {i: j for j, b in enumerate(part) for i in b}
    names = 'abcd'
    subs, ops = [], []
    for start, length in ((0, m), (m, n)):
        for i in range(length):
            p, q = block[start + (i - 1) % length], block[start + i]
            if p == 0 and q == 0:
                subs.append('')
                ops.append(K[0, 0])
            elif p == 0:
                subs.append(names[q])
                ops.append(K[0])
            elif q == 0:
                subs.append(names[p])
                ops.append(K[:, 0])
            else:
                subs.append(names[p] + names[q])
                ops.append(K)
    value = np.einsum(','.join(subs) + '->', *ops, optimize=True)
    return int(round(float(value.real) / P ** (len(part) - 1)))


def momenta_matrix(A, P):
    F = np.exp(2j * np.pi * np.outer(np.arange(P), A) / P).sum(axis=1)
    q = np.arange(P)
    return F[(q[None, :] - q[:, None]) % P]


def energy(A):
    r = {}
    for a in A:
        for b in A:
            r[a - b] = r.get(a - b, 0) + 1
    return sum(v * v for v in r.values())


def modulus(A):
    P = 8 * (max(A) - min(A)) + 1
    while any(P % d == 0 for d in range(2, int(P ** 0.5) + 1)) or P < 3:
        P += 1
    return P


def fifth_order(A):
    """(Var T4, Cov(T2, T6), 1/V^4 coefficient of Var S_1)."""
    L = len(A)
    K = momenta_matrix(A, modulus(A))
    t44 = sum(count(K, p, 4, 4) for p in joining(4, 4))
    t26 = sum(count(K, p, 2, 6) for p in joining(2, 6))
    cov24 = -4 * L ** 2 * (5 * energy(A) + 2 * L ** 3)
    c2, c4, c6 = Fraction(-1, 2), Fraction(-1, 12), Fraction(-1, 30)
    return t44, t26, 2 * c2 * c4 * cov24 + c4 * c4 * t44 + 2 * c2 * c6 * t26


def interpolate(points):
    """Coefficients, lowest first, of the polynomial through the points (exact)."""
    n = len(points)
    rows = [[Fraction(x) ** k for k in range(n)] + [y] for x, y in points]
    for col in range(n):
        piv = next(r for r in range(col, n) if rows[r][col])
        rows[col], rows[piv] = rows[piv], rows[col]
        rows[col] = [v / rows[col][col] for v in rows[col]]
        for r in range(n):
            if r != col and rows[r][col]:
                rows[r] = [a - rows[r][col] * b for a, b in zip(rows[r], rows[col])]
    return [rows[r][n] for r in range(n)]


if __name__ == '__main__':
    import time
    t0 = time.time()
    for A, want in (((0, 1, 3, 4, 5, 7, 9, 10, 12), (1713728, 1608930)), ((0, 1, 3, 5, 6, 8, 9, 10, 12), (1715200, 1609914))):
        t44, t26, v = fifth_order(A)
        print(A, 't44', t44, 't26', t26, 'agrees with the direct count:', (t44, t26) == want, 'coefficient', v)
    print('seconds %.1f' % (time.time() - t0))
    values = {}
    for L in range(1, 13):
        values[L] = fifth_order(tuple(range(L)))[2]
        print('interval', L, values[L], flush=True)
    for parity in (0, 1):
        pts = [(L, values[L]) for L in range(1, 13) if L % 2 == parity]
        poly = interpolate(pts)
        print('parity', parity, 'interpolating coefficients, lowest first:', [str(c) for c in poly])
    poly = interpolate([(L, values[L]) for L in range(1, 8)])
    print('degree 6 through L=1..7:', [str(c) for c in poly])
    good = all(sum(c * Fraction(L) ** k for k, c in enumerate(poly)) == values[L] for L in range(8, 13))
    print('predicts L=8..12:', good)
    print('total seconds %.1f' % (time.time() - t0))
