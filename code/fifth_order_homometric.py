"""Exact 1/V^4 term of Var S_a over all eigenstates for a fixed set of integers A in Z/V, V large.

With M = 2 C_A - 1 and T_n = tr M^n, a covariance of two traces is a sum over set partitions of the m+n
positions into even blocks, at least one block meeting both traces:
    Cov(T_m, T_n) = sum_pi kappa(pi) V^(|pi| - m - n) N_pi,
N_pi = number of choices of letters in A with the differences in every block adding to zero.
"""
import itertools
import sys
from fractions import Fraction

import numpy as np

KAPPA = {2: 1, 4: -2, 6: 16, 8: -272}


def even_partitions(items):
    if not items:
        yield []
        return
    first, rest = items[0], items[1:]
    for size in range(1, len(rest) + 1, 2):
        for others in itertools.combinations(rest, size):
            left = [x for x in rest if x not in others]
            for tail in even_partitions(left):
                yield [(first,) + others] + tail


def covariance(A, m, n):
    """Dict: power p of 1/V -> integer coefficient."""
    N, L = m + n, len(A)
    parts = [p for p in even_partitions(list(range(N))) if any(min(b) < m <= max(b) for b in p)]
    tail = min(N, 6)
    grid = np.indices((L,) * tail).reshape(tail, -1)
    values = np.array(A, dtype=np.int16)
    counts = [0] * len(parts)
    for head in itertools.product(A, repeat=N - tail):
        letters = [np.int16(h) for h in head] + [values[g] for g in grid]
        d = [letters[i] - letters[i + 1] for i in range(m - 1)] + [letters[m - 1] - letters[0]]
        d += [letters[m + i] - letters[m + i + 1] for i in range(n - 1)] + [letters[N - 1] - letters[m]]
        for k, part in enumerate(parts):
            ok = True
            # the last block is implied, since all differences add to zero
            for block in part[:-1]:
                total = d[block[0]]
                for i in block[1:]:
                    total = total + d[i]
                ok = ok & (total == 0)
            counts[k] += int(np.count_nonzero(np.broadcast_to(ok, grid.shape[1:])))
    out = {}
    for part, c in zip(parts, counts):
        weight = 1
        for block in part:
            weight *= KAPPA[len(block)]
        p = N - len(part)
        out[p] = out.get(p, 0) + weight * c
    return out


def additive(A):
    r = {}
    for a in A:
        for b in A:
            r[a - b] = r.get(a - b, 0) + 1
    return r


def binom(a, k):
    out = Fraction(1)
    for i in range(k):
        out *= (a - i) / Fraction(i + 1)
    return out


def coefficients(a):
    """S_a = const |A| + c2 T2 + c4 T4 + c6 T6 + ...  (a = 1 is the von Neumann entropy)."""
    if a == 1:
        return Fraction(-1, 2), Fraction(-1, 12), Fraction(-1, 30)
    b2, b4, b6 = binom(a, 2), binom(a, 4), binom(a, 6)
    return (b2 / (1 - a), (b4 - b2 ** 2 / 2) / (1 - a), (b6 - b2 * b4 + b2 ** 3 / 3) / (1 - a))


PAIRS = {
    'six points': ((0, 1, 4, 10, 12, 17), (0, 1, 8, 11, 13, 17)),
    'nine points': ((0, 1, 3, 4, 5, 7, 9, 10, 12), (0, 1, 3, 5, 6, 8, 9, 10, 12)),
}

if __name__ == '__main__':
    A, B = PAIRS[sys.argv[1]]
    L = len(A)
    assert additive(A) == additive(B) and sorted(A) != sorted(max(B) - b for b in B)
    r = additive(A)
    E, E3 = sum(v ** 2 for v in r.values()), sum(v ** 3 for v in r.values())
    res = {}
    for name, X in (('first', A), ('second', B)):
        res[name] = {mn: covariance(X, *mn) for mn in ((2, 2), (2, 4), (4, 4), (2, 6))}
        print(name, X, flush=True)
        for mn, poly in res[name].items():
            print('  Cov', mn, {p: poly[p] for p in sorted(poly)}, flush=True)
        want = {3: 4 * (E3 + 2 * L * E), 4: -4 * L ** 2 * (5 * E + 2 * L ** 3), 5: 16 * L ** 6}
        print('  Cov(2,4) equals the lemma:', res[name][(2, 4)] == want, flush=True)
        print('  Var(T2) equals 2E/V^2 - 2|A|^4/V^3:', res[name][(2, 2)] == {2: 2 * E, 3: -2 * L ** 4}, flush=True)
    for a in (Fraction(1), Fraction(2), Fraction(3, 2)):
        c2, c4, c6 = coefficients(a)
        t = {}
        for name in res:
            c = res[name]
            t[name] = (c2 * c2 * c[(2, 2)].get(4, 0) + 2 * c2 * c4 * c[(2, 4)].get(4, 0)
                       + c4 * c4 * c[(4, 4)].get(4, 0) + 2 * c2 * c6 * c[(2, 6)].get(4, 0))
        print('order', a, '1/V^4 coefficient:', t['first'], t['second'], 'difference', t['first'] - t['second'])
