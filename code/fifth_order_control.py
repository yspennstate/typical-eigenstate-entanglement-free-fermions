"""Control for fifth_order_homometric.py: the same partition sum, with differences taken mod V,
against the covariance over all 2^V sign choices."""
import itertools

import numpy as np

from fifth_order_homometric import KAPPA, even_partitions


def by_partitions(A, V, m, n):
    N = m + n
    parts = [p for p in even_partitions(list(range(N))) if any(min(b) < m <= max(b) for b in p)]
    letters = np.array(list(itertools.product(A, repeat=N)), dtype=np.int16).T
    d = [letters[i] - letters[i + 1] for i in range(m - 1)] + [letters[m - 1] - letters[0]]
    d += [letters[m + i] - letters[m + i + 1] for i in range(n - 1)] + [letters[N - 1] - letters[m]]
    total = 0.0
    for part in parts:
        ok = True
        weight = 1
        for block in part:
            ok = ok & (sum(d[i] for i in block) % V == 0)
            weight *= KAPPA[len(block)]
        total += weight * np.count_nonzero(ok) * float(V) ** (len(part) - N)
    return total


def by_enumeration(A, V, m, n):
    signs = np.array(list(itertools.product((-1.0, 1.0), repeat=V)))
    x = np.array(A)
    waves = np.exp(2j * np.pi * np.outer(np.arange(V), (x[:, None] - x[None, :]).ravel() % V) / V)
    M = (signs @ waves).reshape(-1, len(A), len(A)) / V
    w = np.linalg.eigvalsh(M)
    a, b = (w ** m).sum(axis=1), (w ** n).sum(axis=1)
    return float(np.mean(a * b) - a.mean() * b.mean())


if __name__ == '__main__':
    for A, V in (((0, 1, 3, 4, 7), 11), ((0, 1, 2, 5, 9), 13)):
        for mn in ((4, 4), (2, 6)):
            p, e = by_partitions(A, V, *mn), by_enumeration(A, V, *mn)
            print(A, 'V', V, mn, 'partitions %.12e enumeration %.12e relative difference %.1e' % (p, e, abs(p - e) / abs(e)))
