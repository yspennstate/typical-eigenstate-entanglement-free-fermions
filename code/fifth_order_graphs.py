"""(1) The two counts for an interval as polynomials in its length.
(2) Which gluing graphs separate the homometric nine point pair.

A pairing of the positions of two cycles gives a directed graph: the blocks are its vertices, and position i
is an edge between block(i) and block(i-1) carrying the site x_i.  N_pi counts the flows with values in A.
"""
import itertools
from fractions import Fraction

from fifth_order_fast import count, interpolate, joining, modulus, momenta_matrix

A1, A2 = (0, 1, 3, 4, 5, 7, 9, 10, 12), (0, 1, 3, 5, 6, 8, 9, 10, 12)


def graph(part, m, n):
    block = {i: j for j, b in enumerate(part) for i in b}
    edges = []
    for start, length in ((0, m), (m, n)):
        edges += [(block[start + (i - 1) % length], block[start + i]) for i in range(length)]
    best = min(tuple(sorted((s[a], s[b]) for a, b in edges)) for s in itertools.permutations(range(len(part))))
    reverse = min(tuple(sorted((s[b], s[a]) for a, b in edges)) for s in itertools.permutations(range(len(part))))
    return min(best, reverse)


if __name__ == '__main__':
    for m, n in ((4, 4), (2, 6)):
        pts = []
        for L in range(1, 7):
            K = momenta_matrix(tuple(range(L)), 101)
            pts.append((L, sum(count(K, p, m, n) for p in joining(m, n))))
        poly = interpolate(pts)
        K = momenta_matrix(tuple(range(9)), 101)
        check = sum(count(K, p, m, n) for p in joining(m, n))
        print('interval, traces', (m, n), 'coefficients lowest first', [str(c) for c in poly],
              'predicts L=9:', sum(c * Fraction(9) ** k for k, c in enumerate(poly)) == check)

    K1, K2 = momenta_matrix(A1, modulus(A1)), momenta_matrix(A2, modulus(A2))
    for m, n in ((4, 4), (2, 6)):
        classes = {}
        for p in joining(m, n):
            classes.setdefault(graph(p, m, n), []).append(p)
        total = 0
        for g, parts in sorted(classes.items()):
            d = count(K1, parts[0], m, n) - count(K2, parts[0], m, n)
            total += d * len(parts)
            if d:
                print(' traces', (m, n), 'graph', g, 'pairings', len(parts), 'difference of counts', d)
        print(' traces', (m, n), 'graph classes', len(classes), 'total difference', total)
