"""Is the count for every joining even partition of two traces a polynomial in the interval length of
parity (positions - blocks + 1)?  Checked with up to four blocks."""
from fractions import Fraction

from fifth_order_fast import count, momenta_matrix
from fifth_order_homometric import even_partitions


def fit(points, exps):
    n = len(exps)
    rows = [[Fraction(x) ** e for e in exps] + [Fraction(y)] for x, y in points[:n]]
    for col in range(n):
        piv = next(r for r in range(col, n) if rows[r][col])
        rows[col], rows[piv] = rows[piv], rows[col]
        rows[col] = [v / rows[col][col] for v in rows[col]]
        for r in range(n):
            if r != col and rows[r][col]:
                rows[r] = [a - rows[r][col] * b for a, b in zip(rows[r], rows[col])]
    poly = [rows[r][n] for r in range(n)]
    return all(sum(c * Fraction(x) ** e for c, e in zip(poly, exps)) == y for x, y in points[n:])


if __name__ == '__main__':
    mats = {L: momenta_matrix(tuple(range(L)), 101) for L in range(1, 11)}
    for m, n in ((2, 2), (2, 4), (4, 4), (2, 6), (3, 3), (3, 5), (4, 6), (2, 8)):
        N = m + n
        parts = [p for p in even_partitions(list(range(N)))
                 if any(min(b) < m <= max(b) for b in p) and len(p) <= 4]
        bad = 0
        for part in parts:
            d = N - len(part) + 1
            exps = [e for e in range(d, -1, -2)]
            pts = [(L, count(mats[L], part, m, n)) for L in mats if (m + n) * (L - 1) // 2 < 101]
            bad += not fit(pts, exps)
        print('traces', (m, n), 'partitions tested', len(parts), 'failures', bad, 'points per fit', len(pts), flush=True)
