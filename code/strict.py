"""s(f) < s_Gauss(f): exact check of the one polynomial inequality used, and
a numerical check of the two-moment bound on a grid.

p(f) = (1-3f)/18 + sum_{j=2}^{7} f^(j-1) c_j(f),
c_j = r^j/((2j+1)(2j+2)) - 1/((j+1)(j+2)),  r = 8/3 - 2f.
All Bernstein coefficients of p on [1/3, 1/2] are positive."""
from fractions import Fraction as F
from math import comb, log, sqrt


def mul(a, b):
    out = [F(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i + j] += x * y
    return out


def add(a, b):
    n = max(len(a), len(b))
    return [(a[i] if i < len(a) else 0) + (b[i] if i < len(b) else 0) for i in range(n)]


def poly(J):
    r, p, rj = [F(8, 3), F(-2)], [F(1, 18), F(-3, 18)], [F(8, 3), F(-2)]
    for j in range(2, J + 1):
        rj = mul(rj, r)
        cj = add([x / ((2 * j + 1) * (2 * j + 2)) for x in rj], [F(-1, (j + 1) * (j + 2))])
        p = add(p, [F(0)] * (j - 1) + cj)
    return p


def bernstein(p, a, b):
    """Coefficients of p(a + (b-a) x) in the Bernstein basis on [0,1]."""
    q = [F(0)]
    for c in reversed(p):
        q = add(mul(q, [a, b - a]), [c])
    n = len(q) - 1
    return [sum(F(comb(i, k), comb(n, k)) * q[k] for k in range(i + 1)) for i in range(n + 1)]


if __name__ == '__main__':
    for J in (6, 7, 8):
        coeffs = bernstein(poly(J), F(1, 3), F(1, 2))
        print('J =', J, 'smallest Bernstein coefficient', float(min(coeffs)), 'all positive:', min(coeffs) > 0)

    def H(t):
        x = (1 + sqrt(t)) / 2
        return -(x * log(x) + (1 - x) * log(1 - x)) if x < 1 else 0.0

    worst = 1.0
    for i in range(1, 5001):
        f = i / 10000
        t, w = 8 * f / 3 - 2 * f * f, 3 / (8 - 6 * f)
        bound = (1 - w) * log(2) + w * H(t)
        gauss = log(2) - (f + (1 - f) * log(1 - f)) / f
        worst = min(worst, (gauss - bound) / f ** 2)
    print('grid: smallest (s_Gauss - bound) ln2 / f^2 =', worst)
    for f in (0.25, 0.5):
        t, w = 8 * f / 3 - 2 * f * f, 3 / (8 - 6 * f)
        print(f, 'two-moment bound on s', ((1 - w) * log(2) + w * H(t)) / log(2),
              'gaussian', 1 - (f + (1 - f) * log(1 - f)) / f / log(2))
