"""Two-sided certified bounds for s = S_A / (|A| ln 2) from exact moments.

With nu_m = 4^m mu_{2m} and H(t) = h((1 + sqrt t)/2) the entropy per site is
E H(T), T having moments nu_m, supported on [0,1].  Every derivative of H is
negative on (0,1), so for any nodes t_1 < ... < t_n:
  the Hermite interpolant of H at the doubled nodes lies ABOVE H,
  the one that also interpolates H(1) = 0 lies BELOW H.
Integrating the interpolant needs only the moments, so both bounds are rigorous
whatever nodes are used; good nodes are the Gauss nodes of the moments."""
import json, sys
from decimal import Decimal as D, getcontext
from fractions import Fraction

getcontext().prec = 60
LN2 = D(2).ln()


def H(t):
    if t >= 1:
        return D(0)
    p = (1 + t.sqrt()) / 2
    return -(p * p.ln() + (1 - p) * (1 - p).ln())


def dH(t):
    r = t.sqrt()
    p = (1 + r) / 2
    return ((1 - p) / p).ln() / (4 * r)


def solve(A, b):
    n = len(b)
    M = [row[:] + [v] for row, v in zip(A, b)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[piv] = M[piv], M[c]
        for r in range(n):
            if r != c and M[r][c]:
                f = M[r][c] / M[c][c]
                M[r] = [x - f * y for x, y in zip(M[r], M[c])]
    return [M[i][n] / M[i][i] for i in range(n)]


def interpolant_integral(nodes, with_one, nu):
    deg = 2 * len(nodes) + (1 if with_one else 0)
    rows, rhs = [], []
    for t in nodes:
        rows.append([t ** k if k else D(1) for k in range(deg)])
        rhs.append(H(t))
        rows.append([k * t ** (k - 1) if k > 1 else D(k) for k in range(deg)])
        rhs.append(dH(t))
    if with_one:
        rows.append([D(1)] * deg)
        rhs.append(D(0))
    coef = solve(rows, rhs)
    return sum(c * nu[k] for k, c in enumerate(coef))


def gauss_nodes(nu, n, weight_one_minus_t=False):
    """Roots of the degree-n orthogonal polynomial for d nu (or (1-t) d nu)."""
    m = [nu[k] - nu[k + 1] for k in range(len(nu) - 1)] if weight_one_minus_t else nu
    coef = solve([[m[i + j] for j in range(n)] for i in range(n)], [-m[i + n] for i in range(n)])
    def poly(t):
        v = D(1)
        for c in reversed(coef):
            v = v * t + c
        return v

    roots, grid = [], 4000
    for i in range(grid):
        a, b = D(i) / grid, D(i + 1) / grid
        if poly(a) * poly(b) <= 0 and poly(b) != 0:
            for _ in range(140):
                c = (a + b) / 2
                if poly(a) * poly(c) <= 0:
                    b = c
                else:
                    a = c
            roots.append((a + b) / 2)
    assert len(roots) == n, roots
    # short rational nodes keep the certificate readable
    return [D(Fraction(r).limit_denominator(10 ** 8).numerator) /
            D(Fraction(r).limit_denominator(10 ** 8).denominator) for r in roots]


def bounds(mu_even):
    """mu_even = [mu_2, mu_4, ...] as Fractions; returns list of (order, lo, hi)."""
    nu = [D(1)]
    for m, mu in enumerate(mu_even, 1):
        v = Fraction(4) ** m * mu
        nu.append(D(v.numerator) / D(v.denominator))
    out = []
    for M in range(1, len(nu)):
        n_up = (M + 1) // 2
        hi = interpolant_integral(gauss_nodes(nu, n_up), False, nu) / LN2
        n_lo = M // 2
        if n_lo:
            lo = interpolant_integral(gauss_nodes(nu, n_lo, True), True, nu) / LN2
        else:
            lo = interpolant_integral([], True, nu) / LN2
        out.append((M, lo, hi))
    return out


if __name__ == '__main__':
    f = sys.argv[2]
    mu = {}
    for line in open(sys.argv[1], encoding='utf-8'):
        r = json.loads(line)
        if r['kind'] == 'at' and r['f'] == f:
            mu[r['m']] = Fraction(r['value'])
    vals = []
    m = 1
    while m in mu:
        vals.append(mu[m])
        m += 1
    for M, lo, hi in bounds(vals):
        print(f"f={f} moments up to 2x{M}:  {lo:.9f} <= s <= {hi:.9f}   width {hi - lo:.1e}")
