"""Spread of eigenstate entanglement in free fermion chains: variance per site and shape of the law."""
import itertools

import numpy as np

from numerics import Ring, direction, momenta, occupations, S_pair, S_ref


def h(p):
    p = np.clip(p, 1e-300, 1)
    return -p * np.log(p)


def S_plain(bits, L):
    """Number-conserving chain: occupations bits on N momenta, interval of L sites."""
    N = bits.size
    row = np.fft.ifft(bits)                       # row[d] = (1/N) sum_k n_k e^{ikd}
    d = np.arange(L)[:, None] - np.arange(L)[None, :]
    w = np.linalg.eigvalsh(row[d % N])
    return float(np.sum(h(w) + h(1 - w)))


def floor(rho):
    kappa = np.sin(np.pi * rho) / np.pi
    delta = kappa / (2 * rho + kappa)
    return (delta * kappa ** 2 / 4) ** 2


if __name__ == '__main__':
    rng = np.random.default_rng(5)
    print('sign of the pair coefficient, all states at N=10, L=5')
    N, L = 10, 5
    vals = {}
    for bits in itertools.product((0, 1), repeat=N):
        vals[bits] = S_plain(np.array(bits, float), L)
    tot = np.array(list(vals.values()))
    sig = 2 * np.array(list(vals.keys())) - 1
    var = tot.var()
    deg2 = 0.0
    for i, j in itertools.combinations(range(N), 2):
        c = np.mean(tot * sig[:, i] * sig[:, j])
        deg2 += c * c
        if i == 0:
            print('  pair (0,%d) coefficient %.6f' % (j, c))
    worst = max(vals[b[:0] + (1, 1) + b[2:]] - vals[b[:0] + (1, 0) + b[2:]]
                - vals[b[:0] + (0, 1) + b[2:]] + vals[b[:0] + (0, 0) + b[2:]] for b in vals)
    print('  largest mixed difference in modes 0,1: %.6f (claim: negative)' % worst)
    print('  variance %.5f, part carried by pairs %.5f, floor N*c^2 %.6f' % (var, deg2, N * floor(0.5)))

    print('number-conserving chain, L=N/2')
    for N, T in ((32, 20000), (64, 12000), (128, 6000), (256, 2500), (512, 800)):
        x = np.array([S_plain(rng.integers(0, 2, N).astype(float), N // 2) for _ in range(T)])
        c = x - x.mean()
        v = np.mean(c ** 2)
        print('  N %4d  mean/N %.5f  var/N %.5f +- %.5f  skew %+.3f  excess kurtosis %+.3f'
              % (N, x.mean() / N, v / N, v / N * np.sqrt(2 / T), np.mean(c ** 3) / v ** 1.5,
                 np.mean(c ** 4) / v ** 2 - 3), flush=True)

    print('XY chains on N=2L sites')
    for gamma, hz in ((1.0, 0.5), (1.0, 1.0), (1.0, 2.0)):
        for L, T in ((32, 6000), (64, 3000), (128, 1000)):
            V = 2 * L
            ring = Ring(V, range(L))
            ny, nz = direction(V, gamma, hz)
            x, y = np.empty(T), np.empty(T)
            for t in range(T):
                a = occupations(rng, V)
                x[t], y[t] = S_pair(ring, a, ny, nz), S_ref(ring, a)
            print('  gamma %.1f h %.1f N %4d  var/N %.5f  reference %.5f  var(difference) %.5f'
                  % (gamma, hz, V, x.var() / V, y.var() / V, (x - y).var()), flush=True)
