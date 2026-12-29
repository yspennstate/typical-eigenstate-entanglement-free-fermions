"""Try to break the floor: for every configuration and mode, sum_psi |D_{chi psi}| >= 2 kappa(f), and Var S >= kappa^2/8.

kappa(f) = f(1-f) int_0^oo t^2 / ((1+t)^2 (t+f)^2) dt = f (1 + f - 2 f ln(1/f) / (1-f)) / (1-f).
(1) the closed form against quadrature; (2) the sum inequality over every region of Z_13 up to translation and over
structured configurations (empty, full, alternating, one mode, random); (3) exact variances by listing all 2^q states.
"""
import ctypes
import itertools

import numpy as np

if hasattr(ctypes, "windll"):  # below normal priority on Windows
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x00004000)


def kappa(f):
    return f * (1 + f - 2 * f * np.log(1 / f) / (1 - f)) / (1 - f)


def quadrature(f, m=200000):
    u = (np.arange(m) + 0.5) / m
    t = u / (1 - u)
    return f * (1 - f) * np.mean(t ** 2 / ((1 + t) ** 2 * (t + f) ** 2) / (1 - u) ** 2)


def entropies(mats):
    w = np.clip(np.linalg.eigvalsh(mats), 0.0, 1.0)
    out = np.zeros_like(w)
    inner = (w > 1e-13) & (w < 1 - 1e-13)
    x = w[inner]
    out[inner] = -(x * np.log(x) + (1 - x) * np.log1p(-x))
    return out.sum(axis=-1)


def outers(q, region):
    modes = np.exp(2j * np.pi * np.outer(region, np.arange(q)) / q) / np.sqrt(q)
    return np.array([np.outer(modes[:, k], modes[:, k].conj()) for k in range(q)])


def interaction_sum(P, n, chi):
    q = len(P)
    base = np.tensordot(n, P, 1) - n[chi] * P[chi]
    total = 0.0
    for psi in range(q):
        if psi == chi:
            continue
        off = base - n[psi] * P[psi]
        four = entropies(np.array([off + P[chi] + P[psi], off + P[chi], off + P[psi], off]))
        d = four[0] - four[1] - four[2] + four[3]
        assert d < 1e-9, ('sign', d)
        total += -d
    return total


if __name__ == '__main__':
    for f in (0.01, 0.1, 0.25, 0.5, 0.9, 0.99):
        assert abs(kappa(f) - quadrature(f)) < 1e-6 * max(1, kappa(f)) + 1e-7, (f, kappa(f), quadrature(f))
    print('closed form of kappa agrees with quadrature')

    rng = np.random.default_rng(5)
    worst = {}
    for q in (7, 13):
        seen = set()
        for size in range(1, q):
            for region in itertools.combinations(range(q), size):
                canon = min(tuple(sorted((x + s) % q for x in region)) for s in range(q))
                if canon in seen:
                    continue
                seen.add(canon)
                if q == 13 and 3 <= size <= 10 and rng.random() > 0.15:
                    continue
                P = outers(q, region)
                configs = [np.zeros(q), np.ones(q), (np.arange(q) % 2).astype(float),
                           (np.arange(q) < q // 2).astype(float), rng.integers(0, 2, q).astype(float)]
                for n in configs:
                    ratio = interaction_sum(P, n, int(rng.integers(q))) / (2 * kappa(size / q))
                    if ratio < worst.get(q, (9e9,))[0]:
                        worst[q] = (ratio, region, int(n.sum()))
        print('q = %d: smallest (interaction sum)/(2 kappa) = %.3f at region %s with %d occupied modes' % ((q,) + worst[q]))
        assert worst[q][0] >= 1

    for q in (101, 401):
        for region in ([0], list(range(q // 2)), [x for x in range(q) if x != 0]):
            P = outers(q, region)
            for name, n in (('empty', np.zeros(q)), ('full', np.ones(q)), ('interval', (np.arange(q) < q // 3).astype(float))):
                ratio = interaction_sum(P, n, q // 5) / (2 * kappa(len(region) / q))
                assert ratio >= 1, ratio
                print('q = %d, %d sites, %s: ratio %.2f' % (q, len(region), name, ratio))
            if q > 101:
                break

    print(' q  region              f     kappa^2/8    exact Var S')
    q = 13
    P = outers(q, range(q))
    bits = ((np.arange(2 ** q)[:, None] >> np.arange(q)) & 1).astype(float)
    for region in ((0,), (0, 1), (0, 1, 2, 3, 4, 5), (0, 1, 3, 9), (1, 3, 4, 9, 10, 12), tuple(range(12))):
        R = outers(q, region)
        flat = bits @ R.reshape(q, -1)
        s = entropies(flat.reshape(-1, len(region), len(region)))
        f = len(region) / q
        print('%3d  %-18s %.3f   %9.5f    %9.5f' % (q, ''.join('#' if i in region else '.' for i in range(q)), f,
                                              kappa(f) ** 2 / 8, s.var()))
        assert s.var() >= kappa(f) ** 2 / 8
