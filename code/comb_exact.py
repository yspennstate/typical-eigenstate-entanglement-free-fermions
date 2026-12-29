"""Exact limit on every second site for a paired chain:
s = 3/8 + (1/(8 ln 2)) * average over k of F(theta_k),
F = h((1+|cos(theta/2)|)/2) + h((1+|sin(theta/2)|)/2),
theta_k the angle between n(k) and n(k+pi)."""
import numpy as np


def h_nats(p):
    p = np.clip(p, 1e-300, 1 - 1e-16)
    return -(p * np.log(p) + (1 - p) * np.log1p(-p))


def comb_paired(gamma, h, points=200000):
    k = 2 * np.pi * (np.arange(points) + 0.5) / points

    def n(q):
        y, z = gamma * np.sin(q), h - np.cos(q)
        r = np.hypot(y, z)
        return y / r, z / r

    (y1, z1), (y2, z2) = n(k), n(k + np.pi)
    half = np.arccos(np.clip(y1 * y2 + z1 * z2, -1, 1)) / 2
    F = h_nats((1 + np.abs(np.cos(half))) / 2) + h_nats((1 + np.abs(np.sin(half))) / 2)
    return 3 / 8 + F.mean() / (8 * np.log(2))


if __name__ == '__main__':
    for hh in (0.5, 1.0, 2.0):
        print(hh, comb_paired(1.0, hh))
    import json, os
    from numerics import Ring, direction, occupations, S_pair, LN2, DATA
    V, T, rng = 64, 3000, np.random.default_rng(11)
    ring = Ring(V, range(0, V, 2))
    out = {'V': V, 'samples': T, 'h': [0.25, 0.5, 1.0, 1.5, 2.0, 2.75], 'mean': [], 'sem': []}
    for hh in out['h']:
        ny, nz = direction(V, 1.0, hh)
        v = np.array([S_pair(ring, occupations(rng, V), ny, nz) for _ in range(T)]) / (V // 2) / LN2
        out['mean'].append(float(v.mean()))
        out['sem'].append(float(v.std() / np.sqrt(T)))
        print(hh, round(out['mean'][-1], 5), round(out['sem'][-1], 5), 'formula', round(float(comb_paired(1.0, hh)), 5), flush=True)
    with open(os.path.join(DATA, 'comb.json'), 'w', encoding='utf-8') as fh:
        json.dump(out, fh)
