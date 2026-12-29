"""Figure for the fluctuations: variance per site for four chains, and the shape of the law."""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from fluct import S_plain
from numerics import Ring, direction, occupations, S_pair

HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(17)


def var_err(x):
    v = x.var()
    return v, v * np.sqrt(2.0 / x.size)


out = {}
sizes = (32, 64, 128, 256)
counts = {32: 12000, 64: 8000, 128: 4000, 256: 1500}
series = [('reference', None), (r'XY, $h_z=1/2$', 0.5), (r'XY, $h_z=1$', 1.0), (r'XY, $h_z=2$', 2.0)]
for label, hz in series:
    vals, errs = [], []
    for V in sizes:
        T = counts[V]
        if hz is None:
            x = np.array([S_plain(rng.integers(0, 2, V).astype(float), V // 2) for _ in range(T)])
        else:
            ring = Ring(V, range(V // 2))
            ny, nz = direction(V, 1.0, hz)
            x = np.array([S_pair(ring, occupations(rng, V), ny, nz) for _ in range(T)])
        v, e = var_err(x)
        vals.append(v / V)
        errs.append(e / V)
        print(label, V, v / V, e / V, flush=True)
    out[label] = (vals, errs)

V = 256
x = np.array([S_plain(rng.integers(0, 2, V).astype(float), V // 2) for _ in range(12000)])
z = (x - x.mean()) / np.sqrt(V)
json.dump({'sizes': sizes, 'series': out, 'hist_var': float(z.var())},
          open(os.path.join(HERE, '..', 'data', 'fluct_fig.json'), 'w'))
print('hist var', z.var())

fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.1))
for i, (label, _) in enumerate(series):
    vals, errs = out[label]
    ax[0].errorbar(np.array(sizes) * 1.04 ** (i - 1.5), vals, yerr=errs, marker='o', ms=4, capsize=2, label=label)
ax[0].axhline(0.0198, color='0.5', lw=0.8, ls='--')
ax[0].set_xscale('log', base=2)
ax[0].set_xticks(sizes, [str(v) for v in sizes])
ax[0].set_ylim(0.0, 0.028)
ax[0].set_xlabel(r'$V$')
ax[0].set_ylabel(r'$\mathrm{Var}\,S_A/V$')
ax[0].legend(fontsize=8, loc='lower right')
ax[1].hist(z, bins=50, density=True, color='0.75')
t = np.linspace(z.min(), z.max(), 200)
ax[1].plot(t, np.exp(-t ** 2 / (2 * 0.0198)) / np.sqrt(2 * np.pi * 0.0198), color='black', lw=1.2)
ax[1].set_xlabel(r'$(S_A-\mathbb{E}S_A)/\sqrt{V}$')
ax[1].set_ylabel('density')
fig.tight_layout()
fig.savefig(os.path.join(HERE, '..', 'fig', 'fluct.pdf'))
fig.savefig(os.path.join(HERE, '..', 'fig', 'fluct_preview.png'), dpi=90)
