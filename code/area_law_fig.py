"""Figure: the difference from the reference chain for the ground state and for typical states."""
import os
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
rows = {}
for line in open(os.path.join(HERE, '..', 'data', 'area_law.log'), encoding='utf-8'):
    m = re.match(r'(.+?)\s+\|A\|=(\d+)\s+mean \|S-Sref\| (\S+).*vacuum (\S+)', line)
    if m:
        rows.setdefault(m.group(1), []).append((int(m.group(2)), float(m.group(3)), float(m.group(4))))
assert len(rows) == 3 and all(len(v) == 6 for v in rows.values())
names = {'XY, h=0.5': r'XY, $h_z=\frac{1}{2}$', 'XY, h=2': r'XY, $h_z=2$', 'critical Ising': 'critical Ising'}
fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.6))
for key, col, mark in zip(rows, ('C0', 'C1', 'C3'), 'osD'):
    L, mean, vac = (np.array(x) for x in zip(*rows[key]))
    a.semilogx(L, vac, mark + '-', color=col, ms=4, label=names[key])
    b.loglog(L, mean, mark + '-', color=col, ms=4, label=names[key])
    if key == 'critical Ising':
        a.semilogx(L, vac[-1] + np.log(L / L[-1]) / 6, 'k:', lw=1, label=r'slope $\frac{1}{6}\ln|A|$')
L = np.array([8, 256])
b.loglog(L, 0.35 / L, 'k:', lw=1, label=r'$\propto 1/|A|$')
a.set_title('ground state')
b.set_title('average over eigenstates')
for ax in (a, b):
    ax.set_xlabel(r'$|A|$')
    ax.set_ylabel(r'$|S_A-S^0_A|$')
    ax.legend(fontsize=8, frameon=False)
fig.tight_layout()
fig.savefig(os.path.join(HERE, '..', 'fig', 'arealaw.pdf'))
print('ok')
