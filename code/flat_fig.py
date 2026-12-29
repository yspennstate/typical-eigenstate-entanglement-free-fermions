"""Figure for the flat-region theorem, with its series saved; first checks the limit law.

(a) Var S at filling 1/2 against V, (b) standard deviation of the change of S when momentum 0 is filled,
(c) Var S / V at filling 0.3 against the limit p(1-p) delta^2."""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from flat_variance_check import entropy, free_integral

HERE = os.path.dirname(os.path.abspath(__file__))


def law_check():
    """the density used for the limit law satisfies z y (1+y) = (p+y)(f+y), y = f * integral of x/(z-x)"""
    worst = 0.0
    for p, f in ((0.5, 0.25), (0.3, 0.25), (0.3, 0.6), (0.8, 0.45)):
        lo = (np.sqrt(p * (1 - f)) - np.sqrt(f * (1 - p))) ** 2
        hi = (np.sqrt(p * (1 - f)) + np.sqrt(f * (1 - p))) ** 2
        t = (np.arange(40000) + 0.5) * np.pi / 40000
        x = (lo + hi) / 2 - (hi - lo) / 2 * np.cos(t)
        w = ((hi - lo) / 2 * np.sin(t)) ** 2 / (2 * np.pi * f * x * (1 - x)) * np.pi / 40000
        atom = max(0.0, (p + f - 1) / f)
        for z in (1.2, 2.0, 5.0, -0.7):
            y = f * ((w * x / (z - x)).sum() + atom / (z - 1))
            worst = max(worst, abs(z * y * (1 + y) - (p + y) * (f + y)))
    gauss = 0.25 * free_integral(0.5, 0.25) - ((np.log(2) - 1) * 0.25 - 0.75 * np.log(0.75))
    print('quadratic equation off by at most %.1e; against the Gaussian-state average %.1e' % (worst, gauss))
    assert worst < 1e-6 and abs(gauss) < 1e-6


def draw(A, V, p, draws, rng):
    d = (A[:, None] - A[None, :]) % V
    v0 = np.ones(len(A)) / np.sqrt(V)
    S, D = np.empty(draws), np.empty(draws)
    for n in range(draws):
        eps = (rng.random(V) < p).astype(float)
        eps[0] = 0
        base = np.fft.ifft(eps)[d]
        w0 = np.linalg.eigvalsh(base)
        w1 = np.linalg.eigvalsh(base + np.outer(v0, v0))
        D[n] = entropy(w1).sum() - entropy(w0).sum()
        S[n] = entropy(w1 if rng.random() < p else w0).sum()
    return S.var(), D.std()


def main():
    law_check()
    rng = np.random.default_rng(31)
    path = os.path.join(HERE, os.pardir, 'data', 'flat_series.json')
    rows = []
    for V, draws in ((101, 6000), (149, 5000), (197, 4000), (293, 2500), (401, 2000), (601, 1200), (797, 900)):
        quartic = np.array(sorted({pow(x, 4, V) for x in range(1, V)}))
        L = len(quartic)
        sets = {'interval': np.arange(L), 'quartic residues': quartic,
                'random set': np.sort(rng.choice(V, L, replace=False))}
        for name, A in sets.items():
            var, sd = draw(A, V, 0.5, draws, rng)
            var3, _ = draw(A, V, 0.3, draws, rng)
            f = L / V
            delta = f * (free_integral(0.3 + 1e-4, f) - free_integral(0.3 - 1e-4, f)) / 2e-4
            rows.append({'V': V, 'L': L, 'set': name, 'var': var, 'sd': sd, 'var03_over_V': var3 / V,
                         'limit03': 0.21 * delta ** 2, 'draws': draws})
            print('V %d %-16s Var %.4f sd %.4f Var/V at 0.3 %.6f limit %.6f' % (V, name, var, sd, var3 / V,
                                                                                 0.21 * delta ** 2), flush=True)
        with open(path, 'w') as fh:
            json.dump(rows, fh, indent=1)
    style = {'interval': ('o', 'C1', 'interval'), 'quartic residues': ('s', 'C0', 'quartic residues'),
             'random set': ('^', 'C2', 'random set')}
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.4))
    for name, (mark, colour, label) in style.items():
        r = [x for x in rows if x['set'] == name]
        V = [x['V'] for x in r]
        ax[0].loglog(V, [x['var'] for x in r], mark + '-', color=colour, label=label, ms=4)
        ax[1].loglog(V, [x['sd'] for x in r], mark + '-', color=colour, label=label, ms=4)
        ax[2].semilogx(V, [x['var03_over_V'] for x in r], mark + '-', color=colour, label=label, ms=4)
    r = [x for x in rows if x['set'] == 'quartic residues']
    ax[2].semilogx([x['V'] for x in r], [x['limit03'] for x in r], 'k--', lw=1, label=r'$p(1-p)\,\delta^2$')
    ax[0].set_ylabel(r'$\mathrm{Var}\,S_A$, $p=1/2$')
    ax[1].set_ylabel(r'standard deviation of $\Delta_1 S_A$, $p=1/2$')
    ax[2].set_ylabel(r'$\mathrm{Var}\,S_A/V$, $p=0.3$')
    for a in ax:
        a.set_xlabel(r'$V$')
        a.set_xticks([100, 200, 400, 800])
        a.set_xticklabels(['100', '200', '400', '800'])
        a.minorticks_off()
    ax[0].legend(fontsize=8)
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, os.pardir, 'fig', 'flat.pdf'), metadata={'CreationDate': None})
    fig.savefig(os.path.join(HERE, os.pardir, 'data', 'flat_preview.png'), dpi=110)


if __name__ == '__main__':
    main()
