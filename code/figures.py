"""All figures of the paper, from data/*.json and the exact engine.
Usage: python figures.py [name ...]   -> fig/<name>.pdf"""
import json, os, sys
from fractions import Fraction
from itertools import product
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle, Circle

from numerics import MODELS, rho, direction, LN2

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, '..', 'data')
OUT = os.path.join(HERE, '..', 'fig')
os.makedirs(OUT, exist_ok=True)

BLUE, ORANGE, GREEN, RED, GREY = '#1f5f99', '#d9822b', '#3a8f5c', '#b23a48', '#7a7a7a'
COL = {'XY, h=0.5': BLUE, 'XY, h=2': GREEN, 'critical Ising': RED}
LAB = {'XY, h=0.5': r'XY, $h_z=0.5$', 'XY, h=2': r'XY, $h_z=2$', 'critical Ising': 'critical Ising'}
plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'legend.frameon': False, 'savefig.bbox': 'tight', 'pdf.fonttype': 42})


def load(name):
    with open(os.path.join(DATA, name + '.json'), encoding='utf-8') as fh:
        return json.load(fh)


def moments():
    at, series = {}, {}
    for line in open(os.path.join(DATA, 'moments.jsonl'), encoding='utf-8'):
        r = json.loads(line)
        if r['kind'] == 'at':
            at[(r['m'], r['f'])] = Fraction(r['value'])
        else:
            series[r['m']] = {int(k): Fraction(v) for k, v in r['poly'].items()}
    return at, series


SERIES = [Fraction(1, 2), Fraction(2, 9), Fraction(1, 5), Fraction(59, 210), Fraction(65, 126),
          Fraction(24683, 24255), Fraction(12541, 10010)]


def series_s(f, order=7):
    f = np.asarray(f, float)
    return (LN2 - sum(float(c) * f ** (k + 1) for k, c in enumerate(SERIES[:order]))) / LN2


def random_state_s(f):
    f = np.asarray(f, float)
    return (LN2 - (f + (1 - f) * np.log1p(-f)) / f) / LN2


def comb_s(q, p=0.5, renyi=False):
    from math import comb
    total = 0.0
    for b in range(q + 1):
        lam = b / q
        w = comb(q, b) * p ** b * (1 - p) ** (q - b)
        if renyi:
            total += w * -np.log2(lam ** 2 + (1 - lam) ** 2)
        elif 0 < lam < 1:
            total += w * -(lam * np.log2(lam) + (1 - lam) * np.log2(1 - lam))
    return total


def certified():
    from certified_bounds import bounds
    at, _ = moments()
    out = {}
    for f in ('1/2', '1/4'):
        vals, m = [], 1
        while (m, f) in at:
            vals.append(at[(m, f)])
            m += 1
        out[f] = [(M, float(a), float(b)) for M, a, b in bounds(vals)]
    return out


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + '.pdf'))
    plt.close(fig)


def fig_overview():
    c, cert = load('curve'), certified()
    fig, ax = plt.subplots(figsize=(6.2, 3.9))
    f = np.linspace(0.004, 0.5, 300)
    ax.plot(f, np.ones_like(f), ':', color=GREY, label='maximal')
    ax.plot(f, random_state_s(f), color=ORANGE, label='random Gaussian state')
    ax.plot(c['f'], c['interval'], 'o', color=BLUE, ms=4, label='eigenstates, interval (samples)')
    g = np.linspace(0.004, 0.2, 200)
    ax.plot(g, series_s(g), color=BLUE, label=r'series through $f^7$')
    for fs, x in (('1/4', .25), ('1/2', .5)):
        M, lo, hi = cert[fs][-1]
        ax.errorbar(x, (lo + hi) / 2, yerr=(hi - lo) / 2, color='k', capsize=5, lw=1,
                    label='certified interval' if fs == '1/4' else None)
    ax.plot([1 / q for q in range(2, 9)], [comb_s(q) for q in range(2, 9)], 's', color=GREEN,
            ms=4, label=r'every $q$-th site')
    ax.set_xlabel(r'subsystem fraction $f$')
    ax.set_ylabel(r'$S_A/(|A|\ln 2)$')
    ax.set_xlim(0, 0.52)
    ax.legend(fontsize=8.5, loc='lower left')
    save(fig, 'overview')


def fig_mechanism():
    fig, ax = plt.subplots(figsize=(6.4, 2.5))
    sites = np.arange(0, 41)
    inA = (sites >= 10) & (sites <= 30)
    ax.add_patch(Rectangle((9.5, -0.04), 21, 0.62, color=BLUE, alpha=0.08))
    ax.scatter(sites, np.zeros_like(sites), s=18, c=np.where(inA, BLUE, GREY), zorder=3)
    for centre, col in ((20, GREEN), (10, RED)):
        z = sites - centre
        w = 0.5 * np.exp(-np.abs(z) / 1.3)
        ax.vlines(sites, 0, w, color=col, lw=2.5, alpha=0.85)
    ax.text(20, 0.53, 'deep inside: unchanged by the cut', ha='center', color=GREEN, fontsize=9)
    ax.annotate('near the edge: cut in two', xy=(9, 0.25), xytext=(0.2, 0.45), color=RED,
                fontsize=9, arrowprops=dict(arrowstyle='->', color=RED))
    ax.text(29.5, 0.05, r'region $A$', color=BLUE, ha='right')
    ax.set_ylim(-0.06, 0.62)
    ax.axis('off')
    save(fig, 'mechanism')


def fig_profile():
    p = load('profile')
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.6))
    for name in MODELS:
        v = np.array(p[name])
        z = np.arange(1, 60)
        a.semilogy(z, np.maximum(v[1:60], 1e-18), '.', color=COL[name], label=LAB[name])
    a.set_xlabel(r'distance $z$')
    a.set_ylabel(r'$\rho(z)$')
    a.set_ylim(1e-16, 1)
    a.legend(fontsize=8)
    Ls = [2 ** j for j in range(2, 10)]
    from numerics import epsilon
    for name, (g, h) in MODELS.items():
        b.loglog(Ls, [epsilon(2 * L, L, g, h) for L in Ls], 'o-', color=COL[name], ms=3)
    b.set_xlabel(r'$|A|$')
    b.set_ylabel(r'$\varepsilon_A$')
    fig.tight_layout()
    save(fig, 'profile')


def fig_scatter():
    d = load('scatter')
    ref = np.array(d['ref']) / d['L'] / LN2
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.4), sharex=True, sharey=True)
    for ax, name in zip(axes, MODELS):
        y = np.array(d[name]) / d['L'] / LN2
        ax.plot([ref.min(), ref.max()], [ref.min(), ref.max()], color=GREY, lw=0.8)
        ax.plot(ref, y, '.', color=COL[name], ms=3)
        ax.set_title(LAB[name], fontsize=9)
    axes[1].set_xlabel(r'$S_A/(|A|\ln2)$, number-conserving chain, same occupations')
    axes[0].set_ylabel('paired chain')
    fig.tight_layout()
    save(fig, 'scatter')


def fig_rate():
    d = load('scaling')
    L = np.array(d['L'])
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.7))
    for name in MODELS:
        m = d['models'][name]
        a.loglog(L, m['diff'], 'o-', color=COL[name], ms=4, label=LAB[name])
        a.loglog(L, m['diffmax'], ':', color=COL[name])
        b.loglog(L, m['bound'], '-', color=COL[name])
        b.loglog(L, np.array(m['diffmax']), 'o', color=COL[name], ms=4)
    a.loglog(L, 0.2 / L, '--', color=GREY, label=r'$\propto 1/|A|$')
    a.set_xlabel(r'$|A|$')
    a.set_ylabel(r'$|S_A-S_A^0|/|A|$ (nats)')
    a.legend(fontsize=8)
    b.set_xlabel(r'$|A|$')
    b.set_title('proved bound (lines), worst sample (dots)', fontsize=9)
    fig.tight_layout()
    save(fig, 'rate')


def fig_concentration():
    d = load('concentration')
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    for V, col in zip(('16', '64', '256'), (GREY, GREEN, BLUE)):
        ax.hist(d[V], bins=45, range=(0.35, 0.7), density=True, histtype='step', color=col,
                label=r'$V=%s$' % V, lw=1.4)
    ax.axvline(0.537875, color='k', lw=0.8, ls='--')
    ax.set_xlabel(r'$S_A/(|A|\ln2)$ over eigenstates, $f=1/2$')
    ax.set_ylabel('density')
    ax.legend()
    save(fig, 'concentration')


def fig_variance():
    d = load('concentration')
    V = np.array(sorted(int(k) for k in d))
    var = np.array([np.var(np.array(d[str(v)]) * v / 2 * LN2) for v in V])
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    ax.loglog(V, var, 'o', color=BLUE, label='sample variance')
    ax.loglog(V, V / 50, color=BLUE, lw=0.8, label=r'$V/50$')
    ax.loglog(V, V * LN2 ** 2 / 4, '--', color=GREY, label=r'bound $V\ln^2 2/4$')
    ax.loglog(V, (V / 2 * LN2) ** 2, ':', color=RED, label=r'$(|A|\ln2)^2$')
    ax.set_xticks(V, [str(v) for v in V])
    ax.minorticks_off()
    ax.set_xlabel(r'$V$')
    ax.set_ylabel(r'$\mathrm{Var}\,S_A$')
    ax.legend(fontsize=8)
    save(fig, 'variance')


def fig_spectrum():
    d = load('spectrum')['half']
    h = np.array(d['hist'], float)
    edges = np.linspace(-0.5, 0.5, 81)
    mid = (edges[:-1] + edges[1:]) / 2 + 0.5
    h /= h.sum() * (1 / 80)
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    ax.bar(mid, h, width=1 / 80, color=BLUE, alpha=0.55, label='interval, $f=1/2$')
    x = np.linspace(0.004, 0.996, 400)
    ax.plot(x, 1 / (np.pi * np.sqrt(x * (1 - x))), color=ORANGE, label='random state (arcsine)')
    ax.set_xlabel(r'eigenvalue $\lambda$ of the correlation matrix $C_A$')
    ax.set_ylabel('density')
    ax.set_ylim(0, 4.2)
    ax.legend(loc='upper center')
    save(fig, 'spectrum')


def fig_toeplitz():
    d, t = load('spectrum')['sixteenth'], load('toeplitz')
    edges = np.linspace(-4, 4, 81)
    mid = (edges[:-1] + edges[1:]) / 2
    a = np.array(d['scaled'], float) / d['count'] / 0.1
    b = np.array(t['hist'], float) / t['count'] / 0.1
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    ax.bar(mid, a, width=0.1, color=BLUE, alpha=0.5, label=r'$(C_A-\frac{1}{2})/\sqrt{f/4}$, $f=1/16$')
    ax.plot(mid, b, color='k', lw=1, label='random Toeplitz matrix')
    x = np.linspace(-2, 2, 200)
    ax.plot(x, np.sqrt(4 - x ** 2) / (2 * np.pi), color=ORANGE, label='semicircle')
    ax.set_xlabel('rescaled eigenvalue')
    ax.set_ylabel('density')
    ax.legend(fontsize=8)
    save(fig, 'toeplitz')


def arrow(ax, p, q, rad=0.0, color='k'):
    ax.add_patch(FancyArrowPatch(p, q, connectionstyle='arc3,rad=%g' % rad, arrowstyle='-|>',
                                 mutation_scale=11, color=color, shrinkA=9, shrinkB=9, lw=1.1))


def node(ax, p, text, col):
    ax.add_patch(Circle(p, 0.14, color=col, zorder=3))
    ax.text(*p, text, ha='center', va='center', color='white', zorder=4, fontsize=9)


def fig_gluing():
    lab = [0, 1, 2, 0, 1, 2]
    cols = [BLUE, GREEN, RED]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.4, 3.0))
    pts = [(np.cos(np.pi / 2 - 2 * np.pi * j / 6), np.sin(np.pi / 2 - 2 * np.pi * j / 6)) for j in range(6)]
    for j in range(6):
        arrow(a, pts[j], pts[(j + 1) % 6])
        node(a, pts[j], str(j + 1), cols[lab[j]])
        m = 1.22 * (np.array(pts[j]) + pts[(j + 1) % 6]) / 2
        a.text(*m, r'$x_{%d}$' % ((j + 1) % 6 + 1), ha='center', va='center', fontsize=9)
    a.set_title(r'cycle and partition $\{14\}\{25\}\{36\}$', fontsize=9)
    q = [(0, 1), (np.cos(-np.pi / 6), np.sin(-np.pi / 6)), (-np.cos(-np.pi / 6), np.sin(-np.pi / 6))]
    for u in range(3):
        for rad in (0.22, -0.02):
            arrow(b, q[u], q[(u + 1) % 3], rad=rad)
        node(b, q[u], str(u + 1), cols[u])
    b.set_title('glued graph: flow in = flow out (mod 1)', fontsize=9)
    for ax in (a, b):
        ax.set_xlim(-1.4, 1.4)
        ax.set_ylim(-1.3, 1.35)
        ax.set_aspect('equal')
        ax.axis('off')
    save(fig, 'gluing')


def fig_graphs():
    from flowvol import graph_weights, phi
    items = sorted(graph_weights(3).items(), key=lambda kv: (kv[0][0], kv[0][1]))
    n = len(items)
    cols = 4
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(6.6, 1.9 * rows))
    for ax in axes.flat:
        ax.axis('off')
    for ax, ((nn, edges), w) in zip(axes.flat, items):
        pos = [(0, 0)] if nn == 1 else [(0.8 * np.cos(np.pi / 2 + 2 * np.pi * j / nn),
                                          0.8 * np.sin(np.pi / 2 + 2 * np.pi * j / nn)) for j in range(nn)]
        count, total = {}, {}
        for e in edges:
            total[e] = total.get(e, 0) + 1
        for u, v in edges:
            i = count.get((u, v), 0)
            count[(u, v)] = i + 1
            k = total[(u, v)]
            if u == v:
                ang = 2 * np.pi * i / k + (np.pi / 2 if nn == 1 else 0)
                c = np.array(pos[u]) + 0.33 * np.array([np.cos(ang), np.sin(ang)])
                ax.add_patch(Circle(c, 0.3, fill=False, lw=0.9))
                continue
            rad = 0 if k == 1 else (i - (k - 1) / 2) * 0.32
            ax.add_patch(FancyArrowPatch(pos[u], pos[v], connectionstyle='arc3,rad=%g' % rad,
                                         arrowstyle='-', color='k', lw=0.9))
        for p in pos:
            ax.add_patch(Circle(p, 0.11, color=BLUE, zorder=3))
        vol = phi(nn, edges, 0, 1)
        power = 6 - nn
        ax.set_title(r'weight $%s$, $\Phi=%s f^{%d}$' % (w, vol, power), fontsize=8)
        ax.set_xlim(-1.55, 1.55)
        ax.set_ylim(-1.5, 1.55)
        ax.set_aspect('equal')
    save(fig, 'graphs')


def fig_polytope():
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    fig = plt.figure(figsize=(6.2, 2.9))
    cube = np.array(list(product((0, 1), repeat=3)), float)
    for i, (ttl, keep) in enumerate((('nested pairs: $x_1=x_3$', None),
                                     ('crossing pairs: $x_4=x_1-x_2+x_3$', True))):
        ax = fig.add_subplot(1, 2, i + 1, projection='3d')
        for u in cube:
            for v in cube:
                if np.abs(u - v).sum() == 1:
                    inside = not keep or all(0 <= w[0] - w[1] + w[2] <= 1 for w in (u, v))
                    ax.plot(*zip(u, v), color=GREY, lw=0.6 if inside else 0.5, ls='-' if inside else ':')
        if keep:
            pts = [p for p in cube if 0 <= p[0] - p[1] + p[2] <= 1]
            from scipy.spatial import ConvexHull
            hull = ConvexHull(pts)
            tris = [[pts[j] for j in s] for s in hull.simplices]
            cut = [len({w[0] - w[1] + w[2] for w in tri}) == 1 and tri[0][0] - tri[0][1] + tri[0][2] in (0, 1)
                   for tri in tris]
            ax.add_collection3d(Poly3DCollection([t for t, c in zip(tris, cut) if not c],
                                                 facecolor=BLUE, alpha=0.15))
            ax.add_collection3d(Poly3DCollection([t for t, c in zip(tris, cut) if c],
                                                 facecolor=ORANGE, alpha=0.55))
            ax.set_title(ttl + '\nvolume $2/3$ (cut faces orange)', fontsize=9)
        else:
            tris = [[(0, 0, 0), (0, 1, 0), (1, 1, 1)], [(0, 0, 0), (1, 0, 1), (1, 1, 1)]]
            ax.add_collection3d(Poly3DCollection(tris, facecolor=ORANGE, alpha=0.45))
            ax.set_title(ttl + '\narea factor $1$', fontsize=9)
        ax.set_xlabel('$x_1$', labelpad=-12)
        ax.set_ylabel('$x_2$', labelpad=-12)
        ax.set_zlabel('$x_3$', labelpad=-12)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])
    save(fig, 'polytope')


def fig_finitesize():
    V = np.array([8, 16, 32, 64, 128, 256, 512, 1024])
    err = []
    for v in V:
        L = v // 2
        x = np.zeros(v)
        x[:L] = 1
        conv = np.rint(np.real(np.fft.ifft(np.fft.fft(x) ** 2)))
        nc = np.sum(conv ** 2)
        mu4 = ((2 * L ** 3 + nc) / 16 / v ** 2 - L ** 4 / 8 / v ** 3) / L
        err.append(abs(mu4 - 5 / 192))
    fig, ax = plt.subplots(figsize=(4.4, 2.8))
    ax.loglog(V, err, 'o-', color=BLUE, label=r'$|\mu_4^{(V)}-5/192|$')
    ax.loglog(V, 0.021 / V ** 2, '--', color=GREY, label=r'$\propto V^{-2}$')
    ax.set_xlabel(r'$V$')
    ax.legend()
    save(fig, 'finitesize')


def fig_coefficients():
    k = np.arange(1, 8)
    fig, ax = plt.subplots(figsize=(5.2, 2.9))
    ax.bar(k - 0.18, [float(c) for c in SERIES], width=0.36, color=BLUE, label='eigenstates of a chain')
    ax.bar(k + 0.18, [1 / (i * (i + 1)) for i in k], width=0.36, color=ORANGE, label='random state')
    ax.set_yscale('log')
    ax.set_xlabel(r'order $k$')
    ax.set_ylabel(r'coefficient of $f^k$ in $\ln2-S_A/|A|$')
    for i, c in zip(k, SERIES):
        ax.text(i - 0.18, float(c) * 1.12, r'$%s$' % c, ha='center', fontsize=6.5)
    ax.set_ylim(0.01, 3)
    ax.legend(fontsize=8, loc='upper center')
    save(fig, 'coefficients')


def fig_partial():
    c = load('curve')
    fig, ax = plt.subplots(figsize=(5.4, 3.1))
    f = np.linspace(0.001, 0.34, 300)
    for order, col in ((1, GREY), (2, GREEN), (4, RED), (7, BLUE)):
        ax.plot(f, series_s(f, order), color=col, label=r'through $f^{%d}$' % order)
    ax.plot(c['f'][:5], c['interval'][:5], 'ko', ms=4, label='samples, $V=256$')
    ax.set_xlabel('$f$')
    ax.set_ylabel(r'$S_A/(|A|\ln2)$')
    ax.set_ylim(0.66, 1.0)
    ax.legend(fontsize=8)
    save(fig, 'partial')


def fig_bounds():
    cert, ctl = certified(), load('control')
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.7))
    for ax, fs in zip(axes, ('1/4', '1/2')):
        M = [m for m, _, _ in cert[fs] if m >= 2]
        lo = [a for m, a, _ in cert[fs] if m >= 2]
        hi = [b for m, _, b in cert[fs] if m >= 2]
        ax.fill_between(M, lo, hi, color=BLUE, alpha=0.2, step=None)
        ax.plot(M, lo, 'v-', color=BLUE, ms=4)
        ax.plot(M, hi, '^-', color=BLUE, ms=4)
        ax.axhline(ctl[fs]['cv'], color='k', lw=0.8, ls='--')
        ax.axhline(float(random_state_s(float(Fraction(fs)))), color=ORANGE, lw=1.2)
        ax.set_title('$f=%s$' % fs, fontsize=9)
        ax.set_xlabel('number of exact moments')
    axes[0].set_ylabel(r'bounds on $s(f)\,$')
    axes[0].set_ylim(0.785, 0.806)
    axes[1].set_ylim(0.52, 0.562)
    fig.tight_layout()
    save(fig, 'bounds')


def fig_hermite():
    from certified_bounds import H, dH, solve, gauss_nodes
    from decimal import Decimal as D
    at, _ = moments()
    nu = [D(1)] + [D((4 ** m * at[(m, '1/2')]).numerator) / D((4 ** m * at[(m, '1/2')]).denominator)
                   for m in range(1, 7)]

    def interp(nodes, one):
        deg = 2 * len(nodes) + (1 if one else 0)
        rows, rhs = [], []
        for t in nodes:
            rows.append([t ** k if k else D(1) for k in range(deg)])
            rhs.append(H(t))
            rows.append([k * t ** (k - 1) if k > 1 else D(k) for k in range(deg)])
            rhs.append(dH(t))
        if one:
            rows.append([D(1)] * deg)
            rhs.append(D(0))
        return [float(c) for c in solve(rows, rhs)]

    up = interp(gauss_nodes(nu, 2), False)
    lo = interp(gauss_nodes(nu, 2, True), True)
    t = np.linspace(0, 1, 500)
    Ht = np.array([float(H(D(float(v)))) if v > 0 else LN2 for v in t])
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.7))
    a.plot(t, Ht, color='k', label=r'$H(t)$')
    a.plot(t, np.polyval(up[::-1], t), color=RED, label='upper polynomial')
    a.plot(t, np.polyval(lo[::-1], t), color=BLUE, label='lower polynomial')
    a.set_xlabel('$t$')
    a.legend(fontsize=8)
    b.semilogy(t, np.abs(np.polyval(up[::-1], t) - Ht) + 1e-12, color=RED)
    b.semilogy(t, np.abs(Ht - np.polyval(lo[::-1], t)) + 1e-12, color=BLUE)
    b.set_xlabel('$t$')
    b.set_title('gaps (two interior nodes)', fontsize=9)
    fig.tight_layout()
    save(fig, 'hermite')


def fig_deficit():
    c = load('curve')
    f = np.array(c['f'])
    fig, ax = plt.subplots(figsize=(5.2, 2.9))
    ax.plot(f, random_state_s(f) - np.array(c['interval']), 'o-', color=BLUE, label='samples')
    g = np.linspace(0.001, 0.24, 200)
    ax.plot(g, random_state_s(g) - series_s(g), color='k', ls='--', label='series')
    ax.plot(g, (2 / 9 - 1 / 6) * g ** 2 / LN2, color=GREY, ls=':', label=r'$f^2/(18\ln 2)$')
    ax.set_xlabel('$f$')
    ax.set_ylabel('random state minus eigenstate')
    ax.legend(fontsize=8)
    save(fig, 'deficit')


def fig_control():
    d = load('control')['1/2']
    n = np.arange(1, len(d['running_cv']) + 1)
    plain = np.array(d['running_plain']) / n
    cv = np.array(d['running_cv']) / n
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.6))
    a.plot(n, plain, color=GREY, label='plain average')
    a.plot(n, cv, color=BLUE, label='with exact moments')
    a.set_xlabel('samples')
    a.set_ylim(0.532, 0.543)
    a.legend(fontsize=8)
    b.plot(n, cv, color=BLUE)
    b.set_ylim(d['cv'] - 6e-5, d['cv'] + 6e-5)
    b.ticklabel_format(useOffset=False, axis='y')
    b.set_xlabel('samples')
    b.set_title('the same curve, 100 times closer', fontsize=9)
    fig.tight_layout()
    save(fig, 'control')


def fig_shape():
    d = load('shape')
    V = d['V']
    fig = plt.figure(figsize=(6.6, 2.9))
    a = fig.add_axes([0.02, 0.1, 0.34, 0.8])
    ring = [(np.cos(2 * np.pi * j / 16), np.sin(2 * np.pi * j / 16)) for j in range(16)]
    sets = [(range(8), BLUE, 'interval', 1.0), (range(0, 16, 2), GREEN, 'every second', 0.68),
            ((0, 1, 4, 7, 9, 10, 13, 14), ORANGE, 'random', 0.36)]
    for sel, col, name, r in sets:
        for j, (x, y) in enumerate(ring):
            a.add_patch(Circle((r * x, r * y), 0.075, color=col if j in sel else '#dddddd'))
    for i, (_, col, name, _) in enumerate(sets):
        a.text(-1.1, -1.28 - 0.2 * i, name, color=col, fontsize=9)
    a.set_xlim(-1.15, 1.15)
    a.set_ylim(-1.8, 1.15)
    a.set_aspect('equal')
    a.axis('off')
    b = fig.add_axes([0.46, 0.16, 0.52, 0.78])
    b.semilogx(V, d['interval'], 'o-', color=BLUE)
    b.semilogx(V, d['comb'], 's-', color=GREEN)
    b.semilogx(V, d['random'], '^-', color=ORANGE)
    for y, col in ((0.537875, BLUE), (0.5, GREEN), (0.557305, ORANGE)):
        b.axhline(y, color=col, lw=0.7, ls='--')
    b.set_xlabel(r'$V$')
    b.set_ylabel(r'$S_A/(|A|\ln2)$, $f=1/2$')
    save(fig, 'shape')


def fig_comb():
    from comb_exact import comb_paired
    q = np.arange(2, 17)
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.7))
    a.plot(q, [comb_s(int(i)) for i in q], 'o-', color=BLUE, ms=4, label='von Neumann')
    a.plot(q, [comb_s(int(i), renyi=True) for i in q], 's-', color=GREEN, ms=4, label='R\u00e9nyi 2')
    a.set_xlabel(r'spacing $q$, number-conserving chain')
    a.set_ylabel('entropy per site of $A$, bits')
    a.legend(fontsize=8)
    hs = np.linspace(0, 3, 241)
    b.plot(hs, [comb_paired(1.0, x, 20000) for x in hs], color=RED, label=r'XY, $\gamma=1$: formula')
    b.axhline(0.5, color=BLUE, label='number-conserving chain')
    smp = load('comb')
    b.errorbar(smp['h'], smp['mean'], yerr=2 * np.array(smp['sem']), fmt='ko', ms=4, label='sampled eigenstates, $V=64$')
    b.set_xlabel(r'field $h_z$, spacing $q=2$')
    b.set_ylim(0.495, 0.532)
    b.legend(fontsize=7.5)
    fig.tight_layout()
    save(fig, 'comb')


def fig_twod():
    d = load('twod')
    L = np.array(d['L'])
    fig = plt.figure(figsize=(6.6, 2.6))
    a = fig.add_axes([0.02, 0.05, 0.36, 0.9])
    for x0, sel, name in ((0, lambda x, y: x < 2, 'strip'), (10, lambda x, y: x < 4 and y < 4, 'box')):
        for x in range(8):
            for y in range(8):
                a.add_patch(Rectangle((x0 + x, y), 0.85, 0.85, color=BLUE if sel(x, y) else '#dddddd'))
        a.text(x0 + 4, -1.4, name, ha='center', fontsize=9)
    a.set_xlim(-0.5, 18.5)
    a.set_ylim(-2, 8.5)
    a.set_aspect('equal')
    a.axis('off')
    b = fig.add_axes([0.53, 0.18, 0.45, 0.76])
    b.errorbar(L, d['box'], yerr=2 * np.array(d['sem']), fmt='s-', color=GREEN, label='box')
    b.errorbar(L, d['strip'], yerr=2 * np.array(d['sem']), fmt='o-', color=BLUE, label='strip')
    b.axhline(float(random_state_s(0.25)), color=ORANGE, label='random state')
    b.axhline(0.793984, color=BLUE, lw=0.7, ls='--')
    b.set_xlabel(r'linear size $L$ of the square lattice')
    b.set_ylabel(r'$S_A/(|A|\ln2)$, $f=1/4$')
    b.legend(fontsize=8)
    save(fig, 'twod')


def fig_filling():
    c = load('curve')
    f = np.array(c['f'])
    h4 = -(0.25 * np.log2(0.25) + 0.75 * np.log2(0.75))
    fig, ax = plt.subplots(figsize=(5.2, 2.9))
    ax.plot(f, c['interval'], 'o-', color=BLUE, label=r'filling $1/2$')
    ax.plot(f, np.array(c['quarterfill']) / h4, 's-', color=RED, label=r'filling $1/4$')
    ax.set_xlabel('$f$')
    ax.set_ylabel(r'$S_A/(|A|\,h(p))$')
    ax.legend()
    save(fig, 'filling')


def fig_shots():
    d = load('shots')
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    for name, col, m in (('interval', BLUE, 'o'), ('comb', GREEN, 's'), ('scattered', ORANGE, '^')):
        ax.semilogx(d['M'], d[name]['noisy'], m + '-', color=col,
                    label={'comb': 'every second site', 'scattered': 'random set'}.get(name, name))
        ax.axhline(d[name]['exact'], color=col, ls='--', lw=0.8)
    ax.set_xlabel('runs per measurement setting')
    ax.set_ylabel(r'R' + 'é' + r'nyi-2 per site, bits ($V=32$, $|A|=16$)')
    ax.legend()
    save(fig, 'shots')


def fig_circuit():
    V = 8
    fig, ax = plt.subplots(figsize=(6.0, 2.9))
    for j in range(V):
        ax.plot([0, 10.6], [-j, -j], color='k', lw=0.7)
        ax.text(-0.25, -j, '1' if j < V // 2 else '0', ha='right', va='center', fontsize=9)
    for layer in range(V - 1):
        start = abs(V // 2 - 1 - layer)
        stop = V - 2 - abs(V // 2 - 1 - layer)
        for j in range(start, stop + 1, 2):
            ax.add_patch(Rectangle((0.5 + 1.1 * layer, -j - 1.18), 0.7, 1.36, fc='white', ec=BLUE, zorder=3))
            ax.text(0.85 + 1.1 * layer, -j - 0.5, 'G', ha='center', va='center', color=BLUE, zorder=4)
    for j in range(V):
        ax.add_patch(Rectangle((8.6, -j - 0.3), 0.6, 0.6, fc='white', ec=GREEN, zorder=3))
        ax.text(8.9, -j, 'R', ha='center', va='center', color=GREEN, zorder=4, fontsize=8)
        ax.add_patch(Rectangle((9.6, -j - 0.3), 0.7, 0.6, fc='#eeeeee', ec='k', zorder=3))
        ax.text(9.95, -j, 'M', ha='center', va='center', zorder=4, fontsize=8)
    ax.text(3.6, 0.75, 'Givens rotations: occupied momenta to sites', ha='center', fontsize=9, color=BLUE)
    ax.text(9.4, 0.75, 'basis, read-out', ha='center', fontsize=9)
    ax.set_xlim(-0.8, 10.8)
    ax.set_ylim(-V + 0.3, 1.2)
    ax.axis('off')
    save(fig, 'circuit')


if __name__ == '__main__':
    figs = {n[4:]: f for n, f in globals().items() if n.startswith('fig_')}
    names = sys.argv[1:] or list(figs)
    for name in names:
        figs[name]()
        print(name, flush=True)
    print(len(figs), 'figures defined')
