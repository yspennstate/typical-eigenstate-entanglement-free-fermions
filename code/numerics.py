"""Finite-size data for the figures.  Each block writes data/<name>.json and is
skipped if that file exists.  Usage: python numerics.py [block ...]"""
import json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, '..', 'data')
LN2 = np.log(2)
MODELS = {'XY, h=0.5': (1.0, 0.5), 'XY, h=2': (1.0, 2.0), 'critical Ising': (1.0, 1.0)}


def momenta(V):
    """Antiperiodic momenta: no momentum equals its own negative."""
    return 2 * np.pi * (np.arange(V) + 0.5) / V


def direction(V, gamma, h):
    k = momenta(V)
    y, z = gamma * np.sin(k), h - np.cos(k)
    r = np.hypot(y, z)
    return y / r, z / r


def h_nats(p):
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


class Ring:
    """Correlation matrices of eigenstates on a ring, restricted to the sites A."""

    def __init__(self, V, sites):
        self.V, self.A = V, np.asarray(sites)
        d = self.A[:, None] - self.A[None, :]
        self.lags, self.idx = np.unique(d, return_inverse=True)
        self.idx = self.idx.reshape(d.shape)
        self.ph = np.exp(1j * np.outer(self.lags, momenta(V))) / V

    def reference(self, a):
        """P D P for the number-conserving chain; a_k = 1/2 - n_k."""
        return (self.ph @ a)[self.idx]

    def paired(self, a, ny, nz):
        V, n = self.V, len(self.A)
        am = a[::-1]                                   # index of -k is V-1-k
        sp, sm = (a + am) / 2, (a - am) / 2
        g = np.stack([sm + sp * nz, -1j * sp * ny, 1j * sp * ny, sm - sp * nz], 1)
        c = (self.ph @ g)[self.idx]                    # (n, n, 4)
        return c.reshape(n, n, 2, 2).transpose(0, 2, 1, 3).reshape(2 * n, 2 * n)


def occupations(rng, V, p=0.5):
    return 0.5 - (rng.random(V) < p)


def S_ref(ring, a):
    return h_nats(np.linalg.eigvalsh(ring.reference(a)) + 0.5).sum()


def S_pair(ring, a, ny, nz):
    return 0.5 * h_nats(np.linalg.eigvalsh(ring.paired(a, ny, nz)) + 0.5).sum()


def rho(V, gamma, h):
    """rho(z) = (delta_z0 + |e_hat(z)|^2)/2 with e(k) = n_z + i n_y."""
    ny, nz = direction(V, gamma, h)
    e_hat = np.exp(1j * np.outer(np.arange(V), momenta(V))) @ (nz + 1j * ny) / V
    out = np.abs(e_hat) ** 2 / 2
    out[0] += 0.5
    return out                                          # index z mod V


def epsilon(V, L, gamma, h):
    z = np.arange(V)
    z = np.minimum(z, V - z)
    return float(np.sqrt(np.sum(rho(V, gamma, h) * 2 * np.minimum(z, L)) / L))


def eta(x):
    return float(h_nats(min(x, 0.5)))


def block_scatter(rng):
    V, L, T = 160, 80, 300
    ring = Ring(V, range(L))
    a = [occupations(rng, V) for _ in range(T)]
    out = {'V': V, 'L': L, 'ref': [S_ref(ring, x) for x in a]}
    for name, (g, h) in MODELS.items():
        ny, nz = direction(V, g, h)
        out[name] = [S_pair(ring, x, ny, nz) for x in a]
    return out


def block_scaling(rng):
    out = {'L': [], 'models': {n: {'diff': [], 'diffmax': [], 'bound': [], 'eps': []} for n in MODELS}}
    for L, T in [(8, 200), (16, 200), (32, 150), (64, 100), (128, 60), (256, 24)]:
        V = 2 * L
        ring = Ring(V, range(L))
        a = [occupations(rng, V) for _ in range(T)]
        ref = [S_ref(ring, x) for x in a]
        out['L'].append(L)
        for name, (g, h) in MODELS.items():
            ny, nz = direction(V, g, h)
            d = [abs(S_pair(ring, x, ny, nz) - r) / L for x, r in zip(a, ref)]
            e = epsilon(V, L, g, h)
            m = out['models'][name]
            m['diff'].append(float(np.mean(d)))
            m['diffmax'].append(float(np.max(d)))
            m['eps'].append(e)
            m['bound'].append(2 * eta(e / np.sqrt(2)))
        print('  scaling L', L, flush=True)
    return out


def block_profile(rng):
    V = 2048
    return {'V': V, **{n: rho(V, *p)[:200].tolist() for n, p in MODELS.items()}}


def block_concentration(rng):
    out = {}
    for V, T in [(16, 4000), (32, 4000), (64, 4000), (128, 3000), (256, 800)]:
        ring = Ring(V, range(V // 2))
        out[str(V)] = [S_ref(ring, occupations(rng, V)) / (V // 2) / LN2 for _ in range(T)]
        print('  concentration V', V, flush=True)
    return out


def block_spectrum(rng):
    out = {}
    for name, V, L, T in [('half', 512, 256, 60), ('sixteenth', 2048, 128, 150)]:
        ring = Ring(V, range(L))
        ev = np.concatenate([np.linalg.eigvalsh(ring.reference(occupations(rng, V)))
                             for _ in range(T)])
        out[name] = {'V': V, 'L': L, 'hist': np.histogram(ev, bins=80, range=(-0.5, 0.5))[0].tolist()}
        if name == 'sixteenth':
            x = ev / np.sqrt(0.25 * L / V)
            out[name]['scaled'] = np.histogram(x, bins=80, range=(-4, 4))[0].tolist()
            out[name]['count'] = len(x)
        print('  spectrum', name, flush=True)
    return out


def block_toeplitz(rng):
    n, T = 1500, 12
    ev = []
    for _ in range(T):
        c = rng.standard_normal(n)
        i = np.arange(n)
        ev.append(np.linalg.eigvalsh(c[np.abs(i[:, None] - i[None, :])]) / np.sqrt(n))
    ev = np.concatenate(ev)
    return {'n': n, 'hist': np.histogram(ev, bins=80, range=(-4, 4))[0].tolist(), 'count': len(ev)}


def block_shape(rng):
    out = {'V': [], 'interval': [], 'comb': [], 'random': [], 'sem': []}
    for V, T in [(8, 3000), (16, 3000), (32, 2000), (64, 1500), (128, 600), (256, 150), (512, 30)]:
        L = V // 2
        fixed = Ring(V, range(L))
        comb = Ring(V, range(0, V, 2))
        res = {'interval': [], 'comb': [], 'random': []}
        for t in range(T):
            a = occupations(rng, V)
            res['interval'].append(S_ref(fixed, a) / L / LN2)
            res['comb'].append(S_ref(comb, a) / L / LN2)
            res['random'].append(S_ref(Ring(V, np.sort(rng.choice(V, L, replace=False))), a) / L / LN2)
        out['V'].append(V)
        for k in res:
            out[k].append(float(np.mean(res[k])))
        out['sem'].append(float(np.std(res['interval']) / np.sqrt(T)))
        print('  shape V', V, flush=True)
    return out


def block_curve(rng):
    V = 256
    out = {'V': V, 'f': [], 'interval': [], 'sem': [], 'random': [], 'quarterfill': [], 'renyi2': []}
    for L in [8, 16, 32, 48, 64, 80, 96, 112, 128]:
        ring = Ring(V, range(L))
        T = 200
        s, r, q, r2 = [], [], [], []
        for _ in range(T):
            a = occupations(rng, V)
            ev = np.linalg.eigvalsh(ring.reference(a)) + 0.5
            s.append(h_nats(ev).sum() / L / LN2)
            r2.append(-np.log2(ev ** 2 + (1 - ev) ** 2).sum() / L)
            rr = Ring(V, np.sort(rng.choice(V, L, replace=False)))
            r.append(S_ref(rr, a) / L / LN2)
            q.append(S_ref(ring, occupations(rng, V, 0.25)) / L / LN2)
        out['f'].append(L / V)
        out['interval'].append(float(np.mean(s)))
        out['sem'].append(float(np.std(s) / np.sqrt(T)))
        out['random'].append(float(np.mean(r)))
        out['quarterfill'].append(float(np.mean(q)))
        out['renyi2'].append(float(np.mean(r2)))
        print('  curve L', L, flush=True)
    return out


def block_control(rng):
    """Control-variate estimate of s(1/2) and s(1/4): subtract the fitted even
    polynomial in (C - 1/2) whose expectation is known exactly."""
    from fractions import Fraction
    mu = {}
    for line in open(os.path.join(DATA, 'moments.jsonl'), encoding='utf-8'):
        r = json.loads(line)
        if r['kind'] == 'at':
            mu[(r['m'], r['f'])] = float(Fraction(r['value']))
    out = {}
    V = 384
    for fs, L in [('1/2', V // 2), ('1/4', V // 4)]:
        ring = Ring(V, range(L))
        T = 600
        y, X = np.empty(T), np.empty((T, 6))
        t0 = time.time()
        for t in range(T):
            ev = np.linalg.eigvalsh(ring.reference(occupations(rng, V)))
            y[t] = h_nats(ev + 0.5).sum() / L / LN2
            X[t] = [np.sum(ev ** (2 * m)) / L - mu[(m, fs)] for m in range(1, 7)]
        half = T // 2
        beta = np.linalg.lstsq(np.c_[np.ones(half), X[:half]], y[:half], rcond=None)[0][1:]
        z = y[half:] - X[half:] @ beta          # unbiased: beta from the other half
        out[fs] = {'V': V, 'plain': float(y.mean()), 'plain_sem': float(y.std() / np.sqrt(T)),
                   'cv': float(z.mean()), 'cv_sem': float(z.std() / np.sqrt(len(z))),
                   'var_ratio': float(y.var() / z.var()), 'seconds': time.time() - t0,
                   'running_plain': np.cumsum(y[half:]).tolist(), 'running_cv': np.cumsum(z).tolist()}
        print('  control', fs, {k: v for k, v in out[fs].items() if 'running' not in k}, flush=True)
    return out


def block_twod(rng):
    """Square lattice, half of the sites: a strip against a square box."""
    out = {'L': [], 'strip': [], 'box': [], 'sem': []}
    for Ld, T in [(8, 2000), (16, 800), (24, 300), (32, 200)]:
        V = Ld * Ld
        regions = {'strip': [(x, y) for x in range(Ld // 4) for y in range(Ld)],
                   'box': [(x, y) for x in range(Ld // 2) for y in range(Ld // 2)]}
        k = 2 * np.pi * np.arange(Ld) / Ld
        for name, A in regions.items():
            A = np.array(A)
            ex = np.exp(1j * np.outer(A[:, 0], k))
            ey = np.exp(1j * np.outer(A[:, 1], k))
            F = (ex[:, :, None] * ey[:, None, :]).reshape(len(A), V) / Ld
            vals = []
            for _ in range(T):
                a = occupations(rng, V)
                C = (F * a) @ F.conj().T
                vals.append(h_nats(np.linalg.eigvalsh(C) + 0.5).sum() / len(A) / LN2)
            out[name].append(float(np.mean(vals)))
        out['sem'].append(float(np.std(vals) / np.sqrt(T)))
        out['L'].append(Ld)
        print('  twod L', Ld, flush=True)
    return out


def block_shots(rng):
    """Experimental budget: entropy from a correlation matrix whose entries are
    estimated from a finite number M of runs per measurement setting."""
    V, L = 32, 16
    regions = {'interval': range(L), 'comb': range(0, V, 2),
               'scattered': np.sort(rng.choice(V, L, replace=False))}
    out = {'V': V, 'L': L, 'M': [100, 300, 1000, 3000, 10000, 30000]}
    states = [occupations(rng, V) for _ in range(40)]
    renyi = lambda ev: -np.log2(ev ** 2 + (1 - ev) ** 2).sum() / L
    for name, A in regions.items():
        ring = Ring(V, A)
        exact, noisy = [], {M: [] for M in out['M']}
        for a in states:
            C = ring.reference(a)
            exact.append(renyi(np.linalg.eigvalsh(C) + 0.5))
            for M in out['M']:
                N = (rng.standard_normal((L, L)) + 1j * rng.standard_normal((L, L))) / np.sqrt(2)
                N = (N + N.conj().T) / np.sqrt(2) * (0.5 / np.sqrt(M))
                ev = np.clip(np.linalg.eigvalsh(C + N) + 0.5, 0, 1)
                noisy[M].append(renyi(ev))
        out[name] = {'exact': float(np.mean(exact)), 'exact_sd': float(np.std(exact)),
                     'noisy': [float(np.mean(noisy[M])) for M in out['M']]}
    out['regions'] = {k: [int(x) for x in v] for k, v in regions.items()}
    return out


if __name__ == '__main__':
    blocks = {n[6:]: f for n, f in globals().items() if n.startswith('block_')}
    for name in (sys.argv[1:] or blocks):
        path = os.path.join(DATA, name + '.json')
        if os.path.exists(path):
            continue
        t = time.time()
        res = blocks[name](np.random.default_rng(20261224))
        with open(path, 'w', encoding='utf-8') as fh:
            json.dump(res, fh)
        print(name, 'done', round(time.time() - t, 1), 's', flush=True)
