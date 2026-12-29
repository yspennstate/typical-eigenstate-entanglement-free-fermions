"""Checks for the flat-region theorem.  C = sum of eps_k v_k v_k^* on the region, eps_k Bernoulli(p).

1. Var F <= phi(alpha) - beta, where F = v_0^*(C without mode 0 - z)^{-1} v_0, phi(x) = x/(1+x),
   alpha = E tr((1-C)G)/((1-p)V), beta = E tr(CG)/(pV).  An inequality at every finite size.
2. Var tr h(C) / V against p(1-p) delta^2, delta = d/dp of f * (integral of h against the free compression law)."""
import numpy as np


def entropy(w):
    w = np.clip(w, 1e-300, 1)
    u = np.clip(1 - w, 1e-300, 1)
    return -(w * np.log(w) + u * np.log(u))


def free_integral(p, f, n=20000):
    lo = (np.sqrt(p * (1 - f)) - np.sqrt(f * (1 - p))) ** 2
    hi = (np.sqrt(p * (1 - f)) + np.sqrt(f * (1 - p))) ** 2
    t = (np.arange(n) + 0.5) * np.pi / n                     # x = mid - half cos t
    x = (lo + hi) / 2 - (hi - lo) / 2 * np.cos(t)
    dens = ((hi - lo) / 2 * np.sin(t)) ** 2 / (2 * np.pi * f * x * (1 - x))
    return (entropy(x) * dens).sum() * np.pi / n


def sample(A, V, p, z, draws, rng):
    d = (A[:, None] - A[None, :]) % V
    v0 = np.ones(len(A)) / np.sqrt(V)
    S, F, al, be, D = (np.empty(draws) for _ in range(5))
    for n in range(draws):
        eps = (rng.random(V) < p).astype(float)
        eps[0] = 0
        base = np.fft.ifft(eps)[d]                           # momentum 0 left out
        w0, U = np.linalg.eigh(base)
        proj = U.conj().T @ v0
        F[n] = (np.abs(proj) ** 2 / (w0 - z)).sum()
        w1 = np.linalg.eigvalsh(base + np.outer(v0, v0))
        D[n] = entropy(w1).sum() - entropy(w0).sum()
        w, fill = (w1, 1) if rng.random() < p else (w0, 0)
        S[n] = entropy(w).sum()
        al[n] = ((1 - w) / (w - z)).sum() / ((1 - p) * V)
        be[n] = (w / (w - z)).sum() / (p * V)
    return S, F, al.mean(), be.mean(), D


if __name__ == '__main__':
    rng = np.random.default_rng(5)
    z = 2.0
    for p in (0.5, 0.3):
        for V, draws in ((101, 8000), (401, 3000), (797, 1200)):
            quartic = np.array(sorted({pow(x, 4, V) for x in range(1, V)}))
            sets = {'quartic': quartic, 'interval': np.arange(len(quartic))}
            for name, A in sets.items():
                f = len(A) / V
                delta = f * (free_integral(p + 1e-4, f) - free_integral(p - 1e-4, f)) / 2e-4
                S, F, al, be, D = sample(A, V, p, z, draws, rng)
                print('p %.1f V %4d %-8s Var F %.2e  bound %.2e | E D %+.4f delta %+.4f sd D %.4f | Var S/V %.6f limit %.6f'
                      % (p, V, name, F.var(), al / (1 + al) - be, D.mean(), delta, D.std(), S.var() / V,
                         p * (1 - p) * delta ** 2), flush=True)
