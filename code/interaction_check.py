"""Pair interactions of momentum modes, D = S(11) - S(10) - S(01) + S(00), for flat regions at p = 1/2.

Because tr h(C_A) is even in the signs 2n - 1, its Walsh expansion has no odd levels, hence
    Var S <= (1/32) sum_{chi != psi} E D_{chi psi}^2 = (V/32) sum_{eta != 0} E D_{0 eta}^2.
Printed: V * sum_eta D^2 / 32 (the bound), the sampled variance, V * max |D| and sum_eta |D|.
Regions: squares and fourth powers in Z_q (both have max Fourier coefficient of order q^(-1/2)).
"""
import ctypes

import numpy as np

if hasattr(ctypes, "windll"):  # below normal priority on Windows
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x00004000)


def entropy(c):
    w = np.clip(np.linalg.eigvalsh(c), 1e-15, 1 - 1e-15)
    return float(-(w * np.log(w) + (1 - w) * np.log1p(-w)).sum())


def run(q, power, configs, seed):
    region = np.array(sorted({pow(x, power, q) for x in range(1, q)}))
    modes = np.exp(2j * np.pi * np.outer(region, np.arange(q)) / q) / np.sqrt(q)
    rng = np.random.default_rng(seed)
    squares, maxima, sums, values = [], [], [], []
    for _ in range(configs):
        n = rng.integers(0, 2, q).astype(float)
        values.append(entropy((modes * n) @ modes.conj().T))
        n[0] = 0.0
        base = (modes * n) @ modes.conj().T
        first = np.outer(modes[:, 0], modes[:, 0].conj())
        d = []
        for eta in range(1, q):
            v = modes[:, eta]
            one = np.outer(v, v.conj())
            without = base - n[eta] * one
            d.append(entropy(without + first + one) - entropy(without + first)
                     - entropy(without + one) + entropy(without))
        d = np.array(d)
        squares.append(float((d ** 2).sum()))
        maxima.append(float(np.abs(d).max()))
        sums.append(float(np.abs(d).sum()))
        assert d.max() < 1e-9, 'mixed derivative should not be positive'
    return (len(region) / q, q * np.mean(squares) / 32, np.var(values, ddof=1), q * np.mean(maxima), np.mean(sums))


if __name__ == "__main__":
  print('power     q      f    V*sum D^2/32   var S (sampled)   V*max|D|   sum|D|')
  for power, primes in ((2, (43, 103, 223)), (4, (101, 197, 293))):
    for q in primes:
        f, bound, var, mx, total = run(q, power, 12, 7)
        print('%5d %5d  %.3f   %10.4f   %14.4f   %9.3f   %6.3f' % (power, q, f, bound, var, mx, total), flush=True)
