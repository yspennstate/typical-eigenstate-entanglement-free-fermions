"""Variance over random eigenstates of tr C(1-C) (the particle-number variance of the region) and of
tr (C(1-C))^2, against V theta^2.  theta = largest nontrivial Fourier coefficient of A over |A|."""
import numpy as np

rng = np.random.default_rng(8)
for V, draws in ((101, 6000), (197, 4000), (401, 2000), (797, 900)):
    quartic = np.array(sorted({pow(x, 4, V) for x in range(1, V)}))
    for name, A in (('quartic', quartic), ('interval', np.arange(len(quartic)))):
        ft = np.abs(np.fft.fft(np.bincount(A, minlength=V)))
        theta = ft[1:].max() / len(A)
        d = (A[:, None] - A[None, :]) % V
        out = np.empty((draws, 2))
        for n in range(draws):
            w = np.linalg.eigvalsh(np.fft.ifft(rng.integers(0, 2, V))[d])
            y = w * (1 - w)
            out[n] = y.sum(), (y * y).sum()
        v = out.var(axis=0)
        print('V %4d %-8s theta %.3f  Var tr C(1-C) %.4f  ratio to V theta^2 %.5f | Var tr (C(1-C))^2 %.5f  ratio %.6f'
              % (V, name, theta, v[0], v[0] / (V * theta ** 2), v[1], v[1] / (V * theta ** 2)), flush=True)
