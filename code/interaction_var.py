"""The variance itself with many samples, to set beside the bound printed by interaction_check.py."""
import ctypes

import numpy as np

from interaction_check import entropy

if hasattr(ctypes, "windll"):  # below normal priority on Windows
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x00004000)

print('power     q   samples     var S   standard error    min - mean   max - mean')
for power, primes in ((2, (43, 103, 223)), (4, (101, 197, 293))):
    for q in primes:
        region = np.array(sorted({pow(x, power, q) for x in range(1, q)}))
        modes = np.exp(2j * np.pi * np.outer(region, np.arange(q)) / q) / np.sqrt(q)
        rng = np.random.default_rng(11)
        samples = 4000 if q < 150 else 1000
        x = np.array([entropy((modes * rng.integers(0, 2, q)) @ modes.conj().T) for _ in range(samples)])
        y = (x - x.mean()) ** 2
        print('%5d %5d  %8d  %8.4f  %14.4f  %12.3f %12.3f' % (power, q, samples, x.var(ddof=1),
              y.std(ddof=1) / np.sqrt(samples), x.min() - x.mean(), x.max() - x.mean()), flush=True)
