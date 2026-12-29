"""Exact finite-size identity, checked by brute force over all 2^V eigenstates:

E Tr (C_A - 1/2)^n = sum_pi prod_B kappa_|B| * V^(|pi| - n) * N_pi(A),
N_pi(A) = #{x in A^n : sum_{j in B} (x_j - x_{j+1}) = 0 mod V for every block B}.

The region A is arbitrary."""
import cmath
from fractions import Fraction
from itertools import product
from flowvol import even_partitions, kappa


def lattice_side(V, A, n):
    total = Fraction(0)
    for lab, nb in even_partitions(n):
        w = Fraction(1)
        for b in range(nb):
            w *= kappa(lab.count(b))
        count = 0
        for x in product(A, repeat=n):
            net = [0] * nb
            for j in range(n):
                net[lab[j]] += x[j] - x[(j + 1) % n]
            if all(v % V == 0 for v in net):
                count += 1
        total += w * Fraction(V) ** (nb - n) * count
    return total


def eigenstate_side(V, A, n):
    w = [cmath.exp(2j * cmath.pi * t / V) for t in range(V)]
    total = 0.0
    for occ in product((-0.5, 0.5), repeat=V):
        c = [sum(occ[k] * w[(k * d) % V] for k in range(V)) / V for d in range(V)]
        M = [[c[(x - y) % V] for y in A] for x in A]
        P = M
        for _ in range(n - 1):
            P = [[sum(P[i][t] * M[t][j] for t in range(len(A))) for j in range(len(A))]
                 for i in range(len(A))]
        total += sum(P[i][i] for i in range(len(A))).real
    return total / 2 ** V


if __name__ == '__main__':
    cases = [(8, [0, 1, 2, 3], 2), (8, [0, 1, 2, 3], 4), (8, [0, 2, 4, 6], 4),
             (9, [0, 1, 3, 7], 4), (8, [0, 1, 2, 3, 4, 5], 4), (8, [0, 1, 2, 3], 6),
             (7, [0, 1, 2, 4], 6)]
    for V, A, n in cases:
        a = lattice_side(V, A, n)
        b = eigenstate_side(V, A, n)
        print(f"V={V} A={A} n={n}: lattice {a} = {float(a):.12f}   brute {b:.12f}   "
              f"diff {abs(float(a) - b):.1e}", flush=True)
