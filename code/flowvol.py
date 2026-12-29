"""Exact moments of the compressed random circulant, hence the exact
volume-law entanglement of typical free-fermion eigenstates.

mu_{2m}(f) = sum over set partitions pi of the cycle Z/2m into even blocks
             of  prod_{B in pi} kappa_{|B|}  *  Phi_{G(pi)}(f),

G(pi) = the cycle with the vertices of each block glued together,
Phi_G(f) = vol{ x in [0,f]^E : net flow at every node is an integer } / f.

The volume of a flow polytope with integer data is computed exactly with the
Lawrence vertex formula; degeneracies are removed by a symbolic perturbation
of the node supplies.  Pure Python, integer and rational arithmetic only.
"""
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, permutations, product
from math import comb, factorial
import json
import os
import random

CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'weights')


def kappa(n):
    """Cumulants of a variable equal to +1/2 or -1/2 with probability 1/2."""
    mom = lambda j: Fraction(0) if j % 2 else Fraction(1, 2 ** j)
    k = [Fraction(0)] * (n + 1)
    for j in range(1, n + 1):
        k[j] = mom(j) - sum(comb(j - 1, i - 1) * k[i] * mom(j - i) for i in range(1, j))
    return k[n]


def even_partitions(n):
    """Set partitions of range(n) with all blocks of even size, as block labels."""
    lab = [-1] * n

    def rec(nblocks):
        try:
            first = lab.index(-1)
        except ValueError:
            yield tuple(lab), nblocks
            return
        free = [j for j in range(first + 1, n) if lab[j] < 0]
        lab[first] = nblocks
        for size in range(1, len(free) + 1, 2):
            for rest in combinations(free, size):
                for j in rest:
                    lab[j] = nblocks
                yield from rec(nblocks + 1)
                for j in rest:
                    lab[j] = -1
        lab[first] = -1

    yield from rec(0)


@lru_cache(maxsize=None)
def canonical(n, edges):
    """Canonical form of an undirected multigraph on nodes 0..n-1."""
    deg = [0] * n
    for u, v in edges:
        deg[u] += 1
        deg[v] += 1
    order = sorted(range(n), key=lambda u: -deg[u])
    groups = []
    for u in order:
        if groups and deg[groups[-1][0]] == deg[u]:
            groups[-1].append(u)
        else:
            groups.append([u])
    best = None
    for choice in product(*[permutations(g) for g in groups]):
        relabel, nxt = [0] * n, 0
        for g in choice:
            for u in g:
                relabel[u] = nxt
                nxt += 1
        cand = tuple(sorted((min(relabel[u], relabel[v]), max(relabel[u], relabel[v]))
                            for u, v in edges))
        if best is None or cand < best:
            best = cand
    return best


def spanning_trees(n, edges):
    """All spanning trees as tuples of edge indices."""
    links = [i for i, (u, v) in enumerate(edges) if u != v]
    for tree in combinations(links, n - 1):
        parent = list(range(n))

        def root(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        for i in tree:
            a, b = root(edges[i][0]), root(edges[i][1])
            if a == b:
                break
            parent[a] = b
        else:
            yield tree


class FlowPolytope:
    """vol{ y in [0,K]^E : sum_{out} y - sum_{in} y = b } in the lattice measure."""

    def __init__(self, n, edges, seed=1):
        self.n, self.edges, self.E = n, edges, len(edges)
        self.d = self.E - n + 1
        rng = random.Random(seed)
        self.delta = [rng.randrange(1, 10 ** 9) for _ in range(n - 1)]
        self.delta.append(-sum(self.delta))
        self.c = [rng.randrange(1, 10 ** 6) for _ in range(self.E)]
        self.trees = []
        for tree in spanning_trees(n, edges):
            self.trees.append(self._prepare(tree))

    def _prepare(self, tree):
        """For each tree edge: the nodes on its tail side, and for each other edge
        the signed tree path closing its cycle."""
        n, edges = self.n, self.edges
        adj = [[] for _ in range(n)]
        for i in tree:
            u, v = edges[i]
            adj[u].append((v, i))
            adj[v].append((u, i))
        parent, pedge, order = [None] * n, [None] * n, [0]
        for u in order:
            for v, i in adj[u]:
                if i != pedge[u]:
                    parent[v], pedge[v] = u, i
                    order.append(v)
        nontree = [i for i in range(self.E) if i not in tree]

        def path_to_root(a):
            out = []
            while parent[a] is not None:
                out.append((pedge[a], a))
                a = parent[a]
            return out

        cycles = []
        for e in nontree:
            u, v = edges[e]
            if u == v:
                cycles.append(())
                continue
            # unit flow on e goes u -> v and returns v -> u along the tree
            pu, pv = path_to_root(u), path_to_root(v)
            common = {i for i, _ in pu} & {i for i, _ in pv}
            sign = {}
            for i, child in pv:
                if i not in common:
                    sign[i] = 1 if edges[i][0] == child else -1
            for i, child in pu:
                if i not in common:
                    sign[i] = -1 if edges[i][0] == child else 1
            cycles.append(tuple(sorted(sign.items())))
        return tree, nontree, order, parent, pedge, cycles

    def volume(self, K, b):
        d, c, edges = self.d, self.c, self.edges
        total = Fraction(0)
        for tree, nontree, order, parent, pedge, cycles in self.trees:
            denom = 1
            gam = []
            for e, cyc in zip(nontree, cycles):
                g = c[e] + sum(s * c[i] for i, s in cyc)
                gam.append(g)
                denom *= g
            assert denom != 0
            # tree flows with all other edges at zero, plus the perturbation part
            sub = list(b)
            eps = list(self.delta)
            base, pert = {}, {}
            for u in reversed(order[1:]):
                i, p = pedge[u], parent[u]
                s = 1 if edges[i][0] == u else -1
                base[i], pert[i] = s * sub[u], s * eps[u]
                sub[p] += sub[u]
                eps[p] += eps[u]
            for bits in product((0, 1), repeat=d):
                val = dict(base)
                cv = 0
                sign = 1
                for e, cyc, bit in zip(nontree, cycles, bits):
                    if bit:
                        cv += c[e] * K
                        for i, s in cyc:
                            val[i] += s * K
                    else:
                        sign = -sign      # -c.g with g pointing up from the lower bound
                for i in tree:
                    x, p = val[i], pert[i]
                    if x < 0 or x > K or (x == 0 and p < 0) or (x == K and p > 0):
                        break
                    cv += c[i] * x
                else:
                    total += Fraction(sign * cv ** d, denom)
        return total / factorial(d)


@lru_cache(maxsize=None)
def phi(n, edges, p, q):
    """Phi_G(p/q) exactly.  p = 0 means the small-f coefficient vol_G, so that
    Phi_G(f) = vol_G * f**(E-n) for f small."""
    loops = sum(1 for u, v in edges if u == v)
    core = tuple(e for e in edges if e[0] != e[1])
    if n == 1:
        value = Fraction(1)
        return value if p == 0 else Fraction(p, q) ** (loops - 1)
    poly = FlowPolytope(n, core)
    deg = [0] * n
    half = [0] * n                      # (out - in)/2 for the orientation u -> v
    for u, v in core:
        deg[u] += 1
        deg[v] += 1
        half[u] += 1
        half[v] -= 1
    assert all(h % 2 == 0 for h in half)
    half = [h // 2 for h in half]
    if p == 0:
        return poly.volume(1, half)
    # y in [0,p]^E, centred net flow q*r_u with |q r_u| <= p*deg_u/2
    ranges = [range(-(p * deg[u] // (2 * q)), p * deg[u] // (2 * q) + 1)
              for u in range(n - 1)]
    # cuts: a node set S carries net flow q*sum(r_S), which must stay strictly
    # inside +-p*cut(S)/2 for the volume to be non-zero
    cuts = []
    for mask in range(1, 2 ** (n - 1)):
        S = [u for u in range(n - 1) if mask >> u & 1]
        size = sum(1 for u, v in core if (u in S) != (v in S))
        cuts.append((S, p * size))
    total = Fraction(0)
    done = {}
    for r in product(*ranges):
        if any(2 * q * abs(sum(r[u] for u in S)) >= cap for S, cap in cuts):
            continue
        key = max(r, tuple(-x for x in r))           # the volume is even in r
        if key not in done:
            flows = list(key) + [-sum(key)]
            done[key] = poly.volume(p, [q * x + p * h for x, h in zip(flows, half)])
        total += done[key]
    f = Fraction(p, q)
    return total / Fraction(q) ** poly.d * f ** loops / f


def orbit_representatives(n):
    """Even partitions of Z/n up to rotation and reflection, with orbit sizes."""
    maps = [tuple((s * j + r) % n for j in range(n)) for s in (1, -1) for r in range(n)]
    for lab, nb in even_partitions(n):
        images = set()
        minimal = True
        for g in maps:
            names, img = {}, []
            for j in g:
                a = lab[j]
                if a not in names:
                    names[a] = len(names)
                img.append(names[a])
            img = tuple(img)
            if img < lab:
                minimal = False
                break
            images.add(img)
        if minimal:
            yield lab, nb, len(images)


@lru_cache(maxsize=None)
def graph_weights(m, cache=None):
    """{(n, canonical edges): total cumulant weight} for the 2m-cycle."""
    path = os.path.join(cache or CACHE, 'weights_%d.json' % m)
    if os.path.exists(path):
        with open(path, encoding='utf-8') as fh:
            return {(n, tuple(map(tuple, e))): Fraction(w) for n, e, w in json.load(fh)}
    kap = {j: kappa(j) for j in range(2, 2 * m + 1, 2)}
    out = {}
    for lab, nb, size in orbit_representatives(2 * m):
        sizes = [0] * nb
        for a in lab:
            sizes[a] += 1
        w = Fraction(size)
        for s in sizes:
            w *= kap[s]
        edges = tuple(sorted((min(lab[j], lab[(j + 1) % (2 * m)]),
                              max(lab[j], lab[(j + 1) % (2 * m)])) for j in range(2 * m)))
        key = (nb, canonical(nb, edges))
        out[key] = out.get(key, 0) + w
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + '.tmp', 'w', encoding='utf-8') as fh:
        json.dump([[n, e, str(w)] for (n, e), w in out.items()], fh)
    os.replace(path + '.tmp', path)
    return out


def small_f_moment(m):
    """mu_{2m}(f) for small f as {power of f: coefficient}."""
    poly = {}
    for (n, edges), w in graph_weights(m).items():
        power = 2 * m - n
        poly[power] = poly.get(power, 0) + w * phi(n, edges, 0, 1)
    return poly


def moment_at(m, p, q):
    """mu_{2m}(p/q) exactly, 0 < p/q <= 1."""
    return sum(w * phi(n, edges, p, q) for (n, edges), w in graph_weights(m).items())
