# Typical eigenstate entanglement of translation-invariant free fermions

Paper: [typical-eigenstate-entanglement-free-fermions.pdf](typical-eigenstate-entanglement-free-fermions.pdf)

Yitzchak Shmalo. Hackl, Vidmar, Rigol and Bianchi conjectured that, to leading order in the volume, the average eigenstate entanglement of a translation-invariant quadratic fermion Hamiltonian does not depend on the Hamiltonian. We prove this in every dimension, state by state. For regions of a fixed shape the variance over eigenstates is of the order of the volume, with a Gaussian limit common to all Hamiltonians. In thermal and generalised Gibbs ensembles, mean and variance are momentum averages of their values at constant filling. In a chain away from criticality two Hamiltonians give almost every eigenstate the same entropy up to a vanishing error. The common curve is a sum of volumes of flow polytopes. This gives seven terms at small fraction, bounds at two fractions, and a proof that it lies below the curve of random Gaussian states. It depends on the shape of the region. For the particle-conserving model with one orbital per site on a finite abelian group, the additive energy of a small region governs its average and fluctuations. A region of positive density has a variance of the order of the volume exactly when one of its Fourier coefficients is that large.

The paper is `typical-eigenstate-entanglement-free-fermions.tex` / `typical-eigenstate-entanglement-free-fermions.pdf`; its figures are in `fig/`.

## Programs

Python 3 with numpy, scipy and matplotlib. Run from the `code/` folder, for example `python area_law_fig.py`. Some searches take hours.

Three programs take arguments:

    python certified_bounds.py ../data/moments.jsonl 1/2    (or 1/4)
    python fifth_order_homometric.py "six points"           (or "nine points")
    python run_exact.py out.jsonl at:3:1/2 series:2         (items are at:m:p/q or series:m)

- `code/area_law_fig.py`: Figure: the difference from the reference chain for the ground state and for typical states.
- `code/certified_bounds.py`: Two-sided certified bounds for s = S_A / (|A| ln 2) from exact moments.
- `code/check_identity.py`: Exact finite-size identity, checked by brute force over all 2^V eigenstates:
- `code/comb_exact.py`: Exact limit on every second site for a paired chain: s = 3/8 + (1/(8 ln 2)) * average over k of F(theta_k), F = h((1+|cos(theta/2)|)/2) + h((1+|sin(theta/2)|)/2), theta_k the angle between n(k) and n(k+pi).
- `code/fifth_order_control.py`: Control for fifth_order_homometric.py: the same partition sum, with differences taken mod V, against the covariance over all 2^V sign choices.
- `code/fifth_order_fast.py`: The 1/V^4 term of the variance for any finite set of integers, by contracting momenta.
- `code/fifth_order_graphs.py`: (1) The two counts for an interval as polynomials in its length. (2) Which gluing graphs separate the homometric nine point pair.
- `code/fifth_order_homometric.py`: Exact 1/V^4 term of Var S_a over all eigenstates for a fixed set of integers A in Z/V, V large.
- `code/figures.py`: All figures of the paper, from data/*.json and the exact engine. Usage: python figures.py [name ...] -> fig/<name>.pdf
- `code/flat_fig.py`: Figure for the flat-region theorem, with its series saved; first checks the limit law.
- `code/flat_poly_check.py`: Variance over random eigenstates of tr C(1-C) (the particle-number variance of the region) and of tr (C(1-C))^2, against V theta^2. theta = largest nontrivial Fourier coefficient of A over |A|.
- `code/flat_variance_check.py`: Checks for the flat-region theorem. C = sum of eps_k v_k v_k^* on the region, eps_k Bernoulli(p).
- `code/floor_check.py`: Try to break the floor: for every configuration and mode, sum_psi |D_{chi psi}| >= 2 kappa(f), and Var S >= kappa^2/8.
- `code/flowvol.py`: Exact moments of the compressed random circulant, hence the exact volume-law entanglement of typical free-fermion eigenstates.
- `code/fluct.py`: Spread of eigenstate entanglement in free fermion chains: variance per site and shape of the law.
- `code/fluct_fig.py`: Figure for the fluctuations: variance per site for four chains, and the shape of the law.
- `code/interaction_check.py`: Pair interactions of momentum modes, D = S(11) - S(10) - S(01) + S(00), for flat regions at p = 1/2.
- `code/interaction_var.py`: The variance itself with many samples, to set beside the bound printed by interaction_check.py.
- `code/numerics.py`: Finite-size data for the figures. Each block writes data/<name>.json and is skipped if that file exists. Usage: python numerics.py [block ...]
- `code/reciprocity_check.py`: Is the count for every joining even partition of two traces a polynomial in the interval length of parity (positions - blocks + 1)? Checked with up to four blocks.
- `code/run_exact.py`: Exact moments mu_{2m}(f) at rational f, and the small-f polynomials. Writes one JSON line per finished item, so a stopped run keeps its results.
- `code/series_table.py`: Assemble ln2 - S/|A| = sum_k c_k f^k from the stored moment polynomials. The f^7 term of mu_14 is pairings only, i.e. the random Toeplitz moment 325719/10.
- `code/strict.py`: s(f) < s_Gauss(f): exact check of the one polynomial inequality used, and a numerical check of the two-moment bound on a grid.

Programs that need an input file or a number take it on the command line; the docstring of each says which.
