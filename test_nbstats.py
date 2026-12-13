"""Validation tests for nbstats.py.  Run: python3 test_nbstats.py

1. NBW transition matrix: rows sum to 1 and the uniform oriented-edge law is
   stationary (columns sum to 1).
2. r_0 = r_0^nb = 1, r_1 = r_1^nb = Newman's r (networkx), delta_1 = 0.
3. Agreement with the independent dense implementation in degmix.py.
4. Swap chain: degree sequence and joint-degree counts preserved, graph simple.
5. Swap chain: empirical law over all realisations of a small joint degree
   matrix is uniform (exact enumeration).
6. Transsortativity identity (Proposition in Section 5) on a finite graph,
   and on random graphs.
"""
import itertools
from fractions import Fraction
import numpy as np
import networkx as nx
import scipy.sparse as sp
from nbstats import (Oriented, profiles, to_arrays, SwapChain, check_invariants,
                     degree_classes, operator_deviation)
from degmix import nbw_lag_matrix_finite, srw_lag_matrix_finite, centered_degree, corr_from_operator

rng = np.random.default_rng(1)
ok = True


def report(name, cond):
    global ok
    print(("PASS " if cond else "FAIL ") + name)
    ok &= bool(cond)


def nb_matrix(O):
    rows, cols, vals = [], [], []
    for o in range(2 * O.m):
        v = O.head[o]
        for o2 in np.nonzero(O.tail == v)[0]:
            if o2 != O.rev[o]:
                rows.append(o); cols.append(o2); vals.append(1.0 / (O.deg[v] - 1))
    return sp.csr_matrix((vals, (rows, cols)), shape=(2 * O.m, 2 * O.m)).toarray()


graphs = {
    "karate 2-core": nx.k_core(nx.karate_club_graph(), 2),
    "random 3-reg + extra": nx.k_core(nx.gnm_random_graph(60, 150, seed=3), 2),
    "lollipop": nx.k_core(nx.lollipop_graph(5, 4), 2),
}
graphs["lollipop"] = nx.k_core(nx.barbell_graph(5, 3), 2)
for name, G in graphs.items():
    G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
    E, deg = to_arrays(G)
    O = Oriented(E, deg)
    Bm = nb_matrix(O)
    report(f"[{name}] NBW rows sum to 1", np.allclose(Bm.sum(1), 1))
    report(f"[{name}] uniform oriented-edge law stationary", np.allclose(Bm.sum(0), 1))
    # vectorised step equals the matrix
    h = rng.random(2 * O.m)
    report(f"[{name}] vectorised NBW step", np.allclose(O.nb_step(h), Bm @ h))
    pr = profiles(E, deg, T=6)
    rN = nx.degree_assortativity_coefficient(nx.Graph(list(map(tuple, E))))
    report(f"[{name}] r0 = r0^nb = 1", abs(pr["srw"][0] - 1) < 1e-12 and abs(pr["nb"]["degree"][0] - 1) < 1e-12)
    report(f"[{name}] r1 = r1^nb = Newman r", abs(pr["srw"][1] - rN) < 1e-10 and abs(pr["nb"]["degree"][1] - rN) < 1e-10)
    report(f"[{name}] delta_1 = 0 (degree, rank)", abs(pr["delta"]["degree"][1]) < 1e-12 and abs(pr["delta"]["rank"][1]) < 1e-12)
    degs = sorted(set(deg.tolist()))
    q, b = nbw_lag_matrix_finite(E, deg, degs, 6)
    q2, a = srw_lag_matrix_finite(E, deg, degs, 6)
    d = np.array(degs, float); m_, g, s2 = centered_degree(d, q)
    nb_old = [corr_from_operator(b[t], g, q, s2) for t in range(7)]
    srw_old = [corr_from_operator(a[t], g, q, s2) for t in range(7)]
    report(f"[{name}] agrees with dense implementation (NBW)", np.allclose(nb_old, pr["nb"]["degree"]))
    report(f"[{name}] agrees with dense implementation (SRW)", np.allclose(srw_old, pr["srw"]))
    # operator deviation dominates |delta|
    for t in (2, 3):
        Dt = operator_deviation(E, deg, t)
        report(f"[{name}] |delta_{t}| <= D_{t}", abs(pr["delta"]["degree"][t]) <= Dt + 1e-10)
    # swap chain invariants
    ch = SwapChain(E, deg, seed=5)
    ch.run(50 * len(E))
    report(f"[{name}] swap chain preserves degrees and JDM, stays simple (acc={ch.accepted/ch.attempts:.2f})",
           check_invariants(E, ch.E, deg))
    pr2 = profiles(ch.E, deg, T=3)
    report(f"[{name}] kernel prediction identical under swaps",
           np.allclose(pr2["ker"]["degree"], pr["ker"]["degree"][:4]))

# 5. uniformity on all realisations of a small JDM
G0 = nx.gnm_random_graph(7, 9, seed=1)   # 96 realisations of its joint degree matrix
E0, deg0 = to_arrays(G0)
n0 = len(deg0)


def key(E):
    return tuple(sorted(tuple(sorted(e)) for e in E.tolist()))


def jdm(E, deg):
    return sorted(tuple(sorted((deg[a], deg[b]))) for a, b in E.tolist())


target = jdm(E0, deg0)
allpairs = list(itertools.combinations(range(n0), 2))
real = set()
for comb in itertools.combinations(allpairs, len(E0)):
    Ec = np.array(comb)
    if np.array_equal(np.bincount(Ec.ravel(), minlength=n0), deg0) and jdm(Ec, deg0) == target:
        real.add(key(Ec))
ch = SwapChain(E0, deg0, seed=11)
counts = {}
ch.run(1000)
for s in range(60000):
    ch.run(25)
    k = key(ch.E)
    counts[k] = counts.get(k, 0) + 1
obs = np.array([counts.get(k, 0) for k in real])
chi2 = float(((obs - obs.mean()) ** 2 / obs.mean()).sum())
print(f"   realisations of the JDM: {len(real)}; visited: {len(counts)}; chi2 = {chi2:.1f} on {len(real)-1} df")
report("swap chain visits exactly the JDM realisations", set(counts) == real)
report("swap chain empirical law is uniform (chi2 below the 99.9% point)",
       chi2 < len(real) - 1 + 3.1 * np.sqrt(2 * (len(real) - 1)) + 10)


# 6. transsortativity identity, exact on finite graphs
def trans_identity(G):
    """Return sigma^2 delta_2 computed (i) from the NBW and (ii) as sum_k q_k c_k."""
    E, deg = to_arrays(G)
    ds, inv, q, K, e = degree_classes(deg, E)
    pr = profiles(E, deg, T=2, observables=("degree",), srw=False)
    m = float(np.sum(q * ds)); s2 = float(np.sum(q * (ds - m) ** 2))
    lhs = pr["delta"]["degree"][2] * s2
    # c_k: covariance of the degrees of an ordered pair of distinct neighbours of a
    # degree-k vertex, root weighted by the degree-biased law, centred at h_k
    Gi = nx.convert_node_labels_to_integers(G)
    h = (K @ ds.astype(float))
    rhs = 0.0
    tot = 2 * len(E)
    for v in Gi:
        k = Gi.degree(v); j = np.searchsorted(ds, k)
        nb = [Gi.degree(u) - h[j] for u in Gi[v]]
        s = sum(nb) ** 2 - sum(x * x for x in nb)        # sum over ordered distinct pairs
        rhs += (k / tot) * s / (k * (k - 1))
    return lhs, rhs


G = nx.Graph([(0, 1), (1, 2), (2, 0), (0, 3), (3, 4), (4, 5), (5, 0)])   # triangle and square at vertex 0
lhs, rhs = trans_identity(G)
E, deg = to_arrays(G)
pr = profiles(E, deg, T=2)
report(f"triangle+square: r2^nb = {pr['nb']['degree'][2]:.6f} (-2/5), K^2 = {pr['ker']['degree'][2]:.6f} (4/25), "
       f"delta2 = {pr['delta']['degree'][2]:.6f} (-14/25)",
       abs(pr['nb']['degree'][2] + 0.4) < 1e-12 and abs(pr['ker']['degree'][2] - 0.16) < 1e-12
       and abs(pr['delta']['degree'][2] + 0.56) < 1e-12)
report("transsortativity identity (triangle+square)", abs(lhs - rhs) < 1e-12)
worst = 0
for s in range(30):
    H = nx.k_core(nx.gnm_random_graph(40, 90, seed=100 + s), 2)
    H = H.subgraph(max(nx.connected_components(H), key=len)).copy()
    l, r = trans_identity(H)
    worst = max(worst, abs(l - r))
report(f"transsortativity identity on 30 random graphs (max error {worst:.1e})", worst < 1e-10)

print("ALL PASS" if ok else "SOME TESTS FAILED")
