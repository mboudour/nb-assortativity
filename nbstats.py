"""Core numerics for the revised paper "Non-backtracking assortativity in
unimodular random networks".

Everything here is exact, conditional on a finite graph:

* oriented-edge representation of a simple graph,
* exact stationary lag correlations of the simple random walk (SRW) and of the
  non-backtracking walk (NBW), with an arbitrary vertex observable,
* the degree-mixing kernel K of the graph and the K^t prediction,
* the beyond-2K deviation delta_t (degree and mid-rank observable),
* the operator-level deviation D_t = ||b_t - K^t|| on L^2_0(q),
* shortest-path distance assortativity (MacCarron, Mannion and Platini 2023),
* a joint-degree-preserving swap Markov chain (numba), with invariant checks.

Conventions
-----------
Oriented edge o in {0,...,2m-1}: undirected edge i = o >> 1, slot p = o & 1.
head(o) = E[i, p], tail(o) = E[i, 1-p].  The stationary law of the NBW is the
uniform law on oriented edges, and Y_t = tail(o_t).  The NBW transition is
(u -> v) -> (v -> w) with w != u, probability 1/(deg v - 1).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph as csg
from scipy.sparse.linalg import LinearOperator, eigsh
import networkx as nx
from numba import njit

T_DEFAULT = 6


# ----------------------------------------------------------------------------
# preprocessing
# ----------------------------------------------------------------------------
def simple_undirected(G):
    """Undirected simple graph: drop direction, weights, loops, multi-edges."""
    H = nx.Graph()
    H.add_nodes_from(G.nodes())
    H.add_edges_from((u, v) for u, v in G.edges() if u != v)
    return H


def core2_giant(G):
    """Giant component of the 2-core, plus counts after each stage."""
    H = simple_undirected(G)
    H.remove_nodes_from([v for v in list(H) if H.degree(v) == 0])
    counts = {"n_simple": H.number_of_nodes(), "m_simple": H.number_of_edges()}
    C = nx.k_core(H, 2)
    counts.update(n_core=C.number_of_nodes(), m_core=C.number_of_edges())
    comp = max(nx.connected_components(C), key=len)
    C = C.subgraph(comp).copy()
    # the giant component of a 2-core has minimum degree >= 2
    counts.update(n=C.number_of_nodes(), m=C.number_of_edges())
    return C, counts


def to_arrays(G):
    G = nx.convert_node_labels_to_integers(G)
    E = np.array(list(G.edges()), dtype=np.int64)
    n = G.number_of_nodes()
    deg = np.bincount(E.ravel(), minlength=n).astype(np.int64)
    return E, deg


# ----------------------------------------------------------------------------
# exact lag correlations
# ----------------------------------------------------------------------------
class Oriented:
    """Oriented-edge arrays of a simple graph given by an edge array E."""

    def __init__(self, E, deg):
        self.E = E
        self.deg = deg
        self.n = len(deg)
        self.m = len(E)
        o = np.arange(2 * self.m)
        i, p = o >> 1, o & 1
        self.head = E[i, p]
        self.tail = E[i, 1 - p]
        self.rev = o ^ 1

    def nb_step(self, h):
        """(B h)(o) = mean of h over the continuations of o (NBW).  At a leaf
        (degree one) the walk is reflected: the only continuation is rev(o)."""
        S = np.bincount(self.tail, weights=h, minlength=self.n)
        v = self.head
        d = self.deg[v]
        out = np.empty_like(h)
        ok = d > 1
        out[ok] = (S[v[ok]] - h[self.rev[ok]]) / (d[ok] - 1)
        out[~ok] = h[self.rev[~ok]]
        return out

    def srw_step(self, x):
        """(P x)(v) for a vertex function x (SRW)."""
        S = np.bincount(self.tail, weights=x[self.head], minlength=self.n)
        return S / self.deg


def degree_classes(deg, E):
    """Degree classes, degree-biased law q, kernel K (from tail/head degrees)."""
    ds, inv = np.unique(deg, return_inverse=True)
    a = np.concatenate([inv[E[:, 0]], inv[E[:, 1]]])
    b = np.concatenate([inv[E[:, 1]], inv[E[:, 0]]])
    e = np.zeros((len(ds), len(ds)))
    np.add.at(e, (a, b), 1.0)
    e /= e.sum()
    q = e.sum(1)
    K = e / q[:, None]
    return ds, inv, q, K, e


def midrank(ds, q):
    """Mid-distribution transform h(j) = F_q(j-) + q_j / 2 (bounded observable)."""
    F = np.concatenate([[0.0], np.cumsum(q)[:-1]])
    return F + q / 2


def profiles(E, deg, T=T_DEFAULT, observables=("degree", "rank"), srw=True):
    """Exact stationary lag correlations on a finite simple graph.

    Returns a dict with, for each observable x in {degree, rank}:
      nb[x][t]   : Corr(x(Y_0), x(Y_t)) for the stationary NBW,
      ker[x][t]  : <x_c, K^t x_c>_q / Var_q(x)  (Markov(K) prediction),
      delta[x][t]: nb - ker,
    and srw[t] for the degree observable along the SRW (r_t).
    Requires min degree >= 2 for the NBW."""
    O = Oriented(E, deg)
    ds, inv, q, K, e = degree_classes(deg, E)
    obs = {}
    for name in observables:
        if name == "degree":
            val = ds.astype(float)
        elif name == "rank":
            val = midrank(ds, q)
        mean = float(np.sum(q * val))
        var = float(np.sum(q * (val - mean) ** 2))
        obs[name] = (val, mean, var)
    out = {"nb": {}, "ker": {}, "delta": {}}
    for name, (val, mean, var) in obs.items():
        x = val[inv] - mean                       # vertex function
        fe = x[O.tail]                            # on oriented edges: value at Y_0
        h = fe.copy()
        nb = []
        for t in range(T + 1):
            nb.append(float(np.mean(fe * h) / var))
            h = O.nb_step(h)
        g = val - mean
        hk = g.copy()
        ker = []
        for t in range(T + 1):
            ker.append(float(np.sum(q * g * hk) / var))
            hk = K @ hk
        out["nb"][name] = nb
        out["ker"][name] = ker
        out["delta"][name] = [a - b for a, b in zip(nb, ker)]
    if srw:
        val, mean, var = obs["degree"]
        x = val[inv] - mean
        pi = deg / deg.sum()
        h = x.copy()
        r = []
        for t in range(T + 1):
            r.append(float(np.sum(pi * x * h) / var))
            h = O.srw_step(h)
        out["srw"] = r
    out["r"] = out["nb"]["degree"][1]
    return out


def operator_deviation(E, deg, t, k=1):
    """D_t = || b_t - K^t || on L^2_0(q) (q-self-adjoint), via Lanczos.
    b_t psi (j) = E[psi(D(Y_t)) | D(Y_0) = j] for the stationary NBW."""
    O = Oriented(E, deg)
    ds, inv, q, K, e = degree_classes(deg, E)
    C = len(ds)
    cls_tail = inv[O.tail]
    sq = np.sqrt(q)
    Kt = np.linalg.matrix_power(K, t)

    def bt(psi):
        h = psi[cls_tail]
        for _ in range(t):
            h = O.nb_step(h)
        return np.bincount(cls_tail, weights=h, minlength=C) / (2 * O.m * q)

    def mv(y):
        y = np.asarray(y).ravel()
        y = y - sq * (sq @ y)                    # project onto L^2_0 (in sqrt(q) coords)
        psi = y / sq
        z = sq * (bt(psi) - Kt @ psi)
        return z - sq * (sq @ z)

    if C <= 1:
        return 0.0
    A = LinearOperator((C, C), matvec=mv, dtype=float)
    if C <= 60:
        M = np.column_stack([mv(np.eye(C)[:, j]) for j in range(C)])
        M = (M + M.T) / 2
        return float(np.max(np.abs(np.linalg.eigvalsh(M))))
    w = eigsh(A, k=k, which="LM", return_eigenvectors=False, tol=1e-8, maxiter=5000, v0=np.ones(C) / np.sqrt(C))
    return float(np.max(np.abs(w)))


def distance_assortativity(E, deg, lmax=4, sources=None, rng=None, max_sources=1000):
    """r_ell: Pearson correlation of degrees over ordered vertex pairs at
    shortest-path distance exactly ell (MacCarron, Mannion and Platini 2023).
    Exact if all vertices are sources; otherwise uniform-source estimate."""
    n = len(deg)
    A = sp.coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])),
                      shape=(n, n)).tocsr()
    if sources is None:
        if n <= max_sources:
            sources = np.arange(n)
        else:
            rng = rng or np.random.default_rng(0)
            sources = rng.choice(n, size=max_sources, replace=False)
    d = deg.astype(float)
    S = {l: np.zeros(5) for l in range(1, lmax + 1)}   # count, sum x, sum y, sum xy, sum x2+y2
    for chunk in np.array_split(sources, max(1, len(sources) // 200)):
        Dm = csg.dijkstra(A, unweighted=True, indices=chunk, limit=lmax + 0.5)
        for r, s in enumerate(chunk):
            row = Dm[r]
            for l in range(1, lmax + 1):
                idx = np.nonzero(row == l)[0]
                if idx.size:
                    x = d[s]; y = d[idx]
                    S[l] += [idx.size, x * idx.size, y.sum(), x * y.sum(), x * x * idx.size + (y * y).sum()]
    res = []
    for l in range(1, lmax + 1):
        c, sx, sy, sxy, sq2 = S[l]
        if c == 0:
            res.append(np.nan); continue
        # symmetrised Pearson (ordered pairs counted both ways)
        mu = (sx + sy) / (2 * c)
        var = sq2 / (2 * c) - mu ** 2
        cov = sxy / c - mu ** 2
        res.append(float(cov / var) if var > 0 else np.nan)
    return res


# ----------------------------------------------------------------------------
# joint-degree-preserving swap chain
# ----------------------------------------------------------------------------
def build_chain_state(E, deg):
    """Arrays for the numba chain: CSR adjacency with a slot pointer per
    oriented edge, and lists of oriented edges grouped by head degree."""
    n, m = len(deg), len(E)
    o = np.arange(2 * m)
    head = E[o >> 1, o & 1]
    tail = E[o >> 1, 1 - (o & 1)]
    order = np.argsort(tail, kind="stable")
    ptr = np.zeros(n + 1, dtype=np.int64)
    ptr[1:] = np.cumsum(deg)
    nbr = head[order].astype(np.int64)
    slot = np.empty(2 * m, dtype=np.int64)
    slot[order] = np.arange(2 * m)            # position of oriented edge o in tail's list
    hdeg = deg[head]
    cls_order = np.argsort(hdeg, kind="stable").astype(np.int64)
    dvals = np.unique(hdeg)
    cls_ptr_by_deg = np.full(deg.max() + 2, -1, dtype=np.int64)
    cls_end_by_deg = np.full(deg.max() + 2, -1, dtype=np.int64)
    starts = np.searchsorted(hdeg[cls_order], dvals, side="left")
    ends = np.searchsorted(hdeg[cls_order], dvals, side="right")
    cls_ptr_by_deg[dvals] = starts
    cls_end_by_deg[dvals] = ends
    return dict(E=E.copy(), deg=deg, ptr=ptr, nbr=nbr, slot=slot, cls_list=cls_order,
                cls_start=cls_ptr_by_deg, cls_end=cls_end_by_deg)


@njit(cache=True)
def _has_edge(x, y, ptr, nbr, deg):
    if deg[x] > deg[y]:
        x, y = y, x
    for s in range(ptr[x], ptr[x + 1]):
        if nbr[s] == y:
            return True
    return False


@njit(cache=True)
def _run_chain(E, deg, ptr, nbr, slot, cls_list, cls_start, cls_end, attempts, seed):
    """Restricted (joint-degree-preserving) double-edge swaps.
    Proposal: oriented edge o1 = (a -> b) uniform; oriented edge o2 = (c -> d)
    uniform among oriented edges whose head has degree deg(b).  Proposed graph:
    {a,b},{c,d} -> {a,d},{c,b}.  Rejected (state unchanged) if not simple or a
    no-op.  The proposal is symmetric, so the chain is reversible w.r.t. the
    uniform law on its communicating class; by Czabarka et al. (2015) the
    restricted swaps connect all realisations of the joint degree matrix on the
    fixed vertex set, so the stationary law is uniform on all of them."""
    np.random.seed(seed)
    m2 = 2 * E.shape[0]
    acc = 0
    for _ in range(attempts):
        o1 = np.random.randint(0, m2)
        i = o1 >> 1; p = o1 & 1
        b = E[i, p]; a = E[i, 1 - p]
        kb = deg[b]
        s0 = cls_start[kb]; s1 = cls_end[kb]
        o2 = cls_list[s0 + np.random.randint(0, s1 - s0)]
        j = o2 >> 1; p2 = o2 & 1
        if i == j:
            continue
        d = E[j, p2]; c = E[j, 1 - p2]
        if b == d or a == c:
            continue
        if a == d or c == b:
            continue
        if _has_edge(a, d, ptr, nbr, deg) or _has_edge(c, b, ptr, nbr, deg):
            continue
        # update edge array
        E[i, p] = d
        E[j, p2] = b
        # oriented edges: o1 = (a->b) becomes (a->d): its slot in a's list now holds d
        nbr[slot[o1]] = d
        # o2 = (c->d) becomes (c->b)
        nbr[slot[o2]] = b
        # reverse edges: r1 = (b->a) becomes (d->a); r2 = (d->c) becomes (b->c)
        r1 = o1 ^ 1; r2 = o2 ^ 1
        s_r1 = slot[r1]; s_r2 = slot[r2]          # s_r1 in b's list, s_r2 in d's list
        slot[r1] = s_r2; nbr[s_r2] = a            # d's list: c -> a
        slot[r2] = s_r1; nbr[s_r1] = c            # b's list: a -> c
        acc += 1
    return acc


class SwapChain:
    """Restricted-swap chain.  With independent_streams=True (default; used for all
    reported results) every call draws its seed from a numpy SeedSequence spawned
    from the chain's base seed, so chains with different base seeds have
    statistically independent streams.  independent_streams=False reproduces the
    first-round runs (archived in results/archive_v1), in which consecutive calls
    reseeded with seed+1, seed+2, ..., so chains with consecutive base seeds shared
    streams with an offset."""

    def __init__(self, E, deg, seed, independent_streams=True):
        self.st = build_chain_state(E, deg)
        self.seed = int(seed)
        self.attempts = 0
        self.accepted = 0
        self._ss = np.random.SeedSequence(int(seed)) if independent_streams else None

    def run(self, attempts):
        s = self.st
        if self._ss is None:
            self.seed += 1
        else:
            self.seed = int(self._ss.spawn(1)[0].generate_state(1)[0] % (2**31 - 1))
        acc = _run_chain(s["E"], s["deg"], s["ptr"], s["nbr"], s["slot"], s["cls_list"],
                         s["cls_start"], s["cls_end"], int(attempts), self.seed)
        self.attempts += int(attempts)
        self.accepted += int(acc)
        return acc

    @property
    def E(self):
        return self.st["E"]


def check_invariants(E0, E1, deg):
    """Degree sequence and joint-degree counts identical; graph simple."""
    n = len(deg)
    if not np.array_equal(np.bincount(E1.ravel(), minlength=n), deg):
        return False
    if np.any(E1[:, 0] == E1[:, 1]):
        return False
    key = np.minimum(E1[:, 0], E1[:, 1]) * n + np.maximum(E1[:, 0], E1[:, 1])
    if len(np.unique(key)) != len(key):
        return False

    def jdm(E):
        a, b = deg[E[:, 0]], deg[E[:, 1]]
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        u, c = np.unique(lo * (deg.max() + 1) + hi, return_counts=True)
        return u, c
    u0, c0 = jdm(E0); u1, c1 = jdm(E1)
    return np.array_equal(u0, u1) and np.array_equal(c0, c1)


def edge_overlap(E0, E1, n):
    k0 = np.minimum(E0[:, 0], E0[:, 1]) * n + np.maximum(E0[:, 0], E0[:, 1])
    k1 = np.minimum(E1[:, 0], E1[:, 1]) * n + np.maximum(E1[:, 0], E1[:, 1])
    return float(np.isin(k1, k0).mean())


def transitivity(E, n):
    A = sp.coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])),
                      shape=(n, n)).tocsr()
    deg = np.asarray(A.sum(1)).ravel()
    tri6 = (A @ A).multiply(A).sum()             # 6 x triangles
    wedges = np.sum(deg * (deg - 1))             # 2 x connected triples
    return float(tri6 / wedges) if wedges > 0 else 0.0


# ----------------------------------------------------------------------------
# Monte Carlo inference
# ----------------------------------------------------------------------------
def mc_inference(obs, null, lags):
    """obs: array over lags; null: (B, lags).

    Descriptive: null mean, null sd, z = (obs - null mean) / null sd.
    Tests (primary, 'symmetric'): the observed graph and the B null graphs are
    pooled; centre and scale are computed from all B+1 values, and the same score
    |x - centre| / scale is applied to every member, so that under exchangeability
    the observed score is a uniform draw from the B+1 scores.  Lag-wise p-values and
    the global max-over-lags statistic T are ranks among the B+1 scores.  The
    plug-in versions (centre and scale from the null graphs only) are also returned
    for comparison under the key 'plugin'."""
    obs = np.asarray(obs)[lags]
    X = np.asarray(null)[:, lags]
    B = X.shape[0]
    mu = X.mean(0); sd = X.std(0, ddof=1)
    sd_safe = np.where(sd > 0, sd, np.inf)
    z = (obs - mu) / sd_safe
    # symmetric scoring
    Z = np.vstack([obs[None, :], X])
    muP = Z.mean(0); sdP = Z.std(0, ddof=1); sdP = np.where(sdP > 0, sdP, np.inf)
    S = np.abs(Z - muP) / sdP
    p = np.sum(S >= S[0] - 1e-12, axis=0) / (B + 1)
    T = S.max(1)
    p_global = float(np.sum(T >= T[0] - 1e-12) / (B + 1))
    # pooled-scale cutoff: 95% quantile of the null graphs' max-over-lags pooled scores
    # (on the scale of T_sym; not used for the envelope)
    c95_pooled = float(np.quantile(T[1:], 0.95))
    # plug-in (first-round) versions
    pp = (1 + np.sum(np.abs(X - mu) >= np.abs(obs - mu) - 1e-15, axis=0)) / (B + 1)
    Zn = np.abs((X - mu) / sd_safe).max(1)
    Tobs = float(np.abs(z).max())
    pg_plug = (1 + np.sum(Zn >= Tobs - 1e-12)) / (B + 1)
    # simultaneous envelope (Appendix C): null mean +/- c95 * null s.d., where c95 is the
    # 95% quantile of the null graphs' max-over-lags scores scaled by the null mean and
    # s.d. only (descriptive; the tests use the pooled scores)
    c95 = float(np.quantile(Zn, 0.95))
    return dict(null_mean=mu.tolist(), null_sd=sd.tolist(), z=z.tolist(), p=p.tolist(),
                T_global=Tobs, T_sym=float(T[0]), p_global=p_global, c95=c95, c95_pooled=c95_pooled, B=int(B),
                q025=np.quantile(X, 0.025, axis=0).tolist(),
                q975=np.quantile(X, 0.975, axis=0).tolist(),
                plugin=dict(p=pp.tolist(), p_global=float(pg_plug), c95=float(np.quantile(Zn, 0.95))))
