"""
Numerical tools accompanying the paper
"Degree-Mixing Spectra, Memory and Non-Backtracking Assortativity
 in Unimodular Random Networks".

Contents
--------
* newman_tree_kernel        : build (q, K) from a symmetric edge-degree matrix e
* srw_lag_matrix_finite     : exact a_t = E_pi[f(D_0) g(D_t)] on a finite (multi)graph
* nbw_lag_matrix_finite     : same for the stationary non-backtracking walk
* shape_expansion           : exact a_t for the unimodular tree mu_e (Newman's model)
* closed-form a_2, a_3      : formulas of Theorem 6.x
* joint_degree_config_model : finite random multigraph with prescribed joint degrees
"""
from __future__ import annotations

import itertools
from functools import lru_cache

import numpy as np
import scipy.sparse as sp


# ----------------------------------------------------------------------
# Kernel from a symmetric edge-degree distribution
# ----------------------------------------------------------------------
def newman_tree_kernel(degrees, e):
    """degrees: array of S distinct positive integers; e: SxS symmetric,
    nonnegative, sums to 1 (law of (D(X0), D(X1)) for a uniform oriented edge).
    Returns q (law of D(X0)), K (row-stochastic, q-reversible)."""
    degrees = np.asarray(degrees, dtype=float)
    e = np.asarray(e, dtype=float)
    assert np.allclose(e, e.T)
    assert abs(e.sum() - 1) < 1e-12
    q = e.sum(axis=1)
    K = e / q[:, None]
    return q, K


def ip(f, g, q):
    return float(np.sum(q * f * g))


def centered_degree(degrees, q):
    m = float(np.sum(q * degrees))
    g = degrees - m
    s2 = float(np.sum(q * g * g))
    return m, g, s2


# ----------------------------------------------------------------------
# Closed forms (Theorem: lag-2 and lag-3 in Newman's tree model)
# ----------------------------------------------------------------------
def closed_forms(degrees, K):
    d = np.asarray(degrees, dtype=float)
    S = len(d)
    I = np.eye(S)
    N = np.diag(1.0 / d)
    beta = K @ (1.0 / d)               # beta(j) = E[1/D_1 | D_0 = j]
    Bd = np.diag(beta)
    a1 = K.copy()
    a2 = Bd + K @ (I - N) @ K
    a3 = (N @ K @ N + Bd @ (I - N) @ K + K @ (I - N) @ Bd
          + K @ (I - N) @ K @ (I - N) @ K)
    return a1, a2, a3


# ----------------------------------------------------------------------
# Exact shape expansion on the tree mu_e
# ----------------------------------------------------------------------
def _enumerate_shapes(t):
    """Enumerate exploration shapes of a length-t walk on a tree.
    A shape is described by: parent array, per-vertex lists of departure
    factors ('b' = back to a specific explored neighbour -> 1/d,
    ('n', k) = to a new neighbour when k neighbours already explored
    -> (d-k)/d), and the end vertex.  Yields (parent, factors, end)."""
    # state: parent(list), nbrs(list of lists), nexpl(list), factors(list of lists), cur
    out = []

    def rec(parent, nbrs, nexpl, factors, cur, steps):
        if steps == t:
            out.append((tuple(parent), tuple(tuple(f) for f in factors), cur))
            return
        # back moves
        for w in list(nbrs[cur]):
            factors[cur].append('b')
            rec(parent, nbrs, nexpl, factors, w, steps + 1)
            factors[cur].pop()
        # new move
        k = nexpl[cur]
        factors[cur].append(('n', k))
        v = len(parent)
        parent.append(cur)
        nbrs.append([cur])
        nbrs[cur].append(v)
        nexpl.append(1)
        nexpl[cur] += 1
        factors.append([])
        rec(parent, nbrs, nexpl, factors, v, steps + 1)
        factors.pop()
        nexpl[cur] -= 1
        nexpl.pop()
        nbrs[cur].pop()
        nbrs.pop()
        parent.pop()
        factors[cur].pop()

    rec([-1], [[]], [0], [[]], 0, 0)
    return out


def shape_expansion(degrees, q, K, t):
    """Exact operator a_t on L^2(q) for the unimodular tree mu_e:
    <f, a_t g>_q = E_pi[f(D(X_0)) g(D(X_t))] for simple random walk."""
    d = np.asarray(degrees, dtype=float)
    S = len(d)
    W = np.zeros((S, S))
    for parent, factors, end in _enumerate_shapes(t):
        nv = len(parent)
        omega = []
        for v in range(nv):
            w = np.ones(S)
            for fac in factors[v]:
                if fac == 'b':
                    w = w / d
                else:
                    k = fac[1]
                    w = w * (d - k) / d
            omega.append(w)
        children = [[] for _ in range(nv)]
        for v in range(1, nv):
            children[parent[v]].append(v)
        # path root -> end
        path = [end]
        while path[-1] != 0:
            path.append(parent[path[-1]])
        path = path[::-1]
        onpath = set(path)

        @lru_cache(maxsize=None)
        def msg(v):
            # message from off-path subtree rooted at v to its parent: vector over parent degree
            s = omega[v].copy()
            for c in children[v]:
                s = s * msg(c)
            return K @ s

        def svec(v):
            s = omega[v].copy()
            for c in children[v]:
                if c not in onpath:
                    s = s * msg(c)
            return s

        M = np.diag(q * svec(path[0]))
        for v in path[1:]:
            M = M @ K @ np.diag(svec(v))
        W += M
    return W / q[:, None]


# ----------------------------------------------------------------------
# Finite graphs
# ----------------------------------------------------------------------
def joint_degree_config_model(degrees, Nund, rng):
    """Random multigraph with N_jk undirected edges between degree classes j,k
    (Nund symmetric integer matrix; diagonal = edges inside a class).
    Number of vertices of degree d_j is n_j = (sum_k Nund[j,k] + Nund[j,j]) / d_j.
    Returns edge list (u,v) and degree array."""
    degrees = list(degrees)
    S = len(degrees)
    Nund = np.asarray(Nund, dtype=int)
    stubs_needed = [int(Nund[j].sum() + Nund[j, j]) for j in range(S)]
    n = []
    for j in range(S):
        assert stubs_needed[j] % degrees[j] == 0, (j, stubs_needed[j])
        n.append(stubs_needed[j] // degrees[j])
    offs = np.concatenate([[0], np.cumsum(n)])
    deg = np.concatenate([[degrees[j]] * n[j] for j in range(S)]).astype(int)
    # stubs per class, shuffled
    pools = []
    for j in range(S):
        st = np.repeat(np.arange(offs[j], offs[j + 1]), degrees[j])
        rng.shuffle(st)
        pools.append(list(st))
    edges = []
    for j in range(S):
        for k in range(j, S):
            if j == k:
                cnt = Nund[j, j]
                block = [pools[j].pop() for _ in range(2 * cnt)]
                rng.shuffle(block)
                for a in range(cnt):
                    edges.append((block[2 * a], block[2 * a + 1]))
            else:
                cnt = Nund[j, k]
                A = [pools[j].pop() for _ in range(cnt)]
                B = [pools[k].pop() for _ in range(cnt)]
                rng.shuffle(B)
                edges.extend(zip(A, B))
    for j in range(S):
        assert len(pools[j]) == 0
    return np.array(edges, dtype=int), deg


def adjacency(edges, nvert):
    u, v = edges[:, 0], edges[:, 1]
    data = np.ones(len(edges))
    A = sp.coo_matrix((data, (u, v)), shape=(nvert, nvert))
    A = (A + A.T).tocsr()   # self-loops contribute 2 to the diagonal, degree counts correctly
    return A


def srw_lag_matrix_finite(edges, deg, degrees, tmax):
    """Return list a_t (t=0..tmax) of SxS matrices with
    <f, a_t g>_q = E_pi[f(D(X0)) g(D(Xt))] on the finite multigraph."""
    nvert = len(deg)
    A = adjacency(edges, nvert)
    dinv = 1.0 / deg
    P = sp.diags(dinv) @ A
    S = len(degrees)
    cls = np.array([degrees.index(x) for x in deg])
    pi = deg / deg.sum()
    q = np.array([pi[cls == j].sum() for j in range(S)])
    res = []
    # vectors h_k = 1{D = d_k}
    H = np.zeros((nvert, S))
    for k in range(S):
        H[cls == k, k] = 1.0
    cur = H.copy()
    for t in range(tmax + 1):
        W = np.zeros((S, S))
        for j in range(S):
            W[j] = (pi[cls == j][:, None] * cur[cls == j]).sum(axis=0)
        res.append(W / q[:, None])
        cur = P @ cur
    return q, res


def nbw_lag_matrix_finite(edges, deg, degrees, tmax):
    """Stationary non-backtracking walk on oriented edges (min degree >= 2).
    Returns q and list of SxS matrices b_t with
    <f, b_t g>_q = E[f(D(tail_0)) g(D(tail_t))]."""
    nvert = len(deg)
    m = len(edges)
    # oriented edges: 2i = (u->v), 2i+1 = (v->u)
    tail = np.empty(2 * m, dtype=int)
    head = np.empty(2 * m, dtype=int)
    tail[0::2], head[0::2] = edges[:, 0], edges[:, 1]
    tail[1::2], head[1::2] = edges[:, 1], edges[:, 0]
    # outgoing oriented edges per vertex
    out = [[] for _ in range(nvert)]
    for idx in range(2 * m):
        out[tail[idx]].append(idx)
    rows, cols, vals = [], [], []
    for idx in range(2 * m):
        y = head[idx]
        rev = idx ^ 1
        cand = [c for c in out[y] if c != rev]
        w = 1.0 / len(cand)
        for c in cand:
            rows.append(idx); cols.append(c); vals.append(w)
    B = sp.csr_matrix((vals, (rows, cols)), shape=(2 * m, 2 * m))
    S = len(degrees)
    cls_v = np.array([degrees.index(x) for x in deg])
    cls_e = cls_v[tail]
    q = np.array([(cls_e == j).mean() for j in range(S)])
    H = np.zeros((2 * m, S))
    for k in range(S):
        H[cls_e == k, k] = 1.0
    cur = H.copy()
    res = []
    for t in range(tmax + 1):
        W = np.zeros((S, S))
        for j in range(S):
            W[j] = cur[cls_e == j].sum(axis=0) / (2 * m)
        res.append(W / q[:, None])
        cur = B @ cur
    return q, res


def corr_from_operator(a, g, q, s2):
    return ip(g, a @ g, q) / s2
