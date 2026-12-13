"""Extended experiments (revision): repeated realisations, 2K-preserving null
envelopes, a clustering sweep, and real networks.

Null model: degree-class-preserving double-edge swaps (the joint degree matrix
e_jk is preserved exactly and graphs stay simple; cf. Stanton & Pinar 2012).
Run:  python3 experiments2.py   (writes results/results2.json and figures)."""
import json, os, sys, time
import numpy as np
import networkx as nx
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
T = 6


# ---------------------------------------------------------------- utilities
def graph_arrays(G):
    G = nx.convert_node_labels_to_integers(G)
    E = np.array(list(G.edges()), dtype=np.int64)
    n = G.number_of_nodes()
    deg = np.bincount(E.ravel(), minlength=n)
    return E, deg


def two_core(G):
    G = nx.Graph(G); G.remove_edges_from(nx.selfloop_edges(G))
    G = nx.k_core(G, 2)
    G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
    return G


def lag_profiles(E, deg, T=T):
    """Return dict with SRW r_t, NBW r_t, kernel prediction, all for t=0..T."""
    n = len(deg); m = len(E)
    tail = np.concatenate([E[:, 0], E[:, 1]]); head = np.concatenate([E[:, 1], E[:, 0]])
    rev = np.concatenate([np.arange(m) + m, np.arange(m)])
    w = deg[tail].astype(float)                 # uniform oriented edge <-> pi
    D0 = deg[tail].astype(float)
    mean = D0.mean(); var = D0.var()
    f = deg.astype(float) - mean
    # SRW: E_pi[f(X0) f(Xt)] = sum_x (deg_x/2m) f_x (P^t f)_x
    A = sp.coo_matrix((np.ones(2 * m), (tail, head)), shape=(n, n)).tocsr()
    P = sp.diags(1.0 / deg) @ A
    pi = deg / deg.sum()
    srw, h = [], f.copy()
    for t in range(T + 1):
        srw.append(float(np.sum(pi * f * h) / var)); h = P @ h
    # NBW on oriented edges
    order = np.argsort(tail, kind="stable")
    ptr = np.searchsorted(tail[order], np.arange(n + 1))
    cnt = deg[head]                              # out-edges of head
    rows = np.repeat(np.arange(2 * m), cnt)
    starts = ptr[head]
    offs = np.arange(rows.size) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    cols = order[np.repeat(starts, cnt) + offs]
    keep = cols != rev[rows]
    rows, cols = rows[keep], cols[keep]
    vals = 1.0 / (deg[head[rows]] - 1)
    B = sp.csr_matrix((vals, (rows, cols)), shape=(2 * m, 2 * m))
    fe = deg[tail].astype(float) - mean
    nb, h = [], fe.copy()
    for t in range(T + 1):
        nb.append(float(np.mean(fe * h) / var)); h = B @ h
    # kernel K from the empirical joint degree distribution
    ds = np.unique(deg); idx = {d: i for i, d in enumerate(ds)}
    a = np.array([idx[d] for d in deg[tail]]); b = np.array([idx[d] for d in deg[head]])
    e = np.zeros((len(ds), len(ds))); np.add.at(e, (a, b), 1.0); e /= e.sum()
    q = e.sum(1); K = e / q[:, None]
    g = ds.astype(float) - mean
    ker, h = [], g.copy()
    for t in range(T + 1):
        ker.append(float(np.sum(q * g * h) / var)); h = K @ h
    return dict(srw=srw, nb=nb, kernel=ker, r=srw[1], n=int(n), m=int(m),
                delta=[x - y for x, y in zip(nb, ker)])


def jdm_swap_null(E, deg, rng, sweeps=10):
    """Joint-degree-preserving double-edge swaps on a simple graph."""
    E = E.copy(); m = len(E)
    S = set(map(tuple, np.sort(E, axis=1)))
    tries = sweeps * m
    I = rng.integers(0, m, size=(tries, 2)); F = rng.random((tries, 2)) < 0.5
    acc = 0
    for k in range(tries):
        i, j = I[k]
        if i == j: continue
        a, b = E[i] if not F[k, 0] else E[i][::-1]
        c, d = E[j] if not F[k, 1] else E[j][::-1]
        if deg[b] != deg[d] or a == d or c == b or b == d or a == c: continue
        e1 = (min(a, d), max(a, d)); e2 = (min(c, b), max(c, b))
        if e1 in S or e2 in S: continue
        S.discard((min(a, b), max(a, b))); S.discard((min(c, d), max(c, d)))
        S.add(e1); S.add(e2)
        E[i] = (a, d); E[j] = (c, b); acc += 1
    return E


def with_null(G, rng, n_null):
    E, deg = graph_arrays(G)
    obs = lag_profiles(E, deg)
    nulls = [lag_profiles(jdm_swap_null(E, deg, rng), deg)["nb"] for _ in range(n_null)]
    nulls = np.array(nulls)
    mu, sd = nulls.mean(0), nulls.std(0, ddof=1) if n_null > 1 else np.zeros(T + 1)
    z = [(o - a) / s if s > 0 else 0.0 for o, a, s in zip(obs["nb"], mu, sd)]
    obs.update(null_mean=mu.tolist(), null_sd=sd.tolist(), z=z,
               clustering=nx.transitivity(G))
    return obs


# ---------------------------------------------------------------- families
def make(family, n, seed):
    if family == "BA":
        G = nx.barabasi_albert_graph(n, 3, seed=seed)
    elif family.startswith("HK"):
        p = float(family[2:]) if len(family) > 2 else 0.7
        G = nx.powerlaw_cluster_graph(n, 3, p, seed=seed)
    elif family == "RGG":
        G = nx.random_geometric_graph(n, radius=np.sqrt(10 / (np.pi * n)), seed=seed)
    return two_core(G)


def main():
    rng = np.random.default_rng(11)
    out = {"families": {}, "sweep": {}, "real": {}}
    t0 = time.time()
    # (a) repeated realisations, two sizes, with null envelopes
    for fam in ["BA", "HK0.7", "RGG"]:
        for n in [5000, 20000]:
            runs = []
            for s in range(10):
                runs.append(with_null(make(fam, n, 100 + s), rng, n_null=4))
            out["families"][f"{fam}_n{n}"] = runs
            dl = np.array([r["delta"] for r in runs]); zz = np.array([r["z"] for r in runs])
            print(fam, n, "delta mean", np.round(dl.mean(0), 4), "sd", np.round(dl.std(0), 4),
                  "z mean", np.round(zz.mean(0), 1), f"{time.time()-t0:.0f}s", flush=True)
    # (b) clustering sweep for Holme-Kim, n=20000
    for p in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        runs = [with_null(make(f"HK{p}", 20000, 300 + s), rng, n_null=2) for s in range(5)]
        out["sweep"][str(p)] = runs
        print("HK p", p, "C", np.mean([r["clustering"] for r in runs]).round(3),
              "delta3", np.mean([r["delta"][3] for r in runs]).round(4), flush=True)
    # (c) real networks
    real = {}
    snap = "/home/claude/netdata/snap/examples"
    G = nx.Graph()
    for line in open(f"{snap}/as20graph.txt"):
        if line.startswith("#"): continue
        a, b = map(int, line.split()[:2])
        if a != b: G.add_edge(a, b)
    real["Internet AS graph (SNAP as20)"] = G
    G = nx.Graph()
    for line in open(f"{snap}/circles/fb1.edges"):
        a, b = map(int, line.split()[:2])
        if a != b: G.add_edge(a, b)
    real["Facebook ego network (SNAP fb1)"] = G
    G = nx.Graph()
    for line in open(f"{snap}/../examples/localmotifcluster/C-elegans-frontal.txt"):
        if line.startswith("#"): continue
        a, b = map(int, line.split()[:2])
        if a != b: G.add_edge(a, b)
    real["C. elegans frontal neurons"] = G
    G = nx.les_miserables_graph(); real["Les Miserables co-appearance"] = nx.Graph(G)
    for name, G in real.items():
        n0, m0 = G.number_of_nodes(), G.number_of_edges()
        H = two_core(G)
        res = with_null(H, rng, n_null=50)
        res.update(n_original=n0, m_original=m0)
        out["real"][name] = res
        print(name, "n", res["n"], "r %.3f" % res["r"], "delta", np.round(res["delta"], 3),
              "z", np.round(res["z"], 1), flush=True)
    with open(os.path.join(RES, "results2.json"), "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
