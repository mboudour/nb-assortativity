"""Search small connected graphs (min degree >= 2, non-regular) for one whose
scalar lag-two deviation delta_2 vanishes exactly while the operator deviation
b_2 - K^2 does not.  Exact rational arithmetic."""
from fractions import Fraction as Fr
import itertools, networkx as nx
from networkx.generators.atlas import graph_atlas_g

def exact(G):
    G = nx.convert_node_labels_to_integers(G)
    deg = dict(G.degree()); m2 = 2 * G.number_of_edges()
    ds = sorted(set(deg.values())); idx = {d: i for i, d in enumerate(ds)}; C = len(ds)
    q = [Fr(0)] * C; e = [[Fr(0)] * C for _ in ds]
    for u, v in G.edges():
        for a, b in ((u, v), (v, u)):
            e[idx[deg[a]]][idx[deg[b]]] += Fr(1, m2); q[idx[deg[a]]] += Fr(1, m2)
    K = [[e[i][j] / q[i] for j in range(C)] for i in range(C)]
    K2 = [[sum(K[i][l] * K[l][j] for l in range(C)) for j in range(C)] for i in range(C)]
    # b_2: joint law of (D(Y0), D(Y2)) for the stationary NBW: oriented paths u-v-w, w != u
    b = [[Fr(0)] * C for _ in ds]
    for v in G:
        k = deg[v]
        for u in G[v]:
            for w in G[v]:
                if w != u:
                    b[idx[deg[u]]][idx[deg[w]]] += Fr(1, m2) * Fr(1, k - 1)
    b2 = [[b[i][j] / q[i] for j in range(C)] for i in range(C)]
    mean = sum(q[i] * ds[i] for i in range(C)); g = [d - mean for d in ds]
    s2 = sum(q[i] * g[i] ** 2 for i in range(C))
    D = [[b2[i][j] - K2[i][j] for j in range(C)] for i in range(C)]
    delta2 = sum(q[i] * g[i] * D[i][j] * g[j] for i in range(C) for j in range(C)) / s2
    opnz = any(D[i][j] != 0 for i in range(C) for j in range(C))
    return delta2, opnz, ds, D, q

found = []
for G in graph_atlas_g()[1:]:
    if G.number_of_nodes() < 4 or not nx.is_connected(G): continue
    if min(d for _, d in G.degree()) < 2: continue
    if len(set(d for _, d in G.degree())) < 2: continue
    d2, nz, ds, D, q = exact(G)
    if d2 == 0 and nz:
        found.append(G)
print("atlas hits:", len(found))
for G in found[:5]:
    print(sorted(G.edges()), [d for _, d in sorted(G.degree())])
    d2, nz, ds, D, q = exact(G); print("  classes", ds, "q", q, "D", D)
