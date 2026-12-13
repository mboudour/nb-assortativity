"""Exact example: delta_2 = 0 for the degree, but the operator deviation
Delta_2^nb != 0.  Disjoint union of copies of two gadgets with disjoint degree
sets: the numerator sigma^2 delta_2 = sum_k q_k c_k is then an edge-weighted
average of the gadgets' numerators (Proposition on transsortativity)."""
from fractions import Fraction as Fr
import networkx as nx
from networkx.generators.atlas import graph_atlas_g

def num(G):
    deg = dict(G.degree()); m2 = 2 * G.number_of_edges()
    h = {}
    for k in set(deg.values()):
        tot = sum(deg[u] for v in G if deg[v] == k for u in G[v]); cnt = sum(k for v in G if deg[v] == k)
        h[k] = Fr(tot, cnt)
    s = Fr(0)
    for v in G:
        k = deg[v]; x = [deg[u] - h[k] for u in G[v]]
        s += Fr(k, m2) * (sum(x) ** 2 - sum(t * t for t in x)) / (k * (k - 1))
    return s

cands = []
for G in graph_atlas_g()[1:]:
    if G.number_of_nodes() < 3 or not nx.is_connected(G): continue
    dset = frozenset(d for _, d in G.degree())
    if min(dset) < 2: continue
    N = num(G)
    if N != 0: cands.append((G, dset, N))
best = None
for GA, dA, NA in cands:
    for GB, dB, NB in cands:
        if NA > 0 and NB < 0 and not (dA & dB):
            size = GA.number_of_nodes() + GB.number_of_nodes()
            if best is None or size < best[0]: best = (size, GA, GB, NA, NB)
size, GA, GB, NA, NB = best
EA, EB = GA.number_of_edges(), GB.number_of_edges()
r = -(EB * NB) / (EA * NA)
print("A:", sorted(GA.edges()), "degrees", sorted(set(d for _, d in GA.degree())), "N_A", NA, "E_A", EA)
print("B:", sorted(GB.edges()), "degrees", sorted(set(d for _, d in GB.degree())), "N_B", NB, "E_B", EB)
print("copies a:b =", r)
# verify on the union, exactly, with the dense operator
import numpy as np
a, b = r.numerator, r.denominator
U = nx.disjoint_union_all([GA] * a + [GB] * b)
from find_counterexample import exact
d2, nz, ds, D, q = exact(U)
print("union: delta_2 =", d2, " operator nonzero:", nz)
