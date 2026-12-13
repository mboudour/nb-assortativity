"""2.5K null model: joint degree matrix preserved exactly (restricted swaps) and
degree-class triangle counts T_k held close to their observed values by a
Metropolis penalty, target  pi(G) ∝ exp(-beta * sum_k |T_k(G) - T_k^obs|),
beta set by --beta (1, 2 and 5 are reported), on the restricted-swap state space,
started at the observed graph.  T_k is the number of (vertex, triangle) incidences
at vertices of degree k, so that c(k) = T_k / (n_k k (k-1) / 2) is the
degree-dependent clustering spectrum (Orsini et al. 2015).
B = 199 samples (2 chains x 100, burn-in 50 and thinning 5 proposals per edge).
Usage: python3 exp_25k.py --beta=<b> [name ...]   -> results/null25k_b<b>.json
"""
import json, os, re, sys, time
import numpy as np
from numba import njit
from datasets import NETWORKS, load
from nbstats import core2_giant, to_arrays, profiles, build_chain_state, transitivity, edge_overlap, mc_inference

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
BETA_ABS = 5.0   # overridden by --beta=<value>
LAGS = list(range(2, 7))


@njit(cache=True)
def _has(x, y, ptr, nbr, deg):
    if deg[x] > deg[y]:
        x, y = y, x
    for s in range(ptr[x], ptr[x + 1]):
        if nbr[s] == y:
            return True
    return False


@njit(cache=True)
def _tri_edge(x, y, ptr, nbr, deg, mark, stamp, dT, sign):
    """Account for the triangles through edge {x,y}: each common neighbour w
    contributes one incidence at x, y and w."""
    for s in range(ptr[x], ptr[x + 1]):
        mark[nbr[s]] = stamp
    c = 0
    for s in range(ptr[y], ptr[y + 1]):
        w = nbr[s]
        if mark[w] == stamp:
            c += 1
            dT[deg[w]] += sign
    dT[deg[x]] += sign * c
    dT[deg[y]] += sign * c


@njit(cache=True)
def _apply(E, nbr, slot, o1, o2):
    i = o1 >> 1; p = o1 & 1; j = o2 >> 1; p2 = o2 & 1
    b = E[i, p]; a = E[i, 1 - p]; d = E[j, p2]; c = E[j, 1 - p2]
    E[i, p] = d; E[j, p2] = b
    nbr[slot[o1]] = d; nbr[slot[o2]] = b
    r1 = o1 ^ 1; r2 = o2 ^ 1
    s_r1 = slot[r1]; s_r2 = slot[r2]
    slot[r1] = s_r2; nbr[s_r2] = a
    slot[r2] = s_r1; nbr[s_r1] = c


@njit(cache=True)
def _chain25(E, deg, ptr, nbr, slot, cls_list, cls_start, cls_end, attempts, beta, seed, T, Tstar, mark, dT):
    np.random.seed(seed)
    m2 = 2 * E.shape[0]
    stamp = mark.max() + 1
    acc = 0
    for _ in range(attempts):
        o1 = np.random.randint(0, m2)
        i = o1 >> 1; p = o1 & 1
        b = E[i, p]; a = E[i, 1 - p]
        kb = deg[b]
        o2 = cls_list[cls_start[kb] + np.random.randint(0, cls_end[kb] - cls_start[kb])]
        j = o2 >> 1; p2 = o2 & 1
        if i == j:
            continue
        d = E[j, p2]; c = E[j, 1 - p2]
        if b == d or a == c or a == d or c == b:
            continue
        if _has(a, d, ptr, nbr, deg) or _has(c, b, ptr, nbr, deg):
            continue
        dT[:] = 0
        _tri_edge(a, b, ptr, nbr, deg, mark, stamp, dT, -1); stamp += 1
        _tri_edge(c, d, ptr, nbr, deg, mark, stamp, dT, -1); stamp += 1
        _apply(E, nbr, slot, o1, o2)
        _tri_edge(a, d, ptr, nbr, deg, mark, stamp, dT, 1); stamp += 1
        _tri_edge(c, b, ptr, nbr, deg, mark, stamp, dT, 1); stamp += 1
        dE = 0.0
        for k in range(dT.shape[0]):
            if dT[k] != 0:
                dE += abs(T[k] + dT[k] - Tstar[k]) - abs(T[k] - Tstar[k])
        if dE <= 0 or np.random.random() < np.exp(-beta * dE):
            for k in range(dT.shape[0]):
                T[k] += dT[k]
            acc += 1
        else:
            _apply(E, nbr, slot, o1, o2)
    return acc


def class_triangles(E, deg):
    n = len(deg)
    import scipy.sparse as sp
    A = sp.coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(n, n)).tocsr()
    tv = np.asarray((A @ A).multiply(A).sum(1)).ravel() / 2      # triangles at each vertex
    T = np.zeros(deg.max() + 2, dtype=np.int64)
    np.add.at(T, deg, tv.astype(np.int64))
    return T


def run(name, seed):
    t0 = time.time()
    C, cnt = core2_giant(load(name)); E, deg = to_arrays(C)
    n, m = len(deg), len(E)
    Tstar = class_triangles(E, deg)
    beta = BETA_ABS
    pr = profiles(E, deg, 6)
    samples, devs, overl, accs, cls_devs = [], [], [], [], []
    for c in range(2):
        st = build_chain_state(E, deg)
        T = Tstar.copy(); mark = np.zeros(n, dtype=np.int64); dT = np.zeros_like(T)
        args = (st["E"], st["deg"], st["ptr"], st["nbr"], st["slot"], st["cls_list"], st["cls_start"], st["cls_end"])
        acc = _chain25(*args, 50 * m, beta, seed * 10 + c, T, Tstar, mark, dT)
        tot_acc, tot_att = acc, 50 * m
        for s in range(100):
            acc = _chain25(*args, 5 * m, beta, seed * 1000 + 100 * c + s, T, Tstar, mark, dT)
            tot_acc += acc; tot_att += 5 * m
            samples.append(profiles(st["E"], deg, 6, observables=("degree",), srw=False)["nb"]["degree"])
            devs.append(float(np.abs(T - Tstar).sum() / max(1, Tstar.sum())))
            big = Tstar >= 30
            cls_devs.append(float(np.max(np.abs(T[big] - Tstar[big]) / Tstar[big])) if big.any() else 0.0)
            if s % 20 == 19:
                assert np.array_equal(T, class_triangles(st["E"], deg)), "triangle bookkeeping error"
                overl.append(edge_overlap(E, st["E"], n))
        accs.append(tot_acc / tot_att)
    S = np.array(samples[:199])
    inf = mc_inference(pr["nb"]["degree"], S, LAGS)
    chain_means = [float(np.mean([x[2] for x in samples[:100]])), float(np.mean([x[2] for x in samples[100:]]))]
    res = dict(name=name, n=n, m=m, triangles=int(Tstar.sum() // 3), beta=beta, acceptance=accs,
               max_class_rel_dev_mean=float(np.mean(cls_devs)), chain_means_nb2=chain_means,
               rel_dev_T_mean=float(np.mean(devs)), rel_dev_T_max=float(np.max(devs)), overlap=overl,
               delta=pr["delta"]["degree"], ker=pr["ker"]["degree"], inference=inf,
               null_delta_mean=(np.array(inf["null_mean"]) - np.array(pr["ker"]["degree"][2:])).tolist(),
               seconds=time.time() - t0)
    print(f"{name:20s} tri={res['triangles']} dev(T) {res['rel_dev_T_mean']:.4f} overlap {np.mean(overl):.2f} acc {np.mean(accs):.2f} "
          f"delta {np.round(pr['delta']['degree'][2:6],3)} null2.5K {np.round(res['null_delta_mean'][:4],3)} "
          f"z {np.round(inf['z'],1)} p_glob {inf['p_global']:.3f} {res['seconds']:.0f}s", flush=True)
    return res


if __name__ == "__main__":
    for a in list(sys.argv[1:]):
        if a.startswith("--beta="):
            BETA_ABS = float(a.split("=")[1]); sys.argv.remove(a)
    path = os.path.join(RES, f"null25k_b{BETA_ABS:g}.json")
    out = json.load(open(path)) if os.path.exists(path) else {}
    names = sys.argv[1:] or [k for k in NETWORKS]
    for i, name in enumerate(NETWORKS):
        if name in names and name not in out:
            C, cnt = core2_giant(load(name))
            if cnt["m"] > 50000:
                print("skip (too large)", name); continue
            out[name] = run(name, 500 + i)
            json.dump(out, open(path, "w"), indent=1)
