"""Synthetic experiments for the revision (Sections 7.2-7.4).

  newman   : simple 2K graphs for the two Newman models (rejection sampling of the
             class-pair matching until the multigraph is simple), exact tree values.
  families : Barabasi-Albert, Holme-Kim (p = 0.7) and random geometric graphs,
             n = 5000 and 20000, ten realisations each, B = 199 null samples per
             realisation (2 chains x 100 samples, burn-in 50, thinning 5 attempts/edge).
  sweep    : Holme-Kim triad probability p in {0,0.2,...,1}, n = 20000, ten
             realisations each, B = 199 nulls.
  control  : clustering varied at an exactly fixed joint degree matrix: Metropolis
             chain on the restricted-swap state space with target exp(beta * #triangles).
Usage: python3 exp_synthetic.py newman|families|sweep|control
"""
import json, os, sys, time
import numpy as np
import networkx as nx
from numba import njit
from nbstats import (core2_giant, to_arrays, profiles, SwapChain, check_invariants, transitivity,
                     mc_inference, distance_assortativity, build_chain_state)
from degmix import (joint_degree_config_model, newman_tree_kernel, centered_degree, shape_expansion,
                    corr_from_operator)

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
T = 6
LAGS = list(range(2, T + 1))


def e_from_N(N):
    N = np.asarray(N, float)
    O = N.copy(); np.fill_diagonal(O, 2 * np.diag(N))
    return O / O.sum()


MODELS = {
    "correlated": ([2, 3, 5], np.array([[1, 3, 2], [3, 1, 4], [2, 4, 1]])),
    "neutral": ([2, 3, 6], np.array([[1, 2, 2], [2, 1, 2], [2, 2, 1]])),
}


# --------------------------------------------------------------------- newman
def simple_2k(degrees, N, rng, max_tries=1000):
    for tries in range(1, max_tries + 1):
        E, deg = joint_degree_config_model(degrees, N, rng)
        if np.any(E[:, 0] == E[:, 1]):
            continue
        key = np.minimum(E[:, 0], E[:, 1]) * len(deg) + np.maximum(E[:, 0], E[:, 1])
        if len(np.unique(key)) == len(key):
            return E.astype(np.int64), deg.astype(np.int64), tries
    raise RuntimeError("no simple graph")


def run_newman():
    rng = np.random.default_rng(2026)
    out = {}
    for name, (degrees, base) in MODELS.items():
        e = e_from_N(base); q, K = newman_tree_kernel(degrees, e)
        d = np.array(degrees, float); m, g, s2 = centered_degree(d, q)
        tree = [1.0] + [corr_from_operator(shape_expansion(degrees, q, K, t), g, q, s2) for t in range(1, T + 1)]
        ker = [corr_from_operator(np.linalg.matrix_power(K, t), g, q, s2) for t in range(T + 1)]
        N = base * 30 * 600
        reps, tries = [], []
        for rep in range(5):
            E, deg, tr = simple_2k(degrees, N, rng)
            tries.append(tr)
            pr = profiles(E, deg, T)
            reps.append(dict(srw=pr["srw"], nb=pr["nb"]["degree"], ker=pr["ker"]["degree"],
                             n=int(len(deg)), m=int(len(E)), components=int(nx.number_connected_components(nx.Graph(E.tolist())))))
        cls_counts = {int(dg): int(((N.sum(1) + np.diag(N))[i]) // dg) for i, dg in enumerate(degrees)}
        out[name] = dict(degrees=degrees, N=N.tolist(), class_counts=cls_counts, q=q.tolist(), m=m, sigma2=s2,
                         tree_srw=tree, kernel=ker, tries=tries,
                         srw_mean=np.mean([r["srw"] for r in reps], 0).tolist(),
                         srw_sd=np.std([r["srw"] for r in reps], 0, ddof=1).tolist(),
                         nb_mean=np.mean([r["nb"] for r in reps], 0).tolist(),
                         nb_sd=np.std([r["nb"] for r in reps], 0, ddof=1).tolist(),
                         ker_empirical=reps[0]["ker"], n=reps[0]["n"], m_edges=reps[0]["m"],
                         components=[r["components"] for r in reps])
        print(name, "tries", tries, "n", reps[0]["n"], "components", out[name]["components"], flush=True)
        print("  tree", np.round(tree, 4)); print("  srw ", np.round(out[name]["srw_mean"], 4))
        print("  nb  ", np.round(out[name]["nb_mean"], 4)); print("  ker ", np.round(ker, 4))
        print("  ker(empirical) - ker(prescribed) max", np.max(np.abs(np.array(reps[0]["ker"]) - ker)))
    with open(os.path.join(RES, "newman_models.json"), "w") as fh:
        json.dump(out, fh, indent=1)


# --------------------------------------------------------------- null helper
def null_profile(E, deg, seed, chains=2, per_chain=100, burn=50, thin=5):
    m = len(E)
    samples = []
    acc = []
    ok = True
    for c in range(chains):
        ch = SwapChain(E, deg, seed=seed * 10 + c)
        ch.run(burn * m)
        for s in range(per_chain):
            ch.run(thin * m)
            pr = profiles(ch.E, deg, T)
            samples.append([pr["nb"]["degree"], pr["delta"]["degree"], pr["srw"]])
        ok &= check_invariants(E, ch.E, deg)
        acc.append(ch.accepted / ch.attempts)
    S = np.array(samples)[:chains * per_chain - 1]
    return S, acc, ok


def make(family, n, seed):
    if family == "BA":
        G = nx.barabasi_albert_graph(n, 3, seed=seed)
    elif family.startswith("HK"):
        G = nx.powerlaw_cluster_graph(n, 3, float(family[2:]), seed=seed)
    elif family == "RGG":
        G = nx.random_geometric_graph(n, radius=np.sqrt(10 / (np.pi * n)), seed=seed)
    return core2_giant(G)


def realisation(family, n, seed):
    C, counts = make(family, n, seed)
    E, deg = to_arrays(C)
    pr = profiles(E, deg, T)
    S, acc, ok = null_profile(E, deg, seed)
    inf = mc_inference(pr["nb"]["degree"], S[:, 0, :], LAGS)
    return dict(seed=seed, counts=counts, mean_degree=float(2 * len(E) / len(deg)),
                transitivity=transitivity(E, len(deg)), nb=pr["nb"]["degree"], ker=pr["ker"]["degree"],
                delta=pr["delta"]["degree"], delta_rank=pr["delta"]["rank"], srw=pr["srw"],
                null_nb_mean=S[:, 0, :].mean(0).tolist(), null_nb_sd=S[:, 0, :].std(0, ddof=1).tolist(),
                null_delta_mean=S[:, 1, :].mean(0).tolist(), null_srw_mean=S[:, 2, :].mean(0).tolist(),
                null_srw_sd=S[:, 2, :].std(0, ddof=1).tolist(),
                inference=inf, acceptance=acc, invariants_ok=bool(ok))


def run_families():
    path = os.path.join(RES, "families.json")
    out = json.load(open(path)) if os.path.exists(path) else {}
    t0 = time.time()
    for fam in ["BA", "HK0.7", "RGG"]:
        for n in [5000, 20000]:
            key = f"{fam}_n{n}"
            if key in out:
                continue
            runs = [realisation(fam, n, 100 + s) for s in range(10)]
            out[key] = runs
            dl = np.array([r["delta"] for r in runs]); z = np.array([r["inference"]["z"] for r in runs])
            pg = [r["inference"]["p_global"] for r in runs]
            print(key, "delta", np.round(dl.mean(0)[2:], 4), "z", np.round(z.mean(0), 1),
                  "p_global", np.round(pg, 3), f"{time.time()-t0:.0f}s", flush=True)
            with open(path, "w") as fh:
                json.dump(out, fh, indent=1)


def run_sweep():
    path = os.path.join(RES, "sweep.json")
    out = json.load(open(path)) if os.path.exists(path) else {}
    t0 = time.time()
    for p in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        if str(p) in out:
            continue
        runs = [realisation(f"HK{p}", 20000, 300 + s) for s in range(10)]
        out[str(p)] = runs
        print("HK p", p, "C", np.mean([r["transitivity"] for r in runs]).round(4),
              "delta3", np.mean([r["delta"][3] for r in runs]).round(4),
              "null delta3", np.mean([r["null_delta_mean"][3] for r in runs]).round(4), f"{time.time()-t0:.0f}s", flush=True)
        with open(path, "w") as fh:
            json.dump(out, fh, indent=1)


# ------------------------------------------------------------ control (fixed JDM)
@njit(cache=True)
def _cn(x, y, ptr, nbr, mark, stamp):
    for s in range(ptr[x], ptr[x + 1]):
        mark[nbr[s]] = stamp
    c = 0
    for s in range(ptr[y], ptr[y + 1]):
        if mark[nbr[s]] == stamp:
            c += 1
    return c


@njit(cache=True)
def _has(x, y, ptr, nbr, deg):
    if deg[x] > deg[y]:
        x, y = y, x
    for s in range(ptr[x], ptr[x + 1]):
        if nbr[s] == y:
            return True
    return False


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
def _tri_chain(E, deg, ptr, nbr, slot, cls_list, cls_start, cls_end, attempts, beta, seed, mark):
    np.random.seed(seed)
    m2 = 2 * E.shape[0]
    stamp = mark.max() + 1
    acc = 0
    dtri = 0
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
        before = _cn(a, b, ptr, nbr, mark, stamp); stamp += 1
        before += _cn(c, d, ptr, nbr, mark, stamp); stamp += 1
        _apply(E, nbr, slot, o1, o2)
        after = _cn(a, d, ptr, nbr, mark, stamp); stamp += 1
        after += _cn(c, b, ptr, nbr, mark, stamp); stamp += 1
        delta = after - before
        if delta >= 0 or np.random.random() < np.exp(beta * delta):
            acc += 1
            dtri += delta
        else:
            _apply(E, nbr, slot, o1, o2)      # the same move undoes the swap
    return acc, dtri


def control_run(E, deg, beta, attempts_per_edge, seed):
    st = build_chain_state(E, deg)
    mark = np.zeros(len(deg), dtype=np.int64)
    _tri_chain(st["E"], st["deg"], st["ptr"], st["nbr"], st["slot"], st["cls_list"], st["cls_start"],
               st["cls_end"], int(attempts_per_edge * len(E)), float(beta), int(seed), mark)
    return st["E"]


def run_control():
    out = {}
    starts = {}
    C, _ = core2_giant(nx.barabasi_albert_graph(5000, 3, seed=7))
    starts["Barabasi-Albert (n=5000, m=3)"] = to_arrays(C)
    rng = np.random.default_rng(5)
    degrees, base = MODELS["correlated"]
    E, deg, _ = simple_2k(degrees, base * 30 * 6, rng)
    starts["Newman correlated model (n=%d)" % len(deg)] = (E, deg)
    for name, (E0, deg) in starts.items():
        n = len(deg)
        rows = []
        for beta in [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]:
            for rep in range(3):
                E1 = control_run(E0, deg, beta, 200, seed=1000 * rep + int(100 * beta) + 1)
                assert check_invariants(E0, E1, deg)
                pr = profiles(E1, deg, T)
                dist = distance_assortativity(E1, deg, lmax=4, rng=np.random.default_rng(rep), max_sources=500)
                rows.append(dict(beta=beta, rep=rep, transitivity=transitivity(E1, n), nb=pr["nb"]["degree"],
                                 ker=pr["ker"]["degree"], delta=pr["delta"]["degree"], srw=pr["srw"],
                                 delta_rank=pr["delta"]["rank"], dist=dist))
                print(name, beta, rep, "C %.3f" % rows[-1]["transitivity"], "delta", np.round(pr["delta"]["degree"][2:5], 4),
                      "srw", np.round(pr["srw"][2:5], 4), "dist", np.round(dist[1:], 4), flush=True)
        out[name] = dict(n=int(n), m=int(len(E0)), rows=rows)
    with open(os.path.join(RES, "control.json"), "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    {"newman": run_newman, "families": run_families, "sweep": run_sweep, "control": run_control}[sys.argv[1]]()
