"""Empirical study (Section 7.5-7.6): 23 networks, joint-degree-preserving nulls.

For each network (giant component of the 2-core):
  * exact SRW and NBW lag correlations (degree and mid-rank observables),
    the K^t prediction and delta_t, t = 0..6;
  * operator-level deviation D_t, t = 2,3;
  * shortest-path distance assortativity r_ell, ell = 1..4;
  * null ensemble: 4 independent chains of restricted swaps started at the
    observed graph, burn-in BURN attempts per edge, then 250 samples per chain
    thinned every THIN attempts per edge (B = 999 samples used);
  * mixing diagnostics: acceptance rate, traces of r^nb_2, r^nb_3, transitivity
    and edge overlap along chain 1, Gelman-Rubin R-hat across the 4 chains and
    lag-1 autocorrelation of the thinned samples;
  * invariant checks (degrees, joint-degree counts, simplicity) on every sample;
  * Monte Carlo inference (two-sided plus-one p-values, global max-|z| test).
Usage: python3 exp_empirical.py [name ...]      (results/empirical/<slug>.json)
"""
import json, os, sys, time, re
import numpy as np
from datasets import NETWORKS, load, sha256
from nbstats import (core2_giant, to_arrays, profiles, operator_deviation, distance_assortativity,
                     SwapChain, check_invariants, edge_overlap, transitivity, mc_inference)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "empirical")
os.makedirs(OUT, exist_ok=True)
T = 6
LAGS = list(range(2, T + 1))
BURN, THIN, PER_CHAIN, CHAINS = 50, 5, 250, 4
TRACE_AT = [0, 0.25, 0.5, 1, 2, 5, 10, 20, 50]
DIST_EVERY = 10            # distance assortativity on every 10th null sample (B = 99)
DT_EVERY = 50              # operator deviation on every 50th null sample (B = 19)


def slug(name):
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")


def stat_vector(pr):
    return dict(nb=pr["nb"]["degree"], ker=pr["ker"]["degree"], delta=pr["delta"]["degree"],
                nb_rank=pr["nb"]["rank"], delta_rank=pr["delta"]["rank"], srw=pr["srw"])


def run(name, seed):
    t0 = time.time()
    G = load(name)
    C, counts = core2_giant(G)
    E, deg = to_arrays(C)
    n, m = len(deg), len(E)
    rng = np.random.default_rng(seed)
    sources = rng.choice(n, size=min(n, 1000), replace=False)
    pr = profiles(E, deg, T)
    obs = stat_vector(pr)
    obs["transitivity"] = transitivity(E, n)
    obs["D"] = {t: operator_deviation(E, deg, t) for t in (2, 3)}
    obs["dist"] = distance_assortativity(E, deg, lmax=4, sources=sources)
    res = dict(name=name, category=NETWORKS[name][0], distribution=NETWORKS[name][1],
               reference=NETWORKS[name][4], sha256=sha256(name), counts=counts,
               mean_degree=float(2 * m / n), max_degree=int(deg.max()),
               n_degree_classes=int(len(np.unique(deg))), observed=obs,
               design=dict(burn=BURN, thin=THIN, per_chain=PER_CHAIN, chains=CHAINS))
    # ------------------------------------------------------------- chains
    samples = {k: [] for k in ["nb", "delta", "nb_rank", "delta_rank", "srw"]}
    per_chain_nb = []
    dist_null, D_null, trans_null = [], {2: [], 3: []}, []
    trace = []
    acc_rates = []
    inv_ok = True
    for c in range(CHAINS):
        ch = SwapChain(E, deg, seed=seed * 100 + c)
        done = 0.0
        if c == 0:
            for a in TRACE_AT:
                if a > done:
                    ch.run(int((a - done) * m)); done = a
                p2 = profiles(ch.E, deg, T=3, observables=("degree",), srw=False)
                trace.append(dict(attempts_per_edge=a, nb2=p2["nb"]["degree"][2], nb3=p2["nb"]["degree"][3],
                                  transitivity=transitivity(ch.E, n), overlap=edge_overlap(E, ch.E, n),
                                  acceptance=ch.accepted / max(ch.attempts, 1)))
        if BURN > done:
            ch.run(int((BURN - done) * m))
        chain_nb = []
        for s in range(PER_CHAIN):
            ch.run(THIN * m)
            if not check_invariants(E, ch.E, deg):
                inv_ok = False
            p = stat_vector(profiles(ch.E, deg, T))
            for k in samples:
                samples[k].append(p[k])
            chain_nb.append(p["nb"])
            idx = len(samples["nb"])
            if idx % DIST_EVERY == 0:
                dist_null.append(distance_assortativity(ch.E, deg, lmax=4, sources=sources))
                trans_null.append(transitivity(ch.E, n))
            if idx % DT_EVERY == 0:
                for t in (2, 3):
                    D_null[t].append(operator_deviation(ch.E, deg, t))
        acc_rates.append(ch.accepted / ch.attempts)
        per_chain_nb.append(chain_nb)
        print(f"  {name}: chain {c} done, acc {acc_rates[-1]:.3f}, {time.time()-t0:.0f}s", flush=True)
    B = CHAINS * PER_CHAIN - 1
    for k in samples:
        samples[k] = np.array(samples[k][:B])
    # ------------------------------------------------------------- diagnostics
    X = np.array(per_chain_nb)                        # chains x samples x lags
    W = X.var(axis=1, ddof=1).mean(0)
    Bv = PER_CHAIN * X.mean(axis=1).var(axis=0, ddof=1)
    var_hat = (PER_CHAIN - 1) / PER_CHAIN * W + Bv / PER_CHAIN
    with np.errstate(invalid="ignore", divide="ignore"):
        rhat = np.sqrt(var_hat / W)
    ac1 = []
    for t in LAGS:
        a = []
        for c in range(CHAINS):
            x = X[c, :, t] - X[c, :, t].mean()
            a.append(float(np.sum(x[1:] * x[:-1]) / np.sum(x * x)) if np.sum(x * x) > 0 else 0.0)
        ac1.append(float(np.mean(a)))
    res["diagnostics"] = dict(acceptance=acc_rates, trace=trace, rhat=[float(rhat[t]) for t in LAGS],
                              lag1_autocorr=ac1, invariants_ok=inv_ok,
                              chain_means_nb2=[float(X[c, :, 2].mean()) for c in range(CHAINS)],
                              chain_means_nb3=[float(X[c, :, 3].mean()) for c in range(CHAINS)])
    # ------------------------------------------------------------- inference
    res["inference"] = dict(
        nb=mc_inference(obs["nb"], samples["nb"], LAGS),
        nb_rank=mc_inference(obs["nb_rank"], samples["nb_rank"], LAGS),
        srw=mc_inference(obs["srw"], samples["srw"], LAGS),
        dist=mc_inference(obs["dist"], np.array(dist_null), [1, 2, 3]),     # ell = 2,3,4
        transitivity=dict(null_mean=float(np.mean(trans_null)), null_sd=float(np.std(trans_null, ddof=1))),
        D={t: dict(null_mean=float(np.mean(D_null[t])), null_sd=float(np.std(D_null[t], ddof=1)),
                   B=len(D_null[t])) for t in (2, 3)},
        null_delta_mean=samples["delta"].mean(0).tolist(), null_delta_sd=samples["delta"].std(0, ddof=1).tolist(),
        null_delta_rank_mean=samples["delta_rank"].mean(0).tolist(),
    )
    res["seconds"] = time.time() - t0
    with open(os.path.join(OUT, slug(name) + ".json"), "w") as fh:
        json.dump(res, fh, indent=1)
    inf = res["inference"]["nb"]
    print(f"{name}: n={n} m={m} delta={np.round(obs['delta'][2:], 3)} z={np.round(inf['z'], 1)} "
          f"p_global={inf['p_global']:.3f} rhat_max={np.nanmax(rhat[LAGS]):.3f} ac1={np.round(ac1,2)} "
          f"{res['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    names = sys.argv[1:] or list(NETWORKS)
    for i, name in enumerate(NETWORKS):
        if name in names:
            if os.path.exists(os.path.join(OUT, slug(name) + ".json")) and "--force" not in sys.argv:
                print("skip", name); continue
            run(name, seed=1000 + i)
