"""Second-round experiments (independent review).

  power   : fixed joint degree matrix, triangle-biased rewiring: detection power and
            standardised effects of delta_t versus simple-walk r_t and distance r_ell.
            100 null graphs (beta = 0) and 20 runs per beta in {1,2,3,4}.
  hubs    : hub-return test with pre-specified thresholds (top 10/25/50% of edge-end
            mass) for the five networks with alternating profiles; B = 199.
  reflect : robustness to the 2-core restriction: reflecting NBW on the full giant
            component for networks that lose more than 20% of their vertices; B = 199.
  dnull   : operator deviation D_2 against B = 99 null graphs for every network.
  bias    : finite-size heuristic nu^t / (2m) against the null mean of delta_t.
Usage: python3 exp_revision2.py power|hubs|reflect|dnull|bias
"""
import json, os, re, sys, time
import numpy as np
import networkx as nx
from nbstats import (core2_giant, to_arrays, profiles, SwapChain, transitivity, distance_assortativity,
                     operator_deviation, mc_inference, simple_undirected, degree_classes, Oriented,
                     check_invariants)
from datasets import NETWORKS, load
from exp_synthetic import control_run, simple_2k, MODELS

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")


def slug(name):
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")


# ------------------------------------------------------------------ power
def stats_for(E, deg, sources):
    pr = profiles(E, deg, 4)
    d = distance_assortativity(E, deg, lmax=3, sources=sources)
    return dict(C=transitivity(E, len(deg)), d2=pr["delta"]["degree"][2], d3=pr["delta"]["degree"][3],
                d4=pr["delta"]["degree"][4], h3=pr["delta"]["rank"][3], h2=pr["delta"]["rank"][2],
                s2=pr["srw"][2], s3=pr["srw"][3], l2=d[1], l3=d[2])


def run_power():
    out = {}
    C, _ = core2_giant(nx.barabasi_albert_graph(5000, 3, seed=7))
    starts = {"BA": to_arrays(C)}
    rng = np.random.default_rng(5)
    degrees, base = MODELS["correlated"]
    E, deg, _ = simple_2k(degrees, base * 30 * 6, rng)
    starts["Newman"] = (E, deg)
    for name, (E0, deg) in starts.items():
        src = np.random.default_rng(1).choice(len(deg), size=min(500, len(deg)), replace=False)
        rows = []
        t0 = time.time()
        for beta, reps in [(0.0, 100), (1.0, 20), (2.0, 20), (3.0, 20), (4.0, 20)]:
            for rep in range(reps):
                E1 = control_run(E0, deg, beta, 200, seed=50000 + 1000 * int(beta) + rep)
                assert check_invariants(E0, E1, deg)
                s = stats_for(E1, deg, src); s.update(beta=beta, rep=rep); rows.append(s)
            print(name, beta, f"{time.time()-t0:.0f}s", flush=True)
        # equilibration check of the biased chain: 200 versus 600 proposals per edge at beta = 4
        eq = []
        for rep in range(5):
            for a in (200, 600):
                E1 = control_run(E0, deg, 4.0, a, seed=90000 + rep)
                eq.append(dict(attempts=a, rep=rep, C=transitivity(E1, len(deg))))
        out[name] = dict(n=int(len(deg)), m=int(len(E0)), rows=rows, equilibration=eq)
        keys = ["d2", "d3", "d4", "h2", "h3", "s2", "s3", "l2", "l3"]
        null = {k: np.array([r[k] for r in rows if r["beta"] == 0]) for k in keys}
        for beta in (1.0, 2.0, 3.0, 4.0):
            alt = {k: np.array([r[k] for r in rows if r["beta"] == beta]) for k in keys}
            C_ = np.mean([r["C"] for r in rows if r["beta"] == beta])
            line = []
            for k in keys:
                mu, sd = null[k].mean(), null[k].std(ddof=1)
                lo, hi = np.quantile(null[k], [0.025, 0.975])
                eff = (alt[k].mean() - mu) / sd
                powr = np.mean((alt[k] < lo) | (alt[k] > hi))
                line.append(f"{k}:{eff:.1f}/{powr:.2f}")
            print(name, "beta", beta, "C %.3f" % C_, " ".join(line), flush=True)
    json.dump(out, open(os.path.join(RES, "power.json"), "w"), indent=1)


# ------------------------------------------------------------------ hubs
def hub_curve(E, deg, cls_mask, T=6):
    O = Oriented(E, deg)
    ds, inv, q, K, e = degree_classes(deg, E)
    phi = cls_mask.astype(float)
    fe = phi[inv][O.tail]
    h = fe.copy(); obs = []
    for t in range(T + 1):
        obs.append(float(np.mean(fe * h) / np.mean(fe))); h = O.nb_step(h)
    pk = phi.copy(); ker = []
    for t in range(T + 1):
        ker.append(float(np.sum(q * phi * pk) / np.sum(q * phi))); pk = K @ pk
    return obs, ker


def run_hubs():
    out = {}
    for name in ["Internet AS", "Twitch (ENGB)", "GitHub developers", "Political blogs", "Yeast PPI"]:
        C, _ = core2_giant(load(name)); E, deg = to_arrays(C)
        ds, inv, q, K, e = degree_classes(deg, E)
        tail = np.cumsum(q[::-1])[::-1]
        masks = {}
        for x in (0.10, 0.25, 0.50):
            kstar = ds[np.argmax(tail <= x)] if np.any(tail <= x) else ds[-1]
            masks[x] = (ds >= kstar, int(kstar), float(tail[ds >= kstar][0]))
        res = {x: dict(kstar=v[1], mass=v[2], hubs=int(np.sum(deg >= v[1])), obs=None, ker=None, null=[])
               for x, v in masks.items()}
        for x, (mk, ks, ms) in masks.items():
            res[x]["obs"], res[x]["ker"] = hub_curve(E, deg, mk)
        for c in range(2):
            ch = SwapChain(E, deg, seed=4242 + c); ch.run(50 * len(E))
            for s in range(100):
                ch.run(5 * len(E))
                for x, (mk, ks, ms) in masks.items():
                    res[x]["null"].append(hub_curve(ch.E, deg, mk)[0])
        for x in res:
            Nl = np.array(res[x]["null"][:199]); res[x]["null_mean"] = Nl.mean(0).tolist()
            res[x]["null_sd"] = Nl.std(0, ddof=1).tolist(); del res[x]["null"]
            o, k_, m_ = res[x]["obs"], res[x]["ker"], res[x]["null_mean"]
            print(f"{name:20s} top{int(100*x)}% k*={res[x]['kstar']} hubs={res[x]['hubs']} mass={res[x]['mass']:.2f} "
                  f"lag2 obs {o[2]:.3f} K {k_[2]:.3f} null {m_[2]:.3f}±{res[x]['null_sd'][2]:.3f}  "
                  f"lag4 obs {o[4]:.3f} K {k_[4]:.3f}  lag3 obs {o[3]:.3f} K {k_[3]:.3f} null {m_[3]:.3f}", flush=True)
        out[name] = {str(x): v for x, v in res.items()}
    json.dump(out, open(os.path.join(RES, "hubs.json"), "w"), indent=1)


# ------------------------------------------------------------------ reflect
def run_reflect():
    out = {}
    for name in NETWORKS:
        H = simple_undirected(load(name))
        H.remove_nodes_from([v for v in list(H) if H.degree(v) == 0])
        G = H.subgraph(max(nx.connected_components(H), key=len)).copy()
        C, cnt = core2_giant(H)
        if C.number_of_nodes() > 0.8 * G.number_of_nodes():
            continue
        E, deg = to_arrays(G)
        pr = profiles(E, deg, 6)
        null = []
        for c in range(2):
            ch = SwapChain(E, deg, seed=777 + c); ch.run(50 * len(E))
            for s in range(100):
                ch.run(5 * len(E)); null.append(profiles(ch.E, deg, 6, observables=("degree",), srw=False)["nb"]["degree"])
        inf = mc_inference(pr["nb"]["degree"], np.array(null[:199]), list(range(2, 7)))
        core = json.load(open(os.path.join(RES, "empirical", slug(name) + ".json")))
        out[name] = dict(n_gc=G.number_of_nodes(), m_gc=G.number_of_edges(), leaves=int(np.sum(deg == 1)),
                         n_core=cnt["n"], delta=pr["delta"]["degree"], null_delta_mean=(np.array(inf["null_mean"]) - np.array(pr["ker"]["degree"][2:])).tolist(),
                         p_global=inf["p_global"], core_delta=core["observed"]["delta"])
        print(f"{name:20s} GC n={G.number_of_nodes()} leaves={out[name]['leaves']} core n={cnt['n']}  "
              f"delta GC {np.round(pr['delta']['degree'][2:6],3)}  core {np.round(core['observed']['delta'][2:6],3)}  p_glob {inf['p_global']:.3f}", flush=True)
    json.dump(out, open(os.path.join(RES, "reflect.json"), "w"), indent=1)


# ------------------------------------------------------------------ dnull
def run_dnull():
    path = os.path.join(RES, "dnull.json")
    out = json.load(open(path)) if os.path.exists(path) else {}
    for i, name in enumerate(NETWORKS):
        if name in out:
            continue
        C, _ = core2_giant(load(name)); E, deg = to_arrays(C)
        ch = SwapChain(E, deg, seed=3100 + i); ch.run(50 * len(E))
        vals = []
        for s in range(99):
            ch.run(5 * len(E)); vals.append(operator_deviation(ch.E, deg, 2))
        obs = operator_deviation(E, deg, 2)
        p = (1 + sum(v >= obs for v in vals)) / 100
        out[name] = dict(obs=obs, null_mean=float(np.mean(vals)), null_sd=float(np.std(vals, ddof=1)), p_upper=p)
        print(f"{name:20s} D2 {obs:.3f} null {np.mean(vals):.3f}±{np.std(vals, ddof=1):.3f} p {p:.2f}", flush=True)
        json.dump(out, open(path, "w"), indent=1)


# ------------------------------------------------------------------ bias
def run_bias():
    rows = []
    for name in NETWORKS:
        r = json.load(open(os.path.join(RES, "empirical", slug(name) + ".json")))
        C, _ = core2_giant(load(name)); E, deg = to_arrays(C)
        ds, inv, q, K, e = degree_classes(deg, E)
        nu = float(np.sum(q * (ds - 1)))           # mean forward branching of the NBW
        m2 = 2 * len(E)
        nm = r["inference"]["null_delta_mean"]
        rows.append(dict(name=name, nu=nu, m2=m2, kappa=[nu ** t / m2 for t in range(2, 7)], null=nm[2:7]))
        print(f"{name:20s} nu={nu:7.2f} nu^2/2m={nu**2/m2:.4f} nu^3/2m={nu**3/m2:.4f} |null d2|={abs(nm[2]):.3f} |null d3|={abs(nm[3]):.3f}")
    k2 = np.array([r["kappa"][0] for r in rows]); n2 = np.array([abs(r["null"][0]) for r in rows])
    print("Spearman-type check: corr(log kappa2, log|null d2|) =", np.corrcoef(np.log(k2), np.log(n2 + 1e-4))[0, 1])
    json.dump(rows, open(os.path.join(RES, "bias.json"), "w"), indent=1)


if __name__ == "__main__" and sys.argv[1] in ("power", "hubs", "reflect", "dnull", "bias"):
    {"power": run_power, "hubs": run_hubs, "reflect": run_reflect, "dnull": run_dnull, "bias": run_bias}[sys.argv[1]]()


# ------------------------------------------------------------------ BA at larger n, with mid-rank null
def run_ba():
    from exp_synthetic import realisation
    path = os.path.join(RES, "ba_large.json")
    out = json.load(open(path)) if os.path.exists(path) else {}
    for n in [5000, 20000, 80000]:
        if str(n) in out:
            continue
        runs = []
        for s in range(10):
            C, _ = core2_giant(nx.barabasi_albert_graph(n, 3, seed=700 + s)); E, deg = to_arrays(C)
            pr = profiles(E, deg, 4)
            null = []
            for c in range(2):
                ch = SwapChain(E, deg, seed=int(np.random.SeedSequence([n, s, c]).generate_state(1)[0]) % 2**31)
                ch.run(50 * len(E))
                for k in range(100):
                    ch.run(5 * len(E)); p = profiles(ch.E, deg, 4, srw=False)
                    null.append([p["nb"]["degree"][2], p["nb"]["rank"][2]])
            null = np.array(null[:199])
            obs = np.array([pr["nb"]["degree"][2], pr["nb"]["rank"][2]])
            mu, sd = null.mean(0), null.std(0, ddof=1)
            pv = (1 + np.sum(np.abs(null - mu) >= np.abs(obs - mu), 0)) / 200
            runs.append(dict(seed=700 + s, excess=(obs - mu).tolist(), sd=sd.tolist(), p=pv.tolist(),
                             delta2=pr["delta"]["degree"][2], delta2_rank=pr["delta"]["rank"][2]))
            print(n, s, "excess deg %.4f (sd %.4f, p %.3f)  rank %.4f (sd %.4f, p %.3f)" % (runs[-1]["excess"][0], sd[0], pv[0], runs[-1]["excess"][1], sd[1], pv[1]), flush=True)
        out[str(n)] = runs
        json.dump(out, open(path, "w"), indent=1)


# ------------------------------------------------------------------ mixing: IACT and overdispersed starts
def run_mixing():
    out = {}
    for name in ["Les Mis\\'erables", "Facebook ego (fb1)", "Internet AS", "Network science", "Political blogs"]:
        C, _ = core2_giant(load(name)); E, deg = to_arrays(C); m = len(E)
        # (i) integrated autocorrelation time of r^nb_2, r^nb_3 at a spacing of 0.25 proposals/edge
        ch = SwapChain(E, deg, seed=int(np.random.SeedSequence([1, len(E)]).generate_state(1)[0]) % 2**31)
        ch.run(50 * m)
        xs = []
        for k in range(800):
            ch.run(m // 4); p = profiles(ch.E, deg, 3, observables=("degree",), srw=False)["nb"]["degree"]
            xs.append(p[2:4])
        xs = np.array(xs)
        iact = []
        for j in range(2):
            x = xs[:, j] - xs[:, j].mean(); v = np.dot(x, x) / len(x); tau = 1.0
            for L in range(1, 200):
                rho = np.dot(x[:-L], x[L:]) / (len(x) * v)
                if rho < 0.05: break
                tau += 2 * rho
            iact.append(tau * 0.25)
        # (ii) overdispersed start: triangle-biased state at fixed JDM, then the null chain
        E1 = control_run(E, deg, 3.0, 50, seed=11)
        ch2 = SwapChain(E1, deg, seed=13); trace = []
        null_mu, null_sd = xs[:, 0].mean(), xs[:, 0].std(ddof=1)
        done = 0.0
        for a in [0, 0.5, 1, 2, 5, 10, 20]:
            if a > done: ch2.run(int((a - done) * m)); done = a
            p = profiles(ch2.E, deg, 2, observables=("degree",), srw=False)["nb"]["degree"][2]
            trace.append(dict(attempts=a, z=(p - null_mu) / null_sd))
        out[name] = dict(iact_per_edge=iact, overdispersed=trace)
        print(f"{name:20s} IACT(r2,r3) per edge {np.round(iact,2)}  overdispersed z: " + " ".join(f"{t['attempts']}:{t['z']:.1f}" for t in trace), flush=True)
    json.dump(out, open(os.path.join(RES, "mixing.json"), "w"), indent=1)


# ------------------------------------------------------------------ larger Newman control
def run_newman_control():
    rng = np.random.default_rng(55)
    degrees, base = MODELS["correlated"]
    out = {}
    for start in range(2):
        E0, deg, _ = simple_2k(degrees, base * 30 * 60, rng)          # n = 14580
        src = np.random.default_rng(start).choice(len(deg), size=500, replace=False)
        rows = []
        t0 = time.time()
        for beta, reps in [(0.0, 50), (3.0, 10), (4.0, 10), (4.5, 10), (5.0, 10), (5.5, 10)]:
            for rep in range(reps):
                E1 = control_run(E0, deg, beta, 200, seed=70000 + 1000 * int(10 * beta) + rep + 100000 * start)
                s = stats_for(E1, deg, src)
                # how concentrated are the triangles?
                import scipy.sparse as sp
                n = len(deg)
                A = sp.coo_matrix((np.ones(2 * len(E1)), (np.r_[E1[:, 0], E1[:, 1]], np.r_[E1[:, 1], E1[:, 0]])), shape=(n, n)).tocsr()
                tv = np.asarray((A @ A).multiply(A).sum(1)).ravel() / 2
                s.update(beta=beta, rep=rep, frac_in_tri=float(np.mean(tv > 0)),
                         top1_share=float(np.sort(tv)[::-1][: max(1, n // 100)].sum() / max(1, tv.sum())))
                rows.append(s)
            sel = [r for r in rows if r["beta"] == beta]
            print(start, beta, "C %.3f d2 %.3f d3 %.3f d4 %.3f inTri %.3f top1 %.2f  %ds" % tuple(
                [np.mean([r[k] for r in sel]) for k in ["C", "d2", "d3", "d4", "frac_in_tri", "top1_share"]] + [time.time() - t0]), flush=True)
        out[str(start)] = dict(n=int(len(deg)), rows=rows)
    json.dump(out, open(os.path.join(RES, "newman_control.json"), "w"), indent=1)


if __name__ == "__main__" and sys.argv[1] in ("ba", "mixing", "newmanctl"):
    {"ba": run_ba, "mixing": run_mixing, "newmanctl": run_newman_control}[sys.argv[1]]()
