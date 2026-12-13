"""Numerical experiments for Section 8 of the paper.
Produces results/*.json and figures/*.pdf.  Run:  python3 experiments.py"""
import json, os
from math import comb
import numpy as np
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from degmix import (newman_tree_kernel, centered_degree, shape_expansion,
                    joint_degree_config_model, srw_lag_matrix_finite,
                    nbw_lag_matrix_finite, corr_from_operator)

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "..", "figures")
RES = os.path.join(HERE, "results")
os.makedirs(FIG, exist_ok=True); os.makedirs(RES, exist_ok=True)
T = 8
# validated categorical slots 1-3 (dataviz reference palette, light mode)
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6,
                     "legend.frameon": False, "font.family": "serif"})


def e_from_N(N):
    N = np.asarray(N, float)
    O = N.copy(); np.fill_diagonal(O, 2 * np.diag(N))
    return O / O.sum()


def graph_to_classes(G):
    degs = sorted({d for _, d in G.degree()})
    idx = {d: i for i, d in enumerate(degs)}
    S = len(degs); N = np.zeros((S, S), dtype=int)
    for u, v in G.edges():
        a, b = idx[G.degree(u)], idx[G.degree(v)]
        if a == b: N[a, a] += 1
        else: N[a, b] += 1; N[b, a] += 1
    return degs, N


def nx_to_arrays(G):
    G = nx.convert_node_labels_to_integers(G)
    edges = np.array(list(G.edges()), dtype=int)
    deg = np.array([G.degree(v) for v in range(G.number_of_nodes())])
    return edges, deg


def profile(edges, deg, degrees):
    """SRW r_t, NB r_t, kernel prediction <g,K^t g>/s2 on a finite graph."""
    q, A = srw_lag_matrix_finite(edges, deg, degrees, T)
    qn, B = nbw_lag_matrix_finite(edges, deg, degrees, T)
    d = np.array(degrees, float)
    m, g, s2 = centered_degree(d, q)
    K = A[1]
    srw = [corr_from_operator(A[t], g, q, s2) for t in range(T + 1)]
    nb = [corr_from_operator(B[t], g, q, s2) for t in range(T + 1)]
    ker = [corr_from_operator(np.linalg.matrix_power(K, t), g, q, s2) for t in range(T + 1)]
    return dict(srw=srw, nb=nb, kernel=ker, r=srw[1], mean_deg=float(deg.mean()),
                n=int(len(deg)), m_edges=int(len(edges)))


def two_k_null(G, rng):
    degs, N = graph_to_classes(G)
    edges, deg = joint_degree_config_model(degs, N, rng)
    return edges, deg, degs


def main():
    rng = np.random.default_rng(2026)
    out = {}
    # ---------------- Newman tree models ----------------
    models = {
        "correlated": ([2, 3, 5], np.array([[1, 3, 2], [3, 1, 4], [2, 4, 1]])),
        "neutral":    ([2, 3, 6], np.array([[1, 2, 2], [2, 1, 2], [2, 2, 1]])),
    }
    for name, (degrees, base) in models.items():
        e = e_from_N(base); q, K = newman_tree_kernel(degrees, e)
        d = np.array(degrees, float); m, g, s2 = centered_degree(d, q)
        tree = [1.0] + [corr_from_operator(shape_expansion(degrees, q, K, t), g, q, s2)
                        for t in range(1, T + 1)]
        ker = [corr_from_operator(np.linalg.matrix_power(K, t), g, q, s2) for t in range(T + 1)]
        reps = []
        for rep in range(5):
            edges, deg = joint_degree_config_model(degrees, base * 30 * 600, rng)
            reps.append(profile(edges, deg, degrees))
        out["tree_" + name] = dict(degrees=degrees, q=q.tolist(), m=m, sigma2=s2,
                                   K=K.tolist(), tree_srw=tree, kernel=ker,
                                   finite_srw_mean=np.mean([r["srw"] for r in reps], 0).tolist(),
                                   finite_srw_sd=np.std([r["srw"] for r in reps], 0).tolist(),
                                   finite_nb_mean=np.mean([r["nb"] for r in reps], 0).tolist(),
                                   finite_nb_sd=np.std([r["nb"] for r in reps], 0).tolist(),
                                   n=reps[0]["n"], m_edges=reps[0]["m_edges"],
                                   mean_deg=reps[0]["mean_deg"])
        print(name, "done")
    # neutral closed forms
    nt = out["tree_neutral"]; d = np.array(nt["degrees"], float); q = np.array(nt["q"])
    mu1, mu2, m, s2 = np.sum(q / d), np.sum(q / d**2), nt["m"], nt["sigma2"]
    out["tree_neutral"]["closed"] = dict(r2=mu1, r3=(1 - m * mu1) ** 2 / s2,
                                         r4=mu1 * (2 * mu1 - mu2) + m * (m * mu1 - 1) * (mu2 - mu1**2) / s2)
    # ---------------- synthetic networks ----------------
    n = 20000
    graphs = {}
    graphs["Barabasi-Albert"] = nx.barabasi_albert_graph(n, 3, seed=1)
    graphs["Holme-Kim (clustered)"] = nx.powerlaw_cluster_graph(n, 3, 0.7, seed=2)
    R = nx.random_geometric_graph(n, radius=np.sqrt(10 / (np.pi * n)), seed=3)
    R = nx.k_core(R.subgraph(max(nx.connected_components(R), key=len)).copy(), 2)
    R = R.subgraph(max(nx.connected_components(R), key=len)).copy()
    graphs["Random geometric"] = R
    for name, G in graphs.items():
        G = nx.Graph(G); G.remove_edges_from(nx.selfloop_edges(G))
        G = nx.k_core(G, 2)
        edges, deg = nx_to_arrays(G); degs = sorted(set(deg.tolist()))
        prof = profile(edges, deg, degs)
        e2, d2, degs2 = two_k_null(G, rng)
        prof_null = profile(e2, d2, degs2)
        out["graph_" + name] = dict(observed=prof, two_k_null=prof_null,
                                    clustering=nx.transitivity(G))
        print(name, "r=%.3f" % prof["r"], "C=%.3f" % out["graph_" + name]["clustering"])
    # ---------------- memory-bound ratios ----------------
    degrees, base = models["correlated"]
    e = e_from_N(base); q, K = newman_tree_kernel(degrees, e)
    a = [np.eye(3)] + [shape_expansion(degrees, q, K, t) for t in range(1, 11)]

    def qnorm(X):
        Sx = np.diag(np.sqrt(q)) @ X @ np.diag(1 / np.sqrt(q)); u = np.sqrt(q)
        Pc = np.eye(len(q)) - np.outer(u, u); Sx = Pc @ Sx @ Pc
        return float(np.linalg.norm((Sx + Sx.T) / 2, 2))
    ratios = {}
    for eps in [1.0, 0.5, 0.2, 0.05]:
        lazy = [sum(comb(k, i) * (1 - eps) ** (k - i) * eps ** i * a[i] for i in range(k + 1))
                for k in range(11)]
        Ke = lazy[1]
        D2 = qnorm(lazy[2] - Ke @ Ke)
        ratios[str(eps)] = [qnorm(lazy[k] - np.linalg.matrix_power(Ke, k)) / (comb(k, 2) * D2)
                            for k in range(2, 11)]
    out["memory_ratios"] = ratios
    with open(os.path.join(RES, "results.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    make_figures(out)


def make_figures(out):
    t = np.arange(T + 1)
    # Figure 1: Newman tree models
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6), sharey=True)
    for ax, name, title in [(axes[0], "tree_correlated", "Correlated model ($r=%.3f$)"),
                            (axes[1], "tree_neutral", "Uncorrelated model ($r=0$)")]:
        R = out[name]
        ax.axhline(0, color=GRID, lw=0.8, zorder=0)
        ax.plot(t, R["tree_srw"], "-", color=C1, lw=2, label="SRW, tree theory", zorder=2)
        ax.errorbar(t, R["finite_srw_mean"], yerr=R["finite_srw_sd"], fmt="o", ms=4,
                    color=C1, mfc="white", mew=1.2, lw=0, elinewidth=1, label="SRW, finite graphs", zorder=3)
        ax.plot(t, R["kernel"], "--", color=C2, lw=2, label=r"$\langle g,K^t g\rangle/\sigma^2$", zorder=2)
        ax.errorbar(t, R["finite_nb_mean"], yerr=R["finite_nb_sd"], fmt="s", ms=4,
                    color=C2, mfc="white", mew=1.2, lw=0, elinewidth=1, label="NBW, finite graphs", zorder=3)
        ax.set_title(title % R["tree_srw"][1] if "%" in title else title, fontsize=9, color=INK)
        ax.set_xlabel("lag $t$")
        ax.set_xticks(t)
        for s in ["top", "right"]: ax.spines[s].set_visible(False)
    axes[0].set_ylabel("degree autocorrelation")
    axes[1].legend(loc="upper right", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_newman_models.pdf")); plt.close(fig)
    # Figure 2: synthetic networks, NB vs kernel prediction
    names = [k for k in out if k.startswith("graph_")]
    fig, axes = plt.subplots(1, len(names), figsize=(6.6, 2.5), sharey=False)
    for ax, k in zip(axes, names):
        R = out[k]; obs, null = R["observed"], R["two_k_null"]
        ax.axhline(0, color=GRID, lw=0.8, zorder=0)
        ax.plot(t, obs["srw"], "-o", color=C1, lw=2, ms=3.5, label="SRW", zorder=2)
        ax.plot(t, obs["nb"], "-s", color=C2, lw=2, ms=3.5, label="NBW", zorder=2)
        ax.plot(t, obs["kernel"], "--", color=INK2, lw=1.5, label=r"$K^t$ prediction", zorder=2)
        ax.plot(t, null["nb"], ":^", color=C3, lw=1.5, ms=3.5, label="NBW, 2K null", zorder=2)
        ax.set_title(k[6:] + "\n$r=%.3f$, $C=%.2f$" % (obs["r"], R["clustering"]), fontsize=8.5, color=INK)
        ax.set_xlabel("lag $t$"); ax.set_xticks(t[::2])
        for s in ["top", "right"]: ax.spines[s].set_visible(False)
    axes[0].set_ylabel("degree autocorrelation")
    axes[-1].legend(loc="upper right", fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_synthetic.pdf")); plt.close(fig)
    # Figure 3: memory ratios
    fig, ax = plt.subplots(figsize=(3.4, 2.7))
    ks = np.arange(2, 11)
    styles = {"1.0": (C1, "o", "simple walk"), "0.5": (C2, "s", r"lazy, $\varepsilon=0.5$"),
              "0.2": (C3, "^", r"lazy, $\varepsilon=0.2$"), "0.05": (INK2, "D", r"lazy, $\varepsilon=0.05$")}
    for eps, (c, mk, lab) in styles.items():
        ax.plot(ks, out["memory_ratios"][eps], "-" + mk, color=c, lw=1.6, ms=3.5, label=lab)
    ax.set_xlabel("lag $k$"); ax.set_ylabel(r"$\|\Delta_k\| \,/\, \binom{k}{2}\|\Delta_2\|$")
    ax.set_ylim(0, 1.05); ax.set_xticks(ks)
    for s in ["top", "right"]: ax.spines[s].set_visible(False)
    ax.legend(fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_memory_ratio.pdf")); plt.close(fig)


if __name__ == "__main__":
    main()
