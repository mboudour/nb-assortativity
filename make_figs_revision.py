"""Figures and LaTeX tables for the revised Section 7 (reads results/*.json).
Usage: python3 make_figs_revision.py"""
import json, os, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "..", "figures")
TAB = os.path.join(HERE, "..", "tables")
os.makedirs(TAB, exist_ok=True)
T = 6
t = np.arange(T + 1)
C1, C2, C3, C4 = "#2a78d6", "#eb6834", "#1baf7a", "#8a5cc2"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6,
                     "legend.frameon": False, "font.family": "serif"})


def clean(ax):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)


def f(x, d=3):
    s = f"{x:.{d}f}"
    if s.startswith("-0.") and float(s) == 0:
        s = s[1:]
    return "$" + s.replace("-", "-") + "$"


# ------------------------------------------------------------------ Newman
def newman():
    R = json.load(open(os.path.join(RES, "newman_models.json")))
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6), sharey=True)
    for ax, name, title in [(axes[0], "correlated", "Correlated model ($r=%.3f$)"),
                            (axes[1], "neutral", "Uncorrelated model ($r=0$)")]:
        M = R[name]
        ax.axhline(0, color=GRID, lw=0.8, zorder=0)
        ax.plot(t, M["tree_srw"], "-", color=C1, lw=2, label="SRW, tree theory", zorder=2)
        ax.errorbar(t, M["srw_mean"], yerr=M["srw_sd"], fmt="o", ms=4, color=C1, mfc="white", mew=1.2,
                    lw=0, elinewidth=1, label="SRW, finite 2K graphs", zorder=3)
        ax.plot(t, M["kernel"], "--", color=C2, lw=2, label=r"$\langle g,K^t g\rangle/\sigma^2$", zorder=2)
        ax.errorbar(t, M["nb_mean"], yerr=M["nb_sd"], fmt="s", ms=4, color=C2, mfc="white", mew=1.2,
                    lw=0, elinewidth=1, label="NBW, finite 2K graphs", zorder=3)
        ax.set_title(title % M["tree_srw"][1] if "%" in title else title, fontsize=9, color=INK)
        ax.set_xlabel("lag $t$"); ax.set_xticks(t); clean(ax)
    axes[0].set_ylabel("degree autocorrelation")
    axes[1].legend(loc="upper right", fontsize=7.5)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_newman_models.pdf")); plt.close(fig)
    rows = []
    for tt in range(1, T + 1):
        c, u = R["correlated"], R["neutral"]
        rows.append(f"{tt} & " + " & ".join(f(x, 4) for x in [
            c["tree_srw"][tt], c["srw_mean"][tt], c["srw_mean"][tt] - c["tree_srw"][tt], c["nb_mean"][tt], c["kernel"][tt]])
            + " && " + " & ".join(f(x, 4) for x in [
            u["tree_srw"][tt], u["srw_mean"][tt], u["srw_mean"][tt] - u["tree_srw"][tt], u["nb_mean"][tt], u["kernel"][tt]]) + r"\\")
    sd = max(max(R[k]["srw_sd"][1:]) for k in R), max(max(R[k]["nb_sd"][1:]) for k in R)
    open(os.path.join(TAB, "tab_newman_rows.tex"), "w").write("\n".join(rows) + "\n")
    meta = {k: dict(n=R[k]["n"], m=R[k]["m_edges"], class_counts=R[k]["class_counts"], tries=R[k]["tries"],
                    components=R[k]["components"]) for k in R}
    print("newman", meta, "max sd srw/nb", sd)
    return meta, sd


# ------------------------------------------------------------------ families
FAMS = [("BA", "Barab\\'asi--Albert"), ("HK0.7", "Holme--Kim, $p=0.7$"), ("RGG", "Random geometric")]


def families():
    path = os.path.join(RES, "families.json")
    if not os.path.exists(path):
        return None
    R = json.load(open(path))
    keys = [k for k, _ in FAMS if f"{k}_n20000" in R]
    fig, axes = plt.subplots(2, len(keys), figsize=(6.6, 4.4), squeeze=False)
    for j, k in enumerate(keys):
        runs = R[f"{k}_n20000"]
        srw = np.array([r["srw"] for r in runs]); nb = np.array([r["nb"] for r in runs])
        ker = np.array([r["ker"] for r in runs]); nm = np.array([r["null_nb_mean"] for r in runs])
        ns = np.array([r["null_nb_sd"] for r in runs])
        ax = axes[0, j]
        ax.axhline(0, color=GRID, lw=0.8, zorder=0)
        ax.fill_between(t, (nm - 2 * ns).mean(0), (nm + 2 * ns).mean(0), color=C3, alpha=0.35, lw=0,
                        label=r"null mean $\pm2$ s.d.", zorder=1)
        ax.plot(t, srw.mean(0), "-o", color=C1, lw=1.6, ms=3, label="SRW", zorder=2)
        ax.errorbar(t, nb.mean(0), yerr=nb.std(0, ddof=1), fmt="-s", color=C2, lw=1.6, ms=3, label="NBW", zorder=3)
        ax.plot(t, ker.mean(0), "--", color=INK2, lw=1.2, label=r"$K^t$ prediction", zorder=2)
        name = {"BA": "Barabási–Albert", "HK0.7": "Holme–Kim, $p=0.7$", "RGG": "Random geometric"}[k]
        C = np.mean([r["transitivity"] for r in runs]); rr = np.mean([r["nb"][1] for r in runs])
        ax.set_title(f"{name}\n$r={rr:.3f}$, $C={C:.3f}$", fontsize=8, color=INK)
        ax.set_xticks(t); clean(ax)
        ax2 = axes[1, j]
        ex = nb - nm
        ax2.axhline(0, color=GRID, lw=0.8, zorder=0)
        ax2.fill_between(t, -2 * ns.mean(0), 2 * ns.mean(0), color=C3, alpha=0.35, lw=0, zorder=1)
        ax2.errorbar(t[2:], ex.mean(0)[2:], yerr=ex.std(0, ddof=1)[2:], fmt="-s", color=C2, lw=1.4, ms=3, zorder=3)
        ax2.set_xticks(t); ax2.set_xlabel("lag $t$"); clean(ax2)
    axes[0, 0].set_ylabel("degree autocorrelation")
    axes[1, 0].set_ylabel(r"$r_t^{\mathrm{nb}}-$ null mean")
    axes[0, -1].legend(loc="upper right", fontsize=6.5)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_synthetic.pdf")); plt.close(fig)
    rows = []
    for k, name in FAMS:
        for n in [5000, 20000]:
            key = f"{k}_n{n}"
            if key not in R:
                continue
            runs = R[key]
            dl = np.array([r["delta"] for r in runs]); nm = np.array([r["null_delta_mean"] for r in runs])
            z = np.array([r["inference"]["z"] for r in runs])
            pg = np.array([r["inference"]["p_global"] for r in runs])
            nret = np.mean([r["counts"]["n"] for r in runs]); kbar = np.mean([r["mean_degree"] for r in runs])
            C = np.mean([r["transitivity"] for r in runs])
            cells = []
            for tt in range(2, T + 1):
                m_, s_ = dl[:, tt].mean(), dl[:, tt].std(ddof=1)
                cells.append(f"${m_:.3f}\\,({s_:.3f})$".replace("-0.000", "0.000"))
            nullcell = f"${nm[:, 2:].mean(0).min():.3f}$ to ${nm[:, 2:].mean(0).max():.3f}$"
            rows.append((name if n == 5000 else "") + f" & {n} & {nret:.0f} & {kbar:.1f} & {C:.3f} & " + " & ".join(cells)
                        + f" & {np.sum(pg <= 0.05)}/10" + r"\\")
            print(key, "null delta mean range", nullcell, "median |z| per lag", np.round(np.median(np.abs(z), 0), 1),
                  "acc", np.round(np.mean([r["acceptance"] for r in runs]), 3),
                  "inv", all(r["invariants_ok"] for r in runs),
                  "null sd lag2..6", np.round(np.mean([r["null_nb_sd"] for r in runs], 0)[2:], 4))
    open(os.path.join(TAB, "tab_families_rows.tex"), "w").write("\n".join(rows) + "\n")
    return R




# ------------------------------------------------------------------ empirical
from datasets import NETWORKS
CATS = {"social": "social", "online": "online social", "collaboration": "collaboration",
        "technological": "technological", "spatial": "spatial", "biological": "biological", "language": "language"}


def load_empirical():
    out = []
    for name in NETWORKS:
        import re
        p = os.path.join(RES, "empirical", re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_") + ".json")
        if os.path.exists(p):
            r = json.load(open(p)); r["category"] = NETWORKS[name][0]; out.append(r)
    return out


def pcell(p, B=999):
    lim = 1.0 / (B + 1)
    return (r"$\le$" + f"{lim:.3f}") if p <= lim + 1e-12 else f"{p:.3f}"


def empirical():
    D = load_empirical()
    rows, drows, crows = [], [], []
    for r in D:
        o, inf, c = r["observed"], r["inference"], r["counts"]
        nm = inf["null_delta_mean"]
        # main table
        cells = []
        for k, tt in enumerate(range(2, 7)):
            if tt == 6:
                continue
            cells.append(f"${o['delta'][tt]:.3f}$")
        nullabs = max(abs(x) for x in nm[2:])
        rows.append(f"{r['name']} & {c['n']} & {r['mean_degree']:.1f} & ${o['nb'][1]:.2f}$ & {o['transitivity']:.2f} & "
                    + " & ".join(cells) + f" & {nullabs:.3f} & {inf['nb']['T_global']:.0f} & {pcell(inf['nb']['p_global'])}" + r"\\")
        # data table
        dg = r["diagnostics"]
        CS = {"social": "social", "online": "online", "collaboration": "collab.", "technological": "techn.", "spatial": "spatial", "biological": "biol.", "language": "language"}
        drows.append(f"{r['name']} & {CS[r['category']]} & \\cite{{{r['reference']}}} & {r['distribution']} & "
                     f"{c['n_simple']} & {c['m_simple']} & {c['n']} & {c['m']} & {r['max_degree']} & "
                     f"{np.mean(dg['acceptance']):.2f} & {max(dg['rhat']):.3f}" + r"\\")
        # comparison table: z (descriptive) at lag/distance 2 and 3, and null means
        zs = inf["srw"]["z"]; zd = inf["dist"]["z"]; zn = inf["nb"]["z"]; zr = inf["nb_rank"]["z"]
        crows.append(f"{r['name']} & ${o['srw'][2]:.2f}$ & ${inf['srw']['null_mean'][0]:.2f}$ & "
                     f"${o['dist'][1]:.2f}$ & ${inf['dist']['null_mean'][0]:.2f}$ & "
                     f"${o['delta'][2]:.3f}$ & ${nm[2]:.3f}$ & "
                     f"${o['delta_rank'][2]:.3f}$ & ${inf['null_delta_rank_mean'][2]:.3f}$ & "
                     f"${o['D']['2']:.2f}$ & ${inf['D']['2']['null_mean']:.2f}$" + r"\\")
    open(os.path.join(TAB, "tab_real_rows.tex"), "w").write("\n".join(rows) + "\n")
    open(os.path.join(TAB, "tab_data_rows.tex"), "w").write("\n".join(drows) + "\n")
    open(os.path.join(TAB, "tab_compare_rows.tex"), "w").write("\n".join(crows) + "\n")
    # figure: observed vs null mean for four lag-2 statistics
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.4))
    specs = [("SRW $r_2$", lambda r: (r["inference"]["srw"]["null_mean"][0], r["observed"]["srw"][2])),
             (r"distance $r_{\ell=2}$", lambda r: (r["inference"]["dist"]["null_mean"][0], r["observed"]["dist"][1])),
             (r"NBW $\delta_2$", lambda r: (r["inference"]["null_delta_mean"][2], r["observed"]["delta"][2])),
             (r"NBW $\delta_3$", lambda r: (r["inference"]["null_delta_mean"][3], r["observed"]["delta"][3]))]
    colors = {"social": C1, "online": C4, "collaboration": C3, "technological": INK, "spatial": C2,
              "biological": "#b8860b", "language": INK2}
    for ax, (lab, fn) in zip(axes, specs):
        xs, ys = zip(*[fn(r) for r in D])
        lo, hi = min(min(xs), min(ys)), max(max(xs), max(ys))
        pad = 0.05 * (hi - lo + 1e-9)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=GRID, lw=0.8, zorder=0)
        ax.axvline(0, color=GRID, lw=0.6, ls=":", zorder=0); ax.axhline(0, color=GRID, lw=0.6, ls=":", zorder=0)
        for r, x, y in zip(D, xs, ys):
            ax.scatter([x], [y], s=12, color=colors[r["category"]], zorder=2, lw=0)
        ax.set_title(lab, fontsize=9); ax.set_xlabel("null mean", fontsize=8.5); clean(ax)
        ax.tick_params(labelsize=7.5); ax.set_aspect("equal", adjustable="datalim")
    axes[0].set_ylabel("observed", fontsize=8.5)
    handles = [plt.Line2D([], [], marker="o", ls="", color=v, ms=4, label=CATS[k]) for k, v in colors.items()]
    fig.legend(handles=handles, loc="lower center", ncol=7, fontsize=7.5, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(os.path.join(FIG, "fig_compare.pdf")); plt.close(fig)
    # summary numbers
    sig = [r["name"] for r in D if r["inference"]["nb"]["p_global"] <= 0.05]
    print(f"empirical: {len(D)} networks; global test p<=0.05 in {len(sig)}:", [r["name"] for r in D if r["name"] not in sig])
    for r in D:
        inf = r["inference"]
        print(f"{r['name']:22s} p_lag {[round(x,3) for x in inf['nb']['p']]} rank_z {np.round(inf['nb_rank']['z'],1)} "
              f"D2 {r['observed']['D']['2']:.3f}/{inf['D']['2']['null_mean']:.3f}±{inf['D']['2']['null_sd']:.3f} "
              f"trace_overlap@5 {[x['overlap'] for x in r['diagnostics']['trace'] if x['attempts_per_edge']==5][0]:.2f} "
              f"T {inf['nb']['T_global']:.1f} c95 {inf['nb']['c95']:.2f} distz {np.round(inf['dist']['z'],1)} srwz {np.round(inf['srw']['z'][:2],1)}")
    return D


# ------------------------------------------------------------------ clustering
def clustering_figs():
    sp_path = os.path.join(RES, "sweep.json"); ct_path = os.path.join(RES, "control.json")
    if not (os.path.exists(sp_path) and os.path.exists(ct_path)):
        print("clustering results missing"); return
    S = json.load(open(sp_path)); Cc = json.load(open(ct_path))
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.7))
    ax = axes[0]
    cmap = plt.get_cmap("viridis")
    ps = sorted(S, key=float)
    for p in ps:
        runs = S[p]; col = cmap(float(p) / 1.0 * 0.85)
        Cs = [r["transitivity"] for r in runs]; d3 = [r["delta"][3] for r in runs]; n3 = [r["null_delta_mean"][3] for r in runs]
        ax.scatter(Cs, d3, s=7, color=col, lw=0, alpha=0.6)
        ax.errorbar(np.mean(Cs), np.mean(d3), xerr=np.std(Cs, ddof=1), yerr=np.std(d3, ddof=1), fmt="o", ms=4,
                    color=col, mec=INK, mew=0.5, elinewidth=0.8, label=f"$p={float(p):.1f}$")
        ax.scatter([np.mean(Cs)], [np.mean(n3)], marker="x", s=14, color=INK2, lw=0.8)
    ax.set_xlabel("transitivity $C$"); ax.set_ylabel(r"$\delta_3$"); ax.set_title("(a) Holme--Kim sweep", fontsize=8)
    ax.legend(fontsize=5.5, loc="upper left", ncol=1, handletextpad=0.1); clean(ax)
    for j, (name, M) in enumerate(Cc.items()):
        rows = M["rows"]
        Cs = np.array([r["transitivity"] for r in rows])
        base = [r for r in rows if r["beta"] == 0]
        b_srw3 = np.mean([r["srw"][3] for r in base]); b_d3 = np.mean([r["delta"][3] for r in base])
        b_dist3 = np.mean([r["dist"][2] for r in base]); b_srw2 = np.mean([r["srw"][2] for r in base])
        ax = axes[1 + j]
        ax.plot(Cs, [r["delta"][3] - b_d3 for r in rows], "s", ms=3, color=C2, label=r"NBW $\delta_3$")
        ax.plot(Cs, [r["delta"][2] - np.mean([b["delta"][2] for b in base]) for r in rows], "D", ms=2.5, color=C4, label=r"NBW $\delta_2$")
        ax.plot(Cs, [r["srw"][3] - b_srw3 for r in rows], "o", ms=3, color=C1, mfc="white", label="SRW $r_3$")
        ax.plot(Cs, [r["dist"][2] - b_dist3 for r in rows], "^", ms=3, color=C3, mfc="white", label=r"distance $r_{\ell=3}$")
        ax.axhline(0, color=GRID, lw=0.8, zorder=0)
        short = "Barabási–Albert" if name.startswith("Bara") else "Newman model"
        ax.set_title(f"({'bc'[j]}) fixed $e_{{jk}}$: {short}", fontsize=8)
        ax.set_xlabel("transitivity $C$"); clean(ax)
        if j == 0:
            ax.set_ylabel(r"change from $\beta=0$")
            hs, ls = ax.get_legend_handles_labels()
    fig.legend(hs, ls, loc="lower center", ncol=4, fontsize=7, bbox_to_anchor=(0.62, -0.01))
    fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(os.path.join(FIG, "fig_clustering.pdf")); plt.close(fig)
    for p in ps:
        runs = S[p]
        print("sweep p", p, "C %.4f" % np.mean([r["transitivity"] for r in runs]),
              "d3 %.4f (%.4f)" % (np.mean([r["delta"][3] for r in runs]), np.std([r["delta"][3] for r in runs], ddof=1)),
              "null d3 %.4f" % np.mean([r["null_delta_mean"][3] for r in runs]),
              "z3 med %.1f" % np.median([r["inference"]["z"][1] for r in runs]),
              "pg<=.05: %d" % sum(r["inference"]["p_global"] <= 0.05 for r in runs))
    for name, M in Cc.items():
        rows = M["rows"]
        Cs = np.array([r["transitivity"] for r in rows]); d3 = np.array([r["delta"][3] for r in rows])
        sl = np.polyfit(Cs, d3, 1)
        print(name, "C range %.3f-%.3f" % (Cs.min(), Cs.max()), "delta3 range %.3f-%.3f" % (d3.min(), d3.max()),
              "slope %.3f intercept %.4f corr %.3f" % (sl[0], sl[1], np.corrcoef(Cs, d3)[0, 1]))


def extra_tables():
    import re as _re
    D = load_empirical()
    # compare table with D_2 from the dedicated B = 99 run
    dpath = os.path.join(RES, "dnull.json")
    dn = json.load(open(dpath)) if os.path.exists(dpath) else {}
    crows = []
    for r in D:
        o, inf = r["observed"], r["inference"]; nm = inf["null_delta_mean"]
        dd = dn.get(r["name"])
        dcell = f"${dd['obs']:.2f}$ & ${dd['null_mean']:.2f}$" if dd else f"${o['D']['2']:.2f}$ & --"
        crows.append(f"{r['name']} & ${o['srw'][2]:.2f}$ & ${inf['srw']['null_mean'][0]:.2f}$ & "
                     f"${o['dist'][1]:.2f}$ & ${inf['dist']['null_mean'][0]:.2f}$ & "
                     f"${o['delta'][2]:.3f}$ & ${nm[2]:.3f}$ & "
                     f"${o['delta_rank'][2]:.3f}$ & ${inf['null_delta_rank_mean'][2]:.3f}$ & " + dcell + r"\\")
    open(os.path.join(TAB, "tab_compare_rows.tex"), "w").write("\n".join(crows) + "\n")
    # main real table with delta_6
    rows = []
    for r in D:
        o, inf, c = r["observed"], r["inference"], r["counts"]
        nm = inf["null_delta_mean"]
        cells = " & ".join(f"${o['delta'][t]:.3f}$" for t in range(2, 7))
        nullabs = max(abs(x) for x in nm[2:])
        rows.append(f"{r['name']} & {c['n']} & {r['mean_degree']:.1f} & ${o['nb'][1]:.2f}$ & {o['transitivity']:.2f} & "
                    + cells + f" & {nullabs:.3f} & {inf['nb']['T_global']:.0f} & {pcell(inf['nb']['p_global'])}" + r"\\")
    open(os.path.join(TAB, "tab_real_rows.tex"), "w").write("\n".join(rows) + "\n")
    # 2.5K table: beta = 1 unless the class triangle counts drift by more than 5%, then beta = 5
    p1 = os.path.join(RES, "null25k_beta1.json"); p5 = os.path.join(RES, "null25k.json")
    if os.path.exists(p1) and os.path.exists(p5):
        A1, A5 = json.load(open(p1)), json.load(open(p5))
        rows = []; summ = {}
        for r in D:
            nme = r["name"]
            if nme not in A5:
                continue
            R = A1[nme] if (nme in A1 and A1[nme]["rel_dev_T_mean"] <= 0.05) else A5[nme]
            bet = 1 if R is A1.get(nme) else 5
            nm25 = R["null_delta_mean"]; dl = R["delta"]; inf = R["inference"]
            rows.append(f"{nme} & {bet} & {100*R['rel_dev_T_mean']:.1f} & {np.mean(R['overlap']):.2f} & "
                        + " & ".join(f"${dl[t]:.3f}$" for t in range(2, 6)) + " & "
                        + " & ".join(f"${nm25[t-2]:.3f}$" for t in range(2, 6))
                        + f" & {pcell(inf['p_global'], 199)}" + r"\\")
            summ[nme] = dict(beta=bet, p=inf["p_global"], overlap=float(np.mean(R["overlap"])), dev=R["rel_dev_T_mean"])
        open(os.path.join(TAB, "tab_null25_rows.tex"), "w").write("\n".join(rows) + "\n")
        print("2.5K summary:")
        for k, v in summ.items():
            print(f"  {k:22s} beta {v['beta']} dev {100*v['dev']:.1f}% overlap {v['overlap']:.2f} p {v['p']:.3f}")


if __name__ == "__main__":
    newman()
    families()
    empirical()
    clustering_figs()
    extra_tables()
