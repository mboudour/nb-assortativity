"""Figures and LaTeX table rows from results/results2.json."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "..", "figures")
R = json.load(open(os.path.join(HERE, "results", "results2.json")))
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6,
                     "legend.frameon": False, "font.family": "serif"})
T = 6; t = np.arange(T + 1)

# Figure 2: families at n = 20000
names = [("BA_n20000", "Barab\\'asi--Albert"), ("HK0.7_n20000", "Holme--Kim, $p=0.7$"),
         ("RGG_n20000", "Random geometric")]
names = [("BA_n20000", "Barabási–Albert"), ("HK0.7_n20000", "Holme–Kim (p = 0.7)"),
         ("RGG_n20000", "Random geometric")]
fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.55))
for ax, (k, title) in zip(axes, names):
    runs = R["families"][k]
    nb = np.array([r["nb"] for r in runs]); ker = np.array([r["kernel"] for r in runs])
    srw = np.array([r["srw"] for r in runs])
    nm = np.array([r["null_mean"] for r in runs]); ns = np.array([r["null_sd"] for r in runs])
    lo = (nm - 2 * ns).mean(0); hi = (nm + 2 * ns).mean(0)
    ax.axhline(0, color=GRID, lw=0.8, zorder=0)
    ax.fill_between(t, lo, hi, color=C3, alpha=0.25, lw=0, label="2K null ±2 sd", zorder=1)
    ax.plot(t, srw.mean(0), "-o", color=C1, lw=1.6, ms=3, label="SRW", zorder=2)
    ax.errorbar(t, nb.mean(0), yerr=nb.std(0), fmt="-s", color=C2, lw=1.8, ms=3.2,
                elinewidth=1, capsize=2, label="NBW (mean ± sd)", zorder=3)
    ax.plot(t, ker.mean(0), "--", color=INK2, lw=1.3, label=r"$K^t$ prediction", zorder=2)
    C = np.mean([r["clustering"] for r in runs]); r1 = np.mean([r["r"] for r in runs])
    ax.set_title(f"{title}\n$r={r1:.3f}$, $C={C:.2f}$", fontsize=8.5, color=INK)
    ax.set_xlabel("lag $t$"); ax.set_xticks(t)
    for s in ["top", "right"]: ax.spines[s].set_visible(False)
axes[0].set_ylabel("degree autocorrelation")
axes[2].legend(loc="upper right", fontsize=6.8)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_synthetic.pdf")); plt.close(fig)

# Figure 4: clustering sweep
fig, ax = plt.subplots(figsize=(3.4, 2.5))
for p, runs in R["sweep"].items():
    Cs = [r["clustering"] for r in runs]
    d3 = [r["delta"][3] for r in runs]
    n3 = [r["null_mean"][3] - r["kernel"][3] for r in runs]
    ax.plot(Cs, d3, "o", color=C2, ms=4, mfc="white", mew=1.2,
            label="observed $\\delta_3$" if p == "0.0" else None)
    ax.plot(Cs, n3, "^", color=C3, ms=4, label="2K null" if p == "0.0" else None)
ax.axhline(0, color=GRID, lw=0.8, zorder=0)
ax.set_xlabel("global clustering coefficient $C$"); ax.set_ylabel(r"$\delta_3$")
for s in ["top", "right"]: ax.spines[s].set_visible(False)
ax.legend(fontsize=7, loc="upper left")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_clustering_sweep.pdf")); plt.close(fig)

# summary prints for the text
for k, runs in R["families"].items():
    dl = np.array([r["delta"] for r in runs]); z = np.array([r["z"] for r in runs])
    print(k, "C=%.3f" % np.mean([r["clustering"] for r in runs]),
          "delta", " ".join("%.4f±%.4f" % (a, b) for a, b in zip(dl.mean(0)[2:], dl.std(0)[2:])),
          "| z", " ".join("%.1f" % x for x in z.mean(0)[2:]))
for p, runs in R["sweep"].items():
    print("sweep", p, "C=%.3f" % np.mean([r["clustering"] for r in runs]),
          "d3=%.4f" % np.mean([r["delta"][3] for r in runs]),
          "z3=%.1f" % np.mean([r["z"][3] for r in runs]))
print("% LaTeX rows: name & n & m & r & C & delta_2 (z) ... delta_5 (z)")
for name, r in R["real"].items():
    cells = " & ".join("$%.3f$ (%.0f)" % (r["delta"][k], r["z"][k]) for k in range(2, 6))
    print(f"{name} & {r['n']} & {r['m']} & ${r['r']:.3f}$ & ${r['clustering']:.2f}$ & {cells} \\\\")
