"""Compare the first-round null calibration (results/archive_v1: overlapping
random streams, plug-in scoring) with the final one (independent streams,
symmetric scoring): null means, null s.d., global p-values and envelopes.
Also Holm-adjusted global p-values across the 23 networks."""
import glob, json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
rows = []
for p in sorted(glob.glob(os.path.join(HERE, "results", "empirical", "*.json"))):
    new = json.load(open(p))
    old = json.load(open(os.path.join(HERE, "results", "archive_v1", "empirical", os.path.basename(p))))
    a, b = old["inference"]["nb"], new["inference"]["nb"]
    dm = np.max(np.abs(np.array(a["null_mean"]) - np.array(b["null_mean"])) / np.array(b["null_sd"]))
    rs = np.array(a["null_sd"]) / np.array(b["null_sd"])
    rows.append(dict(name=new["name"], dmean_in_sd=float(dm), sd_ratio_min=float(rs.min()), sd_ratio_max=float(rs.max()),
                     p_old=a["p_global"], p_new_plugin=b["plugin"]["p_global"], p_new_sym=b["p_global"],
                     c95_old=a["c95"], c95_new=b["c95"], T_new=b["T_global"]))
P = np.array([r["p_new_sym"] for r in rows]); m = len(P)
order = np.argsort(P); holm = np.empty(m); run = 0.0
for i, j in enumerate(order):
    run = max(run, min(1.0, (m - i) * P[j])); holm[j] = run
for r, h in zip(rows, holm):
    r["p_holm"] = float(h)
    print(f"{r['name']:22s} |dmean|/sd {r['dmean_in_sd']:.2f}  sd ratio {r['sd_ratio_min']:.2f}-{r['sd_ratio_max']:.2f}  "
          f"p old {r['p_old']:.3f} new(plug) {r['p_new_plugin']:.3f} new(sym) {r['p_new_sym']:.3f} Holm {h:.3f}  c95 {r['c95_old']:.2f}->{r['c95_new']:.2f}")
print("max |dmean|/sd:", max(r["dmean_in_sd"] for r in rows), " sd ratio range:",
      min(r["sd_ratio_min"] for r in rows), max(r["sd_ratio_max"] for r in rows))
print("Holm-rejected at 0.05:", sum(h <= 0.05 for h in holm), "of", m)
json.dump(rows, open(os.path.join(HERE, "results", "compare_v1_v2.json"), "w"), indent=1)
