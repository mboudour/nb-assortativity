"""Independently seeded chains (numpy SeedSequence) versus the reported null means."""
import json, re, numpy as np
from datasets import load
from nbstats import core2_giant, to_arrays, SwapChain, profiles
out = {}
for name in ["Les Mis\\'erables", "Facebook ego (fb1)", "Internet AS", "Political blogs", "Network science"]:
    r = json.load(open("results/empirical/" + re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_") + ".json"))
    C, _ = core2_giant(load(name)); E, deg = to_arrays(C); m = len(E)
    X = []
    for c in range(4):
        ch = SwapChain(E, deg, seed=10_000 + c, independent_streams=True); ch.run(50 * m)
        for s in range(100):
            ch.run(5 * m); X.append(profiles(ch.E, deg, 6, observables=("degree",), srw=False)["nb"]["degree"][2:7])
    X = np.array(X); mu = X.mean(0); se = X.std(0, ddof=1) / np.sqrt(len(X))
    ref = np.array(r["inference"]["nb"]["null_mean"])
    z = (mu - ref) / np.sqrt(se**2 + (np.array(r["inference"]["nb"]["null_sd"]) ** 2 / 999))
    out[name] = dict(new_mean=mu.tolist(), reported=ref.tolist(), z=z.tolist())
    print(f"{name:20s} max |difference| / combined s.e. = {np.max(np.abs(z)):.2f}", flush=True)
json.dump(out, open("results/seedcheck.json", "w"), indent=1)
