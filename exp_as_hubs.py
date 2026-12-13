"""Direct test of the hub-return reading of the Internet AS profile.
Hubs: vertices of the analysed core whose degree class lies in the upper tail of
the degree-biased law q carrying at most 25% of the edge-end mass (see
exp_revision2.py hubs for 10%, 25% and 50%).  For phi = 1{hub}, compare the probability that the NBW is
at a hub t steps after leaving one, P(hub at t | hub at 0) = <phi, b_t phi>_q / q(hub),
with the K^t prediction and with the joint-degree-preserving null (B = 199)."""
import json, os
import numpy as np
from datasets import load
from nbstats import core2_giant, to_arrays, Oriented, degree_classes, SwapChain

HERE = os.path.dirname(os.path.abspath(__file__))


def hub_return(E, deg, kstar, T=6):
    O = Oriented(E, deg)
    ds, inv, q, K, e = degree_classes(deg, E)
    phi_cls = (ds >= kstar).astype(float)
    fe = phi_cls[inv][O.tail]
    h = fe.copy(); out = []
    for t in range(T + 1):
        out.append(float(np.mean(fe * h) / np.mean(fe))); h = O.nb_step(h)
    pk = phi_cls.copy(); ker = []
    for t in range(T + 1):
        ker.append(float(np.sum(q * phi_cls * pk) / np.sum(q * phi_cls))); pk = K @ pk
    return out, ker


def main():
    C, counts = core2_giant(load("Internet AS"))
    E, deg = to_arrays(C)
    ds, inv, q, K, e = degree_classes(deg, E)
    # smallest kstar such that edge-end mass of {D >= kstar} is at most 25%
    tail = np.cumsum(q[::-1])[::-1]
    kstar = int(ds[np.argmax(tail <= 0.25)])
    obs, ker = hub_return(E, deg, kstar)
    nulls = []
    for c in range(2):
        ch = SwapChain(E, deg, seed=77 + c); ch.run(50 * len(E))
        for s in range(100):
            ch.run(5 * len(E)); nulls.append(hub_return(ch.E, deg, kstar)[0])
    nulls = np.array(nulls[:199])
    res = dict(kstar=kstar, hub_vertices=int(np.sum(deg >= kstar)), hub_edge_end_mass=float(tail[np.argmax(tail <= 0.25)]),
               observed=obs, kernel=ker, null_mean=nulls.mean(0).tolist(), null_sd=nulls.std(0, ddof=1).tolist())
    json.dump(res, open(os.path.join(HERE, "results", "as_hubs.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
