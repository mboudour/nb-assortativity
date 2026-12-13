"""Independent Monte Carlo check of the tree formulas (Theorem 6.6, Appendix A).

Simple random walks are simulated directly on the unimodular tree mu_e, which is
generated lazily: a vertex's unexplored neighbours get degrees drawn from
K(d, .).  This uses no shape enumeration, so it independently checks the operator
formulas for a_2, a_3, a_4 and the neutral polynomials for r_5, r_6.
Usage: python3 mc_tree_check.py [n_walks]"""
import sys
import numpy as np
from degmix import newman_tree_kernel, centered_degree, closed_forms, shape_expansion


def simulate(degrees, q, K, T, n, seed):
    rng = np.random.default_rng(seed)
    S = len(degrees)
    cumK = np.cumsum(K, axis=1)
    out = np.empty((n, T + 1), dtype=np.int8)
    roots = rng.choice(S, size=n, p=q)
    U = rng.random((n, T, 2))
    for i in range(n):
        cls = [roots[i]]            # degree-class index per explored vertex
        nbrs = [[]]
        cur = 0
        out[i, 0] = cls[0]
        for t in range(T):
            d = degrees[cls[cur]]
            u = int(U[i, t, 0] * d)
            if u < len(nbrs[cur]):
                cur = nbrs[cur][u]
            else:
                c = int(np.searchsorted(cumK[cls[cur]], U[i, t, 1] * cumK[cls[cur], -1]))
                cls.append(min(c, S - 1))
                nbrs.append([cur])
                nbrs[cur].append(len(cls) - 1)
                cur = len(cls) - 1
            out[i, t + 1] = cls[cur]
    return out


def e_from_N(N):
    N = np.asarray(N, float)
    O = N.copy(); np.fill_diagonal(O, 2 * np.diag(N))
    return O / O.sum()


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 2_000_000
    T = 6
    models = {
        "correlated": ([2, 3, 5], np.array([[1, 3, 2], [3, 1, 4], [2, 4, 1]])),
        "with leaves": ([1, 2, 4, 7], np.array([[0, 2, 1, 3], [2, 1, 0, 2], [1, 0, 3, 1], [3, 2, 1, 2]])),
        "neutral": ([2, 3, 6], np.array([[1, 2, 2], [2, 1, 2], [2, 2, 1]])),
    }
    for name, (degrees, base) in models.items():
        e = e_from_N(base); q, K = newman_tree_kernel(degrees, e)
        d = np.array(degrees, float); m, g, s2 = centered_degree(d, q)
        sim = simulate(degrees, q, K, T, n, seed=7)
        print(f"== {name}: {n} walks")
        a = closed_forms(degrees, K)
        N_ = np.diag(1 / d); I = np.eye(len(d)); Nb = I - N_
        B = np.diag(K @ (1 / d)); B2 = np.diag(K @ (1 / d**2))
        a4 = (N_ @ B2 + Nb @ B @ B + np.diag(K @ np.diag(Nb @ N_ @ B)) + N_ @ K @ N_ @ Nb @ K
              + K @ Nb @ N_ @ K @ N_ + Nb @ B @ K @ Nb @ K + K @ Nb @ K @ Nb @ B
              + K @ Nb @ (I - 2 * N_) @ B @ K + K @ Nb @ K @ Nb @ K @ Nb @ K)
        formulas = {2: a[1], 3: a[2], 4: a4}
        for t in range(2, T + 1):
            joint = np.zeros((len(d), len(d)))
            np.add.at(joint, (sim[:, 0], sim[:, t]), 1.0)
            joint /= n
            exact = q[:, None] * (formulas[t] if t in formulas else shape_expansion(degrees, q, K, t))
            se = np.sqrt(exact * (1 - exact) / n) + 1e-12
            z = np.abs(joint - exact) / se
            D0, Dt = d[sim[:, 0]], d[sim[:, t]]
            r_mc = np.corrcoef(D0, Dt)[0, 1]
            r_ex = (g @ (q[:, None] * (exact / q[:, None])) @ g) / s2 if False else float(np.sum(exact * np.outer(g, g)) / s2)
            print(f" t={t}: max |z| over joint-degree cells = {z.max():.2f};  r_t MC = {r_mc:.4f}, exact = {r_ex:.4f}"
                  + ("  [formula]" if t in formulas else "  [shape expansion]"))
