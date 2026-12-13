# Code and data for "Non-backtracking assortativity in unimodular random networks"

All walk statistics are exact functions of a finite graph (no sampled walks). The
randomness comes only from the graph generators, the null-model Markov chain and,
for n > 1000, the breadth-first-search sources of distance assortativity. Every seed
is fixed in the scripts. Chains use independent random streams (numpy SeedSequence).
The first-round runs, which used overlapping streams and plug-in scoring, are
archived in `results/archive_v1/`.

## Environment

    python 3.13, numpy 2.5, scipy 1.18, networkx 3.7, numba 0.68, matplotlib, pygsp 0.6.1
    pip install -r requirements.txt

## Data

Clone the three repositories at the recorded commits into `$NETDATA`, which defaults to
`/home/claude/netdata`:

    git clone https://github.com/snap-stanford/snap.git                  $NETDATA/snap   # 6924a035aabd1ce0a547b94e995e142f29eb5040
    git clone https://github.com/HazyResearch/hyperbolics.git            $NETDATA/hyp    # 59f79b1225775e3deb5b1f7c4238bf539648a329
    git clone https://github.com/benedekrozemberczki/karateclub.git      $NETDATA/kc     # cb46a91df8dcbeb2570debcf6a9d0c518107a2de

`datasets.py` lists, for each of the 23 networks, its file, its original reference
and its category. Every `results/empirical/*.json` file records the SHA-256 checksum of
the input file that was used. Les Misérables comes from networkx, and the Minnesota road
network from PyGSP.

## Files

| file | content |
|---|---|
| `nbstats.py` | exact SRW/NBW lag correlations, K^t prediction, delta_t (degree and mid-rank), operator deviation D_t, distance assortativity, joint-degree-preserving swap chain (numba), invariant checks, Monte Carlo inference |
| `test_nbstats.py` | validation tests (stochasticity and stationarity of the NBW matrix, r_0 = 1, r_1 = Newman r, delta_1 = 0, agreement with the dense implementation, chain invariants, exact uniformity of the chain on a small JDM, transsortativity identity) |
| `degmix.py` | tree shape expansion, closed forms, 2K matching generator, dense finite-graph operators |
| `exp_synthetic.py newman` | Fig. 1, Table 1 (simple 2K graphs by rejection) |
| `exp_synthetic.py families` | Fig. 2, Table 2 |
| `exp_synthetic.py sweep` | Fig. 3(a) |
| `exp_synthetic.py control` | Fig. 3(b,c): clustering at an exactly fixed joint degree matrix |
| `exp_empirical.py` | Tables 4, 5 and 7, Fig. 4 |
| `exp_as_hubs.py` | hub-return test for the Internet AS graph |
| `experiments.py` | Fig. 5 (memory-bound ratios, exact tree operators) |
| `make_figs_revision.py` | all revised figures and LaTeX table rows |
| `neutral_poly.py` | lag-5 and lag-6 neutral polynomials (Appendix A) |
| `mc_tree_check.py` | independent Monte Carlo check of the tree formulas |
| `counterexample.py`, `find_counterexample.py` | exact example with delta_2 = 0 but Delta_2^nb != 0 |

## Order of runs

    python3 test_nbstats.py
    python3 exp_synthetic.py newman; python3 exp_synthetic.py families
    python3 exp_synthetic.py sweep;  python3 exp_synthetic.py control
    python3 exp_empirical.py; python3 exp_as_hubs.py
    python3 experiments.py; python3 make_figs_revision.py
    python3 mc_tree_check.py; python3 counterexample.py

On two cores the empirical study takes about one and a half hours and the synthetic
experiments about one hour.


## Second-round experiments (independent review)

| file | content |
|---|---|
| `exp_revision2.py power` | detection power at a fixed joint degree matrix (Section 7.4) |
| `exp_revision2.py newmanctl` | larger bounded-degree fixed-JDM triangle experiment (n = 14580) |
| `exp_revision2.py hubs` | hub-return test, thresholds 10/25/50% (Section 7.5) |
| `exp_revision2.py reflect` | full giant components with the reflecting NBW (Section 7.5) |
| `exp_revision2.py dnull` | operator deviation D_2 against B = 99 nulls (Table 5) |
| `exp_revision2.py bias` | finite-size proxy nu^t / 2m (Section 7.6) |
| `exp_revision2.py ba` | Barabási–Albert at n = 5000, 20000, 80000 with Pearson and mid-rank nulls |
| `exp_revision2.py mixing` | integrated autocorrelation times and overdispersed starts (Appendix C) |
| `exp_25k.py --beta=1`, `--beta=2`, `--beta=5` | soft-constrained 2.5K ensemble (JDM fixed, class triangle counts penalised) at three penalties (Table 3) |
| `seedcheck.py` | first-round check: independent streams reproduce the null means |
| `compare_v1_v2.py` | first-round (overlapping streams, plug-in scores) versus final calibration; Holm adjustment |
| `reconcile_c95.py` | sets the stored `c95` in cached result files to the null-only envelope cutoff of Appendix C and keeps the pooled-scale cutoff as `c95_pooled` (no simulation; idempotent) |
| `update_tables.py` | writes the generated table rows into paper1.tex |

Legacy files from the first version (`experiments2.py`, `experiments2_figs.py`, `results/results2.json`,
`results/experiments2.log`) are superseded and kept only for the record; `experiments.py` is still used for
the memory-bound figure.

## Data checksums (SHA-256)

| network | file | sha256 |
|---|---|---|
| Les Mis\'erables | built-in | - |
| Dolphins | hyp/data/edges/network datasets/dolphins.gml.edges | 12ddb3b8f58623201a46555f8e19718673613e1af4d3e424d8380fbfd581cdc0 |
| Jazz musicians | hyp/data/edges/network datasets/jazz.edges | b5b846f66828ea7ed17a9ba8ee9d9b3acc850d23778c70348414e93abd9a8876 |
| College football | hyp/data/edges/network datasets/football.gml.edges | 21168a51698dbd88649ad15408481f452ade9757f29327405a1e21dd8637d123 |
| Facebook ego (fb1) | snap/examples/circles/fb1.edges | 1dece2008492c5fe6b34fcd40eecc86967313ca804693553a8d21a93ada3c2ac |
| Facebook ego (all) | hyp/data/edges/facebook_combined.edges | a36e770e621ddd8421fe9a0fa06fc80070651662deb113eab91da4cb3a207920 |
| Political blogs | hyp/data/edges/network datasets/polblogs.gml.edges | 774e5cbdb4e3c0bd69b90d8dd8719cd898013f6019b21e2ad9b2afb300d9ed96 |
| LastFM Asia | kc/dataset/node_level/lastfm/edges.csv | 4a6f555d2ccbbbaf1aa4f46b10b0e612aa515730a513d3e1ac951e1e4dcd733c |
| Twitch (ENGB) | kc/dataset/node_level/twitch/edges.csv | 90ab33e0426913171302dee0bdac35322596f07bee7431aeabaca648bdda7245 |
| Deezer Europe | kc/dataset/node_level/deezer/edges.csv | 78c3d3fc62d12ccd2a637e0151283d9ced1b4c9400dc6c0e0b0f71fcbe314091 |
| Facebook pages | kc/dataset/node_level/facebook/edges.csv | 7c50d8f02a75cc0829577814a1fc14535164daa38d79c3612340c9e9cdbd4022 |
| GitHub developers | kc/dataset/node_level/github/edges.csv | 34c57382246949d1b3b7fa641a8532672001ecae8e9558f0b3c113cc035bd781 |
| Network science | hyp/data/edges/network datasets/netscience.gml.edges | 9ca798d5e78be5a9b7fce6f910592ac8542960b3c6d13cd0259dffe9d28c4aaa |
| arXiv GR-QC | hyp/data/edges/grqc.edges | d13468686616e12ffe5df5b76864ebcc256e25d6b61599ebca0cb510f77c36a9 |
| Cond-mat | hyp/data/edges/network datasets/cond-mat.gml.edges | 5753e3fe30cda0ece334e688008b52d59dc03d3b690269a64ba55be19d4a417c |
| Internet AS | snap/examples/as20graph.txt | 20176d41ef35c04a929bd088fe6ef491ab8eb88403dd227fc862f211ad5f25b5 |
| US power grid | hyp/data/edges/network datasets/power.gml.edges | 2fc2e67ba5bb4c8e0239a4e7ad654a9ad1ca740d6bec3dbc82e313742dffa0eb |
| Minnesota roads | built-in | - |
| C. elegans frontal | snap/examples/localmotifcluster/C-elegans-frontal.txt | d09987910f980f223aa385b88630590d6d502fd4fb29a42b18198b52cbe9f476 |
| C. elegans neural | hyp/data/edges/network datasets/celegansneural.gml.edges | da55e9e7533daf8fdc1140675966079bb25a39ce70acd43769228cd5c8c59fcc |
| Yeast PPI | hyp/data/edges/bio-yeast.edges | 61cf2c6c55b90fa807da9cffdfcc986ab2c9c41f39f49be52554181ce8de4bc6 |
| Human diseasome | hyp/data/edges/bio-diseasome.edges | c6f7e0846e0547b5eec989e0f8dff58f66acc4dd86c0af3e0c644981f6a4d80c |
| Adjective--noun | hyp/data/edges/network datasets/adjnoun.gml.edges | e2a29f6a6393a55cce27c21280c22a8c9553e0ccbcd104b692e39f002913b2fb |
