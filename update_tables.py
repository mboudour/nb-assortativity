"""Replace the body rows of the tables in paper1.tex by the generated rows in ../tables/."""
import os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
TEX = os.path.join(HERE, "..", "paper1.tex")
MAP = {"tab:newman": "tab_newman_rows.tex", "tab:families": "tab_families_rows.tex", "tab:real": "tab_real_rows.tex",
       "tab:compare": "tab_compare_rows.tex", "tab:data": "tab_data_rows.tex", "tab:null25": "tab_null25_rows.tex"}
s = open(TEX).read()
for label, fn in MAP.items():
    p = os.path.join(HERE, "..", "tables", fn)
    if not os.path.exists(p) or ("\\label{%s}" % label) not in s:
        continue
    lab = s.index("\\label{%s}" % label)
    beg = s.rfind("\\begin{table}", 0, lab)
    a = s.index("\\midrule\n", beg) + len("\\midrule\n")
    b = s.index("\\bottomrule", a) - 1
    rows = open(p).read().rstrip("\n")
    if label == "tab:families":   # rows carry an n_core column that the table omits
        rows = "\n".join(" & ".join(L.split(" & ")[:2] + L.split(" & ")[3:]) if "&" in L else L for L in rows.split("\n"))
        rows = rows.replace("Holme--Kim, $p=0.7$ &", "Holme--Kim ($p=0.7$) &").replace("Random geometric & 5000", "Random geom. & 5000")
    s = s[:a] + rows + s[b:]
    print("updated", label)
open(TEX, "w").write(s)
