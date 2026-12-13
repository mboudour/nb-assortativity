"""Reconcile cached result files with the c95 convention of nbstats.mc_inference.
Some final-round result files were written while the primary 'c95' held the cutoff on
the pooled scoring scale.  The envelope of Appendix C uses the null-only cutoff, which
is stored in plugin.c95.  This script moves any such pooled cutoff to 'c95_pooled' and
sets 'c95' to the null-only cutoff.  No simulation is repeated.  Idempotent."""
import glob, json, math, os
HERE = os.path.dirname(os.path.abspath(__file__))
def fix(o, stats):
    if isinstance(o, dict):
        if "c95" in o and isinstance(o.get("plugin"), dict) and "c95" in o["plugin"]:
            stats["seen"] += 1
            a, b = o["c95"], o["plugin"]["c95"]
            if not (a == b or (isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b))):
                o.setdefault("c95_pooled", o["c95"]); o["c95"] = o["plugin"]["c95"]; stats["fixed"] += 1
        for v in o.values(): fix(v, stats)
    elif isinstance(o, list):
        for v in o: fix(v, stats)
files = [p for p in glob.glob(os.path.join(HERE, "results", "**", "*.json"), recursive=True) if "archive_v1" not in p]
tot = dict(seen=0, fixed=0)
for p in sorted(files):
    d = json.load(open(p)); st = dict(seen=0, fixed=0); fix(d, st)
    if st["fixed"]:
        json.dump(d, open(p, "w"), indent=1); print(f"{os.path.relpath(p, HERE)}: {st['fixed']}/{st['seen']} records reconciled")
    tot["seen"] += st["seen"]; tot["fixed"] += st["fixed"]
print("total:", tot)
