"""Hierarchical bootstrap for the decision-level methods (results/v2/*_perquery.npz).
For each (dataset, model) and base arm (cold, warm), each resample draws the retrain runs with replacement and then the
queries with replacement (B=2000), so the intervals include seed variance as well as query variance. Methods are paired
with theta2 through the same runs and queries. Ratios (H@10, uptake) are ratio-of-sums inside each resample.
Two-sided bootstrap p-values for the difference to theta2 are 2*min(P(d<=0), P(d>=0)); Holm's correction is applied in make_latex.py."""
import glob, json, numpy as np
from collections import defaultdict
import os
B = 2000; rng = np.random.default_rng(0)
out = json.load(open("results/v2/bootstrap.json")) if os.path.exists("results/v2/bootstrap.json") else {}  # keep blocks whose per-query files are gone
for f in sorted(glob.glob("results/v2/*_perquery.npz")):
    key = f.split("/")[-1].replace("_perquery.npz", ""); z = np.load(f)
    tab = defaultdict(lambda: defaultdict(dict))  # (arm, method) -> metric -> {run: array}
    for k in z.files:
        run, meth, met = k.split("|"); arm = run.rsplit("_s", 1)[0]; tab[(arm, meth)][met][run] = z[k]
    res = {am: {m: np.stack([d[r] for r in sorted(d)]) for m, d in md.items()} for am, md in tab.items()}  # (nr, nq)
    o = {}
    for arm in ("cold", "warm"):
        if (arm, "theta2") not in res: continue
        nr, nq = res[(arm, "theta2")]["jac"].shape
        RI = rng.integers(0, nr, (B, nr)); QI = rng.integers(0, nq, (B, nq))
        def stats(r):
            out_ = {"J@10": np.empty(B), "H10": np.empty(B), "uptake": np.empty(B)}
            for b in range(B):
                g = lambda m: r[m][RI[b]].mean(0)[QI[b]]
                out_["J@10"][b] = g("jac").mean(); out_["H10"][b] = g("hit").sum() / g("nh").sum()
                out_["uptake"][b] = g("up").sum() / max(g("nu").sum(), 1e-12)
            return out_
        base = stats(res[(arm, "theta2")])
        for (a, meth), r in res.items():
            if a != arm: continue
            s = stats(r); e = {}
            for m in s:
                e[m] = [float(np.mean(s[m])), float(np.percentile(s[m], 2.5)), float(np.percentile(s[m], 97.5))]
                d = s[m] - base[m]
                p = 1.0 if np.all(d == 0) else float(min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0))))
                e["d_" + m] = [float(np.mean(d)), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]; e["p_" + m] = p
            e["bootstrap"] = "hierarchical (runs, then queries)"; o[f"{arm}/{meth}"] = e
    out[key] = o
json.dump(out, open("results/v2/bootstrap.json", "w"), indent=1)
for k, o in out.items():
    e = o.get("cold/Cplus_0.01")
    if e: print(k, "dH10 %.4f [%.4f,%.4f]" % tuple(e["d_H10"]), "dup %.4f [%.4f,%.4f]" % tuple(e["d_uptake"]))
