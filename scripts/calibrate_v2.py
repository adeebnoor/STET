"""Calibration of the exact conditional test on seed pairs, and the floor on O2.
For a (data, model) directory with e1 runs on O1: every ordered choice of four distinct seeds (a, b, c, d) gives a null
configuration in which 'current' = a, its re-run = b, 'proposed' = c and its re-run = d, all trained on the same ontology.
The share of configurations with p < 0.05 estimates the test's false-positive rate (configurations are dependent).
Also reports phi(O2), the mean pairwise J@10 among cold retrains on O2."""
import sys, os, glob, json, itertools, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from stet.churn import topk_jaccard, hits_vector
from ridi_check.statistics import exact_conditional_test
D = sys.argv[1].rstrip("/"); dn, mn = D.split("/")[-2:]
def runs(arm): return sorted(glob.glob(f"{D}/{arm}_s*_lists.npz"))
H = {p: hits_vector(np.load(p)["ranks"]) for p in runs("e1")}
ps = []
for a, b, c, d in itertools.permutations(sorted(H), 4):
    t = exact_conditional_test([(int(x != z), int(x != y), int(z != w)) for x, y, z, w in zip(H[a], H[b], H[c], H[d])])
    ps.append(float(t["exceeds_both"]["p_value_one_sided"]["decimal_12dp"]))
ps = np.array(ps)
cold = [np.load(p)["filt_top"] for p in runs("cold")]
phi2 = [float(topk_jaccard(x, y, 10).mean()) for x, y in itertools.combinations(cold, 2)]
out = {"n_e1_seeds": len(H), "n_configs": int(len(ps)), "share_p_below_0.05": float((ps < 0.05).mean()) if len(ps) else None,
       "share_p_below_0.01": float((ps < 0.01).mean()) if len(ps) else None, "min_p": float(ps.min()) if len(ps) else None,
       "median_p": float(np.median(ps)) if len(ps) else None,
       "phi_O2_J@10": {"mean": float(np.mean(phi2)), "sd": float(np.std(phi2, ddof=1)), "n_pairs": len(phi2)} if len(phi2) > 1 else None}
json.dump(out, open(f"results/v2/{dn}__{mn}_calibration.json", "w"), indent=1); print(json.dumps(out))
# ---- seed-level permutation test (no independence assumption across items):
# runs of the two arms (e1 on O1, cold on O2) are exchangeable under the null that the update has no effect on the
# distribution of decisions; statistic = mean distance over cross-arm pairs minus mean over within-arm pairs.
E1 = runs("e1"); CO = runs("cold"); allr = E1 + CO; n1 = len(E1)
if n1 >= 2 and len(CO) >= 2:
    tops = [np.load(p)["filt_top"] for p in allr]; hits = [hits_vector(np.load(p)["ranks"]) for p in allr]
    n = len(allr); DJ = np.zeros((n, n)); DF = np.zeros((n, n))
    for i, j in itertools.combinations(range(n), 2):
        DJ[i, j] = DJ[j, i] = float(topk_jaccard(tops[i], tops[j], 10).mean()); DF[i, j] = DF[j, i] = float((hits[i] != hits[j]).mean())
    def stat(D, g):
        a = [i for i in range(n) if g[i]]; b = [i for i in range(n) if not g[i]]
        cross = np.mean([D[i, j] for i in a for j in b]); within = np.mean([D[i, j] for grp in (a, b) for i, j in itertools.combinations(grp, 2)])
        return cross - within
    obs = [True] * n1 + [False] * (n - n1); perm = {}
    for nm, D in (("J@10", DJ), ("flip_H10", DF)):
        t0 = stat(D, obs); ts = []
        for A in itertools.combinations(range(n), n1):
            g = [i in A for i in range(n)]; ts.append(stat(D, g))
        ts = np.array(ts); perm[nm] = {"observed": float(t0), "p_one_sided": float((ts >= t0 - 1e-15).mean()), "n_assignments": int(len(ts)),
                                       "min_attainable_p": float(1 / len(ts) * max(1, (ts >= ts.max() - 1e-15).sum()))}
    out["seed_permutation_test"] = perm
    json.dump(out, open(f"results/v2/{dn}__{mn}_calibration.json", "w"), indent=1); print(json.dumps(perm))
