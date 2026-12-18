"""E2 supplement: (1) ridi-check exact conditional test numbers per strategy; (2) the frontier (C) with
deductive uptake, and a deductive-first variant C+ that forces in every newly entailed candidate that the
updated model itself places in its top-K (the method can then never resist a required change)."""
import sys, os, glob, json, numpy as np, torch
from collections import defaultdict
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from stet.data import GOData
from stet.models import MODELS
from stet.evaluate import known_sets
from stet.churn import hits_vector
from ridi_audit.selector import identity_utility_frontier, select_identity_control
from ridi_check.statistics import exact_conditional_test
torch.set_num_threads(4); K = 10
data = GOData(); ent1 = known_sets(data.closure("train")); ent2 = known_sets(data.closure("upd"))
L = lambda p: np.load(p.replace(".pt", "_lists.npz"))
l1, l1b = L("runs/e1_elem_s0.pt"), L("runs/e1_elem_s1.pt"); Q = l1["Q"]
h1, h1b = hits_vector(l1["ranks"]), hits_vector(l1b["ranks"])
out = {"exact_test_hits10": {}}
groups = defaultdict(list)
for p in sorted(glob.glob("runs/e2_*_s*.pt")): groups[os.path.basename(p).split("_s")[0][3:]].append(p)
for g, ps in groups.items():
    h2, h2b = hits_vector(L(ps[0])["ranks"]), hits_vector(L(ps[1])["ranks"])
    t = exact_conditional_test([(int(a != b), int(a != c), int(b != d)) for a, b, c, d in zip(h1, h2, h1b, h2b)])
    out["exact_test_hits10"][g] = {"n": t["n_items"], "between_version_changes": t["change_count"], "rerun_theta1": t["current_rerun_count"],
                                   "rerun_theta2": t["proposed_rerun_count"], "p_exceeds_both": t["exceeds_both"]["p_value_one_sided"],
                                   "effect": t["exceeds_both"]["effect_change_minus_larger_rerun_rate"]}
def model(p):
    ck = torch.load(p, weights_only=False); a = ck["args"]
    m = MODELS[a["model"]](data.n_classes, data.n_rel, a["dim"], margin=a.get("margin", 0.1), reg=a.get("reg") or 1.0)
    m.load_state_dict(ck["state"]); m.eval(); return m
cand = torch.as_tensor(data.cand); pos = {int(c): i for i, c in enumerate(data.cand)}
test = data.test[~data.test_entailed]; by_q = defaultdict(list)
for a, b in test.tolist(): by_q[a].append(b)
m1 = model("runs/e1_elem_s0.pt")
for base in ("runs/e2_cold_s100.pt", "runs/e2_warm_s200.pt"):
    m2 = model(base); l2 = L(base)
    res = defaultdict(lambda: {"hits": [], "jac": [], "up_n": 0, "up_hit": 0})
    with torch.no_grad():
        for s in range(0, len(Q), 256):
            qs = torch.as_tensor(Q[s:s+256]); S1, S2 = m1.score_matrix(qs, cand), m2.score_matrix(qs, cand)
            for i, q in enumerate(Q[s:s+256].tolist()):
                keep = np.ones(len(cand), bool); keep[[pos[x] for x in ent1.get(q, ()) if x in pos]] = False
                if q in pos: keep[pos[q]] = False
                ids = data.cand[keep]; r0, r1 = -S1[i].numpy()[keep], -S2[i].numpy()[keep]
                new = ent2.get(q, set()) - ent1.get(q, set())
                base1 = set(l1["filt_top"][s + i, :K].tolist()); own2 = l2["filt_top"][s + i, :K].tolist()
                fr = identity_utility_frontier(ids.astype(str), r0, r1, K)
                variants = {"theta2_unconstrained": set(own2)}
                for eta in (0.0005, 0.002, 0.01):
                    sel = select_identity_control(fr, eta); j = sel["j_eta"]
                    chosen = [int(ids[x]) for x in np.concatenate((fr.baseline_order[:K - j], fr.outsider_order[:j]))]
                    variants[f"C_eta{eta}"] = set(chosen)
                    forced = [d for d in own2 if d in new]  # required changes the updated model itself makes
                    keepc = [d for d in chosen if d not in forced]
                    variants[f"Cplus_eta{eta}"] = set(forced) | set(keepc[:K - len(forced)])
                for name, S in variants.items():
                    r = res[name]; r["jac"].append(1 - len(base1 & S) / len(base1 | S)); r["hits"] += [b in S for b in by_q[q]]
                    r["up_n"] += len(new); r["up_hit"] += len(new & S)
    out[base] = {n: {"test_H10_filtered": float(np.mean(r["hits"])), "churn_J@10_vs_theta1": float(np.mean(r["jac"])),
                     "deductive_uptake@10": r["up_hit"] / max(r["up_n"], 1)} for n, r in res.items()}
out["theta1_test_H10_filtered"] = float(np.mean(h1))
json.dump(out, open("results/e2_extra.json", "w"), indent=1)
print(json.dumps(out, indent=1))
