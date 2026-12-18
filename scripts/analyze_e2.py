"""E2: ontology update O_train -> O_update. Compares update strategies on accuracy, faithfulness,
deductive uptake and decision churn relative to the deployed model theta1, against the E1 drift floor.

Strategies (runs/e2_<name>_s<seed>.pt): cold (standard retrain), warm, gdist (global distillation),
mdist (distillation masked to undetermined pairs), mdual (mdist with dual lambda), wmdist (warm + mdist).
Post-hoc: A = finite Rashomon selection over the cold pool; C = RIDI identity-utility frontier on cold.
"""
import sys, os, glob, json, numpy as np, torch
from collections import defaultdict
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from stet.data import GOData
from stet.models import MODELS
from stet.evaluate import known_sets
from stet.churn import topk_jaccard, hits_vector
from ridi_audit.selector import identity_utility_frontier, select_identity_control
from ridi_check.statistics import exact_conditional_test
torch.set_num_threads(4)
EPS, DELTA, K = float(os.environ.get("EPS", 0.05)), float(os.environ.get("DELTA", 0.05)), 10
data = GOData(); ent1 = known_sets(data.closure("train")); ent2 = known_sets(data.closure("upd"))
def load(p):
    return json.load(open(p.replace(".pt", ".json"))), np.load(p.replace(".pt", "_lists.npz"))
def model(p):
    ck = torch.load(p, weights_only=False); a = ck["args"]
    m = MODELS[a["model"]](data.n_classes, data.n_rel, a["dim"], margin=a.get("margin", 0.1), **({"reg": a["reg"]} if a.get("reg") is not None else {}))
    m.load_state_dict(ck["state"]); m.eval(); return m
T1, T1b = "runs/e1_elem_s0.pt", "runs/e1_elem_s1.pt"
j1, l1 = load(T1); _, l1b = load(T1b)
Q = l1["Q"]
# newly entailed pairs among deployment queries: decisions the update *requires*
new_pairs = [(int(q), d) for q in Q.tolist() for d in ent2.get(int(q), set()) - ent1.get(int(q), set())]
cand = torch.as_tensor(data.cand); pos = {int(c): i for i, c in enumerate(data.cand)}
@torch.no_grad()
def deductive_uptake(m):
    """Share of newly entailed (C, D) pairs whose D is in the raw top-10 of C (higher = update absorbed)."""
    by = defaultdict(list)
    for q, d in new_pairs: by[q].append(d)
    qs = sorted(by); hit = []
    for s in range(0, len(qs), 512):
        S = m.score_matrix(torch.as_tensor(qs[s:s+512]), cand)
        for i, q in enumerate(qs[s:s+512]):
            row = S[i]; row[pos[q]] = float("inf") if q in pos else row[0]
            top = set(data.cand[torch.topk(-row, K).indices.numpy()].tolist())
            hit += [d in top for d in by[q]]
    return float(np.mean(hit)), len(hit)
def churn_row(lists):
    jac = topk_jaccard(l1["filt_top"], lists["filt_top"], K)
    return float(jac.mean()), jac
floor = float(np.mean([json.load(open("results/e1_elem_summary.json"))["pairwise"]["jaccard_filt@10"]["mean"]]))
groups = defaultdict(list)
for p in sorted(glob.glob("runs/e2_*_s*.pt")):
    groups[os.path.basename(p).split("_s")[0][3:]].append(p)
ref = groups["cold"][0]; jr, _ = load(ref)
rows = {}
for g, ps in groups.items():
    recs = []
    for p in ps:
        j, l = load(p); c, jac = churn_row(l); up, n_up = deductive_uptake(model(p))
        recs.append({"run": p, "test_MRR": j["test"]["MRR"], "test_H10": j["test"]["H10"], "valid_MRR": j["valid"]["MRR"],
                     "deductive_MRR": j["deductive"]["MRR"], "onto_loss": j["onto_loss_final"], "churn_J@10_vs_theta1": c,
                     "deductive_uptake@10": up, "hits": hits_vector(l["ranks"]).tolist(), "jac": jac.tolist()})
    rows[g] = recs
# ridi-check exact conditional test on Hits@10 correctness changes: theta1 vs strategy, against re-run floors
h1, h1b = hits_vector(l1["ranks"]), hits_vector(l1b["ranks"])
summary = {"eps": EPS, "delta": DELTA, "K": K, "floor_J@10_seed_pairs_E1": floor, "n_new_entailed_pairs": len(new_pairs),
           "reference_cold_run": ref, "strategies": {}}
for g, recs in rows.items():
    agg = {k: float(np.mean([r[k] for r in recs])) for k in ("test_MRR", "test_H10", "valid_MRR", "deductive_MRR", "onto_loss", "churn_J@10_vs_theta1", "deductive_uptake@10")}
    agg["n_runs"] = len(recs); agg["churn_excess_over_floor"] = agg["churn_J@10_vs_theta1"] - floor
    if len(recs) >= 2:
        h2, h2b = np.array(recs[0]["hits"]), np.array(recs[1]["hits"])
        trip = [(int(a != b), int(a != c), int(b != d)) for a, b, c, d in zip(h1, h2, h1b, h2b)]
        t = exact_conditional_test(trip)
        agg["exact_test"] = {k: t.get(k) for k in t if k in ("status", "p_value", "change_only", "floor_only", "verdict", "result", "interpretation")} or t
    agg["feasible_eps_delta"] = bool(agg["valid_MRR"] >= (1 - EPS) * jr["valid"]["MRR"] and agg["deductive_MRR"] >= (1 - DELTA) * jr["deductive"]["MRR"])
    summary["strategies"][g] = agg
# A: finite Rashomon selection over all trained O_update candidates (label-free churn, validation-only constraint)
pool = [r for g, recs in rows.items() for r in recs]
feas = [r for r in pool if r["valid_MRR"] >= (1 - EPS) * jr["valid"]["MRR"] and r["deductive_MRR"] >= (1 - DELTA) * jr["deductive"]["MRR"]]
cold_feas = [r for r in rows["cold"] if r in feas]
def pick(c): return min(c, key=lambda r: r["churn_J@10_vs_theta1"]) if c else None
for name, c in (("A_select_cold_pool", cold_feas), ("A_select_all_strategies", feas)):
    b = pick(c)
    if b: summary["strategies"][name] = {k: b[k] for k in ("run", "test_MRR", "test_H10", "valid_MRR", "deductive_MRR", "churn_J@10_vs_theta1", "deductive_uptake@10")} | {"pool_size": len(c)}
summary["cold_pool_churn_mean_sd"] = [float(np.mean([r["churn_J@10_vs_theta1"] for r in rows["cold"]])), float(np.std([r["churn_J@10_vs_theta1"] for r in rows["cold"]]))]
# C: RIDI identity-utility frontier, per query, on the inductive (filtered) candidate list of the reference cold model
m1, m2 = model(T1), model(ref)
test = data.test[~data.test_entailed]; by_q = defaultdict(list)
for a, b in test.tolist(): by_q[a].append(b)
for eta in (0.0005, 0.002, 0.01):
    hits, jac = [], []
    with torch.no_grad():
        for s in range(0, len(Q), 256):
            qs = torch.as_tensor(Q[s:s+256]); S1, S2 = m1.score_matrix(qs, cand), m2.score_matrix(qs, cand)
            for i, q in enumerate(Q[s:s+256].tolist()):
                keep = np.ones(len(cand), bool); kn = [pos[x] for x in ent1.get(q, ()) if x in pos]
                keep[kn] = False
                if q in pos: keep[pos[q]] = False
                ids = data.cand[keep].astype(str); r0, r1 = -S1[i].numpy()[keep], -S2[i].numpy()[keep]
                fr = identity_utility_frontier(ids, r0, r1, K); sel = select_identity_control(fr, eta)
                chosen = set(int(ids[x]) for x in sel["selected"]) if "selected" in sel else None
                if chosen is None:
                    idx = np.concatenate((fr.baseline_order[:K - sel["j_eta"]], fr.outsider_order[:sel["j_eta"]])); chosen = set(int(ids[x]) for x in idx)
                base = set(l1["filt_top"][s + i, :K].tolist())
                jac.append(1 - len(base & chosen) / len(base | chosen)); hits += [b in chosen for b in by_q[q]]
    summary["strategies"][f"C_frontier_eta{eta}"] = {"test_H10": float(np.mean(hits)), "churn_J@10_vs_theta1": float(np.mean(jac)), "base": ref}
summary["theta1"] = {"test_MRR": j1["test"]["MRR"], "test_H10": j1["test"]["H10"], "valid_MRR": j1["valid"]["MRR"], "deductive_MRR": j1["deductive"]["MRR"],
                     "deductive_uptake@10": deductive_uptake(m1)[0]}
json.dump(summary, open("results/e2_summary.json", "w"), indent=1)
print(json.dumps(summary, indent=1))
