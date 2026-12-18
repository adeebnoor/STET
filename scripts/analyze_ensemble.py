"""Ensembling as drift reduction. For one (dataset, model) dir with e1 seeds 0-9 and cold seeds:
floor(M) = J@10 between disjoint M-ensembles of re-runs on O1 (seeds 0..4 vs 5..9);
update churn(M) = J@10 between the O1 M-ensemble (seeds 0..M-1) and the O2 M-ensemble (cold seeds);
accuracy (H@10) and uptake of new entailments for each; and C+ on top of the M=5 ensembles.
Ensemble utility = mean percentile rank of -score over filtered candidates (as in ridi-audit)."""
import sys, os, glob, json, re, numpy as np, torch
from collections import defaultdict
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from stet.data import GOData
from stet.models import MODELS
from stet.evaluate import known_sets
from ridi_audit.selector import identity_utility_frontier, select_identity_control
torch.set_num_threads(int(os.environ.get("THREADS", 2))); K = 10; MS = (1, 2, 3, 5); ETAS = (0.0005, 0.002, 0.01)
D_ = sys.argv[1].rstrip("/"); dn, mn = D_.split("/")[-2:]
data = GOData(f"data/{dn}.npz"); ent1 = known_sets(data.closure("train")); ent2 = known_sets(data.closure("upd"))
def model(p):
    ck = torch.load(p, weights_only=False); a = ck["args"]
    kw = {"margin": a.get("margin", 0.1)} | ({"reg": a["reg"]} if a.get("reg") is not None else {})
    m = MODELS[a["model"]](data.n_classes, data.n_rel, a["dim"], **kw); m.load_state_dict(ck["state"]); m.eval(); return m
A = [model(f"{D_}/e1_s{s}.pt") for s in range(5)]; B = [model(f"{D_}/e1_s{s}.pt") for s in range(5, 10)]
C = [model(p) for p in sorted(glob.glob(f"{D_}/cold_s*.pt"))[:5]]
Q = np.load(f"{D_}/e1_s0_lists.npz")["Q"]; test = data.test[~data.test_entailed]; by_q = defaultdict(list)
for a, b in test.tolist(): by_q[a].append(b)
cand = torch.as_tensor(data.cand); pos = {int(c): i for i, c in enumerate(data.cand)}
acc = defaultdict(float); cnt = defaultdict(float)
def topset(u, ids): return set(ids[torch.topk(u, K).indices.numpy()].tolist())
with torch.no_grad():
    for s in range(0, len(Q), 64):
        qs = torch.as_tensor(Q[s:s+64])
        P = {g: [(-m.score_matrix(qs, cand)).argsort(1).argsort(1).float() / len(cand) for m in grp] for g, grp in (("A", A), ("B", B), ("C", C))}
        for i, q in enumerate(Q[s:s+64].tolist()):
            keep = torch.ones(len(cand), dtype=torch.bool); keep[[pos[x] for x in ent1.get(q, ()) if x in pos]] = False
            if q in pos: keep[pos[q]] = False
            ids = data.cand[keep.numpy()]; new = ent2.get(q, set()) - ent1.get(q, set()); tq = by_q[q]
            for M in MS:
                u = {g: torch.stack([p[i] for p in P[g][:M]]).mean(0)[keep] for g in P}
                T = {g: topset(u[g], ids) for g in u}
                acc[f"floor_J@10_M{M}"] += 1 - len(T["A"] & T["B"]) / len(T["A"] | T["B"])
                acc[f"update_J@10_M{M}"] += 1 - len(T["A"] & T["C"]) / len(T["A"] | T["C"])
                for g in ("A", "C"):
                    acc[f"H10_{g}_M{M}"] += sum(b in T[g] for b in tq); acc[f"up_{g}_M{M}"] += len(new & T[g])
                if M == 5:
                    fr = identity_utility_frontier(ids.astype(str), u["A"].numpy(), u["C"].numpy(), K)
                    F = [x for x in T["C"] if x in new]
                    for eta in ETAS:
                        jj = select_identity_control(fr, eta)["j_eta"]
                        ch = [int(ids[x]) for x in np.concatenate((fr.baseline_order[:K - jj], fr.outsider_order[:jj]))]
                        S = set(F) | set([x for x in ch if x not in F][:K - len(F)])
                        acc[f"Cplus{eta:g}_J@10"] += 1 - len(T["A"] & S) / len(T["A"] | S); acc[f"Cplus{eta:g}_H10"] += sum(b in S for b in tq); acc[f"Cplus{eta:g}_up"] += len(new & S)
            cnt["q"] += 1; cnt["t"] += len(tq); cnt["n"] += len(new)
out = {}
for k, v in acc.items():
    den = cnt["t"] if "H10" in k else (cnt["n"] if (k.startswith("up_") or k.endswith("_up")) else cnt["q"]); out[k] = v / max(den, 1)
out["n_queries"], out["n_test"], out["n_new"] = cnt["q"], cnt["t"], cnt["n"]
os.makedirs("results/v2", exist_ok=True); json.dump(out, open(f"results/v2/{dn}__{mn}_ensemble.json", "w"), indent=1); print(json.dumps(out, indent=1))
