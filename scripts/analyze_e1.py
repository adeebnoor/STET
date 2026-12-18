"""E1: Rashomon drift on a fixed ontology (seed-to-seed decision churn), gauge sanity check."""
import sys, os, glob, json, itertools, copy, numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from stet.data import GOData
from stet.models import MODELS
from stet.evaluate import rank_eval, known_sets
from stet.churn import topk_jaccard, split_churn, hits_vector, procrustes_residual
torch.set_num_threads(4)
prefix = sys.argv[1] if len(sys.argv) > 1 else "runs/e1_elem_s"
paths = sorted(glob.glob(prefix + "*.pt"), key=lambda p: int(p.split("_s")[-1][:-3]))
data = GOData(); ent = known_sets(data.closure("train"))
J = [json.load(open(p.replace(".pt", ".json"))) for p in paths]
L = [np.load(p.replace(".pt", "_lists.npz")) for p in paths]
Q = L[0]["Q"]
def ms(x): return {"mean": float(np.mean(x)), "sd": float(np.std(x, ddof=1)) if len(x) > 1 else 0.0}
out = {"n_models": len(paths), "runs": paths}
for part in ("test", "valid", "deductive"):
    out[part] = {m: ms([j[part][m] for j in J]) for m in ("MRR", "H10", "H100")}
out["onto_loss"] = ms([j["onto_loss_final"] for j in J])
pairs = list(itertools.combinations(range(len(paths)), 2))
res = {f"jaccard_filt@{K}": [] for K in (1, 10, 100)}
res |= {"any_change_top10": [], "turnover_entailed@10": [], "turnover_undet@10": [], "share_slots_entailed@10": [],
        "hit10_flip_rate": [], "abs_delta_H10": [], "param_rel_dist_raw": [], "param_rel_dist_aligned": []}
cent = []
for p in paths:
    ck = torch.load(p, weights_only=False); cent.append(ck["state"]["c.weight"].numpy()[data.cand])
for i, j in pairs:
    A, B = L[i], L[j]
    for K in (1, 10, 100): res[f"jaccard_filt@{K}"].append(float(topk_jaccard(A["filt_top"], B["filt_top"], K).mean()))
    res["any_change_top10"].append(float((topk_jaccard(A["filt_top"], B["filt_top"], 10) > 0).mean()))
    (en, ed), (un, ud) = split_churn(A["raw_top"], B["raw_top"], 10, Q, ent)
    res["turnover_entailed@10"].append(ed / max(en, 1)); res["turnover_undet@10"].append(ud / max(un, 1))
    res["share_slots_entailed@10"].append(en / (en + un))
    ha, hb = hits_vector(A["ranks"]), hits_vector(B["ranks"])
    res["hit10_flip_rate"].append(float((ha != hb).mean())); res["abs_delta_H10"].append(float(abs(ha.mean() - hb.mean())))
    r, al = procrustes_residual(cent[i], cent[j]); res["param_rel_dist_raw"].append(r); res["param_rel_dist_aligned"].append(al)
out["pairwise"] = {k: ms(v) for k, v in res.items()}
# Gauge sanity check: apply a random rotation+translation to model 0 (centres and relation translations)
ck = torch.load(paths[0], weights_only=False); a = ck["args"]
m = MODELS[a["model"]](data.n_classes, data.n_rel, a["dim"], margin=a.get("margin", 0.1), reg=a.get("reg") or 1.0); m.load_state_dict(ck["state"])
g = copy.deepcopy(m)
R, _ = np.linalg.qr(np.random.RandomState(7).randn(a["dim"], a["dim"])); R = torch.as_tensor(R, dtype=torch.float32)
tvec = torch.randn(a["dim"]) * 0.5
with torch.no_grad():
    g.c.weight.copy_(m.c.weight @ R + tvec); g.t.weight.copy_(m.t.weight @ R)
_, lg = rank_eval(g, data, data.test[~data.test_entailed], ent)
_, l0 = rank_eval(m, data, data.test[~data.test_entailed], ent)
out["gauge_check"] = {"jaccard_filt@10_rotated_vs_original": float(topk_jaccard(l0["filt_top"], lg["filt_top"], 10).mean()),
                      "param_rel_dist_raw": procrustes_residual(g.c.weight.detach().numpy()[data.cand], m.c.weight.detach().numpy()[data.cand])[0],
                      "note": "ELEm scores depend only on distances and radii, so a rotation+translation is a gauge: decisions must be identical (up to float error)."}
os.makedirs("results", exist_ok=True)
tag = os.path.basename(prefix).rstrip("_s")
json.dump(out, open(f"results/{tag}_summary.json", "w"), indent=1)
print(json.dumps(out, indent=1))
