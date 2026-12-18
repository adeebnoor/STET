"""Locality of update churn (rel-B): is churn larger for queries whose superclass neighbourhood touches a changed axiom?"""
import numpy as np, sys, glob, json, itertools
sys.path.insert(0, "src"); from stet.churn import topk_jaccard
D = sys.argv[1]; data = sys.argv[2]
d = np.load(data, allow_pickle=True)
cols = {"gci0": [0, 1], "gci1": [0, 1, 2], "gci2": [0, 2], "gci3": [1, 2], "gci0_bot": [0], "gci1_bot": [0, 1]}
V = json.load(open(data.replace(".npz", "_vocab.json")))["classes"]; aux = np.array([c.startswith("http://ridinesy/aux#") for c in V])
def canon(r, c):  # auxiliary class ids are release-specific names; compare rows with them masked
    return tuple(-1 if (i in c and aux[x]) else x for i, x in enumerate(r))
T = set()
for k, c in cols.items():
    a = {canon(r, c) for r in d["train_" + k].reshape(len(d["train_" + k]), -1).tolist()} if len(d["train_" + k]) else set()
    b = {canon(r, c) for r in d["upd_" + k].reshape(len(d["upd_" + k]), -1).tolist()} if len(d["upd_" + k]) else set()
    for r in a ^ b: T.update(r[i] for i in c if r[i] >= 0)
anc = {}
for C, Dd in np.concatenate([d["clos_train"], d["clos_upd"]]).tolist(): anc.setdefault(C, set()).add(Dd)
L = lambda p: np.load(p)
e1 = sorted(glob.glob(f"{D}/e1_s*_lists.npz")); cold = sorted(glob.glob(f"{D}/cold_s*_lists.npz"))
base = L(e1[0]); Q = base["Q"]
touch = np.array([(int(q) in T) or bool(anc.get(int(q), set()) & T) for q in Q])
def jq(a, b): return topk_jaccard(L(a)["filt_top"], L(b)["filt_top"], 10)
fl = np.mean([jq(e1[0], x) for x in e1[1:]], 0); co = np.mean([jq(e1[0], x) for x in cold], 0)
out = {"n_touched_classes": len(T), "n_queries": int(len(Q)), "share_queries_touched": float(touch.mean())}
for nm, m in (("touched", touch), ("untouched", ~touch)):
    out[nm] = {"n": int(m.sum()), "floor_J10": float(fl[m].mean()), "cold_J10": float(co[m].mean()), "excess": float(co[m].mean() - fl[m].mean())}
rs = np.random.RandomState(0); ex = co - fl; obs = ex[touch].mean() - ex[~touch].mean(); perm = []
for _ in range(10000): p = rs.permutation(touch); perm.append(ex[p].mean() - ex[~p].mean())
out["diff_excess_touched_minus_untouched"] = float(obs); out["perm_p_two_sided"] = float((np.abs(perm) >= abs(obs)).mean())
print(json.dumps(out)); json.dump(out, open(f"results/v2/{D.split('/')[-2]}__{D.split('/')[-1]}_locality.json", "w"), indent=1)
