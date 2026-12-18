"""Train an EL embedding on O_train or O_update, optionally warm-started and/or with decision-level distillation.

Distillation (churn control) term, on label-free deployment queries Q (test subclasses):
  KL( softmax(-s_teacher/τ) || softmax(-s_student/τ) ) over teacher-top-50 ∪ 50 random candidates.
  --mask undet  drops candidates whose subsumption is entailed by the *updated* ontology
                (deductive decisions are left to L_ontology; only undetermined ones are anchored).
  --lam-mode dual  adapts λ so that the ontology loss stays within (1+eps) of a reference value
                   (an ε-constraint / Lagrangian approximation of the lexicographic problem).
"""
import argparse, json, time, sys, os, numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from stet.data import GOData
from stet.models import MODELS, smooth_scores
from stet.evaluate import rank_eval, known_sets

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="elem"); ap.add_argument("--onto", default="train")
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--dim", type=int, default=100)
ap.add_argument("--epochs", type=int, default=200); ap.add_argument("--lr", type=float, default=1e-2)
ap.add_argument("--bs", type=int, default=4096); ap.add_argument("--init", default=None)
ap.add_argument("--teacher", default=None); ap.add_argument("--lam", type=float, default=0.0)
ap.add_argument("--mask", default="all", choices=["all", "undet"]); ap.add_argument("--tau", type=float, default=0.1)
ap.add_argument("--lam-mode", default="fixed", choices=["fixed", "dual"]); ap.add_argument("--onto-ref", type=float, default=None)
ap.add_argument("--eps", type=float, default=0.05); ap.add_argument("--out", required=True)
ap.add_argument("--threads", type=int, default=1); ap.add_argument("--data", default="data/go_split.npz"); ap.add_argument("--prox", type=float, default=0.0)
ap.add_argument("--margin", type=float, default=0.1); ap.add_argument("--reg", type=float, default=None); ap.add_argument("--neg0", type=float, default=1.0)
ap.add_argument("--negfilter", action="store_true"); ap.add_argument("--drop", type=int, default=0); ap.add_argument("--drop-seed", type=int, default=0)
a = ap.parse_args()
torch.manual_seed(a.seed); np.random.seed(a.seed); torch.set_num_threads(a.threads)
data = GOData(a.data)
G = data.gcis(a.onto)
if a.drop > 0:  # null perturbation: remove `drop` normalised axioms chosen uniformly over all GCI types (own RNG, so model seed is untouched)
    ks = [k for k in G if len(G[k])]; off = np.cumsum([0] + [len(G[k]) for k in ks])
    pick = np.random.RandomState(10_000 + a.drop_seed).choice(off[-1], a.drop, replace=False)
    for i, k in enumerate(ks):
        loc = pick[(pick >= off[i]) & (pick < off[i + 1])] - off[i]; keep = np.ones(len(G[k]), bool); keep[loc] = False; G[k] = G[k][torch.as_tensor(keep)]
    print(json.dumps({"dropped": int(a.drop), "sizes": {k: len(v) for k, v in G.items()}}), flush=True)
if a.negfilter:  # DELE-style: GCI0 negatives entailed by the training closure are excluded from the loss
    NCn = data.n_classes; _c = data.closure(a.onto).astype(np.int64); ENTneg = torch.as_tensor(np.unique(_c[:, 0] * NCn + _c[:, 1]))
kw = {"margin": a.margin} | ({"reg": a.reg} if a.reg is not None else {})
model = MODELS[a.model](data.n_classes, data.n_rel, a.dim, **kw)
if a.init:
    model.load_state_dict(torch.load(a.init)["state"])
    if a.onto == "upd":  # auxiliary classes of O2 that O1 lacks: start from an O1 auxiliary class with the same definition
        _z = np.load(a.data); _V = json.load(open(a.data.replace(".npz", "_vocab.json")))["classes"]
        def _used(pre):
            u = set()
            for k, cols in (("gci0", (0, 1)), ("gci1", (0, 1, 2)), ("gci2", (0, 2)), ("gci3", (1, 2)), ("gci1_bot", (0, 1))):
                A = _z[pre + k]
                if len(A): u.update(np.unique(A[:, list(cols)]).tolist())
            return u
        u1, u2 = _used("train_"), _used("upd_"); AUX = "http://ridinesy/aux#"
        donor = {}
        for i in sorted(u1):
            if _V[i].startswith(AUX): donor.setdefault(_V[i][len(AUX):].split("_")[0], i)
        pairs = [(i, donor[_V[i][len(AUX):].split("_")[0]]) for i in sorted(u2 - u1)
                 if _V[i].startswith(AUX) and _V[i][len(AUX):].split("_")[0] in donor]
        if pairs:
            dst = torch.tensor([x for x, _ in pairs]); src = torch.tensor([y for _, y in pairs]); sd = model.state_dict()
            for k, v in sd.items():
                if v.dim() >= 1 and v.shape[0] == data.n_classes: v[dst] = v[src]
            model.load_state_dict(sd)
        print(json.dumps({"aux_new_in_O2": len([i for i in u2 - u1 if _V[i].startswith(AUX)]), "aux_copied": len(pairs)}), flush=True)
opt = torch.optim.Adam(model.parameters(), lr=a.lr)
P0 = [p.detach().clone() for p in model.parameters()] if a.prox > 0 else None  # parameter-proximity baseline (gauge-blind)
cand_t = torch.as_tensor(data.cand)
if a.teacher:
    tch = torch.load(a.teacher, weights_only=False)
    ta = tch["args"]; teacher = MODELS[ta["model"]](data.n_classes, data.n_rel, ta["dim"], margin=ta.get("margin", 0.1), **({"reg": ta["reg"]} if ta.get("reg") is not None else {})); teacher.load_state_dict(tch["state"]); teacher.eval()
    ttop = np.load(a.teacher.replace(".pt", "_lists.npz")); Qd = ttop["Q"]
    tq = {int(q): i for i, q in enumerate(ttop["Q"])}
    NC = data.n_classes; cu = data.closure("upd").astype(np.int64); ENT = np.unique(cu[:, 0] * NC + cu[:, 1])
n = {k: len(v) for k, v in G.items()}
nb = max(1, max(n.values()) // a.bs)
lam = a.lam; log = []
t0 = time.time()
for ep in range(a.epochs):
    perms = {k: torch.randperm(n[k]) for k in G if n[k]}
    tot_onto = 0.0; tot_d = 0.0
    for b in range(nb):
        L = 0.0
        for k, v in G.items():
            if not n[k]: continue
            idx = perms[k][b * n[k] // nb:(b + 1) * n[k] // nb]; x = v[idx]
            if k == "gci0":
                L = L + model.gci0(x[:, 0], x[:, 1]).mean()
                neg = cand_t[torch.randint(len(cand_t), (len(x),))]
                if model.gci0_neg is not None and a.neg0 > 0:
                    ln = model.gci0_neg(x[:, 0], neg)
                    if a.negfilter: ln = ln * (~torch.isin(x[:, 0].long() * NCn + neg.long(), ENTneg)).float()
                    L = L + a.neg0 * ln.mean()
            elif k == "gci1": L = L + model.gci1(x[:, 0], x[:, 1], x[:, 2]).mean()
            elif k == "gci2":
                L = L + model.gci2(x[:, 0], x[:, 1], x[:, 2]).mean()
                neg = cand_t[torch.randint(len(cand_t), (len(x),))]
                L = L + model.gci2(x[:, 0], x[:, 1], neg, neg=True).mean()
            elif k == "gci3": L = L + model.gci3(x[:, 0], x[:, 1], x[:, 2]).mean()
            elif k == "gci1_bot": L = L + model.bot1(x[:, 0], x[:, 1]).mean()
        if hasattr(model, "extra_reg"): L = L + model.extra_reg()
        if P0 is not None: L = L + a.prox * sum(((p - q) ** 2).mean() for p, q in zip(model.parameters(), P0))
        tot_onto += float(L.detach())
        if a.teacher and lam > 0:
            qi = np.random.randint(len(Qd), size=128); qs = Qd[qi]
            ds = np.concatenate([ttop["raw_top"][qi, :50], data.cand[np.random.randint(len(data.cand), size=(128, 50))]], 1)
            Cq = np.repeat(qs[:, None], ds.shape[1], 1)
            mk = np.ones(ds.shape, bool) if a.mask == "all" else ~np.isin(Cq.astype(np.int64) * NC + ds, ENT)
            C = torch.as_tensor(Cq.astype(np.int64)); D = torch.as_tensor(ds.astype(np.int64)); M = torch.as_tensor(mk)
            with torch.no_grad(): st = smooth_scores(teacher, C, D)
            ss = smooth_scores(model, C, D)
            ninf = torch.finfo(ss.dtype).min
            lt = torch.where(M, -st / a.tau, torch.full_like(st, ninf)).log_softmax(-1)
            ls = torch.where(M, -ss / a.tau, torch.full_like(ss, ninf)).log_softmax(-1)
            Ld = (lt.exp() * (lt - ls)).masked_fill(~M, 0).sum(-1).mean()
            tot_d += float(Ld); L = L + lam * Ld
        opt.zero_grad(); L.backward(); opt.step()
    onto = tot_onto / nb
    if a.lam_mode == "dual" and a.teacher and a.onto_ref is not None:
        lam = lam * (0.7 if onto > (1 + a.eps) * a.onto_ref else 1.2); lam = float(np.clip(lam, 1e-3, 100))
    log.append({"ep": ep, "onto": onto, "distill": tot_d / nb, "lam": lam})
    if ep % 25 == 0 or ep == a.epochs - 1:
        print(json.dumps(log[-1]), f"{time.time()-t0:.0f}s", flush=True)
known = known_sets(data.closure("train"))
mt, lists = rank_eval(model, data, data.test[~data.test_entailed], known)
mv, _ = rank_eval(model, data, data.valid, known, K_save=10)
# deductive faithfulness: rank entailed (training-closure) superclasses, unfiltered, on a fixed sample
rs = np.random.RandomState(123); clos = data.closure(a.onto); samp = clos[rs.choice(len(clos), 2000, replace=False)]
md, _ = rank_eval(model, data, samp, {}, K_save=10)
res = {"args": vars(a), "test": mt, "valid": mv, "deductive": md, "onto_loss_final": log[-1]["onto"], "time_s": time.time() - t0}
torch.save({"args": vars(a), "state": model.state_dict()}, a.out)
np.savez_compressed(a.out.replace(".pt", "_lists.npz"), **lists)
json.dump(res | {"log": log}, open(a.out.replace(".pt", ".json"), "w"))
print(json.dumps({k: res[k] for k in ("test", "valid", "deductive", "onto_loss_final", "time_s")}))
