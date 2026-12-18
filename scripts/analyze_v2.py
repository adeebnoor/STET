"""v2 analysis for one (dataset, model) directory: runs2/<data>/<model>/.

Outputs results/v2/<data>__<model>.json and a per-query npz used for the pooled bootstrap.

E1  : drift floor among e1 seeds (fixed ontology), gauge check, Theorem 2 orbit test.
E2  : update strategies vs theta1 = e1_s0 (cold, warm, prox, distillation arms if present).
Post: plain frontier C, deductive-first C+ (Theorem 4) and a score-averaging ensemble, on every cold and warm run.
"""
import sys, os, glob, json, itertools, re, numpy as np, torch
from collections import defaultdict
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from stet.data import GOData
from stet.models import MODELS, ELEm
from stet.evaluate import rank_eval, known_sets
from stet.churn import topk_jaccard, split_churn, hits_vector, procrustes_residual
from ridi_audit.selector import identity_utility_frontier, select_identity_control, deterministic_percentiles, stable_order
from ridi_check.statistics import exact_conditional_test
torch.set_num_threads(int(os.environ.get("THREADS", 2)))
K = 10; ETAS = (0.0005, 0.002, 0.01, 0.05)
D_ = sys.argv[1].rstrip("/"); data_name, model_name = D_.split("/")[-2:]
if os.path.exists(f"results/v2/{data_name}__{model_name}.json") and not os.environ.get("FORCE"):
    print("exists; set FORCE=1 to redo"); sys.exit(0)
_lock = f"results/v2/{data_name}__{model_name}.lock"
if os.path.exists(_lock) and not os.environ.get("FORCE"):
    print("locked (running elsewhere)"); sys.exit(0)
open(_lock, "w").write(str(os.getpid()))
import atexit; atexit.register(lambda: os.path.exists(_lock) and os.remove(_lock))
data = GOData(f"data/{data_name}.npz"); ent1 = known_sets(data.closure("train")); ent2 = known_sets(data.closure("upd"))
def seed_of(p): return int(re.search(r"_s(\d+)\.pt$", p).group(1))
def arm_of(p): return os.path.basename(p).rsplit("_s", 1)[0]
runs = defaultdict(list)
for p in sorted(glob.glob(f"{D_}/*_s*.pt"), key=seed_of):
    if os.path.exists(p.replace(".pt", ".json")): runs[arm_of(p)].append(p)
J = lambda p: json.load(open(p.replace(".pt", ".json"))); Lz = lambda p: np.load(p.replace(".pt", "_lists.npz"))
def model(p):
    ck = torch.load(p, weights_only=False); a = ck["args"]
    kw = {"margin": a.get("margin", 0.1)} | ({"reg": a["reg"]} if a.get("reg") is not None else {})
    m = MODELS[a["model"]](data.n_classes, data.n_rel, a["dim"], **kw); m.load_state_dict(ck["state"]); m.eval(); return m
def ms(x): x = np.asarray(x, float); return {"mean": float(x.mean()), "sd": float(x.std(ddof=1)) if len(x) > 1 else 0.0, "n": int(len(x))}
out = {"data": data_name, "model": model_name, "n_candidates": int(len(data.cand)), "arms": {k: len(v) for k, v in runs.items()}}
e1 = runs["e1"]; L1 = [Lz(p) for p in e1]; Q = L1[0]["Q"]; qidx = {int(q): i for i, q in enumerate(Q)}
out["e1_quality"] = {part: {m: ms([J(p)[part][m] for p in e1]) for m in ("MRR", "H10", "H100")} for part in ("test", "valid", "deductive")}
# ---------- E1 drift floor
pw = defaultdict(list)
for i, j in itertools.combinations(range(len(e1)), 2):
    A, B = L1[i], L1[j]
    for k in (1, 10, 100): pw[f"J@{k}"].append(topk_jaccard(A["filt_top"], B["filt_top"], k).mean())
    pw["any_change@10"].append((topk_jaccard(A["filt_top"], B["filt_top"], 10) > 0).mean())
    (en, ed), (un, ud) = split_churn(A["raw_top"], B["raw_top"], 10, Q, ent1)
    pw["turnover_entailed@10"].append(ed / max(en, 1)); pw["turnover_undet@10"].append(ud / max(un, 1)); pw["entailed_share@10"].append(en / (en + un))
    ha, hb = hits_vector(A["ranks"]), hits_vector(B["ranks"])
    pw["flip_rate_H10"].append((ha != hb).mean()); pw["abs_dH10"].append(abs(ha.mean() - hb.mean()))
out["e1_floor"] = {k: ms(v) for k, v in pw.items()}
# gauge check: model-appropriate symmetry applied to e1_s0
m0 = model(e1[0]); g = model(e1[0]); rs = np.random.RandomState(7); dim = m0.c.weight.shape[1]
with torch.no_grad():
    if isinstance(m0, ELEm):
        R = torch.as_tensor(np.linalg.qr(rs.randn(dim, dim))[0], dtype=torch.float32); t = torch.as_tensor(rs.randn(dim) * .5, dtype=torch.float32)
        g.c.weight.copy_(m0.c.weight @ R + t); g.t.weight.copy_(m0.t.weight @ R); gname = "rotation+translation"
    else:
        perm = torch.as_tensor(rs.permutation(dim)); sign = torch.as_tensor(rs.choice([-1., 1.], dim), dtype=torch.float32)
        t = torch.as_tensor(rs.randn(dim) * .5, dtype=torch.float32)
        for name, prm in g.named_parameters():
            src = dict(m0.named_parameters())[name]
            if prm.dim() == 2 and prm.shape[1] == dim:
                v = src[:, perm]
                if "center" in name or name.endswith("c.weight") or "bump" in name or name.endswith("t.weight"): v = v * sign
                if any(x in name for x in ("class_center", "head_center", "tail_center")) or name == "c.weight": v = v + t * sign
                prm.copy_(v)
        gname = "signed axis permutation+translation"
test_ind = data.test[~data.test_entailed]
_, lg = rank_eval(g, data, test_ind, ent1); _, l0 = rank_eval(m0, data, test_ind, ent1)
out["gauge_check"] = {"transform": gname, "J@10_transformed_vs_original": float(topk_jaccard(l0["filt_top"], lg["filt_top"], 10).mean())}
if isinstance(m0, ELEm):
    C = [torch.load(p, weights_only=False)["state"]["c.weight"].numpy()[data.cand] for p in e1]
    pr = [procrustes_residual(C[i], C[j]) for i, j in itertools.combinations(range(len(C)), 2)]
    out["procrustes"] = {"raw": ms([x[0] for x in pr]), "aligned": ms([x[1] for x in pr])}
# ---------- Theorem 2: orbit-forced drift among e1 seeds
orb_path = f"data/{data_name}_orbits_train.npz"
if os.path.exists(orb_path):
    ob = np.load(orb_path); lab, sizes = ob["orbit_of"], ob["sizes"]
    pred = obs = tot = 0.0; n_pairs = 0
    T = [l["filt_top"][:, :K] for l in L1]
    for qi, q in enumerate(Q.tolist()):
        known = ent1.get(q, set())
        cnt = defaultdict(list)
        for s in range(len(T)):
            c = defaultdict(int)
            for x in T[s][qi].tolist():
                if lab[x] >= 0: c[lab[x]] += 1
            for o in set(c) | set(cnt): cnt[o].append(c.get(o, 0))
        filt = defaultdict(int)  # orbit members removed from this query's filtered candidate set (the query itself, entailed classes)
        for x in known | {q}:
            if 0 <= x < len(lab) and lab[x] >= 0: filt[lab[x]] += 1
        for o, v in cnt.items():
            v = v + [0] * (len(T) - len(v)); m = sizes[o] - filt.get(o, 0); EN = np.mean(v)
            if m > 0: pred += EN * (1 - EN / m)
    for i, j in itertools.combinations(range(len(T)), 2):
        n_pairs += 1
        for qi in range(len(Q)):
            a, b = set(T[i][qi].tolist()), set(T[j][qi].tolist())
            obs += sum(1 for x in a - b if lab[x] >= 0); tot += len(a - b)
    out["theorem2_orbits"] = {"predicted_orbit_turnover_per_query": pred / len(Q), "observed_orbit_turnover_per_query": obs / n_pairs / len(Q),
                              "all_turnover_per_query": tot / n_pairs / len(Q), "n_orbits": int(len(sizes)), "classes_in_orbits": int(sizes.sum()),
                              "note": "Theorem 2 predicts E[N](1-E[N]/m) per orbit under label-equivariant training; E[N] estimated from the e1 seeds."}
# ---------- E2 arms
l1, l1b = L1[0], L1[1]; h1, h1b = hits_vector(l1["ranks"]), hits_vector(l1b["ranks"])
new = {q: ent2.get(q, set()) - ent1.get(q, set()) for q in Q.tolist()}
n_new = sum(len(v) for v in new.values())
def _refuted(ent, pref):
    raw = np.load(f"data/{data_name}.npz"); bot = raw[f"{pref}_gci1_bot"]
    disj = [tuple(map(int, x)) for x in bot] if bot.size else []
    below = defaultdict(set)
    for c, sups in ent.items():
        for s_ in sups: below[s_].add(c)
    R = {}
    for q in Q.tolist():
        sq = ent.get(q, set()) | {q}; r = set()
        for a_, b_ in disj:
            if a_ in sq: r |= below[b_] | {b_}
            if b_ in sq: r |= below[a_] | {a_}
        R[q] = r
    return R
ref1, ref2 = _refuted(ent1, "train"), _refuted(ent2, "upd")
newref = {q: ref2[q] - ref1[q] for q in Q.tolist()}
lost = {q: ent1.get(q, set()) - ent2.get(q, set()) for q in Q.tolist()}
out["status_counts"] = {"newly_entailed": int(n_new), "lost_entailment": int(sum(map(len, lost.values()))),
                        "newly_refuted": int(sum(map(len, newref.values()))), "refuted_O2": int(sum(map(len, ref2.values())))}
assert np.all(np.diff(np.asarray(data.cand)) > 0), 'candidate ids must be sorted'
cand = torch.as_tensor(data.cand); pos = {int(c): i for i, c in enumerate(data.cand)}
by_q = defaultdict(list)
for a_, b_ in test_ind.tolist(): by_q[a_].append(b_)
def uptake(lists):  # share of newly entailed (q, D) with D in the *filtered* top-K list
    return sum(len(new[q] & set(lists[qidx[q], :K].tolist())) for q in Q.tolist()) / max(n_new, 1)
out["n_new_entailed_pairs_on_queries"] = int(n_new)
out["theta1"] = {"run": e1[0], "test_H10": float(h1.mean()), "uptake@10": uptake(l1["filt_top"])}
arms = {}
for arm, ps in runs.items():
    if arm == "e1": continue
    recs = []
    for p in ps:
        j, l = J(p), Lz(p)
        recs.append({"run": p, "test_MRR": j["test"]["MRR"], "test_H10": j["test"]["H10"], "valid_MRR": j["valid"]["MRR"],
                     "deductive_MRR": j["deductive"]["MRR"], "onto_loss": j["onto_loss_final"],
                     "J@10_vs_theta1": float(topk_jaccard(l1["filt_top"], l["filt_top"], K).mean()), "uptake@10": uptake(l["filt_top"])})
    agg = {k: ms([r[k] for r in recs]) for k in recs[0] if k != "run"}
    if len(ps) >= 2:
        h2, h2b = hits_vector(Lz(ps[0])["ranks"]), hits_vector(Lz(ps[1])["ranks"])
        t = exact_conditional_test([(int(a != b), int(a != c), int(b != d)) for a, b, c, d in zip(h1, h2, h1b, h2b)])
        agg["exact_test_H10"] = {"changes": t["change_count"], "rerun_theta1": t["current_rerun_count"], "rerun_theta2": t["proposed_rerun_count"],
                                 "p_exceeds_both": float(t["exceeds_both"]["p_value_one_sided"]["decimal_12dp"]),
                                 "effect": float(t["exceeds_both"]["effect_change_minus_larger_rerun_rate"]["decimal_12dp"])}
    arms[arm] = agg
out["e2_arms"] = arms
# ---------- post-hoc decision-level methods on cold and warm runs
m1 = model(e1[0]); PQ = {}
agree = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))


def exact_P(ids, r1, fr, F, eta):
    """Theorem 4: exact minimiser of (P) with mandatory set F (global candidate ids)."""
    u = deterministic_percentiles(r1, ids)
    Bidx = fr.baseline_order[:K]; Fset = set(F)
    gid = ids.astype(int)
    Fidx = [i for i in np.flatnonzero(np.isin(gid, list(Fset)))] if Fset else []
    inB = np.zeros(len(ids), bool); inB[Bidx] = True
    inF = np.zeros(len(ids), bool); inF[Fidx] = True
    Bbar = np.flatnonzero(inB & ~inF); O = np.flatnonzero(~inB & ~inF)
    Bbar = Bbar[stable_order(u[Bbar], ids[Bbar])]; O = O[stable_order(u[O], ids[O])]
    kp = K - len(Fidx); uF = float(u[Fidx].sum()) if Fidx else 0.0
    pb = np.concatenate(([0.0], np.cumsum(u[Bbar]))); po = np.concatenate(([0.0], np.cumsum(u[O])))
    js = range(0, min(kp, len(O)) + 1)
    U = np.array([uF + pb[kp - j] + po[j] for j in js])
    jstar = int(np.flatnonzero(U >= (1 - eta) * U.max() - 1e-12)[0])
    sel = list(Fidx) + list(Bbar[:kp - jstar]) + list(O[:jstar])
    return set(int(x) for x in gid[sel])
post = defaultdict(lambda: defaultdict(list))
for arm in ("cold", "warm"):
    for p in runs.get(arm, []):
        m2 = model(p); l2 = Lz(p)
        per = defaultdict(lambda: {"jac": np.zeros(len(Q)), "hit": np.zeros(len(Q)), "nh": np.zeros(len(Q)), "up": np.zeros(len(Q)), "nu": np.zeros(len(Q)), "upB": np.zeros(len(Q)), "upNotB": np.zeros(len(Q)), "refN": np.zeros(len(Q)), "refAny": np.zeros(len(Q))})
        with torch.no_grad():
            for s in range(0, int(os.environ.get("QLIMIT", len(Q))), 256):
                qs = torch.as_tensor(Q[s:s+256]); S1, S2 = m1.score_matrix(qs, cand), m2.score_matrix(qs, cand)
                for i, q in enumerate(Q[s:s+256].tolist()):
                    qi = s + i; keep = np.ones(len(cand), bool); keep[[pos[x] for x in ent1.get(q, ()) if x in pos]] = False
                    if q in pos: keep[pos[q]] = False
                    ids = data.cand[keep]; r0, r1 = -S1[i].numpy()[keep], -S2[i].numpy()[keep]
                    B = set(l1["filt_top"][qi, :K].tolist()); own = l2["filt_top"][qi, :K].tolist()
                    fr = identity_utility_frontier(ids.astype(str), r0, r1, K)
                    # ensemble baseline: mean of the two models' percentile utilities
                    pr0 = np.argsort(np.argsort(r0)) / len(r0); pr1 = np.argsort(np.argsort(r1)) / len(r1)
                    V = {"theta2": set(own), "ensemble": set(ids[np.argsort(-(pr0 + pr1), kind="stable")[:K]].tolist())}
                    F = [x for x in own if x in new[q]]
                    for eta in ETAS:
                        jj = select_identity_control(fr, eta)["j_eta"]
                        ch = [int(ids[x]) for x in np.concatenate((fr.baseline_order[:K - jj], fr.outsider_order[:jj]))]
                        V[f"C_{eta:g}"] = set(ch)
                        rest = [x for x in ch if x not in F]; V[f"Cplus_{eta:g}"] = set(F) | set(rest[:K - len(F)])
                        V[f"Exact_{eta:g}"] = exact_P(ids, r1, fr, F, eta)
                        agree[arm][eta]["n"] += 1; agree[arm][eta]["same"] += int(V[f"Exact_{eta:g}"] == V[f"Cplus_{eta:g}"])
                        agree[arm][eta]["new_exact"] += len(V[f"Exact_{eta:g}"] - B); agree[arm][eta]["new_cplus"] += len(V[f"Cplus_{eta:g}"] - B)
                    V["FreezeF"] = exact_P(ids, r1, fr, F, 1.0)
                    # rank-threshold "sticky" baseline: keep a deployed item if theta2 ranks it in its filtered top-R
                    o2 = np.argsort(-r1, kind="stable"); rkarr = np.empty(len(o2), np.int64); rkarr[o2] = np.arange(len(o2))
                    Bl = np.asarray(l1["filt_top"][qi, :K]); bi = np.searchsorted(ids, Bl)
                    okb = (bi < len(ids)) & (ids[np.minimum(bi, len(ids) - 1)] == Bl)
                    rkB = {int(b): int(rkarr[i]) for b, i, ok in zip(Bl.tolist(), bi.tolist(), okb.tolist()) if ok}
                    top_ids = [int(ids[x]) for x in o2[:K + len(F) + 100]]
                    for R in (20, 50, 100):
                        keepB = [b for b in Bl.tolist() if rkB.get(int(b), 10**9) < R and b not in F]
                        S = list(F) + sorted(keepB, key=lambda b: rkB[int(b)])[:K - len(F)]
                        for x in top_ids:
                            if len(S) >= K: break
                            if x not in S: S.append(x)
                        V[f"Sticky_{R}"] = set(S)
                    # forbidden set X: items refuted by O2 are removed from the candidate pool before selection
                    if ref2[q]:
                        mx = ~np.isin(ids, np.fromiter(ref2[q], np.int64)); idsX, r0X, r1X = ids[mx], r0[mx], r1[mx]
                        frX = identity_utility_frontier(idsX.astype(str), r0X, r1X, K)
                        for eta in (0.002, 0.01):
                            V[f"ExactX_{eta:g}"] = exact_P(idsX, r1X, frX, [x for x in F if x not in ref2[q]], eta)
                    else:
                        for eta in (0.002, 0.01): V[f"ExactX_{eta:g}"] = V[f"Exact_{eta:g}"]
                    idset = set(int(x) for x in ids)
                    allnew = sorted([x for x in new[q] if x in idset], key=lambda x: -float(r1[np.flatnonzero(ids == x)[0]]))[:K]
                    V["FreezeAllNew"] = exact_P(ids, r1, fr, allnew, 1.0)
                    T2 = set(own)
                    for name, Sx in V.items():
                        r = per[name]; r["jac"][qi] = 1 - len(B & Sx) / len(B | Sx)
                        r["hit"][qi] = sum(b in Sx for b in by_q[q]); r["nh"][qi] = len(by_q[q])
                        r["up"][qi] = len(new[q] & Sx); r["nu"][qi] = len(new[q])
                        r["upB"][qi] = len((new[q] & Sx) - T2 & B)
                        r["upNotB"][qi] = len(((new[q] & Sx) - T2) - B)
                        r["refN"][qi] = len(newref[q] & Sx); r["refAny"][qi] = len(ref2[q] & Sx)
        PQ[p] = {name: {k: v for k, v in r.items()} for name, r in per.items()}
        for name, r in per.items():
            post[arm][name].append({"J@10": float(r["jac"].mean()), "H10": float(r["hit"].sum() / r["nh"].sum()), "uptake@10": float(r["up"].sum() / max(r["nu"].sum(), 1)),
                                    "uptake_gain_from_theta1_list": float(r["upB"].sum() / max(r["nu"].sum(), 1)), "uptake_gain_other": float(r["upNotB"].sum() / max(r["nu"].sum(), 1)),
                                    "newly_refuted_in_lists": float(r["refN"].sum()), "refuted_in_lists": float(r["refAny"].sum())})
out["exact_vs_cplus"] = {arm: {f"{eta:g}": dict(v) for eta, v in d.items()} for arm, d in agree.items()}
out["posthoc"] = {arm: {name: {k: ms([x[k] for x in v]) for k in v[0]} for name, v in d.items()} for arm, d in post.items()}
os.makedirs("results/v2", exist_ok=True)
base = f"results/v2/{data_name}__{model_name}"
json.dump(out, open(base + ".json", "w"), indent=1)
np.savez_compressed(base + "_perquery.npz", **{f"{os.path.basename(p)}|{n}|{k}": v for p, d in PQ.items() for n, r in d.items() for k, v in r.items()})
print(json.dumps({k: out[k] for k in ("e1_floor", "gauge_check")}, indent=0)[:1500])
