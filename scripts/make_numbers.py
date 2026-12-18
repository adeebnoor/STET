"""Write every number quoted in the paper's text as a LaTeX macro, straight from results/v2/*.json.
Usage: python scripts/make_numbers.py OUT.tex      In the text: \\RN{go_syn_s0.elem.floorJ10}, \\RN{rng.elem.floorJ10}
A missing key prints as a red ??key in the PDF, so nothing is typed by hand and nothing goes missing silently."""
import glob, json, os, sys
from collections import defaultdict
R = "results/v2"; OUT = sys.argv[1]
V = {}
def put(k, x, fmt):
    if x is None: return
    V[k] = fmt.format(x)
def m(d): return d["mean"] if isinstance(d, dict) else d
f3, f2, f4, p1, i0 = "{:.3f}", "{:.2f}", "{:.5f}", "{:.1f}", "{:,.0f}"
FMT = {}
raw = defaultdict(dict)   # metric -> {block: value}
for f in sorted(glob.glob(f"{R}/*__*.json")):
    b = os.path.basename(f)[:-5]
    if any(b.endswith(s) for s in ("_ensemble", "_calibration", "_locality")): continue
    d = json.load(open(f)); data, model = b.split("__"); k0 = f"{data}.{model}"
    q, fl = d["e1_quality"], d["e1_floor"]
    vals = {"testH10": 100 * m(q["test"]["H10"]), "dedH10": 100 * m(q["deductive"]["H10"]), "floorJ10": m(fl["J@10"]),
            "floorJ100": m(fl["J@100"]), "flip": 100 * m(fl["flip_rate_H10"]), "absdH10": 100 * m(fl["abs_dH10"]),
            "theta1H10": 100 * d["theta1"]["test_H10"], "theta1up": 100 * d["theta1"]["uptake@10"],
            "newpairs": d.get("n_new_entailed_pairs_on_queries"),
            "turnE": 100 * m(fl["turnover_entailed@10"]), "turnU": 100 * m(fl["turnover_undet@10"]),
            "anychange": 100 * m(fl["any_change@10"])}
    vals["ncand"] = d.get("n_candidates")
    pq = f.replace(".json", "_perquery.npz")
    if os.path.exists(pq):
        import numpy as np
        z = np.load(pq); vals["nq"] = int(len(z[z.files[0]]))
    sc = d.get("status_counts") or {}
    if isinstance(sc.get("lost_entailment"), int): vals["lostent"] = sc["lost_entailment"]
    if isinstance(sc.get("newly_refuted"), int): vals["newref"] = sc["newly_refuted"]
    g = d.get("gauge_check") or {}
    if "J@10_transformed_vs_original" in g: vals["gaugeJe4"] = 1e4 * m(g["J@10_transformed_vs_original"])
    pr = d.get("procrustes") or {}
    if "raw" in pr: vals["procraw"] = m(pr["raw"]); vals["procal"] = m(pr["aligned"])
    A = d["e2_arms"]
    for arm in A:
        vals[f"{arm}J10"] = m(A[arm]["J@10_vs_theta1"]); vals[f"{arm}H10"] = 100 * m(A[arm]["test_H10"]); vals[f"{arm}up"] = 100 * m(A[arm]["uptake@10"])
        e = A[arm].get("exact_test_H10")
        if e: vals[f"{arm}p"] = e["p_exceeds_both"]; vals[f"{arm}flips"] = e["changes"]; vals[f"{arm}rr1"] = e["rerun_theta1"]; vals[f"{arm}rr2"] = e["rerun_theta2"]
    if "cold" in A: vals["excess"] = vals["coldJ10"] - vals["floorJ10"]; vals["coldJ10sd"] = A["cold"]["J@10_vs_theta1"]["sd"]
    t = d.get("theorem2_orbits") or {}
    if "predicted_orbit_turnover_per_query" in t:
        vals["orbpred"] = t["predicted_orbit_turnover_per_query"]; vals["orbobs"] = t["observed_orbit_turnover_per_query"]
        vals["orball"] = t["all_turnover_per_query"]; vals["orbshare"] = 100 * t["observed_orbit_turnover_per_query"] / max(t["all_turnover_per_query"], 1e-12)
    ph = d.get("posthoc", {}).get("cold", {})
    for name, r in ph.items():
        nm = name.replace("_", "").replace(".", "")
        vals[f"ph{nm}J10"] = m(r["J@10"]); vals[f"ph{nm}H10"] = 100 * m(r["H10"]); vals[f"ph{nm}up"] = 100 * m(r["uptake@10"])
        if "refuted_in_lists" in r: vals[f"ph{nm}ref"] = m(r["refuted_in_lists"])
    if "theta2" in ph and "Cplus_0.01" in ph:
        vals["cpluscut"] = 100 * (1 - m(ph["Cplus_0.01"]["J@10"]) / m(ph["theta2"]["J@10"]))
        vals["cplusdH"] = 100 * (m(ph["Cplus_0.01"]["H10"]) - m(ph["theta2"]["H10"]))
    if "theta2" in ph and "Cplus_0.0005" in ph:
        vals["cutlo"] = 100 * (1 - m(ph["Cplus_0.0005"]["J@10"]) / m(ph["theta2"]["J@10"]))
        vals["dHlo"] = 100 * (m(ph["Cplus_0.0005"]["H10"]) - m(ph["theta2"]["H10"]))
        vals["updlo"] = 100 * (m(ph["Cplus_0.0005"]["uptake@10"]) - m(ph["theta2"]["uptake@10"]))
    ev = d.get("exact_vs_cplus", {}).get("cold", {})
    for eta, v in ev.items():
        vals[f"agree{eta.replace('.', '')}diff"] = v["n"] - v["same"]; vals["agreeN"] = v["n"]
    for k, x in vals.items():
        if x is None: continue
        fmt = i0 if isinstance(x, int) else ({"orbshare": "{:.2f}", "orball": f2, "gaugeJe4": f2, "procraw": f2, "procal": f2}.get(k) or (f4 if k.startswith("orb") else (p1 if any(s in k for s in ("H10", "up", "flip", "absdH", "cut", "dH", "share", "turn", "anychange")) else ("{:.2g}" if k.endswith("p") else f3))))
        put(f"{k0}.{k}", x, fmt); FMT[k] = fmt; raw[(model, k)][data] = x
# Holm over blocks for the exact test of the cold retrain
FAM = ("elem", "box2el", "elbe")  # side experiments (elem_negf, box2el_big) stay out of counts, Holm family and pooled ranges
def rawm(): return [(mk, dd) for mk, dd in raw.items() if mk[0] in FAM]
P = sorted((x, b) for (model, k), dd in rawm() if k == "coldp" for b, x in [(f"{bb}.{model}", v) for bb, v in dd.items()])
nP = len(P); sig = 0; run = 0.0
for i, (x, b) in enumerate(P):
    run = max(run, min(1.0, (nP - i) * x))
    V[f"{b}.coldpholm"] = "{:.2g}".format(run)
    if run < 0.05: sig += 1
V["cnt.coldp.n"] = str(nP); V["cnt.coldp.sig"] = str(sig)
def _rng(lo, hi):
    """'a--b', or '$-a$ to $b$' when the low end is negative (an en dash would read as a minus)."""
    if lo == hi: return lo
    if lo.startswith("-") or hi.startswith("-"):
        return f"${lo}$ to ${hi}$"
    return lo + "--" + hi
# ranges per model family over blocks
for (model, k), dd in raw.items():
    xs = [x for x in dd.values() if isinstance(x, (int, float))]
    if not xs: continue
    fmt = FMT[k]; lo, hi = min(xs), max(xs)
    V[f"rng.{model}.{k}"] = _rng(fmt.format(lo), fmt.format(hi))
    V[f"min.{model}.{k}"] = fmt.format(lo); V[f"max.{model}.{k}"] = fmt.format(hi)
    V[f"n.{model}.{k}"] = str(len(xs))
# blocks where C+ at eta=0.0005 beats the cold retrain on churn, uptake and mean test H@10 at once
dom = [b for (model, k), dd in rawm() if k == "phCplus00005J10" for b in dd
       if dd[b] < raw[(model, "phtheta2J10")].get(b, -1) and raw[(model, "phCplus00005up")].get(b, -1) >= raw[(model, "phtheta2up")].get(b, 9e9)
       and raw[(model, "phCplus00005H10")].get(b, -1) >= raw[(model, "phtheta2H10")].get(b, 9e9)]
V["cnt.dom.sig"] = str(len(dom)); V["cnt.dom.n"] = str(sum(len(dd) for (model, k), dd in rawm() if k == "phCplus00005J10"))
# accuracy gain of the cold retrain over theta1 (test H@10, points)
for (model, k), dd in rawm():
    if k != "phtheta2H10": continue
    for b, x in dd.items():
        t1 = raw.get((model, "theta1H10"), {}).get(b)
        if isinstance(t1, (int, float)): V[f"{b}.{model}.gainH"] = p1.format(x - t1)
# observed over predicted orbit turnover
rs = [x / raw[(mo, "orbpred")][b] for (mo, k), dd in rawm() if k == "orbobs" for b, x in dd.items() if raw.get((mo, "orbpred"), {}).get(b)]
if rs: V["min.all.orbratio"] = "{:.2f}".format(min(rs)); V["max.all.orbratio"] = "{:.2f}".format(max(rs)); V["n.all.orbratio"] = str(len(rs))
rsm = [x / raw[(mo, "orbpred")][b] for (mo, k), dd in rawm() if k == "orbobs" and mo in ("elem", "box2el") for b, x in dd.items() if raw.get((mo, "orbpred"), {}).get(b)]
if rsm: V["min.main.orbratio"] = "{:.2f}".format(min(rsm)); V["max.main.orbratio"] = "{:.2f}".format(max(rsm)); V["n.main.orbratio"] = str(len(rsm)); V["cnt.main.orbratio.le12"] = str(sum(r <= 1.2 for r in rsm))
# ranges over the two main models (ELEm, Box2EL) together
for k in set(k for (_, k) in raw):
    xs = [x for mo in ("elem", "box2el") for x in raw.get((mo, k), {}).values() if isinstance(x, (int, float))]
    if not xs: continue
    fmt = FMT[k]; lo, hi = fmt.format(min(xs)), fmt.format(max(xs))
    V[f"rng.main.{k}"] = _rng(lo, hi); V[f"min.main.{k}"] = lo; V[f"max.main.{k}"] = hi; V[f"n.main.{k}"] = str(len(xs))
# C+ at eta=0.0005 against the cold retrain, over all model families (incl. ELBE)
for k in ("cutlo", "dHlo", "updlo", "cpluscut", "coldJ10sd", "coldJ10", "dedH10", "floorJ10"):
    xs = [x for (mo, kk), dd in rawm() if kk == k for x in dd.values()]
    if xs:
        V[f"min.all.{k}"] = FMT[k].format(min(xs)); V[f"max.all.{k}"] = FMT[k].format(max(xs)); V[f"n.all.{k}"] = str(len(xs))
        V[f"cnt.all.{k}.pos"] = str(sum(x >= 0 for x in xs))
# blocks where the cold retrain moves the lists less than the seed floor (negative excess)
xs = [(f"{b}.{mo}", x) for (mo, kk), dd in rawm() if kk == "excess" for b, x in dd.items()]
if xs: V["cnt.all.excess.neg"] = str(sum(x < 0 for _, x in xs)); V["cnt.all.excess.n"] = str(len(xs))
# placebo calibration of the exact test and seed-permutation test (calibrate_v2.py)
cal = {}
for f in sorted(glob.glob(f"{R}/*__*_calibration.json")):
    b = os.path.basename(f)[:-len("_calibration.json")]; data, model = b.split("__"); k0 = f"{data}.{model}"
    d = json.load(open(f))
    if d.get("share_p_below_0.05") is None: continue
    cal[k0] = d
    put(f"{k0}.calfp05", 100 * d["share_p_below_0.05"], p1); put(f"{k0}.calfp01", 100 * d["share_p_below_0.01"], p1)
    put(f"{k0}.calminp", d["min_p"], f3); put(f"{k0}.calncfg", d["n_configs"], i0)
    sp = d.get("seed_permutation_test") or {}
    for mk, nm in (("J@10", "J"), ("flip_H10", "flip")):
        if mk in sp: put(f"{k0}.perm{nm}p", sp[mk]["p_one_sided"], f3)
permps = [d.get("seed_permutation_test", {}).get("J@10", {}).get("p_one_sided") for k0, d in cal.items() if k0.split(".")[1] in FAM]
permps = [x for x in permps if x is not None]
if permps: V["cnt.perm.n"] = str(len(permps)); V["cnt.perm.sig"] = str(sum(x < 0.05 for x in permps)); V["min.perm.Jp"] = f3.format(min(permps))
if cal:
    xs = [100 * d["share_p_below_0.05"] for d in cal.values()]
    V["cnt.cal.n"] = str(len(cal)); V["rng.cal.fp05"] = (p1.format(min(xs)) + "--" + p1.format(max(xs))) if min(xs) != max(xs) else p1.format(xs[0])
    V["cnt.cal.over"] = str(sum(x > 5 for x in xs))
# locality of update churn (locality.py)
for f in sorted(glob.glob(f"{R}/*__*_locality.json")):
    b = os.path.basename(f)[:-len("_locality.json")]; data, model = b.split("__"); k0 = f"{data}.{model}"
    d = json.load(open(f))
    put(f"{k0}.locshare", 100 * d["share_queries_touched"], p1)
    for g in ("touched", "untouched"):
        put(f"{k0}.loc{g}N", d[g]["n"], i0); put(f"{k0}.loc{g}Ex", d[g]["excess"], f3); put(f"{k0}.loc{g}Floor", d[g]["floor_J10"], f3)
    put(f"{k0}.locdiff", d["diff_excess_touched_minus_untouched"], f3)
    pp = d["perm_p_two_sided"]; V[f"{k0}.locp"] = ("<0.0001" if pp == 0 else f3.format(pp))
# seed floor as number of replaced items in a top-10 list: J = 2k/(K+k)  =>  k = K J / (2 - J)
ks = [10 * x / (2 - x) for (mo, k), dd in rawm() if k == "floorJ10" for x in dd.values() if isinstance(x, (int, float))]
if ks: V["min.all.floorK10"] = str(int(round(min(ks)))); V["max.all.floorK10"] = str(int(round(max(ks))))
L = [r"% generated by scripts/make_numbers.py -- do not edit", r"\makeatletter",
     r"\newcommand{\RN}[1]{\ifcsname rn@#1\endcsname\csname rn@#1\endcsname\else\textcolor{red}{??\detokenize{#1}}\fi}"]
# bootstrap of C+ (0.01) against theta2 (Holm over the eleven blocks; written by make_latex.py)
if os.path.exists("results/v2/holm_dH10.json"):
    _h = json.load(open("results/v2/holm_dH10.json"))
    V["cnt.boot.n"] = str(len(_h)); V["cnt.boot.sig"] = str(sum(v["holm"] < 0.05 for v in _h.values()))
for k in sorted(V):
    v = V[k].replace(",", "{,}")
    L.append(r"\expandafter\def\csname rn@" + k + r"\endcsname{" + v + "}")
L.append(r"\makeatother")
open(OUT, "w").write("\n".join(L) + "\n"); print(len(V), "numbers written to", OUT)
