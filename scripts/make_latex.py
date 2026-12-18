"""Write LaTeX tables for the paper from results/v2/*.json. No number is typed by hand.
python scripts/make_latex.py OUTDIR
"""
import glob, json, os, sys
R = "results/v2"
OUT = sys.argv[1]
DN = {"go_syn_s0": "GO-s0", "go_syn_s1": "GO-s1", "go_syn_s2": "GO-s2",
      "go_rel2": "GO rel-B", "foodon_syn_s0": "FoodOn"}
MN = {"elem": "ELEm", "elem_negf": "ELEm-NF", "box2el": r"\BoxEL{}", "elbe": "ELBE", "box2el_big": r"\BoxEL{}-L"}
ORDER_D = ["go_syn_s0", "go_syn_s1", "go_syn_s2", "foodon_syn_s0", "go_rel2"]
ORDER_M = ["elem", "elem_negf", "box2el", "box2el_big", "elbe"]

def name(k):
    d, m = k.split("__")
    return f"{DN.get(d, d)} & {MN.get(m, m)}"

def ms(x, p=3, pct=False, sd=True):
    if x is None: return "--"
    if isinstance(x, dict):
        m, s = x.get("mean"), x.get("sd")
        if m is None: return "--"
        if pct: m, s = 100 * m, (100 * s if s is not None else None)
        f = f"{m:.1f}" if pct else f"{m:.{p}f}"
        if sd and s:
            f += (f" $\\pm$ {s:.1f}" if pct else f" $\\pm$ {s:.{p}f}")
        return f
    return f"{100*x:.1f}" if pct else f"{x:.{p}f}"

def load():
    D = {}
    for f in glob.glob(f"{R}/*__*.json"):
        b = os.path.basename(f)[:-5]
        if b.endswith("_ensemble") or b.endswith("_calibration") or b.endswith("_locality"): continue
        if b.split("__")[0] not in DN: continue
        D[b] = json.load(open(f))
    key = lambda k: (ORDER_D.index(k.split("__")[0]) if k.split("__")[0] in ORDER_D else 99,
                     ORDER_M.index(k.split("__")[1]) if k.split("__")[1] in ORDER_M else 99)
    return {k: D[k] for k in sorted(D, key=key)}

def w(fn, s):
    open(os.path.join(OUT, fn), "w").write(s)

def pfmt(p):
    if p is None: return "--"
    if p < 1e-3:
        e = f"{p:.0e}"; m, x = e.split("e"); return f"${m}\\times10^{{{int(x)}}}$"
    return f"{p:.2g}" if p < 0.1 else f"{p:.2f}"

D = load()
# Table: quality and floor
L = [r"\begin{tabular}{llrrrrrrr}", r"\toprule",
     r"Data & Model & test H@10 & ded.\ H@10 & floor J@10 & floor J@100 & turnover E/U & flip & gauge J@10 \\",
     r" & & (\%) & (\%) & & & @10 & (\%) & \\", r"\midrule"]
for k, d in D.items():
    q, f = d["e1_quality"], d["e1_floor"]
    g = d["gauge_check"]["J@10_transformed_vs_original"]
    L.append(f"{name(k)} & {ms(q['test']['H10'],pct=True)} & {ms(q['deductive']['H10'],pct=True)} & "
             f"{ms(f['J@10'])} & {ms(f['J@100'],sd=False)} & {ms(f['turnover_entailed@10'],2,sd=False)} / {ms(f['turnover_undet@10'],2,sd=False)} & "
             f"{ms(f['flip_rate_H10'],pct=True)} & {ms(g,4,sd=False)} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
w("tab_floor.tex", "\n".join(L) + "\n")

# forced drift
L = [r"\begin{tabular}{llrrrrr}", r"\toprule",
     r"Data & Model & orbits & classes & predicted & observed & all turnover \\", r"\midrule"]
for k, d in D.items():
    t = d.get("theorem2_orbits") or {}
    if "predicted_orbit_turnover_per_query" not in t: continue
    L.append(f"{name(k)} & {t['n_orbits']:,} & {t['classes_in_orbits']:,} & "
             f"{ms(t['predicted_orbit_turnover_per_query'],4,sd=False)} & {ms(t['observed_orbit_turnover_per_query'],4,sd=False)} & "
             f"{ms(t['all_turnover_per_query'],2,sd=False)} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
w("tab_forced.tex", "\n".join(L).replace(",", "{,}") + "\n")

# update arms
L = [r"\begin{tabular}{lllrrrrl}", r"\toprule",
     r"Data & Model & Arm & test H@10 (\%) & J@10 vs $\theta_1$ & uptake@10 (\%) & flips (own / re-runs) & $p$ \\", r"\midrule"]
for k, d in D.items():
    t1 = d["theta1"]
    L.append(f"{name(k)} & $\\theta_1$ & {ms(t1['test_H10'],pct=True)} & floor {ms(d['e1_floor']['J@10'],sd=False)} & {ms(t1['uptake@10'],pct=True)} & & \\\\")
    for arm in ("cold", "warm", "prox"):
        a = d["e2_arms"].get(arm)
        if not a: continue
        e = a.get("exact_test_H10") or {}
        fl = f"{e.get('changes')} / {e.get('rerun_theta1')}, {e.get('rerun_theta2')}" if e else "--"
        L.append(f" & & {arm} & {ms(a['test_H10'],pct=True)} & {ms(a['J@10_vs_theta1'])} & {ms(a['uptake@10'],pct=True)} & {fl} & {pfmt(e.get('p_exceeds_both'))} \\\\")
    L.append(r"\addlinespace")
L[-1] = r"\bottomrule"; L.append(r"\end{tabular}")
w("tab_update.tex", "\n".join(L) + "\n")


# compact update table: one row per block
L = [r"\begin{tabular}{llrrrrrrrl}", r"\toprule",
     r" & & \multicolumn{4}{c}{J@10 vs $\theta_1$} & \multicolumn{2}{c}{$\theta_1\to$ cold} & & \\",
     r"\cmidrule(lr){3-6}\cmidrule(lr){7-8}",
     r"Data & Model & floor & cold & warm & prox & H@10 (\%) & uptake (\%) & flips & $p$ \\", r"\midrule"]
for k, d in D.items():
    t1, A = d["theta1"], d["e2_arms"]; c = A["cold"]; e = c.get("exact_test_H10") or {}
    upt = f"{ms(t1['uptake@10'],pct=True)} $\\to$ {ms(c['uptake@10'],pct=True,sd=False)}" if d.get("n_new_entailed_pairs_on_queries") else "--"
    L.append(f"{name(k)} & {ms(d['e1_floor']['J@10'],sd=False)} & {ms(c['J@10_vs_theta1'],sd=False)} & "
             f"{ms(A['warm']['J@10_vs_theta1'],sd=False) if 'warm' in A else '--'} & {ms(A['prox']['J@10_vs_theta1'],sd=False) if 'prox' in A else '--'} & "
             f"{ms(t1['test_H10'],pct=True)} $\\to$ {ms(c['test_H10'],pct=True,sd=False)} & {upt} & "
             f"{e.get('changes')} / {e.get('rerun_theta1')}, {e.get('rerun_theta2')} & {pfmt(e.get('p_exceeds_both'))} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
w("tab_update_compact.tex", "\n".join(L) + "\n")

# selectors on cold retrain
meths = [("theta2", r"$\theta_2$ (cold)"), ("ensemble", "avg.\\ $\\theta_1,\\theta_2$"), ("C_0.01", "$\\mathrm{C}_0$, $\\eta=0.01$"),
         ("Cplus_0.0005", r"\Cplus{}, $\eta=0.0005$"), ("Cplus_0.01", r"\Cplus{}, $\eta=0.01$"),
         ("ExactX_0.01", r"ExactX, $\eta=0.01$"), ("FreezeF", "Freeze"), ("FreezeAllNew", "Freeze, all new"), ("Sticky_50", r"Sticky$_{50}$")]
L = [r"\begin{tabular}{ll" + "r" * len(meths) + "}", r"\toprule",
     "Data & Model & " + " & ".join(m[1] for m in meths) + r" \\", r"\midrule"]
for k, d in D.items():
    ph = d["posthoc"].get("cold", {})
    t1 = d["theta1"]
    rowJ = [ms(ph[m]["J@10"], sd=False) if m in ph else "--" for m, _ in meths]
    rowH = [ms(ph[m]["H10"], pct=True, sd=False) if m in ph else "--" for m, _ in meths]
    rowU = [ms(ph[m]["uptake@10"], pct=True, sd=False) if m in ph else "--" for m, _ in meths]
    L.append(f"{name(k).replace(' & ', ' / ')} & J@10 & " + " & ".join(rowJ) + r" \\")
    L.append(f" & H@10 (\\%; $\\theta_1$ {ms(t1['test_H10'],pct=True)}) & " + " & ".join(rowH) + r" \\")
    if d.get("n_new_entailed_pairs_on_queries"):
        L.append(f" & uptake (\\%; $\\theta_1$ {ms(t1['uptake@10'],pct=True)}) & " + " & ".join(rowU) + r" \\")
    rowR = [("{:,.0f}".format(ph[m]["refuted_in_lists"]["mean"] if isinstance(ph[m]["refuted_in_lists"], dict) else ph[m]["refuted_in_lists"]) if m in ph and "refuted_in_lists" in ph[m] else "--") for m, _ in meths]
    if any(r != "--" for r in rowR):
        L.append(" & refuted items listed (all queries) & " + " & ".join(rowR) + r" \\")
    L.append(r"\addlinespace")
L[-1] = r"\bottomrule"; L.append(r"\end{tabular}")
s = "\n".join(L) + "\n"
s = s.replace("Data & Model & ", "Data / model & & ")
w("tab_select.tex", s)

# bootstrap of C+ (0.01) against the cold retrain
bsf = f"{R}/bootstrap.json"
if os.path.exists(bsf):
    B = json.load(open(bsf))
    from math import erf, sqrt
    def p_norm(v):  # two-sided p from a 95% interval, normal approximation
        se = (v[2] - v[1]) / 3.92
        if se <= 0: return 1.0
        z = abs(v[0]) / se; return 2 * (1 - 0.5 * (1 + erf(z / sqrt(2))))
    keys = [k for k in D if k in B and "cold/Cplus_0.01" in B[k] and not k.endswith("_negf")]  # the side experiment is not in the Holm family
    ps = sorted((p_norm(B[k]["cold/Cplus_0.01"]["d_H10"]), k) for k in keys); holm = {}; run = 0.0
    for i, (p_, k) in enumerate(ps):
        run = max(run, min(1.0, (len(ps) - i) * p_)); holm[k] = run
    json.dump({k: {"p_normal": dict((kk, pp) for pp, kk in ps)[k], "holm": holm[k]} for k in keys}, open(f"{R}/holm_dH10.json", "w"), indent=1)
    L = [r"\begin{tabular}{llrrrr}", r"\toprule",
         r"Data & Model & J@10 & $\Delta$H@10 (pt) & Holm $p$ & $\Delta$uptake (pt) \\", r"\midrule"]
    ci = lambda v, p=1, sc=100: f"{sc*v[0]:+.{p}f} [{sc*v[1]:+.{p}f}, {sc*v[2]:+.{p}f}]"
    for k in D:
        if k not in keys: continue
        r = B[k]["cold/Cplus_0.01"]
        up = ci(r["d_uptake"]) if D[k].get("n_new_entailed_pairs_on_queries") else "--"
        mark = ""  # every row is the hierarchical bootstrap (stated in the caption)
        L.append(f"{name(k)}{mark} & {r['J@10'][0]:.3f} [{r['J@10'][1]:.3f}, {r['J@10'][2]:.3f}] & {ci(r['d_H10'])} & {pfmt(holm[k])} & {up} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    import re
    t = "\n".join(L).replace("+0.0 ", "0.0 ").replace("-0.0", "0.0")
    t = re.sub(r"-(\d)", r"$-$\1", t).replace("^{$-$", "^{-").replace("[+0.0,", "[0.0,").replace(", +0.0]", ", 0.0]")
    w("tab_boot.tex", t + "\n")

# distillation
df = f"{R}/dist_sweep.json"
if os.path.exists(df):
    L = [r"\begin{tabular}{llrrrr}", r"\toprule",
         r"Model & distillation & test H@10 (\%) & J@10 vs $\theta_1$ & uptake@10 (\%) & $n$ \\", r"\midrule"]
    for r in json.load(open(df)):
        lab = "none (warm)" if r["lam"] == 0 else f"$\\lambda={r['lam']:g}$, {r['mask']}"
        L.append(f"{MN.get(r['model'], r['model'])} & {lab} & {ms(r['H10'],pct=True)} & {ms(r['J10'])} & {ms(r['uptake'],pct=True)} & {r['n']} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    w("tab_dist.tex", "\n".join(L) + "\n")

# ensembles
L = [r"\begin{tabular}{llrrrr}", r"\toprule", r"Model & $M$ & floor J@10 & update J@10 & H@10 (\%) & uptake@10 (\%) \\", r"\midrule"]
for f in sorted(glob.glob(f"{R}/*_ensemble.json")):
    e = json.load(open(f)); m = os.path.basename(f).split("__")[1].replace("_ensemble.json", "")
    for M in (1, 2, 3, 5):
        if f"floor_J@10_M{M}" not in e: continue
        L.append(f"{MN.get(m,m)} & {M} & {e[f'floor_J@10_M{M}']:.3f} & {e[f'update_J@10_M{M}']:.3f} & {100*e[f'H10_C_M{M}']:.1f} & {100*e[f'up_C_M{M}']:.1f} \\\\")
    if "Cplus0.01_J@10" in e:
        L.append(f"{MN.get(m,m)} & 5, \\Cplus{{}} $\\eta=0.01$ & & {e['Cplus0.01_J@10']:.3f} & {100*e['Cplus0.01_H10']:.1f} & {100*e['Cplus0.01_up']:.1f} \\\\")
    L.append(r"\addlinespace")
L[-1] = r"\bottomrule"; L.append(r"\end{tabular}")
w("tab_ens.tex", "\n".join(L) + "\n")
print("written", sorted(os.listdir(OUT)))

# eta frontier figure: J@10 vs theta1 against Delta test H@10 relative to theta2, per block, for ELEm and Box2EL
ETAS_ = ["0.0005", "0.002", "0.01", "0.05"]
marks = ["*", "square*", "triangle*", "diamond*", "o", "square", "triangle", "diamond"]
groups = {"elem": [], "box2el": []}
for k, d in D.items():
    m = k.split("__")[1]
    if m not in groups or "cold" not in d["posthoc"]: continue
    ph = d["posthoc"]["cold"]; h2 = ph["theta2"]["H10"]["mean"]
    pts = [(ph["theta2"]["J@10"]["mean"], 0.0)] + [(ph[f"Cplus_{e}"]["J@10"]["mean"], 100 * (ph[f"Cplus_{e}"]["H10"]["mean"] - h2)) for e in ETAS_]
    pts.append((0.0, 100 * (d["theta1"]["test_H10"] - h2)))
    groups[m].append((DN.get(k.split("__")[0]), pts))
F = [r"\begin{tikzpicture}", r"\begin{groupplot}[group style={group size=2 by 1, horizontal sep=1.6cm}, width=0.48\textwidth, height=0.42\textwidth,",
     r"  xlabel={J@10 vs $\theta_1$}, ylabel={$\Delta$ test H@10 vs $\theta_2$ (pt)}, xmin=-0.02, xmax=0.85, grid=major, grid style={gray!25},",
     r"  legend style={font=\tiny, at={(0.5,-0.32)}, anchor=north, legend columns=3}, tick label style={font=\scriptsize}, label style={font=\scriptsize}, title style={font=\small}]"]
for m, title in (("elem", "ELEm"), ("box2el", r"\BoxEL{}")):
    F.append(r"\nextgroupplot[title={" + title + "}]")
    for i, (lab, pts) in enumerate(groups[m]):
        cols = ["blue", "red", "green!55!black", "orange", "violet", "black"]
        F.append(r"\addplot[color=" + cols[i % len(cols)] + ", mark=" + marks[i % len(marks)] + r", mark size=1.5pt, thick] coordinates {" + " ".join(f"({x:.4f},{y:.3f})" for x, y in pts) + "};")
        F.append(r"\addlegendentry{" + lab + "}")
F += [r"\end{groupplot}", r"\end{tikzpicture}"]
w("fig_eta.tex", "\n".join(F) + "\n")
print("fig_eta written")

# rel-B (and any block analysed with the extended script): selectors incl. the exact solver and freeze baselines
def tab_ext(k, d):
    ph = d["posthoc"].get("cold", {})
    if "FreezeF" not in ph: return None
    rows = [("theta2", r"$\theta_2$ (cold)"), ("C_0.01", r"$\mathrm{C}_0$, $\eta=0.01$")]
    for e in ("0.0005", "0.002", "0.01", "0.05"):
        rows += [(f"Cplus_{e}", r"\Cplus{}, $\eta=" + e + "$"), (f"Exact_{e}", r"exact (P), $\eta=" + e + "$")]
    rows += [(f"ExactX_{e}", r"exact (P), $X=\RefS_{\Onto_2}$, $\eta=" + e + "$") for e in ("0.002", "0.01")]
    rows += [("FreezeF", r"freeze+$F$"), ("FreezeAllNew", r"freeze+all new")]
    rows += [(f"Sticky_{R}", r"sticky, $R=" + str(R) + "$") for R in (20, 50, 100)]
    rows += [("ensemble", r"avg.\ $\theta_1,\theta_2$")]
    L = [r"\begin{tabular}{lrrrrr}", r"\toprule",
         r"Method & J@10 vs $\theta_1$ & test H@10 (\%) & uptake (\%) & refuted in lists & newly refuted \\", r"\midrule"]
    t1 = d["theta1"]
    L.append(f"$\\theta_1$ & 0 & {ms(t1['test_H10'],pct=True)} & {ms(t1['uptake@10'],pct=True)} & -- & -- \\\\")
    for m, lab in rows:
        if m not in ph: continue
        r = ph[m]
        ra = r.get("refuted_in_lists"); nr = r.get("newly_refuted_in_lists")
        L.append(f"{lab} & {ms(r['J@10'])} & {ms(r['H10'],pct=True)} & {ms(r['uptake@10'],pct=True,sd=False)} & "
                 f"{ms(ra,0,sd=False) if ra else '--'} & {ms(nr,0,sd=False) if nr else '--'} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L) + "\n"
for k, d in D.items():
    t = tab_ext(k, d)
    if t: w(f"tab_ext_{k}.tex", t); print("ext table", k)

# mechanism: same-seed retrain and null perturbations against the seed floor and the cold retrain
L = [r"\begin{tabular}{llrrrrr}", r"\toprule",
     r"Data & Model & seed floor & same seed, $\Onto_2$ & drop 288 & drop 5{,}121 & cold, $\Onto_2$ \\", r"\midrule"]
for k, d in D.items():
    A = d["e2_arms"]
    if not any(a in A for a in ("same", "drop288", "drop5121")): continue
    g = lambda a: ms(A[a]["J@10_vs_theta1"], sd=False) if a in A else "--"
    L.append(f"{name(k)} & {ms(d['e1_floor']['J@10'],sd=False)} & {g('same')} & {g('drop288')} & {g('drop5121')} & {g('cold')} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
w("tab_mech.tex", "\n".join(L) + "\n")
print("tab_mech written")
