"""v3 experiment matrix (after the normaliser fix), in priority order; phase files run one after another.
Arms per (data, model): e1 seeds 0-4 on O1; cold seeds 100-104 on O2; same = cold retrain on O2 with the deployed seed 0
(separates the data change from the seed change); warm 200-204 and prox 300-302 initialised from e1_s0.
rel-B extras: same-seed null perturbations (drop k random normalised axioms from O1, seed 0) with k = the size of the
atomic and of the normalised rel-B change; ELEm with entailed negatives filtered (DELE-style)."""
import os, json, numpy as np
HP = {"elem": "--model elem --reg 0.1 --margin 0.1 --lr 0.01", "box2el": "--model box2el --margin 0.02 --lr 0.005",
      "elbe": "--model elbe --margin 0.1 --lr 0.01"}
def run(d, m, arm, seed, extra="", ep=300, onto="train", sub=None):
    out = f"runs2/{d}/{sub or m}/{arm}_s{seed}.pt"; os.makedirs(os.path.dirname(out), exist_ok=True)
    return f"--data data/{d}.npz {HP[m]} --onto {onto} --seed {seed} --epochs {ep} {extra} --out {out}".replace("  ", " ")
def A(d, m):  # independent of e1_s0
    return [run(d, m, "e1", 0)] + [run(d, m, "cold", 100 + s, onto="upd") for s in range(5)] + \
           [run(d, m, "same", 0, onto="upd")] + [run(d, m, "e1", s) for s in range(1, 5)]
def B(d, m):  # need e1_s0
    t = f"--init runs2/{d}/{m}/e1_s0.pt"
    return [run(d, m, "warm", 200 + s, t, 100, "upd") for s in range(5)] + [run(d, m, "prox", 300 + s, t + " --prox 10", 100, "upd") for s in range(3)]
def nrows_diff(d):
    z = np.load(f"data/{d}.npz"); n = 0
    for k in ("gci0", "gci1", "gci2", "gci3", "gci0_bot", "gci1_bot"):
        a, b = z["train_" + k], z["upd_" + k]
        a = set(map(tuple, a.reshape(len(a), -1).tolist())) if len(a) else set(); b = set(map(tuple, b.reshape(len(b), -1).tolist())) if len(b) else set(); n += len(a ^ b)
    return n
info = json.load(open("data/go_rel2_vocab.json"))["info"]; k_at = info["atomic_added"] + info["atomic_removed"]; k_no = info["axioms_added"] + info["axioms_removed"]  # OWL axioms that differ between the releases
mech = [run("go_rel2", m, f"drop{k}", 0, f"--drop {k} --drop-seed 0") for k in (k_at, k_no) for m in ("elem", "box2el")]
negf = [run("go_rel2", "elem", "e1", 0, "--negfilter", sub="elem_negf"), run("go_rel2", "elem", "e1", 1, "--negfilter", sub="elem_negf"),
        run("go_rel2", "elem", "cold", 100, "--negfilter", onto="upd", sub="elem_negf")]
big = "--dim 200"
strong = [run("go_rel2", "box2el", "e1", s, big, 1000, sub="box2el_big") for s in (0, 1)] + \
         [run("go_rel2", "box2el", "cold", 100 + s, big, 1000, "upd", sub="box2el_big") for s in (0, 1)]
ens = [run("go_syn_s0", m, "e1", s) for m in ("elem", "box2el") for s in range(5, 10)]
def dist(d, m):
    t = f"runs2/{d}/{m}/e1_s0.pt"; o = []
    for lam in (0.1, 1.0):
        for mask in ("undet", "all"):
            o += [run(d, m, f"w{'m' if mask == 'undet' else 'g'}dist{lam:g}", 400 + s, f"--init {t} --teacher {t} --lam {lam} --mask {mask}", 100, "upd") for s in range(3)]
    return o
P = [("q1", A("go_syn_s0", "elem") + A("go_syn_s0", "box2el")),
     ("q2", A("go_rel2", "elem") + A("go_rel2", "box2el")),
     ("q3", B("go_syn_s0", "elem") + B("go_syn_s0", "box2el") + B("go_rel2", "elem") + B("go_rel2", "box2el") + mech + negf),
     ("q4", A("foodon_syn_s0", "elem") + A("foodon_syn_s0", "box2el")),
     ("q5", B("foodon_syn_s0", "elem") + B("foodon_syn_s0", "box2el") + A("go_syn_s1", "elem") + A("go_syn_s1", "box2el")),
     ("q6", B("go_syn_s1", "elem") + B("go_syn_s1", "box2el") + A("go_syn_s2", "elem") + A("go_syn_s2", "box2el")),
     ("q7", B("go_syn_s2", "elem") + B("go_syn_s2", "box2el") + A("go_syn_s0", "elbe") + strong),
     ("q8", B("go_syn_s0", "elbe") + ens + dist("go_syn_s0", "elem") + dist("go_syn_s0", "box2el"))]
for n, L in P: open(f"results/jobs/v3_{n}.txt", "w").write("\n".join(L) + "\n")
print({n: len(L) for n, L in P}, "k_atomic", k_at, "k_norm", k_no)
