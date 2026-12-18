"""Generate the v2 experiment matrix (one train.py argument line per job), in priority order.
Output: results/jobs/v2_phase{1,2,3}.txt. Each phase depends only on earlier phases (warm/teacher runs use e1 seed 0)."""
import os
HP = {"elem": "--model elem --reg 0.1 --margin 0.1 --lr 0.01", "box2el": "--model box2el --margin 0.02 --lr 0.005",
      "elbe": "--model elbe --margin 0.1 --lr 0.01"}
EP = {"elem": 300, "box2el": int(os.environ.get("B2_EPOCHS", 300)), "elbe": 300}
WEP = {"elem": 100, "box2el": max(EP["box2el"] // 3, 50), "elbe": 100}
def run(data, model, arm, seed, extra, epochs, onto):
    out = f"runs2/{data}/{model}/{arm}_s{seed}.pt"
    return f"--data data/{data}.npz {HP[model]} --onto {onto} --seed {seed} --epochs {epochs} {extra} --out {out}"
def core(data, model):
    t1 = f"runs2/{data}/{model}/e1_s0.pt"
    p1 = [run(data, model, "e1", s, "", EP[model], "train") for s in range(5)]
    p2 = [run(data, model, "cold", 100 + s, "", EP[model], "upd") for s in range(5)]
    p2 += [run(data, model, "warm", 200 + s, f"--init {t1}", WEP[model], "upd") for s in range(5)]
    p2 += [run(data, model, "prox", 300 + s, f"--init {t1} --prox 10", WEP[model], "upd") for s in range(3)]
    return p1, p2
def dist(data, model):
    t1 = f"runs2/{data}/{model}/e1_s0.pt"; out = []
    for lam in (0.1, 1.0):
        for mask in ("undet", "all"):
            arm = f"w{'m' if mask == 'undet' else 'g'}dist{lam:g}"
            out += [run(data, model, arm, 400 + s, f"--init {t1} --teacher {t1} --lam {lam} --mask {mask}", WEP[model], "upd") for s in range(3)]
    return out
plan = [("go_syn_s0", "elem"), ("go_syn_s0", "box2el"), ("go_rel", "elem"), ("go_rel", "box2el"),
        ("foodon_syn_s0", "elem"), ("foodon_syn_s0", "box2el"), ("go_syn_s1", "elem"), ("go_syn_s1", "box2el"),
        ("go_syn_s2", "elem"), ("go_syn_s2", "box2el"), ("go_syn_s0", "elbe")]
os.makedirs("results/jobs", exist_ok=True); order = []
def emit(name, lines):
    open(f"results/jobs/{name}.txt", "w").write("\n".join(lines) + "\n"); order.append(f"results/jobs/{name}.txt")
for i in range(0, len(plan), 2):  # pairs of (data, model) blocks: e1+cold of both, then warm/prox of both
    pair = plan[i:i + 2]; A, B = [], []
    for d, m in pair:
        os.makedirs(f"runs2/{d}/{m}", exist_ok=True); a, b = core(d, m)
        A += a[:1] + b[:5] + a[1:]; B += b[5:]
    tag = "_".join(f"{d}-{m}" for d, m in pair)
    emit(f"v2_{i//2:02d}a_{tag}", A); emit(f"v2_{i//2:02d}b_{tag}", B)
emit("v2_99_dist", dist("go_syn_s0", "elem") + dist("go_syn_s0", "box2el"))
open("results/jobs/ORDER", "w").write("\n".join(order) + "\n"); print("\n".join(order))
