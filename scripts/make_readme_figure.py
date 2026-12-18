"""Draw the stability-accuracy trade-off figure used in the README from results/v2/*.json.

python scripts/make_readme_figure.py docs/figures
Same data and points as Figure "eta" of the paper (written there by scripts/make_latex.py).
"""
import glob, json, os, sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = sys.argv[1] if len(sys.argv) > 1 else "docs/figures"
DN = {"go_syn_s0": "GO-s0", "go_syn_s1": "GO-s1", "go_syn_s2": "GO-s2",
      "foodon_syn_s0": "FoodOn", "go_rel2": "GO rel-B (real release)"}
ORDER = ["go_syn_s0", "go_syn_s1", "go_syn_s2", "foodon_syn_s0", "go_rel2"]
ETAS = ["0.0005", "0.002", "0.01", "0.05"]
MODELS = [("elem", "ELEm"), ("box2el", "Box\u00b2EL")]

D = {}
for f in glob.glob("results/v2/*__*.json"):
    k = os.path.basename(f)[:-5]
    if k.count("__") != 1 or k.split("__")[1] not in dict(MODELS):
        continue
    D[k] = json.load(open(f))

fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
marks = ["o", "s", "^", "D", "v"]
for ax, (m, title) in zip(axes, MODELS):
    for i, ds in enumerate(ORDER):
        d = D.get(f"{ds}__{m}")
        if not d or "cold" not in d.get("posthoc", {}):
            continue
        ph = d["posthoc"]["cold"]; h2 = ph["theta2"]["H10"]["mean"]
        pts = [(ph["theta2"]["J@10"]["mean"], 0.0)]
        pts += [(ph[f"Cplus_{e}"]["J@10"]["mean"], 100 * (ph[f"Cplus_{e}"]["H10"]["mean"] - h2)) for e in ETAS]
        pts.append((0.0, 100 * (d["theta1"]["test_H10"] - h2)))
        xs, ys = zip(*pts)
        ax.plot(xs, ys, marker=marks[i], ms=4.5, lw=1.6, label=DN[ds])
    ax.axhline(0, color="0.6", lw=0.8)
    ax.set_title(title)
    ax.set_xlabel("Churn vs deployed model (top-10 Jaccard distance)")
    ax.grid(alpha=0.25)
    ax.set_xlim(-0.02, 0.85)
axes[0].set_ylabel("Change in test Hits@10 vs retrained model (points)")
axes[1].legend(fontsize=8, loc="lower right")
fig.suptitle("Stability\u2013accuracy trade-off of STET on the cold retrain\n"
             "each line, right to left: retrained model, STET at \u03b7 = 0.0005, 0.002, 0.01, 0.05, deployed model", fontsize=9)
fig.tight_layout(rect=(0, 0, 1, 0.92))
os.makedirs(OUT, exist_ok=True)
for ext in ("svg", "png"):
    fig.savefig(os.path.join(OUT, f"eta_tradeoff.{ext}"), dpi=160)
print("written", OUT)
