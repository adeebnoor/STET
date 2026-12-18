"""Counts of newly entailed, lost-entailment and newly refuted (query, candidate) pairs for one dataset.
Refuted: C ⊓ D ⊑ ⊥ via a told disjointness A ⊓ B ⊑ ⊥ with C ⊑ A and D ⊑ B (or swapped), using the deductive closures."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from stet.data import GOData
from stet.evaluate import known_sets
name, qfile = sys.argv[1], sys.argv[2]
d = GOData(f"data/{name}.npz"); Q = np.load(qfile)["Q"].tolist()
raw = np.load(f"data/{name}.npz")
out = {}
E = {}
for ver, pref in (("1", "train"), ("2", "upd")):
    ent = known_sets(d.closure(pref)); E[ver] = ent
    sub = {}  # superclasses incl. self
    bot = raw[f"{pref}_gci1_bot"]
    disj = [tuple(map(int, x)) for x in bot] if bot.size else []
    # classes below A: invert closure
    below = {}
    for c, sups in ent.items():
        for s in sups: below.setdefault(s, set()).add(c)
    ref = {}
    for q in Q:
        sq = ent.get(q, set()) | {q}; r = set()
        for a, b in disj:
            if a in sq: r |= below.get(b, set()) | {b}
            if b in sq: r |= below.get(a, set()) | {a}
        ref[q] = r
    E["R" + ver] = ref
n = lambda f: int(sum(len(f(q)) for q in Q))
out["queries"] = len(Q)
out["newly_entailed"] = n(lambda q: E["2"].get(q, set()) - E["1"].get(q, set()))
out["lost_entailment"] = n(lambda q: E["1"].get(q, set()) - E["2"].get(q, set()))
out["newly_refuted"] = n(lambda q: E["R2"][q] - E["R1"][q])
out["refuted_v1"] = n(lambda q: E["R1"][q]); out["refuted_v2"] = n(lambda q: E["R2"][q])
out["told_disjointness_axioms"] = int(raw["train_gci1_bot"].shape[0])
print(json.dumps(out))
