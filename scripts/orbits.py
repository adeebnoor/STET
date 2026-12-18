"""Structural symmetry orbits of an ontology (Theorem 2 of theory/framework.md).

Two classes X, Y are interchangeable if swapping them maps the normalised TBox onto itself. We use the
sufficient condition: X and Y never occur in the same axiom, and their axiom "signatures" (every axiom
containing the class, with the class replaced by a placeholder) are identical as multisets. Orbits are the
equivalence classes of this relation (each is a set of pairwise interchangeable classes, so every permutation
of it is an automorphism of the TBox).

Usage: python scripts/orbits.py data/go_syn_s0.npz [train|upd]  -> data/<name>_orbits_<which>.npz
"""
import sys, numpy as np
from collections import defaultdict
path = sys.argv[1]; which = sys.argv[2] if len(sys.argv) > 2 else "train"
d = np.load(path); pre = which + "_"
CLS = {"gci0": (0, 1), "gci1": (0, 1, 2), "gci2": (0, 2), "gci3": (1, 2), "gci1_bot": (0, 1)}
sig = defaultdict(list); co = defaultdict(set)
for k, cols in CLS.items():
    A = d[pre + k]
    for row in A.tolist():
        cs = [row[c] for c in cols]
        for c in set(cs):
            # placeholder -1 for the class itself; keep axiom type and other entries (relations stay)
            sig[c].append((k, tuple(-1 if (j in cols and row[j] == c) else row[j] for j in range(len(row)))))
            co[c].update(x for x in cs if x != c)
mask = d["go_mask"]
groups = defaultdict(list)
for c, s in sig.items():
    if mask[c]: groups[tuple(sorted(s))].append(c)
orbits = []
for g in groups.values():
    if len(g) < 2: continue
    # split by co-occurrence: greedily keep a maximal subset with no two members sharing an axiom
    rest = sorted(g)
    while len(rest) >= 2:
        orb, left = [], []
        for c in rest:
            (left if any(c in co[o] for o in orb) else orb).append(c)
        if len(orb) >= 2: orbits.append(orb)
        rest = left if len(left) < len(rest) else []
sizes = np.array([len(o) for o in orbits])
lab = np.full(len(mask), -1, np.int64)
for i, o in enumerate(orbits): lab[o] = i
n_in = int(sizes.sum()) if len(sizes) else 0
print(f"{path} [{which}]: {len(orbits)} orbits, {n_in} classes in non-trivial orbits "
      f"({n_in / mask.sum():.1%} of prefix classes), sizes: max {sizes.max() if len(sizes) else 0}, mean {sizes.mean() if len(sizes) else 0:.2f}")
np.savez_compressed(path.replace(".npz", f"_orbits_{which}.npz"), orbit_of=lab, sizes=sizes)
