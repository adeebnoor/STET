"""Build a STET update benchmark from an EL ontology.

synthetic : python scripts/prepare.py synthetic ONT.obo|owl OUT.npz --prefix GO_ --split-seed 0
            S = asserted atomic SubClassOf(A,B), A,B with IRI containing PREFIX. Withhold 10% test, 10% valid,
            10% Delta.  O1 = O minus all three;  O2 = O1 + Delta.
release   : python scripts/prepare.py release OLD NEW OUT.npz --prefix GO_ --split-seed 0
            S_old, S_new as above. test/valid = 10%/10% of S_old & S_new (present in both releases).
            O1 = OLD minus test/valid;  O2 = NEW minus test/valid.  Delta = everything that differs.
Both: ELK closure of O1 and O2 restricted to PREFIX classes, sound jcel normalisation (stet.elnorm; mOWL 2.1.0's ELNormalizer is unsound), shared class index.
"""
import sys, json, random, argparse, numpy as np, mowl
mowl.init_jvm("12g")
from java.io import File
from java.util import HashSet
from org.semanticweb.owlapi.apibinding import OWLManager
from org.semanticweb.owlapi.model import AxiomType, ClassExpressionType
from org.semanticweb.elk.owlapi import ElkReasonerFactory
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__file__), '..', 'src'))
from stet.elnorm import normalize_sound, aux_classes

ap = argparse.ArgumentParser(); ap.add_argument("mode"); ap.add_argument("files", nargs="+")
ap.add_argument("--prefix", default="GO_"); ap.add_argument("--split-seed", type=int, default=0)
a = ap.parse_args(); P = a.prefix; rng = random.Random(a.split_seed)
out = a.files[-1]
def load(path):
    man = OWLManager.createOWLOntologyManager(); return man, man.loadOntologyFromOntologyDocument(File(path))
def sid(c): return str(c.asOWLClass().toStringID())
def ok(c): return c.getClassExpressionType() == ClassExpressionType.OWL_CLASS and P in sid(c)
def atomic(o):
    xs = [ax for ax in o.getAxioms(AxiomType.SUBCLASS_OF) if ok(ax.getSubClass()) and ok(ax.getSuperClass())]
    return {(sid(x.getSubClass()), sid(x.getSuperClass())): x for x in xs}
def jset(xs):
    h = HashSet()
    for x in xs: h.add(x)
    return h
if a.mode == "synthetic":
    man1, o1 = load(a.files[0]); S = atomic(o1); keys = sorted(S); rng.shuffle(keys); k = len(keys) // 10
    test, valid, delta = keys[:k], keys[k:2*k], keys[2*k:3*k]
    man1.removeAxioms(o1, jset([S[x] for x in test + valid + delta]))
    man2, o2 = load(a.files[0]); man2.removeAxioms(o2, jset([S[x] for x in test + valid]))
    info = {"mode": "synthetic", "n_atomic": len(keys), "delta_added": len(delta), "delta_removed": 0}
else:
    man1, o1 = load(a.files[0]); man2, o2 = load(a.files[1]); S1, S2 = atomic(o1), atomic(o2)
    both = sorted(set(S1) & set(S2)); rng.shuffle(both); k = len(both) // 10
    test, valid = both[:k], both[k:2*k]
    man1.removeAxioms(o1, jset([S1[x] for x in test + valid])); man2.removeAxioms(o2, jset([S2[x] for x in test + valid]))
    delta = sorted(set(S2) - set(S1))
    ax1, ax2 = set(str(x) for x in o1.getAxioms()), set(str(x) for x in o2.getAxioms())
    info = {"mode": "release", "old": a.files[0], "new": a.files[1], "n_atomic_old": len(S1), "n_atomic_new": len(S2),
            "atomic_added": len(delta), "atomic_removed": len(set(S1) - set(S2)), "axioms_added": len(ax2 - ax1), "axioms_removed": len(ax1 - ax2)}
classes = sorted({str(c.toStringID()) for o in (o1, o2) for c in o.getClassesInSignature()})
cid = {c: i for i, c in enumerate(classes)}
def closure(o, tag):
    r = ElkReasonerFactory().createReasoner(o); r.precomputeInferences(); pairs = []
    for c in o.getClassesInSignature():
        s = str(c.toStringID())
        if P not in s: continue
        for d in r.getSuperClasses(c, False).getFlattened():
            t = str(d.toStringID())
            if P in t and t in cid: pairs.append((cid[s], cid[t]))
    n_unsat = r.getUnsatisfiableClasses().getEntitiesMinusBottom().size(); r.dispose()
    print(tag, "entailed pairs", len(pairs), "unsat", n_unsat, flush=True); return np.array(pairs, np.int32).reshape(-1, 2)
c1, c2 = closure(o1, "O1"), closure(o2, "O2")
(g1, st1), (g2, st2) = normalize_sound(o1, True), normalize_sound(o2, True)
aux = sorted(aux_classes(g1) | aux_classes(g2)); classes = classes + aux; cid = {c: i for i, c in enumerate(classes)}
info |= {"norm_O1": st1, "norm_O2": st2, "aux_classes": len(aux), "named_classes": len(classes) - len(aux)}
rels = sorted({x.object_property for g in (g1, g2) for key in ("gci2", "gci3") for x in g[key]}); rid = {r: i for i, r in enumerate(rels)}
def pack(g):
    c = lambda x: cid.get(x, -1); A = {}
    A["gci0"] = np.array([(c(x.subclass), c(x.superclass)) for x in g["gci0"]], np.int64).reshape(-1, 2)
    A["gci1"] = np.array([(c(x.left_subclass), c(x.right_subclass), c(x.superclass)) for x in g["gci1"]], np.int64).reshape(-1, 3)
    A["gci2"] = np.array([(c(x.subclass), rid[x.object_property], c(x.filler)) for x in g["gci2"]], np.int64).reshape(-1, 3)
    A["gci3"] = np.array([(rid[x.object_property], c(x.filler), c(x.superclass)) for x in g["gci3"]], np.int64).reshape(-1, 3)
    A["gci0_bot"] = np.array([c(x.subclass) for x in g["gci0_bot"]], np.int64)
    A["gci1_bot"] = np.array([(c(x.left_subclass), c(x.right_subclass)) for x in g["gci1_bot"]], np.int64).reshape(-1, 2)
    for kk in A:  # drop rows referring to entities outside the shared index (should not happen)
        if A[kk].ndim == 2: A[kk] = A[kk][(A[kk] >= 0).all(1)]
    return A
p1, p2 = pack(g1), pack(g2)
idx = lambda ks: np.array([(cid[x], cid[y]) for x, y in ks if x in cid and y in cid], np.int32).reshape(-1, 2)
test_i, valid_i, delta_i = idx(test), idx(valid), idx(delta)
s1 = set(map(tuple, c1.tolist())); s2 = set(map(tuple, c2.tolist()))
info |= {"classes": len(classes), "relations": len(rels), "test": len(test_i), "valid": len(valid_i),
         "closure_O1": len(s1), "closure_O2": len(s2), "closure_added": len(s2 - s1), "closure_removed": len(s1 - s2),
         "test_entailed_O1": float(np.mean([tuple(p) in s1 for p in test_i.tolist()])), "gcis_O1": {k: len(v) for k, v in p1.items()}, "gcis_O2": {k: len(v) for k, v in p2.items()}}
print(json.dumps(info))
np.savez_compressed(out, **{"train_" + k: v for k, v in p1.items()}, **{"upd_" + k: v for k, v in p2.items()},
    test=test_i, valid=valid_i, delta=delta_i, clos_train=c1, clos_upd=c2,
    test_entailed=np.array([tuple(p) in s1 for p in test_i.tolist()]), test_entailed_upd=np.array([tuple(p) in s2 for p in test_i.tolist()]),
    go_mask=np.array([P in c for c in classes]))
json.dump({"classes": classes, "relations": rels, "info": info}, open(out.replace(".npz", "_vocab.json"), "w"))
