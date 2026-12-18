"""Prepare the GO subsumption benchmark for STET.

Input : go.obo (go-edit.obo from geneontology/go-ontology with import lines and taxon
        constraints stripped; see README).
Output: data/go_split.npz + vocab json.

Split protocol (in the spirit of the mOWL GO-subsumption benchmark):
  * S = asserted SubClassOf(A, B) with A, B named GO classes.
  * Randomly withhold 10% test, 10% valid, 10% "update" (Delta: knowledge added by the update).
  * O_train  = O \ (test u valid u Delta);  O_update = O_train u Delta.
  * ELK classifies O_train and O_update; we store the named-GO superclass closure of each.
  * Test axioms still entailed by O_train are flagged (deductive), the rest are inductive.
"""
import sys, json, random, numpy as np, mowl
mowl.init_jvm("12g")
from java.io import File
from java.util import HashSet
from org.semanticweb.owlapi.apibinding import OWLManager
from org.semanticweb.owlapi.model import AxiomType, ClassExpressionType
from org.semanticweb.elk.owlapi import ElkReasonerFactory
from mowl.ontology.normalize import ELNormalizer

src, out = sys.argv[1], sys.argv[2]
rng = random.Random(0)
man = OWLManager.createOWLOntologyManager()
ont = man.loadOntologyFromOntologyDocument(File(src))
df = man.getOWLDataFactory()
print("axioms", ont.getAxiomCount())

def is_go(c):
    return c.getClassExpressionType() == ClassExpressionType.OWL_CLASS and "GO_" in str(c.asOWLClass().toStringID())

S = [ax for ax in ont.getAxioms(AxiomType.SUBCLASS_OF) if is_go(ax.getSubClass()) and is_go(ax.getSuperClass())]
S.sort(key=lambda a: str(a))
rng.shuffle(S)
n = len(S); k = n // 10
test, valid, delta = S[:k], S[k:2*k], S[2*k:3*k]
print("atomic GO subsumptions", n, "test/valid/delta", k)

def jset(xs):
    h = HashSet()
    for x in xs: h.add(x)
    return h
man.removeAxioms(ont, jset(test + valid + delta))
classes = sorted(str(c.toStringID()) for c in ont.getClassesInSignature() )
go_classes = [c for c in classes if "GO_" in c]
cid = {c: i for i, c in enumerate(classes)}

def closure(o, tag):
    r = ElkReasonerFactory().createReasoner(o); r.precomputeInferences()
    pairs = []
    unsat = set(str(c.toStringID()) for c in r.getUnsatisfiableClasses().getEntitiesMinusBottom())
    for c in o.getClassesInSignature():
        s = str(c.toStringID())
        if "GO_" not in s: continue
        for d in r.getSuperClasses(c, False).getFlattened():
            t = str(d.toStringID())
            if "GO_" in t and t in cid: pairs.append((cid[s], cid[t]))
    r.dispose(); print(tag, "entailed GO pairs", len(pairs), "unsat", len(unsat))
    return np.array(pairs, dtype=np.int32)

def to_idx(axs):
    return np.array([(cid[str(a.getSubClass().asOWLClass().toStringID())], cid[str(a.getSuperClass().asOWLClass().toStringID())]) for a in axs if str(a.getSubClass().asOWLClass().toStringID()) in cid and str(a.getSuperClass().asOWLClass().toStringID()) in cid], dtype=np.int32)

def normalize(o, tag):
    g = ELNormalizer().normalize(o)
    rels = sorted({x.object_property for key in ("gci2", "gci3", "gci3_bot") for x in g[key]})
    return g, rels

clos_train = closure(ont, "O_train")
g_train, rels_tr = normalize(ont, "O_train")
man.addAxioms(ont, jset(delta))
clos_upd = closure(ont, "O_update")
g_upd, rels_up = normalize(ont, "O_update")
rels = sorted(set(rels_tr) | set(rels_up)); rid = {r: i for i, r in enumerate(rels)}

def pack(g):
    arr = {}
    def c(x):
        return cid.get(x, -1)
    arr["gci0"] = np.array([(c(x.subclass), c(x.superclass)) for x in g["gci0"]], np.int64).reshape(-1, 2)
    arr["gci1"] = np.array([(c(x.left_subclass), c(x.right_subclass), c(x.superclass)) for x in g["gci1"]], np.int64).reshape(-1, 3)
    arr["gci2"] = np.array([(c(x.subclass), rid[x.object_property], c(x.filler)) for x in g["gci2"]], np.int64).reshape(-1, 3)
    arr["gci3"] = np.array([(rid[x.object_property], c(x.filler), c(x.superclass)) for x in g["gci3"]], np.int64).reshape(-1, 3)
    arr["gci0_bot"] = np.array([c(x.subclass) for x in g["gci0_bot"]], np.int64)
    arr["gci1_bot"] = np.array([(c(x.left_subclass), c(x.right_subclass)) for x in g["gci1_bot"]], np.int64).reshape(-1, 2)
    for kk, v in arr.items():
        if v.ndim == 2 and kk not in ("gci2", "gci3"): assert (v >= 0).all(), kk
    return arr

ptr, pup = pack(g_train), pack(g_upd)
for kk in ptr: print(kk, len(ptr[kk]), len(pup[kk]))
test_i, valid_i, delta_i = to_idx(test), to_idx(valid), to_idx(delta)
tr_set = set(map(tuple, clos_train.tolist()))
test_entailed = np.array([tuple(p) in tr_set for p in test_i.tolist()])
up_set = set(map(tuple, clos_upd.tolist()))
test_entailed_upd = np.array([tuple(p) in up_set for p in test_i.tolist()])
print("test entailed by O_train", test_entailed.mean(), "by O_update", test_entailed_upd.mean())
np.savez_compressed(out, **{"train_" + kk: v for kk, v in ptr.items()}, **{"upd_" + kk: v for kk, v in pup.items()},
    test=test_i, valid=valid_i, delta=delta_i, clos_train=clos_train, clos_upd=clos_upd,
    test_entailed=test_entailed, test_entailed_upd=test_entailed_upd,
    go_mask=np.array(["GO_" in c for c in classes]))
json.dump({"classes": classes, "relations": rels}, open(out.replace(".npz", "_vocab.json"), "w"))
