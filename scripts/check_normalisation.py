"""Check a prepared dataset: rebuild an OWL ontology from the normalised training GCIs, classify it with ELK and compare
its named-class (prefix) closure with the closure of the source ontology stored in the npz (clos_train / clos_upd).
Equal closures => the normalised axioms are a conservative, sound and complete (for atomic subsumptions) rewrite."""
import sys, json, numpy as np, mowl
mowl.init_jvm("10g")
from org.semanticweb.owlapi.apibinding import OWLManager
from org.semanticweb.owlapi.model import IRI
from org.semanticweb.elk.owlapi import ElkReasonerFactory
from java.util import HashSet
npz, part = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "train"
d = np.load(npz); V = json.load(open(npz.replace(".npz", "_vocab.json"))); C, R = V["classes"], V["relations"]
P = "GO_" if "go" in npz.split("/")[-1] else sys.argv[3]
man = OWLManager.createOWLOntologyManager(); o = man.createOntology(IRI.create("http://chk/o")); df = man.getOWLDataFactory()
cl = [df.getOWLClass(IRI.create(c)) for c in C]; rl = [df.getOWLObjectProperty(IRI.create(r)) for r in R]
NOTHING = df.getOWLNothing(); ax = HashSet()
def inter(a, b):
    h = HashSet(); h.add(cl[a]); h.add(cl[b]); return df.getOWLObjectIntersectionOf(h)
for a, b in d[f"{part}_gci0"]: ax.add(df.getOWLSubClassOfAxiom(cl[a], cl[b]))
for a, b, c in d[f"{part}_gci1"]: ax.add(df.getOWLSubClassOfAxiom(inter(a, b), cl[c]))
for a, r, b in d[f"{part}_gci2"]: ax.add(df.getOWLSubClassOfAxiom(cl[a], df.getOWLObjectSomeValuesFrom(rl[r], cl[b])))
for r, a, b in d[f"{part}_gci3"]: ax.add(df.getOWLSubClassOfAxiom(df.getOWLObjectSomeValuesFrom(rl[r], cl[a]), cl[b]))
for a in d[f"{part}_gci0_bot"]: ax.add(df.getOWLSubClassOfAxiom(cl[a], NOTHING))
for a, b in d[f"{part}_gci1_bot"]: ax.add(df.getOWLSubClassOfAxiom(inter(a, b), NOTHING))
man.addAxioms(o, ax)
for c in cl: man.addAxiom(o, df.getOWLDeclarationAxiom(c))
r = ElkReasonerFactory().createReasoner(o); r.precomputeInferences()
cid = {c: i for i, c in enumerate(C)}; pairs = set()
for i, c in enumerate(C):
    if P not in c: continue
    for s in r.getSuperClasses(cl[i], False).getFlattened():
        t = str(s.toStringID())
        if P in t and t in cid: pairs.add((i, cid[t]))
ref = set(map(tuple, d["clos_train" if part == "train" else "clos_upd"].tolist()))
print(json.dumps({"file": npz, "part": part, "normalised_closure": len(pairs), "source_closure": len(ref),
                  "unsound (in normalised, not in source)": len(pairs - ref), "lost (in source, not in normalised)": len(ref - pairs),
                  "unsat": int(r.getUnsatisfiableClasses().getEntitiesMinusBottom().size())}), flush=True)
