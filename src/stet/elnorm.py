"""Sound EL normalisation (replacement for mowl.ontology.normalize.ELNormalizer.normalize).

mOWL 2.1.0's ELNormalizer translates the ontology with one IntegerOntologyObjectFactoryImpl but passes a *new*
factory to jcel's OntologyNormalizer.  The fresh auxiliary classes the normaliser creates therefore receive integer ids
that collide with ids of named classes, and the reverse translation maps them onto unrelated named classes.  The
resulting GCI1/GCI3 axioms are not entailed by the input (e.g. ``∃part_of.C ⊑ C``).

Here jcel normalises with the translator's own factory, so fresh ids never collide.  We translate the normalised
integer axioms back ourselves: named classes/properties through the translation repository, fresh classes to IRIs
``http://ridinesy/aux#<h>`` where <h> is a structural hash of the fresh class's normalised axioms (3 rounds of
Weisfeiler-Lehman refinement with named classes as fixed labels).  The hash makes the names of auxiliary classes
that play the same role in two releases agree, so a warm start can reuse their embeddings; a hash collision inside one
ontology is resolved by a suffix, so distinct fresh classes are never merged.  Every output axiom is entailed by the
conservative extension of the input in which each fresh class is defined as jcel defines it.

Returns the same structure as mOWL: dict key -> list of simple objects with the attributes mOWL's GCI classes expose
(``subclass``, ``superclass``, ``left_subclass``, ``right_subclass``, ``object_property``, ``filler``), all strings.
"""
import hashlib, logging
from collections import defaultdict
from types import SimpleNamespace as NS
from java.util import HashSet
from java.lang import Integer as JInt
from de.tudresden.inf.lat.jcel.owlapi.translator import Translator
from de.tudresden.inf.lat.jcel.ontology.axiom.extension import IntegerOntologyObjectFactoryImpl
from de.tudresden.inf.lat.jcel.ontology.normalization import OntologyNormalizer
from mowl.ontology.normalize import ELNormalizer

AUX = "http://ridinesy/aux#"
TOP, BOT = "http://www.w3.org/2002/07/owl#Thing", "http://www.w3.org/2002/07/owl#Nothing"


def _h(s):
    return hashlib.sha1(s.encode()).hexdigest()[:16]


def normalize_sound(ontology, return_stats=False):
    ontology = ELNormalizer().preprocess_ontology(ontology)
    df = ontology.getOWLOntologyManager().getOWLDataFactory()
    fac = IntegerOntologyObjectFactoryImpl()
    tr = Translator(df, fac)
    axioms = HashSet(); axioms.addAll(ontology.getAxioms())
    tr.getTranslationRepository().addAxiomEntities(ontology)
    for o in ontology.getImportsClosure():
        axioms.addAll(o.getAxioms()); tr.getTranslationRepository().addAxiomEntities(o)
    norm = OntologyNormalizer().normalize(tr.translateSA(axioms), fac)
    repo = tr.getTranslationRepository(); em = fac.getEntityManager()
    top_id, bot_id = int(em.topClassId), int(em.bottomClassId)
    cache = {}

    def cls(i):
        i = int(i)
        if i in cache: return cache[i]
        if i == top_id: v = ("n", TOP)
        elif i == bot_id: v = ("n", BOT)
        else:
            o = repo.getOptOWLClass(JInt(i))
            v = ("n", str(o.get().toStringID())) if o.isPresent() else ("f", i)
        cache[i] = v; return v

    def prop(i):
        o = repo.getOptOWLObjectProperty(JInt(int(i)))
        return str(o.get().toStringID()) if o.isPresent() else None

    raw, stats = [], defaultdict(int)
    for ax in norm:
        t = str(ax.getClass().getSimpleName())
        if t.startswith("GCI0"):
            raw.append(("gci0", cls(ax.getSubClass()), cls(ax.getSuperClass())))
        elif t.startswith("GCI1"):
            raw.append(("gci1", cls(ax.getLeftSubClass()), cls(ax.getRightSubClass()), cls(ax.getSuperClass())))
        elif t.startswith("GCI2"):
            r = prop(ax.getPropertyInSuperClass())
            if r is None: stats["fresh_role"] += 1; continue
            raw.append(("gci2", cls(ax.getSubClass()), r, cls(ax.getClassInSuperClass())))
        elif t.startswith("GCI3"):
            r = prop(ax.getPropertyInSubClass())
            if r is None: stats["fresh_role"] += 1; continue
            raw.append(("gci3", r, cls(ax.getClassInSubClass()), cls(ax.getSuperClass())))
        else:
            stats["other_" + t] += 1

    # structural names for fresh classes (WL refinement)
    fresh = sorted({x[1] for a in raw for x in a[1:] if isinstance(x, tuple) and x[0] == "f"})
    occ = defaultdict(list)
    for j, a in enumerate(raw):
        for p, x in enumerate(a[1:]):
            if isinstance(x, tuple) and x[0] == "f": occ[x[1]].append((j, p))
    # Defining positions: jcel introduces F for a sub-expression E either as E ⊑ F (F is the superclass of a GCI1 or
    # GCI3) or as F ⊑ E (F is the subclass of a GCI0 or GCI2).  The name of F is a hash of its defining axioms (stable
    # when axioms that merely use F change between releases), followed by a hash of all its axioms when two fresh
    # classes share a definition.  Distinct fresh classes are never merged: merging those with identical definitions
    # is not sound in general (checked with ELK: it adds subsumptions between named classes).
    DEF = {"gci1": {2}, "gci3": {2}, "gci0": {0}, "gci2": {0}}
    defocc = {f: [(j, p) for j, p in occ[f] if p in DEF[raw[j][0]]] for f in fresh}

    def wl(which):
        lb = {f: "F" for f in fresh}
        def show(x, me, pos, q):
            if not isinstance(x, tuple): return x
            if x[0] == "n": return x[1]
            return "SELF" if (x[1] == me and q == pos) else ("F:" + lb[x[1]])
        for _ in range(3):
            lb = {f: _h("|".join(sorted(f"{raw[j][0]}({','.join(show(x, f, p, q) for q, x in enumerate(raw[j][1:]))})"
                                         for j, p in which(f)))) for f in fresh}
        return lb
    ldef = wl(lambda f: defocc[f] or occ[f]); lall = wl(lambda f: occ[f])
    cnt = defaultdict(int)
    for f in fresh: cnt[ldef[f]] += 1
    name, used = {}, defaultdict(int)
    for f in fresh:
        k = ldef[f] if cnt[ldef[f]] == 1 else ldef[f] + "_" + lall[f][:8]
        used[k] += 1
        name[f] = AUX + k + ("" if used[k] == 1 else f"_{used[k]}")
    stats["fresh_classes"] = len(fresh); stats["shared_definition"] = sum(v - 1 for v in cnt.values())
    stats["order_suffix"] = sum(v - 1 for v in used.values())

    def s(x): return x[1] if x[0] == "n" else name[x[1]]
    out = {k: [] for k in ("gci0", "gci1", "gci2", "gci3", "gci0_bot", "gci1_bot", "gci3_bot")}
    for a in raw:
        k = a[0]
        if k == "gci0":
            sub, sup = s(a[1]), s(a[2])
            if sup == TOP or sub == BOT or sub == sup: stats["trivial"] += 1; continue
            out["gci0_bot" if sup == BOT else "gci0"].append(NS(subclass=sub, superclass=sup))
        elif k == "gci1":
            l, r, sup = s(a[1]), s(a[2]), s(a[3])
            if sup == TOP: stats["trivial"] += 1; continue
            out["gci1_bot" if sup == BOT else "gci1"].append(NS(left_subclass=l, right_subclass=r, superclass=sup))
        elif k == "gci2":
            out["gci2"].append(NS(subclass=s(a[1]), object_property=a[2], filler=s(a[3])))
        else:
            sup = s(a[3])
            if sup == TOP: stats["trivial"] += 1; continue
            out["gci3_bot" if sup == BOT else "gci3"].append(NS(object_property=a[1], filler=s(a[2]), superclass=sup))
    for k in out:  # merged fresh classes can duplicate axioms
        seen, keep = set(), []
        for a in out[k]:
            t = tuple(sorted(vars(a).items()))
            if t not in seen: seen.add(t); keep.append(a)
        stats["duplicates_" + k] += len(out[k]) - len(keep); out[k] = keep
    stats["aux_names"] = len(set(name.values()))
    logging.info("normalize_sound: %s", dict(stats))
    return (out, dict(stats)) if return_stats else out


def aux_classes(g):
    """All auxiliary class IRIs used in a normalised ontology."""
    xs = set()
    for v in g.values():
        for a in v:
            for k in ("subclass", "superclass", "left_subclass", "right_subclass", "filler"):
                x = getattr(a, k, None)
                if x and x.startswith(AUX): xs.add(x)
    return xs
