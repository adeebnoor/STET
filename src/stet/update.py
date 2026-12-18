"""STET decision-level update: minimum-churn top-K lists with mandatory and forbidden sets.

Problem (P), for one query:

    minimise   |S \\ B|
    subject to |S| = K,  F <= S,  S <= V \\ X,  U(S) >= (1 - eta) * max{U(S') : |S'| = K, F <= S' <= V \\ X}

where B is the deployed top-K list, u the retrained model's utility for each candidate
(higher is better), U(S) the sum of u over S, F the mandatory set (new entailments the
update requires) and X the forbidden set (candidates the new ontology refutes).

`update` solves (P) exactly in O(n log n) (Theorem "exact" of the paper).
`update_cplus` is the simpler selector C+ used in the experiments.
Both depend only on numpy and on nothing model-specific: any scorer can supply `utility`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Hashable, Iterable, Mapping, Sequence

import numpy as np

__all__ = ["UpdateResult", "update", "update_cplus", "percentile_utility"]


@dataclass(frozen=True)
class UpdateResult:
    selected: list            # the published list: F first, then kept deployed items, then entrants (each by decreasing utility)
    turnover: int             # |S \ B|, suggestions the reviewer has not seen before
    utility: float            # U(S)
    best_utility: float       # U*_F, the best utility of any feasible K-list containing F
    entrants: int             # j*, outsiders admitted beyond the forced part of F


def percentile_utility(scores: Mapping[Hashable, float], lower_is_better: bool = True) -> dict:
    """Map raw scores to percentile utilities in [0, 1) (1 = best), ties broken by identifier."""
    items = sorted(scores, key=lambda c: (scores[c] if lower_is_better else -scores[c], str(c)))
    n = len(items)
    return {c: (n - 1 - i) / n for i, c in enumerate(items)}


def _order(items: Iterable, u: Mapping) -> list:
    """Decreasing utility, deterministic tie-break by identifier."""
    return sorted(items, key=lambda c: (-u[c], str(c)))


def _check(deployed, utility, K, mandatory, forbidden, eta):
    if not 0 <= eta < 1 + 1e-12:
        raise ValueError("eta must lie in [0, 1]")
    X = set(forbidden or ())
    V = [c for c in utility if c not in X]
    F = list(dict.fromkeys(c for c in (mandatory or ()) if c not in X))
    missing = [c for c in F if c not in utility]
    if missing:
        raise KeyError(f"mandatory items without utility: {missing[:5]}")
    if len(F) > K:
        raise ValueError(f"|F|={len(F)} exceeds K={K}")
    if len(V) < K:
        raise ValueError(f"only {len(V)} admissible candidates for K={K}")
    return list(deployed), V, F, X


def update(deployed: Sequence[Hashable], utility: Mapping[Hashable, float], K: int,
           mandatory: Iterable[Hashable] = (), forbidden: Iterable[Hashable] = (),
           eta: float = 0.01) -> UpdateResult:
    """Exact solution of (P).

    deployed  : the deployed ranked list; B is its first K items. Items in `forbidden` leave and the
                next deployed items take their places as defaults (pass more than K items for that).
    utility   : candidate -> utility under the retrained model, for every admissible candidate
    K         : list length
    mandatory : F, items that must appear (e.g. new entailments in the retrained model's top-K)
    forbidden : X, items that must not appear (e.g. candidates refuted by the new ontology)
    eta       : tolerance on utility loss relative to the best list containing F
    """
    B, V, F, X = _check(deployed, utility, K, mandatory, forbidden, eta)
    Fset = set(F)
    B0 = set(B[:K])                                   # turnover is measured against the deployed top-K
    Bset = set([c for c in B if c in utility and c not in X][:K])   # refuted items leave; next deployed items move up
    Bbar = _order([c for c in Bset if c not in Fset], utility)
    W = _order([c for c in V if c not in Bset and c not in Fset], utility)
    kp = K - len(F)
    uF = float(sum(utility[c] for c in F))
    pb = np.concatenate(([0.0], np.cumsum([utility[c] for c in Bbar])))
    pw = np.concatenate(([0.0], np.cumsum([utility[c] for c in W])))
    js = [j for j in range(0, min(kp, len(W)) + 1) if kp - j <= len(Bbar)]
    U = np.array([uF + pb[kp - j] + pw[j] for j in js])
    best = float(U.max())
    jstar = js[int(np.flatnonzero(U >= (1 - eta) * best - 1e-12)[0])]
    kept, entrants = Bbar[:kp - jstar], W[:jstar]
    S = _order(F, utility) + kept + entrants
    return UpdateResult(S, len([c for c in S if c not in B0]), float(U[js.index(jstar)]), best, jstar)


def update_cplus(deployed: Sequence[Hashable], utility: Mapping[Hashable, float], K: int,
                 mandatory: Iterable[Hashable] = (), forbidden: Iterable[Hashable] = (),
                 eta: float = 0.01) -> UpdateResult:
    """Selector C+ as evaluated in the paper: solve (P) with F empty (selector C0), then put F
    first and fill the remaining K-|F| places from the C0 list in its order (kept items first,
    entrants last), so that the lowest-utility entrants give way to F."""
    B, V, F, X = _check(deployed, utility, K, mandatory, forbidden, eta)
    c0 = update(B, utility, K, (), X, eta)
    Fset = set(F)
    rest = [c for c in c0.selected if c not in Fset]
    S = _order(F, utility) + rest[:K - len(F)]
    B0 = set(B[:K])
    best = update(B, utility, K, F, X, 0.0).best_utility
    return UpdateResult(S, len([c for c in S if c not in B0]), float(sum(utility[c] for c in S)), best,
                        len([c for c in S if c not in B0 and c not in Fset]))
