# The STET method

## The problem

An ontology-embedding model ranks candidate superclasses `D` for each query class `C` (candidate subsumptions
`C ⊑ D`). The top-K list for each query is what a curator reviews or a pipeline consumes. After a new ontology
release the model is retrained, and the new list differs from the deployed one. Part of the difference is
required by the release: a subsumption that is newly entailed should appear, and a candidate the new release
refutes should not. The rest is arbitrary: geometric EL embeddings are not identifiable, so different seeds,
and the same seed on a slightly different ontology, reach different but equally accurate solutions.

STET publishes the deployed list again except where the release, or a real gain in utility, justifies a change.

## Logical status

For each query and candidate, a sound reasoner (ELK for EL ontologies) run on both releases gives one of three
statuses: **entailed**, **refuted** (the subsumption contradicts the ontology, e.g. through disjointness), or
**undetermined** (open-world). STET uses two sets per query:

- `F` (*mandatory*): new entailments the retrained model ranks in its top K;
- `X` (*forbidden*): candidates the new release refutes.

## The update problem (P)

With `B` the deployed top-K list and `u` the retrained model's utility (higher is better):

```
minimise   |S \ B|
subject to |S| = K,  F ⊆ S,  S ∩ X = ∅,
           U(S) ≥ (1 − η) · U*_F,   U*_F = max{ U(S′) : |S′| = K, F ⊆ S′, S′ ∩ X = ∅ }
```

**Exact solver.** Sort the admissible deployed items and the outsiders by utility. Any optimal list contains `F`,
the best `K − |F| − j` deployed items and the best `j` outsiders for some `j`. Prefix sums give `U` for every `j`;
the smallest `j` meeting the tolerance is optimal. Total cost `O(n log n)` per query (Theorem S4 of the
supplement); `tests/test_update.py` checks it against brute force.

**Selector C+.** The simpler rule evaluated in the paper: solve (P) without `F`, then put `F` first and drop the
lowest-utility entrants to make room. Both are in `stet.update`.

## Guarantees

- Every new entailment in the retrained model's top K appears; no refuted candidate appears.
- Uptake of new entailments is never lower than the retrained model's.
- The published list never changes more than the retrained model's own list does (dominance corollary, tested).
- Utility is at least `(1 − η)` of the best admissible list.

## Choosing η

`η` is the share of utility you give up for stability. Fix it before looking at test results and report the
trade-off curve. In the paper (GO and FoodOn, ELEm, ELBE and Box²EL):

| η | Effect measured in the paper |
|---|---|
| 0.0005 | At least as accurate as the retrained model in 6 of 11 settings |
| 0.01 | Removes 87.5–98.8% of the churn; significant accuracy cost in 4 of 11 settings |

## What STET does not do

STET does not make a model more accurate, and it does not decide whether a suggestion is correct; curators do.
It does not measure curator time or downstream annotation quality.
