# Python API

```python
from stet import update, update_cplus, percentile_utility, UpdateResult
```

## `update(deployed, utility, K, mandatory=(), forbidden=(), eta=0.01) -> UpdateResult`

Exact solution of the update problem (P) for one query.

| Parameter | Type | Meaning |
|---|---|---|
| `deployed` | sequence | The deployed ranked list, best first. Turnover is measured against its first `K` items. Pass more than `K` items: if a deployed item is forbidden, the next deployed items take its place as defaults. |
| `utility` | mapping | Candidate → utility under the retrained model, **higher is better**, for every admissible candidate. Use `percentile_utility` to convert raw scores. |
| `K` | int | Length of the published list. |
| `mandatory` | iterable | `F`: items that must appear, typically the new entailments the retrained model ranks in its top `K`. At most `K` items. |
| `forbidden` | iterable | `X`: items that must not appear, typically candidates the new release refutes. |
| `eta` | float in [0, 1] | Tolerated loss of utility relative to the best admissible list containing `F`. `0` returns a best-utility list that changes as little as possible. |

Raises `ValueError` if `|F| > K`, if fewer than `K` admissible candidates exist, or if `eta` is outside [0, 1];
`KeyError` if a mandatory item has no utility.

## `update_cplus(...)`

Same signature. The selector C+ evaluated in the paper: solve (P) without `F`, then put `F` first and fill the
remaining places from that list in order.

## `UpdateResult`

| Field | Meaning |
|---|---|
| `selected` | The published list: `F` first, then kept deployed items, then entrants, each by decreasing utility. |
| `turnover` | `|S \ B|`, suggestions the curator has not seen in the deployed top `K`. |
| `utility` | `U(S)`, the summed utility of the published list. |
| `best_utility` | `U*_F`, the best utility of any admissible list containing `F`. |
| `entrants` | Outsiders admitted beyond the mandatory items. |

## `percentile_utility(scores, lower_is_better=True) -> dict`

Maps raw scores to utilities in [0, 1) by rank (1 = best), ties broken by identifier. Use it when scores are
distances or energies (`lower_is_better=True`) or similarities (`False`).

## Other modules

- `stet.churn`: top-K Jaccard distance, changed fraction, churn split by logical status, Procrustes residuals.
- `stet.elnorm`: sound EL normalisation with jcel's own data factory (requires the `experiments` extra and Java).
- `stet.models`, `stet.data`, `stet.evaluate`: the ELEm, ELBE and Box²EL training and evaluation code used in
  the paper (requires the `experiments` extra).
