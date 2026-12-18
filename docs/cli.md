# Command-line tool

Installing the package provides `stet`:

```bash
stet update INPUT [-K 10] [--eta 0.01] [--selector exact|cplus] [--higher-is-better] [-o OUTPUT]
stet --version
```

## Input

JSON Lines (one query per line) or one JSON list of records. Use `-` to read standard input.

| Field | Required | Meaning |
|---|---|---|
| `query` | no | Identifier of the query class; echoed in the output. |
| `deployed` | yes | Deployed ranked list, best first (give more than K items if some may be forbidden). |
| `scores` | one of | Retrained model's raw scores for every admissible candidate; lower is better unless `--higher-is-better`. Converted with `percentile_utility`. |
| `utility` | one of | Utilities used as given; higher is better. |
| `mandatory` | no | New entailments that must appear. |
| `forbidden` | no | Candidates the new release refutes. |

## Output

One JSON record per query:

```json
{"query": "GO:Q1", "published": ["GO:A", "GO:C", "GO:B"], "turnover": 2, "utility_ratio": 1.0,
 "entrants": 1, "K": 3, "eta": 0.05, "selector": "exact"}
```

`turnover` counts suggestions not in the deployed top K; `utility_ratio` is the published list's utility over
the best admissible utility (at least `1 − eta`).

## Example

```bash
stet update examples/queries.jsonl -K 3 --eta 0.05
```
