"""Command-line interface: apply the STET update rule to a file of queries.

    stet update queries.jsonl -K 10 --eta 0.01 -o published.jsonl

Input: JSON Lines (one query per line) or a JSON list of the same records. Each record holds

    query      identifier of the query class (any string)
    deployed   the deployed ranked list for this query, best first (give more than K items so that
               refuted items can be replaced by the next deployed ones)
    scores     {candidate: score} from the retrained model, for every admissible candidate
               (lower is better unless --higher-is-better), or
    utility    {candidate: utility} in place of scores, higher is better, used as given
    mandatory  optional list F: new entailments that must appear (e.g. those the retrained model ranks in its top K)
    forbidden  optional list X: candidates the new ontology release refutes

Output: one JSON record per query with the published list and its turnover and utility ratio.
"""
from __future__ import annotations

import argparse
import json
import sys

from . import __version__
from .update import percentile_utility, update, update_cplus


def _records(path):
    fh = sys.stdin if path == "-" else open(path, encoding="utf-8")
    with fh:
        text = fh.read()
    text = text.strip()
    if not text:
        return []
    if text[0] == "[":
        return json.loads(text)
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _run_update(args) -> int:
    select = update if args.selector == "exact" else update_cplus
    out = sys.stdout if args.output == "-" else open(args.output, "w", encoding="utf-8")
    n = 0
    with out:
        for i, rec in enumerate(_records(args.input)):
            q = rec.get("query", i)
            if "utility" in rec:
                u = {str(k): float(v) for k, v in rec["utility"].items()}
            elif "scores" in rec:
                u = percentile_utility({str(k): float(v) for k, v in rec["scores"].items()},
                                       lower_is_better=not args.higher_is_better)
            else:
                raise SystemExit(f"query {q}: give 'scores' or 'utility'")
            res = select(deployed=[str(c) for c in rec["deployed"]], utility=u, K=args.K,
                         mandatory=[str(c) for c in rec.get("mandatory", [])],
                         forbidden=[str(c) for c in rec.get("forbidden", [])], eta=args.eta)
            out.write(json.dumps({
                "query": q, "published": res.selected, "turnover": res.turnover,
                "utility_ratio": round(res.utility / res.best_utility, 6) if res.best_utility else None,
                "entrants": res.entrants, "K": args.K, "eta": args.eta, "selector": args.selector,
            }) + "\n")
            n += 1
    print(f"stet: {n} queries written", file=sys.stderr)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="stet", description="STET: minimum-churn, status-aware updates of ranked ontology suggestions.")
    p.add_argument("--version", action="version", version=f"stet {__version__}")
    sub = p.add_subparsers(dest="command", required=True)
    u = sub.add_parser("update", help="publish updated top-K lists for a file of queries")
    u.add_argument("input", help="JSON Lines or JSON list of query records ('-' for stdin)")
    u.add_argument("-K", type=int, default=10, help="list length (default 10)")
    u.add_argument("--eta", type=float, default=0.01, help="tolerated utility loss relative to the best admissible list (default 0.01)")
    u.add_argument("--selector", choices=["exact", "cplus"], default="exact",
                   help="exact: optimal solution of problem (P); cplus: the selector C+ evaluated in the paper")
    u.add_argument("--higher-is-better", action="store_true", help="treat 'scores' as higher-is-better")
    u.add_argument("-o", "--output", default="-", help="output JSON Lines file (default stdout)")
    u.set_defaults(func=_run_update)
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
