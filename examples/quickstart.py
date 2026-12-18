"""Minimal STET example: one query, toy scores. Run: python examples/quickstart.py"""
from stet import percentile_utility, update, update_cplus

# Retrained model's scores for one query (lower = more plausible, e.g. an embedding distance)
scores = {"GO:A": 0.12, "GO:B": 0.15, "GO:C": 0.31, "GO:D": 0.33, "GO:E": 0.40, "GO:F": 0.52}
utility = percentile_utility(scores)

deployed = ["GO:C", "GO:D", "GO:F", "GO:E"]  # what the curator saw on the previous release, best first
retrained_top3 = sorted(scores, key=scores.get)[:3]

for eta in (0.0, 0.05, 0.2):
    res = update(deployed, utility, K=3, mandatory=["GO:A"], forbidden=["GO:F"], eta=eta)
    print(f"eta={eta:<4}  published={res.selected}  new to curator={res.turnover}  "
          f"utility kept={res.utility / res.best_utility:.3f}")

print("retrained model's own top 3:", retrained_top3)
print("C+ selector at eta=0.05:   ", update_cplus(deployed, utility, 3, ["GO:A"], ["GO:F"], 0.05).selected)
