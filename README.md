# STET

**STET** ("let it stand") keeps the ranked suggestions of an ontology-embedding model stable across ontology
releases. After a release, a retrained model changes many of its top suggestions for no logical reason. STET
publishes, for each query, the list that changes as little as possible while keeping every new entailment the
retrained model ranks in its top-K, dropping every candidate the new release refutes, and losing at most a
fraction `eta` of the retrained model's utility. The rule is exact and runs in O(n log n) per query.

Paper: R. Nour and A. Noor, *STET: Rashomon drift and minimum-churn updates for geometric ontology embeddings*
(manuscript under review).

## Install

```bash
pip install -e .            # the update rule; needs only numpy
pip install -e .[test] && pytest -q
```

## Use

```python
from stet import update, percentile_utility

u = percentile_utility(retrained_scores)           # {candidate: score}, lower score = more plausible
res = update(deployed=deployed_list,               # the deployed ranked list for this query
             utility=u, K=10,
             mandatory=new_entailments_in_top10,  # F: new entailments the retrained model ranks in its top-K
             forbidden=refuted_by_new_release,    # X: candidates the new release refutes
             eta=0.002)
res.selected, res.turnover, res.utility / res.best_utility
```

`update_cplus` is the simpler selector C+ evaluated in the paper. Any scorer can supply the utilities; the
logical status of each candidate (entailed, refuted, undetermined) comes from a sound reasoner run on both
releases (ELK for EL ontologies; see `scripts/prepare.py`).

## The five-step protocol

1. **Logical status**: classify both releases; compute entailed, refuted and undetermined candidates per query.
2. **Seed floor**: train at least five seeds on the old release; report top-K Jaccard distance between seeds.
3. **Update effect**: retrain on the new release; compare with the deployed model and with re-runs (exact test of `ridi-check`).
4. **Decision**: publish `update(...)` at an `eta` fixed in advance, with new entailments as `mandatory`, new refutations as `forbidden`.
5. **Report**: churn, test accuracy against the retrain, uptake of new entailments, refuted items listed, for every `eta`.

## Reproduce the paper

```bash
uv venv -p python3.12 venv && . venv/bin/activate
uv pip install -e .[experiments]
pip download --no-deps mowl-borg==2.1.0 && uv pip install --no-deps mowl_borg-2.1.0-py3-none-any.whl
# GO source at the pinned commits (115b1e6, 16fe256 of geneontology/go-ontology); FoodOn release of 2026-09-20
python scripts/prepare_go.py go.obo data/go_split.npz       # split, ELK closure, sound EL normalisation
python scripts/check_normalisation.py data/go_split.npz train   # ELK check: normal forms entail nothing new
python scripts/train.py --model elem --reg 0.1 --onto train --seed 0 --epochs 300 --out runs/elem_s0.pt
python scripts/runner.py $(cat results/jobs/ORDER)          # all training jobs (resumable)
scripts/analyze_all.sh                                      # per-block result files
python scripts/bootstrap_v2.py && python scripts/make_numbers.py   # intervals and every number in the paper
```

CPU only; one ELEm run takes about 5 to 8 minutes on four cores.

### Note on mOWL 2.1.0 normalisation

mOWL 2.1.0's `ELNormalizer` passes jcel a fresh object factory, so auxiliary classes collide with named
classes and about a third of the normalised axioms are not entailed by the input. `stet.elnorm` normalises with
jcel's own factory; `scripts/check_normalisation.py` verifies any normalised ontology against its source with ELK.

## License

MIT
