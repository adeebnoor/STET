<h1 align="center">STET</h1>

<p align="center">
<b>Keep embedding-based curation suggestions stable across bio-ontology releases.</b><br>
<i>stet</i> (Latin, "let it stand"): the proofreader's mark for keeping text that was marked for change.
</p>

<p align="center">
<a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-blue.svg"></a>
<img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-blue.svg">
<a href="https://github.com/adeebnoor/STET/actions/workflows/tests.yml"><img alt="Tests" src="https://github.com/adeebnoor/STET/actions/workflows/tests.yml/badge.svg"></a>
<img alt="Version 1.0.0" src="https://img.shields.io/badge/version-1.0.0-informative.svg">
<a href="https://doi.org/10.5281/zenodo.25383690"><img alt="DOI 10.5281/zenodo.25383690" src="https://zenodo.org/badge/DOI/10.5281/zenodo.25383690.svg"></a>
</p>

Curators of the Gene Ontology (GO) and other bio-ontologies, and the annotation and function-prediction
pipelines built on them, act on the top suggestions of ontology-embedding models. The models are retrained
after every ontology release, and their suggestions then change, mostly for no logical reason: a suggestion a
curator reviewed on one release silently disappears on the next.

**STET separates the changes a release requires from the changes the optimiser happened to make.** A sound
reasoner decides which new entailments must enter a list and which candidates the new release refutes. STET then
publishes, for each query, the list closest to the one already deployed, within a tolerance `η` of the retrained
model's utility. The problem is solved exactly in `O(n log n)` per query, with any embedding model as the scorer.

<p align="center">
<img src="docs/figures/eta_tradeoff.png" alt="Two line charts, ELEm and Box2EL. Horizontal axis: top-10 Jaccard distance to the deployed model; vertical axis: change in test Hits@10 relative to the retrained model. Each line runs from the retrained model at high churn, through STET at four tolerances, to the deployed model at zero churn." width="92%">
</p>

## Contents

- [Why STET](#why-stet)
- [Key features](#key-features)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Command-line use](#command-line-use)
- [How it works](#how-it-works)
- [The five-step protocol](#the-five-step-protocol)
- [Choosing η](#choosing-η)
- [Reproducing the paper](#reproducing-the-paper)
- [Repository layout](#repository-layout)
- [Citation](#citation)
- [Authors and contact](#authors-and-contact)

## Why STET

Measured on the Gene Ontology and FoodOn with three geometric embedding models (ELEm, ELBE, Box²EL); every
number below is written by the scripts in this repository.

- **Most churn is arbitrary.** Two training seeds of the same model on the same ontology disagree on 3 to 7 of
  ten suggestions per query at equal accuracy, and retraining with the same seed reproduces most of the churn
  an ontology update causes.
- **A real GO release, almost nothing new.** From the August to the November 2026 GO release, only 18 test
  query–candidate pairs became newly entailed, yet the retrained top-10 lists moved by a Jaccard distance of
  0.563 (ELEm) and 0.502 (Box²EL). For 99.8% of test queries the release added no new entailment at all.
- **The changes carry no net information.** Per retrain, a held-out true superclass left the list of about 71
  queries and entered the list of about 77 others (Box²EL). A curator who follows the retrained lists absorbs
  these reversals in both directions.
- **STET keeps what should stay.** At `η = 0.01` it removes 87.5–98.8% of the churn, and it never takes up
  fewer new entailments than the retrained model. At `η = 0.0005` it is at least as accurate as the retrained
  model in 6 of 11 settings; at `η = 0.01` it costs significant accuracy in 4 of 11, so the tolerance is a
  visible, reported choice.

**A worked example (GO, real release, Box²EL).** For the query *negative regulation of heart rate by
acetylcholine* (GO:0003063), retraining replaced 8 of the 10 suggestions and dropped the correct superclass
*regulation of heart rate by chemical signal* (GO:0003062) from rank 4; seven of the eight new entrants were
molecular-function terms for a biological-process query, and nothing about this query changed in the release.
STET returned the deployed list unchanged.

## Key features

- **Exact and fast.** The update problem is solved optimally in `O(n log n)` per query (proof in the paper's
  supplement; brute-force checked in `tests/`).
- **Logic first.** New entailments (`mandatory`) always enter; candidates refuted by the new release
  (`forbidden`) always leave. Only the arbitrary part of the change is suppressed.
- **Model-agnostic.** Any scorer can supply the utilities: geometric embeddings, knowledge-graph embeddings,
  language models. The core needs only NumPy.
- **One interpretable knob.** `η` is the fraction of the retrained model's utility you are willing to give up
  for stability, fixed in advance and reported.
- **Python API and command-line tool.** Use it inside a pipeline or on files of ranked lists.
- **Sound EL normalisation.** `stet.elnorm` fixes a normalisation fault in mOWL 2.1.0 that made about a third
  of normalised axioms unsound; `scripts/check_normalisation.py` verifies any normalised ontology with ELK.
- **Fully reproducible.** Scripts rebuild every benchmark from pinned public GO and FoodOn files and write every
  number, table and figure in the paper.

## Installation

Python 3.10 or newer. The update rule depends only on NumPy.

```bash
git clone https://github.com/adeebnoor/STET.git
cd STET
pip install .            # the update rule and the `stet` command
pip install .[test]      # adds pytest; run the tests with: pytest -q
```

The training and evaluation code used for the paper needs the `experiments` extra and Java (for ELK and jcel);
see [docs/reproducing.md](docs/reproducing.md).

## Quick start

```python
from stet import update, percentile_utility

# Retrained model's scores for one query: lower = more plausible (e.g. a distance)
scores = {"GO:A": 0.12, "GO:B": 0.15, "GO:C": 0.31, "GO:D": 0.33, "GO:E": 0.40, "GO:F": 0.52}
utility = percentile_utility(scores)            # map to utilities in [0, 1), higher is better

res = update(
    deployed=["GO:C", "GO:D", "GO:F", "GO:E"],  # list the curator already saw, best first
    utility=utility,
    K=3,                                        # list length
    mandatory=["GO:A"],                         # new entailments the release requires
    forbidden=["GO:F"],                         # candidates the new release refutes
    eta=0.05,                                   # tolerated utility loss
)
print(res.selected)                             # the published list
print(res.turnover)                             # suggestions the curator has not seen before
print(res.utility / res.best_utility)           # share of the best admissible utility kept
```

A runnable version is in [examples/quickstart.py](examples/quickstart.py). The full API is described in
[docs/api.md](docs/api.md).

## Command-line use

```bash
stet update examples/queries.jsonl -K 10 --eta 0.01 -o published.jsonl
```

Each input line is one query:

```json
{"query": "GO:0003063", "deployed": ["GO:...", "..."], "scores": {"GO:...": 0.12, "...": 0.4},
 "mandatory": ["GO:..."], "forbidden": ["GO:..."]}
```

| Option | Default | Meaning |
|---|---|---|
| `-K` | `10` | Length of each published list. |
| `--eta` | `0.01` | Tolerated loss of utility relative to the best admissible list (0 = always follow the retrained model's best list). |
| `--selector` | `exact` | `exact` solves the update problem optimally; `cplus` is the selector C+ evaluated in the paper. |
| `--higher-is-better` | off | Treat `scores` as higher-is-better (default: lower is better, e.g. distances). |
| `-o` | stdout | Output file, one JSON record per query: `published`, `turnover`, `utility_ratio`, `entrants`. |

Give `utility` instead of `scores` to supply utilities directly. Details in [docs/cli.md](docs/cli.md).

## How it works

For one query, let `B` be the deployed top-K list, `u` the retrained model's utility for each candidate, `F` the
mandatory set (new entailments) and `X` the forbidden set (newly refuted candidates). STET solves

```
minimise   |S \ B|                                   (suggestions the curator has not seen)
subject to |S| = K,   F ⊆ S,   S ∩ X = ∅,
           U(S) ≥ (1 − η) · max{ U(S′) : |S′| = K, F ⊆ S′, S′ ∩ X = ∅ }
```

where `U(S)` is the sum of utilities in `S`. The optimal list keeps the best deployed items and admits the best
outsiders, and the number of outsiders can be found by one scan over sorted prefix sums. The logical status of
each candidate (entailed, refuted, undetermined) comes from a sound reasoner run on both releases (ELK for EL
ontologies). See [docs/method.md](docs/method.md).

## The five-step protocol

1. **Logical status.** Classify both releases; compute entailed, refuted and undetermined candidates per query.
2. **Seed floor.** Train at least five seeds on the old release; report the top-K Jaccard distance between seeds.
3. **Update effect.** Retrain on the new release; compare it with the deployed model and with same-seed re-runs.
4. **Decision.** Publish `update(...)` at an `η` fixed in advance, with new entailments as `mandatory` and new
   refutations as `forbidden`.
5. **Report.** Churn, test accuracy against the retrained model, uptake of new entailments, and refuted items
   listed, for every `η`.

## Choosing η

`η` is a policy choice, not a tuned hyperparameter. Small values (0.0005–0.002) follow the retrained model
closely and keep most of its accuracy; `η = 0.01` removes most churn at a cost that was significant in 4 of 11
settings in the paper. Fix `η` before seeing test results and report the trade-off curve (figure above) for your
ontology. See [docs/method.md](docs/method.md#choosing-η).

## Reproducing the paper

All experiments run on CPU. The scripts rebuild the benchmarks from GO `go-edit.obo` at commits `115b1e6` and
`16fe256` of geneontology/go-ontology and the FoodOn release of 20 September 2026, train every model, and write
every number in the paper. Per-run results are in `results/v2/`, so tables, intervals and figures can be
regenerated without retraining (they match the paper exactly):

```bash
mkdir -p tables
python scripts/bootstrap_v2.py && python scripts/make_numbers.py tables/numbers.tex   # intervals and every number
python scripts/make_latex.py tables                                  # every table and the trade-off figure
python scripts/make_readme_figure.py docs/figures                  # the figure in this README
```

Step-by-step instructions for the full pipeline are in [docs/reproducing.md](docs/reproducing.md).

## Repository layout

```
src/stet/        update rule (update.py), command-line tool (cli.py), churn measures, models, sound EL normalisation
tests/           brute-force checks of the exact solver and of the command-line tool
scripts/         data preparation, training, analysis, and generation of every number, table and figure
results/v2/      per-run and per-query results used in the paper
results/jobs/    the training job lists, in run order
examples/        runnable examples and example input
docs/            method, API, command line, reproduction
```

## Citation

The paper is under review. Until it is published, please cite:

> R. Nour and A. Noor. *STET: keeping embedding-based curation decisions stable across bio-ontology releases.*
> Manuscript under review, 2026. Software: STET v1.0.0, Zenodo, https://doi.org/10.5281/zenodo.25383690

Machine-readable metadata is in [CITATION.cff](CITATION.cff); GitHub's "Cite this repository" button uses it.

## Authors and contact

- **Redhwan Nour**, Department of Computer Science, College of Computer Science and Engineering, Taibah
  University, Medina, Saudi Arabia. ORCID [0000-0002-6030-1505](https://orcid.org/0000-0002-6030-1505)
- **Adeeb Noor** (corresponding), Department of Information Technology, Faculty of Computing and Information
  Technology, King Abdulaziz University, Jeddah, Saudi Arabia; Adeeb Lab for Responsible Decision Intelligence.
  ORCID [0000-0002-8251-1853](https://orcid.org/0000-0002-8251-1853), arnoor@kau.edu.sa

Questions and bug reports: please open an [issue](https://github.com/adeebnoor/STET/issues). Contributions are
welcome; see [CONTRIBUTING.md](CONTRIBUTING.md).

## Acknowledgements

STET builds on [mOWL](https://github.com/bio-ontology-research-group/mowl) for embedding models, the
[ELK](https://github.com/liveontologies/elk-reasoner) reasoner for classification, and jcel for EL normalisation.

## License

MIT; see [LICENSE](LICENSE).
