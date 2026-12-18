# Reproducing the paper

Everything runs on CPU. One ELEm run takes about 5 to 8 minutes on four cores; the full set of training jobs is
listed in `results/jobs/` in run order.

## 1. Regenerate numbers, tables and figures from the stored results

`results/v2/` holds per-run and per-query results for every experiment, so this needs no training:

```bash
mkdir -p tables && pip install .[figures]
python scripts/bootstrap_v2.py          # hierarchical bootstrap intervals and Holm-corrected tests
python scripts/make_numbers.py tables/numbers.tex   # every number quoted in the paper
python scripts/make_latex.py tables     # every table and the trade-off figure
python scripts/make_readme_figure.py docs/figures
```

## 2. Full pipeline

```bash
uv venv -p python3.12 venv && . venv/bin/activate
uv pip install -e .[experiments]
pip download --no-deps mowl-borg==2.1.0 && uv pip install --no-deps mowl_borg-2.1.0-py3-none-any.whl
```

Java 11 or newer is needed for ELK and jcel.

**Data.** GO is `go-edit.obo` at commits `115b1e6` (31 August 2026) and `16fe256` (30 November 2026) of
[geneontology/go-ontology](https://github.com/geneontology/go-ontology), with imports and taxon constraints
removed; FoodOn is its release of 20 September 2026.

```bash
python scripts/prepare_go.py go.obo data/go_split.npz            # splits, ELK closure, sound EL normalisation
python scripts/check_normalisation.py data/go_split.npz train    # ELK check: normal forms entail nothing new
python scripts/train.py --model elem --reg 0.1 --onto train --seed 0 --epochs 300 --out runs/elem_s0.pt
python scripts/runner.py $(cat results/jobs/ORDER)              # all training jobs (resumable)
scripts/analyze_all.sh                                          # per-block result files in results/v2/
python scripts/worked_example.py tables/                        # the GO rel-B worked example
```

Then run step 1.

## Note on mOWL 2.1.0 normalisation

mOWL 2.1.0's `ELNormalizer` passes jcel a fresh object factory, so auxiliary classes collide with named classes
and about a third of the normalised axioms are not entailed by the input. `stet.elnorm` normalises with jcel's
own factory, and `scripts/check_normalisation.py` verifies any normalised ontology against its source with ELK.
All results in the paper use the sound normalisation.
