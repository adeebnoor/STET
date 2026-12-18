# Contributing to STET

Thank you for your interest in STET. Bug reports, questions and pull requests are welcome.

## Reporting a problem

Open an [issue](https://github.com/adeebnoor/STET/issues) with the STET version (`stet --version`), your Python
version and operating system, a minimal input that shows the problem, and what you expected to happen.

## Proposing a change

1. Fork the repository and create a branch from `main`.
2. Install in editable mode with the test extra: `pip install -e .[test]`.
3. Add or update tests in `tests/`. Changes to the solver must keep `tests/test_update.py` passing, which checks
   the exact solver against brute force.
4. Run `pytest -q` and make sure every test passes.
5. Open a pull request that describes what changed and why.

## Scope

The core (`stet.update`, `stet.cli`) depends only on NumPy, and we would like to keep it that way. Support for
new scorers, ontology formats or reasoners is welcome as optional modules or examples.

## Results in the paper

The scripts in `scripts/` and the files in `results/` reproduce the published numbers. Please do not change
them in ways that alter those numbers; add new analyses as new scripts instead.
