# Changelog

All notable changes to STET are recorded here. The project follows [Semantic Versioning](https://semver.org/).

## [1.0.0] - 2026-12-18

First public release, accompanying the manuscript under review.

### Added
- `stet.update`: exact `O(n log n)` solver of the minimum-churn update problem with mandatory and forbidden sets.
- `stet.update_cplus`: the selector C+ evaluated in the paper.
- `stet` command-line tool (`stet update`) for files of ranked lists.
- `stet.elnorm`: sound EL normalisation, fixing the auxiliary-class collision in mOWL 2.1.0's normaliser.
- Training and evaluation code for ELEm, ELBE and Box²EL; scripts that rebuild every benchmark from pinned GO
  and FoodOn files and write every number, table and figure in the paper.
- Per-run and per-query results for all experiments (`results/v2/`).
- Documentation (`docs/`), examples (`examples/`) and brute-force tests of the solver.
