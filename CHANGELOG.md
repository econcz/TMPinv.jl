# Changelog

All notable changes to this project are documented in this file. The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).


## [Unreleased]

### Fixed

- Documentation: the sweeps of the reduced model converge toward a least-squares fit of the full problem if every block keeps the nonzero singular directions needed for its least-squares update (as with the default cutoff); with a cutoff `rcond`, applied to each block, the fit depends on the partition `reduced`. The relative stopping threshold fixes the premature stop in small units, but the number of sweeps can still change with the units. Found in a second external review.

## [1.0.1] – 2026-12-02

Version 1.0.1 fixes the defects found in an external review (as pyclsp and pytmpinv 5.0.1).

### Fixed

- Reduced model: `r` > 1 with more than one block raises a `TMPinvError`. Every block fit built its residual slacks from its own model rows given the other blocks, so that the sweeps did not minimize a common objective: a 4 × 4 table with unit totals, a known unit diagonal and x ≥ 0, whose only solution is the identity, gave 0.625 on the diagonal with every block *'optimal'*. With one block, `r` > 1 is kept (the result equals the full model). Found in an external review.
- Reduced model: the sweeps stop when the largest change of a cell is below `tolerance`·max|x| (`tolerance` for a zero table) instead of `tolerance`·max(1, max|x|), which stopped a table in units of 10⁻⁹ after one sweep (a row error of 1.875 after the conversion back); the threshold scales with the magnitude of the table, which fixes the premature stop in small units (the number of sweeps can still change with the units, and for 0 < α < 1, the elastic-net estimate of Step 2 depends on the units, in the full model as well, since its L1 and L2 terms scale differently). Found in an external review.
- Requires CLSP.jl ≥ 1.0.1 (the bound tolerance of the first step).
- Documentation: the reduced model converges toward a least-squares fit of the full problem with `r` = 1 if every block keeps the nonzero singular directions needed for its least-squares update (`rcond` is applied to each block separately); `fixed` is the final working set of the first step.

## [1.0.0] – 2026-11-28

The first release: a Julia port of rtmpinv 3.0.0 (the methodology of pytmpinv 5.0.0) on CLSP.jl 1.0.0. The preparation of version 1.0.0 — code, tests and documentation — was assisted by Claude (Anthropic), an AI assistant.

### Added

- `tmpinv()`: the full model (one AP (TM) fit of CLSP with the bounds on the cells enforced exactly) and the reduced model (block-coordinate sweeps, `sweep_limit`), with known cells, inequality totals (`S`), grouped totals, a soft or exact zero diagonal, symmetry and `replace_value`.
- `TMPinvResult` (`full`, `model`, `x`, `replaced`, `sweeps`), `summary(result, i)` and `TMPinvError` with the messages of pytmpinv.
- Test suite `test/runtests.jl` (31 tests; references of pytmpinv 5.0.0), run by `Pkg.test`.
