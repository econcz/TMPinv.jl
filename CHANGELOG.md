# Changelog

All notable changes to this project are documented in this file. The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] – 2026-11-28

The first release: a Julia port of rtmpinv 3.0.0 (the methodology of pytmpinv 5.0.0) on CLSP.jl 1.0.0. The preparation of version 1.0.0 — code, tests and documentation — was assisted by Claude (Anthropic), an AI assistant.

### Added

- `tmpinv()`: the full model (one AP (TM) fit of CLSP with the bounds on the cells enforced exactly) and the reduced model (block-coordinate sweeps, `sweep_limit`), with known cells, inequality totals (`S`), grouped totals, a soft or exact zero diagonal, symmetry and `replace_value`.
- `TMPinvResult` (`full`, `model`, `x`, `replaced`, `sweeps`), `summary(result, i)` and `TMPinvError` with the messages of pytmpinv.
- Test suite `test/runtests.jl` (31 tests; references of pytmpinv 5.0.0), run by `Pkg.test`.
