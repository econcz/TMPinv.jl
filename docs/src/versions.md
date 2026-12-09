# Differences and Changes

## [Julia-Specific Differences](@id julia-specific-differences)

TMPinv.jl 1.0.0 is a port of rtmpinv 3.1.0 and, like rtmpinv, follows pytmpinv 5.1.0 in its algorithm, defaults, results, statuses, warnings and errors. The differences are those of [CLSPModels.jl](https://econcz.github.io/CLSPModels.jl/stable/versions/#julia-specific-differences) (the solvers of Step 2 through JuMP, a Clarabel BVLS fallback, `Random.Xoshiro`) and the following:

- **Inputs.** `nothing` and `NaN` replace *None* and *nan* (R: `NULL` and `NA`); `bounds` are given as `(lo, hi)`, a vector of pairs or an (m·p) × 2 matrix with `nothing`, `NaN` or ±`Inf` for an unbounded side. All inputs are keywords of `tmpinv()`.
- **Indexing.** The block index of `summary(result, i)` and the indices of the blocks in `result.model` are 1-based; the cells in `M` and `bounds` are stored row by row, as in pytmpinv and rtmpinv (`vec(permutedims(X))`).
- **Result.** `tmpinv()` returns a `TMPinvResult`; `check` is a named tuple `(change, residual)` (pytmpinv: a dict, rtmpinv: a list), and `converged` and `check` are `nothing` in the full model.
- **Errors and warnings.** Errors are thrown as `TMPinvError` (pytmpinv: `TMPinvInputError`, rtmpinv: `tmpinvError`) or `CLSPError`, with the messages of pytmpinv; warnings are `@warn` log records with the texts of rtmpinv. As in rtmpinv, a complex side of `bounds` throws "bounds must be real, not complex.", `i` or `j` above typemax(Int32) throw "i and j are too large", and a `sweep_limit` above typemax(Int32) is used as typemax(Int32).

`test/runtests.jl` (544 tests, `Pkg.test("TMPinv")`) ports the tests of rtmpinv 3.1.0 (itself ported from the tests of pytmpinv 5.1.0), with their regression cases of the stopping rule, the extrapolation, the check and the replacement after a failed Step 1, and README Example 4 of pytmpinv 5.1.0 (its data in `test/example4.jl`). The references are computed in the tests. The tests whose expectations depend on the data (numbers of sweeps, convergence, warnings and the regression cases) use inputs drawn once with `Random.Xoshiro` under Julia 1.13 and frozen as literals (`test/fixtures.jl`, including the 10 × 10 table on which the bounded first step falls back to Clarabel, with the ρ of rclsp 3.1.0); the other tests draw random tables and assert properties of the result, not of the draw: totals, bounds, agreement with `bounded_ls` or the full model on the same table within a tolerance and error messages. They contain no conditions on the drawn data and no conditional assertions; their tolerances assume a generic table (not near-singular), so a constructed degenerate table can fail them. The tests pass on Julia 1.10 and 1.13.

A cross-check of TMPinv.jl 1.0.0 against rtmpinv 3.1.0 on 217 problems with identical inputs (193 random problems: full and reduced models, bounds with fixed cells and unbounded sides, known cells including repeated ones, `zero_diagonal = true` and `"exact"`, `symmetric = true` with `replace_value` `NaN`, `nothing` and a number, inequality totals with `S`, grouped totals, `r` = 2 in the full model, consistent and inconsistent totals, cells of 1 next to 10⁸ and units of 10⁻⁶ and 10⁵, sweep limits, α ∈ {0, 0.5, 1}; 24 further problems: the examples of the rtmpinv README, README Example 4 of pytmpinv and the table diag(10⁸, 1, 1, 1) in four units) gave:

- the same numbers of sweeps in all 86 reduced models, the same `converged` and `replaced` cells and the same warnings of the reduced model (20 in each), with values of `check` on the same side of 1;
- tables within 9·10⁻¹⁴ times max(max |b|, max |x|) at α = 1 and α = 0.5, and the same statuses in all problems but one, in which a block fit of the last sweep was solved by OSQP in rtmpinv and by Clarabel after an OSQP retry in TMPinv.jl, with the same table;
- for α = 0, a Lasso table that differs by 4·10⁻⁸ (README Example 4) with the same L1 distance to the anchor (6.8889) and the same residual.

```julia
using Pkg; Pkg.test("TMPinv")
```

## [What's New in 1.0.0](@id whats-new-in-100)

Version 1.0.0 is the first release: a Julia port of rtmpinv 3.1.0 (the methodology of pytmpinv 5.1.0) on CLSPModels.jl 1.0.0; the full list is in [CHANGELOG.md](https://github.com/econcz/TMPinv.jl/blob/main/CHANGELOG.md).

- `tmpinv()`: tables X (m × p) from row and column totals (grouped by `i`, `j`), known cells (`M`, `b_val`), inequality totals (`S`) and bounds on the cells, enforced exactly by CLSP; a soft or exact zero diagonal, symmetrization and `replace_value`.
- The reduced model (`reduced`): block-coordinate (Gauss–Seidel) sweeps over blocks of the table, with `sweep_limit`. The sweeps stop when the change of every cell is at most `tolerance` times its own scale plus a rounding floor, and, while they contract steadily by a factor q (0.5 ≤ q < 1), when the change times q/(1 − q) is; such a contraction is extrapolated along the last sweep. A tolerance of the largest cell, `tolerance` · max |x| (rtmpinv 3.0.1), stopped small cells next to large ones far from the fit, *"converged"* and without a warning. [Example 5](@ref 5-reduced-block-wise-models) takes 11 sweeps instead of 33 (known values met to 8.6·10⁻¹⁰ instead of 6.8·10⁻⁸).
- Reduced model: when the sweeps stop, every total and known value is checked against its tolerance; a warning is issued if one is unmet while the row and column totals agree. Totals that disagree are fitted by least squares, as in the full model, without a warning. The result fields `converged` and `check` (`nothing` in the full model) report the outcome; the warning at `sweep_limit` reports the largest change of a cell in units of its tolerance.
- Reduced model: `r` > 1 with more than one block raises a `TMPinvError` (the sweeps would not minimize a common objective).
- `TMPinvResult` and `summary(result, i)`; `TMPinvError` with the messages of pytmpinv and rtmpinv, including "bounds must be real, not complex.".
- Requires CLSPModels.jl ≥ 1.0.0 (componentwise tolerances, connected blocks, range-safe norms).
- Test suite `test/runtests.jl` (544 tests), run by `Pkg.test`.
