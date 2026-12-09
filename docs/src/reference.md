# [User Reference](@id user-reference)

For comprehensive information on the estimator's capabilities, advanced configuration options and implementation details, please refer to the [CLSPModels.jl package](https://github.com/econcz/CLSPModels.jl), on which TMPinv is based, and to `?tmpinv`.

To ensure cross-platform reproducibility, all CLSP implementations use a modified condition number function based on singular values, with a relative cutoff equal to `cond_tolerance * the largest singular value`.

```julia
using TMPinv
result = tmpinv(; S = nothing, M = nothing, b_row = nothing, b_col = nothing,
                b_val = nothing, i = 1, j = 1, zero_diagonal = false,
                reduced = nothing, symmetric = false, bounds = nothing,
                replace_value = NaN, tolerance = sqrt(eps(Float64)),
                iteration_limit = 50, r = 1, final = nothing, alpha = nothing,
                cond_tolerance = nothing, slack_sign = nothing,
                sweep_limit = 100, kwargs...)
summary(result, i = nothing)
```

`tmpinv()` normalizes `bounds`, builds the CLSP problem(s) (the full model, or the block fits of the sweeps) and applies `replace_value`.

## [TMPinv Keywords](@id tmpinv-keywords)

`S` : *AbstractMatrix* with `length(b_row)` + `length(b_col)` rows, optional \
A diagonal sign slack (surplus) matrix with entries in *{0, ±1}* (a zero-padded subset of ±I; zero columns may be omitted): \
-   *0* enforces equality (== `b_row` or `b_col`), \
-  *1* enforces a lower-than-or-equal (≤) condition, \
- *–1* enforces a greater-than-or-equal (≥) condition.

The first `length(b_row)` rows correspond to the row totals, and the remaining `length(b_col)` rows to the column totals. The conditions are imposed through slacks y ≥ 0 (`slack_sign`, `true` by default when `S` is supplied): a total with S\_kk = ±1 is free on its feasible side and remains a least-squares row on its infeasible side. Please note that, in the reduced model, `S` is ignored (with a warning).

`M` : *AbstractMatrix* of size *k × (m·p)*, optional \
A model matrix, typically with entries in *{0, 1}* (the full model accepts any real entries). Each row defines a linear restriction on the solution matrix stored row by row (row-major; cell (r, c) is column (r − 1)·p + c), with its right-hand side in `b_val`. This block encodes known cell values, which are least-squares rows like the totals. In the reduced model, `M` must consist of rows of an identity matrix (known cells; a cell may repeat).

`b_row` : *AbstractVector* \
Right-hand side vector of row totals (of row groups if `i` > 1). Please note that both `b_row` and `b_col` must be provided, with at least 2 finite entries each.

`b_col` : *AbstractVector* \
Right-hand side vector of column totals (of column groups if `j` > 1). A vector (also a matrix of one row or column) is accepted.

`b_val` : *AbstractVector* of length *k* \
Right-hand side vector of known cell values (finite).

`i` : *Integer*, default = *1* \
Number of rows in a row group: each entry of `b_row` is the sum of `i` consecutive rows, and the table has m = `length(b_row)` · `i` rows. Not supported in the reduced model.

`j` : *Integer*, default = *1* \
Number of columns in a column group: each entry of `b_col` is the sum of `j` consecutive columns, and the table has p = `length(b_col)` · `j` columns. Not supported in the reduced model.

`zero_diagonal` : *Bool* or `"exact"`, default = `false` \
If `true`, adds the soft model rows x\_kk = 0 for the diagonal cells (least-squares rows, traded off against the totals in an inconsistent system). If `"exact"`, sets the bounds of the diagonal cells to (0, 0), which makes them exactly zero; their bounds in `bounds` must admit 0.

`reduced` : a pair of *Integer*s, optional \
Dimensions of the reduced problem. If specified, the problem is estimated by block-coordinate sweeps over contiguous submatrices of the original table. For example, `reduced = (6, 6)` implies *5×5* data blocks (edge blocks may be smaller). Each dimension must be at least 3. See [Reduced Models](@ref reduced-block-wise-models).

`sweep_limit` : *Integer*, default = *100* \
Maximum number of block sweeps in the reduced model (ignored in the full model). The sweeps stop when the change of every cell between two sweeps is at most `tolerance` times its own scale plus a rounding floor (times q/(1 − q) while they contract slowly by a factor q; [Reduced Models](@ref reduced-block-wise-models)); if this is not reached within `sweep_limit` sweeps, a warning is issued and the last table is returned (`result.converged` = `false`). The number of sweeps performed is `result.sweeps`. In the reduced model, it must be a positive whole number; values above typemax(Int32) are used as typemax(Int32).

`symmetric` : *Bool*, default = `false` \
If `true`, enforces symmetry of the estimated solution matrix as x = 0.5 · (x + permutedims(x)), which requires m = p. Applies to `result.x` only (after the sweeps in the reduced model). For symmetry of `result.model`, add explicit symmetry constraints to `M` in a full-model solve instead.

`bounds` : `nothing`, a pair `(low, high)`, a vector of pairs or an *(m·p) × 2* matrix, default = `nothing` \
Bounds on cell values. A single pair `(low, high)`, e.g. `(0, nothing)`, is applied to all m·p cells. A vector of one pair or of m·p pairs (row-major) is also accepted, as is a matrix with m·p rows and 2 columns. `nothing`, `NaN`, −`Inf` (low) and `Inf` (high) denote an unbounded side and low = high fixes a cell; low ≤ high is required, and complex values throw a `TMPinvError`. The bounds are enforced exactly by CLSP (see [Bounds](@ref bounds)); in the reduced model, they are mapped to the blocks.

`replace_value` : *Real*, `NaN` or `nothing`, default = `NaN` \
Replacement value for 1) the cells of a full or block model whose bounded first step did not converge (`model.status["step1"]` starting with *"not converged"*); 2) the cells that violate their bounds by more than `tolerance` after the symmetrization, together with their mirror cells (so that the table stays symmetric). If `nothing`, no cell is replaced. The replaced cells are marked in `result.replaced`. See [`replace_value`](@ref replace_value).

`tolerance` : *Real*, default = `sqrt(eps(Float64))` \
Tolerance passed to CLSP (the bound and KKT tolerances of the bounded first step, the convergence of the refinement for `r` > 1, the bound tolerance of the second-step verification sqrt(`tolerance`)·s\_u, s\_u = ‖zhat‖\_∞ (else ‖zhat0‖\_∞)), the tolerance of the bound check of `replace_value` and the tolerances of the stopping rule and the check of the sweeps of the reduced model.

`iteration_limit` : *Integer*, default = *50* \
Limit of CLSP on the passes of the bounded first step (after which the Clarabel fallback is used) and on the iterations of the refinement loop (`r` > 1).

`slack_sign` : *Bool* or `nothing`, default = `nothing` \
If `true`, the slacks of `S` must be ≥ 0. If `nothing`, `true` if `S` is supplied, `false` otherwise. Ignored in the reduced model.

`cond_tolerance` : *Real* or `nothing`, default = `nothing` \
Relative singular-value cutoff of the condition numbers (an internal cutoff of `1e-14` if `nothing`); it does not affect the estimate, which uses `rcond`.

## [CLSP Keywords](@id clsp-keywords)

The following keywords are passed to `CLSPModels.clsp` (of every block fit in the reduced model); see the CLSPModels.jl documentation for the details.

`r` : *Integer*, default = *1* \
Number of refinement iterations for the pseudoinverse-based estimator (used only with model rows `M`). For `r` > 1, the misfit of the model rows is moved into residual slacks, which changes the estimator. In the reduced model with more than one block, only `r` = 1 is supported (an input error otherwise).

`final` : *Bool* or `nothing`, default = `nothing` (`true`) \
If `true`, Step 2 (the convex correction) is solved; if `false`, `x` is the Step 1 estimate.

`alpha` : *Real* or `nothing`, default = `nothing` \
Regularization parameter (weight) of Step 2, a single value in [0, 1]: \
- `α = 0`: Lasso (L1 norm), solved with Clarabel \
- `α = 1`: Tikhonov Regularization/Ridge (L2 norm), solved with OSQP (retried with Clarabel if needed) \
- `0 < α < 1`: Elastic Net, solved with Clarabel; its effect depends on the units of the table (e.g. thousands instead of units; see the limitations of CLSPModels.jl) \
If `nothing`, α = 1; a feasible anchor is returned without a solver. A vector or tuple of candidates, `NaN`, `Inf` and values outside [0, 1] throw a `CLSPError` (the selection of α by NRMSE was removed in pyclsp 5.0.0; use `CLSPModels.cv_alpha(result.model)`).

`scale` : *Bool* or `nothing` (in `kwargs...`), default = `nothing` (`false`) \
If `true`, the columns of `A`·`Z` are equilibrated in both steps (useful for totals of very different magnitudes); the minimum-norm selection is then made in the scaled variables.

`Z`, `rcond`, `solver`, `solver_options...` : optional (in `kwargs...`) \
Further keywords of `CLSPModels.clsp`: the projector `Z` (diagonal (0/1) with bounds; of use in the full model only), the cutoff `rcond` (`false`: sqrt(max(size(`A`))·eps), robust to the structural rank deficiency of AP (TM) problems; `true`: `tolerance`; or a number), the solver of Step 2 (*"OSQP"* or *"CLARABEL"*) and its attributes (e.g. `eps_abs`).

## [Returns](@id returns)

A `TMPinvResult` with the fields:

`full` : *Bool* \
`true` if this result comes from the full (non-reduced) model.

`model` : *CLSPModel* or *Vector{CLSPModel}* \
A single `CLSPModel` in the full model, or a vector of `CLSPModel`s for each reduced block in the reduced model (row-block by row-block; the fits of the last sweep). Each model holds the CLSP results, e.g. `status`, `rho`, `residual`, `zhat`, `zhat0`, `rank`, `fixed`, the condition numbers and the goodness-of-fit statistics, and can be passed to `CLSPModels.corr`, `CLSPModels.ttest` and `CLSPModels.cv_alpha`.

`x` : *Matrix{Float64}* \
Final estimated solution matrix of size *m × p*.

`replaced` : *Matrix{Bool}* \
Matrix of size *m × p* of the cells set to `replace_value` (all `false` if none).

`sweeps` : *Int* or `nothing` \
Number of block sweeps in the reduced model (`nothing` in the full model).

`converged` : *Bool* or `nothing` \
Reduced model: `true` if the sweeps met their stopping rule within `sweep_limit`, every block fit of the last sweep converged and no cell was replaced (`nothing` in the full model). The totals and the known values are not part of it (see `check`).

`check` : *NamedTuple* or `nothing` \
Reduced model: `(change, residual)`, the stopping criterion of the last sweep (the largest change of a cell in units of its tolerance, times q/(1 − q) of a slow contraction; ≤ 1: settled) and the largest residual of a total or known value of `x` in units of its tolerance (≤ 1: met; `NaN` if a cell was replaced); `nothing` in the full model ([Reduced Models](@ref reduced-block-wise-models)).

## [Methods](@id methods)

`display(result)` \
Shows the type of the model (with the number of blocks and sweeps of a reduced model), `x`, the number of replaced cells and the statuses `step1` and `final` of the CLSP fit(s).

`summary(result, i = nothing)` \
Returns the summary of the underlying CLSP fit (a `CLSPModels.CLSPSummary`), where `i` is the (1-based) index of a reduced-block model in `result.model`, required in the reduced model.

## [Errors](@id errors)

Invalid inputs throw a `TMPinvError` (fields `message` and `code`; the counterpart of *TMPinvInputError* in pytmpinv and `tmpinvError` in rtmpinv), which can be caught with `try … catch e; e isa TMPinvError || rethrow(); … end`. Invalid keywords passed to CLSP (e.g. `alpha`) throw a `CLSPError` of CLSPModels.jl. A numerical step that does not reach its target issues a warning (an `@warn` log record), and the result is still returned; the outcome is recorded in `model.status` (Example 6).
