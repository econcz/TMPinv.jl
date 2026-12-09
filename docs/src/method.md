# [How TMPinv Works](@id how-tmpinv-works)

## [The Estimator](@id the-estimator)

A tabular matrix problem asks for the cells of a table X ∈ ℝ^{m×p} when only aggregate information is known: the row totals, the column totals and, possibly, some cells. The problem is usually underdetermined (more cells than totals) and, if the totals come from different sources, inconsistent (the row and column totals do not add up to the same grand total).

`tmpinv()` writes the table as an allocation problem, AP (TM), of [Convex Least Squares Programming (CLSP)](https://econcz.github.io/CLSPModels.jl/stable/method/#how-clsp-works), `CLSPModels.clsp(problem = "ap", ...)`, and returns the estimated table together with the fitted `CLSPModel`(s). CLSP solves it in two steps:

1. **Step 1** computes the minimum-norm least-squares solution with a pseudoinverse. With `bounds` on the cells, it solves the bounded least-squares problem by bounded-variable least squares (BVLS), an active-set method that moves cells to and from their bounds ([Bounds](@ref bounds)).
2. **Step 2** keeps the fit of Step 1 and selects, among all tables that attain it, the one closest to the unbounded Step 1 estimate `zhat0` in a Lasso (L1), Ridge (L2) or Elastic Net sense, subject to the bounds. With the default α = 1 (Ridge), this is the minimum-norm (bounded) least-squares table.

Three properties matter most in practice:

- **The totals and the known cells are least-squares rows.** If they are consistent with each other and with the bounds, they are reproduced up to rounding; otherwise, they are traded off against each other (Examples 3, 4 and 6). Only the `bounds` and the signs of the slacks of `S` are enforced exactly; a hard-constraint mode is not implemented in CLSP.
- **ρ and `residual` measure different systems.** ρ (`model.rho`) is the smallest residual norm under the bounds of the *retained* system `A`\_k, i.e. `A` after the singular-value cutoff `rcond`. `model.residual` = ‖`b` − `A`z‖₂ is the residual of the returned table on the *original* rows; it equals ρ (up to solver accuracy) unless singular values were discarded. ρ = 0 means feasibility within the numerical rank, not that the totals are met exactly.
- **"optimal" refers to Step 2, not to the totals.** `model.status["final"]` = *"optimal"* means that Step 2 was solved and verified; an inconsistent table is *"optimal"* with ρ > 0 ([Example 4](@ref 4-inconsistent-totals-ρ-residual-and-status)).

Step 2 solves, with w* = `A`\_k·zhat the fitted vector of the (bounded) least-squares problem of Step 1,

```text
z* = argmin (1 − α)‖z − zhat0‖₁ + α‖z − zhat0‖₂²
     subject to   A_k z = w*,   lb ≤ x ≤ ub
```

The details that matter for tables:

- **Cutoff.** The default `rcond = false` is sqrt(max(size(`A`))·eps), which is robust to the structural rank deficiency of AP (TM) problems. A discarded singular value is treated as an exact zero, so that a larger cutoff can leave ρ > 0 for totals that a table meets exactly. The condition numbers use `cond_tolerance` (default 1e-14), not `rcond`.
- **Step 1 outcome.** `model.status["step1"]` is *"converged"*, *"bvls fallback"* (the bounded least-squares fallback solved by Clarabel through JuMP, with a warning) or *"not converged: …"* (the last feasible point; see [`replace_value`](@ref replace_value)). `model.fixed` is the final working set of the active-set method, not the set of binding bounds: a free cell can also end at a bound.
- **α.** All values of α attain the same ρ; α only selects among the equally well-fitting tables. α = 1 (Ridge, the default) gives the unique minimum-norm (bounded) least-squares table, α = 0 (Lasso) a table with the smallest L1 deviation from the anchor (not necessarily unique; [Example 4](@ref 4-inconsistent-totals-ρ-residual-and-status)) and 0 < α < 1 the Elastic Net, whose effect depends on the units of the table. α must be a single value in [0, 1]; it can be chosen by cross-validation over the model rows with `CLSPModels.cv_alpha(result.model)`.
- **Step 2 needs active bounds.** Without bounds and signed slacks (and with a diagonal `Z`), zhat already attains w*, and Step 2 returns the Step 1 estimate for every α.
- **Solvers.** Step 2 is a JuMP program solved by OSQP for α = 1 (retried with Clarabel if needed) and by Clarabel for α < 1; a feasible anchor is returned without a solver. The solution is verified, polished for α = 1 and replaced by zhat with a warning if it fails ([Solvers and Verification](https://econcz.github.io/CLSPModels.jl/stable/method/#solvers-and-verification)).

The full method, including the numerical-rank policy, the BVLS algorithm and the diagnostics, is documented in [CLSPModels.jl](https://econcz.github.io/CLSPModels.jl/stable/method/#how-clsp-works): [Step 1](https://econcz.github.io/CLSPModels.jl/stable/method/#step-1-pseudoinverse-estimate), [Bounds and Signed Slacks](https://econcz.github.io/CLSPModels.jl/stable/method/#bounds-and-signed-slacks-bounded-variable-least-squares), [Step 2](https://econcz.github.io/CLSPModels.jl/stable/method/#step-2-convex-correction), [Diagnostics](https://econcz.github.io/CLSPModels.jl/stable/method/#diagnostics) and [Limitations](https://econcz.github.io/CLSPModels.jl/stable/troubleshooting/#limitations).

## [Problem Types](@id problem-types)

TMPinv covers the following variants of the problem, which can be combined:

- **Row and column totals** (`b_row`, `b_col`): the sums of the rows and of the columns of X, both required (at least 2 entries each).
- **Grouped totals** (`i`, `j`): each entry of `b_row` is the sum of `i` consecutive rows, each entry of `b_col` the sum of `j` consecutive columns, so that m = `length(b_row)`·`i` and p = `length(b_col)`·`j`.
- **Known values** (`M`, `b_val`): linear restrictions on the cells, typically the selection of known cells (rows of an identity matrix) with their values in `b_val`.
- **Inequality totals** (`S`): a total can be a "≤" or "≥" condition instead of an equality (a diagonal sign matrix, signed slacks).
- **Bounds** (`bounds`): lower and/or upper bounds on all cells or on each cell, e.g. non-negativity `(0, nothing)`; lo = hi fixes a cell.
- **Zero diagonal** (`zero_diagonal`): x\_kk = 0, e.g. for trade or flow matrices, as soft model rows (`true`) or exactly via bounds (`"exact"`).
- **Symmetry** (`symmetric`): a symmetric table, obtained by averaging the estimate with its transpose.
- **Reduced (block-wise) models** (`reduced`): a large table is estimated block by block, by repeated sweeps over smaller problems on contiguous blocks.

## [The Canonical Form](@id the-canonical-form)

```text
A z = b,      A = [ C  S ]      z = [ x ]      b = [ b_row ]
                  [ M  0 ]          [ y ]          [ b_col ]
                                                   [ b_val ]
```

- x ∈ ℝ^{m·p} is X stored row by row (`x[k]` is the cell (div(k − 1, p) + 1, rem(k − 1, p) + 1)), returned as the m × p matrix `result.x`. The columns of `M` and the entries of `bounds` refer to this row-major order (`vec(permutedims(X))`), not to Julia's column-major `vec(X)`.
- `C` are the constraint rows built by CLSP from m, p, `i` and `j`: `length(b_row)` row-sum rows followed by `length(b_col)` column-sum rows.
- `S` (optional) holds the coefficients of the slacks y of the totals: S\_kk = +1 makes total k a "≤" condition and S\_kk = −1 a "≥" condition, since the slacks are restricted to y ≥ 0 (`slack_sign = true`, the default when `S` is supplied).
- `M` are the model rows with right-hand side `b_val`, e.g. the known cells. With `zero_diagonal = true`, the rows x\_kk = 0 are added to `M` (and the zeros to `b`) by CLSP.
- The bounds lb ≤ x ≤ ub are not rows of `A`: they are constraints of both steps.

The fitted CLSP model is `result.model` (a vector of `CLSPModel`s in the reduced model). `model.A` and `model.b` are the canonical system above, and `model.status`, `model.rho` and `model.residual` report the outcome of the fit ([Example 6](@ref 6-reading-the-results-and-diagnostics), [Returns](@ref returns)).

## [Bounds](@id bounds)

`bounds` are passed to CLSP and enforced exactly in both steps:

- in Step 1 by bounded-variable least squares (BVLS: the Lawson–Hanson active-set method in the bounded form of Stark and Parker, with pseudoinverse subproblems on the free cells), whose result is verified by the Karush–Kuhn–Tucker (KKT) conditions of the bounded least-squares problem; if the active set does not converge, the same problem is solved by a bounded least-squares fallback with Clarabel, with a warning;
- in Step 2 as constraints of the convex program, whose solution is verified and clipped to the bounds.

An out-of-bound cell can therefore not occur in the CLSP estimate. A single pair `(lo, hi)` applies to all cells, a vector of m·p pairs (or an (m·p) × 2 matrix) to each cell; `nothing`, `NaN` and ±`Inf` denote an unbounded side.

If the totals and known values cannot be met within the bounds, the bounds are kept and the totals are fitted in least squares: `model.rho` > 0 is then the smallest residual attainable under the bounds ([Example 2](@ref 2-lower-upper-and-cell-specific-bounds)).

## [Zero Diagonal and Symmetry](@id zero-diagonal-and-symmetry)

`zero_diagonal = true` adds the soft model rows x\_kk = 0, k = 1, …, min(m, p), which CLSP fits in least squares like the totals: if the totals cannot be met with a zero diagonal, the diagonal cells become nonzero. A known value of a diagonal cell in `M` is kept together with its row x\_kk = 0, so both are traded off (e.g. 2 × 2 totals of 2 and x₁₁ = 3 give x₁₁ = 1.2).

`zero_diagonal = "exact"` instead sets the bounds of the diagonal cells to `(0, 0)`, which makes them exactly zero; the misfit, if any, is then carried by the totals ([Example 3](@ref 3-a-zero-diagonal-soft-rows-vs-exact-zeros)). The bounds of the diagonal cells must admit 0.

`symmetric = true` returns the symmetric table 0.5·(x + xᵀ) and requires m = p. The symmetrization is applied to `result.x` only (not to `result.model`) and after the fit:

- the totals of a symmetric table are reproduced if `b_row` = `b_col`;
- the bounds are preserved if they are symmetric (the bounds of the cells (k, l) and (l, k) are equal);
- a known cell is preserved if its mirror cell is known with the same value.

For symmetry in the model itself, add symmetry rows x\_kl − x\_lk = 0 to `M` (with zeros in `b_val`) in a full-model solve.

## [Reduced (Block-Wise) Models](@id reduced-block-wise-models)

With `reduced = (r, c)`, the table is split into contiguous blocks of at most (r − 1) × (c − 1) cells, and the full problem is solved by block-coordinate (Gauss–Seidel) sweeps. In each sweep, every block is fitted in turn by CLSP as an AP (TM) problem with the other blocks fixed at their current values. The details:

- **Block totals.** The row (column) totals of a block are the entries of `b_row` (`b_col`) minus the current sums of the other blocks' cells in these rows (columns), so that the blocks are linked through the totals of the full table.
- **Known values, bounds and the zero diagonal.** `M` must consist of rows of the identity matrix. Repeated rows on the same cell (e.g. a known diagonal cell and x\_kk = 0) are passed to the block of the cell as separate rows with their own values, as in the full model; their mean is used only for the start. The `bounds` and an exact zero diagonal are mapped to the blocks; with `zero_diagonal = true`, the zero diagonal is added as known zeros. The keywords of `CLSPModels.clsp` are passed to every block fit.
- **Start and stop.** The sweeps start from the minimum-norm table of the totals, with the known values inserted and clipped to the bounds. They stop when the change of every cell between two sweeps is at most `tolerance` times its own scale, the larger of |x\_ij| and the terms |b\_k| + Σ |x| of its smallest row, column or known value, plus a rounding floor 30·eps·max(‖b‖₂, max |x|) (b: the totals and the known values), or after `sweep_limit` sweeps (default *100*) with a warning. A tolerance of the largest cell, `tolerance` · max |x| (rtmpinv 3.0.1), stopped the 4 × 4 table diag(10⁸, 1, 1, 1), with its diagonal known, x ≥ 0 and `reduced = (3, 3)`, after 22 sweeps at 0, 0.22 and 0.22 on the unit diagonal instead of 1, while the unit cells still moved by up to 0.5 per sweep.
- **Slow contraction.** While the last three sweeps contract steadily by a factor q (0.5 ≤ q < 1), a change within tolerance can still leave a distance of about q/(1 − q) times it to the fit, so that the change times q/(1 − q) must meet the rule. The table is then extrapolated along the last sweep by q/(1 − q) (clipped to the bounds); the extrapolation is undone if the next sweep changes the table more than the last one did, and the sweep from it does not end the sweeps.
- **Not supported.** `S` is ignored (with a warning), grouped totals (`i`, `j` > 1) are not supported and `r` > 1 is rejected for more than one block (see below).

**What the sweeps converge to.** With `r` = 1, and if every block keeps the nonzero singular directions needed for its least-squares update (as the default cutoff does, which removes only numerically negligible singular values), each block fit minimizes the full least-squares objective (totals and known values) over the cells of the block. The sweeps are then block coordinate descent on a convex problem and converge toward a least-squares fit of the full problem, which reproduces consistent totals within the bounds ([Example 5](@ref 5-reduced-block-wise-models)). The returned table is the last sweep, i.e. this fit up to the stopping rule.

If the full problem has several least-squares solutions (the usual case), the sweeps reach one of them, not necessarily the minimum-norm (Step 2) solution of the full model. A cutoff `rcond` is applied to each block separately, so that the sweeps then fit another objective than the full model with the same cutoff, and the result depends on the partition (a counterexample is in [Limitations](@ref limitations)).

**Refinement (`r` > 1).** With one block, the reduced model equals the full model for every `r`. With more than one block, `r` > 1 raises a `TMPinvError`: every block fit would build its residual slacks `Q` from the residuals of its own model rows, given the current values of the other blocks. The objective would then change between the block updates, and the sweeps would not minimize a common objective (a 4 × 4 table with unit totals, a known unit diagonal and x ≥ 0, whose only solution is the identity, gave 0.625 on the diagonal with every block *"optimal"*).

**Cost and results.** A sweep costs one CLSP fit per block, i.e. an SVD of a (r − 1 + c − 1 + k\_block) × (r − 1)(c − 1) matrix instead of one of the full (m + p + k) × m·p matrix. The number of sweeps (`result.sweeps`) depends on the problem (a few to a few dozen in the examples). The tolerances scale with the cells, the totals and the known values, so that the units of the table hardly change it (the 4 × 4 table above takes 27 sweeps in units of 10⁻⁹, 1 and 10⁶). `result.model` holds the block fits of the last sweep.

**Check.** When the sweeps stop, every total and known value of the table is compared with its tolerance, sqrt(`tolerance`) times its terms (as the row check of CLSP) plus 4 times the tolerances of the stopping rule of its cells. If one is unmet while the row and column totals agree (their sums differ by at most the smallest tolerance of a total), a warning is issued: known values or bounds conflict with the totals, or the sweeps stopped far from the fit. Totals that disagree cannot be met by any table, and their least-squares fit, as in the full model, is not warned about.

`result.converged` is `true` if the sweeps met the stopping rule, every block fit of the last sweep converged and no cell was replaced; it does not cover the totals and known values (an inconsistent table also converges). `result.check` holds the stopping criterion of the last sweep, `change` (the largest change of a cell in units of its tolerance, times q/(1 − q) of a slow contraction), and `residual`, the largest residual of a total or known value of `result.x` in units of its tolerance (≤ 1: met).

**Symmetry.** `symmetric = true` averages the table after the sweeps with its transpose. For a symmetric problem (`b_row` = `b_col`, symmetric known values and bounds), the average is again a least-squares fit, but, like the sweeps, not necessarily the one of the full model. `result.check.residual` describes the symmetrized table (which can miss a known value whose mirror cell differs, as in the full model), the warning of the check the table of the sweeps.

## [`replace_value`](@id replace_value)

Since the bounds are enforced by CLSP, `replace_value` no longer replaces out-of-bound values of the fit. It applies only to

- the cells of a (full or block) model whose bounded Step 1 did not converge (in the reduced model, a block fit of the last sweep), i.e. `model.status["step1"]` starts with *"not converged"*: both the active-set method and the Clarabel fallback failed, and CLSP kept the last feasible point, which is not a verified least-squares solution;
- the cells that violate their bounds by more than `tolerance` after the symmetrization (`symmetric = true` with asymmetric bounds, [Example 7](@ref 7-replace_value-and-replaced)), together with their mirror cells, so that the table stays symmetric.

The default `NaN` marks these cells as missing; `nothing` keeps the estimate. The replaced cells are reported in the `Matrix{Bool}` `result.replaced` (all `false` for a converged fit), and `result.model` keeps the unreplaced CLSP estimate. In the reduced model, all cells of a block whose Step 1 did not converge in the last sweep are replaced, and a replaced cell sets `result.converged` to `false` and `result.check.residual` to `NaN`.

In versions before pytmpinv 5.0.0 and rtmpinv 3.0.0, bounds were handled by a heuristic: the cells within their bounds were frozen as known values (rows of `M`), the model was re-estimated and the cells that remained out of bounds were replaced by `replace_value` (`NaN` by default). This heuristic was removed in pytmpinv 5.0.0.
