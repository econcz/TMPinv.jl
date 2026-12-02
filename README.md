# TMPinv.jl — Tabular Matrix Problems via Pseudoinverse Estimation

**Tabular Matrix Problems via Pseudoinverse Estimation (TMPinv)** is a two-step estimation method that reformulates structured table-based systems — such as allocation problems, transaction matrices and input–output tables — as structured least-squares problems. Based on the [Convex Least Squares Programming (CLSP)](https://github.com/econcz/CLSP.jl "Convex Least Squares Programming") framework, TMPinv solves systems with row and column constraints, block structure and optionally reduced dimensionality by (1) constructing a canonical constraint form and applying a pseudoinverse-based projection, followed by (2) a convex-programming correction stage that selects, among the equally well-fitting solutions, the one closest to the pseudoinverse estimate in a Lasso, Ridge or Elastic Net sense. Bounds on the cells (e.g. non-negativity, upper limits or fixed cells) are enforced exactly by CLSP; the totals and known values are fitted in least squares (see [How TMPinv Works](#how-tmpinv-works) and [Limitations](#limitations)). All calculations use `Float64` precision.

The method is described in Bolotov (2025), see [Bibliography](#bibliography). Version 1.0.0 of TMPinv.jl is a port of version 3.0.0 of the R package [rtmpinv](https://cran.r-project.org/package=rtmpinv) to Julia, which implements the methodology of version 5.0.0 of the Python package [pytmpinv](https://github.com/econcz/pytmpinv) (and, through [CLSP.jl](https://github.com/econcz/CLSP.jl) 1.0.0, of pyclsp 5.0.0); the [Julia-specific differences](#julia-specific-differences) are listed below. Changes between versions are listed in [CHANGELOG.md](CHANGELOG.md).

## Contents

- [Installation](#installation)
- [How TMPinv Works](#how-tmpinv-works): [Problem Types](#problem-types), [The Canonical Form](#the-canonical-form), [Bounds](#bounds), [Step 2](#step-2), [Zero Diagonal and Symmetry](#zero-diagonal-and-symmetry), [Reduced (Block-Wise) Models](#reduced-block-wise-models), [`replace_value`](#replace_value)
- [Examples](#examples):
  [1. Input-Output-Type Table with x ≥ 0 and Known Cells](#1-quick-example-an-input-output-type-table-with-x--0-and-known-cells),
  [2. Lower, Upper and Cell-Specific Bounds](#2-lower-upper-and-cell-specific-bounds),
  [3. A Zero Diagonal: Soft Rows vs. Exact Zeros](#3-a-zero-diagonal-soft-rows-vs-exact-zeros),
  [4. Inconsistent Totals: ρ, Residual and Status](#4-inconsistent-totals-ρ-residual-and-status),
  [5. Reduced (Block-Wise) Models](#5-reduced-block-wise-models),
  [6. Reading the Results and Diagnostics](#6-reading-the-results-and-diagnostics),
  [7. `replace_value` and `replaced`](#7-replace_value-and-replaced)
- [User Reference](#user-reference): [TMPinv Keywords](#tmpinv-keywords), [CLSP Keywords](#clsp-keywords), [Returns](#returns), [Methods](#methods), [Errors](#errors)
- [Warnings and Troubleshooting](#warnings-and-troubleshooting)
- [Limitations](#limitations)
- [Julia-Specific Differences](#julia-specific-differences)
- [What's New in 1.0.1](#whats-new-in-101)
- [What's New in 1.0.0](#whats-new-in-100)
- [Citing](#citing)
- [Acknowledgements](#acknowledgements) · [Bibliography](#bibliography) · [License](#license)

## Installation

```julia
using Pkg
Pkg.add(url = "https://github.com/econcz/CLSP.jl")
Pkg.add(url = "https://github.com/econcz/TMPinv.jl")
```

The package requires Julia ≥ 1.10 and CLSP.jl 1.0.0 (with JuMP, OSQP, Clarabel and HiGHS, installed automatically).

## How TMPinv Works

### In Plain Terms

A tabular matrix problem asks for the cells of a table X ∈ ℝ^{m×p} when only some aggregate information is known: the row totals, the column totals and, possibly, some cells. The problem is usually underdetermined (there are more cells than totals) and, if the totals come from different sources, inconsistent (the row totals and the column totals do not add up to the same grand total).

`tmpinv()` writes the problem as an allocation problem (AP (TM)) of CLSP, `CLSP.clsp(problem = "ap", ...)`, and returns the estimated table together with the fitted `CLSPModel`(s). CLSP solves it in two steps:

1. **Step 1** computes the minimum-norm least-squares solution with a pseudoinverse. If `bounds` on the cells are set, the bounded least-squares problem is solved instead (bounded-variable least squares, an active-set method that moves cells to and from their bounds).
2. **Step 2** keeps the best achievable fit of Step 1 fixed and, among all tables that attain it, chooses the one closest to the unbounded Step 1 estimate in a Lasso (L1), Ridge (L2) or Elastic Net sense, subject to the bounds. With the default α = 1 (Ridge), this is the minimum-norm (bounded) least-squares table.

Please note that the totals and the known values are fitted *in least squares*: if they are consistent and compatible with the bounds, they are reproduced exactly (up to rounding); otherwise, they are traded off against each other. Only the `bounds` (and the signs of the slacks of `S`) are enforced exactly. A hard-constraint mode is not implemented in CLSP.

### Problem Types

TMPinv covers the following variants of the problem, which can be combined:

- **Row and column totals** (`b_row`, `b_col`): the sums of the rows and of the columns of X, both required (at least 2 entries each).
- **Grouped totals** (`i`, `j`): each entry of `b_row` is the sum of `i` consecutive rows, each entry of `b_col` the sum of `j` consecutive columns, so that m = `length(b_row)`·`i` and p = `length(b_col)`·`j`.
- **Known values** (`M`, `b_val`): linear restrictions on the cells, typically the selection of known cells (rows of an identity matrix) with their values in `b_val`.
- **Inequality totals** (`S`): a total can be a "≤" or "≥" condition instead of an equality (a diagonal sign matrix, signed slacks).
- **Bounds** (`bounds`): lower and/or upper bounds on all cells or on each cell, e.g. non-negativity `(0, nothing)`; lo = hi fixes a cell.
- **Zero diagonal** (`zero_diagonal`): x_kk = 0, e.g. for trade or flow matrices, as soft model rows (`true`) or exactly via bounds (`"exact"`).
- **Symmetry** (`symmetric`): a symmetric table, obtained by averaging the estimate with its transpose.
- **Reduced (block-wise) models** (`reduced`): a large table is estimated block by block, by repeated sweeps over smaller problems on contiguous blocks.

### The Canonical Form

```text
A z = b,      A = [ C  S ]      z = [ x ]      b = [ b_row ]
                  [ M  0 ]          [ y ]          [ b_col ]
                                                   [ b_val ]
```

- x ∈ ℝ^{m·p} is X stored row by row (`x[k]` is the cell (div(k − 1, p) + 1, rem(k − 1, p) + 1)), returned as the m × p matrix `result.x`; the columns of `M` and the entries of `bounds` refer to this row-major order (`vec(permutedims(X))`), not to Julia's column-major `vec(X)`;
- `C` are the constraint rows built by CLSP from m, p, `i` and `j`: `length(b_row)` row-sum rows followed by `length(b_col)` column-sum rows;
- `S` (optional) holds the coefficients of the slacks y of the totals: S_kk = +1 makes total k a "≤" condition and S_kk = −1 a "≥" condition, since the slacks are restricted to y ≥ 0 (`slack_sign = true`, the default when `S` is supplied);
- `M` are the model rows with right-hand side `b_val`, e.g. the known cells; with `zero_diagonal = true`, the rows x_kk = 0 are added to `M` (and the zeros to `b`) by CLSP;
- the bounds lb ≤ x ≤ ub are not rows of `A`: they are constraints of both steps.

The fitted CLSP model is `result.model` (a vector of `CLSPModel`s in the reduced model): `model.A` and `model.b` are the canonical system above, and `model.status`, `model.rho` and `model.residual` report the outcome of the fit (see Example 6). For the mathematical details of both steps, including the numerical-rank policy (`rcond`) and the verification of Step 2, see the [CLSP.jl documentation](https://github.com/econcz/CLSP.jl "Convex Least Squares Programming").

### Bounds

`bounds` are passed to CLSP and enforced exactly in both steps:

- in Step 1 by bounded-variable least squares (BVLS: the Lawson–Hanson active-set method in the bounded form of Stark and Parker, with pseudoinverse subproblems on the free cells), whose result is verified by the Karush–Kuhn–Tucker (KKT) conditions of the bounded least-squares problem; if the active set does not converge, the same problem is solved by a bounded least-squares fallback with Clarabel, with a warning;
- in Step 2 as constraints of the convex program, whose solution is verified and clipped to the bounds.

An out-of-bound cell can therefore not occur in the CLSP estimate. A single pair `(lo, hi)` applies to all cells, a vector of m·p pairs (or an (m·p) × 2 matrix) to each cell; `nothing`, `NaN` and ±`Inf` denote an unbounded side. If the totals and known values cannot be met within the bounds, the bounds are kept and the totals are fitted in least squares: `model.rho` > 0 is then the smallest residual attainable under the bounds (Example 2).

In versions before pytmpinv 5.0.0 and rtmpinv 3.0.0, bounds were handled by a heuristic: the cells within their bounds were frozen as known values (rows of `M`), the model was re-estimated, and the cells that remained out of bounds were replaced by `replace_value` (`NaN` by default). This heuristic was removed in pytmpinv 5.0.0.

### Step 2

With `final = true` (the default), CLSP computes the fitted vector w* of the bounded least-squares problem of Step 1, its residual ρ = ‖`b` − w*‖₂ (`model.rho`), and the table

```text
z* = argmin (1 − α)‖z − zhat0‖₁ + α‖z − zhat0‖₂²   subject to   A_k z = w*,   lb ≤ x ≤ ub
```

where zhat0 is the unbounded Step 1 estimate (`model.zhat0`) and `A`_k is `A` with the singular values below the cutoff `rcond` set to zero. All values of α attain the same residual ρ; α only selects among the equally well-fitting tables. α = 1 (Ridge, the default) gives the unique minimum-norm (bounded) least-squares table, α = 0 (Lasso) a table with the smallest L1 deviation from the anchor, and 0 < α < 1 the Elastic Net. Without bounds (and without signed slacks), Step 2 returns the Step 1 estimate for every α. α must be a single value in [0, 1]; it can be chosen by cross-validation over the model rows with `CLSP.cv_alpha(result.model)`.

### Zero Diagonal and Symmetry

`zero_diagonal = true` adds the soft model rows x_kk = 0, k = 1, …, min(m, p), which CLSP fits in least squares like the totals: if the totals cannot be met with a zero diagonal, the diagonal cells become nonzero. A known value of a diagonal cell in `M` is kept together with its row x_kk = 0, so both are traded off (e.g. 2 × 2 totals of 2 and x₁₁ = 3 give x₁₁ = 1.2). `zero_diagonal = "exact"` instead sets the bounds of the diagonal cells to `(0, 0)`, which makes them exactly zero (the misfit, if any, is then carried by the totals; Example 3). The bounds of the diagonal cells must admit 0.

`symmetric = true` returns the symmetric table 0.5·(x + xᵀ) and requires m = p. The symmetrization is applied to `result.x` only (not to `result.model`) and after the fit: the totals of a symmetric table are reproduced if `b_row` = `b_col`, the bounds are preserved if they are symmetric (the bounds of the cells (k, l) and (l, k) are equal), and a known cell is preserved if its mirror cell is known with the same value. For symmetry in the model itself, add symmetry rows x_kl − x_lk = 0 to `M` (with zeros in `b_val`) in a full-model solve.

### Reduced (Block-Wise) Models

With `reduced = (r, c)`, the table is split into contiguous blocks of at most (r − 1) × (c − 1) cells, and the full problem is solved by block-coordinate (Gauss–Seidel) sweeps: in each sweep, every block is fitted in turn by CLSP as an AP (TM) problem with the other blocks fixed at their current values:

- the row (column) totals of a block are the entries of `b_row` (`b_col`) minus the current sums of the other blocks' cells in these rows (columns), so that the blocks are linked through the totals of the full table;
- the known values (`M` must consist of rows of the identity matrix; repeated rows on the same cell, e.g. a known diagonal cell and x_kk = 0, are passed to the block of the cell as separate rows with their own values, as in the full model, and their mean is used only for the start), the `bounds` and an exact zero diagonal are mapped to the blocks; with `zero_diagonal = true`, the zero diagonal is added as known zeros. The keywords of `CLSP.clsp` are passed to every block fit;
- the sweeps start from the minimum-norm table of the totals, with the known values inserted and clipped to the bounds, and stop when the largest change of a cell between two sweeps is below `tolerance` · max |x| (`tolerance` for a zero table), or after `sweep_limit` sweeps (default *100*) with a warning;
- `S` is ignored (with a warning), and grouped totals (`i`, `j` > 1) are not supported.

With `r` = 1, and if every block keeps the nonzero singular directions needed for its least-squares update (the default cutoff removes only numerically negligible singular values; a cutoff `rcond` is applied to each block separately, so that the fit then depends on the partition), each block fit minimizes the full least-squares objective (totals and known values) over the cells of the block, so that the sweeps are block coordinate descent on a convex problem: they converge toward a least-squares fit of the full problem, which reproduces consistent totals within the bounds (Example 5); the returned table is the last sweep, i.e. this fit up to the stopping rule. If the full problem has several least-squares solutions (the usual case), the sweeps reach one of them, not necessarily the minimum-norm (Step 2) solution of the full model. A sweep costs one CLSP fit per block, i.e. an SVD of a (r − 1 + c − 1 + k_block) × (r − 1)(c − 1) matrix instead of one of the full (m + p + k) × m·p matrix, and the number of sweeps (`result.sweeps`) depends on the problem (a few to several dozen in the examples). `result.model` holds the block fits of the last sweep; `symmetric = true` averages the table after the sweeps with its transpose: for a symmetric problem (`b_row` = `b_col`, symmetric known values and bounds), the average is again a least-squares fit, but, like the sweeps, not necessarily the one of the full model. With one block, the reduced model equals the full model for every `r`. With several blocks, `r` > 1 raises an input error: every block fit would build its residual slacks `Q` from the residuals of its own model rows, given the current values of the other blocks, so that the objective would change between the block updates and the sweeps would not minimize a common objective (a 4 × 4 table with unit totals, a known unit diagonal and x ≥ 0, whose only solution is the identity, gave 0.625 on the diagonal with every block *'optimal'*).

### `replace_value`

Since the bounds are enforced by CLSP, `replace_value` no longer replaces out-of-bound values of the fit. It applies only to

- the cells of a (full or block) model whose bounded Step 1 did not converge (in the reduced model, a block fit of the last sweep), i.e. `model.status["step1"]` starts with *"not converged"* (both the active-set method and the Clarabel fallback failed, and CLSP kept the last feasible point, which is not a verified least-squares solution), and
- the cells that violate their bounds by more than `tolerance` after the symmetrization (`symmetric = true` with asymmetric bounds, Example 7), together with their mirror cells (so that the table stays symmetric).

The default `NaN` marks these cells as missing; `nothing` keeps the estimate. The replaced cells are reported in the `Matrix{Bool}` `result.replaced` (all `false` for a converged fit), and `result.model` keeps the unreplaced CLSP estimate.

## Examples

Each example below is self-contained; the output shown was produced by running it with TMPinv.jl 1.0.1 and CLSP.jl 1.0.1 (Julia 1.13.4, macOS arm64). Examples 2–4 and 7 use no random data and reproduce the output of the corresponding pytmpinv examples (except the 5×5 table of Example 3); the random data of Examples 1, 5 and 6 are drawn with `Random.Xoshiro`, so they differ from those of pytmpinv and rtmpinv (in Example 1, the seed is one for which, as in pytmpinv's example, the unbounded estimate has negative cells).

### 1. Quick Example: an Input-Output-Type Table with x ≥ 0 and Known Cells

```julia
using TMPinv, LinearAlgebra, Printf, Random, Statistics

# AP (TM), based on a symmetric input-output-type table with known cell pairs and x ≥ 0

seed   = 12
rng    = Xoshiro(seed)

# sample (dataset)
m, p   = 8, 8                                                # matrix dimensions (m x p)
X_true = abs.(randn(rng, m, p))                              # non-negative X_true
X_true[rand(rng, m, p) .< 0.4] .= 0.0                        # empty cells
X_true = (X_true + X_true') / 2                              # symmetric X_true
k      = randperm(rng, m * p)[1:round(Int, 0.15 * m * p)] .- 1    # cells (0-based, row by
idx    = sort(unique([k; mod.(k, p) .* p .+ div.(k, p)])) .+ 1    # row), 15% of total, with
                                                                  # their mirror cells
# model
M      = Matrix{Float64}(I, m * p, m * p)[idx, :]            # rows of the unit matrix
b_row  = vec(sum(X_true; dims = 2))                          # row sums (length m)
b_col  = vec(sum(X_true; dims = 1))                          # column sums (length p)
xt     = vec(permutedims(X_true))                            # the cells, row by row
b_val  = xt[idx]
result = tmpinv(M = M, b_row = b_row, b_col = b_col, b_val = b_val,
                bounds = (0, nothing),                       # x ≥ 0, enforced exactly
                symmetric = true,
                alpha = 1.0)                                 # unique, minimum-norm (α = 1)
x_free = tmpinv(M = M, b_row = b_row, b_col = b_col, b_val = b_val,
                symmetric = true).x                          # the same model without bounds

# results
println("true X:"); display(round.(X_true; digits = 4))
println("X_hat:");  display(round.(result.x; digits = 4))
xh     = vec(permutedims(result.x))
println("min(X_hat)             : ", minimum(result.x))
@printf("min(X_hat), unbounded  : %.4f\n", minimum(x_free))
@printf("max |row sums - b_row| : %.2e\n", maximum(abs.(vec(sum(result.x; dims = 2)) - b_row)))
@printf("max |col sums - b_col| : %.2e\n", maximum(abs.(vec(sum(result.x; dims = 1)) - b_col)))
@printf("max |known - b_val|    : %.2e\n", maximum(abs.(xh[idx] - b_val)))
st     = result.model.status
println("status: ", st["step1"], " / ", st["final"], " / ", st["solver"])
@printf("rho = %.2e, residual = %.2e, replaced = %d\n",
        result.model.rho, result.model.residual, count(result.replaced))
@printf("R2_user_defined: %.4f\n", 1 - sum((xt - xh) .^ 2) / sum((xt .- mean(xt)) .^ 2))
```

Output:

```text
true X:
8×8 Matrix{Float64}:
 0.9179  0.0     1.3978  0.0369  0.0     1.0674  0.3946  0.8356
 0.0     0.0     0.5369  0.216   1.4117  0.4081  0.7769  0.3865
 1.3978  0.5369  1.4739  0.5693  0.0258  0.0     0.1985  0.9326
 0.0369  0.216   0.5693  0.3996  0.0     0.1152  0.9857  0.0
 0.0     1.4117  0.0258  0.0     1.5919  0.4512  0.5728  0.5506
 1.0674  0.4081  0.0     0.1152  0.4512  0.8991  0.0692  0.2532
 0.3946  0.7769  0.1985  0.9857  0.5728  0.0692  0.0     0.0729
 0.8356  0.3865  0.9326  0.0     0.5506  0.2532  0.0729  1.4401
X_hat:
8×8 Matrix{Float64}:
 0.9179  0.5993  0.6086  0.106   0.5436  1.0674  0.2313  0.576
 0.5993  0.0     0.8218  0.3192  0.7567  0.4081  0.4444  0.3865
 0.6086  0.8218  0.831   0.3284  0.766   0.5267  0.4537  0.7984
 0.106   0.3192  0.3284  0.0     0.2634  0.0241  0.9857  0.2959
 0.5436  0.7567  0.766   0.2634  0.701   0.4512  0.3887  0.7334
 1.0674  0.4081  0.5267  0.0241  0.4512  0.2224  0.0692  0.4942
 0.2313  0.4444  0.4537  0.9857  0.3887  0.0692  0.0764  0.4211
 0.576   0.3865  0.7984  0.2959  0.7334  0.4942  0.4211  0.7659
min(X_hat)             : 0.0
min(X_hat), unbounded  : -0.1267
max |row sums - b_row| : 1.69e-14
max |col sums - b_col| : 1.69e-14
max |known - b_val|    : 2.30e-14
status: converged / optimal / OSQP
rho = 1.34e-14, residual = 6.28e-14, replaced = 0
R2_user_defined: 0.3520
```

Without bounds, the minimum-norm estimate contains negative cells. With `bounds = (0, nothing)`, the estimate is non-negative exactly, and the totals and the known cells (chosen in mirror pairs, so that they are consistent with the symmetry) are met up to rounding.

### 2. Lower, Upper and Cell-Specific Bounds

```julia
using TMPinv, Printf

# AP (TM) 3×3 with known row and column sums: lower, upper and cell-specific bounds

b_row  = [1, 10, 10]                                         # row sums
b_col  = [1, 10, 10]                                         # column sums
lohi   = Any[(0, nothing) for _ in 1:9]                      # x ≥ 0 for all cells,
lohi[5] = (0, 4.5)                                           # x_22 ≤ 4.5,
lohi[9] = (5, 5)                                             # x_33 = 5 (a fixed cell)
for (label, bounds) in [("unbounded            ", nothing),
                        ("bounds = (0, nothing)", (0, nothing)),
                        ("cell-specific        ", lohi),
                        ("bounds = (0, 4.6)    ", (0, 4.6))]    # infeasible with the totals
    result = tmpinv(b_row = b_row, b_col = b_col, bounds = bounds)
    model  = result.model
    @printf("%s: step1 = %s, rho = %.4f, residual = %.4f\n", label,
            model.status["step1"], model.rho, model.residual)
    display(round.(result.x; digits = 4))
    println("  row sums: ", round.(vec(sum(result.x; dims = 2)); digits = 4),
            " column sums: ", round.(vec(sum(result.x; dims = 1)); digits = 4))
end
```

Output:

```text
unbounded            : step1 = converged, rho = 0.0000, residual = 0.0000
3×3 Matrix{Float64}:
 -1.6667  1.3333  1.3333
  1.3333  4.3333  4.3333
  1.3333  4.3333  4.3333
  row sums: [1.0, 10.0, 10.0] column sums: [1.0, 10.0, 10.0]
bounds = (0, nothing): step1 = converged, rho = 0.0000, residual = 0.0000
3×3 Matrix{Float64}:
 0.0  0.5   0.5
 0.5  4.75  4.75
 0.5  4.75  4.75
  row sums: [1.0, 10.0, 10.0] column sums: [1.0, 10.0, 10.0]
cell-specific        : step1 = converged, rho = 0.0000, residual = 0.0000
3×3 Matrix{Float64}:
 0.0   0.75  0.25
 0.75  4.5   4.75
 0.25  4.75  5.0
  row sums: [1.0, 10.0, 10.0] column sums: [1.0, 10.0, 10.0]
bounds = (0, 4.6)    : step1 = converged, rho = 0.4899, residual = 0.4899
3×3 Matrix{Float64}:
 0.0  0.6  0.6
 0.6  4.6  4.6
 0.6  4.6  4.6
  row sums: [1.2, 9.8, 9.8] column sums: [1.2, 9.8, 9.8]
```

The unbounded minimum-norm estimate has a negative cell. With x ≥ 0, the cell x_11 is fixed at 0 and the other cells are re-estimated, so that the totals are met exactly; the cell-specific bounds (x_22 ≤ 4.5, x_33 = 5) hold exactly as well. The bounds (0, 4.6) are infeasible with the totals, so the totals are fitted in least squares (ρ = 0.4899).

### 3. A Zero Diagonal: Soft Rows vs. Exact Zeros

```julia
using TMPinv, LinearAlgebra, Printf, Random

# AP (TM) 3×3 with x ≥ 0: a zero diagonal as soft model rows vs. exact zeros via bounds

b_row  = [10, 1, 1]                                          # row sums
b_col  = [10, 1, 1]                                          # column sums
for zero_diagonal in (true, "exact")
    result = tmpinv(b_row = b_row, b_col = b_col, bounds = (0, nothing),
                    zero_diagonal = zero_diagonal)
    @printf("zero_diagonal = %s: rho = %.4f\n", repr(zero_diagonal), result.model.rho)
    display(round.(result.x; digits = 4))
    println("  row sums: ", round.(vec(sum(result.x; dims = 2)); digits = 4),
            " column sums: ", round.(vec(sum(result.x; dims = 1)); digits = 4))
end

# AP (TM) 5×5 trade matrix with a zero diagonal and feasible totals
rng    = Xoshiro(42)
X_true = 2 .* rand(rng, 5, 5) .* (1 .- I(5))                 # zero diagonal
result = tmpinv(b_row = vec(sum(X_true; dims = 2)), b_col = vec(sum(X_true; dims = 1)),
                bounds = (0, nothing), zero_diagonal = "exact")
@printf("5×5, zero_diagonal = \"exact\": diagonal = %s residual = %.1e\n",
        diag(result.x), result.model.residual)
```

Output:

```text
zero_diagonal = true: rho = 5.0596
3×3 Matrix{Float64}:
 3.2  2.6  2.6
 2.6  0.0  0.0
 2.6  0.0  0.0
  row sums: [8.4, 2.6, 2.6] column sums: [8.4, 2.6, 2.6]
zero_diagonal = "exact": rho = 6.5320
3×3 Matrix{Float64}:
 0.0     3.6667  3.6667
 3.6667  0.0     0.0
 3.6667  0.0     0.0
  row sums: [7.3333, 3.6667, 3.6667] column sums: [7.3333, 3.6667, 3.6667]
5×5, zero_diagonal = "exact": diagonal = [0.0, 0.0, 0.0, 0.0, 0.0] residual = 6.6e-15
```

Non-negative cells cannot meet these totals with a zero diagonal. `zero_diagonal = true` adds the rows x_kk = 0 as least-squares rows (the diagonal is fitted, here x_11 = 3.2), while `"exact"` fixes x_kk = 0 by bounds and fits the totals alone (a larger ρ). For feasible totals (the 5×5 table), the exact zero diagonal comes with a residual at the rounding level.

### 4. Inconsistent Totals: ρ, Residual and Status

```julia
using TMPinv, Printf

# AP (TM) 3×3 with inconsistent totals (row sums: 21, column sums: 22)

b_row  = [1, 10, 10]                                         # row sums
b_col  = [1, 10, 11]                                         # column sums
for (bounds, alpha) in [(nothing, 1.0), ((0, nothing), 0.0), ((0, nothing), 0.5),
                        ((0, nothing), 1.0)]
    result = tmpinv(b_row = b_row, b_col = b_col, bounds = bounds, alpha = alpha)
    model  = result.model
    @printf("bounds = %s, alpha = %.1f: step1 = %s, final = %s, solver = %s\n",
            repr(bounds), alpha, model.status["step1"], model.status["final"],
            model.status["solver"])
    @printf("  rho = %.4f, residual = %.4f, nrmse = %.4f\n", model.rho, model.residual,
            model.nrmse)
    display(round.(result.x; digits = 4))
    println("  row sums: ", round.(vec(sum(result.x; dims = 2)); digits = 4),
            " column sums: ", round.(vec(sum(result.x; dims = 1)); digits = 4))
end
```

Output:

```text
bounds = nothing, alpha = 1.0: step1 = converged, final = optimal, solver = none (anchor feasible)
  rho = 0.4082, residual = 0.4082, nrmse = 0.0381
3×3 Matrix{Float64}:
 -1.7222  1.2778  1.6111
  1.2778  4.2778  4.6111
  1.2778  4.2778  4.6111
  row sums: [1.1667, 10.1667, 10.1667] column sums: [0.8333, 9.8333, 10.8333]
bounds = (0, nothing), alpha = 0.0: step1 = converged, final = optimal, solver = CLARABEL
  rho = 0.4082, residual = 0.4082, nrmse = 0.0381
3×3 Matrix{Float64}:
 0.0     0.4851  0.6816
 0.4167  4.6741  5.0759
 0.4167  4.6741  5.0759
  row sums: [1.1667, 10.1667, 10.1667] column sums: [0.8333, 9.8333, 10.8333]
bounds = (0, nothing), alpha = 0.5: step1 = converged, final = optimal, solver = CLARABEL
  rho = 0.4082, residual = 0.4082, nrmse = 0.0381
3×3 Matrix{Float64}:
 0.0     0.4167  0.75
 0.4167  4.7083  5.0417
 0.4167  4.7083  5.0417
  row sums: [1.1667, 10.1667, 10.1667] column sums: [0.8333, 9.8333, 10.8333]
bounds = (0, nothing), alpha = 1.0: step1 = converged, final = optimal, solver = OSQP
  rho = 0.4082, residual = 0.4082, nrmse = 0.0381
3×3 Matrix{Float64}:
 0.0     0.4167  0.75
 0.4167  4.7083  5.0417
 0.4167  4.7083  5.0417
  row sums: [1.1667, 10.1667, 10.1667] column sums: [0.8333, 9.8333, 10.8333]
```

The row totals (21) and column totals (22) cannot both be met, so they are fitted in least squares: ρ = 0.4082 is the smallest attainable residual, attained by every α. α only selects among the fitted tables; for α = 0 (Lasso), several minimizers may exist.

### 5. Reduced (Block-Wise) Models

```julia
using TMPinv, LinearAlgebra, Printf, Random, Statistics

# AP (TM), based on a 40×40 trade matrix with a zero diagonal and 20% of known values,
# estimated as reduced models of (20, 20), i.e. 3×3 blocks of at most 19×19 cells

seed   = 123456789
rng    = Xoshiro(seed)

# sample (dataset)
m, p   = 40, 40                                              # matrix dimensions (m x p)
X_true = abs.(randn(rng, m, p)) .* (1 .- I(m))               # non-negative, zero diagonal
idx    = randperm(rng, m * p)[1:round(Int, 0.2 * m * p)]     # cells (row by row), 20%

# model
M      = Matrix{Float64}(I, m * p, m * p)[idx, :]            # rows of the unit matrix
b_row  = vec(sum(X_true; dims = 2))                          # row sums (length m)
b_col  = vec(sum(X_true; dims = 1))                          # column sums (length p)
xt     = vec(permutedims(X_true))                            # the cells, row by row
b_val  = xt[idx]
result = tmpinv(M = M, b_row = b_row, b_col = b_col, b_val = b_val,
                bounds = (0, nothing),                       # x ≥ 0
                zero_diagonal = "exact",                     # x_kk = 0 via bounds
                reduced = (20, 20))                          # reduced models of (20, 20)

# results
println("blocks: ", length(result.model), " shapes: ", sort(unique([size(mo.x) for mo in result.model])))
println("sweeps: ", result.sweeps)
println("step1 : ", sort(unique([mo.status["step1"] for mo in result.model])),
        " final: ", sort(unique([mo.status["final"] for mo in result.model])))
println("min(X_hat) = ", minimum(result.x), "  max |diag(X_hat)| = ", maximum(abs.(diag(result.x))))
xh     = vec(permutedims(result.x))
@printf("max |known - b_val|: %.1e\n", maximum(abs.(xh[idx] - b_val)))
@printf("max relative error of the totals: %.1e\n",
        max(maximum(abs.(vec(sum(result.x; dims = 2)) ./ b_row .- 1)),
            maximum(abs.(vec(sum(result.x; dims = 1)) ./ b_col .- 1))))
ss_tot = sum((xt .- mean(xt)) .^ 2)
@printf("R2_user_defined: %.4f\n", 1 - sum((xt - xh) .^ 2) / ss_tot)
full   = tmpinv(M = M, b_row = b_row, b_col = b_col, b_val = b_val, bounds = (0, nothing),
                zero_diagonal = "exact")                     # the full model, for comparison
xf     = vec(permutedims(full.x))
@printf("full model: R2_user_defined = %.4f, max |X_hat - X_full| = %.4f, ‖X_hat‖ / ‖X_full‖ = %.4f\n",
        1 - sum((xt - xf) .^ 2) / ss_tot, maximum(abs.(result.x - full.x)),
        norm(result.x) / norm(full.x))
```

Output:

```text
blocks: 9 shapes: [(2, 2), (2, 19), (19, 2), (19, 19)]
sweeps: 33
step1 : ["converged"] final: ["optimal"]
min(X_hat) = 0.0  max |diag(X_hat)| = 0.0
max |known - b_val|: 6.8e-08
max relative error of the totals: 1.6e-09
R2_user_defined: 0.2535
full model: R2_user_defined = 0.2716, max |X_hat - X_full| = 0.2702, ‖X_hat‖ / ‖X_full‖ = 1.0035
```

The 40 × 40 table is estimated as 9 blocks (19 + 19 + 2 rows and columns) by block-coordinate (Gauss–Seidel) sweeps. The bounds (x ≥ 0 and the exact zero diagonal) hold, and the totals and the known values are reproduced up to the sweep tolerance; the reduced solution is close to, but not equal to, that of the full model.

### 6. Reading the Results and Diagnostics

```julia
using TMPinv, CLSP, LinearAlgebra, Printf, Random

# AP (TM) 5×5 with x ≥ 0 and 6 noisy known values (an inconsistent system), followed by the
# results

seed   = 7
rng    = Xoshiro(seed)

# sample (dataset)
m, p   = 5, 5                                                # matrix dimensions (m x p)
X_true = 3 .* rand(rng, m, p)
X_true[rand(rng, m, p) .< 0.3] .= 0.0                        # empty cells
idx    = randperm(rng, m * p)[1:6]                           # known cells (row by row)
xt     = vec(permutedims(X_true))

# model
result = tmpinv(M = Matrix{Float64}(I, m * p, m * p)[idx, :],
                b_val = xt[idx] + 0.3 .* randn(rng, 6),
                b_row = vec(sum(X_true; dims = 2)), b_col = vec(sum(X_true; dims = 1)),
                bounds = (0, nothing))
model  = result.model                                        # the CLSPModel

# results
println("X_hat:"); display(round.(result.x; digits = 4))
@printf("rho = %.4f, residual = %.4f, rank = %d of %d\n", model.rho, model.residual,
        model.rank, size(model.A, 2))
for key in ("step1", "rho", "final", "solver", "retry", "kkt_error", "bound_error", "eq_error")
    val = model.status[key]
    println("  ", rpad(key, 12), " ", val isa AbstractFloat ? @sprintf("%.1e", val) : val)
end
display(summary(result))
println("  Bootstrap t-test (NRMSE_partial):")
res    = ttest(model; sample_size = 30, seed = seed, partial = true)
for (key, val) in pairs(res)
    @printf("    %s: %.6f\n", key, val)
end
```

Output:

```text
X_hat:
5×5 Matrix{Float64}:
 1.7309  0.1099  0.0     2.403   0.0
 2.6045  1.9623  1.6929  1.1196  1.6456
 3.0903  1.5924  1.323   0.7496  1.2757
 0.0     2.0987  1.8293  1.256   0.9466
 2.6321  1.7807  1.5113  0.938   1.464
rho = 0.1620, residual = 0.1620, rank = 15 of 25
  step1        converged
  rho          bvls
  final        optimal
  solver       OSQP
  retry        nothing
  kkt_error    3.4e-15
  bound_error  0.0e+00
  eq_error     7.7e-15
Estimator Configuration:
  Generalized inverse:   Moore-Penrose
  Iterations (r):                    1
  Tolerance:                 1.490e-08
  Final correction:               true
  Regularization (α):           1.0000
  Bounds (x):                 [0, inf]
  Slack sign (S ≥ 0):            false
  Column scaling:                false
  Fixed variables:                   3

Numerical Stability:
  kappaC:                       1.4142
  kappaB:                       1.0763
  kappaA:                       9.0525
  rank:                             15

Goodness of Fit:
  r2_partial:                   0.9932
  nrmse:                        0.0148
  nrmse_partial:                0.0826
  z_lower:        min= 0.000e+00  max=    2.9009  mean=    1.3426  sd=    0.7844
  z_upper:        min= 0.000e+00  max=    3.2797  mean=    1.5179  sd=    0.8869
  x_lower:        min= 0.000e+00  max=    2.9009  mean=    1.3426  sd=    0.7844
  x_upper:        min= 0.000e+00  max=    3.2797  mean=    1.5179  sd=    0.8869
  y_lower:        min=       NaN  max=       NaN  mean=       NaN  sd=       NaN
  y_upper:        min=       NaN  max=       NaN  mean=       NaN  sd=       NaN

  Bootstrap t-test (NRMSE_partial):
    p_one_left: 0.700637
    p_one_right: 0.299363
    p_two_sided: 0.598726
    nrmse: 0.082605
    mean_null: 0.081510
    std_null: 0.011275
    failures: 0.000000
```

The noisy known values are inconsistent with the totals under x ≥ 0, so ρ > 0. `result.model` is the `CLSPModel` of the fit: its `status` reports a converged bounded Step 1 and a verified Step 2; `summary(result)` and `ttest` are those of CLSP.jl.

### 7. `replace_value` and `replaced`

```julia
using TMPinv

# AP (TM) 3×3 symmetric table with an asymmetric cell-specific bound: replace_value

X_true = [0.0 2.0 1.0;
          2.0 0.0 3.0;
          1.0 3.0 0.0]
lohi   = Any[(0, nothing) for _ in 1:9]                      # x ≥ 0
lohi[2] = (0, 0.1)                                           # x_12 ≤ 0.1, but not x_21
for replace_value in (NaN, nothing)
    global result = tmpinv(b_row = vec(sum(X_true; dims = 2)),
                           b_col = vec(sum(X_true; dims = 1)), bounds = lohi,
                           symmetric = true, replace_value = replace_value)
    cells = sort(Tuple.(findall(result.replaced)))
    println("replace_value = ", repr(replace_value), ": replaced cells = ",
            isempty(cells) ? "[]" : cells)
    display(round.(result.x; digits = 4))
end
println("CLSP estimate before the symmetrization (x_12 ≤ 0.1 holds):")
display(round.(result.model.x; digits = 4))
```

Output:

```text
replace_value = NaN: replaced cells = [(1, 2), (2, 1)]
3×3 Matrix{Float64}:
   1.2833  NaN       1.1542
 NaN         2.6167  1.8208
   1.1542    1.8208  1.025
replace_value = nothing: replaced cells = []
3×3 Matrix{Float64}:
 1.2833  0.5625  1.1542
 0.5625  2.6167  1.8208
 1.1542  1.8208  1.025
CLSP estimate before the symmetrization (x_12 ≤ 0.1 holds):
3×3 Matrix{Float64}:
 1.2833  0.1     1.6167
 1.025   2.6167  1.3583
 0.6917  2.2833  1.025
```

The bound x_12 ≤ 0.1 holds in the CLSP estimate, but not after the symmetrization x = (x + xᵀ)/2, so both cells are set to `replace_value` (NaN) and marked in `replaced`; with `replace_value = nothing`, they keep the symmetrized values.

## User Reference

For comprehensive information on the estimator's capabilities, advanced configuration options, and implementation details, please refer to the [CLSP.jl package](https://github.com/econcz/CLSP.jl "Convex Least Squares Programming"), on which TMPinv is based, and to `?tmpinv`.

To ensure cross-platform reproducibility, all CLSP implementations use a modified condition number function based on singular values, with a relative cutoff equal to `cond_tolerance * the largest singular value`.

```julia
using TMPinv
result = tmpinv(; S = nothing, M = nothing, b_row = nothing, b_col = nothing, b_val = nothing,
                i = 1, j = 1, zero_diagonal = false, reduced = nothing, symmetric = false,
                bounds = nothing, replace_value = NaN, tolerance = sqrt(eps(Float64)),
                iteration_limit = 50, r = 1, final = nothing, alpha = nothing,
                cond_tolerance = nothing, slack_sign = nothing, sweep_limit = 100, kwargs...)
summary(result, i = nothing)
```

`tmpinv()` normalizes `bounds`, builds the CLSP problem(s) (the full model, or the block fits of the sweeps), and applies `replace_value`.

### TMPinv Keywords

`S` : *AbstractMatrix* with `length(b_row)` + `length(b_col)` rows, optional<br>
A diagonal sign slack (surplus) matrix with entries in *{0, ±1}* (a zero-padded subset of ±I; zero columns may be omitted):<br>
-   *0* enforces equality (== `b_row` or `b_col`),<br>
-  *1* enforces a lower-than-or-equal (≤) condition,<br>
- *–1* enforces a greater-than-or-equal (≥) condition.

The first `length(b_row)` rows correspond to the row totals, and the remaining `length(b_col)` rows to the column totals. The conditions are imposed through slacks y ≥ 0 (`slack_sign`, `true` by default when `S` is supplied): a total with S_kk = ±1 is free on its feasible side and remains a least-squares row on its infeasible side. Please note that, in the reduced model, `S` is ignored (with a warning).

`M` : *AbstractMatrix* of size *k × (m·p)*, optional<br>
A model matrix with entries in *{0, 1}*. Each row defines a linear restriction on the solution matrix stored row by row (row-major; cell (r, c) is column (r − 1)·p + c). The corresponding right-hand side values must be provided in `b_val`. This block is used to encode known cell values (least-squares rows, like the totals). Please note that, in the reduced model, `M` must consist of rows of an identity matrix (known cells; a cell may repeat).

`b_row` : *AbstractVector*<br>
Right-hand side vector of row totals (of row groups if `i` > 1). Please note that both `b_row` and `b_col` must be provided, with at least 2 finite entries each.

`b_col` : *AbstractVector*<br>
Right-hand side vector of column totals (of column groups if `j` > 1). A vector (also a matrix of one row or column) is accepted.

`b_val` : *AbstractVector* of length *k*<br>
Right-hand side vector of known cell values (finite).

`i` : *Integer*, default = *1*<br>
Number of rows in a row group: each entry of `b_row` is the sum of `i` consecutive rows, and the table has m = `length(b_row)` · `i` rows. Not supported in the reduced model.

`j` : *Integer*, default = *1*<br>
Number of columns in a column group: each entry of `b_col` is the sum of `j` consecutive columns, and the table has p = `length(b_col)` · `j` columns. Not supported in the reduced model.

`zero_diagonal` : *Bool* or `"exact"`, default = `false`<br>
If `true`, adds the soft model rows x_kk = 0 for the diagonal cells (least-squares rows, traded off against the totals in an inconsistent system). If `"exact"`, sets the bounds of the diagonal cells to (0, 0), which makes them exactly zero; their bounds in `bounds` must admit 0.

`reduced` : a pair of *Integer*s, optional<br>
Dimensions of the reduced problem. If specified, the problem is estimated by block-coordinate sweeps over contiguous submatrices of the original table. For example, `reduced = (6, 6)` implies *5×5* data blocks (edge blocks may be smaller). Each dimension must be at least 3. See [Reduced Models](#reduced-block-wise-models).

`sweep_limit` : *Integer*, default = *100*<br>
Maximum number of block sweeps in the reduced model (ignored in the full model). The sweeps stop when the largest change of a cell between two sweeps is below `tolerance` · max |x| (`tolerance` for a zero table); if this is not reached within `sweep_limit` sweeps, a warning is issued and the last table is returned. The number of sweeps performed is `result.sweeps`.

`symmetric` : *Bool*, default = `false`<br>
If `true`, enforces symmetry of the estimated solution matrix as x = 0.5 · (x + permutedims(x)), which requires m = p. Applies to `result.x` only (after the sweeps in the reduced model). For symmetry of `result.model`, add explicit symmetry constraints to `M` in a full-model solve instead.

`bounds` : `nothing`, a pair `(low, high)`, a vector of pairs or an *(m·p) × 2* matrix, default = `nothing`<br>
Bounds on cell values. If a single pair `(low, high)` is given, it is applied to all m·p cells. Example: `(0, nothing)`. A vector of one pair or of m·p pairs (row-major) is also accepted, as is a matrix with m·p rows and 2 columns. `nothing`, `NaN` and ±`Inf` denote an unbounded side, low = high fixes a cell, and low ≤ high is required. The bounds are enforced exactly by CLSP (see [Bounds](#bounds)); in the reduced model, they are mapped to the blocks.

`replace_value` : *Real*, `NaN` or `nothing`, default = `NaN`<br>
Replacement value for the cells of a full or block model whose bounded first step did not converge (`model.status["step1"]` starting with *"not converged"*), and for the cells that violate their bounds by more than `tolerance` after the symmetrization, together with their mirror cells (so that the table stays symmetric). If `nothing`, no cell is replaced. The replaced cells are marked in `result.replaced`. See [`replace_value`](#replace_value).

`tolerance` : *Real*, default = `sqrt(eps(Float64))`<br>
Tolerance passed to CLSP (the bound and KKT tolerances of the bounded first step, the convergence of the refinement for `r` > 1, the bound tolerance of the second-step verification sqrt(`tolerance`)·s_u, s_u = ‖zhat‖_∞ (else ‖zhat0‖_∞)), the tolerance of the bound check of `replace_value`, and the convergence tolerance of the sweeps of the reduced model.

`iteration_limit` : *Integer*, default = *50*<br>
Maximum number of passes of the bounded first step (after which the Clarabel fallback is used) and of iterations of the refinement loop (`r` > 1) in CLSP.

`slack_sign` : *Bool* or `nothing`, default = `nothing`<br>
If `true`, the slacks of `S` must be ≥ 0. If `nothing`, `true` if `S` is supplied, `false` otherwise. Ignored in the reduced model.

`cond_tolerance` : *Real* or `nothing`, default = `nothing`<br>
Singular-value cutoff for the custom condition number function. If `nothing`, the implementation uses an internal relative cutoff of `1e-14`.

### CLSP Keywords

The following keywords are passed to `CLSP.clsp` (of every block fit in the reduced model); see the CLSP.jl documentation for the details.

`r` : *Integer*, default = *1*<br>
Number of refinement iterations for the pseudoinverse-based estimator (used only with model rows `M`). For `r` > 1, the misfit of the model rows is moved into residual slacks, which changes the estimator. In the reduced model with more than one block, only `r` = 1 is supported (an input error otherwise).

`final` : *Bool* or `nothing`, default = `nothing` (`true`)<br>
If `true`, Step 2 (the convex correction) is solved; if `false`, `x` is the Step 1 estimate.

`alpha` : *Real* or `nothing`, default = `nothing`<br>
Regularization parameter (weight) of Step 2, a single value in [0, 1]:<br>
- `α = 0`: Lasso (L1 norm), solved with Clarabel<br>
- `α = 1`: Tikhonov Regularization/Ridge (L2 norm), solved with OSQP (retried with Clarabel if needed)<br>
- `0 < α < 1`: Elastic Net, solved with Clarabel; its effect depends on the units of the table (e.g. thousands instead of units; see the limitations of CLSP.jl)<br>
If `nothing`, α = 1. A vector or tuple of candidates, `NaN`, `Inf` and values outside [0, 1] throw a `CLSPError` (the selection of α by NRMSE was removed in pyclsp 5.0.0; use `CLSP.cv_alpha(result.model)`).

`scale` : *Bool* or `nothing` (in `kwargs...`), default = `nothing` (`false`)<br>
If `true`, the columns of `A` are equilibrated in both steps (useful for totals of very different magnitudes); the minimum-norm selection is then made in the scaled variables.

`Z`, `rcond`, `solver`, `solver_options...` : optional (in `kwargs...`)<br>
Further keywords of `CLSP.clsp`: the projector `Z` (diagonal (0/1) with bounds; of use in the full model only), the cutoff `rcond` (`false`: sqrt(max(size(`A`))·eps), robust to the structural rank deficiency of AP (TM) problems; `true`: `tolerance`; or a number), the solver of Step 2 (*"OSQP"* or *"CLARABEL"*) and its attributes (e.g. `eps_abs`).

### Returns

A `TMPinvResult` with the fields:

`full` : *Bool*<br>
`true` if this result comes from the full (non-reduced) model.

`model` : *CLSPModel* or *Vector{CLSPModel}*<br>
A single `CLSPModel` in the full model, or a vector of `CLSPModel`s for each reduced block in the reduced model (row-block by row-block; the fits of the last sweep). Each model holds the CLSP results, e.g. `status`, `rho`, `residual`, `zhat`, `zhat0`, `rank`, `fixed`, the condition numbers and the goodness-of-fit statistics, and can be passed to `CLSP.corr`, `CLSP.ttest` and `CLSP.cv_alpha`.

`x` : *Matrix{Float64}*<br>
Final estimated solution matrix of size *m × p*.

`replaced` : *Matrix{Bool}*<br>
Matrix of size *m × p* of the cells set to `replace_value` (all `false` if none).

`sweeps` : *Int* or `nothing`<br>
Number of block sweeps in the reduced model (`nothing` in the full model).

### Methods

`display(result)`<br>
Shows the type of the model (with the number of blocks and sweeps of a reduced model), `x` and the number of replaced cells.

`summary(result, i = nothing)`<br>
Returns the summary of the underlying CLSP fit (a `CLSP.CLSPSummary`), where `i` is the (1-based) index of a reduced-block model in `result.model`, required in the reduced model.

### Errors

Invalid inputs throw a `TMPinvError` (fields `message` and `code`; the counterpart of *TMPinvInputError* in pytmpinv and `tmpinvError` in rtmpinv), which can be caught with `try … catch e; e isa TMPinvError || rethrow(); … end`. Invalid keywords passed to CLSP (e.g. `alpha`) throw a `CLSPError` of CLSP.jl. A numerical step that does not reach its target issues a warning (an `@warn` log record), and the result is still returned; the outcome is recorded in `model.status` (Example 6).

## Warnings and Troubleshooting

| Message | Cause and remedy |
|---|---|
| *TMPinvError*: i must be a positive whole number. / j must be a positive whole number. | `i` or `j` is fractional (e.g. 1.9), ≤ 0, `NaN`, infinite or non-numeric. |
| *TMPinvError*: Both b_row and b_col must be provided. / Minimum length for b_row and b_col is 2. / b_row and b_col must not contain inf or NaN. | Missing, too short or non-finite totals. |
| *TMPinvError*: b_row must be real, not complex. / b_row must be a numeric vector. / S must be a numeric matrix. / M must be a numeric matrix. | Complex or non-numeric data (likewise `b_col`, `b_val`). |
| *TMPinvError*: b_row must be a vector (or a matrix of one row or column), got shape (…). (likewise `b_col`) | Totals of more than one dimension. |
| *TMPinvError*: i and j are too large: the table would have more than 2147483647 cells. | The m·p columns of the model are too many; a smaller table can still exceed the memory (see [Limitations](#limitations)). |
| *TMPinvError*: Bounds length … does not match number of variables …. / bounds must be nothing, a (low, high) pair, or a sequence of (low, high) pairs. / bounds must satisfy low ≤ high. | Malformed `bounds`: the number of pairs must be 1 or m·p, each pair must have 2 numeric (or `nothing`) sides. |
| *TMPinvError*: zero_diagonal must be true, false or "exact". / zero_diagonal = "exact" requires bounds that admit 0 on the diagonal. | Invalid `zero_diagonal`, or bounds of a diagonal cell that exclude 0. |
| *TMPinvError*: S must have … rows. / S must be a zero-padded subset of ±I. | `S` must have one row per total (`length(b_row)` + `length(b_col)`) and entries in {0, ±1}, at most one nonzero per row and column. |
| *TMPinvError*: Both M and b_val must be defined. / M must have exactly … columns. / b_val must not contain inf or NaN. / M and b_val must have the same number of rows: … vs …. | Inconsistent known values. |
| *TMPinvError*: reduced must be a pair of whole numbers (rows, columns), each ≥ 3. / Each reduced block must be at least (3, 3), i.e. 2×2 data blocks. / Grouped totals (i, j > 1) are not supported in the reduced model. / r > 1 (the residual-sign refinement) is not supported in the reduced model with more than one block; …. / M must consist of rows of the identity matrix in the reduced model. / sweep_limit must be a positive whole number. | Unsupported reduced-model inputs. `sweep_limit` is checked in the reduced model only (it is ignored in the full model). |
| *TMPinvError*: symmetric = true requires a square matrix (m == p). / symmetric must be true or false. | `symmetric = true` for a non-square table, or a non-Boolean flag. |
| *TMPinvError*: replace_value must be nothing, NaN or a number. | An invalid `replace_value`. |
| *TMPinvError*: Reduced model: please supply the block index using i=#. / i must be in 1..n for reduced model. | `summary()` of a reduced model without or with an invalid block index. |
| *CLSPError*: alpha must be a single value in [0, 1] …. | A vector or tuple of α, or an invalid α. |
| *CLSPError*: solver must be nothing or the name of a solver (a string). / tolerance must be a finite positive number. | An invalid `solver` or `tolerance`, also in the reduced model. |
| Warning: User-provided S is ignored in the reduced model. | `S` together with `reduced`. |
| Warning: Reduced model: the block sweeps did not converge in … sweeps (…); increase sweep_limit. | The last table is returned; it may not reproduce the totals. Increase `sweep_limit` or use larger blocks. |
| Warning: Bounded least-squares active set did not converge (…); using Clarabel BVLS | The result is a verified bounded least-squares solution (`status["step1"]` = *"bvls fallback"*); usually nothing to do. |
| Warning: Bounded least-squares active set did not converge (…); the last feasible estimate is kept | Not a verified least-squares solution: the cells of this (block) model are set to `replace_value`. Try `scale = true`, a larger `iteration_limit` or a larger `rcond`. |
| Warning: Step 2 failed (…); falling back to zhat | The Step 1 estimate (a bounded least-squares solution) is returned; try `scale = true` or the other solver (`solver = "CLARABEL"`). |

## Limitations

- **Soft totals and known values.** The totals, the known values and the rows of `zero_diagonal = true` are least-squares rows: in an inconsistent system, they are traded off against each other and are not met exactly (Examples 3, 4 and 6). Exact restrictions are available only as `bounds` (non-negativity, upper limits, fixed cells, `zero_diagonal = "exact"`); `S` with signed slacks makes a total an inequality only on its feasible side.
- **Reduced model.** If every block keeps the nonzero singular directions needed for its least-squares update (as with the default cutoff), the sweeps of a reduced model converge toward a least-squares fit of the full problem, but not necessarily the minimum-norm (Step 2) solution of the full model, so that the estimate differs from the full-model estimate when the least-squares solution is not unique (Example 5). The convergence is linear and can be slow (several dozen sweeps of one CLSP fit per block); a sweep limit reached issues a warning. `M` must select cells, `r` > 1 (with more than one block), `S` and grouped totals are not supported, and `result.model` holds the block fits of the last sweep only. A cutoff `rcond` is applied to the singular values of each block, not of the full design, so that the sweeps then fit another objective than the full model with the same cutoff: a 4 × 4 table with unit totals, a known unit diagonal and x ≥ 0 gave 0.6213 on the diagonal with `rcond = 0.4` and `reduced = (3, 3)`, and a larger residual on the truncated full design than the full model. The result depends on the partition: `reduced = (3, 5)` recovered the identity and `reduced = (4, 4)` gave 0.4130 on three diagonal cells; with the default cutoff, the identity is recovered.
- **Symmetrization after the fit.** `symmetric = true` averages the estimate with its transpose after the fit: asymmetric bounds can then be violated (the cells are set to `replace_value`, Example 7), and known cells are preserved only if their mirror cells are known with the same values.
- **Step 2 needs active bounds.** Without bounds (and signed slacks), Step 2 returns the Step 1 estimate for every α.
- **Heuristic diagnostics.** The t-tests, the sensitivity bands and the correlogram of CLSP.jl are heuristic diagnostics without statistical coverage (see the CLSP.jl documentation).
- **Dense matrices.** All matrices are dense, and the number of unknowns is m·p: the canonical matrix of a full model has (m + p + k) × m·p entries, and CLSP.jl computes its SVD and stores a (m·p) × (m·p) projector `Z`. A 40 × 40 table has 1600 unknowns in the full model (Example 5); much larger tables require the reduced model or another method (in rtmpinv's stress test, the full model exceeded 1 GB of memory from a 64 × 64 table on, while the reduced model completed 128 × 128 in about 200 MB).

## Julia-Specific Differences

TMPinv.jl 1.0.0 is a port of rtmpinv 3.0.0 and, like rtmpinv, follows pytmpinv 5.0.0 in its algorithm, defaults, results, statuses and errors. The differences are those of [CLSP.jl](https://github.com/econcz/CLSP.jl#julia-specific-differences) (the solvers of Step 2 through JuMP, a Clarabel BVLS fallback, `Random.Xoshiro`) and the following:

- **Inputs.** `nothing` and `NaN` replace *None* and *nan*; `bounds` are given as `(lo, hi)`, a vector of pairs or an (m·p) × 2 matrix with `nothing`, `NaN` or ±`Inf` for an unbounded side.
- **Indexing.** The block index of `summary(result, i)` and the indices of the blocks in `result.model` are 1-based.
- **Errors.** Errors are thrown as `TMPinvError` (pytmpinv: `TMPinvInputError`, rtmpinv: `tmpinvError`) or `CLSPError`, with the messages of pytmpinv.

`test/runtests.jl` (31 tests, `Pkg.test("TMPinv")`) checks the full and reduced models against pytmpinv 5.0.0, and tables whose free set has a genuine small singular value (also next to large fixed cells). On 80 random tables (full and reduced models, bounds, both zero-diagonal modes, symmetry, inequality totals, known cells and `replace_value`; α ∈ {0, 0.5, 1}), TMPinv.jl and pytmpinv 5.0.0 gave the same `replaced`, statuses and sweeps, and x within 1.5·10⁻¹⁵ (α = 1) and 7·10⁻⁸ (α < 1).

```julia
using Pkg; Pkg.test("TMPinv")
```

## What's New in 1.0.1

Version 1.0.1 fixes the defects found in an external review (as pyclsp and pytmpinv 5.0.1); the full list of changes is in [CHANGELOG.md](CHANGELOG.md).

- Reduced model: `r` > 1 with more than one block raises a `TMPinvError`. Every block fit built its residual slacks from its own model rows given the other blocks, so that the sweeps did not minimize a common objective: a 4 × 4 table with unit totals, a known unit diagonal and x ≥ 0, whose only solution is the identity, gave 0.625 on the diagonal with every block *'optimal'*. With one block, `r` > 1 is kept (the result equals the full model). Found in an external review.
- Reduced model: the sweeps stop when the largest change of a cell is below `tolerance`·max|x| (`tolerance` for a zero table) instead of `tolerance`·max(1, max|x|), which stopped a table in units of 10⁻⁹ after one sweep (a row error of 1.875 after the conversion back); the threshold scales with the magnitude of the table, which fixes the premature stop in small units (the number of sweeps can still change with the units, and for 0 < α < 1, the elastic-net estimate of Step 2 depends on the units, in the full model as well, since its L1 and L2 terms scale differently). Found in an external review.
- Requires CLSP.jl ≥ 1.0.1 (the bound tolerance of the first step).
- Documentation: the reduced model converges toward a least-squares fit of the full problem with `r` = 1 if every block keeps the nonzero singular directions needed for its least-squares update (`rcond` is applied to each block separately); `fixed` is the final working set of the first step.

## What's New in 1.0.0

Version 1.0.0 is the first release: a Julia port of rtmpinv 3.0.0 (the methodology of pytmpinv 5.0.0) on CLSP.jl 1.0.0; the full list is in [CHANGELOG.md](CHANGELOG.md).

- `tmpinv()`: tables X (m × p) from row and column totals (grouped by `i`, `j`), known cells (`M`, `b_val`), inequality totals (`S`) and bounds on the cells, enforced exactly by CLSP; a soft or exact zero diagonal, symmetrization and `replace_value`.
- The reduced model (`reduced`): block-coordinate (Gauss–Seidel) sweeps over blocks of the table, with `sweep_limit`.
- `TMPinvResult` and `summary(result, i)`; `TMPinvError` with the messages of pytmpinv.
- Test suite `test/runtests.jl` (31 tests), run by `Pkg.test`.

## Citing

If you use TMPinv in your work, please cite the method:

Bolotov, I. (2025). CLSP: Linear Algebra Foundations of a Modular Two-Step Convex Optimization-Based Estimator for Ill-Posed Problems. *Mathematics*, *13*(21), 3476. [https://doi.org/10.3390/math13213476](https://doi.org/10.3390/math13213476)

and the version of the package you used (`pkgversion(TMPinv)`):

TMPinv.jl, version 1.0.1: Tabular Matrix Problems via Pseudoinverse Estimation [Julia package]. [https://github.com/econcz/TMPinv.jl](https://github.com/econcz/TMPinv.jl)

```bibtex
@article{bolotov2025clsp,
  author  = {Bolotov, I.},
  title   = {{CLSP}: Linear Algebra Foundations of a Modular Two-Step Convex
             Optimization-Based Estimator for Ill-Posed Problems},
  journal = {Mathematics},
  year    = {2025},
  volume  = {13},
  number  = {21},
  pages   = {3476},
  doi     = {10.3390/math13213476}
}

@manual{tmpinvjl,
  title   = {{TMPinv.jl}: Tabular Matrix Problems via Pseudoinverse Estimation},
  note    = {Julia package version 1.0.1},
  url     = {https://github.com/econcz/TMPinv.jl}
}
```

## Acknowledgements

The preparation of versions 1.0.0 and 1.0.1 — code, tests and documentation — was assisted by Claude (Anthropic), an AI assistant.

## Bibliography
Bolotov, I. (2025). CLSP: Linear Algebra Foundations of a Modular Two-Step Convex Optimization-Based Estimator for Ill-Posed Problems. *Mathematics*, *13*(21), 3476. [https://doi.org/10.3390/math13213476](https://doi.org/10.3390/math13213476)

## License
MIT License — see the [LICENSE](LICENSE) file.
