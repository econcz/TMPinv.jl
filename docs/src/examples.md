# [Examples](@id examples)

Each example below is self-contained; the output shown was produced by running it with TMPinv.jl 1.0.0 and CLSPModels.jl 1.0.0 (Julia 1.13.4, macOS arm64; the last digits of solver-dependent values may differ across platforms and solver versions). Examples 2–4 and 7 use no random data and reproduce the output of the corresponding rtmpinv 3.1.0 examples (except the 5×5 table of Example 3 and the values at the rounding level). The random tables of Examples 1, 3, 5 and 6 are drawn with Julia's random number generator (`Random.Xoshiro`) and differ from those of the rtmpinv and pytmpinv examples, so that their numbers differ as well (in Example 1, the seed is one for which, as in the R and Python examples, the unbounded estimate has negative cells). The outputs were produced with Julia 1.13; Julia's random-number streams can also differ between Julia versions (e.g. 1.10), so the random data, and the outputs that depend on them, can differ there as well. Given the same inputs, TMPinv.jl and rtmpinv 3.1.0 return the same tables (see [Julia-Specific Differences](@ref julia-specific-differences)).

## [1. Quick Example: an Input-Output-Type Table with x ≥ 0 and Known Cells](@id 1-quick-example-an-input-output-type-table-with-x-0-and-known-cells)

```julia
using TMPinv, LinearAlgebra, Printf, Random, Statistics

# AP (TM), based on a symmetric input-output-type table with known cell
# pairs and x ≥ 0

seed   = 12
rng    = Xoshiro(seed)

# sample (dataset)
m, p   = 8, 8                                     # matrix dimensions (m x p)
X_true = abs.(randn(rng, m, p))                   # non-negative X_true
X_true[rand(rng, m, p) .< 0.4] .= 0.0             # empty cells
X_true = (X_true + X_true') / 2                   # symmetric X_true
# cells (0-based, row by row), 15% of total, with their mirror cells
k      = randperm(rng, m * p)[1:round(Int, 0.15 * m * p)] .- 1
idx    = sort(unique([k; mod.(k, p) .* p .+ div.(k, p)])) .+ 1

# model
M      = Matrix{Float64}(I, m * p, m * p)[idx, :] # rows of the unit matrix
b_row  = vec(sum(X_true; dims = 2))               # row sums (length m)
b_col  = vec(sum(X_true; dims = 1))               # column sums (length p)
xt     = vec(permutedims(X_true))                 # the cells, row by row
b_val  = xt[idx]
result = tmpinv(M = M, b_row = b_row, b_col = b_col, b_val = b_val,
                bounds = (0, nothing),            # x ≥ 0, enforced exactly
                symmetric = true,
                alpha = 1.0)                      # unique, minimum-norm (α = 1)
# the same model without bounds
x_free = tmpinv(M = M, b_row = b_row, b_col = b_col, b_val = b_val,
                symmetric = true).x

# results
println("true X:"); display(round.(X_true; digits = 4))
println("X_hat:");  display(round.(result.x; digits = 4))
xh     = vec(permutedims(result.x))
println("min(X_hat)             : ", minimum(result.x))
@printf("min(X_hat), unbounded  : %.4f\n", minimum(x_free))
@printf("max |row sums - b_row| : %.2e\n",
        maximum(abs.(vec(sum(result.x; dims = 2)) - b_row)))
@printf("max |col sums - b_col| : %.2e\n",
        maximum(abs.(vec(sum(result.x; dims = 1)) - b_col)))
@printf("max |known - b_val|    : %.2e\n", maximum(abs.(xh[idx] - b_val)))
st     = result.model.status
println("status: ", st["step1"], " / ", st["final"], " / ", st["solver"])
@printf("rho = %.2e, residual = %.2e, replaced = %d\n",
        result.model.rho, result.model.residual, count(result.replaced))
@printf("R2_user_defined: %.4f\n",
        1 - sum((xt - xh) .^ 2) / sum((xt .- mean(xt)) .^ 2))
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
max |row sums - b_row| : 1.42e-14
max |col sums - b_col| : 1.33e-14
max |known - b_val|    : 2.25e-14
status: converged / optimal / OSQP
rho = 4.74e-15, residual = 6.02e-14, replaced = 0
R2_user_defined: 0.3520
```

Without bounds, the minimum-norm estimate contains negative cells. With `bounds = (0, nothing)`, the estimate is non-negative exactly, and the totals and the known cells (chosen in mirror pairs, so that they are consistent with the symmetry) are met up to rounding.

## [2. Lower, Upper and Cell-Specific Bounds](@id 2-lower-upper-and-cell-specific-bounds)

```julia
using TMPinv, Printf

# AP (TM) 3×3 with known row and column sums: lower, upper and
# cell-specific bounds

b_row  = [1, 10, 10]                         # row sums
b_col  = [1, 10, 10]                         # column sums
lohi   = Any[(0, nothing) for _ in 1:9]      # x ≥ 0 for all cells,
lohi[5] = (0, 4.5)                           # x_22 ≤ 4.5,
lohi[9] = (5, 5)                             # x_33 = 5 (a fixed cell)
for (label, bounds) in [("unbounded            ", nothing),
                        ("bounds = (0, nothing)", (0, nothing)),
                        ("cell-specific        ", lohi),
                        # infeasible with the totals
                        ("bounds = (0, 4.6)    ", (0, 4.6))]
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

The unbounded minimum-norm estimate has a negative cell. With x ≥ 0, the cell x\_11 is fixed at 0 and the other cells are re-estimated, so that the totals are met exactly; the cell-specific bounds (x\_22 ≤ 4.5, x\_33 = 5) hold exactly as well. The bounds (0, 4.6) are infeasible with the totals, so the totals are fitted in least squares (ρ = 0.4899).

## [3. A Zero Diagonal: Soft Rows vs. Exact Zeros](@id 3-a-zero-diagonal-soft-rows-vs-exact-zeros)

```julia
using TMPinv, LinearAlgebra, Printf, Random

# AP (TM) 3×3 with x ≥ 0: a zero diagonal as soft model rows vs. exact zeros
# via bounds

b_row  = [10, 1, 1]                                          # row sums
b_col  = [10, 1, 1]                                          # column sums
for zero_diagonal in (true, "exact")
    result = tmpinv(b_row = b_row, b_col = b_col, bounds = (0, nothing),
                    zero_diagonal = zero_diagonal)
    @printf("zero_diagonal = %s: rho = %.4f\n", repr(zero_diagonal),
            result.model.rho)
    display(round.(result.x; digits = 4))
    println("  row sums: ", round.(vec(sum(result.x; dims = 2)); digits = 4),
            " column sums: ", round.(vec(sum(result.x; dims = 1)); digits = 4))
end

# AP (TM) 5×5 trade matrix with a zero diagonal and feasible totals
rng    = Xoshiro(42)
X_true = 2 .* rand(rng, 5, 5) .* (1 .- I(5))                 # zero diagonal
result = tmpinv(b_row = vec(sum(X_true; dims = 2)),
                b_col = vec(sum(X_true; dims = 1)),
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
5×5, zero_diagonal = "exact": diagonal = [0.0, 0.0, 0.0, 0.0, 0.0] residual = 3.0e-15
```

Non-negative cells cannot meet these totals with a zero diagonal. `zero_diagonal = true` adds the rows x\_kk = 0 as least-squares rows (the diagonal is fitted, here x\_11 = 3.2), while `"exact"` fixes x\_kk = 0 by bounds and fits the totals alone (a larger ρ). For feasible totals (the 5×5 table), the exact zero diagonal comes with a residual at the rounding level.

## [4. Inconsistent Totals: ρ, Residual and Status](@id 4-inconsistent-totals-ρ-residual-and-status)

```julia
using TMPinv, Printf

# AP (TM) 3×3 with inconsistent totals (row sums: 21, column sums: 22)

b_row  = [1, 10, 10]                                         # row sums
b_col  = [1, 10, 11]                                         # column sums
for (bounds, alpha) in [(nothing, 1.0), ((0, nothing), 0.0),
                        ((0, nothing), 0.5), ((0, nothing), 1.0)]
    result = tmpinv(b_row = b_row, b_col = b_col, bounds = bounds,
                    alpha = alpha)
    model  = result.model
    @printf("bounds = %s, alpha = %.1f: step1 = %s, final = %s, solver = %s\n",
            repr(bounds), alpha, model.status["step1"], model.status["final"],
            model.status["solver"])
    @printf("  rho = %.4f, residual = %.4f, nrmse = %.4f\n", model.rho,
            model.residual, model.nrmse)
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
 0.0     0.4544  0.7123
 0.4167  4.6895  5.0605
 0.4167  4.6895  5.0605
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

The row totals (21) and column totals (22) cannot both be met, so they are fitted in least squares: ρ = 0.4082 is the smallest attainable residual, with or without x ≥ 0 here, and every α attains it (`residual` = `rho`). Without bounds, Step 2 does not change the minimum-norm estimate (the anchor is feasible, so no solver is called).

With x ≥ 0, α selects among the equally well-fitting non-negative tables. The Lasso (α = 0) minimizer is not unique here: many tables attain the smallest L1 distance to the anchor (6.8889, attained also by the Elastic Net and Ridge table), and the solver (Clarabel, the default for α = 0 in CLSPModels.jl, rclsp and pyclsp) returns one of them. The printed Lasso table is therefore one possible solution and can differ between versions, solvers and platforms (here, it agrees with rtmpinv 3.1.0 to 4·10⁻⁸); ρ and the L1 distance do not. `status` reports the outcome of the bounded Step 1 (`step1`), of Step 2 (`final`) and the solver used.

## [5. Reduced (Block-Wise) Models](@id 5-reduced-block-wise-models)

```julia
using TMPinv, LinearAlgebra, Printf, Random, Statistics

# AP (TM), based on a 40×40 trade matrix with a zero diagonal and 20% of
# known values, estimated as reduced models of (20, 20), i.e. 3×3 blocks of
# at most 19×19 cells

seed   = 123456789
rng    = Xoshiro(seed)

# sample (dataset)
m, p   = 40, 40                                   # matrix dimensions (m x p)
X_true = abs.(randn(rng, m, p)) .* (1 .- I(m))    # non-negative, zero diagonal
# cells (row by row), 20%
idx    = randperm(rng, m * p)[1:round(Int, 0.2 * m * p)]

# model
M      = Matrix{Float64}(I, m * p, m * p)[idx, :] # rows of the unit matrix
b_row  = vec(sum(X_true; dims = 2))               # row sums (length m)
b_col  = vec(sum(X_true; dims = 1))               # column sums (length p)
xt     = vec(permutedims(X_true))                 # the cells, row by row
b_val  = xt[idx]
result = tmpinv(M = M, b_row = b_row, b_col = b_col, b_val = b_val,
                bounds = (0, nothing),            # x ≥ 0
                zero_diagonal = "exact",          # x_kk = 0 via bounds
                reduced = (20, 20))               # reduced models of (20, 20)

# results
println("blocks: ", length(result.model), " shapes: ",
        sort(unique([size(mo.x) for mo in result.model])))
println("sweeps: ", result.sweeps)
println("step1 : ", sort(unique([mo.status["step1"] for mo in result.model])),
        " final: ", sort(unique([mo.status["final"] for mo in result.model])))
println("min(X_hat) = ", minimum(result.x), "  max |diag(X_hat)| = ",
        maximum(abs.(diag(result.x))))
xh     = vec(permutedims(result.x))
@printf("max |known - b_val|: %.1e\n", maximum(abs.(xh[idx] - b_val)))
@printf("max relative error of the totals: %.1e\n",
        max(maximum(abs.(vec(sum(result.x; dims = 2)) ./ b_row .- 1)),
            maximum(abs.(vec(sum(result.x; dims = 1)) ./ b_col .- 1))))
ss_tot = sum((xt .- mean(xt)) .^ 2)
@printf("R2_user_defined: %.4f\n", 1 - sum((xt - xh) .^ 2) / ss_tot)
# the full model, for comparison
full   = tmpinv(M = M, b_row = b_row, b_col = b_col, b_val = b_val,
                bounds = (0, nothing), zero_diagonal = "exact")
xf     = vec(permutedims(full.x))
@printf("full model: R2_user_defined = %.4f, max |X_hat - X_full| = %.4f, \
         ‖X_hat‖ / ‖X_full‖ = %.4f\n",
        1 - sum((xt - xf) .^ 2) / ss_tot, maximum(abs.(result.x - full.x)),
        norm(result.x) / norm(full.x))
```

Output:

```text
blocks: 9 shapes: [(2, 2), (2, 19), (19, 2), (19, 19)]
sweeps: 11
step1 : ["converged"] final: ["optimal"]
min(X_hat) = 0.0  max |diag(X_hat)| = 0.0
max |known - b_val|: 8.6e-10
max relative error of the totals: 2.1e-11
R2_user_defined: 0.2535
full model: R2_user_defined = 0.2716, max |X_hat - X_full| = 0.2702, ‖X_hat‖ / ‖X_full‖ = 1.0035
```

The 40 × 40 table is estimated as 9 blocks (19 + 19 + 2 rows and columns) in 11 sweeps (with the stopping rule of rtmpinv 3.0.1, 33 sweeps). The bounds (x ≥ 0 and the exact zero diagonal) hold, and the totals and the known values are reproduced up to the convergence tolerance of the sweeps (`result.converged` is `true`, and `result.check` reports a largest residual of 5.9·10⁻⁶ times its tolerance).

- **Fit.** The estimate is a least-squares fit of the full problem, but not the minimum-norm one selected by the full model: it is slightly larger in norm and differs from the full-model estimate by up to 0.27 per cell (R² = 0.2535 vs. 0.2716).
- **Time.** A sweep costs one CLSP fit per block, so that the reduced model is slower than the full model for a table of this size (here, about 2.5 times). It pays off for larger tables (for an 80 × 80 table with 16 blocks, 10 sweeps took about a third of the time of the full model) and for tables that are too large for the full model (see [Limitations](@ref limitations)).
- **Other implementations.** On the table of README Example 4 of pytmpinv 5.1.0 (drawn with numpy's generator), TMPinv.jl, rtmpinv 3.1.0 and pytmpinv 5.1.0 take the same 11 sweeps, and their tables agree to 3·10⁻¹³; on the table of README Example 5 of rtmpinv 3.1.0, TMPinv.jl and rtmpinv take the same 22 sweeps.

In version 2.0.0 of pytmpinv and rtmpinv, the blocks were fitted independently, each with one slack per total, so that the assembled table did not reproduce the totals of the full table.

## [6. Reading the Results and Diagnostics](@id 6-reading-the-results-and-diagnostics)

```julia
using TMPinv, CLSPModels, LinearAlgebra, Printf, Random

# AP (TM) 5×5 with x ≥ 0 and 6 noisy known values (an inconsistent system),
# followed by the results

seed   = 7
rng    = Xoshiro(seed)

# sample (dataset)
m, p   = 5, 5                                     # matrix dimensions (m x p)
X_true = 3 .* rand(rng, m, p)
X_true[rand(rng, m, p) .< 0.3] .= 0.0             # empty cells
idx    = randperm(rng, m * p)[1:6]                # known cells (row by row)
xt     = vec(permutedims(X_true))

# model
result = tmpinv(M = Matrix{Float64}(I, m * p, m * p)[idx, :],
                b_val = xt[idx] + 0.3 .* randn(rng, 6),
                b_row = vec(sum(X_true; dims = 2)),
                b_col = vec(sum(X_true; dims = 1)),
                bounds = (0, nothing))
model  = result.model                             # the CLSPModel

# results
println("X_hat:"); display(round.(result.x; digits = 4))
@printf("rho = %.4f, residual = %.4f, rank = %d of %d\n", model.rho,
        model.residual, model.rank, size(model.A, 2))
for key in ("step1", "rho", "final", "solver", "retry", "kkt_error",
            "bound_error", "eq_error")
    val = model.status[key]
    println("  ", rpad(key, 12), " ",
            val isa AbstractFloat ? @sprintf("%.1e", val) : val)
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
  kkt_error    2.2e-15
  bound_error  0.0e+00
  eq_error     1.1e-16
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

The noisy known values are inconsistent with the totals under x ≥ 0, so ρ > 0. `result.model` is the `CLSPModel` of the fit: its `status` reports a converged bounded Step 1 and a verified Step 2; `summary(result)` and `ttest` are those of CLSPModels.jl.

## [7. `replace_value` and `replaced`](@id 7-replace_value-and-replaced)

```julia
using TMPinv

# AP (TM) 3×3 symmetric table with an asymmetric cell-specific bound:
# replace_value

X_true = [0.0 2.0 1.0;
          2.0 0.0 3.0;
          1.0 3.0 0.0]
lohi   = Any[(0, nothing) for _ in 1:9]      # x ≥ 0
lohi[2] = (0, 0.1)                           # x_12 ≤ 0.1, but not x_21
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

The bound x\_12 ≤ 0.1 holds in the CLSP estimate, but not after the symmetrization x = (x + xᵀ)/2, so both cells are set to `replace_value` (NaN) and marked in `replaced`; with `replace_value = nothing`, they keep the symmetrized values.
