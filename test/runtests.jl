# Regression and acceptance tests for TMPinv.jl 1.0.0, ported from
# tests/testthat of rtmpinv 3.1.0 (itself ported from tests/test_tmpinv.py
# of pytmpinv 5.1.0) and extended by Julia-specific input checks. The
# references are computed in the tests with LinearAlgebra and CLSPModels.clsp
# only (see helpers.jl). The tests whose expectations depend on the data
# (sweep counts, convergence, warnings) use frozen inputs (fixtures.jl); the
# others draw their tables with Random.Xoshiro, whose streams differ between
# Julia versions, and hold for any data.
using TMPinv
using CLSPModels
using LinearAlgebra
using Logging
using Random
using Test

include("helpers.jl")
include("example4.jl")
include("fixtures.jl")

# a TMPinvError (or another type T) whose message contains text
function throws(f, text, T = TMPinvError)
    try
        f()
    catch e
        e isa T || rethrow()
        return occursin(text, e isa ArgumentError ? e.msg : e.message)
    end
    false
end

@testset "TMPinv.jl" begin

# 0. Package under test
@testset "the package under test has version 1.0.0" begin
    @test pkgversion(TMPinv) == v"1.0.0"
    @test pkgversion(CLSPModels) >= v"1.0.0"
end

# 1. Full model with known totals
@testset "full model without bounds gives the minimum-norm table" begin
    res = tmpinv(b_row = B_ROW, b_col = B_COL)
    A   = ap_matrix(3, 3)
    @test res.full && res.model isa CLSPModel
    @test size(res.x) == (3, 3) && !any(res.replaced)
    @test isclose(vecr(res.x), min_norm(A, [B_ROW; B_COL]))
    @test abs(res.x[1, 1] + 5 / 3) < TOL                # negative cell
    @test isclose(rowsums(res.x), B_ROW) && isclose(colsums(res.x), B_COL)
    @test res.model.status["step1"] == "converged"
    @test res.model.status["rho"] == "pinv"
    @test res.sweeps === nothing && res.converged === nothing &&
          res.check === nothing
end

@testset "bounds = (0, nothing) give the exact non-negative table" begin
    res = tmpinv(b_row = B_ROW, b_col = B_COL, bounds = (0, nothing))
    @test isclose(res.x, X_AP_NN)
    @test minimum(res.x) >= 0                           # exact, no tolerance
    @test isclose(rowsums(res.x), B_ROW) && isclose(colsums(res.x), B_COL)
    @test converged(res.model)
    @test res.model.status["rho"] == "bvls"
    @test findall(res.model.fixed) == [1]
    @test res.model.residual < TOL
    @test !any(res.replaced)
end

@testset "zero totals with x ≥ 0 are not replaced" begin
    # totals (0, 5.5) by row and by column, x ≥ 0: the exact table
    for alpha in (0.0, 0.35, 1.0)
        res = tmpinv(b_row = [0, 5.5], b_col = [0, 5.5], bounds = (0, nothing),
                     alpha = alpha)
        @test !any(res.replaced)
        @test res.model.status["step1"] == "converged"
        @test isclose(res.x, [0 0; 0 5.5], 1e-12)
    end
end

@testset "random non-negative tables reproduce their totals" begin
    for seed in 0:4
        X   = table(seed, 6, 7)
        res = tmpinv(b_row = rowsums(X), b_col = colsums(X),
                     bounds = (0, nothing))
        @test minimum(res.x) >= 0 && converged(res.model)
        @test isclose(rowsums(res.x), rowsums(X), 1e-7)
        @test isclose(colsums(res.x), colsums(X), 1e-7)
        @test res.model.residual < 1e-7
    end
end

@testset "upper bounds hold for feasible and infeasible totals" begin
    X   = table(11, 5, 5)
    hi  = maximum(X)
    res = tmpinv(b_row = rowsums(X), b_col = colsums(X), bounds = (0, hi))
    @test minimum(res.x) >= 0 && maximum(res.x) <= hi
    @test isclose(rowsums(res.x), rowsums(X), 1e-7)
    res = tmpinv(b_row = B_ROW, b_col = B_COL, bounds = (0, 4.6))  # infeasible
    ref = bounded_ls(ap_matrix(3, 3), [B_ROW; B_COL], zeros(9), fill(4.6, 9))
    @test minimum(res.x) >= 0 && maximum(res.x) <= 4.6
    @test ref.res > 0.1
    @test abs(res.model.rho - ref.res) < 1e-8
    @test abs(res.model.residual - ref.res) < 1e-7
    @test converged(res.model)
end

@testset "per-cell bounds and a fixed cell hold exactly" begin
    X    = table(12, 4, 5)
    v    = vecr(X)
    lohi = Any[(0, x + 0.1) for x in v]                 # active upper bounds
    lohi[4] = (v[4], v[4])                              # a fixed cell
    res  = tmpinv(b_row = rowsums(X), b_col = colsums(X), bounds = lohi)
    lb   = [t[1] for t in lohi]
    ub   = [t[2] for t in lohi]
    @test all(vecr(res.x) .>= lb) && all(vecr(res.x) .<= ub)
    @test vecr(res.x)[4] == v[4]
    @test isclose(rowsums(res.x), rowsums(X), 1e-7)
    @test converged(res.model)
end

@testset "the bounded first step solves the canonical system" begin
    for seed in 0:5
        rng   = Xoshiro(100 + seed)
        m, p  = 4, 5
        idx   = randperm(rng, m * p)[1:3]
        M     = eye(m * p)[idx, :]
        b_row = 1 .+ 3 .* rand(rng, m)
        b_col = 1 .+ 3 .* rand(rng, p)                  # inconsistent totals
        b_val = randn(rng, 3)
        lb    = [rand(rng) < 0.8 ? -rand(rng) : -Inf for _ in 1:(m * p)]
        ub    = [rand(rng) < 0.5 ? 0.2 + 0.8 * rand(rng) : Inf
                 for _ in 1:(m * p)]
        A     = [ap_matrix(m, p); M]
        b     = [b_row; b_col; b_val]
        ref   = bounded_ls(A, b, lb, ub)
        for final in (false, true)
            res = tmpinv(b_row = b_row, b_col = b_col, M = M, b_val = b_val,
                         bounds = [lb ub], final = final)
            x   = vecr(res.x)
            @test all(x .>= lb) && all(x .<= ub)
            @test res.model.A == A                      # canonical system
            @test abs(norm(b - A * x) - ref.res) < 1e-8
            @test isclose(A * x, A * ref.z, 1e-6)       # unique fitted vector
            if final
                @test abs(res.model.rho - ref.res) < 1e-8
                @test converged(res.model)
            end
        end
    end
end

# 2. Known values, symmetry, zero diagonal and grouped totals
@testset "known values are fitted with and without bounds" begin
    X     = table(21, 5, 6)
    idx   = randperm(Xoshiro(21), 30)[1:8]
    M     = eye(30)[idx, :]
    b_val = vecr(X)[idx]
    res   = nothing
    for bounds in (nothing, (0, nothing))
        res = tmpinv(b_row = rowsums(X), b_col = colsums(X), M = M,
                     b_val = b_val, bounds = bounds)
        @test isclose(vecr(res.x)[idx], b_val, 1e-7)
        @test isclose(rowsums(res.x), rowsums(X), 1e-7)
        @test size(res.model.A) == (11 + 8, 30)
    end
    @test minimum(res.x) >= 0
    @test throws("b_val", ) do
        tmpinv(b_row = rowsums(X), b_col = colsums(X), M = M)
    end
    @test throws("columns") do
        tmpinv(b_row = rowsums(X), b_col = colsums(X), M = M[:, 1:29],
               b_val = b_val)
    end
end

@testset "symmetric = true returns a symmetric table" begin
    X   = table(31, 5, 5)
    X   = (X + X') / 2
    res = tmpinv(b_row = rowsums(X), b_col = colsums(X), bounds = (0, nothing),
                 symmetric = true)
    @test res.x == permutedims(res.x) && minimum(res.x) >= 0
    @test isclose(rowsums(res.x), rowsums(X), 1e-7)
    @test !any(res.replaced)
    @test throws("square") do
        tmpinv(b_row = [1, 2], b_col = [1, 1, 1], symmetric = true)
    end
end

@testset "zero_diagonal = true (soft) and \"exact\" (bounds)" begin
    kw    = (b_row = [10, 1, 1], b_col = [10, 1, 1], bounds = (0, nothing))
    soft  = tmpinv(; kw..., zero_diagonal = true)       # soft rows
    exact = tmpinv(; kw..., zero_diagonal = "exact")    # lo = hi = 0
    @test abs(soft.x[1, 1] - 3.2) < 1e-7                # traded off
    @test size(soft.model.A, 1) == 6 + 3
    @test all(diag(exact.x) .== 0) && minimum(exact.x) >= 0
    @test size(exact.model.A, 1) == 6                   # no model rows
    @test isclose(exact.x, [0 11/3 11/3; 11/3 0 0; 11/3 0 0], 1e-7)
    X     = table(32, 4, 4) .* (1 .- eye(4))
    res   = tmpinv(b_row = rowsums(X), b_col = colsums(X),
                   bounds = (0, nothing), zero_diagonal = "exact")
    @test all(diag(res.x) .== 0)
    @test isclose(rowsums(res.x), rowsums(X), 1e-7)    # feasible
    @test throws("admit 0") do
        tmpinv(; kw..., bounds = (1, 2), zero_diagonal = "exact")
    end
    @test throws("zero_diagonal") do
        tmpinv(; kw..., zero_diagonal = "hard")
    end
end

@testset "a known diagonal cell and its soft zero row are both fitted" begin
    # x11 = 3 (M) and x11 = 0 (zero diagonal) are both least-squares rows:
    # the least-squares fit of all 7 rows, ‖r‖² = 5.4
    kw  = (b_row = [2, 2], b_col = [2, 2], M = eye(4)[1:1, :], b_val = [3.0],
           zero_diagonal = true)
    ref = [1.2 1.1; 1.1 0.6]
    @test isclose(tmpinv(; kw...).x, ref, 1e-8)
    # the totals agree, but x11 = 3 and x11 = 0 cannot both be met: the
    # check of the reduced model warns (as in pytmpinv 5.1.0)
    out = reduced(; kw..., reduced = (3, 3))
    @test length(out.w) == 1 && occursin("unmet", out.w[1])
    @test isclose(out.res.x, ref, 1e-8)
    # repeated cells in the reduced model: rows kept, not averaged
    X   = T33                                          # frozen (fixtures.jl)
    idx = T33_IDX
    kw  = (b_row = rowsums(X) .+ 0.1, b_col = colsums(X), M = eye(30)[idx, :],
           b_val = vecr(X)[idx] .+ 0.2 .* (idx .== 1))
    rho = ls_residual(tmpinv(; kw...).x; kw...)
    # the totals disagree, so the check does not warn (CLSP may warn about
    # rows of different scales; dropped by reduced())
    out = reduced(; kw..., reduced = (4, 4), sweep_limit = 1000)
    @test isempty(out.w)
    @test rho > 0.1
    @test abs(ls_residual(out.res.x; kw...) - rho) < 1e-7
end

@testset "a one-block reduced model equals the full model, any r" begin
    kw = (b_row = [2, 2], b_col = [2, 2], M = eye(4)[[1, 1], :],
          b_val = [3.0, 0.0])
    for (r, x) in ((1, [1.5, 0.5, 0.5, 1.5]), (3, [7, 5, 5, 7] ./ 6))
        full = tmpinv(; kw..., r = r)
        # x11 = 3 and x11 = 0: the check warns (the totals agree)
        out  = reduced(; kw..., r = r, reduced = (3, 3))
        @test length(out.w) == 1 && occursin("unmet", out.w[1])
        @test isclose(vecr(full.x), x, 1e-8)
        @test isclose(vecr(out.res.x), x, 1e-8)
        @test abs(out.res.model[1].rho - full.model.rho) < 1e-10
    end
    @test abs(tmpinv(; kw...).model.rho - sqrt(4.5)) < 1e-10
end

@testset "grouped totals (i, j > 1) and S with grouped totals" begin
    X     = table(41, 4, 6)
    b_row = [sum(X[1:2, :]), sum(X[3:4, :])]            # i = 2
    b_col = colsums(X)[[1, 3, 5]] .+ colsums(X)[[2, 4, 6]]  # j = 2
    res   = tmpinv(b_row = b_row, b_col = b_col, i = 2, j = 2,
                   bounds = (0, nothing))
    @test size(res.x) == (4, 6) && minimum(res.x) >= 0
    @test isclose([sum(res.x[1:2, :]), sum(res.x[3:4, :])], b_row, 1e-7)
    S     = zeros(5, 1)
    S[1, 1] = 1                                         # rows m/i + p/j = 5
    res   = tmpinv(b_row = b_row, b_col = b_col, i = 2, j = 2, S = S)
    @test res.model.slack_sign
    @test size(res.model.A) == (5, 25)
end

@testset "S makes a total an inequality with signed slacks" begin
    S   = zeros(6, 1)
    S[1, 1] = 1                                         # row 1 ≤ 2
    kw  = (b_row = [2, 10, 10], b_col = [1, 10, 10], bounds = (0, nothing),
           S = S)
    res = tmpinv(; kw...)
    @test res.model.slack_sign && minimum(res.model.y) >= 0
    @test sum(res.x[1, :]) <= 2 + 1e-8
    @test res.model.residual < 1e-7
    @test !tmpinv(; kw..., slack_sign = false).model.slack_sign
    @test !tmpinv(b_row = B_ROW, b_col = B_COL).model.slack_sign
    @test throws("rows") do
        tmpinv(; kw..., S = zeros(5, 1))
    end
    @test throws("±I") do
        tmpinv(; kw..., S = 2 .* S)
    end
end

# 3. Reduced (block-wise) models
@testset "reduced model: block shapes, sweeps and remaining totals" begin
    X      = T51                                       # frozen (fixtures.jl)
    res    = tmpinv(b_row = rowsums(X), b_col = colsums(X),
                    bounds = (0, nothing), reduced = (7, 7))
    @test !res.full && size(res.x) == (14, 11)
    @test [size(v.x) for v in res.model] ==
          [(6, 6), (6, 5), (6, 6), (6, 5), (2, 6), (2, 5)]
    @test minimum(res.x) >= 0
    @test all(converged, res.model)
    @test 1 <= res.sweeps < 100
    @test res.converged && res.check.change <= 1 && res.check.residual <= 1
    k = 1
    for r0 in 1:6:14, c0 in 1:6:11
        rs   = r0:min(r0 + 5, 14)
        cs   = c0:min(c0 + 5, 11)
        rest = copy(res.x)
        rest[rs, cs] .= 0                               # other blocks
        n    = length(rs)
        b_k  = res.model[k].b
        @test res.x[rs, cs] == res.model[k].x           # last sweep
        @test isclose(b_k[1:n], (rowsums(X) - rowsums(rest))[rs], 1e-6)
        @test isclose(b_k[(n + 1):end], (colsums(X) - colsums(rest))[cs],
                      1e-6)
        @test size(res.model[k].A, 2) == length(rs) * length(cs)  # no slacks
        k += 1
    end
    @test summary(res, 1) isa CLSPModels.CLSPSummary
    @test summary(res, 6) isa CLSPModels.CLSPSummary
    @test throws(() -> summary(res), "block")
    for i in (7, 1.5, true, "1", [1], 1 + 0im, NaN, Inf, 0)
        @test throws(() -> summary(res, i), "1..6")
    end
end

@testset "reduced model converges to a least-squares fit of the full one" begin
    X    = T52                                         # frozen (fixtures.jl)
    idx  = T52_IDX
    kw   = (b_row = rowsums(X), b_col = colsums(X), M = eye(144)[idx, :],
            b_val = vecr(X)[idx], bounds = (0, nothing),
            zero_diagonal = "exact")
    full = quiet(() -> tmpinv(; kw...))
    res  = quiet(() -> tmpinv(; kw..., reduced = (13, 13)))
    @test length(res.model) == 1                        # one block = full
    @test res.sweeps <= 2
    @test isclose(res.x, full.x, 1e-10)
    for red in ((7, 7), (4, 5))                         # 2 × 2, 4 × 3 blocks
        res = quiet(() -> tmpinv(; kw..., reduced = red))
        @test minimum(res.x) >= 0 && all(diag(res.x) .== 0)
        @test 1 < res.sweeps < 100
        @test isclose(rowsums(res.x) ./ rowsums(X), 1, 1e-7)
        @test isclose(colsums(res.x) ./ colsums(X), 1, 1e-7)
        @test ls_residual(res.x; kw...) < 1e-6          # full: 0
    end
    X    = N52
    kw   = (b_row = rowsums(X), b_col = colsums(X) .+ 0.1)  # inconsistent
    res  = tmpinv(; kw..., reduced = (4, 4))            # min-norm start
    @test res.sweeps == 1
    @test isclose(res.x, tmpinv(; kw...).x, 1e-10)
    idx  = [3, 17, 40, 41, 66] .+ 1
    kw   = (kw..., M = eye(72)[idx, :], b_val = vecr(X)[idx] .+ 0.2)
    rho  = ls_residual(tmpinv(; kw...).x; kw...)
    res  = tmpinv(; kw..., reduced = (4, 4))
    @test rho > 0.1
    @test abs(ls_residual(res.x; kw...) - rho) < 1e-7
end

@testset "reduced model warns if the sweeps do not converge" begin
    X   = T55                           # frozen (fixtures.jl); min-norm x < 0
    kw  = (b_row = rowsums(X), b_col = colsums(X), bounds = (0, nothing),
           reduced = (6, 6))
    out = reduced(; kw..., sweep_limit = 1)
    @test length(out.w) == 1 && occursin("sweep_limit", out.w[1])
    @test out.res.sweeps == 1 && length(out.res.model) == 4
    @test !out.res.converged
    out = reduced(; kw...)
    @test isempty(out.w) && out.res.sweeps > 1 && out.res.converged
    @test throws("sweep_limit") do
        tmpinv(; kw..., sweep_limit = 0)
    end
end

@testset "reduced model: known values and per-cell bounds" begin
    X     = FB_X                                       # frozen (fixtures.jl)
    idx   = FB_IDX
    kw    = (b_row = rowsums(X), b_col = colsums(X), M = eye(100)[idx, :],
             b_val = min.(vecr(X)[idx], 1.5))
    lohi  = fill((0, 1.5), 100)
    # the full model: the active set needs more than 50 passes on this table,
    # and the Clarabel fallback is accepted, as in rtmpinv ("bvls fallback"),
    # so that no cell is replaced
    full  = quiet(() -> tmpinv(; kw..., bounds = lohi))
    @test full.model.status["step1"] == "bvls fallback"
    @test !any(isnan, full.x)
    @test abs(full.model.rho - FB_RHO_R) < 1e-9        # rclsp 3.1.0
    res   = quiet(() -> tmpinv(; kw..., bounds = lohi, reduced = (6, 6)))
    @test minimum(res.x) >= 0 && maximum(res.x) <= 1.5
    @test abs(ls_residual(res.x; kw...) - ls_residual(full.x; kw...)) < 1e-6
    rows  = div.(idx .- 1, 10)
    cols  = rem.(idx .- 1, 10)
    @test [size(v.A, 1) - 10 for v in res.model] ==
          [count((rows .< 5) .& (cols .< 5)),
           count((rows .< 5) .& (cols .>= 5)),
           count((rows .>= 5) .& (cols .< 5)),
           count((rows .>= 5) .& (cols .>= 5))]
    kw    = (b_row = rowsums(X), b_col = colsums(X), bounds = (0, nothing),
             reduced = (6, 6))
    res   = tmpinv(; kw..., zero_diagonal = "exact")
    @test all(diag(res.x) .== 0)
    res   = quiet(() -> tmpinv(; kw..., zero_diagonal = true))  # as M rows
    @test [size(v.A, 1) for v in res.model] == [15, 10, 10, 15]
end

@testset "reduced model: symmetric = true after the sweeps" begin
    X   = T56 .* (1 .- eye(9))                         # frozen (fixtures.jl)
    X   = (X + X') / 2
    res = tmpinv(b_row = rowsums(X), b_col = colsums(X), bounds = (0, nothing),
                 zero_diagonal = "exact", symmetric = true, reduced = (5, 5))
    @test res.x == permutedims(res.x) && minimum(res.x) >= 0
    @test isclose(rowsums(res.x), rowsums(X), 1e-7)
    @test res.sweeps > 1 && all(diag(res.x) .== 0)
    @test !any(res.replaced) && res.converged && res.check.residual <= 1
end

@testset "reduced model: input errors and the S warning" begin
    X  = table(54, 6, 6)
    kw = (b_row = rowsums(X), b_col = colsums(X))
    @test throws(() -> tmpinv(; kw..., reduced = (2, 4)), "(3, 3)")
    @test throws("Grouped") do
        tmpinv(b_row = [sum(X[1:2, :]), sum(X[3:4, :]), sum(X[5:6, :])],
               b_col = colsums(X), i = 2, reduced = (4, 4))
    end
    @test throws("identity") do
        tmpinv(; kw..., M = ones(1, 36), b_val = [1.0], reduced = (4, 4))
    end
    out = warns(() -> tmpinv(; kw..., S = eye(12), reduced = (4, 4)))
    @test any(occursin("ignored", v) for v in out.msg)
end

# 4. Inconsistent totals, Step 2 and the passed options
@testset "inconsistent totals: rho, residual and status" begin
    b_row = [1, 10, 10]
    b_col = [1, 10, 11]                                 # 21 vs 22
    A     = ap_matrix(3, 3)
    b     = Float64[b_row; b_col]
    res   = tmpinv(b_row = b_row, b_col = b_col)
    r     = norm(b - A * min_norm(A, b))
    @test abs(res.model.rho - r) < 1e-8
    @test abs(res.model.residual - r) < 1e-8
    res   = tmpinv(b_row = b_row, b_col = b_col, bounds = (0, nothing))
    r     = bounded_ls(A, b, zeros(9), fill(Inf, 9)).res
    @test abs(res.model.rho - r) < 1e-8
    @test abs(r - 0.408248) < 1e-6
    @test abs(res.model.residual - res.model.rho) < 1e-7
    @test res.model.status["step1"] == "converged"
    @test res.model.status["final"] == "optimal"
    @test minimum(res.x) >= 0
    @test !isclose(colsums(res.x), b_col, 1e-3)         # soft totals
    for alpha in (0.0, 0.5)                             # equal residual
        fit = tmpinv(b_row = b_row, b_col = b_col, bounds = (0, nothing),
                     alpha = alpha)
        @test abs(fit.model.residual - r) < 1e-6
        @test converged(fit.model)
    end
end

@testset "alpha is a single value in [0, 1]" begin
    kw  = (b_row = B_ROW, b_col = B_COL, bounds = (0, nothing))
    @test throws(() -> tmpinv(; kw..., alpha = [0, 1]), "single value",
                 CLSPError)
    @test throws(() -> tmpinv(; kw..., alpha = [0, 1], reduced = (3, 3)),
                 "single value", CLSPError)
    @test throws(() -> tmpinv(; kw..., alpha = 1.5), "single value",
                 CLSPError)
    @test tmpinv(; kw...).model.alpha == 1              # nothing means 1
    res = tmpinv(; kw..., alpha = 0)
    @test res.model.alpha == 0
    @test res.model.status["solver"] == "CLARABEL"      # Lasso
    res = tmpinv(; kw..., alpha = 0.5, reduced = (3, 3))
    @test all(v -> v.alpha == 0.5, res.model)
end

@testset "options are passed to CLSP" begin
    X   = table(61, 4, 4)
    idx = [2, 7, 12]
    kw  = (b_row = rowsums(X), b_col = colsums(X), bounds = (0, nothing),
           M = eye(16)[idx, :], b_val = vecr(X)[idx] .+ 0.1)
    mod = tmpinv(; kw..., tolerance = 1e-10, iteration_limit = 20,
                 rcond = 1e-6, scale = true, r = 3,
                 cond_tolerance = 1e-12).model
    @test mod.tolerance == 1e-10 && mod.iteration_limit == 20
    @test mod.rcond == 1e-6 && mod.status["scale"] && mod.r_max == 3
    @test mod.cond_tolerance == 1e-12
    res = tmpinv(; kw..., final = false)
    @test res.model.status["final"] == "skipped"
    @test res.model.rho === nothing
    @test vecr(res.x) == res.model.zhat[1:16]
    res = tmpinv(; kw..., solver = "CLARABEL")
    @test res.model.status["solver"] == "CLARABEL"
    @test converged(res.model)
end

# 5. Bounds input and replace_value
@testset "bounds input forms" begin
    kw  = (b_row = B_ROW, b_col = B_COL)
    ref = tmpinv(; kw..., bounds = (0, nothing)).x
    for bounds in ([(0, nothing)], fill((0, nothing), 9),
                   Any[[0, nothing] for _ in 1:9], (0, Inf), [0, NaN],
                   fill((0.0, Inf), 9), [zeros(9) fill(NaN, 9)],
                   [zeros(9) fill(Inf, 9)], [0 NaN])
        @test isclose(tmpinv(; kw..., bounds = bounds).x, ref, 1e-10)
    end
    for bounds in ((nothing, nothing), (NaN, NaN), (-Inf, Inf), [NaN NaN])
        res = tmpinv(; kw..., bounds = bounds)
        @test res.model.bounds === nothing
        @test res.x[1, 1] < 0
    end
    bad(bounds, text) = throws(() -> tmpinv(; kw..., bounds = bounds), text)
    @test bad(fill((0, nothing), 8), "length")
    @test bad((2, 1), "low ≤ high")
    @test bad((Inf, nothing), "low ≤ high")
    @test bad((nothing, -Inf), "low ≤ high")
    @test bad(fill((0, 1, 2), 9), "pair")
    @test bad(zeros(9, 3), "pair")
    @test bad("x", "pair")
    @test bad(zeros(9), "pair")
    # a complex side threw one of the messages above ([0, 2+7im] a
    # malformed pair); pytmpinv: a NumPy complex scalar was made real
    for bounds in ((0, 2 + 7im), [(0, 2 + 7im)], [0, 2 + 7im],
                   Any[Any[0, 2 + 7im]], [zeros(9) fill(2 + 7im, 9)],
                   fill((0, 2 + 7im), 9))
        @test bad(bounds, "bounds must be real, not complex.")
    end
    @test throws(() -> tmpinv(b_row = [1], b_col = [1, 2]), "Minimum")
    @test throws(() -> tmpinv(b_row = [1, 2]), "Both")
end

@testset "replace_value replaces the cells of non-converged fits" begin
    kw  = (b_row = B_ROW, b_col = B_COL, bounds = (0, nothing))
    with_mocks(clsp = step1_fails(() -> true)) do
        res = tmpinv(; kw...)
        @test res.model.status["step1"] == "not converged: test"
        @test all(isnan, res.x) && all(res.replaced)
        @test all(isfinite, res.model.x)                # model kept intact
        res = tmpinv(; kw..., replace_value = nothing)
        @test !any(res.replaced) && minimum(res.x) >= 0
        res = tmpinv(; kw..., replace_value = -1)
        @test all(res.x .== -1)
    end
    # reduced model: Step 1 of the second block fails in every sweep (one
    # Step 1 per block); all cells of that block are replaced
    calls = Ref(0)
    X     = T71                                        # frozen (fixtures.jl)
    res   = with_mocks(clsp = step1_fails(() -> (calls[] += 1;
                                                 calls[] % 4 == 2))) do
        quiet(() -> tmpinv(b_row = rowsums(X), b_col = colsums(X),
                           bounds = (0, nothing), reduced = (5, 5)))
    end
    mask  = falses(8, 8)
    mask[1:4, 5:8] .= true
    @test calls[] == 4 * res.sweeps
    @test res.replaced == mask
    @test all(isnan, res.x[mask]) && all(res.x[.!mask] .>= 0)
    @test res.model[2].status["step1"] == "not converged: test"
end

@testset "replace_value after symmetrization with asymmetric bounds" begin
    X    = [0.0 2 1; 2 0 3; 1 3 0]
    lohi = Any[(0, nothing) for _ in 1:9]
    lohi[2] = (0, 0.1)                                  # x_12 ≤ 0.1 only
    res  = tmpinv(b_row = rowsums(X), b_col = colsums(X), bounds = lohi,
                  symmetric = true)
    mask = falses(3, 3)
    mask[1, 2] = mask[2, 1] = true
    @test res.replaced == mask
    @test all(isnan, res.x[mask]) && all(res.x[.!mask] .>= 0)
    @test res.model.x[1, 2] <= 0.1                      # the CLSP fit
    res  = tmpinv(b_row = rowsums(X), b_col = colsums(X), bounds = lohi,
                  symmetric = true, replace_value = nothing)
    @test !any(res.replaced) && res.x[1, 2] > 0.1
    @test res.x == permutedims(res.x)
    res  = tmpinv(b_row = rowsums(X), b_col = colsums(X), bounds = lohi,
                  symmetric = true, replace_value = -1.0)
    @test res.replaced[1, 2] && res.replaced[2, 1] && res.x[1, 2] == -1.0
end

@testset "i and j must be positive whole numbers" begin
    for v in (1.9, 0, -1, NaN, Inf, [1, 2], "1", true)
        @test throws(() -> tmpinv(b_row = [2, 2], b_col = [2, 2], i = v),
                     "i must be a positive whole number")
        @test throws(() -> tmpinv(b_row = [2, 2], b_col = [2, 2], j = v),
                     "j must be a positive whole number")
    end
    @test size(tmpinv(b_row = [2, 2], b_col = [2, 2], i = 1.0).x) == (2, 2)
end

@testset "empty bounds are rejected" begin
    for bd in ([], Float64[], zeros(0, 2))
        @test throws(() -> tmpinv(b_row = [2, 2], b_col = [2, 2], bounds = bd),
                     "Bounds length 0")
        @test throws(() -> tmpinv(b_row = [2, 2], b_col = [2, 2], bounds = bd,
                                  zero_diagonal = "exact"), "Bounds length 0")
    end
end

@testset "malformed inputs throw a TMPinvError" begin
    for v in ("x", [1, 2], Any[1], true)
        @test throws(() -> tmpinv(b_row = [1, 1], b_col = [1, 1],
                                  replace_value = v),
                     "replace_value must be nothing, NaN or a number")
    end
    @test throws(() -> tmpinv(b_row = [1, 3], b_col = [3, 1],
                              symmetric = "no"),
                 "symmetric must be true or false")
    @test throws(() -> tmpinv(b_row = [1im, 3], b_col = [3, 1]),
                 "b_row must be real, not complex")
    @test throws(() -> tmpinv(b_row = Any[1, [2, 3]], b_col = [1, 2]),
                 "b_row must be a numeric vector")
    @test throws(() -> tmpinv(b_row = [1, 2], b_col = [1, 2], S = x -> 0),
                 "S must be a numeric matrix")
    @test throws(() -> tmpinv(b_row = [1, 2], b_col = [1, 2],
                              M = zeros(1, 2, 2), b_val = [1.0]),
                 "M must be a numeric matrix")
    for kw in ((b_row = zeros(2, 2, 2), b_col = [0, 0]),
               (b_row = [0, 0], b_col = zeros(2, 2, 2)),
               (b_row = zeros(2, 2), b_col = [0, 0]))
        @test throws(() -> tmpinv(; kw...),
                     "must be a vector (or a matrix of one row or column)")
    end
    @test size(tmpinv(b_row = zeros(2, 1), b_col = [0, 0]).x) == (2, 2)
    for kw in ((i = 1e300,), (j = 1e300,), (i = 2^20, j = 2^20))
        @test throws(() -> tmpinv(; b_row = [1, 2], b_col = [1, 2], kw...),
                     "i and j are too large")
    end
    for zd in (missing, [true, false], "yes", Any[true], 2)
        @test throws(() -> tmpinv(b_row = [1, 2], b_col = [1, 2],
                                  zero_diagonal = zd),
                     "zero_diagonal must be true, false or \"exact\"")
    end
    fit = tmpinv(b_row = [1, 2], b_col = [1, 2], iteration_limit = 1e300)
    @test fit.model.iteration_limit == typemax(Int32)
end

@testset "nothing tolerance, no slack columns, tolerance and solver" begin
    ref = tmpinv(b_row = [1, 2], b_col = [1, 2])
    for kw in ((tolerance = nothing,), (S = zeros(4, 0),))
        out = warns(() -> tmpinv(; b_row = [1, 2], b_col = [1, 2], kw...))
        @test isempty(out.msg)
        @test out.value.x == ref.x && !any(out.value.replaced)
        @test occursin("full model", repr(MIME"text/plain"(), out.value))
    end
    kw = (b_row = 1:6, b_col = 1:6, reduced = (3, 3))
    @test tmpinv(; kw..., tolerance = nothing).x == tmpinv(; kw...).x
    for tol in ("a", [1e-8, 1e-8], -1)
        @test throws(() -> tmpinv(; kw..., tolerance = tol),
                     "tolerance must be a finite positive number", CLSPError)
    end
    @test throws(() -> tmpinv(b_row = [1, 2], b_col = [1, 2],
                              solver = ["OSQP", "CLARABEL"]),
                 "solver must be nothing or the name of a solver", CLSPError)
end

@testset "reduced and sweep_limit must be whole numbers" begin
    kw = (b_row = [1, 2, 3, 4], b_col = [1, 2, 3, 4])
    for v in ((3.9, 3), (3 + 2im, 3), ("3", "3"), (true, true), (3, 3, 99),
              (3, NaN), (Inf, 3), (0, 3), 3, "33")
        @test throws(() -> tmpinv(; kw..., reduced = v),
                     "reduced must be a pair of whole numbers")
    end
    @test throws(() -> tmpinv(; kw..., reduced = (2, 3)), "(3, 3)")
    ref = tmpinv(; kw..., reduced = (3, 3))
    for v in ([3, 3], (3.0, 3.0), Any[3, 3])
        @test tmpinv(; kw..., reduced = v).x == ref.x
    end
    @test tmpinv(; kw..., reduced = (1e10, 1e10)).x ==
          tmpinv(; kw..., reduced = (5, 5)).x
    for s in (() -> 3, "3", "a", NaN, Inf, 1.9, 0, -1, [3, 3], 3 + 0im, true,
              Any[3])
        @test throws(() -> tmpinv(; kw..., reduced = (3, 3), sweep_limit = s),
                     "sweep_limit must be a positive whole number")
    end
    for s in (5, 5.0, 1e300)
        @test tmpinv(; kw..., reduced = (3, 3), sweep_limit = s).x == ref.x
    end
    @test tmpinv(b_row = [1, 2], b_col = [1, 2], sweep_limit = "ignored").full
end

@testset "keywords that tmpinv() sets itself, as in rtmpinv 3.1.0" begin
    # rtmpinv and pytmpinv drop b, m and p from the keywords passed to
    # clsp() (in rtmpinv, b reaches ... only by partial matching), throw an
    # error for problem (passed twice to clsp()) and pass C and Z to clsp();
    # m = 5 replaced the dimensions of the table (a CLSPError)
    base = (b_row = [4, 5, 6, 5], b_col = [5, 5, 5, 5], bounds = (0, nothing))
    for red in ((;), (reduced = (3, 3),))
        ref = tmpinv(; base..., red...)
        for kw in ((m = 5,), (p = 5,), (m = 4, p = 4), (b = ones(8),),
                   (b = ones(3), m = 7, p = 2))
            @test tmpinv(; base..., red..., kw...).x == ref.x
        end
        for prob in ("ap", "cmls")
            @test throws(() -> tmpinv(; base..., red..., problem = prob),
                         "keyword argument problem is set by tmpinv()",
                         ArgumentError)
        end
        # other keywords reach clsp(): rcond, solver options (OSQP ignores
        # an unknown one), scale
        @test tmpinv(; base..., red..., rcond = 1e-6).x == ref.x
        res = tmpinv(; base..., red..., foo = 1)
        @test res.x == ref.x
        models = res.model isa CLSPModel ? [res.model] : res.model
        @test all(v -> v.solver_args[:foo] == 1, models)
        @test isapprox(tmpinv(; base..., red..., scale = true).x, ref.x;
                       atol = 1e-12)
    end
    C = eye(16)[1:3, :]
    @test throws(() -> tmpinv(; base..., C = C),
                 "The matrix A and vector b must have the same number of rows",
                 CLSPError)
    @test throws(() -> tmpinv(; base..., C = C, reduced = (3, 3)),
                 "C must have 4 columns", CLSPError)
    @test tmpinv(; base..., Z = eye(16)).x == tmpinv(; base...).x
    @test throws(() -> tmpinv(; base..., Z = eye(16), reduced = (3, 3)),
                 "Matrix Z must be symmetric", CLSPError)
end

@testset "bounded Ridge" begin
    m = tmpinv(b_row = [1, 2], b_col = [1, 2],
               bounds = [(0, 0.1), (0, Inf), (0, Inf), (0, Inf)], alpha = 1)
    @test m.model.status["final"] == "optimal"
    @test isapprox(m.x, [0.1 0.9; 0.9 1.1]; atol = 1e-8)
end

@testset "a genuine small singular value of the free set" begin
    # the exact binary witness [a 1-a 0; 1-a a-1 0; 0 0 0], a = 2^27, fits
    M = zeros(1, 9); M[1] = 2.0^-27; M[9] = 1.0
    lohi = [k in (1, 2, 4, 5) ? (nothing, nothing) : (0.0, 0.0) for k in 1:9]
    for a in (0.0, 0.5, 1.0)
        r = quiet(() -> tmpinv(b_row = [1.0, 0.0, 0.0], b_col = [1.0, 0.0, 0.0],
                               M = M, b_val = [1.0], bounds = lohi, alpha = a))
        @test r.model.residual <= 1e-6
    end
    # large fixed cells around a weak free direction (exact witness X7)
    d = 2.0^-27; H = 2.0^40; q = 1 / d
    X7 = [H+q -q -H; -q -H+q H; -H H 0.0]
    x7 = vecr(X7)
    B7 = [k in (1, 2, 4, 5) ? (nothing, nothing) : (x7[k], x7[k]) for k in 1:9]
    M7 = zeros(1, 9); M7[1] = d; M7[3] = d; M7[9] = 1.0
    r = quiet(() -> tmpinv(b_row = zeros(3), b_col = zeros(3), M = M7,
                           b_val = [1.0], bounds = B7, final = false))
    @test r.model.residual <= 0.01
    # Step 1 in tiny units
    u = 1e-12
    r = quiet(() -> tmpinv(b_row = [u, 0.0, 0.0], b_col = [u, 0.0, 0.0],
                           M = M, b_val = [u], bounds = lohi, final = false))
    @test r.model.residual / u <= 1e-6
end

# 1.0.1 (rtmpinv 3.0.1): r > 1 and units in the reduced model
@testset "the reduced model rejects r > 1 with more than one block" begin
    kw = (b_row = ones(4), b_col = ones(4), M = M4, b_val = ones(4),
          bounds = (0, nothing))
    @test throws(() -> tmpinv(; kw..., r = 2, reduced = (3, 3)), "r > 1")
    @test isapprox(quiet(() -> tmpinv(; kw..., r = 1, reduced = (3, 3))).x,
                   eye(4); atol = 1e-6)
    @test isapprox(tmpinv(; kw..., r = 2).x, eye(4); atol = 1e-8)
end

@testset "the reduced model does not depend on the units" begin
    T4  = [7.0 1 4 0; 1 8 2 4; 0 2 9 3; 3 5 1 6]
    ref = nothing
    for s in (1.0, 1e-4, 1e-9, 1e6)
        r = quiet(() -> tmpinv(b_row = rowsums(T4) .* s,
                               b_col = colsums(T4) .* s, M = M4,
                               b_val = diag(T4) .* s, bounds = (0, nothing),
                               reduced = (3, 3)))
        @test all(isfinite, r.x)
        ref === nothing && (ref = r)
        @test r.sweeps == ref.sweeps
        @test isapprox(r.x ./ s, ref.x; rtol = 1e-6, atol = 1e-6)
    end
end

# 1.0.0 (rtmpinv 3.1.0): stopping rule and check of the reduced model
@testset "reduced model: every cell meets the stopping rule" begin
    # the sweeps stopped when max|dx| < tol·max|x| (1.49 here): after 22
    # sweeps at 0 to 0.22 on the unit diagonal, without a warning; now 27
    # sweeps, as in rtmpinv 3.1.0 and pytmpinv 5.1.0
    res = nothing
    for bounds in ((0, nothing), (0, 2e8))
        out = quiet(() -> d8(; bounds = bounds))
        res = out.res
        @test rclose(diag(res.x), diag(D8), 1e-6)
        @test isempty(out.w) && res.converged && res.sweeps == 27
        @test res.check.change <= 1 && res.check.residual <= 1
    end
    for u in (1e-9, 1e6)                                # the same sweeps
        out = quiet(() -> d8(u))
        @test out.res.sweeps == res.sweeps == 27
        @test isempty(out.w) && out.res.converged
        @test rclose(diag(out.res.x), diag(D8) .* u, 1e-6)
    end
    # totals above 1.3e154: ‖b‖₂ overflowed (pytmpinv), the floor was Inf,
    # and the sweeps stopped after one sweep, converged, 25% off
    out = quiet(() -> d8(1e160))
    @test out.res.sweeps > 1
    @test isempty(out.w) && out.res.converged
    @test rclose(diag(out.res.x), diag(D8) .* 1e160, 1e-6)
    # the limit warning includes q/(1 - q) of a slow contraction
    out = d8(; sweep_limit = res.sweeps - 1)
    @test !out.res.converged && out.res.check.change > 1
    @test length(out.w) == 1
    @test occursin("sweep_limit", out.w[1])
    @test occursin(TMPinv.@sprintf("%.3e", out.res.check.change), out.w[1])
    @test occursin("q/(1 - q)", out.w[1])
end

@testset "reduced model: a zero table and zero rows" begin
    out = reduced(b_row = zeros(4), b_col = zeros(4), bounds = (0, nothing),
                  reduced = (3, 3))
    @test out.res.sweeps == 1 && out.res.converged && isempty(out.w)
    @test out.res.check == (change = 0.0, residual = 0.0)
    @test all(out.res.x .== 0)
    # a zero row and column (cells ≥ 0): each cell may keep a floor of
    # rounding (a false warning), and a sweep from an extrapolation is not a
    # stop (stopped with the zero row at 35 times its tolerance)
    for (X, idx) in ZERO_ROWS                          # frozen (fixtures.jl)
        m, p = size(X)
        out = reduced(b_row = rowsums(X), b_col = colsums(X),
                      M = eye(m * p)[idx, :], b_val = vecr(X)[idx],
                      bounds = (0, nothing), reduced = (4, 4))
        @test isempty(out.w) && out.res.converged
        @test out.res.check.residual <= 1
        @test sum(out.res.x[rowsums(X) .== 0, :]) < 1e-11
        @test isclose(rowsums(out.res.x), rowsums(X), 1e-8)
    end
end

@testset "reduced model: the check warns only if the totals agree" begin
    # totals that disagree: no warning, settled at the least-squares fit
    # (warned with converged = false at the optimum of the full model)
    for (X, idx, b_col) in DISAGREE                    # frozen (fixtures.jl)
        m, p = size(X)
        kw  = (b_row = rowsums(X), b_val = vecr(X)[idx], M = eye(m * p)[idx, :],
               b_col = b_col, bounds = (0, nothing))
        out = reduced(; kw..., reduced = (4, 4))
        @test isempty(out.w) && out.res.converged
        @test out.res.check.residual > 1
        @test abs(ls_residual(out.res.x; kw...) -
                  ls_residual(quiet(() -> tmpinv(; kw...)).x; kw...)) < 1e-7
    end
    # a known value that conflicts with totals that agree: warned
    out = reduced(b_row = fill(2, 3), b_col = fill(2, 3), M = eye(9)[1:1, :],
                  b_val = [3.0], bounds = (0, nothing), reduced = (3, 3))
    @test out.res.converged
    @test length(out.w) == 1 && occursin("unmet", out.w[1])
    @test out.res.check.residual > 1
    # the full model has no sweeps
    full = tmpinv(b_row = fill(2, 3), b_col = fill(2, 3))
    @test full.converged === nothing && full.check === nothing
    @test all(in(fieldnames(TMPinvResult)), (:converged, :check))
end

@testset "reduced model: converged is false after a replacement" begin
    # converged was true with the cells of a block replaced by NaN (its fit
    # did not converge in the last sweep); all cells of the block are
    # replaced, unless replace_value = nothing (keep the estimates)
    X  = T71
    kw = (b_row = rowsums(X), b_col = colsums(X), bounds = (0, nothing),
          reduced = (5, 5))
    for rv in (NaN, nothing)
        calls = Ref(0)
        out   = with_mocks(clsp = step1_fails(() -> (calls[] += 1;
                                                     calls[] % 4 == 2))) do
            reduced(; kw..., replace_value = rv)
        end
        @test !any(occursin("sweep_limit", v) for v in out.w)
        @test out.res.check.change <= 1
        @test !out.res.converged
        if rv === nothing                               # kept, not replaced
            @test !any(out.res.replaced)
            @test isfinite(out.res.check.residual)
            @test all(isfinite, out.res.x)
        else
            mask = falses(8, 8)
            mask[1:4, 5:8] .= true
            @test out.res.replaced == mask
            @test isnan(out.res.check.residual)
            @test all(isnan, out.res.x[mask])
        end
    end
    res = tmpinv(; kw...)
    @test res.converged && !any(res.replaced)
end

@testset "reduced model: README Example 4 of pytmpinv (40 × 40)" begin
    # 20% known cells, an exact zero diagonal and reduced = (20, 20):
    # 11 sweeps in pytmpinv 5.1.0 and rtmpinv 3.1.0 on these data
    m = p = 40
    kw  = (M = eye(m * p)[EX4_IDX, :], b_row = EX4_B_ROW, b_col = EX4_B_COL,
           b_val = EX4_B_VAL, bounds = (0, nothing), zero_diagonal = "exact")
    out = reduced(; kw..., reduced = (20, 20))
    res = out.res
    @test isempty(out.w)
    @test length(res.model) == 9 && res.sweeps == 11 && res.converged
    @test res.check.change <= 1 && res.check.residual <= 1
    @test minimum(res.x) >= 0 && all(diag(res.x) .== 0)
    @test maximum(abs.(vecr(res.x)[EX4_IDX] - EX4_B_VAL)) < 1e-8
    @test isclose(rowsums(res.x) ./ EX4_B_ROW, 1, 1e-9)
    @test isclose(colsums(res.x) ./ EX4_B_COL, 1, 1e-9)
end

@testset "display and summary" begin
    r = tmpinv(b_row = [4, 5, 6, 5], b_col = [5, 5, 5, 5],
               bounds = (0, nothing), reduced = (3, 3))
    @test !r.full && r.sweeps == 1 && length(r.model) == 4
    s = repr(MIME"text/plain"(), r)
    @test occursin("reduced model, 4 × 4 table, 4 blocks, 1 sweeps", s)
    @test summary(r, 2)["nrmse"] isa Float64
    @test occursin("TMPinvResult(full", repr(tmpinv(b_row = [1, 2],
                                                    b_col = [1, 2])))
end

end
