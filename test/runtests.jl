using TMPinv
using CLSP
using Logging
using Test

quiet(f) = with_logger(f, NullLogger())
rowmajor(x) = vec(permutedims(x))

@testset "TMPinv.jl" begin

@testset "full model (pytmpinv 5.0.0 references)" begin
    r = tmpinv(b_row = [6, 5, 6], b_col = [3, 6, 8], bounds = (0, nothing))
    @test r.full && r.sweeps === nothing && r.model isa CLSPModel
    @test maximum(abs.(r.x .- [10 19 25; 7 16 22; 10 19 25] ./ 9)) < 1e-12
    @test !any(r.replaced)
    # zero_diagonal = "exact": the diagonal cells are fixed at 0 by bounds
    e = tmpinv(b_row = [6, 5, 6], b_col = [3, 6, 8], bounds = (0, nothing),
               zero_diagonal = "exact")
    @test maximum(abs.(rowmajor(e.x) .-
                       [0.0, 2.1666666666666647, 3.8333333333333357,
                        0.8333333333333323, 0.0, 4.16666666666667,
                        2.166666666666667, 3.8333333333333366, 0.0])) < 1e-9
    # symmetric with a soft zero diagonal
    s = tmpinv(b_row = [6, 5, 6], b_col = [6, 5, 6], symmetric = true,
               bounds = (0, nothing), zero_diagonal = true)
    @test s.x ≈ permutedims(s.x)
    @test maximum(abs.(rowmajor(s.x) .- [0, 2.5, 3.5, 2.5, 0, 2.5, 3.5, 2.5,
                                         0])) < 1e-9
    # known cells and an inequality total (S, signed slacks)
    k = tmpinv(b_row = [6, 5, 6], b_col = [3, 6, 8], M = [1 0 0 0 0 0 0 0 0],
               b_val = [2.0], bounds = (0, nothing))
    @test abs(k.x[1, 1] - 2) < 0.5
    S = zeros(6, 1); S[1, 1] = 1
    q = tmpinv(b_row = [6, 5, 6], b_col = [3, 6, 8], S = S,
               bounds = (0, nothing))
    @test sum(q.x[1, :]) <= 6 + 1e-8 && q.model.slack_sign
end

@testset "reduced model" begin
    r = tmpinv(b_row = [4, 5, 6, 5], b_col = [5, 5, 5, 5],
               bounds = (0, nothing), reduced = (3, 3))
    @test !r.full && r.sweeps == 1 && length(r.model) == 4
    ref = [1.0, 1, 1, 1, 1.25, 1.25, 1.25, 1.25, 1.5, 1.5, 1.5, 1.5,
           1.25, 1.25, 1.25, 1.25]
    @test maximum(abs.(rowmajor(r.x) .- ref)) < 1e-12
    @test summary(r, 2)["nrmse"] isa Float64
    @test_throws TMPinvError summary(r)
    @test_throws TMPinvError summary(r, 5)
    @test_throws TMPinvError tmpinv(b_row = [4, 5, 6, 5], b_col = ones(4),
                                    reduced = (2, 3))
    @test_throws TMPinvError tmpinv(b_row = [4, 5, 6, 5], b_col = ones(4),
                                    M = [0.5 zeros(1, 15)], b_val = [1.0],
                                    reduced = (3, 3))
end

@testset "replace_value and replaced" begin
    # an asymmetric cell-specific bound: x[1, 2] ≤ 0.1 fails after the
    # symmetrization and is replaced
    lohi = [(r == 1 && c == 2) ? (0, 0.1) : (0, nothing)
            for r in 1:3 for c in 1:3]
    r = tmpinv(b_row = [6, 5, 6], b_col = [6, 5, 6], symmetric = true,
               bounds = lohi, replace_value = -1.0)
    @test r.replaced[1, 2] && r.replaced[2, 1] && r.x[1, 2] == -1.0
    k = tmpinv(b_row = [6, 5, 6], b_col = [6, 5, 6], symmetric = true,
               bounds = lohi, replace_value = nothing)
    @test !any(k.replaced) && k.x[1, 2] > 0.1
end

@testset "errors" begin
    @test_throws TMPinvError tmpinv(b_row = [1.0], b_col = [1.0, 2.0])
    @test_throws TMPinvError tmpinv(b_col = [1.0, 2.0])
    @test_throws TMPinvError tmpinv(b_row = [1.0, Inf], b_col = [1.0, 2.0])
    @test_throws TMPinvError tmpinv(b_row = [1, 2], b_col = [1, 2], i = 0)
    @test_throws TMPinvError tmpinv(b_row = [1, 2], b_col = [1, 2],
                                    bounds = (1, 0))
    @test_throws TMPinvError tmpinv(b_row = [1, 2], b_col = [1, 2],
                                    zero_diagonal = "soft")
    @test_throws TMPinvError tmpinv(b_row = [1, 2], b_col = [1, 2],
                                    M = [1 0 0 0])
    @test_throws TMPinvError tmpinv(b_row = [1, 2], b_col = [1, 2, 3],
                                    symmetric = true)
    @test_throws TMPinvError tmpinv(b_row = [1, 2], b_col = [1, 2],
                                    S = [2.0 0.0; 0.0 0.0; 0.0 0.0; 0.0 0.0])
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
    # large fixed cells around a weak free direction (exact witness X7;
    # pytmpinv's stored residual is 1.3e-3 at cells of 1e12)
    d = 2.0^-27; H = 2.0^40; q = 1 / d
    X7 = [H+q -q -H; -q -H+q H; -H H 0.0]
    x7 = rowmajor(X7)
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


@testset "1.0.1: r > 1 and units in the reduced model" begin
    M4 = zeros(4, 16); for k in 1:4; M4[k, (k - 1) * 4 + k] = 1.0; end
    I4 = [i == j ? 1.0 : 0.0 for i in 1:4, j in 1:4]
    kw = (b_row = ones(4), b_col = ones(4), M = M4, b_val = ones(4),
          bounds = (0.0, nothing))
    @test_throws TMPinvError tmpinv(; kw..., r = 2, reduced = (3, 3))
    @test isapprox(quiet(() -> tmpinv(; kw..., r = 1, reduced = (3, 3))).x,
                   I4; atol = 1e-6)
    @test isapprox(tmpinv(; kw..., r = 2).x, I4; atol = 1e-8)
    T4  = [7.0 1 4 0; 1 8 2 4; 0 2 9 3; 3 5 1 6]
    ref = nothing
    for s in (1.0, 1e-4, 1e-9, 1e6)
        r = quiet(() -> tmpinv(b_row = vec(sum(T4, dims = 2)) .* s,
                               b_col = vec(sum(T4, dims = 1)) .* s, M = M4,
                               b_val = [T4[k, k] for k in 1:4] .* s,
                               bounds = (0.0, nothing), reduced = (3, 3)))
        @test all(isfinite, r.x)
        ref === nothing && (ref = r)
        @test r.sweeps == ref.sweeps
        @test isapprox(r.x ./ s, ref.x; rtol = 1e-6, atol = 1e-6)
    end
end

end
