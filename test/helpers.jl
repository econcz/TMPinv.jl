# Ancillary functions of the test suite (independent references computed
# with LinearAlgebra and CLSPModels.clsp only, ported from the helpers of the
# tests of rtmpinv 3.1.0 and pytmpinv 5.1.0)
const TOL     = 1e-8                                   # numerical tolerance
const X_AP    = [0.50 0.25 0.25;                       # known AP case
                 0.25 4.75 5.0;
                 0.25 5.0  4.75]
const B_ROW   = vec(sum(X_AP; dims = 2))               # [1, 10, 10]
const B_COL   = vec(sum(X_AP; dims = 1))               # [1, 10, 10]
const X_AP_NN = [0.0 0.50 0.50;                        # min-norm, x ≥ 0
                 0.50 4.75 4.75;
                 0.50 4.75 4.75]

eye(n)         = Matrix{Float64}(I, n, n)
vecr(X)        = vec(permutedims(X))                   # row-major vec
rowsums(X)     = vec(sum(X; dims = 2))
colsums(X)     = vec(sum(X; dims = 1))
ap_matrix(m, p) = [kron(eye(m), ones(1, p)); kron(ones(1, m), eye(p))]
quiet(f)       = with_logger(f, NullLogger())

function min_norm(A, b)                                # Moore–Penrose
    F = svd(A)
    k = F.S .> maximum(size(A)) * eps() * F.S[1]
    F.V[:, k] * ((F.U[:, k]' * b) ./ F.S[k])
end

function bounded_ls(A, b, lb, ub)
    # bounded least squares: cyclic coordinate descent, then an exact
    # least-squares solve on the free set (z and ‖b − Az‖)
    n  = size(A, 2)
    z  = clamp.(zeros(n), lb, ub)
    d  = vec(sum(abs2, A; dims = 1))
    rr = b - A * z
    for _ in 1:200000
        dmax = 0.0
        for k in findall((d .> 0) .& (lb .< ub))
            zk = min(max(z[k] + dot(A[:, k], rr) / d[k], lb[k]), ub[k])
            dz = zk - z[k]
            if dz != 0
                rr  .-= A[:, k] .* dz
                z[k]  = zk
                dmax  = max(dmax, abs(dz))
            end
        end
        dmax < 1e-14 && break
    end
    free = (z .> lb .+ 1e-9) .& (z .< ub .- 1e-9)      # free set
    zp   = copy(z)
    zp[.!free] = clamp.(z[.!free], lb[.!free], ub[.!free])
    at_l = .!free .& (abs.(z .- lb) .<= 1e-9)
    at_u = .!free .& (abs.(z .- ub) .<= 1e-9)
    zp[at_l] = lb[at_l]
    zp[at_u] = ub[at_u]
    if any(free)
        F = svd(A[:, free])
        k = F.S .> 1e-12 * F.S[1]
        zp[free] = F.V[:, k] * ((F.U[:, k]' *
                                 (b - A[:, .!free] * zp[.!free])) ./ F.S[k])
    end
    r_cd = norm(b - A * z)
    r_p  = norm(b - A * zp)
    if all(zp .>= lb .- 1e-12) && all(zp .<= ub .+ 1e-12) && r_p <= r_cd + 1e-12
        z = clamp.(zp, lb, ub)
    end
    (z = z, res = norm(b - A * z))
end

function table(seed, m, p; empty = 0.3)                # random table
    rng = Xoshiro(seed)
    X   = 3 .* rand(rng, m, p)
    X[rand(rng, m, p) .< empty] .= 0.0
    X
end

isclose(a, b, tol = TOL) = all(abs.(float.(a) .- float.(b)) .<= tol)
rclose(a, b, rtol)       = all(abs.(float.(a) .- float.(b)) .<= rtol .* abs.(b))

converged(model) = model.status["step1"] in ("converged", "bvls fallback") &&
                   !startswith(string(model.status["final"]), "fallback")

function ls_residual(x; b_row, b_col, M = nothing, b_val = nothing, kw...)
    # ‖b − Ax‖ of the full problem (totals and known values)
    A = ap_matrix(size(x)...)
    M === nothing || (A = [A; M])
    norm(vcat(b_row, b_col, something(b_val, Float64[])) - A * vecr(x))
end

function warns(f)
    # value of f() and the messages of the warnings issued
    logs, val = Test.collect_test_logs(f; min_level = Logging.Warn)
    (value = val, msg = [string(l.message) for l in logs])
end

function reduced(; kw...)
    # tmpinv(; kw...) and the messages of its "Reduced model" warnings (the
    # other warnings are dropped)
    out = warns(() -> tmpinv(; kw...))
    (res = out.value, w = filter(v -> startswith(v, "Reduced model"), out.msg))
end

function with_mocks(f; kw...)
    # replacements of internal functions of TMPinv (see TMPinv._MOCKS)
    for (k, v) in kw
        TMPinv._MOCKS[k] = v
    end
    try
        f()
    finally
        empty!(TMPinv._MOCKS)
    end
end

# a wrapper of CLSPModels.clsp reporting the non-convergence of Step 1 if fail()
# (as rtmpinv's tests replace rclsp's internal .bvls())
function step1_fails(fail)
    function fit(; kw...)
        model = CLSPModels.clsp(; kw...)
        fail() && (model.status["step1"] = "not converged: test")
        model
    end
end

const M4 = eye(16)[[1, 6, 11, 16], :]                 # the 4 × 4 diagonal
const D8 = diagm([1e8, 1.0, 1.0, 1.0])                 # mixed scales

function d8(u = 1.0; kw...)
    # reduced() of diag(1e8, 1, 1, 1) in units of u, every diagonal cell
    # known, x ≥ 0 and reduced = (3, 3) (the keywords in kw replace them)
    X = D8 .* u
    reduced(; merge((b_row = rowsums(X), b_col = colsums(X), M = M4,
                     b_val = diag(X), bounds = (0, nothing),
                     reduced = (3, 3)), values(kw))...)
end
