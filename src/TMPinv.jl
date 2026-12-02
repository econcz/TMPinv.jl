"""
    TMPinv

Tabular Matrix Problems via Pseudoinverse Estimation (TMPinv): a two-step
estimator for tables X (m × p) with known row and column totals, known
cells, bounds and an optional zero diagonal or symmetry, based on the CLSP
estimator (CLSP.jl). The full model is one AP (TM) fit with the bounds on
the cells enforced exactly; the reduced model is estimated by
block-coordinate (Gauss–Seidel) sweeps over blocks of the table.

A Julia port of rtmpinv 3.0.0 (the methodology of pytmpinv 5.0.0); see
[`tmpinv`](@ref).
"""
module TMPinv

using LinearAlgebra
using Printf
import CLSP
import CLSP: CLSPModel

export TMPinvError, TMPinvResult, tmpinv

"""
    TMPinvError(message = "An error occurred in TMPinv"; code = nothing)

Exception type of the input errors of [`tmpinv`](@ref) (pytmpinv:
`TMPinvInputError`, rtmpinv: `tmpinvError`).
"""
struct TMPinvError <: Exception
    message::String
    code::Union{Nothing, Int, String}
end
TMPinvError(message::AbstractString = "An error occurred in TMPinv";
            code = nothing) = TMPinvError(String(message), code)
Base.showerror(io::IO, e::TMPinvError) =
    print(io, "TMPinvError: ", e.message,
          e.code === nothing ? "" : " [Code: $(e.code)]")

"""
    TMPinvResult

Result of [`tmpinv`](@ref) (pytmpinv: `TMPinvResult`).

# Fields
- `full::Bool`: `true` for the full model, `false` for the reduced model.
- `model`: the CLSP fit (`CLSPModel`) of the full model, or the vector of
  block fits of the last sweep of the reduced model.
- `x::Matrix{Float64}`: the estimated m × p table.
- `replaced::Matrix{Bool}`: the cells set to `replace_value` (Step 1 not
  converged, or outside the bounds after symmetrization).
- `sweeps`: the number of block sweeps of the reduced model (`nothing` in
  the full model).
"""
struct TMPinvResult
    full::Bool
    model::Union{CLSPModel, Vector{CLSPModel}}
    x::Matrix{Float64}
    replaced::Matrix{Bool}
    sweeps::Union{Nothing, Int}
end

function Base.show(io::IO, ::MIME"text/plain", r::TMPinvResult)
    blocks = r.full ? "" : ", $(length(r.model)) blocks, $(r.sweeps) sweeps"
    println(io, "<TMPinv: ", r.full ? "full" : "reduced", " model, ",
            size(r.x, 1), " × ", size(r.x, 2), " table", blocks, ">")
    println(io, "x:")
    show(io, MIME"text/plain"(), r.x)
    any(r.replaced) && print(io, "\nreplaced: ", count(r.replaced), " cells")
    models = r.model isa CLSPModel ? [r.model] : r.model
    step1  = unique([v.status["step1"] for v in models])
    fin    = unique([string(v.status["final"]) for v in models])
    print(io, "\nstatus: step1 = ", join(step1, " | "), ", final = ",
          join(fin, " | "))
end
Base.show(io::IO, r::TMPinvResult) =
    print(io, "TMPinvResult(", r.full ? "full" : "reduced", ", ",
          size(r.x, 1), " × ", size(r.x, 2), ")")

"""
    summary(result::TMPinvResult, i = nothing)

The summary (`CLSP.CLSPSummary`) of the CLSP fit of the full model, or of
block `i` (1-based) of a reduced model.
"""
function Base.summary(result::TMPinvResult, i = nothing)
    result.model isa CLSPModel && return summary(result.model)
    i === nothing &&
        throw(TMPinvError("Reduced model: please supply the block index " *
                          "using i=#."))
    (i isa Integer && !(i isa Bool) && 1 <= i <= length(result.model)) ||
        throw(TMPinvError("i must be in 1..$(length(result.model)) for " *
                          "reduced model."))
    summary(result.model[i])
end

################################################################################
# Ancillary functions
################################################################################
# a scalar, finite, positive whole number as an Int
function _whole(x, name)
    (x isa Real && !(x isa Bool) && isfinite(x) && x >= 1 && x == round(x) &&
     x <= typemax(Int32)) ||
        throw(TMPinvError("$name must be a positive whole number."))
    Int(x)
end

# a real vector (a vector or a matrix of one row or column)
function _vector(x, name)
    x isa Union{AbstractArray{<:Complex}, Complex} &&
        throw(TMPinvError("$name must be real, not complex."))
    x isa Real && !(x isa Bool) && return [Float64(x)]
    if x isa AbstractMatrix
        min(size(x)...) <= 1 ||
            throw(TMPinvError("$name must be a vector (or a matrix of one " *
                              "row or column), got shape $(size(x))."))
        x = vec(x)
    end
    (x isa AbstractVector && all(v -> v isa Real && !(v isa Bool), x)) ||
        throw(TMPinvError("$name must be a numeric vector."))
    Vector{Float64}(x)
end

# bounds as an (n_cells × 2) matrix of (low, high), row-major cells, with
# -Inf/Inf for an unbounded side (nothing, NaN or ±Inf)
function _bounds(bounds, n_cells::Int)
    msg  = "bounds must be nothing, a (low, high) pair, or a sequence of " *
           "(low, high) pairs."
    one(v) = v === nothing || (v isa Real && !(v isa Bool))
    side(v, s) = (v === nothing || isnan(v) || v == s) ? s : Float64(v)
    ispair(v) = (v isa Union{Tuple, AbstractVector}) && length(v) == 2 &&
                all(one, v)
    pair(v) = ispair(v) ? (side(v[1], -Inf), side(v[2], Inf)) :
                          throw(TMPinvError(msg))
    pairs = if bounds === nothing
                Any[(nothing, nothing)]
            elseif bounds isa AbstractMatrix
                size(bounds, 2) == 2 || throw(TMPinvError(msg))
                Any[bounds[k, :] for k in axes(bounds, 1)]
            elseif ispair(bounds)
                Any[bounds]
            elseif bounds isa Union{Tuple, AbstractVector}
                collect(Any, bounds)
            else
                throw(TMPinvError(msg))
            end
    (length(pairs) == 1 || length(pairs) == n_cells) ||
        throw(TMPinvError("Bounds length $(length(pairs)) does not match " *
                          "number of variables $n_cells."))
    lohi = [pair(v) for v in pairs]
    length(lohi) == 1 && (lohi = fill(lohi[1], n_cells))
    any(t -> t[1] > t[2] || t[1] == Inf || t[2] == -Inf, lohi) &&
        throw(TMPinvError("bounds must satisfy low ≤ high."))
    [lohi[k][c] for k in 1:n_cells, c in 1:2]
end

_failed(model::CLSPModel) = startswith(model.status["step1"], "not converged")

"""
    tmpinv(; S = nothing, M = nothing, b_row, b_col, b_val = nothing, i = 1,
           j = 1, zero_diagonal = false, reduced = nothing, symmetric = false,
           bounds = nothing, replace_value = NaN, tolerance = √eps,
           iteration_limit = 50, r = 1, final = nothing, alpha = nothing,
           cond_tolerance = nothing, slack_sign = nothing, sweep_limit = 100,
           kwargs...)

`tmpinv()` normalizes `bounds`, builds the CLSP problem(s) (the full model,
or the block fits of the sweeps), and applies `replace_value`.

# TMPinv Keywords
- `S` (*AbstractMatrix* with `length(b_row)` + `length(b_col)` rows,
  optional): A diagonal sign slack (surplus) matrix with entries in *{0,
  ±1}* (a zero-padded subset of ±I; zero columns may be omitted):
  - *0* enforces equality (== `b_row` or `b_col`),
  - *1* enforces a lower-than-or-equal (≤) condition,
  - *–1* enforces a greater-than-or-equal (≥) condition.

The first `length(b_row)` rows correspond to the row totals, and the
remaining `length(b_col)` rows to the column totals. The conditions are
imposed through slacks y ≥ 0 (`slack_sign`, `true` by default when `S` is
supplied): a total with S\\_kk = ±1 is free on its feasible side and remains a
least-squares row on its infeasible side. Please note that, in the reduced
model, `S` is ignored (with a warning).
- `M` (*AbstractMatrix* of size *k × (m·p)*, optional): A model matrix with
  entries in *{0, 1}*. Each row defines a linear restriction on the solution
  matrix stored row by row (row-major; cell (r, c) is column (r − 1)·p + c).
  The corresponding right-hand side values must be provided in `b_val`. This
  block is used to encode known cell values (least-squares rows, like the
  totals). Please note that, in the reduced model, `M` must consist of rows
  of an identity matrix (known cells; a cell may repeat).
- `b_row` (*AbstractVector*): Right-hand side vector of row totals (of row
  groups if `i` > 1). Please note that both `b_row` and `b_col` must be
  provided, with at least 2 finite entries each.
- `b_col` (*AbstractVector*): Right-hand side vector of column totals (of
  column groups if `j` > 1). A vector (also a matrix of one row or column)
  is accepted.
- `b_val` (*AbstractVector* of length *k*): Right-hand side vector of known
  cell values (finite).
- `i` (*Integer*, default = *1*): Number of rows in a row group: each entry
  of `b_row` is the sum of `i` consecutive rows, and the table has m =
  `length(b_row)` · `i` rows. Not supported in the reduced model.
- `j` (*Integer*, default = *1*): Number of columns in a column group: each
  entry of `b_col` is the sum of `j` consecutive columns, and the table has
  p = `length(b_col)` · `j` columns. Not supported in the reduced model.
- `zero_diagonal` (*Bool* or `"exact"`, default = `false`): If `true`, adds
  the soft model rows x\\_kk = 0 for the diagonal cells (least-squares rows,
  traded off against the totals in an inconsistent system). If `"exact"`,
  sets the bounds of the diagonal cells to (0, 0), which makes them exactly
  zero; their bounds in `bounds` must admit 0.
- `reduced` (a pair of *Integer*s, optional): Dimensions of the reduced
  problem. If specified, the problem is estimated by block-coordinate sweeps
  over contiguous submatrices of the original table. For example, `reduced =
  (6, 6)` implies *5×5* data blocks (edge blocks may be smaller). Each
  dimension must be at least 3. See [Reduced
  Models](https://github.com/econcz/TMPinv.jl#reduced-block-wise-models).
- `sweep_limit` (*Integer*, default = *100*): Maximum number of block sweeps
  in the reduced model (ignored in the full model). The sweeps stop when the
  largest change of a cell between two sweeps is below `tolerance` · max |x|
  (`tolerance` for a zero table); if this is not reached within `sweep_limit` sweeps, a warning is
  issued and the last table is returned. The number of sweeps performed is
  `result.sweeps`.
- `symmetric` (*Bool*, default = `false`): If `true`, enforces symmetry of
  the estimated solution matrix as x = 0.5 · (x + permutedims(x)), which
  requires m = p. Applies to `result.x` only (after the sweeps in the
  reduced model). For symmetry of `result.model`, add explicit symmetry
  constraints to `M` in a full-model solve instead.
- `bounds` (`nothing`, a pair `(low, high)`, a vector of pairs or an *(m·p)
  × 2* matrix, default = `nothing`): Bounds on cell values. If a single pair
  `(low, high)` is given, it is applied to all m·p cells. Example: `(0,
  nothing)`. A vector of one pair or of m·p pairs (row-major) is also
  accepted, as is a matrix with m·p rows and 2 columns. `nothing`, `NaN` and
  ±`Inf` denote an unbounded side, low = high fixes a cell, and low ≤ high
  is required. The bounds are enforced exactly by CLSP (see
  [Bounds](https://github.com/econcz/TMPinv.jl#bounds)); in the reduced
  model, they are mapped to the blocks.
- `replace_value` (*Real*, `NaN` or `nothing`, default = `NaN`): Replacement
  value for the cells of a full or block model whose bounded first step did
  not converge (`model.status["step1"]` starting with *"not converged"*),
  and for the cells that violate their bounds by more than `tolerance` after
  the symmetrization, together with their mirror cells (so that the table
  stays symmetric). If `nothing`, no cell is replaced. The replaced cells
  are marked in `result.replaced`. See
  [`replace_value`](https://github.com/econcz/TMPinv.jl#replace_value).
- `tolerance` (*Real*, default = `sqrt(eps(Float64))`): Tolerance passed to
  CLSP (the bound and KKT tolerances of the bounded first step, the
  convergence of the refinement for `r` > 1, the bound tolerance of the
  second-step verification sqrt(`tolerance`)·s\\_u, s\\_u = ‖zhat‖\\_∞ (else
  ‖zhat0‖\\_∞)), the tolerance of the bound check of `replace_value`, and the
  convergence tolerance of the sweeps of the reduced model.
- `iteration_limit` (*Integer*, default = *50*): Maximum number of passes of
  the bounded first step (after which the Clarabel fallback is used) and of
  iterations of the refinement loop (`r` > 1) in CLSP.
- `slack_sign` (*Bool* or `nothing`, default = `nothing`): If `true`, the
  slacks of `S` must be ≥ 0. If `nothing`, `true` if `S` is supplied,
  `false` otherwise. Ignored in the reduced model.
- `cond_tolerance` (*Real* or `nothing`, default = `nothing`):
  Singular-value cutoff for the custom condition number function. If
  `nothing`, the implementation uses an internal relative cutoff of `1e-14`.

# CLSP Keywords

The following keywords are passed to `CLSP.clsp` (of every block fit in the
reduced model); see the CLSP.jl documentation for the details.
- `r` (*Integer*, default = *1*): Number of refinement iterations for the
  pseudoinverse-based estimator (used only with model rows `M`). For `r` >
  1, the misfit of the model rows is moved into residual slacks, which
  changes the estimator. In the reduced model with more than one block,
  only `r` = 1 is supported (a `TMPinvError` otherwise).
- `final` (*Bool* or `nothing`, default = `nothing` (`true`)): If `true`,
  Step 2 (the convex correction) is solved; if `false`, `x` is the Step 1
  estimate.
- `alpha` (*Real* or `nothing`, default = `nothing`): Regularization
  parameter (weight) of Step 2, a single value in [0, 1]:
  - `α = 0`: Lasso (L1 norm), solved with Clarabel
  - `α = 1`: Tikhonov Regularization/Ridge (L2 norm), solved with OSQP
    (retried with Clarabel if needed)
  - `0 < α < 1`: Elastic Net, solved with Clarabel; its effect depends on
    the units of the table (e.g. thousands instead of units; see the
    limitations of CLSP.jl)
  If `nothing`, α = 1. A vector or tuple of candidates, `NaN`, `Inf` and
  values outside [0, 1] throw a `CLSPError` (the selection of α by NRMSE was
  removed in pyclsp 5.0.0; use `CLSP.cv_alpha(result.model)`).
- `scale` (*Bool* or `nothing` (in `kwargs...`), default = `nothing`
  (`false`)): If `true`, the columns of `A` are equilibrated in both steps
  (useful for totals of very different magnitudes); the minimum-norm
  selection is then made in the scaled variables.
- `Z`, `rcond`, `solver`, `solver_options...` (optional (in `kwargs...`)):
  Further keywords of `CLSP.clsp`: the projector `Z` (diagonal (0/1) with
  bounds; of use in the full model only), the cutoff `rcond` (`false`:
  sqrt(max(size(`A`))·eps), robust to the structural rank deficiency of AP
  (TM) problems; `true`: `tolerance`; or a number), the solver of Step 2
  (*"OSQP"* or *"CLARABEL"*) and its attributes (e.g. `eps_abs`).

# Returns

A `TMPinvResult` with the fields:
- `full` (*Bool*): `true` if this result comes from the full (non-reduced)
  model.
- `model` (*CLSPModel* or *Vector{CLSPModel}*): A single `CLSPModel` in the
  full model, or a vector of `CLSPModel`s for each reduced block in the
  reduced model (row-block by row-block; the fits of the last sweep). Each
  model holds the CLSP results, e.g. `status`, `rho`, `residual`, `zhat`,
  `zhat0`, `rank`, `fixed`, the condition numbers and the goodness-of-fit
  statistics, and can be passed to `CLSP.corr`, `CLSP.ttest` and
  `CLSP.cv_alpha`.
- `x` (*Matrix{Float64}*): Final estimated solution matrix of size *m × p*.
- `replaced` (*Matrix{Bool}*): Matrix of size *m × p* of the cells set to
  `replace_value` (all `false` if none).
- `sweeps` (*Int* or `nothing`): Number of block sweeps in the reduced model
  (`nothing` in the full model).

# Methods

`display(result)`
Shows the type of the model (with the number of blocks and sweeps of a
reduced model), `x` and the number of replaced cells.

`summary(result, i = nothing)`
Returns the summary of the underlying CLSP fit (a `CLSP.CLSPSummary`), where
`i` is the (1-based) index of a reduced-block model in `result.model`,
required in the reduced model.

# Errors

Invalid inputs throw a `TMPinvError` (fields `message` and `code`; the
counterpart of *TMPinvInputError* in pytmpinv and `tmpinvError` in rtmpinv),
which can be caught with `try … catch e; e isa TMPinvError || rethrow(); …
end`. Invalid keywords passed to CLSP (e.g. `alpha`) throw a `CLSPError` of
CLSP.jl. A numerical step that does not reach its target issues a warning
(an `@warn` log record), and the result is still returned; the outcome is
recorded in `model.status` (Example 6).

# Examples
```julia
using TMPinv
result = tmpinv(b_row = [6, 5, 6], b_col = [3, 6, 8], bounds = (0, nothing))
result.x
```
"""
function tmpinv(; S = nothing, M = nothing, b_row = nothing, b_col = nothing,
                b_val = nothing, i = 1, j = 1, zero_diagonal = false,
                reduced = nothing, symmetric = false, bounds = nothing,
                replace_value = NaN, tolerance = sqrt(eps(Float64)),
                iteration_limit = 50, r = 1, final = nothing,
                alpha = nothing, cond_tolerance = nothing,
                slack_sign = nothing, sweep_limit = 100, kwargs...)
    # nothing: the default, also for the bound check of x
    tolerance === nothing && (tolerance = sqrt(eps(Float64)))
    (symmetric isa Bool || (symmetric isa Integer && symmetric in (0, 1))) ||
        throw(TMPinvError("symmetric must be true or false."))
    symmetric = Bool(symmetric)
    replace_value === nothing ||
        (replace_value isa Real && !(replace_value isa Bool)) ||
        throw(TMPinvError("replace_value must be nothing, NaN or a number."))

    # (n_cells) Get cell count from arguments
    (b_row === nothing || b_col === nothing) &&
        throw(TMPinvError("Both b_row and b_col must be provided."))
    b_row = _vector(b_row, "b_row")
    b_col = _vector(b_col, "b_col")
    (length(b_row) < 2 || length(b_col) < 2) &&
        throw(TMPinvError("Minimum length for b_row and b_col is 2."))
    m = length(b_row) * _whole(i, "i")
    p = length(b_col) * _whole(j, "j")
    m * p <= typemax(Int32) ||
        throw(TMPinvError("i and j are too large: the table would have " *
                          "more than $(typemax(Int32)) cells."))
    lohi = _bounds(bounds, m * p)                      # (n_cells × 2)

    # (zero_diagonal) Set the bounds of the diagonal cells to (0, 0)
    exact = zero_diagonal isa AbstractString
    if exact
        zero_diagonal == "exact" ||
            throw(TMPinvError("zero_diagonal must be true, false or " *
                              "\"exact\"."))
        for k in 1:min(m, p)
            idx = (k - 1) * p + k
            (lohi[idx, 1] > 0 || lohi[idx, 2] < 0) &&
                throw(TMPinvError("zero_diagonal = \"exact\" requires " *
                                  "bounds that admit 0 on the diagonal."))
            lohi[idx, :] .= 0.0
        end
    elseif !(zero_diagonal isa Bool ||
             (zero_diagonal isa Integer && zero_diagonal in (0, 1)))
        throw(TMPinvError("zero_diagonal must be true, false or \"exact\"."))
    end

    # (result) Perform estimation with bounds enforced by CLSP
    full, model, x, replaced, sweeps =
        _tmpinv_instance(; S = S, M = M, b_row = b_row, b_col = b_col,
                         b_val = b_val, i = i, j = j,
                         zero_diagonal = !exact && Bool(zero_diagonal),
                         reduced = reduced, symmetric = symmetric,
                         bounds = any(isfinite, lohi) ? lohi : nothing,
                         slack_sign = slack_sign,
                         cond_tolerance = cond_tolerance,
                         sweep_limit = sweep_limit, tolerance = tolerance,
                         iteration_limit = iteration_limit, r = r,
                         final = final, alpha = alpha, kwargs...)

    # (result) Replace non-converged and out-of-bound values
    xv  = vec(permutedims(x))                          # row-major
    rep = vec(permutedims(replaced)) .| (xv .< lohi[:, 1] .- tolerance) .|
          (xv .> lohi[:, 2] .+ tolerance)
    replaced = permutedims(reshape(rep, p, m))
    symmetric && (replaced = replaced .| permutedims(replaced))
    if replace_value === nothing
        replaced .= false
    else
        x[replaced] .= Float64(replace_value)
    end
    TMPinvResult(full, model, x, replaced, sweeps)
end

function _tmpinv_instance(; S, M, b_row, b_col, b_val, i, j, zero_diagonal,
                          reduced, symmetric, bounds, slack_sign,
                          cond_tolerance, sweep_limit, tolerance, kwargs...)
    # (m), (p) Process the parameters, assert conformity, and get dimensions
    (all(isfinite, b_row) && all(isfinite, b_col)) ||
        throw(TMPinvError("b_row and b_col must not contain inf or NaN."))
    i, j = _whole(i, "i"), _whole(j, "j")
    m    = length(b_row) * i
    p    = length(b_col) * j
    if S !== nothing
        n_rows = length(b_row) + length(b_col)
        S isa AbstractMatrix{<:Real} ||
            throw(TMPinvError("S must be a numeric matrix."))
        size(S, 1) == n_rows ||
            throw(TMPinvError("S must have $n_rows rows."))
        (all(v -> v in (-1, 0, 1), S) &&
         maximum(vec(sum(abs, S; dims = 1)); init = 0) <= 1 &&
         maximum(vec(sum(abs, S; dims = 2)); init = 0) <= 1) ||
            throw(TMPinvError("S must be a zero-padded subset of ±I."))
        size(S, 2) == 0 && (S = nothing)               # as S = nothing
    end
    if M !== nothing
        b_val === nothing &&
            throw(TMPinvError("Both M and b_val must be defined."))
        M isa AbstractVector && (M = reshape(M, 1, :))
        M isa AbstractMatrix{<:Real} ||
            throw(TMPinvError("M must be a numeric matrix."))
        size(M, 2) == m * p ||
            throw(TMPinvError("M must have exactly $(m * p) columns."))
    end
    if b_val !== nothing
        M === nothing &&
            throw(TMPinvError("Both M and b_val must be defined."))
        b_val = _vector(b_val, "b_val")
        all(isfinite, b_val) ||
            throw(TMPinvError("b_val must not contain inf or NaN."))
        size(M, 1) == length(b_val) ||
            throw(TMPinvError("M and b_val must have the same number of " *
                              "rows: $(size(M, 1)) vs $(length(b_val))."))
    end
    fit(; kw...) = CLSP.clsp(; problem = "ap", cond_tolerance = cond_tolerance,
                             tolerance = tolerance, kw..., kwargs...)

    # perform full estimation and return the result
    if reduced === nothing
        model = fit(; b = vcat(b_row, b_col, something(b_val, Float64[])),
                    S = S, M = M, m = m, p = p, i = i, j = j,
                    zero_diagonal = zero_diagonal,
                    bounds = bounds === nothing ? nothing :
                             [(bounds[k, 1], bounds[k, 2])
                              for k in axes(bounds, 1)],
                    slack_sign = slack_sign === nothing ? S !== nothing :
                                 slack_sign)
        x   = copy(model.x)
        rep = fill(_failed(model), m, p)
        if symmetric
            m == p || throw(TMPinvError("symmetric = true requires a " *
                                        "square matrix (m == p)."))
            x = 0.5 .* (x .+ permutedims(x))
        end
        return true, model, x, rep, nothing
    end

    # perform reduced estimation by block sweeps and return the result
    (reduced isa Union{Tuple, AbstractVector} && length(reduced) == 2 &&
     all(v -> v isa Real && !(v isa Bool) && isfinite(v) && v >= 1 &&
              v == round(v), reduced)) ||
        throw(TMPinvError("reduced must be a pair of whole numbers (rows, " *
                          "columns), each ≥ 3."))
    any(v -> v < 3, reduced) &&
        throw(TMPinvError("Each reduced block must be at least (3, 3), " *
                          "i.e. 2×2 data blocks."))
    (i != 1 || j != 1) &&
        throw(TMPinvError("Grouped totals (i, j > 1) are not supported in " *
                          "the reduced model."))
    # the residual-sign refinement (r > 1) builds the slacks of a block from
    # the residuals of that block, which change between the block updates,
    # so that the sweeps do not minimize a common objective (a 4×4 table
    # with unit totals and a known unit diagonal, x ≥ 0, whose only solution
    # is the identity, gave 0.625 on the diagonal with reduced = (3, 3),
    # r = 2 and every block "optimal"); one block is the full model; an
    # invalid r is left to CLSP (CLSPError)
    r_ = get(kwargs, :r, 1)
    (r_ isa Real && !(r_ isa Bool) && isfinite(r_) && r_ > 1 &&
     (m > reduced[1] - 1 || p > reduced[2] - 1)) &&
        throw(TMPinvError("r > 1 (the residual-sign refinement) is not " *
                          "supported in the reduced model with more than " *
                          "one block; use r = 1 or the full model."))
    sweep_limit = _whole(sweep_limit, "sweep_limit")
    m_subset    = Int(min(reduced[1], typemax(Int32))) - 1
    p_subset    = Int(min(reduced[2], typemax(Int32))) - 1
    tol         = tolerance isa Real ? Float64(tolerance) : sqrt(eps(Float64))
    if zero_diagonal                                   # not processed by CLSP
        M_diag = zeros(min(m, p), m * p)
        for k in 1:min(m, p)
            M_diag[k, (k - 1) * p + k] = 1.0
        end
        M      = (M === nothing || isempty(M)) ? M_diag : vcat(M, M_diag)
        b_val  = vcat(something(b_val, Float64[]), zeros(min(m, p)))
    end
    # (cells), (vals) Cell and value of every model row, repeated cells kept
    # as separate rows; (X_true) their mean, used only as a start
    cells = Int[]
    vals  = Float64[]
    if M !== nothing
        near0 = abs.(M)       .<= 1e-8                 # numpy's isclose()
        near1 = abs.(M .- 1) .<= 1e-8 + 1e-5
        (all(near0 .| near1) && all(vec(sum(near1; dims = 2)) .== 1)) ||
            throw(TMPinvError("M must consist of rows of the identity " *
                              "matrix in the reduced model."))
        cells = [findfirst(near1[k, :]) for k in axes(M, 1)]
        vals  = collect(Float64, b_val)
    end
    n_obs  = [count(==(k), cells) for k in 1:(m * p)]
    s_obs  = [sum(vals[cells .== k]; init = 0.0) for k in 1:(m * p)]
    X_true = permutedims(reshape([n_obs[k] > 0 ? s_obs[k] / n_obs[k] : NaN
                                  for k in 1:(m * p)], p, m))
    r_obs  = (cells .- 1) .÷ p .+ 1
    c_obs  = (cells .- 1) .% p .+ 1
    S !== nothing && !isempty(S) &&
        @warn "User-provided S is ignored in the reduced model."

    # (x_lb), (x_ub) Bounds on the cells
    x_lb = bounds === nothing ? fill(-Inf, m, p) :
           permutedims(reshape(bounds[:, 1], p, m))
    x_ub = bounds === nothing ? fill( Inf, m, p) :
           permutedims(reshape(bounds[:, 2], p, m))

    # (x) Start: min-norm fit of the totals, known values, bounds
    shift = (sum(b_col) - sum(b_row)) / (m + p)        # LS shift of totals
    x     = ((b_row .+ shift) ./ p) .+ permutedims((b_col .- shift) ./ m) .-
            (sum(b_row) + m * shift) / (m * p)
    x     = [isnan(X_true[a, c]) ? x[a, c] : X_true[a, c]
             for a in 1:m, c in 1:p]
    x     = clamp.(x, x_lb, x_ub)
    blocks = [(rs, min(rs + m_subset - 1, m), cs, min(cs + p_subset - 1, p))
              for rs in 1:m_subset:m for cs in 1:p_subset:p]

    # (x) Block-coordinate (Gauss–Seidel) sweeps on the full problem
    models    = CLSPModel[]
    rep       = fill(false, m, p)
    converged = false
    n_sweep   = 0
    change    = Inf
    for outer n_sweep in 1:sweep_limit
        x_prev = copy(x)
        models = CLSPModel[]
        for (r1, r2, c1, c2) in blocks
            rs, cs = r1:r2, c1:c2
            x_rest = copy(x)                           # other blocks
            x_rest[rs, cs] .= 0.0
            b_subset = vcat((b_row .- vec(sum(x_rest; dims = 2)))[rs],
                            (b_col .- vec(sum(x_rest; dims = 1)))[cs])
            M_subset = nothing
            B_subset = bounds === nothing ? nothing :
                       [(bounds[(a - 1) * p + c, 1], bounds[(a - 1) * p + c, 2])
                        for a in rs for c in cs]
            if M !== nothing
                in_block = (r_obs .∈ Ref(rs)) .& (c_obs .∈ Ref(cs))
                if any(in_block)                       # the original rows
                    loc      = ((r_obs .- r1) .* length(cs) .+
                                (c_obs .- c1) .+ 1)[in_block]
                    b_subset = vcat(b_subset, vals[in_block])
                    M_subset = Matrix{Float64}(I, length(rs) * length(cs),
                                               length(rs) * length(cs))[loc, :]
                end
            end
            tmp = fit(; b = b_subset, M = M_subset, m = length(rs),
                      p = length(cs), i = i, j = j, zero_diagonal = false,
                      bounds = B_subset)
            push!(models, tmp)
            x[rs, cs]   .= tmp.x
            rep[rs, cs] .= _failed(tmp)
        end
        change = maximum(abs.(x .- x_prev))
        # relative to the table (1 if it is 0): with max(1, max|x|), a table
        # in units of 1e-9 stopped after one sweep
        x_max  = maximum(abs, x)
        if change < tol * (x_max > 0 ? x_max : 1.0)
            converged = true
            break
        end
    end
    converged ||
        @warn "Reduced model: the block sweeps did not converge in " *
              "$n_sweep sweeps (max change $(@sprintf("%.3e", change))); " *
              "increase sweep_limit."
    if symmetric
        m == p || throw(TMPinvError("symmetric = true requires a square " *
                                    "matrix (m == p)."))
        x = 0.5 .* (x .+ permutedims(x))
    end
    false, models, x, rep, n_sweep
end

end # module TMPinv
