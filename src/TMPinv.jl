"""
    TMPinv

Tabular Matrix Problems via Pseudoinverse Estimation (TMPinv): a two-step
estimator for tables X (m × p) with known row and column totals, known
cells, bounds and an optional zero diagonal or symmetry, based on the CLSP
estimator (CLSPModels.jl). The full model is one AP (TM) fit of CLSP; the reduced
model is estimated by block-coordinate (Gauss–Seidel) sweeps over blocks of
the table. The totals and known cells are least-squares rows; the bounds on
the cells are enforced exactly.

A Julia port of rtmpinv 3.1.0 (the methodology of pytmpinv 5.1.0) on
CLSPModels.jl 1.0.0. Exported: [`tmpinv`](@ref) (the estimator),
[`TMPinvResult`](@ref) (its result, with
[`summary(::TMPinvResult, ::Any)`](@ref)) and [`TMPinvError`](@ref) (its
input errors, with the list of messages and warnings).
"""
module TMPinv

using LinearAlgebra
using Printf
import CLSPModels
import CLSPModels: CLSPModel

export TMPinvError, TMPinvResult, tmpinv

"""
    TMPinvError(message = "An error occurred in TMPinv"; code = nothing)

Exception type of the input errors of [`tmpinv`](@ref) and of
`summary(result, i)` (pytmpinv: `TMPinvInputError`, rtmpinv: the condition
class `tmpinvError`).

A `TMPinvError` has the fields `message` (a `String`) and `code` (`nothing`
unless an error code is given, else an `Int` or a `String`); `showerror`
prints `TMPinvError: <message>`, followed by ` [Code: <code>]` if a code is
given. It can be caught selectively, e.g.
`try … catch e; e isa TMPinvError || rethrow(); … end`.

Invalid keywords passed on to the CLSP estimator (e.g. `alpha`, `solver` or
`tolerance`) throw a `CLSPError` of CLSPModels.jl instead (see `CLSPModels.CLSPError`).
Numerical steps that do not reach their target issue warnings (`@warn` log
records, the counterpart of Python's `RuntimeWarning` and of R's warnings)
and still return a result; the outcome is recorded in `model.status` of the
CLSP fit(s) in `result.model` and, in the reduced model, in
`result.converged` and `result.check`. The warnings can be silenced with
`Logging.with_logger(f, Logging.NullLogger())` or collected with
`Test.collect_test_logs(f)`.

# Messages and warnings

Each item gives the exception type (or "Warning") and the message, with
… for a value inserted into it, then its cause and remedy.

## Errors of the data

- *TMPinvError*: `i must be a positive whole number.` /
  `j must be a positive whole number.` — `i` or `j` is fractional (e.g.
  1.9), ≤ 0, `NaN`, infinite, a `Bool`, a string or not a single number; it
  is not truncated.
- *TMPinvError*: `Both b_row and b_col must be provided.` /
  `Minimum length for b_row and b_col is 2.` /
  `b_row and b_col must not contain inf or NaN.` — Missing, too short or
  non-finite totals.
- *TMPinvError*: `b_row must be real, not complex.` /
  `b_row must be a numeric vector.` / `S must be a numeric matrix.` /
  `M must be a numeric matrix.` — Complex or non-numeric data (likewise
  `b_col` and `b_val` for the first two messages), e.g. a vector with a
  vector or a `Bool` among its entries (`Any[1, [2, 3]]`), a function as
  `S` or an array of more than two dimensions as `M`. A vector `M` is one
  row.
- *TMPinvError*: `b_row must be a vector (or a matrix of one row or column),
  got shape (…).` — Totals of more than one dimension (likewise `b_col` and
  `b_val`), e.g. `zeros(2, 2, 2)` or a 2 × 2 matrix. A vector or a matrix
  of one row or column is accepted.
- *TMPinvError*: `i and j are too large: the table would have more than
  2147483647 cells.` — The m·p columns of the model exceed typemax(Int32)
  (e.g. `i = 1e300`); a smaller table can still exceed the memory (see the
  limitations of [`tmpinv`](@ref)).
- *TMPinvError*: `Bounds length … does not match number of variables ….` /
  `bounds must be nothing, a (low, high) pair, or a sequence of (low, high)
  pairs.` / `bounds must satisfy low ≤ high.` /
  `bounds must be real, not complex.` — Malformed `bounds`: the number of
  pairs must be 1 or m·p (an empty vector or a 0 × 2 matrix gives "Bounds
  length 0") and each pair must have 2 numeric (or `nothing`) sides;
  low = `Inf` and high = `-Inf` are invalid. A complex side (also in a
  tuple, a vector or a matrix) gives the last message (in rtmpinv 3.0.1,
  one of the others, e.g. a length mismatch for `list(0, 2+7i)`).
- *TMPinvError*: `zero_diagonal must be true, false or "exact".` /
  `zero_diagonal = "exact" requires bounds that admit 0 on the diagonal.` —
  Invalid `zero_diagonal` (a string other than `"exact"`, `missing`, a
  vector or a number other than 0 and 1), or bounds of a diagonal cell that
  exclude 0.
- *TMPinvError*: `symmetric must be true or false.` /
  `symmetric = true requires a square matrix (m == p).` — A flag other than
  `true`, `false`, 0 and 1 (e.g. the string `"no"`), or `symmetric = true`
  for a non-square table (in the reduced model, checked after the sweeps).
- *TMPinvError*: `replace_value must be nothing, NaN or a number.` — A
  string, a vector or a `Bool` as `replace_value`.
- *TMPinvError*: `S must have … rows.` /
  `S must be a zero-padded subset of ±I.` — `S` must have one row per total
  (`length(b_row)` + `length(b_col)`) and entries in {0, ±1}, with at most
  one nonzero per row and column. An `S` without columns (e.g.
  `zeros(m + p, 0)`) is `S = nothing`.
- *TMPinvError*: `Both M and b_val must be defined.` /
  `M must have exactly … columns.` / `b_val must not contain inf or NaN.` /
  `M and b_val must have the same number of rows: … vs ….` — Inconsistent
  known values: `M` (with m·p columns) and `b_val` (one finite value per
  row of `M`) must be given together.

## Errors of the reduced model and of `summary`

- *TMPinvError*: `reduced must be a pair of whole numbers (rows, columns),
  each ≥ 3.` / `Each reduced block must be at least (3, 3), i.e. 2×2 data
  blocks.` / `Grouped totals (i, j > 1) are not supported in the reduced
  model.` / `r > 1 (the residual-sign refinement) is not supported in the
  reduced model with more than one block; use r = 1 or the full model.` /
  `M must consist of rows of the identity matrix in the reduced model.` /
  `sweep_limit must be a positive whole number.` — Unsupported
  reduced-model inputs: `reduced` must be a tuple or vector of two whole
  numbers (fractional, complex, `Bool`, string, infinite and `NaN` values
  are rejected, not truncated), `M` must select cells and `r` > 1 is
  supported with one block only. `sweep_limit` is checked in the reduced
  model only (it is ignored in the full model); values of `reduced` and
  `sweep_limit` above typemax(Int32) are used as typemax(Int32).
- *TMPinvError*: `Reduced model: please supply the block index using i=#.` /
  `i must be in 1..… for reduced model.` — `summary(result)` of a reduced
  model without a block index, or with an index that is not a single whole
  number in range (e.g. 1.5, `true`, `"1"`, `[1]` or `1 + 0im`).

## Errors of CLSP and of the keywords passed to it

- *CLSPError*: `alpha must be a single value in [0, 1]; selection by NRMSE
  was removed in 5.0.0 — use cv_alpha().` /
  `alpha must be a single value in [0, 1], got ….` — A vector or tuple of
  α, or an α that is `NaN`, infinite or outside [0, 1]; choose α with
  `CLSPModels.cv_alpha(result.model)`.
- *CLSPError*: `solver must be nothing or the name of a solver (a string).`
  / `tolerance must be a finite positive number.` /
  `cond_tolerance must be nothing or a finite number in [0, 1).` — A
  `solver` that is not one string (e.g. `["OSQP", "CLARABEL"]`), or an
  invalid `tolerance` or `cond_tolerance`, also in the reduced model;
  `tolerance = nothing` is the default.
- *CLSPError*: `The matrix A and vector b must have the same number of rows:
  A has …, but b has ….` — A constraint matrix `C` passed in `kwargs...`,
  which CLSP adds to the rows of the table (as in rtmpinv); omit it and
  give known values as `M` and `b_val`. The keywords `b`, `m` and `p` are
  ignored.
- *ArgumentError*: `keyword argument problem is set by tmpinv() (problem =
  "ap") and cannot be passed.` — `problem` in `kwargs...`; `tmpinv()`
  always fits an AP (TM) problem (rtmpinv and pytmpinv throw an error for
  the argument passed twice).

## Warnings

- *Warning*: `User-provided S is ignored in the reduced model.` — `S`
  together with `reduced`.
- *Warning*: `Reduced model: the block sweeps did not converge in … sweeps
  (largest change of a cell … times its tolerance…); increase
  sweep_limit.` — The last table is returned (`result.converged` =
  `false`); it may not reproduce the totals. While the sweeps contract
  slowly, the parenthesis adds
  `; times q/(1 - q) = … of a slow contraction, …`. Increase `sweep_limit`
  or use larger blocks.
- *Warning*: `Reduced model: after … sweeps, a total or known value of the
  table is unmet by … times its tolerance, although the row and column
  totals agree (known values or bounds that conflict with the totals, or
  sweeps that stopped far from the fit); compare with the full model.` —
  Known values or bounds that conflict with the totals, or sweeps that
  stopped far from the fit (`result.check`). Compare with the full model
  (`reduced = nothing`), whose least-squares fit shows whether the data
  conflict.
- *Warning*: `Bounded least-squares active set did not converge (…); using
  Clarabel BVLS` — The result is a verified bounded least-squares solution
  (`status["step1"]` = *"bvls fallback"*); usually nothing to do.
- *Warning*: `Bounded least-squares active set did not converge (…;
  Clarabel BVLS: …); the last feasible estimate is kept` — Not a verified
  least-squares solution: the cells of this (block) model are set to
  `replace_value`. Try `scale = true`, a larger `iteration_limit` or a
  larger `rcond`.
- *Warning*: `Step 2 failed (…); falling back to zhat` — The Step 1
  estimate (a bounded least-squares solution) is returned; try
  `scale = true` or the other solver (`solver = "CLARABEL"`). A solver
  option that Clarabel does not know (passed in `kwargs...`) also leads
  here; OSQP ignores unknown options.
- *Warning*: `the rows of a connected block of A differ in scale by a factor
  of … (> …): its small rows are met only to the rounding of its large
  ones, and their fit may be inaccurate` — A (block) fit whose totals and
  known values differ in scale by more than 10¹², the supported range of
  CLSPModels.jl (e.g. cells of 10¹⁶ next to cells of 1); its small rows may be
  met only approximately.

# See also

[`tmpinv`](@ref), [`TMPinvResult`](@ref), `CLSPModels.CLSPError`.

# Examples
```julia
using TMPinv
e = try
    tmpinv(b_row = [1, 2], b_col = [3])        # one column total
catch err
    err
end
e isa TMPinvError                              # true
e.message                                      # "Minimum length for …"
e.code === nothing                             # true
```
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

Result of [`tmpinv`](@ref) (pytmpinv: `TMPinvResult`; rtmpinv: a list of
class `"tmpinv"`). An immutable struct; its fields are read as
`result.x`, `result.model` etc.

# Fields
- `full::Bool`: `true` for the full model, `false` for the reduced model.
- `model::Union{CLSPModel, Vector{CLSPModel}}`: the CLSP fit (`CLSPModel`)
  of the full model, or the vector of block fits of the last sweep of the
  reduced model, row-block by row-block. Each fit holds the CLSP results
  (`status`, `rho`, `residual`, `zhat`, `zhat0`, `rank`, `fixed`, the
  condition numbers, the goodness-of-fit statistics) and its own estimate
  `model.x` before the symmetrization and the replacement; it can be passed
  to `CLSPModels.corr`, `CLSPModels.ttest` and `CLSPModels.cv_alpha`.
- `x::Matrix{Float64}`: the estimated m × p table, symmetrized if
  `symmetric = true` and with `replace_value` in the replaced cells. The
  cells of `M` and `bounds` refer to `vec(permutedims(result.x))` (row by
  row).
- `replaced::Matrix{Bool}`: the m × p mask of the cells set to
  `replace_value` (all `false` if none or if `replace_value = nothing`): the
  cells of a (full or block) fit whose bounded Step 1 did not converge (in
  the reduced model, all cells of such a block of the last sweep) and the
  cells outside their bounds by more than `tolerance` after the
  symmetrization, with their mirror cells.
- `sweeps::Union{Nothing, Int}`: the number of block sweeps of the reduced
  model (`nothing` in the full model).
- `converged::Union{Nothing, Bool}`: reduced model: `true` if the sweeps
  settled (their stopping rule was met within `sweep_limit` sweeps), every
  block fit of the last sweep converged and no cell was replaced
  (`replaced`); `nothing` in the full model. The totals and the known
  values are not part of it (see `check`): an inconsistent table also
  converges.
- `check::Union{Nothing, NamedTuple}`: reduced model: the named tuple
  `(change, residual)` of two `Float64`s, the stopping criterion of the last
  sweep (the largest change of a cell in units of its tolerance, times
  q/(1 − q) of a slow contraction; ≤ 1: settled) and the largest residual
  of a total or known value of `x` in units of its tolerance (≤ 1: met;
  `NaN` if a cell was replaced). It describes the returned table, after the
  symmetrization and `replace_value`; `nothing` in the full model.

# Methods
- `display(result)` (`show` with `MIME"text/plain"`): the type of the
  model (with the numbers of blocks and sweeps of a reduced model), `x`,
  the number of replaced cells (if any) and the distinct statuses `step1`
  and `final` of the CLSP fit(s).
- `show(io, result)`: the compact form `TMPinvResult(full, m × p)` (or
  `reduced`).
- `summary(result, i = nothing)`: the summary of the CLSP fit of the full
  model or of block `i` of a reduced model (a `CLSPModels.CLSPSummary`).

# See also

[`tmpinv`](@ref), [`summary(::TMPinvResult, ::Any)`](@ref),
[`TMPinvError`](@ref), `CLSPModels.CLSPModel`.

# Examples
```julia
using TMPinv
result = tmpinv(b_row = [4, 5, 6, 5], b_col = [5, 5, 5, 5],
                bounds = (0, nothing), reduced = (3, 3))
result.full, result.sweeps, result.converged   # (false, 1, true)
result.check.residual <= 1                     # totals met
size(result.x), count(result.replaced)         # ((4, 4), 0)
length(result.model)                           # 4 block fits
```
"""
struct TMPinvResult
    full::Bool
    model::Union{CLSPModel, Vector{CLSPModel}}
    x::Matrix{Float64}
    replaced::Matrix{Bool}
    sweeps::Union{Nothing, Int}
    converged::Union{Nothing, Bool}
    check::Union{Nothing, NamedTuple{(:change, :residual),
                                     Tuple{Float64, Float64}}}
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

Return the summary of the underlying CLSP fit (see `CLSPModels.summarize`): of
the full model, or of block `i` of a reduced model.

# Arguments
- `result` (*TMPinvResult*): a result of [`tmpinv`](@ref).
- `i` (*Integer* or `nothing`, default = `nothing`): the (1-based) index of
  a block in `result.model` (row-block by row-block), required in the
  reduced model: a single whole number in `1:length(result.model)` of an
  integer type; `nothing`, `Bool`s, floating-point numbers (also 1.0),
  strings, vectors and complex numbers throw a `TMPinvError`. In the full
  model, `i` is ignored.

# Returns

A `CLSPModels.CLSPSummary`, whose display gives the configuration of the
estimator, the numerical stability (condition numbers, rank) and the
goodness of fit of the CLSP fit, and whose statistics can be indexed by
name (e.g. `summary(result, 1)["nrmse"]`).

# Errors
- `TMPinvError("Reduced model: please supply the block index using i=#.")`
  in the reduced model without `i`;
- `TMPinvError("i must be in 1..n for reduced model.")` (n: the number of
  blocks) for an invalid `i`.

# See also

[`tmpinv`](@ref), [`TMPinvResult`](@ref), `CLSPModels.summarize`.

# Examples
```julia
using TMPinv
# full model: the summary of the single CLSP fit
result = tmpinv(b_row = [4, 5, 6], b_col = [3, 6, 6], bounds = (0, nothing))
summary(result)
# reduced model: 4 blocks of at most 2 × 2 cells, the summary of block 1
result = tmpinv(b_row = [4, 5, 6, 5], b_col = [5, 5, 5, 5],
                bounds = (0, nothing), reduced = (3, 3))
length(result.model)                           # 4
summary(result, 1)
summary(result, 1)["nrmse"]
```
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
# a scalar, finite, positive whole number as an Int (a Float64 above
# typemax(Int32), e.g. 1e300, which the callers reject or cap)
function _whole(x, name)
    (x isa Real && !(x isa Bool) && isfinite(x) && x >= 1 && x == round(x)) ||
        throw(TMPinvError("$name must be a positive whole number."))
    x <= typemax(Int32) ? Int(x) : Float64(x)
end

# a real vector (a vector or a matrix of one row or column)
function _vector(x, name)
    x isa Union{AbstractArray{<:Complex}, Complex} &&
        throw(TMPinvError("$name must be real, not complex."))
    x isa Real && !(x isa Bool) && return [Float64(x)]
    # a 2 × 2 × 2 array was a "numeric vector" error, not one of its shape
    if x isa AbstractArray && ndims(x) >= 2
        (ndims(x) == 2 && min(size(x)...) <= 1) ||
            throw(TMPinvError("$name must be a vector (or a matrix of one " *
                              "row or column), got shape $(size(x))."))
        x = vec(x)
    end
    (x isa AbstractVector && all(v -> v isa Real && !(v isa Bool), x)) ||
        throw(TMPinvError("$name must be a numeric vector."))
    Vector{Float64}(x)
end

# bounds as an (n_cells × 2) matrix of (low, high) in row-major cell order,
# -Inf/Inf for an unbounded side (nothing, NaN or ±Inf); low = Inf or
# high = -Inf is rejected like low > high
function _bounds(bounds, n_cells::Int)
    msg  = "bounds must be nothing, a (low, high) pair, or a sequence of " *
           "(low, high) pairs."
    # a complex side, also in a vector or a matrix, threw one of the
    # messages above or below (e.g. [0, 2+7im] a malformed pair)
    cplx(v) = v isa Complex ||
              (v isa Union{AbstractArray, Tuple} && any(cplx, v))
    cplx(bounds) && throw(TMPinvError("bounds must be real, not complex."))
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

# a fit whose bounded Step 1 kept the last feasible point (not verified)
_failed(model::CLSPModel) = startswith(model.status["step1"], "not converged")

# replacements of internal functions by the tests (fault injection, as the
# mocked bindings of the rtmpinv tests): _fn(:name, f) is f unless the tests
# have set _MOCKS[:name] (:clsp, the fit of the full model and of a block)
const _MOCKS = Dict{Symbol, Any}()
_fn(name::Symbol, f) = isempty(_MOCKS) ? f : get(_MOCKS, name, f)

# ‖v‖₂, scaled by max|v| (sqrt(sum(v .^ 2)) overflowed to Inf for entries
# above 1.3e154 and underflowed to 0 below 1e-154); 0 for an empty or
# all-zero v
function _norm(v)
    s = maximum(abs, v; init = 0.0)
    s > 0 ? s * sqrt(sum(abs2, v ./ s)) : 0.0
end

# the entries of the m × p matrix x at the row-major cells `cells`
_at(x::AbstractMatrix, cells) =
    [x[div(k - 1, size(x, 2)) + 1, rem(k - 1, size(x, 2)) + 1] for k in cells]

# the terms |b_k| + Σ|x_ij| of the row totals, the column totals and the
# known values (row-major cells `cells`, values `vals`) of x
function _terms(x, b_row, b_col, cells, vals)
    a = abs.(x)
    (row = abs.(b_row) .+ vec(sum(a; dims = 2)),
     col = abs.(b_col) .+ vec(sum(a; dims = 1)),
     val = abs.(vals) .+ _at(a, cells))
end

# the residuals of the row totals, the column totals and the known values
# of x
_residuals(x, b_row, b_col, cells, vals) =
    vcat(vec(sum(x; dims = 2)) .- b_row, vec(sum(x; dims = 1)) .- b_col,
         _at(x, cells) .- vals)

# the scale of each cell for the stopping rule of the sweeps:
# max(|x_ij|, the smallest terms of its row, column and known values). A
# cell enters its row, its column and its known values; a change within
# tolerance of the smallest of them meets each of them to its own scale (a
# cell of 1e-3 in a row of 1 is held to 1, a cell of 1 in a row of 1 next
# to a row of 1e8 is held to 1, not to 1e8). Cells that tend to 0 keep the
# scale of their row or column.
function _scale(x, b_row, b_col, cells, vals)
    m, p = size(x)
    tm   = _terms(x, b_row, b_col, cells, vals)
    s    = min.(tm.row, permutedims(tm.col))
    if !isempty(cells)                                 # repeated: smallest
        s_val = fill(Inf, m * p)
        for (k, c) in enumerate(cells)
            s_val[c] = min(s_val[c], tm.val[k])
        end
        s = min.(s, permutedims(reshape(s_val, p, m)))
    end
    max.(abs.(x), s)
end

# the rounding floor 30·eps·max(‖b‖₂, max|x|) of the sweeps. The block fits
# round the totals minus the other blocks and their own rows at the scale
# of the largest of them, and the rounding error of a cell of 1e8 reaches
# the small cells of its rows and columns through the next block fits;
# 30·eps·f is the floor of the row check of CLSP. It scales with the units
# (a table in units of 1e-9 does not stop after one sweep), and is 0 for an
# all-zero table.
_floor(x, f_b) = 30 * eps(Float64) * max(f_b, maximum(abs, x; init = 0.0))

# max d_k / (t_k + fl), the largest change or residual d in units of its
# tolerance t + fl (0 for none, Inf for a nonzero d with a zero tolerance)
function _ratio(d, t, fl)
    r = map(d, t) do d_k, t_k
        tol = t_k + fl
        (!isnan(tol) && tol > 0) ? d_k / tol :
                                   ((!isnan(d_k) && d_k > 0) ? Inf : 0.0)
    end
    max(maximum(r; init = 0.0), 0.0)
end

# the factor q by which the last three steps of the sweeps (a vector of
# matrices) contract, or NaN if they do not contract steadily. Each step is
# measured by the root mean square of its cells in units of their
# tolerances t (of the last sweep, so that a cell that tends to 0 does not
# shrink its own unit); q is steady if 0.5 ≤ q < 1 and the two ratios
# differ by at most 0.25·(1 − q), which bounds the error of q/(1 − q) by
# about a quarter.
function _contraction(steps, t)
    length(steps) < 3 && return NaN
    ok = .!isnan.(t) .& (t .> 0)
    c  = [sqrt(sum(abs2, ifelse.(ok, d ./ ifelse.(ok, t, 1.0), 0.0)) /
               length(d)) for d in steps]
    (any(isnan, c) || c[1] <= 0 || c[2] <= 0) && return NaN
    q   = c[3] / c[2]
    q_1 = c[2] / c[1]
    (0.5 <= q && q < 1 && abs(q - q_1) <= 0.25 * (1 - q)) ? q : NaN
end

# the largest residual of a total or known value of x in units of its
# tolerance (≤ 1: met; NaN for a cell of NaN) and whether the row and
# column totals agree. The tolerance of an equation is sqrt(tol)·(its
# terms), as the row check of CLSP, plus 4 times the tolerances of the
# stopping rule of its cells, 4·Σ(tol·s_ij + floor): a settled cell lies
# within about one of them of the fit, or within q/(1 − q) ≤ 4 of them if
# its own contraction q ≤ 0.8 is slower than the one measured (with
# sqrt(tol)·(terms) + floor alone, a zero row of cells ≥ 0, whose terms are
# about 0, gave a false warning on 6 of 20 consistent tables; with 1·Σ, the
# largest ratio on 401 settled consistent tables was 1.6). The totals agree
# if their sums differ by at most the smallest tolerance of a total: the
# least-squares fit then misses no total by more than that difference (if
# the bounds and known values admit a table that meets all totals but one).
function _check(x, b_row, b_col, cells, vals, tol, f_b)
    tm    = _terms(x, b_row, b_col, cells, vals)
    t_x   = 4 .* (tol .* _scale(x, b_row, b_col, cells, vals) .+
                  _floor(x, f_b))
    tol_k = vcat(sqrt(tol) .* tm.row .+ vec(sum(t_x; dims = 2)),
                 sqrt(tol) .* tm.col .+ vec(sum(t_x; dims = 1)),
                 sqrt(tol) .* tm.val .+ _at(t_x, cells))
    e     = abs.(_residuals(x, b_row, b_col, cells, vals))
    n_t   = length(b_row) + length(b_col)
    agree = abs(sum(b_row) - sum(b_col)) <= minimum(tol_k[1:n_t])
    (residual = any(isnan, e) ? NaN : _ratio(e, tol_k, 0.0), agree = agree)
end

"""
    tmpinv(; S = nothing, M = nothing, b_row, b_col, b_val = nothing, i = 1,
           j = 1, zero_diagonal = false, reduced = nothing, symmetric = false,
           bounds = nothing, replace_value = NaN, tolerance = √eps,
           iteration_limit = 50, r = 1, final = nothing, alpha = nothing,
           cond_tolerance = nothing, slack_sign = nothing, sweep_limit = 100,
           kwargs...)

Estimate a table X (m × p) from its row and column totals, known cells and
bounds. `tmpinv()` normalizes `bounds`, builds the AP (TM) problem of CLSP
(the full model, or the block fits of the sweeps of a reduced model),
symmetrizes the estimate if requested and applies `replace_value`.

The totals and the known cells are least-squares rows: they are reproduced
only if they are consistent with each other and with the bounds. Only the
`bounds` (and the signs of the slacks of `S`) are enforced exactly. See
[How TMPinv Works](https://github.com/econcz/TMPinv.jl#how-tmpinv-works).

# TMPinv Keywords
- `S` (*AbstractMatrix* with `length(b_row)` + `length(b_col)` rows,
  optional): A diagonal sign slack (surplus) matrix with entries in
  *{0, ±1}* (a zero-padded subset of ±I; zero columns may be omitted).
  Its first `length(b_row)` rows refer to the row totals, the remaining
  `length(b_col)` rows to the column totals. The conditions are imposed
  through slacks y ≥ 0 (`slack_sign`, `true` by default when `S` is
  supplied): a total with S\\_kk = ±1 is free on its feasible side and
  remains a least-squares row on its infeasible side. In the reduced model,
  `S` is ignored (with a warning). The entries mean:
  - *0*: equality (== `b_row` or `b_col`);
  - *1*: a lower-than-or-equal (≤) condition;
  - *−1*: a greater-than-or-equal (≥) condition.
- `M` (*AbstractMatrix* of size *k × (m·p)*, optional): A model matrix,
  typically with entries in *{0, 1}* (the full model accepts any real
  entries). Each row defines a linear restriction on the table stored row
  by row (cell (r, c) is column (r − 1)·p + c), with its right-hand side in
  `b_val`. It encodes known cell values, which are least-squares rows like
  the totals. In the reduced model, `M` must consist of rows of an identity
  matrix (known cells; a cell may repeat).
- `b_row` (*AbstractVector*): Right-hand side vector of row totals (of row
  groups if `i` > 1). Both `b_row` and `b_col` must be provided, with at
  least 2 finite entries each.
- `b_col` (*AbstractVector*): Right-hand side vector of column totals (of
  column groups if `j` > 1). A vector or a matrix of one row or column is
  accepted (likewise for `b_row` and `b_val`).
- `b_val` (*AbstractVector* of length *k*): Right-hand side vector of the
  known cell values (finite).
- `i` (*Integer*, default = *1*): Number of rows in a row group: each entry
  of `b_row` is the sum of `i` consecutive rows, and the table has
  m = `length(b_row)`·`i` rows. Not supported in the reduced model.
- `j` (*Integer*, default = *1*): Number of columns in a column group: each
  entry of `b_col` is the sum of `j` consecutive columns, and the table has
  p = `length(b_col)`·`j` columns. Not supported in the reduced model.
- `zero_diagonal` (*Bool* or `"exact"`, default = `false`): `true` adds the
  soft model rows x\\_kk = 0 for the diagonal cells (least-squares rows,
  traded off against the totals in an inconsistent system). `"exact"` sets
  the bounds of the diagonal cells to (0, 0), which makes them exactly
  zero; their bounds in `bounds` must admit 0.
- `reduced` (a pair of *Integer*s, optional): Dimensions of the reduced
  problem. If given, the table is estimated by block-coordinate sweeps over
  contiguous blocks of the table; e.g. `reduced = (6, 6)` gives *5×5* data
  blocks (edge blocks may be smaller). Each dimension must be at least 3.
  See [Reduced
  Models](https://github.com/econcz/TMPinv.jl#reduced-block-wise-models).
- `sweep_limit` (*Integer*, default = *100*): Maximum number of block sweeps
  in the reduced model (ignored in the full model). The sweeps stop when
  the change of every cell is at most `tolerance` times its own scale (the
  larger of |x\\_ij| and the terms |b\\_k| + Σ|x| of its smallest row,
  column or known value) plus a rounding floor 30·eps·max(‖b‖₂, max |x|),
  times q/(1 − q) while they contract slowly by a factor q (0.5 ≤ q < 1;
  such a contraction is extrapolated). If this is not reached within
  `sweep_limit` sweeps, a warning is issued and the last table is returned
  (`result.converged` = `false`). The number of sweeps performed is
  `result.sweeps`. In the reduced model, it must be a positive whole number
  (otherwise a `TMPinvError`); values above typemax(Int32) are used as
  typemax(Int32). See [Reduced
  Models](https://github.com/econcz/TMPinv.jl#reduced-block-wise-models).
- `symmetric` (*Bool*, default = `false`): If `true`, the estimate is
  symmetrized as x = 0.5·(x + permutedims(x)), which requires m = p. This
  applies to `result.x` only (after the sweeps in the reduced model). For
  symmetry of `result.model`, add symmetry rows to `M` in a full-model
  solve instead.
- `bounds` (`nothing`, a pair `(low, high)`, a vector of pairs or an
  *(m·p) × 2* matrix, default = `nothing`): Bounds on the cell values. A
  single pair, e.g. `(0, nothing)`, applies to all m·p cells; a vector of
  one or m·p pairs (row-major) or a matrix with m·p rows gives one pair per
  cell. `nothing`, `NaN`, −`Inf` (low) and `Inf` (high) denote an unbounded
  side and low = high fixes a cell; low ≤ high is required (complex values
  throw a `TMPinvError`). The bounds are enforced exactly by CLSP (see
  [Bounds](https://github.com/econcz/TMPinv.jl#bounds)); in the reduced
  model, they are mapped to the blocks.
- `replace_value` (*Real*, `NaN` or `nothing`, default = `NaN`):
  Replacement value for 1) the cells of a full or block model whose bounded
  first step did not converge (`model.status["step1"]` starting with
  *"not converged"*); 2) the cells that violate their bounds by more than
  `tolerance` after the symmetrization. With `symmetric = true`, the mirror
  cells are replaced as well, so that the table stays symmetric. The
  replaced cells are marked in `result.replaced`; `nothing` replaces no
  cell. See
  [`replace_value`](https://github.com/econcz/TMPinv.jl#replace_value).
- `tolerance` (*Real*, default = `sqrt(eps(Float64))`): Tolerance passed to
  CLSP (the bound and KKT tolerances of the bounded first step, the
  convergence of the refinement for `r` > 1 and the bound tolerance of the
  second-step verification, sqrt(`tolerance`)·s\\_u with
  s\\_u = ‖zhat‖\\_∞, else ‖zhat0‖\\_∞). It is also the tolerance of the
  bound check of `replace_value` and of the stopping rule and the check of
  the sweeps of the reduced model.
- `iteration_limit` (*Integer*, default = *50*): Limit of CLSP on the passes
  of the bounded first step (after which the Clarabel fallback is used) and
  on the iterations of the refinement loop (`r` > 1).
- `slack_sign` (*Bool* or `nothing`, default = `nothing`): If `true`, the
  slacks of `S` must be ≥ 0; `nothing` means `true` if `S` is supplied and
  `false` otherwise. Ignored in the reduced model.
- `cond_tolerance` (*Real* or `nothing`, default = `nothing`): Relative
  singular-value cutoff of the condition numbers (an internal cutoff of
  `1e-14` if `nothing`); it does not affect the estimate, which uses
  `rcond`.

# CLSP Keywords

The following keywords are passed to `CLSPModels.clsp` (to every block fit in the
reduced model); see the CLSPModels.jl documentation for the details.
- `r` (*Integer*, default = *1*): Number of refinement iterations of the
  pseudoinverse-based estimator (used only with model rows `M`). For
  `r` > 1, the misfit of the model rows is moved into residual slacks,
  which changes the estimator. In the reduced model with more than one
  block, only `r` = 1 is supported (a `TMPinvError` otherwise).
- `final` (*Bool* or `nothing`, default = `nothing` (`true`)): If `true`,
  Step 2 (the convex correction) is solved; if `false`, `x` is the Step 1
  estimate.
- `alpha` (*Real* or `nothing`, default = `nothing` (*1*)): Regularization
  parameter (weight) of Step 2, a single value in [0, 1]. A vector or tuple
  of candidates, `NaN`, `Inf` and values outside [0, 1] throw a `CLSPError`
  (the selection of α by NRMSE was removed in pyclsp 5.0.0; use
  `CLSPModels.cv_alpha(result.model)`). A feasible anchor is returned without a
  solver; otherwise:
  - `α = 0`: Lasso (L1 norm), solved with Clarabel;
  - `α = 1`: Tikhonov regularization/Ridge (L2 norm), solved with OSQP
    (retried with Clarabel if needed);
  - `0 < α < 1`: Elastic Net, solved with Clarabel; its effect depends on
    the units of the table (e.g. thousands instead of units; see the
    limitations of CLSPModels.jl).
- `scale` (*Bool* or `nothing` (in `kwargs...`), default = `nothing`
  (`false`)): If `true`, the columns of `A`·`Z` are equilibrated in both
  steps (useful for totals of very different magnitudes); the minimum-norm
  selection is then made in the scaled variables.
- `Z`, `rcond`, `solver`, `solver_options...` (optional, in `kwargs...`):
  Further keywords of `CLSPModels.clsp`: the projector `Z` (diagonal (0/1) with
  bounds; of use in the full model only); the cutoff `rcond` (`false`:
  sqrt(max(size(`A`))·eps), robust to the structural rank deficiency of
  AP (TM) problems; `true`: `tolerance`; or a number); the solver of Step 2
  (*"OSQP"* or *"CLARABEL"*) and its attributes (e.g. `eps_abs`).
- Other keywords in `kwargs...` are passed to `CLSPModels.clsp` as options of the
  Step 2 solver and stored in `model.solver_args` (and reused by the
  diagnostic refits of CLSPModels.jl); OSQP ignores an option it does not know,
  while Clarabel rejects it, so that Step 2 falls back to zhat with a
  warning. The keywords of `CLSPModels.clsp` that `tmpinv()` sets itself are
  handled as in rtmpinv and pytmpinv: `b`, `m` and `p` in `kwargs...` are
  ignored (the right-hand side and the dimensions come from the totals,
  the known values, `i` and `j`), `problem` throws an `ArgumentError`
  (rtmpinv and pytmpinv: an error for the argument passed twice), and `C`
  and `Z` are passed to every (block) fit, where a `C` or a `Z` that does
  not match the table throws a `CLSPError`.

# Returns

A `TMPinvResult` with the fields:
- `full` (*Bool*): `true` for the full (non-reduced) model.
- `model` (*CLSPModel* or *Vector{CLSPModel}*): The `CLSPModel` of the full
  model, or the vector of block fits of the last sweep of the reduced model
  (row-block by row-block). Each model holds the CLSP results, e.g.
  `status`, `rho`, `residual`, `zhat`, `zhat0`, `rank`, `fixed`, the
  condition numbers and the goodness-of-fit statistics, and can be passed
  to `CLSPModels.corr`, `CLSPModels.ttest` and `CLSPModels.cv_alpha`.
- `x` (*Matrix{Float64}*): The estimated m × p table.
- `replaced` (*Matrix{Bool}*): The m × p mask of the cells set to
  `replace_value` (all `false` if none).
- `sweeps` (*Int* or `nothing`): Number of block sweeps of the reduced
  model (`nothing` in the full model).
- `converged` (*Bool* or `nothing`): Reduced model: `true` if the sweeps
  settled (their stopping rule was met within `sweep_limit` sweeps), every
  block fit of the last sweep converged and no cell was replaced
  (`replaced`); `nothing` in the full model. The totals and known values
  are not part of it (see `check`): an inconsistent table also converges.
- `check` (*NamedTuple* or `nothing`): Reduced model: `(change, residual)`,
  the stopping criterion of the last sweep (the largest change of a cell in
  units of its tolerance, times q/(1 − q) of a slow contraction; ≤ 1:
  settled) and the largest residual of a total or known value of `x` in
  units of its tolerance (≤ 1: met; `NaN` if a cell was replaced). When the
  sweeps stop, every total and known value is compared with sqrt(`tolerance`)
  times its terms plus 4 times the tolerances of its cells; if one is unmet
  while the row and column totals agree, a warning is issued. `check`
  describes the returned table, after the symmetrization and
  `replace_value`; `nothing` in the full model.

# Details

The totals, the known values in `M` and the rows of `zero_diagonal = true`
are least-squares rows. If they are consistent and compatible with the
bounds, they are reproduced up to rounding, unless a cutoff `rcond`
discards a direction needed to reproduce them; otherwise, they are traded
off against each other. Only `bounds` (and the signs of the slacks of `S`)
are enforced exactly: in Step 1 of CLSP by bounded-variable least squares,
in Step 2 as constraints of the convex program. See `CLSPModels.clsp` for the two
steps; the full model is one fit of `CLSPModels.clsp(problem = "ap", …)`.

**Reduced model.** With `reduced = (r, c)`, the table is split into
contiguous blocks of at most (r − 1) × (c − 1) cells, and the full problem
is solved by block-coordinate (Gauss–Seidel) sweeps. Each block is fitted
by CLSP with the other blocks fixed at their current values: its totals are
the row and column totals minus the current sums of the other blocks,
together with the known values of the block and its bounds, without
slacks. The details are:
- *Start and stop.* The sweeps start from the minimum-norm table of the
  totals, with the known values inserted (the mean of repeated cells) and
  clipped to the bounds. They stop when the change of every cell between
  two sweeps is at most `tolerance` times its own scale, the larger of
  |x\\_ij| and the terms |b\\_k| + Σ|x| of its smallest row, column or
  known value, plus a rounding floor 30·eps·max(‖b‖₂, max |x|) (b: the
  totals and the known values), and, while the sweeps contract steadily by
  a factor q ≥ 0.5, when the change times q/(1 − q) is; otherwise, after
  `sweep_limit` sweeps, a warning that reports both is issued. A tolerance
  of the largest cell, `tolerance`·max |x| (rtmpinv 3.0.1), stopped small
  cells next to large ones far from the fit. The tolerances scale with the
  cells, the totals and the known values, so that the units of the table
  hardly change the number of sweeps.
- *Extrapolation.* While three sweeps contract steadily by a factor q
  (0.5 ≤ q < 1), the table is extrapolated along the last sweep by
  q/(1 − q) (clipped to the bounds); the extrapolation is undone if the
  next sweep changes the table more than the last one did (and no
  extrapolation follows for 10 sweeps), and the sweep from it does not stop
  the sweeps.
- *Check.* When the sweeps stop, every total and known value of the full
  table is compared with its tolerance, sqrt(`tolerance`) times its terms
  (as the row check of CLSP) plus 4 times the tolerances of the stopping
  rule of its cells. If one is unmet while the row and column totals agree
  (their sums differ by at most the smallest tolerance of a total), a
  warning is issued: known values or bounds that conflict with the totals,
  or sweeps that stopped far from the fit. Totals that disagree cannot be
  met by any table; their least-squares fit, as in the full model, is not
  warned about. The fields `converged` and `check` of the result describe
  the returned table, after the symmetrization (which can miss a known
  value whose mirror cell differs, as in the full model; the warning
  concerns the table of the sweeps) and after `replace_value`.
- *Limit.* If every block keeps the nonzero singular directions needed for
  its least-squares update (the default cutoff removes only numerically
  negligible singular values), the sweeps converge toward a least-squares
  fit of the full problem, not necessarily the minimum-norm one of the full
  model.
- *Cutoff per block.* `rcond` is applied to each block separately, so that
  a cutoff makes the result depend on the partition.
- *Restrictions.* `S` and `slack_sign` are ignored (with a warning if `S`
  is supplied), `M` must consist of rows of the identity matrix, grouped
  totals (`i`, `j` > 1) are not supported and `r` > 1 is rejected with more
  than one block. Repeated cells (e.g. a known diagonal cell with
  `zero_diagonal = true`) are kept as separate rows of their block; their
  mean is used only for the start.
- *One block.* A reduced model with one block equals the full model
  (without `S`) for every `r`.

**`replace_value`.** Since the bounds are enforced by CLSP, `replace_value`
applies only to two kinds of cells: 1) the cells of a (full or block) model
whose bounded Step 1 did not converge (`status["step1"]` starting with
*"not converged"*; in the reduced model, all cells of a block fit of the
last sweep); 2) the cells that violate their bounds by more than
`tolerance` after the symmetrization (`symmetric = true` with asymmetric
bounds). With `symmetric = true`, the replaced cells are mirrored. The
replaced cells are marked in `result.replaced`; in the reduced model, a
replaced cell sets `result.converged` to `false` and `result.check.residual`
to `NaN`.

Version 1.0.0 of TMPinv.jl is a port of rtmpinv 3.1.0, which implements
the methodology of version 5.1.0 of the Python package pytmpinv (and of
pyclsp 5.1.0 through CLSPModels.jl 1.0.0, a port of rclsp 3.1.0).

# Methods
- `display(result)`: shows the type of the model (with the number of blocks
  and sweeps of a reduced model), `x`, the number of replaced cells and the
  statuses `step1` and `final` of the CLSP fit(s).
- `summary(result, i = nothing)`: returns the summary of the CLSP fit (a
  `CLSPModels.CLSPSummary`); `i` is the (1-based) index of a block in
  `result.model`, required in the reduced model.

# Errors

Invalid inputs throw a `TMPinvError` (fields `message` and `code`; the
counterpart of *TMPinvInputError* in pytmpinv and `tmpinvError` in
rtmpinv), which can be caught with
`try … catch e; e isa TMPinvError || rethrow(); … end`. Invalid keywords
passed to CLSP (e.g. `alpha`) throw a `CLSPError` of CLSPModels.jl. A numerical
step that does not reach its target issues a warning (an `@warn` log
record), and the result is still returned; the outcome is recorded in
`model.status` (Example 6 of the README).

# Limitations
- **Soft totals and known values.** The totals, the known values and the
  rows of `zero_diagonal = true` are least-squares rows: in an inconsistent
  system, they are traded off against each other, although an individual
  row may still be met exactly. Exact restrictions are available only as
  `bounds` (non-negativity, upper limits, fixed cells,
  `zero_diagonal = "exact"`); `S` with signed slacks makes a total an
  inequality only on its feasible side.
- **Reduced model.** With `r` = 1, and if every block keeps the nonzero
  singular directions needed for its least-squares update (the default
  cutoff removes only numerically negligible singular values), the sweeps
  converge toward a least-squares fit of the full problem. This fit is not
  necessarily the minimum-norm (Step 2) solution of the full model, so that
  the estimate differs from the full-model estimate when the least-squares
  solution is not unique. The convergence is linear and can be slow
  (several dozen sweeps of one CLSP fit per block): the stopping rule
  allows for a slow contraction, the extrapolation shortens it, a sweep
  limit reached issues a warning and a total or known value left unmet
  although the totals agree issues another (`check`). `M` must select
  cells, `r` > 1 (with more than one block), `S` and grouped totals are not
  supported and `result.model` holds the block fits of the last sweep
  only.
- **Blockwise rank cutoffs.** A cutoff `rcond` is applied to the singular
  values of each block, not of the full design, so that the sweeps then fit
  another objective than the full model with the same cutoff, and the
  result depends on the partition.
- **Units.** The tolerances of the sweeps scale with the cells, the totals
  and the known values, so that the units of the table hardly change the
  number of sweeps. For 0 < α < 1, the Elastic Net estimate of Step 2
  depends on the units (in the full model as well).
- **Symmetrization after the fit.** `symmetric = true` averages the
  estimate with its transpose after the fit: asymmetric bounds can then be
  violated (the cells are set to `replace_value`), and known cells are
  preserved only if their mirror cells are known with the same values.
- **Step 2 needs active bounds.** Without bounds (and signed slacks),
  Step 2 returns the Step 1 estimate for every α.
- **Non-unique Lasso.** For α = 0, several tables can attain the smallest
  L1 distance to the anchor; the solver returns one of them, which can
  differ between versions, solvers and platforms (ρ and the L1 distance do
  not).
- **Heuristic diagnostics.** The t-tests, the sensitivity bands and the
  correlogram of CLSPModels.jl are heuristic diagnostics without statistical
  coverage (see the CLSPModels.jl documentation).
- **Dense matrices.** All matrices are dense, and the number of unknowns is
  m·p: the canonical matrix of a full model has (m + p + k) × (m·p)
  entries, and CLSPModels.jl computes its SVD and stores an (m·p) × (m·p)
  projector `Z`. A 40 × 40 table takes about 2 s in the full model and an
  80 × 80 table about 50 s (the reduced model with 16 blocks about 15 s;
  macOS arm64); much larger tables require the reduced model or another
  method. In rtmpinv's stress test (peak process memory, one run each), the
  full model exceeded 1 GB from a 64 × 64 table on, while the reduced model
  completed 128 × 128 in about 200 MB.

# References

Bolotov, I. (2025). CLSP: Linear Algebra Foundations of a Modular Two-Step
Convex Optimization-Based Estimator for Ill-Posed Problems. *Mathematics*,
*13*(21), 3476. <https://doi.org/10.3390/math13213476>

# See also

[`TMPinvResult`](@ref), [`summary(::TMPinvResult, ::Any)`](@ref),
[`TMPinvError`](@ref), `CLSPModels.clsp`, `CLSPModels.cv_alpha`, `CLSPModels.ttest`,
`CLSPModels.corr`; the README of TMPinv.jl
(<https://github.com/econcz/TMPinv.jl>) for worked examples.

# Examples
```julia
using TMPinv, LinearAlgebra, Random

# AP (TM) 3 × 3 with x ≥ 0: the minimum-norm non-negative table
result = tmpinv(b_row = [6, 5, 6], b_col = [3, 6, 8], bounds = (0, nothing))
result.x

# lower, upper and cell-specific bounds (row-major cells): x ≥ 0,
# x_22 ≤ 4.5 and x_33 = 5 (a fixed cell)
lohi    = Any[(0, nothing) for _ in 1:9]
lohi[5] = (0, 4.5)
lohi[9] = (5, 5)
result  = tmpinv(b_row = [1, 10, 10], b_col = [1, 10, 10], bounds = lohi)
result.x, result.model.rho

# a zero diagonal as soft model rows vs. exact zeros via bounds
soft  = tmpinv(b_row = [10, 1, 1], b_col = [10, 1, 1],
               bounds = (0, nothing), zero_diagonal = true)
exact = tmpinv(b_row = [10, 1, 1], b_col = [10, 1, 1],
               bounds = (0, nothing), zero_diagonal = "exact")
diag(soft.x), diag(exact.x)                    # 3.2 vs. exact zeros

# inconsistent totals (21 vs. 22): fitted in least squares, every α
# attains the same residual ρ
for alpha in (0.0, 0.5, 1.0)
    model = tmpinv(b_row = [1, 10, 10], b_col = [1, 10, 11],
                   bounds = (0, nothing), alpha = alpha).model
    println(alpha, ": ", model.status["final"], ", rho = ", model.rho)
end

# known cells (rows of the identity matrix, row-major) of a random
# symmetric table, x ≥ 0 and symmetric = true
rng    = Xoshiro(1)
m, p   = 6, 6
X_true = abs.(randn(rng, m, p))
X_true = (X_true + X_true') / 2
idx    = [2, 7, 10, 20]                        # (1, 2), (2, 1), (2, 4), (4, 2)
M      = Matrix{Float64}(I, m * p, m * p)[idx, :]
result = tmpinv(M = M, b_row = vec(sum(X_true; dims = 2)),
                b_col = vec(sum(X_true; dims = 1)),
                b_val = vec(permutedims(X_true))[idx],
                bounds = (0, nothing), symmetric = true)
result.x == permutedims(result.x), minimum(result.x) >= 0

# a reduced model: a 12 × 12 table with a zero diagonal in 3 × 3 blocks of
# at most 4 × 4 cells, compared with the full model
X_true = rand(rng, 12, 12) .* (1 .- I(12))
kw     = (b_row = vec(sum(X_true; dims = 2)),
          b_col = vec(sum(X_true; dims = 1)), bounds = (0, nothing),
          zero_diagonal = "exact")
result = tmpinv(; kw..., reduced = (5, 5))
full   = tmpinv(; kw...)
length(result.model), result.sweeps, result.converged, result.check
maximum(abs.(result.x .- full.x))              # another least-squares fit

# replace_value: an asymmetric bound (x_12 ≤ 0.1, not x_21) violated by
# the symmetrization
lohi    = Any[(0, nothing) for _ in 1:9]
lohi[2] = (0, 0.1)
X_true  = [0.0 2 1; 2 0 3; 1 3 0]
result  = tmpinv(b_row = vec(sum(X_true; dims = 2)),
                 b_col = vec(sum(X_true; dims = 1)), bounds = lohi,
                 symmetric = true)
findall(result.replaced), result.model.x[1, 2]  # (2, 1), (1, 2); 0.1
```
"""
function tmpinv(; S = nothing, M = nothing, b_row = nothing, b_col = nothing,
                b_val = nothing, i = 1, j = 1, zero_diagonal = false,
                reduced = nothing, symmetric = false, bounds = nothing,
                replace_value = NaN, tolerance = sqrt(eps(Float64)),
                iteration_limit = 50, r = 1, final = nothing,
                alpha = nothing, cond_tolerance = nothing,
                slack_sign = nothing, sweep_limit = 100, kwargs...)
    # nothing: the default, also for the bound check of replace_value
    tolerance === nothing && (tolerance = sqrt(eps(Float64)))
    (symmetric isa Bool || (symmetric isa Integer && symmetric in (0, 1))) ||
        throw(TMPinvError("symmetric must be true or false."))
    symmetric = Bool(symmetric)
    replace_value === nothing ||
        (replace_value isa Real && !(replace_value isa Bool)) ||
        throw(TMPinvError("replace_value must be nothing, NaN or a number."))

    # (n_cells) Dimensions of the table from the totals and group sizes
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

    # (zero_diagonal) "exact": the bounds of the diagonal cells are (0, 0)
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

    # (result) Full or reduced estimation; the bounds are enforced by CLSP
    full, model, x, replaced, sweeps, converged, check =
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

    # (result) Replace the cells of non-converged fits and the cells out of
    # bounds after the symmetrization (with their mirror cells)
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
    # a replaced cell is not a settled one (converged = true with 9 cells of
    # NaN, as a block fit of the last sweep did not converge)
    if !full && any(replaced)
        converged = false
        check     = (change = check.change, residual = NaN)
    end
    TMPinvResult(full, model, x, replaced, sweeps, converged, check)
end

function _tmpinv_instance(; S, M, b_row, b_col, b_val, i, j, zero_diagonal,
                          reduced, symmetric, bounds, slack_sign,
                          cond_tolerance, sweep_limit, tolerance, kwargs...)
    # (m), (p) Validate the inputs and get the dimensions of the table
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
        size(S, 2) == 0 && (S = nothing)               # no slack columns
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
    # the keywords of CLSPModels.clsp that tmpinv() sets itself are dropped from
    # kwargs, as in rtmpinv and pytmpinv (m = 5 replaced the dimensions of
    # the table); problem, which they pass twice, is an error there
    haskey(kwargs, :problem) &&
        throw(ArgumentError("keyword argument problem is set by tmpinv() " *
                            "(problem = \"ap\") and cannot be passed."))
    kw_clsp = [k => v for (k, v) in kwargs
               if !(k in (:b, :S, :M, :m, :p, :i, :j, :zero_diagonal,
                          :symmetric, :bounds, :slack_sign))]
    fit(; kw...) = _fn(:clsp, CLSPModels.clsp)(; problem = "ap",
                                         cond_tolerance = cond_tolerance,
                                         tolerance = tolerance, kw...,
                                         kw_clsp...)

    # Full model: one AP (TM) fit of CLSP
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
        return true, model, x, rep, nothing, nothing, nothing
    end

    # Reduced model: block-coordinate sweeps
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
    # r > 1 is rejected for more than one block: the residual slacks of a
    # block follow its residuals, which change between the block updates,
    # so the sweeps minimize no common objective (a 4×4 identity table gave
    # 0.625 on the diagonal, every block "optimal"); one block is the full
    # model; an invalid r is left to CLSP (CLSPError)
    r_ = get(kwargs, :r, 1)
    (r_ isa Real && !(r_ isa Bool) && isfinite(r_) && r_ > 1 &&
     (m > reduced[1] - 1 || p > reduced[2] - 1)) &&
        throw(TMPinvError("r > 1 (the residual-sign refinement) is not " *
                          "supported in the reduced model with more than " *
                          "one block; use r = 1 or the full model."))
    # a whole number; 1e300 is capped at typemax(Int32)
    sweep_limit = Int(min(_whole(sweep_limit, "sweep_limit"), typemax(Int32)))
    m_subset    = Int(min(reduced[1], typemax(Int32))) - 1
    p_subset    = Int(min(reduced[2], typemax(Int32))) - 1
    tol         = tolerance isa Real ? Float64(tolerance) : sqrt(eps(Float64))
    if zero_diagonal                                   # as known zeros
        M_diag = zeros(min(m, p), m * p)
        for k in 1:min(m, p)
            M_diag[k, (k - 1) * p + k] = 1.0
        end
        M      = (M === nothing || isempty(M)) ? M_diag : vcat(M, M_diag)
        b_val  = vcat(something(b_val, Float64[]), zeros(min(m, p)))
    end
    # (cells), (vals) Cell and value of every model row (a repeated cell
    # stays a separate row); (X_true) their mean, used only for the start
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
    # (f_b) Size of the totals and known values, for the rounding floor of
    # the stopping rule and of the check
    f_b    = _norm(vcat(b_row, b_col, vals))
    S !== nothing && !isempty(S) &&
        @warn "User-provided S is ignored in the reduced model."

    # (x_lb), (x_ub) Bounds on the cells
    x_lb = bounds === nothing ? fill(-Inf, m, p) :
           permutedims(reshape(bounds[:, 1], p, m))
    x_ub = bounds === nothing ? fill( Inf, m, p) :
           permutedims(reshape(bounds[:, 2], p, m))

    # (x) Start: minimum-norm least-squares table of the totals, with the
    # known cells (their mean) inserted and clipped to the bounds
    shift = (sum(b_col) - sum(b_row)) / (m + p)        # LS shift of totals
    x     = ((b_row .+ shift) ./ p) .+ permutedims((b_col .- shift) ./ m) .-
            (sum(b_row) + m * shift) / (m * p)
    x     = [isnan(X_true[a, c]) ? x[a, c] : X_true[a, c]
             for a in 1:m, c in 1:p]
    x     = clamp.(x, x_lb, x_ub)
    blocks = [(rs, min(rs + m_subset - 1, m), cs, min(cs + p_subset - 1, p))
              for rs in 1:m_subset:m for cs in 1:p_subset:p]

    # (x) Block-coordinate (Gauss–Seidel) sweeps: each block is fitted with
    # the other blocks fixed; its totals are net of the other blocks' cells
    models  = CLSPModel[]
    rep     = fill(false, m, p)
    steps   = Matrix{Float64}[]                        # changes since a jump
    keep    = nothing                                  # (x, change) before
    q_s     = (NaN, 0)                                 # last steady q, sweep
    wait    = 0                                        # no jump before it
    done    = false                                    # the rule was met
    f_q     = 1.0                                      # q/(1 − q), at least 1
    n_sweep = 0
    change  = NaN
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
                if any(in_block)                       # known cells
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
        # every cell within tol of its own scale (normwise, tol·max|x|
        # stopped a 4 × 4 table with a cell of 1e8 and a known unit diagonal
        # after 22 sweeps at 0 to 0.22 on the diagonal, while the unit cells
        # still moved by 0.5 per sweep), in units of its tolerance (≤ 1:
        # settled); an all-zero table stops at once
        t_x    = tol .* _scale(x, b_row, b_col, cells, vals)
        fl_x   = _floor(x, f_b)
        change = _ratio(abs.(x .- x_prev), t_x, fl_x)
        # a pending extrapolation (below) is kept if the sweep from it
        # changed the table less than the sweep before it; otherwise the
        # table before it is restored (early sweeps are not yet in their
        # asymptotic contraction) and no extrapolation follows for 10
        # sweeps; a kept one does not end the sweeps (a sweep from it can
        # barely move a cell that the next sweep moves 60 times as much: a
        # zero row stopped at 35 times its tolerance)
        jumped = keep !== nothing
        if jumped
            if change > keep.change
                x      = keep.x
                change = keep.change
                steps  = Matrix{Float64}[]
                keep   = nothing
                wait   = n_sweep + 10
                continue
            end
            keep  = nothing
            steps = Matrix{Float64}[]
        end
        # (q) A steady contraction of the last three sweeps: with q close to
        # 1, a change within tolerance can leave an error of
        # change·q/(1 − q) (on a table of 1e9 next to small cells, q = 0.97
        # stopped 20 times the tolerance away from the fit), so that the
        # rule asks for that estimate; the last steady q counts for 10
        # sweeps (the ratios of a slow contraction fluctuate, and an
        # extrapolation restarts the steps)
        push!(steps, x .- x_prev)
        length(steps) > 3 && (steps = steps[(end - 2):end])
        q   = _contraction(steps, t_x .+ fl_x)
        isnan(q) || (q_s = (q, n_sweep))
        q_e = n_sweep - q_s[2] < 10 ? q_s[1] : NaN
        f_q = isnan(q_e) ? 1.0 : max(1.0, q_e / (1 - q_e))
        if change * f_q <= 1 && !jumped
            done = true
            break
        end
        # (x) Extrapolation of the steady contraction: the error decays as
        # q^k along the last step, and x + q/(1 − q)·(x − x_prev), clipped to
        # the bounds, skips its tail; the next sweep starts from it, and the
        # one after it decides convergence
        if !isnan(q) && n_sweep >= wait && n_sweep + 1 < sweep_limit
            keep = (x = x, change = change)
            x    = min.(max.(x .+ q / (1 - q) .* steps[end], x_lb), x_ub)
        end
    end
    if !done
        # with the factor of a slow contraction (a change of 0.27 times its
        # tolerance alone read as settled)
        slow = f_q > 1 ?
               @sprintf("; times q/(1 - q) = %.3g of a slow contraction, %.3e",
                        f_q, change * f_q) : ""
        @warn "Reduced model: the block sweeps did not converge in " *
              "$n_sweep sweeps (largest change of a cell " *
              "$(@sprintf("%.3e", change)) times its tolerance$slow); " *
              "increase sweep_limit."
    end
    # (check) Every total and known value of the full table; a settled sweep
    # can still be far from the fit if the sweeps contract slowly or if
    # known values or bounds conflict with the totals. Totals that disagree
    # cannot be met by any table (their least-squares fit misses them, as
    # in the full model), so that they are only reported in result.check
    chk = _check(x, b_row, b_col, cells, vals, tol, f_b)
    if done && chk.agree && chk.residual > 1
        @warn "Reduced model: after $n_sweep sweeps, a total or known value " *
              "of the table is unmet by $(@sprintf("%.3e", chk.residual)) " *
              "times its tolerance, although the row and column totals " *
              "agree (known values or bounds that conflict with the " *
              "totals, or sweeps that stopped far from the fit); compare " *
              "with the full model."
    end
    # the sweeps settled and every block fit of the last sweep converged
    # (tmpinv() also sets false if it replaces a cell)
    converged = done && !any(rep)
    residual  = chk.residual
    if symmetric
        m == p || throw(TMPinvError("symmetric = true requires a square " *
                                    "matrix (m == p)."))
        x = 0.5 .* (x .+ permutedims(x))
        # the residual of the returned table (the warning above concerns the
        # sweeps: the symmetrization can miss a known value whose mirror
        # cell differs, as in the full model)
        residual = _check(x, b_row, b_col, cells, vals, tol, f_b).residual
    end
    false, models, x, rep, n_sweep, converged,
    (change = Float64(change * f_q), residual = Float64(residual))
end

end # module TMPinv
# an extra line to even the total number
