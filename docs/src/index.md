# TMPinv.jl — Tabular Matrix Problems via Pseudoinverse Estimation

**Tabular Matrix Problems via Pseudoinverse Estimation (TMPinv)** is a two-step estimation method that reformulates structured table-based systems — such as allocation problems, transaction matrices and input–output tables — as structured least-squares problems. Based on the [Convex Least Squares Programming (CLSP)](https://github.com/econcz/CLSPModels.jl) framework, TMPinv solves systems with row and column constraints, block structure and optionally reduced dimensionality by (1) constructing a canonical constraint form and applying a pseudoinverse-based projection, followed by (2) a convex-programming correction stage that selects, among the equally well-fitting solutions, the one closest to the pseudoinverse estimate in a Lasso, Ridge or Elastic Net sense.

Bounds on the cells (e.g. non-negativity, upper limits or fixed cells) are enforced exactly by CLSP; the totals and known values are fitted in least squares (see [How TMPinv Works](@ref how-tmpinv-works) and [Limitations](@ref limitations)). All calculations use `Float64` precision.

The method is described in Bolotov (2025), see [Bibliography](@ref bibliography). Version 1.0.0 of TMPinv.jl is a port of version 3.1.0 of the R package [rtmpinv](https://cran.r-project.org/package=rtmpinv) to Julia, which implements the methodology of version 5.1.0 of the Python package [pytmpinv](https://github.com/econcz/pytmpinv) (and, through [CLSPModels.jl](https://github.com/econcz/CLSPModels.jl) 1.0.0, of pyclsp 5.1.0); the [Julia-specific differences](@ref julia-specific-differences) are listed below. Changes between versions are listed in [CHANGELOG.md](https://github.com/econcz/TMPinv.jl/blob/main/CHANGELOG.md).

## [Installation](@id installation)

```julia
using Pkg
Pkg.add("TMPinv")
```

The package requires Julia ≥ 1.10 and CLSPModels.jl ≥ 1.0.0 (with JuMP, OSQP, Clarabel and HiGHS, installed automatically).

## Contents

```@contents
Pages = ["method.md", "examples.md", "reference.md", "troubleshooting.md", "versions.md", "citing.md", "api.md"]
Depth = 1
```
