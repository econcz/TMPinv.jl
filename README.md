# TMPinv.jl — Tabular Matrix Problems via Pseudoinverse Estimation

[![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://econcz.github.io/TMPinv.jl/stable/)
[![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://econcz.github.io/TMPinv.jl/dev/)
[![CI](https://github.com/econcz/TMPinv.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/econcz/TMPinv.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Coverage](https://codecov.io/gh/econcz/TMPinv.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/econcz/TMPinv.jl)

**Tabular Matrix Problems via Pseudoinverse Estimation (TMPinv)** is a two-step estimation method that reformulates structured table-based systems — such as allocation problems, transaction matrices and input–output tables — as structured least-squares problems. Based on the [Convex Least Squares Programming (CLSP)](https://github.com/econcz/CLSPModels.jl) framework, TMPinv solves systems with row and column constraints, block structure and optionally reduced dimensionality by (1) constructing a canonical constraint form and applying a pseudoinverse-based projection, followed by (2) a convex-programming correction stage that selects, among the equally well-fitting solutions, the one closest to the pseudoinverse estimate in a Lasso, Ridge or Elastic Net sense.

Bounds on the cells (e.g. non-negativity, upper limits or fixed cells) are enforced exactly by CLSP; the totals and known values are fitted in least squares (see [How TMPinv Works](https://econcz.github.io/TMPinv.jl/stable/method/#how-tmpinv-works) and [Limitations](https://econcz.github.io/TMPinv.jl/stable/troubleshooting/#limitations)). All calculations use `Float64` precision.

The method is described in Bolotov (2025), see [Bibliography](https://econcz.github.io/TMPinv.jl/stable/citing/#bibliography). Version 1.0.0 of TMPinv.jl is a port of version 3.1.0 of the R package [rtmpinv](https://cran.r-project.org/package=rtmpinv) to Julia, which implements the methodology of version 5.1.0 of the Python package [pytmpinv](https://github.com/econcz/pytmpinv) (and, through [CLSPModels.jl](https://github.com/econcz/CLSPModels.jl) 1.0.0, of pyclsp 5.1.0); the [Julia-specific differences](https://econcz.github.io/TMPinv.jl/stable/versions/#julia-specific-differences) are listed in the documentation. Changes between versions are listed in [CHANGELOG.md](CHANGELOG.md).

## Installation

```julia
using Pkg
Pkg.add("TMPinv")
```

The package requires Julia ≥ 1.10 and CLSPModels.jl ≥ 1.0.0 (with JuMP, OSQP, Clarabel and HiGHS, installed automatically).

## Documentation

The [development documentation](https://econcz.github.io/TMPinv.jl/dev/) follows `main`. The [stable documentation](https://econcz.github.io/TMPinv.jl/stable/) covers the latest release:

- [How TMPinv Works](https://econcz.github.io/TMPinv.jl/stable/method/)
- [Examples](https://econcz.github.io/TMPinv.jl/stable/examples/)
- [User Reference](https://econcz.github.io/TMPinv.jl/stable/reference/)
- [Troubleshooting and Limitations](https://econcz.github.io/TMPinv.jl/stable/troubleshooting/)
- [Differences and Changes](https://econcz.github.io/TMPinv.jl/stable/versions/)
- [Citing and License](https://econcz.github.io/TMPinv.jl/stable/citing/)
- [API](https://econcz.github.io/TMPinv.jl/stable/api/) (docstrings)

## Citing

If you use TMPinv in your work, please cite the method:

Bolotov, I. (2025). CLSP: Linear Algebra Foundations of a Modular Two-Step Convex Optimization-Based Estimator for Ill-Posed Problems. *Mathematics*, *13*(21), 3476. [https://doi.org/10.3390/math13213476](https://doi.org/10.3390/math13213476)

and the version of the package you used (`pkgversion(TMPinv)`):

TMPinv.jl, version 1.0.0: Tabular Matrix Problems via Pseudoinverse Estimation [Julia package]. [https://github.com/econcz/TMPinv.jl](https://github.com/econcz/TMPinv.jl)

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
  note    = {Julia package version 1.0.0},
  url     = {https://github.com/econcz/TMPinv.jl}
}
```

## License
MIT License — see the [LICENSE](LICENSE) file.
