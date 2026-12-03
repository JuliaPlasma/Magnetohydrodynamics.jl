# Shared doctest setup included by `docs/make.jl`, CI's `doctest` job, and
# `test/quality/doctests.jl` so documentation builds and standalone doctest runs
# evaluate the exact same imports.

using Documenter: DocMeta

using GeometricSolvers
using Magnetohydrodynamics
using SimpleSplines

DocMeta.setdocmeta!(
    Magnetohydrodynamics,
    :DocTestSetup,
    quote
        using GeometricSolvers
        using Magnetohydrodynamics
        using SimpleSplines
    end;
    recursive = true
)
