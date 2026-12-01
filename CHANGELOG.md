# Release Notes

All notable changes to Magnetohydrodynamics.jl.

This package is pre-1.0, so *every* minor release is potentially breaking in the sense of
[SemVer](https://semver.org) for `0.x` versions. The sections below name what actually changed,
so that a compat-only bump can be told apart from an interface change.


## [Unreleased] — targeting 0.1.0

### New Features

- **Field spaces, multi-field layouts, and cyclic spline Poisson bracket.** Added
  `FieldSpace`, `MultiFieldSpace`, `FieldLayout`, `dynamical_fields`, `algebraic_fields`,
  `field_view`, `CyclicBracket`, `RawBracket`, `bracket!`, `bracket`, `bracket_jvp!`,
  `bracket_jvp`, and `trilinear_form`, supporting arbitrary 2D
  `SimpleSplines.TensorProductBasis` discretizations, zero-allocation reshaped multi-field
  views, matrix-free totally antisymmetric cyclically averaged brackets, and exact analytic
  directional derivatives in `Float64` and `Float32`.
- **Initial package scaffold.** Added the `Magnetohydrodynamics` module, package, test and
  documentation environments (`[compat] julia = "1.13"`), the quality test suite (`Aqua`,
  `ExplicitImports`, `JET`), documentation build setup, CI workflow templates, and repository
  metadata.
