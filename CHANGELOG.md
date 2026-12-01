# Release Notes

All notable changes to Magnetohydrodynamics.jl.

This package is pre-1.0, so *every* minor release is potentially breaking in the sense of
[SemVer](https://semver.org) for `0.x` versions. The sections below name what actually changed,
so that a compat-only bump can be told apart from an interface change.


## [Unreleased] — targeting 0.1.0

### New Features

- **Model interface and Ideal/Inertial Reduced MHD (`ReducedMHD`).** Added
  `AbstractFieldModel`, `ReducedMHD`, `field_space`, `layout`, `state_length`, `has_gauge`,
  `mass_apply!`, `residual!`, `jvp!`, `project_constraints!`, `verify_structure`, and an
  extension of `GeometricBase.invariants` (re-exported as `invariants`), supporting Ideal
  ($d_e = 0$) and Inertial ($d_e > 0$) 2D RMHD in both reduced 2-field $(\omega, \bar{\psi})$
  and coupled 4-field $(\omega, \psi, \phi, j)$ formulations on periodic and homogeneous
  Dirichlet spline spaces with zero-allocation hot paths, exact semi-discrete invariant
  conservation, and pre-flight structural verification. Raised `PoissonSolvers` `[compat]` to
  `"0.8"`.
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
