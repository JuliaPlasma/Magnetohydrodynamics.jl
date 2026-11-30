# Release Notes

All notable changes to Magnetohydrodynamics.jl.

This package is pre-1.0, so *every* minor release is potentially breaking in the sense of
[SemVer](https://semver.org) for `0.x` versions. The sections below name what actually changed,
so that a compat-only bump can be told apart from an interface change.


## [Unreleased] — targeting 0.1.0

### New Features

- **Initial package scaffold.** Added the `Magnetohydrodynamics` module, package, test and
  documentation environments (`[compat] julia = "1.13"`), the quality test suite (`Aqua`,
  `ExplicitImports`, `JET`), documentation build setup, CI workflow templates, and repository
  metadata.
