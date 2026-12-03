# Magnetohydrodynamics

Structure-preserving B-spline Galerkin models, symplectic time integrators, physics-based
preconditioners, benchmark initial conditions, HDF5 checkpoint/restart I/O, and diagnostic
plotting for two-dimensional Ideal and Inertial Reduced Magnetohydrodynamics (RMHD) in Julia.

**Status.** Pre-1.0 (`0.1.0-DEV`). See [CHANGELOG.md](CHANGELOG.md) for changes and
[KNOWN_ISSUES.md](KNOWN_ISSUES.md) for current limitations.

## Capabilities

- **Field spaces and brackets:** `FieldSpace`, `MultiFieldSpace`, `FieldLayout`,
  `field_view`, and the totally antisymmetric matrix-free `CyclicBracket` (plus
  non-conservative `RawBracket` as a control) on 2D `SimpleSplines.TensorProductBasis` grids.
- **Reduced MHD models and dissipation:** `ReducedMHD` in reduced 2-field
  `(:omega, :psi_bar)` and coupled 4-field `(:omega, :psi, :phi, :j)` formulations for
  arbitrary electron skin depth $d_e \ge 0$, optional Casimir-preserving
  `DoubleBracketDissipation`, exact discrete `invariants`, and pre-flight `verify_structure`.
- **Time integrators and preconditioners:** `ImplicitMidpoint`, `GaussLegendreRK`
  ($s \in \{1, 2, 3\}$), warm-start predictors (`PreviousState`, `LinearExtrapolation`,
  `HermiteExtrapolation`), and `ChaconPreconditioner` for mesh-independent flexible `GMRES`.
- **Benchmarks, HDF5 I/O, and plotting:** seven canonical RMHD initial conditions
  (`orszag_tang`, `alfven_wave`, `island_coalescence`, `current_sheet`,
  `collisionless_reconnection`, `lamb_dipole`, `loop_advection`), self-contained
  `RMHDCheckpoint` HDF5 serialization (`h5save` / `h5load`), and weak-dependency
  `CairoMakie` plotting (`plot_fields`, `plot_invariants`, `plot_reconnection_growth`).

## Documentation

The `Documenter` manual lives under `docs/` (`docs/src/index.md`, `docs/src/manual/rmhd.md`,
`docs/src/library/api.md`) with shared doctest imports in `docs/doctestsetup.jl` and strict
`:doctest`, `:cross_references`, and `:missing_docs` enforcement in `docs/make.jl`.

Build the manual from the repository root:

```sh
julia --startup-file=no --project=docs docs/make.jl
```

## Verification and Benchmark Scripts

Reproducible physics verification and solver scaling drivers live in `scripts/` with their
own `scripts/Project.toml`:

- `scripts/verify_alfven_dispersion.jl`: linear Alfvén-wave phase speed convergence across
  $p \in \{1, 2, 3, 4\}$ and dynamic 2D periodic `ReducedMHD` conservation.
- `scripts/verify_reconnection_growth.jl`: $d_e = 0.2$ collisionless tearing-mode growth,
  HDF5 checkpointing, and diagnostic plots.
- `scripts/degree_convergence.jl`: spatial $L^2$ convergence order $\ge p + 1$ across
  $p \in \{1, 2, 3, 4\}$.
- `scripts/benchmark_preconditioner.jl`: `ChaconPreconditioner` + flexible `GMRES` scaling
  against unpreconditioned `GMRES` and `UMFPACKFactorization`.

Each script accepts `--runs-dir` and `--results-dir` (either `--flag value` or
`--flag=value`) so data artifacts go under `--runs-dir` and figures/reports under
`--results-dir`:

```sh
julia --startup-file=no --project=scripts scripts/verify_alfven_dispersion.jl \
    --runs-dir=runs --results-dir=results
```

## Development

Run the test suite from the repository root:

```sh
julia --startup-file=no --project=. -e 'using Pkg; Pkg.test()'
```

Format modified Julia files according to `.JuliaFormatter.toml` (`style = "sciml"`), and enable
the shared git hooks once installed into `.githooks`:

```sh
git config core.hooksPath .githooks
```
