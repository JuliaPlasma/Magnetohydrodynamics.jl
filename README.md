# Magnetohydrodynamics

[![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://JuliaPlasma.github.io/Magnetohydrodynamics.jl/dev/)
[![Build Status](https://github.com/JuliaPlasma/Magnetohydrodynamics.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/JuliaPlasma/Magnetohydrodynamics.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Documentation](https://github.com/JuliaPlasma/Magnetohydrodynamics.jl/actions/workflows/Documenter.yml/badge.svg?branch=main)](https://github.com/JuliaPlasma/Magnetohydrodynamics.jl/actions/workflows/Documenter.yml?query=branch%3Amain)
[![Coverage](https://codecov.io/gh/JuliaPlasma/Magnetohydrodynamics.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/JuliaPlasma/Magnetohydrodynamics.jl)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE.md)

Structure-preserving B-spline Galerkin discretizations, symplectic and discrete-gradient time
integrators, physics-based preconditioners, canonical benchmarks, HDF5 checkpoint/restart I/O,
and diagnostic plotting for two-dimensional and axisymmetric magnetohydrodynamics in Julia.

**Status.** Pre-1.0 (`0.1.0-DEV`). Minor releases may change the interface; see
[CHANGELOG.md](CHANGELOG.md) for changes and the
[issue tracker](https://github.com/JuliaPlasma/Magnetohydrodynamics.jl/issues) for current
limitations.

## Overview

`Magnetohydrodynamics.jl` implements three families of geometric magnetohydrodynamics (MHD)
models behind a single decoupled `AbstractFieldModel` interface, paired with matrix-free
Jacobian-free Newton–Krylov (JFNK) solvers from
[GeometricSolvers.jl](https://github.com/JuliaGNI/GeometricSolvers.jl), B-spline finite-element
and de Rham spaces from [SimpleSplines.jl](https://github.com/JuliaDEC/SimpleSplines.jl), and
fast 2D tensor-product elliptic solvers from
[PoissonSolvers.jl](https://github.com/JuliaDEC/PoissonSolvers.jl):

| Model | Geometry & Spaces | State Variables | Preserved Structure (Ideal) | Preconditioner |
|:--|:--|:--|:--|:--|
| `ReducedMHD` (`:reduced` / `:coupled`) | 2D Periodic or Dirichlet `FieldSpace` | $(\omega, \bar{\psi})$ or $(\omega, \psi, \phi, j[, \lambda])$ | Energy $E$, $C_{\mathrm{MH}}$, $C_{L^2}$, $C_{\mathrm{CH}}$, circulation | `ChaconPreconditioner` |
| `IdealMHD` | 2D Periodic or Dirichlet `DeRhamComplex` | $(V, B, P[, \lambda]) \in V^1_h \times V^1_h \times V^0_h$ | Energy $E$, $C_{\mathrm{CH}}$, weak $\nabla \cdot V = \nabla \cdot B = 0$, fluxes | `IdealMHDPreconditioner` |
| `InertialMHD` ($d_e \ge 0$) | 2D Periodic or Dirichlet `DeRhamComplex` | $(V, \bar{B}, B, P[, \lambda])$ | Energy $\bar{E}$, $\bar{C}_{\mathrm{CH}}$, weak $\nabla \cdot V = \nabla \cdot \bar{B} = \nabla \cdot B = 0$, fluxes | `InertialMHDPreconditioner` |
| `ToroidalMHDPotential` | Axisymmetric $(R, Z)$ `Free()`/`Dirichlet()`, $d\mu = dR\,dZ / R$ | $(m, \sigma, \zeta, \Phi)$ | Energy $H = K + U$ (via `DiscreteGradient`), mass, quadratic Casimirs | `ToroidalMHDPreconditioner` |
| `ToroidalMHDClebsch` | Axisymmetric $(R, Z)$ `Free()`/`Dirichlet()`, $d\mu = dR\,dZ / R$ | $(m, \sigma, \alpha, \beta, \Phi)$ | Canonical symplectic structure, energy $H$ (`DiscreteGradient`), weak `momentum_map` | `ToroidalMHDPreconditioner` |

## Capabilities

- **Field spaces and brackets:** `FieldSpace`, `MultiFieldSpace`, `FieldLayout`, `field_view`,
  and the totally antisymmetric matrix-free `CyclicBracket` (plus non-conservative `RawBracket`
  as a control) on 2D `SimpleSplines.TensorProductBasis` grids with optional geometric weights
  and background `lift` fields.
- **2D Ideal and Inertial Reduced MHD:** `ReducedMHD` in reduced 2-field `(:omega, :psi_bar)`
  and coupled 4-field `(:omega, :psi, :phi, :j)` formulations for arbitrary electron skin depth
  $d_e \ge 0$, composable Casimir-preserving `DoubleBracketDissipation`, exact discrete
  `invariants`, and pre-flight `verify_structure`.
- **2D Primitive Ideal and Inertial Incompressible MHD:** `IdealMHD` and `InertialMHD` ($d_e \ge 0$)
  in compatible B-spline differential-form spaces $V^0_h \xrightarrow{\nabla} V^1_h \xrightarrow{\mathrm{rot}} V^2_h$
  (`SimpleSplines.DeRhamComplex(V0; form = :curl)`), keeping $(V, \bar{B}, B, P)$ coupled with
  zero nested linear solves in `residual!`, weak magnetic potential reconstruction
  `reconstruct_potential`, and block-diagonal/block-triangular `IdealMHDPreconditioner` and
  `InertialMHDPreconditioner`.
- **Axisymmetric Toroidal MHD:** `ToroidalMHDPotential` and canonical `ToroidalMHDClebsch` on
  `Free()`/`Dirichlet()` spaces with geometric measure $d\mu = dR\,dZ / R$, weak momentum-map
  projection `momentum_map`, composable axisymmetric `ToroidalMHDDissipation(D, eta, chi)` with
  wall-Dirichlet pinning, momentum correction, and symmetric positive-semidefinite 4th-order
  viscosity $\mathbb{B}_\eta$, and `ToroidalMHDPreconditioner` with congruent density scaling and
  1D $R^3$-weighted viscous Schur preconditioning.
- **Structure-preserving time integrators and predictors:** `ImplicitMidpoint`, $s$-stage
  symplectic `GaussLegendreRK` ($s \in \{1, 2, 3\}$), polarized two-point `DiscreteGradient`
  for exact conservation of non-quadratic energy, warm-start predictors (`PreviousState`,
  `LinearExtrapolation`, `HermiteExtrapolation`), and zero-allocation warm stepping via
  `init_integrator`, `step!`, `integrate!`, and `reset!` backed by `GeometricSolvers.Newton`
  with analytic `JVPFunction`, `GMRES`, `UMFPACKFactorization`, or `LUFactorization`.
- **Physics-based preconditioners:** `ChaconPreconditioner`, `IdealMHDPreconditioner`,
  `InertialMHDPreconditioner`, and `ToroidalMHDPreconditioner` extending
  `GeometricSolvers.refresh!` and `GeometricSolvers.apply_preconditioner!` for mesh-independent
  flexible `GMRES`.
- **Benchmarks, HDF5 I/O, and plotting:** seven RMHD benchmarks (`orszag_tang`, `alfven_wave`,
  `island_coalescence`, `current_sheet`, `collisionless_reconnection`, `lamb_dipole`,
  `loop_advection`), four primitive Ideal MHD benchmarks (`alfven_wave_ideal_mhd`,
  `orszag_tang_ideal_mhd`, `loop_advection_ideal_mhd`, `current_sheet_ideal_mhd`), the
  primitive Inertial MHD reconnection benchmark (`reconnection_inertial_mhd`), the axisymmetric
  toroidal MHD single- and multi-blob benchmarks (`blob_toroidal_mhd`, `multi_blob_toroidal_mhd`),
  self-contained `RMHDCheckpoint` HDF5 serialization (`h5save` / `h5load`), and weak-dependency
  `CairoMakie` plotting (`plot_fields`, `plot_invariants`, `plot_reconnection_growth`).

## Quickstart

```julia
using GeometricSolvers
using Magnetohydrodynamics
using SimpleSplines

B = BSplineBasis(UniformMesh(16, 0.0 .. 2π), 2, Periodic()) ⊗
    BSplineBasis(UniformMesh(16, 0.0 .. 2π), 2, Periodic())

model = ReducedMHD(FieldSpace(B); de = 0.2, formulation = :reduced)
u0 = orszag_tang(model)
pc = ChaconPreconditioner(model)
ls = GMRES(; maxiter = 100, restart = 50, flexible = true,
    forcing = EisenstatWalkerChoice2(), preconditioner = pc)

cache = init_integrator(model, ImplicitMidpoint(), u0, 0.05;
    predictor = LinearExtrapolation(), linsolve = ls, f_abstol = 1e-12)
res = integrate!(cache, 10)
```

## Documentation

The full [documentation](https://JuliaPlasma.github.io/Magnetohydrodynamics.jl/dev/) covers:

- **Mathematical Formulation:** 2D B-spline Galerkin spaces, the factored matrix-free cyclic
  bracket, the primal 2D B-spline de Rham complex, formal action principles and conservation
  proofs for `ReducedMHD`, `IdealMHD`, `InertialMHD`, axisymmetric `ToroidalMHDPotential` /
  `ToroidalMHDClebsch`, and metriplectic reduced MHD (`MetriplecticMHDVelocity`,
  `MetriplecticMHDPotential`, `MetriplecticMHDClebsch`, `MetriplecticMHDAugmentedClebsch`),
  polarized discrete-gradient energy conservation, dissipation operators, and physics-based
  preconditioning.
- **User Manual:** runnable tutorials for getting started, Reduced MHD, Ideal and Inertial MHD,
  Toroidal MHD, Metriplectic Reduced MHD, benchmarks, HDF5 checkpoint/restart I/O, and
  `CairoMakie` plotting.
- **Library Reference & Bibliography:** modular API reference pages for every exported type and
  function, plus verified literature references.

Build the manual locally from the repository root:

```sh
julia --startup-file=no --project=docs docs/make.jl
```

## Verification, Benchmark, and Model Example Scripts

Reproducible physics verification, solver scaling, and model example drivers live in `scripts/`
with their own `scripts/Project.toml`:

### Verification and Scaling Drivers

- `scripts/verify_alfven_dispersion.jl`: linear Alfvén-wave phase speed convergence across
  $p \in \{1, 2, 3, 4\}$ and dynamic 2D periodic `ReducedMHD` conservation.
- `scripts/verify_reconnection_growth.jl`: $d_e = 0.2$ collisionless tearing-mode growth,
  HDF5 checkpointing, and diagnostic plots.
- `scripts/degree_convergence.jl`: spatial $L^2$ convergence order $\ge p + 1$ across
  $p \in \{1, 2, 3, 4\}$.
- `scripts/benchmark_preconditioner.jl`: `ChaconPreconditioner` + flexible `GMRES` scaling
  against unpreconditioned `GMRES` and `UMFPACKFactorization`.
- `scripts/verify_toroidal_mhd.jl`: ideal `ToroidalMHDPotential` conservation under `DiscreteGradient`,
  `ToroidalMHDClebsch` momentum-map equivalence, and dissipative multi-blob evolution with
  `ToroidalMHDPreconditioner` and positivity diagnostics.
- `scripts/verify_metriplectic_mhd.jl`: exact First Law, mass conservation, and Second Law across
  Formulations I–III and all six metriplectic dissipation classes, spatial $L^2$ convergence
  across $p \in 1:4$, 2nd-order temporal accuracy, $2 \times 2$ Rayleigh–Ritz CG restoration vs
  raw CG failure, logarithmic-mean heat positivity vs Crank–Nicolson negativity, dual
  entropy-variable mass–heat diffusion, Onsager–Casimir $\mathcal{T}$-parity, and augmented
  Clebsch label re-initialization.

### Model Example Drivers

Six model-organized example drivers (sharing `scripts/examples_common.jl`) archive CSV/HDF5
diagnostics under `--runs-dir` and render snapshot PNGs, invariant plots, MP4 animations, and
markdown summaries under `--results-dir`:

- `scripts/reduced_mhd_examples.jl`: eight `ReducedMHD` runs (`lamb_dipole`, `gaussian_vortex`,
  `vortex_sheet`, `orszag_tang`, `current_sheet`, `collisionless_reconnection`,
  `island_coalescence`, `double_bracket`).
- `scripts/ideal_mhd_examples.jl`: six `IdealMHD` runs (`alfven_wave`, `orszag_tang`,
  `loop_cone`, `loop_smooth`, `current_sheet_sharp`, `current_sheet_smooth`).
- `scripts/inertial_mhd_examples.jl`: two `InertialMHD` runs (`current_sheet_ideal`,
  `magnetic_reconnection`).
- `scripts/toroidal_mhd_examples.jl`: four axisymmetric toroidal MHD runs using
  `ToroidalMHDPotential`, `ToroidalMHDClebsch`, and `ToroidalMHDDissipation` (`ideal_single_blob`,
  `clebsch_vs_potential`, `dissipative_single_blob`, `dissipative_multi_blob`).
- `scripts/metriplectic_mhd_examples.jl`: six metriplectic reduced MHD runs using
  `MetriplecticMHDPotential`, `MetriplecticMHDAugmentedClebsch`, and
  `MetriplecticStrangSplitting` (`single_blob_ideal`, `single_blob_jorek_vs_toroidal`,
  `single_blob_newtonian_onsager`, `single_blob_mdb`, `single_blob_augmented_clebsch`,
  `multi_blob_metriplectic`).
- `scripts/run_all_examples.jl`: master runner across `reduced_mhd`, `ideal_mhd`,
  `inertial_mhd`, `toroidal_mhd`, and `metriplectic_mhd` (accepting
  `--models all|<comma-list>`, `--runs-dir`, `--results-dir`, `--animate`/`--no-animate`,
  `--high-resolution`, `--fps`, and `--nt`).

Each script accepts `--runs-dir` and `--results-dir` (either `--flag value` or `--flag=value`)
so numerical data goes under `--runs-dir` and rendered figures, animations, and markdown
reports go under `--results-dir`:

```sh
julia --startup-file=no --project=scripts scripts/verify_alfven_dispersion.jl \
    --runs-dir=runs --results-dir=results

julia --startup-file=no --project=scripts scripts/reduced_mhd_examples.jl \
    --example=orszag_tang --runs-dir=runs/reduced_mhd --results-dir=results/reduced_mhd

julia --startup-file=no --project=scripts scripts/run_all_examples.jl \
    --models=all --runs-dir=runs --results-dir=results
```

## Development

Run the test suite from the repository root:

```sh
julia --startup-file=no --project=. -e 'using Pkg; Pkg.test()'
```

Format modified Julia files according to `.JuliaFormatter.toml` (`style = "sciml"`), and enable
the shared git hooks once per clone:

```sh
git config core.hooksPath .githooks
```
