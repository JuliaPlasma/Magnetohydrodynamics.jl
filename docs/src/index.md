```@meta
CurrentModule = Magnetohydrodynamics
DocTestSetup = quote
    using GeometricSolvers
    using Magnetohydrodynamics
    using SimpleSplines
end
```

# Magnetohydrodynamics.jl

`Magnetohydrodynamics.jl` implements structure-preserving B-spline Galerkin discretizations,
symplectic and discrete-gradient time integrators, physics-based preconditioners, benchmark
initial conditions, HDF5 checkpoint/restart I/O, and diagnostic plotting for two-dimensional
and axisymmetric magnetohydrodynamics in Julia.

## Model Taxonomy

Every spatial model implements the [`AbstractFieldModel`](@ref) contract representing a
weak semi-discrete differential-algebraic system
``\mathbb{M}_{\mathrm{sys}}\,\dot{u} = r(u)``, cleanly separating spatial discretization from
time integration and linear/nonlinear solver strategy:

| Model | Formulation & Spaces | State Vector | Ideal Discrete Invariants | Preconditioner |
|:--|:--|:--|:--|:--|
| [`ReducedMHD`](@ref) (`:reduced`) | 2D Periodic / Dirichlet [`FieldSpace`](@ref) | ``(\omega, \bar{\psi})`` | Energy ``E``, ``C_{\mathrm{MH}}``, ``C_{L^2}``, ``C_{\mathrm{CH}}``, circulation | [`ChaconPreconditioner`](@ref) |
| [`ReducedMHD`](@ref) (`:coupled`) | 2D Periodic / Dirichlet [`FieldSpace`](@ref) | ``(\omega, \psi, \phi, j[, \lambda])`` | Energy ``E``, ``C_{\mathrm{MH}}``, ``C_{L^2}``, ``C_{\mathrm{CH}}``, circulation | [`ChaconPreconditioner`](@ref) |
| [`IdealMHD`](@ref) | 2D Periodic / Dirichlet `DeRhamComplex` | ``(V, B, P[, \lambda])`` | Energy ``E``, ``C_{\mathrm{CH}}``, weak ``\nabla\cdot V = \nabla\cdot B = 0``, fluxes | [`IdealMHDPreconditioner`](@ref) |
| [`InertialMHD`](@ref) | 2D Periodic / Dirichlet `DeRhamComplex`, ``d_e \ge 0`` | ``(V, \bar{B}, B, P[, \lambda])`` | Energy ``\bar{E}``, ``\bar{C}_{\mathrm{CH}}``, weak ``\nabla\cdot V = \nabla\cdot\bar{B} = \nabla\cdot B = 0``, fluxes | [`InertialMHDPreconditioner`](@ref) |
| [`ToroidalMHDPotential`](@ref) | Axisymmetric ``(R, Z)`` `Free()`/`Dirichlet()`, ``d\mu = dR\,dZ / R`` | ``(m, \sigma, \zeta, \Phi)`` | Energy ``H = K + U`` ([`DiscreteGradient`](@ref)), mass, quadratic Casimirs | [`ToroidalMHDPreconditioner`](@ref) |
| [`ToroidalMHDClebsch`](@ref) | Axisymmetric ``(R, Z)`` `Free()`/`Dirichlet()`, ``d\mu = dR\,dZ / R`` | ``(m, \sigma, \alpha, \beta, \Phi)`` | Canonical symplectic structure, energy ``H`` ([`DiscreteGradient`](@ref)), weak [`momentum_map`](@ref) | [`ToroidalMHDPreconditioner`](@ref) |
| [`MetriplecticMHDVelocity`](@ref) | Axisymmetric ``(R, Z)`` `DeRhamComplex(:div)`, ``dV = R\,dR\,dZ`` | ``(n, \mathcal{S}, w_R, w_Z, \lambda)`` | Exact First Law ``H``, mass ``M``, entropy ``S`` (``\Delta S \ge 0``), strong ``\nabla\cdot\mathbf{w} = 0`` | — (direct / GMRES + [`leray_project!`](@ref)) |
| [`MetriplecticMHDPotential`](@ref) | Axisymmetric ``(R, Z)`` `Free()`/`Dirichlet()`, ``d\mu = dR\,dZ / R`` | ``(m, \tilde{s}, \varpi, \Phi)`` | Exact First Law ``H``, mass ``M``, entropy ``S`` (``\Delta S \ge 0`` across six dissipation classes) | [`MetriplecticMHDPreconditioner`](@ref) |
| [`MetriplecticMHDClebsch`](@ref) | Axisymmetric ``(R, Z)`` `Free()`/`Dirichlet()`, ``d\mu = dR\,dZ / R`` | ``(m, \tilde{s}, \alpha, \lambda, \Phi)`` | Canonical symplectic structure, energy ``H``, mass ``M``, Noether-momentum entropy ``S`` | [`MetriplecticMHDPreconditioner`](@ref) |
| [`MetriplecticMHDAugmentedClebsch`](@ref) | Axisymmetric ``(R, Z)`` `Free()`/`Dirichlet()`, ``d\mu = dR\,dZ / R`` | ``(m, \tilde{s}, a, b, \alpha, \lambda, \pi_a, \pi_b, \Phi)`` | Exact First Law ``H``, mass ``M``, ``\Delta S \ge 0``, ``\{a, b\} \equiv 1``, [`reinitialize_labels!`](@ref) | [`MetriplecticMHDPreconditioner`](@ref) |

## Architecture

The package is organized into four decoupled layers:

1. **Field spaces and brackets:** [`FieldSpace`](@ref), [`MultiFieldSpace`](@ref),
   [`FieldLayout`](@ref), [`field_view`](@ref), and the totally antisymmetric matrix-free
   [`CyclicBracket`](@ref) (with non-conservative [`RawBracket`](@ref) as a control) built on
   `SimpleSplines.TensorProductBasis`.
2. **Models and dissipation:** [`AbstractFieldModel`](@ref), [`ReducedMHD`](@ref) (with
   optional Casimir-preserving [`DoubleBracketDissipation`](@ref)), [`IdealMHD`](@ref),
   [`InertialMHD`](@ref), [`ToroidalMHDPotential`](@ref) (with optional axisymmetric
   [`ToroidalMHDDissipation`](@ref)), [`ToroidalMHDClebsch`](@ref), the thermodynamically
   consistent metriplectic reduced MHD family ([`MetriplecticMHDVelocity`](@ref),
   [`MetriplecticMHDPotential`](@ref), [`MetriplecticMHDClebsch`](@ref),
   [`MetriplecticMHDAugmentedClebsch`](@ref)) with composable
   [`AbstractMetriplecticDissipation`](@ref) operators ([`JorekViscosity`](@ref),
   [`NewtonianViscosity`](@ref), [`OnsagerDiffusion`](@ref),
   [`MetriplecticDoubleBracket`](@ref), [`GlobalRelaxation`](@ref),
   [`StateDependentClosure`](@ref), [`ConvexDissipationPotential`](@ref),
   [`CompositeDissipation`](@ref)), weak magnetic potential reconstruction
   [`reconstruct_potential`](@ref), weak momentum-map projection [`momentum_map`](@ref),
   Leray projection [`leray_project!`](@ref), Onsager–Casimir [`time_reversal!`](@ref),
   exact discrete [`invariants`](@ref), and pre-flight [`verify_structure`](@ref).
3. **Time integrators, predictors, and preconditioners:** [`ImplicitMidpoint`](@ref),
   [`GaussLegendreRK`](@ref) (``s \in \{1, 2, 3\}``), polarized [`DiscreteGradient`](@ref),
   [`MetriplecticStrangSplitting`](@ref), standalone metriplectic substeps and positivity
   solvers ([`viscous_substep!`](@ref), [`logmean_heat_step!`](@ref),
   [`dual_mass_heat_step!`](@ref)), warm-start predictors ([`PreviousState`](@ref),
   [`LinearExtrapolation`](@ref), [`HermiteExtrapolation`](@ref)), persistent
   [`IntegratorCache`](@ref) stepping via [`init_integrator`](@ref), [`step!`](@ref),
   [`integrate!`](@ref), and [`reset!`](@ref), and physics-based right preconditioners
   ([`ChaconPreconditioner`](@ref), [`IdealMHDPreconditioner`](@ref),
   [`InertialMHDPreconditioner`](@ref), [`ToroidalMHDPreconditioner`](@ref),
   [`MetriplecticMHDPreconditioner`](@ref)).
4. **Benchmarks, I/O, and plotting:** sixteen canonical benchmark initial-condition
   constructors across all model families (including [`blob_metriplectic_mhd`](@ref) and
   [`multi_blob_metriplectic_mhd`](@ref)), self-contained [`RMHDCheckpoint`](@ref) HDF5
   serialization ([`h5save`](@ref), [`h5load`](@ref)), and weak-dependency `CairoMakie`
   diagnostic plotting ([`plot_fields`](@ref), [`plot_invariants`](@ref),
   [`plot_reconnection_growth`](@ref)).

## Installation

`Magnetohydrodynamics.jl` targets Julia 1.13+ and depends on `SimpleSplines`, `PoissonSolvers`,
`GeometricBase`, `GeometricSolvers`, and `HDF5` (plus optional `CairoMakie` for plotting).
Install from the repository URL in Pkg mode:

```julia
using Pkg
Pkg.add(url = "https://github.com/JuliaPlasma/Magnetohydrodynamics.jl")
```

## Quickstart

```jldoctest home_quickstart
julia> B = BSplineBasis(UniformMesh(8, 0.0 .. 2π), 2, Periodic()) ⊗
           BSplineBasis(UniformMesh(8, 0.0 .. 2π), 2, Periodic());

julia> model = ReducedMHD(FieldSpace(B); de = 0.2, formulation = :reduced);

julia> u0 = orszag_tang(model);

julia> cache = init_integrator(
           model, ImplicitMidpoint(), u0, 0.05;
           predictor = LinearExtrapolation(), f_abstol = 1e-12
       );

julia> res = integrate!(cache, 3);

julia> iv0, iv1 = invariants(model, u0), invariants(model, cache.u);

julia> res.converged && abs(iv1.energy - iv0.energy) / abs(iv0.energy) < 1e-11
true
```

## Documentation Guide

- **Mathematical Formulation:** Read the derivations for
  [Field Spaces & Brackets](@ref theory-fields-brackets),
  [Reduced MHD](@ref theory-rmhd),
  [Ideal & Inertial MHD](@ref theory-incompressible-mhd),
  [Toroidal MHD](@ref theory-toroidal-mhd),
  [Metriplectic Reduced MHD](@ref theory-metriplectic-mhd), and
  [Integrators & Solvers](@ref theory-integrators-solvers).
- **Manual:** Follow the workflow guides in
  [Getting Started](@ref manual-getting-started),
  [Reduced MHD](@ref rmhd-manual),
  [Ideal & Inertial MHD](@ref incompressible-mhd-manual),
  [Toroidal MHD](@ref toroidal-mhd-manual),
  [Metriplectic Reduced MHD](@ref metriplectic-mhd-manual), and
  [Benchmarks, I/O & Plotting](@ref manual-benchmarks-io).
- **Library:** Look up exact signatures and behavior in
  [Field Spaces & Brackets](@ref library-fields),
  [Models & Dissipation](@ref library-models),
  [Integrators & Solvers](@ref library-integrators-solvers), and
  [Benchmarks, I/O & Plotting](@ref library-benchmarks-io).
- **References:** See the verified [References](@ref references-page) bibliography.
