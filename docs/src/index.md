```@meta
CurrentModule = Magnetohydrodynamics
```

# Magnetohydrodynamics.jl

`Magnetohydrodynamics.jl` implements structure-preserving B-spline Galerkin models,
symplectic and discrete-gradient time integrators, physics-based preconditioners, benchmark
initial conditions, HDF5 checkpoint/restart I/O, and diagnostic plotting for two-dimensional
Ideal and Inertial Reduced Magnetohydrodynamics (RMHD), primitive-variable Ideal and Inertial
Magnetohydrodynamics (MHD), and axisymmetric toroidal potential-form and canonical Clebsch
SNO-MHD.

## Architecture

The package is organized into four decoupled layers:

1. **Field spaces and brackets:** [`FieldSpace`](@ref), [`MultiFieldSpace`](@ref),
   [`FieldLayout`](@ref), and the totally antisymmetric matrix-free [`CyclicBracket`](@ref)
   (with non-conservative [`RawBracket`](@ref) as a must-fail control) built on
   `SimpleSplines.TensorProductBasis`.
2. **Models and dissipation:** [`AbstractFieldModel`](@ref), [`ReducedMHD`](@ref) in both
   reduced 2-field ``(\omega, \bar{\psi})`` and coupled 4-field
   ``(\omega, \psi, \phi, j)`` formulations for arbitrary electron skin depth ``d_e \ge 0``,
   [`IdealMHD`](@ref) in primitive differential-form variables ``(V, B, P)`` and
   [`InertialMHD`](@ref) in coupled primitive variables ``(V, \bar{B}, B, P)`` for electron
   skin depth ``d_e \ge 0`` on `SimpleSplines.DeRhamComplex`, [`SNOMHDPotential`](@ref) for
   axisymmetric toroidal potential-form SNO-MHD ``(m, \sigma, \zeta, \Phi)`` (with optional
   composable [`SNODissipation`](@ref)) and
   [`SNOMHDClebsch`](@ref) for canonical Clebsch SNO-MHD ``(m, \sigma, \alpha, \beta, \Phi)``
   on `Free()`/`Dirichlet()` B-spline spaces with measure ``dR\,dZ / R``, weak momentum-map
   projection [`momentum_map`](@ref), optional
   Casimir-preserving [`DoubleBracketDissipation`](@ref), weak magnetic potential
   reconstruction [`reconstruct_potential`](@ref), discrete [`invariants`](@ref), and
   pre-flight [`verify_structure`](@ref).
3. **Time integrators and predictors:** [`ImplicitMidpoint`](@ref),
   [`GaussLegendreRK`](@ref) (``s \in \{1, 2, 3\}``), polarized [`DiscreteGradient`](@ref)
   for exact conservation of non-quadratic energy, and warm-start predictors
   ([`PreviousState`](@ref), [`LinearExtrapolation`](@ref), [`HermiteExtrapolation`](@ref))
   advancing through persistent `GeometricSolvers.Newton` caches via [`init_integrator`](@ref),
   [`step!`](@ref), [`integrate!`](@ref), and [`reset!`](@ref).
4. **Preconditioners, benchmarks, I/O, and plotting:** [`ChaconPreconditioner`](@ref),
   [`IdealMHDPreconditioner`](@ref), [`InertialMHDPreconditioner`](@ref), and
   [`SNOMHDPreconditioner`](@ref) for flexible `GMRES` convergence, seven canonical RMHD
   benchmarks ([`orszag_tang`](@ref), [`alfven_wave`](@ref), [`island_coalescence`](@ref),
   [`current_sheet`](@ref), [`collisionless_reconnection`](@ref), [`lamb_dipole`](@ref),
   [`loop_advection`](@ref)), four primitive Ideal MHD benchmarks
   ([`alfven_wave_ideal_mhd`](@ref), [`orszag_tang_ideal_mhd`](@ref),
   [`loop_advection_ideal_mhd`](@ref), [`current_sheet_ideal_mhd`](@ref)), the primitive
   Inertial MHD reconnection benchmark ([`reconnection_inertial_mhd`](@ref)), the SNO-MHD
   single- and multi-blob benchmarks ([`blob_sno_mhd`](@ref),
   [`multi_blob_sno_mhd`](@ref)), self-contained
   [`RMHDCheckpoint`](@ref) HDF5 serialization via [`h5save`](@ref)/[`h5load`](@ref), and
   weak-dependency `CairoMakie` diagnostic plots ([`plot_fields`](@ref),
   [`plot_invariants`](@ref), [`plot_reconnection_growth`](@ref)).

## Documentation Guide

- Read the [Reduced MHD](@ref rmhd-manual) manual for equations, formulations, solver
  configuration, benchmark problems, HDF5 checkpointing, plotting, and verification scripts.
- Read the [SNO-MHD](@ref sno-mhd-manual) manual for axisymmetric toroidal potential-form
  and canonical Clebsch SNO-MHD, polarized discrete-gradient integration, axisymmetric
  dissipation and wall pinning, viscous Schur preconditioning, and multi-blob benchmarks.
- Browse the [API Reference](@ref api-reference) for every exported type and function.
