```@meta
CurrentModule = Magnetohydrodynamics
DocTestSetup = quote
    using GeometricSolvers
    using Magnetohydrodynamics
    using SimpleSplines
end
```

# [Axisymmetric Toroidal MHD](@id toroidal-mhd-manual)

This manual covers practical workflows for axisymmetric toroidal potential-form and
canonical Clebsch MHD in `Magnetohydrodynamics.jl`: spatial discretization on
`Free()`/`Dirichlet()` B-spline spaces with geometric measure ``d\mu = dR\,dZ / R``,
polarized discrete-gradient integration, composable axisymmetric dissipation with
wall-Dirichlet pinning, viscous Schur preconditioning, and single/multi-blob benchmarks.
For full mathematical derivations and the exact discrete energy conservation proof, see
[Axisymmetric Toroidal MHD Theory](@ref theory-toroidal-mhd).

## Potential-Form and Canonical Clebsch Formulations

Two axisymmetric toroidal MHD models share the same `Free()`/`Dirichlet()` B-spline
geometry and Gauss–Legendre quadrature grid on
``\Omega = [R_{\min}, R_{\max}] \times [Z_{\min}, Z_{\max}]`` with ``R_{\min} > 0``:

- [`ToroidalMHDPotential`](@ref): coupled flat state ``(m, \sigma, \zeta, \Phi)`` with dynamical
  fields ``(m, \sigma) \in V^0_{\mathrm{Free}}`` (carrying ``L^2(\Omega, \mu)`` background
  lifts ``m_{\mathrm{bg}}(R) = n_{\mathrm{bg}} R^2`` and
  ``\sigma_{\mathrm{bg}}(R) = n_{\mathrm{bg}} T_{\mathrm{bg}} R^{2\gamma}`` in
  `FieldSpace.lift`) and vorticity/streamfunction ``(\zeta, \Phi) \in V^0_0`` coupled
  through ``\mathbb{S}_m \hat{\Phi} + \mathbb{M}_{\mu,\mathrm{dir}} \hat{\zeta} = 0``.
- [`ToroidalMHDClebsch`](@ref): canonical Hamiltonian Clebsch formulation in coupled flat state
  ``(m, \sigma, \alpha, \beta, \Phi)`` with dynamical fields
  ``(m, \sigma, \alpha, \beta) \in V^0_{\mathrm{Free}}`` and algebraic ``\Phi \in V^0_0``
  satisfying
  ``\mathbb{S}_m \hat{\Phi} = R_{\mathrm{dir}}^\top(\bar{T}(m, \alpha) + \bar{T}(\sigma, \beta))``.
  The weak momentum-map projection [`momentum_map`](@ref) maps a Clebsch state to canonical
  vorticity ``\hat{\varpi}_h``, matching ``-\hat{\zeta}`` of [`ToroidalMHDPotential`](@ref) at
  ``O(h^{p+1})`` accuracy under mesh refinement.

```jldoctest toroidal_models
julia> mR = UniformMesh(8, 9.5 .. 10.5);

julia> mZ = UniformMesh(8, -0.5 .. 0.5);

julia> pot = ToroidalMHDPotential(mR, mZ, 2);

julia> cl = ToroidalMHDClebsch(mR, mZ, 2);

julia> smooth = ((9.85, 0.05, 0.18, 0.5, 2.0),);

julia> u_cl = blob_toroidal_mhd(cl; blobs = smooth, alpha0 = 0.01, beta0 = 0.01);

julia> varpi = momentum_map(cl, u_cl);

julia> verify_structure(cl, u_cl).passed && size(varpi) == size(field_space(pot)[:zeta])
true
```

## Polarized Discrete-Gradient Integration

Because the axisymmetric toroidal MHD kinetic energy
``K(m, \Phi) = \frac{1}{2}\hat{\Phi}^\top \mathbb{S}_m \hat{\Phi}`` is cubic in
``(m, \Phi)``, [`DiscreteGradient`](@ref) provides a single-stage, symmetric, second-order
time integrator using the polarized kinetic-energy load
``k_{\mathrm{DG}} = \frac{1}{2} R^2 (\nabla\Phi^n \cdot \nabla\Phi^{n+1})``. On ideal
[`ToroidalMHDPotential`](@ref) and [`ToroidalMHDClebsch`](@ref), [`DiscreteGradient`](@ref)
conserves total energy ``H = K + U``, mass, and quadratic Casimirs to solver tolerance
without extra elliptic solves.

```jldoctest toroidal_dg
julia> mR = UniformMesh(8, 9.5 .. 10.5);

julia> mZ = UniformMesh(8, -0.5 .. 0.5);

julia> pot = ToroidalMHDPotential(mR, mZ, 2);

julia> u0 = blob_toroidal_mhd(pot; blobs = ((9.85, 0.05, 0.18, 0.5, 2.0),), phi0 = 0.02);

julia> cache = init_integrator(pot, DiscreteGradient(), u0, 0.02; f_abstol = 1e-12);

julia> res = integrate!(cache, 3);

julia> iv0, iv1 = invariants(pot, u0), invariants(pot, cache.u);

julia> res.converged && abs(iv1.energy - iv0.energy) / abs(iv0.energy) < 1e-11 &&
       abs(iv1.mass - iv0.mass) / abs(iv0.mass) < 1e-11 &&
       abs(iv1.m_l2 - iv0.m_l2) / abs(iv0.m_l2) < 1e-11
true
```

## Axisymmetric Dissipation and Wall Pinning

[`ToroidalMHDDissipation`](@ref) attaches composable axisymmetric particle diffusion (``D \ge 0``),
4th-order symmetric positive-semidefinite viscosity (``\eta \ge 0``), and heat conduction
(``\chi \ge 0``) to [`ToroidalMHDPotential`](@ref):

- When ``D > 0``, boundary DOFs of ``m`` are pinned to `model.space.dynamical.m.lift`,
  interior DOFs carry weak ``-D \int R(\nabla\psi_I \cdot \nabla n)\,dR\,dZ``
  (``n = m R^{-2}``), and the vorticity equation includes the momentum correction
  ``-\mathbb{S}_{\hat{\dot{m}}_{\mathrm{diff}}} \hat{\Phi}`` so pure particle diffusion
  leaves ``\dot{\Phi}_{\mathrm{diff}} = 0``.
- When ``\chi > 0``, boundary DOFs of ``\sigma`` are pinned to
  `model.space.dynamical.sigma.lift` and interior DOFs carry weak
  ``-\chi \int [R^{2\gamma-1}(\nabla\psi_I \cdot \nabla T) + (2\gamma - 2) R^{2\gamma-2}\psi_I \partial_R T]\,dR\,dZ``
  with ``T = (\sigma / m) R^{2-2\gamma}``. Non-positive density ``m \le 0`` is never
  clamped and propagates `NaN` into `GeometricSolvers.NONFINITE` cleanly.
- When ``\eta > 0``, vorticity receives ``+\mathbb{B}_\eta \hat{\Phi}`` with
  ``\mathbb{B}_\eta = \eta\,\mathbb{S}_1\,\mathbb{M}_{R^3,\mathrm{dir}}^{-1}\,\mathbb{S}_1``,
  guaranteeing ``\dot{K}_{\mathrm{visc}} = -\hat{\Phi}^\top \mathbb{B}_\eta \hat{\Phi} \le 0``.
- Setting ``D = \eta = \chi = 0`` allocates no dissipation workspace and reduces
  bit-for-bit to ideal [`ToroidalMHDPotential`](@ref).

## Viscous Schur Preconditioning and Multi-Blob Benchmark

[`ToroidalMHDPreconditioner`](@ref) supports both ideal and dissipative [`ToroidalMHDPotential`](@ref)
(and [`ToroidalMHDClebsch`](@ref)) with zero-allocation `apply_preconditioner!`. When wall
pinning is active (``D > 0`` or ``\chi > 0``), it inverts the upper-triangular pinned
mass+BC blocks exactly. When ``\eta > 0``, it precomputes the 1D ``R^3``-weighted
generalized eigenpairs ``(K_{R,R^3}, M_{R,R^3})`` and ``(K_Z, M_Z)`` to invert the viscous
Schur block ``(\mathbb{S}_m + c\,\mathbb{B}_\eta)`` via congruent density scaling and
back-substitutes ``z_\zeta = \mathbb{M}_{\mu,\mathrm{dir}}^{-1}(r_\zeta + c\,\mathbb{B}_\eta z_\Phi)``.

[`blob_toroidal_mhd`](@ref) constructs single- or custom-blob initial conditions, and
[`multi_blob_toroidal_mhd`](@ref) deterministically samples JOREK/BOUT++ multi-blob interchange
configurations seeded by `MersenneTwister(seed)`. Calling [`invariants`](@ref) returns
`energy`, `kinetic_energy`, `internal_energy`, `mass`, `sigma_integral`, `excess_mass`,
`excess_energy`, `m_l2`, `sigma_l2`, `m_sigma_cross`, plus non-clamped quadrature-grid
positivity diagnostics `min_density`, `min_temperature`, `min_m`, and `min_sigma`.

```jldoctest toroidal_dissipation_precond
julia> mR = UniformMesh(16, 9.5 .. 10.5);

julia> mZ = UniformMesh(16, -0.5 .. 0.5);

julia> diss = ToroidalMHDDissipation(; D = 2e-4, eta = 5e-4, chi = 2e-4);

julia> model = ToroidalMHDPotential(mR, mZ, 2; dissipation = diss);

julia> u0 = multi_blob_toroidal_mhd(model; n_blobs = 3, seed = 42, phi0 = 0.01);

julia> pc = ToroidalMHDPreconditioner(model);

julia> ls = GMRES(;
           maxiter = 100, restart = 50, flexible = true,
           forcing = EisenstatWalkerChoice2(), preconditioner = pc
       );

julia> cache = init_integrator(
           model, DiscreteGradient(), u0, 0.005; linsolve = ls, f_abstol = 1e-11
       );

julia> res = integrate!(cache, 2);

julia> iv = invariants(model, cache.u);

julia> res.converged && iv.min_density > 0 && iv.min_temperature > 0
true
```

## Verification and Example Scripts

The reproducible verification script `scripts/verify_toroidal_mhd.jl` checks ideal
[`ToroidalMHDPotential`](@ref) conservation, [`ToroidalMHDClebsch`](@ref) momentum-map equivalence,
and dissipative multi-blob evolution with positivity diagnostics. It accepts `--runs-dir`
and `--results-dir` (plus `--nr`, `--nz`, `--degree`, `--nt`, `--dt`, `--n-blobs`,
`--seed`, `--D`, `--eta`, `--chi`), writes CSV and HDF5 outputs to `--runs-dir`, and saves a
`CairoMakie` summary figure and markdown report to `--results-dir`:

```sh
julia --startup-file=no --project=scripts scripts/verify_toroidal_mhd.jl \
    --runs-dir=runs --results-dir=results
```

For full benchmark suites with diagnostic snapshot panels, invariant drift plots, and MP4
animations across `ideal_single_blob`, `clebsch_vs_potential`, `dissipative_single_blob`,
and `dissipative_multi_blob`, run `scripts/toroidal_mhd_examples.jl`:

```sh
julia --startup-file=no --project=scripts scripts/toroidal_mhd_examples.jl \
    --runs-dir=runs/toroidal_mhd --results-dir=results/toroidal_mhd
```
