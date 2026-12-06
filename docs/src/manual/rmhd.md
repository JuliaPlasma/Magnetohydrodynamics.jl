```@meta
CurrentModule = Magnetohydrodynamics
DocTestSetup = quote
    using GeometricSolvers
    using Magnetohydrodynamics
    using SimpleSplines
end
```

# [Reduced MHD](@id rmhd-manual)

This manual describes practical workflows in `Magnetohydrodynamics.jl` for two-dimensional
Ideal (``d_e = 0``) and Inertial (``d_e > 0``) Reduced Magnetohydrodynamics (RMHD). For
complete derivations, formal Lagrangians, and conservation proofs, see
[Field Spaces & Brackets](@ref theory-fields-brackets) and
[Reduced MHD Theory](@ref theory-rmhd).

## Field Spaces and Brackets

Every scalar field lives in a [`FieldSpace`](@ref) wrapping a two-dimensional
`SimpleSplines.TensorProductBasis`, its tensor-product Gauss–Legendre quadrature, its
factored `KroneckerMass` operator, and precomputed 1D sparse basis tabulations (`X0`, `X1`,
`Y0`, `Y1`) and materialized transposes. Optional quadrature weights (`weight`) and
background coefficient matrices (`lift`) are supported directly by [`FieldSpace`](@ref).

Multi-field models assemble scalar spaces into a [`MultiFieldSpace`](@ref) separating
[`dynamical_fields`](@ref) from [`algebraic_fields`](@ref). A [`FieldLayout`](@ref) maps
named fields to contiguous slices of a flat state vector, and [`field_view`](@ref) returns
zero-allocation 2D reshaped views into that flat buffer.

Nonlinear Poisson brackets are evaluated matrix-free via [`CyclicBracket`](@ref), which
forms the totally antisymmetric cyclically averaged trilinear form ``\bar{T}(a, b, c)``.
[`bracket!`](@ref) evaluates the weak-form bracket residual in ``O(p^2 N)`` operations with
zero allocations, [`bracket_jvp!`](@ref) computes its exact analytic directional derivative,
and [`trilinear_form`](@ref) evaluates ``\bar{T}(a, b, c)`` directly. [`RawBracket`](@ref)
omits cyclic averaging and serves as a non-conservative control.

## Constructing Ideal and Inertial `ReducedMHD` Models

[`ReducedMHD`](@ref) discretizes 2D Ideal (``d_e = 0``) and Inertial (``d_e > 0``) RMHD in
two algebraically equivalent formulations:

- `formulation = :reduced`: two dynamical fields `(:omega, :psi_bar)` and no algebraic
  fields (`has_gauge(model) == false`). Elliptic relations are eliminated via fast 2D spline
  Poisson (`PoissonSolvers.PoissonSolverSpline`) and Helmholtz
  (`PoissonSolvers.HelmholtzSolverSpline`) solves.
- `formulation = :coupled`: four fields with dynamical `(:omega, :psi)` and algebraic
  `(:phi, :j)`. On doubly periodic spaces, a scalar Lagrange multiplier ``\lambda`` is
  appended (`has_gauge(model) == true`, `state_length == 4 * nbasis + 1`) to enforce
  ``\int_\Omega \phi\,dx\,dy = 0``. On homogeneous Dirichlet spaces, no gauge slot is
  needed (`has_gauge(model) == false`).

Models satisfy the [`AbstractFieldModel`](@ref) contract: [`field_space`](@ref),
[`layout`](@ref), [`state_length`](@ref), [`has_gauge`](@ref), [`mass_apply!`](@ref),
[`residual!`](@ref), [`jvp!`](@ref), and [`project_constraints!`](@ref). Exact discrete
diagnostics are computed by [`invariants`](@ref), and pre-flight structural checks—JVP
accuracy, bracket antisymmetry, elliptic consistency, and semi-discrete invariant rates—are
provided by [`verify_structure`](@ref).

```jldoctest rmhd_model
julia> B = BSplineBasis(UniformMesh(8, 0.0 .. 2π), 2, Periodic()) ⊗
           BSplineBasis(UniformMesh(8, 0.0 .. 2π), 2, Periodic());

julia> space = FieldSpace(B);

julia> m_red = ReducedMHD(space; de = 0.2, formulation = :reduced);

julia> m_cpl = ReducedMHD(space; de = 0.2, formulation = :coupled);

julia> u_red = orszag_tang(m_red);

julia> u_cpl = orszag_tang(m_cpl);

julia> (state_length(m_red), has_gauge(m_red), state_length(m_cpl), has_gauge(m_cpl))
(128, false, 257, true)

julia> verify_structure(m_red, u_red).passed && verify_structure(m_cpl, u_cpl).passed
true
```

## Symplectic Time Integration and Predictors

Time stepping uses [`ImplicitMidpoint`](@ref) or [`GaussLegendreRK`](@ref)
(``s \in \{1, 2, 3\}``) paired with an [`AbstractPredictor`](@ref) ([`PreviousState`](@ref),
[`LinearExtrapolation`](@ref), or [`HermiteExtrapolation`](@ref)). [`init_integrator`](@ref)
allocates a persistent [`IntegratorCache`](@ref); warm steps via [`step!`](@ref) and
multi-step runs via [`integrate!`](@ref) allocate zero bytes with matrix-free `GMRES`, and
[`reset!`](@ref) restores deterministic initial state.

```jldoctest rmhd_integrator
julia> B = BSplineBasis(UniformMesh(8, 0.0 .. 2π), 2, Periodic()) ⊗
           BSplineBasis(UniformMesh(8, 0.0 .. 2π), 2, Periodic());

julia> model = ReducedMHD(FieldSpace(B); de = 0.2, formulation = :reduced);

julia> u0 = orszag_tang(model);

julia> cache = init_integrator(
           model, ImplicitMidpoint(), u0, 0.05;
           predictor = LinearExtrapolation(), f_abstol = 1e-12
       );

julia> res = integrate!(cache, 5);

julia> inv0, inv1 = invariants(model, u0), invariants(model, cache.u);

julia> res.converged && res.steps == 5 &&
       abs(inv1.energy - inv0.energy) / abs(inv0.energy) < 1e-11 &&
       abs(inv1.psi_l2 - inv0.psi_l2) / abs(inv0.psi_l2) < 1e-11 &&
       abs(inv1.cross_helicity - inv0.cross_helicity) < 1e-11
true
```

## Casimir-Preserving Double-Bracket Dissipation

Attach selective energy decay with `dissipation = DoubleBracketDissipation(nu)`
([`DoubleBracketDissipation`](@ref), subtype of [`AbstractDissipation`](@ref)). For
``\nu > 0``, total energy decreases monotonically while all discrete Casimirs (``C_{L^2}``,
``C_{\mathrm{CH}}``, ``C_{\mathrm{MH}}``, and circulation on periodic domains) remain
conserved to solver tolerance; setting `dissipation = nothing` or ``\nu = 0`` incurs zero
workspace and runtime overhead.

```jldoctest rmhd_double_bracket
julia> B = BSplineBasis(UniformMesh(8, 0.0 .. 2π), 2, Periodic()) ⊗
           BSplineBasis(UniformMesh(8, 0.0 .. 2π), 2, Periodic());

julia> model = ReducedMHD(
           FieldSpace(B);
           de = 0.2,
           formulation = :reduced,
           dissipation = DoubleBracketDissipation(1e-2)
       );

julia> u0 = orszag_tang(model);

julia> cache = init_integrator(model, ImplicitMidpoint(), u0, 0.05; f_abstol = 1e-12);

julia> res = integrate!(cache, 4);

julia> iv0, iv1 = invariants(model, u0), invariants(model, cache.u);

julia> res.converged && iv1.energy < iv0.energy &&
       abs(iv1.psi_l2 - iv0.psi_l2) / abs(iv0.psi_l2) < 1e-11 &&
       abs(iv1.cross_helicity - iv0.cross_helicity) < 1e-11
true
```

## Physics-Based Preconditioning

For large grids and stiff Alfvén CFL steps, [`ChaconPreconditioner`](@ref) acts as a
physics-based right preconditioner inside `GeometricSolvers.GMRES`. It extends
`GeometricSolvers.refresh!` and `GeometricSolvers.apply_preconditioner!` for both
`:reduced` and `:coupled` formulations, Ideal (``d_e = 0``) and Inertial (``d_e > 0``)
models, on periodic and homogeneous Dirichlet spaces.

All buffers are owned by the preconditioner, so `apply_preconditioner!` allocates zero bytes
after `refresh!`. Small-grid direct reference solves are also available via
`GeometricSolvers.UMFPACKFactorization()` or `GeometricSolvers.LUFactorization()`.

```jldoctest rmhd_preconditioner
julia> B = BSplineBasis(UniformMesh(12, 0.0 .. 2π), 2, Periodic()) ⊗
           BSplineBasis(UniformMesh(12, 0.0 .. 2π), 2, Periodic());

julia> model = ReducedMHD(FieldSpace(B); de = 0.2, formulation = :reduced);

julia> u0 = orszag_tang(model);

julia> pc = ChaconPreconditioner(model);

julia> ls = GMRES(;
           maxiter = 100, restart = 50, flexible = true,
           forcing = EisenstatWalkerChoice2(), preconditioner = pc
       );

julia> cache = init_integrator(
           model, ImplicitMidpoint(), u0, 0.05; linsolve = ls, f_abstol = 1e-11
       );

julia> res = integrate!(cache, 3);

julia> res.converged && res.total_jvp_calls > 0
true
```

## Benchmarks, Checkpointing, Plotting, and Scripts

See [Benchmarks, I/O & Plotting](@ref manual-benchmarks-io) for the seven canonical RMHD
benchmark constructors, [`RMHDCheckpoint`](@ref) HDF5 persistence ([`h5save`](@ref) /
[`h5load`](@ref)), the `CairoMakie` diagnostic plotting extension ([`plot_fields`](@ref),
[`plot_invariants`](@ref), [`plot_reconnection_growth`](@ref)), and the four RMHD
verification and scaling scripts in `scripts/`.
