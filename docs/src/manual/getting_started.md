```@meta
CurrentModule = Magnetohydrodynamics
DocTestSetup = quote
    using GeometricSolvers
    using Magnetohydrodynamics
    using SimpleSplines
end
```

# [Getting Started](@id manual-getting-started)

Every simulation in `Magnetohydrodynamics.jl` follows the same five-step workflow regardless
of whether you run [`ReducedMHD`](@ref), [`IdealMHD`](@ref), [`InertialMHD`](@ref),
[`ToroidalMHDPotential`](@ref), or [`ToroidalMHDClebsch`](@ref).

## The Five-Step Workflow

1. **Choose a 2D B-spline geometry** using `SimpleSplines` (`UniformMesh` or `GradedMesh`,
   `BSplineBasis`, and tensor product `⊗`).
2. **Construct a model** implementing [`AbstractFieldModel`](@ref) (with optional dissipation
   such as [`DoubleBracketDissipation`](@ref) or [`ToroidalMHDDissipation`](@ref)).
3. **Construct an initial state** using a built-in benchmark constructor or
   [`project_l2`](@ref) / [`project_initial_condition`](@ref), and check structural
   identities with [`verify_structure`](@ref).
4. **Configure an integrator and linear solver** with [`init_integrator`](@ref), choosing
   an [`AbstractTimeIntegrator`](@ref), an [`AbstractPredictor`](@ref), and optionally a
   physics-based preconditioner inside `GeometricSolvers.GMRES`.
5. **Advance and diagnose** using [`step!`](@ref) or [`integrate!`](@ref), inspect fields
   via [`field_view`](@ref), and track exact discrete conservation via [`invariants`](@ref).

```jldoctest getting_started_workflow
julia> B = BSplineBasis(UniformMesh(8, 0.0 .. 2π), 2, Periodic()) ⊗
           BSplineBasis(UniformMesh(8, 0.0 .. 2π), 2, Periodic());

julia> model = ReducedMHD(FieldSpace(B); de = 0.0, formulation = :reduced);

julia> u0 = orszag_tang(model);

julia> report = verify_structure(model, u0);

julia> cache = init_integrator(
           model, GaussLegendreRK(2), u0, 0.05;
           predictor = HermiteExtrapolation(), f_abstol = 1e-12
       );

julia> res = integrate!(cache, 4);

julia> iv0, iv1 = invariants(model, u0), invariants(model, cache.u);

julia> omega = field_view(cache.u, layout(model), :omega);

julia> report.passed && res.converged && size(omega) == (8, 8) &&
       abs(iv1.energy - iv0.energy) / abs(iv0.energy) < 1e-11
true
```

## Choosing a Model, Integrator, and Solver

### Selecting a Model

- Use [`ReducedMHD`](@ref) for 2D slab vorticity/flux dynamics with ``d_e \ge 0``. Prefer
  `formulation = :reduced` (2 fields) for minimum state size and fastest elliptic elimination,
  or `formulation = :coupled` (4 fields) when testing coupled DAE solvers or `ForwardDiff`
  differentiation through `residual!`.
- Use [`IdealMHD`](@ref) or [`InertialMHD`](@ref) for primitive-variable incompressible MHD
  in compatible de Rham differential-form spaces ``(V, B, P)`` or ``(V, \bar{B}, B, P)``.
- Use [`ToroidalMHDPotential`](@ref) for axisymmetric toroidal plasma-blob dynamics (ideal or
  dissipative with [`ToroidalMHDDissipation`](@ref)) and [`ToroidalMHDClebsch`](@ref) for canonical
  Hamiltonian Clebsch studies and weak [`momentum_map`](@ref) diagnostics.

### Selecting a Time Integrator

- [`ImplicitMidpoint`](@ref): 1-stage, 2nd-order symplectic method. Conserves all linear
  and quadratic invariants of [`ReducedMHD`](@ref), [`IdealMHD`](@ref), and
  [`InertialMHD`](@ref) to solver tolerance.
- [`GaussLegendreRK`](@ref)`(s)` (``s \in \{1, 2, 3\}``): higher-order symplectic methods
  of classical order ``2s`` (2, 4, or 6) with exact conservation of quadratic invariants.
- [`DiscreteGradient`](@ref): 1-stage, 2nd-order symmetric method that conserves exact
  non-quadratic total energy ``H = K + U`` (plus mass and quadratic Casimirs) on
  [`ToroidalMHDPotential`](@ref) and [`ToroidalMHDClebsch`](@ref), and reduces to
  [`ImplicitMidpoint`](@ref) on quadratic-energy models.

### Selecting a Preconditioner and Precision

- On coarse grids (e.g. ``8 \times 8`` to ``16 \times 16``), default unpreconditioned
  matrix-free `GMRES` converges rapidly. For larger grids or stiff Alfvén / viscous steps,
  attach the model's matching right preconditioner ([`ChaconPreconditioner`](@ref),
  [`IdealMHDPreconditioner`](@ref), [`InertialMHDPreconditioner`](@ref), or
  [`ToroidalMHDPreconditioner`](@ref)) to `GMRES(; flexible = true, forcing = EisenstatWalkerChoice2(), preconditioner = pc)`.
- Every model, integrator, preconditioner, and benchmark supports both `Float64` and
  `Float32` automatically based on the element type of the input B-spline mesh/basis
  (for example `UniformMesh(16, 0.0f0 .. Float32(2π))`). Adjust `f_abstol` appropriately for
  `Float32` (for example `1f-6`).
- All hot-path objects (`FieldSpace`, brackets, models, preconditioners, and
  `IntegratorCache`) own preallocated scratch buffers so warm steps allocate zero bytes on
  matching `Vector{T}` buffers. Because buffers are reused in place, **one instance belongs
  to one task**.
