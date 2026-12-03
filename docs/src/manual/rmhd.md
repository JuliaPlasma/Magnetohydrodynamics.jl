```@meta
CurrentModule = Magnetohydrodynamics
DocTestSetup = quote
    using GeometricSolvers
    using Magnetohydrodynamics
    using SimpleSplines
end
```

# [Reduced MHD](@id rmhd-manual)

This manual describes the mathematical formulation, software layers, and workflows of
`Magnetohydrodynamics.jl` for two-dimensional Ideal (``d_e = 0``) and Inertial (``d_e > 0``)
Reduced Magnetohydrodynamics (RMHD).

## Field Spaces and Brackets

Every spatial field lives in a [`FieldSpace`](@ref) wrapping a two-dimensional
`SimpleSplines.TensorProductBasis`, its tensor-product Gauss–Legendre quadrature, its
factored `KroneckerMass` operator, and precomputed 1D sparse basis tabulations (`X0`, `X1`,
`Y0`, `Y1`) and materialized transposes. Optional quadrature weights (`weight`) and
background coefficient matrices (`lift`) are supported directly by [`FieldSpace`](@ref).

Multi-field models assemble scalar spaces into a [`MultiFieldSpace`](@ref) separating
[`dynamical_fields`](@ref) from [`algebraic_fields`](@ref). A [`FieldLayout`](@ref) maps
named fields to contiguous slices of a flat state vector, and [`field_view`](@ref) returns
zero-allocation 2D reshaped views into that flat buffer.

Nonlinear Poisson brackets are evaluated matrix-free via [`CyclicBracket`](@ref), which
forms the cyclically averaged trilinear form

```math
\bar{T}(a, b, c) = \frac{1}{3}\bigl(T(a, b, c) + T(b, c, a) + T(c, a, b)\bigr),
\qquad
T(a, b, c) = \iint_\Omega a\,(\partial_x b\,\partial_y c - \partial_y b\,\partial_x c)\,dx\,dy.
```

Because ``\bar{T}`` is totally antisymmetric for every B-spline degree, mesh grading, and
quadrature rule, semi-discrete energy and quadratic Casimirs are conserved exactly.
[`bracket!`](@ref) evaluates the weak-form bracket residual in ``O(p^2 N)`` operations with
zero allocations, [`bracket_jvp!`](@ref) computes its exact analytic directional derivative,
and [`trilinear_form`](@ref) evaluates ``\bar{T}(a, b, c)`` directly. [`RawBracket`](@ref)
omits cyclic averaging and serves as a non-conservative control.

## Ideal and Inertial Reduced MHD

[`ReducedMHD`](@ref) discretizes the 2D Inertial Reduced MHD system for vorticity
``\omega = -\Delta\phi``, magnetic flux ``\psi``, canonical magnetic flux
``\bar{\psi} = \psi + d_e^2 j``, and current density ``j = -\Delta\psi``:

```math
\partial_t \omega + \{\phi, \omega\} = \{\psi, j\}, \qquad
\partial_t \bar{\psi} + \{\phi, \bar{\psi}\} = 0.
```

Setting `de = 0` recovers Ideal RMHD (``\bar{\psi} = \psi``). Two formulations are
available:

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
diagnostics are computed by [`invariants`](@ref), which returns total energy, magnetic,
kinetic, and inertial energy components, magnetic helicity, ``\psi`` ``L^2`` Casimir, cross
helicity, and circulation. Pre-flight structural checks—JVP accuracy, bracket
antisymmetry, and semi-discrete invariant rates—are provided by [`verify_structure`](@ref).

Optional Casimir-preserving energy decay is attached via
`dissipation = DoubleBracketDissipation(nu)` ([`DoubleBracketDissipation`](@ref), subtype
of [`AbstractDissipation`](@ref)). For ``\nu > 0``, double-bracket dissipation strictly
decreases total energy while preserving all discrete Casimirs to solver tolerance; setting
`dissipation = nothing` or ``\nu = 0`` incurs zero workspace and runtime overhead.

```jldoctest rmhd_model
julia> B = BSplineBasis(UniformMesh(8, 0.0 .. 2π), 2, Periodic()) ⊗
           BSplineBasis(UniformMesh(8, 0.0 .. 2π), 2, Periodic());

julia> space = FieldSpace(B);

julia> model = ReducedMHD(space; de = 0.2, formulation = :reduced);

julia> u0 = orszag_tang(model);

julia> state_length(model) == 2 * length(space) && !has_gauge(model)
true

julia> report = verify_structure(model, u0);

julia> report.passed
true
```

## Time Integrators and Predictors

Time stepping is decoupled from the spatial model through [`AbstractTimeIntegrator`](@ref):

- [`ImplicitMidpoint`](@ref): one-stage, second-order symplectic implicit midpoint method
  (`stages(ImplicitMidpoint()) == 1`).
- [`GaussLegendreRK`](@ref): ``s``-stage symplectic, A-stable Gauss–Legendre Runge–Kutta
  methods of classical order ``2s`` for ``s \in \{1, 2, 3\}`` (`stages(GaussLegendreRK(s)) == s`).

Initial guesses for each nonlinear solve are generated by an [`AbstractPredictor`](@ref):
[`PreviousState`](@ref), [`LinearExtrapolation`](@ref), or [`HermiteExtrapolation`](@ref).
[`init_integrator`](@ref) allocates a persistent [`IntegratorCache`](@ref) holding the
`GeometricSolvers.Newton` solver, predictor history, and scratch arrays. Warm steps via
[`step!`](@ref) and multi-step runs via [`integrate!`](@ref) allocate zero bytes with
matrix-free `GMRES`, and [`reset!`](@ref) restores deterministic initial state.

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
       abs(inv1.psi_l2 - inv0.psi_l2) / abs(inv0.psi_l2) < 1e-11
true
```

## Physics-Based Preconditioning

For large grids and stiff Alfvén CFL steps, [`ChaconPreconditioner`](@ref) acts as a
physics-based right preconditioner inside `GeometricSolvers.GMRES`. It extends
`GeometricSolvers.refresh!` and `GeometricSolvers.apply_preconditioner!` for both
`:reduced` and `:coupled` formulations, Ideal (``d_e = 0``) and Inertial (``d_e > 0``)
models, on periodic and homogeneous Dirichlet spaces.

Each Jacobi iteration solves the SPD Alfvén Schur complement via matrix-free preconditioned
conjugate gradients preconditioned by `model.mass_solver` (``d_e = 0``) or
`model.helmholtz_solver` (``d_e > 0``). All buffers are owned by the preconditioner, so
`apply_preconditioner!` allocates zero bytes after `refresh!`. Small-grid direct reference
solves are also available via `GeometricSolvers.UMFPACKFactorization()`.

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

## Benchmark Initial Conditions

[`project_l2`](@ref) computes exact ``L^2`` spline projections of 2D callables or
quadrature-grid matrices onto a [`FieldSpace`](@ref), and [`project_initial_condition`](@ref)
constructs constraint-consistent RMHD initial state vectors from ``(\phi, \psi)`` callables.
Seven standard RMHD benchmarks are provided:

| Constructor | Canonical domain | Description |
|:--|:--|:--|
| [`orszag_tang`](@ref) | ``[0, 2\pi]^2`` | Doubly periodic Orszag–Tang vortex |
| [`alfven_wave`](@ref) | ``[0, 2]^2`` | Travelling Alfvén wave ``\cos(k_x x)`` |
| [`island_coalescence`](@ref) | ``[-0.5, 0.5]^2`` | Magnetic island coalescence instability |
| [`current_sheet`](@ref) | ``[-\pi, \pi]^2`` | Harris sheet with 22-mode Fourier ``\psi_0 / \cosh^2(x)`` |
| [`collisionless_reconnection`](@ref) | ``[-\pi, \pi]^2`` | Inertial tearing-mode sheet (default ``d_e = 0.2``) |
| [`lamb_dipole`](@ref) | ``[-1, 1]^2`` | Lamb–Chaplygin vortex dipole (pure-Julia ``J_0, J_1``) |
| [`loop_advection`](@ref) | ``[-1, 1] \times [-0.5, 0.5]`` | Advected magnetic flux loop |

## HDF5 Checkpoint and Restart I/O

[`RMHDCheckpoint`](@ref) bundles a [`ReducedMHD`](@ref) model, time grid, state matrix, and
per-snapshot [`invariants`](@ref) records. [`h5save`](@ref) and [`h5load`](@ref) extend
`GeometricBase.h5save` and `GeometricBase.h5load` for [`FieldSpace`](@ref),
[`ReducedMHD`](@ref), and [`RMHDCheckpoint`](@ref), persisting schema version, full spline
basis metadata (mesh family, breakpoints, degree, boundary conditions, quadrature order,
lift, and weights), model parameters, trajectory states, and invariants. Missing or corrupt
schema or basis metadata raises `ArgumentError`.

```jldoctest rmhd_io
julia> B = BSplineBasis(UniformMesh(8, 0.0 .. 2π), 2, Periodic()) ⊗
           BSplineBasis(UniformMesh(8, 0.0 .. 2π), 2, Periodic());

julia> model = ReducedMHD(FieldSpace(B); de = 0.2, formulation = :reduced);

julia> u0 = orszag_tang(model);

julia> ckpt = RMHDCheckpoint(model, 0.0, u0);

julia> ok = mktempdir() do dir
           path = joinpath(dir, "state.h5")
           h5save(path, ckpt)
           loaded = h5load(RMHDCheckpoint, path)
           length(loaded) == 1 && isapprox(loaded.states, ckpt.states; rtol = 16 * eps(Float64))
       end;

julia> ok
true
```

## Diagnostic Plotting

Diagnostic plotting lives in the `CairoMakie` weak-dependency package extension. Load
`CairoMakie` (`using CairoMakie`) to enable:

- [`plot_fields`](@ref): 2D heatmap and contour panels for `(:omega, :psi, :phi, :j)` from
  a `(model, u)` pair or an [`RMHDCheckpoint`](@ref).
- [`plot_invariants`](@ref): normalized or absolute invariant drift traces over time.
- [`plot_reconnection_growth`](@ref): perturbation amplitude and instantaneous exponential
  growth rate ``\gamma(t)``.

## Verification and Benchmark Scripts

Quantitative physics verification and solver benchmark scripts live in `scripts/` with
their own `scripts/Project.toml`:

- `scripts/verify_alfven_dispersion.jl`: verifies linear Alfvén-wave phase speed
  convergence across spline degrees ``p \in \{1, 2, 3, 4\}`` (comparing semi-discrete
  eigenmodes, closed-form diagonal Padé dispersion, and direct 1D implicit-midpoint time
  stepping against the finite-difference reference ``0.9901``), and checks 2D periodic
  `ReducedMHD` energy and cross-helicity conservation on a dynamic Alfvénic perturbation
  over a sheared periodic background.
- `scripts/verify_reconnection_growth.jl`: runs the ``d_e = 0.2`` collisionless tearing
  mode, extracts ``\gamma(k, d_e)``, writes an [`RMHDCheckpoint`](@ref), and renders
  growth, invariant, and field diagnostics.
- `scripts/degree_convergence.jl`: verifies spatial ``L^2`` convergence order
  ``\ge p + 1`` across ``p \in \{1, 2, 3, 4\}``.
- `scripts/benchmark_preconditioner.jl`: benchmarks [`ChaconPreconditioner`](@ref) with
  flexible `GMRES` against unpreconditioned `GMRES` and `UMFPACKFactorization` (including
  both `:reduced` and `:coupled` small-grid comparisons) across grid resolutions for
  ``d_e \in \{0, 0.2\}``.

Every script accepts `--runs-dir <path>` or `--runs-dir=<path>` (default `runs/` in the
current working directory) for numerical data (`.csv`, `.h5`) and `--results-dir <path>`
or `--results-dir=<path>` (default `results/` in the current working directory) for
rendered figures and markdown reports.
