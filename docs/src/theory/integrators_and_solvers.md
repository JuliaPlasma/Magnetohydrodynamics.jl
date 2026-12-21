```@meta
CurrentModule = Magnetohydrodynamics
```

# [Time Integrators, Predictors, and Solvers](@id theory-integrators-solvers)

Time integration and nonlinear/linear solver machinery are completely decoupled from spatial
physics through [`AbstractFieldModel`](@ref). Every spatial model represents a weak
semi-discrete differential-algebraic system

```math
\mathbb{M}_{\mathrm{sys}}\,\dot{u} = r(u),
```

where ``\mathbb{M}_{\mathrm{sys}}`` is block-diagonal (positive definite on dynamical fields
and zero on algebraic constraints and gauge multipliers), exposed via [`mass_apply!`](@ref),
[`residual!`](@ref), [`jvp!`](@ref), and [`project_constraints!`](@ref).

## Symplectic Implicit Runge–Kutta Methods

### Implicit Midpoint (`ImplicitMidpoint`)

[`ImplicitMidpoint`](@ref) is the 1-stage, second-order, A-stable, symmetric symplectic
Gauss–Legendre method (`stages(ImplicitMidpoint()) == 1`). At step ``n \to n + 1`` with step
size ``\Delta t``, it solves the nonlinear system

```math
F(u^{n+1}) := \mathbb{M}_{\mathrm{sys}}(u^{n+1} - u^n)
            - \Delta t\, r\!\left(\frac{u^n + u^{n+1}}{2}\right) = 0,
```

with Jacobian action in direction ``v`` given by

```math
F'(u^{n+1})\,v = \mathbb{M}_{\mathrm{sys}}\,v
               - \frac{\Delta t}{2}\, r'\!\left(\frac{u^n + u^{n+1}}{2}\right) v,
```

followed by [`project_constraints!`](@ref) to enforce algebraic constraints on the accepted
state ``u^{n+1}``.

### Higher-Order Gauss–Legendre Runge–Kutta (`GaussLegendreRK`)

[`GaussLegendreRK`](@ref)`(s)` implements the ``s``-stage symplectic, A-stable, symmetric
Gauss–Legendre collocation Runge–Kutta methods of classical order ``2s`` for
``s \in \{1, 2, 3\}`` (orders 2, 4, and 6; Hairer, Lubich, and Wanner 2006). Let
``(A, b, c)`` be the ``s``-stage Gauss–Legendre Butcher tableau (computed in `BigFloat` and
rounded once to target precision `T`).

To avoid inverting the singular DAE mass matrix ``\mathbb{M}_{\mathrm{sys}}``, the nonlinear
solver solves directly for the stacked internal stages
``U = (U_1, \dots, U_s) \in \mathbb{R}^{s n}``:

```math
F_i(U) := \mathbb{M}_{\mathrm{sys}}(U_i - u^n)
        - \Delta t \sum_{j=1}^s a_{ij}\, r(U_j) = 0, \qquad i = 1, \dots, s.
```

Because ``A`` is invertible for all Gauss–Legendre methods, the end-of-step state is
reconstructed algebraically without any mass solve via ``d^\top = b^\top A^{-1}``:

```math
u^{n+1} = u^n + \sum_{i=1}^s d_i\,(U_i - u^n),
```

followed by [`project_constraints!`](@ref).

### Preservation of Linear and Quadratic Invariants

For any Gauss–Legendre method, the symplecticity matrix
``M_{ij} = b_i a_{ij} + b_j a_{ji} - b_i b_j`` vanishes identically (``M = 0``). For any
quadratic functional ``Q(u) = \frac{1}{2} u^\top S u`` with symmetric ``S`` satisfying
``u^\top S\,\dot{u} = 0`` along the semi-discrete flow (using ``\dot{U}_i = \mathbb{M}^{-1} r(U_i)``
on the constraint manifold), expanding ``Q(u^{n+1}) - Q(u^n)`` in terms of the stage
derivatives ``K_i`` gives

```math
Q(u^{n+1}) - Q(u^n)
= \Delta t \sum_{i=1}^s b_i\, U_i^\top S\, K_i
  - \frac{\Delta t^2}{2} \sum_{i,j=1}^s M_{ij}\, K_i^\top S\, K_j
= 0.
```

Hence [`ImplicitMidpoint`](@ref) and [`GaussLegendreRK`](@ref) conserve every linear and
quadratic invariant of [`ReducedMHD`](@ref), [`IdealMHD`](@ref), and [`InertialMHD`](@ref)
to nonlinear solver tolerance.

## Polarized Discrete Gradient (`DiscreteGradient`)

For models with non-quadratic Hamiltonians—such as the cubic kinetic energy
``K(m, \Phi) = \frac{1}{2}\Phi^\top \mathbb{S}_m \Phi`` of [`ToroidalMHDPotential`](@ref) and
[`ToroidalMHDClebsch`](@ref)—[`DiscreteGradient`](@ref) implements a 1-stage, symmetric,
second-order two-point discrete-gradient step solving

```math
F_{\mathrm{DG}}(u^{n+1}) := \texttt{dg\_residual!}(F, \text{model}, u^n, u^{n+1}, \Delta t) = 0,
```

with exact two-point Jacobian action `dg_jvp!` (Gonzalez 1996; McLachlan, Quispel, and
Robidoux 1999). Models that do not override `dg_residual!` and `dg_jvp!` inherit the
midpoint default, so [`DiscreteGradient`](@ref) reduces identically to
[`ImplicitMidpoint`](@ref) on quadratic-energy models.

## Variable-Step Polynomial Predictors

Before each nonlinear solve, an [`AbstractPredictor`](@ref) computes a warm-start initial
guess at ``t_n + c\,\Delta t`` (for both end-of-step and internal RK stages) using stored
past states and step sizes with zero heap allocations:

- [`PreviousState`](@ref): zero-order predictor ``u^{(0)} = u^n``.
- [`LinearExtrapolation`](@ref): first-order variable-step Lagrange extrapolation through
  ``(t_{n-1}, u^{n-1})`` and ``(t_n, u^n)`` (falls back to `PreviousState` on step 1).
- [`HermiteExtrapolation`](@ref): four-point variable-step cubic polynomial extrapolation
  ramping degree ``0 \to 1 \to 2 \to 3`` over accepted steps ``1 \to 2 \to 3 \to \ge 4``,
  working identically on ODEs and DAEs without inverting ``\mathbb{M}_{\mathrm{sys}}``.

Lagrange weights are formed from step-size sums scaled by ``\max \Delta t_k`` to prevent
catastrophic cancellation and overflow/underflow.

## Matrix-Free JFNK and Physics-Based Preconditioning

[`init_integrator`](@ref) constructs a persistent [`IntegratorCache`](@ref) wrapping a
`GeometricSolvers.Newton` solver. Three linear-solver backends are supported:

1. **Matrix-free JFNK (default):** `GeometricSolvers.GMRES` paired with an analytic
   `JVPFunction` calling [`jvp!`](@ref) (or `dg_jvp!`) directly, avoiding finite-difference
   perturbation noise and Jacobian assembly. Warm steps allocate zero bytes on `Vector{T}`
   for `Float64` and `Float32`. With Eisenstat–Walker inexact Newton forcing
   (`EisenstatWalkerChoice2()`) and `flexible = true`, a physics-based right preconditioner
   ``P^{-1}`` solves the Newton step ``F'(u) P^{-1} y = -F(u)``, ``\delta u = P^{-1} y``
   (Knoll and Keyes 2004).
2. **Sparse direct reference:** `GeometricSolvers.UMFPACKFactorization()` with a precomputed
   sparse Jacobian prototype assembled by greedy distance-2 column coloring (useful for
   small-grid verification and debugging). The prototype holds the entries that are nonzero at
   fixed probe states. A state can make an entry nonzero that is zero at every probe, for example
   through a dissipation coefficient that vanishes below a threshold; each fill runs a Freivalds
   check (``J w`` against one extra JVP along a fixed stratified weight vector ``w``) and probes
   individual columns on any per-row mismatch to throw an `ArgumentError` naming the offending
   column rather than silently drop or corrupt the entry, in which case the step needs
   `LUFactorization()` or `GMRES`.
3. **Dense direct reference:** `GeometricSolvers.LUFactorization()` for tiny grids and
   unit-test reference solves.

### Physics-Based Right Preconditioners

Every preconditioner extends `GeometricSolvers.refresh!` (updating state-dependent operators
and the time-step factor ``c = \Delta t / 2``) and `GeometricSolvers.apply_preconditioner!`,
owning all scratch buffers independently of `model.work`:

| Preconditioner | Target Models | Approximate Inverse Structure |
|:--|:--|:--|
| [`ChaconPreconditioner`](@ref) | [`ReducedMHD`](@ref) (`:reduced` & `:coupled`, ``d_e \ge 0``) | Outer Jacobi sweeps solving the SPD weak Alfvén Schur complement ``Q = \mathbb{M} - c^2 B(\psi_{1/2})\mathbb{M}^{-1} B(\psi_{1/2})`` (or ``\bar{Q} = \mathbb{M} + d_e^2 \mathbb{K}_{\mathrm{defl}} - c^2 B(\psi_{1/2})\mathbb{M}^{-1} B(\psi_{1/2})``) via matrix-free inner PCG preconditioned by `mass_solver` / `helmholtz_solver` (Chacón, Knoll, and Finn 2002). |
| [`IdealMHDPreconditioner`](@ref) | [`IdealMHD`](@ref) | Exact 1-form `KroneckerMass` inverses on ``(V, B)`` coupled to the exact pressure Schur complement ``S = c^2 G^\top \mathbb{M}_1 G = c^2 \mathbb{K}_0`` via `PoissonSolverSpline` (with analytic periodic gauge handling). |
| [`InertialMHDPreconditioner`](@ref) | [`InertialMHD`](@ref) (``d_e \ge 0``) | Exact ``(V, P, \lambda)`` saddle-point inverse plus lower block-triangular ``(\bar{B}, B)`` inverse: ``\delta\bar{B} = \mathbb{M}_1^{-1} r_{\bar{B}}`` and ``(\mathbb{M}_1 + d_e^2 C^\top \mathbb{M}_2 C)\,\delta B = c^{-1} r_B + r_{\bar{B}}`` via `KroneckerMass` (``d_e = 0``) or pre-factored sparse SPD Cholesky (``d_e > 0``). |
| [`ToroidalMHDPreconditioner`](@ref) | [`ToroidalMHDPotential`](@ref) (ideal & dissipative) and [`ToroidalMHDClebsch`](@ref) | Exact `KroneckerMass` (or exact upper-triangular pinned-boundary mass+BC) inverses on dynamical fields, plus congruent density-scaled tensor-product spectral Dirichlet Poisson inversion (``\eta = 0``) or 1D ``R^3``-weighted generalized-eigenpair viscous Schur inversion of ``(\mathbb{S}_m + c\,\mathbb{B}_\eta)`` with exact back-substitution (``\eta > 0``). |
