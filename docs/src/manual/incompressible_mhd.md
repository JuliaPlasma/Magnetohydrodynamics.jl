```@meta
CurrentModule = Magnetohydrodynamics
DocTestSetup = quote
    using GeometricSolvers
    using Magnetohydrodynamics
    using SimpleSplines
end
```

# [Ideal and Inertial Incompressible MHD](@id incompressible-mhd-manual)

This manual covers practical workflows for primitive-variable two-dimensional Ideal
([`IdealMHD`](@ref)) and Inertial ([`InertialMHD`](@ref)) incompressible MHD on compatible
B-spline de Rham complexes. For mathematical derivations, differential-form weak pairings,
and exact conservation proofs, see [Ideal & Inertial MHD Theory](@ref theory-incompressible-mhd).

## Constructing `IdealMHD` Models

Both [`IdealMHD`](@ref) and [`InertialMHD`](@ref) accept either a 0-form
`SimpleSplines.TensorProductBasis` `V0` (building `DeRhamComplex(V0; form = :curl)`
automatically) or a pre-built `SimpleSplines.DeRhamComplex` with `form === :curl`. Both
`Periodic()` and homogeneous `Dirichlet()` boundary conditions are supported in `Float64`
and `Float32`.

On doubly periodic spaces, `has_gauge(model) == true` appends one scalar Lagrange multiplier
``\lambda`` at `u[end]` enforcing ``\int_\Omega P\,dx\,dy = 0``. On homogeneous Dirichlet
spaces, `has_gauge(model) == false`.

Four canonical [`IdealMHD`](@ref) benchmark constructors are built in:

- [`alfven_wave_ideal_mhd`](@ref): 2D shear Alfvén wave;
- [`orszag_tang_ideal_mhd`](@ref): 2D incompressible Orszag–Tang vortex;
- [`loop_advection_ideal_mhd`](@ref): magnetic loop advection (`variant = :smooth` or `:cone`)
  with ``B`` constructed from the exact weak curl of ``A(x, y)``;
- [`current_sheet_ideal_mhd`](@ref): double current sheet (`variant = :smooth` or `:sharp`).

```jldoctest ideal_mhd_workflow
julia> V0 = BSplineBasis(UniformMesh(6, 0.0 .. 2π), 2, Periodic()) ⊗
            BSplineBasis(UniformMesh(6, 0.0 .. 2π), 2, Periodic());

julia> model = IdealMHD(V0);

julia> u0 = orszag_tang_ideal_mhd(model);

julia> report = verify_structure(model, u0);

julia> pc = IdealMHDPreconditioner(model);

julia> ls = GMRES(;
           maxiter = 100, restart = 50, flexible = true,
           forcing = EisenstatWalkerChoice2(), preconditioner = pc
       );

julia> cache = init_integrator(
           model, ImplicitMidpoint(), u0, 0.02;
           predictor = LinearExtrapolation(), linsolve = ls, f_abstol = 1e-12
       );

julia> res = integrate!(cache, 4);

julia> iv0, iv1 = invariants(model, u0), invariants(model, cache.u);

julia> A_hat = reconstruct_potential(model, cache.u);

julia> report.passed && res.converged && size(A_hat) == size(model.complex.V2) &&
       abs(iv1.energy - iv0.energy) / abs(iv0.energy) < 1e-11 &&
       abs(iv1.cross_helicity - iv0.cross_helicity) < 1e-11 &&
       iv1.div_b_norm < 1e-12
true
```

## Weak Magnetic Potential Reconstruction and Invariants

[`reconstruct_potential`](@ref) recovers the zero-mean 2-form magnetic potential coefficient
matrix ``\tilde{A} \in V^2_h`` solving ``C^\top \mathbb{M}_2 \tilde{A} = \mathbb{M}_1 (B - B_{\mathrm{mean}})``
(or ``\tilde{\bar{A}}`` for ``\bar{B}`` in [`InertialMHD`](@ref)). Calling
[`invariants`](@ref) on [`IdealMHD`](@ref) returns:

- `energy`, `kinetic_energy`, `magnetic_energy`,
- `cross_helicity`,
- `div_v_norm` (``\|G^\top \mathbb{M}_1 V\|_\infty``) and `div_b_norm` (``\|G^\top \mathbb{M}_1 B\|_\infty``),
- `magnetic_flux_x` and `magnetic_flux_y`,
- `magnetic_potential_l2` (``\frac{1}{2} \tilde{A}^\top \mathbb{M}_2 \tilde{A}``).

## Constructing `InertialMHD` Models and Collisionless Reconnection

[`InertialMHD`](@ref)`(V0; de = 0.2)` extends [`IdealMHD`](@ref) with finite electron skin
depth ``d_e \ge 0`` in coupled flat state ``(V, \bar{B}, B, P[, \lambda])`` with dynamical
fields `(:vx, :vy, :bbar_x, :bbar_y)` and algebraic fields `(:bx, :by, :p)`. Because
``\bar{B}`` and ``B`` remain coupled through the algebraic residual
``\mathbb{M}_1(\bar{B} - B) - d_e^2 C^\top \mathbb{M}_2 (C B) = 0``, [`residual!`](@ref)
and [`jvp!`](@ref) perform zero nested linear solves.

[`InertialMHDPreconditioner`](@ref) inverts the ``(V, P, \lambda)`` saddle-point subsystem
via `KroneckerMass` + `PoissonSolverSpline` and the lower block-triangular ``(\bar{B}, B)``
subsystem via exact `KroneckerMass` (at ``d_e = 0``) or pre-factored sparse SPD Cholesky of
``S_B = \mathbb{M}_1 + d_e^2 C^\top \mathbb{M}_2 C`` (at ``d_e > 0``).

[`reconnection_inertial_mhd`](@ref) initializes the periodic 2D collisionless tearing-mode
current sheet with consistent ``\bar{B}`` and machine-precision weak divergence constraints
for ``V``, ``B``, and ``\bar{B}``:

```jldoctest inertial_mhd_workflow
julia> V0 = BSplineBasis(UniformMesh(8, -π .. π), 2, Periodic()) ⊗
            BSplineBasis(UniformMesh(8, -π .. π), 2, Periodic());

julia> model = InertialMHD(V0; de = 0.2);

julia> u0 = reconnection_inertial_mhd(model);

julia> report = verify_structure(model, u0);

julia> pc = InertialMHDPreconditioner(model);

julia> ls = GMRES(;
           maxiter = 100, restart = 50, flexible = true,
           forcing = EisenstatWalkerChoice2(), preconditioner = pc
       );

julia> cache = init_integrator(
           model, ImplicitMidpoint(), u0, 0.02;
           predictor = LinearExtrapolation(), linsolve = ls, f_abstol = 1e-12
       );

julia> res = integrate!(cache, 4);

julia> iv0, iv1 = invariants(model, u0), invariants(model, cache.u);

julia> report.passed && res.converged && iv0.inertial_energy > 0 &&
       abs(iv1.energy - iv0.energy) / abs(iv0.energy) < 1e-11 &&
       abs(iv1.cross_helicity - iv0.cross_helicity) < 1e-11 &&
       iv1.div_bbar_norm < 1e-12 && iv1.div_b_norm < 1e-12
true
```

Setting `de = 0` in [`InertialMHD`](@ref) enforces ``\bar{B} = B`` and reproduces
[`IdealMHD`](@ref) identically. Both models work seamlessly with [`ImplicitMidpoint`](@ref)
and higher-order [`GaussLegendreRK`](@ref) (``s \in \{1, 2, 3\}``).
