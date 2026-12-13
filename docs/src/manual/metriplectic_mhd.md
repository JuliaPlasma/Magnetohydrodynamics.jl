```@meta
CurrentModule = Magnetohydrodynamics
DocTestSetup = quote
    using GeometricSolvers
    using Magnetohydrodynamics
    using SimpleSplines
end
```

# [Metriplectic Reduced MHD](@id metriplectic-mhd-manual)

This manual covers practical workflows for thermodynamically consistent metriplectic reduced
MHD in `Magnetohydrodynamics.jl`: constructing Formulations I–III, composing the six
metriplectic dissipation classes, running monolithic [`DiscreteGradient`](@ref) and
[`MetriplecticStrangSplitting`](@ref) integrations with [`MetriplecticMHDPreconditioner`](@ref),
using the standalone positivity and Rayleigh–Ritz solvers, verifying Onsager–Casimir
``\mathcal{T}``-parity and Clebsch label re-initialization, and running the verification and
example scripts. For complete mathematical derivations, see
[Metriplectic Reduced MHD Theory](@ref theory-metriplectic-mhd).

## Formulations I–III and Structural Verification

Four model types implement the three geometric representations on
``\Omega = [R_{\min}, R_{\max}] \times [Z_{\min}, Z_{\max}]`` (``R_{\min} > 0``):

- [`MetriplecticMHDVelocity`](@ref) (**Formulation I**): constrained velocity variables
  ``(n, \mathcal{S}, w_R, w_Z, \lambda)`` on `SimpleSplines.DeRhamComplex(V0_dir; form = :div)`
  with strong ``\nabla \cdot \mathbf{w} = 0`` and [`leray_project!`](@ref).
- [`MetriplecticMHDPotential`](@ref) (**Formulation II**): entropy and vorticity/potential
  variables ``(m, \tilde{s}, \varpi, \Phi)`` on `Free()`/`Dirichlet()` B-spline spaces with
  measure ``d\mu = dR\,dZ / R``.
- [`MetriplecticMHDClebsch`](@ref) (**Formulation IIIa**): ideal canonical thermal-displacement
  Clebsch variables ``(m, \tilde{s}, \alpha, \lambda, \Phi)`` with Noether-momentum entropy.
- [`MetriplecticMHDAugmentedClebsch`](@ref) (**Formulation IIIb**): dissipative augmented
  Lin-label Clebsch variables ``(m, \tilde{s}, a, b, \alpha, \lambda, \pi_a, \pi_b, \Phi)``
  with ``\{a, b\} \equiv 1`` and [`reinitialize_labels!`](@ref).

Every model supports [`blob_metriplectic_mhd`](@ref), [`invariants`](@ref),
[`verify_structure`](@ref), and [`time_reversal`](@ref) / [`time_reversal!`](@ref).
[`MetriplecticMHDPotential`](@ref) and [`MetriplecticMHDVelocity`](@ref) also provide
[`multi_blob_metriplectic_mhd`](@ref).

```jldoctest metriplectic_models
julia> mR = UniformMesh(6, 9.5 .. 10.5);

julia> mZ = UniformMesh(6, -0.5 .. 0.5);

julia> smooth = ((9.95, 0.02, 0.22, 0.5, 2.5),);

julia> pot = MetriplecticMHDPotential(mR, mZ, 2);

julia> vel = MetriplecticMHDVelocity(mR, mZ, 2);

julia> aug = MetriplecticMHDAugmentedClebsch(mR, mZ, 2);

julia> u_pot = blob_metriplectic_mhd(pot; blobs = smooth, phi0 = 0.03);

julia> u_vel = blob_metriplectic_mhd(vel; blobs = smooth, phi0 = 0.03);

julia> u_aug = blob_metriplectic_mhd(aug; blobs = smooth, phi0 = 0.03);

julia> iv_vel = invariants(vel, u_vel); iv_aug = invariants(aug, u_aug);

julia> verify_structure(pot, u_pot).passed &&
       iv_vel.div_w_norm < 1e-13 &&
       abs(iv_aug.label_jacobian_mean - 1.0) < 1e-12
true
```

## Composing the Seven Metriplectic Dissipation Operators

All metriplectic dissipation operators subtype [`AbstractMetriplecticDissipation`](@ref) and
compose arbitrarily via [`CompositeDissipation`](@ref):

| Operator | Physics / Mechanism | Spline Degree | Models Supported |
|:--|:--|:--|:--|
| [`JorekViscosity`](@ref)`(eta; order = 1)` | JOREK ``A_1^k`` viscosity + exact viscous heating | ``p \in 1:4`` | Potential, Augmented Clebsch |
| [`NewtonianViscosity`](@ref)`(eta, zeta_b)` | Full cylindrical strain-rate tensor (shear ``\eta``, bulk ``\zeta_b``) | ``p \ge 2`` (`ArgumentError` at ``p = 1``) | Velocity, Potential, Augmented Clebsch |
| [`OnsagerDiffusion`](@ref)`(D, kappa; coupling, cross_coupling)` | ``2 \times 2`` PSD Onsager mass–heat diffusion (`:type_a` / `:type_b`, `:fickian` / `:diagonal`) | ``p \in 1:4`` | Velocity, Potential, Augmented Clebsch |
| [`MetriplecticDoubleBracket`](@ref)`(alpha)` | Local Casimir-preserving relaxation (scalar or ``\alpha(R, Z)``) | ``p \in 1:4`` | Potential |
| [`GlobalRelaxation`](@ref)`(gamma0; weight = :mu)` | Mass-projected global Cauchy–Schwarz relaxation (`:mu` or `:V`) | ``p \in 1:4`` | Potential |
| [`StateDependentClosure`](@ref)`(; eta, zeta_b, alpha, symmetrize = true)` | State-dependent closures with ``\mathcal{T}``-even symmetrization | ``p \ge 2`` with `eta`, else ``p \in 1:4`` | Potential |
| [`ConvexDissipationPotential`](@ref)`(; kappa, alpha_fs)` | Non-quadratic GENERIC potential (SOL free-streaming limiter or custom) | ``p \in 1:4`` | Potential |

By default, all models use isolated closed-system boundary conditions (`wall_bc = :isolated`)
so exact First Law (``\Delta H_h = 0``), exact mass conservation (``\Delta M_h = 0``), and
Second Law (``\Delta S_h \ge 0``) hold simultaneously under [`DiscreteGradient`](@ref). Pass
`wall_bc = :dirichlet` to opt into fixed-wall Dirichlet boundary pinning when diffusive or
conductive channels are active.

```jldoctest metriplectic_dissipation
julia> mR = UniformMesh(6, 9.5 .. 10.5);

julia> mZ = UniformMesh(6, -0.5 .. 0.5);

julia> diss = CompositeDissipation(
           JorekViscosity(0.02; order = 1),
           OnsagerDiffusion(0.02, 0.005; coupling = :type_b, cross_coupling = :fickian),
           MetriplecticDoubleBracket(2e-6)
       );

julia> mod = MetriplecticMHDPotential(mR, mZ, 2; dissipation = diss);

julia> u0 = blob_metriplectic_mhd(mod; blobs = ((9.95, 0.02, 0.22, 0.5, 2.5),), phi0 = 0.04);

julia> ls = GMRES(;
           maxiter = 100, restart = 50, flexible = true,
           forcing = EisenstatWalkerChoice2(),
           preconditioner = MetriplecticMHDPreconditioner(mod)
       );

julia> cache = init_integrator(
           mod, DiscreteGradient(), u0, 0.01;
           linsolve = ls, f_abstol = 1e-12
       );

julia> res = integrate!(cache, 2);

julia> iv0, iv1 = invariants(mod, u0), invariants(mod, cache.u);

julia> res.converged &&
       abs(iv1.energy - iv0.energy) / abs(iv0.energy) < 1e-11 &&
       abs(iv1.mass - iv0.mass) / abs(iv0.mass) < 1e-12 &&
       iv1.entropy > iv0.entropy
true
```

## Preconditioned Integration, Strang Splitting, and ``2 \times 2`` Rayleigh–Ritz CG

[`MetriplecticMHDPreconditioner`](@ref) accelerates flexible `GMRES` on ideal and
JOREK-viscous [`MetriplecticMHDPotential`](@ref), [`MetriplecticMHDClebsch`](@ref), and
[`MetriplecticMHDAugmentedClebsch`](@ref) models with zero-allocation `apply_preconditioner!`.
[`MetriplecticStrangSplitting`](@ref) composes reversible and dissipative discrete-gradient
half-steps with second-order temporal accuracy. For pure [`JorekViscosity`](@ref), setting
`viscous_substep = true`—or calling [`viscous_substep!`](@ref) directly—decouples viscosity
into a single Crank–Nicolson solve plus positive heating update and uses the ``2 \times 2``
Rayleigh–Ritz Galerkin projection (`rayleigh_ritz = true`) to maintain machine-precision
energy conservation even under truncated 4-iteration CG:

```jldoctest metriplectic_strang_rr
julia> mR = UniformMesh(6, 9.5 .. 10.5);

julia> mZ = UniformMesh(6, -0.5 .. 0.5);

julia> mod = MetriplecticMHDPotential(mR, mZ, 2; dissipation = JorekViscosity(0.05));

julia> u0 = blob_metriplectic_mhd(mod; blobs = ((9.95, 0.02, 0.22, 0.5, 2.5),), phi0 = 0.06);

julia> u_rr = similar(u0);

julia> st = viscous_substep!(u_rr, mod, u0, 5.0; cg_maxiter = 4, rayleigh_ritz = true);

julia> iv0, iv1 = invariants(mod, u0), invariants(mod, u_rr);

julia> st.converged &&
       abs(iv1.energy - iv0.energy) / abs(iv0.energy) < 1e-13 &&
       iv1.kinetic_energy < iv0.kinetic_energy &&
       iv1.entropy > iv0.entropy
true
```

## Positivity-Preserving Heat and Coupled Mass–Heat Solvers

[`logmean_heat_step!`](@ref) (with optional preallocated [`LogMeanHeatWorkspace`](@ref))
solves discrete-gradient heat conduction in unconstrained log-temperature variables using
[`logmean`](@ref), preserving internal energy and guaranteeing strict positivity across
arbitrary time steps ``\Delta t > 0``. [`dual_mass_heat_step!`](@ref) (with
[`DualMassHeatWorkspace`](@ref)) extends the logarithmic entropy barrier to coupled
``2 \times 2`` PSD Onsager mass–heat diffusion in dual entropy variables ``(\xi_m, \ln T)``:

```jldoctest metriplectic_positivity
julia> n = 8;

julia> L = [i == j ? (i == 1 || i == n ? 1.0 : 2.0) : (abs(i - j) == 1 ? -1.0 : 0.0)
            for i in 1:n, j in 1:n];

julia> T0 = [1.0, 1.0, 1.0, 100.0, 100.0, 1.0, 1.0, 1.0];

julia> m = ones(n); T1 = similar(T0);

julia> ws = LogMeanHeatWorkspace(T0);

julia> res = logmean_heat_step!(T1, T0, m, L, 100.0; kappa = 1.0, workspace = ws);

julia> Tbar = logmean.(T0, T1);

julia> res.converged && minimum(T1) > 0 && minimum(Tbar) >= 1.0 - 1e-12 && maximum(Tbar) <= 100.0 + 1e-12
true
```

## Onsager–Casimir ``\mathcal{T}``-Parity and Augmented Clebsch Re-Initialization

[`time_reversal`](@ref) and [`time_reversal!`](@ref) evaluate the time-reversal involution
``\mathcal{T}`` on any metriplectic model. In [`MetriplecticMHDAugmentedClebsch`](@ref),
calling [`reinitialize_labels!`](@ref)`(u, model; axis = :Z)` (or `axis = :R`) resets the
deformed Lin labels to ``(\ln(R / R_{\min}), Z)`` while preserving ``(m, \tilde{s}, \alpha, \lambda)``,
mass ``M_h``, and entropy ``S_h`` identically and reconstructing ``(\pi_a, \pi_b)`` from
residual vorticity:

```jldoctest metriplectic_reinit
julia> mR = UniformMesh(6, 9.5 .. 10.5);

julia> mZ = UniformMesh(6, -0.5 .. 0.5);

julia> mod = MetriplecticMHDAugmentedClebsch(mR, mZ, 2; dissipation = JorekViscosity(0.02));

julia> u = blob_metriplectic_mhd(mod; blobs = ((9.95, 0.02, 0.22, 0.5, 2.5),), phi0 = 0.04);

julia> ls = GMRES(;
           maxiter = 100, restart = 50, flexible = true,
           forcing = EisenstatWalkerChoice2(),
           preconditioner = MetriplecticMHDPreconditioner(mod)
       );

julia> cache = init_integrator(
           mod, DiscreteGradient(), u, 0.01;
           linsolve = ls, f_abstol = 1e-12
       );

julia> integrate!(cache, 2).converged || error("step failed");

julia> u_re = copy(cache.u);

julia> iv_pre = invariants(mod, u_re);

julia> reinitialize_labels!(u_re, mod; axis = :Z);

julia> iv_post = invariants(mod, u_re);

julia> abs(iv_post.mass - iv_pre.mass) < 1e-13 &&
       abs(iv_post.entropy - iv_pre.entropy) < 1e-13 &&
       abs(iv_post.label_jacobian_mean - 1.0) < 1e-12
true
```

## Verification and Example Scripts

The reproducible verification script `scripts/verify_metriplectic_mhd.jl` verifies exact
First Law, mass conservation, and Second Law across Formulations I–III and all six
dissipation classes, spatial ``L^2`` convergence order ``\ge p + 1`` across ``p \in 1:4``,
2nd-order temporal accuracy, ``2 \times 2`` Rayleigh–Ritz CG restoration vs raw 4-iteration
CG failure, logarithmic-mean heat positivity across ``\Delta t \in [10^{-2}, 10^4]`` vs
Crank–Nicolson negativity, dual entropy-variable mass–heat diffusion, Onsager–Casimir
``\mathcal{T}``-parity, and augmented Clebsch label re-initialization:

```sh
julia --startup-file=no --project=scripts scripts/verify_metriplectic_mhd.jl \
    --runs-dir=runs --results-dir=results
```

For single-blob and multi-blob metriplectic interchange benchmarks comparing ideal, JOREK
viscosity (contrasted with non-metriplectic toroidal MHD), Newtonian + Onsager Type A/B,
metriplectic double-bracket, and augmented Clebsch trajectories, run
`scripts/metriplectic_mhd_examples.jl` directly or via `scripts/run_all_examples.jl`:

```sh
julia --startup-file=no --project=scripts scripts/metriplectic_mhd_examples.jl \
    --runs-dir=runs/metriplectic_mhd --results-dir=results/metriplectic_mhd

julia --startup-file=no --project=scripts scripts/run_all_examples.jl \
    --models=metriplectic_mhd --runs-dir=runs --results-dir=results
```
