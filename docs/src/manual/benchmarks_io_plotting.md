```@meta
CurrentModule = Magnetohydrodynamics
DocTestSetup = quote
    using GeometricSolvers
    using Magnetohydrodynamics
    using SimpleSplines
end
```

# [Benchmarks, HDF5 I/O, Plotting, and Scripts](@id manual-benchmarks-io)

This page collects the built-in benchmark initial conditions across all model families,
self-contained HDF5 checkpoint/restart serialization, the `CairoMakie` diagnostic plotting
extension, and the reproducible verification scripts in `scripts/`.

## Benchmark Initial Conditions

### Custom Projections (`ReducedMHD`)

[`project_l2`](@ref) computes exact ``L^2`` spline projections of 2D callables `(x, y) -> ...`
or quadrature-grid matrices onto any [`FieldSpace`](@ref), and
[`project_initial_condition`](@ref) builds constraint-consistent [`ReducedMHD`](@ref) state
vectors from ``(\phi, \psi)`` callables (computing ``\omega = -\Delta\phi``,
``j = -\Delta\psi``, ``\bar{\psi} = \psi + d_e^2 j``, and applying
[`project_constraints!`](@ref)).

### Reduced MHD Benchmarks

| Constructor | Canonical Domain | Description |
|:--|:--|:--|
| [`orszag_tang`](@ref) | ``[0, 2\pi]^2`` | Doubly periodic Orszag–Tang vortex (Orszag and Tang 1979) |
| [`alfven_wave`](@ref) | ``[0, 2]^2`` | Travelling Alfvén wave ``\cos(k_x x)`` |
| [`island_coalescence`](@ref) | ``[-0.5, 0.5]^2`` | Magnetic island coalescence instability |
| [`current_sheet`](@ref) | ``[-\pi, \pi]^2`` | Harris sheet with 22-mode Fourier cosine truncation of ``\psi_0 / \cosh^2(x)`` |
| [`collisionless_reconnection`](@ref) | ``[-\pi, \pi]^2`` | Inertial tearing-mode current sheet (default ``d_e = 0.2``) |
| [`lamb_dipole`](@ref) | ``[-1, 1]^2`` | Lamb–Chaplygin vortex dipole (pure-Julia ``J_0, J_1`` series) |
| [`loop_advection`](@ref) | ``[-1, 1] \times [-0.5, 0.5]`` | Advected magnetic flux loop |

### Primitive Ideal and Inertial MHD Benchmarks

| Constructor | Target Model | Canonical Domain | Description |
|:--|:--|:--|:--|
| [`alfven_wave_ideal_mhd`](@ref) | [`IdealMHD`](@ref) | ``[0, 2]^2`` | 2D shear Alfvén wave with weak divergence projection |
| [`orszag_tang_ideal_mhd`](@ref) | [`IdealMHD`](@ref) | ``[0, 2\pi]^2`` | 2D incompressible Orszag–Tang vortex |
| [`loop_advection_ideal_mhd`](@ref) | [`IdealMHD`](@ref) | ``[-1, 1] \times [-0.5, 0.5]`` | Advected magnetic loop (`:smooth` or `:cone`) via exact weak curl of ``A`` |
| [`current_sheet_ideal_mhd`](@ref) | [`IdealMHD`](@ref) | ``[0, 2]^2`` | Double current sheet (`:smooth` or `:sharp`) |
| [`reconnection_inertial_mhd`](@ref) | [`InertialMHD`](@ref) | ``[-\pi, \pi]^2`` | Collisionless tearing-mode current sheet with exact consistent ``\bar{B}`` |

### Axisymmetric Toroidal MHD Benchmarks

| Constructor | Target Model | Canonical Domain | Description |
|:--|:--|:--|:--|
| [`blob_toroidal_mhd`](@ref) | [`ToroidalMHDPotential`](@ref), [`ToroidalMHDClebsch`](@ref) | ``[9.5, 10.5] \times [-0.5, 0.5]`` | Single or custom Gaussian density/temperature blob(s) above `(n_bg, T_bg)` |
| [`multi_blob_toroidal_mhd`](@ref) | [`ToroidalMHDPotential`](@ref) | ``[9.5, 10.5] \times [-0.5, 0.5]`` | Deterministic JOREK/BOUT++ multi-blob interchange benchmark (`1:10` blobs, positivity-preserving lumped-mass excess projection) |

### Metriplectic Reduced MHD Benchmarks

| Constructor | Target Model | Canonical Domain | Description |
|:--|:--|:--|:--|
| [`blob_metriplectic_mhd`](@ref) | [`MetriplecticMHDVelocity`](@ref), [`MetriplecticMHDPotential`](@ref), [`MetriplecticMHDClebsch`](@ref), [`MetriplecticMHDAugmentedClebsch`](@ref) | ``[9.5, 10.5] \times [-0.5, 0.5]`` | Single or custom Gaussian density/temperature blob(s) in metriplectic entropy variables across Formulations I–III |
| [`multi_blob_metriplectic_mhd`](@ref) | [`MetriplecticMHDPotential`](@ref), [`MetriplecticMHDVelocity`](@ref) | ``[9.5, 10.5] \times [-0.5, 0.5]`` | Deterministic multi-blob metriplectic interchange benchmark (consistent ``L^2`` projection of the total density and entropy, with a positivity-preserving lumped-mass fallback for both) |

## HDF5 Checkpoint and Restart I/O

[`RMHDCheckpoint`](@ref) bundles a [`ReducedMHD`](@ref) model, a non-decreasing time grid,
a state matrix `(state_length(model), length(times))`, and per-snapshot [`invariants`](@ref)
records. [`h5save`](@ref) and [`h5load`](@ref) extend `GeometricBase.h5save` and
`GeometricBase.h5load` for [`FieldSpace`](@ref), [`ReducedMHD`](@ref), and
[`RMHDCheckpoint`](@ref).

Files persist the schema version, complete spline basis metadata (mesh family, breakpoints,
degree, boundary conditions, quadrature order, lift, and weights), model parameters,
trajectory states, and invariants. Missing or corrupt schema or basis metadata raises
`ArgumentError`. Restarting an integration from a reloaded checkpoint matches an
uninterrupted trajectory within `16 * eps(T)`.

```jldoctest io_checkpoint_roundtrip
julia> B = BSplineBasis(UniformMesh(8, 0.0 .. 2π), 2, Periodic()) ⊗
           BSplineBasis(UniformMesh(8, 0.0 .. 2π), 2, Periodic());

julia> model = ReducedMHD(FieldSpace(B); de = 0.2, formulation = :reduced);

julia> u0 = orszag_tang(model);

julia> cache = init_integrator(model, ImplicitMidpoint(), u0, 0.05; f_abstol = 1e-12);

julia> step!(cache);

julia> ckpt = RMHDCheckpoint(model, [0.0, 0.05], hcat(u0, cache.u));

julia> ok = mktempdir() do dir
           path = joinpath(dir, "rmhd_traj.h5")
           h5save(path, ckpt)
           loaded = h5load(RMHDCheckpoint, path)
           length(loaded) == 2 &&
               isapprox(loaded.states, ckpt.states; rtol = 16 * eps(Float64))
       end;

julia> ok
true
```

## Diagnostic Plotting (`CairoMakie` Extension)

Diagnostic plotting lives in the weak-dependency `MagnetohydrodynamicsCairoMakieExt`
extension so the core package carries zero graphics overhead. Load `CairoMakie`
(`using CairoMakie`) to enable:

- [`plot_fields`](@ref): 2D heatmap and contour panels for `(:omega, :psi, :phi, :j)` from
  a `(model, u)` pair or an [`RMHDCheckpoint`](@ref);
- [`plot_invariants`](@ref): normalized or absolute invariant drift traces over time;
- [`plot_reconnection_growth`](@ref): perturbation amplitude and instantaneous exponential
  growth rate ``\gamma(t)``.

```julia
using CairoMakie
using Magnetohydrodynamics

fig_fields = plot_fields(ckpt; index = length(ckpt))
fig_inv = plot_invariants(ckpt; relative = true)
```

Calling a plotting function before loading `CairoMakie` throws a descriptive error instructing
you to run `using CairoMakie`.

## Verification, Benchmark, and Model Example Scripts

Reproducible physics verification, solver scaling, and model example drivers live in `scripts/`
with their own `scripts/Project.toml`.

### Verification and Scaling Drivers

- `scripts/verify_alfven_dispersion.jl`: verifies linear Alfvén-wave phase speed
  convergence across B-spline degrees ``p \in \{1, 2, 3, 4\}`` (comparing semi-discrete
  eigenmodes, closed-form diagonal Padé dispersion, and direct 1D implicit-midpoint stepping
  against the ``0.9901`` finite-difference reference) and checks dynamic 2D periodic
  [`ReducedMHD`](@ref) energy and cross-helicity conservation.
- `scripts/verify_reconnection_growth.jl`: runs the ``d_e = 0.2`` collisionless tearing
  mode with [`ChaconPreconditioner`](@ref) + flexible `GMRES`, extracts ``\gamma(k, d_e)``,
  writes an [`RMHDCheckpoint`](@ref), and renders growth, invariant, and field plots.
- `scripts/degree_convergence.jl`: verifies spatial ``L^2`` convergence order
  ``\ge p + 1`` across ``p \in \{1, 2, 3, 4\}``.
- `scripts/benchmark_preconditioner.jl`: benchmarks [`ChaconPreconditioner`](@ref) +
  flexible `GMRES` against unpreconditioned `GMRES` and `UMFPACKFactorization` across grid
  resolutions for ``d_e \in \{0, 0.2\}`` on both `:reduced` and `:coupled` formulations.
- `scripts/verify_toroidal_mhd.jl`: verifies ideal [`ToroidalMHDPotential`](@ref) conservation under
  [`DiscreteGradient`](@ref), [`ToroidalMHDClebsch`](@ref) momentum-map equivalence, and
  dissipative multi-blob evolution with [`ToroidalMHDPreconditioner`](@ref) and positivity
  diagnostics.
- `scripts/verify_metriplectic_mhd.jl`: verifies exact First Law, mass conservation, and
  Second Law across Formulations I–III and all six metriplectic dissipation classes, spatial
  ``L^2`` convergence across ``p \in 1:4``, 2nd-order temporal accuracy, ``2 \times 2``
  Rayleigh–Ritz CG restoration vs raw CG failure, logarithmic-mean heat positivity vs
  Crank–Nicolson negativity, dual entropy-variable mass–heat diffusion, Onsager–Casimir
  ``\mathcal{T}``-parity, and augmented Clebsch label re-initialization.

### Model Example Drivers

Six model-organized example drivers (sharing CLI parsing, precomputed B-spline samplers,
HDF5/CSV archiving, and `CairoMakie` plotting/animation helpers in `scripts/examples_common.jl`)
collect all 26 benchmark runs by model family:

- `scripts/reduced_mhd_examples.jl`: runs all eight [`ReducedMHD`](@ref) examples
  (`lamb_dipole`, `gaussian_vortex`, `vortex_sheet`, `orszag_tang`, `current_sheet`,
  `collisionless_reconnection`, `island_coalescence`, and `double_bracket` with
  [`DoubleBracketDissipation`](@ref)) and writes `reduced_mhd_summary.md`.
- `scripts/ideal_mhd_examples.jl`: runs all six [`IdealMHD`](@ref) examples (`alfven_wave`,
  `orszag_tang`, `loop_cone`, `loop_smooth`, `current_sheet_sharp`, `current_sheet_smooth`)
  and writes `ideal_mhd_summary.md`.
- `scripts/inertial_mhd_examples.jl`: runs both [`InertialMHD`](@ref) examples
  (`current_sheet_ideal`, `magnetic_reconnection`) and writes `inertial_mhd_summary.md`.
- `scripts/toroidal_mhd_examples.jl`: runs all four axisymmetric toroidal MHD
  examples using [`ToroidalMHDPotential`](@ref), [`ToroidalMHDClebsch`](@ref), [`ToroidalMHDDissipation`](@ref),
  and [`DiscreteGradient`](@ref) (`ideal_single_blob`, `clebsch_vs_potential`,
  `dissipative_single_blob`, `dissipative_multi_blob`) and writes `toroidal_mhd_summary.md`.
- `scripts/metriplectic_mhd_examples.jl`: runs all six metriplectic reduced MHD examples
  using [`MetriplecticMHDPotential`](@ref), [`MetriplecticMHDAugmentedClebsch`](@ref),
  [`MetriplecticStrangSplitting`](@ref), and [`DiscreteGradient`](@ref) (`single_blob_ideal`,
  `single_blob_jorek_vs_toroidal`, `single_blob_newtonian_onsager`, `single_blob_mdb`,
  `single_blob_augmented_clebsch`, `multi_blob_metriplectic`) and writes
  `metriplectic_mhd_summary.md`.
- `scripts/run_all_examples.jl`: master runner dispatching across
  `("reduced_mhd", "ideal_mhd", "inertial_mhd", "toroidal_mhd", "metriplectic_mhd")`, writing
  per-model outputs to `<runs-dir>/<model>/` and `<results-dir>/<model>/` plus a consolidated
  `<results-dir>/all_examples_summary.md`.

Every script accepts `--runs-dir` and `--results-dir` (in either `--flag value` or
`--flag=value` form, defaulting to `runs/` and `results/` in the current working directory),
writing numerical artifacts (`.csv`, `.h5`) under `--runs-dir` and rendered `CairoMakie`
figures, MP4 animations, and markdown reports under `--results-dir`. The individual model
drivers additionally accept `--example`, `--animate`/`--no-animate`, `--high-resolution`,
`--fps`, `--frame-stride`, `--plot-grid`, `--nx`, `--ny`, `--degree`, `--dt`, and `--nt`;
`scripts/run_all_examples.jl` accepts `--models all|<comma-list>`, `--runs-dir`,
`--results-dir`, `--animate`/`--no-animate`, `--high-resolution`, `--fps`, and `--nt`:

```sh
julia --startup-file=no --project=scripts scripts/verify_reconnection_growth.jl \
    --runs-dir=runs --results-dir=results

julia --startup-file=no --project=scripts scripts/reduced_mhd_examples.jl \
    --example=collisionless_reconnection --no-animate \
    --runs-dir=runs/reduced_mhd --results-dir=results/reduced_mhd

julia --startup-file=no --project=scripts scripts/run_all_examples.jl \
    --models=reduced_mhd,ideal_mhd --runs-dir=runs --results-dir=results
```
