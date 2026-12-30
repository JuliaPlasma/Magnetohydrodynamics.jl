# Release Notes

All notable changes to Magnetohydrodynamics.jl.

This package is pre-1.0, so *every* minor release is potentially breaking in the sense of
[SemVer](https://semver.org) for `0.x` versions. The sections below name what actually changed,
so that a compat-only bump can be told apart from an interface change.


## 0.1.0

### Changed

- **Robust warm-allocation checks across the test suite.**
  - Added `min_allocated(n, f, args...; kw...)` (default `n = 5` warm readings after one warm-up
    call, rejecting `n < 1` with `ArgumentError`) in `test/helpers/allocations.jl` and migrated
    138 allocation assertions across 19 test files (including the shared `_mt4_alloc*`,
    `_mt6_alloc*`, and `_alloc1`..`_alloc6` barriers in `test/helpers/metriplectic_splitting.jl`,
    `test/helpers/metriplectic_clebsch.jl`, and `test/helpers/metriplectic_relaxation.jl`, and
    the sparse Jacobian fill checks in `test/integrators/sparse_jacobian_pattern.jl`, closing
    `K115` and `K116` in `KNOWN_ISSUES.md`) to take the minimum of 5 warm readings.
  - Preserved all existing `Base.JLOptions().check_bounds` and `code_coverage` guards and positive
    allocating controls (adding a positive control in
    `test/integrators/sparse_jacobian_pattern.jl`); stateful `step!` allocation checks take the
    minimum across 5 consecutive warm steps, with checked-step wrappers on the direct
    `min_allocated` `step!` calls and `_mt6_alloc_step` verifying `GeometricSolvers.SUCCESS` on
    every warm-up and measured step (except the pre-existing `JorekViscosity(1e-6; order = 2)`
    fixture in `test/models/metriplectic_dissipation.jl` tracked as `K121` in `KNOWN_ISSUES.md`),
    while `test/integrators/metriplectic_splitting.jl` (`_mt4_alloc2`) and
    `test/models/metriplectic_convex_dissipation.jl` (`_alloc2`) forward `step!` to
    `min_allocated` without a checked-step wrapper.

- **Shared model constructor validators, throw helpers, and finiteness guards.**
  The toroidal and metriplectic model families share one set of constructor validators
  (`_validate_model_degree`, `_validate_model_nq`, `_validate_model_pos_real`,
  `_validate_model_gamma`) and seven `@noinline` vector and precision throw helpers in
  `src/models/abstract_model.jl`, and `project_constraints!` across the toroidal, metriplectic,
  and velocity models, together with `reinitialize_labels!`, share one `@inline`
  `_check_field_finite` guard with a `@noinline` throw path. Removed the unreachable
  `isfinite(rv)` throw in `_elliptic_pcg_pass!`, the duplicate pass-1 right-hand-side finiteness
  scan between `_vel_pcg_solve!` and `_vel_pcg_pass!`, and five allocating `u ./ u_max` norm copies
  in `_verify_jvp` (calling `LinearAlgebra.norm` directly); 171 net lines of source are removed.
  `K41` (which claimed the `inv_R_q`/`inv_R3_q` guard in `_build_toroidal_dissipation_workspace`
  was redundant) was disproven on non-uniform `GeneralMesh` domains and withdrawn from
  `KNOWN_ISSUES.md` with the guard retained. Error messages, validation bounds, warm 0-byte
  allocations, exported names, and documented signatures are unchanged.

- **`StateDependentClosure` and `ConvexDissipationPotential` differentiate custom callbacks with
  tagged `ForwardDiff.Dual`.** The internal `_ScalarDual` and `_ScalarDual2` types and their
  dual-only scaled helpers in `src/models/metriplectic_relaxation.jl` are replaced by first-order
  and nested second-order `ForwardDiff.Dual` using distinct `ForwardDiff.Tag` tags, and
  `ForwardDiff` is promoted to a direct dependency in `Project.toml` (`[compat] ForwardDiff =
  "1.4.7"`). User callbacks for `StateDependentClosure` and `ConvexDissipationPotential` may now use
  `::Real` type annotations (as well as untyped and `::Number` signatures) and the full Julia math
  library (such as `atan`, `asin`, and `sincos`), while concrete-float (`::Float64`/`::Float32`)
  and first-order-only callbacks (when `gradient === nothing`) remain rejected at workspace setup
  with `ArgumentError` messages naming `ForwardDiff.Dual`. Standard `ForwardDiff.Dual` edge
  semantics replace the custom extreme-scale `(mantissa, exponent)` derivative scaling and
  inactive-tangent overrides; `_SOLFluxLimiter` and its scaled arithmetic are unchanged (`K62`
  stays open). Exported types, documented signatures, and zero-allocation warm hot paths are
  unchanged. Closes `K59`, `K60`, `K61`, `K63`, and `K64` in `KNOWN_ISSUES.md`.

- **Simplified internal norms, guards, and failure returns in the positivity solvers, splitting
  integrator, and thermodynamics.**
  - Replaced internal hand-rolled Euclidean norm, finiteness, max-magnitude, and `ldexp`-scaled
    normalization helpers in `logmean_heat_step!`, `dual_mass_heat_step!`, and `viscous_substep!`
    with `LinearAlgebra.norm` (widened to `Float32` for `Float16` in the positivity solvers),
    `all(isfinite, ...)`, `maximum(abs, ...)`, and direct IEEE division while preserving 0-byte warm
    allocations and `Float64`/`Float32`/`Float16`/subnormal behaviour.
  - Removed strictly unreachable guards in the positivity solvers, `_viscous_substep_core!`,
    `MetriplecticStrangSplitting` `step!` (closing K85), and `_logmean_borchardt`, and
    factored the repeated failure `NamedTuple` literals of `logmean_heat_step!`,
    `dual_mass_heat_step!`, and `_viscous_substep_core!` into `@inline` helpers with the same field
    names and order.
  - Exported names, documented signatures, return fields, error messages, and numerical behaviour
    are unchanged.

- **Trimmed redundant work in toroidal and metriplectic model tests and split `metriplectic_relaxation.jl`.**
  - Trimmed redundant step counts, mesh sizes, and dense-LU solves in `test/models/toroidal_mhd.jl`,
    `test/models/metriplectic_mhd.jl`, `test/models/metriplectic_velocity_mhd.jl`, and
    `test/models/metriplectic_dissipation.jl` (replacing nested 2D `ForwardDiff` loops on separable
    test functions with precomputed 1D derivatives, computing `opnorm(J)` column-wise via 1D
    `ForwardDiff.derivative` helpers instead of chunked dense `ForwardDiff.jacobian`, and using
    `MetriplecticMHDPreconditioner` FGMRES or colored `UMFPACKFactorization` where appropriate)
    while keeping all mathematical assertions, `Float64`/`Float32` checks, and negative controls.
  - Split `test/models/metriplectic_relaxation.jl` into `test/models/metriplectic_relaxation.jl`
    and `test/models/metriplectic_convex_dissipation.jl` (with shared helpers in
    `test/helpers/metriplectic_relaxation.jl`) so the `metriplectic` group schedules across four
    parallel workers.

- **Standardised `ExplicitImports` quality checks.** `test/quality/explicit_imports.jl` now runs
  `test_explicit_imports` on both `Magnetohydrodynamics` and its `MagnetohydrodynamicsCairoMakieExt`
  extension with named, owner-annotated ignore tuples for non-public qualified accesses instead of
  individual `check_*` calls.

- **Distance-2 column coloring for sparse UMFPACK Jacobian assembly.**
  - `_jac_from_jvp!` (`ImplicitMidpoint` and `DiscreteGradient`), `_gauss_rk_sparse_jac!`
    (`GaussLegendreRK`), and `_strang_sub_sparse_jac!` (`MetriplecticStrangSplitting`) color the
    sparsity pattern of `jacobian_prototype` once at solver initialization using greedy distance-2
    column coloring (`_SparseColumnColoring{T}`) and evaluate one JVP per color instead of one per
    state degree of freedom.
  - Off-pattern nonzero detection uses a Freivalds check (one extra JVP along a fixed stratified
    weight vector `w` with per-row tolerance `n * eps(real(T)) * (|J| * |w|)_r`, or `S * n` for
    `S`-stage `GaussLegendreRK`) instead of uncovered-row checking, detecting both uncovered and
    same-color covered off-pattern entries and preventing large entries in one column from masking
    entries in others.
  - On any per-row mismatch, a slow error path probes columns individually and throws
    `ArgumentError` naming the exact offending column.
  - Cached warm evaluations allocate zero bytes across all four integrators, and dense patterns
    fall back to one column per color.

- **Migrated the test runner to `ParallelTestRunner` and trimmed redundant test work.**
  - `test/runtests.jl` and `test/Project.toml` now run tests via `ParallelTestRunner` instead of
    `SafeTestsets`, keeping the existing `core`, `quality`, `rmhd`, `slow`, `integrators`,
    `metriplectic`, `metriplectic2`, and `doctests` groups.
  - Split `test/models/metriplectic_clebsch_mhd.jl` into `metriplectic_clebsch_mhd.jl`,
    `metriplectic_clebsch_convergence.jl`, and `metriplectic_clebsch_jvp_guards.jl` (with shared
    helpers in `test/helpers/metriplectic_clebsch.jl`), and split
    `test/integrators/metriplectic_splitting.jl` into `metriplectic_splitting.jl` and
    `metriplectic_splitting_strang.jl` (with shared helpers in
    `test/helpers/metriplectic_splitting.jl`) for balanced parallel scheduling.
  - Replaced Cartesian-product loops in `test/quality/jet.jl` with orthogonal coverage across all
    methods, predictors, formulations, boundary conditions, meshes, dissipation operators, and
    precisions (`Float64` and `Float32`).
  - Trimmed redundant step counts, mesh sizes, and duplicate fixture setups in `test/io.jl`,
    `test/integrators/sparse_jacobian_pattern.jl`, `test/integrators/rmhd_conservation.jl`,
    `test/solvers/chacon_preconditioner.jl`, `test/models/ideal_mhd.jl`,
    `test/models/inertial_mhd.jl`, `test/models/rmhd.jl`, and
    `test/models/metriplectic_clebsch_convergence.jl` while keeping all mathematical assertions,
    `Float32`/`Float64` coverage, and negative controls.

- **The Dirichlet Poisson solve of the elliptic PCG and the congruent preconditioners is
  PoissonSolvers' `SplineOperator2DEigen`.** The PCG workspaces of the toroidal models, of the
  metriplectic models and of `MetriplecticMHDVelocity`, and the preconditioners
  `ToroidalMHDPreconditioner` and `MetriplecticMHDPreconditioner`, each hold a
  `PoissonSolvers.SplineOperator2DEigen{T}` and solve with `PoissonSolvers.solve!`, in place of
  the package's own copy of that operator. For `T` of `Float32` and `Float64`, the operator
  decomposes the 1D stiffness and mass matrices in the working precision `T`, where the copy
  decomposed them in `Float64` and rounded to `T`. For any other `T`, such as `Float16` or
  `BigFloat`, which LAPACK does not support, it decomposes them in `Float64` and rounds to `T`, as
  the copy did, through the `eigtype` keyword of PoissonSolvers 0.12.1, the new compat floor.
  Results in `Float64` are unchanged bit for bit. In `Float32` they move by round-off, by
  at most `0.21 * eps(Float32) * max(‖result‖, 1)` in norm on the six models at 8 × 7 cells,
  degree 2, and PCG iteration counts can change. One `Float32` solve is less accurate than with
  the copy, more so on finer meshes: against a dense `Float64` solve of the same Galerkin system,
  its relative error is up to 19 `eps(Float32)` on 6 × 5 cells and up to 96 on 16 × 16 cells,
  for degree 1 to 3 and domains scaled by `1e-8` to `1e8`, where the copy stays within 2.5. The
  solve preconditions an iteration, so a less accurate solve moves the iteration count, and the
  converged result only within the tolerance of that iteration. The exported names and their
  documented signatures are unchanged.

- **`MetriplecticMHDPotential` and the two Clebsch models share their load kernels, helpers and
  invariants.** The four thermodynamic load kernels, the `S_m` wrapper, the work-type scratch,
  the pin-wall predicates, `project_constraints!`, the sparse Jacobian prototypes, the blob
  projection, the bracket check and the common part of `invariants` have one definition each
  for `MetriplecticMHDPotential`, `MetriplecticMHDClebsch` and `MetriplecticMHDAugmentedClebsch`,
  in `src/models/metriplectic_clebsch_mhd.jl`; about 690 repeated lines of source are gone. The
  shared code is the Clebsch code, so `MetriplecticMHDPotential` changes in two places, both by
  round-off: `residual!`, `jvp!` and `invariants` compute the temperature and the internal
  energy in the log form of the Clebsch models, `exp(log V + log m + (γ - 1) (s + log m))` for
  the internal energy, instead of the power form `V m^γ exp((γ - 1) s)`; and `invariants`
  computes the kinetic energy with the overflow-safe scaled dot product of the Clebsch models.
  `verify_structure` moves with them: on the graded `8×8` state of
  `multi_blob_metriplectic_mhd`, its finite-difference `jvp_error` rises from 126 to 130
  `eps(Float64)`, past the default `rtol = 128 * eps(T)` (the floor of K44), so the test of that
  state passes `rtol = 256 * eps(T)`. The Clebsch models compute what they computed before for
  `Float32` and `Float64`. For an element type wider than `Float64`, such as `BigFloat`, the
  scaled dot of the shared `invariants` accumulates at model precision, so the kinetic energy of
  all three models, and the energy with it, is no longer rounded to `Float64`. Without
  dissipation their hot paths still skip the mass solves of the projected derivatives, which a
  new test checks. The exported names and their documented signatures are unchanged.

- **One elliptic PCG and one congruent preconditioner core for the toroidal and metriplectic
  models.** `ToroidalMHDPotential`, `ToroidalMHDClebsch`, `MetriplecticMHDPotential`,
  `MetriplecticMHDClebsch` and `MetriplecticMHDAugmentedClebsch` solve the elliptic constraint of
  `project_constraints!` with one two-pass PCG, and `ToroidalMHDPreconditioner` and
  `MetriplecticMHDPreconditioner` share one congruent density scaling, one pinned-boundary mass
  solve, one three- and one five-argument `refresh!` and one `apply_preconditioner!` entry, in
  `src/solvers/elliptic_pcg.jl`. The two copies of each had drifted. Both preconditioners now
  divide `n / n_bg` in the density scaling, so the toroidal scaling moves by one rounding at a
  `n_bg` that is not a power of two. For a residual with a non-finite entry,
  `apply_preconditioner!` of `MetriplecticMHDPreconditioner` returns an all-`NaN` `z`, as
  `ToroidalMHDPreconditioner` does; it returned `NaN` in only part of `z`. For an all-zero
  residual both return `z = 0` without applying the model's blocks. The exported names and their
  documented signatures are unchanged.

- **`ImplicitMidpoint` and `DiscreteGradient` share their step plumbing.** One alias check and one
  set of trial prediction and reconstruction hooks serve both methods. `DiscreteGradient` builds
  its nonlinear solver through the set-up that `ImplicitMidpoint` and `GaussLegendreRK` use, which
  takes the sparse Jacobian prototype of UMFPACK from the method's step parameters, so each method
  keeps its own pattern. The dense and sparse Jacobian fills of both methods build each column from
  the method's Jacobian–vector product in one shared loop each. Each loop copies its input once
  into the step buffer `diff`, which no step Jacobian–vector product writes, and linearises at the
  copy, so the fills are exact when the input is itself one of the step buffers (`u_mid`,
  `res_buf`, `col_buf`, `e_k`). Before this change, the `DiscreteGradient` fills were not exact at
  such an input: the first column overwrote it and the later columns linearised at another state,
  with a relative error of 1e-3 to 1e-2 on `ReducedMHD`, and a model with its own discrete-gradient
  hooks threw an alias error. The `ImplicitMidpoint` fills were exact. No caller in the package or
  in GeometricSolvers passes such an input, so no step is affected. `DiscreteGradient` now also
  allocates `diff` for a model with its own discrete-gradient hooks when the linear solver is not
  matrix-free. No result changes: two steps of each method on `ReducedMHD`, through GMRES, LU and
  UMFPACK, and of `DiscreteGradient` on `ToroidalMHDPotential` give the same states as before the
  change, bit for bit, and a warm `step!` allocates as much as before. New tests check that each
  UMFPACK method hands its own prototype to the solver, and that the fills are exact at an input
  that aliases a step buffer.

- **The lifted Clebsch metric-bracket oracle moves from the package to the tests.** The reference
  implementation of the lifted metric bracket of `MetriplecticMHDAugmentedClebsch`, the 15 methods
  of the internal functions `_clebsch_lift`, `_clebsch_hamiltonian_pullback_derivs`,
  `_clebsch_metric_bracket` and their helpers, served only the Clebsch tests. It is now
  `test/helpers/clebsch_metric_bracket.jl`, unchanged except that it names the four package
  internals it calls as `Magnetohydrodynamics._name`, so the package no longer defines it.
  None of these names was exported or documented.

- **GeometricSolvers 0.1, from 0.1.9 on, comes from the General registry.** `Project.toml`,
  `test/Project.toml`, `docs/Project.toml` and `scripts/Project.toml` no longer pin GeometricSolvers
  through `[sources]` to an unregistered commit. `Project.toml` and `scripts/Project.toml` set
  `[compat] GeometricSolvers = "0.1.9"`; the test and docs environments take the bound of the
  package. 0.1.9 is the newest registered release and the only one this package is tested against,
  so the Downgrade job and the other jobs test the same release; it is not a proven minimum. Pkg
  honours `[sources]` only in the active project, so a user of the package already resolved a
  registered release while CI tested the pinned commit; CI and users now resolve the same registered
  releases. With the old pin, `init_integrator` threw a `MethodError` from GeometricSolvers' walk
  for `ForwardDiff.Dual` types on Julia 1.14; the registered release does not. This closes `K1` of
  `KNOWN_ISSUES.md`.

- **`ConvexDissipationPotential{T}(kappa, alpha_fs)` is removed.** The type parameters of
  `ConvexDissipationPotential` are the types of the potential and its gradient, not a precision, so
  the object that `ConvexDissipationPotential{Float64}(kappa, alpha_fs)` returned was not an
  instance of `ConvexDissipationPotential{Float64}`. Use `ConvexDissipationPotential(kappa,
  alpha_fs)` or the keyword form: the precision follows the arguments, and a model converts the
  coefficients to its own element type. `eltype` still gives the precision of the SOL limiter.

- **`IdealMHD` and `InertialMHD` share one copy of their common code.** The new internal
  supertypes `_AbstractDeRhamMHDModel{T}` (of both models) and `_AbstractDeRhamMHDPreconditioner{T}`
  (of `IdealMHDPreconditioner` and `InertialMHDPreconditioner`), in `src/models/derham_mhd.jl`,
  carry the code that both model files defined identically: the accessors (`eltype` of each model
  and of each preconditioner, `field_space`, `layout`, `has_gauge`), the weak divergence, the weak
  divergence-free projection, the boundary and `nq` constructor guards, the vector guards, the
  domain extents, both `refresh!` methods, `apply_preconditioner!` and the two error helpers of the
  preconditioners. A fix there now reaches both models. Exports, type parameters, fields and error
  messages are unchanged; the constructor guards still name their own model.

- **Model compile-time optimisation and CI group split.** Factored mesh- and dissipation-independent
  hot-path operators (`_ScalarOps`, `_BracketOps`, and per-model geometry
  bundles) out of `ReducedMHD`, `ToroidalMHDPotential`, `ToroidalMHDClebsch`,
  `MetriplecticMHDPotential`, `MetriplecticMHDVelocity`, `MetriplecticMHDClebsch`,
  `MetriplecticMHDAugmentedClebsch`, and their preconditioners while keeping all struct fields
  concrete, all warm hot paths at 0 B (`--check-bounds=auto`), and all `JET.report_opt` checks
  clean. Deduplicated identical `JET.report_opt` signatures, reduced `@test`-helper specialization
  overhead, moved `test/integrators/metriplectic_splitting.jl` into `integrators`, and split the
  remaining metriplectic test suite across `metriplectic` and `metriplectic2` (with
  `once = ["quality", "metriplectic", "metriplectic2"]` in `test/ci-groups.toml`).

- **Renamed axisymmetric toroidal MHD API, files, scripts, and documentation (`ToroidalMHD*`).**
  Renamed the axisymmetric toroidal MHD public types and constructors without deprecation
  aliases: `SNOMHDPotential` -> `ToroidalMHDPotential`, `SNOMHDClebsch` -> `ToroidalMHDClebsch`,
  `SNODissipation` -> `ToroidalMHDDissipation`, `SNOMHDPreconditioner` -> `ToroidalMHDPreconditioner`,
  `blob_sno_mhd` -> `blob_toroidal_mhd`, and `multi_blob_sno_mhd` -> `multi_blob_toroidal_mhd`.
  Renamed the source, test, verification, example, and documentation files (`src/models/toroidal_mhd.jl`,
  `src/models/toroidal_dissipation.jl`, `src/solvers/toroidal_preconditioner.jl`,
  `test/models/toroidal_mhd.jl`, `test/models/toroidal_dissipation.jl`,
  `scripts/verify_toroidal_mhd.jl`, `scripts/toroidal_mhd_examples.jl`,
  `docs/src/theory/toroidal_mhd.md`, and `docs/src/manual/toroidal_mhd.md`) and updated the
  `scripts/run_all_examples.jl` model group name from `dissipative_mhd` to `toroidal_mhd`.

- **Dependency compatibility.** `[compat]` in `Project.toml` and `scripts/Project.toml` is
  `SimpleSplines = "0.9"` and `GeometricBase = "0.15.7"`, and `PoissonSolvers` is `"0.12.1"` in
  `Project.toml`, for the `eigtype` keyword of the Dirichlet Poisson entry above, and `"0.12"` in
  `scripts/Project.toml`.
  SimpleSplines 0.8.1 bounds the quadrature tuple of `TensorProductQuadrature`, which removes the
  five Julia 1.14 JET reports in this package's SimpleSplines calls. SimpleSplines 0.9 takes
  `nbasis` from GeometricBase and requires GeometricBase 0.15.7, which is therefore the floor here
  too, and PoissonSolvers 0.12 is the release that installs with SimpleSplines 0.9. None of the breaking
  changes of SimpleSplines 0.7, 0.8 and 0.9 or of PoissonSolvers 0.11 and 0.12 reaches a name
  this package uses. SimpleSplines 0.9 leaves fewer methods of `Base.zeros`, so JET no longer
  infers the vector type of some work buffers, and these buffers now assert `::Vector{T}`.
  On Julia 1.14, JET also inferred the basis `V0` of the de Rham complex in
  `IdealMHDPreconditioner` and `InertialMHDPreconditioner` as possibly one-dimensional, and the
  free-basis sizes in `MetriplecticMHDVelocity` as possibly ranges, and reported three calls with
  no matching method. These values now assert `TensorProductBasis{T, 2}` and `Int`, which every
  `DeRhamComplex` and every `Free()` B-spline basis already satisfies.
  SimpleSplines 0.9 and PoissonSolvers 0.12 do not change results: four `GaussLegendreRK(2)`
  steps of `ReducedMHD` and three `DiscreteGradient` steps of `ToroidalMHDPotential` give the
  same states, bit for bit, as with SimpleSplines 0.8.2 and PoissonSolvers 0.11.1.
  PoissonSolvers 0.11 rounds the symbols of the 2D periodic Poisson and Helmholtz solvers
  differently, so `IdealMHD`, `InertialMHD` and `ReducedMHD` results move by round-off: a few eps
  normwise for one solve, and about `1e-13` relative after a few time steps.
  `PoissonSolvers.issolvable`, which `lamb_dipole` asks, is new in PoissonSolvers 0.10.2.
  PoissonSolvers 0.10.3 and later refuse B-spline bases of degree 0 on any axis:
  `PoissonSolvers.issolvable` is false, and `PoissonSolverSpline` and `HelmholtzSolverSpline` with
  `β > 0` raise an `ArgumentError`. Earlier versions accepted some such bases and returned
  non-finite or wrong, non-convergent solutions without an error. So `lamb_dipole(space;
  formulation = :coupled)` on a periodic `FieldSpace` of degree 0 now projects the lab-frame
  streamfunction and returns a finite state, where it returned a non-finite `phi` (`K86`, now
  closed), and `ReducedMHD` refuses such a space with an `ArgumentError`. PoissonSolvers 0.10.0
  also refuses a right-hand side or result of another element type in `solve`/`solve!`. Every
  model builds its PoissonSolvers solvers on bases of degree >= 1, so behaviour is unchanged for
  supported inputs. With the SimpleSplines floor, the periodic mass factors of a `GradedMesh` are
  `CyclicBandedMass` rather than a CHOLMOD `FactorizedMass`, so `IdealMHDPreconditioner`'s
  `apply_preconditioner!` on a periodic `GradedMesh` allocates 0 bytes per call, where it allocated
  25–35 kB (`K11`, now closed).
- **CI test groups.** Added `test/ci-groups.toml` splitting the test suite into seven CI groups
  (`core`, `quality`, `rmhd`, `slow`, `integrators`, `metriplectic`, and `metriplectic2`, with
  `once = ["quality", "metriplectic", "metriplectic2"]`) and moved the slow model, I/O, quality,
  and integrator test files out of `core` in `test/runtests.jl` (closing `K8` and `K10`).
- **`IdealMHD` and `InertialMHD` type every field concretely.** The de Rham complex, the field
  space, the three `KroneckerMass` operators and the Poisson solver are type parameters:
  `IdealMHD{T, DR, FS, M1X, M1Y, M2, PS}` and `InertialMHD{T, DR, FS, M1X, M1Y, M2, PS}`. So
  `IdealMHD(V0)`, `InertialMHD(V0; de)`, `field_space(m)`, `IdealMHDPreconditioner(m)` and
  `InertialMHDPreconditioner(m)` infer their return types (closing `K15` and `K21`).
  `InertialMHD` and `InertialMHDPreconditioner` lose the type parameter `SB`: the electron-inertia
  factor `S_B_chol` is a `Union{Nothing, SparseArrays.CHOLMOD.Factor{Float64, Int}}` field, so
  `d_e = 0` and `d_e > 0` give the same model type, and `InertialMHD(V0; de)` infers for both.
  `IdealMHDPreconditioner` takes the model type as its second parameter, as
  `InertialMHDPreconditioner` does. Each mesh and boundary-condition combination is now its own
  model type, so the integrators and the solvers compile once per combination. Code that names the
  old parameters, such as `InertialMHD{T, Nothing}`, must change; `IdealMHD{T}` and
  `InertialMHD{T}` still match every model of element type `T`.

### Fixed

- **Guard subnormal step underflow in cubic `verify_structure`.** `_verify_jvp` floors the
  finite-difference step `h` at `floatmin(T) / eps(T)` (and skips second-pass block scaling when
  `norm(u) < floatmin(T) / eps(T)`) so `h / 2`, `h * v`, and residual samples stay in the
  normal floating-point range; two-step Richardson refinement always runs for cubic models at
  subnormal state magnitudes instead of producing `NaN` or missing broken JVPs.
- **Infer `MetriplecticMHDPreconditioner(::MetriplecticMHDPotential)` concretely.** Selecting
  the viscous Schur complement data via a compile-time trait on `model.dissipation` removes the
  `Union` return type on ideal and dissipative potential models alike.
- **Guard non-finite and zero-primal densities in discrete-gradient scaling.** `_dg_scale_shift`
  returns `0` for non-finite, zero, or zero-primal non-plain `Real` inputs (such as
  `ForwardDiff.Dual` with zero primal and nonzero partials) instead of calling `exponent`, so
  `dg_residual!` and `dg_jvp!` return non-finite outputs rather than throwing `DomainError` when
  density entries are `Inf`.
- **Delegate `MetriplecticStrangSplitting` Jacobian fills through `_jac_from_jvp!`.** Adding a
  `diff` buffer to `_StrangSubstepParams` removes duplicate column loops and keeps dense and
  sparse substep Jacobian fills safe when `x` aliases a substep buffer.
- **Document all concrete `AbstractTimeIntegrator` subtypes.** The `AbstractTimeIntegrator`
  docstring lists `ImplicitMidpoint`, `GaussLegendreRK`, `DiscreteGradient`, and
  `MetriplecticStrangSplitting`.

- **`ToroidalMHDPotential`, `ToroidalMHDClebsch` and `ToroidalMHDPreconditioner` accept a subnormal
  Float32 `n_bg` (closing `K33`).** The congruent density scaling computed `inv(n_bg)`, which
  overflows to `Inf32` for `n_bg < 1 / floatmax(Float32)`, so `project_constraints!` and `refresh!`
  threw at `n_bg = 1.0f-39` even when `n / n_bg` is of order one. The scaling divides `n / n_bg`,
  as the metriplectic models did.

- **The dissipation parameter of `ReducedMHD` admits only what the constructor accepts.** The
  type parameter `D` of `ReducedMHD{T, F, …, D}` is bound to `Union{Nothing,
  DoubleBracketDissipation{T}}`, where it was `Union{Nothing, AbstractDissipation}`. The
  constructor already rejected every other dissipation with an `ArgumentError`, and still does.
  Writing the type `ReducedMHD{T}` with a `T` that is not an `AbstractFloat` (`ReducedMHD{Int64}`,
  `ReducedMHD{Rational{Int64}}`, `ReducedMHD{Any}`) now raises a `TypeError` from
  `DoubleBracketDissipation`, where it formed a `UnionAll`; no model is affected, as the
  constructor could not build one with such a `T` before either, and `ReducedMHD{Float32}` and
  `ReducedMHD{Float64}` still form.
  On Julia 1.14, JET analysed `residual!` and `jvp!` of the `:coupled` formulation with a
  `ToroidalMHDDissipation` in the field and reported four calls with no matching method; these
  reports are gone. Julia 1.13 reported nothing before and after.

- **`lamb_dipole(space; formulation = :coupled)` asks `PoissonSolvers.issolvable` which route
  to take.** It caught every `ArgumentError` of `PoissonSolverSpline` and then projected the
  lab-frame streamfunction, so any other `ArgumentError` of the constructor also selected that
  projection. Now it projects only where the basis is not solvable, and every error of the
  constructor propagates. The docstring states that `de` has no effect: with ψ = 0,
  ψ̄ = ψ − de²Δψ = 0 for every `de`.

- **A step that retries after a `NONFINITE` solve counts both solves.** When the solve from an
  extrapolated guess stops `NONFINITE`, `step!` solves again from the current state. The status it
  returned, and the `total_iterations` and `total_jvp_calls` of `integrate!`, counted only the
  retry. For `ImplicitMidpoint`, `DiscreteGradient` and `GaussLegendreRK`, the status now adds the
  iterations, step failures, residual calls (`f_calls`) and JVP calls (`jvp_calls`) of the
  discarded solve, and both totals include it. The `NONFINITE` status that these three return when
  a solve succeeds but the reconstructed state is not finite now keeps the call counts of the
  solves, where it reported 0. The reversible substep of `MetriplecticStrangSplitting` retries the
  same way. The status of its `step!` now sums the iterations, step failures, `f_calls` and
  `jvp_calls` of every solve of the step, the discarded one included, on success, after a failed
  reversible substep and after a failed second dissipative half-step; the call counts saturate at
  `typemax(Int16)`. With `viscous_substep = true` the dissipative half-steps run a CG and a heating
  solve, not a Newton solver: their iterations enter `iterations`, and they add nothing to
  `f_calls` or `jvp_calls`. These paths reported 0 calls before (`K84`, now closed). A failed first
  dissipative half-step still returns the status of that solve unchanged, and the `NONFINITE` status
  of a substep whose solve succeeded but whose projected state is not finite keeps the counts of
  that solve. `IntegratorCache` has one field for the JVP calls, `last_jvp_calls`: those of every
  solve of the last `step!`, a discarded one included, and 0 for a direct solver. `step!` of every
  integrator sets it and `integrate!` adds it on every step, so `total_jvp_calls` is unchanged. The
  field has no docstring of its own and was never released. The docstring of
  `MetriplecticStrangSplitting` now states what the status of its `step!` counts and what
  `last_jvp_calls` holds. The computed states do not change, and a warm `step!` and `integrate!`
  still allocate 0 B.

- **`MetriplecticMHDPreconditioner` scales both `MetriplecticStrangSplitting` substeps at the
  iterate's density.** Both substep residuals apply ``S_m`` at the new density ``m_x``, as the
  `DiscreteGradient` residual does, but the preconditioner evaluated its density scaling at the
  midpoint ``(m_{\mathrm{prev}} + m_x)/2``, the `ImplicitMidpoint` point. The two scalings
  differed by about the density change over half a step; the number of Jacobian–vector products
  does not change measurably, and the converged states agree to the Newton tolerance.

- **`project_constraints!` of `MetriplecticMHDPotential`, `MetriplecticMHDClebsch`,
  `MetriplecticMHDAugmentedClebsch`, `ToroidalMHDPotential` and `ToroidalMHDClebsch` refines its
  elliptic solve and reports non-convergence.** The preconditioned CG for ``S_m \phi = b`` left its
  loop without a signal at the iteration limit or on a breakdown: on a 16×16 mesh with degree 3 or 4
  and density contrast 1e6 it stopped at the iteration limit with a relative residual of 4e-12 to
  1e-11, 1,100–2,800 times the solver tolerance. On 32×32 to 128×128 meshes its recursive residual
  reached the tolerance while the true residual stayed above it. The solve now runs a second pass
  from the first pass's result, which brings the 16×16 case to about 2 times the tolerance and
  lowers the true residual by about an order of magnitude on 32×32 to 128×128 meshes. It throws an
  `ArgumentError` when the second pass stops above its tolerance, at the iteration limit or on a
  breakdown. It does not test the true residual against a fixed bound, because a converged Float32
  solve on a 448×448 or finer mesh leaves a true residual above `sqrt(eps(T))`. The second pass
  costs under 1 % of a `DiscreteGradient` step.

- **An active `AbstractMetriplecticDissipation` subtype that lacks one of the four tendency
  hooks of `MetriplecticMHDPotential` throws an `ArgumentError` that names the hook.** The
  residual, JVP, discrete-gradient residual and discrete-gradient JVP hooks fell back to adding
  nothing. A subtype that forgot the discrete-gradient residual therefore ran the ideal
  dynamics: `verify_structure` passed, every `DiscreteGradient` step reported `SUCCESS`, and the
  entropy did not change. Every built-in operator defines all four hooks, so no built-in model
  changes; the optional hooks (wall pins, adaptation, workspace) keep their defaults. The
  `verify_structure` docstring no longer claims that every model checks a dissipation law, and
  the heading of the manual's dissipation table counts its seven operators.

- **A sparse Jacobian with `UMFPACKFactorization()` no longer drops entries silently.** Its
  pattern holds the entries that are nonzero at fixed probe states, and the Jacobian fills of
  `ImplicitMidpoint`, `GaussLegendreRK`, `DiscreteGradient` and the dissipative substep of
  `MetriplecticStrangSplitting` wrote only those entries. A state could make an entry nonzero that
  is zero at every probe: with `StateDependentClosure(alpha = z -> c * max(0, z.T - 0.5))` on
  `MetriplecticMHDPotential`, the probes' temperature (below 0.11) removes every dissipative entry
  of the `stilde` rows. Newton then converged with several times the iterations of
  `LUFactorization()`, or stopped `NONFINITE` where `LUFactorization()` succeeded. Each fill now
  compares the entries of every Jacobian column on and off the pattern, and throws an
  `ArgumentError` that names the column when an entry outside it exceeds `n·eps` times the largest
  entry of the column, the rounding bound of a sum of `n` terms. The rounding residue that some
  states leave in a structurally zero entry stays below that bound (at most 0.05 `eps` relative,
  measured on the 16×16 configurations of the test suite); the threshold closure above leaves
  entries of at least `8e7 eps` relative already at `c = 1e-10`. The pattern of an
  UMFPACK factor is fixed when the integrator is initialised, so such a step needs
  `LUFactorization()` or the default `GMRES`. The check does not change the fill time measurably
  (10×10 and 16×16, `p = 2`).

- **`verify_structure` on a periodic `ReducedMHD` with `formulation = :reduced` and `de > 0`
  evaluates the energy consistency check on the field that `invariants` evaluates.** The
  Helmholtz solve leaves a rounding residue in the mean of `ψ`; `invariants` removes it, and the
  check's operator energy did not, so it compared `½ ψᵀKψ` of two different fields. On a constant
  state, where every energy is rounding, the check then failed: with SimpleSplines 0.6.2 and later,
  whose periodic assembly leaves that residue nonzero, the state `ones` on a 6×7 mesh reported an
  energy error of `7.2e-4` in `Float32` and `5.2e-14` in `Float64`, against the bound of
  `128 eps`. The check now removes the same mean; the errors are `2.3e-10` and `7.0e-19`.

- **The blob initial states of `MetriplecticMHDPotential`, `MetriplecticMHDClebsch` and
  `MetriplecticMHDAugmentedClebsch` keep `stilde / m` in the requested specific-entropy range
  where the lumped-mass fallback fires.** The fallback lumped `m` but kept the consistent
  projection of `stilde`, so `stilde / m` no longer matched the requested specific entropy.
  For the default blob on an 8×8 `p = 2` mesh, `blob_metriplectic_mhd` returned temperatures
  up to 96 where at most 21 was requested (up to 426 with `p = 3`). The fallback now lumps
  `stilde` with `m`, as the toroidal and velocity models already do, so each nodal
  `stilde / m` is an `m`-weighted mean of the requested specific entropy.
  `multi_blob_metriplectic_mhd` uses the same projection. With `wall_bc = :dirichlet` and a
  dissipation that pins only one of `m` and `stilde` at the wall, the constructors overwrite that
  field's wall degrees of freedom with its background lift and keep the other field's lumped
  value, so `stilde / m` at the wall nodes can fall about 1 % below the requested minimum; when
  both fields or neither are pinned, the nodal ratio stays in range. `DiscreteGradient()` on a
  coarse `5×5` mesh with the default sharp blob now integrates at spline degrees `p = 2:4`
  instead of ending in `NONFINITE` or `MAXITERS` (closing `K46`).

- **`MetriplecticMHDVelocity` rejects `ImplicitMidpoint` and `GaussLegendreRK`.** Its residual
  is the force for the state-dependent velocity mass ``\mathbb{M}_{nR^3}``, while
  `mass_apply!` applies a constant mass, so these constant-mass integrators integrated a wrong
  velocity equation (one step from the default `blob_metriplectic_mhd` state changed the
  velocity 2–6× less than a `DiscreteGradient` step on `p = 2` meshes from 4×3 to 12×12).
  `init_integrator` now throws `ArgumentError` for both and names `DiscreteGradient()`; the
  model's `s`-stage sparse Jacobian prototype, which only these integrators used, is removed.
- **All five preconditioners reject `GaussLegendreRK(s)` with ``s \ge 2``.**
  `ChaconPreconditioner`, `IdealMHDPreconditioner`, `InertialMHDPreconditioner`,
  `ToroidalMHDPreconditioner`, and `MetriplecticMHDPreconditioner` approximate the one-stage
  Newton Jacobian; a multi-stage step failed with a `DimensionMismatch`. `refresh!` now throws
  an `ArgumentError` that names the supported methods (`ImplicitMidpoint`, `DiscreteGradient`,
  `GaussLegendreRK(1)`), and each docstring states the restriction.
- **`ChaconPreconditioner` linearises a `GaussLegendreRK(1)` step at its stage.** The stage
  ``U_1`` is the midpoint itself, so `refresh!` now freezes the fields at ``U_1``, as the
  toroidal and metriplectic preconditioners do, instead of at ``(u_{\mathrm{prev}} + U_1)/2``.
- **The viscous heating solve of `MetriplecticStrangSplitting` reports `LINESEARCH_FAILED`** when
  its line search fails, instead of `MAXITERS`. No test reaches this exit (`K81`).

### New Features

- **Metriplectic reduced MHD verification suite, example benchmarks, and `Documenter` manual
  (`scripts/verify_metriplectic_mhd.jl`, `scripts/metriplectic_mhd_examples.jl`,
  `docs/src/theory/metriplectic_mhd.md`, and `docs/src/manual/metriplectic_mhd.md`).**
  Added `scripts/verify_metriplectic_mhd.jl` (accepting `--runs-dir` and `--results-dir`)
  verifying exact First Law ($\Delta H_h = 0$), mass conservation ($\Delta M_h = 0$), and
  Second Law ($\Delta S_h \ge 0$) across Formulations I–III (`MetriplecticMHDVelocity`,
  `MetriplecticMHDPotential`, `MetriplecticMHDClebsch`, `MetriplecticMHDAugmentedClebsch`)
  and all six metriplectic dissipation classes, spatial $L^2$ convergence order $\ge p + 1$
  across $p \in 1:4$, second-order temporal accuracy for `DiscreteGradient` and
  `MetriplecticStrangSplitting`, $2 \times 2$ Rayleigh–Ritz CG restoration (4 CG iterations)
  versus raw CG failure in `viscous_substep!`, logarithmic-mean heat positivity across
  $\Delta t \in [10^{-2}, 10^4]$ versus Crank–Nicolson negativity in `logmean_heat_step!`
  plus `dual_mass_heat_step!`, Onsager–Casimir $\mathcal{T}$-parity with unsymmetrized
  closure control, and augmented Clebsch `reinitialize_labels!`. Added
  `scripts/metriplectic_mhd_examples.jl` (registered as `"metriplectic_mhd"` in
  `scripts/run_all_examples.jl`) running six single- and multi-blob metriplectic interchange
  benchmarks contrasting ideal, JOREK viscosity (versus non-metriplectic
  `ToroidalMHDDissipation`), Newtonian + Onsager Type A/B, `MetriplecticDoubleBracket`,
  and `MetriplecticMHDAugmentedClebsch` trajectories and thermodynamic budgets. Added
  `docs/src/theory/metriplectic_mhd.md` and `docs/src/manual/metriplectic_mhd.md` and updated
  `docs/make.jl`, `docs/src/index.md`, `docs/src/references.md`, and `docs/src/library/`
  with verified metriplectic literature references and runnable doctests.
- **Metriplectic Strang splitting, decoupled Rayleigh–Ritz JOREK viscous substep, and
  positivity-preserving thermodynamic solvers (`MetriplecticStrangSplitting`,
  `viscous_substep!`, `logmean_heat_step!`, `LogMeanHeatWorkspace`, `dual_mass_heat_step!`,
  and `DualMassHeatWorkspace`).**
  Added `viscous_substep!(u_next, model, u_prev, dt; cg_maxiter, rayleigh_ritz)` implementing
  the decoupled Crank–Nicolson JOREK viscous substep paired with a positive lumped
  discrete-gradient heating update and an orthonormalized $2 \times 2$ Rayleigh–Ritz Galerkin
  projection onto $\mathrm{span}\{\hat{\Phi}^n, \tilde{\Phi}_k\}$ (with clean fallback to 1D
  projection or zero on degenerate subspaces), restoring machine-precision First Law
  ($|\Delta H_h|/H_h < 10^{-13}$ in `Float64`), $\Delta K_h < 0$, $\Delta S_h > 0$, and
  pointwise $T^{n+1} \ge T^n > 0$ even under truncated 4-iteration CG at $\Delta t = 10$.
  Added `logmean_heat_step!` (with preallocatable `LogMeanHeatWorkspace`) solving the
  logarithmic-mean discrete-gradient heat step in log-temperature variables $\xi = \ln T$ with
  exact analytic Jacobian and backtracking, conserving internal energy, ensuring
  $\Delta S_h \ge 0$, and enforcing the $\Delta t$-independent bounds
  $T_{\min}^n \le \bar{T}_I \le T_{\max}^n$ and
  $T_I^{n+1} \ge T_I^n \exp(-T_I^n / T_{\min}^n) > 0$. Added `dual_mass_heat_step!` (with
  preallocatable `DualMassHeatWorkspace`) solving coupled $2 \times 2$ PSD Onsager mass–heat
  diffusion (`:fickian` and `:diagonal`) in unconstrained dual entropy variables
  $(\xi_m, \ln T)$ with logarithmic-mean face density mobility, guaranteeing $m > 0$ and
  $T > 0$ at every Newton iterate with exact $M_h$ and $U_h$ conservation and $\Delta S_h \ge 0$.
  Added `MetriplecticStrangSplitting <: AbstractTimeIntegrator` implementing
  $\Phi_{\Delta t/2}^{\mathrm{diss}} \circ \Phi_{\Delta t}^{\mathrm{rev}} \circ \Phi_{\Delta t/2}^{\mathrm{diss}}$
  with second-order temporal accuracy on converged substep solves, exact First Law and mass
  conservation under `wall_bc = :isolated` (and `rayleigh_ritz = true` when `viscous_substep = true`),
  $\Delta S_h \ge 0$, ideal time-reversibility, $\mathcal{T}$-equivariance of the dissipative
  half-steps, optional `viscous_substep = true` mode for pure `JorekViscosity` models, and
  zero-allocation warm stepping in `Float64` and `Float32`.
- **Canonical thermal-displacement and augmented Lin-label metriplectic Clebsch models,
  dissipative lift, exact gauge re-initialization, and Clebsch preconditioning
  (`MetriplecticMHDClebsch`, `MetriplecticMHDAugmentedClebsch`, `reinitialize_labels!`, and
  `MetriplecticMHDPreconditioner`).** Added `MetriplecticMHDClebsch` implementing the minimal
  two-pair thermal-displacement Clebsch formulation $(m, \tilde{s}, \alpha, \lambda, \Phi)$
  with Noether-momentum entropy conservation ($\lambda \mapsto \lambda + c$), exact ideal
  energy/mass/entropy conservation under `DiscreteGradient()`, and symplectic
  `ImplicitMidpoint` / `GaussLegendreRK` integration. Added `MetriplecticMHDAugmentedClebsch`
  implementing the eight-dynamical-field augmented Lin-label Clebsch representation
  $(m, \tilde{s}, a, b, \alpha, \lambda, \pi_a, \pi_b, \Phi)$ initialized with
  endpoint-pinned $(a, b) = (\ln(R / R_{\min}), Z)$ (domain-averaged $\{a, b\} = 1$ to
  floating-point/spline-solve accuracy and pointwise $\{a, b\} \approx 1$ to B-spline
  approximation accuracy), weak momentum map
  $\varpi = \{m, \alpha\} + \{\tilde{s}, \lambda\} + \{a, \pi_a\} + \{b, \pi_b\}$,
  polynomial singularity-free dissipative lift
  $(\vec{w}_F, \widehat{F}_m, \widehat{F}_{\tilde{s}})$, and gauge-compensated dissipative force
  $\vec{G}_{\mathrm{diss}} = R^2\vec{f}_{\mathrm{visc}} - \dot{m}_{\mathrm{diss}}\nabla\alpha
  - \dot{\tilde{s}}_{\mathrm{diss}}\nabla\lambda$
  supporting `JorekViscosity`, `NewtonianViscosity` ($p \ge 2$), `OnsagerDiffusion`
  (Type A and Type B), and `CompositeDissipation`, preserving $D_t a = D_t b = 0$,
  anti-symplectic $\mathcal{T}$-parity with
  $J_{\mathrm{aug}}\circ\mathcal{T} = \mathcal{T}\circ J_{\mathrm{aug}}$,
  and $J_{\mathrm{aug}}$-projected $O(h^{p+1})$ convergence to `MetriplecticMHDPotential`.
  Added `reinitialize_labels!(u, model; axis = :Z | :R)` to reset
  $(a, b) \leftarrow (\ln(R / R_{\min}), Z)$
  and reconstruct $(\pi_a, \pi_b)$ from $\varpi_{\mathrm{res}}$, and extended
  `MetriplecticMHDPreconditioner` and `blob_metriplectic_mhd` to both Clebsch models with
  zero-allocation hot paths and exact analytic `jvp!`/`dg_jvp!` in `Float64` and `Float32`.
- **Metriplectic relaxation brackets, $\mathcal{T}$-even closures, and convex dissipation
  potentials (`MetriplecticDoubleBracket`, `GlobalRelaxation`, `StateDependentClosure`, and
  `ConvexDissipationPotential`).** Added four composable `AbstractMetriplecticDissipation`
  operators for `MetriplecticMHDPotential` supporting `CompositeDissipation`, exact analytic
  `jvp!`/`dg_jvp!`, and zero-allocation hot paths in `Float64` and `Float32`:
  `MetriplecticDoubleBracket(alpha)` for scalar or spatially varying (including wall-vanishing)
  local Casimir-preserving relaxation conserving $H_h$, $M_h$, and pure-mass Casimirs under
  `DiscreteGradient()` with $\Delta S_h \ge 0$; `GlobalRelaxation(gamma0; weight = :mu | :V)`
  implementing the mass-projected global Cauchy–Schwarz bracket relaxing toward isoenergetic
  equilibrium ($\delta S \parallel \delta H$) without cancellation; `StateDependentClosure`
  wrapping nonnegative $(\eta(z), \zeta_b(z), \alpha(z))$ closures with algebraic
  $\mathcal{T}$-even symmetrization; and `ConvexDissipationPotential` implementing non-quadratic
  GENERIC dissipation potentials including a smooth free-streaming SOL heat-flux limiter
  saturating at $q_{\mathrm{fs}} = \alpha_{\mathrm{fs}} n T^{3/2}$.
- **Velocity-variable metriplectic reduced MHD (`MetriplecticMHDVelocity` and `leray_project!`).**
  Added `MetriplecticMHDVelocity` implementing `AbstractFieldModel` on
  `SimpleSplines.DeRhamComplex(V0_dir; form = :div)` with state
  $(n, S, w_R, w_Z, \lambda)$ ($v = R w \in \mathcal{X}_\omega$), enforcing
  $\nabla \cdot w = 0$ and impermeable walls strongly via the discrete divergence `dr.C`
  with exact zero virtual work of $-R^{-2}\nabla\lambda$ and a scalar constant-mode gauge
  multiplier on $\lambda \in V^2$ (`has_gauge(model) === true`) keeping both direct
  (`UMFPACKFactorization`, `LUFactorization`) and iterative (`GMRES`) solvers nonsingular.
  Added `leray_project!(w_out, model, n, w_in)` computing the $L^2_n$-orthogonal Leray
  projection $P_n : V^1_{\mathrm{div}} \to \mathrm{ran}(\operatorname{curl})$ via the
  congruent operator $\mathbb{G}^\top \mathbb{M}_{n R^3} \mathbb{G} = \mathbb{S}_m$.
  Supports ideal dynamics and composable `NewtonianViscosity(eta, zeta_b)` (requiring
  $p \ge 2$ on both axes, with full axisymmetric cylindrical strain-rate tensor including
  hoop strain $E_{\varphi\varphi} = w_R$ and exact discrete adjoint $-\tau_{\varphi\varphi}/R$)
  and `OnsagerDiffusion(D, kappa; coupling = :type_a | :type_b)` (with exact Type A
  velocity–momentum coupling), conserving discrete energy $H_h$ and mass $M_h$ with
  $\Delta S_h \ge 0$ under `DiscreteGradient()` with `wall_bc = :isolated`, preserving
  $\mathcal{T}(n, S, w, \lambda) = (n, S, -w, \lambda)$ parity, reproducing
  `MetriplecticMHDPotential` on constrained initial states $w_0 = \operatorname{curl}(\Phi_0)$,
  providing exact analytic `jvp!`/`dg_jvp!` in `Float64` and `Float32`, propagating
  non-positive $n$ or $T$ without clamping, and allocating zero bytes on hot paths.
- **Local physical metriplectic dissipation brackets and viscous Schur preconditioning
  (`JorekViscosity`, `NewtonianViscosity`, `OnsagerDiffusion`, and `MetriplecticMHDPreconditioner`).**
  Added `JorekViscosity(eta; order = 1)` implementing the metriplectic completion of JOREK
  $A_1$-viscosity and positive-semidefinite hyperviscosity $A_1^k$ ($k \ge 1$) with exact
  nonnegative viscous heating into $\tilde{s}$; `NewtonianViscosity(eta, zeta_b)` implementing
  the full 3D axisymmetric cylindrical strain-rate tensor ($E_{RR}$, $E_{ZZ}$,
  $E_{\varphi\varphi} = \partial_Z\Phi$, $E_{RZ}$) with shear viscosity $\eta \ge 0$ and active
  bulk viscosity $\zeta_b \ge 0$ for spline degrees $p \ge 2$ (`ArgumentError` at $p = 1$); and
  `OnsagerDiffusion(D, kappa; coupling, cross_coupling)` implementing the $2 \times 2$ PSD
  Onsager mass–heat four-bracket with $L_{mm} = Dn$, $L_{mq} = DnT/(\gamma - 1)$, and
  $L_{qq} = \kappa T^2 + L_{mq}^2/L_{mm}$ (when `cross_coupling = :fickian`, guaranteed PSD
  including the dense-blob regime $\kappa < Dn/(\gamma - 1)^2$) in both momentum-conserving
  Type A (`:type_a`) and velocity-conserving Type B (`:type_b`) variants. All operators compose
  via `CompositeDissipation`, satisfy exact First Law ($\Delta H_h = 0$), mass conservation
  ($\Delta M_h = 0$), and Second Law ($\Delta S_h \ge 0$) under `DiscreteGradient()` with
  `wall_bc = :isolated`, preserve $\mathcal{T}$-even parity, provide exact analytic
  `jvp!`/`dg_jvp!`, propagate non-positive density or temperature without clamping, and
  short-circuit bit-for-bit to ideal `MetriplecticMHDPotential` at zero parameters. Extended
  `MetriplecticMHDPreconditioner` to active `JorekViscosity` via 1D $R^3$-weighted generalized
  eigenpairs for $(\mathbb{S}_m + c\,\mathbb{B}_\eta)$ with zero-allocation
  `apply_preconditioner!` in `Float64` and `Float32`.
- **Metriplectic reduced MHD foundation (`MetriplecticMHDPotential`,
  `AbstractMetriplecticDissipation`, `CompositeDissipation`, `MetriplecticMHDPreconditioner`,
  `time_reversal`, `time_reversal!`, `logmean`, `dg_internal_energy`,
  `blob_metriplectic_mhd`, and `multi_blob_metriplectic_mhd`).** Added ideal polytropic gas
  thermodynamics primitives, smooth precision-safe logarithmic mean `logmean(a, b)`, and
  symmetric two-variable coordinate-increment (Itoh–Abe) discrete gradient
  `dg_internal_energy(m1, st1, m2, st2, V, gamma)` with exact analytic partial derivatives.
  Added `MetriplecticMHDPotential` in entropy variables $(m, \tilde{s}, \varpi, \Phi)$ on
  `Free()`/`Dirichlet()` B-spline spaces with measure $d\mu = dR\,dZ / R$, where both total
  mass $M_h$ and physical entropy $S_h$ are exact linear functionals, supporting
  `wall_bc = :isolated` (default) and `:dirichlet` (pinning boundary DOFs to `FieldSpace.lift`
  when diffusive or conductive dissipation activates those channels while keeping ideal
  dynamics conservative in both modes), exact polarized `DiscreteGradient()` hooks
  (`dg_residual!`, `dg_jvp!`), Onsager–Casimir $\mathcal{T}$-parity hooks (`time_reversal!`,
  `time_reversal`), composable `AbstractMetriplecticDissipation` / `CompositeDissipation`
  dispatch seams, zero-allocation hot paths in `Float64` and `Float32`, overflow-safe
  congruent density-scaled `MetriplecticMHDPreconditioner`, and single/multi-blob initial
  condition constructors `blob_metriplectic_mhd` and `multi_blob_metriplectic_mhd`. Added the
  `"metriplectic"` test group in `test/runtests.jl` and `test/ci-groups.toml`.
- **Model-organized example drivers and master runner (`scripts/`).** Added shared CLI,
  B-spline field sampling, HDF5/CSV archiving, and `CairoMakie` snapshot/invariant/MP4
  animation utilities (`scripts/examples_common.jl`) together with five runnable model example
  drivers covering 20 benchmarks across all four model families:
  `scripts/reduced_mhd_examples.jl` (eight `ReducedMHD` runs spanning hydrodynamic
  $\psi = 0$ vorticity benchmarks, ideal/inertial RMHD, island coalescence, and
  `DoubleBracketDissipation`), `scripts/ideal_mhd_examples.jl` (six `IdealMHD` runs),
  `scripts/inertial_mhd_examples.jl` (two `InertialMHD` runs),
  `scripts/dissipative_mhd_examples.jl` (four axisymmetric toroidal dissipative MHD runs with
  `SNOMHDPotential`, `SNOMHDClebsch`, and `SNODissipation` reporting actual dissipation
  coefficients), and `scripts/run_all_examples.jl` (master runner dispatching over
  `reduced_mhd`, `ideal_mhd`, `inertial_mhd`, and `dissipative_mhd` and writing per-model
  archives, figures, animations, and `all_examples_summary.md`). Documented all five drivers
  in `README.md` and `docs/src/manual/benchmarks_io_plotting.md`, and renamed the axisymmetric
  toroidal dissipative MHD documentation pages to `docs/src/theory/dissipative_mhd.md` and
  `docs/src/manual/dissipative_mhd.md`.
- **Comprehensive documentation, mathematical derivations, modular API reference, and updated
  `README.md`.** Expanded `docs/src/` into a full multi-section `Documenter` manual covering
  all three model families (`ReducedMHD`, `IdealMHD`, `InertialMHD`, `SNOMHDPotential`,
  `SNOMHDClebsch`): five mathematical formulation and derivation pages under `docs/src/theory/`
  (B-spline field spaces, matrix-free cyclic bracket antisymmetry proof, primal 2D de Rham
  complex, formal-Lagrangian RMHD and double-bracket dissipation, primitive differential-form
  Ideal and Inertial MHD, axisymmetric toroidal dissipative MHD with polarized `DiscreteGradient`
  exact energy conservation proof and viscous Schur preconditioning, and symplectic/JFNK
  integrators and preconditioners), five runnable user-manual pages under `docs/src/manual/`
  (`getting_started.md`, `rmhd.md`, `incompressible_mhd.md`, `dissipative_mhd.md`,
  `benchmarks_io_plotting.md`), four modular API reference pages under `docs/src/library/`
  (`fields.md`, `models.md`, `integrators_solvers.md`, `benchmarks_io.md`, replacing the
  single-page `library/api.md` so every rendered HTML page stays below Documenter's `100 KiB`
  `size_threshold_warn` limit; closing `K40`), and a verified bibliography in
  `docs/src/references.md`. Updated `README.md` with Dev docs, CI, Documentation, Coverage,
  and License badges plus full capability summaries, model taxonomy table, quickstart, and
  all five verification scripts (closing `K16`, `K23`, `K27`).
- **Axisymmetric toroidal dissipative MHD dissipation, wall-Dirichlet pinning, viscous Schur
  preconditioning, multi-blob benchmark, verification script, and Dissipative MHD manual
  (`SNODissipation`, `SNOMHDPreconditioner`, `multi_blob_sno_mhd`, `scripts/verify_sno_mhd.jl`,
  and `docs/src/manual/dissipative_mhd.md`).** Added composable `SNODissipation(D, eta, chi) <: AbstractDissipation`
  attached via `SNOMHDPotential(...; dissipation)` implementing weak 1st-derivative
  axisymmetric particle diffusion ($D \Delta n$), heat conduction ($\chi \Delta T$ with
  $T = (\sigma / m) R^{2-2\gamma}$ and non-clamped non-positive $m \le 0$ propagation into
  `NONFINITE`), momentum correction ($-\mathbb{S}_{\hat{\dot{m}}_{\mathrm{diff}}} \hat{\Phi}$
  preserving $\dot{\Phi}_{\mathrm{diff}} = 0$), and symmetric positive-semidefinite 4th-order
  viscosity $\mathbb{B}_\eta = \eta\,\mathbb{S}_1\,\mathbb{M}_{R^3,\mathrm{dir}}^{-1}\,\mathbb{S}_1$
  ($\dot{K}_{\mathrm{visc}} \le 0$), with wall-Dirichlet pinning of boundary DOFs of $m$
  ($D > 0$) and $\sigma$ ($\chi > 0$) to `FieldSpace.lift`, exact analytic `jvp!`/`dg_jvp!`,
  positivity-preserving `verify_structure`, allocation-free hot paths in `Float64` and
  `Float32`, and bit-for-bit reduction to ideal `SNOMHDPotential` at $D = \eta = \chi = 0$.
  Extended `SNOMHDPreconditioner` with exact 0-byte pinned-boundary upper-triangular mass+BC
  inversion and 1D $R^3$-weighted generalized-eigenpair viscous Schur preconditioning for
  $(\mathbb{S}_m + c\,\mathbb{B}_\eta)$ with back-substitution. Added stdlib `Random` to
  `Project.toml`, deterministic JOREK/BOUT++ `multi_blob_sno_mhd` benchmark constructor,
  `scripts/verify_sno_mhd.jl`, and the `docs/src/manual/dissipative_mhd.md` manual page.
- **Canonical Clebsch dissipative MHD, weak momentum-map projection, symplectic integration, and
  preconditioner support (`SNOMHDClebsch`, `momentum_map`, `SNOMHDPreconditioner`, and
  `blob_sno_mhd`).** Added `SNOMHDClebsch` implementing `AbstractFieldModel` on
  `Free()`/`Dirichlet()` scalar B-spline spaces with measure $d\mu = dR\,dZ / R$ and coupled
  flat state $(m, \sigma, \alpha, \beta, \Phi)$, featuring purely quadratic residuals with
  zero nested linear solves, exact analytic `jvp!`, polarized discrete-gradient hooks
  (`dg_residual!`, `dg_jvp!`), allocation-free hot paths in `Float64` and `Float32` on uniform
  and graded meshes, matrix-free PCG `project_constraints!`, shared `GeometricBase.invariants`
  diagnostics, `verify_structure` hooks, and `blob_sno_mhd(::SNOMHDClebsch)` with optional
  `alpha0`/`beta0` Clebsch perturbations. Added exported `momentum_map(model, u)` computing
  $\hat{\varpi}_h = \mathbb{M}_{\mu,\mathrm{dir}}^{-1} R_{\mathrm{dir}}^\top(\bar{T}(m, \alpha) + \bar{T}(\sigma, \beta))$
  with $O(h^{p+1})$ mesh-refinement equivalence to $-\hat{\zeta}$ of `SNOMHDPotential`.
  Extended `SNOMHDPreconditioner` to support `SNOMHDClebsch` (including single-stage
  `GaussLegendreRK(1)` stage evaluation in five-argument `refresh!` and zero-allocation
  `apply_preconditioner!` on `Vector` and `SubArray` views).
- **Ideal axisymmetric potential-form dissipative MHD, polarized discrete-gradient integrator, and
  congruent density-scaled preconditioner (`SNOMHDPotential`, `DiscreteGradient`,
  `SNOMHDPreconditioner`, and `blob_sno_mhd`).** Added `SNOMHDPotential` implementing
  `AbstractFieldModel` on `Free()`/`Dirichlet()` scalar B-spline spaces with measure
  $d\mu = dR\,dZ / R$, coupled flat state $(m, \sigma, \zeta, \Phi)$ with zero nested linear
  solves inside `residual!` and `jvp!`, shared-quadrature weak operators
  ($\mathbb{M}_{\mu,\mathrm{free}}$, $\mathbb{M}_{\mu,\mathrm{dir}}$, $\mathbb{S}_m$,
  $\mathrm{load}_\mu(k)$), zero-allocation hot paths on uniform and graded meshes in
  `Float64` and `Float32`, matrix-free PCG `project_constraints!`, `GeometricBase.invariants`
  with non-clamped positivity diagnostics, cubic Richardson `verify_structure`, and the
  single/multi-blob initial condition constructor `blob_sno_mhd`. Added `DiscreteGradient`
  with optional two-point `dg_residual!`/`dg_jvp!` hooks on `AbstractFieldModel` (reducing
  to `ImplicitMidpoint` on quadratic-energy models and conserving exact total energy
  $H = K + U$, mass, and quadratic Casimirs to solver tolerance on `SNOMHDPotential` via
  $k_{\mathrm{DG}} = \frac{1}{2} R^2 (\nabla\Phi^n \cdot \nabla\Phi^{n+1})$), supporting
  matrix-free `GMRES`, `UMFPACKFactorization`, and `LUFactorization`. Added
  `SNOMHDPreconditioner` combining exact `KroneckerMass` inverses and SPD congruent
  density-scaled `PoissonSolvers.PoissonSolverSpline` solves with zero-allocation
  `apply_preconditioner!` on `Vector` and `SubArray` views.
- **2D Inertial Incompressible MHD in primitive differential forms (`InertialMHD`,
  `InertialMHDPreconditioner`, and `reconnection_inertial_mhd`).** Added `InertialMHD`
  implementing `AbstractFieldModel` on `SimpleSplines.DeRhamComplex(V0; form = :curl)` for
  periodic and homogeneous Dirichlet 2D spline complexes across electron skin depths
  $d_e \ge 0$ in `Float64` and `Float32`. Keeps $(V, \bar{B}, B, P)$ coupled in the Newton
  residual via $\mathbb{M}_1(\bar{B} - B) - d_e^2 C^\top \mathbb{M}_2 (C B) = 0$ with zero
  nested solves in `residual!`, zero-allocation `mass_apply!`, `residual!`, and `jvp!` (and
  `project_constraints!` at $d_e = 0$), exact $d_e = 0$ reduction to `IdealMHD`, extended
  `reconstruct_potential`, `GeometricBase.invariants`, and `verify_structure`, and exact
  discrete conservation of total energy $\bar{E}$, cross helicity $\bar{C}_{\mathrm{CH}}$,
  weak $\nabla \cdot \bar{B} = 0$, weak $\nabla \cdot B = 0$, and periodic magnetic fluxes
  under `ImplicitMidpoint` and `GaussLegendreRK`. Added `InertialMHDPreconditioner` combining
  exact `KroneckerMass`, `PoissonSolvers.PoissonSolverSpline` pressure-Schur, and sparse SPD
  Cholesky curl-curl solves (with zero-allocation `apply_preconditioner!` at $d_e = 0$ on
  uniform periodic and homogeneous Dirichlet meshes) for flexible `GMRES`, together with the
  `reconnection_inertial_mhd` collisionless reconnection benchmark constructor.
- **2D Ideal Incompressible MHD in primitive differential forms (`IdealMHD`,
  `IdealMHDPreconditioner`, `reconstruct_potential`, and benchmarks).** Added `IdealMHD`
  implementing `AbstractFieldModel` on `SimpleSplines.DeRhamComplex(V0; form = :curl)` for
  periodic and homogeneous Dirichlet 2D spline complexes in `Float64` and `Float32`, with
  shared-quadrature weak trilinear forms, zero-allocation `mass_apply!`, `residual!`, `jvp!`,
  and `project_constraints!`, weak magnetic potential reconstruction (`reconstruct_potential`),
  extended `GeometricBase.invariants` and `verify_structure`, and exact discrete conservation of
  energy, cross helicity, weak divergence, and periodic magnetic fluxes under `ImplicitMidpoint`
  and `GaussLegendreRK`. Added `IdealMHDPreconditioner` combining exact `KroneckerMass` and
  `PoissonSolvers.PoissonSolverSpline` pressure-Schur solves with zero-allocation
  `apply_preconditioner!` on uniform periodic and homogeneous Dirichlet meshes for flexible
  `GMRES`, together with four benchmark initial-condition constructors
  (`alfven_wave_ideal_mhd`, `orszag_tang_ideal_mhd`, `loop_advection_ideal_mhd`, and
  `current_sheet_ideal_mhd`).
- **Quantitative physics verification scripts and complete Documenter manual.** Added
  `scripts/Project.toml` and four reproducible verification and benchmark drivers under
  `scripts/` accepting `--runs-dir` and `--results-dir` in both `--flag value` and
  `--flag=value` forms (writing numerical `.csv`/`.h5` artifacts under `--runs-dir` and
  rendered `CairoMakie` figures and markdown summaries under `--results-dir`):
  `verify_alfven_dispersion.jl` (verifying linear Alfvén-wave phase speed convergence across
  B-spline degrees $p \in \{1, 2, 3, 4\}$ via semi-discrete eigenmodes, closed-form diagonal
  Padé dispersion, and direct 1D implicit-midpoint stepping improving on the $0.9901$
  finite-difference reference, plus dynamic 2D periodic `ReducedMHD` energy and
  cross-helicity conservation on a sheared-background Alfvénic perturbation),
  `verify_reconnection_growth.jl` (verifying collisionless tearing-mode growth on the
  $d_e = 0.2$ current sheet with `ChaconPreconditioner` + flexible `GMRES`, `RMHDCheckpoint`
  HDF5 persistence, and invariant conservation), `degree_convergence.jl` (verifying spatial
  $L^2$ convergence order $\ge p + 1$ for $p \in \{1, 2, 3, 4\}$), and
  `benchmark_preconditioner.jl` (benchmarking `ChaconPreconditioner` + flexible `GMRES`
  against unpreconditioned `GMRES` and `UMFPACKFactorization` on `:reduced` and `:coupled`
  formulations across grid resolutions for $d_e \in \{0, 0.2\}$). Expanded `docs/` into a
  multi-page `Documenter` manual (`index.md`, `manual/rmhd.md`, `library/api.md`) with
  strict `:doctest`, `:cross_references`, and `:missing_docs` enforcement in `docs/make.jl`,
  shared `docs/doctestsetup.jl`, `test/quality/doctests.jl` in the `"doctests"` test group,
  and updated `README.md`.
- **Benchmark initial conditions, HDF5 checkpoint/restart I/O, and CairoMakie plotting
  extension.** Added `project_l2`, `project_initial_condition`, and seven named Reduced MHD
  benchmark initial-condition constructors (`orszag_tang`, `alfven_wave`,
  `island_coalescence`, `current_sheet` with 22-mode Fourier cosine truncation of
  $\psi_0 / \cosh^2(x)$, `collisionless_reconnection` with default $d_e = 0.2$,
  `lamb_dipole` with pure-Julia $J_0$/$J_1$ series evaluation, and `loop_advection`),
  supporting any `FieldSpace` and `ReducedMHD` model in `Float64` and `Float32`. Added
  `RMHDCheckpoint` and `GeometricBase.h5save`/`h5load` extensions (re-exported as `h5save`
  and `h5load`) persisting full spline basis metadata (mesh family, breakpoints, degree,
  boundary conditions, quadrature order, lift, and weights), model parameters, time grid,
  field coefficients, and invariants with strict `ArgumentError` validation on missing or
  corrupt schema/basis metadata and checkpoint-restart equivalence within `16 * eps(T)`.
  Added `plot_fields`, `plot_invariants`, and `plot_reconnection_growth` stubs together with
  the weak-dependency `MagnetohydrodynamicsCairoMakieExt` extension for 2D field contour
  panels, invariant drift traces, and instantaneous reconnection growth rate $\gamma(t)$.
- **Composable double-bracket dissipation (`AbstractDissipation`, `DoubleBracketDissipation`).**
  Added `AbstractDissipation` and `DoubleBracketDissipation(nu)` and an optional
  `dissipation = nothing` keyword on `ReducedMHD` for both `:reduced` and `:coupled`
  formulations and all $d_e \ge 0$ in `Float64` and `Float32`. Evaluates the weak-form
  nested-bracket dissipation tendencies and exact analytic `jvp!` with zero allocations on
  `Vector{T}`, zero overhead when `dissipation === nothing` or `nu == 0`, strict monotonic
  energy decay under `ImplicitMidpoint` while conserving all discrete Casimirs to solver
  tolerance, and cubic Richardson JVP plus energy-dissipation verification in
  `verify_structure`.
- **Chacón physics-based right preconditioner (`ChaconPreconditioner`).** Added
  `ChaconPreconditioner` extending `GeometricSolvers.refresh!` and
  `GeometricSolvers.apply_preconditioner!` for 2-field (`:reduced`) and 4-field (`:coupled`)
  Ideal ($d_e = 0$) and Inertial ($d_e > 0$) `ReducedMHD` models on periodic and homogeneous
  Dirichlet spline spaces. Solves the weak-form SPD Alfvén Schur complement via matrix-free
  inner PCG preconditioned by `PoissonSolvers` exact elliptic solves, owns its preallocated
  scratch buffers without touching `model.work`, allocates zero bytes in `apply_preconditioner!`
  on `Vector{T}` and `SubArray` views (`Float64` and `Float32`), and reduces flexible GMRES
  iterations by more than $3\times$ on stiff steps with mesh-independent scaling across
  resolution doublings.
- **Structure-preserving time integrators and warm-start predictors.** Added
  `AbstractTimeIntegrator`, `ImplicitMidpoint`, `GaussLegendreRK` (1-, 2-, and 3-stage
  symplectic Gauss–Legendre Runge–Kutta methods of orders 2, 4, and 6), `stages`,
  `AbstractPredictor`, `PreviousState`, `LinearExtrapolation`, `HermiteExtrapolation`,
  `IntegratorCache`, `init_integrator`, `step!`, and extensions of `GeometricBase.reset!` and
  `GeometricBase.integrate!` (re-exported as `reset!` and `integrate!`). Integrators depend
  only on the `AbstractFieldModel` contract, advance via persistent `GeometricSolvers.Newton`
  caches with matrix-free `GMRES` (`JVPFunction`), sparse `UMFPACKFactorization`, or dense
  `LUFactorization`, allocate zero bytes per warm step with matrix-free `GMRES` on
  `Vector{Float64}` and `Vector{Float32}`, and conserve all five discrete `ReducedMHD`
  invariants to solver tolerance.
- **Model interface and Ideal/Inertial Reduced MHD (`ReducedMHD`).** Added
  `AbstractFieldModel`, `ReducedMHD`, `field_space`, `layout`, `state_length`, `has_gauge`,
  `mass_apply!`, `residual!`, `jvp!`, `project_constraints!`, `verify_structure`, and an
  extension of `GeometricBase.invariants` (re-exported as `invariants`), supporting Ideal
  ($d_e = 0$) and Inertial ($d_e > 0$) 2D RMHD in both reduced 2-field $(\omega, \bar{\psi})$
  and coupled 4-field $(\omega, \psi, \phi, j)$ formulations on periodic and homogeneous
  Dirichlet spline spaces with zero-allocation hot paths, exact semi-discrete invariant
  conservation, and pre-flight structural verification.
- **Field spaces, multi-field layouts, and cyclic spline Poisson bracket.** Added
  `FieldSpace`, `MultiFieldSpace`, `FieldLayout`, `dynamical_fields`, `algebraic_fields`,
  `field_view`, `CyclicBracket`, `RawBracket`, `bracket!`, `bracket`, `bracket_jvp!`,
  `bracket_jvp`, and `trilinear_form`, supporting arbitrary 2D
  `SimpleSplines.TensorProductBasis` discretizations, zero-allocation reshaped multi-field
  views, matrix-free totally antisymmetric cyclically averaged brackets, and exact analytic
  directional derivatives in `Float64` and `Float32`.
- **Initial package scaffold.** Added the `Magnetohydrodynamics` module, package, test and
  documentation environments (`[compat] julia = "1.13"`), the quality test suite (`Aqua`,
  `ExplicitImports`, `JET`), documentation build setup, CI workflow templates, and repository
  metadata.
