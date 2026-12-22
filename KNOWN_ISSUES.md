# Known issues

### K2 · `FieldSpace` weight callable probe evaluates `(x0, y0)` twice and rewrites inner `MethodError`s to `ArgumentError`

- **location:** `src/fields/field_space.jl` `f(x0, y0)`
- **evidence:** `_build_weighted_matrix` calls `f(x0, y0)` inside a `try`/`catch` block before
  `_fill_weighted!` loops over `(xs, ys)`, evaluating the first quadrature node `(x0, y0)` twice
  and catching any `MethodError` thrown inside a 2-argument `weight(x, y)` at `(x0, y0)` to
  rethrow it as `ArgumentError("FieldSpace: weight callable ... could not be evaluated at a 2D point")`.
- **kind:** defect
- **found:** 2026-12-01

### K3 · Quadratic `residual!` underflows to subnormal/zero below `sqrt(floatmin(T))` in `verify_structure`

- **location:** `src/models/abstract_model.jl` `@. u_plus = u + h * v`
- **evidence:** Because `ReducedMHD` has a quadratic residual `r(u) ~ u^2`, calling
  `verify_structure(m, u)` on a state with magnitude below `sqrt(floatmin(T))` (for example
  `u = 1e-160 .* randn(MersenneTwister(1), Float64, state_length(m))` on a 6x7 periodic
  `:reduced` model at `de = 0.2`, where `norm(r) ≈ 4.03e-320` is subnormal) loses precision in
  the unnormalized finite-difference residual evaluations `residual!(r_plus, model, u + h * v)`
  and `residual!(r_minus, model, u - h * v)`, giving `jvp_error ≈ 2.63e-4` and `passed === false`
  on a valid model. This is an IEEE 754 precision limit of quadratic `residual!`.
- **kind:** found late
- **found:** 2026-12-01 (Pre-flight `verify_structure` clause)

### K4 · `_verify_jvp` overflows `T(2) * h` to `Inf` when `h > floatmax(T) / 2` on linear custom models

- **location:** `src/models/abstract_model.jl` `@. jv_fd = (r_plus - r_minus) / (T(2) * h)`
- **evidence:** In `_verify_jvp`, `h = iszero(u_norm) ? one(T) : (isfinite(u_norm) ? u_norm : u_max)`
  sets `h > floatmax(T) / 2` when `norm(u) > floatmax(T) / 2`, so `T(2) * h` in
  `@. jv_fd = (r_plus - r_minus) / (T(2) * h)` and `fd_scale` overflows to
  `Inf` and yields `jv_fd == 0`. Unreachable for quadratic `ReducedMHD` (whose residual overflows
  well below `sqrt(floatmax(T))`), but reachable for a custom linear `AbstractFieldModel` whose
  `residual!` stays finite near `floatmax(T)`.
- **kind:** found late
- **found:** 2026-12-01 (Pre-flight `verify_structure` clause)

### K5 · Unpreconditioned `GMRES` on `:coupled` `Float32` `ReducedMHD` with `GaussLegendreRK(2, 3)` needs preconditioning or tighter tolerances for 100-step invariant conservation

- **location:** `src/integrators/midpoint.jl` `function _default_linsolve(`
- **evidence:** With the default unpreconditioned `GMRES(maxiter = 100, restart = 50)` and
  `f_abstol = 1f-5`, 100 steps of `GaussLegendreRK(2)` at `dt = 0.08f0` on 5x5 `p = 2` periodic
  `:coupled` `ReducedMHD` (`de = 0.2f0`) give relative energy drift `1.42e-4` and
  cross-helicity drift `1.98e-4` (exceeding `1e-4`), whereas `LUFactorization()` at
  `f_abstol = 1f-6` gives `5.10e-7` and `9.24e-6`. On 6x6 `p = 2` periodic `:coupled`
  `ReducedMHD` (`de = 0.0f0`), `GaussLegendreRK(3)` with default unpreconditioned `GMRES`
  hits `MAXITERS` at step 6; physics-based preconditioning or a larger `maxiter` is required for
  the unpreconditioned saddle-point system.
- **kind:** found late
- **found:** 2026-12-02 (100-step RMHD invariant conservation clause)

### K6 · `ChaconPreconditioner` loses precision in periodic constant-mode `δψ` at extreme `de` and overflows `-v / c` in `:coupled` near `floatmax(T)`

- **location:** `src/solvers/chacon_preconditioner.jl` `@. defl = u - u_mean`
- **evidence:** Two extreme-scale IEEE 754 precision/range limits outside physical RMHD regimes:
  (1) Because `_solve_schur_pcg!` (`src/solvers/chacon_preconditioner.jl`
  `function _solve_schur_pcg!(`) solves the unsplit periodic Schur system with
  `_apply_stiffness_defl!` (`src/solvers/chacon_preconditioner.jl` `@. defl = u - u_mean`) rather
  than projecting out the constant mode separately, a nonzero-mean `b_ψ` at extreme electron skin
  depth (`de = 100.0f0` in `Float32`, `de = 1.0e6` in `Float64`, 6x6 periodic `:reduced` at
  zero background, `dt = T(0.1)`) leaves a relative Jacobian residual `norm(M*z - c*J*z - v) / norm(v)`
  of `2.03e-4` (`Float32`) and `4.20e-5` (`Float64`);
  (2) In `:coupled` `_apply_chacon!` (`src/solvers/chacon_preconditioner.jl`
  `@. w.vphi_tilde = -v_φ / c`), rescaling algebraic RHS blocks via
  `-v / c` overflows to `±Inf`/`NaN` when `v ~ floatmax(T) / 100` and `dt = T(1e-3)` (`c = 5e-4`),
  producing non-finite `z` in both `Float64` and `Float32`.
- **kind:** found late
- **found:** 2026-12-02 (`ChaconPreconditioner` exactness and guards clause)

### K7 · `_check_precision_input` accepts `Int64` vectors on `Float32` `ReducedMHD`, silently narrowing large integers

- **location:** `src/models/rmhd.jl` `promote_type(T, V) !== T`
- **evidence:** `_check_precision_input` guards precision via `promote_type(T, V) !== T`, which
  evaluates to `promote_type(Float32, Int64) === Float32` in Julia. Calling
  `residual!(zeros(Float32, n), m32, fill(Int64(10^9), n))` on a 5x5 periodic `Float32`
  `ReducedMHD` therefore succeeds without throwing on both ideal `:reduced`
  (`norm(r32) = 116076.92`) and dissipative `:coupled` (`nu = 0.02f0`, `norm(r32) = 4.026024e10`),
  silently rounding `Int64` values beyond `2^24` to `Float32`.
- **kind:** found late
- **found:** 2026-12-02 (`DoubleBracketDissipation` precision guard clause)

### K9 · `_verify_jvp` produces `NaN` on cubic models when `h / 2` underflows to zero at subnormal state magnitude

- **location:** `src/models/abstract_model.jl` `h_half = h / T(2)`
- **evidence:** When `_is_cubic_residual(model)` is `true` and `u` has subnormal magnitude
  `nextfloat(zero(T))`, `h_half = h / T(2)` underflows to `zero(T)`, so
  `@. d_half = (r_plus - r_minus) / (T(2) * h_half)` evaluates `0 / 0 = NaN` and
  `verify_structure` fails with `jvp_error = NaN` in both `Float64` and `Float32` on dissipative
  `ReducedMHD`. Guarding `iszero(h_half)` in `_verify_jvp` by falling back to the one-step
  central difference avoids the `0 / 0`.
- **kind:** found late
- **found:** 2026-12-02 (`DoubleBracketDissipation` `verify_structure` clause)

### K12 · `IdealMHDPreconditioner` `refresh!` admits extreme positive `c` that overflows `inv(c)` or `inv(c)^2` in `apply_preconditioner!`

- **location:** `src/models/derham_mhd.jl` `pc::_AbstractDeRhamMHDPreconditioner{T}, u::AbstractVector, c`
- **evidence:** Because `refresh!(pc, u, c)` and the five-argument `refresh!` check only
  `isfinite(c_T) && c_T > zero(T)`, passing extreme values outside physical time-step regimes
  (`c = nextfloat(zero(T))`, `c = floatmin(T)`, `c = 1.0f-20` in `Float32`, or
  `c = floatmax(T)`) causes `inv(c)`, `(w.p_sol .* inv_c) .* inv_c`, or `c * r_vx` in
  `_apply_derham_precond!` (`src/models/ideal_mhd.jl` `function _apply_derham_precond!(`) to
  overflow to `±Inf`/`NaN` and return non-finite entries in `z`.
- **kind:** found late
- **found:** 2026-12-04 (`IdealMHDPreconditioner` exactness and guards clause)

### K13 · `IdealMHD` precision guards accept `Int64` vectors on `Float32` models, silently rounding large integers

- **location:** `src/models/derham_mhd.jl` `R = promote_type(T, eltype(u))`
- **evidence:** `_check_derham_unary` (`src/models/derham_mhd.jl` `R = promote_type(T, eltype(u))`),
  `_check_derham_jvp` (`src/models/derham_mhd.jl` `R = promote_type(T, eltype(u), eltype(v))`), and
  `_check_precision_input` (`src/models/ideal_mhd.jl`
  `_check_precision_input("reconstruct_potential", "u", u, T)`,
  `_check_precision_input("invariants", "u", u, T)`) test `promote_type(T, eltype(u))`, which evaluates
  to `Float32` for `(Float32, Int64)`. Passing an `Int64` vector to `Float32` `IdealMHD`
  methods therefore succeeds without throwing and silently rounds integers beyond `2^24`.
- **kind:** found late
- **found:** 2026-12-04 (`IdealMHD` vector guards clause)

### K14 · `IdealMHD` benchmark initial conditions exceed unscaled `div_v_norm` and `div_b_norm` bounds on very large domains

- **location:** `src/models/ideal_mhd.jl` `function alfven_wave_ideal_mhd(`,
  `function orszag_tang_ideal_mhd(`, `function loop_advection_ideal_mhd(`,
  `function current_sheet_ideal_mhd(`
- **evidence:** On domains far larger than the canonical benchmark domains (such as `[0, 10000]^2`
  in `Float32`), `‖G'‖ * ‖M1‖` scales with domain area `L^2`, so weak divergence residuals
  (`div_v_norm = 6.1e-4`, `div_b_norm = 1.1e-3`) exceed the unscaled bound `64 * eps(T) * norm(V)`
  even though the operator-scaled residual `‖G' * M1 * V‖ / (‖G'‖ * ‖M1 * V‖)` remains at machine
  precision.
- **kind:** found late
- **found:** 2026-12-04 (`IdealMHD` benchmark initial conditions clause)

### K17 · `_verify_elliptic` pressure-gauge scale floor fails `verify_structure` on pure-pressure or extreme `P0 / ‖V, B‖` states

- **location:** `src/models/ideal_mhd.jl` `p_scale = max(convert(T, LinearAlgebra.norm(p)), one(T))`
- **evidence:** `_verify_elliptic` floors `norm(p)` by `one(T)` assuming unit-scale velocity and
  magnetic fields on normalized `û`. On out-of-domain states where `V = B = 0` and `P0 = 0.1`
  (`alfven_wave_ideal_mhd(m; B0 = 0, amplitude = 0, P0 = 0.1)`), `u` consists only of
  `O(eps(T))` projection noise (`norm(u) = 6.05e-17` `Float64`, `1.24e-7` `Float32`), yielding
  `elliptic_error = 0.321` (`Float64`) / `0.929` (`Float32`) and `passed === false`; when
  `P0 = 1e4` dominates unit-scale `V, B`, the `O(P0 * eps(T))` projection remainder yields
  `elliptic_error = 1.22e-12` (`Float64`) / `1.15e-3` (`Float32`).
- **kind:** found late
- **found:** 2026-12-04 (`IdealMHD` `verify_structure` clause)

### K18 · `InertialMHDPreconditioner` `refresh!` admits extreme positive `c` that overflows `inv(c)` or `inv(c)^2` in `apply_preconditioner!`

- **location:** `src/models/derham_mhd.jl` `pc::_AbstractDeRhamMHDPreconditioner{T}, u::AbstractVector, c`
- **evidence:** Because `refresh!(pc, u, c)` and the five-argument `refresh!` check only
  `isfinite(c_T) && c_T > zero(T)`, passing extreme values outside physical time-step regimes
  (`c = nextfloat(zero(T))`, `c = floatmin(T)`, or `c = floatmax(T)`) or right-hand sides near
  `floatmax(T) / 2` causes `inv(c)`, `(w.p_sol .* inv_c) .* inv_c`, or `c * r_vx` in
  `_apply_derham_precond!` (`src/models/inertial_mhd.jl` `function _apply_derham_precond!(`)
  to overflow to `±Inf`/`NaN` and return non-finite entries in `z`.
- **kind:** found late
- **found:** 2026-12-05 (`InertialMHDPreconditioner` exactness and guards clause)

### K19 · `InertialMHD` precision guards accept `Int64` vectors on `Float32` models, silently rounding large integers

- **location:** `src/models/derham_mhd.jl` `R = promote_type(T, eltype(u))`
- **evidence:** `_check_derham_unary` (`src/models/derham_mhd.jl`
  `R = promote_type(T, eltype(u))`), `_check_derham_jvp` (`src/models/derham_mhd.jl`
  `R = promote_type(T, eltype(u), eltype(v))`), and `_check_precision_input`
  (`src/models/inertial_mhd.jl` `_check_precision_input("reconstruct_potential", "u", u, T)`,
  `_check_precision_input("invariants", "u", u, T)`) test `promote_type(T, eltype(u))`, which
  evaluates to `Float32` for `(Float32, Int64)`. Passing
  `fill(Int64(10^9), n)` to `Float32` `InertialMHD` `residual!` therefore succeeds without
  throwing (`norm(r) = 4.0453345e10`) and silently rounds integers beyond `2^24`.
- **kind:** found late
- **found:** 2026-12-05 (`InertialMHD` vector guards clause); K13

### K20 · `_verify_elliptic` pressure-gauge scale floor fails `verify_structure` on pure-pressure zero-flow `InertialMHD` states

- **location:** `src/models/inertial_mhd.jl` `p_scale = max(convert(T, LinearAlgebra.norm(p)), one(T))`
- **evidence:** `_verify_elliptic` floors `norm(p)` by `one(T)` assuming unit-scale velocity and
  magnetic fields on normalized `û`. On out-of-domain pure-pressure states with `V = B = B_bar = 0`
  and `P0 = 1` projected via `project_constraints!`, `u` holds only `O(eps(T))` constant-projection
  round-off, yielding `elliptic_error = 1.0` and `passed === false` in `Float64` and `Float32`.
- **kind:** found late
- **found:** 2026-12-05 (`InertialMHD` `verify_structure` clause)

### K22 · `reconnection_inertial_mhd` accepts homogeneous `Dirichlet()` `InertialMHD` models without throwing

- **location:** `src/models/inertial_mhd.jl` `function reconnection_inertial_mhd(`
- **evidence:** Matching the four `IdealMHD` benchmark constructors, `reconnection_inertial_mhd`
  does not reject `Dirichlet()` `InertialMHD` models even though the benchmark formulas are defined
  for periodic domains (`reconnection_inertial_mhd(m_dir)` returns a `verify_structure`-passing
  state rather than throwing `ArgumentError`).
- **kind:** found late
- **found:** 2026-12-05 (`reconnection_inertial_mhd` clause)

### K24 · `reconnection_inertial_mhd` unequal-aspect test checks only `B`, leaving `sy` scaling unguarded against `sy = two_pi / (xmax - xmin)`

- **location:** `test/models/inertial_mhd.jl` `# Unequal-aspect periodic domain [0, 4] x [-1, 5]`,
  `src/models/inertial_mhd.jl` `sy = two_pi / (ymax - ymin)`
- **evidence:** In `test/models/inertial_mhd.jl`, the shifted periodic domain `[0, 4] × [-1, 3]`
  has equal axis lengths `xmax - xmin == ymax - ymin == 4`, and the unequal-aspect periodic domain
  `[0, 4] × [-1, 5]` evaluates only `:bx` and `:by` (which depend on `sx` alone). Replacing
  `sy = two_pi / (ymax - ymin)` with `sy = two_pi / (xmax - xmin)` at
  `src/models/inertial_mhd.jl` `sy = two_pi / (ymax - ymin)` therefore passes
  `test/models/inertial_mhd.jl` (`164/164` in
  the reconnection testset), even though on `[0, 4] × [-1, 5]` the wrong `sy` shifts the projected
  velocity `V` by relative L2 error `1.278` in `vx` and `0.652` in `vy` in both `Float64` and
  `Float32`. Comparing projected `V` on `[0, 4] × [-1, 5]` against its exact Helmholtz projection
  closes this gap.
- **kind:** found late
- **found:** 2026-12-05 (`reconnection_inertial_mhd` clause)

### K25 · `invariants` on `ToroidalMHDPotential` and `ToroidalMHDClebsch` returns `min_temperature = NaN` on a zero state

- **location:** `src/models/toroidal_mhd.jl` `tv = (sv / mv) * R_pow_2m2g_q[i]`
- **evidence:** Because shared `invariants(::_AbstractToroidalMHDModel, u)` evaluates the un-clamped
  quadrature-grid temperature `tv = (sv / mv) * R_pow_2m2g_q[i]` without clamping `m` away from
  zero, calling `invariants(m, zeros(T, state_length(m)))` on `ToroidalMHDPotential` or
  `ToroidalMHDClebsch` computes `0 / 0 = NaN` and returns `min_temperature = NaN` in `Float64` and
  `Float32`.
- **kind:** found late
- **found:** 2026-12-05 (`ToroidalMHDPotential` and `ToroidalMHDClebsch` `invariants` clauses)

### K26 · `ToroidalMHDPotential`, `ToroidalMHDClebsch` cold constructors and `init_integrator(..., DiscreteGradient(), ...)` are not `@inferred`

- **location:** `src/models/toroidal_mhd.jl` `br = bracket === :cyclic ?`, `src/integrators/midpoint.jl` `function _init_step_solver(`, `src/integrators/discrete_gradient.jl` `function _uses_default_dg_hooks(`
- **evidence:** `ToroidalMHDPotential(mR, mZ, p; bracket)`, `ToroidalMHDPotential(b_free; bracket)`,
  `ToroidalMHDClebsch(mR, mZ, p; bracket)`, and `ToroidalMHDClebsch(b_free; bracket)` branch on the
  runtime keyword `bracket::Symbol` between `CyclicBracket` and `RawBracket`, and
  `init_integrator(m, DiscreteGradient(), u0, dt)` branches on runtime `linsolve` and
  `_uses_default_dg_hooks`. Cold constructors therefore return a small `Union` under
  `@inferred`, while all hot paths (`mass_apply!`, `residual!`, `jvp!`, `dg_residual!`,
  `dg_jvp!`, `project_constraints!`, `momentum_map`, `invariants`, `refresh!`,
  `apply_preconditioner!`, `step!`, `integrate!`, `reset!`, `blob_toroidal_mhd`) infer concretely,
  pass `JET.report_opt`, and allocate 0 bytes where specified.
- **kind:** defect
- **found:** 2026-12-05 (`ToroidalMHDPotential`, `ToroidalMHDClebsch`, and `DiscreteGradient` clauses)

### K28 · `AbstractTimeIntegrator` docstring omits `DiscreteGradient`

- **location:** `src/integrators/midpoint.jl` `Concrete subtypes are`
- **evidence:** The docstring of `AbstractTimeIntegrator` states
  `Concrete subtypes are [ImplicitMidpoint](@ref) and [GaussLegendreRK](@ref).` and omits
  `DiscreteGradient`; `src/integrators/midpoint.jl` is outside the file scope of the
  `DiscreteGradient` addition.
- **kind:** docs
- **found:** 2026-12-05 (`DiscreteGradient` documentation clause)

### K29 · `verify_structure` on `ToroidalMHDPotential` fails at `zeta .= floatmin(T)` due to IEEE 754 subnormal precision loss

- **location:** `src/models/toroidal_mhd.jl` `@noinline function project_constraints!(`
- **evidence:** When `zeta .= floatmin(T)` on `R ∈ [9.5, 10.5]` (`phi_max = 9.65e-313` in
  `Float64`, `5.10f-43` in `Float32`) or `R ∈ [0.05, 0.1]` (subnormal `b_max`),
  `project_constraints!` matches `floatmin(T) * (zeta = 1 solve)` to `0.0` relative error,
  but IEEE 754 subnormal `phi` and `M_dir_mu * zeta` lose mantissa bits below `128 * eps(T)`
  in `_verify_elliptic` and `_verify_invariants`, yielding `elliptic_error = 6.56e-12`
  (`Float64`) / `4.11e-3` (`Float32`) on `R ∈ [9.5, 10.5]` (`invariant_errors.m_l2 = 1.17e-12`
  / `6.64e-4`) and `1.25e-11` (`Float64`) / `5.75e-3` (`Float32`) on `R ∈ [0.05, 0.1]`, with
  `passed === false`.
- **kind:** found late
- **found:** 2026-12-05 (`ToroidalMHDPotential` `verify_structure` clause)

### K30 · Three extreme-parameter `ToroidalMHDPotential` and `ToroidalMHDPreconditioner` edge probes were not run in final review

- **location:** `src/solvers/elliptic_pcg.jl`
  `inv_sqrt_nR3 = _inv_sqrt_nR3(model.n_bg, model.R0)`,
  `pc::_AbstractCongruentPreconditioner{T}, prob, x::AbstractVector, Fx, p`, `src/models/toroidal_mhd.jl`
  `# verify_structure hooks for ToroidalMHDPotential and ToroidalMHDClebsch`
- **evidence:** Five-argument `refresh!` at `dt = floatmin(T) / 2`, `ToroidalMHDPreconditioner`
  on a tiny-`n_bg` model near `inv_sqrt_nR3` overflow/underflow, and `verify_structure` at
  `gamma = 1 + 1e-12` could not be executed in the second review pass after its REPL session
  disconnected (while the test suite, including `gamma = 1 + 1e-6` and three-argument
  subnormal `c` checks, passed).
- **kind:** not verified
- **found:** 2026-12-05 (`ToroidalMHDPotential` and `ToroidalMHDPreconditioner` clauses)

### K31 · `Int32` widening test for `residual!` on `Float32` `ToroidalMHDPotential` uses a `Float32`-exact input

- **location:** `test/models/toroidal_mhd.jl` `u_i32 = fill(Int32(10^9), n)`
- **evidence:** `u_i32 = fill(Int32(10^9), n)` is exactly representable in `Float32`
  (`10^9 = 5^9 * 2^9`, 21 mantissa bits), whereas `v_i32 = Int32[Int32(10^8 + i) for i in 1:n]`
  requires more than 24 bits. The `residual!` assertion therefore checks `Float64` versus
  `Float32` intermediate summation precision rather than non-representable `Int32` input
  rounding (while `jvp!` tests non-representable `v_i32`, and an independent probe with
  `Int32(10^9 + i % 7)` gives `0.0` relative difference). Using
  `Int32[Int32(10^9 + (i % 7)) for i in 1:n]` closes the gap.
- **kind:** missing test
- **found:** 2026-12-05 (`ToroidalMHDPotential` vector and precision guards clause)

### K32 · `ToroidalMHDPotential` and `ToroidalMHDClebsch` compute `Int64` inputs into `Vector{BigFloat}` output using `Float64` scratch

- **location:** `src/models/toroidal_mhd.jl` `function _toroidal_calc_eltype(`,
  `function _check_toroidal_out(`
- **evidence:** `_toroidal_calc_eltype(Float64, Int64)` returns `float(Int64) === Float64`, so
  calling `residual!`, `jvp!`, `dg_residual!`, or `dg_jvp!` with `out::Vector{BigFloat}` and
  `u::Vector{Int64}` on a `Float64` `ToroidalMHDPotential` or `ToroidalMHDClebsch` passes
  `_check_toroidal_out` (`precision(BigFloat) = 256 >= 63`) while allocating a `Float64` workspace
  and computing intermediate products in `Float64` rather than `BigFloat`.
- **kind:** found late
- **found:** 2026-12-05 (`ToroidalMHDPotential` and `ToroidalMHDClebsch` vector and precision guards clauses)

### K34 · `MagnetohydrodynamicsCairoMakieExt` imports five non-public helpers, failing `ExplicitImports` when loaded first

- **location:** `ext/MagnetohydrodynamicsCairoMakieExt.jl`
  `fields = Magnetohydrodynamics._PLOT_FIELD_NAMES,`,
  `Magnetohydrodynamics._extract_rmhd_fields(model, u)`,
  `Magnetohydrodynamics._scalar_space(model)`, `Magnetohydrodynamics._sample_field_grid(`,
  `Magnetohydrodynamics._reconnection_growth_rate(`, `test/quality/explicit_imports.jl`
  `check_all_qualified_accesses_are_public(`
- **evidence:** `MagnetohydrodynamicsCairoMakieExt` accesses five non-public helpers
  (`_PLOT_FIELD_NAMES`, `_extract_rmhd_fields`, `_scalar_space`, `_sample_field_grid`,
  `_reconnection_growth_rate`) from `Magnetohydrodynamics`. Running `test/plots.jl` before
  `test/quality/explicit_imports.jl` in the same Julia process fails `ExplicitImports` on both
  `origin/main` (`4d28ab6`: `75 passed, 1 errored`) and the branch (`5639 passed, 1 errored`),
  whereas `test/quality/explicit_imports.jl` passes when run before `test/plots.jl` (as in the
  `quality` CI group).
- **kind:** defect
- **found:** 2026-12-06 (`Quality suite` clause)

### K35 · `bracket_jvp!` promotes `Int32` inputs against `Float32` brackets to `Float32`, rounding large integers

- **location:** `src/fields/bracket.jl` `function bracket_jvp!(`
- **evidence:** `bracket_jvp!` computes `R = promote_type(T, eltype(a), eltype(b), eltype(δa), eltype(δb))`,
  which evaluates to `Float32` when `T === Float32` and an input matrix has element type `Int32`.
  Passing non-`Float32`-representable `Int32` matrices (`Int32(10^9 + i % 7)`) to `bracket_jvp!`
  on a `Float32` `CyclicBracket` into a `Float64` output rounds the inputs to `Float32`
  internally (`rel_err = 2.64e7`).
- **kind:** defect
- **found:** 2026-12-06 (`ToroidalMHDClebsch` vector and precision guards clause)

### K36 · `ToroidalMHDClebsch` `ForwardDiff` JVP tests check `<= 16 * eps(T)` instead of `8 * eps(T)`

- **location:** `test/models/toroidal_mhd.jl`
  `@testset "ToroidalMHDClebsch analytic jvp! and dg_jvp! vs ForwardDiff"`
- **evidence:** Matching the `ToroidalMHDClebsch` Scenario 1 clause bound,
  `test/models/toroidal_mhd.jl`
  `@testset "ToroidalMHDClebsch analytic jvp! and dg_jvp! vs ForwardDiff"` asserts
  `norm(Jv .- Jv_ad) <= 16 * eps(T) * max(norm(Jv_ad), one(T))`
  and the same for `dg_jvp!` rather than `8 * eps(real(T))`. Independent `ForwardDiff` probes
  across `Float64` and `Float32` on uniform and graded meshes measure relative errors between
  `0.833 * eps(T)` and `1.494 * eps(T)` (`<= 8 * eps(T)`).
- **kind:** missing test
- **found:** 2026-12-06 (`ToroidalMHDClebsch` `ForwardDiff` JVP clause)

### K37 · `Float32` `16x16` `ToroidalMHDPreconditioner(::ToroidalMHDClebsch)` FGMRES test compares only against downcast `Float64` `UMFPACKFactorization`

- **location:** `test/models/toroidal_mhd.jl`
  `# 16x16 blob_toroidal_mhd(model_clebsch) step: FGMRES strictly reduces total GMRES iterations`
- **evidence:** Matching the Scenario 3 `UMFPACKFactorization` clause, the `Float32` `16x16`
  FGMRES accuracy test checks `u_pc32` against downcast `Float32.(u_umf)` (`<= 1.0f-4`) without
  also comparing against native `Float32` `LUFactorization()`. An independent native `Float32`
  `LUFactorization()` `DiscreteGradient()` check agrees to `1.34e-7` relative.
- **kind:** missing test
- **found:** 2026-12-06 (`ToroidalMHDPreconditioner(::ToroidalMHDClebsch)` FGMRES clause)

### K38 · Dissipative `ToroidalMHDPotential` and `ToroidalMHDPreconditioner` cold constructors return a small `Union` under `@inferred`

- **location:** `src/models/toroidal_mhd.jl` `diss_work = _has_active_dissipation(diss) ?`,
  `src/solvers/toroidal_preconditioner.jl`
  `visc_data = if model isa ToroidalMHDPotential && model.diss_work !== nothing &&`
- **evidence:** Because `ToroidalMHDDissipation(0, 0, 0)` and active `ToroidalMHDDissipation(D, eta, chi)` share
  the concrete type `ToroidalMHDDissipation{T}` while zero dissipation allocates no dissipation workspace
  or viscous Schur data to reduce bit-for-bit to ideal `ToroidalMHDPotential` and
  `ToroidalMHDPreconditioner`, `ToroidalMHDPotential(...; dissipation)` branches `diss_work` between
  `Nothing` and `_ToroidalDissipationWorkspace` and `ToroidalMHDPreconditioner(::ToroidalMHDPotential)`
  branches `visc_data` between `Nothing` and `_ToroidalViscousSchurData`. Cold constructors therefore
  return a small `Union` under `@inferred`, while all hot paths (`mass_apply!`, `residual!`,
  `jvp!`, `dg_residual!`, `dg_jvp!`, `project_constraints!`, `invariants`, `refresh!`,
  `apply_preconditioner!`, `multi_blob_toroidal_mhd`) infer concretely, pass `JET.report_opt`, and
  allocate 0 bytes where specified.
- **kind:** defect
- **found:** 2026-12-06 (`ToroidalMHDDissipation` and viscous `ToroidalMHDPreconditioner` clauses; K26)

### K39 · `_verify_toroidal_dissipative_jvp` fails `verify_structure` under extreme `gamma`, negative-excess, or tiny-`R` scaling with active `chi > 0`

- **location:** `src/models/toroidal_mhd.jl` `function _verify_toroidal_dissipative_jvp(`
- **evidence:** Under `chi > 0`, `_verify_toroidal_dissipative_jvp` shrinks the finite-difference
  step `h` by `r_target = min(0.25, eps(T)^(1/4))` so `m ± h * dm > 0`. At extreme
  `gamma = 1 + 1e-6`, the equilibrium potential `V_hat ~ 1 / (gamma - 1)` reaches
  `norm(V_hat) ≈ 7.48e6`, so floating-point roundoff in `bracket!(..., sigma, V_hat)` is
  amplified by `1 / h` in `(r_plus - r_minus) / (2 * h)`, yielding `jvp_error = 4.24e-12`
  (`Float64`, `6×5` uniform `p = 2` on `[9.5, 10.5] × [-0.5, 0.5]`, `D = chi = 2e-4`,
  `eta = 5e-4`) and `passed === false` even though `jvp!` agrees with `ForwardDiff` to
  `2.25e-16` (`1.01 * eps(Float64)`). The same finite-difference perturbation and tolerance
  scaling also fails `verify_structure` on extreme negative-excess `Float64` states and on
  tiny-`R` `Float32` domains (`R ∈ [1.0f-11, 2.0f-11]`) with active `chi > 0`.
- **kind:** found late
- **found:** 2026-12-06 (`ToroidalMHDDissipation` `verify_structure` clause)

### K42 · `_project_toroidal_blobs_positive!` allocates four load matrices unconditionally and inherits `FieldSpace.lift` ringing on extreme coarse high-degree aspect ratios

- **location:** `src/models/toroidal_mhd.jl` `function _project_toroidal_blobs_positive!(`
- **evidence:** `_project_toroidal_blobs_positive!` allocates both `(m_load_q, s_load_q)` and
  `(dm_load_q, ds_load_q)` unconditionally per call even when `nonneg_excess` remains `true`,
  and on extreme wide-aspect-ratio coarse `p >= 3` grids (`6×6` `p = 3, 4`, `R = 0.01 .. 100.0`)
  the consistent `L^2(Ω, μ)` background `FieldSpace.lift` `(m_bg, sigma_bg)` exhibits negative
  ringing inherited from `ToroidalMHDPotential` background projection.
- **kind:** found late
- **found:** 2026-12-06 (`multi_blob_toroidal_mhd` positivity clause)

### K43 · `_project_toroidal_blobs_positive!` and `_project_toroidal_blobs!` form `0 / 0 = NaN` at extreme `wk` and underflow `s_val` for subnormal `Float32` pressure

- **location:** `src/models/toroidal_mhd.jl` `function _project_toroidal_blobs_positive!(`,
  `s_val = p_val * r2g`
- **evidence:** Shared with `_project_toroidal_blobs!` (`src/models/toroidal_mhd.jl`
  `function _project_toroidal_blobs!(`),
  `exp(-d2 / (two * wk * wk))` forms `0 / 0 = NaN` at `wk = floatmin(T)` or `Rk = 1.0f20`,
  `wk = 1.0f20` in `Float32`, and `s_val = p_val * r2g` underflows to `0.0f0` for subnormal
  pressure (`n_bg = 1.0f-10`, `T_bg = 1.0f-28`).
- **kind:** found late
- **found:** 2026-12-06 (`multi_blob_toroidal_mhd` domain-positivity clause)

### K44 · `_verify_metriplectic_jvp` exceeds `128 * eps(Float64)` on valid `p = 2` states, from minimal `1×1` meshes to `8×8` multi-blob states, due to finite-difference cancellation floor

- **location:** `src/models/metriplectic_mhd.jl` `function _verify_metriplectic_jvp(`
- **evidence:** On a minimal `1×1` `p = 2` mesh (`UniformMesh(1, 9.5 .. 10.5) × UniformMesh(1, -0.5 .. 0.5)`,
  20 DOFs, `blob_metriplectic_mhd(mod; phi0 = 0.01)`), `jvp!` agrees with `ForwardDiff` to
  `8.12e-16`, but large cancellation between the pressure-gradient bracket terms gives a
  minimum 2-step Richardson finite-difference error of `8.27e-14` (`2.51e-13` at the default
  step `h`), exceeding `128 * eps(Float64) ≈ 2.84e-14` and returning `passed === false` in
  `Float64` (`Float32` passes with `jvp_error = 2.00f-6`). On `8×8` `p = 2` meshes on
  `[9.5, 10.5] × [-0.5, 0.5]` (`Float64`), `multi_blob_metriplectic_mhd(model; n_blobs = 4, seed)`
  over `seed in 1:40` gives `jvp_error` above `128 * eps(Float64)` for 7 seeds on `GradedMesh`
  (largest `147.9` eps) and for 1 seed on `UniformMesh` (largest `135.3` eps); the default
  `seed = 42` on `GradedMesh` gives `130.1` eps and `passed === false`.
- **kind:** found late
- **found:** 2026-12-07 (`MetriplecticMHDPotential` `verify_structure` clause); `8×8` multi-blob
  evidence 2026-12-19 (#49 review)

### K45 · `logmean` nested second-order `ForwardDiff` returns `NaN` in `_logmean_borchardt` at `floatmin(T)` and wide subnormal-to-`floatmax` ratios give `da = Inf`

- **location:** `src/models/thermodynamics.jl` `@inline function _logmean_borchardt(`
- **evidence:** Evaluating nested second-order `ForwardDiff` (`ForwardDiff.derivative(x -> ForwardDiff.derivative(y -> logmean(x, y), x), floatmin(T))`
  and `ForwardDiff.hessian(v -> logmean(v[1], v[2]), T[floatmin(T), floatmin(T)])`) through
  `_logmean_borchardt` returns `NaN` in `Float64` and `NaN32` in `Float32`; in addition,
  `_logmean_with_partials(nextfloat(zero(T)), floatmax(T) / convert(T, 2))` returns
  `da = Inf` (`Float64`) and `Inf32` (`Float32`) while `db` stays finite (`6.88e-4` and
  `5.20f-3`).
- **kind:** found late
- **found:** 2026-12-07 (`logmean` accuracy and derivatives clause)

### K47 · `_dg_m_step_with_partials` forms `0 * Inf = NaN` in `dhm_dm2` at extreme negative `stilde`

- **location:** `src/models/thermodynamics.jl`
  `dhm_dm2 = E * (half * phi2_p * psi * (sc + dsc) + dpsi_dm2 * sc)`
- **evidence:** At extreme negative entropy density (`m = 1.0, stilde = -1.0e160` in `Float64` or
  `m = 1.0f0, stilde = -1.0f20` in `Float32`), `phi2_p * psi` overflows to `Inf` while
  `E = V_eff * exp(phibar)` underflows to `0`, so `E * (half * phi2_p * psi * (sc + dsc) + dpsi_dm2 * sc)`
  evaluates `0 * Inf = NaN` in `dhm_dm2` and propagates `NaN` into `dg_jvp!` (while `residual!`
  and `jvp!` stay finite).
- **kind:** found late
- **found:** 2026-12-07 (`dg_internal_energy` analytic partials clause)

### K48 · `_dg_rescale_triple` overflows `ldexp(st, k)` at extreme small `m` with huge negative `stilde`, producing `NaN` in `dg_internal_energy`

- **location:** `src/models/thermodynamics.jl` `@inline function _dg_rescale_triple(`,
  `@inline function _dg_s_step_val(`, `@inline function _dg_s_step_with_partials(`,
  `@inline function _dg_m_step_val(`, `@inline function _dg_m_step_with_partials(`
- **evidence:** When `_dg_scale_shift` picks `k > 0` for small `m` and `stilde` has large
  negative magnitude (`(1e-200, -1e200)`, `(0.1, -1e308)` in `Float64`; `(1f-25, -1f25)`,
  `(0.1f0, -1f38)` in `Float32`), `ldexp(st, k)` overflows to `-Inf`, causing `_dg_s_step_val`,
  `_dg_s_step_with_partials`, `_dg_m_step_val`, and `_dg_m_step_with_partials` to form
  `0 * Inf = NaN` or `(0 - 0) / 0 = NaN` in `dg_internal_energy`, `dg_residual!`, and `dg_jvp!`
  (while `residual!` and `jvp!` stay finite).
- **kind:** found late
- **found:** 2026-12-07 (`dg_internal_energy` extreme-scale clause)

### K49 · `_dg_add_tangent` corrupts primal `acc` to `NaN` when called with `coeff = NaN` and zero-primal nonzero-tangent `d`

- **location:** `src/models/thermodynamics.jl` `@inline function _dg_add_tangent(` (its last
  `return`)
- **evidence:** When `coeff` is `NaN` and `d` has zero primal with nonzero tangent (such as
  `ForwardDiff.Dual(0.0, 1.0)`, where `iszero(d)` is `false`), `_dg_add_tangent(acc, coeff, d)`
  falls through to `acc + coeff * d` and turns a finite primal `acc` (e.g. `2.5`) into `NaN`
  rather than preserving the primal value.
- **kind:** found late
- **found:** 2026-12-07 (`dg_internal_energy` AD tangent-accumulation clause)

### K50 · `_dg_apply_pow2_scale` `NaN`/`0`/`Inf` early-return guards lack direct unit tests for `abs(shift) > 8192`

- **location:** `src/models/thermodynamics.jl` `if isnan(val) || isnan(V)`
- **evidence:** `_dg_apply_pow2_scale` returns early on `isnan(val) || isnan(V)`
  and `iszero(val) || isinf(val)` so the `!(abs(shift) <= 8192.0)` clamp
  does not convert `NaN`, `0`, or `Inf` to signed `0` or `Inf`, yet
  `test/models/metriplectic_mhd.jl` does not directly test `_dg_apply_pow2_scale` on
  `(NaN, 1.0)`, `(0.0, 1.0)`, and `(Inf, 1.0)` when `abs(shift) > 8192` (mutating either guard
  leaves all `3906/3906` tests passing).
- **kind:** missing test
- **found:** 2026-12-07 (`dg_internal_energy` extreme-scale clause)

### K51 · Consistent `L^2(Ω, μ)` projection `T_bar_hat` can undershoot negative on `p = 1` sharp-gradient grids, propagating `NaN` into dissipative `dg_residual!` and `dg_jvp!`

- **location:** `src/models/metriplectic_dissipation.jl`
  `if !(mv > zero(R) && Tv > zero(R) && Tdv > zero(R))`, `if !(mv > zero(R) && Tv > zero(R))`
- **evidence:** On a `p = 1` tight-aspect uniform grid (`5×4` on `[0.3, 1.7] × [-0.5, 0.5]`,
  `blob_metriplectic_mhd(m; blobs = ((0.85, 0.05, 0.18, 0.7, 3.0),), phi0 = 0.04)`,
  `min_m = 0.0130`), shifting `stilde .+= 0.2` creates a large boundary temperature spike whose
  consistent `L^2(Ω, μ)` projection `T_bar_hat` (from `src/models/metriplectic_clebsch_mhd.jl`
  `@noinline function _mt_compute_dg_functional_derivs!(` for `dg_residual!` and
  `src/models/metriplectic_clebsch_mhd.jl`
  `@noinline function _mt_compute_dg_functional_derivs_and_jvp!(` for `dg_jvp!`)
  undershoots negative (`extrema(T_bar_q) = (-376.96, 2770.34)`) even though both endpoint
  states have strictly positive quadrature temperature (`min_temperature = 0.952` and `1.640`).
  Because dissipative brackets never silently clamp `T <= 0`, `dg_residual!` and `dg_jvp!`
  propagate `NaN` (`NONFINITE` solver status).
- **kind:** found late
- **found:** 2026-12-07 (`OnsagerDiffusion` discrete-gradient and non-positive temperature clauses)

### K52 · High-degree `p = 4` `OnsagerDiffusion` Type B `jvp!` and `dg_jvp!` exceed `8 * eps(T)` relative to `ForwardDiff` due to `M_free_mu` conditioning

- **location:** `src/models/metriplectic_dissipation.jl` `@inline function _onsager_PB_shift!(`,
  `# Type B shift P_B(phi) and its directional variation dP_B(phi; dphi)`
- **evidence:** On a tight-aspect `5×4` `p = 4` uniform mesh (`[0.4, 1.9] × [-0.5, 0.5]`) with
  `OnsagerDiffusion(0.05, 0.02; coupling = :type_b, cross_coupling = :fickian)` and
  `blob_metriplectic_mhd(m; blobs = ((1.0, 0.05, 0.22, 0.7, 3.0),), phi0 = 0.04)`, the consistent
  mass operator `M_free_mu` has condition number `κ ≈ 7915.6`, amplifying round-off in
  `jvp!` versus `ForwardDiff` to `80.1 * eps(Float64)` / `122.6 * eps(Float32)` relative to
  `norm(jv_ad)` (`~16 * eps(T)` scaled by `opnorm(J) * norm(v)`). On `[9.5, 10.5]` `4×4` `p = 4`
  domains, `cross_coupling = :fickian` stays within `8 * eps(T)` (`<= 7.11 * eps(T)` in
  `test/models/metriplectic_dissipation.jl`
  `# Higher and lower spline degrees p in (1, 3, 4) vs ForwardDiff`), whereas
  `cross_coupling = :diagonal`
  Type B `dg_jvp!` versus `ForwardDiff` scaled by `opnorm(J_dg) * norm(v)` measures
  `10.72 * eps(Float64)` and `11.73 * eps(Float32)` from `κ(M_free_mu) ≈ 6800.16`
  (`f32_dgj_vs_ref64_ulps = 14.28`, `f32_ad_vs_ref64_ulps = 14.08`).
- **kind:** found late
- **found:** 2026-12-07 (`Analytic JVP verification` clause)

### K53 · Zero-flow non-finite tangent tests for `NewtonianViscosity` do not isolate single-component `deRZ` finite overflow

- **location:** `src/models/metriplectic_dissipation.jl`
  `isfinite(deRR) && isfinite(deZZ) && isfinite(dephi) && isfinite(deRZ) &&`
- **evidence:** The test at `test/models/metriplectic_dissipation.jl`
  `# Non-finite tangents at zero flow and positive T propagate NaN into jvp!` fills `dphi` with
  `NaN`/`Inf`, making all four cylindrical strain tangents non-finite simultaneously, so dropping
  `&& isfinite(deRZ)` alone (or `isfinite(deRR)` alone) from that condition leaves all
  `1476/1476` tests in
  `test/models/metriplectic_dissipation.jl` passing. A finite extreme-scale tangent
  `dphi_rz = (floatmax(T) / convert(T, 500)) .* ([convert(T, (-1)^i) for i in 1:sz_d[1]] * convert.(T, [0.5, 1.0, 1.0, 0.5])')`
  overflows `deRZ` alone (`nRR = 0`, `nZZ = 0`, `nphi = 0`, `nRZ = 120`) and turns `jvst` from
  `NaN` to `0.0` when `&& isfinite(deRZ)` is deleted.
- **kind:** missing test
- **found:** 2026-12-08 (zero-flow non-finite tangent guard clause)

### K54 · `JorekViscosity` `R^3` overflow/underflow guard test matches `(Float64|Float32)` instead of the active loop precision

- **location:** `test/models/metriplectic_dissipation.jl`
  `JorekViscosity R\^3 operators overflow or underflow (Float64|Float32)`
- **evidence:** The `@test_throws` regex of that line matches
  `(Float64|Float32)` instead of interpolating the active loop type `$T`, so an error message
  naming the other floating-point precision still passes the assertion.
- **kind:** missing test
- **found:** 2026-12-08 (`JorekViscosity` `R^3` domain-guard clause)

### K55 · `MetriplecticMHDPotential` under `wall_bc = :dirichlet` with Type B `OnsagerDiffusion` solves `mdot` on unpinned boundary DOFs

- **location:** `src/models/metriplectic_dissipation.jl`
  `# Type B vorticity coupling: r_varpi_diff = +S_{M_free_mu^{-1} r_m_diff} * phi_eval`
- **evidence:** Under `wall_bc = :dirichlet` with `OnsagerDiffusion(D > 0; coupling = :type_b)`
  and `phi0 = 0.05` on `[9.5, 10.5] × [-0.5, 0.5]` (`blobs = ((10.0, 0.0, 0.18, 0.5, 5.0),)`,
  4 `DiscreteGradient()` steps at `dt = 0.01`), `_add_onsager_residual_core!` computes
  `SimpleSplines.mass_solve!(ds.mdot, g.M_free_mu, ds.r_m_buf, ds.work_free)` on unpinned
  `Free()` DOFs even though boundary density DOFs are pinned (`mdot[bnd] = 0`). The resulting
  boundary flux diverges from `MetriplecticMHDVelocity` Type B (`dK_p = +0.001389` vs
  `dK_v = +0.005646` at `6×6`; `+0.002528` vs `+0.004521` at `12×12`).
- **kind:** upstream
- **found:** 2026-12-08 (`MetriplecticMHDVelocity` discrete isomorphism clause)

### K56 · Consistent `L^2_V` projection `T_hat` can undershoot negative on coarse `4×3` `p = 2` grids with sharp default `blob_metriplectic_mhd`

- **location:** `src/models/metriplectic_velocity_mhd.jl` `@noinline function _vel_compute_functional_derivs!(`
- **evidence:** On a coarse `4×3` `p = 2` uniform mesh (`[9.5, 10.5] × [-0.5, 0.5]`),
  `blob_metriplectic_mhd(m; phi0 = 0.02)` (default sharp width `w = 0.08`, `A_T = 20`) has
  strictly positive pointwise density and temperature (`min_density = 0.10002`,
  `min_temperature = 0.1095`), but its consistent `L^2_V` B-spline projection `T_hat` undershoots
  negative (`minimum(Th_q) = -69.89`), propagating `NaN` in dissipative `residual!` and `jvp!`
  because the decided non-clamping contract never clamps `T <= 0`.
- **kind:** found late
- **found:** 2026-12-08 (`MetriplecticMHDVelocity` non-clamping and consistent-projection clauses)

### K57 · `OnsagerDiffusion` entropy production rate scales quartically (`~ w^4`), overflowing `Float64` (`w >= 1e100`) and `Float32` (`w >= 1e15`)

- **location:** `src/models/metriplectic_velocity_mhd.jl`
  `qs_0[i, j] = wV * (XmR * JmR + XmZ * JmZ + XqR_s * JqR_s + XqZ_s * JqZ_s)`
- **evidence:** Because `Hn ~ |w|^2`, `Xm ~ |w|^2`, and `Jm ~ |w|^2`, the Onsager entropy
  production density `XmR * JmR + XmZ * JmZ` scales as `|w|^4`. On a `4×3` `p = 2` mesh with
  `OnsagerDiffusion(0.02, 0.01; coupling = :type_a)`, `residual!` remains finite up to
  `w = 1e75` in `Float64` (`maximum(abs, rS) = 7.72e304`), then overflows to `Inf - Inf = NaN`
  at `w >= 1e100` (`Float64`) and `w >= 1e15` (`Float32`) where the mathematical result itself
  exceeds `floatmax(T)`.
- **kind:** found late
- **found:** 2026-12-08 (`MetriplecticMHDVelocity` `OnsagerDiffusion` residual and JVP clause)

### K58 · `leray_project!` loses precision or PCG convergence under extreme `Float64` density contrasts (`C >= 1.3e156`) on random inputs or interior DOFs

- **location:** `src/models/metriplectic_velocity_mhd.jl` `function _vel_eval_congruent_scaling!(`
  through `@noinline function _leray_project_matrices!(`
- **evidence:** Outside the deterministic extreme-contrast unit tests
  (`test/models/metriplectic_velocity_mhd.jl`
  `# Extreme single-DOF density contrast exercises symmetric power-of-2`), `leray_project!` at
  single-DOF contrast
  `C = 1.3e156` in `Float64` reaches relative `L^2_n` idempotency error `47.1 * eps(Float64)` on
  `6/100` random velocity draws with `n[1, 1] = 1.3e156` (`Float32` at `C = 1.3f20` passes
  `100/100` with max `4.88 * eps(Float32)`). Placing `1.3e156` on an interior DOF
  (`n[2, 2] = 1.3e156` in `Float64`) fails PCG convergence (`relative residual = 0.00434`), and
  `n[1, 1] = floatmax(T) / 4` against unit background throws
  `Leray elliptic operator is not symmetric positive definite` because `D^2` overflows.
- **kind:** found late
- **found:** 2026-12-09 (`leray_project!` idempotency and extreme density-contrast clause)

### K59 · Literal negative integer powers on `_ScalarDual`/`_ScalarDual2` lower via `Base.literal_pow` to `inv(a)^k`, overflowing intermediate `inv(a).d12`

- **location:** `src/models/metriplectic_relaxation.jl` `function Base.:^(a::_ScalarDual2{R}, n::Integer)`
- **evidence:** Evaluating `SD2{Float32}(1.0f10, 1.0f35, 1.0f35, 0.0f0)^(-2)` with a literal
  exponent lowers to `Base.literal_pow(^, a, Val(-2)) = inv(a)^2`, overflowing `inv(a).d12` to
  `Inf32` (matching `ForwardDiff.Dual`), whereas binding a runtime integer exponent (`n = -2; a^n`)
  dispatches to `Base.:^(a, n::Integer)` and returns the finite scaled value `6.0f30` (and `1.2f21`
  for `n = -3`). Custom-potential authors should bind an integer exponent variable (`n = -2; a^n`)
  instead of writing literal negative powers such as `a^(-2)` to avoid mixed-tangent overflow
  during `jvp!` and `dg_jvp!`; overloading non-public `Base.literal_pow` is disallowed by
  `ExplicitImports.check_all_qualified_accesses_are_public`.
- **kind:** defect
- **found:** 2026-12-08 (`ConvexDissipationPotential` custom-AD clause)

### K60 · `_ScalarDual2` division `/` tests do not isolate direct scaled quotient from `a * inv(b)`

- **location:** `src/models/metriplectic_relaxation.jl` `function Base.:/(a::_ScalarDual2{R}, b::_ScalarDual2{R})`
- **evidence:** Replacing the scaled quotient path in `Base.:/(a::_ScalarDual2{R}, b::_ScalarDual2{R})`
  with `return a * inv(b)` leaves all tests in `test/models/metriplectic_convex_dissipation.jl` passing,
  because the test suite does not exercise an extreme-scale quotient `a / b` where `inv(b)`
  overflows or underflows intermediate derivatives while the direct scaled 5-term quotient remains
  finite.
- **kind:** missing test
- **found:** 2026-12-09 (`ConvexDissipationPotential` custom-AD clause)

### K61 · `_ScalarDual2` constant-exponent power `^` tests do not catch dropping the `iszero(m_a1a2)` guard

- **location:** `src/models/metriplectic_relaxation.jl` `function Base.:^(a::_ScalarDual2{R}, b::_ScalarDual2{R})`
- **evidence:** Replacing `if iszero(m_a1a2)` with `if false` in the constant-exponent branch of
  `Base.:^(a::_ScalarDual2{R}, b::_ScalarDual2{R})` leaves all tests in
  `test/models/metriplectic_convex_dissipation.jl` passing, because no test exercises a constant-exponent
  `_ScalarDual2` power `a^b` with `iszero(m_a1a2)` where the unguarded `m_p2` / `m_d2f` path
  differs from the early zero return.
- **kind:** missing test
- **found:** 2026-12-09 (`ConvexDissipationPotential` custom-AD clause)

### K62 · `_sol_dual_eval` overflows `ForwardDiff.Dual` partials in `Tv` when forming unscaled `beta * XR` and `beta * XZ` at extreme `Tv` or `kappa`

- **location:** `src/models/metriplectic_relaxation.jl` `beta = (kappa * sqrtT) / (alpha_fs * nv)`
- **evidence:** In `_sol_dual_eval`, computing `beta = (kappa * sqrtT) / (alpha_fs * nv)`,
  `bx = beta * XR`, and `bz = beta * XZ` without factoring out large powers overflows
  `ForwardDiff.Dual` partials to `Inf`/`NaN` when differentiating with respect to `Tv` at extreme
  `Tv` or `kappa`: evaluating `_sol_flux_jvp` with `ForwardDiff.Dual(Tv, one(T))` returns
  `dj_Tv = NaN32` at `Float32` `Tv = ldexp(1.0f0, -40)`, `kappa = 1.0f12`, `nv = 1.0f0` and `NaN`
  at `Float64` `Tv = ldexp(1.0, -450)`, `kappa = 1.0`, `nv = 1.0`.
- **kind:** found late
- **found:** 2026-12-10 (`ConvexDissipationPotential` SOL flux-limiter JVP clause)

### K63 · `Base.muladd` on `_ScalarDual` and `_ScalarDual2` computes unscaled derivative combinations that overflow to `Inf` on `floatmax` cancellation inputs

- **location:** `src/models/metriplectic_relaxation.jl` `return _ScalarDual{R}(muladd(a.val, b.val, c.val),`
- **evidence:** Unlike `Base.fma`, `Base.muladd` on `_ScalarDual` and `_ScalarDual2` evaluates
  `a.deriv * b.val + a.val * b.deriv + c.deriv` and the corresponding 5-term `d12` expression in
  plain `R` arithmetic without `(mantissa, exponent)` scaling. Calling
  `muladd(_ScalarDual{Float64}(floatmax(Float64), 0.0), _ScalarDual{Float64}(0.5625, 1.5), _ScalarDual{Float64}(-0.75 * floatmax(Float64), 0.0))`
  and the analogous `_ScalarDual2` `floatmax` cancellation input therefore overflows the derivative
  component to `Inf`.
- **kind:** found late
- **found:** 2026-12-10 (`ConvexDissipationPotential` custom-AD clause)

### K64 · Non-`AbstractFloat` fallback of `Base.fma` on `_ScalarDual` and `_ScalarDual2` computes derivative sums without `fma`, losing exact cancellation under `ForwardDiff.Dual`

- **location:** `src/models/metriplectic_relaxation.jl` `fma(a.val, b.val, c.val), a.deriv * b.val + a.val * b.deriv + c.deriv)`
- **evidence:** When `R` is not an `AbstractFloat` (for example `R === ForwardDiff.Dual` when
  differentiating `residual!` with `ForwardDiff`), the fallback branch of `Base.fma` on
  `_ScalarDual{R}` and `_ScalarDual2{R}` evaluates `a.deriv * b.val + a.val * b.deriv + c.deriv`
  (and the analogous `d1`, `d2`, and `d12` sums) without `fma` or scaled expansion summation.
  Differentiating a custom `ConvexDissipationPotential` that relies on exact FMA cancellation
  (such as `(1 + eps(T)) * (1 - eps(T)) - 1 == -eps(T)^2`) through `ForwardDiff.Dual` therefore
  loses exact `-eps(T)^2` cancellation in the derivative components.
- **kind:** found late
- **found:** 2026-12-10 (`ConvexDissipationPotential` custom-AD clause)

### K65 · `MetriplecticMHDPotential` `_verify_metriplectic_jvp` finite-difference `fd_scale` overflows to `Inf` on near-`floatmin` and extreme low-density / high-potential states

- **location:** `src/models/metriplectic_mhd.jl` `function _verify_metriplectic_jvp(` (called by `src/models/metriplectic_mhd.jl` `function _verify_jvp(`)
- **evidence:** `MetriplecticMHDPotential` and the Clebsch models use separate `_verify_jvp`
  implementations; `MetriplecticMHDPotential`'s `_verify_metriplectic_jvp` divides
  `norm(r_plus) + norm(r_minus)` by `2 * h_half`. On a `4×4` `p = 2` uniform mesh
  (`[9.5, 10.5] × [-0.5, 0.5]`) at `n_bg = floatmin(Float64) * 1.7e3`, `T_bg = 1.0`,
  `phi0 = 1.3e-3` (`blobs = ()`), the positive-density step clamp produces a subnormal step
  `h = 1.30076e-308` (`h / 2 = 6.50382e-309`), so `(norm(r_plus) + norm(r_minus)) / (2 * h_half)`
  overflows `fd_scale` to `Inf` and `_verify_jvp` returns `(false, NaN)` on
  `MetriplecticMHDPotential` even though `_verify_invariants` passes (`energy = 1.25e-16`). The
  same `fd_scale` overflow also triggers on extreme low-density / high-potential opposite-scale
  states (`Float64`: `n_bg = 1e-160`, `T_bg = 1.0`, `phi0 = 1e80`; `Float32`: `n_bg = 1f-20`,
  `T_bg = 1f0`, `phi0 = 1f12`).
- **kind:** found late
- **found:** 2026-12-09 (`MetriplecticMHDPotential` `verify_structure` extreme-scale clause)

### K66 · `MetriplecticMHDPotential` `_verify_invariants` forms unscaled `ml2_scale`, `sl2_scale`, and `ms_scale` that overflow to `Inf` near `1e120`

- **location:** `src/models/metriplectic_mhd.jl` `function _verify_invariants(`
- **evidence:** On a `4×4` `p = 2` uniform mesh (`[9.5, 10.5] × [-0.5, 0.5]`) with
  `MetriplecticMHDPotential` at `n_bg = 1.3e120`, `T_bg = 1.7e120`, `phi0 = 1.1e60` (`blobs = ()`),
  `sl2_scale = 2 * norm(stilde) * norm(r_st)` overflows to `Inf`, causing `_verify_invariants`
  and `verify_structure` to return `false` (`stilde_l2 = 1.91e-16`, `energy = 5.84e-16`).
- **kind:** found late
- **found:** 2026-12-09 (`MetriplecticMHDPotential` `_verify_invariants` extreme-scale clause)

### K67 · `MetriplecticMHDPotential` `_verify_invariants` forms an unscaled `ke_quad` that loses precision or underflows/overflows at extreme `phi` scales

- **location:** `src/models/metriplectic_mhd.jl` `function _verify_invariants(`
- **evidence:** On a `4×4` `p = 2` uniform mesh (`[9.5, 10.5] × [-0.5, 0.5]`) with
  `MetriplecticMHDPotential(mR, mZ, 2; n_bg, T_bg)` and the state
  `blob_metriplectic_mhd(model; phi0)`, read through `invariants` and `verify_structure`: at
  `(n_bg = 1.0, T_bg = 1e160, phi0 = 1e-160)` (`Float64`), the kinetic energy of `invariants`
  is subnormal (`ke = 2.5266947e-317`) and correctly rounded (relative error `9.5e-8` against
  a `phi`-rescaled reference, below the half-spacing `9.8e-8` of subnormals at that
  magnitude), while the unscaled `p_R.^2 + p_Z.^2` of `_verify_invariants` loses subnormal
  mantissa bits, giving `energy = 2.74e-6` (`3.32e-6` for
  `multi_blob_metriplectic_mhd(model; n_blobs = 2, phi0)`) with `passed === false`; at
  `(n_bg = 1e150, T_bg = 1.0, phi0 = 1e-165)` (`Float64`) and
  `(n_bg = 1f15, T_bg = 1f0, phi0 = 1f-25)` (`Float32`), true kinetic energy is normal
  (`2.47504e-177` and `2.47504f-32`) while unscaled `p_R.^2 + p_Z.^2` underflows `ke_quad` to
  `0`, causing `_verify_invariants` to fail with `energy = 1.0`.
- **kind:** found late
- **found:** 2026-12-09 (`MetriplecticMHDPotential` `invariants` and `_verify_invariants` extreme-scale clause)

### K68 · Discrete-gradient thermodynamics helpers multiply `V_eff` outside `exp(...)`, overflowing to `Inf`/`NaN` at extreme `gamma` when `V_eff * exp(...)` is finite

- **location:** `src/models/thermodynamics.jl` `function _dg_s_step_val(`, `src/models/thermodynamics.jl` `function _dg_s_step_with_partials(`, `src/models/thermodynamics.jl` `function _dg_m_step_val(`, and `src/models/thermodynamics.jl` `function _dg_m_step_with_partials(`
- **evidence:** The shared discrete-gradient helpers evaluate `V_eff * exp(...)` instead of folding
  `log(V_eff)` inside `exp(...)`. On a `4×4` `p = 2` uniform mesh (`[9.5, 10.5] × [-0.5, 0.5]`) at
  `gamma = 101.0`, `m .= 2.0`, `stilde .= 13.0` (`V_q[1] = 1.5777972472810775e-198`),
  `invariants`, `residual!`, and `jvp!` remain finite (`internal_energy = 7.038011528408155e112`,
  `min_temperature = 2.45437590909682e108`), whereas
  `dg_internal_energy(2.0, 13.0, 2.0, 13.0, V_q[1], 101.0)` returns
  `(-Inf, 3.912586909354758e116)`, `_dg_m_step_with_partials(2.0, 2.0, 13.0, V_q[1], 101.0)`
  returns `(-Inf, Inf, NaN)`, `_dg_s_step_val(2.0, 14.5, 14.5, V_q[1], 101.0)` returns `Inf`,
  `_dg_s_step_with_partials(2.0, 14.5, 14.5, V_q[1], 101.0)` returns `(Inf, -Inf, Inf)`,
  `dg_residual!` produces `36` `Inf` entries on `MetriplecticMHDAugmentedClebsch` (`16` `NaN` on
  `MetriplecticMHDPotential`), and `dg_jvp!` produces `36` `NaN` entries on
  `MetriplecticMHDAugmentedClebsch`.
- **kind:** found late
- **found:** 2026-12-10 (PR #18)

### K69 · `_has_injective_dest` treats non-`SubArray` structured array wrappers such as `vec(Symmetric(...))` as injective destinations in `reinitialize_labels!`

- **location:** `src/models/metriplectic_clebsch_mhd.jl` `function _has_injective_dest(a::AbstractArray)` (called by `src/models/metriplectic_clebsch_mhd.jl` `function reinitialize_labels!(`)
- **evidence:** The fallback `_has_injective_dest(a::AbstractArray)` recurses into `parent(a)`
  without inspecting wrapper-induced aliasing outside `SubArray`. On a `3×3` `p = 1`
  `MetriplecticMHDAugmentedClebsch` (`n = 132`), `S = Symmetric(ones(12, 12))` and
  `sv = view(vec(S), 1:132)` both return `_has_injective_dest(...) === true` because `parent(S)` is
  a `Matrix{Float64}`; `reinitialize_labels!(sv, model)` therefore passes the destination aliasing
  guard, performs the staged reconstruction and `project_constraints!`, and fails during the final
  `copyto!(u, u_tmp)` with
  `ArgumentError("Cannot set a non-diagonal index in a symmetric matrix")` (and would allow aliased
  writes on a mutable custom non-`SubArray` aliasing wrapper).
- **kind:** found late
- **found:** 2026-12-10 (PR #18)

### K70 · High-order `JorekViscosity(1e-4; order = 2)` at `dt = 0.05` exceeds default `f_abstol` roundoff floor on `DiscreteGradient` and `MetriplecticStrangSplitting`

- **location:** `src/models/metriplectic_dissipation.jl` `@noinline function _add_jorek_residual!(`
- **evidence:** On a `4×4` `p = 2` uniform mesh (`[9.5, 10.5] × [-0.5, 0.5]`) with
  `JorekViscosity(1e-4; order = 2)` and `blob_metriplectic_mhd(mod; phi0 = 0.05)` at `dt = 0.05`,
  the fourth-order hyperviscosity residual has initial norm `fnorm ≈ 2.45e5` (`O(h^-4 * R^6)`).
  Under the default absolute tolerance `f_abstol = 1e-13` (`Float64`) / `2f-6` (`Float32`),
  `DiscreteGradient()` returns `NONFINITE` at iteration 1 with `MetriplecticMHDPreconditioner` +
  `GMRES` in both precisions and hits `MAXITERS (50)` at `fnorm = 4.58e-10` with
  `LUFactorization()` in `Float64` (`NONFINITE` in `Float32`), while converging in 3 iterations
  (`fnorm = 2.38e-7`) in `Float64` with `LUFactorization()` and relative tolerance
  `f_abstol = 0.0, f_reltol = 1e-12`. `MetriplecticStrangSplitting` inherits the same
  hyperviscosity stiffness with `viscous_substep = false` (`NONFINITE` with `GMRES`, `MAXITERS`
  at `4.23e-10` with `LUFactorization()` in `Float64`), whereas `viscous_substep = true`
  succeeds in `Float64` (`dH = 2.46e-15`, `dS = 0.0177`) and stalls at `fnorm = 1.07e-4` in
  `Float32`.
- **kind:** found late
- **found:** 2026-12-08 (`MetriplecticStrangSplitting` hyperviscosity clause)

### K71 · `dual_mass_heat_step!` with strong `:fickian` Soret cross-coupling (`D = 1`) fails to converge on extreme temperature-contrast profiles without `D`-homotopy globalization

- **location:** `src/integrators/positivity_solvers.jl` `function dual_mass_heat_step!(`
- **evidence:** On the 4-cell chain Laplacian with `m_prev = ones(T, 4)`, `D = 1`, `kappa = 1`,
  `dt = 1`, and `cross_coupling = :fickian`, `dual_mass_heat_step!` returns `MAXITERS (200)` on
  `Float32[1.0f-35, 1.0f30, 1.0f30, 1.0f0]`, `Float64[1e-100, 1e200, 1e200, 1.0]`, and
  `Float32[nextfloat(0.0f0), floatmax(Float32)/4, floatmax(Float32)/4, 1.0f0]`, and
  `LINESEARCH_FAILED (21)` on `Float64[nextfloat(0.0), floatmax(Float64)/4, floatmax(Float64)/4, 1.0]`.
  For `Float64[1e-100, 1e200, 1e200, 1.0]` and the two `Float32` profiles, `D = 0` and small `D`
  (`1e-6` in `Float64`, `1.0f-5` in `Float32`) converge; for
  `Float64[nextfloat(0.0), floatmax(Float64)/4, floatmax(Float64)/4, 1.0]`, `D = 0` (`SUCCESS (5)`)
  and `D <= 1e-8` (`SUCCESS (6)` at `D = 1e-8`) converge whereas `D = 1e-6` returns
  `LINESEARCH_FAILED (60)` (`LINESEARCH_FAILED (14)` at `D = 1e-7`). 512-bit `BigFloat`
  continuation in `D` from `0` to `1` shows that finite positive roots exist (`Float32` wide:
  `log10(m) = [0.05, -0.04, -0.04, 0.02]`, `log10(T) = [29.50, -23.14, -20.28, 30.19]`,
  `dS = 3.36`; `Float64` wide: `log10(m) = [0.01, -0.01, -0.01, 0.01]`,
  `log10(T) = [199.43, -58.53, -50.64, 200.23]`, `dS = 0.80`; `Float32` `T_sub_fmax`:
  `log10(m) = [0.04, -0.04, -0.03, 0.02]`, `log10(T) = [37.34, -28.65, -25.13, 38.14]`,
  `dS = 3.41`; `Float64` `T_sub_fmax`: `log10(m) = [0.01, -0.01, -0.01, 0.00]`,
  `log10(T) = [306.57, -176.75, -156.21, 307.93]`, `dS = 5.34`), with the hot interior cells
  cooling by 50–485 decades under Soret transport; damped Newton from the `D = 0`
  backward-Euler heat predictor lacks `D`-homotopy globalization to reach that basin.
- **kind:** found late
- **found:** 2026-12-09 (`dual_mass_heat_step!` wide-range Soret cross-coupling clause)

### K72 · `dual_mass_heat_step!` fails with `LINESEARCH_FAILED` in the ultra-stiff `:fickian` regime `alpha_D >> alpha_kappa >> 1`

- **location:** `src/integrators/positivity_solvers.jl` `function dual_mass_heat_step!(`
- **evidence:** On the 4-cell chain Laplacian with `m_prev = T[1, 2, 1.5, 0.8]`,
  `T_prev = T[1, 4, 2, 1.5]`, `mu = R = fill(convert(T, 3.7e-8), 4)`, `D = 0.4`, `kappa = 0.2`,
  and `dt = 0.3`, dimensionless transport scales satisfy `alpha_D ~ 1e22 >> alpha_kappa ~ 1e7 >> 1`.
  `dual_mass_heat_step!` terminates with `LINESEARCH_FAILED` in both precisions (`Float64`:
  `iterations = 196`, `residual_norm = 2.00e-10`; `Float32`: `iterations = 19`,
  `residual_norm = 2.12e-4`), because the `rep_m`/`rep_u` conservation-row replacement does not
  equilibrate the `1e15` stiffness gap between the mass-diffusion and heat-conduction blocks.
- **kind:** found late
- **found:** 2026-12-09 (`dual_mass_heat_step!` non-power-of-two `mu`/`R` scaling clause)

### K73 · `logmean_heat_step!` returns `SINGULAR` in ultra-stiff regimes because it lacks conservation-row replacement

- **location:** `src/integrators/positivity_solvers.jl` `function logmean_heat_step!(`
- **evidence:** On the 4-cell chain Laplacian with `T_prev = T[1, 4, 2, 1.5]` and
  `m = ones(T, 4)`, `logmean_heat_step!` returns `SINGULAR` at iteration 1 in both `Float64`
  and `Float32` when `dt = 1e20` (`Float64`) / `1.0f8` (`Float32`), when `L` is scaled by
  `floatmax(T) / 4`, or when `m = fill(nextfloat(zero(T)), 4)` at `dt = 1`. In these regimes
  `c_hat_i < eps(T) * alpha_L`, so the diagonal storage term `c[j]` vanishes in floating-point
  addition against the singular Laplacian `alpha_L * L_hat * dTbar_dT` and LU encounters a zero
  pivot because `logmean_heat_step!` does not apply a conservation-row replacement.
- **kind:** found late
- **found:** 2026-12-09 (`logmean_heat_step!` ultra-stiff limit clause)

### K74 · `dual_mass_heat_step!` returns `NONFINITE` at iteration 0 when `T_prev` spans the full `[nextfloat(zero(T)), floatmax(T)]` exponent range simultaneously

- **location:** `src/integrators/positivity_solvers.jl` `function _pos_scale_exp(`
- **evidence:** On the 4-cell chain Laplacian with `m_prev = ones(T, 4)`,
  `T_prev = T[nextfloat(zero(T)), floatmax(T), floatmax(T), one(T)]`, `D = zero(T)`,
  `kappa = one(T)`, and `dt = one(T)`, `_pos_scale_exp` is pinned at `k_T = 0` so
  `nextfloat(zero(T))` does not underflow, leaving `Ti_h = floatmax(T)` unscaled; `dual_mass_heat_step!`
  returns `NONFINITE` at iteration 0 in both `Float64` and `Float32` without mutating the
  caller's state.
- **kind:** found late
- **found:** 2026-12-09 (`dual_mass_heat_step!` full-range temperature scaling clause)

### K75 · `_viscous_solve_heating!` returns `NONFINITE` on negative B-spline `m_prev` with quadrature `m_q` spanning subnormals to `~1e304`

- **location:** `src/integrators/metriplectic_splitting.jl` `function _viscous_solve_heating!(`
- **evidence:** On a `6×6` `p = 2` `MetriplecticMHDPotential` with `JorekViscosity(0.08)`,
  setting `m_prev .= 1e-322`, `m_prev[1, 1] = -1e-323`, and `m_prev[end, end] = 1e305` produces
  strictly positive quadrature density `m_q` spanning `3.0e-323 .. 6.20e304` (`Float64`). Because
  `k_m = _pos_scale_exp(exponent(m_min), exponent(m_max), Float64)` is clamped near `0` to avoid
  overflowing `m_max`, `ms = ldexp(m_q[idx], -k_m)` remains subnormal and `gm1 / ms` overflows
  to `Inf`, so `_viscous_solve_heating!` and `viscous_substep!` return `NONFINITE` at iteration 0
  without mutating the caller's state.
- **kind:** found late
- **found:** 2026-12-09 (`viscous_substep!` negative B-spline control-coefficient clause)

### K76 · `dual_mass_heat_step!` and `logmean_heat_step!` stall on anti-correlated `(m, T)` profiles with opposing multi-decade scales

- **location:** `src/integrators/positivity_solvers.jl` `function dual_mass_heat_step!(`
- **evidence:** On the 2-cell Laplacian `L = T[1 -1; -1 1]` with `dt = one(T)`, `D = zero(T)`,
  `kappa = one(T)`, `gamma = convert(T, 2)`, and opposing mass and temperature contrasts
  `m_prev = [1.0, 1e-20]`, `T_prev = [1e-20, 1.0]` (`Float64`) or
  `m_prev = [1.0f0, 1.0f-10]`, `T_prev = [1.0f-10, 1.0f0]` (`Float32`), both cells carry equal
  internal energy while `T` spans 20 (`Float64`) or 10 (`Float32`) decades. `dual_mass_heat_step!`
  terminates with `LINESEARCH_FAILED` (`Float64`: `59` iterations, `residual_norm = 1.90e-3`;
  `Float32`: `15` iterations, `residual_norm = 1.37e-2`) without mutating the caller's state, and
  `logmean_heat_step!` fails with `SINGULAR` in `5` iterations (`Float64`, `residual_norm = 0.609`)
  and `LINESEARCH_FAILED` in `3` iterations (`Float32`, `residual_norm = 0.565`).
- **kind:** found late
- **found:** 2026-12-10 (`dual_mass_heat_step!` and `logmean_heat_step!` anti-correlated `(m, T)` scaling clause)

### K77 · `dual_mass_heat_step!` fails at `kappa = 0` under extreme mass-diffusion stiffness (`D = 1e20`/`1f10`) with non-uniform `mu`/`R` or 40-decade `T_prev`

- **location:** `src/integrators/positivity_solvers.jl` `function dual_mass_heat_step!(`
- **evidence:** On the 3-cell chain Laplacian `L = T[1 -1 0; -1 2 -1; 0 -1 1]` with
  `m_prev = T[1.0, 3.0, 0.5]`, `dt = one(T)`, `kappa = zero(T)`, and `D = 1.0e20` (`Float64`) /
  `1.0f10` (`Float32`): (1) with `cross_coupling = :fickian`, `T_prev = T[1.0, 4.0, 1.5]`,
  `mu = T[0.9, 1.7, 0.6]`, and `R = T[0.7, 1.3, 2.1]`, `dual_mass_heat_step!` stalls with
  `LINESEARCH_FAILED` (`Float64`: `72` iterations, `residual_norm = 1.39e-11`; `Float32`: `9`
  iterations, `residual_norm = 5.32e-5`); (2) with `cross_coupling = :diagonal` and extreme
  temperature contrast `T_prev = [1e-20, 1e20, 1.0]` (`Float64`, 40 decades) or
  `[1f-10, 1f10, 1f0]` (`Float32`, 20 decades), `dual_mass_heat_step!` terminates with
  `NONFINITE` (`Float64`: `92` iterations; `Float32`: `6` iterations).
- **kind:** found late
- **found:** 2026-12-10 (`dual_mass_heat_step!` extreme-`D` `kappa = 0` limit clause)

### K78 · `logmean_heat_step!` `Float16` `roundoff_floor` accepts iteration-0 `SUCCESS` with zero transfer on moderately stiff or long-chain `Float16` graphs

- **location:** `src/integrators/positivity_solvers.jl` `roundoff_floor = convert(T, 64) * eps(T) * sqrt(convert(T, nc)) * th_span *`
- **evidence:** In `Float16`, `roundoff_floor = 64 * eps(Float16) * sqrt(nc) * th_span * T_hat_max`
  evaluates to `0.125` at `nc = 4` and `0.625` at `nc = 100` for `T_hat_max = 1` (and up to
  `0.25`–`1.25` as `T_hat_max` approaches `2`). On the 4-cell bridged chain with
  `w_br = Float16(8)` (`max(k_L_row) - exponent(w_bridge) = 3 < 4`, so `has_weak_cut = false`),
  `Tp = Float16[1, 1, 2, 2]`, `m = ones(Float16, 4)`, `dt = Float16(1)`, and `gamma = Float16(2)`,
  `logmean_heat_step!` returns `SUCCESS` at `iterations = 0` (`residual_norm = Float16(0.0884) <= 0.125`)
  with `T_next == T_prev`. On a uniform `100`-node `Float16` chain with linear ramp
  `Tp = Float16.(range(1.0, 2.0; length = 100))`, `m = ones(Float16, 100)`, `dt = Float16(1000)`,
  and `gamma = Float16(2)`, `logmean_heat_step!` likewise returns `SUCCESS` at `iterations = 0`
  (`residual_norm = Float16(0.014046) <= 0.625`) with `T_next == T_prev`.
- **kind:** found late
- **found:** 2026-12-10 (`logmean_heat_step!` `Float16` precision limit clause)

### K79 · `dual_mass_heat_step!` skips `_logmean_balance_ok` for tiny nonzero `0 < D << 1`, exiting at iteration 0 with zero transfer or false equilibrium on weak-cut bridged chains

- **location:** `src/integrators/positivity_solvers.jl` `check_heat_balance = iszero(D_T) && !iszero(kappa_T)`
- **evidence:** Because `dual_mass_heat_step!` enables `_logmean_balance_ok` only when
  `iszero(D_T) && !iszero(kappa_T)`, passing tiny nonzero `D = nextfloat(zero(T))` bypasses
  weak-cut heat-balance checks on 4-cell unit-bridge chains (`m_prev = ones(T, 4)`,
  `kappa = one(T)`, `gamma = convert(T, 2)`): on `L16_32` (`w = Float16(32)`,
  `Tp = Float16[1, 1, 2, 2]`), both `dt = Float16(1)` and `dt = Float16(1 / 32)` return
  `SUCCESS` at `iterations = 0` (`residual_norm = Float16(0.0221)`) with `T_next == T_prev`
  (zero heat transfer), whereas `D = Float16(0)` converges in `2` and `1` iterations
  (`T_next[1] = Float16(1.32)` and `Float16(1.008)`); on `L32_18` (`w = ldexp(1.0f0, 18)`) and
  `L64_46` (`w = ldexp(1.0, 46)`), matching-exponent steps (`dt = ldexp(one(T), -18)` /
  `ldexp(one(T), -46)`, `Tp = T[1, 1, 1e4, 1e4]`) return `SUCCESS` at `iterations = 0`
  (`residual_norm = 6.58475f-6` / `2.45302e-14`) with `T_next ≈ T_prev` (within `4 * eps(T)`) (whereas `D = zero(T)`
  transfers heat to `T_next[1] = 1.00951f0` / `1.0 + 3.55e-11`), and `dt = one(T)` with
  `Tp = T[1, 1, 2, 2]` accepts global equilibrium `T_next = T[1.5, 1.5, 1.5, 1.5]` at
  `iterations = 0` (`residual_norm = 9.53765f-7` / `3.55305e-15`) instead of rejecting the
  non-balanced `y_trial` (`LINESEARCH_FAILED` at `D = zero(T)`).
- **kind:** found late
- **found:** 2026-12-11 (`dual_mass_heat_step!` tiny-`D` weak-cut heat-balance clause)

### K80 · `dual_mass_heat_step!` at `D = 0` with `rep_u > 0` hits `MAXITERS` after `y_trial` equilibrium rejection on extreme weak-cut graphs

- **location:** `src/integrators/positivity_solvers.jl` `if eq_ok && check_heat_balance && has_weak_cut`
- **evidence:** On 4-cell unit-bridge weak-cut chains (`m_prev = ones(T, 4)`, `dt = one(T)`,
  `D = zero(T)`, `kappa = one(T)`, `gamma = convert(T, 2)`) where `rep_u > 0` triggers the
  equilibrium trial and `_logmean_balance_ok` rejects it, damped Newton in
  `dual_mass_heat_step!` stalls to `MAXITERS` (`200` iterations) without mutating the caller's
  state whereas `logmean_heat_step!` converges: in `Float64` (`w = ldexp(1.0, 40)`,
  `Tp = Float64[1, 1, ldexp(1.0, 54), ldexp(1.0, 54)]`), `dual_mass_heat_step!` returns
  `MAXITERS` (`residual_norm = 4.30916e-5`) while `logmean_heat_step!` converges in `5`
  iterations (`residual_norm = 6.23954e-17`, `T_next = [7.01401e15, 7.01401e15, 1.10004e16, 1.10004e16]`);
  in `Float32` (`w = 4096.0f0`, `Tp = Float32[1, 1, 1.0f10, 1.0f10]`), `dual_mass_heat_step!`
  returns `MAXITERS` (`residual_norm = 2.09666f-4`) while `logmean_heat_step!` converges in `4`
  iterations (`residual_norm = 3.82134f-8`, `T_next = Float32[3.85591f9, 3.87768f9, 6.13241f9, 6.134f9]`).
- **kind:** found late
- **found:** 2026-12-11 (`dual_mass_heat_step!` extreme weak-cut `D = 0` clause)

### K81 · No test reaches the `LINESEARCH_FAILED` exit of the viscous heating solve

- **location:** `src/integrators/metriplectic_splitting.jl` `return GeometricSolvers.LINESEARCH_FAILED, it`
- **evidence:** `_viscous_solve_heating!` is internal, and its one caller
  (`src/integrators/metriplectic_splitting.jl` `function _viscous_substep_core!(`) builds its
  heating load from the state, so no test sets the inputs of the solve directly.
  `grep -rn "LINESEARCH_FAILED" test` finds two hits, both on `dual_mass_heat_step!` results, and
  the three `heat_iterations` hits in `test/integrators/metriplectic_splitting.jl` and
  `test/integrators/metriplectic_splitting_strang.jl` read steps
  that return `SUCCESS` or `NONFINITE`. No assertion reads the status of this exit, so a revert
  of it to `MAXITERS` fails no test.
- **kind:** missing test
- **found:** 2026-12-12

### K82 · A `Float32` `DiscreteGradient` step of `MetriplecticMHDAugmentedClebsch` does not resolve its entropy production or its energy conservation

- **location:** `test/models/metriplectic_clebsch_convergence.jl`
  `# Physical JorekViscosity(0.01; order = 2) DiscreteGradient with LUFactorization`
- **evidence:** On the 3×3 mesh, `p = 2`, `JorekViscosity(0.01; order = 2)`, gentle blob,
  `dt = 1e-4`, `LUFactorization` (the setup of that test), the finite-difference Jacobian of the
  model's `dg_residual!` at the Float64 solution has a condition number of
  `2.5e13` (`2.1e10` row-scaled), with near-null directions in `pi_a` and `pi_b` that couple into
  `stilde`. Float64 gives `dS = 2.668e-3` and `dE/E = 1.2e-9`, with a spread of `3e-15` in `dS`
  over 52 starts perturbed by 4 `eps`. In Float32 the Newton residual reaches its rounding floor
  after 2 iterations (`5.5e-4`, against `2.0e-2` at the rounded Float64 solution), yet the state
  differs from the Float64 step by 1.7 % of the step, almost all in `pi_a` and `pi_b`. Over the
  52 perturbed starts the Float32 `dS` lies in `[-7.6e-4, 3.3e-3]` and `dE/E` reaches `1.1e-3`; a
  tighter `f_abstol` with `f_reltol = 0` ends in `MAXITERS`. The mass stays within `2e-7`. A
  remedy is a scaling or a reduction of the near-null `pi` directions before the linear solve.
- **kind:** defect
- **found:** 2026-12-13

### K83 · Under `JorekViscosity`, `MetriplecticMHDPreconditioner` inverts the viscous Schur block also for the reversible `MetriplecticStrangSplitting` substep, whose Jacobian has no dissipative term

- **location:** `src/solvers/metriplectic_preconditioner.jl`
  `# (S_m + c * B_eta) * z_phi = r_vp - r_phi / c,`
- **evidence:** The preconditioner chooses its viscous apply from `pc.visc_data`, which its
  constructor sets from the model's dissipation, and not from the params `p` that `refresh!`
  receives. Both substep solvers of `MetriplecticStrangSplitting` share one `linsolve`
  (`src/integrators/metriplectic_splitting.jl` `rev_solver = _init_strang_sub_solver(`), so the
  reversible substep is also preconditioned with ``(S_m + c B_\eta)``. Its JVP
  (`src/integrators/metriplectic_splitting.jl` `function _mt_rev_dg_jvp!(`) has no dissipative
  term; only the dissipative twin calls
  `src/integrators/metriplectic_splitting.jl` `_add_metriplectic_dg_jvp!(`. The mismatch
  affects the preconditioner's quality, not the converged state. Its cost in Krylov iterations is
  not measured.
- **kind:** defect
- **found:** #30

### K87 · `MetriplecticMHDPotential`, `MetriplecticMHDClebsch` and `MetriplecticMHDAugmentedClebsch` cold constructors are not `@inferred`, because `bracket::Symbol` selects the bracket type

- **location:** `src/models/metriplectic_mhd.jl`
  `br = bracket === :cyclic ? CyclicBracket(fs_m; weighted = false) :`
- **evidence:** `MetriplecticMHDPotential` and `_build_mt_clebsch_common` branch on the keyword
  `bracket::Symbol` between `CyclicBracket` and `RawBracket`, at the line above and at
  `src/models/metriplectic_clebsch_mhd.jl`
  `br = bracket === :cyclic ? CyclicBracket(fs_m; weighted = false) :`. `Base.return_types` of
  the constructor calls with the keyword forms that the tests use (Julia 1.13.5, `Float64` and
  `Float32` agree) gives a `Union` of 2 concrete types, one per bracket, for the ideal
  `MetriplecticMHDPotential`, `MetriplecticMHDClebsch` and `MetriplecticMHDAugmentedClebsch`.
  With `dissipation = JorekViscosity(...)` on `MetriplecticMHDPotential` or
  `MetriplecticMHDAugmentedClebsch`, it gives a non-concrete `UnionAll` in which the bracket
  parameter is open, beside the dissipation parameter. `MetriplecticMHDClebsch` takes no
  `dissipation` keyword. The hot paths (`residual!`, `jvp!`, `mass_apply!`, `refresh!`,
  `apply_preconditioner!`) infer concretely and allocate 0 bytes on the constructed models. A
  function barrier does not remove the `Union` from the constructor's return type; a fix needs an
  API change, such as a bracket object or a `Val` keyword in place of the `Symbol`.
- **kind:** defect
- **found:** 2026-12-16 (package audit)

### K88 · `MetriplecticMHDPreconditioner(::MetriplecticMHDPotential)` is not `@inferred`, also on an ideal model

- **location:** `src/solvers/metriplectic_preconditioner.jl` `isempty(jorek_terms) ? nothing :`
- **evidence:** The constructor sets `visc_data` to `nothing` or to a
  `_MetriplecticViscousSchurData` by the run-time emptiness of the vector that
  `_collect_mt_jorek_terms!` fills. For `dissipation === nothing` the call falls to the method
  `src/solvers/metriplectic_preconditioner.jl` `_collect_mt_jorek_terms!(terms::Vector{Tuple{T, Int}}, ::Any) where {T} = terms`,
  so inference cannot decide the emptiness, also for an ideal model. `Base.return_types` of the
  constructor call (Julia 1.13.5, `Float64` and `Float32` agree) gives a `Union`. On the Clebsch
  models the constructor infers concretely. `refresh!` and `apply_preconditioner!` infer
  concretely and allocate 0 bytes on the constructed preconditioner. A fix decides `visc_data` by
  a trait on the dissipation type: `JorekViscosity` gives true, `CompositeDissipation{OPS}` gives
  true when any type in `OPS.parameters` gives true, and every other type gives false. The trait
  is valid because no constructor stores an inactive `JorekViscosity` term; that invariant needs
  a test.
- **kind:** defect
- **found:** 2026-12-16 (package audit)

### K89 · `ReducedMHD` cold constructor is not `@inferred`

- **location:** `src/models/rmhd.jl` `mfs = if formulation === :reduced`
- **evidence:** The keyword `formulation::Symbol` becomes the type parameter `F`, on which the
  methods dispatch (`ReducedMHD{T, :reduced}` and `ReducedMHD{T, :coupled}`), and selects the
  layout `FieldLayout{2, 2, 0}` or `FieldLayout{4, 2, 2}`. `Base.return_types` of `ReducedMHD(fs)`
  and of every keyword form that the tests use (Julia 1.13.5, `Float64` and `Float32` agree)
  gives a `Union` of 4 non-concrete types. The hot paths (`residual!`, `jvp!`, `mass_apply!`)
  infer concretely and allocate 0 bytes on the constructed models. A fix needs an API change,
  such as `formulation::Val`.
- **kind:** defect
- **found:** 2026-12-16 (package audit)

### K90 · Dissipative `MetriplecticMHDPotential`, `MetriplecticMHDAugmentedClebsch` and `MetriplecticMHDVelocity` cold constructors are not `@inferred`, because an inactive dissipation becomes `nothing`

- **location:** `src/models/metriplectic_mhd.jl`
  `return _has_active_metriplectic_dissipation(adapted) ? adapted : nothing`
- **evidence:** The dissipation validators return `nothing` for an inactive dissipation, so that
  the model reduces bit-for-bit to the ideal model: `_validate_metriplectic_dissipation` at the
  line above, `_validate_clebsch_dissipation` at `src/models/metriplectic_clebsch_mhd.jl`
  `return _has_active_metriplectic_dissipation(adapted) ? adapted : nothing`, and
  `_validate_vel_dissipation` at `src/models/metriplectic_velocity_mhd.jl`
  `return _has_active_metriplectic_dissipation(adapted) ? adapted : nothing`. Each validator,
  called alone, infers a `Union` of `Nothing` and the type of its argument. `Base.return_types`
  of the constructor calls with the keyword forms that the tests use (Julia 1.13.5, `Float64` and
  `Float32` agree) gives: for `MetriplecticMHDVelocity` with
  `dissipation = NewtonianViscosity(0.01, 0.005)`, a `Union` of 2 concrete types; for
  `MetriplecticMHDPotential` and `MetriplecticMHDAugmentedClebsch` with
  `dissipation = JorekViscosity(...)`, a non-concrete `UnionAll` in which the dissipation
  parameter is open; with a `CompositeDissipation` on `MetriplecticMHDAugmentedClebsch`, a
  `Union` of 4 non-concrete types. The ideal `MetriplecticMHDVelocity` infers concretely. The hot
  paths (`residual!`, `jvp!`, `mass_apply!`) infer concretely and allocate 0 bytes on the
  constructed models. A function barrier does not remove the `Union` from the constructor's
  return type. A fix makes the field type follow from the type of the `dissipation` argument, not
  from its run-time activity; it changes the reduction to the ideal model, so it needs an API
  decision.
- **kind:** defect
- **found:** 2026-12-16 (package audit)

### K91 · `logmean_heat_step!` and `dual_mass_heat_step!` form and factor dense matrices, O(n³) per Newton iteration, so they do not scale to model-size grids

- **location:** `src/integrators/positivity_solvers.jl` `function _pos_solve_lu_n!(`
- **evidence:** Each Newton iteration assembles a dense Jacobian into the `J::Matrix{T}` field of
  `LogMeanHeatWorkspace` (`n × n`) or `DualMassHeatWorkspace` (`2n × 2n`) and solves it with the
  dense partial-pivoting elimination `_pos_solve_lu_n!`, whatever the sparsity of the graph
  Laplacian `L` within each connected component. The residual and the Jacobian assembly of both
  solvers also loop over every pair of nodes of a component, O(nc²) per evaluation and per
  backtracking step, and the validation of `L` and the component search read all n² entries of
  `L`. On a chain Laplacian:

  ```julia
  L = zeros(n, n); for i in 1:(n - 1); L[i:(i + 1), i:(i + 1)] .+= [1 -1; -1 1]; end
  g = [1 + 9 * exp(-((i - n / 2) / (n / 8))^2) for i in 1:n]; m = 2 .- (g .- 1) ./ 18
  logmean_heat_step!(similar(g), g, ones(n), L, 1.0; kappa = 1.0,
      workspace = LogMeanHeatWorkspace(n))
  dual_mass_heat_step!(similar(m), similar(g), m, g, L, 1.0; D = 0.4, kappa = 0.05,
      cross_coupling = :fickian, workspace = DualMassHeatWorkspace(n))
  ```

  The median of 5 warm calls on one workspace takes 8.5 s per call of `logmean_heat_step!` at
  `n = 1024` and 7.1 s per call of `dual_mass_heat_step!` at `n = 512`, each with 2 Newton
  iterations. Between the two largest sizes measured, the time per iteration grows by a factor of
  8.3 (`logmean_heat_step!`, `n = 512` to `1024`) and 7.4 (`dual_mass_heat_step!`, `n = 256` to
  `512`). Each call allocates 0 bytes. Measured 2026-12-17 in a fresh process, Julia 1.13.5,
  `--check-bounds=auto`, BLAS 1 thread, load average 33. No model calls either solver; wiring
  one into a step needs the residual, the Jacobian and the check of `L` over the edges of `L`
  together with a sparse or banded solve, or a restriction to small `n`.
- **kind:** defect
- **found:** 2026-12-16

### K93 · The `MetriplecticStrangSplitting` substep Jacobian fills repeat the column loops of `_jac_from_jvp!`

- **location:** `src/integrators/metriplectic_splitting.jl` `function _strang_sub_sparse_jac!(`
- **evidence:** `_strang_sub_sparse_jac!` and `_strang_sub_dense_jac!` hold the same loops as the
  sparse and the dense method of `_jac_from_jvp!` in `src/integrators/midpoint.jl`, with
  `_strang_sub_jvp!` as the column JVP. The loops of `_jac_from_jvp!` differ only in that they
  first copy `x` into `p.diff` and pass the copy, so that `x` may alias a step buffer.
  `_StrangSubstepParams` has no `diff` field; with one, each fill can be the one line
  `_jac_from_jvp!(J, x, p, _strang_sub_jvp!)`. Without the copy, a Strang fill at an `x` that is
  `p.e_k` zeroes `x` before the first column; no caller passes such an `x`.
- **kind:** defect
- **found:** #42 (review)

### K94 · `step!` through `UMFPACKFactorization` allocates on every warm step, although the `IntegratorCache` docstring promises allocation-free stepping

- **location:** `src/integrators/midpoint.jl` `mutable struct IntegratorCache{`
- **evidence:** Two warm `step!` calls, then the minimum of `@allocated step!(c)` over 5 calls, on
  the `p = 2` periodic `ReducedMHD` (`de = 0.2`, `formulation = :reduced`) from `orszag_tang`,
  `dt = 0.04`, in a fresh process, Julia 1.13.5, `--check-bounds=auto`:

  | grid | n | GMRES | `LUFactorization` | `UMFPACKFactorization` |
  |:--|--:|--:|--:|--:|
  | 4×4 | 32 | 0 | 0 | 421728 |
  | 8×8 | 128 | 0 | 0 | 3009984 |

  `ImplicitMidpoint` and `DiscreteGradient` give the same bytes, on the base of #42 and on its
  head. The source of the allocation inside the UMFPACK solve path is not traced.
- **kind:** defect
- **found:** #42 (review)

### K95 · `apply_preconditioner!` of `ToroidalMHDPreconditioner` and `MetriplecticMHDPreconditioner` returns `NaN` in part of `z` for a finite residual entry near `floatmax(T)`

- **location:** `src/solvers/elliptic_pcg.jl` `return _apply_congruent_precond!(z, pc, r)`
- **evidence:** The apply entry returns an all-`NaN` `z` only for a non-finite entry of `r`. A
  finite entry near `floatmax(T)` passes that check, and the model's apply forms `NaN` in part of
  `z`. On a `6×5` mesh (`R ∈ [9.5, 10.5]`, `Z ∈ [-0.5, 0.5]`) with `p = 2`, the default blob state,
  `refresh!(pc, u, 0.025)` and `r = ones(T, n)` with `r[1] = floatmax(T)` or `floatmax(T) / 2`,
  `z` holds 56 `NaN` and no `Inf`: 56 of 172 entries for `ToroidalMHDPotential` and
  `MetriplecticMHDPotential`, 56 of 254 for `ToroidalMHDClebsch` and `MetriplecticMHDClebsch`, in
  `Float64` and in `Float32`. Commit `08a9dd5`, with one apply entry per preconditioner, gives the
  same counts.
- **kind:** found late
- **found:** 2026-12-18 (shared elliptic PCG, critic review)

### K97 · `dg_residual!` throws a `DomainError` from `_dg_scale_shift` when every `m` is `Inf`, instead of returning a non-finite residual

- **location:** `src/models/thermodynamics.jl` `function _dg_scale_shift(`
- **evidence:** `_dg_scale_shift` calls `exponent(mmax)`, which throws for a non-finite
  argument. On a `4×4` `p = 2` uniform mesh (`[9.5, 10.5] × [-0.5, 0.5]`), with the default
  `blob_metriplectic_mhd(model)` state and every coefficient of `m` set to `Inf`,
  `dg_residual!(out, model, u, u, 0.01)` throws `DomainError with Inf: Cannot be NaN or Inf.`
  for `MetriplecticMHDPotential`, `MetriplecticMHDClebsch` and
  `MetriplecticMHDAugmentedClebsch` (`Float64`). Commit `62c2d32`, with one set of load
  kernels per model family, throws the same error.
- **kind:** defect
- **found:** 2026-12-18 (shared metriplectic load kernels, critic review)

### K98 · The `:phi` references of the two toroidal preconditioner testsets solve with the operator under test

- **location:** `test/models/toroidal_mhd.jl` `@testset "ToroidalMHDPreconditioner SPD symmetry, guards, 0-byte apply, and 16x16 FGMRES reduction"`
- **evidence:** This testset and `@testset "ToroidalMHDPreconditioner for ToroidalMHDClebsch:
  SPD symmetry, scaling, 0-byte apply, guards, and 16x16 FGMRES"` compare the `:phi` block of
  `apply_preconditioner!` with a reference built by `PoissonSolvers.PoissonSolverSpline(b_dir)`.
  On a Dirichlet basis, PoissonSolvers 0.12.0 builds that solver as the same
  `SplineOperator2DEigen` that `ToroidalMHDPreconditioner` holds: on the `6×5` Dirichlet basis of
  `ToroidalMHDPotential`, `norm(x_PoissonSolverSpline - x_SplineOperator2DEigen) == 0.0` in
  `Float64` and in `Float32`. The tests still see the block elimination around the solve (a copy
  in place of the solve fails them), but not the accuracy of the solve. A dense Galerkin
  reference, `kron(M_Z, K_R) + kron(K_Z, M_R)` solved in `Float64`, as in
  `test/models/metriplectic_mhd.jl` `@testset "MetriplecticMHDPreconditioner Poisson block
  matches a dense Galerkin solve"`, would check it.
- **kind:** missing test
- **found:** 2026-12-20 (Dirichlet Poisson solve from PoissonSolvers, critic review; the plan
  kept these references for the copy mutant of the toroidal apply)

### K99 · The bound of the metriplectic Poisson-block test is absolute for a reference of norm below 1

- **location:** `test/models/metriplectic_mhd.jl` `max(norm(ref), one(T))`
- **evidence:** The test asserts `norm(z_phi .- ref) <= 64 * eps(T) * max(norm(ref), one(T))`
  with `norm(ref) ≈ 0.0567`, so the bound is `64 * eps(T)` absolute, about 18 times the relative
  bound `64 * eps(T) * norm(ref)`. The measured error relative to `norm(ref)` is about 9
  `eps(Float64)` and 4 `eps(Float32)`, so the relative bound would also hold.
- **kind:** missing test
- **found:** 2026-12-20 (Dirichlet Poisson solve from PoissonSolvers, critic review; the plan
  prescribes the bound)

### K100 · One `Float32` Dirichlet Poisson solve loses accuracy on finer meshes

- **location:** `src/solvers/elliptic_pcg.jl` `poisson_solver::PoissonSolvers.SplineOperator2DEigen{T}`
- **evidence:** `PoissonSolvers.SplineOperator2DEigen` decomposes the 1D matrices in `Float32`.
  Against a dense `Float64` solve of the same Galerkin system, on a Dirichlet basis
  `[9.5, 10.5] × [-0.5, 0.5]` scaled by `1e-8` to `1e8`, degree 1 to 3, the relative error of one
  solve is up to 5 `eps(Float32)` on `2×2` cells, 19 on `6×5` and 96 on `16×16`; a decomposition
  in `Float64` rounded to `Float32` stays within 2.5. The solve preconditions the elliptic PCG and
  the congruent preconditioners, so the error moves iteration counts, and converged results only
  within the iteration tolerance.
- **kind:** found late
- **found:** 2026-12-20 (Dirichlet Poisson solve from PoissonSolvers, critic review; the plan
  decides the solve in the working precision)

### K101 · No test sees the declared type of `_VelPCGWorkspace.poisson_solver`

- **location:** `src/models/metriplectic_velocity_mhd.jl` `struct _VelPCGWorkspace{T}`
- **evidence:** With the field `poisson_solver` declared untyped, `mutate.jl` on
  `models/toroidal_mhd.jl`, `models/metriplectic_mhd.jl`, `models/metriplectic_velocity_mhd.jl`
  and `models/metriplectic_clebsch_mhd.jl` gives SURVIVED; `project_constraints!` of
  `MetriplecticMHDVelocity` still allocates 0 bytes in `Float64` and `Float32`, and results are
  unchanged.
- **kind:** missing test
- **found:** 2026-12-20 (Dirichlet Poisson solve from PoissonSolvers, critic review)

### K102 · No test sees the Poisson solve of the Clebsch elliptic block of `MetriplecticMHDPreconditioner`

- **location:** `src/solvers/metriplectic_preconditioner.jl` `@inline function _mt_apply_clebsch_elliptic_block!(`
- **evidence:** With `PoissonSolvers.solve!(phi_sol, ps, tmp_d)` replaced by
  `copyto!(phi_sol, tmp_d)` in this function, `mutate.jl` on `models/toroidal_mhd.jl`,
  `models/metriplectic_mhd.jl`, `models/metriplectic_velocity_mhd.jl` and
  `models/metriplectic_clebsch_mhd.jl` gives SURVIVED. The same mutant in the toroidal Clebsch
  apply is caught.
- **kind:** missing test
- **found:** 2026-12-20 (Dirichlet Poisson solve from PoissonSolvers, critic review)

### K103 · A `BigFloat` model on a domain outside the range of `Float64` gets no usable Dirichlet Poisson solver

- **location:** `src/solvers/elliptic_pcg.jl` `function _dirichlet_poisson_operator(`
- **evidence:** For an element type that LAPACK does not support, such as `BigFloat`,
  `_dirichlet_poisson_operator` builds the `PoissonSolvers.SplineOperator2DEigen` of all three
  Poisson solvers and decomposes the 1D mass and stiffness matrices in `Float64`. Their entries
  and the generalised eigenvalues scale as `h` and `1/L^2`, so on a domain far outside the range
  of `Float64` the decomposition fails. For
  `MetriplecticMHDPotential` on `4×4` cells of `[9.5, 10.5] × [-0.5, 0.5]` scaled by `s`, degree
  2, `BigFloat` at precision 128: `s = 1e-150` builds and one solve agrees with a dense `BigFloat`
  Galerkin solve to 4 `eps(Float64)`; `s = 1e-160` raises `PosDefException`; `s = 1e160` builds,
  with a relative error of one solve of about `1.6e10 * eps(Float64)`; `s = 1e200` builds with
  non-finite factors.
- **kind:** found late
- **found:** 2026-12-20 (Dirichlet Poisson solve from PoissonSolvers, fix round 1; the user
  decides `Float64` factors for each `T` that is not `LinearAlgebra.BlasReal`)

### K104 · No test covers the two reachable `a11`/`c1_1d` zero-fill guards of `_viscous_rayleigh_ritz_project!`

- **location:** `src/integrators/metriplectic_splitting.jl`
  `if !(isfinite(a11) && a11 > zero(T) && isfinite(b1))`
- **evidence:** Removing `if !(isfinite(a11) && a11 > zero(T) && isfinite(b1))` or
  `if !isfinite(c1_1d)` in `_viscous_rayleigh_ritz_project!` passes the existing splitting suite,
  although both branches are reachable. On a 4×4 `p = 1` `MetriplecticMHDPotential` with
  `eta = nextfloat(0.0)`, `m = nextfloat(0.0)`, `stilde = 2.45e-321`, `phi = 1.0`, and
  `dt = nextfloat(0.0)`, `a11 == 0.0` and `b1 == 0.0`, so deleting the first guard yields
  `c1_1d = 0.0 / 0.0 = NaN` and changes `viscous_substep!(...; rayleigh_ritz = true)` from
  `(converged = true, status = SUCCESS, rayleigh_ritz_dim = 0)` to
  `(converged = false, status = NONFINITE, rayleigh_ritz_dim = 1)`. Calling
  `_viscous_rayleigh_ritz_project!` directly with `a11 ≈ 7.59e-299` and `b1 = 3.0e300` yields
  `c1_1d = Inf`, which the second guard catches and converts to `rayleigh_ritz_dim = 0` with zero
  `phi_out`.
- **kind:** missing test
- **found:** 2026-12-21 (splitting and positivity guard cleanup, pre-critic verification; tests
  are kept byte-identical in that cleanup)

### K105 · `_viscous_eval_heat_res!` forms `0 * Inf = NaN` in `lin_ssq` when a cell's `wi` underflows to zero with `rlog > half`

- **location:** `src/integrators/metriplectic_splitting.jl` `glin_out[idx] = convert(T, Inf)`
- **evidence:** When `qi > zero(T)` and `rlog > half`, `_viscous_eval_heat_res!` writes
  `glin_out[idx] = convert(T, Inf)` and sets `lin_inf = true` only when `wi > zero(T)`. When
  `q_load` spans extreme scales (such as `1.0e308` and `nextfloat(0.0)`),
  `wi = ldexp(qi, -k_q) / q_norm_s` underflows to `zero(T)` at the small-load cell while another
  cell sets `max_lin > zero(T)` with `lin_inf == false`. The `lin_ssq` loop at
  `v = (wi * glin_out[idx]) / max_lin` then evaluates `0.0 * Inf = NaN`, poisoning `rn_lin_rel`.
  Arithmetic reproduction confirmed `wi == 0.0` with `lin_inf == false`; an end-to-end
  `viscous_substep!` witness has not been run.
- **kind:** not verified
- **found:** 2026-12-21 (splitting and positivity guard cleanup, pre-critic verification)

### K106 · `test/models/toroidal_dissipation.jl` does not test the `inv_R_q`/`inv_R3_q` overflow guard on non-uniform `GeneralMesh` domains

- **location:** `test/models/toroidal_dissipation.jl` `for Rdom32 in (1.0f10 .. 2.0f10, 1.0f-12 .. 2.0f-12, 1.0f-13 .. 2.0f-13)`
- **evidence:** The extreme-`R` domain-guard test loop exercises only `UniformMesh` domains, on
  which the later `M_R_r3`/`K_R_r3` guard also rejects every overflowing `R` range. Deleting the
  `inv_R_q`/`inv_R3_q` guard at `src/models/toroidal_dissipation.jl`
  `all(x -> isfinite(x) && x > zero(T), inv_R_q) &&` therefore leaves
  `test/models/toroidal_dissipation.jl` green, while accepting non-uniform
  `SimpleSplines.GeneralMesh` radial meshes with a tiny inner cell and a unit outer cell
  (`Float64[1e-104, 1e-103, 1.0]`, `Float64[1e-103, 2e-103, 1.0]`,
  `Float32[1f-14, 1f-13, 1f0]`, `Float32[1f-13, 2f-13, 1f0]`) where `M_R_r3` and `K_R_r3` stay
  finite and strictly positive while `inv_R3_q` overflows to `Inf` and `residual!` produces
  `NaN`/`Inf`.
- **kind:** missing test
- **found:** 2026-12-21 (shared model validators and finiteness guards, critic review; S12 keeps
  `test/` unchanged)

### K107 · `_compute_particle_diffusion!` overflows `two * m_q[i, j] * inv_r3` on non-uniform `GeneralMesh` where `inv_R3_q` stays finite

- **location:** `src/models/toroidal_dissipation.jl` `nR = mR_q[i, j] * inv_r2 - two * m_q[i, j] * inv_r3`
- **evidence:** On `Float64` `SimpleSplines.GeneralMesh([1e-103, 1e-102, 1.0])` with
  `UniformMesh(2, -0.5 .. 0.5)`, `p = 2`, `gamma = 1.1`, `n_bg = 1.0`, `T_bg = 1.0`, and
  `ToroidalMHDDissipation(1e-3, 1e-3, 1e-3)`, `ToroidalMHDPotential` accepts the domain because
  `all(x -> isfinite(x) && x > 0.0, m.diss_work.inv_R3_q) === true` with
  `maximum(m.diss_work.inv_R3_q) = 1.223539084914955e308`, yet `residual!` on
  `(m = 1.0, sigma = 1.0, zeta = 0.0, phi = 0.0)` returns `4 NaN` and `4 Inf` entries because
  `two * m_q[i, j] * inv_r3` in `src/models/toroidal_dissipation.jl`
  `function _compute_particle_diffusion!(` overflows `Float64`.
- **kind:** found late
- **found:** 2026-12-21 (shared model validators and finiteness guards, critic review)

### K108 · `LinearAlgebra.norm` in `_verify_jvp` loses accuracy in the subnormal-square band on Julia 1.13.5

- **location:** `src/models/abstract_model.jl` `u_norm = convert(T, LinearAlgebra.norm(u))`
- **evidence:** `src/models/abstract_model.jl` `function _verify_jvp(` calls `LinearAlgebra.norm`
  directly on state and block vectors, avoiding overflow/underflow to `Inf`/`0` but losing
  accuracy in the subnormal-square band (`1e-23..1e-20` in `Float32`, `1e-161..1e-155` in
  `Float64`) because `LinearAlgebra.norm` on Julia `1.13.5` does not rescale there. Measured on
  Julia `1.13.5` against `um * LinearAlgebra.norm(v ./ um)`:
  `norm(Float32[3f-23, 4f-23]) = 5.293956f-23` vs `4.9999998f-23` (`+5.88%`),
  `norm(fill(3f-23, 4)) = 7.486784f-23` vs `6.0f-23` (`+24.78%`),
  `norm(Float64[3e-160, 4e-160]) = 4.999972167879245e-160` vs `5.0e-160` (`-5.57e-6`),
  and `norm(fill(1e-161, 4)) = 1.9880958645724237e-161` vs `2.0e-161` (`-0.60%`).
- **kind:** found late
- **found:** 2026-12-21 (S12 §2/§3 prescribes direct `LinearAlgebra.norm` in `_verify_jvp`, critic
  review)

### K109 · No test covers the zero-primal `floor`/`ceil` guard in `_dg_internal_energy_unchecked`, and `dg_internal_energy` returns `(NaN, NaN)` on zero-primal `ForwardDiff.Dual` inputs rather than throwing `ArgumentError`

- **location:** `src/models/thermodynamics.jl`
  `if (floor(m1) == zero(P) && ceil(m1) == zero(P)) ||`
- **evidence:** Under `ForwardDiff 1.5.1`, `<` compares `(value, partials)` lexicographically, so
  `ForwardDiff.Dual(zero(T), one(T)) > zero(Dual)` is `true` in `Float64` and `Float32` and passes
  the `m1 > zero(R)` check in `_validate_dg_internal_energy_args` (`src/models/thermodynamics.jl`
  `function _validate_dg_internal_energy_args(`) and `_dg_internal_energy_unchecked`
  (`src/models/thermodynamics.jl` `@inline function _dg_internal_energy_unchecked(`). Removing the
  `floor`/`ceil` zero-primal guard passes the existing test suite, whereas evaluating
  `dg_internal_energy` or `ForwardDiff.gradient` at `m1 = zero(T)` or `m2 = zero(T)`
  (`T in (Float64, Float32)`) enters `_dg_scale_shift` and throws
  `DomainError(0.0, "Cannot be ±0.0.")` / `DomainError(0.0f0, "Cannot be ±0.0.")`. With the guard
  present (matching commit `554a2ea`), `dg_internal_energy(ForwardDiff.Dual(zero(T), one(T)), ...)`
  returns `(Dual(NaN, 0.0), Dual(NaN, 0.0))` and `ForwardDiff.gradient` returns `zeros(T, 5)`
  (because `convert(R, NaN)` sets zero partials), whereas the `dg_internal_energy` docstring states
  that non-positive `m1, m2` throw `ArgumentError`.
- **kind:** missing test
- **found:** 2026-12-21 (splitting and positivity guard cleanup, critic round 1; tests are kept
  byte-identical in that cleanup)

### K110 · `Float16`-widened `LinearAlgebra.norm(Iterators.map(Float32, @view ...))` throws `MethodError` on empty (`nc == 0` / `n == 0`) views

- **location:** `src/integrators/positivity_solvers.jl`
  `convert(T, LinearAlgebra.norm(Iterators.map(Float32, @view res[1:nc]))) :`,
  `convert(T, LinearAlgebra.norm(Iterators.map(Float32, @view F[1:(2 * n)]))) :`
- **evidence:** On Julia 1.13.5, `Iterators.map(Float32, @view Float16[][1:0])` has `eltype === Any`,
  so `LinearAlgebra.norm(Iterators.map(Float32, @view Float16[][1:0]))` throws
  `MethodError: no method matching zero(::Type{Any})`. Public callers `logmean_heat_step!` and
  `dual_mass_heat_step!` validate `n >= 1` and short-circuit `nc == 1`, so `nc == 0` and `n == 0`
  are only reachable by direct calls to `_eval_logmean_heat_residual!` or `_dual_mh_eval!`.
- **kind:** found late
- **found:** 2026-12-21 (splitting and positivity guard cleanup, critic round 1; form prescribed by
  the `Float16` norm clause)

### K111 · `_viscous_eval_heat_res!` computes `merit_log` via `LinearAlgebra.norm(rlog_out)` without widening `Float16` to `Float32`

- **location:** `src/integrators/metriplectic_splitting.jl`
  `merit_log = convert(T, LinearAlgebra.norm(rlog_out))`
- **evidence:** On Julia 1.13.5, `LinearAlgebra.generic_norm2` squares `Float16` entries in
  `Float16` before widening. On `rlog_out = fill(Float16(1e-3), 128)`,
  `LinearAlgebra.norm(rlog_out)` returns `Float16(0.01139)` versus widened
  `convert(Float16, LinearAlgebra.norm(Iterators.map(Float32, rlog_out))) == Float16(0.01132)` and
  exact `convert(Float16, sqrt(128.0) * Float64(Float16(1e-3))) == Float16(0.01132)`.
  `MetriplecticMHDPotential` constructs and `viscous_substep!` runs in `Float16` on
  `[1, 2] × [-0.5, 0.5]`, so `merit_log` can lose precision on small `Float16` residuals.
- **kind:** found late
- **found:** 2026-12-21 (splitting and positivity guard cleanup, critic round 1; form prescribed by
  the `merit_log` clause)

### K112 · `_logmean_borchardt` evaluates `(a + b) * half` when `a == b`, overflowing direct `floatmax(T)` calls and `ForwardDiff.Dual` huge partials

- **location:** `src/models/thermodynamics.jl` `return (a + b) * half`
- **evidence:** Inside `if a == b` of `_logmean_borchardt` (`src/models/thermodynamics.jl`
  `@inline function _logmean_borchardt(`), `(a + b) * half` overflows before halving: direct calls
  `_logmean_borchardt(floatmax(Float64), floatmax(Float64))` and
  `_logmean_borchardt(floatmax(Float16), floatmax(Float16))` return `Inf` and `Inf16` (unreachable
  through `logmean`, which gates `_logmean_borchardt` on `min(a, b) <= convert(P, 8) * floatmin(P)`
  and returns `floatmax(Float64)` for `Float64` and `Float32(floatmax(Float16))` (`65504.0f0`) for
  `Float16` via `_ATANHC_C_32` promotion), and direct
  `_logmean_borchardt(ForwardDiff.Dual(8 * floatmin(Float64), 1e308), ForwardDiff.Dual(8 * floatmin(Float64), 1e308))`
  returns `Dual{Nothing}(1.7800590868057611e-307, Inf)` (whereas `logmean` on that `Dual` skips
  `_logmean_borchardt` under lexicographic `<=` and returns
  `Dual{Nothing}(1.7800590868057611e-307, NaN)`; both are pre-existing on `554a2ea`, where
  `big_thresh` checked primal magnitude only). Restoring overflow safety for direct
  `_logmean_borchardt` calls without breaking subnormal inputs reachable through `logmean`
  requires a magnitude guard rather than unconditional `a * half + b * half` (for
  `a = nextfloat(zero(T))`, `(a + a) * half === a` whereas `a * half + a * half` underflows to
  `zero(T)`, and for `a3 = 3 * a`, `a3 * half + a3 * half` rounds up by 1 ULP).
- **kind:** found late
- **found:** 2026-12-21 (splitting and positivity guard cleanup, critic round 1; `(a + b) * half`
  retained by the coincidence-derivative clause)

### K113 · `dg_internal_energy` promotes `Float16` inputs to `Tuple{Float32, Float32}`

- **location:** `src/models/thermodynamics.jl` `@inline function _dg_s_step_val(`
- **evidence:** `_sinhc_val` (`src/models/thermodynamics.jl` `@inline function _sinhc_val(`)
  evaluates `evalpoly(x2, _SINHC_C_32)` with `Float32` coefficients whenever
  `eps(one(R)) >= 1e-10`, promoting `Float16` to `Float32`. Calling
  `dg_internal_energy(Float16(1.0), Float16(0.5), Float16(1.3), Float16(0.7), Float16(1.0), Float16(5 / 3))`
  therefore returns `Tuple{Float32, Float32}` instead of `Tuple{Float16, Float16}` (pre-existing on
  `554a2ea`).
- **kind:** found late
- **found:** 2026-12-21 (splitting and positivity guard cleanup, critic round 1)

### K114 · `logmean_heat_step!` and `dual_mass_heat_step!` throw `MethodError` rather than `ArgumentError` on non-concrete `Vector{Real}` inputs

- **location:** `src/integrators/positivity_solvers.jl` `function logmean_heat_step!(`,
  `function dual_mass_heat_step!(`
- **evidence:** `logmean_heat_step!` constrains `T_prev` and `dual_mass_heat_step!` constrains
  `m_prev` with `where {T <: AbstractFloat}`, excluding `Real`. Calling
  `logmean_heat_step!(Real[1.0, 2.0], Real[1.0, 2.0], Real[1.0, 1.0], [1.0 -1.0; -1.0 1.0], 0.1)` or
  `dual_mass_heat_step!(Real[1.0, 2.0], Real[1.0, 2.0], Real[1.0, 2.0], Real[1.0, 2.0], [1.0 -1.0; -1.0 1.0], 0.1)`
  therefore throws `MethodError` rather than reaching the `isconcretetype(T)` `ArgumentError` check
  (pre-existing on `554a2ea`).
- **kind:** found late
- **found:** 2026-12-21 (splitting and positivity guard cleanup, critic round 1)

### K115 · `_mt4_alloc1`, `_mt4_alloc2`, `_mt4_alloc4`, and `_mt4_alloc6` take a single warm `@allocated` reading instead of `min_allocated`

- **location:** `test/helpers/metriplectic_splitting.jl` `@noinline function _mt4_alloc1(`
- **evidence:** `_mt4_alloc1`, `_mt4_alloc2`, `_mt4_alloc4`, and `_mt4_alloc6` in
  `test/helpers/metriplectic_splitting.jl` perform one warm-up call and return a single `@allocated`
  reading rather than taking the minimum of several warm readings (`min_allocated`), leaving the
  warm-allocation checks in `test/integrators/metriplectic_splitting.jl` and
  `test/integrators/metriplectic_splitting_strang.jl` sensitive to single-call runtime jitter
  (pre-existing on `554a2ea`).
- **kind:** missing test
- **found:** 2026-12-21 (splitting and positivity guard cleanup, critic round 1; tests are kept
  byte-identical in that cleanup)
