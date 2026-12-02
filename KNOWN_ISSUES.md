# Known issues

### K1 · `Project.toml` pins unregistered `GeometricSolvers` via `[sources]`, which blocks General registration

- **location:** `Project.toml:32`
- **evidence:** `Project.toml` declares
  `GeometricSolvers = {url = "https://github.com/JuliaGNI/GeometricSolvers.jl", rev = "c8317f85b088d945aed129b4c5b933516350d8b3"}`
  in `[sources]`, because `GeometricSolvers` is not yet registered in the General registry. Remove
  this `[sources]` entry once `GeometricSolvers` is registered.
- **kind:** upstream
- **found:** 2026-11-30

### K2 · `FieldSpace` weight callable probe evaluates `(x0, y0)` twice and rewrites inner `MethodError`s to `ArgumentError`

- **location:** `src/fields/field_space.jl:118-123`
- **evidence:** `_build_weighted_matrix` calls `f(x0, y0)` inside a `try`/`catch` block before
  `_fill_weighted!` loops over `(xs, ys)`, evaluating the first quadrature node `(x0, y0)` twice
  and catching any `MethodError` thrown inside a 2-argument `weight(x, y)` at `(x0, y0)` to
  rethrow it as `ArgumentError("FieldSpace: weight callable ... could not be evaluated at a 2D point")`.
- **kind:** defect
- **found:** 2026-12-01

### K3 · Quadratic `residual!` underflows to subnormal/zero below `sqrt(floatmin(T))` in `verify_structure`

- **location:** `src/models/abstract_model.jl:182-186`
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

- **location:** `src/models/abstract_model.jl:186`
- **evidence:** In `_verify_jvp`, `h = iszero(u_norm) ? one(T) : (isfinite(u_norm) ? u_norm : u_max)`
  sets `h > floatmax(T) / 2` when `norm(u) > floatmax(T) / 2`, so `T(2) * h` in
  `@. jv_fd = (r_plus - r_minus) / (T(2) * h)` (line 186) and `fd_scale` (line 188) overflows to
  `Inf` and yields `jv_fd == 0`. Unreachable for quadratic `ReducedMHD` (whose residual overflows
  well below `sqrt(floatmax(T))`), but reachable for a custom linear `AbstractFieldModel` whose
  `residual!` stays finite near `floatmax(T)`.
- **kind:** found late
- **found:** 2026-12-01 (Pre-flight `verify_structure` clause)

### K5 · Unpreconditioned `GMRES` on `:coupled` `Float32` `ReducedMHD` with `GaussLegendreRK(2, 3)` needs preconditioning or tighter tolerances for 100-step invariant conservation

- **location:** `src/integrators/midpoint.jl:156-163`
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

- **location:** `src/solvers/chacon_preconditioner.jl:198-200`
- **evidence:** Two extreme-scale IEEE 754 precision/range limits outside physical RMHD regimes:
  (1) Because `_solve_schur_pcg!` (`src/solvers/chacon_preconditioner.jl:252-334`) solves the
  unsplit periodic Schur system with `_apply_stiffness_defl!` (`lines 198-200`) rather than
  projecting out the constant mode separately, a nonzero-mean `b_ψ` at extreme electron skin
  depth (`de = 100.0f0` in `Float32`, `de = 1.0e6` in `Float64`, 6x6 periodic `:reduced` at
  zero background, `dt = T(0.1)`) leaves a relative Jacobian residual `norm(M*z - c*J*z - v) / norm(v)`
  of `2.03e-4` (`Float32`) and `4.20e-5` (`Float64`);
  (2) In `:coupled` `_apply_chacon!` (`lines 550-556`), rescaling algebraic RHS blocks via
  `-v / c` overflows to `±Inf`/`NaN` when `v ~ floatmax(T) / 100` and `dt = T(1e-3)` (`c = 5e-4`),
  producing non-finite `z` in both `Float64` and `Float32`.
- **kind:** found late
- **found:** 2026-12-02 (`ChaconPreconditioner` exactness and guards clause)

### K7 · `_check_precision_input` accepts `Int64` vectors on `Float32` `ReducedMHD`, silently narrowing large integers

- **location:** `src/models/rmhd.jl:241-249`
- **evidence:** `_check_precision_input` guards precision via `promote_type(T, V) !== T`, which
  evaluates to `promote_type(Float32, Int64) === Float32` in Julia. Calling
  `residual!(zeros(Float32, n), m32, fill(Int64(10^9), n))` on a 5x5 periodic `Float32`
  `ReducedMHD` therefore succeeds without throwing on both ideal `:reduced`
  (`norm(r32) = 116076.92`) and dissipative `:coupled` (`nu = 0.02f0`, `norm(r32) = 4.026024e10`),
  silently rounding `Int64` values beyond `2^24` to `Float32`.
- **kind:** found late
- **found:** 2026-12-02 (`DoubleBracketDissipation` precision guard clause)

### K8 · `test/models/double_bracket.jl` exceeds the 60 s `core` per-file test runtime target

- **location:** `test/models/double_bracket.jl:432-1085`
- **evidence:** Registered in `core` at `test/runtests.jl:12`, `test/models/double_bracket.jl`
  runs in `257.23 s` (`4m 17.1s`) after warmup (`3m 43.9s` during a full suite run), exceeding
  the 60 s `core` per-file target alongside pre-existing `test/models/rmhd.jl` (`3m 16.8s`) and
  `test/quality/jet.jl` (`1m 36.5s`). Sharing `ReducedMHD` fixtures across testsets or splitting
  slow grids into a `"slow"` group with `test/ci-groups.toml` reduces the `core` runtime.
- **kind:** found late
- **found:** 2026-12-02 (`DoubleBracketDissipation` test-suite clause)

### K9 · `_verify_jvp` produces `NaN` on cubic models when `h / 2` underflows to zero at subnormal state magnitude

- **location:** `src/models/abstract_model.jl:191-196`
- **evidence:** When `_is_cubic_residual(model)` is `true` and `u` has subnormal magnitude
  `nextfloat(zero(T))`, `h_half = h / T(2)` underflows to `zero(T)`, so
  `@. d_half = (r_plus - r_minus) / (T(2) * h_half)` evaluates `0 / 0 = NaN` and
  `verify_structure` fails with `jvp_error = NaN` in both `Float64` and `Float32` on dissipative
  `ReducedMHD`. Guarding `iszero(h_half)` in `_verify_jvp` by falling back to the one-step
  central difference avoids the `0 / 0`.
- **kind:** found late
- **found:** 2026-12-02 (`DoubleBracketDissipation` `verify_structure` clause)

### K10 · `test/io.jl` exceeds the 60 s `core` per-file test runtime target

- **location:** `test/io.jl:1-569`
- **evidence:** Registered in `core` at `test/runtests.jl:17`, `test/io.jl` runs in `154.7 s`
  (`2m 34.7s`) cold (compilation included; `1m 04.2s` in `"Split-run checkpoint-restart
  equivalence (<= 16 * eps(T))"` across `Float64` and `Float32`), exceeding the 60 s `core`
  per-file runtime target. Moving slow split-run integration cases into a `"slow"` group with
  `test/ci-groups.toml` reduces the `core` runtime.
- **kind:** found late
- **found:** 2026-12-03 (HDF5 checkpoint/restart I/O clause)
