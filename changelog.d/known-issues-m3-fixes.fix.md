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
