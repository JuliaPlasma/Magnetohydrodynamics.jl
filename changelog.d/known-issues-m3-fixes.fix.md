- **Guard half-step underflow in cubic `verify_structure`.** `_verify_jvp` skips the half-step
  Richardson refinement when `h / 2` underflows to zero at subnormal state magnitudes, falling
  back to the one-step central difference instead of producing `NaN`.
- **Infer `MetriplecticMHDPreconditioner(::MetriplecticMHDPotential)` concretely.** Selecting
  the viscous Schur complement data via a compile-time trait on `model.dissipation` removes the
  `Union` return type on ideal and dissipative potential models alike.
- **Guard non-finite and zero densities in discrete-gradient scaling.** `_dg_scale_shift`
  returns `0` for non-finite or zero inputs instead of calling `exponent`, so `dg_residual!` and
  `dg_jvp!` return non-finite outputs rather than throwing `DomainError` when density entries are
  `Inf`.
- **Delegate `MetriplecticStrangSplitting` Jacobian fills through `_jac_from_jvp!`.** Adding a
  `diff` buffer to `_StrangSubstepParams` removes duplicate column loops and keeps dense and
  sparse substep Jacobian fills safe when `x` aliases a substep buffer.
- **Document all concrete `AbstractTimeIntegrator` subtypes.** The `AbstractTimeIntegrator`
  docstring lists `ImplicitMidpoint`, `GaussLegendreRK`, `DiscreteGradient`, and
  `MetriplecticStrangSplitting`.
