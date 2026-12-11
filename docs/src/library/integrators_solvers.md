```@meta
CurrentModule = Magnetohydrodynamics
```

# [Integrators, Predictors, and Preconditioners API](@id library-integrators-solvers)

## Time Integrators

```@docs
AbstractTimeIntegrator
ImplicitMidpoint
GaussLegendreRK
DiscreteGradient
MetriplecticStrangSplitting
stages
```

## Metriplectic Substeps and Positivity Solvers

```@docs
viscous_substep!
logmean_heat_step!
LogMeanHeatWorkspace
dual_mass_heat_step!
DualMassHeatWorkspace
```

## Warm-Start Predictors

```@docs
AbstractPredictor
PreviousState
LinearExtrapolation
HermiteExtrapolation
```

## Integrator Cache and Stepping

```@docs
IntegratorCache
init_integrator
step!
reset!
integrate!
```

## Physics-Based Preconditioners

```@docs
ChaconPreconditioner
IdealMHDPreconditioner
InertialMHDPreconditioner
ToroidalMHDPreconditioner
MetriplecticMHDPreconditioner
```

## Index

```@index
Pages = ["integrators_solvers.md"]
```
