```@meta
CurrentModule = Magnetohydrodynamics
```

# [API Reference](@id api-reference)

## Module

```@docs
Magnetohydrodynamics
```

## Field Spaces and Brackets

```@docs
FieldSpace
MultiFieldSpace
FieldLayout
dynamical_fields
algebraic_fields
field_view
CyclicBracket
RawBracket
bracket!
bracket
bracket_jvp!
bracket_jvp
trilinear_form
```

## Reduced MHD Models and Dissipation

```@docs
AbstractFieldModel
AbstractDissipation
DoubleBracketDissipation
ReducedMHD
field_space
layout
state_length
has_gauge
mass_apply!
residual!
jvp!
project_constraints!
invariants
verify_structure
```

## Time Integrators and Predictors

```@docs
AbstractTimeIntegrator
ImplicitMidpoint
GaussLegendreRK
stages
AbstractPredictor
PreviousState
LinearExtrapolation
HermiteExtrapolation
IntegratorCache
init_integrator
step!
reset!
integrate!
```

## Preconditioners

```@docs
ChaconPreconditioner
```

## Benchmark Problems

```@docs
project_l2
project_initial_condition
orszag_tang
alfven_wave
island_coalescence
current_sheet
collisionless_reconnection
lamb_dipole
loop_advection
```

## HDF5 Checkpoint I/O

```@docs
RMHDCheckpoint
h5save
h5load
```

## Diagnostic Plotting

```@docs
plot_fields
plot_invariants
plot_reconnection_growth
```

## Index

```@index
```
