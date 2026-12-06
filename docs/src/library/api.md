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

## Models and Dissipation

```@docs
AbstractFieldModel
AbstractDissipation
DoubleBracketDissipation
SNODissipation
ReducedMHD
IdealMHD
InertialMHD
SNOMHDPotential
SNOMHDClebsch
field_space
layout
state_length
has_gauge
mass_apply!
residual!
jvp!
project_constraints!
reconstruct_potential
momentum_map
invariants
verify_structure
```

## Time Integrators and Predictors

```@docs
AbstractTimeIntegrator
ImplicitMidpoint
GaussLegendreRK
DiscreteGradient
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
IdealMHDPreconditioner
InertialMHDPreconditioner
SNOMHDPreconditioner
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
alfven_wave_ideal_mhd
orszag_tang_ideal_mhd
loop_advection_ideal_mhd
current_sheet_ideal_mhd
reconnection_inertial_mhd
blob_sno_mhd
multi_blob_sno_mhd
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
