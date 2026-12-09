```@meta
CurrentModule = Magnetohydrodynamics
```

# [Models and Dissipation API](@id library-models)

## Abstract Interfaces and Dissipation Operators

```@docs
AbstractFieldModel
AbstractDissipation
DoubleBracketDissipation
ToroidalMHDDissipation
AbstractMetriplecticDissipation
CompositeDissipation
JorekViscosity
NewtonianViscosity
OnsagerDiffusion
MetriplecticDoubleBracket
GlobalRelaxation
StateDependentClosure
ConvexDissipationPotential
```

## Spatial Field Models

```@docs
ReducedMHD
IdealMHD
InertialMHD
ToroidalMHDPotential
ToroidalMHDClebsch
MetriplecticMHDPotential
MetriplecticMHDVelocity
```

## Model Contract and Diagnostics

```@docs
field_space
layout
state_length
has_gauge
mass_apply!
residual!
jvp!
project_constraints!
leray_project!
time_reversal!
time_reversal
logmean
dg_internal_energy
reconstruct_potential
momentum_map
invariants
verify_structure
blob_metriplectic_mhd
multi_blob_metriplectic_mhd
```

## Index

```@index
Pages = ["models.md"]
```
