```@meta
CurrentModule = Magnetohydrodynamics
```

# [Models and Dissipation API](@id library-models)

For derivations and usage workflows covering the metriplectic reduced MHD models and six
dissipation classes, see [Metriplectic Reduced MHD Theory](@ref theory-metriplectic-mhd)
and the [Metriplectic Reduced MHD Manual](@ref metriplectic-mhd-manual).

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
MetriplecticMHDClebsch
MetriplecticMHDAugmentedClebsch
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
reinitialize_labels!
invariants
verify_structure
blob_metriplectic_mhd
multi_blob_metriplectic_mhd
```

## Index

```@index
Pages = ["models.md"]
```
