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
```

## Spatial Field Models

```@docs
ReducedMHD
IdealMHD
InertialMHD
ToroidalMHDPotential
ToroidalMHDClebsch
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
reconstruct_potential
momentum_map
invariants
verify_structure
```

## Index

```@index
Pages = ["models.md"]
```
