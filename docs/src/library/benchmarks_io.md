```@meta
CurrentModule = Magnetohydrodynamics
```

# [Benchmarks, HDF5 I/O, and Plotting API](@id library-benchmarks-io)

## Projections and Reduced MHD Benchmarks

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

## Ideal, Inertial, and Toroidal MHD Benchmarks

```@docs
alfven_wave_ideal_mhd
orszag_tang_ideal_mhd
loop_advection_ideal_mhd
current_sheet_ideal_mhd
reconnection_inertial_mhd
blob_toroidal_mhd
multi_blob_toroidal_mhd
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
Pages = ["benchmarks_io.md"]
```
