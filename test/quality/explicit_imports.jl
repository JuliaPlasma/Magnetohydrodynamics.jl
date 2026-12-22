using CairoMakie
using ExplicitImports
using Magnetohydrodynamics
using Test

# Non-public qualified accesses in `Magnetohydrodynamics`:
# `ForwardDiff` 1.x marks no symbols `public`, `HDF5.H5DataStore` is required by
# `GeometricBase.h5save`/`h5load`, and `SparseArrays.CHOLMOD` holds the `Factor`
# type of the `InertialMHD` electron-inertia factorization.
const NON_PUBLIC_QUALIFIED = (
    :CHOLMOD,     # SparseArrays
    :Dual,        # ForwardDiff
    :H5DataStore, # HDF5
    :Partials,    # ForwardDiff
    :Tag,         # ForwardDiff
    :partials,    # ForwardDiff
    :value        # ForwardDiff
)

# Internal plotting helpers of `Magnetohydrodynamics` accessed by its own
# `MagnetohydrodynamicsCairoMakieExt` extension.
const EXT_NON_PUBLIC_QUALIFIED = (
    :_PLOT_FIELD_NAMES,         # Magnetohydrodynamics
    :_extract_rmhd_fields,      # Magnetohydrodynamics
    :_reconnection_growth_rate, # Magnetohydrodynamics
    :_sample_field_grid,        # Magnetohydrodynamics
    :_scalar_space             # Magnetohydrodynamics
)

# `test_explicit_imports(Magnetohydrodynamics)` also inspects loaded extensions,
# so `all_qualified_accesses_are_public` ignores both the package and extension names.
test_explicit_imports(
    Magnetohydrodynamics;
    all_qualified_accesses_are_public = (;
        ignore = (NON_PUBLIC_QUALIFIED..., EXT_NON_PUBLIC_QUALIFIED...)
    )
)

const CAIROMAKIE_EXT = Base.get_extension(
    Magnetohydrodynamics, :MagnetohydrodynamicsCairoMakieExt)
@test CAIROMAKIE_EXT isa Module
test_explicit_imports(
    CAIROMAKIE_EXT;
    all_qualified_accesses_are_public = (; ignore = EXT_NON_PUBLIC_QUALIFIED)
)
