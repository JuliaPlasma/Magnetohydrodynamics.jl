using ExplicitImports
using Magnetohydrodynamics
using Test

@testset "ExplicitImports" begin
    @test check_no_implicit_imports(Magnetohydrodynamics) === nothing
    @test check_no_stale_explicit_imports(Magnetohydrodynamics) === nothing
    @test check_all_explicit_imports_via_owners(Magnetohydrodynamics) === nothing
    @test check_all_qualified_accesses_via_owners(Magnetohydrodynamics) === nothing
    @test check_no_self_qualified_accesses(Magnetohydrodynamics) === nothing
    @test check_all_explicit_imports_are_public(Magnetohydrodynamics) === nothing
    # `HDF5.H5DataStore` is the abstract store type required by `GeometricBase.h5save`/`h5load`,
    # which `HDF5` 0.17 neither exports nor marks `public`. `SparseArrays.CHOLMOD` holds the
    # public `Factor` type of the `InertialMHD` electron-inertia factorization, but `SparseArrays`
    # does not mark the submodule `public`. `ForwardDiff` 1.x marks no symbols `public`, so the
    # qualified AD primitives accessed in `src/models/metriplectic_relaxation.jl` are ignored.
    # The five `_`-prefixed helpers are internal plotting helpers of `Magnetohydrodynamics`
    # accessed by its own `MagnetohydrodynamicsCairoMakieExt` extension whenever `CairoMakie`
    # is loaded in the same worker process.
    @test check_all_qualified_accesses_are_public(
        Magnetohydrodynamics;
        ignore = (
            :Dual,
            :Partials,
            :Tag,
            :partials,
            :value,
            :H5DataStore,
            :CHOLMOD,
            :_PLOT_FIELD_NAMES,
            :_extract_rmhd_fields,
            :_reconnection_growth_rate,
            :_sample_field_grid,
            :_scalar_space
        )) === nothing
end
