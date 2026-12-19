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
    # does not mark the submodule `public`.
    @test check_all_qualified_accesses_are_public(
        Magnetohydrodynamics; ignore = (:H5DataStore, :CHOLMOD)) === nothing
end
