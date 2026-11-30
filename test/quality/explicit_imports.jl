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
    @test check_all_qualified_accesses_are_public(Magnetohydrodynamics) === nothing
end
