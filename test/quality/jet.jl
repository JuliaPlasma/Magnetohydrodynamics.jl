# JET.jl static analysis of this package's own code.
#
# `target_modules = (Magnetohydrodynamics,)` keeps the reports whose innermost frame is in this
# package; a report raised inside a dependency is not this file's concern.

using JET
using Magnetohydrodynamics
using Test

@testset "JET report_package" begin
    result = JET.report_package(
        Magnetohydrodynamics;
        target_modules = (Magnetohydrodynamics,),
        toplevel_logger = nothing
    )
    reports = JET.get_reports(result)
    isempty(reports) || show(result)
    @test isempty(reports)
end
