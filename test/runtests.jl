using SafeTestsets

const GROUPS = isempty(ARGS) ? ["core", "slow"] : ARGS

if "core" in GROUPS
    @safetestset "Aqua" include("quality/aqua.jl")
    @safetestset "ExplicitImports" include("quality/explicit_imports.jl")
    @safetestset "JET" include("quality/jet.jl")
    @safetestset "FieldSpace and MultiFieldSpace" include("fields/field_space.jl")
    @safetestset "CyclicBracket and RawBracket" include("fields/bracket.jl")
    @safetestset "ReducedMHD" include("models/rmhd.jl")
    @safetestset "DoubleBracketDissipation" include("models/double_bracket.jl")
    @safetestset "RMHD Conservation" include("integrators/rmhd_conservation.jl")
    @safetestset "Integrator Convergence" include("integrators/convergence.jl")
    @safetestset "ChaconPreconditioner" include("solvers/chacon_preconditioner.jl")
    @safetestset "Benchmark Problems" include("problems/benchmarks.jl")
    @safetestset "HDF5 Checkpoint I/O" include("io.jl")
    @safetestset "Diagnostic Plotting and CairoMakie Extension" include("plots.jl")
end

if "doctests" in GROUPS
    @safetestset "Doctests" include("quality/doctests.jl")
end
