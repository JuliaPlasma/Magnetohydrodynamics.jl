using SafeTestsets

const GROUPS = isempty(ARGS) ? ["core", "slow"] : ARGS

if "core" in GROUPS
    @safetestset "Aqua" include("quality/aqua.jl")
    @safetestset "ExplicitImports" include("quality/explicit_imports.jl")
    @safetestset "JET" include("quality/jet.jl")
    @safetestset "FieldSpace and MultiFieldSpace" include("fields/field_space.jl")
    @safetestset "CyclicBracket and RawBracket" include("fields/bracket.jl")
    @safetestset "ReducedMHD" include("models/rmhd.jl")
end
