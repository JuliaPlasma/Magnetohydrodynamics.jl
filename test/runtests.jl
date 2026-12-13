using SafeTestsets

const GROUPS = isempty(ARGS) ?
               ["core", "quality", "rmhd", "slow", "integrators", "metriplectic",
    "metriplectic2"] : ARGS

if "core" in GROUPS
    @safetestset "FieldSpace and MultiFieldSpace" include("fields/field_space.jl")
    @safetestset "CyclicBracket and RawBracket" include("fields/bracket.jl")
    @safetestset "Benchmark Problems" include("problems/benchmarks.jl")
end

if "quality" in GROUPS
    @safetestset "Aqua" include("quality/aqua.jl")
    @safetestset "ExplicitImports" include("quality/explicit_imports.jl")
    @safetestset "JET" include("quality/jet.jl")
    @safetestset "Diagnostic Plotting and CairoMakie Extension" include("plots.jl")
end

if "rmhd" in GROUPS
    @safetestset "ReducedMHD" include("models/rmhd.jl")
    @safetestset "HDF5 Checkpoint I/O" include("io.jl")
end

if "slow" in GROUPS
    @safetestset "DoubleBracketDissipation" include("models/double_bracket.jl")
    @safetestset "IdealMHD" include("models/ideal_mhd.jl")
    @safetestset "InertialMHD" include("models/inertial_mhd.jl")
    @safetestset "ToroidalMHDPotential" include("models/toroidal_mhd.jl")
    @safetestset "ToroidalMHDDissipation" include("models/toroidal_dissipation.jl")
end

if "integrators" in GROUPS
    @safetestset "RMHD Conservation" include("integrators/rmhd_conservation.jl")
    @safetestset "Integrator Convergence" include("integrators/convergence.jl")
    @safetestset "DiscreteGradient" include("integrators/discrete_gradient.jl")
    @safetestset "Sparse Jacobian Pattern" include("integrators/sparse_jacobian_pattern.jl")
    @safetestset "ChaconPreconditioner" include("solvers/chacon_preconditioner.jl")
    @safetestset "Metriplectic Splitting and Positivity Solvers" include("integrators/metriplectic_splitting.jl")
end

if "metriplectic" in GROUPS
    @safetestset "MetriplecticMHDPotential" include("models/metriplectic_mhd.jl")
    @safetestset "Metriplectic Dissipation" include("models/metriplectic_dissipation.jl")
    @safetestset "Metriplectic Relaxation Brackets" include("models/metriplectic_relaxation.jl")
end

if "metriplectic2" in GROUPS
    @safetestset "MetriplecticMHDVelocity" include("models/metriplectic_velocity_mhd.jl")
    @safetestset "Metriplectic Clebsch" include("models/metriplectic_clebsch_mhd.jl")
end

if "doctests" in GROUPS
    @safetestset "Doctests" include("quality/doctests.jl")
end
