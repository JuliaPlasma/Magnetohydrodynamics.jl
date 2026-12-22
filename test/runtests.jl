using ParallelTestRunner
using Magnetohydrodynamics

const TESTS = [
    "core" => [
        "FieldSpace and MultiFieldSpace" => "fields/field_space.jl",
        "CyclicBracket and RawBracket" => "fields/bracket.jl",
        "Benchmark Problems" => "problems/benchmarks.jl"
    ],
    "quality" => [
        "Aqua" => "quality/aqua.jl",
        "ExplicitImports" => "quality/explicit_imports.jl",
        "JET" => "quality/jet.jl",
        "Diagnostic Plotting and CairoMakie Extension" => "plots.jl"
    ],
    "rmhd" => [
        "ReducedMHD" => "models/rmhd.jl",
        "HDF5 Checkpoint I/O" => "io.jl"
    ],
    "slow" => [
        "DoubleBracketDissipation" => "models/double_bracket.jl",
        "IdealMHD" => "models/ideal_mhd.jl",
        "InertialMHD" => "models/inertial_mhd.jl",
        "ToroidalMHDPotential" => "models/toroidal_mhd.jl",
        "ToroidalMHDDissipation" => "models/toroidal_dissipation.jl"
    ],
    "integrators" => [
        "RMHD Conservation" => "integrators/rmhd_conservation.jl",
        "Integrator Convergence" => "integrators/convergence.jl",
        "DiscreteGradient" => "integrators/discrete_gradient.jl",
        "Sparse Jacobian Pattern" => "integrators/sparse_jacobian_pattern.jl",
        "ChaconPreconditioner" => "solvers/chacon_preconditioner.jl",
        "Metriplectic Splitting and Positivity Solvers" => "integrators/metriplectic_splitting.jl",
        "Metriplectic Strang and Extreme Scales" => "integrators/metriplectic_splitting_strang.jl"
    ],
    "metriplectic" => [
        "MetriplecticMHDPotential" => "models/metriplectic_mhd.jl",
        "Metriplectic Dissipation" => "models/metriplectic_dissipation.jl",
        "Metriplectic Relaxation Brackets" => "models/metriplectic_relaxation.jl",
        "Metriplectic Convex Dissipation" => "models/metriplectic_convex_dissipation.jl"
    ],
    "metriplectic2" => [
        "MetriplecticMHDVelocity" => "models/metriplectic_velocity_mhd.jl",
        "Metriplectic Clebsch" => "models/metriplectic_clebsch_mhd.jl",
        "Metriplectic Clebsch Convergence" => "models/metriplectic_clebsch_convergence.jl",
        "Metriplectic Clebsch JVP and Guards" => "models/metriplectic_clebsch_jvp_guards.jl"
    ],
    "doctests" => [
        "Doctests" => "quality/doctests.jl"
    ]
]

const SELECTED = filter(!startswith("--"), ARGS)
const GROUPS = isempty(SELECTED) ?
               ["core", "quality", "rmhd", "slow", "integrators", "metriplectic",
    "metriplectic2"] : SELECTED
const UNKNOWN = setdiff(SELECTED, first.(TESTS))
isempty(UNKNOWN) ||
    error("no test group ", join(UNKNOWN, ", "), " in runtests.jl; its groups are ", join(first.(TESTS), ", "))

runtests(Magnetohydrodynamics, filter(startswith("--"), ARGS);
    testsuite = Dict(label => :(include($(joinpath(@__DIR__, path))))
    for (group, files) in TESTS if group in GROUPS for (label, path) in files),
    serial = [label for (group, files) in TESTS if group in ("metal", "cuda")
              for (label, _) in files],
    serial_position = :after,
    retries = 0,
    exeflags = ["--threads=$(Threads.nthreads())"],
    max_default_jobs = max(1, Sys.CPU_THREADS ÷ Threads.nthreads()))
