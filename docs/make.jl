using Documenter
using Magnetohydrodynamics

include(joinpath(@__DIR__, "doctestsetup.jl"))

makedocs(;
    modules = [Magnetohydrodynamics],
    authors = "Michael Kraus",
    repo = Remotes.GitHub("JuliaPlasma", "Magnetohydrodynamics.jl"),
    sitename = "Magnetohydrodynamics.jl",
    doctest = true,
    checkdocs = :all,
    warnonly = false,
    format = Documenter.HTML(;
        prettyurls = get(ENV, "CI", "false") == "true",
        canonical = "https://JuliaPlasma.github.io/Magnetohydrodynamics.jl",
        edit_link = "main",
        assets = String[]
    ),
    pages = [
        "Home" => "index.md",
        "Mathematical Formulation" => [
            "Field Spaces & Brackets" => "theory/field_spaces_and_brackets.md",
            "Reduced MHD" => "theory/reduced_mhd.md",
            "Ideal & Inertial MHD" => "theory/incompressible_mhd.md",
            "Toroidal MHD" => "theory/toroidal_mhd.md",
            "Metriplectic Reduced MHD" => "theory/metriplectic_mhd.md",
            "Integrators & Solvers" => "theory/integrators_and_solvers.md"
        ],
        "Manual" => [
            "Getting Started" => "manual/getting_started.md",
            "Reduced MHD" => "manual/rmhd.md",
            "Ideal & Inertial MHD" => "manual/incompressible_mhd.md",
            "Toroidal MHD" => "manual/toroidal_mhd.md",
            "Metriplectic Reduced MHD" => "manual/metriplectic_mhd.md",
            "Benchmarks, I/O & Plotting" => "manual/benchmarks_io_plotting.md"
        ],
        "Library" => [
            "Field Spaces & Brackets" => "library/fields.md",
            "Models & Dissipation" => "library/models.md",
            "Integrators & Solvers" => "library/integrators_solvers.md",
            "Benchmarks, I/O & Plotting" => "library/benchmarks_io.md"
        ],
        "References" => "references.md"
    ]
)

deploydocs(;
    repo = "github.com/JuliaPlasma/Magnetohydrodynamics.jl",
    devbranch = "main"
)
