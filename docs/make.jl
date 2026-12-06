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
        "Manual" => [
            "Reduced MHD" => "manual/rmhd.md",
            "SNO-MHD" => "manual/sno_mhd.md"
        ],
        "Library" => [
            "API Reference" => "library/api.md"
        ]
    ]
)

deploydocs(;
    repo = "github.com/JuliaPlasma/Magnetohydrodynamics.jl",
    devbranch = "main"
)
