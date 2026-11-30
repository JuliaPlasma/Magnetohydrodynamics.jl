using Documenter
using Magnetohydrodynamics

DocMeta.setdocmeta!(
    Magnetohydrodynamics, :DocTestSetup, :(using Magnetohydrodynamics); recursive = true)

makedocs(;
    modules = [Magnetohydrodynamics],
    authors = "Michael Kraus",
    repo = Remotes.GitHub("JuliaPlasma", "Magnetohydrodynamics.jl"),
    sitename = "Magnetohydrodynamics.jl",
    format = Documenter.HTML(;
        prettyurls = get(ENV, "CI", "false") == "true",
        canonical = "https://JuliaPlasma.github.io/Magnetohydrodynamics.jl",
        edit_link = "main",
        assets = String[]
    ),
    pages = [
        "Home" => "index.md"
    ]
)

deploydocs(;
    repo = "github.com/JuliaPlasma/Magnetohydrodynamics.jl",
    devbranch = "main"
)
