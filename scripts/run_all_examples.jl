# Master runner for all Magnetohydrodynamics.jl model example suites:
#   - reduced_mhd     (ReducedMHD: 3 hydrodynamic vorticity + 5 magnetic RMHD benchmarks)
#   - ideal_mhd       (IdealMHD: 6 primitive-variable 2D ideal MHD benchmarks)
#   - inertial_mhd    (InertialMHD: 2 primitive-variable 2D inertial MHD benchmarks)
#   - toroidal_mhd     (ToroidalMHDPotential / ToroidalMHDClebsch: 4 axisymmetric toroidal blob benchmarks)
#   - metriplectic_mhd (MetriplecticMHDPotential / MetriplecticMHDAugmentedClebsch: 6 metriplectic blob benchmarks)
#
# Writes per-model simulation archives to <runs-dir>/<model>/ and diagnostic PNGs,
# MP4 animations, and summary reports to <results-dir>/<model>/, plus a master table
# at <results-dir>/all_examples_summary.md.

using Printf

const _IN_RUN_ALL_EXAMPLES = true
Base.include(@__MODULE__, joinpath(@__DIR__, "reduced_mhd_examples.jl"))
Base.include(@__MODULE__, joinpath(@__DIR__, "ideal_mhd_examples.jl"))
Base.include(@__MODULE__, joinpath(@__DIR__, "inertial_mhd_examples.jl"))
Base.include(@__MODULE__, joinpath(@__DIR__, "toroidal_mhd_examples.jl"))
Base.include(@__MODULE__, joinpath(@__DIR__, "metriplectic_mhd_examples.jl"))

const ALL_MODEL_GROUPS = (
    "reduced_mhd", "ideal_mhd", "inertial_mhd", "toroidal_mhd", "metriplectic_mhd"
)

function parse_all_examples_args(args::AbstractVector{<:AbstractString})
    runs_dir = joinpath(pwd(), "runs")
    results_dir = joinpath(pwd(), "results")
    models = collect(ALL_MODEL_GROUPS)
    animate = true
    high_resolution = false
    fps = 20
    nt = nothing

    value_flags = ("--runs-dir", "--results-dir", "--models", "--fps", "--nt")
    bool_flags = ("--animate", "--no-animate", "--high-resolution")

    i = 1
    while i <= length(args)
        raw = String(args[i])
        if raw in bool_flags
            if raw == "--animate"
                animate = true
            elseif raw == "--no-animate"
                animate = false
            elseif raw == "--high-resolution"
                high_resolution = true
            end
            i += 1
            continue
        end

        if occursin('=', raw)
            flag_sub, val_sub = split(raw, '='; limit = 2)
            flag = String(flag_sub)
            val = String(val_sub)
            flag in value_flags ||
                throw(ArgumentError("run_all_examples: unknown argument $(repr(raw))"))
            isempty(val) &&
                throw(ArgumentError("run_all_examples: empty value for $flag"))
            i += 1
        elseif raw in value_flags
            flag = raw
            i < length(args) ||
                throw(ArgumentError("run_all_examples: missing value for $flag"))
            val = String(args[i + 1])
            isempty(val) &&
                throw(ArgumentError("run_all_examples: empty value for $flag"))
            i += 2
        else
            throw(ArgumentError("run_all_examples: unknown argument $(repr(raw))"))
        end

        if flag == "--runs-dir"
            runs_dir = val
        elseif flag == "--results-dir"
            results_dir = val
        elseif flag == "--models"
            if val == "all"
                models = collect(ALL_MODEL_GROUPS)
            else
                models = [String(strip(s)) for s in split(val, ',') if !isempty(strip(s))]
                isempty(models) && throw(ArgumentError(
                    "run_all_examples: empty --models list; expected \"all\" or subset of $ALL_MODEL_GROUPS"
                ))
                for m in models
                    m in ALL_MODEL_GROUPS || throw(ArgumentError(
                        "run_all_examples: unknown model $(repr(m)); expected one of $ALL_MODEL_GROUPS"
                    ))
                end
            end
        elseif flag == "--fps"
            fps = parse(Int, val)
        elseif flag == "--nt"
            nt = parse(Int, val)
        end
    end

    fps >= 1 || throw(ArgumentError("run_all_examples: --fps must be >= 1, got $fps"))
    if nt !== nothing && nt < 2
        throw(ArgumentError("run_all_examples: --nt must be >= 2, got $nt"))
    end
    return (; runs_dir, results_dir, models, animate, high_resolution, fps, nt)
end

function run_all_examples(opts)
    mkpath(opts.runs_dir)
    mkpath(opts.results_dir)

    base_flags = String[opts.animate ? "--animate" : "--no-animate", "--fps", string(opts.fps)]
    if opts.high_resolution
        push!(base_flags, "--high-resolution")
    end
    if opts.nt !== nothing
        push!(base_flags, "--nt", string(opts.nt))
    end

    all_rows = NamedTuple[]
    for model_group in opts.models
        m_runs = joinpath(opts.runs_dir, model_group)
        m_results = joinpath(opts.results_dir, model_group)
        m_args = vcat(base_flags, ["--runs-dir", m_runs, "--results-dir", m_results])

        out = if model_group == "reduced_mhd"
            run_reduced_mhd_examples(parse_reduced_mhd_args(m_args))
        elseif model_group == "ideal_mhd"
            run_ideal_mhd_examples(parse_ideal_mhd_args(m_args))
        elseif model_group == "inertial_mhd"
            run_inertial_mhd_examples(parse_inertial_mhd_args(m_args))
        elseif model_group == "toroidal_mhd"
            run_toroidal_mhd_examples(parse_toroidal_mhd_args(m_args))
        elseif model_group == "metriplectic_mhd"
            run_metriplectic_mhd_examples(parse_metriplectic_mhd_args(m_args))
        end

        for r in out.results
            push!(all_rows, (; model = model_group, result = r))
        end
    end

    summary_md = joinpath(opts.results_dir, "all_examples_summary.md")
    open(summary_md, "w") do io
        println(io, "# Master Summary — MHD Model Examples\n")
        println(io, "| Model | Example | Grid | dt | Steps | T_end | Wall (s) | ΔE/E₀ | Animation |")
        println(io, "|:--|:--|:--|:--|:--|:--|:--|:--|:--|")
        for row in all_rows
            r = row.result
            anim_str = r.mp4_path === nothing ? "—" : "`$(basename(r.mp4_path))`"
            @printf(io,
                "| `%s` | `%s` | %s | %.4g | %d | %.2f | %.2f | %.2e | %s |\n",
                row.model, r.name, r.grid, r.dt, r.nt, r.T_end, r.elapsed, r.drift_E,
                anim_str)
        end
    end

    return (; rows = all_rows, summary_md = summary_md)
end

function main(args::AbstractVector{<:AbstractString} = ARGS)
    opts = parse_all_examples_args(args)
    out = run_all_examples(opts)
    println("All selected model examples completed ($(length(out.rows)) runs).")
    println("Master summary: ", out.summary_md)
    return out
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
