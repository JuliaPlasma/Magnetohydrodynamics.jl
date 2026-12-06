# Runs all six 2D Ideal Incompressible MHD model examples using primitive-variable
# IdealMHD on a compatible B-spline DeRhamComplex with ImplicitMidpoint and
# IdealMHDPreconditioner + flexible GMRES:
#   1. alfven_wave          -- Travelling nonlinear Alfven wave (32x32, dt=0.1)
#   2. orszag_tang          -- Orszag-Tang vortex (64x64, dt=0.01, T=0.8)
#   3. loop_cone            -- Non-smooth cone magnetic loop advection ([-1,1]x[-0.5,0.5])
#   4. loop_smooth          -- Smooth periodic magnetic loop advection (64x64, dt=0.01, T=1.5)
#   5. current_sheet_sharp  -- Discontinuous double current sheet (32x32, dt=0.1, T=20)
#   6. current_sheet_smooth -- Smooth tanh double current sheet (32x32, dt=0.1, T=50)

@isdefined(parse_example_cli_args) ||
    Base.include(@__MODULE__, joinpath(@__DIR__, "examples_common.jl"))

const IDEAL_MHD_EXAMPLES = (
    "alfven_wave",
    "orszag_tang",
    "loop_cone",
    "loop_smooth",
    "current_sheet_sharp",
    "current_sheet_smooth"
)

function parse_ideal_mhd_args(args::AbstractVector{<:AbstractString})
    return parse_example_cli_args(
        "ideal_mhd_examples", args, IDEAL_MHD_EXAMPLES;
        default_fps = 20, default_frame_stride = 1, default_plot_grid = 96
    )
end

function _build_ideal_mhd_case(name::String, opts)
    if name == "alfven_wave"
        nx = something(opts.nx, 32)
        ny = something(opts.ny, 32)
        p = something(opts.degree, 2)
        dt = something(opts.dt, 0.1)
        nt = something(opts.nt, opts.high_resolution ? 1000 : 200)
        V0 = BSplineBasis(UniformMesh(nx, 0.0 .. 2.0), p, Periodic()) ⊗
             BSplineBasis(UniformMesh(ny, 0.0 .. 2.0), p, Periodic())
        model = IdealMHD(V0)
        u0 = alfven_wave_ideal_mhd(model; B0 = 1.0, amplitude = 1.0, P0 = 0.1)
        return (;
            name, title = "Nonlinear Alfvén Wave (IdealMHD)",
            model, u0, nx, ny, p, dt, nt, frame_stride = max(2, opts.frame_stride)
        )
    elseif name == "orszag_tang"
        nx = something(opts.nx, 64)
        ny = something(opts.ny, 64)
        p = something(opts.degree, 2)
        dt = something(opts.dt, 0.01)
        nt = something(opts.nt, 80)
        V0 = BSplineBasis(UniformMesh(nx, 0.0 .. 2.0 * Float64(pi)), p, Periodic()) ⊗
             BSplineBasis(UniformMesh(ny, 0.0 .. 2.0 * Float64(pi)), p, Periodic())
        model = IdealMHD(V0)
        u0 = orszag_tang_ideal_mhd(model; P0 = 0.1)
        return (;
            name, title = "Orszag–Tang Vortex (IdealMHD)",
            model, u0, nx, ny, p, dt, nt, frame_stride = max(1, opts.frame_stride)
        )
    elseif name == "loop_cone"
        nx = something(opts.nx, opts.high_resolution ? 128 : 64)
        ny = something(opts.ny, opts.high_resolution ? 64 : 32)
        p = something(opts.degree, 2)
        dt = something(opts.dt, 0.01)
        nt = something(opts.nt, opts.high_resolution ? 1000 : 200)
        V0 = BSplineBasis(UniformMesh(nx, -1.0 .. 1.0), p, Periodic()) ⊗
             BSplineBasis(UniformMesh(ny, -0.5 .. 0.5), p, Periodic())
        model = IdealMHD(V0)
        u0 = loop_advection_ideal_mhd(
            model; variant = :cone, A0 = 1e-3, R = 0.3, vx = 2.0, vy = 1.0, P0 = 1.0
        )
        return (;
            name, title = "Loop Advection — Cone (IdealMHD)",
            model, u0, nx, ny, p, dt, nt, frame_stride = max(2, opts.frame_stride)
        )
    elseif name == "loop_smooth"
        nx = something(opts.nx, opts.high_resolution ? 128 : 64)
        ny = something(opts.ny, opts.high_resolution ? 128 : 64)
        p = something(opts.degree, 2)
        dt = something(opts.dt, 0.01)
        nt = something(opts.nt, 150)
        V0 = BSplineBasis(UniformMesh(nx, -1.0 .. 1.0), p, Periodic()) ⊗
             BSplineBasis(UniformMesh(ny, -1.0 .. 1.0), p, Periodic())
        model = IdealMHD(V0)
        u0 = loop_advection_ideal_mhd(
            model; variant = :smooth, A0 = 1e-3, vx = 2.0, vy = 2.0, P0 = 1.0
        )
        return (;
            name, title = "Loop Advection — Smooth (IdealMHD)",
            model, u0, nx, ny, p, dt, nt, frame_stride = max(2, opts.frame_stride)
        )
    elseif name == "current_sheet_sharp"
        nx = something(opts.nx, 32)
        ny = something(opts.ny, 32)
        p = something(opts.degree, 2)
        dt = something(opts.dt, 0.1)
        nt = something(opts.nt, 200)
        V0 = BSplineBasis(UniformMesh(nx, 0.0 .. 2.0), p, Periodic()) ⊗
             BSplineBasis(UniformMesh(ny, 0.0 .. 2.0), p, Periodic())
        model = IdealMHD(V0)
        u0 = current_sheet_ideal_mhd(model; variant = :sharp, V0 = 0.1, P0 = 0.1)
        return (;
            name, title = "Double Current Sheet — Sharp (IdealMHD)",
            model, u0, nx, ny, p, dt, nt, frame_stride = max(2, opts.frame_stride)
        )
    elseif name == "current_sheet_smooth"
        nx = something(opts.nx, 32)
        ny = something(opts.ny, 32)
        p = something(opts.degree, 2)
        dt = something(opts.dt, 0.1)
        nt = something(opts.nt, opts.high_resolution ? 1000 : 500)
        V0 = BSplineBasis(UniformMesh(nx, 0.0 .. 2.0), p, Periodic()) ⊗
             BSplineBasis(UniformMesh(ny, 0.0 .. 2.0), p, Periodic())
        model = IdealMHD(V0)
        u0 = current_sheet_ideal_mhd(
            model; variant = :smooth, V0 = 0.1, beta = 10.0, P0 = 0.1
        )
        return (;
            name, title = "Double Current Sheet — Smooth tanh (IdealMHD)",
            model, u0, nx, ny, p, dt, nt, frame_stride = max(5, opts.frame_stride)
        )
    else
        throw(ArgumentError("ideal_mhd_examples: unknown example $name"))
    end
end

function run_single_ideal_mhd_example(name::String, opts)
    cfg = _build_ideal_mhd_case(name, opts)
    model = cfg.model
    u0 = cfg.u0

    pc = IdealMHDPreconditioner(model)
    ls = make_flexible_gmres(pc)
    cache = init_integrator(
        model, ImplicitMidpoint(), u0, cfg.dt;
        linsolve = ls,
        predictor = LinearExtrapolation(),
        f_abstol = 1e-11,
        max_iterations = 20
    )

    ny_plot = name == "loop_cone" ? max(32, opts.plot_grid ÷ 2) : opts.plot_grid
    ds = DeRhamSampler(model.complex, opts.plot_grid, ny_plot)

    times = Vector{Float64}(undef, cfg.nt + 1)
    energies = Vector{Float64}(undef, cfg.nt + 1)
    ke_vec = Vector{Float64}(undef, cfg.nt + 1)
    me_vec = Vector{Float64}(undef, cfg.nt + 1)
    ch_vec = Vector{Float64}(undef, cfg.nt + 1)
    divb_vec = Vector{Float64}(undef, cfg.nt + 1)
    divv_vec = Vector{Float64}(undef, cfg.nt + 1)
    ap2_vec = Vector{Float64}(undef, cfg.nt + 1)

    frame_times = Float64[]
    f1_frames = Matrix{Float64}[]
    f2_frames = Matrix{Float64}[]
    A_frames = Matrix{Float64}[]
    frame_dE = Float64[]
    frame_divb = Float64[]

    iv0 = invariants(model, u0)
    s0 = sample_derham_state(model, u0, ds)
    times[1] = 0.0
    energies[1] = iv0.energy
    ke_vec[1] = iv0.kinetic_energy
    me_vec[1] = iv0.magnetic_energy
    ch_vec[1] = iv0.cross_helicity
    divb_vec[1] = iv0.div_b_norm
    divv_vec[1] = iv0.div_v_norm
    ap2_vec[1] = iv0.magnetic_potential_l2

    function _extract_pair(st_s)
        if name == "alfven_wave"
            return st_s.By, st_s.Vy
        elseif name in ("loop_cone", "loop_smooth")
            return st_s.A, st_s.Bmag
        elseif name in ("current_sheet_sharp", "current_sheet_smooth")
            return st_s.A, st_s.J
        else
            return st_s.J, st_s.omega
        end
    end

    p1_0, p2_0 = _extract_pair(s0)
    push!(frame_times, 0.0)
    push!(f1_frames, p1_0)
    push!(f2_frames, p2_0)
    push!(A_frames, s0.A)
    push!(frame_dE, 0.0)
    push!(frame_divb, iv0.div_b_norm)

    u = copy(u0)
    total_newton = 0
    total_jvp = 0
    t_start = time()
    for step_idx in 1:cfg.nt
        st = step!(u, cache)
        st.code == SUCCESS ||
            error("ideal_mhd_examples ($name): step $step_idx failed with $(st.code)")
        total_newton += Int(st.iterations)
        total_jvp += Int(jvp_calls(cache.solver))

        k = step_idx + 1
        t_cur = step_idx * cfg.dt
        iv = invariants(model, u)
        times[k] = t_cur
        energies[k] = iv.energy
        ke_vec[k] = iv.kinetic_energy
        me_vec[k] = iv.magnetic_energy
        ch_vec[k] = iv.cross_helicity
        divb_vec[k] = iv.div_b_norm
        divv_vec[k] = iv.div_v_norm
        ap2_vec[k] = iv.magnetic_potential_l2

        if step_idx % cfg.frame_stride == 0 || step_idx == cfg.nt
            sk = sample_derham_state(model, u, ds)
            p1, p2 = _extract_pair(sk)
            push!(frame_times, t_cur)
            push!(f1_frames, p1)
            push!(f2_frames, p2)
            push!(A_frames, sk.A)
            push!(frame_dE, abs(iv.energy - iv0.energy) / max(abs(iv0.energy), 1e-15))
            push!(frame_divb, iv.div_b_norm)
        end
    end
    elapsed = time() - t_start

    drift_E = max_rel_drift_strict(energies)
    drift_CH = max_rel_drift(ch_vec)
    max_divB = maximum(divb_vec)
    max_divV = maximum(divv_vec)
    all(isfinite, u) || error("ideal_mhd_examples ($name): non-finite final state")

    # Archive CSV & HDF5
    csv_path = joinpath(opts.runs_dir, "$(name)_trace.csv")
    save_traces_csv(
        csv_path,
        times,
        [
            "energy" => energies,
            "kinetic_energy" => ke_vec,
            "magnetic_energy" => me_vec,
            "cross_helicity" => ch_vec,
            "div_b_norm" => divb_vec,
            "div_v_norm" => divv_vec,
            "magnetic_potential_l2" => ap2_vec
        ]
    )

    mid_idx = cld(length(f1_frames), 2)
    h5_path = joinpath(opts.runs_dir, "$(name).h5")
    save_diagnostics_h5(
        h5_path,
        times,
        Dict(
            "energy" => energies,
            "kinetic_energy" => ke_vec,
            "magnetic_energy" => me_vec,
            "cross_helicity" => ch_vec,
            "div_b_norm" => divb_vec,
            "div_v_norm" => divv_vec,
            "magnetic_potential_l2" => ap2_vec
        ),
        Dict{String, Any}(
            "example" => name,
            "nx" => cfg.nx,
            "ny" => cfg.ny,
            "degree" => cfg.p,
            "dt" => cfg.dt,
            "nt" => cfg.nt,
            "T_end" => times[end],
            "elapsed_s" => elapsed,
            "drift_E" => drift_E,
            "drift_CH" => drift_CH,
            "max_divB" => max_divB,
            "max_divV" => max_divV
        );
        xs = ds.xs,
        ys = ds.ys,
        snapshots = Dict{String, Array{Float64}}(
            "field1_init" => f1_frames[1],
            "field1_mid" => f1_frames[mid_idx],
            "field1_final" => f1_frames[end],
            "field2_final" => f2_frames[end],
            "A_final" => A_frames[end]
        )
    )

    # Panel labels and colormaps per benchmark
    panel_specs = if name == "alfven_wave"
        NamedTuple[
            (; label = "Bʸ (magnetic field)", frames = f1_frames,
                colormap = :RdBu, symmetric = true, overlay = nothing),
            (; label = "Vʸ (velocity)", frames = f2_frames,
                colormap = :RdBu, symmetric = true, overlay = nothing)
        ]
    elseif name in ("loop_cone", "loop_smooth")
        NamedTuple[
            (; label = "Magnetic Potential A (field lines)", frames = f1_frames,
                colormap = :viridis, symmetric = false, overlay = A_frames),
            (; label = "|B| (magnetic field magnitude)", frames = f2_frames,
                colormap = :inferno, symmetric = false, overlay = A_frames)
        ]
    elseif name in ("current_sheet_sharp", "current_sheet_smooth")
        NamedTuple[
            (; label = "Magnetic Potential A (field lines)", frames = f1_frames,
                colormap = :viridis, symmetric = false, overlay = A_frames),
            (; label = "Current Density J = dB", frames = f2_frames,
                colormap = :RdBu, symmetric = true, overlay = A_frames)
        ]
    else
        NamedTuple[
            (; label = "Current Density J (with A contours)", frames = f1_frames,
                colormap = :RdBu, symmetric = true, overlay = A_frames),
            (; label = "Vorticity ω = dV", frames = f2_frames,
                colormap = :RdBu, symmetric = true, overlay = nothing)
        ]
    end

    # Snapshot PNG
    snap_path = joinpath(opts.results_dir, "$(name)_snapshots.png")
    save_evolution_snapshots(
        snap_path,
        ds.xs,
        ds.ys,
        frame_times,
        panel_specs;
        suptitle = "$(cfg.title) — $(cfg.nx)×$(cfg.ny), p=$(cfg.p), dt=$(cfg.dt)"
    )

    # Invariant PNG
    inv_path = joinpath(opts.results_dir, "$(name)_invariants.png")
    dE_vec = abs.(energies .- energies[1]) ./ max(abs(energies[1]), 1e-15)
    dCH_vec = abs.(ch_vec .- ch_vec[1]) ./ max(abs(ch_vec[1]), 1.0)
    save_invariants_summary_figure(
        inv_path,
        times,
        NamedTuple[
            (;
                title = "Energy & Cross-Helicity Drift",
                ylabel = "Normalized |ΔI(t)|",
                log_abs = true,
                series = [
                    (; label = "Energy E", values = dE_vec),
                    (; label = "Cross helicity", values = dCH_vec)
                ]
            ),
            (;
                title = "Weak Divergence Constraints",
                ylabel = "‖∇·F‖∞ (weak)",
                log_abs = true,
                series = [
                    (; label = "∇·B", values = divb_vec),
                    (; label = "∇·V", values = divv_vec)
                ]
            )
        ];
        suptitle = "$(cfg.title) — Conservation & Divergence-Free Structure"
    )

    # MP4 animation
    mp4_path = nothing
    if opts.animate
        mp4_path = joinpath(opts.results_dir, "$(name).mp4")
        render_fields_animation(
            mp4_path,
            ds.xs,
            ds.ys,
            frame_times,
            panel_specs,
            k -> @sprintf("%s (%dx%d, p=%d)  |  t = %.2f  |  ΔE/E₀ = %.2e  |  ‖∇·B‖ = %.1e",
                cfg.title, cfg.nx, cfg.ny, cfg.p, frame_times[k], frame_dE[k],
                frame_divb[k]);
            fps = opts.fps
        )
    end

    return (;
        name,
        title = cfg.title,
        grid = "$(cfg.nx)x$(cfg.ny) (p=$(cfg.p))",
        dt = cfg.dt,
        nt = cfg.nt,
        T_end = times[end],
        elapsed,
        total_newton,
        total_jvp,
        drift_E,
        drift_CH,
        max_divB,
        max_divV,
        csv_path,
        h5_path,
        snap_path,
        inv_path,
        mp4_path
    )
end

function run_ideal_mhd_examples(opts)
    mkpath(opts.runs_dir)
    mkpath(opts.results_dir)
    results = NamedTuple[]
    for name in opts.selected
        push!(results, run_single_ideal_mhd_example(name, opts))
    end

    md_path = joinpath(opts.results_dir, "ideal_mhd_summary.md")
    open(md_path, "w") do io
        println(io, "# 2D Ideal MHD Examples (`IdealMHD`)\n")
        println(io,
            "| Example | Grid | dt | Steps | T_end | Wall (s) | max ΔE/E₀ | max ΔCH | max ‖∇·B‖ | max ‖∇·V‖ |")
        println(io, "|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|")
        for r in results
            @printf(io,
                "| `%s` | %s | %.4g | %d | %.2f | %.2f | %.2e | %.2e | %.2e | %.2e |\n",
                r.name, r.grid, r.dt, r.nt, r.T_end, r.elapsed,
                r.drift_E, r.drift_CH, r.max_divB, r.max_divV)
        end
    end
    return (; results, md_path)
end

if !@isdefined(_IN_RUN_ALL_EXAMPLES)
    function main(args::AbstractVector{<:AbstractString} = ARGS)
        opts = parse_ideal_mhd_args(args)
        out = run_ideal_mhd_examples(opts)
        println("IdealMHD examples completed:")
        for r in out.results
            @printf("  %-22s %-14s T=%5.2f  time=%5.1fs  dE=%.2e  divB=%.2e\n",
                r.name, r.grid, r.T_end, r.elapsed, r.drift_E, r.max_divB)
        end
        return out
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
