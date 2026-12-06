# Runs both 2D Inertial Incompressible MHD model examples using primitive-variable
# InertialMHD on a compatible B-spline DeRhamComplex with ImplicitMidpoint and
# InertialMHDPreconditioner + flexible GMRES:
#   1. current_sheet_ideal   -- Ideal current sheet (d_e = 0, no spurious reconnection)
#   2. magnetic_reconnection -- Collisionless magnetic reconnection (d_e = 0.2)

@isdefined(parse_example_cli_args) ||
    Base.include(@__MODULE__, joinpath(@__DIR__, "examples_common.jl"))

const INERTIAL_MHD_EXAMPLES = ("current_sheet_ideal", "magnetic_reconnection")

function parse_inertial_mhd_args(args::AbstractVector{<:AbstractString})
    return parse_example_cli_args(
        "inertial_mhd_examples", args, INERTIAL_MHD_EXAMPLES;
        default_fps = 20, default_frame_stride = 1, default_plot_grid = 96
    )
end

function _build_inertial_mhd_case(name::String, opts)
    if name == "current_sheet_ideal"
        nx = something(opts.nx, opts.high_resolution ? 128 : 48)
        ny = something(opts.ny, opts.high_resolution ? 64 : 32)
        p = something(opts.degree, 2)
        dt = something(opts.dt, opts.high_resolution ? 0.1 : 0.25)
        nt = something(opts.nt, opts.high_resolution ? 1000 : 200)
        V0 = BSplineBasis(UniformMesh(nx, -Float64(pi) .. Float64(pi)), p, Periodic()) ⊗
             BSplineBasis(UniformMesh(ny, -Float64(pi) .. Float64(pi)), p, Periodic())
        model = InertialMHD(V0; de = 0.0)
        u0 = reconnection_inertial_mhd(
            model; A0 = 1.29, phi0 = 1e-3, nfourier = 22, P0 = 1.0)
        return (;
            name, title = "Ideal Current Sheet (InertialMHD, d_e=0)",
            model, u0, nx, ny, p, dt, nt, de = 0.0, frame_stride = max(2, opts.frame_stride)
        )
    elseif name == "magnetic_reconnection"
        nx = something(opts.nx, opts.high_resolution ? 128 : 48)
        ny = something(opts.ny, opts.high_resolution ? 64 : 32)
        p = something(opts.degree, 2)
        dt = something(opts.dt, opts.high_resolution ? 0.05 : 0.2)
        nt = something(opts.nt, opts.high_resolution ? 640 : 160)
        V0 = BSplineBasis(UniformMesh(nx, -Float64(pi) .. Float64(pi)), p, Periodic()) ⊗
             BSplineBasis(UniformMesh(ny, -Float64(pi) .. Float64(pi)), p, Periodic())
        model = InertialMHD(V0; de = 0.2)
        u0 = reconnection_inertial_mhd(
            model; A0 = 1.29, phi0 = 1e-3, nfourier = 22, P0 = 1.0)
        return (;
            name, title = "Collisionless Reconnection (InertialMHD, d_e=0.2)",
            model, u0, nx, ny, p, dt, nt, de = 0.2, frame_stride = max(1, opts.frame_stride)
        )
    else
        throw(ArgumentError("inertial_mhd_examples: unknown example $name"))
    end
end

function run_single_inertial_mhd_example(name::String, opts)
    cfg = _build_inertial_mhd_case(name, opts)
    model = cfg.model
    u0 = cfg.u0

    pc = InertialMHDPreconditioner(model)
    ls = make_flexible_gmres(pc)
    cache = init_integrator(
        model, ImplicitMidpoint(), u0, cfg.dt;
        linsolve = ls,
        predictor = LinearExtrapolation(),
        f_abstol = 1e-11,
        max_iterations = 20
    )

    ds = DeRhamSampler(model.complex, opts.plot_grid, opts.plot_grid)

    times = Vector{Float64}(undef, cfg.nt + 1)
    energies = Vector{Float64}(undef, cfg.nt + 1)
    ke_vec = Vector{Float64}(undef, cfg.nt + 1)
    me_vec = Vector{Float64}(undef, cfg.nt + 1)
    ie_vec = Vector{Float64}(undef, cfg.nt + 1)
    ch_vec = Vector{Float64}(undef, cfg.nt + 1)
    divb_vec = Vector{Float64}(undef, cfg.nt + 1)
    divbbar_vec = Vector{Float64}(undef, cfg.nt + 1)
    divv_vec = Vector{Float64}(undef, cfg.nt + 1)

    frame_times = Float64[]
    Abar_frames = Matrix{Float64}[]
    J_frames = Matrix{Float64}[]
    omega_frames = Matrix{Float64}[]
    frame_dE = Float64[]
    frame_divb = Float64[]

    iv0 = invariants(model, u0)
    s0 = sample_derham_state(model, u0, ds)
    times[1] = 0.0
    energies[1] = iv0.energy
    ke_vec[1] = iv0.kinetic_energy
    me_vec[1] = iv0.magnetic_energy
    ie_vec[1] = iv0.inertial_energy
    ch_vec[1] = iv0.cross_helicity
    divb_vec[1] = iv0.div_b_norm
    divbbar_vec[1] = iv0.div_bbar_norm
    divv_vec[1] = iv0.div_v_norm

    push!(frame_times, 0.0)
    push!(Abar_frames, s0.A_bar)
    push!(J_frames, s0.J)
    push!(omega_frames, s0.omega)
    push!(frame_dE, 0.0)
    push!(frame_divb, max(iv0.div_b_norm, iv0.div_bbar_norm))

    u = copy(u0)
    total_newton = 0
    total_jvp = 0
    t_start = time()
    for step_idx in 1:cfg.nt
        st = step!(u, cache)
        st.code == SUCCESS ||
            error("inertial_mhd_examples ($name): step $step_idx failed with $(st.code)")
        total_newton += Int(st.iterations)
        total_jvp += Int(jvp_calls(cache.solver))

        k = step_idx + 1
        t_cur = step_idx * cfg.dt
        iv = invariants(model, u)
        times[k] = t_cur
        energies[k] = iv.energy
        ke_vec[k] = iv.kinetic_energy
        me_vec[k] = iv.magnetic_energy
        ie_vec[k] = iv.inertial_energy
        ch_vec[k] = iv.cross_helicity
        divb_vec[k] = iv.div_b_norm
        divbbar_vec[k] = iv.div_bbar_norm
        divv_vec[k] = iv.div_v_norm

        if step_idx % cfg.frame_stride == 0 || step_idx == cfg.nt
            sk = sample_derham_state(model, u, ds)
            push!(frame_times, t_cur)
            push!(Abar_frames, sk.A_bar)
            push!(J_frames, sk.J)
            push!(omega_frames, sk.omega)
            push!(frame_dE, abs(iv.energy - iv0.energy) / max(abs(iv0.energy), 1e-15))
            push!(frame_divb, max(iv.div_b_norm, iv.div_bbar_norm))
        end
    end
    elapsed = time() - t_start

    drift_E = max_rel_drift_strict(energies)
    drift_CH = max_rel_drift(ch_vec)
    max_divB = maximum(divb_vec)
    max_divBbar = maximum(divbbar_vec)
    all(isfinite, u) || error("inertial_mhd_examples ($name): non-finite final state")

    gamma_ek = NaN
    if name == "magnetic_reconnection"
        fit_idx = findall(t -> 12.0 <= t <= 22.0, times)
        if length(fit_idx) >= 3 && all(x -> x > 0, ke_vec[fit_idx])
            gamma_ek = ols_slope(times[fit_idx], 0.5 .* log.(ke_vec[fit_idx]))
        end
    end

    # Archive CSV & HDF5
    csv_path = joinpath(opts.runs_dir, "$(name)_trace.csv")
    save_traces_csv(
        csv_path,
        times,
        [
            "energy" => energies,
            "kinetic_energy" => ke_vec,
            "magnetic_energy" => me_vec,
            "inertial_energy" => ie_vec,
            "cross_helicity" => ch_vec,
            "div_b_norm" => divb_vec,
            "div_bbar_norm" => divbbar_vec,
            "div_v_norm" => divv_vec
        ]
    )

    mid_idx = cld(length(J_frames), 2)
    h5_path = joinpath(opts.runs_dir, "$(name).h5")
    save_diagnostics_h5(
        h5_path,
        times,
        Dict(
            "energy" => energies,
            "kinetic_energy" => ke_vec,
            "magnetic_energy" => me_vec,
            "inertial_energy" => ie_vec,
            "cross_helicity" => ch_vec,
            "div_b_norm" => divb_vec,
            "div_bbar_norm" => divbbar_vec
        ),
        Dict{String, Any}(
            "example" => name,
            "nx" => cfg.nx,
            "ny" => cfg.ny,
            "degree" => cfg.p,
            "dt" => cfg.dt,
            "nt" => cfg.nt,
            "de" => cfg.de,
            "T_end" => times[end],
            "elapsed_s" => elapsed,
            "drift_E" => drift_E,
            "drift_CH" => drift_CH,
            "max_divB" => max_divB,
            "max_divBbar" => max_divBbar
        );
        xs = ds.xs,
        ys = ds.ys,
        snapshots = Dict{String, Array{Float64}}(
            "Abar_init" => Abar_frames[1],
            "Abar_mid" => Abar_frames[mid_idx],
            "Abar_final" => Abar_frames[end],
            "J_final" => J_frames[end],
            "omega_final" => omega_frames[end]
        )
    )

    # Snapshot PNG
    snap_path = joinpath(opts.results_dir, "$(name)_snapshots.png")
    save_evolution_snapshots(
        snap_path,
        ds.xs,
        ds.ys,
        frame_times,
        NamedTuple[
            (; label = "Generalized Potential Ā (field lines)", frames = Abar_frames,
                colormap = :viridis, symmetric = false, overlay = Abar_frames),
            (; label = "Current Density J = dB", frames = J_frames,
                colormap = :RdBu, symmetric = true, overlay = Abar_frames)
        ];
        suptitle = "$(cfg.title) — $(cfg.nx)×$(cfg.ny), p=$(cfg.p), dt=$(cfg.dt)"
    )

    # Invariants PNG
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
                    (; label = "Total Ē", values = dE_vec),
                    (; label = "Cross helicity", values = dCH_vec)
                ]
            ),
            (;
                title = "Weak Divergence Constraints",
                ylabel = "‖∇·F‖∞ (weak)",
                log_abs = true,
                series = [
                    (; label = "∇·B", values = divb_vec),
                    (; label = "∇·B̄", values = divbbar_vec),
                    (; label = "∇·V", values = divv_vec)
                ]
            )
        ];
        suptitle = "$(cfg.title) — Conservation & Divergence Constraints"
    )

    growth_path = nothing
    if name == "magnetic_reconnection"
        growth_path = joinpath(opts.results_dir, "$(name)_growth.png")
        save(growth_path, plot_reconnection_growth(times, ke_vec; is_energy = true, ylabel = "E_k(t)"))
    end

    # MP4 animation
    mp4_path = nothing
    if opts.animate
        mp4_path = joinpath(opts.results_dir, "$(name).mp4")
        render_fields_animation(
            mp4_path,
            ds.xs,
            ds.ys,
            frame_times,
            NamedTuple[
                (; label = "Generalized Potential Ā", frames = Abar_frames,
                    colormap = :viridis, symmetric = false, overlay = Abar_frames),
                (; label = "Current Density J = dB", frames = J_frames,
                    colormap = :RdBu, symmetric = true, overlay = Abar_frames),
                (; label = "Vorticity ω = dV", frames = omega_frames,
                    colormap = :RdBu, symmetric = true, overlay = nothing)
            ],
            k -> @sprintf("%s (%dx%d, p=%d)  |  t = %.2f  |  ΔĒ/Ē₀ = %.2e  |  ‖∇·B‖ = %.1e",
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
        max_divBbar,
        gamma_ek,
        csv_path,
        h5_path,
        snap_path,
        inv_path,
        growth_path,
        mp4_path
    )
end

function run_inertial_mhd_examples(opts)
    mkpath(opts.runs_dir)
    mkpath(opts.results_dir)
    results = NamedTuple[]
    for name in opts.selected
        push!(results, run_single_inertial_mhd_example(name, opts))
    end

    md_path = joinpath(opts.results_dir, "inertial_mhd_summary.md")
    open(md_path, "w") do io
        println(io, "# 2D Inertial MHD Examples (`InertialMHD`)\n")
        println(io,
            "| Example | Grid | dt | Steps | T_end | Wall (s) | max ΔĒ/Ē₀ | max ΔCH | max ‖∇·B‖ | max ‖∇·B̄‖ | Notes |")
        println(io, "|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|")
        for r in results
            note = isfinite(r.gamma_ek) ? @sprintf("γ_Ek=%.4f", r.gamma_ek) : "d_e=0 ideal"
            @printf(io,
                "| `%s` | %s | %.4g | %d | %.2f | %.2f | %.2e | %.2e | %.2e | %.2e | %s |\n",
                r.name, r.grid, r.dt, r.nt, r.T_end, r.elapsed,
                r.drift_E, r.drift_CH, r.max_divB, r.max_divBbar, note)
        end
    end
    return (; results, md_path)
end

if !@isdefined(_IN_RUN_ALL_EXAMPLES)
    function main(args::AbstractVector{<:AbstractString} = ARGS)
        opts = parse_inertial_mhd_args(args)
        out = run_inertial_mhd_examples(opts)
        println("InertialMHD examples completed:")
        for r in out.results
            @printf("  %-24s %-14s T=%5.2f  time=%5.1fs  dE=%.2e  divB=%.2e\n",
                r.name, r.grid, r.T_end, r.elapsed, r.drift_E, r.max_divB)
        end
        return out
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
