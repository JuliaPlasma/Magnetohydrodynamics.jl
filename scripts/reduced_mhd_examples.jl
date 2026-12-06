# Runs all eight 2D ReducedMHD model examples with ImplicitMidpoint and
# ChaconPreconditioner + flexible GMRES:
#   1. lamb_dipole                -- Lamb-Chaplygin dipole (psi = 0 hydrodynamic limit)
#   2. gaussian_vortex            -- Nonsymmetric Gaussian vortex spiral (psi = 0 limit)
#   3. vortex_sheet               -- Kelvin-Helmholtz double shear-layer rollup (psi = 0 limit)
#   4. orszag_tang                -- Ideal Orszag-Tang vortex (d_e = 0)
#   5. current_sheet              -- Ideal Harris current sheet (d_e = 0)
#   6. collisionless_reconnection -- Collisionless tearing mode (d_e = 0.2)
#   7. island_coalescence         -- Magnetic island coalescence (d_e = 0.05)
#   8. double_bracket             -- Orszag-Tang with DoubleBracketDissipation (nu = 0.002)

@isdefined(parse_example_cli_args) ||
    Base.include(@__MODULE__, joinpath(@__DIR__, "examples_common.jl"))

const REDUCED_MHD_EXAMPLES = (
    "lamb_dipole",
    "gaussian_vortex",
    "vortex_sheet",
    "orszag_tang",
    "current_sheet",
    "collisionless_reconnection",
    "island_coalescence",
    "double_bracket"
)

function parse_reduced_mhd_args(args::AbstractVector{<:AbstractString})
    return parse_example_cli_args(
        "reduced_mhd_examples", args, REDUCED_MHD_EXAMPLES;
        default_fps = 20, default_frame_stride = 1, default_plot_grid = 96
    )
end

function _enstrophy(model::ReducedMHD{Float64}, u::AbstractVector{Float64})
    lay = layout(model)
    omega = field_view(u, lay, :omega)
    m_omega = model.M1 * omega * model.M2T
    return 0.5 * dot(omega, m_omega)
end

function _build_reduced_mhd_case(name::String, opts)
    if name == "lamb_dipole"
        nx = something(opts.nx, opts.high_resolution ? 128 : 48)
        ny = something(opts.ny, opts.high_resolution ? 128 : 48)
        p = something(opts.degree, 3)
        dt = something(opts.dt, opts.high_resolution ? 0.005 : 0.02)
        nt = something(opts.nt, opts.high_resolution ? 2000 : 200)
        B = BSplineBasis(UniformMesh(nx, -1.0 .. 1.0), p, Periodic()) ⊗
            BSplineBasis(UniformMesh(ny, -1.0 .. 1.0), p, Periodic())
        model = ReducedMHD(FieldSpace(B); de = 0.0, formulation = :reduced)
        u0 = lamb_dipole(model; R = 0.2, U = 1.0, x0 = 0.0, y0 = 0.0)
        return (;
            name, title = "Lamb–Chaplygin Dipole (ReducedMHD)",
            model, u0, nx, ny, p, dt, nt, de = 0.0, nu = 0.0,
            frame_stride = max(2, opts.frame_stride),
            hydrodynamic = true, dissipative = false
        )
    elseif name == "gaussian_vortex"
        nx = something(opts.nx, opts.high_resolution ? 128 : 48)
        ny = something(opts.ny, opts.high_resolution ? 128 : 48)
        p = something(opts.degree, 3)
        dt = something(opts.dt, opts.high_resolution ? 0.01 : 0.025)
        nt = something(opts.nt, opts.high_resolution ? 1000 : 240)
        B = BSplineBasis(UniformMesh(nx, -1.0 .. 1.0), p, Periodic()) ⊗
            BSplineBasis(UniformMesh(ny, -1.0 .. 1.0), p, Periodic())
        space = FieldSpace(B)
        model = ReducedMHD(space; de = 0.0, formulation = :reduced)
        sx, sy = 0.1, 0.2
        pref = inv(2.0 * Float64(pi) * sx * sy)
        omega_fn(x, y) = pref * exp(-0.5 * ((x / sx)^2 + (y / sy)^2))
        omega_hat = project_l2(space, omega_fn)
        u0 = zeros(Float64, state_length(model))
        copyto!(field_view(u0, layout(model), :omega), omega_hat)
        return (;
            name, title = "Nonsymmetric Gaussian Vortex (ReducedMHD)",
            model, u0, nx, ny, p, dt, nt, de = 0.0, nu = 0.0,
            frame_stride = max(2, opts.frame_stride),
            hydrodynamic = true, dissipative = false
        )
    elseif name == "vortex_sheet"
        nx = something(opts.nx, opts.high_resolution ? 128 : 48)
        ny = something(opts.ny, opts.high_resolution ? 128 : 48)
        p = something(opts.degree, 3)
        dt = something(opts.dt, opts.high_resolution ? 0.002 : 0.01)
        nt = something(opts.nt, opts.high_resolution ? 1000 : 200)
        B = BSplineBasis(UniformMesh(nx, 0.0 .. 1.0), p, Periodic()) ⊗
            BSplineBasis(UniformMesh(ny, 0.0 .. 1.0), p, Periodic())
        space = FieldSpace(B)
        model = ReducedMHD(space; de = 0.0, formulation = :reduced)
        rho = 30.0
        omega_fn = (x, y) -> begin
            pert = 0.1 * Float64(pi) * cos(2.0 * Float64(pi) * x)
            if y <= 0.5
                return pert - rho / cosh(rho * (y - 0.25))^2
            else
                return pert + rho / cosh(rho * (0.75 - y))^2
            end
        end
        omega_hat = project_l2(space, omega_fn)
        u0 = zeros(Float64, state_length(model))
        copyto!(field_view(u0, layout(model), :omega), omega_hat)
        return (;
            name, title = "Vortex Sheet Rollup (ReducedMHD)",
            model, u0, nx, ny, p, dt, nt, de = 0.0, nu = 0.0,
            frame_stride = max(2, opts.frame_stride),
            hydrodynamic = true, dissipative = false
        )
    elseif name == "orszag_tang"
        nx = something(opts.nx, 64)
        ny = something(opts.ny, 64)
        p = something(opts.degree, 2)
        dt = something(opts.dt, 0.01)
        nt = something(opts.nt, 100)
        B = BSplineBasis(UniformMesh(nx, 0.0 .. 2.0 * Float64(pi)), p, Periodic()) ⊗
            BSplineBasis(UniformMesh(ny, 0.0 .. 2.0 * Float64(pi)), p, Periodic())
        model = ReducedMHD(FieldSpace(B); de = 0.0, formulation = :reduced)
        u0 = orszag_tang(model)
        return (;
            name, title = "Orszag–Tang Vortex (ReducedMHD)",
            model, u0, nx, ny, p, dt, nt, de = 0.0, nu = 0.0,
            frame_stride = max(1, opts.frame_stride),
            hydrodynamic = false, dissipative = false
        )
    elseif name == "current_sheet"
        nx = something(opts.nx, opts.high_resolution ? 128 : 48)
        ny = something(opts.ny, opts.high_resolution ? 64 : 32)
        p = something(opts.degree, 3)
        dt = something(opts.dt, opts.high_resolution ? 0.1 : 0.25)
        nt = something(opts.nt, opts.high_resolution ? 1000 : 200)
        B = BSplineBasis(UniformMesh(nx, -Float64(pi) .. Float64(pi)), p, Periodic()) ⊗
            BSplineBasis(UniformMesh(ny, -Float64(pi) .. Float64(pi)), p, Periodic())
        model = ReducedMHD(FieldSpace(B); de = 0.0, formulation = :reduced)
        u0 = current_sheet(model; psi0 = 1.29, phi0 = 1e-3, nfourier = 22)
        return (;
            name, title = "Ideal Current Sheet (ReducedMHD)",
            model, u0, nx, ny, p, dt, nt, de = 0.0, nu = 0.0,
            frame_stride = max(2, opts.frame_stride),
            hydrodynamic = false, dissipative = false
        )
    elseif name == "collisionless_reconnection"
        nx = something(opts.nx, opts.high_resolution ? 128 : 48)
        ny = something(opts.ny, opts.high_resolution ? 64 : 32)
        p = something(opts.degree, 3)
        dt = something(opts.dt, opts.high_resolution ? 0.05 : 0.2)
        nt = something(opts.nt, opts.high_resolution ? 640 : 160)
        B = BSplineBasis(UniformMesh(nx, -Float64(pi) .. Float64(pi)), p, Periodic()) ⊗
            BSplineBasis(UniformMesh(ny, -Float64(pi) .. Float64(pi)), p, Periodic())
        model = ReducedMHD(FieldSpace(B); de = 0.2, formulation = :reduced)
        u0 = collisionless_reconnection(model; psi0 = 1.29, phi0 = 1e-3, nfourier = 22)
        return (;
            name, title = "Collisionless Reconnection (ReducedMHD, d_e=0.2)",
            model, u0, nx, ny, p, dt, nt, de = 0.2, nu = 0.0,
            frame_stride = max(1, opts.frame_stride),
            hydrodynamic = false, dissipative = false
        )
    elseif name == "island_coalescence"
        nx = something(opts.nx, opts.high_resolution ? 96 : 48)
        ny = something(opts.ny, opts.high_resolution ? 96 : 48)
        p = something(opts.degree, 2)
        dt = something(opts.dt, 0.05)
        nt = something(opts.nt, 100)
        B = BSplineBasis(UniformMesh(nx, -0.5 .. 0.5), p, Periodic()) ⊗
            BSplineBasis(UniformMesh(ny, -0.5 .. 0.5), p, Periodic())
        model = ReducedMHD(FieldSpace(B); de = 0.05, formulation = :reduced)
        u0 = island_coalescence(model; u0 = 1e-3, A0 = 0.05)
        return (;
            name, title = "Magnetic Island Coalescence (ReducedMHD, d_e=0.05)",
            model, u0, nx, ny, p, dt, nt, de = 0.05, nu = 0.0,
            frame_stride = max(1, opts.frame_stride),
            hydrodynamic = false, dissipative = false
        )
    elseif name == "double_bracket"
        nx = something(opts.nx, opts.high_resolution ? 48 : 32)
        ny = something(opts.ny, opts.high_resolution ? 48 : 32)
        p = something(opts.degree, 2)
        dt = something(opts.dt, 0.01)
        nt = something(opts.nt, 100)
        nu = 0.002
        B = BSplineBasis(UniformMesh(nx, 0.0 .. 2.0 * Float64(pi)), p, Periodic()) ⊗
            BSplineBasis(UniformMesh(ny, 0.0 .. 2.0 * Float64(pi)), p, Periodic())
        model = ReducedMHD(
            FieldSpace(B);
            de = 0.0, formulation = :reduced, dissipation = DoubleBracketDissipation(nu)
        )
        u0 = orszag_tang(model)
        return (;
            name, title = "Orszag–Tang + Double-Bracket Dissipation (ReducedMHD, ν=0.002)",
            model, u0, nx, ny, p, dt, nt, de = 0.0, nu = nu,
            frame_stride = max(1, opts.frame_stride),
            hydrodynamic = false, dissipative = true
        )
    else
        throw(ArgumentError("reduced_mhd_examples: unknown example $name"))
    end
end

function _run_hydrodynamic_reduced_mhd(cfg, opts)
    name = cfg.name
    model = cfg.model
    u0 = cfg.u0

    pc = ChaconPreconditioner(model)
    ls = make_flexible_gmres(pc)
    cache = init_integrator(
        model, ImplicitMidpoint(), u0, cfg.dt;
        linsolve = ls,
        predictor = LinearExtrapolation(),
        f_abstol = 1e-12,
        max_iterations = 20
    )

    space = Magnetohydrodynamics._scalar_space(model)
    sampler = ScalarBasisSampler(SimpleSplines.basis(space), opts.plot_grid, opts.plot_grid)

    times = Vector{Float64}(undef, cfg.nt + 1)
    energies = Vector{Float64}(undef, cfg.nt + 1)
    enstrophies = Vector{Float64}(undef, cfg.nt + 1)
    circulations = Vector{Float64}(undef, cfg.nt + 1)

    frame_times = Float64[]
    omega_frames = Matrix{Float64}[]
    phi_frames = Matrix{Float64}[]
    frame_dE = Float64[]

    iv0 = invariants(model, u0)
    Z0 = _enstrophy(model, u0)
    times[1] = 0.0
    energies[1] = iv0.energy
    enstrophies[1] = Z0
    circulations[1] = iv0.circulation

    f0 = Magnetohydrodynamics._extract_rmhd_fields(model, u0)
    push!(frame_times, 0.0)
    push!(omega_frames, sample_coeffs(sampler, f0.omega))
    push!(phi_frames, sample_coeffs(sampler, f0.phi))
    push!(frame_dE, 0.0)

    u = copy(u0)
    total_newton = 0
    total_jvp = 0
    t_start = time()
    for step_idx in 1:cfg.nt
        st = step!(u, cache)
        st.code == SUCCESS ||
            error("reduced_mhd_examples ($name): step $step_idx failed with $(st.code)")
        total_newton += Int(st.iterations)
        total_jvp += Int(jvp_calls(cache.solver))

        k = step_idx + 1
        t_cur = step_idx * cfg.dt
        iv = invariants(model, u)
        Z = _enstrophy(model, u)
        times[k] = t_cur
        energies[k] = iv.energy
        enstrophies[k] = Z
        circulations[k] = iv.circulation

        if step_idx % cfg.frame_stride == 0 || step_idx == cfg.nt
            fk = Magnetohydrodynamics._extract_rmhd_fields(model, u)
            push!(frame_times, t_cur)
            push!(omega_frames, sample_coeffs(sampler, fk.omega))
            push!(phi_frames, sample_coeffs(sampler, fk.phi))
            push!(frame_dE, abs(iv.energy - iv0.energy) / max(abs(iv0.energy), 1e-15))
        end
    end
    elapsed = time() - t_start

    drift_E = max_rel_drift_strict(energies)
    drift_Z = max_rel_drift_strict(enstrophies)
    drift_G = max_rel_drift(circulations)
    all(isfinite, u) || error("reduced_mhd_examples ($name): non-finite final state")

    # Archive CSV & HDF5
    csv_path = joinpath(opts.runs_dir, "$(name)_trace.csv")
    save_traces_csv(
        csv_path, times,
        ["energy" => energies, "enstrophy" => enstrophies, "circulation" => circulations]
    )

    mid_idx = cld(length(omega_frames), 2)
    h5_path = joinpath(opts.runs_dir, "$(name).h5")
    save_diagnostics_h5(
        h5_path,
        times,
        Dict(
            "energy" => energies,
            "enstrophy" => enstrophies,
            "circulation" => circulations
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
            "drift_Z" => drift_Z,
            "drift_G" => drift_G
        );
        xs = sampler.xs,
        ys = sampler.ys,
        snapshots = Dict{String, Array{Float64}}(
            "omega_init" => omega_frames[1],
            "omega_mid" => omega_frames[mid_idx],
            "omega_final" => omega_frames[end],
            "phi_final" => phi_frames[end]
        )
    )

    # Render snapshot PNG
    snap_path = joinpath(opts.results_dir, "$(name)_snapshots.png")
    save_evolution_snapshots(
        snap_path,
        sampler.xs,
        sampler.ys,
        frame_times,
        NamedTuple[
            (; label = "ω (vorticity)", frames = omega_frames, colormap = :RdBu,
                symmetric = true, overlay = phi_frames),
            (; label = "φ (streamfunction)", frames = phi_frames, colormap = :RdBu,
                symmetric = true, overlay = phi_frames)
        ];
        suptitle = "$(cfg.title) — $(cfg.nx)×$(cfg.ny), p=$(cfg.p), dt=$(cfg.dt)"
    )

    # Render invariant drift PNG
    inv_path = joinpath(opts.results_dir, "$(name)_invariants.png")
    dE_vec = abs.(energies .- energies[1]) ./ max(abs(energies[1]), 1e-15)
    dZ_vec = abs.(enstrophies .- enstrophies[1]) ./ max(abs(enstrophies[1]), 1e-15)
    dG_vec = abs.(circulations .- circulations[1]) ./ max(abs(circulations[1]), 1.0)
    save_invariants_summary_figure(
        inv_path,
        times,
        NamedTuple[
            (;
                title = "Energy & Enstrophy Relative Drift",
                ylabel = "|ΔI(t)| / |I₀|",
                series = [
                    (; label = "Energy E", values = dE_vec),
                    (; label = "Enstrophy Z", values = dZ_vec)
                ]
            ),
            (;
                title = "Circulation Drift",
                ylabel = "|ΔΓ(t)|",
                series = [(; label = "Circulation Γ", values = dG_vec)]
            )
        ];
        suptitle = "$(cfg.title) — Invariant Conservation"
    )

    # Render MP4 animation
    mp4_path = nothing
    if opts.animate
        mp4_path = joinpath(opts.results_dir, "$(name).mp4")
        render_fields_animation(
            mp4_path,
            sampler.xs,
            sampler.ys,
            frame_times,
            NamedTuple[
                (; label = "Vorticity ω (with φ contours)", frames = omega_frames,
                    colormap = :RdBu, symmetric = true, overlay = phi_frames),
                (; label = "Streamfunction φ", frames = phi_frames,
                    colormap = :RdBu, symmetric = true, overlay = phi_frames)
            ],
            k -> @sprintf("%s (%dx%d, p=%d)  |  t = %.2f  |  ΔE/E₀ = %.2e",
                cfg.title, cfg.nx, cfg.ny, cfg.p, frame_times[k], frame_dE[k]);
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
        hydrodynamic = true,
        dissipative = false,
        nu = 0.0,
        monotone_decay = true,
        energy_ratio = energies[end] / energies[1],
        drift_E,
        drift_Z,
        drift_G,
        drift_L2 = NaN,
        drift_MH = NaN,
        drift_CH = NaN,
        gamma_ek = NaN,
        csv_path,
        h5_path,
        snap_path,
        inv_path,
        growth_path = nothing,
        mp4_path
    )
end

function _run_magnetic_reduced_mhd(cfg, opts)
    name = cfg.name
    model = cfg.model
    u0 = cfg.u0
    space = Magnetohydrodynamics._scalar_space(model)
    B = SimpleSplines.basis(space)

    pc = ChaconPreconditioner(model)
    ls = make_flexible_gmres(pc)
    cache = init_integrator(
        model, ImplicitMidpoint(), u0, cfg.dt;
        linsolve = ls,
        predictor = LinearExtrapolation(),
        f_abstol = 1e-12,
        max_iterations = 20
    )

    sampler = ScalarBasisSampler(B, opts.plot_grid, opts.plot_grid)

    times = Vector{Float64}(undef, cfg.nt + 1)
    energies = Vector{Float64}(undef, cfg.nt + 1)
    ke_vec = Vector{Float64}(undef, cfg.nt + 1)
    me_vec = Vector{Float64}(undef, cfg.nt + 1)
    psi_l2_vec = Vector{Float64}(undef, cfg.nt + 1)
    mh_vec = Vector{Float64}(undef, cfg.nt + 1)
    ch_vec = Vector{Float64}(undef, cfg.nt + 1)
    circ_vec = Vector{Float64}(undef, cfg.nt + 1)

    frame_times = Float64[]
    omega_frames = Matrix{Float64}[]
    psi_frames = Matrix{Float64}[]
    j_frames = Matrix{Float64}[]
    frame_E = Float64[]

    iv0 = invariants(model, u0)
    f0 = Magnetohydrodynamics._extract_rmhd_fields(model, u0)
    times[1] = 0.0
    energies[1] = iv0.energy
    ke_vec[1] = iv0.kinetic_energy
    me_vec[1] = iv0.magnetic_energy
    psi_l2_vec[1] = iv0.psi_l2
    mh_vec[1] = iv0.magnetic_helicity
    ch_vec[1] = iv0.cross_helicity
    circ_vec[1] = iv0.circulation

    push!(frame_times, 0.0)
    push!(omega_frames, sample_coeffs(sampler, f0.omega))
    push!(psi_frames, sample_coeffs(sampler, f0.psi))
    push!(j_frames, sample_coeffs(sampler, f0.j))
    push!(frame_E, iv0.energy)

    u = copy(u0)
    total_newton = 0
    total_jvp = 0
    t_start = time()
    for step_idx in 1:cfg.nt
        st = step!(u, cache)
        st.code == SUCCESS ||
            error("reduced_mhd_examples ($name): step $step_idx failed with $(st.code)")
        total_newton += Int(st.iterations)
        total_jvp += Int(jvp_calls(cache.solver))

        k = step_idx + 1
        t_cur = step_idx * cfg.dt
        iv = invariants(model, u)
        times[k] = t_cur
        energies[k] = iv.energy
        ke_vec[k] = iv.kinetic_energy
        me_vec[k] = iv.magnetic_energy
        psi_l2_vec[k] = iv.psi_l2
        mh_vec[k] = iv.magnetic_helicity
        ch_vec[k] = iv.cross_helicity
        circ_vec[k] = iv.circulation

        if step_idx % cfg.frame_stride == 0 || step_idx == cfg.nt
            fk = Magnetohydrodynamics._extract_rmhd_fields(model, u)
            push!(frame_times, t_cur)
            push!(omega_frames, sample_coeffs(sampler, fk.omega))
            push!(psi_frames, sample_coeffs(sampler, fk.psi))
            push!(j_frames, sample_coeffs(sampler, fk.j))
            push!(frame_E, iv.energy)
        end
    end
    elapsed = time() - t_start

    drift_E = max_rel_drift_strict(energies)
    drift_L2 = max_rel_drift_strict(psi_l2_vec)
    drift_MH = max_rel_drift(mh_vec)
    drift_CH = max_rel_drift(ch_vec)
    drift_G = max_rel_drift(circ_vec)
    monotone_decay = cfg.dissipative ? all(diff(energies) .<= 1e-12 * energies[1]) : true
    energy_ratio = energies[end] / energies[1]
    all(isfinite, u) || error("reduced_mhd_examples ($name): non-finite final state")

    gamma_ek = NaN
    if name == "collisionless_reconnection"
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
            "psi_l2" => psi_l2_vec,
            "magnetic_helicity" => mh_vec,
            "cross_helicity" => ch_vec,
            "circulation" => circ_vec
        ]
    )

    mid_idx = cld(length(j_frames), 2)
    h5_path = joinpath(opts.runs_dir, "$(name).h5")
    save_diagnostics_h5(
        h5_path,
        times,
        Dict(
            "energy" => energies,
            "kinetic_energy" => ke_vec,
            "magnetic_energy" => me_vec,
            "psi_l2" => psi_l2_vec,
            "magnetic_helicity" => mh_vec,
            "cross_helicity" => ch_vec,
            "circulation" => circ_vec
        ),
        Dict{String, Any}(
            "example" => name,
            "nx" => cfg.nx,
            "ny" => cfg.ny,
            "degree" => cfg.p,
            "dt" => cfg.dt,
            "nt" => cfg.nt,
            "de" => cfg.de,
            "nu" => cfg.nu,
            "T_end" => times[end],
            "elapsed_s" => elapsed,
            "drift_E" => drift_E,
            "drift_L2" => drift_L2,
            "drift_MH" => drift_MH,
            "drift_CH" => drift_CH,
            "drift_G" => drift_G,
            "energy_ratio" => energy_ratio
        );
        xs = sampler.xs,
        ys = sampler.ys,
        snapshots = Dict{String, Array{Float64}}(
            "j_init" => j_frames[1],
            "j_mid" => j_frames[mid_idx],
            "j_final" => j_frames[end],
            "omega_final" => omega_frames[end],
            "psi_final" => psi_frames[end]
        )
    )

    # Render snapshot PNG
    snap_path = joinpath(opts.results_dir, "$(name)_snapshots.png")
    if name in ("current_sheet", "collisionless_reconnection", "island_coalescence")
        snap_specs = NamedTuple[
            (; label = "ψ (magnetic flux)", frames = psi_frames, colormap = :viridis,
                symmetric = false, overlay = psi_frames),
            (; label = "j (current density)", frames = j_frames, colormap = :RdBu,
                symmetric = true, overlay = psi_frames)
        ]
    else
        snap_specs = NamedTuple[
            (; label = "j (current density)", frames = j_frames, colormap = :RdBu,
                symmetric = true, overlay = psi_frames),
            (; label = "ω (vorticity)", frames = omega_frames, colormap = :RdBu,
                symmetric = true, overlay = nothing)
        ]
    end
    save_evolution_snapshots(
        snap_path,
        sampler.xs,
        sampler.ys,
        frame_times,
        snap_specs;
        suptitle = "$(cfg.title) — $(cfg.nx)×$(cfg.ny), p=$(cfg.p), dt=$(cfg.dt)"
    )

    # Render invariant / energy figure
    inv_path = joinpath(opts.results_dir, "$(name)_invariants.png")
    dL2_vec = abs.(psi_l2_vec .- psi_l2_vec[1]) ./ max(abs(psi_l2_vec[1]), 1e-15)
    dMH_vec = abs.(mh_vec .- mh_vec[1]) ./ max(abs(mh_vec[1]), 1.0)
    dCH_vec = abs.(ch_vec .- ch_vec[1]) ./ max(abs(ch_vec[1]), 1.0)
    if cfg.dissipative
        save_invariants_summary_figure(
            inv_path,
            times,
            NamedTuple[
                (;
                    title = "Monotone Energy Decay E(t)",
                    ylabel = "Energy",
                    log_abs = false,
                    series = [
                        (; label = "Total E", values = energies),
                        (; label = "Kinetic E_k", values = ke_vec),
                        (; label = "Magnetic E_m", values = me_vec)
                    ]
                ),
                (;
                    title = "Casimir Preservation Under Double-Bracket Dissipation",
                    ylabel = "Normalized |ΔC(t)|",
                    log_abs = true,
                    series = [
                        (; label = "ψ L²", values = dL2_vec),
                        (; label = "Mag. helicity", values = dMH_vec),
                        (; label = "Cross helicity", values = dCH_vec)
                    ]
                )
            ];
            suptitle = "$(cfg.title) — Energy Decay & Exact Casimir Conservation"
        )
    else
        dE_vec = abs.(energies .- energies[1]) ./ max(abs(energies[1]), 1e-15)
        panels = NamedTuple[
            (;
                title = "Invariant Drift Traces",
                ylabel = "Normalized |ΔI(t)|",
                log_abs = true,
                series = [
                    (; label = "Energy", values = dE_vec),
                    (; label = "ψ L²", values = dL2_vec),
                    (; label = "Mag. helicity", values = dMH_vec),
                    (; label = "Cross helicity", values = dCH_vec)
                ]
            ),
            (;
                title = "Kinetic & Magnetic Energy Partition",
                ylabel = "Energy",
                log_abs = false,
                series = [
                    (; label = "Kinetic E_k", values = ke_vec),
                    (; label = "Magnetic E_m", values = me_vec)
                ]
            )
        ]
        save_invariants_summary_figure(
            inv_path, times, panels;
            suptitle = "$(cfg.title) — Conservation & Energy Partition"
        )
    end

    # Extra reconnection growth rate plot
    growth_path = nothing
    if name == "collisionless_reconnection"
        growth_path = joinpath(opts.results_dir, "$(name)_growth.png")
        save(growth_path, plot_reconnection_growth(times, ke_vec; is_energy = true, ylabel = "E_k(t)"))
    end

    # Render MP4 animation
    mp4_path = nothing
    if opts.animate
        mp4_path = joinpath(opts.results_dir, "$(name).mp4")
        anim_panels = if name in (
            "current_sheet", "collisionless_reconnection", "island_coalescence")
            NamedTuple[
                (; label = "Magnetic Flux ψ", frames = psi_frames,
                    colormap = :viridis, symmetric = false, overlay = psi_frames),
                (; label = "Current Density j (with ψ contours)", frames = j_frames,
                    colormap = :RdBu, symmetric = true, overlay = psi_frames),
                (; label = "Vorticity ω", frames = omega_frames,
                    colormap = :RdBu, symmetric = true, overlay = nothing)
            ]
        else
            NamedTuple[
                (; label = "Current Density j (with ψ contours)", frames = j_frames,
                    colormap = :RdBu, symmetric = true, overlay = psi_frames),
                (; label = "Vorticity ω", frames = omega_frames,
                    colormap = :RdBu, symmetric = true, overlay = nothing)
            ]
        end
        render_fields_animation(
            mp4_path,
            sampler.xs,
            sampler.ys,
            frame_times,
            anim_panels,
            k -> if cfg.dissipative
                @sprintf("%s (%dx%d, p=%d)  |  t = %.2f  |  E/E₀ = %.4f",
                    cfg.title, cfg.nx, cfg.ny, cfg.p, frame_times[k],
                    frame_E[k] / frame_E[1])
            else
                @sprintf("%s (%dx%d, p=%d)  |  t = %.2f  |  ΔE/E₀ = %.2e",
                    cfg.title, cfg.nx,
                    cfg.ny,
                    cfg.p,
                    frame_times[k],
                    abs(frame_E[k] - frame_E[1]) / max(abs(frame_E[1]), 1e-15))
            end;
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
        hydrodynamic = false,
        dissipative = cfg.dissipative,
        nu = cfg.nu,
        monotone_decay,
        energy_ratio,
        drift_E,
        drift_Z = NaN,
        drift_G,
        drift_L2,
        drift_MH,
        drift_CH,
        gamma_ek,
        csv_path,
        h5_path,
        snap_path,
        inv_path,
        growth_path,
        mp4_path
    )
end

function run_single_reduced_mhd_example(name::String, opts)
    cfg = _build_reduced_mhd_case(name, opts)
    return cfg.hydrodynamic ?
           _run_hydrodynamic_reduced_mhd(cfg, opts) :
           _run_magnetic_reduced_mhd(cfg, opts)
end

function run_reduced_mhd_examples(opts)
    mkpath(opts.runs_dir)
    mkpath(opts.results_dir)
    results = NamedTuple[]
    for name in opts.selected
        push!(results, run_single_reduced_mhd_example(name, opts))
    end

    md_path = joinpath(opts.results_dir, "reduced_mhd_summary.md")
    open(md_path, "w") do io
        println(io, "# 2D Reduced MHD Examples (`ReducedMHD`)\n")
        println(io,
            "| Example | Grid | dt | Steps | T_end | Wall (s) | ΔE/E₀ or E/E₀ | max ΔZ/Z₀ | max Δψ_L² | max ΔMH | max ΔCH | Notes |")
        println(io, "|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|")
        for r in results
            e_col = r.dissipative ?
                    @sprintf("E/E₀=%.4f (mono=%s)", r.energy_ratio, r.monotone_decay) :
                    @sprintf("%.2e", r.drift_E)
            z_col = isfinite(r.drift_Z) ? @sprintf("%.2e", r.drift_Z) : "—"
            l2_col = isfinite(r.drift_L2) ? @sprintf("%.2e", r.drift_L2) : "—"
            mh_col = isfinite(r.drift_MH) ? @sprintf("%.2e", r.drift_MH) : "—"
            ch_col = isfinite(r.drift_CH) ? @sprintf("%.2e", r.drift_CH) : "—"
            note = if r.hydrodynamic
                @sprintf("hydrodynamic (ψ=0), max ΔΓ=%.2e", r.drift_G)
            elseif isfinite(r.gamma_ek)
                @sprintf("γ_Ek=%.4f", r.gamma_ek)
            elseif r.dissipative
                @sprintf("ν=%.3g double-bracket", r.nu)
            else
                "ideal"
            end
            @printf(io,
                "| `%s` | %s | %.4g | %d | %.2f | %.2f | %s | %s | %s | %s | %s | %s |\n",
                r.name, r.grid, r.dt, r.nt, r.T_end, r.elapsed,
                e_col, z_col, l2_col, mh_col, ch_col, note)
        end
    end
    return (; results, md_path)
end

if !@isdefined(_IN_RUN_ALL_EXAMPLES)
    function main(args::AbstractVector{<:AbstractString} = ARGS)
        opts = parse_reduced_mhd_args(args)
        out = run_reduced_mhd_examples(opts)
        println("ReducedMHD examples completed:")
        for r in out.results
            if r.hydrodynamic
                @printf("  %-28s %-14s T=%5.2f  time=%5.1fs  dE=%.2e  dZ=%.2e\n",
                    r.name, r.grid, r.T_end, r.elapsed, r.drift_E, r.drift_Z)
            else
                @printf("  %-28s %-14s T=%5.2f  time=%5.1fs  dE=%.2e  dL2=%.2e\n",
                    r.name, r.grid, r.T_end, r.elapsed, r.drift_E, r.drift_L2)
            end
        end
        return out
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
