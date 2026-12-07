# Runs all four axisymmetric toroidal MHD plasma blob interchange examples on
# Omega = [9.5, 10.5] x [-0.5, 0.5] using ToroidalMHDPotential, ToroidalMHDClebsch,
# ToroidalMHDDissipation, DiscreteGradient(), and ToroidalMHDPreconditioner + flexible GMRES:
#   1. ideal_single_blob       -- Ideal Lie-Poisson single-blob interchange (exact H & M conservation)
#   2. clebsch_vs_potential    -- Dynamical Clebsch vs Potential momentum-map equivalence
#   3. dissipative_single_blob -- Dissipative single-blob radial mushrooming + wall pinning
#   4. dissipative_multi_blob  -- Multi-blob interchange benchmark with positivity checks

@isdefined(parse_example_cli_args) ||
    Base.include(@__MODULE__, joinpath(@__DIR__, "examples_common.jl"))

const TOROIDAL_MHD_EXAMPLES = (
    "ideal_single_blob",
    "clebsch_vs_potential",
    "dissipative_single_blob",
    "dissipative_multi_blob"
)

function parse_toroidal_mhd_args(args::AbstractVector{<:AbstractString})
    return parse_example_cli_args(
        "toroidal_mhd_examples", args, TOROIDAL_MHD_EXAMPLES;
        default_fps = 20, default_frame_stride = 1, default_plot_grid = 80
    )
end

function _blob_rcm(Rs::Vector{Float64}, N::Matrix{Float64}, n_bg::Float64)
    w = max.(N .- n_bg, 0.0)
    s = sum(w)
    s > 0.0 || return 0.5 * (first(Rs) + last(Rs))
    return sum(Rs .* w) / s
end

function _fmt_coeff(x::Real)
    x == 0 && return "0"
    e = floor(Int, log10(abs(x)))
    m = x / 10.0^e
    ms = isapprox(m, round(m); atol = 1e-12) ? string(round(Int, m)) : @sprintf("%.3g", m)
    return "$(ms)e$(e)"
end

function _format_dissipation(d::ToroidalMHDDissipation)
    return "D=$(_fmt_coeff(d.D)), η=$(_fmt_coeff(d.eta)), χ=$(_fmt_coeff(d.chi))"
end

function _run_toroidal_clebsch_vs_potential(opts)
    name = "clebsch_vs_potential"
    title = "Clebsch vs Potential Equivalence (Toroidal MHD)"
    nr = something(opts.nx, opts.high_resolution ? 32 : 24)
    nz = something(opts.ny, opts.high_resolution ? 32 : 24)
    p = something(opts.degree, 2)
    dt = something(opts.dt, 0.015)
    nt = something(opts.nt, 60)
    frame_stride = max(1, opts.frame_stride)

    mR = UniformMesh(nr, 9.5 .. 10.5)
    mZ = UniformMesh(nz, -0.5 .. 0.5)
    blobs = ((9.82, 0.0, 0.13, 0.8, 4.0),)

    m_pot = ToroidalMHDPotential(mR, mZ, p)
    m_cl = ToroidalMHDClebsch(mR, mZ, p)
    u_pot0 = blob_toroidal_mhd(m_pot; blobs = blobs, phi0 = 0.0)
    u_cl0 = blob_toroidal_mhd(m_cl; blobs = blobs, alpha0 = 0.0, beta0 = 0.0)

    c_pot = init_integrator(
        m_pot, DiscreteGradient(), u_pot0, dt;
        linsolve = make_flexible_gmres(ToroidalMHDPreconditioner(m_pot)),
        predictor = LinearExtrapolation(),
        f_abstol = 1e-12,
        max_iterations = 20
    )
    c_cl = init_integrator(
        m_cl, DiscreteGradient(), u_cl0, dt;
        linsolve = make_flexible_gmres(ToroidalMHDPreconditioner(m_cl)),
        predictor = LinearExtrapolation(),
        f_abstol = 1e-12,
        max_iterations = 20
    )

    ts = ToroidalSampler(m_pot, opts.plot_grid, opts.plot_grid)

    times = Vector{Float64}(undef, nt + 1)
    E_pot = Vector{Float64}(undef, nt + 1)
    E_cl = Vector{Float64}(undef, nt + 1)
    M_pot = Vector{Float64}(undef, nt + 1)
    M_cl = Vector{Float64}(undef, nt + 1)
    min_n_vec = Vector{Float64}(undef, nt + 1)
    min_T_vec = Vector{Float64}(undef, nt + 1)
    phi_diff_vec = Vector{Float64}(undef, nt + 1)
    n_diff_vec = Vector{Float64}(undef, nt + 1)

    frame_times = Float64[]
    n_pot_frames = Matrix{Float64}[]
    n_cl_frames = Matrix{Float64}[]
    phi_pot_frames = Matrix{Float64}[]
    phi_diff_frames = Matrix{Float64}[]
    frame_phi_err = Float64[]

    ivp0 = invariants(m_pot, u_pot0)
    ivc0 = invariants(m_cl, u_cl0)
    sp0 = sample_toroidal_state(m_pot, u_pot0, ts)
    sc0 = sample_toroidal_state(m_cl, u_cl0, ts)

    times[1] = 0.0
    E_pot[1] = ivp0.energy
    E_cl[1] = ivc0.energy
    M_pot[1] = ivp0.mass
    M_cl[1] = ivc0.mass
    min_n_vec[1] = min(ivp0.min_density, ivc0.min_density)
    min_T_vec[1] = min(ivp0.min_temperature, ivc0.min_temperature)
    phi_diff_vec[1] = 0.0
    m_p0 = field_view(u_pot0, layout(m_pot), :m)
    m_c0 = field_view(u_cl0, layout(m_cl), :m)
    n_diff_vec[1] = norm(m_c0 .- m_p0) / max(norm(m_p0), 1e-15)

    push!(frame_times, 0.0)
    push!(n_pot_frames, sp0.n)
    push!(n_cl_frames, sc0.n)
    push!(phi_pot_frames, sp0.Phi)
    push!(phi_diff_frames, sc0.Phi .- sp0.Phi)
    push!(frame_phi_err, 0.0)

    u_pot = copy(u_pot0)
    u_cl = copy(u_cl0)
    total_newton = 0
    t_start = time()
    for step_idx in 1:nt
        stp = step!(u_pot, c_pot)
        stp.code == SUCCESS ||
            error("toroidal_mhd_examples ($name): potential step $step_idx failed with $(stp.code)")
        stc = step!(u_cl, c_cl)
        stc.code == SUCCESS ||
            error("toroidal_mhd_examples ($name): clebsch step $step_idx failed with $(stc.code)")
        total_newton += Int(stp.iterations) + Int(stc.iterations)

        k = step_idx + 1
        t_cur = step_idx * dt
        ivp = invariants(m_pot, u_pot)
        ivc = invariants(m_cl, u_cl)
        phi_p = field_view(u_pot, layout(m_pot), :phi)
        phi_c = field_view(u_cl, layout(m_cl), :phi)
        m_p = field_view(u_pot, layout(m_pot), :m)
        m_c = field_view(u_cl, layout(m_cl), :m)

        rel_phi = norm(phi_c .- phi_p) / max(norm(phi_p), 1e-15)
        rel_m = norm(m_c .- m_p) / max(norm(m_p), 1e-15)

        times[k] = t_cur
        E_pot[k] = ivp.energy
        E_cl[k] = ivc.energy
        M_pot[k] = ivp.mass
        M_cl[k] = ivc.mass
        min_n_vec[k] = min(ivp.min_density, ivc.min_density)
        min_T_vec[k] = min(ivp.min_temperature, ivc.min_temperature)
        phi_diff_vec[k] = rel_phi
        n_diff_vec[k] = rel_m

        if step_idx % frame_stride == 0 || step_idx == nt
            sp = sample_toroidal_state(m_pot, u_pot, ts)
            sc = sample_toroidal_state(m_cl, u_cl, ts)
            push!(frame_times, t_cur)
            push!(n_pot_frames, sp.n)
            push!(n_cl_frames, sc.n)
            push!(phi_pot_frames, sp.Phi)
            push!(phi_diff_frames, sc.Phi .- sp.Phi)
            push!(frame_phi_err, rel_phi)
        end
    end
    elapsed = time() - t_start

    drift_E = max(max_rel_drift_strict(E_pot), max_rel_drift_strict(E_cl))
    drift_M = max(max_rel_drift_strict(M_pot), max_rel_drift_strict(M_cl))
    min_n = minimum(min_n_vec)
    min_T = minimum(min_T_vec)
    max_phi_diff = maximum(phi_diff_vec)
    dR = _blob_rcm(ts.Rs, n_pot_frames[end], m_pot.n_bg) -
         _blob_rcm(ts.Rs, n_pot_frames[1], m_pot.n_bg)

    csv_path = joinpath(opts.runs_dir, "$(name)_trace.csv")
    save_traces_csv(
        csv_path, times,
        [
            "E_potential" => E_pot,
            "E_clebsch" => E_cl,
            "M_potential" => M_pot,
            "M_clebsch" => M_cl,
            "rel_phi_diff" => phi_diff_vec,
            "rel_m_diff" => n_diff_vec,
            "min_density" => min_n_vec,
            "min_temperature" => min_T_vec
        ]
    )

    h5_path = joinpath(opts.runs_dir, "$(name).h5")
    save_diagnostics_h5(
        h5_path, times,
        Dict(
            "E_potential" => E_pot,
            "E_clebsch" => E_cl,
            "rel_phi_diff" => phi_diff_vec,
            "rel_m_diff" => n_diff_vec,
            "min_density" => min_n_vec,
            "min_temperature" => min_T_vec
        ),
        Dict{String, Any}(
            "example" => name, "nr" => nr, "nz" => nz, "degree" => p,
            "dt" => dt, "nt" => nt, "T_end" => times[end], "elapsed_s" => elapsed,
            "drift_E" => drift_E, "drift_M" => drift_M, "max_phi_diff" => max_phi_diff,
            "min_density" => min_n, "min_temperature" => min_T, "dR_cm" => dR
        );
        xs = ts.Rs, ys = ts.Zs,
        snapshots = Dict{String, Array{Float64}}(
            "n_pot_final" => n_pot_frames[end],
            "n_cl_final" => n_cl_frames[end],
            "phi_diff_final" => phi_diff_frames[end]
        )
    )

    snap_path = joinpath(opts.results_dir, "$(name)_snapshots.png")
    save_evolution_snapshots(
        snap_path, ts.Rs, ts.Zs, frame_times,
        NamedTuple[
            (; label = "n Potential (10¹⁹ m⁻³)", frames = n_pot_frames,
                colormap = :viridis, symmetric = false, overlay = phi_pot_frames),
            (; label = "n Clebsch (10¹⁹ m⁻³)", frames = n_cl_frames,
                colormap = :viridis, symmetric = false, overlay = phi_pot_frames)
        ];
        suptitle = "$title — $(nr)×$(nz), p=$p, dt=$dt",
        xlabel = "R (m)", ylabel = "Z (m)"
    )

    inv_path = joinpath(opts.results_dir, "$(name)_invariants.png")
    dEp = abs.(E_pot .- E_pot[1]) ./ max(abs(E_pot[1]), 1e-15)
    dEc = abs.(E_cl .- E_cl[1]) ./ max(abs(E_cl[1]), 1e-15)
    save_invariants_summary_figure(
        inv_path, times,
        NamedTuple[
            (;
                title = "Energy Conservation (Potential & Clebsch)",
                ylabel = "|ΔH(t)| / |H₀|",
                log_abs = true,
                series = [
                    (; label = "Potential H", values = dEp),
                    (; label = "Clebsch H", values = dEc)
                ]
            ),
            (;
                title = "Clebsch vs Potential Relative Mismatch",
                ylabel = "Relative L² difference",
                log_abs = true,
                series = [
                    (; label = "‖Φ_cl − Φ_pot‖ / ‖Φ_pot‖", values = phi_diff_vec),
                    (; label = "‖m_cl − m_pot‖ / ‖m_pot‖", values = n_diff_vec)
                ]
            )
        ];
        suptitle = "$title — Dynamical Equivalence & Conservation"
    )

    mp4_path = nothing
    if opts.animate
        mp4_path = joinpath(opts.results_dir, "$(name).mp4")
        render_fields_animation(
            mp4_path, ts.Rs, ts.Zs, frame_times,
            NamedTuple[
                (; label = "Density n — Potential", frames = n_pot_frames,
                    colormap = :viridis, symmetric = false, overlay = phi_pot_frames),
                (; label = "Density n — Clebsch", frames = n_cl_frames,
                    colormap = :viridis, symmetric = false, overlay = phi_pot_frames),
                (; label = "Streamfunction Φ (Potential)", frames = phi_pot_frames,
                    colormap = :RdBu, symmetric = true, overlay = nothing)
            ],
            k -> @sprintf("%s (%dx%d, p=%d)  |  t = %.2f  |  rel ΔΦ = %.2e",
                title, nr, nz, p, frame_times[k], frame_phi_err[k]);
            fps = opts.fps, xlabel = "R (m)", ylabel = "Z (m)"
        )
    end

    return (;
        name, title, grid = "$(nr)x$(nz) (p=$p)", dt, nt, T_end = times[end],
        elapsed, total_newton, dissipative = false,
        note = @sprintf("max rel ΔΦ=%.2e", max_phi_diff),
        drift_E, drift_M, min_n, min_T, dR, max_phi_diff,
        csv_path, h5_path, snap_path, inv_path, mp4_path
    )
end

function _run_toroidal_potential_case(name::String, opts)
    if name == "ideal_single_blob"
        title = "Ideal Single-Blob Interchange (Toroidal MHD)"
        nr = something(opts.nx, opts.high_resolution ? 48 : 32)
        nz = something(opts.ny, opts.high_resolution ? 48 : 32)
        p = something(opts.degree, 2)
        dt = something(opts.dt, 0.01)
        nt = something(opts.nt, 90)
        dissipative = false
        diss = nothing
        mR = UniformMesh(nr, 9.5 .. 10.5)
        mZ = UniformMesh(nz, -0.5 .. 0.5)
        model = ToroidalMHDPotential(mR, mZ, p)
        u0 = blob_toroidal_mhd(model; blobs = ((9.82, 0.0, 0.12, 1.0, 6.0),), phi0 = 0.0)
        frame_stride = max(1, opts.frame_stride)
    elseif name == "dissipative_single_blob"
        title = "Dissipative Single-Blob Interchange (Toroidal MHD)"
        nr = something(opts.nx, opts.high_resolution ? 48 : 32)
        nz = something(opts.ny, opts.high_resolution ? 48 : 32)
        p = something(opts.degree, 2)
        dt = something(opts.dt, 0.01)
        nt = something(opts.nt, 140)
        dissipative = true
        # Physical normalized viscosity eta = 1e-2 with resolved scalar diffusivities
        # D = 2e-3, chi = 4e-3 ensuring strict positivity.
        diss = ToroidalMHDDissipation(2e-3, 1.0e-2, 4e-3)
        mR = UniformMesh(nr, 9.5 .. 10.5)
        mZ = UniformMesh(nz, -0.5 .. 0.5)
        model = ToroidalMHDPotential(mR, mZ, p; dissipation = diss)
        u0 = blob_toroidal_mhd(model; blobs = ((9.80, 0.0, 0.10, 1.5, 15.0),), phi0 = 0.0)
        frame_stride = max(1, opts.frame_stride)
    elseif name == "dissipative_multi_blob"
        title = "Dissipative Multi-Blob Interchange (Toroidal MHD)"
        nr = something(opts.nx, opts.high_resolution ? 48 : 32)
        nz = something(opts.ny, opts.high_resolution ? 48 : 32)
        p = something(opts.degree, 2)
        dt = something(opts.dt, 0.006)
        nt = something(opts.nt, 130)
        dissipative = true
        diss = ToroidalMHDDissipation(2e-3, 1.2e-2, 5e-3)
        mR = UniformMesh(nr, 9.5 .. 10.5)
        mZ = UniformMesh(nz, -0.5 .. 0.5)
        model = ToroidalMHDPotential(mR, mZ, p; dissipation = diss)
        u0 = multi_blob_toroidal_mhd(model; n_blobs = 3, seed = 42, phi0 = 0.0)
        frame_stride = max(1, opts.frame_stride)
    else
        throw(ArgumentError("toroidal_mhd_examples: unknown example $name"))
    end

    pc = ToroidalMHDPreconditioner(model)
    ls = make_flexible_gmres(pc)
    cache = init_integrator(
        model, DiscreteGradient(), u0, dt;
        linsolve = ls,
        predictor = LinearExtrapolation(),
        f_abstol = 1e-11,
        max_iterations = 20
    )

    ts = ToroidalSampler(model, opts.plot_grid, opts.plot_grid)

    times = Vector{Float64}(undef, nt + 1)
    energies = Vector{Float64}(undef, nt + 1)
    ke_vec = Vector{Float64}(undef, nt + 1)
    ie_vec = Vector{Float64}(undef, nt + 1)
    mass_vec = Vector{Float64}(undef, nt + 1)
    ex_mass_vec = Vector{Float64}(undef, nt + 1)
    min_n_vec = Vector{Float64}(undef, nt + 1)
    min_T_vec = Vector{Float64}(undef, nt + 1)

    frame_times = Float64[]
    n_frames = Matrix{Float64}[]
    T_frames = Matrix{Float64}[]
    Phi_frames = Matrix{Float64}[]
    frame_min_n = Float64[]
    frame_min_T = Float64[]
    frame_E = Float64[]
    frame_K = Float64[]

    iv0 = invariants(model, u0)
    s0 = sample_toroidal_state(model, u0, ts)
    times[1] = 0.0
    energies[1] = iv0.energy
    ke_vec[1] = iv0.kinetic_energy
    ie_vec[1] = iv0.internal_energy
    mass_vec[1] = iv0.mass
    ex_mass_vec[1] = iv0.excess_mass
    min_n_vec[1] = iv0.min_density
    min_T_vec[1] = iv0.min_temperature

    push!(frame_times, 0.0)
    push!(n_frames, s0.n)
    push!(T_frames, s0.T)
    push!(Phi_frames, s0.Phi)
    push!(frame_min_n, iv0.min_density)
    push!(frame_min_T, iv0.min_temperature)
    push!(frame_E, iv0.energy)
    push!(frame_K, iv0.kinetic_energy)

    u = copy(u0)
    total_newton = 0
    t_start = time()
    for step_idx in 1:nt
        st = step!(u, cache)
        st.code == SUCCESS ||
            error("toroidal_mhd_examples ($name): step $step_idx failed with $(st.code)")
        total_newton += Int(st.iterations)

        k = step_idx + 1
        t_cur = step_idx * dt
        iv = invariants(model, u)
        times[k] = t_cur
        energies[k] = iv.energy
        ke_vec[k] = iv.kinetic_energy
        ie_vec[k] = iv.internal_energy
        mass_vec[k] = iv.mass
        ex_mass_vec[k] = iv.excess_mass
        min_n_vec[k] = iv.min_density
        min_T_vec[k] = iv.min_temperature

        if step_idx % frame_stride == 0 || step_idx == nt
            sk = sample_toroidal_state(model, u, ts)
            push!(frame_times, t_cur)
            push!(n_frames, sk.n)
            push!(T_frames, sk.T)
            push!(Phi_frames, sk.Phi)
            push!(frame_min_n, iv.min_density)
            push!(frame_min_T, iv.min_temperature)
            push!(frame_E, iv.energy)
            push!(frame_K, iv.kinetic_energy)
        end
    end
    elapsed = time() - t_start

    drift_E = max_rel_drift_strict(energies)
    drift_M = max_rel_drift_strict(mass_vec)
    min_n = minimum(min_n_vec)
    min_T = minimum(min_T_vec)
    dR = _blob_rcm(ts.Rs, n_frames[end], model.n_bg) -
         _blob_rcm(ts.Rs, n_frames[1], model.n_bg)
    all(isfinite, u) || error("toroidal_mhd_examples ($name): non-finite final state")
    (min_n > 0.0 && min_T > 0.0) ||
        error("toroidal_mhd_examples ($name): positivity violated (min_n=$min_n, min_T=$min_T)")

    csv_path = joinpath(opts.runs_dir, "$(name)_trace.csv")
    save_traces_csv(
        csv_path, times,
        [
            "energy" => energies,
            "kinetic_energy" => ke_vec,
            "internal_energy" => ie_vec,
            "mass" => mass_vec,
            "excess_mass" => ex_mass_vec,
            "min_density" => min_n_vec,
            "min_temperature" => min_T_vec
        ]
    )

    mid_idx = cld(length(n_frames), 2)
    h5_path = joinpath(opts.runs_dir, "$(name).h5")
    save_diagnostics_h5(
        h5_path, times,
        Dict(
            "energy" => energies,
            "kinetic_energy" => ke_vec,
            "internal_energy" => ie_vec,
            "mass" => mass_vec,
            "excess_mass" => ex_mass_vec,
            "min_density" => min_n_vec,
            "min_temperature" => min_T_vec
        ),
        Dict{String, Any}(
            "example" => name, "nr" => nr, "nz" => nz, "degree" => p,
            "dt" => dt, "nt" => nt, "T_end" => times[end], "elapsed_s" => elapsed,
            "dissipative" => dissipative, "drift_E" => drift_E, "drift_M" => drift_M,
            "min_density" => min_n, "min_temperature" => min_T, "dR_cm" => dR
        );
        xs = ts.Rs, ys = ts.Zs,
        snapshots = Dict{String, Array{Float64}}(
            "n_init" => n_frames[1],
            "n_mid" => n_frames[mid_idx],
            "n_final" => n_frames[end],
            "T_final" => T_frames[end],
            "Phi_final" => Phi_frames[end]
        )
    )

    snap_path = joinpath(opts.results_dir, "$(name)_snapshots.png")
    save_evolution_snapshots(
        snap_path, ts.Rs, ts.Zs, frame_times,
        NamedTuple[
            (; label = "Density n (10¹⁹ m⁻³)", frames = n_frames,
                colormap = :viridis, symmetric = false, overlay = Phi_frames),
            (; label = "Temperature T (eV)", frames = T_frames,
                colormap = :inferno, symmetric = false, overlay = nothing),
            (; label = "Streamfunction Φ", frames = Phi_frames,
                colormap = :RdBu, symmetric = true, overlay = nothing)
        ];
        suptitle = "$title — $(nr)×$(nz), p=$p, dt=$dt",
        xlabel = "R (m)", ylabel = "Z (m)"
    )

    inv_path = joinpath(opts.results_dir, "$(name)_invariants.png")
    if dissipative
        save_invariants_summary_figure(
            inv_path, times,
            NamedTuple[
                (;
                    title = "Kinetic Energy K(t) Evolution",
                    ylabel = "K(t)",
                    log_abs = false,
                    series = [(; label = "Kinetic energy K", values = ke_vec)]
                ),
                (;
                    title = "Strict Positivity Diagnostics (min n, min T)",
                    ylabel = "Minimum field value",
                    log_abs = false,
                    series = [
                        (; label = "min n (10¹⁹ m⁻³)", values = min_n_vec),
                        (; label = "min T (eV)", values = min_T_vec)
                    ]
                )
            ];
            suptitle = "$title — Flow Evolution & Positivity"
        )
    else
        dE_vec = abs.(energies .- energies[1]) ./ max(abs(energies[1]), 1e-15)
        dM_vec = abs.(mass_vec .- mass_vec[1]) ./ max(abs(mass_vec[1]), 1e-15)
        save_invariants_summary_figure(
            inv_path, times,
            NamedTuple[
                (;
                    title = "Exact Energy & Mass Conservation",
                    ylabel = "|ΔI(t)| / |I₀|",
                    log_abs = true,
                    series = [
                        (; label = "Total Energy H", values = dE_vec),
                        (; label = "Total Mass M", values = dM_vec)
                    ]
                ),
                (;
                    title = "Kinetic Energy & Positivity",
                    ylabel = "Value",
                    log_abs = false,
                    series = [
                        (; label = "Kinetic energy K", values = ke_vec),
                        (; label = "min n", values = min_n_vec)
                    ]
                )
            ];
            suptitle = "$title — Exact Conservation & Interchange Drive"
        )
    end

    mp4_path = nothing
    if opts.animate
        mp4_path = joinpath(opts.results_dir, "$(name).mp4")
        render_fields_animation(
            mp4_path, ts.Rs, ts.Zs, frame_times,
            NamedTuple[
                (; label = "Density n (with Φ contours)", frames = n_frames,
                    colormap = :viridis, symmetric = false, overlay = Phi_frames),
                (; label = "Temperature T (eV)", frames = T_frames,
                    colormap = :inferno, symmetric = false, overlay = nothing),
                (; label = "Streamfunction Φ", frames = Phi_frames,
                    colormap = :RdBu, symmetric = true, overlay = nothing)
            ],
            k -> if dissipative
                @sprintf("%s (%dx%d, p=%d)  |  t = %.2f  |  K = %.3f  |  min n = %.3f, min T = %.2f",
                    title, nr, nz, p, frame_times[k], frame_K[k], frame_min_n[k],
                    frame_min_T[k])
            else
                @sprintf("%s (%dx%d, p=%d)  |  t = %.2f  |  ΔH/H₀ = %.1e  |  min n = %.3f",
                    title, nr, nz, p, frame_times[k],
                    abs(frame_E[k] - frame_E[1]) / max(abs(frame_E[1]), 1e-15),
                    frame_min_n[k])
            end;
            fps = opts.fps, xlabel = "R (m)", ylabel = "Z (m)"
        )
    end

    note = diss === nothing ? "ideal DiscreteGradient" : _format_dissipation(diss)

    return (;
        name, title, grid = "$(nr)x$(nz) (p=$p)", dt, nt, T_end = times[end],
        elapsed, total_newton, dissipative, note, drift_E, drift_M,
        min_n, min_T, dR, max_phi_diff = NaN,
        csv_path, h5_path, snap_path, inv_path, mp4_path
    )
end

function run_toroidal_mhd_examples(opts)
    mkpath(opts.runs_dir)
    mkpath(opts.results_dir)
    results = NamedTuple[]
    for name in opts.selected
        if name == "clebsch_vs_potential"
            push!(results, _run_toroidal_clebsch_vs_potential(opts))
        else
            push!(results, _run_toroidal_potential_case(name, opts))
        end
    end

    md_path = joinpath(opts.results_dir, "toroidal_mhd_summary.md")
    open(md_path, "w") do io
        println(io,
            "# Axisymmetric Toroidal MHD Examples (`ToroidalMHDPotential` / `ToroidalMHDClebsch`)\n")
        println(io,
            "| Example | Grid | dt | Steps | T_end | Wall (s) | ΔH/H₀ | min n | min T | ΔR_cm (m) | Notes |")
        println(io, "|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|")
        for r in results
            @printf(io,
                "| `%s` | %s | %.4g | %d | %.2f | %.2f | %.2e | %.4f | %.4f | %+.4f | %s |\n",
                r.name, r.grid, r.dt, r.nt, r.T_end, r.elapsed,
                r.drift_E, r.min_n, r.min_T, r.dR, r.note)
        end
    end
    return (; results, md_path)
end

if !@isdefined(_IN_RUN_ALL_EXAMPLES)
    function main(args::AbstractVector{<:AbstractString} = ARGS)
        opts = parse_toroidal_mhd_args(args)
        out = run_toroidal_mhd_examples(opts)
        println("Toroidal MHD examples completed:")
        for r in out.results
            @printf("  %-25s %-14s T=%5.2f  time=%5.1fs  dH=%.2e  min_n=%.4f  min_T=%.3f  dR=%+.3f\n",
                r.name, r.grid, r.T_end, r.elapsed, r.drift_E, r.min_n, r.min_T, r.dR)
        end
        return out
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
