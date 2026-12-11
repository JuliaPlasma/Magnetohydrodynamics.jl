# Runs six metriplectic axisymmetric toroidal reduced MHD plasma-blob interchange
# examples on Omega = [9.5, 10.5] x [-0.5, 0.5] comparing ideal, JOREK viscosity,
# Newtonian viscosity + Onsager Type A/B diffusion, MetriplecticDoubleBracket,
# MetriplecticMHDAugmentedClebsch, multi-blob composite dissipation, and
# non-metriplectic ToroidalMHDPotential/ToroidalMHDDissipation:
#   1. single_blob_ideal              -- Ideal MetriplecticMHDPotential (exact H, M, S)
#   2. single_blob_jorek_vs_toroidal  -- Metriplectic JorekViscosity vs non-metriplectic ToroidalMHDDissipation
#   3. single_blob_newtonian_onsager  -- NewtonianViscosity + OnsagerDiffusion Type A vs Type B
#   4. single_blob_mdb                -- Casimir-preserving MetriplecticDoubleBracket relaxation
#   5. single_blob_augmented_clebsch  -- Dissipative MetriplecticMHDAugmentedClebsch vs Potential
#   6. multi_blob_metriplectic        -- Multi-blob metriplectic interchange with CompositeDissipation

@isdefined(parse_example_cli_args) ||
    Base.include(@__MODULE__, joinpath(@__DIR__, "examples_common.jl"))

const METRIPLECTIC_MHD_EXAMPLES = (
    "single_blob_ideal",
    "single_blob_jorek_vs_toroidal",
    "single_blob_newtonian_onsager",
    "single_blob_mdb",
    "single_blob_augmented_clebsch",
    "multi_blob_metriplectic"
)

function parse_metriplectic_mhd_args(args::AbstractVector{<:AbstractString})
    return parse_example_cli_args(
        "metriplectic_mhd_examples", args, METRIPLECTIC_MHD_EXAMPLES;
        default_fps = 20, default_frame_stride = 1, default_plot_grid = 72
    )
end

struct MetriplecticSampler{T}
    Rs::Vector{T}
    Zs::Vector{T}
    s_free::ScalarBasisSampler{T}
    s_dir::ScalarBasisSampler{T}
    inv_R2::Vector{T}
    gamma::T
end

function MetriplecticSampler(model, nR_plot::Int, nZ_plot::Int)
    T = eltype(model)
    b_free = SimpleSplines.basis(model.space.dynamical.m)
    b_dir = SimpleSplines.basis(model.space.algebraic.phi)
    s_free = ScalarBasisSampler(b_free, nR_plot, nZ_plot)
    bx_d, by_d = SimpleSplines.bases(b_dir)
    s_dir = ScalarBasisSampler{T}(
        s_free.xs, s_free.ys,
        _eval_1d_basis_matrix(bx_d, s_free.xs),
        Matrix{T}(transpose(_eval_1d_basis_matrix(by_d, s_free.ys)))
    )
    inv_R2 = T[inv(r * r) for r in s_free.xs]
    return MetriplecticSampler{T}(s_free.xs, s_free.ys, s_free, s_dir, inv_R2, model.gamma)
end

function sample_metriplectic_state(
        model::Union{MetriplecticMHDPotential{T}, MetriplecticMHDAugmentedClebsch{T}},
        u::AbstractVector{T},
        ms::MetriplecticSampler{T}
) where {T}
    lay = layout(model)
    M = sample_coeffs(ms.s_free, field_view(u, lay, :m))
    St = sample_coeffs(ms.s_free, field_view(u, lay, :stilde))
    Phi = sample_coeffs(ms.s_dir, field_view(u, lay, :phi))
    n = M .* ms.inv_R2
    s_spec = St ./ M
    gm1 = ms.gamma - one(T)
    T_field = (n .^ gm1) .* exp.(gm1 .* s_spec)
    return (; n, T = T_field, s = s_spec, Phi)
end

function _mt_blob_rcm(Rs::Vector{Float64}, N::Matrix{Float64}, n_bg::Float64)
    w = max.(N .- n_bg, 0.0)
    s = sum(w)
    s > 0.0 || return 0.5 * (first(Rs) + last(Rs))
    return sum(Rs .* w) / s
end

function _mt_make_linsolve(model; use_umfpack::Bool = false)
    use_umfpack && return UMFPACKFactorization()
    return make_flexible_gmres(MetriplecticMHDPreconditioner(model); maxiter = 120, restart = 60)
end

function _run_single_metriplectic_trajectory(
        name::String,
        title::String,
        model::MetriplecticMHDPotential{Float64},
        u0::Vector{Float64},
        integrator::AbstractTimeIntegrator,
        opts;
        nr::Int,
        nz::Int,
        p::Int,
        dt::Float64,
        nt::Int,
        dissipative::Bool,
        use_umfpack::Bool = false,
        note::String = ""
)
    frame_stride = max(1, opts.frame_stride)
    cache = init_integrator(
        model, integrator, u0, dt;
        linsolve = _mt_make_linsolve(model; use_umfpack = use_umfpack),
        predictor = LinearExtrapolation(),
        f_abstol = 1e-11,
        max_iterations = 25
    )

    ms = MetriplecticSampler(model, opts.plot_grid, opts.plot_grid)

    times = Vector{Float64}(undef, nt + 1)
    H_vec = Vector{Float64}(undef, nt + 1)
    K_vec = Vector{Float64}(undef, nt + 1)
    U_vec = Vector{Float64}(undef, nt + 1)
    M_vec = Vector{Float64}(undef, nt + 1)
    S_vec = Vector{Float64}(undef, nt + 1)
    min_n_vec = Vector{Float64}(undef, nt + 1)
    min_T_vec = Vector{Float64}(undef, nt + 1)

    frame_times = Float64[]
    n_frames = Matrix{Float64}[]
    T_frames = Matrix{Float64}[]
    Phi_frames = Matrix{Float64}[]
    frame_H = Float64[]
    frame_S = Float64[]

    iv0 = invariants(model, u0)
    s0 = sample_metriplectic_state(model, u0, ms)
    times[1] = 0.0
    H_vec[1] = iv0.energy
    K_vec[1] = iv0.kinetic_energy
    U_vec[1] = iv0.internal_energy
    M_vec[1] = iv0.mass
    S_vec[1] = iv0.entropy
    min_n_vec[1] = iv0.min_density
    min_T_vec[1] = iv0.min_temperature

    push!(frame_times, 0.0)
    push!(n_frames, s0.n)
    push!(T_frames, s0.T)
    push!(Phi_frames, s0.Phi)
    push!(frame_H, iv0.energy)
    push!(frame_S, iv0.entropy)

    u = copy(u0)
    total_newton = 0
    t_start = time()
    for step_idx in 1:nt
        st = step!(u, cache)
        st.code == SUCCESS ||
            error("metriplectic_mhd_examples ($name): step $step_idx failed with $(st.code)")
        total_newton += Int(st.iterations)

        k = step_idx + 1
        t_cur = step_idx * dt
        iv = invariants(model, u)
        times[k] = t_cur
        H_vec[k] = iv.energy
        K_vec[k] = iv.kinetic_energy
        U_vec[k] = iv.internal_energy
        M_vec[k] = iv.mass
        S_vec[k] = iv.entropy
        min_n_vec[k] = iv.min_density
        min_T_vec[k] = iv.min_temperature

        if step_idx % frame_stride == 0 || step_idx == nt
            sk = sample_metriplectic_state(model, u, ms)
            push!(frame_times, t_cur)
            push!(n_frames, sk.n)
            push!(T_frames, sk.T)
            push!(Phi_frames, sk.Phi)
            push!(frame_H, iv.energy)
            push!(frame_S, iv.entropy)
        end
    end
    elapsed = time() - t_start

    drift_E = max_rel_drift_strict(H_vec)
    drift_M = max_rel_drift_strict(M_vec)
    dS = S_vec[end] - S_vec[1]
    min_n = minimum(min_n_vec)
    min_T = minimum(min_T_vec)
    dR = _mt_blob_rcm(ms.Rs, n_frames[end], model.n_bg) -
         _mt_blob_rcm(ms.Rs, n_frames[1], model.n_bg)

    all(isfinite, u) || error("metriplectic_mhd_examples ($name): non-finite final state")
    (min_n > 0.0 && min_T > 0.0) ||
        error("metriplectic_mhd_examples ($name): positivity violated (min_n=$min_n, min_T=$min_T)")
    drift_E < 1e-9 ||
        error("metriplectic_mhd_examples ($name): First Law drift too large ($drift_E)")
    drift_M < 1e-10 ||
        error("metriplectic_mhd_examples ($name): mass drift too large ($drift_M)")
    if dissipative
        dS >= -1e-12 * max(abs(S_vec[1]), 1.0) ||
            error("metriplectic_mhd_examples ($name): Second Law violated (dS=$dS)")
    end

    csv_path = joinpath(opts.runs_dir, "$(name)_trace.csv")
    save_traces_csv(
        csv_path, times,
        [
            "energy" => H_vec,
            "kinetic_energy" => K_vec,
            "internal_energy" => U_vec,
            "mass" => M_vec,
            "entropy" => S_vec,
            "min_density" => min_n_vec,
            "min_temperature" => min_T_vec
        ]
    )

    h5_path = joinpath(opts.runs_dir, "$(name).h5")
    save_diagnostics_h5(
        h5_path, times,
        Dict(
            "energy" => H_vec,
            "kinetic_energy" => K_vec,
            "internal_energy" => U_vec,
            "mass" => M_vec,
            "entropy" => S_vec,
            "min_density" => min_n_vec,
            "min_temperature" => min_T_vec
        ),
        Dict{String, Any}(
            "example" => name, "nr" => nr, "nz" => nz, "degree" => p,
            "dt" => dt, "nt" => nt, "T_end" => times[end], "elapsed_s" => elapsed,
            "dissipative" => dissipative, "drift_E" => drift_E, "drift_M" => drift_M,
            "dS" => dS, "min_density" => min_n, "min_temperature" => min_T, "dR_cm" => dR
        );
        xs = ms.Rs, ys = ms.Zs,
        snapshots = Dict{String, Array{Float64}}(
            "n_init" => n_frames[1],
            "n_final" => n_frames[end],
            "T_final" => T_frames[end],
            "Phi_final" => Phi_frames[end]
        )
    )

    snap_path = joinpath(opts.results_dir, "$(name)_snapshots.png")
    save_evolution_snapshots(
        snap_path, ms.Rs, ms.Zs, frame_times,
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
    dH_vec = abs.(H_vec .- H_vec[1]) ./ max(abs(H_vec[1]), 1e-15)
    dM_vec = abs.(M_vec .- M_vec[1]) ./ max(abs(M_vec[1]), 1e-15)
    dS_vec = S_vec .- S_vec[1]
    save_invariants_summary_figure(
        inv_path, times,
        NamedTuple[
            (;
                title = "Exact First Law & Mass Conservation",
                ylabel = "|ΔI(t)| / |I₀|",
                log_abs = true,
                series = [
                    (; label = "Total Energy H", values = dH_vec),
                    (; label = "Total Mass M", values = dM_vec)
                ]
            ),
            (;
                title = dissipative ? "Entropy Production ΔS(t) ≥ 0" :
                        "Entropy Conservation ΔS(t)",
                ylabel = "S(t) − S₀",
                log_abs = false,
                series = [(; label = "ΔS(t)", values = dS_vec)]
            )
        ];
        suptitle = "$title — Thermodynamic Budget"
    )

    mp4_path = nothing
    if opts.animate
        mp4_path = joinpath(opts.results_dir, "$(name).mp4")
        render_fields_animation(
            mp4_path, ms.Rs, ms.Zs, frame_times,
            NamedTuple[
                (; label = "Density n (with Φ contours)", frames = n_frames,
                    colormap = :viridis, symmetric = false, overlay = Phi_frames),
                (; label = "Temperature T (eV)", frames = T_frames,
                    colormap = :inferno, symmetric = false, overlay = nothing),
                (; label = "Streamfunction Φ", frames = Phi_frames,
                    colormap = :RdBu, symmetric = true, overlay = nothing)
            ],
            k -> @sprintf("%s (%dx%d, p=%d)  |  t = %.2f  |  ΔH/H₀ = %.1e  |  ΔS = %+.2e",
                title, nr, nz, p, frame_times[k],
                abs(frame_H[k] - frame_H[1]) / max(abs(frame_H[1]), 1e-15),
                frame_S[k] - frame_S[1]);
            fps = opts.fps, xlabel = "R (m)", ylabel = "Z (m)"
        )
    end

    return (;
        name, title, grid = "$(nr)x$(nz) (p=$p)", dt, nt, T_end = times[end],
        elapsed, total_newton, dissipative, note, drift_E, drift_M, dS,
        min_n, min_T, dR, csv_path, h5_path, snap_path, inv_path, mp4_path
    )
end

function _run_jorek_vs_toroidal(opts)
    name = "single_blob_jorek_vs_toroidal"
    title = "Metriplectic JOREK vs Non-Metriplectic Toroidal MHD"
    nr = something(opts.nx, opts.high_resolution ? 24 : 16)
    nz = something(opts.ny, opts.high_resolution ? 24 : 16)
    p = something(opts.degree, 2)
    dt = something(opts.dt, 0.015)
    nt = something(opts.nt, 30)
    frame_stride = max(1, opts.frame_stride)
    eta = 5e-3

    mR = UniformMesh(nr, 9.5 .. 10.5)
    mZ = UniformMesh(nz, -0.5 .. 0.5)
    blobs = ((9.85, 0.0, 0.16, 0.8, 6.0),)

    m_mt = MetriplecticMHDPotential(mR, mZ, p; dissipation = JorekViscosity(eta; order = 1))
    u_mt0 = blob_metriplectic_mhd(m_mt; blobs = blobs, phi0 = 0.05)

    m_tor = ToroidalMHDPotential(mR, mZ, p; dissipation = ToroidalMHDDissipation(0.0, eta, 0.0))
    u_tor0 = blob_toroidal_mhd(m_tor; blobs = blobs, phi0 = 0.05)

    c_mt = init_integrator(
        m_mt, MetriplecticStrangSplitting(; viscous_substep = true), u_mt0, dt;
        linsolve = _mt_make_linsolve(m_mt),
        predictor = LinearExtrapolation(),
        f_abstol = 1e-12,
        max_iterations = 25
    )
    c_tor = init_integrator(
        m_tor, DiscreteGradient(), u_tor0, dt;
        linsolve = make_flexible_gmres(ToroidalMHDPreconditioner(m_tor)),
        predictor = LinearExtrapolation(),
        f_abstol = 1e-12,
        max_iterations = 25
    )

    ms = MetriplecticSampler(m_mt, opts.plot_grid, opts.plot_grid)
    ts = ToroidalSampler(m_tor, opts.plot_grid, opts.plot_grid)

    times = Vector{Float64}(undef, nt + 1)
    H_mt = Vector{Float64}(undef, nt + 1)
    K_mt = Vector{Float64}(undef, nt + 1)
    S_mt = Vector{Float64}(undef, nt + 1)
    M_mt = Vector{Float64}(undef, nt + 1)
    H_tor = Vector{Float64}(undef, nt + 1)
    K_tor = Vector{Float64}(undef, nt + 1)
    min_n_vec = Vector{Float64}(undef, nt + 1)
    min_T_vec = Vector{Float64}(undef, nt + 1)

    frame_times = Float64[]
    n_mt_frames = Matrix{Float64}[]
    n_tor_frames = Matrix{Float64}[]
    Phi_mt_frames = Matrix{Float64}[]

    iv_mt0 = invariants(m_mt, u_mt0)
    iv_tor0 = invariants(m_tor, u_tor0)
    sm0 = sample_metriplectic_state(m_mt, u_mt0, ms)
    st0 = sample_toroidal_state(m_tor, u_tor0, ts)

    times[1] = 0.0
    H_mt[1] = iv_mt0.energy
    K_mt[1] = iv_mt0.kinetic_energy
    S_mt[1] = iv_mt0.entropy
    M_mt[1] = iv_mt0.mass
    H_tor[1] = iv_tor0.energy
    K_tor[1] = iv_tor0.kinetic_energy
    min_n_vec[1] = iv_mt0.min_density
    min_T_vec[1] = iv_mt0.min_temperature

    push!(frame_times, 0.0)
    push!(n_mt_frames, sm0.n)
    push!(n_tor_frames, st0.n)
    push!(Phi_mt_frames, sm0.Phi)

    u_mt = copy(u_mt0)
    u_tor = copy(u_tor0)
    total_newton = 0
    t_start = time()
    for step_idx in 1:nt
        rm = step!(u_mt, c_mt)
        rm.code == SUCCESS ||
            error("metriplectic_mhd_examples ($name): metriplectic step $step_idx failed with $(rm.code)")
        rt = step!(u_tor, c_tor)
        rt.code == SUCCESS ||
            error("metriplectic_mhd_examples ($name): toroidal step $step_idx failed with $(rt.code)")
        total_newton += Int(rm.iterations) + Int(rt.iterations)

        k = step_idx + 1
        t_cur = step_idx * dt
        ivm = invariants(m_mt, u_mt)
        ivt = invariants(m_tor, u_tor)
        times[k] = t_cur
        H_mt[k] = ivm.energy
        K_mt[k] = ivm.kinetic_energy
        S_mt[k] = ivm.entropy
        M_mt[k] = ivm.mass
        H_tor[k] = ivt.energy
        K_tor[k] = ivt.kinetic_energy
        min_n_vec[k] = ivm.min_density
        min_T_vec[k] = ivm.min_temperature

        if step_idx % frame_stride == 0 || step_idx == nt
            sm = sample_metriplectic_state(m_mt, u_mt, ms)
            st = sample_toroidal_state(m_tor, u_tor, ts)
            push!(frame_times, t_cur)
            push!(n_mt_frames, sm.n)
            push!(n_tor_frames, st.n)
            push!(Phi_mt_frames, sm.Phi)
        end
    end
    elapsed = time() - t_start

    drift_E = max_rel_drift_strict(H_mt)
    drift_E_tor = (H_tor[end] - H_tor[1]) / max(abs(H_tor[1]), 1e-15)
    drift_M = max_rel_drift_strict(M_mt)
    dS = S_mt[end] - S_mt[1]
    min_n = minimum(min_n_vec)
    min_T = minimum(min_T_vec)
    dR = _mt_blob_rcm(ms.Rs, n_mt_frames[end], m_mt.n_bg) -
         _mt_blob_rcm(ms.Rs, n_mt_frames[1], m_mt.n_bg)

    drift_E < 1e-10 ||
        error("metriplectic_mhd_examples ($name): metriplectic First Law drift ($drift_E)")
    dS > 0.0 ||
        error("metriplectic_mhd_examples ($name): metriplectic Second Law failed (dS=$dS)")
    H_tor[end] < H_tor[1] ||
        error("metriplectic_mhd_examples ($name): non-metriplectic toroidal control did not lose energy")

    csv_path = joinpath(opts.runs_dir, "$(name)_trace.csv")
    save_traces_csv(
        csv_path, times,
        [
            "H_metriplectic" => H_mt,
            "H_toroidal" => H_tor,
            "K_metriplectic" => K_mt,
            "K_toroidal" => K_tor,
            "S_metriplectic" => S_mt,
            "M_metriplectic" => M_mt
        ]
    )

    h5_path = joinpath(opts.runs_dir, "$(name).h5")
    save_diagnostics_h5(
        h5_path, times,
        Dict(
            "H_metriplectic" => H_mt,
            "H_toroidal" => H_tor,
            "K_metriplectic" => K_mt,
            "K_toroidal" => K_tor,
            "S_metriplectic" => S_mt
        ),
        Dict{String, Any}(
            "example" => name, "nr" => nr, "nz" => nz, "degree" => p,
            "dt" => dt, "nt" => nt, "T_end" => times[end], "elapsed_s" => elapsed,
            "eta" => eta, "drift_E" => drift_E, "drift_E_toroidal" => drift_E_tor,
            "drift_M" => drift_M, "dS" => dS, "dR_cm" => dR
        );
        xs = ms.Rs, ys = ms.Zs,
        snapshots = Dict{String, Array{Float64}}(
            "n_mt_final" => n_mt_frames[end],
            "n_tor_final" => n_tor_frames[end]
        )
    )

    snap_path = joinpath(opts.results_dir, "$(name)_snapshots.png")
    save_evolution_snapshots(
        snap_path, ms.Rs, ms.Zs, frame_times,
        NamedTuple[
            (; label = "n Metriplectic JOREK", frames = n_mt_frames,
                colormap = :viridis, symmetric = false, overlay = Phi_mt_frames),
            (; label = "n Non-Metriplectic Toroidal", frames = n_tor_frames,
                colormap = :viridis, symmetric = false, overlay = nothing)
        ];
        suptitle = "$title — $(nr)×$(nz), p=$p, η=$eta",
        xlabel = "R (m)", ylabel = "Z (m)"
    )

    inv_path = joinpath(opts.results_dir, "$(name)_invariants.png")
    dH_mt = abs.(H_mt .- H_mt[1]) ./ max(abs(H_mt[1]), 1e-15)
    dH_tor = abs.(H_tor .- H_tor[1]) ./ max(abs(H_tor[1]), 1e-15)
    save_invariants_summary_figure(
        inv_path, times,
        NamedTuple[
            (;
                title = "Total Energy Drift: Metriplectic vs Non-Metriplectic",
                ylabel = "|ΔH(t)| / |H₀|",
                log_abs = true,
                series = [
                    (; label = "Metriplectic JOREK (exact H)", values = dH_mt),
                    (; label = "Toroidal MHD (no heating)", values = dH_tor)
                ]
            ),
            (;
                title = "Metriplectic Entropy Production ΔS(t)",
                ylabel = "S(t) − S₀",
                log_abs = false,
                series = [(; label = "ΔS(t) > 0", values = S_mt .- S_mt[1])]
            )
        ];
        suptitle = "$title — First & Second Law Contrast"
    )

    mp4_path = nothing
    if opts.animate
        mp4_path = joinpath(opts.results_dir, "$(name).mp4")
        render_fields_animation(
            mp4_path, ms.Rs, ms.Zs, frame_times,
            NamedTuple[
                (; label = "Density n — Metriplectic JOREK", frames = n_mt_frames,
                    colormap = :viridis, symmetric = false, overlay = Phi_mt_frames),
                (; label = "Density n — Non-Metriplectic Toroidal", frames = n_tor_frames,
                    colormap = :viridis, symmetric = false, overlay = nothing)
            ],
            k -> @sprintf("%s  |  t = %.2f", title, frame_times[k]);
            fps = opts.fps, xlabel = "R (m)", ylabel = "Z (m)"
        )
    end

    note = @sprintf("η=%.1e; tor ΔH/H₀=%.2e", eta, drift_E_tor)
    return (;
        name, title, grid = "$(nr)x$(nz) (p=$p)", dt, nt, T_end = times[end],
        elapsed, total_newton, dissipative = true, note, drift_E, drift_M, dS,
        min_n, min_T, dR, csv_path, h5_path, snap_path, inv_path, mp4_path
    )
end

function _run_newtonian_onsager_ab(opts)
    name = "single_blob_newtonian_onsager"
    title = "Newtonian + Onsager Diffusion (Type A vs Type B)"
    nr = something(opts.nx, opts.high_resolution ? 16 : 10)
    nz = something(opts.ny, opts.high_resolution ? 16 : 10)
    p = something(opts.degree, 2)
    dt = something(opts.dt, 0.01)
    nt = something(opts.nt, 12)
    frame_stride = max(1, opts.frame_stride)

    mR = UniformMesh(nr, 9.5 .. 10.5)
    mZ = UniformMesh(nz, -0.5 .. 0.5)
    blobs = ((9.90, 0.0, 0.18, 0.6, 4.0),)

    diss_A = CompositeDissipation(
        NewtonianViscosity(0.01, 0.005),
        OnsagerDiffusion(0.01, 0.005; coupling = :type_a, cross_coupling = :fickian)
    )
    diss_B = CompositeDissipation(
        NewtonianViscosity(0.01, 0.005),
        OnsagerDiffusion(0.01, 0.005; coupling = :type_b, cross_coupling = :fickian)
    )
    mA = MetriplecticMHDPotential(mR, mZ, p; dissipation = diss_A)
    mB = MetriplecticMHDPotential(mR, mZ, p; dissipation = diss_B)
    uA0 = blob_metriplectic_mhd(mA; blobs = blobs, phi0 = 0.04)
    uB0 = blob_metriplectic_mhd(mB; blobs = blobs, phi0 = 0.04)

    cA = init_integrator(
        mA, DiscreteGradient(), uA0, dt;
        linsolve = _mt_make_linsolve(mA),
        predictor = LinearExtrapolation(),
        f_abstol = 1e-12,
        max_iterations = 25
    )
    cB = init_integrator(
        mB, DiscreteGradient(), uB0, dt;
        linsolve = _mt_make_linsolve(mB),
        predictor = LinearExtrapolation(),
        f_abstol = 1e-12,
        max_iterations = 25
    )

    ms = MetriplecticSampler(mA, opts.plot_grid, opts.plot_grid)

    times = Vector{Float64}(undef, nt + 1)
    HA = Vector{Float64}(undef, nt + 1)
    HB = Vector{Float64}(undef, nt + 1)
    MA = Vector{Float64}(undef, nt + 1)
    MB = Vector{Float64}(undef, nt + 1)
    SA = Vector{Float64}(undef, nt + 1)
    SB = Vector{Float64}(undef, nt + 1)
    KA = Vector{Float64}(undef, nt + 1)
    KB = Vector{Float64}(undef, nt + 1)
    min_n_vec = Vector{Float64}(undef, nt + 1)
    min_T_vec = Vector{Float64}(undef, nt + 1)

    frame_times = Float64[]
    nA_frames = Matrix{Float64}[]
    nB_frames = Matrix{Float64}[]
    PhiA_frames = Matrix{Float64}[]

    ivA0 = invariants(mA, uA0)
    ivB0 = invariants(mB, uB0)
    sA0 = sample_metriplectic_state(mA, uA0, ms)
    sB0 = sample_metriplectic_state(mB, uB0, ms)
    times[1] = 0.0
    HA[1] = ivA0.energy
    HB[1] = ivB0.energy
    MA[1] = ivA0.mass
    MB[1] = ivB0.mass
    SA[1] = ivA0.entropy
    SB[1] = ivB0.entropy
    KA[1] = ivA0.kinetic_energy
    KB[1] = ivB0.kinetic_energy
    min_n_vec[1] = min(ivA0.min_density, ivB0.min_density)
    min_T_vec[1] = min(ivA0.min_temperature, ivB0.min_temperature)
    push!(frame_times, 0.0)
    push!(nA_frames, sA0.n)
    push!(nB_frames, sB0.n)
    push!(PhiA_frames, sA0.Phi)

    uA = copy(uA0)
    uB = copy(uB0)
    total_newton = 0
    t_start = time()
    for step_idx in 1:nt
        rA = step!(uA, cA)
        rA.code == SUCCESS ||
            error("metriplectic_mhd_examples ($name): Type A step $step_idx failed with $(rA.code)")
        rB = step!(uB, cB)
        rB.code == SUCCESS ||
            error("metriplectic_mhd_examples ($name): Type B step $step_idx failed with $(rB.code)")
        total_newton += Int(rA.iterations) + Int(rB.iterations)

        k = step_idx + 1
        t_cur = step_idx * dt
        ivA = invariants(mA, uA)
        ivB = invariants(mB, uB)
        times[k] = t_cur
        HA[k] = ivA.energy
        HB[k] = ivB.energy
        MA[k] = ivA.mass
        MB[k] = ivB.mass
        SA[k] = ivA.entropy
        SB[k] = ivB.entropy
        KA[k] = ivA.kinetic_energy
        KB[k] = ivB.kinetic_energy
        min_n_vec[k] = min(ivA.min_density, ivB.min_density)
        min_T_vec[k] = min(ivA.min_temperature, ivB.min_temperature)

        if step_idx % frame_stride == 0 || step_idx == nt
            sA = sample_metriplectic_state(mA, uA, ms)
            sB = sample_metriplectic_state(mB, uB, ms)
            push!(frame_times, t_cur)
            push!(nA_frames, sA.n)
            push!(nB_frames, sB.n)
            push!(PhiA_frames, sA.Phi)
        end
    end
    elapsed = time() - t_start

    drift_E = max(max_rel_drift_strict(HA), max_rel_drift_strict(HB))
    drift_M = max(max_rel_drift_strict(MA), max_rel_drift_strict(MB))
    dS = min(SA[end] - SA[1], SB[end] - SB[1])
    min_n = minimum(min_n_vec)
    min_T = minimum(min_T_vec)
    dR = _mt_blob_rcm(ms.Rs, nA_frames[end], mA.n_bg) -
         _mt_blob_rcm(ms.Rs, nA_frames[1], mA.n_bg)

    (drift_E < 1e-10 && drift_M < 1e-11 && dS > 0.0) ||
        error("metriplectic_mhd_examples ($name): thermodynamic check failed (dH=$drift_E, dM=$drift_M, dS=$dS)")

    csv_path = joinpath(opts.runs_dir, "$(name)_trace.csv")
    save_traces_csv(
        csv_path, times,
        [
            "H_typeA" => HA, "H_typeB" => HB,
            "K_typeA" => KA, "K_typeB" => KB,
            "S_typeA" => SA, "S_typeB" => SB,
            "M_typeA" => MA, "M_typeB" => MB
        ]
    )

    h5_path = joinpath(opts.runs_dir, "$(name).h5")
    save_diagnostics_h5(
        h5_path, times,
        Dict(
            "H_typeA" => HA, "H_typeB" => HB,
            "K_typeA" => KA, "K_typeB" => KB,
            "S_typeA" => SA, "S_typeB" => SB
        ),
        Dict{String, Any}(
            "example" => name, "nr" => nr, "nz" => nz, "degree" => p,
            "dt" => dt, "nt" => nt, "T_end" => times[end], "elapsed_s" => elapsed,
            "drift_E" => drift_E, "drift_M" => drift_M, "dS_min" => dS, "dR_cm" => dR
        );
        xs = ms.Rs, ys = ms.Zs,
        snapshots = Dict{String, Array{Float64}}(
            "n_typeA_final" => nA_frames[end],
            "n_typeB_final" => nB_frames[end]
        )
    )

    snap_path = joinpath(opts.results_dir, "$(name)_snapshots.png")
    save_evolution_snapshots(
        snap_path, ms.Rs, ms.Zs, frame_times,
        NamedTuple[
            (; label = "Density n (Type A: ϖ-fixed)", frames = nA_frames,
                colormap = :viridis, symmetric = false, overlay = PhiA_frames),
            (; label = "Density n (Type B: v-fixed)", frames = nB_frames,
                colormap = :viridis, symmetric = false, overlay = nothing)
        ];
        suptitle = "$title — $(nr)×$(nz), p=$p",
        xlabel = "R (m)", ylabel = "Z (m)"
    )

    inv_path = joinpath(opts.results_dir, "$(name)_invariants.png")
    dHA = abs.(HA .- HA[1]) ./ max(abs(HA[1]), 1e-15)
    dHB = abs.(HB .- HB[1]) ./ max(abs(HB[1]), 1e-15)
    save_invariants_summary_figure(
        inv_path, times,
        NamedTuple[
            (;
                title = "Exact First Law (Type A & Type B)",
                ylabel = "|ΔH(t)| / |H₀|",
                log_abs = true,
                series = [
                    (; label = "Type A", values = dHA),
                    (; label = "Type B", values = dHB)
                ]
            ),
            (;
                title = "Entropy Production ΔS(t) ≥ 0",
                ylabel = "S(t) − S₀",
                log_abs = false,
                series = [
                    (; label = "Type A", values = SA .- SA[1]),
                    (; label = "Type B", values = SB .- SB[1])
                ]
            )
        ];
        suptitle = "$title — Thermodynamic Budgets"
    )

    mp4_path = nothing
    if opts.animate
        mp4_path = joinpath(opts.results_dir, "$(name).mp4")
        render_fields_animation(
            mp4_path, ms.Rs, ms.Zs, frame_times,
            NamedTuple[
                (; label = "Density n — Type A", frames = nA_frames,
                    colormap = :viridis, symmetric = false, overlay = PhiA_frames),
                (; label = "Density n — Type B", frames = nB_frames,
                    colormap = :viridis, symmetric = false, overlay = nothing)
            ],
            k -> @sprintf("%s  |  t = %.2f", title, frame_times[k]);
            fps = opts.fps, xlabel = "R (m)", ylabel = "Z (m)"
        )
    end

    return (;
        name, title, grid = "$(nr)x$(nz) (p=$p)", dt, nt, T_end = times[end],
        elapsed, total_newton, dissipative = true,
        note = "NS+Onsager Type A & B", drift_E, drift_M, dS,
        min_n, min_T, dR, csv_path, h5_path, snap_path, inv_path, mp4_path
    )
end

function _run_augmented_clebsch_case(opts)
    name = "single_blob_augmented_clebsch"
    title = "Dissipative Augmented Clebsch vs Potential"
    nr = something(opts.nx, opts.high_resolution ? 14 : 8)
    nz = something(opts.ny, opts.high_resolution ? 14 : 8)
    p = something(opts.degree, 2)
    dt = something(opts.dt, 0.01)
    nt = something(opts.nt, 10)
    frame_stride = max(1, opts.frame_stride)

    mR = UniformMesh(nr, 9.5 .. 10.5)
    mZ = UniformMesh(nz, -0.5 .. 0.5)
    blobs = ((9.90, 0.0, 0.18, 0.6, 4.0),)
    diss = CompositeDissipation(
        JorekViscosity(0.01; order = 1),
        OnsagerDiffusion(0.01, 0.005; coupling = :type_b, cross_coupling = :fickian)
    )

    m_aug = MetriplecticMHDAugmentedClebsch(mR, mZ, p; dissipation = diss)
    m_pot = MetriplecticMHDPotential(mR, mZ, p; dissipation = diss)
    u_aug0 = blob_metriplectic_mhd(m_aug; blobs = blobs, phi0 = 0.04)
    u_pot0 = blob_metriplectic_mhd(m_pot; blobs = blobs, phi0 = 0.04)

    c_aug = init_integrator(
        m_aug, DiscreteGradient(), u_aug0, dt;
        linsolve = _mt_make_linsolve(m_aug),
        predictor = LinearExtrapolation(),
        f_abstol = 1e-12,
        max_iterations = 25
    )
    c_pot = init_integrator(
        m_pot, DiscreteGradient(), u_pot0, dt;
        linsolve = _mt_make_linsolve(m_pot),
        predictor = LinearExtrapolation(),
        f_abstol = 1e-12,
        max_iterations = 25
    )

    ms = MetriplecticSampler(m_pot, opts.plot_grid, opts.plot_grid)

    times = Vector{Float64}(undef, nt + 1)
    H_aug = Vector{Float64}(undef, nt + 1)
    H_pot = Vector{Float64}(undef, nt + 1)
    M_aug = Vector{Float64}(undef, nt + 1)
    S_aug = Vector{Float64}(undef, nt + 1)
    S_pot = Vector{Float64}(undef, nt + 1)
    jac_mean = Vector{Float64}(undef, nt + 1)
    min_n_vec = Vector{Float64}(undef, nt + 1)
    min_T_vec = Vector{Float64}(undef, nt + 1)

    frame_times = Float64[]
    n_aug_frames = Matrix{Float64}[]
    n_pot_frames = Matrix{Float64}[]
    Phi_aug_frames = Matrix{Float64}[]

    iva0 = invariants(m_aug, u_aug0)
    ivp0 = invariants(m_pot, u_pot0)
    sa0 = sample_metriplectic_state(m_aug, u_aug0, ms)
    sp0 = sample_metriplectic_state(m_pot, u_pot0, ms)

    times[1] = 0.0
    H_aug[1] = iva0.energy
    H_pot[1] = ivp0.energy
    M_aug[1] = iva0.mass
    S_aug[1] = iva0.entropy
    S_pot[1] = ivp0.entropy
    jac_mean[1] = iva0.label_jacobian_mean
    min_n_vec[1] = min(iva0.min_density, ivp0.min_density)
    min_T_vec[1] = min(iva0.min_temperature, ivp0.min_temperature)
    push!(frame_times, 0.0)
    push!(n_aug_frames, sa0.n)
    push!(n_pot_frames, sp0.n)
    push!(Phi_aug_frames, sa0.Phi)

    u_aug = copy(u_aug0)
    u_pot = copy(u_pot0)
    total_newton = 0
    t_start = time()
    for step_idx in 1:nt
        ra = step!(u_aug, c_aug)
        ra.code == SUCCESS ||
            error("metriplectic_mhd_examples ($name): aug Clebsch step $step_idx failed with $(ra.code)")
        rp = step!(u_pot, c_pot)
        rp.code == SUCCESS ||
            error("metriplectic_mhd_examples ($name): potential step $step_idx failed with $(rp.code)")
        total_newton += Int(ra.iterations) + Int(rp.iterations)

        k = step_idx + 1
        t_cur = step_idx * dt
        iva = invariants(m_aug, u_aug)
        ivp = invariants(m_pot, u_pot)
        times[k] = t_cur
        H_aug[k] = iva.energy
        H_pot[k] = ivp.energy
        M_aug[k] = iva.mass
        S_aug[k] = iva.entropy
        S_pot[k] = ivp.entropy
        jac_mean[k] = iva.label_jacobian_mean
        min_n_vec[k] = min(iva.min_density, ivp.min_density)
        min_T_vec[k] = min(iva.min_temperature, ivp.min_temperature)

        if step_idx % frame_stride == 0 || step_idx == nt
            sa = sample_metriplectic_state(m_aug, u_aug, ms)
            sp = sample_metriplectic_state(m_pot, u_pot, ms)
            push!(frame_times, t_cur)
            push!(n_aug_frames, sa.n)
            push!(n_pot_frames, sp.n)
            push!(Phi_aug_frames, sa.Phi)
        end
    end
    elapsed = time() - t_start

    drift_E_aug = max_rel_drift_strict(H_aug)
    drift_E_pot = max_rel_drift_strict(H_pot)
    drift_E = max(drift_E_aug, drift_E_pot)
    drift_M = max_rel_drift_strict(M_aug)
    dS = S_aug[end] - S_aug[1]
    min_n = minimum(min_n_vec)
    min_T = minimum(min_T_vec)
    dR = _mt_blob_rcm(ms.Rs, n_aug_frames[end], m_aug.n_bg) -
         _mt_blob_rcm(ms.Rs, n_aug_frames[1], m_aug.n_bg)

    (drift_E_pot < 1e-10 && drift_E_aug < 5e-5 && drift_M < 1e-11 && dS > 0.0) ||
        error("metriplectic_mhd_examples ($name): thermodynamic check failed " *
              "(dH_pot=$drift_E_pot, dH_aug=$drift_E_aug, dM=$drift_M, dS=$dS)")

    csv_path = joinpath(opts.runs_dir, "$(name)_trace.csv")
    save_traces_csv(
        csv_path, times,
        [
            "H_aug_clebsch" => H_aug,
            "H_potential" => H_pot,
            "S_aug_clebsch" => S_aug,
            "S_potential" => S_pot,
            "M_aug_clebsch" => M_aug,
            "label_jacobian_mean" => jac_mean
        ]
    )

    h5_path = joinpath(opts.runs_dir, "$(name).h5")
    save_diagnostics_h5(
        h5_path, times,
        Dict(
            "H_aug_clebsch" => H_aug,
            "H_potential" => H_pot,
            "S_aug_clebsch" => S_aug,
            "S_potential" => S_pot,
            "label_jacobian_mean" => jac_mean
        ),
        Dict{String, Any}(
            "example" => name, "nr" => nr, "nz" => nz, "degree" => p,
            "dt" => dt, "nt" => nt, "T_end" => times[end], "elapsed_s" => elapsed,
            "drift_E" => drift_E, "drift_M" => drift_M, "dS" => dS, "dR_cm" => dR
        );
        xs = ms.Rs, ys = ms.Zs,
        snapshots = Dict{String, Array{Float64}}(
            "n_aug_final" => n_aug_frames[end],
            "n_pot_final" => n_pot_frames[end]
        )
    )

    snap_path = joinpath(opts.results_dir, "$(name)_snapshots.png")
    save_evolution_snapshots(
        snap_path, ms.Rs, ms.Zs, frame_times,
        NamedTuple[
            (; label = "Density n — Augmented Clebsch", frames = n_aug_frames,
                colormap = :viridis, symmetric = false, overlay = Phi_aug_frames),
            (; label = "Density n — Potential", frames = n_pot_frames,
                colormap = :viridis, symmetric = false, overlay = nothing)
        ];
        suptitle = "$title — $(nr)×$(nz), p=$p",
        xlabel = "R (m)", ylabel = "Z (m)"
    )

    inv_path = joinpath(opts.results_dir, "$(name)_invariants.png")
    dHa = abs.(H_aug .- H_aug[1]) ./ max(abs(H_aug[1]), 1e-15)
    dHp = abs.(H_pot .- H_pot[1]) ./ max(abs(H_pot[1]), 1e-15)
    save_invariants_summary_figure(
        inv_path, times,
        NamedTuple[
            (;
                title = "Exact First Law (Augmented Clebsch & Potential)",
                ylabel = "|ΔH(t)| / |H₀|",
                log_abs = true,
                series = [
                    (; label = "Augmented Clebsch", values = dHa),
                    (; label = "Potential", values = dHp)
                ]
            ),
            (;
                title = "Entropy Production ΔS(t)",
                ylabel = "S(t) − S₀",
                log_abs = false,
                series = [
                    (; label = "Augmented Clebsch", values = S_aug .- S_aug[1]),
                    (; label = "Potential", values = S_pot .- S_pot[1])
                ]
            )
        ];
        suptitle = "$title — Conservation & Entropy"
    )

    mp4_path = nothing
    if opts.animate
        mp4_path = joinpath(opts.results_dir, "$(name).mp4")
        render_fields_animation(
            mp4_path, ms.Rs, ms.Zs, frame_times,
            NamedTuple[
                (; label = "Density n — Augmented Clebsch", frames = n_aug_frames,
                    colormap = :viridis, symmetric = false, overlay = Phi_aug_frames),
                (; label = "Density n — Potential", frames = n_pot_frames,
                    colormap = :viridis, symmetric = false, overlay = nothing)
            ],
            k -> @sprintf("%s  |  t = %.2f", title, frame_times[k]);
            fps = opts.fps, xlabel = "R (m)", ylabel = "Z (m)"
        )
    end

    return (;
        name, title, grid = "$(nr)x$(nz) (p=$p)", dt, nt, T_end = times[end],
        elapsed, total_newton, dissipative = true,
        note = "AugClebsch JOREK+Onsager", drift_E, drift_M, dS,
        min_n, min_T, dR, csv_path, h5_path, snap_path, inv_path, mp4_path
    )
end

function run_metriplectic_mhd_examples(opts)
    mkpath(opts.runs_dir)
    mkpath(opts.results_dir)
    results = NamedTuple[]

    for name in opts.selected
        if name == "single_blob_ideal"
            nr = something(opts.nx, opts.high_resolution ? 24 : 16)
            nz = something(opts.ny, opts.high_resolution ? 24 : 16)
            p = something(opts.degree, 2)
            dt = something(opts.dt, 0.015)
            nt = something(opts.nt, 30)
            mR = UniformMesh(nr, 9.5 .. 10.5)
            mZ = UniformMesh(nz, -0.5 .. 0.5)
            mod = MetriplecticMHDPotential(mR, mZ, p)
            u0 = blob_metriplectic_mhd(mod; blobs = ((9.85, 0.0, 0.16, 0.8, 6.0),), phi0 = 0.0)
            push!(results,
                _run_single_metriplectic_trajectory(
                    name, "Ideal Metriplectic Single-Blob Interchange",
                    mod, u0, DiscreteGradient(), opts;
                    nr, nz, p, dt, nt, dissipative = false,
                    note = "ideal DiscreteGradient"
                ))
        elseif name == "single_blob_jorek_vs_toroidal"
            push!(results, _run_jorek_vs_toroidal(opts))
        elseif name == "single_blob_newtonian_onsager"
            push!(results, _run_newtonian_onsager_ab(opts))
        elseif name == "single_blob_mdb"
            nr = something(opts.nx, opts.high_resolution ? 16 : 10)
            nz = something(opts.ny, opts.high_resolution ? 16 : 10)
            p = something(opts.degree, 2)
            dt = something(opts.dt, 0.01)
            nt = something(opts.nt, 15)
            mR = UniformMesh(nr, 9.5 .. 10.5)
            mZ = UniformMesh(nz, -0.5 .. 0.5)
            wall_alpha(R, Z) = 2e-6 * sin(pi * (R - 9.5))^2 * sin(pi * (Z + 0.5))^2
            mod = MetriplecticMHDPotential(
                mR, mZ, p; dissipation = MetriplecticDoubleBracket(wall_alpha))
            u0 = blob_metriplectic_mhd(
                mod; blobs = ((9.88, 0.02, 0.18, 0.6, 4.0),), phi0 = 0.04)
            push!(results,
                _run_single_metriplectic_trajectory(
                    name, "Metriplectic Double-Bracket Relaxation",
                    mod, u0, DiscreteGradient(), opts;
                    nr, nz, p, dt, nt, dissipative = true,
                    note = "wall-vanishing MDB"
                ))
        elseif name == "single_blob_augmented_clebsch"
            push!(results, _run_augmented_clebsch_case(opts))
        elseif name == "multi_blob_metriplectic"
            nr = something(opts.nx, opts.high_resolution ? 20 : 14)
            nz = something(opts.ny, opts.high_resolution ? 20 : 14)
            p = something(opts.degree, 2)
            dt = something(opts.dt, 0.01)
            nt = something(opts.nt, 20)
            mR = UniformMesh(nr, 9.5 .. 10.5)
            mZ = UniformMesh(nz, -0.5 .. 0.5)
            diss = CompositeDissipation(
                JorekViscosity(5e-3; order = 1),
                OnsagerDiffusion(2e-3, 4e-3; coupling = :type_b, cross_coupling = :fickian)
            )
            mod = MetriplecticMHDPotential(mR, mZ, p; dissipation = diss)
            u0 = multi_blob_metriplectic_mhd(mod; n_blobs = 3, seed = 42, phi0 = 0.02)
            push!(results,
                _run_single_metriplectic_trajectory(
                    name, "Multi-Blob Metriplectic Interchange",
                    mod, u0, DiscreteGradient(), opts;
                    nr, nz, p, dt, nt, dissipative = true,
                    note = "3-blob JOREK+Onsager B"
                ))
        else
            throw(ArgumentError("metriplectic_mhd_examples: unknown example $name"))
        end
    end

    md_path = joinpath(opts.results_dir, "metriplectic_mhd_summary.md")
    open(md_path, "w") do io
        println(io, "# Metriplectic Reduced MHD Examples\n")
        println(io,
            "| Example | Grid | dt | Steps | T_end | Wall (s) | ΔH/H₀ | ΔM/M₀ | ΔS | min n | min T | Notes |")
        println(io, "|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|")
        for r in results
            @printf(io,
                "| `%s` | %s | %.4g | %d | %.2f | %.2f | %.2e | %.2e | %+.2e | %.4f | %.4f | %s |\n",
                r.name, r.grid, r.dt, r.nt, r.T_end, r.elapsed,
                r.drift_E, r.drift_M, r.dS, r.min_n, r.min_T, r.note)
        end
    end

    return (; results, md_path)
end

if !@isdefined(_IN_RUN_ALL_EXAMPLES)
    function main(args::AbstractVector{<:AbstractString} = ARGS)
        opts = parse_metriplectic_mhd_args(args)
        out = run_metriplectic_mhd_examples(opts)
        println("Metriplectic MHD examples completed:")
        for r in out.results
            @printf("  %-30s %-14s T=%5.2f  time=%5.1fs  dH=%.2e  dS=%+.2e  min_n=%.4f  min_T=%.3f\n",
                r.name, r.grid, r.T_end, r.elapsed, r.drift_E, r.dS, r.min_n, r.min_T)
        end
        return out
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
