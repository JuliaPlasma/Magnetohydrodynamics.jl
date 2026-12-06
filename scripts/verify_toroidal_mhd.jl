# Verification driver for axisymmetric toroidal MHD models:
# 1. Ideal ToroidalMHDPotential discrete conservation under DiscreteGradient();
# 2. ToroidalMHDClebsch to ToroidalMHDPotential weak momentum-map equivalence;
# 3. Dissipative multi-blob ToroidalMHDPotential evolution with wall pinning,
#    viscous Schur ToroidalMHDPreconditioner + flexible GMRES, and positivity diagnostics.

using CairoMakie
using GeometricSolvers
using HDF5
using LinearAlgebra
using Magnetohydrodynamics
using SimpleSplines

function parse_toroidal_args(args::AbstractVector{<:AbstractString})
    runs_dir = joinpath(pwd(), "runs")
    results_dir = joinpath(pwd(), "results")
    nr = 16
    nz = 16
    degree = 2
    nt = 10
    dt = 0.005
    n_blobs = 3
    seed = 42
    D = 2e-4
    eta = 5e-4
    chi = 2e-4

    known_flags = (
        "--runs-dir",
        "--results-dir",
        "--nr",
        "--nz",
        "--degree",
        "--nt",
        "--dt",
        "--n-blobs",
        "--seed",
        "--D",
        "--eta",
        "--chi"
    )

    i = 1
    while i <= length(args)
        raw = args[i]
        if occursin('=', raw)
            flag_sub, val_sub = split(raw, '='; limit = 2)
            flag = String(flag_sub)
            val = String(val_sub)
            flag in known_flags ||
                throw(ArgumentError("verify_toroidal_mhd: unknown argument $(repr(raw))"))
            isempty(val) &&
                throw(ArgumentError("verify_toroidal_mhd: empty value for $flag"))
            i += 1
        elseif raw in known_flags
            flag = String(raw)
            i < length(args) ||
                throw(ArgumentError("verify_toroidal_mhd: missing value for $flag"))
            val = String(args[i + 1])
            isempty(val) &&
                throw(ArgumentError("verify_toroidal_mhd: empty value for $flag"))
            i += 2
        else
            throw(ArgumentError("verify_toroidal_mhd: unknown argument $(repr(raw))"))
        end

        if flag == "--runs-dir"
            runs_dir = val
        elseif flag == "--results-dir"
            results_dir = val
        elseif flag == "--nr"
            nr = parse(Int, val)
        elseif flag == "--nz"
            nz = parse(Int, val)
        elseif flag == "--degree"
            degree = parse(Int, val)
        elseif flag == "--nt"
            nt = parse(Int, val)
        elseif flag == "--dt"
            dt = parse(Float64, val)
        elseif flag == "--n-blobs"
            n_blobs = parse(Int, val)
        elseif flag == "--seed"
            seed = parse(Int, val)
        elseif flag == "--D"
            D = parse(Float64, val)
        elseif flag == "--eta"
            eta = parse(Float64, val)
        elseif flag == "--chi"
            chi = parse(Float64, val)
        end
    end

    nr >= 6 || throw(ArgumentError("verify_toroidal_mhd: nr must be >= 6, got $nr"))
    nz >= 6 || throw(ArgumentError("verify_toroidal_mhd: nz must be >= 6, got $nz"))
    degree >= 1 ||
        throw(ArgumentError("verify_toroidal_mhd: degree must be >= 1, got $degree"))
    nt >= 1 || throw(ArgumentError("verify_toroidal_mhd: nt must be >= 1, got $nt"))
    (isfinite(dt) && dt > 0) ||
        throw(ArgumentError("verify_toroidal_mhd: dt must be finite and > 0, got $dt"))
    (1 <= n_blobs <= 10) ||
        throw(ArgumentError("verify_toroidal_mhd: n_blobs must be in 1:10, got $n_blobs"))
    seed >= 0 || throw(ArgumentError("verify_toroidal_mhd: seed must be >= 0, got $seed"))
    (isfinite(D) && D >= 0) ||
        throw(ArgumentError("verify_toroidal_mhd: D must be finite and >= 0, got $D"))
    (isfinite(eta) && eta >= 0) ||
        throw(ArgumentError("verify_toroidal_mhd: eta must be finite and >= 0, got $eta"))
    (isfinite(chi) && chi >= 0) ||
        throw(ArgumentError("verify_toroidal_mhd: chi must be finite and >= 0, got $chi"))

    return (;
        runs_dir = runs_dir,
        results_dir = results_dir,
        nr = nr,
        nz = nz,
        degree = degree,
        nt = nt,
        dt = dt,
        n_blobs = n_blobs,
        seed = seed,
        D = D,
        eta = eta,
        chi = chi
    )
end

function run_toroidal_verification(opts)
    mkpath(opts.runs_dir)
    mkpath(opts.results_dir)

    mR = UniformMesh(opts.nr, 9.5 .. 10.5)
    mZ = UniformMesh(opts.nz, -0.5 .. 0.5)

    # 1. Ideal ToroidalMHDPotential conservation under DiscreteGradient()
    smooth_blobs = ((9.85, 0.05, 0.16, 0.5, 2.0),)
    m_ideal = ToroidalMHDPotential(mR, mZ, opts.degree)
    u_ideal0 = blob_toroidal_mhd(m_ideal; blobs = smooth_blobs, phi0 = 0.02)
    pc_ideal = ToroidalMHDPreconditioner(m_ideal)
    ls_ideal = GMRES(;
        maxiter = 100,
        restart = 50,
        flexible = true,
        forcing = EisenstatWalkerChoice2(),
        preconditioner = pc_ideal
    )
    cache_ideal = init_integrator(
        m_ideal, DiscreteGradient(), u_ideal0, opts.dt;
        linsolve = ls_ideal, f_abstol = 1e-12
    )
    inv_ideal0 = invariants(m_ideal, cache_ideal.u)
    ideal_energy_drift = 0.0
    ideal_mass_drift = 0.0
    for k in 1:opts.nt
        st = step!(cache_ideal)
        st.code == GeometricSolvers.SUCCESS ||
            error("verify_toroidal_mhd: ideal step $k failed with status $(st.code)")
        iv = invariants(m_ideal, cache_ideal.u)
        ideal_energy_drift = max(
            ideal_energy_drift, abs(iv.energy - inv_ideal0.energy) / abs(inv_ideal0.energy))
        ideal_mass_drift = max(
            ideal_mass_drift, abs(iv.mass - inv_ideal0.mass) / abs(inv_ideal0.mass))
    end

    # 2. ToroidalMHDClebsch to ToroidalMHDPotential momentum-map equivalence
    m_cl = ToroidalMHDClebsch(mR, mZ, opts.degree)
    u_cl0 = blob_toroidal_mhd(m_cl; blobs = smooth_blobs, alpha0 = 0.01, beta0 = 0.01)
    varpi0 = momentum_map(m_cl, u_cl0)
    u_pot_eq = zeros(Float64, state_length(m_ideal))
    lay_cl = layout(m_cl)
    lay_pot = layout(m_ideal)
    copyto!(field_view(u_pot_eq, lay_pot, :m), field_view(u_cl0, lay_cl, :m))
    copyto!(field_view(u_pot_eq, lay_pot, :sigma), field_view(u_cl0, lay_cl, :sigma))
    field_view(u_pot_eq, lay_pot, :zeta) .= .-varpi0
    project_constraints!(u_pot_eq, m_ideal)

    phi_cl = field_view(u_cl0, lay_cl, :phi)
    phi_pot = field_view(u_pot_eq, lay_pot, :phi)
    clebsch_phi_err = norm(phi_cl .- phi_pot) / max(norm(phi_cl), 1e-15)
    clebsch_equiv_ok = clebsch_phi_err < 1e-10

    # 3. Dissipative multi-blob ToroidalMHDPotential evolution with viscous preconditioner
    diss = ToroidalMHDDissipation(opts.D, opts.eta, opts.chi)
    m_diss = ToroidalMHDPotential(mR, mZ, opts.degree; dissipation = diss)
    u_diss0 = multi_blob_toroidal_mhd(
        m_diss; n_blobs = opts.n_blobs, seed = opts.seed, phi0 = 0.01)
    pc_diss = ToroidalMHDPreconditioner(m_diss)
    ls_diss = GMRES(;
        maxiter = 100,
        restart = 50,
        flexible = true,
        forcing = EisenstatWalkerChoice2(),
        preconditioner = pc_diss
    )
    cache_diss = init_integrator(
        m_diss, DiscreteGradient(), u_diss0, opts.dt;
        linsolve = ls_diss, f_abstol = 1e-11
    )

    ts = Vector{Float64}(undef, opts.nt + 1)
    energies = Vector{Float64}(undef, opts.nt + 1)
    ke_trace = Vector{Float64}(undef, opts.nt + 1)
    min_n_trace = Vector{Float64}(undef, opts.nt + 1)
    min_T_trace = Vector{Float64}(undef, opts.nt + 1)

    iv0 = invariants(m_diss, cache_diss.u)
    ts[1] = 0.0
    energies[1] = iv0.energy
    ke_trace[1] = iv0.kinetic_energy
    min_n_trace[1] = iv0.min_density
    min_T_trace[1] = iv0.min_temperature

    for k in 1:opts.nt
        st = step!(cache_diss)
        st.code == GeometricSolvers.SUCCESS ||
            error("verify_toroidal_mhd: dissipative step $k failed with status $(st.code)")
        iv = invariants(m_diss, cache_diss.u)
        ts[k + 1] = k * opts.dt
        energies[k + 1] = iv.energy
        ke_trace[k + 1] = iv.kinetic_energy
        min_n_trace[k + 1] = iv.min_density
        min_T_trace[k + 1] = iv.min_temperature
    end

    dissipative_min_density = minimum(min_n_trace)
    dissipative_min_temperature = minimum(min_T_trace)

    # Write CSV trace to --runs-dir
    csv_path = joinpath(opts.runs_dir, "toroidal_mhd_verification.csv")
    open(csv_path, "w") do io
        println(io, "step,time,energy,kinetic_energy,min_density,min_temperature")
        for k in eachindex(ts)
            println(io,
                "$(k - 1),$(ts[k]),$(energies[k]),$(ke_trace[k]),$(min_n_trace[k]),$(min_T_trace[k])")
        end
    end

    # Write HDF5 archive to --runs-dir
    h5_path = joinpath(opts.runs_dir, "toroidal_mhd_verification.h5")
    HDF5.h5open(h5_path, "w") do f
        f["time"] = ts
        f["energy"] = energies
        f["kinetic_energy"] = ke_trace
        f["min_density"] = min_n_trace
        f["min_temperature"] = min_T_trace
        f["ideal_energy_drift"] = ideal_energy_drift
        f["ideal_mass_drift"] = ideal_mass_drift
        f["clebsch_phi_err"] = clebsch_phi_err
    end

    # Render CairoMakie summary figure to --results-dir
    fig = Figure(; size = (900, 420))
    ax1 = Axis(fig[1, 1]; xlabel = "t", ylabel = "Kinetic energy K",
        title = "Dissipative Multi-Blob Toroidal MHD")
    lines!(ax1, ts, ke_trace; linewidth = 2)
    ax2 = Axis(fig[1, 2]; xlabel = "t", ylabel = "Minimum field value",
        title = "Positivity Diagnostics")
    lines!(ax2, ts, min_n_trace; linewidth = 2, label = "min n")
    lines!(ax2, ts, min_T_trace; linewidth = 2, label = "min T")
    axislegend(ax2; position = :rb)
    fig_path = joinpath(opts.results_dir, "toroidal_mhd_summary.png")
    save(fig_path, fig)

    # Write markdown verification report to --results-dir
    report_path = joinpath(opts.results_dir, "toroidal_mhd_report.md")
    open(report_path, "w") do io
        println(io, "# Toroidal MHD Verification Summary")
        println(io)
        println(io, "- Grid: `$(opts.nr) x $(opts.nz)`, degree `p = $(opts.degree)`")
        println(io, "- Steps: `nt = $(opts.nt)`, `dt = $(opts.dt)`")
        println(io, "- Dissipation: `D = $(opts.D)`, `eta = $(opts.eta)`, `chi = $(opts.chi)`")
        println(io, "- Ideal relative energy drift: `$(ideal_energy_drift)`")
        println(io, "- Ideal relative mass drift: `$(ideal_mass_drift)`")
        println(io, "- Clebsch-to-potential relative phi mismatch: `$(clebsch_phi_err)`")
        println(io, "- Dissipative min density: `$(dissipative_min_density)`")
        println(io, "- Dissipative min temperature: `$(dissipative_min_temperature)`")
    end

    (ideal_energy_drift < 1e-10 && clebsch_equiv_ok &&
     dissipative_min_density > 0.0 && dissipative_min_temperature > 0.0) ||
        error("verify_toroidal_mhd: verification threshold check failed")

    return (;
        ideal_energy_drift = ideal_energy_drift,
        ideal_mass_drift = ideal_mass_drift,
        clebsch_phi_err = clebsch_phi_err,
        clebsch_equiv_ok = clebsch_equiv_ok,
        dissipative_min_density = dissipative_min_density,
        dissipative_min_temperature = dissipative_min_temperature,
        csv_path = csv_path,
        h5_path = h5_path,
        fig_path = fig_path,
        report_path = report_path
    )
end

function main(args = ARGS)
    opts = parse_toroidal_args(args)
    return run_toroidal_verification(opts)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
