# Quantitative verification of the collisionless tearing-mode linear growth rate
# gamma(k, d_e) on the d_e = 0.2 current sheet benchmark using ReducedMHD,
# ImplicitMidpoint, ChaconPreconditioner + GMRES, HDF5 checkpoints, and CairoMakie.

using CairoMakie
using GeometricSolvers
using LinearAlgebra
using Magnetohydrodynamics
using Printf
using SimpleSplines
using Statistics

function parse_reconnection_args(args::AbstractVector{<:AbstractString})
    runs_dir = joinpath(pwd(), "runs")
    results_dir = joinpath(pwd(), "results")
    nx = 32
    ny = 32
    degree = 3
    de = 0.2
    psi0 = 1.29
    phi0 = 1e-3
    nfourier = 22
    dt = 0.2
    nt = 120
    fit_tmin = 12.0
    fit_tmax = 22.0

    known_flags = (
        "--runs-dir",
        "--results-dir",
        "--nx",
        "--ny",
        "--degree",
        "--de",
        "--psi0",
        "--phi0",
        "--nfourier",
        "--dt",
        "--nt",
        "--fit-tmin",
        "--fit-tmax"
    )

    i = 1
    while i <= length(args)
        raw = args[i]
        if occursin('=', raw)
            flag_sub, val_sub = split(raw, '='; limit = 2)
            flag = String(flag_sub)
            val = String(val_sub)
            flag in known_flags ||
                throw(ArgumentError("verify_reconnection_growth: unknown argument $(repr(raw))"))
            isempty(val) &&
                throw(ArgumentError("verify_reconnection_growth: empty value for $flag"))
            i += 1
        elseif raw in known_flags
            flag = String(raw)
            i < length(args) ||
                throw(ArgumentError("verify_reconnection_growth: missing value for $flag"))
            val = String(args[i + 1])
            isempty(val) &&
                throw(ArgumentError("verify_reconnection_growth: empty value for $flag"))
            i += 2
        else
            throw(
                ArgumentError("verify_reconnection_growth: unknown argument $(repr(raw))")
            )
        end

        if flag == "--runs-dir"
            runs_dir = val
        elseif flag == "--results-dir"
            results_dir = val
        elseif flag == "--nx"
            nx = parse(Int, val)
        elseif flag == "--ny"
            ny = parse(Int, val)
        elseif flag == "--degree"
            degree = parse(Int, val)
        elseif flag == "--de"
            de = parse(Float64, val)
        elseif flag == "--psi0"
            psi0 = parse(Float64, val)
        elseif flag == "--phi0"
            phi0 = parse(Float64, val)
        elseif flag == "--nfourier"
            nfourier = parse(Int, val)
        elseif flag == "--dt"
            dt = parse(Float64, val)
        elseif flag == "--nt"
            nt = parse(Int, val)
        elseif flag == "--fit-tmin"
            fit_tmin = parse(Float64, val)
        elseif flag == "--fit-tmax"
            fit_tmax = parse(Float64, val)
        end
    end

    nx >= 8 || throw(ArgumentError("verify_reconnection_growth: nx must be >= 8, got $nx"))
    ny >= 8 || throw(ArgumentError("verify_reconnection_growth: ny must be >= 8, got $ny"))
    degree >= 1 ||
        throw(ArgumentError("verify_reconnection_growth: degree must be >= 1, got $degree"))
    (isfinite(de) && de > 0) ||
        throw(ArgumentError("verify_reconnection_growth: de must be finite and > 0, got $de"))
    (isfinite(dt) && dt > 0) ||
        throw(ArgumentError("verify_reconnection_growth: dt must be finite and > 0, got $dt"))
    nt >= 10 ||
        throw(ArgumentError("verify_reconnection_growth: nt must be >= 10, got $nt"))
    nfourier >= 1 ||
        throw(ArgumentError("verify_reconnection_growth: nfourier must be >= 1, got $nfourier"))
    (isfinite(fit_tmin) && isfinite(fit_tmax) && fit_tmax > fit_tmin) ||
        throw(ArgumentError("verify_reconnection_growth: require finite fit_tmax > fit_tmin"))

    return (;
        runs_dir = runs_dir,
        results_dir = results_dir,
        nx = nx,
        ny = ny,
        degree = degree,
        de = de,
        psi0 = psi0,
        phi0 = phi0,
        nfourier = nfourier,
        dt = dt,
        nt = nt,
        fit_tmin = fit_tmin,
        fit_tmax = fit_tmax
    )
end

function _ols_slope(xs::AbstractVector{Float64}, ys::AbstractVector{Float64})
    xm = mean(xs)
    ym = mean(ys)
    return sum((xs .- xm) .* (ys .- ym)) / sum((xs .- xm) .^ 2)
end

function _reconnected_flux_amplitude(model::ReducedMHD{Float64}, B, u::AbstractVector{Float64})
    fields = Magnetohydrodynamics._extract_rmhd_fields(model, u)
    psi_xpt = SimpleSplines.evaluate(B, fields.psi, (0.0, 0.0))
    psi_opt = SimpleSplines.evaluate(B, fields.psi, (0.0, Float64(pi)))
    return abs(psi_xpt - psi_opt)
end

function run_reconnection_growth(opts)
    mkpath(opts.runs_dir)
    mkpath(opts.results_dir)

    B = BSplineBasis(UniformMesh(opts.nx, -Float64(pi) .. Float64(pi)), opts.degree, Periodic()) ⊗
        BSplineBasis(UniformMesh(opts.ny, -Float64(pi) .. Float64(pi)), opts.degree, Periodic())
    space = FieldSpace(B)
    model = ReducedMHD(space; de = opts.de, formulation = :reduced)
    u0 = collisionless_reconnection(
        model; psi0 = opts.psi0, phi0 = opts.phi0, nfourier = opts.nfourier
    )

    pc = ChaconPreconditioner(model)
    ls = GMRES(;
        maxiter = 100,
        restart = 50,
        flexible = true,
        forcing = EisenstatWalkerChoice2(),
        preconditioner = pc
    )
    cache = init_integrator(
        model,
        ImplicitMidpoint(),
        u0,
        opts.dt;
        linsolve = ls,
        predictor = LinearExtrapolation(),
        f_abstol = 1e-12,
        max_iterations = 15
    )

    n_state = state_length(model)
    times = Vector{Float64}(undef, opts.nt + 1)
    states = Matrix{Float64}(undef, n_state, opts.nt + 1)
    invs = Vector{typeof(invariants(model, u0))}(undef, opts.nt + 1)
    ek = Vector{Float64}(undef, opts.nt + 1)
    dpsi = Vector{Float64}(undef, opts.nt + 1)

    times[1] = 0.0
    states[:, 1] .= u0
    invs[1] = invariants(model, u0)
    ek[1] = invs[1].kinetic_energy
    dpsi[1] = _reconnected_flux_amplitude(model, B, u0)

    u = copy(u0)
    total_newton = 0
    total_jvp = 0
    t_start = time()
    for step_idx in 1:opts.nt
        st = step!(u, cache)
        st.code == SUCCESS ||
            error("Collisionless reconnection failed at step $step_idx: code=$(st.code)")
        total_newton += Int(st.iterations)
        total_jvp += Int(jvp_calls(cache.solver))

        k = step_idx + 1
        times[k] = step_idx * opts.dt
        states[:, k] .= u
        inv_k = invariants(model, u)
        invs[k] = inv_k
        ek[k] = inv_k.kinetic_energy
        dpsi[k] = _reconnected_flux_amplitude(model, B, u)
    end
    elapsed = time() - t_start

    # Fit linear tearing growth rate in the exponential window [fit_tmin, fit_tmax].
    fit_idx = findall(t -> opts.fit_tmin <= t <= opts.fit_tmax, times)
    length(fit_idx) >= 3 ||
        error("Need at least 3 samples in fit window [$(opts.fit_tmin), $(opts.fit_tmax)]")

    ts_fit = times[fit_idx]
    gamma_ek = _ols_slope(ts_fit, 0.5 .* log.(ek[fit_idx]))
    gamma_dpsi = _ols_slope(ts_fit, log.(dpsi[fit_idx]))
    gamma_inst = Magnetohydrodynamics._reconnection_growth_rate(times, ek; is_energy = true)

    # Invariant conservation checks.
    inv0 = invs[1]
    drift_E = maximum(abs(r.energy - inv0.energy) / abs(inv0.energy) for r in invs)
    drift_MH = maximum(
        abs(r.magnetic_helicity - inv0.magnetic_helicity) /
        max(1.0, abs(inv0.magnetic_helicity)) for r in invs
    )
    drift_L2 = maximum(abs(r.psi_l2 - inv0.psi_l2) / abs(inv0.psi_l2) for r in invs)
    drift_CH = maximum(
        abs(r.cross_helicity - inv0.cross_helicity) / max(1.0, abs(inv0.cross_helicity))
    for r in invs
    )
    drift_G = maximum(
        abs(r.circulation - inv0.circulation) / max(1.0, abs(inv0.circulation))
    for r in invs
    )

    # Quantitative verification assertions.
    gamma_ek > 0.05 ||
        error("Expected positive tearing growth gamma_ek > 0.05, got $gamma_ek")
    gamma_dpsi > 0.05 ||
        error("Expected positive tearing growth gamma_dpsi > 0.05, got $gamma_dpsi")
    abs(gamma_ek - gamma_dpsi) / gamma_dpsi < 0.15 ||
        error("Growth rates disagree: gamma_ek=$gamma_ek vs gamma_dpsi=$gamma_dpsi")
    ek[end] > 10.0 * ek[1] ||
        error("Kinetic energy did not grow by >10x: ek0=$(ek[1]), ek_end=$(ek[end])")
    drift_E < 1e-11 || error("Relative energy drift $drift_E >= 1e-11")
    drift_L2 < 1e-11 || error("Relative psi_l2 drift $drift_L2 >= 1e-11")
    drift_MH < 1e-11 || error("Relative magnetic helicity drift $drift_MH >= 1e-11")
    drift_CH < 1e-11 || error("Relative cross helicity drift $drift_CH >= 1e-11")
    drift_G < 1e-11 || error("Relative circulation drift $drift_G >= 1e-11")

    # Save checkpoint via h5save under --runs-dir and verify lossless round-trip.
    ckpt = RMHDCheckpoint(model, times, states; invariants = invs)
    h5_path = joinpath(opts.runs_dir, "reconnection_checkpoint.h5")
    h5save(h5_path, ckpt)
    ckpt_rt = h5load(RMHDCheckpoint, h5_path)
    norm(ckpt_rt.states .- ckpt.states) <=
    16.0 * eps(Float64) * max(1.0, norm(ckpt.states)) ||
        error("HDF5 checkpoint round-trip mismatch")

    # Write trace CSV under --runs-dir.
    csv_path = joinpath(opts.runs_dir, "reconnection_growth_trace.csv")
    open(csv_path, "w") do io
        println(io, "t,kinetic_energy,dpsi_island,gamma_inst,energy,psi_l2")
        for k in eachindex(times)
            @printf(io,
                "%.6f,%.12e,%.12e,%.10f,%.15e,%.15e\n",
                times[k],
                ek[k],
                dpsi[k],
                gamma_inst[k],
                invs[k].energy,
                invs[k].psi_l2)
        end
    end

    # Render CairoMakie diagnostic figures under --results-dir.
    growth_fig_path = joinpath(opts.results_dir, "reconnection_growth.png")
    inv_fig_path = joinpath(opts.results_dir, "reconnection_invariants.png")
    fields_fig_path = joinpath(opts.results_dir, "reconnection_fields.png")
    save(growth_fig_path, plot_reconnection_growth(ckpt; quantity = :kinetic_energy))
    save(inv_fig_path, plot_invariants(ckpt))
    save(fields_fig_path, plot_fields(ckpt; index = length(ckpt)))

    # Write markdown summary under --results-dir.
    md_path = joinpath(opts.results_dir, "reconnection_growth_summary.md")
    open(md_path, "w") do io
        println(io, "# Collisionless Tearing-Mode Growth Verification\n")
        @printf(io,
            "- Grid: `%dx%d`, spline degree `p = %d`, domain `[-pi, pi]^2`\n",
            opts.nx,
            opts.ny,
            opts.degree)
        @printf(io,
            "- Parameters: `d_e = %.3f`, `psi0 = %.3f`, `phi0 = %.2e`, `nfourier = %d`\n",
            opts.de,
            opts.psi0,
            opts.phi0,
            opts.nfourier)
        @printf(io,
            "- Time integration: `ImplicitMidpoint`, `dt = %.3f`, `nt = %d` (`T = %.2f`), `ChaconPreconditioner` + flexible `GMRES`\n",
            opts.dt,
            opts.nt,
            times[end])
        @printf(io,
            "- Wall time: `%.2f s`, total Newton iterations: `%d`, total JVP calls: `%d` (`%.2f` JVP/Newton)\n\n",
            elapsed,
            total_newton,
            total_jvp,
            total_jvp / total_newton)
        println(io, "## Growth Rate and Invariant Conservation\n")
        @printf(io,
            "- Linear fit window: `[%.1f, %.1f]`\n",
            opts.fit_tmin,
            opts.fit_tmax)
        @printf(io, "- `gamma(E_k)`: `%.5f`\n", gamma_ek)
        @printf(io, "- `gamma(Delta psi)`: `%.5f`\n", gamma_dpsi)
        @printf(io, "- Kinetic energy ratio `E_k(T) / E_k(0)`: `%.2f`\n", ek[end] / ek[1])
        @printf(io, "- Max relative energy drift: `%.3e`\n", drift_E)
        @printf(io, "- Max relative `psi_l2` drift: `%.3e`\n", drift_L2)
        @printf(io, "- Max relative magnetic helicity drift: `%.3e`\n", drift_MH)
        @printf(io, "- Max relative cross helicity drift: `%.3e`\n", drift_CH)
        @printf(io, "- Max relative circulation drift: `%.3e`\n", drift_G)
    end

    return (;
        gamma_ek = gamma_ek,
        gamma_dpsi = gamma_dpsi,
        ek_ratio = ek[end] / ek[1],
        drift_E = drift_E,
        drift_L2 = drift_L2,
        elapsed = elapsed,
        total_newton = total_newton,
        total_jvp = total_jvp,
        h5_path = h5_path,
        csv_path = csv_path,
        growth_fig_path = growth_fig_path,
        inv_fig_path = inv_fig_path,
        fields_fig_path = fields_fig_path,
        md_path = md_path
    )
end

function main(args::AbstractVector{<:AbstractString} = ARGS)
    opts = parse_reconnection_args(args)
    res = run_reconnection_growth(opts)
    println("Collisionless reconnection growth verification PASSED:")
    @printf("  gamma_ek=%.5f  gamma_dpsi=%.5f  Ek_ratio=%.1fx  max_dE=%.2e  max_dL2=%.2e  time=%.2fs\n",
        res.gamma_ek,
        res.gamma_dpsi,
        res.ek_ratio,
        res.drift_E,
        res.drift_L2,
        res.elapsed)
    println("  checkpoint: ", res.h5_path)
    println("  trace:      ", res.csv_path)
    println("  figures:    ", res.growth_fig_path, ", ",
        res.inv_fig_path, ", ", res.fields_fig_path)
    println("  report:     ", res.md_path)
    return res
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
