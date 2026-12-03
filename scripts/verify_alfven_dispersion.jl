# Quantitative verification of linear Alfven-wave phase speed convergence with B-spline
# degree p in {1, 2, 3, 4} and end-to-end 2D ReducedMHD Alfvenic wave verification.
#
# Reference benchmark: finite-difference variational integrator phase speed c_FD = 0.9901
# at N = 32, Lx = 2, k = pi, ht = 0.1 (vi_ideal_mhd2d.tex).

using CairoMakie
using GeometricSolvers
using LinearAlgebra
using Magnetohydrodynamics
using Printf
using SimpleSplines

const FD_REFERENCE_PHASE_SPEED = 0.9901

function parse_alfven_args(args::AbstractVector{<:AbstractString})
    runs_dir = joinpath(pwd(), "runs")
    results_dir = joinpath(pwd(), "results")
    nx = 32
    lx = 2.0
    ht = 0.1
    periods = 10

    i = 1
    while i <= length(args)
        flag = args[i]
        if flag in ("--runs-dir", "--results-dir", "--nx", "--lx", "--ht", "--periods")
            i < length(args) ||
                throw(ArgumentError("verify_alfven_dispersion: missing value for $flag"))
            val = args[i + 1]
            if flag == "--runs-dir"
                runs_dir = val
            elseif flag == "--results-dir"
                results_dir = val
            elseif flag == "--nx"
                nx = parse(Int, val)
            elseif flag == "--lx"
                lx = parse(Float64, val)
            elseif flag == "--ht"
                ht = parse(Float64, val)
            elseif flag == "--periods"
                periods = parse(Int, val)
            end
            i += 2
        else
            throw(ArgumentError("verify_alfven_dispersion: unknown argument $(repr(flag))"))
        end
    end

    nx >= 8 || throw(ArgumentError("verify_alfven_dispersion: nx must be >= 8, got $nx"))
    (isfinite(lx) && lx > 0) ||
        throw(ArgumentError("verify_alfven_dispersion: lx must be finite and > 0, got $lx"))
    (isfinite(ht) && ht > 0) ||
        throw(ArgumentError("verify_alfven_dispersion: ht must be finite and > 0, got $ht"))
    periods >= 1 ||
        throw(ArgumentError("verify_alfven_dispersion: periods must be >= 1, got $periods"))

    return (;
        runs_dir = runs_dir,
        results_dir = results_dir,
        nx = nx,
        lx = lx,
        ht = ht,
        periods = periods
    )
end

# Extract exact 1D periodic spline Galerkin mass M and advection D_ij = int B_i B_j' dx
# directly from the quadrature of FieldSpace.
function _spline_1d_galerkin_operators(space::FieldSpace{Float64})
    qx, _ = SimpleSplines.quadratures(space.quadrature)
    M = Matrix{Float64}(SimpleSplines.mass_matrix(qx))
    w = vec(SimpleSplines.quadrature_weights(qx))
    Phi0 = qx.Φ[1]
    Phi1 = qx.Φ[2]
    D = if size(Phi0, 1) == length(w)
        Matrix{Float64}(transpose(Phi0) * (w .* Phi1))
    else
        Matrix{Float64}(Phi0 * (w .* transpose(Phi1)))
    end
    return M, D
end

# Simulate the 1D spline Galerkin Alfven system M * dv/dt = D * b, M * db/dt = D * v
# with ImplicitMidpoint over `periods` wave crossings and extract simulated phase speed.
function _simulate_1d_midpoint_phase_speed(
        M::Matrix{Float64},
        D::Matrix{Float64},
        nx::Int,
        lx::Float64,
        ht::Float64,
        periods::Int
)
    k = 2.0 * Float64(pi) / lx
    vA = 1.0
    # Complex travelling mode exp(i * (k * x - omega * t)) has v = b in 1D Alfven variables:
    # M * d(v + b)/dt = vA * D * (v + b). Implicit midpoint advances z^{n+1} by
    # (M - (ht/2) * vA * D) * z^{n+1} = (M + (ht/2) * vA * D) * z^n.
    A_lhs = lu(M .- (0.5 * ht * vA) .* D)
    A_rhs = M .+ (0.5 * ht * vA) .* D

    # Initialize on the exact fundamental periodic Fourier mode of the uniform spline basis.
    evec = ComplexF64[exp(im * 2.0 * Float64(pi) * (j - 1) / nx) for j in 1:nx]
    z = copy(evec)

    T_total = periods * lx / vA
    nsteps = max(1, round(Int, T_total / ht))
    dt_eff = T_total / nsteps
    if abs(dt_eff - ht) > 1e-12
        A_lhs = lu(M .- (0.5 * dt_eff * vA) .* D)
        A_rhs = M .+ (0.5 * dt_eff * vA) .* D
    end

    # Track unwrapped phase advance step by step.
    phase_accum = 0.0
    for _ in 1:nsteps
        z_next = A_lhs \ (A_rhs * z)
        ratio = dot(z, z_next) / dot(z, z)
        phase_accum += angle(ratio)
        z = z_next
    end
    omega_sim = abs(phase_accum) / (nsteps * dt_eff)
    return omega_sim / (k * vA)
end

function run_alfven_dispersion(opts)
    mkpath(opts.runs_dir)
    mkpath(opts.results_dir)

    nx = opts.nx
    lx = opts.lx
    ht = opts.ht
    k = 2.0 * Float64(pi) / lx
    vA = 1.0

    rows = NamedTuple[]
    for p in 1:4
        B = BSplineBasis(UniformMesh(nx, 0.0 .. lx), p, Periodic()) ⊗
            BSplineBasis(UniformMesh(nx, 0.0 .. lx), p, Periodic())
        space = FieldSpace(B)
        M, D = _spline_1d_galerkin_operators(space)

        evec = ComplexF64[exp(im * 2.0 * Float64(pi) * (j - 1) / nx) for j in 1:nx]
        lam = dot(evec, D * evec) / dot(evec, M * evec)
        eig_res = norm(D * evec - lam * (M * evec)) / norm(D * evec)
        eig_res < 1e-12 ||
            error("Fourier mode is not an eigenmode at p=$p: residual=$eig_res")

        omega_semi = vA * abs(imag(lam))
        c_semi = omega_semi / (k * vA)
        err_semi = abs(1.0 - c_semi)

        c_mid = (2.0 / ht) * atan(0.5 * ht * omega_semi) / (k * vA)
        z = im * ht * omega_semi
        R2 = (1.0 + z / 2.0 + z^2 / 12.0) / (1.0 - z / 2.0 + z^2 / 12.0)
        R3 = (1.0 + z / 2.0 + z^2 / 10.0 + z^3 / 120.0) /
             (1.0 - z / 2.0 + z^2 / 10.0 - z^3 / 120.0)
        c_gl2 = angle(R2) / (ht * k * vA)
        c_gl3 = angle(R3) / (ht * k * vA)
        c_sim = _simulate_1d_midpoint_phase_speed(M, D, nx, lx, ht, opts.periods)

        # End-to-end 2D periodic ReducedMHD + ImplicitMidpoint verification on alfven_wave.
        n2d = min(16, nx)
        B2d = BSplineBasis(UniformMesh(n2d, 0.0 .. lx), p, Periodic()) ⊗
              BSplineBasis(UniformMesh(n2d, 0.0 .. lx), p, Periodic())
        m2d = ReducedMHD(FieldSpace(B2d); de = 0.0, formulation = :reduced)
        u0 = alfven_wave(m2d; phi0 = 1.0, psi0 = 1.0, kx = k)
        cache = init_integrator(
            m2d, ImplicitMidpoint(), u0, ht; f_abstol = 1e-13, max_iterations = 15
        )
        res2d = integrate!(cache, 10)
        res2d.converged || error("2D ReducedMHD Alfven wave failed to converge for p=$p")
        inv0 = invariants(m2d, u0)
        inv1 = invariants(m2d, cache.u)
        dE_rel = abs(inv1.energy - inv0.energy) / abs(inv0.energy)
        dCH_rel = abs(inv1.cross_helicity - inv0.cross_helicity) /
                  max(1.0, abs(inv0.cross_helicity))

        push!(
            rows,
            (;
                p = p,
                c_semi = c_semi,
                err_semi = err_semi,
                c_mid = c_mid,
                c_sim_mid = c_sim,
                c_gl2 = c_gl2,
                c_gl3 = c_gl3,
                dE_rel_2d = dE_rel,
                dCH_rel_2d = dCH_rel
            )
        )
    end

    # Quantitative verification checks.
    for r in rows
        r.c_semi > FD_REFERENCE_PHASE_SPEED ||
            error("p=$(r.p): c_semi=$(r.c_semi) did not improve on FD $FD_REFERENCE_PHASE_SPEED")
        r.c_mid > FD_REFERENCE_PHASE_SPEED ||
            error("p=$(r.p): c_mid=$(r.c_mid) did not improve on FD $FD_REFERENCE_PHASE_SPEED")
        r.c_gl3 > FD_REFERENCE_PHASE_SPEED ||
            error("p=$(r.p): c_gl3=$(r.c_gl3) did not improve on FD $FD_REFERENCE_PHASE_SPEED")
        abs(r.c_sim_mid - r.c_mid) < 1e-10 ||
            error("p=$(r.p): simulated midpoint speed $(r.c_sim_mid) disagrees with analytical $(r.c_mid)")
        r.dE_rel_2d < 1e-12 ||
            error("p=$(r.p): 2D RMHD relative energy drift $(r.dE_rel_2d) >= 1e-12")
        r.dCH_rel_2d < 1e-12 ||
            error("p=$(r.p): 2D RMHD relative cross-helicity drift $(r.dCH_rel_2d) >= 1e-12")
    end
    for idx in 1:(length(rows) - 1)
        rows[idx + 1].err_semi < rows[idx].err_semi ||
            error("Semi-discrete phase error did not decrease monotonically from p=$(rows[idx].p) to p=$(rows[idx + 1].p)")
    end
    rows[end].err_semi < 1e-12 ||
        error("p=4 semi-discrete phase error $(rows[end].err_semi) >= 1e-12")

    # Write numerical table under --runs-dir.
    csv_path = joinpath(opts.runs_dir, "alfven_dispersion.csv")
    open(csv_path, "w") do io
        println(
            io,
            "degree,c_semi,err_semi,c_mid,c_sim_mid,c_gl2,c_gl3,dE_rel_2d,dCH_rel_2d"
        )
        for r in rows
            @printf(io,
                "%d,%.15f,%.6e,%.12f,%.12f,%.12f,%.15f,%.6e,%.6e\n",
                r.p,
                r.c_semi,
                r.err_semi,
                r.c_mid,
                r.c_sim_mid,
                r.c_gl2,
                r.c_gl3,
                r.dE_rel_2d,
                r.dCH_rel_2d)
        end
    end

    # Render figure under --results-dir.
    fig = Figure(; size = (920, 400))
    ps = [r.p for r in rows]
    ax1 = Axis(
        fig[1, 1];
        title = "Alfven Phase Speed (N=$nx, Lx=$lx, ht=$ht)",
        xlabel = "Spline degree p",
        ylabel = "Phase speed c / v_A",
        xticks = ps
    )
    hlines!(
        ax1,
        [FD_REFERENCE_PHASE_SPEED];
        color = :crimson,
        linestyle = :dash,
        label = "FD reference (0.9901)"
    )
    hlines!(ax1, [1.0]; color = :black, linestyle = :dot, label = "Exact (1.0)")
    scatterlines!(ax1, ps, [r.c_mid for r in rows]; label = "Spline + ImplicitMidpoint")
    scatterlines!(ax1, ps, [r.c_gl3 for r in rows]; label = "Spline + GaussLegendreRK(3)")
    scatterlines!(ax1, ps, [r.c_semi for r in rows]; label = "Spline semi-discrete")
    axislegend(ax1; position = :rb)

    ax2 = Axis(
        fig[1, 2];
        title = "Semi-Discrete Phase Error |1 - c_semi / v_A|",
        xlabel = "Spline degree p",
        ylabel = "|1 - c_semi / v_A|",
        yscale = log10,
        xticks = ps
    )
    scatterlines!(ax2, ps, [r.err_semi for r in rows]; label = "Spline Galerkin")
    hlines!(
        ax2,
        [abs(1.0 - FD_REFERENCE_PHASE_SPEED)];
        color = :crimson,
        linestyle = :dash,
        label = "FD error (9.9e-3)"
    )
    axislegend(ax2; position = :rt)

    fig_path = joinpath(opts.results_dir, "alfven_dispersion.png")
    save(fig_path, fig)

    # Write markdown report under --results-dir.
    md_path = joinpath(opts.results_dir, "alfven_dispersion_summary.md")
    open(md_path, "w") do io
        println(io, "# Linear Alfven-Wave Phase Speed Verification\n")
        @printf(io,
            "- Grid: `N = %d`, `Lx = %.2f`, `k = %.6f`, `ht = %.3f`, `periods = %d`\n",
            nx,
            lx,
            k,
            ht,
            opts.periods)
        @printf(io,
            "- Finite-difference reference phase speed: `%.4f` (error `%.4e`)\n\n",
            FD_REFERENCE_PHASE_SPEED,
            abs(1.0 - FD_REFERENCE_PHASE_SPEED))
        println(
            io,
            "| degree p | c_semi | |1 - c_semi| | c_mid | c_sim_mid | c_gl2 | c_gl3 | 2D dE/E0 |"
        )
        println(io, "|:--|:--|:--|:--|:--|:--|:--|:--|")
        for r in rows
            @printf(io,
                "| %d | %.12f | %.3e | %.8f | %.8f | %.10f | %.12f | %.2e |\n",
                r.p,
                r.c_semi,
                r.err_semi,
                r.c_mid,
                r.c_sim_mid,
                r.c_gl2,
                r.c_gl3,
                r.dE_rel_2d)
        end
    end

    return (; rows = rows, csv_path = csv_path, fig_path = fig_path, md_path = md_path)
end

function main(args::AbstractVector{<:AbstractString} = ARGS)
    opts = parse_alfven_args(args)
    res = run_alfven_dispersion(opts)
    println("Alfven dispersion verification PASSED:")
    for r in res.rows
        @printf("  p=%d  c_semi=%.12f (err=%.3e)  c_mid=%.8f  c_gl3=%.12f  2D_dE=%.2e\n",
            r.p,
            r.c_semi,
            r.err_semi,
            r.c_mid,
            r.c_gl3,
            r.dE_rel_2d)
    end
    println("  data:   ", res.csv_path)
    println("  figure: ", res.fig_path)
    println("  report: ", res.md_path)
    return res
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
