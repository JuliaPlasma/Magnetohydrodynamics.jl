# Quantitative verification of spatial L2 convergence order >= p + 1 across B-spline
# degrees p in {1, 2, 3, 4} for periodic 2D ReducedMHD.

using CairoMakie
using LinearAlgebra
using Magnetohydrodynamics
using Printf
using SimpleSplines
using Statistics

function parse_convergence_args(args::AbstractVector{<:AbstractString})
    runs_dir = joinpath(pwd(), "runs")
    results_dir = joinpath(pwd(), "results")
    tf = 0.2
    nsteps = 8
    nref = 32
    de = 0.0

    known_flags = ("--runs-dir", "--results-dir", "--tf", "--nsteps", "--nref", "--de")

    i = 1
    while i <= length(args)
        raw = args[i]
        if occursin('=', raw)
            flag_sub, val_sub = split(raw, '='; limit = 2)
            flag = String(flag_sub)
            val = String(val_sub)
            flag in known_flags ||
                throw(ArgumentError("degree_convergence: unknown argument $(repr(raw))"))
            isempty(val) &&
                throw(ArgumentError("degree_convergence: empty value for $flag"))
            i += 1
        elseif raw in known_flags
            flag = String(raw)
            i < length(args) ||
                throw(ArgumentError("degree_convergence: missing value for $flag"))
            val = String(args[i + 1])
            isempty(val) &&
                throw(ArgumentError("degree_convergence: empty value for $flag"))
            i += 2
        else
            throw(ArgumentError("degree_convergence: unknown argument $(repr(raw))"))
        end

        if flag == "--runs-dir"
            runs_dir = val
        elseif flag == "--results-dir"
            results_dir = val
        elseif flag == "--tf"
            tf = parse(Float64, val)
        elseif flag == "--nsteps"
            nsteps = parse(Int, val)
        elseif flag == "--nref"
            nref = parse(Int, val)
        elseif flag == "--de"
            de = parse(Float64, val)
        end
    end

    (isfinite(tf) && tf > 0) ||
        throw(ArgumentError("degree_convergence: tf must be finite and > 0, got $tf"))
    nsteps >= 1 ||
        throw(ArgumentError("degree_convergence: nsteps must be >= 1, got $nsteps"))
    nref >= 24 ||
        throw(ArgumentError("degree_convergence: nref must be >= 24, got $nref"))
    (isfinite(de) && de >= 0) ||
        throw(ArgumentError("degree_convergence: de must be finite and >= 0, got $de"))

    return (;
        runs_dir = runs_dir,
        results_dir = results_dir,
        tf = tf,
        nsteps = nsteps,
        nref = nref,
        de = de
    )
end

function _smooth_periodic_ic(model::ReducedMHD{Float64})
    fs = field_space(model)[:omega]
    lay = layout(model)
    u = zeros(Float64, state_length(model))
    omega0 = project_l2(fs, (x, y) -> -cos(x) - cos(y) + 0.3 * sin(x - y))
    psibar0 = project_l2(fs, (x, y) -> cos(y) + 0.5 * cos(2.0 * x) + 0.2 * sin(x + y))
    field_view(u, lay, :omega) .= omega0
    field_view(u, lay, :psi_bar) .= psibar0
    return u
end

# Continuous L2 error between spline state u_h on B_h and fine reference u_ref on B_ref,
# integrated on the fine reference TensorProductQuadrature nodes.
function _spline_l2_error(
        m_h::ReducedMHD{Float64},
        u_h::Vector{Float64},
        m_ref::ReducedMHD{Float64},
        u_ref::Vector{Float64}
)
    fs_h = field_space(m_h)[:omega]
    fs_ref = field_space(m_ref)[:omega]
    B_h = SimpleSplines.basis(fs_h)
    B_ref = SimpleSplines.basis(fs_ref)
    lay_h = layout(m_h)
    lay_ref = layout(m_ref)

    omega_h = field_view(u_h, lay_h, :omega)
    psi_h = field_view(u_h, lay_h, :psi_bar)
    omega_r = field_view(u_ref, lay_ref, :omega)
    psi_r = field_view(u_ref, lay_ref, :psi_bar)

    qx, qy = SimpleSplines.quadratures(fs_ref.quadrature)
    xs = vec(SimpleSplines.quadrature_nodes(qx))
    ys = vec(SimpleSplines.quadrature_nodes(qy))
    wx = vec(SimpleSplines.quadrature_weights(qx))
    wy = vec(SimpleSplines.quadrature_weights(qy))

    bx_h, by_h = SimpleSplines.bases(B_h)
    bx_r, by_r = SimpleSplines.bases(B_ref)
    nx_h, ny_h = size(B_h)
    nx_r, ny_r = size(B_ref)

    Ex_h = [Float64(SimpleSplines.evaluate(bx_h, j, x)) for x in xs, j in 1:nx_h]
    Ey_h = [Float64(SimpleSplines.evaluate(by_h, j, y)) for y in ys, j in 1:ny_h]
    Ex_r = [Float64(SimpleSplines.evaluate(bx_r, j, x)) for x in xs, j in 1:nx_r]
    Ey_r = [Float64(SimpleSplines.evaluate(by_r, j, y)) for y in ys, j in 1:ny_r]

    domega = Ex_h * omega_h * transpose(Ey_h) .- Ex_r * omega_r * transpose(Ey_r)
    dpsi = Ex_h * psi_h * transpose(Ey_h) .- Ex_r * psi_r * transpose(Ey_r)

    acc = 0.0
    for j in eachindex(ys), i in eachindex(xs)

        acc += wx[i] * wy[j] * (domega[i, j]^2 + dpsi[i, j]^2)
    end
    return sqrt(acc)
end

function _log_slope(hs::AbstractVector{Float64}, errs::AbstractVector{Float64})
    x = log.(hs)
    y = log.(errs)
    xm = mean(x)
    ym = mean(y)
    return sum((x .- xm) .* (y .- ym)) / sum((x .- xm) .^ 2)
end

function run_degree_convergence(opts)
    mkpath(opts.runs_dir)
    mkpath(opts.results_dir)

    dt = opts.tf / opts.nsteps
    ns_grid = (6, 8, 12, 16)
    hs = [2.0 * Float64(pi) / N for N in ns_grid]

    table_rows = NamedTuple[]
    slopes = NamedTuple[]

    for p in 1:4
        B_ref = BSplineBasis(UniformMesh(opts.nref, 0.0 .. 2.0 * Float64(pi)), p, Periodic()) ⊗
                BSplineBasis(UniformMesh(opts.nref, 0.0 .. 2.0 * Float64(pi)), p, Periodic())
        m_ref = ReducedMHD(FieldSpace(B_ref); de = opts.de, formulation = :reduced)
        u0_ref = _smooth_periodic_ic(m_ref)
        c_ref = init_integrator(
            m_ref,
            ImplicitMidpoint(),
            u0_ref,
            dt;
            f_abstol = 1e-13,
            predictor = HermiteExtrapolation()
        )
        res_ref = integrate!(c_ref, opts.nsteps)
        res_ref.converged || error("Reference integration failed for p=$p")
        u_ref = copy(c_ref.u)

        errs = Float64[]
        for (idx, N) in enumerate(ns_grid)
            B_h = BSplineBasis(UniformMesh(N, 0.0 .. 2.0 * Float64(pi)), p, Periodic()) ⊗
                  BSplineBasis(UniformMesh(N, 0.0 .. 2.0 * Float64(pi)), p, Periodic())
            m_h = ReducedMHD(FieldSpace(B_h); de = opts.de, formulation = :reduced)
            u0_h = _smooth_periodic_ic(m_h)
            c_h = init_integrator(
                m_h,
                ImplicitMidpoint(),
                u0_h,
                dt;
                f_abstol = 1e-13,
                predictor = HermiteExtrapolation()
            )
            res_h = integrate!(c_h, opts.nsteps)
            res_h.converged || error("Coarse integration failed for p=$p, N=$N")
            err = _spline_l2_error(m_h, c_h.u, m_ref, u_ref)
            push!(errs, err)
            push!(table_rows, (; p = p, N = N, h = hs[idx], l2_error = err))
        end

        slope = _log_slope(hs, errs)
        expected = Float64(p + 1)
        slope >= expected ||
            error("Spatial convergence order for p=$p was $slope, below $expected")
        push!(slopes, (; p = p, expected = expected, observed = slope, errs = errs))
    end

    # Save CSV data under --runs-dir.
    csv_path = joinpath(opts.runs_dir, "degree_convergence.csv")
    open(csv_path, "w") do io
        println(io, "degree,N,h,l2_error")
        for r in table_rows
            @printf(io, "%d,%d,%.10f,%.12e\n", r.p, r.N, r.h, r.l2_error)
        end
    end

    # Render CairoMakie log-log convergence plot under --results-dir.
    fig = Figure(; size = (720, 480))
    ax = Axis(
        fig[1, 1];
        title = "Spatial L2 Convergence Across Spline Degrees (d_e = $(opts.de))",
        xlabel = "Grid spacing h = 2π / N",
        ylabel = "L2 error ||u_h - u_ref||_2",
        xscale = log10,
        yscale = log10
    )
    for s in slopes
        lbl = @sprintf("p = %d (slope = %.2f, target >= %d)", s.p, s.observed,
            Int(s.expected))
        scatterlines!(ax, hs, s.errs; label = lbl)
    end
    axislegend(ax; position = :lt)
    fig_path = joinpath(opts.results_dir, "degree_convergence.png")
    save(fig_path, fig)

    # Write markdown summary under --results-dir.
    md_path = joinpath(opts.results_dir, "degree_convergence_summary.md")
    open(md_path, "w") do io
        println(io, "# Spatial Convergence Order Verification Across Spline Degrees\n")
        @printf(io,
            "- Integrator: `ImplicitMidpoint`, `T_f = %.3f`, `nsteps = %d`, `N_ref = %d`, `d_e = %.3f`\n",
            opts.tf,
            opts.nsteps,
            opts.nref,
            opts.de)
        println(io, "- Nested grids: `N in {6, 8, 12, 16}` on `[0, 2pi]^2`\n")
        println(io, "| degree p | target order p + 1 | observed L2 slope | E(N=6) | E(N=16) |")
        println(io, "|:--|:--|:--|:--|:--|")
        for s in slopes
            @printf(io,
                "| %d | %d | %.3f | %.3e | %.3e |\n",
                s.p,
                Int(s.expected),
                s.observed,
                s.errs[1],
                s.errs[end])
        end
    end

    return (;
        slopes = slopes,
        table_rows = table_rows,
        csv_path = csv_path,
        fig_path = fig_path,
        md_path = md_path
    )
end

function main(args::AbstractVector{<:AbstractString} = ARGS)
    opts = parse_convergence_args(args)
    res = run_degree_convergence(opts)
    println("Spatial degree convergence verification PASSED:")
    for s in res.slopes
        @printf("  p=%d  observed_slope=%.3f  (target >= %d)  E(6)=%.3e  E(16)=%.3e\n",
            s.p,
            s.observed,
            Int(s.expected),
            s.errs[1],
            s.errs[end])
    end
    println("  data:   ", res.csv_path)
    println("  figure: ", res.fig_path)
    println("  report: ", res.md_path)
    return res
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
