# Quantitative benchmark of ChaconPreconditioner + flexible GMRES against
# unpreconditioned GMRES and UMFPACKFactorization across grid resolutions for
# Ideal (d_e = 0) and Inertial (d_e = 0.2) 2D ReducedMHD.

using CairoMakie
using GeometricSolvers
using LinearAlgebra
using Magnetohydrodynamics
using Printf
using SimpleSplines

function parse_benchmark_args(args::AbstractVector{<:AbstractString})
    runs_dir = joinpath(pwd(), "runs")
    results_dir = joinpath(pwd(), "results")
    degree = 3
    dt = 0.05
    umfpack_max_n = 16

    known_flags = ("--runs-dir", "--results-dir", "--degree", "--dt", "--umfpack-max-n")

    i = 1
    while i <= length(args)
        raw = args[i]
        if occursin('=', raw)
            flag_sub, val_sub = split(raw, '='; limit = 2)
            flag = String(flag_sub)
            val = String(val_sub)
            flag in known_flags ||
                throw(ArgumentError("benchmark_preconditioner: unknown argument $(repr(raw))"))
            isempty(val) &&
                throw(ArgumentError("benchmark_preconditioner: empty value for $flag"))
            i += 1
        elseif raw in known_flags
            flag = String(raw)
            i < length(args) ||
                throw(ArgumentError("benchmark_preconditioner: missing value for $flag"))
            val = String(args[i + 1])
            isempty(val) &&
                throw(ArgumentError("benchmark_preconditioner: empty value for $flag"))
            i += 2
        else
            throw(
                ArgumentError("benchmark_preconditioner: unknown argument $(repr(raw))")
            )
        end

        if flag == "--runs-dir"
            runs_dir = val
        elseif flag == "--results-dir"
            results_dir = val
        elseif flag == "--degree"
            degree = parse(Int, val)
        elseif flag == "--dt"
            dt = parse(Float64, val)
        elseif flag == "--umfpack-max-n"
            umfpack_max_n = parse(Int, val)
        end
    end

    degree >= 1 ||
        throw(ArgumentError("benchmark_preconditioner: degree must be >= 1, got $degree"))
    (isfinite(dt) && dt > 0) ||
        throw(ArgumentError("benchmark_preconditioner: dt must be finite and > 0, got $dt"))
    umfpack_max_n >= 8 ||
        throw(
            ArgumentError(
            "benchmark_preconditioner: umfpack-max-n must be >= 8, got $umfpack_max_n"
        )
        )

    return (;
        runs_dir = runs_dir,
        results_dir = results_dir,
        degree = degree,
        dt = dt,
        umfpack_max_n = umfpack_max_n
    )
end

function _stiff_periodic_ic(
        model::ReducedMHD{Float64}; amp_psi::Float64 = 4.0, amp_omega::Float64 = 1.0
)
    n = state_length(model)
    u0 = zeros(Float64, n)
    lay = layout(model)
    uf = view(u0, 1:length(lay))
    omega = field_view(uf, lay, :omega)
    psi_name = model.formulation === :reduced ? :psi_bar : :psi
    psi = field_view(uf, lay, psi_name)
    nx, ny = size(omega)
    for j in 1:ny, i in 1:nx

        x = 2.0 * Float64(pi) * (i - 1) / nx
        y = 2.0 * Float64(pi) * (j - 1) / ny
        omega[i, j] = amp_omega * (sin(x) * cos(y) + 0.35 * cos(2.0 * x - y))
        psi[i, j] = amp_psi * (cos(x) + 0.5 * cos(2.0 * y) + 0.2 * sin(x + y))
    end
    project_constraints!(u0, model)
    return u0
end

function _warmup_solvers(degree::Int, dt::Float64)
    B8 = BSplineBasis(UniformMesh(8, 0.0 .. 2.0 * Float64(pi)), degree, Periodic()) ⊗
         BSplineBasis(UniformMesh(8, 0.0 .. 2.0 * Float64(pi)), degree, Periodic())
    fs8 = FieldSpace(B8)
    for form in (:reduced, :coupled)
        m = ReducedMHD(fs8; de = 0.2, formulation = form)
        u0 = _stiff_periodic_ic(m; amp_psi = 2.0, amp_omega = 1.0)
        pc = ChaconPreconditioner(m)
        ls_pc = GMRES(;
            maxiter = 100,
            restart = 50,
            flexible = true,
            forcing = EisenstatWalkerChoice2(),
            preconditioner = pc
        )
        ls_unpc = GMRES(;
            maxiter = 200,
            restart = 100,
            flexible = true,
            forcing = EisenstatWalkerChoice2()
        )
        for ls in (ls_pc, ls_unpc, UMFPACKFactorization())
            c = init_integrator(
                m, ImplicitMidpoint(), u0, dt; linsolve = ls, f_abstol = 1e-12
            )
            step!(c)
        end
    end
    return nothing
end

function run_preconditioner_benchmark(opts)
    mkpath(opts.runs_dir)
    mkpath(opts.results_dir)

    _warmup_solvers(opts.degree, opts.dt)

    grids = (16, 32, 64)
    des = (0.0, 0.2)
    f_abstol = 1e-12
    rows = NamedTuple[]

    for de in des
        avg_pc_by_grid = Dict{Int, Float64}()
        jvp_unpc_64 = 0
        jvp_pc_64 = 0
        step_unpc_64 = 0.0
        step_pc_64 = 0.0

        for N in grids
            BN = BSplineBasis(UniformMesh(N, 0.0 .. 2.0 * Float64(pi)), opts.degree, Periodic()) ⊗
                 BSplineBasis(UniformMesh(N, 0.0 .. 2.0 * Float64(pi)), opts.degree, Periodic())
            fs = FieldSpace(BN)
            m_red = ReducedMHD(fs; de = de, formulation = :reduced)
            u0_red = _stiff_periodic_ic(m_red; amp_psi = 4.0, amp_omega = 1.0)

            # 1. ChaconPreconditioner + flexible GMRES (:reduced)
            pc = ChaconPreconditioner(m_red)
            ls_pc = GMRES(;
                maxiter = 100,
                restart = 50,
                flexible = true,
                forcing = EisenstatWalkerChoice2(),
                preconditioner = pc
            )
            t0 = time()
            c_pc = init_integrator(
                m_red,
                ImplicitMidpoint(),
                u0_red,
                opts.dt;
                linsolve = ls_pc,
                f_abstol = f_abstol,
                max_iterations = 15
            )
            t_init_pc = time() - t0
            t1 = time()
            st_pc = step!(c_pc)
            t_step_pc = time() - t1
            st_pc.code == SUCCESS ||
                error("Chacon+GMRES failed at N=$N, de=$de: code=$(st_pc.code)")
            jvp_pc = Int(jvp_calls(c_pc.solver))
            avg_pc = jvp_pc / Int(st_pc.iterations)
            avg_pc_by_grid[N] = avg_pc

            push!(
                rows,
                (;
                    de = de,
                    N = N,
                    formulation = :reduced,
                    solver = "Chacon+GMRES",
                    ndof = state_length(m_red),
                    newton_iters = Int(st_pc.iterations),
                    jvp_calls = jvp_pc,
                    avg_jvp_per_newton = avg_pc,
                    init_s = t_init_pc,
                    step_s = t_step_pc
                )
            )

            # 2. Unpreconditioned flexible GMRES (:reduced)
            ls_unpc = GMRES(;
                maxiter = 500,
                restart = 100,
                flexible = true,
                forcing = EisenstatWalkerChoice2()
            )
            t0 = time()
            c_unpc = init_integrator(
                m_red,
                ImplicitMidpoint(),
                u0_red,
                opts.dt;
                linsolve = ls_unpc,
                f_abstol = f_abstol,
                max_iterations = 15
            )
            t_init_unpc = time() - t0
            t1 = time()
            st_unpc = step!(c_unpc)
            t_step_unpc = time() - t1
            st_unpc.code == SUCCESS ||
                error("Unpreconditioned GMRES failed at N=$N, de=$de: code=$(st_unpc.code)")
            jvp_unpc = Int(jvp_calls(c_unpc.solver))
            avg_unpc = jvp_unpc / Int(st_unpc.iterations)

            rel_diff = norm(c_pc.u .- c_unpc.u) / max(1.0, norm(c_unpc.u))
            rel_diff <= 1e-8 ||
                error("Solution mismatch at N=$N, de=$de: rel_diff=$rel_diff")

            push!(
                rows,
                (;
                    de = de,
                    N = N,
                    formulation = :reduced,
                    solver = "GMRES(unpc)",
                    ndof = state_length(m_red),
                    newton_iters = Int(st_unpc.iterations),
                    jvp_calls = jvp_unpc,
                    avg_jvp_per_newton = avg_unpc,
                    init_s = t_init_unpc,
                    step_s = t_step_unpc
                )
            )

            if N == 64
                jvp_unpc_64 = jvp_unpc
                jvp_pc_64 = jvp_pc
                step_unpc_64 = t_step_unpc
                step_pc_64 = t_step_pc
            end

            # 3. Direct sparse reference solver UMFPACKFactorization on small grids
            if N <= opts.umfpack_max_n
                t0 = time()
                c_umf_red = init_integrator(
                    m_red,
                    ImplicitMidpoint(),
                    u0_red,
                    opts.dt;
                    linsolve = UMFPACKFactorization(),
                    f_abstol = f_abstol,
                    max_iterations = 15
                )
                t_init_ur = time() - t0
                t1 = time()
                st_ur = step!(c_umf_red)
                t_step_ur = time() - t1
                st_ur.code == SUCCESS ||
                    error("UMFPACK(:reduced) failed at N=$N, de=$de: code=$(st_ur.code)")
                rel_umf = norm(c_pc.u .- c_umf_red.u) / max(1.0, norm(c_umf_red.u))
                rel_umf <= 1e-8 ||
                    error("UMFPACK(:reduced) mismatch at N=$N, de=$de: rel=$rel_umf")
                push!(
                    rows,
                    (;
                        de = de,
                        N = N,
                        formulation = :reduced,
                        solver = "UMFPACK",
                        ndof = state_length(m_red),
                        newton_iters = Int(st_ur.iterations),
                        jvp_calls = 0,
                        avg_jvp_per_newton = 0.0,
                        init_s = t_init_ur,
                        step_s = t_step_ur
                    )
                )

                # Compare sparse :coupled UMFPACK vs :coupled Chacon+GMRES on the small grid.
                m_cpl = ReducedMHD(fs; de = de, formulation = :coupled)
                u0_cpl = _stiff_periodic_ic(m_cpl; amp_psi = 4.0, amp_omega = 1.0)
                t0 = time()
                c_umf_cpl = init_integrator(
                    m_cpl,
                    ImplicitMidpoint(),
                    u0_cpl,
                    opts.dt;
                    linsolve = UMFPACKFactorization(),
                    f_abstol = f_abstol,
                    max_iterations = 15
                )
                t_init_uc = time() - t0
                t1 = time()
                st_uc = step!(c_umf_cpl)
                t_step_uc = time() - t1
                st_uc.code == SUCCESS ||
                    error("UMFPACK(:coupled) failed at N=$N, de=$de: code=$(st_uc.code)")
                push!(
                    rows,
                    (;
                        de = de,
                        N = N,
                        formulation = :coupled,
                        solver = "UMFPACK",
                        ndof = state_length(m_cpl),
                        newton_iters = Int(st_uc.iterations),
                        jvp_calls = 0,
                        avg_jvp_per_newton = 0.0,
                        init_s = t_init_uc,
                        step_s = t_step_uc
                    )
                )

                pc_cpl = ChaconPreconditioner(m_cpl)
                ls_pc_cpl = GMRES(;
                    maxiter = 100,
                    restart = 50,
                    flexible = true,
                    forcing = EisenstatWalkerChoice2(),
                    preconditioner = pc_cpl
                )
                t0 = time()
                c_pc_cpl = init_integrator(
                    m_cpl,
                    ImplicitMidpoint(),
                    u0_cpl,
                    opts.dt;
                    linsolve = ls_pc_cpl,
                    f_abstol = f_abstol,
                    max_iterations = 15
                )
                t_init_pcc = time() - t0
                t1 = time()
                st_pcc = step!(c_pc_cpl)
                t_step_pcc = time() - t1
                st_pcc.code == SUCCESS ||
                    error("Chacon+GMRES(:coupled) failed at N=$N, de=$de: code=$(st_pcc.code)")
                rel_cpl = norm(c_pc_cpl.u .- c_umf_cpl.u) / max(1.0, norm(c_umf_cpl.u))
                rel_cpl <= 1e-8 ||
                    error("Chacon+GMRES(:coupled) vs UMFPACK mismatch at N=$N, de=$de: rel=$rel_cpl")
                jvp_pcc = Int(jvp_calls(c_pc_cpl.solver))
                push!(
                    rows,
                    (;
                        de = de,
                        N = N,
                        formulation = :coupled,
                        solver = "Chacon+GMRES",
                        ndof = state_length(m_cpl),
                        newton_iters = Int(st_pcc.iterations),
                        jvp_calls = jvp_pcc,
                        avg_jvp_per_newton = jvp_pcc / Int(st_pcc.iterations),
                        init_s = t_init_pcc,
                        step_s = t_step_pcc
                    )
                )
            end
        end

        # Quantitative verification assertions per d_e.
        reduction_64 = jvp_unpc_64 / jvp_pc_64
        reduction_64 >= 3.0 ||
            error("de=$de: 64x64 JVP reduction $reduction_64 < 3.0x (unpc=$jvp_unpc_64, pc=$jvp_pc_64)")
        step_pc_64 < step_unpc_64 ||
            error("de=$de: 64x64 Chacon+GMRES step time $(step_pc_64)s >= GMRES(unpc) $(step_unpc_64)s")
        scaling_32_64 = avg_pc_by_grid[64] / avg_pc_by_grid[32]
        scaling_32_64 < 2.0 ||
            error("de=$de: mesh-scaling ratio 64/32 = $scaling_32_64 >= 2.0")
        avg_pc_by_grid[64] <= 10.0 ||
            error("de=$de: 64x64 Chacon+GMRES avg JVP/Newton $(avg_pc_by_grid[64]) > 10.0")
    end

    # Write CSV data under --runs-dir.
    csv_path = joinpath(opts.runs_dir, "preconditioner_benchmark.csv")
    open(csv_path, "w") do io
        println(
            io,
            "de,N,formulation,solver,ndof,newton_iters,jvp_calls,avg_jvp_per_newton,init_s,step_s"
        )
        for r in rows
            @printf(io,
                "%.2f,%d,%s,%s,%d,%d,%d,%.3f,%.6f,%.6f\n",
                r.de,
                r.N,
                string(r.formulation),
                r.solver,
                r.ndof,
                r.newton_iters,
                r.jvp_calls,
                r.avg_jvp_per_newton,
                r.init_s,
                r.step_s)
        end
    end

    # Render CairoMakie comparison figure under --results-dir.
    fig = Figure(; size = (960, 420))
    ax1 = Axis(
        fig[1, 1];
        title = "Total JVP Calls per ImplicitMidpoint Step (:reduced, p=$(opts.degree))",
        xlabel = "Grid size N (N x N)",
        ylabel = "JVP calls",
        yscale = log10,
        xticks = collect(grids)
    )
    ax2 = Axis(
        fig[1, 2];
        title = "Wall Time per ImplicitMidpoint Step (s)",
        xlabel = "Grid size N (N x N)",
        ylabel = "Step wall time (s)",
        yscale = log10,
        xticks = collect(grids)
    )

    for de in des
        pc_rows = filter(
            r -> r.de == de && r.formulation === :reduced &&
                 r.solver == "Chacon+GMRES", rows)
        unpc_rows = filter(
            r -> r.de == de && r.formulation === :reduced &&
                 r.solver == "GMRES(unpc)", rows)
        umf_rows = filter(
            r -> r.de == de && r.formulation === :reduced &&
                 r.solver == "UMFPACK", rows)

        scatterlines!(ax1, [r.N for r in pc_rows], [r.jvp_calls for r in pc_rows];
            label = "Chacon+GMRES (de=$de)")
        scatterlines!(ax1, [r.N for r in unpc_rows], [r.jvp_calls for r in unpc_rows];
            linestyle = :dash, label = "GMRES unpc (de=$de)")

        scatterlines!(ax2, [r.N for r in pc_rows], [r.step_s for r in pc_rows]; label = "Chacon+GMRES (de=$de)")
        scatterlines!(ax2, [r.N for r in unpc_rows], [r.step_s for r in unpc_rows];
            linestyle = :dash, label = "GMRES unpc (de=$de)")
        if !isempty(umf_rows)
            scatter!(ax2, [r.N for r in umf_rows], [r.step_s for r in umf_rows];
                markersize = 12, label = "UMFPACK :reduced (de=$de)")
        end
    end
    axislegend(ax1; position = :lt)
    axislegend(ax2; position = :lt)
    fig_path = joinpath(opts.results_dir, "preconditioner_benchmark.png")
    save(fig_path, fig)

    # Write markdown report under --results-dir.
    md_path = joinpath(opts.results_dir, "preconditioner_benchmark_summary.md")
    open(md_path, "w") do io
        println(io, "# Chacon Preconditioner Scaling Benchmark\n")
        @printf(io,
            "- Spline degree: `p = %d`, `dt = %.3f`, `ImplicitMidpoint`, `f_abstol = 1e-12`, periodic `[0, 2pi]^2`\n",
            opts.degree,
            opts.dt)
        @printf(io,
            "- Resolutions: `16x16`, `32x32`, `64x64`; `UMFPACKFactorization` evaluated up to `N <= %d`\n\n",
            opts.umfpack_max_n)
        println(
            io,
            "| d_e | N | formulation | solver | ndof | Newton iters | JVP calls | JVP/Newton | init (s) | step (s) |"
        )
        println(io, "|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|")
        for r in rows
            @printf(io,
                "| %.1f | %d | `:%s` | %s | %d | %d | %d | %.2f | %.4f | %.4f |\n",
                r.de,
                r.N,
                string(r.formulation),
                r.solver,
                r.ndof,
                r.newton_iters,
                r.jvp_calls,
                r.avg_jvp_per_newton,
                r.init_s,
                r.step_s)
        end
    end

    return (; rows = rows, csv_path = csv_path, fig_path = fig_path, md_path = md_path)
end

function main(args::AbstractVector{<:AbstractString} = ARGS)
    opts = parse_benchmark_args(args)
    res = run_preconditioner_benchmark(opts)
    println("Chacon preconditioner benchmark PASSED:")
    for r in res.rows
        @printf("  de=%.1f N=%2d %-8s %-13s newton=%d jvp=%3d avg=%.2f step=%.4fs\n",
            r.de,
            r.N,
            string(r.formulation),
            r.solver,
            r.newton_iters,
            r.jvp_calls,
            r.avg_jvp_per_newton,
            r.step_s)
    end
    println("  data:   ", res.csv_path)
    println("  figure: ", res.fig_path)
    println("  report: ", res.md_path)
    return res
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
