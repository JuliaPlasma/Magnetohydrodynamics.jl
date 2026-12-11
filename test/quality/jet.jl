# JET.jl static analysis of this package's own code.
#
# `target_modules = (Magnetohydrodynamics,)` keeps the reports whose innermost frame is in this
# package; a report raised inside a dependency is not this file's concern.

using GeometricSolvers
using JET
using Magnetohydrodynamics
using SimpleSplines
using Test

@testset "JET report_package" begin
    result = JET.report_package(
        Magnetohydrodynamics;
        target_modules = (Magnetohydrodynamics,),
        toplevel_logger = nothing
    )
    reports = JET.get_reports(result)
    isempty(reports) || show(result)
    @test isempty(reports)
end

@testset "JET report_opt on field hot paths" begin
    for T in (Float64, Float32)
        B = BSplineBasis(UniformMesh(6, zero(T) .. one(T)), 3, Periodic()) ⊗
            BSplineBasis(UniformMesh(8, zero(T) .. T(1.5)), 2, Free())
        fs = FieldSpace(B)
        mfs = MultiFieldSpace((a = fs, b = fs), (out = fs,))
        layout = FieldLayout(mfs)
        u = zeros(T, length(layout))
        a = zeros(T, size(B)...)
        b = zeros(T, size(B)...)
        δa = zeros(T, size(B)...)
        δb = zeros(T, size(B)...)
        out = zeros(T, size(B)...)
        av = field_view(u, layout, :a)
        bv = field_view(u, layout, :b)
        ov = field_view(u, layout, :out)

        r_view = JET.report_opt(
            field_view, (typeof(u), typeof(layout), Symbol);
            target_modules = (Magnetohydrodynamics,))
        @test isempty(JET.get_reports(r_view))

        for br in (CyclicBracket(fs), RawBracket(fs))
            r_br_mat = JET.report_opt(
                bracket!, (typeof(out), typeof(br), typeof(a), typeof(b));
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_br_mat))

            r_br_view = JET.report_opt(
                bracket!, (typeof(ov), typeof(br), typeof(av), typeof(bv));
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_br_view))

            r_jvp_mat = JET.report_opt(
                bracket_jvp!,
                (typeof(out), typeof(br), typeof(a), typeof(b), typeof(δa), typeof(δb));
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_jvp_mat))

            r_jvp_view = JET.report_opt(
                bracket_jvp!,
                (typeof(ov), typeof(br), typeof(av), typeof(bv), typeof(av), typeof(bv));
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_jvp_view))
        end
    end
end

@testset "JET report_opt on ReducedMHD hot paths" begin
    for T in (Float64, Float32)
        for B in (
            BSplineBasis(UniformMesh(6, zero(T) .. one(T)), 2, Periodic()) ⊗
            BSplineBasis(UniformMesh(6, zero(T) .. T(1.2)), 3, Periodic()),
            BSplineBasis(UniformMesh(6, zero(T) .. one(T)), 2, Dirichlet()) ⊗
            BSplineBasis(UniformMesh(6, zero(T) .. T(1.2)), 2, Dirichlet())
        )
            fs = FieldSpace(B)
            for de in (zero(T), T(0.2)), form in (:reduced, :coupled)

                m = ReducedMHD(fs; de = de, formulation = form)
                n = state_length(m)
                u = zeros(T, n)
                v = zeros(T, n)
                out = zeros(T, n)

                r_mass = JET.report_opt(
                    mass_apply!, (typeof(out), typeof(m), typeof(u));
                    target_modules = (Magnetohydrodynamics,))
                @test isempty(JET.get_reports(r_mass))

                r_res = JET.report_opt(
                    residual!, (typeof(out), typeof(m), typeof(u));
                    target_modules = (Magnetohydrodynamics,))
                @test isempty(JET.get_reports(r_res))

                r_jvp = JET.report_opt(
                    jvp!, (typeof(out), typeof(m), typeof(u), typeof(v));
                    target_modules = (Magnetohydrodynamics,))
                @test isempty(JET.get_reports(r_jvp))

                r_proj = JET.report_opt(
                    project_constraints!, (typeof(u), typeof(m));
                    target_modules = (Magnetohydrodynamics,))
                @test isempty(JET.get_reports(r_proj))

                for nu in (zero(T), T(0.01))
                    m_db = ReducedMHD(fs; de = de, formulation = form,
                        dissipation = DoubleBracketDissipation(nu))
                    r_res_db = JET.report_opt(
                        residual!, (typeof(out), typeof(m_db), typeof(u));
                        target_modules = (Magnetohydrodynamics,))
                    @test isempty(JET.get_reports(r_res_db))

                    r_jvp_db = JET.report_opt(
                        jvp!, (typeof(out), typeof(m_db), typeof(u), typeof(v));
                        target_modules = (Magnetohydrodynamics,))
                    @test isempty(JET.get_reports(r_jvp_db))
                end
            end
        end
    end
end

@testset "JET report_opt on integrator warm step!, integrate!, and reset!" begin
    for T in (Float64, Float32)
        B = BSplineBasis(UniformMesh(6, zero(T) .. T(2π)), 2, Periodic()) ⊗
            BSplineBasis(UniformMesh(6, zero(T) .. T(2π)), 2, Periodic())
        fs = FieldSpace(B)
        dt = T(0.05)

        for form in (:reduced, :coupled)
            m = ReducedMHD(fs; de = T(0.2), formulation = form)
            u0 = zeros(T, state_length(m))

            for method in (ImplicitMidpoint(), GaussLegendreRK(1),
                GaussLegendreRK(2), GaussLegendreRK(3))
                for pred in (PreviousState(), LinearExtrapolation(), HermiteExtrapolation())
                    cache = init_integrator(m, method, u0, dt; predictor = pred)
                    r_step2 = JET.report_opt(
                        step!, (typeof(u0), typeof(cache));
                        target_modules = (Magnetohydrodynamics,))
                    @test isempty(JET.get_reports(r_step2))

                    r_step1 = JET.report_opt(
                        step!, (typeof(cache),);
                        target_modules = (Magnetohydrodynamics,))
                    @test isempty(JET.get_reports(r_step1))

                    r_int3 = JET.report_opt(
                        integrate!, (typeof(u0), typeof(cache), Int);
                        target_modules = (Magnetohydrodynamics,))
                    @test isempty(JET.get_reports(r_int3))

                    r_int2 = JET.report_opt(
                        integrate!, (typeof(cache), Int);
                        target_modules = (Magnetohydrodynamics,))
                    @test isempty(JET.get_reports(r_int2))

                    r_reset = JET.report_opt(
                        reset!, (typeof(cache), typeof(u0));
                        target_modules = (Magnetohydrodynamics,))
                    @test isempty(JET.get_reports(r_reset))
                end
            end
        end
    end
end

@testset "JET report_opt on ChaconPreconditioner refresh! and apply_preconditioner!" begin
    for T in (Float64, Float32)
        for B in (
            BSplineBasis(UniformMesh(6, zero(T) .. T(2π)), 2, Periodic()) ⊗
            BSplineBasis(UniformMesh(6, zero(T) .. T(2π)), 2, Periodic()),
            BSplineBasis(UniformMesh(6, zero(T) .. one(T)), 2, Dirichlet()) ⊗
            BSplineBasis(UniformMesh(6, zero(T) .. one(T)), 2, Dirichlet())
        )
            fs = FieldSpace(B)
            for de in (zero(T), T(0.2)), form in (:reduced, :coupled)

                m = ReducedMHD(fs; de = de, formulation = form)
                pc = ChaconPreconditioner(m)
                n = state_length(m)
                u0 = zeros(T, n)
                z = zeros(T, n)
                v_vec = zeros(T, n)
                V = zeros(T, n, 2)
                v_sub = @view V[:, 2]
                cache = init_integrator(m, ImplicitMidpoint(), u0, T(0.05))
                p = cache.params
                prob = cache.solver.prob

                r_ref = JET.report_opt(
                    GeometricSolvers.refresh!,
                    (typeof(pc), typeof(prob), typeof(u0), typeof(u0), typeof(p));
                    target_modules = (Magnetohydrodynamics,))
                @test isempty(JET.get_reports(r_ref))

                r_app_vec = JET.report_opt(
                    GeometricSolvers.apply_preconditioner!,
                    (typeof(z), typeof(pc), typeof(v_vec));
                    target_modules = (Magnetohydrodynamics,))
                @test isempty(JET.get_reports(r_app_vec))

                r_app_sub = JET.report_opt(
                    GeometricSolvers.apply_preconditioner!,
                    (typeof(z), typeof(pc), typeof(v_sub));
                    target_modules = (Magnetohydrodynamics,))
                @test isempty(JET.get_reports(r_app_sub))
            end
        end
    end
end

@testset "JET report_opt on IdealMHD and IdealMHDPreconditioner hot paths" begin
    for T in (Float64, Float32)
        for V0 in (
            BSplineBasis(UniformMesh(6, zero(T) .. T(2π)), 2, Periodic()) ⊗
            BSplineBasis(UniformMesh(5, zero(T) .. T(2π)), 2, Periodic()),
            BSplineBasis(UniformMesh(6, zero(T) .. one(T)), 2, Dirichlet()) ⊗
            BSplineBasis(UniformMesh(5, zero(T) .. one(T)), 2, Dirichlet())
        )
            m = IdealMHD(V0)
            pc = IdealMHDPreconditioner(m)
            n = state_length(m)
            u = zeros(T, n)
            v = zeros(T, n)
            out = zeros(T, n)
            V = zeros(T, n, 2)
            v_sub = @view V[:, 2]

            r_mass = JET.report_opt(
                mass_apply!, (typeof(out), typeof(m), typeof(u));
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_mass))

            r_res = JET.report_opt(
                residual!, (typeof(out), typeof(m), typeof(u));
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_res))

            r_jvp = JET.report_opt(
                jvp!, (typeof(out), typeof(m), typeof(u), typeof(v));
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_jvp))

            r_proj = JET.report_opt(
                project_constraints!, (typeof(u), typeof(m));
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_proj))

            r_app_vec = JET.report_opt(
                GeometricSolvers.apply_preconditioner!,
                (typeof(out), typeof(pc), typeof(v));
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_app_vec))

            r_app_sub = JET.report_opt(
                GeometricSolvers.apply_preconditioner!,
                (typeof(out), typeof(pc), typeof(v_sub));
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_app_sub))
        end
    end
end

@testset "JET report_opt on InertialMHD and InertialMHDPreconditioner hot paths" begin
    for T in (Float64, Float32)
        for V0 in (
            BSplineBasis(UniformMesh(6, zero(T) .. T(2π)), 2, Periodic()) ⊗
            BSplineBasis(UniformMesh(5, zero(T) .. T(2π)), 2, Periodic()),
            BSplineBasis(UniformMesh(6, zero(T) .. one(T)), 2, Dirichlet()) ⊗
            BSplineBasis(UniformMesh(5, zero(T) .. one(T)), 2, Dirichlet())
        )
            for de in (zero(T), T(0.2))
                m = InertialMHD(V0; de = de)
                pc = InertialMHDPreconditioner(m)
                n = state_length(m)
                u = zeros(T, n)
                v = zeros(T, n)
                out = zeros(T, n)
                V = zeros(T, n, 2)
                v_sub = @view V[:, 2]

                r_mass = JET.report_opt(
                    mass_apply!, (typeof(out), typeof(m), typeof(u));
                    target_modules = (Magnetohydrodynamics,))
                @test isempty(JET.get_reports(r_mass))

                r_res = JET.report_opt(
                    residual!, (typeof(out), typeof(m), typeof(u));
                    target_modules = (Magnetohydrodynamics,))
                @test isempty(JET.get_reports(r_res))

                r_jvp = JET.report_opt(
                    jvp!, (typeof(out), typeof(m), typeof(u), typeof(v));
                    target_modules = (Magnetohydrodynamics,))
                @test isempty(JET.get_reports(r_jvp))

                r_proj = JET.report_opt(
                    project_constraints!, (typeof(u), typeof(m));
                    target_modules = (Magnetohydrodynamics,))
                @test isempty(JET.get_reports(r_proj))

                r_app_vec = JET.report_opt(
                    GeometricSolvers.apply_preconditioner!,
                    (typeof(out), typeof(pc), typeof(v));
                    target_modules = (Magnetohydrodynamics,))
                @test isempty(JET.get_reports(r_app_vec))

                r_app_sub = JET.report_opt(
                    GeometricSolvers.apply_preconditioner!,
                    (typeof(out), typeof(pc), typeof(v_sub));
                    target_modules = (Magnetohydrodynamics,))
                @test isempty(JET.get_reports(r_app_sub))

                p_stage = (; model = m, u_prev = u, dt = T(0.1))
                r_ref3 = JET.report_opt(
                    GeometricSolvers.refresh!,
                    (typeof(pc), typeof(u), T);
                    target_modules = (Magnetohydrodynamics,))
                @test isempty(JET.get_reports(r_ref3))

                r_ref5 = JET.report_opt(
                    GeometricSolvers.refresh!,
                    (typeof(pc), Nothing, typeof(u), typeof(v), typeof(p_stage));
                    target_modules = (Magnetohydrodynamics,))
                @test isempty(JET.get_reports(r_ref5))
            end
        end
    end
end

@testset "JET report_opt on ToroidalMHDPotential, DiscreteGradient, and ToroidalMHDPreconditioner hot paths" begin
    for T in (Float64, Float32)
        for graded in (false, true)
            mR = graded ? GradedMesh(6, convert(T, 9.5) .. convert(T, 10.5)) :
                 UniformMesh(6, convert(T, 9.5) .. convert(T, 10.5))
            mZ = graded ? GradedMesh(5, convert(T, -0.5) .. convert(T, 0.5)) :
                 UniformMesh(5, convert(T, -0.5) .. convert(T, 0.5))
            m = ToroidalMHDPotential(mR, mZ, 2)
            pc = ToroidalMHDPreconditioner(m)
            n = state_length(m)
            u = zeros(T, n)
            u2 = zeros(T, n)
            v = zeros(T, n)
            out = zeros(T, n)
            V = zeros(T, n, 2)
            v_sub = @view V[:, 2]
            dt = convert(T, 0.05)

            r_mass = JET.report_opt(
                mass_apply!, (typeof(out), typeof(m), typeof(u));
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_mass))

            r_res = JET.report_opt(
                residual!, (typeof(out), typeof(m), typeof(u));
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_res))

            r_jvp = JET.report_opt(
                jvp!, (typeof(out), typeof(m), typeof(u), typeof(v));
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_jvp))

            r_dgr = JET.report_opt(
                Magnetohydrodynamics.dg_residual!,
                (typeof(out), typeof(m), typeof(u), typeof(u2), T);
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_dgr))

            r_dgj = JET.report_opt(
                Magnetohydrodynamics.dg_jvp!,
                (typeof(out), typeof(m), typeof(u), typeof(u2), typeof(v), T);
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_dgj))

            r_proj = JET.report_opt(
                project_constraints!, (typeof(u), typeof(m));
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_proj))

            r_app_vec = JET.report_opt(
                GeometricSolvers.apply_preconditioner!,
                (typeof(out), typeof(pc), typeof(v));
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_app_vec))

            r_app_sub = JET.report_opt(
                GeometricSolvers.apply_preconditioner!,
                (typeof(out), typeof(pc), typeof(v_sub));
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_app_sub))

            r_ref3 = JET.report_opt(
                GeometricSolvers.refresh!,
                (typeof(pc), typeof(u), T);
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_ref3))

            cache = init_integrator(m, DiscreteGradient(), u, dt)
            r_ref5 = JET.report_opt(
                GeometricSolvers.refresh!,
                (typeof(pc), Nothing, typeof(u), typeof(v), typeof(cache.params));
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_ref5))

            r_step = JET.report_opt(
                step!, (typeof(u), typeof(cache));
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_step))
        end
    end
end

@testset "JET report_opt on ToroidalMHDClebsch, momentum_map, and ToroidalMHDPreconditioner hot paths" begin
    for T in (Float64, Float32)
        for graded in (false, true)
            mR = graded ? GradedMesh(6, convert(T, 9.5) .. convert(T, 10.5)) :
                 UniformMesh(6, convert(T, 9.5) .. convert(T, 10.5))
            mZ = graded ? GradedMesh(5, convert(T, -0.5) .. convert(T, 0.5)) :
                 UniformMesh(5, convert(T, -0.5) .. convert(T, 0.5))
            m = ToroidalMHDClebsch(mR, mZ, 2)
            pc = ToroidalMHDPreconditioner(m)
            n = state_length(m)
            u = zeros(T, n)
            u2 = zeros(T, n)
            v = zeros(T, n)
            out = zeros(T, n)
            V = zeros(T, n, 2)
            v_sub = @view V[:, 2]
            dt = convert(T, 0.05)

            r_mass = JET.report_opt(
                mass_apply!, (typeof(out), typeof(m), typeof(u));
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_mass))

            r_res = JET.report_opt(
                residual!, (typeof(out), typeof(m), typeof(u));
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_res))

            r_jvp = JET.report_opt(
                jvp!, (typeof(out), typeof(m), typeof(u), typeof(v));
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_jvp))

            r_dgr = JET.report_opt(
                Magnetohydrodynamics.dg_residual!,
                (typeof(out), typeof(m), typeof(u), typeof(u2), T);
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_dgr))

            r_dgj = JET.report_opt(
                Magnetohydrodynamics.dg_jvp!,
                (typeof(out), typeof(m), typeof(u), typeof(u2), typeof(v), T);
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_dgj))

            r_proj = JET.report_opt(
                project_constraints!, (typeof(u), typeof(m));
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_proj))

            r_inv = JET.report_opt(
                invariants, (typeof(m), typeof(u));
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_inv))

            r_mm = JET.report_opt(
                momentum_map, (typeof(m), typeof(u));
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_mm))

            r_app_vec = JET.report_opt(
                GeometricSolvers.apply_preconditioner!,
                (typeof(out), typeof(pc), typeof(v));
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_app_vec))

            r_app_sub = JET.report_opt(
                GeometricSolvers.apply_preconditioner!,
                (typeof(out), typeof(pc), typeof(v_sub));
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_app_sub))

            r_ref3 = JET.report_opt(
                GeometricSolvers.refresh!,
                (typeof(pc), typeof(u), T);
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_ref3))

            for method in (DiscreteGradient(), ImplicitMidpoint(), GaussLegendreRK(1))
                cache = init_integrator(m, method, u, dt)
                r_ref5 = JET.report_opt(
                    GeometricSolvers.refresh!,
                    (typeof(pc), Nothing, typeof(u), typeof(v), typeof(cache.params));
                    target_modules = (Magnetohydrodynamics,))
                @test isempty(JET.get_reports(r_ref5))
            end

            cache_dg = init_integrator(m, DiscreteGradient(), u, dt)
            r_step = JET.report_opt(
                step!, (typeof(u), typeof(cache_dg));
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_step))
        end
    end
end

@testset "JET report_opt on dissipative ToroidalMHDPotential and viscous ToroidalMHDPreconditioner hot paths" begin
    for T in (Float64, Float32)
        for graded in (false, true)
            mR = graded ? GradedMesh(6, convert(T, 9.5) .. convert(T, 10.5)) :
                 UniformMesh(6, convert(T, 9.5) .. convert(T, 10.5))
            mZ = graded ? GradedMesh(5, convert(T, -0.5) .. convert(T, 0.5)) :
                 UniformMesh(5, convert(T, -0.5) .. convert(T, 0.5))
            diss = ToroidalMHDDissipation(convert(T, 0.005), convert(T, 0.003), convert(T, 0.007))
            m = ToroidalMHDPotential(mR, mZ, 2; dissipation = diss)
            pc = ToroidalMHDPreconditioner(m)
            n = state_length(m)
            u = zeros(T, n)
            u2 = zeros(T, n)
            v = zeros(T, n)
            out = zeros(T, n)
            V = zeros(T, n, 2)
            v_sub = @view V[:, 2]
            dt = convert(T, 0.05)

            r_mass = JET.report_opt(
                mass_apply!, (typeof(out), typeof(m), typeof(u));
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_mass))

            r_res = JET.report_opt(
                residual!, (typeof(out), typeof(m), typeof(u));
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_res))

            r_jvp = JET.report_opt(
                jvp!, (typeof(out), typeof(m), typeof(u), typeof(v));
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_jvp))

            r_dgr = JET.report_opt(
                Magnetohydrodynamics.dg_residual!,
                (typeof(out), typeof(m), typeof(u), typeof(u2), T);
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_dgr))

            r_dgj = JET.report_opt(
                Magnetohydrodynamics.dg_jvp!,
                (typeof(out), typeof(m), typeof(u), typeof(u2), typeof(v), T);
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_dgj))

            r_proj = JET.report_opt(
                project_constraints!, (typeof(u), typeof(m));
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_proj))

            r_app_vec = JET.report_opt(
                GeometricSolvers.apply_preconditioner!,
                (typeof(out), typeof(pc), typeof(v));
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_app_vec))

            r_app_sub = JET.report_opt(
                GeometricSolvers.apply_preconditioner!,
                (typeof(out), typeof(pc), typeof(v_sub));
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_app_sub))

            r_ref3 = JET.report_opt(
                GeometricSolvers.refresh!,
                (typeof(pc), typeof(u), T);
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_ref3))

            cache = init_integrator(m, DiscreteGradient(), u, dt)
            r_ref5 = JET.report_opt(
                GeometricSolvers.refresh!,
                (typeof(pc), Nothing, typeof(u), typeof(v), typeof(cache.params));
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_ref5))
        end
    end
end

@testset "JET report_opt on MetriplecticMHDPotential and MetriplecticMHDPreconditioner hot paths" begin
    for T in (Float64, Float32)
        for graded in (false, true)
            mR = graded ? GradedMesh(6, convert(T, 9.5) .. convert(T, 10.5)) :
                 UniformMesh(6, convert(T, 9.5) .. convert(T, 10.5))
            mZ = graded ? GradedMesh(5, convert(T, -0.5) .. convert(T, 0.5)) :
                 UniformMesh(5, convert(T, -0.5) .. convert(T, 0.5))
            m = MetriplecticMHDPotential(mR, mZ, 2)
            pc = MetriplecticMHDPreconditioner(m)
            n = state_length(m)
            u = zeros(T, n)
            u2 = zeros(T, n)
            v = zeros(T, n)
            out = zeros(T, n)
            V = zeros(T, n, 2)
            v_sub = @view V[:, 2]
            dt = convert(T, 0.05)

            r_mass = JET.report_opt(
                mass_apply!, (typeof(out), typeof(m), typeof(u));
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_mass))

            r_res = JET.report_opt(
                residual!, (typeof(out), typeof(m), typeof(u));
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_res))

            r_jvp = JET.report_opt(
                jvp!, (typeof(out), typeof(m), typeof(u), typeof(v));
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_jvp))

            r_dgr = JET.report_opt(
                Magnetohydrodynamics.dg_residual!,
                (typeof(out), typeof(m), typeof(u), typeof(u2), T);
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_dgr))

            r_dgj = JET.report_opt(
                Magnetohydrodynamics.dg_jvp!,
                (typeof(out), typeof(m), typeof(u), typeof(u2), typeof(v), T);
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_dgj))

            r_proj = JET.report_opt(
                project_constraints!, (typeof(u), typeof(m));
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_proj))

            r_tr = JET.report_opt(
                time_reversal!, (typeof(out), typeof(m), typeof(u));
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_tr))

            r_inv = JET.report_opt(
                invariants, (typeof(m), typeof(u));
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_inv))

            r_app_vec = JET.report_opt(
                GeometricSolvers.apply_preconditioner!,
                (typeof(out), typeof(pc), typeof(v));
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_app_vec))

            r_app_sub = JET.report_opt(
                GeometricSolvers.apply_preconditioner!,
                (typeof(out), typeof(pc), typeof(v_sub));
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_app_sub))

            r_ref3 = JET.report_opt(
                GeometricSolvers.refresh!,
                (typeof(pc), typeof(u), T);
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_ref3))

            cache = init_integrator(m, DiscreteGradient(), u, dt)
            r_ref5 = JET.report_opt(
                GeometricSolvers.refresh!,
                (typeof(pc), Nothing, typeof(u), typeof(v), typeof(cache.params));
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_ref5))

            r_step = JET.report_opt(
                step!, (typeof(u), typeof(cache));
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_step))
        end
    end
end

@testset "JET report_opt on dissipative MetriplecticMHDPotential and viscous MetriplecticMHDPreconditioner hot paths" begin
    for T in (Float64, Float32)
        for graded in (false, true)
            mR = graded ? GradedMesh(6, convert(T, 9.5) .. convert(T, 10.5)) :
                 UniformMesh(6, convert(T, 9.5) .. convert(T, 10.5))
            mZ = graded ? GradedMesh(5, convert(T, -0.5) .. convert(T, 0.5)) :
                 UniformMesh(5, convert(T, -0.5) .. convert(T, 0.5))
            dt = convert(T, 0.05)

            diss = CompositeDissipation(
                JorekViscosity(convert(T, 0.01); order = 1),
                NewtonianViscosity(convert(T, 0.01), convert(T, 0.005)),
                OnsagerDiffusion(
                    convert(T, 0.02), convert(T, 0.01);
                    coupling = :type_b, cross_coupling = :fickian))
            m = MetriplecticMHDPotential(mR, mZ, 2; dissipation = diss)
            pc = MetriplecticMHDPreconditioner(m)
            n = state_length(m)
            u = zeros(T, n)
            u2 = zeros(T, n)
            v = zeros(T, n)
            out = zeros(T, n)
            V = zeros(T, n, 2)
            v_sub = @view V[:, 2]

            r_mass = JET.report_opt(
                mass_apply!, (typeof(out), typeof(m), typeof(u));
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_mass))

            r_res = JET.report_opt(
                residual!, (typeof(out), typeof(m), typeof(u));
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_res))

            r_jvp = JET.report_opt(
                jvp!, (typeof(out), typeof(m), typeof(u), typeof(v));
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_jvp))

            r_dgr = JET.report_opt(
                Magnetohydrodynamics.dg_residual!,
                (typeof(out), typeof(m), typeof(u), typeof(u2), T);
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_dgr))

            r_dgj = JET.report_opt(
                Magnetohydrodynamics.dg_jvp!,
                (typeof(out), typeof(m), typeof(u), typeof(u2), typeof(v), T);
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_dgj))

            r_app_vec = JET.report_opt(
                GeometricSolvers.apply_preconditioner!,
                (typeof(out), typeof(pc), typeof(v));
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_app_vec))

            r_app_sub = JET.report_opt(
                GeometricSolvers.apply_preconditioner!,
                (typeof(out), typeof(pc), typeof(v_sub));
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_app_sub))

            r_ref3 = JET.report_opt(
                GeometricSolvers.refresh!,
                (typeof(pc), typeof(u), T);
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_ref3))

            cache = init_integrator(m, DiscreteGradient(), u, dt)
            r_ref5 = JET.report_opt(
                GeometricSolvers.refresh!,
                (typeof(pc), Nothing, typeof(u), typeof(v), typeof(cache.params));
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_ref5))

            r_step = JET.report_opt(
                step!, (typeof(u), typeof(cache));
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_step))
        end
    end
end

@testset "JET report_opt on MetriplecticStrangSplitting, viscous_substep!, and positivity solvers" begin
    for T in (Float64, Float32)
        mR = UniformMesh(5, convert(T, 9.5) .. convert(T, 10.5))
        mZ = UniformMesh(5, convert(T, -0.5) .. convert(T, 0.5))
        dt = convert(T, 0.05)

        mod_j = MetriplecticMHDPotential(
            mR, mZ, 2; dissipation = JorekViscosity(convert(T, 0.05)))
        u = zeros(T, state_length(mod_j))
        u_next = zeros(T, state_length(mod_j))

        r_visc = JET.report_opt(
            viscous_substep!, (typeof(u_next), typeof(mod_j), typeof(u), T);
            target_modules = (Magnetohydrodynamics,))
        @test isempty(JET.get_reports(r_visc))

        n = 6
        T_vec = ones(T, n)
        m_vec = ones(T, n)
        T_out = similar(T_vec)
        m_out = similar(m_vec)
        L = zeros(T, n, n)
        ws_lm = LogMeanHeatWorkspace(n, T)
        ws_dm = DualMassHeatWorkspace(n, T)

        r_lm = JET.report_opt(
            (to, tp, mv, Lm, d, w) -> logmean_heat_step!(to, tp, mv, Lm, d; workspace = w),
            (typeof(T_out), typeof(T_vec), typeof(m_vec), typeof(L), T, typeof(ws_lm));
            target_modules = (Magnetohydrodynamics,))
        @test isempty(JET.get_reports(r_lm))

        r_dm = JET.report_opt(
            (mo, to, mp, tp, Lm, d, w) -> dual_mass_heat_step!(
                mo, to, mp, tp, Lm, d; workspace = w),
            (typeof(m_out), typeof(T_out), typeof(m_vec), typeof(T_vec),
                typeof(L), T, typeof(ws_dm));
            target_modules = (Magnetohydrodynamics,))
        @test isempty(JET.get_reports(r_dm))

        pc_j = MetriplecticMHDPreconditioner(mod_j)
        ls_j = GMRES(; maxiter = 50, restart = 25, flexible = true, preconditioner = pc_j)
        for use_vs in (false, true)
            cache = init_integrator(
                mod_j,
                MetriplecticStrangSplitting(; viscous_substep = use_vs, cg_maxiter = 4),
                u, dt; linsolve = ls_j)
            r_step = JET.report_opt(
                step!, (typeof(u), typeof(cache));
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_step))

            r_int = JET.report_opt(
                integrate!, (typeof(u), typeof(cache), Int);
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_int))

            r_rst = JET.report_opt(
                reset!, (typeof(cache), typeof(u));
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_rst))
        end
    end
end

@testset "JET report_opt on MetriplecticMHDPotential relaxation dissipation hot paths" begin
    _jet_wall_alpha(R, Z) = sin(pi * (R - 9.5))^2 * sin(pi * (Z + 0.5))^2
    _jet_eta(z) = oftype(z.phi, 1e-3) * (one(z.phi) + oftype(z.phi, 2.0) * z.phi)
    _jet_zb(z) = oftype(z.T, 1e-3) * (one(z.T) + oftype(z.T, 0.1) * z.T)
    _jet_al(z) = oftype(z.phi, 1e-4) * (one(z.phi) + z.phi * z.phi)
    _jet_pot(X, z) = oftype(z.T, 0.01) * z.T * z.T * (X[1] * X[1] + X[2] * X[2])

    for T in (Float64, Float32)
        mR = UniformMesh(5, convert(T, 9.5) .. convert(T, 10.5))
        mZ = UniformMesh(5, convert(T, -0.5) .. convert(T, 0.5))

        ops = (
            MetriplecticDoubleBracket(convert(T, 1e-4)),
            MetriplecticDoubleBracket(_jet_wall_alpha),
            GlobalRelaxation(convert(T, 0.2); weight = :mu),
            GlobalRelaxation(convert(T, 5e-5); weight = :V),
            StateDependentClosure(eta = _jet_eta, zeta_b = _jet_zb, alpha = _jet_al),
            StateDependentClosure(zeta_b = _jet_zb),
            ConvexDissipationPotential(; kappa = convert(T, 0.015), alpha_fs = convert(T, 0.3)),
            ConvexDissipationPotential(_jet_pot),
            CompositeDissipation(
                MetriplecticDoubleBracket(convert(T, 1e-4)),
                GlobalRelaxation(convert(T, 0.2); weight = :mu),
                StateDependentClosure(eta = _jet_eta, zeta_b = _jet_zb, alpha = _jet_al),
                ConvexDissipationPotential(; kappa = convert(T, 0.015), alpha_fs = convert(T, 0.3))
            )
        )

        for op in ops
            m = MetriplecticMHDPotential(mR, mZ, 2; dissipation = op)
            n = state_length(m)
            u = zeros(T, n)
            u2 = zeros(T, n)
            v = zeros(T, n)
            out = zeros(T, n)

            r_res = JET.report_opt(
                residual!, (typeof(out), typeof(m), typeof(u));
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_res))

            r_jvp = JET.report_opt(
                jvp!, (typeof(out), typeof(m), typeof(u), typeof(v));
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_jvp))

            r_dgr = JET.report_opt(
                Magnetohydrodynamics.dg_residual!,
                (typeof(out), typeof(m), typeof(u), typeof(u2), T);
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_dgr))

            r_dgj = JET.report_opt(
                Magnetohydrodynamics.dg_jvp!,
                (typeof(out), typeof(m), typeof(u), typeof(u2), typeof(v), T);
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_dgj))
        end

        for cdp_op in (
            ConvexDissipationPotential(; kappa = convert(T, 0.015), alpha_fs = convert(T, 0.3)),
            ConvexDissipationPotential(_jet_pot)
        )
            m_dir = MetriplecticMHDPotential(
                mR, mZ, 2; dissipation = cdp_op, wall_bc = :dirichlet)
            n = state_length(m_dir)
            u = zeros(T, n)
            u2 = zeros(T, n)
            v = zeros(T, n)
            out = zeros(T, n)

            r_mass = JET.report_opt(
                mass_apply!, (typeof(out), typeof(m_dir), typeof(u));
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_mass))

            r_res = JET.report_opt(
                residual!, (typeof(out), typeof(m_dir), typeof(u));
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_res))

            r_jvp = JET.report_opt(
                jvp!, (typeof(out), typeof(m_dir), typeof(u), typeof(v));
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_jvp))

            r_dgr = JET.report_opt(
                Magnetohydrodynamics.dg_residual!,
                (typeof(out), typeof(m_dir), typeof(u), typeof(u2), T);
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_dgr))

            r_dgj = JET.report_opt(
                Magnetohydrodynamics.dg_jvp!,
                (typeof(out), typeof(m_dir), typeof(u), typeof(u2), typeof(v), T);
                target_modules = (Magnetohydrodynamics,))
            @test isempty(JET.get_reports(r_dgj))
        end
    end
end

@testset "JET report_opt on MetriplecticMHDVelocity hot paths" begin
    for T in (Float64, Float32)
        for graded in (false, true)
            mR = graded ? GradedMesh(5, convert(T, 9.5) .. convert(T, 10.5)) :
                 UniformMesh(5, convert(T, 9.5) .. convert(T, 10.5))
            mZ = graded ? GradedMesh(4, convert(T, -0.5) .. convert(T, 0.5)) :
                 UniformMesh(4, convert(T, -0.5) .. convert(T, 0.5))
            dt = convert(T, 0.02)
            diss = CompositeDissipation(
                NewtonianViscosity(convert(T, 0.01), convert(T, 0.005)),
                OnsagerDiffusion(
                    convert(T, 0.02), convert(T, 0.01);
                    coupling = :type_a, cross_coupling = :fickian))

            for m in (
                MetriplecticMHDVelocity(mR, mZ, 2),
                MetriplecticMHDVelocity(mR, mZ, 2; dissipation = diss),
                MetriplecticMHDVelocity(
                mR, mZ, 2; dissipation = diss, wall_bc = :dirichlet)
            )
                n = state_length(m)
                u = zeros(T, n)
                u2 = zeros(T, n)
                v = zeros(T, n)
                out = zeros(T, n)
                n_mat = zeros(T, size(field_space(m).dynamical.n)...)
                n_vec = vec(n_mat)
                nw = prod(size(m.complex.V1[1])) + prod(size(m.complex.V1[2]))
                w_in = zeros(T, nw)
                w_out = zeros(T, nw)

                r_mass = JET.report_opt(
                    mass_apply!, (typeof(out), typeof(m), typeof(u));
                    target_modules = (Magnetohydrodynamics,))
                @test isempty(JET.get_reports(r_mass))

                r_res = JET.report_opt(
                    residual!, (typeof(out), typeof(m), typeof(u));
                    target_modules = (Magnetohydrodynamics,))
                @test isempty(JET.get_reports(r_res))

                r_jvp = JET.report_opt(
                    jvp!, (typeof(out), typeof(m), typeof(u), typeof(v));
                    target_modules = (Magnetohydrodynamics,))
                @test isempty(JET.get_reports(r_jvp))

                r_dgr = JET.report_opt(
                    Magnetohydrodynamics.dg_residual!,
                    (typeof(out), typeof(m), typeof(u), typeof(u2), T);
                    target_modules = (Magnetohydrodynamics,))
                @test isempty(JET.get_reports(r_dgr))

                r_dgj = JET.report_opt(
                    Magnetohydrodynamics.dg_jvp!,
                    (typeof(out), typeof(m), typeof(u), typeof(u2), typeof(v), T);
                    target_modules = (Magnetohydrodynamics,))
                @test isempty(JET.get_reports(r_dgj))

                r_proj = JET.report_opt(
                    project_constraints!, (typeof(u), typeof(m));
                    target_modules = (Magnetohydrodynamics,))
                @test isempty(JET.get_reports(r_proj))

                r_leray = JET.report_opt(
                    leray_project!, (typeof(w_out), typeof(m), typeof(n_mat), typeof(w_in));
                    target_modules = (Magnetohydrodynamics,))
                @test isempty(JET.get_reports(r_leray))

                r_leray_vec = JET.report_opt(
                    leray_project!, (typeof(w_out), typeof(m), typeof(n_vec), typeof(w_in));
                    target_modules = (Magnetohydrodynamics,))
                @test isempty(JET.get_reports(r_leray_vec))

                r_tr = JET.report_opt(
                    time_reversal!, (typeof(out), typeof(m), typeof(u));
                    target_modules = (Magnetohydrodynamics,))
                @test isempty(JET.get_reports(r_tr))

                r_inv = JET.report_opt(
                    invariants, (typeof(m), typeof(u));
                    target_modules = (Magnetohydrodynamics,))
                @test isempty(JET.get_reports(r_inv))

                cache = init_integrator(m, DiscreteGradient(), u, dt)
                r_step = JET.report_opt(
                    step!, (typeof(u), typeof(cache));
                    target_modules = (Magnetohydrodynamics,))
                @test isempty(JET.get_reports(r_step))
            end
        end
    end
end

@testset "JET report_opt on MetriplecticMHDClebsch, MetriplecticMHDAugmentedClebsch, and Clebsch MetriplecticMHDPreconditioner hot paths" begin
    for T in Any[Float64, Float32]
        for graded in (false, true)
            mR = graded ? GradedMesh(5, convert(T, 9.5) .. convert(T, 10.5)) :
                 UniformMesh(5, convert(T, 9.5) .. convert(T, 10.5))
            mZ = graded ? GradedMesh(4, convert(T, -0.5) .. convert(T, 0.5)) :
                 UniformMesh(4, convert(T, -0.5) .. convert(T, 0.5))
            dt = convert(T, 0.05)

            diss = CompositeDissipation(
                JorekViscosity(convert(T, 0.01); order = 1),
                NewtonianViscosity(convert(T, 0.01), convert(T, 0.005)),
                OnsagerDiffusion(
                    convert(T, 0.02), convert(T, 0.01);
                    coupling = :type_b, cross_coupling = :fickian))

            for m in Any[
                MetriplecticMHDClebsch(mR, mZ, 2),
                MetriplecticMHDAugmentedClebsch(mR, mZ, 2),
                MetriplecticMHDAugmentedClebsch(mR, mZ, 2; dissipation = diss),
                MetriplecticMHDAugmentedClebsch(
                    mR, mZ, 2; dissipation = diss, wall_bc = :dirichlet)
            ]
                pc = MetriplecticMHDPreconditioner(m)
                n = state_length(m)
                u = zeros(T, n)
                u2 = zeros(T, n)
                v = zeros(T, n)
                out = zeros(T, n)
                V = zeros(T, n, 2)
                v_sub = @view V[:, 2]

                r_mass = JET.report_opt(
                    mass_apply!, (typeof(out), typeof(m), typeof(u));
                    target_modules = (Magnetohydrodynamics,))
                @test isempty(JET.get_reports(r_mass))

                r_res = JET.report_opt(
                    residual!, (typeof(out), typeof(m), typeof(u));
                    target_modules = (Magnetohydrodynamics,))
                @test isempty(JET.get_reports(r_res))

                r_jvp = JET.report_opt(
                    jvp!, (typeof(out), typeof(m), typeof(u), typeof(v));
                    target_modules = (Magnetohydrodynamics,))
                @test isempty(JET.get_reports(r_jvp))

                r_dgr = JET.report_opt(
                    Magnetohydrodynamics.dg_residual!,
                    (typeof(out), typeof(m), typeof(u), typeof(u2), T);
                    target_modules = (Magnetohydrodynamics,))
                @test isempty(JET.get_reports(r_dgr))

                r_dgj = JET.report_opt(
                    Magnetohydrodynamics.dg_jvp!,
                    (typeof(out), typeof(m), typeof(u), typeof(u2), typeof(v), T);
                    target_modules = (Magnetohydrodynamics,))
                @test isempty(JET.get_reports(r_dgj))

                r_proj = JET.report_opt(
                    project_constraints!, (typeof(u), typeof(m));
                    target_modules = (Magnetohydrodynamics,))
                @test isempty(JET.get_reports(r_proj))

                r_tr = JET.report_opt(
                    time_reversal!, (typeof(out), typeof(m), typeof(u));
                    target_modules = (Magnetohydrodynamics,))
                @test isempty(JET.get_reports(r_tr))

                r_inv = JET.report_opt(
                    invariants, (typeof(m), typeof(u));
                    target_modules = (Magnetohydrodynamics,))
                @test isempty(JET.get_reports(r_inv))

                r_mm = JET.report_opt(
                    momentum_map, (typeof(m), typeof(u));
                    target_modules = (Magnetohydrodynamics,))
                @test isempty(JET.get_reports(r_mm))

                r_app_vec = JET.report_opt(
                    GeometricSolvers.apply_preconditioner!,
                    (typeof(out), typeof(pc), typeof(v));
                    target_modules = (Magnetohydrodynamics,))
                @test isempty(JET.get_reports(r_app_vec))

                r_app_sub = JET.report_opt(
                    GeometricSolvers.apply_preconditioner!,
                    (typeof(out), typeof(pc), typeof(v_sub));
                    target_modules = (Magnetohydrodynamics,))
                @test isempty(JET.get_reports(r_app_sub))

                r_ref3 = JET.report_opt(
                    GeometricSolvers.refresh!,
                    (typeof(pc), typeof(u), T);
                    target_modules = (Magnetohydrodynamics,))
                @test isempty(JET.get_reports(r_ref3))

                cache = init_integrator(m, DiscreteGradient(), u, dt)
                r_ref5 = JET.report_opt(
                    GeometricSolvers.refresh!,
                    (typeof(pc), Nothing, typeof(u), typeof(v), typeof(cache.params));
                    target_modules = (Magnetohydrodynamics,))
                @test isempty(JET.get_reports(r_ref5))

                r_step = JET.report_opt(
                    step!, (typeof(u), typeof(cache));
                    target_modules = (Magnetohydrodynamics,))
                @test isempty(JET.get_reports(r_step))
            end
        end
    end
end
