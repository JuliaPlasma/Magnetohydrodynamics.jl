# JET.jl static analysis of this package's own code.
#
# `target_modules = (Magnetohydrodynamics,)` keeps the reports whose innermost frame is in this
# package; a report raised inside a dependency is not this file's concern.

using GeometricSolvers
using JET
using Magnetohydrodynamics
using SimpleSplines
using Test

const _JET_SEEN = Set{Any}()

function _test_jet_opt(@nospecialize(f), @nospecialize(argtypes))
    sig = (f, argtypes)
    if sig in _JET_SEEN
        return nothing
    end
    push!(_JET_SEEN, sig)
    r = JET.report_opt(f, argtypes; target_modules = (Magnetohydrodynamics,))
    @test isempty(JET.get_reports(r))
    return nothing
end

# The DG load kernels take a geometry union and sit behind a `@noinline` call, so check them
# directly on the model's own geometry, with the default `project` and with the keyword.
function _test_jet_dg_load_kernels(@nospecialize(m), u::AbstractVector)
    lay = layout(m)
    M = typeof(field_view(u, lay, :m))
    S = typeof(field_view(u, lay, :stilde))
    P = typeof(field_view(u, lay, :phi))
    G = typeof(m.geom)
    W = typeof(m.work)
    kw = NamedTuple{(:project,), Tuple{Bool}}
    f_dg = Magnetohydrodynamics._mt_compute_dg_functional_derivs!
    f_dg_jvp = Magnetohydrodynamics._mt_compute_dg_functional_derivs_and_jvp!
    _test_jet_opt(f_dg, (G, M, S, P, M, S, P, W))
    _test_jet_opt(Core.kwcall, (kw, typeof(f_dg), G, M, S, P, M, S, P, W))
    _test_jet_opt(f_dg_jvp, (G, M, S, P, M, S, P, M, S, P, W))
    _test_jet_opt(Core.kwcall, (kw, typeof(f_dg_jvp), G, M, S, P, M, S, P, M, S, P, W))
    return nothing
end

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

        _test_jet_opt(field_view, (typeof(u), typeof(layout), Symbol))

        for br in (CyclicBracket(fs), RawBracket(fs))
            _test_jet_opt(bracket!, (typeof(out), typeof(br), typeof(a), typeof(b)))
            _test_jet_opt(bracket!, (typeof(ov), typeof(br), typeof(av), typeof(bv)))
            _test_jet_opt(
                bracket_jvp!,
                (typeof(out), typeof(br), typeof(a), typeof(b), typeof(δa), typeof(δb))
            )
            _test_jet_opt(
                bracket_jvp!,
                (typeof(ov), typeof(br), typeof(av), typeof(bv), typeof(av), typeof(bv))
            )
        end
    end
end

@testset "JET report_opt on ReducedMHD hot paths" begin
    for (T, bcs) in (
        (Float64, (Periodic(), Dirichlet())),
        (Float32, (Periodic(),))
    )
        for bc in bcs
            B = if bc isa Periodic
                BSplineBasis(UniformMesh(6, zero(T) .. one(T)), 2, Periodic()) ⊗
                BSplineBasis(UniformMesh(6, zero(T) .. T(1.2)), 3, Periodic())
            else
                BSplineBasis(UniformMesh(6, zero(T) .. one(T)), 2, Dirichlet()) ⊗
                BSplineBasis(UniformMesh(6, zero(T) .. T(1.2)), 2, Dirichlet())
            end
            fs = FieldSpace(B)
            for form in (:reduced, :coupled)
                m = ReducedMHD(fs; de = T(0.2), formulation = form)
                n = state_length(m)
                u = zeros(T, n)
                v = zeros(T, n)
                out = zeros(T, n)

                _test_jet_opt(mass_apply!, (typeof(out), typeof(m), typeof(u)))
                _test_jet_opt(residual!, (typeof(out), typeof(m), typeof(u)))
                _test_jet_opt(jvp!, (typeof(out), typeof(m), typeof(u), typeof(v)))
                _test_jet_opt(project_constraints!, (typeof(u), typeof(m)))

                m_db = ReducedMHD(fs; de = T(0.2), formulation = form,
                    dissipation = DoubleBracketDissipation(T(0.01)))
                _test_jet_opt(residual!, (typeof(out), typeof(m_db), typeof(u)))
                _test_jet_opt(jvp!, (typeof(out), typeof(m_db), typeof(u), typeof(v)))
            end
        end
    end
end

@testset "JET report_opt on integrator warm step!, integrate!, and reset!" begin
    # Orthogonal coverage across methods, predictors, formulations and precisions instead of
    # their full 48-type Cartesian product.
    function _check_integrator_jet(m, method, pred, T)
        u0 = zeros(T, state_length(m))
        cache = init_integrator(m, method, u0, T(0.05); predictor = pred)
        _test_jet_opt(step!, (typeof(u0), typeof(cache)))
        _test_jet_opt(step!, (typeof(cache),))
        _test_jet_opt(integrate!, (typeof(u0), typeof(cache), Int))
        _test_jet_opt(integrate!, (typeof(cache), Int))
        _test_jet_opt(reset!, (typeof(cache), typeof(u0)))
    end

    B64 = BSplineBasis(UniformMesh(6, 0.0 .. 2π), 2, Periodic()) ⊗
          BSplineBasis(UniformMesh(6, 0.0 .. 2π), 2, Periodic())
    fs64 = FieldSpace(B64)
    m64_red = ReducedMHD(fs64; de = 0.2, formulation = :reduced)
    m64_cpl = ReducedMHD(fs64; de = 0.2, formulation = :coupled)
    for method in (ImplicitMidpoint(), GaussLegendreRK(1),
        GaussLegendreRK(2), GaussLegendreRK(3))
        _check_integrator_jet(m64_red, method, PreviousState(), Float64)
    end
    for pred in (LinearExtrapolation(), HermiteExtrapolation())
        _check_integrator_jet(m64_red, ImplicitMidpoint(), pred, Float64)
    end
    _check_integrator_jet(m64_cpl, ImplicitMidpoint(), LinearExtrapolation(), Float64)

    B32 = BSplineBasis(UniformMesh(6, 0.0f0 .. Float32(2π)), 2, Periodic()) ⊗
          BSplineBasis(UniformMesh(6, 0.0f0 .. Float32(2π)), 2, Periodic())
    m32_red = ReducedMHD(FieldSpace(B32); de = 0.2f0, formulation = :reduced)
    _check_integrator_jet(m32_red, ImplicitMidpoint(), PreviousState(), Float32)
    _check_integrator_jet(m32_red, GaussLegendreRK(2), HermiteExtrapolation(), Float32)
end

@testset "JET report_opt on ChaconPreconditioner refresh! and apply_preconditioner!" begin
    for (T, configs) in (
        (
        Float64, ((Periodic(), :reduced), (Periodic(), :coupled), (Dirichlet(), :reduced))),
        (Float32, ((Periodic(), :reduced),))
    )
        for (bc, form) in configs
            B = if bc isa Periodic
                BSplineBasis(UniformMesh(6, zero(T) .. T(2π)), 2, Periodic()) ⊗
                BSplineBasis(UniformMesh(6, zero(T) .. T(2π)), 2, Periodic())
            else
                BSplineBasis(UniformMesh(6, zero(T) .. one(T)), 2, Dirichlet()) ⊗
                BSplineBasis(UniformMesh(6, zero(T) .. one(T)), 2, Dirichlet())
            end
            m = ReducedMHD(FieldSpace(B); de = T(0.2), formulation = form)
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

            _test_jet_opt(
                GeometricSolvers.refresh!,
                (typeof(pc), typeof(prob), typeof(u0), typeof(u0), typeof(p))
            )
            _test_jet_opt(
                GeometricSolvers.apply_preconditioner!,
                (typeof(z), typeof(pc), typeof(v_vec))
            )
            _test_jet_opt(
                GeometricSolvers.apply_preconditioner!,
                (typeof(z), typeof(pc), typeof(v_sub))
            )
        end
    end
end

@testset "JET report_opt on IdealMHD and IdealMHDPreconditioner hot paths" begin
    for (T, bcs) in ((Float64, (Periodic(), Dirichlet())), (Float32, (Periodic(),)))
        for bc in bcs
            V0 = if bc isa Periodic
                BSplineBasis(UniformMesh(6, zero(T) .. T(2π)), 2, Periodic()) ⊗
                BSplineBasis(UniformMesh(5, zero(T) .. T(2π)), 2, Periodic())
            else
                BSplineBasis(UniformMesh(6, zero(T) .. one(T)), 2, Dirichlet()) ⊗
                BSplineBasis(UniformMesh(5, zero(T) .. one(T)), 2, Dirichlet())
            end
            m = IdealMHD(V0)
            pc = IdealMHDPreconditioner(m)
            n = state_length(m)
            u = zeros(T, n)
            v = zeros(T, n)
            out = zeros(T, n)
            V = zeros(T, n, 2)
            v_sub = @view V[:, 2]

            _test_jet_opt(mass_apply!, (typeof(out), typeof(m), typeof(u)))
            _test_jet_opt(residual!, (typeof(out), typeof(m), typeof(u)))
            _test_jet_opt(jvp!, (typeof(out), typeof(m), typeof(u), typeof(v)))
            _test_jet_opt(project_constraints!, (typeof(u), typeof(m)))
            _test_jet_opt(
                GeometricSolvers.apply_preconditioner!,
                (typeof(out), typeof(pc), typeof(v))
            )
            _test_jet_opt(
                GeometricSolvers.apply_preconditioner!,
                (typeof(out), typeof(pc), typeof(v_sub))
            )
        end
    end
end

@testset "JET report_opt on InertialMHD and InertialMHDPreconditioner hot paths" begin
    for (T, bcs) in ((Float64, (Periodic(), Dirichlet())), (Float32, (Periodic(),)))
        for bc in bcs
            V0 = if bc isa Periodic
                BSplineBasis(UniformMesh(6, zero(T) .. T(2π)), 2, Periodic()) ⊗
                BSplineBasis(UniformMesh(5, zero(T) .. T(2π)), 2, Periodic())
            else
                BSplineBasis(UniformMesh(6, zero(T) .. one(T)), 2, Dirichlet()) ⊗
                BSplineBasis(UniformMesh(5, zero(T) .. one(T)), 2, Dirichlet())
            end
            m = InertialMHD(V0; de = T(0.2))
            pc = InertialMHDPreconditioner(m)
            n = state_length(m)
            u = zeros(T, n)
            v = zeros(T, n)
            out = zeros(T, n)
            V = zeros(T, n, 2)
            v_sub = @view V[:, 2]

            _test_jet_opt(mass_apply!, (typeof(out), typeof(m), typeof(u)))
            _test_jet_opt(residual!, (typeof(out), typeof(m), typeof(u)))
            _test_jet_opt(jvp!, (typeof(out), typeof(m), typeof(u), typeof(v)))
            _test_jet_opt(project_constraints!, (typeof(u), typeof(m)))
            _test_jet_opt(
                GeometricSolvers.apply_preconditioner!,
                (typeof(out), typeof(pc), typeof(v))
            )
            _test_jet_opt(
                GeometricSolvers.apply_preconditioner!,
                (typeof(out), typeof(pc), typeof(v_sub))
            )

            p_stage = (; model = m, u_prev = u, dt = T(0.1))
            _test_jet_opt(GeometricSolvers.refresh!, (typeof(pc), typeof(u), T))
            _test_jet_opt(
                GeometricSolvers.refresh!,
                (typeof(pc), Nothing, typeof(u), typeof(v), typeof(p_stage))
            )
        end
    end
end

@testset "JET report_opt on ToroidalMHDPotential, DiscreteGradient, and ToroidalMHDPreconditioner hot paths" begin
    for (T, graded) in ((Float64, false), (Float64, true), (Float32, false))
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

        _test_jet_opt(mass_apply!, (typeof(out), typeof(m), typeof(u)))
        _test_jet_opt(residual!, (typeof(out), typeof(m), typeof(u)))
        _test_jet_opt(jvp!, (typeof(out), typeof(m), typeof(u), typeof(v)))
        _test_jet_opt(
            Magnetohydrodynamics.dg_residual!,
            (typeof(out), typeof(m), typeof(u), typeof(u2), T)
        )
        _test_jet_opt(
            Magnetohydrodynamics.dg_jvp!,
            (typeof(out), typeof(m), typeof(u), typeof(u2), typeof(v), T)
        )
        _test_jet_opt(project_constraints!, (typeof(u), typeof(m)))
        _test_jet_opt(
            GeometricSolvers.apply_preconditioner!,
            (typeof(out), typeof(pc), typeof(v))
        )
        _test_jet_opt(
            GeometricSolvers.apply_preconditioner!,
            (typeof(out), typeof(pc), typeof(v_sub))
        )
        _test_jet_opt(GeometricSolvers.refresh!, (typeof(pc), typeof(u), T))

        cache = init_integrator(m, DiscreteGradient(), u, dt)
        _test_jet_opt(
            GeometricSolvers.refresh!,
            (typeof(pc), Nothing, typeof(u), typeof(v), typeof(cache.params))
        )
        _test_jet_opt(step!, (typeof(u), typeof(cache)))
    end
end

@testset "JET report_opt on ToroidalMHDClebsch, momentum_map, and ToroidalMHDPreconditioner hot paths" begin
    for (T, graded) in ((Float64, false), (Float32, false))
        mR = UniformMesh(6, convert(T, 9.5) .. convert(T, 10.5))
        mZ = UniformMesh(5, convert(T, -0.5) .. convert(T, 0.5))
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

        _test_jet_opt(mass_apply!, (typeof(out), typeof(m), typeof(u)))
        _test_jet_opt(residual!, (typeof(out), typeof(m), typeof(u)))
        _test_jet_opt(jvp!, (typeof(out), typeof(m), typeof(u), typeof(v)))
        _test_jet_opt(
            Magnetohydrodynamics.dg_residual!,
            (typeof(out), typeof(m), typeof(u), typeof(u2), T)
        )
        _test_jet_opt(
            Magnetohydrodynamics.dg_jvp!,
            (typeof(out), typeof(m), typeof(u), typeof(u2), typeof(v), T)
        )
        _test_jet_opt(project_constraints!, (typeof(u), typeof(m)))
        _test_jet_opt(invariants, (typeof(m), typeof(u)))
        _test_jet_opt(momentum_map, (typeof(m), typeof(u)))
        _test_jet_opt(
            GeometricSolvers.apply_preconditioner!,
            (typeof(out), typeof(pc), typeof(v))
        )
        _test_jet_opt(
            GeometricSolvers.apply_preconditioner!,
            (typeof(out), typeof(pc), typeof(v_sub))
        )
        _test_jet_opt(GeometricSolvers.refresh!, (typeof(pc), typeof(u), T))

        cache_dg = init_integrator(m, DiscreteGradient(), u, dt)
        _test_jet_opt(
            GeometricSolvers.refresh!,
            (typeof(pc), Nothing, typeof(u), typeof(v), typeof(cache_dg.params))
        )
        _test_jet_opt(step!, (typeof(u), typeof(cache_dg)))
        if T === Float64
            for method in (ImplicitMidpoint(), GaussLegendreRK(1))
                cache = init_integrator(m, method, u, dt)
                _test_jet_opt(
                    GeometricSolvers.refresh!,
                    (typeof(pc), Nothing, typeof(u), typeof(v), typeof(cache.params))
                )
            end
        end
    end
end

@testset "JET report_opt on dissipative ToroidalMHDPotential and viscous ToroidalMHDPreconditioner hot paths" begin
    for T in (Float64, Float32)
        mR = UniformMesh(6, convert(T, 9.5) .. convert(T, 10.5))
        mZ = UniformMesh(5, convert(T, -0.5) .. convert(T, 0.5))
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

        _test_jet_opt(mass_apply!, (typeof(out), typeof(m), typeof(u)))
        _test_jet_opt(residual!, (typeof(out), typeof(m), typeof(u)))
        _test_jet_opt(jvp!, (typeof(out), typeof(m), typeof(u), typeof(v)))
        _test_jet_opt(
            Magnetohydrodynamics.dg_residual!,
            (typeof(out), typeof(m), typeof(u), typeof(u2), T)
        )
        _test_jet_opt(
            Magnetohydrodynamics.dg_jvp!,
            (typeof(out), typeof(m), typeof(u), typeof(u2), typeof(v), T)
        )
        _test_jet_opt(project_constraints!, (typeof(u), typeof(m)))
        _test_jet_opt(
            GeometricSolvers.apply_preconditioner!,
            (typeof(out), typeof(pc), typeof(v))
        )
        _test_jet_opt(
            GeometricSolvers.apply_preconditioner!,
            (typeof(out), typeof(pc), typeof(v_sub))
        )
        _test_jet_opt(GeometricSolvers.refresh!, (typeof(pc), typeof(u), T))

        cache = init_integrator(m, DiscreteGradient(), u, dt)
        _test_jet_opt(
            GeometricSolvers.refresh!,
            (typeof(pc), Nothing, typeof(u), typeof(v), typeof(cache.params))
        )
    end
end

@testset "JET report_opt on MetriplecticMHDPotential and MetriplecticMHDPreconditioner hot paths" begin
    for (T, graded) in ((Float64, false), (Float64, true))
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

        _test_jet_opt(mass_apply!, (typeof(out), typeof(m), typeof(u)))
        _test_jet_opt(residual!, (typeof(out), typeof(m), typeof(u)))
        _test_jet_opt(jvp!, (typeof(out), typeof(m), typeof(u), typeof(v)))
        _test_jet_opt(
            Magnetohydrodynamics.dg_residual!,
            (typeof(out), typeof(m), typeof(u), typeof(u2), T)
        )
        _test_jet_opt(
            Magnetohydrodynamics.dg_jvp!,
            (typeof(out), typeof(m), typeof(u), typeof(u2), typeof(v), T)
        )
        _test_jet_opt(project_constraints!, (typeof(u), typeof(m)))
        _test_jet_opt(time_reversal!, (typeof(out), typeof(m), typeof(u)))
        _test_jet_opt(invariants, (typeof(m), typeof(u)))
        _test_jet_dg_load_kernels(m, u)
        _test_jet_opt(
            GeometricSolvers.apply_preconditioner!,
            (typeof(out), typeof(pc), typeof(v))
        )
        _test_jet_opt(
            GeometricSolvers.apply_preconditioner!,
            (typeof(out), typeof(pc), typeof(v_sub))
        )
        _test_jet_opt(GeometricSolvers.refresh!, (typeof(pc), typeof(u), T))

        cache = init_integrator(m, DiscreteGradient(), u, dt)
        _test_jet_opt(
            GeometricSolvers.refresh!,
            (typeof(pc), Nothing, typeof(u), typeof(v), typeof(cache.params))
        )
        _test_jet_opt(step!, (typeof(u), typeof(cache)))
    end
end

@testset "JET report_opt on dissipative MetriplecticMHDPotential and viscous MetriplecticMHDPreconditioner hot paths" begin
    for T in (Float64, Float32)
        mR = UniformMesh(6, convert(T, 9.5) .. convert(T, 10.5))
        mZ = UniformMesh(5, convert(T, -0.5) .. convert(T, 0.5))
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

        _test_jet_opt(mass_apply!, (typeof(out), typeof(m), typeof(u)))
        _test_jet_opt(residual!, (typeof(out), typeof(m), typeof(u)))
        _test_jet_opt(jvp!, (typeof(out), typeof(m), typeof(u), typeof(v)))
        _test_jet_opt(
            Magnetohydrodynamics.dg_residual!,
            (typeof(out), typeof(m), typeof(u), typeof(u2), T)
        )
        _test_jet_opt(
            Magnetohydrodynamics.dg_jvp!,
            (typeof(out), typeof(m), typeof(u), typeof(u2), typeof(v), T)
        )
        _test_jet_opt(project_constraints!, (typeof(u), typeof(m)))
        _test_jet_opt(time_reversal!, (typeof(out), typeof(m), typeof(u)))
        _test_jet_opt(invariants, (typeof(m), typeof(u)))
        _test_jet_dg_load_kernels(m, u)
        _test_jet_opt(
            GeometricSolvers.apply_preconditioner!,
            (typeof(out), typeof(pc), typeof(v))
        )
        _test_jet_opt(
            GeometricSolvers.apply_preconditioner!,
            (typeof(out), typeof(pc), typeof(v_sub))
        )
        _test_jet_opt(GeometricSolvers.refresh!, (typeof(pc), typeof(u), T))

        cache = init_integrator(m, DiscreteGradient(), u, dt)
        _test_jet_opt(
            GeometricSolvers.refresh!,
            (typeof(pc), Nothing, typeof(u), typeof(v), typeof(cache.params))
        )
        _test_jet_opt(step!, (typeof(u), typeof(cache)))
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

        _test_jet_opt(viscous_substep!, (typeof(u_next), typeof(mod_j), typeof(u), T))

        n = 6
        T_vec = ones(T, n)
        m_vec = ones(T, n)
        T_out = similar(T_vec)
        m_out = similar(m_vec)
        L = zeros(T, n, n)
        ws_lm = LogMeanHeatWorkspace(n, T)
        ws_dm = DualMassHeatWorkspace(n, T)

        _test_jet_opt(
            (to, tp, mv, Lm, d, w) -> logmean_heat_step!(to, tp, mv, Lm, d; workspace = w),
            (typeof(T_out), typeof(T_vec), typeof(m_vec), typeof(L), T, typeof(ws_lm))
        )

        _test_jet_opt(
            (mo, to, mp, tp, Lm, d, w) -> dual_mass_heat_step!(
                mo, to, mp, tp, Lm, d; workspace = w),
            (typeof(m_out), typeof(T_out), typeof(m_vec), typeof(T_vec),
                typeof(L), T, typeof(ws_dm))
        )

        pc_j = MetriplecticMHDPreconditioner(mod_j)
        ls_j = GMRES(; maxiter = 50, restart = 25, flexible = true, preconditioner = pc_j)
        for use_vs in (false, true)
            cache = init_integrator(
                mod_j,
                MetriplecticStrangSplitting(; viscous_substep = use_vs, cg_maxiter = 4),
                u, dt; linsolve = ls_j)
            _test_jet_opt(step!, (typeof(u), typeof(cache)))
            _test_jet_opt(integrate!, (typeof(u), typeof(cache), Int))
            _test_jet_opt(reset!, (typeof(cache), typeof(u)))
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

        ops = if T === Float64
            (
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
        else
            (
                CompositeDissipation(
                MetriplecticDoubleBracket(convert(T, 1e-4)),
                GlobalRelaxation(convert(T, 0.2); weight = :mu),
                StateDependentClosure(eta = _jet_eta, zeta_b = _jet_zb, alpha = _jet_al),
                ConvexDissipationPotential(; kappa = convert(T, 0.015), alpha_fs = convert(T, 0.3))
            ),
            )
        end

        for op in ops
            m = MetriplecticMHDPotential(mR, mZ, 2; dissipation = op)
            n = state_length(m)
            u = zeros(T, n)
            u2 = zeros(T, n)
            v = zeros(T, n)
            out = zeros(T, n)

            _test_jet_opt(residual!, (typeof(out), typeof(m), typeof(u)))
            _test_jet_opt(jvp!, (typeof(out), typeof(m), typeof(u), typeof(v)))
            _test_jet_opt(
                Magnetohydrodynamics.dg_residual!,
                (typeof(out), typeof(m), typeof(u), typeof(u2), T)
            )
            _test_jet_opt(
                Magnetohydrodynamics.dg_jvp!,
                (typeof(out), typeof(m), typeof(u), typeof(u2), typeof(v), T)
            )
        end

        cdp_ops = if T === Float64
            (
                ConvexDissipationPotential(; kappa = convert(T, 0.015), alpha_fs = convert(T, 0.3)),
                ConvexDissipationPotential(_jet_pot)
            )
        else
            (ConvexDissipationPotential(; kappa = convert(T, 0.015), alpha_fs = convert(T, 0.3)),)
        end
        for cdp_op in cdp_ops
            m_dir = MetriplecticMHDPotential(
                mR, mZ, 2; dissipation = cdp_op, wall_bc = :dirichlet)
            n = state_length(m_dir)
            u = zeros(T, n)
            u2 = zeros(T, n)
            v = zeros(T, n)
            out = zeros(T, n)

            _test_jet_opt(mass_apply!, (typeof(out), typeof(m_dir), typeof(u)))
            _test_jet_opt(residual!, (typeof(out), typeof(m_dir), typeof(u)))
            _test_jet_opt(jvp!, (typeof(out), typeof(m_dir), typeof(u), typeof(v)))
            _test_jet_opt(
                Magnetohydrodynamics.dg_residual!,
                (typeof(out), typeof(m_dir), typeof(u), typeof(u2), T)
            )
            _test_jet_opt(
                Magnetohydrodynamics.dg_jvp!,
                (typeof(out), typeof(m_dir), typeof(u), typeof(u2), typeof(v), T)
            )
        end
    end
end

@testset "JET report_opt on MetriplecticMHDVelocity hot paths" begin
    for (T, graded) in ((Float64, false), (Float64, true), (Float32, false))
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

        models = if T === Float64 && !graded
            (
                MetriplecticMHDVelocity(mR, mZ, 2),
                MetriplecticMHDVelocity(mR, mZ, 2; dissipation = diss),
                MetriplecticMHDVelocity(
                    mR, mZ, 2; dissipation = diss, wall_bc = :dirichlet)
            )
        else
            (MetriplecticMHDVelocity(mR, mZ, 2; dissipation = diss),)
        end
        for m in models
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

            _test_jet_opt(mass_apply!, (typeof(out), typeof(m), typeof(u)))
            _test_jet_opt(residual!, (typeof(out), typeof(m), typeof(u)))
            _test_jet_opt(jvp!, (typeof(out), typeof(m), typeof(u), typeof(v)))
            _test_jet_opt(
                Magnetohydrodynamics.dg_residual!,
                (typeof(out), typeof(m), typeof(u), typeof(u2), T)
            )
            _test_jet_opt(
                Magnetohydrodynamics.dg_jvp!,
                (typeof(out), typeof(m), typeof(u), typeof(u2), typeof(v), T)
            )
            _test_jet_opt(project_constraints!, (typeof(u), typeof(m)))
            _test_jet_opt(
                leray_project!,
                (typeof(w_out), typeof(m), typeof(n_mat), typeof(w_in))
            )
            _test_jet_opt(
                leray_project!,
                (typeof(w_out), typeof(m), typeof(n_vec), typeof(w_in))
            )
            _test_jet_opt(time_reversal!, (typeof(out), typeof(m), typeof(u)))
            _test_jet_opt(invariants, (typeof(m), typeof(u)))

            cache = init_integrator(m, DiscreteGradient(), u, dt)
            _test_jet_opt(step!, (typeof(u), typeof(cache)))
        end
    end
end

@testset "JET report_opt on MetriplecticMHDClebsch, MetriplecticMHDAugmentedClebsch, and Clebsch MetriplecticMHDPreconditioner hot paths" begin
    for (T, graded) in Any[(Float64, false), (Float64, true), (Float32, false)]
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

        models = if T === Float64 && !graded
            Any[
                MetriplecticMHDClebsch(mR, mZ, 2),
                MetriplecticMHDAugmentedClebsch(mR, mZ, 2),
                MetriplecticMHDAugmentedClebsch(mR, mZ, 2; dissipation = diss),
                MetriplecticMHDAugmentedClebsch(
                    mR, mZ, 2; dissipation = diss, wall_bc = :dirichlet)
            ]
        else
            Any[
                MetriplecticMHDClebsch(mR, mZ, 2),
                MetriplecticMHDAugmentedClebsch(mR, mZ, 2; dissipation = diss)
            ]
        end
        for m in models
            pc = MetriplecticMHDPreconditioner(m)
            n = state_length(m)
            u = zeros(T, n)
            u2 = zeros(T, n)
            v = zeros(T, n)
            out = zeros(T, n)
            V = zeros(T, n, 2)
            v_sub = @view V[:, 2]

            _test_jet_opt(mass_apply!, (typeof(out), typeof(m), typeof(u)))
            _test_jet_opt(residual!, (typeof(out), typeof(m), typeof(u)))
            _test_jet_opt(jvp!, (typeof(out), typeof(m), typeof(u), typeof(v)))
            _test_jet_opt(
                Magnetohydrodynamics.dg_residual!,
                (typeof(out), typeof(m), typeof(u), typeof(u2), T)
            )
            _test_jet_opt(
                Magnetohydrodynamics.dg_jvp!,
                (typeof(out), typeof(m), typeof(u), typeof(u2), typeof(v), T)
            )
            _test_jet_opt(project_constraints!, (typeof(u), typeof(m)))
            _test_jet_opt(time_reversal!, (typeof(out), typeof(m), typeof(u)))
            _test_jet_opt(invariants, (typeof(m), typeof(u)))
            _test_jet_opt(momentum_map, (typeof(m), typeof(u)))
            _test_jet_dg_load_kernels(m, u)
            _test_jet_opt(
                GeometricSolvers.apply_preconditioner!,
                (typeof(out), typeof(pc), typeof(v))
            )
            _test_jet_opt(
                GeometricSolvers.apply_preconditioner!,
                (typeof(out), typeof(pc), typeof(v_sub))
            )
            _test_jet_opt(GeometricSolvers.refresh!, (typeof(pc), typeof(u), T))

            cache = init_integrator(m, DiscreteGradient(), u, dt)
            _test_jet_opt(
                GeometricSolvers.refresh!,
                (typeof(pc), Nothing, typeof(u), typeof(v), typeof(cache.params))
            )
            _test_jet_opt(step!, (typeof(u), typeof(cache)))
        end
    end
end
