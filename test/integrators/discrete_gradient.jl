using ForwardDiff
using GeometricSolvers
using LinearAlgebra
using Magnetohydrodynamics
using Random
using SimpleSplines
using SparseArrays
using Test

include("../helpers/allocations.jl")

@noinline function _dg_step_alloc_failed(code)
    error("step! failed during allocation check: $code")
end

@inline function _dg_checked_step!(u, cache)
    res = step!(u, cache)
    res.code === GeometricSolvers.SUCCESS || _dg_step_alloc_failed(res.code)
    return nothing
end

struct _DGOffsetVec{T} <: AbstractVector{T}
    data::Vector{T}
end
Base.size(v::_DGOffsetVec) = (length(v.data),)
Base.axes(v::_DGOffsetVec) = (0:(length(v.data) - 1),)
Base.getindex(v::_DGOffsetVec, i::Int) = v.data[i + 1]
Base.setindex!(v::_DGOffsetVec, x, i::Int) = (v.data[i + 1] = x)

struct _DGJVPTag end

function _make_rmhd_periodic(::Type{T}; N::Int = 5, p::Int = 2, de = T(0.2),
        formulation::Symbol = :coupled) where {T}
    L = convert(T, 2π)
    B = BSplineBasis(UniformMesh(N, zero(T) .. L), p, Periodic()) ⊗
        BSplineBasis(UniformMesh(N, zero(T) .. L), p, Periodic())
    fs = FieldSpace(B)
    return ReducedMHD(fs; de = de, formulation = formulation)
end

@testset "DiscreteGradient type and stages" begin
    dg = DiscreteGradient()
    @test dg isa AbstractTimeIntegrator
    @test stages(dg) == 1
end

@testset "Default dg_residual! and dg_jvp! equivalence and ForwardDiff" begin
    for T in (Float64, Float32)
        m = _make_rmhd_periodic(T; N = 4, p = 2, de = T(0.2), formulation = :coupled)
        n = state_length(m)
        rng = MersenneTwister(T === Float64 ? 101 : 102)
        u_prev = randn(rng, T, n)
        u_next = randn(rng, T, n)
        v = randn(rng, T, n)
        dt = T(0.15)

        F_dg = similar(u_prev)
        ret_res = Magnetohydrodynamics.dg_residual!(F_dg, m, u_prev, u_next, dt)
        @test ret_res === F_dg
        @test eltype(F_dg) === T

        # Must match M*(u_next - u_prev) - dt*r(0.5*(u_prev + u_next))
        u_mid = convert(T, 0.5) .* (u_prev .+ u_next)
        Mdiff = similar(u_prev)
        rmid = similar(u_prev)
        mass_apply!(Mdiff, m, u_next .- u_prev)
        residual!(rmid, m, u_mid)
        F_ref = Mdiff .- dt .* rmid
        @test norm(F_dg .- F_ref) <= 8 * eps(T) * max(norm(F_ref), one(T))

        # Analytic dg_jvp! matches M*v - (dt/2)*dr(u_mid)*v and ForwardDiff wrt u_next
        Jv = similar(u_prev)
        ret_jvp = Magnetohydrodynamics.dg_jvp!(Jv, m, u_prev, u_next, v, dt)
        @test ret_jvp === Jv
        @test eltype(Jv) === T

        Mv = similar(u_prev)
        jrmid = similar(u_prev)
        mass_apply!(Mv, m, v)
        jvp!(jrmid, m, u_mid, v)
        Jv_ref = Mv .- (convert(T, 0.5) * dt) .* jrmid
        @test norm(Jv .- Jv_ref) <= 8 * eps(T) * max(norm(Jv_ref), one(T))

        # ForwardDiff directional derivative wrt u_next along two directions
        for dir_seed in (201, 202)
            vd = randn(MersenneTwister(dir_seed), T, n)
            Magnetohydrodynamics.dg_jvp!(Jv, m, u_prev, u_next, vd, dt)
            u_next_dual = [ForwardDiff.Dual{_DGJVPTag}(u_next[i], vd[i]) for i in 1:n]
            F_dual = similar(u_next_dual)
            Magnetohydrodynamics.dg_residual!(F_dual, m, u_prev, u_next_dual, dt)
            Jv_ad = T[ForwardDiff.partials(F_dual[i], 1) for i in 1:n]
            @test norm(Jv .- Jv_ad) <= 16 * eps(T) * max(norm(Jv_ad), one(T))
        end
    end
end

@testset "DiscreteGradient matches ImplicitMidpoint on quadratic ReducedMHD" begin
    for T in (Float64, Float32)
        for form in (:reduced, :coupled)
            m = _make_rmhd_periodic(T; N = 5, p = 2, de = T(0.2), formulation = form)
            u0 = orszag_tang(m)
            dt = T(0.05)
            abstol = T === Float64 ? 1e-13 : 2.0f-6

            u_mid = copy(u0)
            u_dg = copy(u0)
            c_mid = init_integrator(m, ImplicitMidpoint(), u_mid, dt; f_abstol = abstol)
            c_dg = init_integrator(m, DiscreteGradient(), u_dg, dt; f_abstol = abstol)

            res_mid = integrate!(u_mid, c_mid, 5)
            res_dg = integrate!(u_dg, c_dg, 5)
            @test res_mid.converged && res_dg.converged
            @test res_dg.steps == 5
            @test norm(u_dg .- u0) > zero(T)
            @test eltype(u_dg) === T
            @test norm(u_dg .- u_mid) <= 64 * eps(T) * max(norm(u_mid), one(T))
        end
    end
end

@testset "DiscreteGradient linear solvers, predictors, and deterministic reset!" begin
    # Float64: GMRES, UMFPACKFactorization, and LUFactorization agree to solver tolerance
    m64 = _make_rmhd_periodic(Float64; N = 4, p = 2, de = 0.2, formulation = :reduced)
    u0_64 = orszag_tang(m64)
    dt64 = 0.04

    u_gmres = copy(u0_64)
    c_gmres = init_integrator(m64, DiscreteGradient(), u_gmres, dt64; f_abstol = 1e-13)
    r_gmres = integrate!(u_gmres, c_gmres, 3)
    @test r_gmres.converged && r_gmres.total_jvp_calls > 0

    u_umf = copy(u0_64)
    c_umf = init_integrator(
        m64, DiscreteGradient(), u_umf, dt64;
        linsolve = GeometricSolvers.UMFPACKFactorization(),
        f_abstol = 1e-13
    )
    r_umf = integrate!(u_umf, c_umf, 3)
    @test r_umf.converged && r_umf.total_jvp_calls == 0

    u_lu = copy(u0_64)
    c_lu = init_integrator(
        m64, DiscreteGradient(), u_lu, dt64;
        linsolve = GeometricSolvers.LUFactorization(),
        f_abstol = 1e-13
    )
    r_lu = integrate!(u_lu, c_lu, 3)
    @test r_lu.converged && r_lu.total_jvp_calls == 0

    @test norm(u_gmres .- u_umf) <= 1e-11 * max(norm(u_umf), 1.0)
    @test norm(u_lu .- u_umf) <= 1e-11 * max(norm(u_umf), 1.0)

    # Bit-for-bit reset! and nontrivial predictors
    for pred in (PreviousState(), LinearExtrapolation(), HermiteExtrapolation())
        c_p = init_integrator(m64, DiscreteGradient(), u0_64, dt64;
            predictor = pred, f_abstol = 1e-13)
        r1 = integrate!(c_p, 4)
        @test r1.converged
        u_first = copy(c_p.u)
        reset!(c_p, u0_64)
        @test c_p.steps == 0
        @test c_p.u == u0_64
        r2 = integrate!(c_p, 4)
        @test r2.converged
        @test c_p.u == u_first
    end

    # Float32: GMRES and LUFactorization agree; UMFPACKFactorization throws ArgumentError
    m32 = _make_rmhd_periodic(Float32; N = 4, p = 2, de = 0.2f0, formulation = :reduced)
    u0_32 = orszag_tang(m32)
    dt32 = 0.04f0
    u_g32 = copy(u0_32)
    c_g32 = init_integrator(m32, DiscreteGradient(), u_g32, dt32; f_abstol = 2.0f-6)
    @test integrate!(u_g32, c_g32, 3).converged

    u_l32 = copy(u0_32)
    c_l32 = init_integrator(
        m32, DiscreteGradient(), u_l32, dt32;
        linsolve = GeometricSolvers.LUFactorization(),
        f_abstol = 2.0f-6
    )
    @test integrate!(u_l32, c_l32, 3).converged
    @test norm(u_g32 .- u_l32) <= 1.0f-4 * max(norm(u_l32), 1.0f0)

    @test_throws r"^ArgumentError: init_integrator: UMFPACKFactorization requires Float64" init_integrator(
        m32, DiscreteGradient(), u0_32, dt32;
        linsolve = GeometricSolvers.UMFPACKFactorization()
    )
end

@testset "DiscreteGradient temporal order 2.0" begin
    m = _make_rmhd_periodic(Float64; N = 5, p = 2, de = 0.2, formulation = :reduced)
    u0 = orszag_tang(m)
    T_end = 0.4

    # Fine-step reference with GaussLegendreRK(2) (order 4)
    u_ref = copy(u0)
    c_ref = init_integrator(m, GaussLegendreRK(2), u_ref, T_end / 64; f_abstol = 1e-13)
    @test integrate!(u_ref, c_ref, 64).converged

    nsteps_list = (4, 8, 16)
    errs = Float64[]
    for ns in nsteps_list
        u = copy(u0)
        c = init_integrator(m, DiscreteGradient(), u, T_end / ns; f_abstol = 1e-13)
        @test integrate!(u, c, ns).converged
        push!(errs, norm(u .- u_ref) / norm(u_ref))
    end
    order1 = log2(errs[1] / errs[2])
    order2 = log2(errs[2] / errs[3])
    @test abs(order1 - 2.0) <= 0.15
    @test abs(order2 - 2.0) <= 0.15
end

@testset "DiscreteGradient warm step! 0-byte allocation" begin
    # Skipped where a run forces --check-bounds=yes.
    if Base.JLOptions().check_bounds != 1
        @test min_allocated(collect, ones(Float64, 4)) > 0
        for T in (Float64, Float32)
            m = _make_rmhd_periodic(T; N = 5, p = 2, de = T(0.2), formulation = :reduced)
            u = orszag_tang(m)
            c = init_integrator(m, DiscreteGradient(), u, T(0.02))
            st = step!(u, c)
            @test st.code == GeometricSolvers.SUCCESS
            bytes = min_allocated(_dg_checked_step!, u, c)
            @test bytes == 0
        end
    end
end

@testset "DiscreteGradient guards, NONFINITE handling, and aliasing" begin
    m = _make_rmhd_periodic(Float64; N = 4, p = 2, de = 0.2, formulation = :reduced)
    u0 = orszag_tang(m)
    n = state_length(m)
    c = init_integrator(m, DiscreteGradient(), u0, 0.05)

    # Non-finite input returns NONFINITE without mutating u
    for bad_val in (NaN, Inf, -Inf)
        u_bad = copy(u0)
        u_bad[1] = bad_val
        u_saved = copy(u_bad)
        st = step!(u_bad, c)
        @test st.code == GeometricSolvers.NONFINITE
        @test isequal(u_bad, u_saved)
        @test_throws ErrorException(
            "step!: input state u contains non-finite entries (status = NONFINITE)") step!(
            u_bad, c; throw_on_failure = true)
    end

    # Invalid dt, tolerances, max_iterations
    for bad_dt in (0.0, -0.1, NaN, Inf, -Inf, true)
        @test_throws r"^ArgumentError: init_integrator: dt must be a finite positive Real" init_integrator(
            m, DiscreteGradient(), u0, bad_dt)
        @test_throws r"^ArgumentError: step!: dt must be a finite positive Real" step!(
            copy(u0), c; dt = bad_dt)
    end
    @test_throws r"^ArgumentError: init_integrator: f_abstol must be a finite non-negative Real" init_integrator(
        m, DiscreteGradient(), u0, 0.05; f_abstol = -1e-6)
    @test_throws r"^ArgumentError: init_integrator: max_iterations must be an Integer" init_integrator(
        m, DiscreteGradient(), u0, 0.05; max_iterations = 0)

    # Wrong length, offset vector, wrong eltype, aliasing internal cache buffers
    @test_throws r"^DimensionMismatch: step!: u has length" step!(zeros(Float64, n - 1), c)
    @test_throws r"^ArgumentError: step!: u must use 1-based indexing" step!(
        _DGOffsetVec(copy(u0)), c)
    @test_throws r"^ArgumentError: step!: u element type Float32 must match" step!(
        zeros(Float32, n), c)
    @test_throws r"^ArgumentError: step!: u must not alias internal cache buffer" step!(
        c.params.u_prev, c)
    @test_throws r"^ArgumentError: step!: u must not alias internal cache buffer" step!(
        c.params.u_mid, c)
    @test_throws r"^ArgumentError: step!: u must not alias internal cache buffer" step!(
        c.trial, c)

    # Direct dg_residual! / dg_jvp! guards
    F = similar(u0)
    @test_throws r"^DimensionMismatch: dg_residual!: u_prev has length" Magnetohydrodynamics.dg_residual!(
        F, m, zeros(Float64, n - 1), u0, 0.1)
    @test_throws r"^ArgumentError: dg_residual!: F must use 1-based indexing" Magnetohydrodynamics.dg_residual!(
        _DGOffsetVec(copy(u0)), m, u0, u0, 0.1)
    @test_throws r"^ArgumentError: dg_residual!: output aliases input" Magnetohydrodynamics.dg_residual!(
        u0, m, u0, copy(u0), 0.1)
    @test_throws r"^ArgumentError: dg_residual!: dt must be a finite positive Real" Magnetohydrodynamics.dg_residual!(
        F, m, u0, copy(u0), 0.0)
    @test_throws r"^ArgumentError: dg_jvp!: output aliases input" Magnetohydrodynamics.dg_jvp!(
        u0, m, copy(u0), copy(u0), u0, 0.1)
    @test_throws r"^ArgumentError: dg_jvp!: dt must be a finite positive Real" Magnetohydrodynamics.dg_jvp!(
        F, m, u0, copy(u0), copy(u0), -0.1)
    @test_throws r"^ArgumentError: dg_residual!: output element type Float32 cannot hold" Magnetohydrodynamics.dg_residual!(
        zeros(Float32, n), m, u0, copy(u0), 0.1)
    @test_throws r"^ArgumentError: dg_jvp!: output element type Float32 cannot hold" Magnetohydrodynamics.dg_jvp!(
        zeros(Float32, n), m, u0, copy(u0), copy(u0), 0.1)
    @test_throws r"^ArgumentError: dg_residual!: u_prev element type Bool" Magnetohydrodynamics.dg_residual!(
        F, m, trues(n), u0, 0.1)
    @test_throws r"^ArgumentError: dg_jvp!: v element type Bool" Magnetohydrodynamics.dg_jvp!(
        F, m, u0, copy(u0), trues(n), 0.1)

    # Mixed Float32 inputs near floatmax(Float32) into Float64 model/output promote before arithmetic
    u_p32 = fill(3.0f38, n)
    u_n32 = fill(-3.0f38, n)
    F64 = zeros(Float64, n)
    F64_ref = zeros(Float64, n)
    Magnetohydrodynamics.dg_residual!(F64, m, u_p32, u_n32, 0.1)
    Magnetohydrodynamics.dg_residual!(F64_ref, m, Float64.(u_p32), Float64.(u_n32), 0.1)
    @test all(isfinite, F64)
    @test norm(F64 .- F64_ref) <= 16 * eps(Float64) * max(norm(F64_ref), 1.0)

    Jv64 = zeros(Float64, n)
    Jv64_ref = zeros(Float64, n)
    v32 = fill(1.0f0, n)
    Magnetohydrodynamics.dg_jvp!(Jv64, m, u_p32, u_n32, v32, 0.1)
    Magnetohydrodynamics.dg_jvp!(
        Jv64_ref, m, Float64.(u_p32), Float64.(u_n32), Float64.(v32), 0.1)
    @test all(isfinite, Jv64)
    @test norm(Jv64 .- Jv64_ref) <= 16 * eps(Float64) * max(norm(Jv64_ref), 1.0)
end
