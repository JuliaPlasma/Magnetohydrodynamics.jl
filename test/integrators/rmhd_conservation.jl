using Test
using LinearAlgebra
using Random
using ForwardDiff
using SimpleSplines
using GeometricBase
using GeometricSolvers
using Magnetohydrodynamics

struct ZeroBasedVec{T} <: AbstractVector{T}
    data::Vector{T}
end
Base.size(v::ZeroBasedVec) = size(v.data)
Base.axes(v::ZeroBasedVec) = (0:(length(v.data) - 1),)
Base.getindex(v::ZeroBasedVec, i::Int) = v.data[i + 1]
Base.setindex!(v::ZeroBasedVec, x, i::Int) = (v.data[i + 1] = x)

# Minimal non-MHD AbstractFieldModel implementing ONLY the M3 integrator contract:
# eltype, state_length, mass_apply!, residual!, jvp!, project_constraints!.
# Models a 3D Euler rigid-body / skew-quadratic ODE M * du/dt = r(u) with
# non-identity diagonal mass M = diag(1.7, 2.3, 0.9) and conserved H(u) = 0.5 * u' * M * u.
struct _RigidBodyModel{T} <: AbstractFieldModel
    m1::T
    m2::T
    m3::T
    a1::T
    a2::T
    a3::T
end

function _RigidBodyModel(::Type{T}) where {T}
    # a1 + a2 + a3 = 0 guarantees u' * r(u) = (a1 + a2 + a3) * u1 * u2 * u3 == 0,
    # so H(u) = 0.5 * (m1 * u1^2 + m2 * u2^2 + m3 * u3^2) is an exact quadratic invariant.
    return _RigidBodyModel{T}(T(1.7), T(2.3), T(0.9), T(1.3), T(-0.5), T(-0.8))
end

Base.eltype(::_RigidBodyModel{T}) where {T} = T
Base.eltype(::Type{_RigidBodyModel{T}}) where {T} = T
Magnetohydrodynamics.state_length(::_RigidBodyModel) = 3

function Magnetohydrodynamics.mass_apply!(
        out::AbstractVector, m::_RigidBodyModel, u::AbstractVector)
    @inbounds begin
        out[1] = m.m1 * u[1]
        out[2] = m.m2 * u[2]
        out[3] = m.m3 * u[3]
    end
    return out
end

function Magnetohydrodynamics.residual!(
        r::AbstractVector, m::_RigidBodyModel, u::AbstractVector)
    @inbounds begin
        r[1] = m.a1 * u[2] * u[3]
        r[2] = m.a2 * u[3] * u[1]
        r[3] = m.a3 * u[1] * u[2]
    end
    return r
end

function Magnetohydrodynamics.jvp!(
        Jv::AbstractVector, m::_RigidBodyModel, u::AbstractVector, v::AbstractVector)
    @inbounds begin
        Jv[1] = m.a1 * (v[2] * u[3] + u[2] * v[3])
        Jv[2] = m.a2 * (v[3] * u[1] + u[3] * v[1])
        Jv[3] = m.a3 * (v[1] * u[2] + u[1] * v[2])
    end
    return Jv
end

Magnetohydrodynamics.project_constraints!(u::AbstractVector, ::_RigidBodyModel) = u

function _rigid_energy(m::_RigidBodyModel{T}, u::AbstractVector{T}) where {T}
    half = inv(convert(T, 2))
    return half * (m.m1 * u[1]^2 + m.m2 * u[2]^2 + m.m3 * u[3]^2)
end

# Recording preconditioner verifying the M4 hook: refresh!(pc, prob, x, Fx, p) sees (model, u_prev, dt).
mutable struct _RecordingPreconditioner{T}
    refreshed::Int
    applied::Int
    saw_model::Bool
    last_dt::T
    last_u_prev_len::Int
end

function _RecordingPreconditioner(::Type{T}) where {T}
    return _RecordingPreconditioner{T}(0, 0, false, zero(T), 0)
end

function GeometricSolvers.refresh!(pc::_RecordingPreconditioner, prob, x, Fx, p)
    pc.refreshed += 1
    pc.saw_model = p.model isa AbstractFieldModel
    pc.last_dt = p.dt
    pc.last_u_prev_len = length(p.u_prev)
    return nothing
end

function GeometricSolvers.apply_preconditioner!(z, pc::_RecordingPreconditioner, v)
    pc.applied += 1
    copyto!(z, v)
    return z
end

# Function barriers for 0-byte allocation checks
_alloc_collect(a) = (collect(a); @allocated collect(a))
function _alloc_step!(u::U, cache::C) where {U, C}
    step!(u, cache)
    return @allocated step!(u, cache)
end

function _project_field(fs::FieldSpace{T}, f) where {T}
    return Matrix{T}(SimpleSplines.l2_projection(fs.quadrature, pt -> f(pt[1], pt[2])))
end

# Smooth Orszag-Tang initial condition on [0, 2π)^2 with non-trivial invariants
function _orszag_tang_state(model::ReducedMHD{T}) where {T}
    fs = field_space(model)[:omega]
    lay = layout(model)
    u = zeros(T, state_length(model))
    ω0 = _project_field(
        fs, (x, y) -> -cos(x) - cos(y) + T(0.3) * sin(x - y))
    ψ0 = _project_field(
        fs, (x, y) -> cos(y) + T(0.5) * cos(2x) + T(0.2) * sin(x + y))
    if model.formulation === :reduced
        field_view(u, lay, :omega) .= ω0
        # For de == 0, psi_bar == psi; for de > 0, apply (I - de^2 Δ) analytically to Fourier modes
        if iszero(model.de)
            field_view(u, lay, :psi_bar) .= ψ0
        else
            de2 = model.de * model.de
            ψ̄0 = _project_field(
                fs,
                (x, y) -> (one(T) + de2) * cos(y) +
                          (one(T) + T(4) * de2) * T(0.5) * cos(2x) +
                          (one(T) + T(2) * de2) * T(0.2) * sin(x + y)
            )
            field_view(u, lay, :psi_bar) .= ψ̄0
        end
    else
        uf = view(u, 1:length(lay))
        field_view(uf, lay, :omega) .= ω0
        field_view(uf, lay, :psi) .= ψ0
        project_constraints!(u, model)
    end
    return u
end

# Collisionless reconnection (de = 0.2) initial condition on [0, 2π)^2
function _reconnection_state(model::ReducedMHD{T}) where {T}
    fs = field_space(model)[:omega]
    lay = layout(model)
    u = zeros(T, state_length(model))
    ω0 = _project_field(
        fs, (x, y) -> T(0.5) * sin(x) * sin(y) + T(0.3) * cos(y) + T(0.15) * cos(x + y))
    ψ0 = _project_field(
        fs, (x, y) -> cos(x) + T(0.25) * cos(2x) + T(0.2) * cos(x) * cos(y))
    if model.formulation === :reduced
        field_view(u, lay, :omega) .= ω0
        de2 = model.de * model.de
        ψ̄0 = _project_field(
            fs,
            (x, y) -> (one(T) + de2) * cos(x) +
                      (one(T) + T(4) * de2) * T(0.25) * cos(2x) +
                      (one(T) + T(2) * de2) * T(0.2) * cos(x) * cos(y)
        )
        field_view(u, lay, :psi_bar) .= ψ̄0
    else
        uf = view(u, 1:length(lay))
        field_view(uf, lay, :omega) .= ω0
        field_view(uf, lay, :psi) .= ψ0
        project_constraints!(u, model)
    end
    return u
end

# Build matching :reduced state from a projected :coupled state
function _coupled_to_reduced(
        m_red::ReducedMHD{T}, m_cpl::ReducedMHD{T}, u_cpl::Vector{T}
) where {T}
    lay_r = layout(m_red)
    lay_c = layout(m_cpl)
    uf_c = view(u_cpl, 1:length(lay_c))
    u_red = zeros(T, state_length(m_red))
    field_view(u_red, lay_r, :omega) .= field_view(uf_c, lay_c, :omega)
    ψ = field_view(uf_c, lay_c, :psi)
    j = field_view(uf_c, lay_c, :j)
    de2 = m_cpl.de * m_cpl.de
    field_view(u_red, lay_r, :psi_bar) .= ψ .+ de2 .* j
    return u_red
end

function _invariant_drifts(inv0, inv1, ::Type{T}) where {T}
    dE = abs(inv1.energy - inv0.energy) / abs(inv0.energy)
    dL2 = abs(inv1.psi_l2 - inv0.psi_l2) / abs(inv0.psi_l2)
    dMH = abs(inv1.magnetic_helicity - inv0.magnetic_helicity) /
          max(abs(inv0.magnetic_helicity), one(T))
    dCH = abs(inv1.cross_helicity - inv0.cross_helicity) /
          max(abs(inv0.cross_helicity), one(T))
    dC = abs(inv1.circulation - inv0.circulation) /
         max(abs(inv0.circulation), one(T))
    return (; energy = dE, psi_l2 = dL2, magnetic_helicity = dMH,
        cross_helicity = dCH, circulation = dC)
end

@testset "M3 Interface, guards, and error handling" begin
    # GeometricBase extension and re-export
    @test Magnetohydrodynamics.integrate! === GeometricBase.integrate!
    @test Magnetohydrodynamics.reset! === GeometricBase.reset!
    @test Magnetohydrodynamics.invariants === GeometricBase.invariants
    @test :integrate! in names(Magnetohydrodynamics)
    @test :reset! in names(Magnetohydrodynamics)

    # Integrator and predictor types
    @test ImplicitMidpoint() isa AbstractTimeIntegrator
    @test stages(ImplicitMidpoint()) == 1
    for s in (1, 2, 3)
        m = GaussLegendreRK(s)
        @test m isa AbstractTimeIntegrator
        @test stages(m) == s
    end
    @test stages(GaussLegendreRK(Int32(2))) == 2
    @test PreviousState() isa AbstractPredictor
    @test LinearExtrapolation() isa AbstractPredictor
    @test HermiteExtrapolation() isa AbstractPredictor

    # Invalid stage counts
    for bad_s in (0, 4, -1, true, false)
        @test_throws r"^ArgumentError: GaussLegendreRK: number of stages" GaussLegendreRK(bad_s)
    end
    @test_throws r"^ArgumentError: GaussLegendreRK: number of stages" GaussLegendreRK{0}()
    @test_throws r"^ArgumentError: GaussLegendreRK: number of stages" GaussLegendreRK{4}()

    for T in (Float64, Float32)
        B = BSplineBasis(UniformMesh(6, zero(T) .. T(2π)), 2, Periodic()) ⊗
            BSplineBasis(UniformMesh(6, zero(T) .. T(2π)), 2, Periodic())
        fs = FieldSpace(B)
        model = ReducedMHD(fs; de = zero(T), formulation = :reduced)
        u0 = _orszag_tang_state(model)
        n = state_length(model)
        other_T = T === Float64 ? Float32 : Float64

        for method in (ImplicitMidpoint(), GaussLegendreRK(2))
            # init_integrator dt guards
            for bad_dt in (zero(T), -T(0.1), T(NaN), T(Inf), -T(Inf), true, false)
                @test_throws r"^ArgumentError: init_integrator: dt" init_integrator(
                    model, method, u0, bad_dt)
            end
            if T === Float32
                @test_throws r"^ArgumentError: init_integrator: dt" init_integrator(
                    model, method, u0, 1e-46)
                @test_throws r"^ArgumentError: init_integrator: dt" init_integrator(
                    model, method, u0, 1e40)
            end

            # init_integrator u0 guards
            @test_throws r"^DimensionMismatch: init_integrator: u0 has length" init_integrator(
                model, method, zeros(T, n + 1), T(0.05))
            @test_throws r"^ArgumentError: init_integrator: u0 must use 1-based indexing" init_integrator(
                model, method, ZeroBasedVec(copy(u0)), T(0.05))
            @test_throws r"^ArgumentError: init_integrator: u0 element type" init_integrator(
                model, method, zeros(other_T, n), T(0.05))
            for bad_tol in (-one(T), T(NaN), T(Inf), true)
                @test_throws r"^ArgumentError: init_integrator: f_abstol" init_integrator(
                    model, method, u0, T(0.05); f_abstol = bad_tol)
            end
            for bad_mi in (0, -1, true)
                @test_throws r"^ArgumentError: init_integrator: max_iterations" init_integrator(
                    model, method, u0, T(0.05); max_iterations = bad_mi)
            end

            if T === Float32
                @test_throws r"^ArgumentError: init_integrator: UMFPACKFactorization" init_integrator(
                    model, method, u0, T(0.05);
                    linsolve = GeometricSolvers.UMFPACKFactorization())
            end

            # Non-finite u0 is allowed by init_integrator; step! returns NONFINITE without mutating u
            u_nan = copy(u0)
            u_nan[1] = T(NaN)
            cache_nf = init_integrator(model, method, u_nan, T(0.05))
            u_snap = copy(cache_nf.u)
            st_nf = step!(cache_nf)
            @test st_nf isa GeometricSolvers.SolverStatus{T}
            @test st_nf.code == GeometricSolvers.NONFINITE
            @test st_nf.f_calls == 0
            @test st_nf.iterations == 0
            @test isequal(cache_nf.u, u_snap)
            @test_throws ErrorException step!(cache_nf; throw_on_failure = true)
            @test isequal(cache_nf.u, u_snap)

            # Valid cache for step!, reset!, integrate! guard tests
            cache = init_integrator(
                model, method, u0, T(0.05); predictor = HermiteExtrapolation())
            u = copy(u0)

            # step! guards leave u unchanged
            for bad_dt in (zero(T), -T(0.05), T(NaN), T(Inf), true)
                @test_throws r"^ArgumentError: step!: dt" step!(u, cache; dt = bad_dt)
                @test u == u0
            end
            if T === Float32
                @test_throws r"^ArgumentError: step!: dt" step!(u, cache; dt = 1e-46)
                @test_throws r"^ArgumentError: step!: dt" step!(u, cache; dt = 1e40)
            end
            @test_throws r"^DimensionMismatch: step!: u has length" step!(
                zeros(T, n - 1), cache)
            @test_throws r"^ArgumentError: step!: u must use 1-based indexing" step!(
                ZeroBasedVec(copy(u0)), cache)
            @test_throws r"^ArgumentError: step!: u element type" step!(
                zeros(other_T, n), cache)

            # Inf in u returns NONFINITE without mutating u
            u_inf = copy(u0)
            u_inf[2] = T(Inf)
            st_inf = step!(u_inf, cache)
            @test st_inf.code == GeometricSolvers.NONFINITE
            @test st_inf.f_calls == 0
            @test st_inf.iterations == 0
            @test u_inf[2] == T(Inf)

            # Valid step moves iterate
            st_ok = step!(u, cache)
            @test st_ok isa GeometricSolvers.SolverStatus{T}
            @test st_ok.code == GeometricSolvers.SUCCESS
            @test eltype(u) === T
            @test u != u0

            # reset! guards
            @test_throws r"^DimensionMismatch: reset!: u0 has length" reset!(
                cache, zeros(T, n + 2))
            @test_throws r"^ArgumentError: reset!: u0 must use 1-based indexing" reset!(
                cache, ZeroBasedVec(copy(u0)))
            @test_throws r"^ArgumentError: reset!: u0 element type" reset!(
                cache, zeros(other_T, n))
            @test reset!(cache, u0) === cache

            # integrate! guards and nsteps == 0
            for bad_n in (-1, true, false)
                @test_throws r"^ArgumentError: integrate!: nsteps" integrate!(
                    u, cache, bad_n)
            end
            @test_throws r"^ArgumentError: integrate!: dt" integrate!(
                u, cache, 2; dt = -T(0.01))
            @test_throws r"^DimensionMismatch: integrate!: u has length" integrate!(
                zeros(T, n + 1), cache, 0)
            @test_throws r"^ArgumentError: integrate!: u must use 1-based indexing" integrate!(
                ZeroBasedVec(copy(u0)), cache, 0)
            @test_throws r"^ArgumentError: integrate!: u element type" integrate!(
                zeros(other_T, n), cache, 0)

            u_zero = copy(u0)
            res0 = integrate!(u_zero, cache, 0)
            @test res0.status isa GeometricSolvers.SolverStatus{T}
            @test res0.status.code == GeometricSolvers.SUCCESS
            @test res0.steps == 0
            @test res0.total_iterations == 0
            @test res0.total_jvp_calls == 0
            @test res0.converged === true
            @test u_zero == u0

            # Forced non-convergence leaves u and predictor history untouched
            cache_fail = init_integrator(
                model, method, u0, T(50.0);
                max_iterations = 1,
                f_abstol = T === Float64 ? 1e-14 : 1.0f-6,
                predictor = HermiteExtrapolation()
            )
            u_fail = copy(u0)
            st_fail = step!(u_fail, cache_fail)
            @test st_fail.code != GeometricSolvers.SUCCESS
            @test u_fail == u0
            @test_throws ErrorException step!(u_fail, cache_fail; throw_on_failure = true)
            @test u_fail == u0

            res_fail = integrate!(u_fail, cache_fail, 3)
            @test res_fail.converged === false
            @test res_fail.steps == 0
            @test u_fail == u0
            @test_throws ErrorException integrate!(
                u_fail, cache_fail, 3; throw_on_failure = true)
            @test u_fail == u0
        end
    end
end

@testset "M3 Decoupled non-MHD model, M4 preconditioner hook, and analytic JVP" begin
    for T in (Float64, Float32)
        m = _RigidBodyModel(T)
        u0 = T[0.8, -0.6, 1.1]
        H0 = _rigid_energy(m, u0)
        dt = T(0.05)
        tol = T === Float64 ? 1e-12 : 1.0f-4

        for method in (ImplicitMidpoint(), GaussLegendreRK(1),
            GaussLegendreRK(2), GaussLegendreRK(3))
            # Matrix-free GMRES
            cache = init_integrator(m, method, u0, dt; predictor = HermiteExtrapolation())
            res = integrate!(cache, 20)
            @test res.converged === true
            @test res.steps == 20
            @test res.total_jvp_calls > 0
            @test eltype(cache.u) === T
            @test cache.u != u0
            H1 = _rigid_energy(m, cache.u)
            @test abs(H1 - H0) / abs(H0) <= tol

            # Dense LUFactorization matches GMRES in both Float64 and Float32
            cache_lu = init_integrator(
                m, method, u0, dt; linsolve = GeometricSolvers.LUFactorization())
            res_lu = integrate!(cache_lu, 20)
            @test res_lu.converged === true
            @test res_lu.total_jvp_calls == 0
            @test norm(cache_lu.u .- cache.u) <= (T === Float64 ? 1e-10 : 1.0f-3)

            # Sparse UMFPACKFactorization in Float64
            if T === Float64
                cache_umf = init_integrator(
                    m, method, u0, dt; linsolve = GeometricSolvers.UMFPACKFactorization())
                res_umf = integrate!(cache_umf, 20)
                @test res_umf.converged === true
                @test res_umf.total_jvp_calls == 0
                @test norm(cache_umf.u .- cache.u) <= 1e-11
            end

            # Analytic step JVP vs ForwardDiff directional derivative (8 * eps(T) relative)
            s = stages(method)
            n = state_length(m)
            rng = MersenneTwister(42 + s)
            x = randn(rng, T, s * n)
            v = randn(rng, T, s * n)
            Jv_ana = similar(x)
            J_cb = cache.solver.method.jacobian.jvp!
            copyto!(cache.params.u_prev, u0)
            cache.params.dt = dt
            J_cb(Jv_ana, x, v, cache.params)

            # Compute exact AD JVP of the step residual F(x; u_prev, dt)
            function step_F_ad(x_dual)
                D = eltype(x_dual)
                out = Vector{D}(undef, s * n)
                if method isa ImplicitMidpoint
                    u_mid = (u0 .+ x_dual) ./ D(2)
                    r = Vector{D}(undef, n)
                    mass_apply!(out, m, x_dual .- u0)
                    residual!(r, m, u_mid)
                    out .-= dt .* r
                else
                    A_tab = cache.params.A
                    rs = [Vector{D}(undef, n) for _ in 1:s]
                    for j in 1:s
                        Uj = view(x_dual, ((j - 1) * n + 1):(j * n))
                        residual!(rs[j], m, Uj)
                    end
                    for i in 1:s
                        Ui = view(x_dual, ((i - 1) * n + 1):(i * n))
                        Fi = view(out, ((i - 1) * n + 1):(i * n))
                        mass_apply!(Fi, m, Ui .- u0)
                        for j in 1:s
                            Fi .-= (dt * A_tab[i][j]) .* rs[j]
                        end
                    end
                end
                return out
            end

            x_dual = [ForwardDiff.Dual(x[k], v[k]) for k in eachindex(x, v)]
            F_dual = step_F_ad(x_dual)
            Jv_ad = T[ForwardDiff.partials(F_dual[k], 1) for k in eachindex(F_dual)]
            scale = max(norm(Jv_ana), norm(Jv_ad), one(T))
            @test norm(Jv_ana .- Jv_ad) / scale <= 8 * eps(T)
        end

        # M4 preconditioner seam: ImplicitMidpoint exposes p with (model, u_prev, dt)
        pc = _RecordingPreconditioner(T)
        ls_pc = GeometricSolvers.GMRES(;
            maxiter = 30,
            flexible = true,
            forcing = GeometricSolvers.EisenstatWalkerChoice2(),
            preconditioner = pc
        )
        cache_pc = init_integrator(m, ImplicitMidpoint(), u0, dt; linsolve = ls_pc)
        st_pc = step!(cache_pc)
        @test st_pc.code == GeometricSolvers.SUCCESS
        @test pc.refreshed >= 1
        @test pc.applied >= 1
        @test pc.saw_model === true
        @test pc.last_dt == dt
        @test pc.last_u_prev_len == state_length(m)
    end
end

@testset "M3 Zero-allocation warm step" begin
    if Base.JLOptions().check_bounds != 1
        # Skipped where a run forces --check-bounds=yes.
        @test _alloc_collect(zeros(4)) > 0
        for T in (Float64, Float32)
            B = BSplineBasis(UniformMesh(6, zero(T) .. T(2π)), 2, Periodic()) ⊗
                BSplineBasis(UniformMesh(6, zero(T) .. T(2π)), 2, Periodic())
            fs = FieldSpace(B)
            m = ReducedMHD(fs; de = T(0.2), formulation = :reduced)
            u0 = _orszag_tang_state(m)
            dt = T(0.02)

            for method in (ImplicitMidpoint(), GaussLegendreRK(1),
                GaussLegendreRK(2), GaussLegendreRK(3))
                for pred in (PreviousState(), LinearExtrapolation(), HermiteExtrapolation())
                    cache = init_integrator(m, method, u0, dt; predictor = pred)
                    u = copy(u0)
                    # Advance 4 steps so HermiteExtrapolation enters its full degree-3 path
                    for _ in 1:4
                        st = step!(u, cache)
                        @test st.code == GeometricSolvers.SUCCESS
                    end
                    @test _alloc_step!(u, cache) == 0
                end
            end
        end
    end
end

@testset "M3 Cache repeatability across reset! (MU4)" begin
    for T in (Float64, Float32)
        B = BSplineBasis(UniformMesh(6, zero(T) .. T(2π)), 2, Periodic()) ⊗
            BSplineBasis(UniformMesh(6, zero(T) .. T(2π)), 2, Periodic())
        fs = FieldSpace(B)
        m = ReducedMHD(fs; de = zero(T), formulation = :reduced)
        u0 = _orszag_tang_state(m)
        dt = T(0.04)

        for method in (ImplicitMidpoint(), GaussLegendreRK(2))
            for pred in (LinearExtrapolation(), HermiteExtrapolation())
                cache = init_integrator(m, method, u0, dt; predictor = pred)
                u1 = copy(u0)
                res1 = integrate!(u1, cache, 6)
                @test res1.converged === true
                u1_saved = copy(u1)

                # Pollute predictor history and step counter with extra steps at a different dt
                integrate!(u1, cache, 3; dt = T(0.07))

                # Reset and repeat from u0
                reset!(cache, u0)
                u2 = copy(u0)
                res2 = integrate!(u2, cache, 6)
                @test res2.converged === true
                @test u2 == u1_saved
                @test res2.total_iterations == res1.total_iterations
                @test res2.total_jvp_calls == res1.total_jvp_calls
                @test res2.status == res1.status

                # Compare against a fresh IntegratorCache: must be bit-for-bit identical
                cache_fresh = init_integrator(m, method, u0, dt; predictor = pred)
                u_fresh = copy(u0)
                res_fresh = integrate!(u_fresh, cache_fresh, 6)
                @test u2 == u_fresh
                @test res2.total_iterations == res_fresh.total_iterations
                @test res2.total_jvp_calls == res_fresh.total_jvp_calls
                @test res2.status == res_fresh.status

                # Second reset + run matches first reset + run bit-for-bit
                reset!(cache, u0)
                res3 = integrate!(cache, 6)
                @test cache.u == u2
                @test res3.total_iterations == res2.total_iterations
                @test res3.total_jvp_calls == res2.total_jvp_calls
            end
        end
    end
end

@testset "M3 Warm-start predictors: polynomial exactness and Newton iteration reduction (MU3)" begin
    # Direct polynomial exactness on uniform and variable dt via internal predictor helpers
    for T in (Float64, Float32)
        dts = T[0.10, 0.17, 0.08, 0.13]
        t0 = zero(T)
        t1 = t0 + dts[1]
        t2 = t1 + dts[2]
        t3 = t2 + dts[3]
        t4 = t3 + dts[4]
        tol_poly = T(128) * eps(T)

        # Linear polynomial u(t) = a + b*t
        f_lin(t) = T[1.2 - 0.7 * t, -0.4 + 2.1 * t, 0.3 + 0.5 * t]
        h_lin = Magnetohydrodynamics._PredictorHistory(LinearExtrapolation(), T, 3)
        Magnetohydrodynamics._push_history!(h_lin, f_lin(t0), dts[1])
        pred_lin = zeros(T, 3)
        Magnetohydrodynamics._predict_at!(pred_lin, f_lin(t1), h_lin, dts[2], one(T))
        @test norm(pred_lin .- f_lin(t2)) <= tol_poly
        Magnetohydrodynamics._predict_at!(pred_lin, f_lin(t1), h_lin, dts[2], T(0.35))
        @test norm(pred_lin .- f_lin(t1 + T(0.35) * dts[2])) <= tol_poly

        # Cubic polynomial u(t) = c0 + c1*t + c2*t^2 + c3*t^3 with variable dt
        f_cub(t) = T[
            0.5 - 1.1 * t + 0.8 * t ^ 2 - 0.4 * t ^ 3,
            -0.3 + 0.6 * t - 1.2 * t ^ 2 + 0.9 * t ^ 3,
            1.4 + 0.2 * t + 0.3 * t ^ 2 - 0.7 * t ^ 3
        ]
        h_cub = Magnetohydrodynamics._PredictorHistory(HermiteExtrapolation(), T, 3)
        pred_cub = zeros(T, 3)
        # Step 1 (degree 0)
        Magnetohydrodynamics._predict_at!(pred_cub, f_cub(t0), h_cub, dts[1], one(T))
        @test pred_cub == f_cub(t0)
        # Step 2 (degree 1): exact for linear polynomial
        Magnetohydrodynamics._push_history!(h_cub, f_lin(t0), dts[1])
        Magnetohydrodynamics._predict_at!(pred_cub, f_lin(t1), h_cub, dts[2], one(T))
        @test norm(pred_cub .- f_lin(t2)) <= tol_poly
        # Step 3 (degree 2): exact for quadratic polynomial with variable dt
        f_quad(t) = T[0.4 - 0.9 * t + 0.7 * t ^ 2, -0.2 + 1.1 * t - 0.5 * t ^ 2,
            0.8 + 0.3 * t + 0.6 * t ^ 2]
        Magnetohydrodynamics._reset_history!(h_cub)
        Magnetohydrodynamics._push_history!(h_cub, f_quad(t0), dts[1])
        Magnetohydrodynamics._push_history!(h_cub, f_quad(t1), dts[2])
        Magnetohydrodynamics._predict_at!(pred_cub, f_quad(t2), h_cub, dts[3], one(T))
        @test norm(pred_cub .- f_quad(t3)) <= tol_poly
        # Extreme dt jump (overflow guard falls back cleanly to finite prediction)
        h_ext = Magnetohydrodynamics._PredictorHistory(HermiteExtrapolation(), T, 3)
        Magnetohydrodynamics._push_history!(h_ext, f_cub(t0), floatmin(T))
        Magnetohydrodynamics._predict_at!(pred_cub, f_cub(t1), h_ext, floatmax(T), one(T))
        @test all(isfinite, pred_cub)
        # Step 4 (degree 3): exact for cubic polynomial with variable dt at c = 1 and interior stage
        Magnetohydrodynamics._reset_history!(h_cub)
        Magnetohydrodynamics._push_history!(h_cub, f_cub(t0), dts[1])
        Magnetohydrodynamics._push_history!(h_cub, f_cub(t1), dts[2])
        Magnetohydrodynamics._push_history!(h_cub, f_cub(t2), dts[3])
        Magnetohydrodynamics._predict_at!(pred_cub, f_cub(t3), h_cub, dts[4], one(T))
        @test norm(pred_cub .- f_cub(t4)) <= tol_poly
        c_stage = T(0.5) - sqrt(T(3)) / T(6)
        Magnetohydrodynamics._predict_at!(pred_cub, f_cub(t3), h_cub, dts[4], c_stage)
        @test norm(pred_cub .- f_cub(t3 + c_stage * dts[4])) <= tol_poly

        # Smooth 20-step Orszag-Tang RMHD trajectory: trajectory equivalence + iteration reduction
        B = BSplineBasis(UniformMesh(6, zero(T) .. T(2π)), 2, Periodic()) ⊗
            BSplineBasis(UniformMesh(6, zero(T) .. T(2π)), 2, Periodic())
        fs = FieldSpace(B)
        m = ReducedMHD(fs; de = zero(T), formulation = :reduced)
        u0 = _orszag_tang_state(m)
        dt = T(0.05)
        traj_tol = T === Float64 ? 1e-10 : 1.0f-3

        for method in (ImplicitMidpoint(), GaussLegendreRK(2))
            c_prev = init_integrator(m, method, u0, dt; predictor = PreviousState())
            c_lin = init_integrator(m, method, u0, dt; predictor = LinearExtrapolation())
            c_herm = init_integrator(m, method, u0, dt; predictor = HermiteExtrapolation())

            r_prev = integrate!(c_prev, 20)
            r_lin = integrate!(c_lin, 20)
            r_herm = integrate!(c_herm, 20)

            @test r_prev.converged && r_lin.converged && r_herm.converged
            @test norm(c_lin.u .- c_prev.u) <= traj_tol
            @test norm(c_herm.u .- c_prev.u) <= traj_tol
            @test r_herm.total_iterations < r_prev.total_iterations
        end
    end
end

@testset "M3 Direct-solver equivalence and :reduced vs :coupled 20-step equivalence" begin
    for T in (Float64, Float32)
        B = BSplineBasis(UniformMesh(5, zero(T) .. T(2π)), 2, Periodic()) ⊗
            BSplineBasis(UniformMesh(5, zero(T) .. T(2π)), 2, Periodic())
        fs = FieldSpace(B)
        dt = T(0.05)
        tol_1 = T === Float64 ? 1e-11 : 1.0f-4
        tol_m = T === Float64 ? 1e-10 : 1.0f-3

        for de in (zero(T), T(0.2))
            m_red = ReducedMHD(fs; de = de, formulation = :reduced)
            m_cpl = ReducedMHD(fs; de = de, formulation = :coupled)
            u0_cpl = _orszag_tang_state(m_cpl)
            u0_red = _coupled_to_reduced(m_red, m_cpl, u0_cpl)

            # Direct vs GMRES on :reduced (and :coupled for Float64 UMFPACK)
            for method in (ImplicitMidpoint(), GaussLegendreRK(2))
                c_gmres = init_integrator(m_red, method, u0_red, dt)
                c_lu = init_integrator(
                    m_red, method, u0_red, dt;
                    linsolve = GeometricSolvers.LUFactorization())

                st_g1 = step!(c_gmres)
                st_l1 = step!(c_lu)
                @test st_g1.code == GeometricSolvers.SUCCESS
                @test st_l1.code == GeometricSolvers.SUCCESS
                u_g1 = copy(c_gmres.u)
                @test norm(c_lu.u .- u_g1) <= tol_1

                r_g = integrate!(c_gmres, 4)
                r_l = integrate!(c_lu, 4)
                @test r_g.converged && r_l.converged
                @test r_g.total_jvp_calls > 0
                @test r_l.total_jvp_calls == 0
                @test norm(c_lu.u .- c_gmres.u) <= tol_m

                if T === Float64
                    c_umf = init_integrator(
                        m_red, method, u0_red, dt;
                        linsolve = GeometricSolvers.UMFPACKFactorization())
                    st_u1 = step!(c_umf)
                    @test st_u1.code == GeometricSolvers.SUCCESS
                    @test norm(c_umf.u .- u_g1) <= tol_1
                    r_u = integrate!(c_umf, 4)
                    @test r_u.converged
                    @test r_u.total_jvp_calls == 0
                    @test norm(c_umf.u .- c_gmres.u) <= tol_m
                end

                # 20-step :reduced vs :coupled equivalence
                cr = init_integrator(
                    m_red, method, u0_red, dt; predictor = HermiteExtrapolation())
                cc = init_integrator(
                    m_cpl, method, u0_cpl, dt; predictor = HermiteExtrapolation())
                rr = integrate!(cr, 20)
                rc = integrate!(cc, 20)
                @test rr.converged && rc.converged
                u_from_cpl = _coupled_to_reduced(m_red, m_cpl, cc.u)
                eq_tol = T === Float64 ? 1e-10 : 1.0f-4
                @test norm(u_from_cpl .- cr.u) / max(norm(cr.u), one(T)) <= eq_tol

                # Post-step project_constraints! eliminates algebraic sawtooth on :coupled
                u_pert = copy(u0_cpl)
                lay_c = layout(m_cpl)
                field_view(view(u_pert, 1:length(lay_c)), lay_c, :phi) .+= T(0.05)
                reset!(cc, u_pert)
                st_p = step!(cc)
                @test st_p.code == GeometricSolvers.SUCCESS
                r_chk = zeros(T, state_length(m_cpl))
                residual!(r_chk, m_cpl, cc.u)
                r_phi = field_view(view(r_chk, 1:length(lay_c)), lay_c, :phi)
                r_j = field_view(view(r_chk, 1:length(lay_c)), lay_c, :j)
                @test norm(r_phi) <= (T === Float64 ? 1e-11 : 1.0f-4)
                @test norm(r_j) <= (T === Float64 ? 1e-11 : 1.0f-4)
                @test abs(r_chk[end]) <= (T === Float64 ? 1e-11 : 1.0f-4)
            end

            # Verify UMFPACK on :coupled (saddle-point with gauge) in Float64
            if T === Float64 && iszero(de)
                c_cpl_g = init_integrator(
                    m_cpl, ImplicitMidpoint(), u0_cpl, dt;
                    predictor = HermiteExtrapolation())
                c_cpl_u = init_integrator(
                    m_cpl, ImplicitMidpoint(), u0_cpl, dt;
                    linsolve = GeometricSolvers.UMFPACKFactorization())
                step!(c_cpl_g)
                st_cu = step!(c_cpl_u)
                @test st_cu.code == GeometricSolvers.SUCCESS
                @test norm(c_cpl_u.u .- c_cpl_g.u) <= tol_1
            end
        end
    end
end

@testset "M3 100-step RMHD invariant conservation (Q5) and RawBracket must-fail control (MU1, MU2)" begin
    for T in (Float64, Float32)
        bound = T === Float64 ? 1e-11 : 1.0f-4
        dt = T(0.08)

        # 1. ImplicitMidpoint across p in 1:4 on uniform periodic meshes (Orszag-Tang de=0 & reconnection de=0.2)
        for p in 1:4
            N = p <= 2 ? 6 : 5
            B = BSplineBasis(UniformMesh(N, zero(T) .. T(2π)), p, Periodic()) ⊗
                BSplineBasis(UniformMesh(N, zero(T) .. T(2π)), p, Periodic())
            fs = FieldSpace(B)

            for (label, de, ic_fn) in (
                ("Orszag-Tang", zero(T), _orszag_tang_state),
                ("Reconnection", T(0.2), _reconnection_state)
            )
                m = ReducedMHD(fs; de = de, formulation = :reduced)
                u0 = ic_fn(m)
                inv0 = invariants(m, u0)
                @test abs(inv0.energy) > zero(T)
                @test abs(inv0.psi_l2) > zero(T)

                cache = init_integrator(m, ImplicitMidpoint(), u0, dt)
                res = integrate!(cache, 100)
                @test res.converged === true
                @test res.steps == 100
                @test eltype(cache.u) === T
                @test cache.u != u0

                inv1 = invariants(m, cache.u)
                drifts = _invariant_drifts(inv0, inv1, T)
                @test drifts.energy <= bound
                @test drifts.psi_l2 <= bound
                @test drifts.magnetic_helicity <= bound
                @test drifts.cross_helicity <= bound
                @test drifts.circulation <= bound
            end
        end

        # 2. ImplicitMidpoint on graded periodic mesh (Orszag-Tang de=0 & reconnection de=0.2)
        Bg = BSplineBasis(GradedMesh(6, zero(T) .. T(2π)), 2, Periodic()) ⊗
             BSplineBasis(GradedMesh(6, zero(T) .. T(2π)), 3, Periodic())
        fsg = FieldSpace(Bg)
        for (de, ic_fn) in ((zero(T), _orszag_tang_state), (T(0.2), _reconnection_state))
            mg = ReducedMHD(fsg; de = de, formulation = :reduced)
            u0 = ic_fn(mg)
            inv0 = invariants(mg, u0)
            cache = init_integrator(mg, ImplicitMidpoint(), u0, dt)
            res = integrate!(cache, 100)
            @test res.converged === true
            drifts = _invariant_drifts(inv0, invariants(mg, cache.u), T)
            @test drifts.energy <= bound
            @test drifts.psi_l2 <= bound
            @test drifts.magnetic_helicity <= bound
            @test drifts.cross_helicity <= bound
            @test drifts.circulation <= bound
        end

        # 3. GaussLegendreRK(s) for s in 1:3 (Orszag-Tang de=0 & reconnection de=0.2)
        B2 = BSplineBasis(UniformMesh(6, zero(T) .. T(2π)), 2, Periodic()) ⊗
             BSplineBasis(UniformMesh(6, zero(T) .. T(2π)), 2, Periodic())
        fs2 = FieldSpace(B2)
        for s in (1, 2, 3)
            for (de, ic_fn) in ((zero(T), _orszag_tang_state), (
                T(0.2), _reconnection_state))
                m = ReducedMHD(fs2; de = de, formulation = :reduced)
                u0 = ic_fn(m)
                inv0 = invariants(m, u0)
                cache = init_integrator(m, GaussLegendreRK(s), u0, dt)
                res = integrate!(cache, 100)
                @test res.converged === true
                drifts = _invariant_drifts(inv0, invariants(m, cache.u), T)
                @test drifts.energy <= bound
                @test drifts.psi_l2 <= bound
                @test drifts.magnetic_helicity <= bound
                @test drifts.cross_helicity <= bound
                @test drifts.circulation <= bound
            end
        end
    end

    # 4. RawBracket must-fail control on uniform periodic nq = 2, p = 3 (Float64)
    B_ctrl = BSplineBasis(UniformMesh(6, 0.0 .. 2π), 3, Periodic()) ⊗
             BSplineBasis(UniformMesh(6, 0.0 .. 2π), 3, Periodic())
    fs_ctrl = FieldSpace(B_ctrl; nq = 2)
    m_cyc = ReducedMHD(fs_ctrl; de = 0.0, formulation = :reduced,
        bracket = CyclicBracket(fs_ctrl))
    m_raw = ReducedMHD(fs_ctrl; de = 0.0, formulation = :reduced,
        bracket = RawBracket(fs_ctrl))
    u0_ctrl = _orszag_tang_state(m_cyc)
    inv0_cyc = invariants(m_cyc, u0_ctrl)
    inv0_raw = invariants(m_raw, u0_ctrl)

    c_cyc = init_integrator(
        m_cyc, ImplicitMidpoint(), u0_ctrl, 0.05; predictor = HermiteExtrapolation())
    c_raw = init_integrator(
        m_raw, ImplicitMidpoint(), u0_ctrl, 0.05; predictor = HermiteExtrapolation())
    r_cyc = integrate!(c_cyc, 100)
    r_raw = integrate!(c_raw, 100)
    @test r_cyc.converged === true
    @test r_raw.converged === true

    d_cyc = _invariant_drifts(inv0_cyc, invariants(m_cyc, c_cyc.u), Float64)
    d_raw = _invariant_drifts(inv0_raw, invariants(m_raw, c_raw.u), Float64)
    @test maximum(values(d_cyc)) <= 1e-11
    @test maximum(values(d_raw)) > 1e4 * 1e-11
end
