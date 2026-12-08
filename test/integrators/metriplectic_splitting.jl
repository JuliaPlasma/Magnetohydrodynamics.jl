using ForwardDiff
using GeometricBase
using GeometricSolvers
using LinearAlgebra
using Magnetohydrodynamics
using Random
using SimpleSplines
using SparseArrays
using Test

struct _MT4OffsetVec{T} <: AbstractVector{T}
    data::Vector{T}
end
Base.size(v::_MT4OffsetVec) = (length(v.data),)
Base.axes(v::_MT4OffsetVec) = (0:(length(v.data) - 1),)
Base.getindex(v::_MT4OffsetVec, i::Int) = v.data[i + 1]
Base.setindex!(v::_MT4OffsetVec, x, i::Int) = (v.data[i + 1] = x)

struct _MT4DualTag end

function _mt4_alloc1(f::F, a::A) where {F, A}
    f(a)
    return @allocated f(a)
end

function _mt4_alloc2(f::F, a::A, b::B) where {F, A, B}
    f(a, b)
    return @allocated f(a, b)
end

function _mt4_alloc4(f::F, a::A, b::B, c::C, d::D) where {F, A, B, C, D}
    f(a, b, c, d)
    return @allocated f(a, b, c, d)
end

function _mt4_alloc5(f::F, a::A, b::B, c::C, d::D, e::E) where {F, A, B, C, D, E}
    f(a, b, c, d, e)
    return @allocated f(a, b, c, d, e)
end

function _mt4_alloc6(
        f::F, a::A, b::B, c::C, d::D, e::E, g::G) where {F, A, B, C, D, E, G}
    f(a, b, c, d, e, g)
    return @allocated f(a, b, c, d, e, g)
end

function _mt4_meshes(::Type{T}, nR::Int, nZ::Int; graded::Bool = false) where {T}
    domR = convert(T, 9.5) .. convert(T, 10.5)
    domZ = convert(T, -0.5) .. convert(T, 0.5)
    if graded
        return GradedMesh(nR, domR), GradedMesh(nZ, domZ)
    else
        return UniformMesh(nR, domR), UniformMesh(nZ, domZ)
    end
end

function _mt4_blob_state(
        model::MetriplecticMHDPotential{T};
        phi0 = convert(T, 0.08),
        seed::Int = 23,
        vp_amp = convert(T, 0.0)
) where {T}
    blobs = ((convert(T, 9.85), convert(T, 0.05), convert(T, 0.18),
        convert(T, 0.7), convert(T, 3.0)),)
    u = blob_metriplectic_mhd(model; blobs = blobs, phi0 = convert(T, phi0))
    if !iszero(vp_amp)
        rng = MersenneTwister(seed)
        vp = field_view(u, layout(model), :varpi)
        for idx in eachindex(vp)
            vp[idx] += convert(T, Float64(vp_amp) * randn(rng))
        end
        project_constraints!(u, model)
    end
    return u
end

function _mt4_chain_laplacian(::Type{T}, n::Int; weights = nothing) where {T}
    L = zeros(T, n, n)
    for i in 1:(n - 1)
        w = weights === nothing ? one(T) : convert(T, weights[i])
        L[i, i] += w
        L[i + 1, i + 1] += w
        L[i, i + 1] -= w
        L[i + 1, i] -= w
    end
    return L
end

function _mt4_quad_temperatures(model::MetriplecticMHDPotential{T}, u::AbstractVector{T}) where {T}
    lay = layout(model)
    fs_f = model.space.dynamical.m
    m = field_view(u, lay, :m)
    st = field_view(u, lay, :stilde)
    m_q = fs_f.X0T * m * fs_f.Y0
    st_q = fs_f.X0T * st * fs_f.Y0
    gm1 = model.gamma - one(T)
    T_q = similar(m_q)
    for j in axes(m_q, 2), i in axes(m_q, 1)

        mv = m_q[i, j]
        T_q[i, j] = gm1 * model.V_q[i] * (mv^gm1) * exp(gm1 * (st_q[i, j] / mv))
    end
    return T_q
end

function _mt4_elliptic_residual(model::MetriplecticMHDPotential{T}, u::AbstractVector{T}) where {T}
    lay = layout(model)
    m = field_view(u, lay, :m)
    vp = field_view(u, lay, :varpi)
    phi = field_view(u, lay, :phi)
    w = model.work
    Sm_phi = similar(phi)
    M_vp = similar(vp)
    Magnetohydrodynamics._mt_apply_S_m!(Sm_phi, model, m, phi, w; add = false)
    Magnetohydrodynamics._apply_mass!(M_vp, w.tmp_d, model.M_R_dir_mu, model.M_Z_dir_T, vp)
    return norm(Sm_phi .- M_vp) / max(norm(M_vp), one(T))
end

# ---------------------------------------------------------------------------
# 1. viscous_substep! with 2x2 Rayleigh-Ritz Galerkin projection (Prop. 6.2)
# ---------------------------------------------------------------------------

@testset "viscous_substep!: exact & inexact CG + 2x2 Rayleigh-Ritz (Float64 & Float32)" begin
    for T in (Float64, Float32)
        for graded in (false, true)
            mR, mZ = _mt4_meshes(T, 6, 6; graded = graded)
            mod = MetriplecticMHDPotential(
                mR, mZ, 2; dissipation = JorekViscosity(convert(T, 0.08)))
            u0 = _mt4_blob_state(mod; phi0 = convert(T, 0.08), vp_amp = convert(T, 0.05))
            inv0 = invariants(mod, u0)
            T0_q = _mt4_quad_temperatures(mod, u0)
            dt_big = convert(T, 10.0)

            # Must-fail control (MU1): raw 4-iteration CG without Rayleigh-Ritz breaks First Law by > 1e-4
            u_raw = similar(u0)
            res_raw = viscous_substep!(
                u_raw, mod, u0, dt_big; cg_maxiter = 4, rayleigh_ritz = false)
            @test eltype(u_raw) === T
            @test res_raw.cg_iterations == 4
            @test res_raw.rayleigh_ritz_dim == 0
            @test res_raw.cg_residual_norm > convert(T, 1e-3)
            inv_raw = invariants(mod, u_raw)
            @test abs(inv_raw.energy - inv0.energy) / abs(inv0.energy) > convert(T, 1e-4)

            # With 2x2 Rayleigh-Ritz projection: exact First Law, dK < 0, dS > 0, T^{n+1} >= T^n > 0
            u_rr = similar(u0)
            res_rr = viscous_substep!(
                u_rr, mod, u0, dt_big; cg_maxiter = 4, rayleigh_ritz = true)
            @test eltype(u_rr) === T
            @test res_rr.converged
            @test res_rr.status == GeometricSolvers.SUCCESS
            @test res_rr.cg_iterations == 4
            @test res_rr.rayleigh_ritz_dim == 2
            inv_rr = invariants(mod, u_rr)
            T_rr_q = _mt4_quad_temperatures(mod, u_rr)
            H_tol = T === Float64 ? 1e-13 : 2.0f-5
            @test abs(inv_rr.energy - inv0.energy) / abs(inv0.energy) < H_tol
            @test abs(inv_rr.mass - inv0.mass) / abs(inv0.mass) <= 8 * eps(T)
            @test inv_rr.kinetic_energy < inv0.kinetic_energy
            @test inv_rr.entropy > inv0.entropy
            @test all(T_rr_q .>= T0_q)
            @test all(T_rr_q .> zero(T))
            @test norm(u_rr .- u0) > convert(T, 1e-3)
            @test _mt4_elliptic_residual(mod, u_rr) <= 64 * eps(T)

            # Converged CG (cg_maxiter = nothing)
            u_ex = similar(u0)
            res_ex = viscous_substep!(u_ex, mod, u0, dt_big)
            @test res_ex.converged
            @test res_ex.status == GeometricSolvers.SUCCESS
            inv_ex = invariants(mod, u_ex)
            T_ex_q = _mt4_quad_temperatures(mod, u_ex)
            @test abs(inv_ex.energy - inv0.energy) / abs(inv0.energy) < H_tol
            @test inv_ex.kinetic_energy < inv0.kinetic_energy
            @test inv_ex.entropy > inv0.entropy
            @test all(T_ex_q .>= T0_q)
            @test _mt4_elliptic_residual(mod, u_ex) <= 64 * eps(T)
        end

        # Spline degrees p in 1:4, order-2 hyperviscosity, CompositeDissipation, and ideal (no viscosity)
        for p in 1:4
            mR, mZ = _mt4_meshes(T, 5, 5)
            mod_p = MetriplecticMHDPotential(
                mR, mZ, p; dissipation = JorekViscosity(convert(T, 0.05)))
            u0_p = _mt4_blob_state(mod_p; phi0 = convert(T, 0.06))
            inv0_p = invariants(mod_p, u0_p)
            T0_p = _mt4_quad_temperatures(mod_p, u0_p)
            u1_p = similar(u0_p)
            res_p = viscous_substep!(
                u1_p, mod_p, u0_p, convert(T, 2.0); cg_maxiter = 4, rayleigh_ritz = true)
            @test res_p.converged
            inv1_p = invariants(mod_p, u1_p)
            T1_p = _mt4_quad_temperatures(mod_p, u1_p)
            @test abs(inv1_p.energy - inv0_p.energy) / abs(inv0_p.energy) <
                  (T === Float64 ? 1e-13 : 2.0f-5)
            @test inv1_p.kinetic_energy < inv0_p.kinetic_energy
            @test inv1_p.entropy > inv0_p.entropy
            @test all(T1_p .>= T0_p)
        end

        # Composite JOREK (order 1 + order 2)
        mR, mZ = _mt4_meshes(T, 5, 5)
        mod_comp = MetriplecticMHDPotential(
            mR, mZ, 2;
            dissipation = CompositeDissipation(
                JorekViscosity(convert(T, 0.04); order = 1),
                JorekViscosity(convert(T, 1e-4); order = 2)))
        u0_c = _mt4_blob_state(mod_comp; phi0 = convert(T, 0.06))
        inv0_c = invariants(mod_comp, u0_c)
        u1_c = similar(u0_c)
        res_c = viscous_substep!(
            u1_c, mod_comp, u0_c, convert(T, 1.0); cg_maxiter = 4, rayleigh_ritz = true)
        @test res_c.converged
        inv1_c = invariants(mod_comp, u1_c)
        @test abs(inv1_c.energy - inv0_c.energy) / abs(inv0_c.energy) <
              (T === Float64 ? 1e-13 : 2.0f-5)
        @test inv1_c.kinetic_energy < inv0_c.kinetic_energy
        @test inv1_c.entropy > inv0_c.entropy

        # Zero / ideal dissipation leaves state invariant (only refreshes elliptic varpi)
        mod_id = MetriplecticMHDPotential(mR, mZ, 2)
        u0_id = _mt4_blob_state(mod_id; phi0 = convert(T, 0.05))
        u1_id = similar(u0_id)
        res_id = viscous_substep!(u1_id, mod_id, u0_id, convert(T, 1.0))
        @test res_id.converged
        @test res_id.cg_iterations == 0
        @test norm(u1_id .- u0_id) <= 64 * eps(T) * max(norm(u0_id), one(T))

        # Exact T-equivariance of viscous_substep!: T ∘ Phi_visc ∘ T = Phi_visc
        mod_eq = MetriplecticMHDPotential(
            mR, mZ, 2; dissipation = JorekViscosity(convert(T, 0.06)))
        u0_eq = _mt4_blob_state(mod_eq; phi0 = convert(T, 0.07), vp_amp = convert(T, 0.04))
        u_fwd = similar(u0_eq)
        viscous_substep!(
            u_fwd, mod_eq, u0_eq, convert(T, 1.5); cg_maxiter = 4, rayleigh_ritz = true)
        Tu0 = time_reversal(mod_eq, u0_eq)
        u_rev_tmp = similar(u0_eq)
        viscous_substep!(
            u_rev_tmp, mod_eq, Tu0, convert(T, 1.5); cg_maxiter = 4, rayleigh_ritz = true)
        Tu_rev = time_reversal(mod_eq, u_rev_tmp)
        @test norm(Tu_rev .- u_fwd) <= 64 * eps(T) * max(norm(u_fwd), one(T))

        # In-place aliasing u_next === u_prev matches out-of-place
        u_inp = copy(u0_eq)
        res_inp = viscous_substep!(
            u_inp, mod_eq, u_inp, convert(T, 1.5); cg_maxiter = 4, rayleigh_ritz = true)
        @test res_inp.converged
        @test norm(u_inp .- u_fwd) <= 16 * eps(T) * max(norm(u_fwd), one(T))
    end
end

@testset "viscous_substep!: degenerate 2x2 RR subspaces, hostile scales, and guards" begin
    for T in (Float64, Float32)
        mR, mZ = _mt4_meshes(T, 5, 5)
        mod = MetriplecticMHDPotential(
            mR, mZ, 2; dissipation = JorekViscosity(convert(T, 0.08)))
        u0 = _mt4_blob_state(mod; phi0 = zero(T))
        inv0 = invariants(mod, u0)

        # Degenerate case 1: Phi^n == 0 -> clean zero fallback (rayleigh_ritz_dim == 0)
        u1 = similar(u0)
        res_zero = viscous_substep!(
            u1, mod, u0, convert(T, 5.0); cg_maxiter = 4, rayleigh_ritz = true)
        @test res_zero.converged
        @test res_zero.rayleigh_ritz_dim == 0
        @test iszero(norm(field_view(u1, layout(mod), :phi)))
        @test iszero(norm(field_view(u1, layout(mod), :varpi)))
        @test all(isfinite, u1)
        inv1 = invariants(mod, u1)
        @test abs(inv1.energy - inv0.energy) <= 16 * eps(T) * max(abs(inv0.energy), one(T))

        # Degenerate case 2: Phi_tilde || Phi^n (1D subspace on 1x1 interior Dirichlet space)
        mR_1 = UniformMesh(2, convert(T, 9.5) .. convert(T, 10.5))
        mZ_1 = UniformMesh(2, convert(T, -0.5) .. convert(T, 0.5))
        mod_1d = MetriplecticMHDPotential(
            mR_1, mZ_1, 1; dissipation = JorekViscosity(convert(T, 0.08)))
        @test length(field_view(zeros(T, state_length(mod_1d)), layout(mod_1d), :phi)) == 1
        u0_1d = _mt4_blob_state(mod_1d; phi0 = convert(T, 0.08))
        inv0_1d = invariants(mod_1d, u0_1d)
        u1_1d = similar(u0_1d)
        res_1d = viscous_substep!(
            u1_1d, mod_1d, u0_1d, convert(T, 5.0); cg_maxiter = 4, rayleigh_ritz = true)
        @test res_1d.converged
        @test res_1d.rayleigh_ritz_dim == 1
        @test all(isfinite, u1_1d)
        inv1_1d = invariants(mod_1d, u1_1d)
        @test abs(inv1_1d.energy - inv0_1d.energy) / abs(inv0_1d.energy) <
              (T === Float64 ? 1e-13 : 2.0f-5)
        @test inv1_1d.kinetic_energy < inv0_1d.kinetic_energy
        @test inv1_1d.entropy > inv0_1d.entropy

        # Also test parallel Phi_tilde directly via internal RR helper on full 5x5 mesh
        u0_nz = _mt4_blob_state(mod; phi0 = convert(T, 0.08))
        phi0_m = copy(field_view(u0_nz, layout(mod), :phi))
        phi_par = convert(T, 0.37) .* phi0_m
        phi_out = similar(phi0_m)
        w = mod.work
        fs_f = mod.space.dynamical.m
        mul!(w.tmp_qR_f, fs_f.X0T, field_view(u0_nz, layout(mod), :m))
        mul!(w.m_q, w.tmp_qR_f, fs_f.Y0)
        @. w.coeff_q = w.m_q * mod.RW_u
        b_rhs = similar(phi0_m)
        Magnetohydrodynamics._viscous_apply_rhs!(b_rhs, mod, phi0_m, convert(T, 1.0))
        rr_dim = Magnetohydrodynamics._viscous_rayleigh_ritz_project!(
            phi_out, mod, phi0_m, phi_par, b_rhs, convert(T, 1.0))
        @test rr_dim == 1
        @test all(isfinite, phi_out)

        # Also verify _viscous_rayleigh_ritz_project! directly on zero phi0
        phi_zero_in = zeros(T, size(phi0_m))
        phi_zero_out = ones(T, size(phi0_m))
        rr_dim_z = Magnetohydrodynamics._viscous_rayleigh_ritz_project!(
            phi_zero_out, mod, phi_zero_in, phi_par, b_rhs, convert(T, 1.0))
        @test rr_dim_z == 0
        @test all(iszero, phi_zero_out)

        # Hostile scales: tiny phi0 and both large and small dt (scale-invariant CG and heating tolerances)
        u0_tiny = _mt4_blob_state(mod; phi0 = convert(T, 1e-8))
        u1_tiny = similar(u0_tiny)
        res_tiny = viscous_substep!(
            u1_tiny, mod, u0_tiny, convert(T, 100.0); cg_maxiter = 4, rayleigh_ritz = true)
        @test res_tiny.converged
        @test all(isfinite, u1_tiny)
        inv0_t = invariants(mod, u0_tiny)
        inv1_t = invariants(mod, u1_tiny)
        @test abs(inv1_t.energy - inv0_t.energy) / abs(inv0_t.energy) <
              (T === Float64 ? 1e-13 : 2.0f-5)

        phi0_small = T === Float64 ? 1e-8 : 1.0f-10
        u0_sm = _mt4_blob_state(mod; phi0 = phi0_small)
        u1_sm = similar(u0_sm)
        res_sm = viscous_substep!(
            u1_sm, mod, u0_sm, convert(T, 0.01); cg_maxiter = nothing, rayleigh_ritz = false)
        @test res_sm.converged
        @test res_sm.cg_iterations > 0
        @test res_sm.cg_residual_norm <= convert(T, 64) * eps(T)
        @test norm(field_view(u1_sm, layout(mod), :phi) .-
                   field_view(u0_sm, layout(mod), :phi)) > zero(T)
        u1_sm_rr = similar(u0_sm)
        res_sm_rr = viscous_substep!(
            u1_sm_rr, mod, u0_sm, convert(T, 0.01); cg_maxiter = 4, rayleigh_ritz = true)
        @test res_sm_rr.converged
        @test res_sm_rr.cg_iterations > 0
        @test res_sm_rr.rayleigh_ritz_dim == 2

        # Guards: invalid dt, cg_maxiter, non-finite / non-positive state, sizes, offset arrays
        u_guard = copy(u0_nz)
        u_out_g = copy(u0_nz)
        for bad_dt in (zero(T), -one(T), convert(T, NaN), convert(T, Inf), -convert(T, Inf), true, false)
            @test_throws r"^ArgumentError: viscous_substep!: dt must be" viscous_substep!(
                u_out_g, mod, u_guard, bad_dt)
        end
        for bad_k in (0, -3, true, false)
            @test_throws r"^ArgumentError: viscous_substep!: cg_maxiter must be" viscous_substep!(
                u_out_g, mod, u_guard, one(T); cg_maxiter = bad_k)
        end
        @test u_guard == u0_nz
        @test u_out_g == u0_nz

        u_nan = copy(u0_nz)
        u_nan[1] = convert(T, NaN)
        @test_throws r"^ArgumentError: viscous_substep!: u_prev contains non-finite" viscous_substep!(
            u_out_g, mod, u_nan, one(T))
        u_negm = copy(u0_nz)
        field_view(u_negm, layout(mod), :m) .= -one(T)
        @test_throws r"^ArgumentError: viscous_substep!: density m must be" viscous_substep!(
            u_out_g, mod, u_negm, one(T))
        @test u_out_g == u0_nz

        @test_throws r"^DimensionMismatch: viscous_substep!: u_next has length" viscous_substep!(
            zeros(T, state_length(mod) - 1), mod, u_guard, one(T))
        @test_throws r"^DimensionMismatch: viscous_substep!: u_prev has length" viscous_substep!(
            u_out_g, mod, zeros(T, state_length(mod) - 1), one(T))
        @test_throws r"^ArgumentError: viscous_substep!: .* 1-based indexing" viscous_substep!(
            _MT4OffsetVec(copy(u0_nz)), mod, u_guard, one(T))
        OtherT = T === Float64 ? Float32 : Float64
        @test_throws r"^ArgumentError: viscous_substep!: .* element type" viscous_substep!(
            zeros(OtherT, state_length(mod)), mod, u_guard, one(T))
    end
end

# ---------------------------------------------------------------------------
# 2. logmean_heat_step! (Theorem 7.3)
# ---------------------------------------------------------------------------

@testset "logmean_heat_step!: Theorem 7.3 bounds, conservation, MU2 & MU4 controls" begin
    for T in (Float64, Float32)
        n = 8
        gamma = convert(T, 5) / convert(T, 3)
        # Non-unit weights and masses (D12) plus canonical T_blob/T_bg = 100 profile
        m_unit = ones(T, n)
        L_unit = _mt4_chain_laplacian(T, n)
        T_init = convert.(T, [1.0, 1.0, 1.0, 100.0, 100.0, 1.0, 1.0, 1.0])
        T_min = minimum(T_init)
        T_max = maximum(T_init)
        c_unit = m_unit ./ (gamma - one(T))
        U0 = dot(c_unit, T_init)
        S0 = sum(c_unit .* log.(T_init))

        ws = LogMeanHeatWorkspace(n, T)
        T_next = similar(T_init)
        for dt_val in (1e-2, 1.0, 100.0, 1e4)
            dt_T = convert(T, dt_val)
            res = logmean_heat_step!(
                T_next, T_init, m_unit, L_unit, dt_T;
                gamma = gamma, kappa = one(T), workspace = ws)
            @test eltype(T_next) === T
            @test res.converged
            @test res.status == GeometricSolvers.SUCCESS
            @test all(isfinite, T_next)
            @test all(T_next .> zero(T))

            U1 = dot(c_unit, T_next)
            S1 = sum(c_unit .* log.(T_next))
            U_tol = T === Float64 ? 1e-12 : convert(T, 1e-3)
            @test abs(U1 - U0) / U0 < U_tol
            @test S1 > S0

            T_bar = logmean.(T_init, T_next)
            bd_tol = T === Float64 ? 1e-12 : convert(T, 1e-4)
            @test minimum(T_bar) >= T_min - bd_tol
            @test maximum(T_bar) <= T_max + bd_tol
            @test all(T_next .>= T_init .* exp.(-T_init ./ T_min))
            @test maximum(abs.(T_next .- T_init)) > convert(T, 1e-3)
        end

        # Must-fail control (MU2): arithmetic-midpoint Crank-Nicolson at dt = 100 gives T < -1
        dt_huge = convert(T, 100.0)
        C_diag = Diagonal(c_unit)
        T_cn = (C_diag + convert(T, 0.5) * dt_huge * L_unit) \
               ((C_diag - convert(T, 0.5) * dt_huge * L_unit) * T_init)
        @test minimum(T_cn) < -one(T)

        # Verify MU4: dropping backtracking fails convergence at dt = 1e4 on T_blob/T_bg = 100
        T_nobt = copy(T_init)
        res_nobt = logmean_heat_step!(
            T_nobt, T_init, m_unit, L_unit, convert(T, 1e4);
            gamma = gamma, kappa = one(T), backtrack = false, workspace = ws)
        @test !res_nobt.converged
        @test T_nobt == T_init

        # Non-unit m, mu, kappa, and weighted L (D12)
        m_het = convert.(T, [0.7, 1.3, 2.1, 0.9, 1.8, 1.1, 2.4, 0.8])
        mu_het = convert.(T, [0.5, 0.8, 1.2, 0.9, 1.4, 0.7, 1.1, 0.6])
        L_het = _mt4_chain_laplacian(T, n; weights = [0.6, 1.4, 0.9, 2.1, 0.7, 1.3, 1.1])
        kap_het = convert(T, 2.3)
        c_het = (mu_het .* m_het) ./ (gamma - one(T))
        U0_h = dot(c_het, T_init)
        S0_h = sum(c_het .* log.(T_init))
        res_h = logmean_heat_step!(
            T_next, T_init, m_het, L_het, convert(T, 5.0);
            mu = mu_het, gamma = gamma, kappa = kap_het, workspace = ws)
        @test res_h.converged
        @test abs(dot(c_het, T_next) - U0_h) / U0_h <
              (T === Float64 ? 1e-12 : convert(T, 1e-4))
        @test sum(c_het .* log.(T_next)) > S0_h
        T_bar_h = logmean.(T_init, T_next)
        @test minimum(T_bar_h) >= T_min - (T === Float64 ? 1e-12 : convert(T, 1e-4))
        @test maximum(T_bar_h) <= T_max + (T === Float64 ? 1e-12 : convert(T, 1e-4))

        # kappa == 0 leaves state unchanged with 0 iterations
        T_k0 = zeros(T, n)
        res_k0 = logmean_heat_step!(
            T_k0, T_init, m_unit, L_unit, one(T); kappa = zero(T), workspace = ws)
        @test res_k0.converged
        @test res_k0.iterations == 0
        @test T_k0 == T_init

        # Non-convergent Newton returns failure status without mutating caller's previous or output state
        T_prev_snap = copy(T_init)
        T_out_snap = fill(convert(T, 42.0), n)
        res_fail = logmean_heat_step!(
            T_out_snap, T_prev_snap, m_unit, L_unit, convert(T, 100.0);
            maxiter = 1, workspace = ws)
        @test !res_fail.converged
        @test res_fail.status == GeometricSolvers.MAXITERS
        @test T_prev_snap == T_init
        @test all(==(convert(T, 42.0)), T_out_snap)

        # Edge guards
        for bad_val in (zero(T), -one(T), convert(T, NaN), convert(T, Inf))
            T_bad = copy(T_init)
            T_bad[3] = bad_val
            @test_throws r"^ArgumentError: logmean_heat_step!: T_prev" logmean_heat_step!(
                T_next, T_bad, m_unit, L_unit, one(T))
            m_bad = copy(m_unit)
            m_bad[2] = bad_val
            @test_throws r"^ArgumentError: logmean_heat_step!: m" logmean_heat_step!(
                T_next, T_init, m_bad, L_unit, one(T))
        end
        for bad_dt in (zero(T), -one(T), convert(T, NaN), convert(T, Inf), true)
            @test_throws r"^ArgumentError: logmean_heat_step!: dt" logmean_heat_step!(
                T_next, T_init, m_unit, L_unit, bad_dt)
        end
        @test_throws r"^ArgumentError: logmean_heat_step!: gamma" logmean_heat_step!(
            T_next, T_init, m_unit, L_unit, one(T); gamma = one(T))
        @test_throws r"^ArgumentError: logmean_heat_step!: kappa" logmean_heat_step!(
            T_next, T_init, m_unit, L_unit, one(T); kappa = -one(T))
        @test_throws r"^ArgumentError: logmean_heat_step!: maxiter" logmean_heat_step!(
            T_next, T_init, m_unit, L_unit, one(T); maxiter = 0)
        @test_throws r"^ArgumentError: logmean_heat_step!: maxiter" logmean_heat_step!(
            T_next, T_init, m_unit, L_unit, one(T); maxiter = true)
        mu_bad = copy(mu_het)
        mu_bad[1] = zero(T)
        @test_throws r"^ArgumentError: logmean_heat_step!: mu" logmean_heat_step!(
            T_next, T_init, m_unit, L_unit, one(T); mu = mu_bad)
        L_asym = copy(L_unit)
        L_asym[1, 1] += one(T)
        L_asym[1, 2] -= one(T)
        @test_throws r"^ArgumentError: logmean_heat_step!: L must be symmetric" logmean_heat_step!(
            T_next, T_init, m_unit, L_asym, one(T))
        L_pos_off = copy(L_unit)
        L_pos_off[1, 1] -= convert(T, 2)
        L_pos_off[2, 2] -= convert(T, 2)
        L_pos_off[1, 2] = one(T)
        L_pos_off[2, 1] = one(T)
        @test_throws r"^ArgumentError: logmean_heat_step!: L must have non-positive off-diagonal" logmean_heat_step!(
            T_next, T_init, m_unit, L_pos_off, one(T))
        L_bad_row = copy(L_unit)
        L_bad_row[1, 1] += one(T)
        @test_throws r"^ArgumentError: logmean_heat_step!: L must have zero row sums" logmean_heat_step!(
            T_next, T_init, m_unit, L_bad_row, one(T))
        @test_throws r"^DimensionMismatch: logmean_heat_step!: T_next has length" logmean_heat_step!(
            zeros(T, n - 1), T_init, m_unit, L_unit, one(T))
        @test_throws r"^DimensionMismatch: logmean_heat_step!: workspace has length" logmean_heat_step!(
            T_next, T_init, m_unit, L_unit, one(T); workspace = LogMeanHeatWorkspace(n + 1, T))
        @test_throws r"^ArgumentError: logmean_heat_step!: .* 1-based indexing" logmean_heat_step!(
            _MT4OffsetVec(copy(T_init)), T_init, m_unit, L_unit, one(T))
    end
end

# ---------------------------------------------------------------------------
# 3. dual_mass_heat_step! & entropy-Hessian / boundary-barrier asymmetry (Prop. 7.4)
# ---------------------------------------------------------------------------

@testset "dual_mass_heat_step!: Prop. 7.4 dual solver, laws, ForwardDiff Jacobian, barrier" begin
    for T in (Float64, Float32)
        n = 6
        gamma = convert(T, 5) / convert(T, 3)
        gm1 = gamma - one(T)
        m_prev = convert.(T, [0.4, 1.8, 3.5, 2.2, 0.9, 0.5])
        T_prev = convert.(T, [1.2, 4.5, 18.0, 9.0, 2.5, 1.0])
        mu = convert.(T, [0.8, 1.1, 1.3, 0.9, 1.2, 0.7])
        R_cells = convert.(T, [9.6, 9.8, 10.0, 10.2, 10.4, 10.6])
        L = _mt4_chain_laplacian(T, n; weights = [0.7, 1.2, 1.5, 0.9, 1.1])

        V_cells = T[(R_cells[i]^(convert(T, 2) - convert(T, 2) * gamma)) / gm1 for i in 1:n]
        u_prev = (m_prev .* T_prev) ./ gm1
        st_prev = T[(m_prev[i] / gm1) * log(u_prev[i] / (V_cells[i] * m_prev[i]^gamma))
                    for i in 1:n]
        M0 = dot(mu, m_prev)
        U0 = dot(mu, u_prev)
        S0 = dot(mu, st_prev)

        ws = DualMassHeatWorkspace(n, T)
        m_next = similar(m_prev)
        T_next = similar(T_prev)

        # Test both :fickian (including dense-blob kappa < D * n / (gamma - 1)^2) and :diagonal
        for (cc, D_val, kap_val, dt_val) in (
            (:fickian, 0.4, 0.05, 0.3),
            (:fickian, 0.5, 0.8, 5.0),
            (:diagonal, 0.3, 0.6, 0.5)
        )
            res = dual_mass_heat_step!(
                m_next, T_next, m_prev, T_prev, L, convert(T, dt_val);
                D = convert(T, D_val), kappa = convert(T, kap_val),
                mu = mu, R = R_cells, gamma = gamma,
                cross_coupling = cc, workspace = ws)
            @test eltype(m_next) === T
            @test eltype(T_next) === T
            @test res.converged
            @test res.status == GeometricSolvers.SUCCESS
            @test res.min_m_iterate > zero(T)
            @test res.min_T_iterate > zero(T)
            @test all(m_next .> zero(T))
            @test all(T_next .> zero(T))

            u_next = (m_next .* T_next) ./ gm1
            st_next = T[(m_next[i] / gm1) * log(u_next[i] / (V_cells[i] * m_next[i]^gamma))
                        for i in 1:n]
            M1 = dot(mu, m_next)
            U1 = dot(mu, u_next)
            S1 = dot(mu, st_next)
            tol_cons = T === Float64 ? 1e-12 : convert(T, 2e-4)
            @test abs(M1 - M0) / M0 < tol_cons
            @test abs(U1 - U0) / U0 < tol_cons
            @test S1 > S0
            @test norm(m_next .- m_prev) > convert(T, 1e-4)
            @test norm(T_next .- T_prev) > convert(T, 1e-3)
        end

        # Pure heat limit (D = 0) agrees with logmean_heat_step!
        m_d0 = similar(m_prev)
        T_d0 = similar(T_prev)
        res_d0 = dual_mass_heat_step!(
            m_d0, T_d0, m_prev, T_prev, L, convert(T, 0.4);
            D = zero(T), kappa = convert(T, 0.7), mu = mu, R = R_cells,
            gamma = gamma, cross_coupling = :fickian, workspace = ws)
        @test res_d0.converged
        @test norm(m_d0 .- m_prev) <=
              (T === Float64 ? 1e-12 : convert(T, 1e-5)) * norm(m_prev)
        T_lm = similar(T_prev)
        res_lm = logmean_heat_step!(
            T_lm, T_prev, m_prev, L, convert(T, 0.4);
            mu = mu, gamma = gamma, kappa = convert(T, 0.7))
        @test res_lm.converged
        @test norm(T_d0 .- T_lm) <= (T === Float64 ? 1e-11 : convert(T, 5e-5)) * norm(T_lm)

        # Analytic dual Jacobian vs ForwardDiff to 8 * eps(T) (scaled by opnorm)
        for cc in (:fickian, :diagonal)
            dt_j = convert(T, 0.25)
            D_j = convert(T, 0.35)
            kap_j = convert(T, 0.2)
            y0 = Vector{T}(undef, 2 * n)
            Magnetohydrodynamics._dual_primal_to_vars!(
                y0, m_prev, T_prev, R_cells, gamma)
            # Perturb away from initial point so dg_internal_energy is non-coincident
            rng_j = MersenneTwister(41)
            y_eval = y0 .+
                     convert(T, 0.08) .* T[convert(T, randn(rng_j)) for _ in 1:(2 * n)]
            F_an = Vector{T}(undef, 2 * n)
            J_an = Matrix{T}(undef, 2 * n, 2 * n)
            Magnetohydrodynamics._dual_mh_residual_and_jacobian!(
                F_an, J_an, y_eval, m_prev, st_prev, R_cells, V_cells, mu, L,
                dt_j, D_j, kap_j, gamma, cc, ws)
            J_ad = ForwardDiff.jacobian(
                y -> Magnetohydrodynamics._dual_mh_residual_generic(
                    y, m_prev, st_prev, R_cells, V_cells, mu, L,
                    dt_j, D_j, kap_j, gamma, cc),
                y_eval)
            @test norm(J_an .- J_ad) <= 8 * eps(T) * max(opnorm(J_ad, 2), one(T))
        end

        # Proposition 7.4 (1) & (2): entropy-Hessian concavity & boundary barrier asymmetry
        m_pt = convert(T, 2.0)
        u_pt = convert(T, 5.0)
        V_pt = convert(T, 1.3)
        st_fn(mm, uu) = (mm / gm1) * (log(uu) - log(V_pt) - gamma * log(mm))
        H_ad = ForwardDiff.hessian(v -> -st_fn(v[1], v[2]), T[m_pt, u_pt])
        @test H_ad[1, 1] > zero(T)
        @test H_ad[2, 2] > zero(T)
        @test isapprox(H_ad[1, 1], gamma / (gm1 * m_pt); rtol = 8 * eps(T))
        @test isapprox(H_ad[2, 2], m_pt / (gm1 * u_pt^2); rtol = 8 * eps(T))
        @test isapprox(H_ad[1, 2], -one(T) / (gm1 * u_pt); rtol = 8 * eps(T))
        det_H = H_ad[1, 1] * H_ad[2, 2] - H_ad[1, 2]^2
        @test det_H > zero(T)
        @test isapprox(det_H, one(T) / (gm1 * u_pt^2); rtol = 16 * eps(T))

        # As u -> 0+ at fixed m > 0: stilde -> -Inf
        u_tiny = T === Float64 ? 1e-100 : 1.0f-30
        @test st_fn(m_pt, u_tiny) < (T === Float64 ? -500.0 : -150.0f0)

        # As m -> 0+ at fixed u > 0: stilde -> 0 (finite), d(stilde)/dm = -mu_ch/T -> +Inf
        m_tiny = T === Float64 ? 1e-30 : 1.0f-20
        @test abs(st_fn(m_tiny, u_pt)) < (T === Float64 ? 1e-25 : 1.0f-15)
        dst_dm = ForwardDiff.derivative(mm -> st_fn(mm, u_pt), m_tiny)
        @test dst_dm > convert(T, 100.0)

        # Non-convergent Newton returns failure status without mutating caller's state
        m_snap = fill(convert(T, 7.0), n)
        T_snap = fill(convert(T, 9.0), n)
        m_in_snap = copy(m_prev)
        T_in_snap = copy(T_prev)
        res_fail = dual_mass_heat_step!(
            m_snap, T_snap, m_in_snap, T_in_snap, L, convert(T, 5.0);
            D = convert(T, 0.5), kappa = convert(T, 0.5), mu = mu, R = R_cells,
            maxiter = 1, workspace = ws)
        @test !res_fail.converged
        @test res_fail.status == GeometricSolvers.MAXITERS
        @test m_in_snap == m_prev
        @test T_in_snap == T_prev
        @test all(==(convert(T, 7.0)), m_snap)
        @test all(==(convert(T, 9.0)), T_snap)

        # D = 0, kappa = 0 leaves state unchanged with 0 iterations
        m_z = zeros(T, n)
        T_z = zeros(T, n)
        res_z = dual_mass_heat_step!(
            m_z, T_z, m_prev, T_prev, L, one(T); D = zero(T), kappa = zero(T), workspace = ws)
        @test res_z.converged
        @test res_z.iterations == 0
        @test m_z == m_prev && T_z == T_prev

        # Edge guards
        for bad_val in (zero(T), -one(T), convert(T, NaN), convert(T, Inf))
            m_bad = copy(m_prev)
            m_bad[2] = bad_val
            @test_throws r"^ArgumentError: dual_mass_heat_step!: m_prev" dual_mass_heat_step!(
                m_next, T_next, m_bad, T_prev, L, one(T))
            T_bad = copy(T_prev)
            T_bad[3] = bad_val
            @test_throws r"^ArgumentError: dual_mass_heat_step!: T_prev" dual_mass_heat_step!(
                m_next, T_next, m_prev, T_bad, L, one(T))
        end
        for bad_dt in (zero(T), -one(T), convert(T, NaN), convert(T, Inf), true)
            @test_throws r"^ArgumentError: dual_mass_heat_step!: dt" dual_mass_heat_step!(
                m_next, T_next, m_prev, T_prev, L, bad_dt)
        end
        @test_throws r"^ArgumentError: dual_mass_heat_step!: D" dual_mass_heat_step!(
            m_next, T_next, m_prev, T_prev, L, one(T); D = -one(T))
        @test_throws r"^ArgumentError: dual_mass_heat_step!: kappa" dual_mass_heat_step!(
            m_next, T_next, m_prev, T_prev, L, one(T); kappa = -one(T))
        @test_throws r"^ArgumentError: dual_mass_heat_step!: cross_coupling" dual_mass_heat_step!(
            m_next, T_next, m_prev, T_prev, L, one(T); cross_coupling = :bogus)
        R_bad = copy(R_cells)
        R_bad[1] = zero(T)
        @test_throws r"^ArgumentError: dual_mass_heat_step!: R" dual_mass_heat_step!(
            m_next, T_next, m_prev, T_prev, L, one(T); R = R_bad)
        @test_throws r"^DimensionMismatch: dual_mass_heat_step!: m_next has length" dual_mass_heat_step!(
            zeros(T, n - 1), T_next, m_prev, T_prev, L, one(T))
        @test_throws r"^DimensionMismatch: dual_mass_heat_step!: workspace has length" dual_mass_heat_step!(
            m_next, T_next, m_prev, T_prev, L, one(T);
            workspace = DualMassHeatWorkspace(n + 1, T))
    end
end

# ---------------------------------------------------------------------------
# 4. MetriplecticStrangSplitting (Remark 7.2)
# ---------------------------------------------------------------------------

@testset "MetriplecticStrangSplitting: 2nd-order accuracy, laws, T-parity, MU3 control" begin
    @test MetriplecticStrangSplitting() isa AbstractTimeIntegrator
    @test stages(MetriplecticStrangSplitting()) == 3
    @test_throws r"^ArgumentError: MetriplecticStrangSplitting: cg_maxiter" MetriplecticStrangSplitting(;
        cg_maxiter = 0)
    @test_throws r"^ArgumentError: MetriplecticStrangSplitting: cg_maxiter" MetriplecticStrangSplitting(;
        cg_maxiter = true)

    # Rejects non-MetriplecticMHDPotential model and viscous_substep=true on non-JOREK dissipation
    B_rmhd = BSplineBasis(UniformMesh(4, 0.0 .. 2π), 2, Periodic()) ⊗
             BSplineBasis(UniformMesh(4, 0.0 .. 2π), 2, Periodic())
    m_rmhd = ReducedMHD(FieldSpace(B_rmhd); formulation = :coupled)
    @test_throws r"^ArgumentError: MetriplecticStrangSplitting: requires a MetriplecticMHDPotential" init_integrator(
        m_rmhd, MetriplecticStrangSplitting(), zeros(Float64, state_length(m_rmhd)), 0.05)

    mR_chk, mZ_chk = _mt4_meshes(Float64, 4, 4)
    mod_ons = MetriplecticMHDPotential(
        mR_chk, mZ_chk, 2; dissipation = OnsagerDiffusion(0.01, 0.01))
    @test_throws r"^ArgumentError: MetriplecticStrangSplitting: viscous_substep = true" init_integrator(
        mod_ons, MetriplecticStrangSplitting(; viscous_substep = true),
        _mt4_blob_state(mod_ons), 0.05)

    for T in (Float64, Float32)
        mR, mZ = _mt4_meshes(T, 4, 4)
        abstol = T === Float64 ? 1e-13 : 2.0f-6

        # 4a. Analytic JVP verification of reversible & dissipative split hooks vs ForwardDiff
        diss_all = CompositeDissipation(
            JorekViscosity(convert(T, 0.02); order = 1),
            NewtonianViscosity(convert(T, 0.01), convert(T, 0.005)),
            OnsagerDiffusion(
                convert(T, 0.02), convert(T, 0.01);
                coupling = :type_b, cross_coupling = :fickian))
        mod_all = MetriplecticMHDPotential(mR, mZ, 2; dissipation = diss_all)
        n = state_length(mod_all)
        u_p = _mt4_blob_state(mod_all; phi0 = convert(T, 0.05), vp_amp = convert(T, 0.04))
        rng = MersenneTwister(T === Float64 ? 301 : 302)
        u_n = copy(u_p)
        u_n .+= convert(T, 0.01) .* T[convert(T, randn(rng)) for _ in 1:n]
        v_dir = T[convert(T, randn(rng)) for _ in 1:n]
        dt_j = convert(T, 0.08)

        for (res_fn!, jvp_fn!) in (
            (Magnetohydrodynamics._mt_rev_dg_residual!,
            Magnetohydrodynamics._mt_rev_dg_jvp!),
            (Magnetohydrodynamics._mt_diss_dg_residual!,
            Magnetohydrodynamics._mt_diss_dg_jvp!)
        )
            Jv = zeros(T, n)
            jvp_fn!(Jv, mod_all, u_p, u_n, v_dir, dt_j)
            u_dual = [ForwardDiff.Dual{_MT4DualTag}(u_n[i], v_dir[i]) for i in 1:n]
            F_dual = similar(u_dual)
            res_fn!(F_dual, mod_all, u_p, u_dual, dt_j)
            Jv_ad = T[ForwardDiff.partials(F_dual[i], 1) for i in 1:n]
            @test norm(Jv .- Jv_ad) <= 16 * eps(T) * max(norm(Jv_ad), one(T))
        end

        # 4b. Ideal limit time-reversibility: T ∘ Phi_rev(dt) ∘ T == Phi_rev(dt)^{-1}
        mod_id = MetriplecticMHDPotential(mR, mZ, 2)
        u0_id = _mt4_blob_state(mod_id; phi0 = convert(T, 0.05), vp_amp = convert(T, 0.04))
        dt_id = convert(T, 0.04)
        pc_id = MetriplecticMHDPreconditioner(mod_id)
        ls_id = GMRES(; maxiter = 100, restart = 50, flexible = true,
            preconditioner = pc_id, forcing = EisenstatWalkerChoice2())
        c_id = init_integrator(
            mod_id, MetriplecticStrangSplitting(), u0_id, dt_id;
            linsolve = ls_id, f_abstol = abstol)
        u_tr = copy(u0_id)
        r_fwd = integrate!(u_tr, c_id, 3; dt = dt_id)
        @test r_fwd.converged
        @test norm(u_tr .- u0_id) > convert(T, 1e-4)
        u_rev = time_reversal(mod_id, u_tr)
        reset!(c_id, u_rev)
        r_bwd = integrate!(u_rev, c_id, 3; dt = dt_id)
        @test r_bwd.converged
        u_back = time_reversal(mod_id, u_rev)
        rev_tol = T === Float64 ? 1e-11 : convert(T, 5e-4)
        @test norm(u_back .- u0_id) / norm(u0_id) < rev_tol
        # Must-fail control: omitting T does NOT return to u0
        u_noT = copy(u_tr)
        reset!(c_id, u_noT)
        integrate!(u_noT, c_id, 3; dt = dt_id)
        @test norm(u_noT .- u0_id) / norm(u0_id) > convert(T, 1e-4)

        # 4c. Thermodynamic laws & T-equivariance of dissipative half-steps across dissipation types
        diss_cases = (
            JorekViscosity(convert(T, 0.04)),
            CompositeDissipation(
                JorekViscosity(convert(T, 0.03)),
                NewtonianViscosity(convert(T, 0.01), convert(T, 0.005)),
                OnsagerDiffusion(
                    convert(T, 0.02), convert(T, 0.01);
                    coupling = :type_a, cross_coupling = :diagonal)),
            CompositeDissipation(
                JorekViscosity(convert(T, 0.03)),
                NewtonianViscosity(convert(T, 0.01), convert(T, 0.005)),
                OnsagerDiffusion(
                    convert(T, 0.02), convert(T, 0.01);
                    coupling = :type_b, cross_coupling = :fickian))
        )
        for diss in diss_cases
            mod_d = MetriplecticMHDPotential(mR, mZ, 2; dissipation = diss)
            u0_d = _mt4_blob_state(mod_d; phi0 = convert(T, 0.05), vp_amp = convert(T, 0.04))
            inv0_d = invariants(mod_d, u0_d)
            dt_d = convert(T, 0.05)
            pc_d = MetriplecticMHDPreconditioner(mod_d)
            ls_d = GMRES(; maxiter = 100, restart = 50, flexible = true,
                preconditioner = pc_d, forcing = EisenstatWalkerChoice2())
            c_d = init_integrator(
                mod_d, MetriplecticStrangSplitting(), u0_d, dt_d;
                linsolve = ls_d, f_abstol = abstol)

            # Single Strang step: exact First Law, exact mass, Second Law dS > 0
            u_s = copy(u0_d)
            st_s = step!(u_s, c_d)
            @test st_s.code == GeometricSolvers.SUCCESS
            @test eltype(u_s) === T
            inv1_d = invariants(mod_d, u_s)
            H_tol = T === Float64 ? 1e-12 : convert(T, 5e-5)
            M_tol = T === Float64 ? 1e-13 : convert(T, 5e-5)
            @test abs(inv1_d.energy - inv0_d.energy) / abs(inv0_d.energy) < H_tol
            @test abs(inv1_d.mass - inv0_d.mass) / abs(inv0_d.mass) < M_tol
            @test inv1_d.entropy > inv0_d.entropy
            @test norm(u_s .- u0_d) > convert(T, 1e-4)

            # T-equivariance of dissipative half-step: T ∘ Phi_diss(dt/2) ∘ T == Phi_diss(dt/2)
            u_dh1 = similar(u0_d)
            st_dh1 = Magnetohydrodynamics._strang_diss_halfstep!(
                u_dh1, c_d, u0_d, dt_d * convert(T, 0.5))
            @test st_dh1.code == GeometricSolvers.SUCCESS
            Tu0_d = time_reversal(mod_d, u0_d)
            u_dh2 = similar(u0_d)
            st_dh2 = Magnetohydrodynamics._strang_diss_halfstep!(
                u_dh2, c_d, Tu0_d, dt_d * convert(T, 0.5))
            @test st_dh2.code == GeometricSolvers.SUCCESS
            Tu_dh2 = time_reversal(mod_d, u_dh2)
            eq_tol = T === Float64 ? 1e-11 : convert(T, 5e-4)
            @test norm(Tu_dh2 .- u_dh1) / max(norm(u_dh1), one(T)) < eq_tol
        end

        # 4d. 2nd-order temporal accuracy vs fine-dt DiscreteGradient() reference + Lie-Trotter MU3 control
        diss_conv = CompositeDissipation(
            JorekViscosity(convert(T, 0.04)),
            NewtonianViscosity(convert(T, 0.01), convert(T, 0.005)),
            OnsagerDiffusion(
                convert(T, 0.02), convert(T, 0.01);
                coupling = :type_a, cross_coupling = :fickian))
        mod_conv = MetriplecticMHDPotential(mR, mZ, 2; dissipation = diss_conv)
        u0_c = _mt4_blob_state(mod_conv; phi0 = convert(T, 0.06), vp_amp = convert(T, 0.04))
        T_end = convert(T, 0.08)
        pc_conv = MetriplecticMHDPreconditioner(mod_conv)
        ls_conv = GMRES(; maxiter = 100, restart = 50, flexible = true,
            preconditioner = pc_conv, forcing = EisenstatWalkerChoice2())
        tol_conv = T === Float64 ? 1e-13 : 5.0f-6

        # Fine reference via DiscreteGradient() (same semi-discrete ODE!)
        n_ref = 16
        dt_ref = T_end / convert(T, n_ref)
        c_ref = init_integrator(
            mod_conv, DiscreteGradient(), u0_c, dt_ref;
            linsolve = ls_conv, f_abstol = tol_conv)
        u_ref = copy(u0_c)
        r_ref = integrate!(u_ref, c_ref, n_ref; dt = dt_ref)
        @test r_ref.converged

        # Strang splitting convergence: nsteps = 1, 2, 4
        errs_strang = Float64[]
        for ns in (1, 2, 4)
            dt_s = T_end / convert(T, ns)
            c_s = init_integrator(
                mod_conv, MetriplecticStrangSplitting(), u0_c, dt_s;
                linsolve = ls_conv, f_abstol = tol_conv)
            u_s = copy(u0_c)
            r_s = integrate!(u_s, c_s, ns; dt = dt_s)
            @test r_s.converged
            push!(errs_strang, Float64(norm(u_s .- u_ref) / norm(u_ref)))
        end
        ord1 = log2(errs_strang[1] / errs_strang[2])
        ord2 = log2(errs_strang[2] / errs_strang[3])
        @test ord1 > 1.85
        @test ord2 > 1.85

        # Must-fail control (MU3): Lie-Trotter (Phi_diss(dt) ∘ Phi_rev(dt)) drops order from 2 to 1!
        errs_lt = Float64[]
        for ns in (1, 2, 4)
            dt_s = T_end / convert(T, ns)
            c_s = init_integrator(
                mod_conv, MetriplecticStrangSplitting(), u0_c, dt_s;
                linsolve = ls_conv, f_abstol = tol_conv)
            u_lt = copy(u0_c)
            u_tmp = similar(u0_c)
            for _ in 1:ns
                st1 = Magnetohydrodynamics._strang_rev_step!(u_tmp, c_s, u_lt, dt_s)
                @test st1.code == GeometricSolvers.SUCCESS
                st2 = Magnetohydrodynamics._strang_diss_halfstep!(u_lt, c_s, u_tmp, dt_s)
                @test st2.code == GeometricSolvers.SUCCESS
            end
            push!(errs_lt, Float64(norm(u_lt .- u_ref) / norm(u_ref)))
        end
        ord_lt = log2(errs_lt[2] / errs_lt[3])
        @test 0.85 < ord_lt < 1.25

        # Also test viscous_substep = true mode inside MetriplecticStrangSplitting
        mod_vj = MetriplecticMHDPotential(
            mR, mZ, 2; dissipation = JorekViscosity(convert(T, 0.04)))
        u0_vj = _mt4_blob_state(mod_vj; phi0 = convert(T, 0.06), vp_amp = convert(T, 0.04))
        inv0_vj = invariants(mod_vj, u0_vj)
        pc_vj = MetriplecticMHDPreconditioner(mod_vj)
        ls_vj = GMRES(; maxiter = 100, restart = 50, flexible = true,
            preconditioner = pc_vj, forcing = EisenstatWalkerChoice2())
        c_vj_ref = init_integrator(
            mod_vj, MetriplecticStrangSplitting(; viscous_substep = true, cg_maxiter = 4, rayleigh_ritz = true),
            u0_vj, T_end / convert(T, 16); linsolve = ls_vj, f_abstol = tol_conv)
        u_vj_ref = copy(u0_vj)
        @test integrate!(u_vj_ref, c_vj_ref, 16; dt = T_end / convert(T, 16)).converged

        errs_vj = Float64[]
        for ns in (1, 2, 4)
            dt_s = T_end / convert(T, ns)
            c_vj = init_integrator(
                mod_vj, MetriplecticStrangSplitting(;
                    viscous_substep = true, cg_maxiter = 4, rayleigh_ritz = true),
                u0_vj, dt_s; linsolve = ls_vj, f_abstol = tol_conv)
            u_vj = copy(u0_vj)
            r_vj = integrate!(u_vj, c_vj, ns; dt = dt_s)
            @test r_vj.converged
            inv_vj = invariants(mod_vj, u_vj)
            @test abs(inv_vj.energy - inv0_vj.energy) / abs(inv0_vj.energy) <
                  (T === Float64 ? 1e-12 : convert(T, 5e-5))
            @test abs(inv_vj.mass - inv0_vj.mass) / abs(inv0_vj.mass) <
                  (T === Float64 ? 1e-13 : convert(T, 5e-5))
            @test inv_vj.entropy > inv0_vj.entropy
            push!(errs_vj, Float64(norm(u_vj .- u_vj_ref) / norm(u_vj_ref)))
        end
        @test log2(errs_vj[1] / errs_vj[2]) > 1.85

        # 4d-dir. wall_bc = :dirichlet JVP and 2nd-order convergence vs DiscreteGradient()
        mod_dir = MetriplecticMHDPotential(
            mR, mZ, 2; dissipation = diss_conv, wall_bc = :dirichlet)
        u0_dir = _mt4_blob_state(mod_dir; phi0 = convert(T, 0.05), vp_amp = convert(T, 0.03))
        u_dir_n = copy(u0_dir)
        u_dir_n .+= convert(T, 0.005) .* T[convert(T, randn(rng)) for _ in 1:n]
        for (res_fn!, jvp_fn!) in (
            (Magnetohydrodynamics._mt_rev_dg_residual!,
            Magnetohydrodynamics._mt_rev_dg_jvp!),
            (Magnetohydrodynamics._mt_diss_dg_residual!,
            Magnetohydrodynamics._mt_diss_dg_jvp!)
        )
            Jv_d = zeros(T, n)
            jvp_fn!(Jv_d, mod_dir, u0_dir, u_dir_n, v_dir, dt_j)
            u_dual_d = [ForwardDiff.Dual{_MT4DualTag}(u_dir_n[i], v_dir[i]) for i in 1:n]
            F_dual_d = similar(u_dual_d)
            res_fn!(F_dual_d, mod_dir, u0_dir, u_dual_d, dt_j)
            Jv_ad_d = T[ForwardDiff.partials(F_dual_d[i], 1) for i in 1:n]
            @test norm(Jv_d .- Jv_ad_d) <= 16 * eps(T) * max(norm(Jv_ad_d), one(T))
        end
        pc_dir = MetriplecticMHDPreconditioner(mod_dir)
        ls_dir = GMRES(; maxiter = 100, restart = 50, flexible = true,
            preconditioner = pc_dir, forcing = EisenstatWalkerChoice2())
        c_dir_ref = init_integrator(
            mod_dir, DiscreteGradient(), u0_dir, T_end / convert(T, 16);
            linsolve = ls_dir, f_abstol = tol_conv)
        u_dir_ref = copy(u0_dir)
        @test integrate!(u_dir_ref, c_dir_ref, 16; dt = T_end / convert(T, 16)).converged
        errs_dir = Float64[]
        for ns in (1, 2, 4)
            dt_s = T_end / convert(T, ns)
            c_ds = init_integrator(
                mod_dir, MetriplecticStrangSplitting(), u0_dir, dt_s;
                linsolve = ls_dir, f_abstol = tol_conv)
            u_ds = copy(u0_dir)
            r_ds = integrate!(u_ds, c_ds, ns; dt = dt_s)
            @test r_ds.converged
            push!(errs_dir, Float64(norm(u_ds .- u_dir_ref) / norm(u_dir_ref)))
        end
        @test log2(errs_dir[1] / errs_dir[2]) > 1.85
        @test log2(errs_dir[2] / errs_dir[3]) > 1.85

        # 4e. reset! bit-for-bit reproducibility, JVP accounting, LUFactorization, UMFPACKFactorization & failure leaves u unmutated
        c_rep = init_integrator(
            mod_conv, MetriplecticStrangSplitting(), u0_c, convert(T, 0.04);
            linsolve = ls_conv, f_abstol = tol_conv)
        u_a = copy(u0_c)
        r_a = integrate!(u_a, c_rep, 2)
        @test r_a.converged && r_a.steps == 2 && r_a.total_iterations > 0 &&
              r_a.total_jvp_calls > 0
        reset!(c_rep, u0_c)
        u_b = copy(u0_c)
        r_b = integrate!(u_b, c_rep, 2)
        @test r_b.converged && u_a == u_b

        # Verify total_jvp_calls sums both dissipative half-steps and the reversible step
        reset!(c_rep, u0_c)
        sp_rep = c_rep.params
        @test Magnetohydrodynamics._strang_diss_halfstep!(
            sp_rep.stage_buf, c_rep, u0_c, convert(T, 0.02)).code ==
              GeometricSolvers.SUCCESS
        jvp1 = Int(GeometricSolvers.jvp_calls(sp_rep.diss_solver))
        @test Magnetohydrodynamics._strang_rev_step!(
            sp_rep.mid_buf, c_rep, sp_rep.stage_buf, convert(T, 0.04)).code ==
              GeometricSolvers.SUCCESS
        jvp2 = Int(GeometricSolvers.jvp_calls(c_rep.solver))
        @test Magnetohydrodynamics._strang_diss_halfstep!(
            c_rep.next_buf, c_rep, sp_rep.mid_buf, convert(T, 0.02)).code ==
              GeometricSolvers.SUCCESS
        jvp3 = Int(GeometricSolvers.jvp_calls(sp_rep.diss_solver))
        reset!(c_rep, u0_c)
        u_jvp = copy(u0_c)
        r_jvp = integrate!(u_jvp, c_rep, 1)
        @test r_jvp.converged && r_jvp.total_jvp_calls == jvp1 + jvp2 + jvp3
        # Immediate NONFINITE input must report 0 JVP calls (not stale counts from previous step)
        u_nan_jvp = copy(u0_c)
        u_nan_jvp[1] = convert(T, NaN)
        r_nan_jvp = integrate!(u_nan_jvp, c_rep, 1)
        @test !r_nan_jvp.converged && r_nan_jvp.total_jvp_calls == 0

        # Direct solver agreement (LUFactorization in Float64 & Float32, UMFPACKFactorization in Float64)
        c_lu = init_integrator(
            mod_conv, MetriplecticStrangSplitting(), u0_c, convert(T, 0.04);
            linsolve = LUFactorization(), f_abstol = tol_conv)
        u_lu = copy(u0_c)
        st_lu = step!(u_lu, c_lu)
        @test st_lu.code == GeometricSolvers.SUCCESS
        u_gm = copy(u0_c)
        reset!(c_rep, u0_c)
        step!(u_gm, c_rep)
        @test norm(u_lu .- u_gm) / norm(u_gm) < (T === Float64 ? 1e-11 : convert(T, 5e-4))

        if T === Float64
            c_umf = init_integrator(
                mod_conv, MetriplecticStrangSplitting(), u0_c, convert(T, 0.04);
                linsolve = UMFPACKFactorization(), f_abstol = 1e-13)
            u_umf = copy(u0_c)
            st_umf = step!(u_umf, c_umf)
            @test st_umf.code == GeometricSolvers.SUCCESS
            @test norm(u_umf .- u_lu) / norm(u_lu) < 1e-11
        end

        # Non-convergent Newton (max_iterations = 1 at large dt) leaves u unmutated
        c_nc = init_integrator(
            mod_conv, MetriplecticStrangSplitting(), u0_c, convert(T, 2.0);
            linsolve = ls_conv, f_abstol = T === Float64 ? 1e-15 : 1.0f-7, max_iterations = 1)
        u_nc = copy(u0_c)
        st_nc = step!(u_nc, c_nc)
        @test st_nc.code != GeometricSolvers.SUCCESS
        @test u_nc == u0_c
        @test_throws r"^step!: .* failed" step!(
            u_nc, c_nc; throw_on_failure = true)
        @test u_nc == u0_c

        # Non-finite input state returns NONFINITE immediately (0 iterations) without mutating u
        u_nf = copy(u0_c)
        u_nf[1] = convert(T, NaN)
        u_nf_snap = copy(u_nf)
        st_nf = step!(u_nf, c_rep)
        @test st_nf.code == GeometricSolvers.NONFINITE
        @test st_nf.iterations == 0
        @test isnan(u_nf[1]) && u_nf[2:end] == u_nf_snap[2:end]
        # Also on viscous_substep = true mode: returns NONFINITE rather than throwing
        c_vj_nf = init_integrator(
            mod_vj,
            MetriplecticStrangSplitting(;
                viscous_substep = true, cg_maxiter = 4, rayleigh_ritz = true),
            u0_vj, convert(T, 0.04); linsolve = ls_vj, f_abstol = tol_conv)
        u_vj_nf = copy(u0_vj)
        u_vj_nf[1] = convert(T, NaN)
        st_vj_nf = step!(u_vj_nf, c_vj_nf)
        @test st_vj_nf.code == GeometricSolvers.NONFINITE
        @test st_vj_nf.iterations == 0
    end
end

# ---------------------------------------------------------------------------
# 5. Zero-allocation warm substeps on matching buffers (Float64 & Float32)
# ---------------------------------------------------------------------------

@testset "Zero-allocation warm substeps (Float64 & Float32)" begin
    if Base.JLOptions().check_bounds != 1
        # Control: allocation helper sees an allocation
        @test _mt4_alloc1(collect, 1:8) > 0

        for T in (Float64, Float32)
            mR, mZ = _mt4_meshes(T, 4, 4)
            dt = convert(T, 0.05)

            # 1. viscous_substep!
            mod_v = MetriplecticMHDPotential(
                mR, mZ, 2; dissipation = JorekViscosity(convert(T, 0.08)))
            u0_v = _mt4_blob_state(mod_v; phi0 = convert(T, 0.06))
            u1_v = similar(u0_v)
            f_visc = (un, m, up, d) -> viscous_substep!(
                un, m, up, d; cg_maxiter = 4, rayleigh_ritz = true)
            @test _mt4_alloc4(f_visc, u1_v, mod_v, u0_v, dt) == 0

            # 2. logmean_heat_step! with LogMeanHeatWorkspace
            n = 8
            m_u = ones(T, n)
            L_u = _mt4_chain_laplacian(T, n)
            T_in = convert.(T, [1.0, 1.0, 1.0, 100.0, 100.0, 1.0, 1.0, 1.0])
            T_out = similar(T_in)
            ws_lm = LogMeanHeatWorkspace(n, T)
            f_lm = (tn, tp, mv, Lm, d, w) -> logmean_heat_step!(
                tn, tp, mv, Lm, d; workspace = w)
            @test _mt4_alloc6(f_lm, T_out, T_in, m_u, L_u, one(T), ws_lm) == 0

            # 3. dual_mass_heat_step! with DualMassHeatWorkspace
            n6 = 6
            m_p = convert.(T, [0.5, 1.5, 2.5, 2.0, 1.1, 0.7])
            T_p = convert.(T, [1.0, 3.0, 8.0, 5.0, 2.0, 1.2])
            L6 = _mt4_chain_laplacian(T, n6)
            m_o = similar(m_p)
            T_o = similar(T_p)
            ws_dm = DualMassHeatWorkspace(n6, T)
            f_dm = (mo, to, mp, tp, Lm, w) -> dual_mass_heat_step!(
                mo, to, mp, tp, Lm, convert(T, 0.2);
                D = convert(T, 0.3), kappa = convert(T, 0.4), workspace = w)
            @test _mt4_alloc6(f_dm, m_o, T_o, m_p, T_p, L6, ws_dm) == 0

            # 4. MetriplecticStrangSplitting warm step! (both DG diss and viscous_substep = true)
            abstol = T === Float64 ? 1e-13 : 2.0f-6
            pc_v = MetriplecticMHDPreconditioner(mod_v)
            ls_v = GMRES(; maxiter = 100, restart = 50, flexible = true,
                preconditioner = pc_v, forcing = EisenstatWalkerChoice2())
            for use_vs in (false, true)
                meth = MetriplecticStrangSplitting(;
                    viscous_substep = use_vs, cg_maxiter = 4, rayleigh_ritz = true)
                cache_s = init_integrator(
                    mod_v, meth, u0_v, dt; linsolve = ls_v, f_abstol = abstol)
                u_s = copy(u0_v)
                @test _mt4_alloc2(step!, u_s, cache_s) == 0
            end
        end
    end
end
