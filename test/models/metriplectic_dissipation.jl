using ForwardDiff
using GeometricBase
using GeometricSolvers
using LinearAlgebra
using Magnetohydrodynamics
using Random
using SimpleSplines
using SparseArrays
using Test

include("../helpers/allocations.jl")

@noinline function _mt2_step_alloc_failed(code)
    error("step! failed during allocation check: $code")
end

@inline function _mt2_checked_step!(u, cache)
    res = step!(u, cache)
    res.code === GeometricSolvers.SUCCESS || _mt2_step_alloc_failed(res.code)
    return nothing
end

function _mt2_meshes(::Type{T}, nR::Int, nZ::Int; graded::Bool = false) where {T}
    domR = convert(T, 9.5) .. convert(T, 10.5)
    domZ = convert(T, -0.5) .. convert(T, 0.5)
    if graded
        return GradedMesh(nR, domR), GradedMesh(nZ, domZ)
    else
        return UniformMesh(nR, domR), UniformMesh(nZ, domZ)
    end
end

function _mt2_blobs(::Type{T}) where {T}
    return ((convert(T, 9.85), convert(T, 0.05), convert(T, 0.18),
        convert(T, 0.7), convert(T, 3.0)),)
end

function _mt2_nontrivial_state(model::MetriplecticMHDPotential{T}; seed::Int = 17) where {T}
    u = blob_metriplectic_mhd(
        model; blobs = _mt2_blobs(T), phi0 = convert(T, 0.04))
    rng = MersenneTwister(seed)
    lay = layout(model)
    vp = field_view(u, lay, :varpi)
    for idx in eachindex(vp)
        vp[idx] += convert(T, 0.15 * randn(rng))
    end
    project_constraints!(u, model)
    return u
end

function _mt2_random_dir(::Type{T}, n::Int, seed::Int) where {T}
    rng = MersenneTwister(seed)
    return T[convert(T, randn(rng)) for _ in 1:n]
end

# Smooth C^2 quintic taper on Dirichlet B-spline coefficients: 0 at boundary, 1 in interior.
function _mt2_coeff_taper(k::Int, n::Int, pad::Int)
    if k <= pad
        t = k / (pad + 1)
        return t^3 * (10.0 - 15.0 * t + 6.0 * t^2)
    elseif k > n - pad
        t = (n - k + 1) / (pad + 1)
        return t^3 * (10.0 - 15.0 * t + 6.0 * t^2)
    else
        return 1.0
    end
end

# Construct Phi in V^0_0 equal to -c_tr * log(R / R0) on the interior plateau (away from the
# tapered boundary layer), avoiding L2-projection Gibbs oscillations from interior kinks.
function _mt2_uniform_vertical_phi(
        model::MetriplecticMHDPotential{T}, c_tr::Float64; pad::Int = 5
) where {T}
    fs_f = model.space.dynamical.m
    fs_d = model.space.algebraic.phi
    R_q = model.R_q
    Z_q = model.Z_q
    R0 = Float64(model.R0)
    fq = Matrix{T}(undef, length(R_q), length(Z_q))
    for j in eachindex(Z_q), i in eachindex(R_q)

        fq[i, j] = convert(T, -c_tr * log(Float64(R_q[i]) / R0)) * fs_f.W_weighted[i, j]
    end
    phi_free = Matrix{T}(undef, size(fs_f)...)
    SimpleSplines.mass_solve!(
        phi_free, model.M_free_mu, fs_f.X0 * fq * fs_f.Y0T, model.work.work_free)
    nRd, nZd = size(fs_d)
    phi_dir = Matrix{T}(undef, nRd, nZd)
    for j in 1:nZd, i in 1:nRd

        w_ij = convert(T, _mt2_coeff_taper(i, nRd, pad) * _mt2_coeff_taper(j, nZd, pad))
        phi_dir[i, j] = phi_free[i + 1, j + 1] * w_ij
    end
    return phi_dir
end

# Project a smooth function f(R, Z) onto the model's Dirichlet space b_dir via L2(Omega, mu).
function _mt2_project_dirichlet(model::MetriplecticMHDPotential{T}, f) where {T}
    fs_d = model.space.algebraic.phi
    R_q = model.R_q
    Z_q = model.Z_q
    Q_R, Q_Z = length(R_q), length(Z_q)
    fq = Matrix{T}(undef, Q_R, Q_Z)
    for j in 1:Q_Z, i in 1:Q_R

        fq[i, j] = convert(T, f(Float64(R_q[i]), Float64(Z_q[j]))) * fs_d.W_weighted[i, j]
    end
    rhs = fs_d.X0 * fq * fs_d.Y0T
    out = Matrix{T}(undef, size(fs_d)...)
    SimpleSplines.mass_solve!(out, model.M_dir_mu, rhs, model.work.work_dir)
    return out
end

# Compute semi-discrete dissipative residual difference r_diss = r(dissipative) - r(ideal)
# together with exact First Law rate, Second Law rate, mass rate, and T-even parity defect.
function _mt2_semi_discrete_diagnostics(
        @nospecialize(model),
        @nospecialize(model_ideal),
        u::Vector{T}
) where {T}
    n = state_length(model)
    lay = layout(model)
    r_tot = Vector{T}(undef, n)
    r_id = Vector{T}(undef, n)
    residual!(r_tot, model, u)
    residual!(r_id, model_ideal, u)
    r_diss = r_tot .- r_id

    rm_d = field_view(r_diss, lay, :m)
    rs_d = field_view(r_diss, lay, :stilde)
    rv_d = field_view(r_diss, lay, :varpi)

    m_v = field_view(u, lay, :m)
    st_v = field_view(u, lay, :stilde)
    phi_v = field_view(u, lay, :phi)
    Magnetohydrodynamics._mt_compute_functional_derivs!(model, m_v, st_v, phi_v, model.work)
    H_m_hat = copy(model.work.H_m_hat)
    T_hat = copy(model.work.T_hat)

    term_vp = convert(T, dot(phi_v, rv_d))
    term_m = convert(T, dot(H_m_hat, rm_d))
    term_st = convert(T, dot(T_hat, rs_d))
    dH = term_vp + term_m + term_st
    H_scale = max(abs(term_vp) + abs(term_m) + abs(term_st), one(T))

    # M_h = 1' * M_free_mu * m => dM/dt = 1' * r_m_diss; S_h = 1' * M_free_mu * stilde => dS/dt = 1' * r_st_diss
    dM = sum(rm_d)
    M_scale = max(sum(abs, rm_d), one(T))
    dS = sum(rs_d)

    # Onsager-Casimir T-even parity: T_* X_diss(z) = +X_diss(T z) on dynamical components
    u_rev = time_reversal(model, u)
    r_tot_rev = Vector{T}(undef, n)
    r_id_rev = Vector{T}(undef, n)
    residual!(r_tot_rev, model, u_rev)
    residual!(r_id_rev, model_ideal, u_rev)
    r_diss_rev = r_tot_rev .- r_id_rev
    Tr_diss = time_reversal(model, r_diss)
    n_dyn = length(rm_d) + length(rs_d) + length(rv_d)
    tp_err = norm(view(Tr_diss, 1:n_dyn) .- view(r_diss_rev, 1:n_dyn))
    tp_scale = max(norm(view(r_diss, 1:n_dyn)), norm(view(r_diss_rev, 1:n_dyn)), one(T))

    return (;
        r_diss, dH, H_scale, dM, M_scale, dS,
        dK = term_vp, dU_m = term_m, dU_st = term_st,
        tp_rel = convert(T, tp_err / tp_scale)
    )
end

# ForwardDiff directional derivative helper for residual! and dg_residual!.
function _mt2_fd_jvp(
        @nospecialize(model), u::Vector{T}, v::Vector{T}
) where {T}
    return ForwardDiff.derivative(zero(T)) do eps_val
        u_dual = u .+ eps_val .* v
        r_dual = Vector{eltype(u_dual)}(undef, length(u))
        residual!(r_dual, model, u_dual)
        return r_dual
    end
end

function _mt2_fd_dg_jvp(
        @nospecialize(model),
        u_prev::Vector{T}, u_next::Vector{T}, v::Vector{T}, dt::T
) where {T}
    return ForwardDiff.derivative(zero(T)) do eps_val
        u_dual = u_next .+ eps_val .* v
        F_dual = Vector{eltype(u_dual)}(undef, length(u_next))
        Magnetohydrodynamics.dg_residual!(F_dual, model, u_prev, u_dual, dt)
        return F_dual
    end
end

@noinline function _mt2_check_fd_case(
        @nospecialize(mod), ci::Int, ::Type{T}, dt::T, tol_ad::T
) where {T}
    n = state_length(mod)
    u1 = _mt2_nontrivial_state(mod; seed = 80 + ci)
    u2 = _mt2_nontrivial_state(mod; seed = 120 + ci)
    # Shift u2 slightly from u1 so m1 != m2, st1 != st2, phi1 != phi2
    lay = layout(mod)
    field_view(u2, lay, :m) .*= convert(T, 1.07)
    field_view(u2, lay, :stilde) .+= convert(T, 0.25)
    field_view(u2, lay, :varpi) .*= convert(T, 0.85)
    project_constraints!(u2, mod)
    v = _mt2_random_dir(T, n, 200 + ci)

    jv = zeros(T, n)
    jvp!(jv, mod, u1, v)
    jv_ad = _mt2_fd_jvp(mod, u1, v)
    @test norm(jv .- jv_ad) <= tol_ad * max(norm(jv_ad), one(T))

    dgj = zeros(T, n)
    Magnetohydrodynamics.dg_jvp!(dgj, mod, u1, u2, v, dt)
    dgj_ad = _mt2_fd_dg_jvp(mod, u1, u2, v, dt)
    @test norm(dgj .- dgj_ad) <= tol_ad * max(norm(dgj_ad), one(T))
    return nothing
end

@noinline function _mt2_check_fd_p_case(
        @nospecialize(mod_p), @nospecialize(diss),
        p_deg::Int, ci::Int, ::Type{T}, dt::T, tol_ad::T
) where {T}
    n_p = state_length(mod_p)
    u1_p = _mt2_nontrivial_state(mod_p; seed = 300 + 10 * p_deg + ci)
    u2_p = _mt2_nontrivial_state(mod_p; seed = 350 + 10 * p_deg + ci)
    lay_p = layout(mod_p)
    field_view(u2_p, lay_p, :m) .*= convert(T, 1.05)
    field_view(u2_p, lay_p, :stilde) .+= convert(T, 0.2)
    field_view(u2_p, lay_p, :varpi) .*= convert(T, 0.9)
    project_constraints!(u2_p, mod_p)
    v_p = _mt2_random_dir(T, n_p, 400 + 10 * p_deg + ci)
    jv_p = zeros(T, n_p)
    jvp!(jv_p, mod_p, u1_p, v_p)
    jv_p_ad = _mt2_fd_jvp(mod_p, u1_p, v_p)
    scale_jvp = if p_deg >= 3 && diss isa OnsagerDiffusion
        J_p = Matrix{T}(undef, n_p, n_p)
        e_k = zeros(T, n_p)
        for k in 1:n_p
            e_k[k] = one(T)
            J_p[:, k] .= _mt2_fd_jvp(mod_p, u1_p, e_k)
            e_k[k] = zero(T)
        end
        opnorm(J_p) * norm(v_p)
    else
        max(norm(jv_p_ad), one(T))
    end
    @test norm(jv_p .- jv_p_ad) <= tol_ad * scale_jvp
    dgj_p = zeros(T, n_p)
    Magnetohydrodynamics.dg_jvp!(dgj_p, mod_p, u1_p, u2_p, v_p, dt)
    dgj_p_ad = _mt2_fd_dg_jvp(mod_p, u1_p, u2_p, v_p, dt)
    scale_dgj = if p_deg >= 3 && diss isa OnsagerDiffusion
        J_dg = Matrix{T}(undef, n_p, n_p)
        e_k = zeros(T, n_p)
        for k in 1:n_p
            e_k[k] = one(T)
            J_dg[:, k] .= _mt2_fd_dg_jvp(mod_p, u1_p, u2_p, e_k, dt)
            e_k[k] = zero(T)
        end
        opnorm(J_dg) * norm(v_p)
    else
        max(norm(dgj_p_ad), one(T))
    end
    @test norm(dgj_p .- dgj_p_ad) <= tol_ad * scale_dgj
    return nothing
end

@noinline function _mt2_check_nonpos_case(@nospecialize(mod_np), ::Type{T}) where {T}
    u_base = _mt2_nontrivial_state(mod_np; seed = 91)
    lay_np = layout(mod_np)

    # Case 1: m <= 0 at a DOF
    u_bad_m = copy(u_base)
    field_view(u_bad_m, lay_np, :m) .= -convert(T, 0.5)
    r_bad = zeros(T, state_length(mod_np))
    residual!(r_bad, mod_np, u_bad_m)
    @test any(isnan, r_bad)
    F_bad = zeros(T, state_length(mod_np))
    Magnetohydrodynamics.dg_residual!(
        F_bad, mod_np, u_base, u_bad_m, convert(T, 0.01))
    @test any(isnan, F_bad)

    # Case 2: direct non-positive T_hat passed into dissipation kernels (e.g. spline overshoot T_h <= 0)
    r_m_t = zeros(T, size(mod_np.space.dynamical.m)...)
    r_st_t = zeros(T, size(mod_np.space.dynamical.stilde)...)
    r_vp_t = zeros(T, size(mod_np.space.algebraic.phi)...)
    T_neg = fill(-one(T), size(mod_np.space.dynamical.stilde)...)
    H_ones = ones(T, size(mod_np.space.dynamical.m)...)
    Magnetohydrodynamics._add_metriplectic_residual!(
        r_m_t, r_st_t, r_vp_t, mod_np, mod_np.dissipation, mod_np.diss_work,
        field_view(u_base, lay_np, :m), field_view(u_base, lay_np, :stilde),
        field_view(u_base, lay_np, :varpi), field_view(u_base, lay_np, :phi),
        H_ones, T_neg, mod_np.work, T)
    @test any(isnan, r_st_t)

    # Case 3: solver step! with negative density u0 returns NONFINITE
    cache_np = init_integrator(
        mod_np, DiscreteGradient(), u_base, convert(T, 0.01);
        linsolve = GeometricSolvers.LUFactorization())
    copyto!(cache_np.u, u_bad_m)
    u_out = copy(u_bad_m)
    res_np = step!(u_out, cache_np)
    @test res_np.code == GeometricSolvers.NONFINITE
    return nothing
end

@noinline function _mt2_check_pc_visc(
        @nospecialize(mod), @nospecialize(diss), graded::Bool, ::Type{T}
) where {T}
    pc = MetriplecticMHDPreconditioner(mod)
    @test pc.visc_data !== nothing
    @test eltype(pc) === T

    u0 = _mt2_nontrivial_state(mod; seed = 131)
    n = state_length(mod)
    c_val = convert(T, 0.05)
    r = _mt2_random_dir(T, n, 132)
    z = zeros(T, n)

    # Guard: unrefreshed throws
    @test_throws r"^ArgumentError: apply_preconditioner!: preconditioner has not been refreshed" GeometricSolvers.apply_preconditioner!(
        z, pc, r)

    GeometricSolvers.refresh!(pc, u0, c_val)
    GeometricSolvers.apply_preconditioner!(z, pc, r)
    @test all(isfinite, z)
    @test eltype(z) === T

    # Guard: aliasing throws
    @test_throws r"^ArgumentError: apply_preconditioner!: z must not alias r" GeometricSolvers.apply_preconditioner!(
        z, pc, z)

    # Verify exact back-substitution: M_dir_mu * z_vp + c * B_eta * z_phi == r_vp!
    lay = layout(mod)
    z_vp = field_view(z, lay, :varpi)
    z_p = field_view(z, lay, :phi)
    r_vp = field_view(r, lay, :varpi)
    M_zvp = Matrix{T}(undef, size(z_vp)...)
    Magnetohydrodynamics._apply_mass!(
        M_zvp, mod.work.tmp_d, mod.M_R_dir_mu, mod.M_Z_dir_T, z_vp)
    B_zp = zeros(T, size(z_p)...)
    Magnetohydrodynamics._mt_apply_viscous_schur_B!(
        B_zp, pc.visc_data, mod.M_R_dir_mu, mod.M_Z_dir_T, z_p, c_val)
    lhs_vp = M_zvp .+ B_zp
    scale_vp = norm(M_zvp) + norm(B_zp) + norm(r_vp) + one(T)
    @test norm(lhs_vp .- r_vp) <= convert(T, 64) * eps(T) * scale_vp

    # SubArray view matches Vector bit-for-bit
    V_mat = hcat(r, r)
    z_sub = zeros(T, n)
    GeometricSolvers.apply_preconditioner!(z_sub, pc, @view V_mat[:, 2])
    @test z_sub == z

    # Verify R0^(4*(k-1)) * mu^(2*(k-1)) hyperviscosity scaling in spectral Schur inverse (order = 2, 3)
    if !graded && diss isa JorekViscosity && diss.order in (2, 3)
        u_bg = blob_metriplectic_mhd(mod; blobs = (), phi0 = zero(T))
        GeometricSolvers.refresh!(pc, u_bg, c_val)
        z_bg = zeros(T, n)
        GeometricSolvers.apply_preconditioner!(z_bg, pc, r)
        r_p = field_view(r, lay, :phi)
        z_p_bg = field_view(z_bg, lay, :phi)
        rhs_p = r_vp .- r_p ./ c_val
        S_zp = zeros(T, size(z_p_bg)...)
        Magnetohydrodynamics._mt_apply_S_m!(
            S_zp, mod, field_view(u_bg, lay, :m), z_p_bg, mod.work;
            add = false)
        B_zp_bg = zeros(T, size(z_p_bg)...)
        Magnetohydrodynamics._mt_apply_viscous_schur_B!(
            B_zp_bg, pc.visc_data, mod.M_R_dir_mu, mod.M_Z_dir_T,
            z_p_bg, c_val)
        @test norm((S_zp .+ B_zp_bg) .- rhs_p) < norm(rhs_p)
    end
    return nothing
end

@noinline function _mt2_check_allocs(
        @nospecialize(mod_a), ::Type{T}; expect_step_success::Bool = true) where {T}
    n_a = state_length(mod_a)
    u_a = _mt2_nontrivial_state(mod_a; seed = 151)
    u_a2 = copy(u_a)
    v_a = _mt2_random_dir(T, n_a, 152)
    out_a = zeros(T, n_a)
    dt_a = convert(T, 0.01)

    @test min_allocated(mass_apply!, out_a, mod_a, u_a) == 0
    @test min_allocated(residual!, out_a, mod_a, u_a) == 0
    @test min_allocated(jvp!, out_a, mod_a, u_a, v_a) == 0
    @test min_allocated(
        Magnetohydrodynamics.dg_residual!, out_a, mod_a, u_a, u_a2, dt_a) ==
          0
    @test min_allocated(
        Magnetohydrodynamics.dg_jvp!, out_a, mod_a, u_a, u_a2, v_a, dt_a) ==
          0
    @test min_allocated(time_reversal!, out_a, mod_a, u_a) == 0

    pc_a = MetriplecticMHDPreconditioner(mod_a)
    GeometricSolvers.refresh!(pc_a, u_a, convert(T, 0.005))
    @test min_allocated(
        GeometricSolvers.apply_preconditioner!, out_a, pc_a, v_a) == 0
    V_a = hcat(v_a, v_a)
    v_sub = @view V_a[:, 2]
    @test min_allocated(
        GeometricSolvers.apply_preconditioner!, out_a, pc_a, v_sub) == 0

    # Warm step! allocates 0 bytes
    ls_a = GeometricSolvers.GMRES(;
        maxiter = 100, restart = 50, flexible = true,
        preconditioner = pc_a,
        forcing = GeometricSolvers.EisenstatWalkerChoice2())
    cache_a = init_integrator(
        mod_a, DiscreteGradient(), u_a, dt_a;
        linsolve = ls_a,
        f_abstol = T === Float64 ? 1e-12 : 5.0f-6,
        f_reltol = T === Float64 ? 1e-12 : 5.0f-6)
    u_step = copy(u_a)
    if expect_step_success
        @test min_allocated(_mt2_checked_step!, u_step, cache_a) == 0
    else
        # K121: JorekViscosity(1e-6; order = 2) returns NONFINITE on this fixture.
        @test min_allocated(step!, u_step, cache_a) == 0
    end
    return nothing
end

@testset "Metriplectic Dissipation Operators" begin
    @testset "Constructors, guards, equality, and zero-parameter short-circuit" begin
        for T in (Float64, Float32)
            # JorekViscosity valid constructors, eltype, ==, hash
            jv1 = JorekViscosity(convert(T, 0.02))
            @test jv1 isa JorekViscosity{T}
            @test jv1 isa AbstractMetriplecticDissipation
            @test eltype(jv1) === T
            @test eltype(typeof(jv1)) === T
            @test jv1.eta === convert(T, 0.02)
            @test jv1.order == 1
            jv2 = JorekViscosity(convert(T, 0.02); order = 2)
            @test jv2.order == 2
            jv3 = JorekViscosity{T}(; eta = convert(T, 0.02), order = 2)
            @test jv2 == jv3
            @test hash(jv2) == hash(jv3)
            @test jv1 != jv2
            jv_neg0 = JorekViscosity(-zero(T))
            @test jv_neg0.eta === zero(T) && !signbit(jv_neg0.eta)
            @test JorekViscosity(; eta = 0.0, order = 1) == JorekViscosity(0.0)

            # JorekViscosity guards
            @test_throws r"^ArgumentError: JorekViscosity: eta must be a finite Real >= 0" JorekViscosity(convert(
                T, -1e-3))
            @test_throws r"^ArgumentError: JorekViscosity: eta must be a finite Real >= 0" JorekViscosity(convert(
                T, NaN))
            @test_throws r"^ArgumentError: JorekViscosity: eta must be a finite Real >= 0" JorekViscosity(convert(
                T, Inf))
            @test_throws r"^ArgumentError: JorekViscosity: eta must be a finite Real >= 0" JorekViscosity(convert(
                T, -Inf))
            @test_throws r"^ArgumentError: JorekViscosity: eta must be a finite Real >= 0" JorekViscosity(true)
            @test_throws r"^ArgumentError: JorekViscosity: eta must be a finite Real >= 0" JorekViscosity(false)
            @test_throws r"^ArgumentError: JorekViscosity: order must be an Integer >= 1" JorekViscosity(
                convert(T, 0.01); order = 0)
            @test_throws r"^ArgumentError: JorekViscosity: order must be an Integer >= 1" JorekViscosity(
                convert(T, 0.01); order = -1)
            @test_throws r"^ArgumentError: JorekViscosity: order must be an Integer >= 1" JorekViscosity(
                convert(T, 0.01); order = true)
            @test_throws r"^ArgumentError: JorekViscosity: order must be an Integer >= 1" JorekViscosity(
                convert(T, 0.01); order = 1.5)
            @test_throws r"^ArgumentError: JorekViscosity: eta must be a finite Real >= 0" JorekViscosity{
                T}(convert(T, -0.5))
            @test_throws r"^ArgumentError: JorekViscosity: type parameter T must be a concrete AbstractFloat" JorekViscosity{AbstractFloat}(0.01)

            # NewtonianViscosity valid constructors, eltype, ==, hash
            nv1 = NewtonianViscosity(convert(T, 0.03), convert(T, 0.015))
            @test nv1 isa NewtonianViscosity{T}
            @test nv1 isa AbstractMetriplecticDissipation
            @test eltype(nv1) === T
            @test eltype(typeof(nv1)) === T
            @test nv1.eta === convert(T, 0.03)
            @test nv1.zeta_b === convert(T, 0.015)
            nv2 = NewtonianViscosity{T}(; eta = convert(T, 0.03), zeta_b = convert(T, 0.015))
            @test nv1 == nv2
            @test hash(nv1) == hash(nv2)
            @test NewtonianViscosity(-zero(T), -zero(T)).eta === zero(T)
            @test NewtonianViscosity(; eta = 0.0, zeta_b = 0.0) ==
                  NewtonianViscosity(0.0, 0.0)

            # NewtonianViscosity guards
            @test_throws r"^ArgumentError: NewtonianViscosity: eta must be a finite Real >= 0" NewtonianViscosity(
                convert(T, -0.01), zero(T))
            @test_throws r"^ArgumentError: NewtonianViscosity: zeta_b must be a finite Real >= 0" NewtonianViscosity(
                zero(T), convert(T, -0.01))
            @test_throws r"^ArgumentError: NewtonianViscosity: eta must be a finite Real >= 0" NewtonianViscosity(
                convert(T, NaN), zero(T))
            @test_throws r"^ArgumentError: NewtonianViscosity: zeta_b must be a finite Real >= 0" NewtonianViscosity(
                zero(T), convert(T, Inf))
            @test_throws r"^ArgumentError: NewtonianViscosity: eta must be a finite Real >= 0" NewtonianViscosity(
                true, zero(T))
            @test_throws r"^ArgumentError: NewtonianViscosity: zeta_b must be a finite Real >= 0" NewtonianViscosity(
                zero(T), false)
            @test_throws r"^ArgumentError: NewtonianViscosity: eta must be a finite Real >= 0" NewtonianViscosity{
                T}(convert(T, -0.5), zero(T))
            @test_throws r"^ArgumentError: NewtonianViscosity: zeta_b must be a finite Real >= 0" NewtonianViscosity{
                T}(zero(T), convert(T, -0.5))
            @test_throws r"^ArgumentError: NewtonianViscosity: type parameter T must be a concrete AbstractFloat" NewtonianViscosity{AbstractFloat}(
                0.01, 0.01)

            # OnsagerDiffusion valid constructors, eltype, ==, hash
            od1 = OnsagerDiffusion(convert(T, 0.05), convert(T, 0.02))
            @test od1 isa OnsagerDiffusion{T}
            @test od1 isa AbstractMetriplecticDissipation
            @test eltype(od1) === T
            @test eltype(typeof(od1)) === T
            @test od1.D === convert(T, 0.05)
            @test od1.kappa === convert(T, 0.02)
            @test od1.coupling === :type_a
            @test od1.cross_coupling === :fickian
            od2 = OnsagerDiffusion{T}(
                convert(T, 0.05), convert(T, 0.02);
                coupling = :type_b, cross_coupling = :diagonal)
            @test od2.coupling === :type_b
            @test od2.cross_coupling === :diagonal
            @test od1 != od2
            od3 = OnsagerDiffusion{T}(;
                D = convert(T, 0.05), kappa = convert(T, 0.02),
                coupling = :type_b, cross_coupling = :diagonal)
            @test od2 == od3
            @test hash(od2) == hash(od3)
            @test OnsagerDiffusion(; D = 0.0, kappa = 0.0) == OnsagerDiffusion(0.0, 0.0)

            # OnsagerDiffusion guards
            @test_throws r"^ArgumentError: OnsagerDiffusion: D must be a finite Real >= 0" OnsagerDiffusion(
                convert(T, -0.1), zero(T))
            @test_throws r"^ArgumentError: OnsagerDiffusion: kappa must be a finite Real >= 0" OnsagerDiffusion(
                zero(T), convert(T, -0.1))
            @test_throws r"^ArgumentError: OnsagerDiffusion: D must be a finite Real >= 0" OnsagerDiffusion(
                convert(T, NaN), zero(T))
            @test_throws r"^ArgumentError: OnsagerDiffusion: kappa must be a finite Real >= 0" OnsagerDiffusion(
                zero(T), convert(T, Inf))
            @test_throws r"^ArgumentError: OnsagerDiffusion: D must be a finite Real >= 0" OnsagerDiffusion(
                true, zero(T))
            @test_throws r"^ArgumentError: OnsagerDiffusion: kappa must be a finite Real >= 0" OnsagerDiffusion(
                zero(T), false)
            @test_throws r"^ArgumentError: OnsagerDiffusion: coupling must be :type_a or :type_b" OnsagerDiffusion(
                convert(T, 0.01), convert(T, 0.01); coupling = :type_c)
            @test_throws r"^ArgumentError: OnsagerDiffusion: cross_coupling must be :fickian or :diagonal" OnsagerDiffusion(
                convert(T, 0.01), convert(T, 0.01); cross_coupling = :bogus)
            @test_throws r"^ArgumentError: OnsagerDiffusion: D must be a finite Real >= 0" OnsagerDiffusion{
                T}(convert(T, -0.5), zero(T))
            @test_throws r"^ArgumentError: OnsagerDiffusion: kappa must be a finite Real >= 0" OnsagerDiffusion{
                T}(zero(T), convert(T, -0.5))
            @test_throws r"^ArgumentError: OnsagerDiffusion: type parameter T must be a concrete AbstractFloat" OnsagerDiffusion{AbstractFloat}(
                0.01, 0.01)

            # NewtonianViscosity attached to p = 1 model throws ArgumentError naming p >= 2
            mR, mZ = _mt2_meshes(T, 5, 5)
            for p_bad in (1, (1, 2), (2, 1))
                @test_throws r"^ArgumentError: NewtonianViscosity requires spline degree p >= 2" MetriplecticMHDPotential(
                    mR, mZ, p_bad;
                    dissipation = NewtonianViscosity(convert(T, 0.01), convert(T, 0.01)))
                @test_throws r"^ArgumentError: NewtonianViscosity requires spline degree p >= 2" MetriplecticMHDPotential(
                    mR, mZ, p_bad;
                    dissipation = CompositeDissipation(
                        JorekViscosity(convert(T, 0.01)),
                        NewtonianViscosity(convert(T, 0.01), zero(T))))
            end

            # Float32 overflow / positive-underflow guards when adapting Float64 dissipation
            if T === Float32
                @test_throws r"^ArgumentError: MetriplecticMHDPotential: .* overflows in Float32" MetriplecticMHDPotential(
                    mR, mZ, 2; dissipation = JorekViscosity(1e300))
                @test_throws r"^ArgumentError: MetriplecticMHDPotential: positive .* underflows to zero in Float32" MetriplecticMHDPotential(
                    mR, mZ, 2; dissipation = JorekViscosity(1e-300))
                @test_throws r"^ArgumentError: MetriplecticMHDPotential: .* overflows in Float32" MetriplecticMHDPotential(
                    mR, mZ, 2; dissipation = NewtonianViscosity(1e300, 0.0))
                @test_throws r"^ArgumentError: MetriplecticMHDPotential: positive .* underflows to zero in Float32" MetriplecticMHDPotential(
                    mR, mZ, 2; dissipation = OnsagerDiffusion(0.0, 1e-300))
            end

            # R^3 operator overflow / underflow guard in JorekViscosity (ideal model succeeds)
            r0_extremes = T === Float64 ? (1e-110, 1e110) : (1.0f-16, 1.0f16)
            for r0 in r0_extremes
                mR_bad = UniformMesh(4, r0 .. (convert(T, 2) * r0))
                mZ_bad = UniformMesh(4, convert(T, -0.5) .. convert(T, 0.5))
                @test MetriplecticMHDPotential(mR_bad, mZ_bad, 2) isa
                      MetriplecticMHDPotential{T}
                @test_throws Regex(
                    "^ArgumentError: MetriplecticMHDPotential: JorekViscosity R\\^3 operators overflow or underflow $T on the given domain"
                ) MetriplecticMHDPotential(
                    mR_bad, mZ_bad, 2;
                    dissipation = JorekViscosity(convert(T, 1e-3)))
            end

            # Zero-parameter short-circuit matches ideal MetriplecticMHDPotential bit-for-bit
            mod_ideal = MetriplecticMHDPotential(mR, mZ, 2)
            u0 = _mt2_nontrivial_state(mod_ideal)
            v0 = _mt2_random_dir(T, state_length(mod_ideal), 101)
            r_id = zeros(T, state_length(mod_ideal))
            jv_id = zeros(T, state_length(mod_ideal))
            F_id = zeros(T, state_length(mod_ideal))
            dgj_id = zeros(T, state_length(mod_ideal))
            dt = convert(T, 0.02)
            residual!(r_id, mod_ideal, u0)
            jvp!(jv_id, mod_ideal, u0, v0)
            u1_probe = copy(u0) .+ convert(T, 1e-3) .* v0
            Magnetohydrodynamics.dg_residual!(F_id, mod_ideal, u0, u1_probe, dt)
            Magnetohydrodynamics.dg_jvp!(dgj_id, mod_ideal, u0, u1_probe, v0, dt)

            for z_diss in (
                JorekViscosity(zero(T); order = 1),
                JorekViscosity(zero(T); order = 2),
                NewtonianViscosity(zero(T), zero(T)),
                OnsagerDiffusion(zero(T), zero(T); coupling = :type_a, cross_coupling = :fickian),
                OnsagerDiffusion(zero(T), zero(T); coupling = :type_b, cross_coupling = :diagonal),
                CompositeDissipation(
                JorekViscosity(zero(T)),
                NewtonianViscosity(zero(T), zero(T)),
                OnsagerDiffusion(zero(T), zero(T)))
            )
                mod_z = MetriplecticMHDPotential(mR, mZ, 2; dissipation = z_diss)
                @test mod_z.dissipation === nothing
                @test mod_z.diss_work === nothing
                r_z = zeros(T, state_length(mod_z))
                jv_z = zeros(T, state_length(mod_z))
                F_z = zeros(T, state_length(mod_z))
                dgj_z = zeros(T, state_length(mod_z))
                residual!(r_z, mod_z, u0)
                jvp!(jv_z, mod_z, u0, v0)
                Magnetohydrodynamics.dg_residual!(F_z, mod_z, u0, u1_probe, dt)
                Magnetohydrodynamics.dg_jvp!(dgj_z, mod_z, u0, u1_probe, v0, dt)
                @test r_z == r_id
                @test jv_z == jv_id
                @test F_z == F_id
                @test dgj_z == dgj_id
            end
        end
    end

    @testset "JorekViscosity: A_1^k (k = 1, 2, 3), Remark 3.3, conservation, and hyperviscosity sign control" begin
        for T in (Float64, Float32)
            tol_sd = T === Float64 ? 1e-12 : 2.0f-5
            tol_dg = T === Float64 ? 1e-11 : 5.0f-5
            f_abstol = T === Float64 ? 1e-13 : 2.0f-6
            f_reltol = T === Float64 ? 0.0 : 2.0f-5

            for (graded, nR, nZ) in ((false, 7, 5), (true, 6, 5))
                mR, mZ = _mt2_meshes(T, nR, nZ; graded = graded)
                mod_ideal = MetriplecticMHDPotential(mR, mZ, 2)
                u0 = _mt2_nontrivial_state(mod_ideal; seed = 23)

                for (k, eta_k) in ((1, convert(T, 2e-3)), (2, convert(T, 2e-11)), (
                    3, convert(T, 1e-20)))
                    mod = MetriplecticMHDPotential(
                        mR, mZ, 2; dissipation = JorekViscosity(eta_k; order = k))
                    diag = _mt2_semi_discrete_diagnostics(mod, mod_ideal, u0)
                    @test abs(diag.dH) <= tol_sd * diag.H_scale
                    @test iszero(diag.dM)
                    @test diag.dK < zero(T)
                    @test diag.dU_st > zero(T)
                    @test diag.dS > zero(T)
                    @test diag.tp_rel <= convert(T, 32) * eps(T)

                    # DiscreteGradient integration: exact First Law, Mass conservation, Second Law
                    if !graded || k == 1
                        dt = convert(T, 0.01)
                        pc = MetriplecticMHDPreconditioner(mod)
                        ls = GeometricSolvers.GMRES(;
                            maxiter = 120, restart = 60, flexible = true,
                            preconditioner = pc,
                            forcing = GeometricSolvers.EisenstatWalkerChoice2())
                        cache = init_integrator(
                            mod, DiscreteGradient(), u0, dt;
                            linsolve = ls,
                            f_abstol = f_abstol,
                            f_reltol = f_reltol)
                        inv0 = invariants(mod, u0)
                        u = copy(u0)
                        S_prev = inv0.entropy
                        for _ in 1:3
                            res_s = step!(u, cache)
                            @test res_s.code == GeometricSolvers.SUCCESS
                            @test eltype(u) === T
                            inv_k = invariants(mod, u)
                            @test abs(inv_k.energy - inv0.energy) <=
                                  tol_dg * max(abs(inv0.energy), one(T))
                            @test abs(inv_k.mass - inv0.mass) <=
                                  tol_dg * max(abs(inv0.mass), one(T))
                            @test inv_k.entropy > S_prev
                            S_prev = inv_k.entropy
                        end
                        @test norm(u .- u0) > zero(T)
                    end
                end

                # Must-fail control: applying (-1)^(k+1) sign at k = 2 makes hyperviscosity anti-dissipative
                if !graded
                    eta2 = convert(T, 5e-7)
                    mod_k2 = MetriplecticMHDPotential(
                        mR, mZ, 2; dissipation = JorekViscosity(eta2; order = 2))
                    diag_k2 = _mt2_semi_discrete_diagnostics(mod_k2, mod_ideal, u0)
                    @test diag_k2.dK < zero(T)
                    dK_alt_sign = convert(T, (-1)^(2 + 1)) * diag_k2.dK
                    @test dK_alt_sign > zero(T)
                end
            end

            # Remark 3.3: uniform vertical translation Phi = -c ln R on interior plateau gives A_1 Phi = -2c
            # (both in weak form -(S_1 Phi)_I / (M_V 1)_I and pointwise in the interior).
            mR_p = UniformMesh(32, convert(T, 1.5) .. convert(T, 2.5))
            mZ_p = UniformMesh(32, convert(T, -0.5) .. convert(T, 0.5))
            mod_p = MetriplecticMHDPotential(
                mR_p, mZ_p, 3; dissipation = JorekViscosity(convert(T, 0.02); order = 1))
            dw = mod_p.diss_work
            R_q = mod_p.R_q
            Z_q = mod_p.Z_q
            fs_d = mod_p.space.algebraic.phi
            M_V_ones = fs_d.X0 * mod_p.RW_u * fs_d.Y0T
            md_i = fld(size(fs_d, 1), 2)
            md_j = fld(size(fs_d, 2), 2)
            for c_tr in (0.7, 2.3)
                phi_hat = _mt2_uniform_vertical_phi(mod_p, c_tr; pad = 5)
                S1_phi = Matrix{T}(undef, size(fs_d)...)
                Magnetohydrodynamics._apply_stiffness!(
                    S1_phi, dw.scratch.tmp_d1, dw.M_R_r3, dw.K_R_r3,
                    mod_p.M_Z_dir_T, dw.K_Z_dir_T, phi_hat)
                weak_mid = -S1_phi[md_i, md_j] / M_V_ones[md_i, md_j]
                @test abs(weak_mid + convert(T, 2 * c_tr)) <
                      (T === Float64 ? 1e-7 : 5.0f-4) * convert(T, 2 * c_tr)

                A1_hat = Matrix{T}(undef, size(fs_d)...)
                Magnetohydrodynamics._mt_apply_A1_power!(
                    A1_hat, phi_hat, 1, dw, mod_p.M_Z_dir_T, dw.scratch)
                A1_q = fs_d.X0T * A1_hat * fs_d.Y0
                max_err = zero(T)
                count_int = 0
                for j in eachindex(Z_q), i in eachindex(R_q)

                    if convert(T, 1.94) <= R_q[i] <= convert(T, 2.06) &&
                       convert(T, -0.06) <= Z_q[j] <= convert(T, 0.06)
                        max_err = max(max_err, abs(A1_q[i, j] + convert(T, 2 * c_tr)))
                        count_int += 1
                    end
                end
                @test count_int > 0
                @test max_err < convert(T, 1e-2) * convert(T, 2 * c_tr)
            end
        end
    end

    @testset "NewtonianViscosity: cylindrical strain tensor, trace, IBP, Galilean invariance, and conservation" begin
        for T in (Float64, Float32)
            tol_sd = T === Float64 ? 1e-12 : 2.0f-5
            tol_dg = T === Float64 ? 1e-11 : 5.0f-5
            f_abstol = T === Float64 ? 1e-13 : 2.0f-6
            f_reltol = T === Float64 ? 0.0 : 2.0f-5

            for (graded, nR, nZ) in ((false, 7, 5), (true, 6, 5))
                mR, mZ = _mt2_meshes(T, nR, nZ; graded = graded)
                mod_ideal = MetriplecticMHDPotential(mR, mZ, 2)
                u0 = _mt2_nontrivial_state(mod_ideal; seed = 31)

                # Test shear-only, bulk-only, and combined shear+bulk viscosity
                for (eta_v, zb_v) in (
                    (convert(T, 2e-3), zero(T)),
                    (zero(T), convert(T, 3e-3)),
                    (convert(T, 2e-3), convert(T, 1.5e-3))
                )
                    mod = MetriplecticMHDPotential(
                        mR, mZ, 2; dissipation = NewtonianViscosity(eta_v, zb_v))
                    diag = _mt2_semi_discrete_diagnostics(mod, mod_ideal, u0)
                    @test abs(diag.dH) <= tol_sd * diag.H_scale
                    @test iszero(diag.dM)
                    @test diag.dK < zero(T)
                    @test diag.dU_st > zero(T)
                    @test diag.dS > zero(T)
                    @test diag.tp_rel <= convert(T, 32) * eps(T)
                end

                # DiscreteGradient multi-step conservation with both shear and bulk viscosity active
                mod_ns = MetriplecticMHDPotential(
                    mR, mZ, 2;
                    dissipation = NewtonianViscosity(convert(T, 1.5e-3), convert(T, 2e-3)))
                dt = convert(T, 0.01)
                pc = MetriplecticMHDPreconditioner(mod_ns)
                ls_ns = GeometricSolvers.GMRES(;
                    maxiter = 120, restart = 60, flexible = true,
                    preconditioner = pc,
                    forcing = GeometricSolvers.EisenstatWalkerChoice2())
                cache = init_integrator(
                    mod_ns, DiscreteGradient(), u0, dt;
                    linsolve = ls_ns,
                    f_abstol = f_abstol,
                    f_reltol = f_reltol)
                inv0 = invariants(mod_ns, u0)
                u = copy(u0)
                S_prev = inv0.entropy
                for _ in 1:3
                    res_s = step!(u, cache)
                    @test res_s.code == GeometricSolvers.SUCCESS
                    @test eltype(u) === T
                    inv_k = invariants(mod_ns, u)
                    @test abs(inv_k.energy - inv0.energy) <=
                          tol_dg * max(abs(inv0.energy), one(T))
                    @test abs(inv_k.mass - inv0.mass) <=
                          tol_dg * max(abs(inv0.mass), one(T))
                    @test inv_k.entropy > S_prev
                    S_prev = inv_k.entropy
                end
                @test norm(u .- u0) > zero(T)
            end

            # Exact trace identity tr(E) = div(v) = 2 v_R / R, exact cylindrical IBP,
            # hoop-term must-fail control (dropping E_phiphi), and Galilean invariance vs JOREK.
            # Tight aspect ratio R in [1.5, 2.5] exposes the 1/R hoop stress term clearly.
            mR_c = UniformMesh(16, convert(T, 1.5) .. convert(T, 2.5))
            mZ_c = UniformMesh(16, convert(T, -0.5) .. convert(T, 0.5))
            eta_c = convert(T, 0.04)
            zb_c = convert(T, 0.03)
            mod_ns = MetriplecticMHDPotential(
                mR_c, mZ_c, 3; dissipation = NewtonianViscosity(eta_c, zb_c))
            dw_ns = mod_ns.diss_work
            fs_d = mod_ns.space.algebraic.phi
            R_q = mod_ns.R_q
            Z_q = mod_ns.Z_q

            # Smooth C^2 bumps vanishing with gradient on boundary
            b_fn(u) = sin(pi * u)^2 * (1.0 + 0.3 * cos(pi * u + 0.4))
            phi_sf(r, z) = b_fn(r - 1.5) *
                           (sin(pi * (z + 0.5))^2 * (1.0 + 0.25 * sin(pi * (z + 0.5))))
            psi_sf(r, z) = (sin(pi * (r - 1.5))^2 * (1.0 + 0.2 * (r - 1.5))) *
                           b_fn(z + 0.5)
            phi_hat = _mt2_project_dirichlet(mod_ns, phi_sf)
            psi_hat = _mt2_project_dirichlet(mod_ns, psi_sf)

            # Evaluate strain tensor of phi_hat on quadrature grid via NewtonianViscosity kernel
            ERR, EZZ, Ephi, ERZ = Magnetohydrodynamics._mt_eval_cylindrical_strain(
                phi_hat, fs_d, dw_ns, R_q)
            phi_Z_q = (fs_d.X0T * phi_hat) * fs_d.Y1
            div_v_q = [convert(T, 2) * phi_Z_q[i, j]
                       for i in eachindex(R_q), j in eachindex(Z_q)]
            trE_q = ERR .+ EZZ .+ Ephi
            scale_div = maximum(abs, div_v_q)
            @test scale_div > zero(T)
            @test maximum(abs.(trE_q .- div_v_q)) <= convert(T, 16) * eps(T) * scale_div

            # Must-fail control: dropping E_phiphi breaks tr(E) = div(v)
            trE_no_hoop = ERR .+ EZZ
            @test maximum(abs.(trE_no_hoop .- div_v_q)) > convert(T, 0.25) * scale_div

            # Exact cylindrical IBP: psi' * r_varpi_NS(phi) == int v(psi) . (div tau(phi)) dV
            r_vp_ns = zeros(T, size(fs_d)...)
            r_st_dummy = zeros(T, size(mod_ns.space.dynamical.stilde)...)
            T_ones = ones(T, size(mod_ns.space.dynamical.stilde)...)
            Magnetohydrodynamics._add_newtonian_residual!(
                r_st_dummy, r_vp_ns, mod_ns, mod_ns.dissipation, dw_ns,
                phi_hat, T_ones, one(T), T)
            lhs_disc = convert(T, dot(psi_hat, r_vp_ns))

            # Compare with direct quadrature of -int E(psi) : tau(phi) dV (discrete IBP)
            pERR, pEZZ, pEphi, pERZ = Magnetohydrodynamics._mt_eval_cylindrical_strain(
                psi_hat, fs_d, dw_ns, R_q)
            c_iso = (zb_c - (convert(T, 2) * eta_c) / convert(T, 3)) .* trE_q
            tRR = convert(T, 2) * eta_c .* ERR .+ c_iso
            tZZ = convert(T, 2) * eta_c .* EZZ .+ c_iso
            tphi = convert(T, 2) * eta_c .* Ephi .+ c_iso
            tRZ = convert(T, 2) * eta_c .* ERZ
            rhs_disc = -sum(
                mod_ns.RW_u .* (tRR .* pERR .+ tZZ .* pEZZ .+ tphi .* pEphi .+
                 convert(T, 2) .* tRZ .* pERZ))
            @test abs(lhs_disc - rhs_disc) <= convert(T, 32) * eps(T) * abs(rhs_disc)

            # Compare with analytic strong-form cylindrical div(tau) including -tau_phiphi/R!
            # phi_sf(r, z) = f_phi(r) * g_phi(z) and psi_sf(r, z) = f_psi(r) * g_psi(z) are
            # separable, so 1D derivatives precomputed on R_q and Z_q give exact 3rd-order
            # cylindrical stress divergences without nested 2D ForwardDiff calls per quad point.
            f_phi_fn(r) = b_fn(r - 1.5)
            g_phi_fn(z) = sin(pi * (z + 0.5))^2 * (1.0 + 0.25 * sin(pi * (z + 0.5)))
            f_psi_fn(r) = sin(pi * (r - 1.5))^2 * (1.0 + 0.2 * (r - 1.5))
            g_psi_fn(z) = b_fn(z + 0.5)
            df_phi1(r) = ForwardDiff.derivative(f_phi_fn, r)
            df_phi2(r) = ForwardDiff.derivative(df_phi1, r)
            df_phi3(r) = ForwardDiff.derivative(df_phi2, r)
            dg_phi1(z) = ForwardDiff.derivative(g_phi_fn, z)
            dg_phi2(z) = ForwardDiff.derivative(dg_phi1, z)
            dg_phi3(z) = ForwardDiff.derivative(dg_phi2, z)
            df_psi1(r) = ForwardDiff.derivative(f_psi_fn, r)
            dg_psi1(z) = ForwardDiff.derivative(g_psi_fn, z)

            R_f = Float64.(R_q)
            Z_f = Float64.(Z_q)
            f0 = f_phi_fn.(R_f)
            f1 = df_phi1.(R_f)
            f2 = df_phi2.(R_f)
            f3 = df_phi3.(R_f)
            g0 = g_phi_fn.(Z_f)
            g1 = dg_phi1.(Z_f)
            g2 = dg_phi2.(Z_f)
            g3 = dg_phi3.(Z_f)
            pf0 = f_psi_fn.(R_f)
            pf1 = df_psi1.(R_f)
            pg0 = g_psi_fn.(Z_f)
            pg1 = dg_psi1.(Z_f)

            eta64 = Float64(eta_c)
            c_iso64 = Float64(zb_c) - 2.0 * eta64 / 3.0
            ibp_strong = 0.0
            ibp_strong_no_hoop = 0.0
            for j in eachindex(Z_f), i in eachindex(R_f)

                r = R_f[i]
                # Strain components and derivatives for phi(r, z) = f(r) g(z):
                # eRR = (f + r f') g', eZZ = -r f' g', ephi = f g', tr = 2 f g'
                # eRZ = 0.5 * (r f g'' - f' g - r f'' g)
                ephi = f0[i] * g1[j]
                tphi_pt = (2.0 * eta64 + 2.0 * c_iso64) * ephi
                # d/dr (r * (2 eta (f + r f') g' + 2 c_iso f g'))
                # = (2 eta * (f + 3 r f' + r^2 f'') + 2 c_iso * (f + r f')) * g'
                dR_RtRR = (2.0 * eta64 * (f0[i] + 3.0 * r * f1[i] + r^2 * f2[i]) +
                           2.0 * c_iso64 * (f0[i] + r * f1[i])) * g1[j]
                # d/dz (2 eta * eRZ) = eta * (r f g''' - (f' + r f'') g')
                dZ_tRZ = eta64 * (r * f0[i] * g3[j] - (f1[i] + r * f2[i]) * g1[j])
                # d/dr (r * 2 eta * eRZ) = eta * ((2 r f + r^2 f') g'' - (f' + 3 r f'' + r^2 f''') g)
                dR_RtRZ = eta64 * ((2.0 * r * f0[i] + r^2 * f1[i]) * g2[j] -
                           (f1[i] + 3.0 * r * f2[i] + r^2 * f3[i]) * g0[j])
                # d/dz (2 eta * (-r f' g') + 2 c_iso * f g') = (-2 eta r f' + 2 c_iso f) g''
                dZ_tZZ = (-2.0 * eta64 * r * f1[i] + 2.0 * c_iso64 * f0[i]) * g2[j]
                divR = dR_RtRR / r + dZ_tRZ - tphi_pt / r
                divR_no_hoop = dR_RtRR / r + dZ_tRZ
                divZ = dR_RtRZ / r + dZ_tZZ
                wR = r * pf0[i] * pg1[j]
                wZ = -r * pf1[i] * pg0[j]
                wV = Float64(mod_ns.RW_u[i, j])
                ibp_strong += wV * (wR * divR + wZ * divZ)
                ibp_strong_no_hoop += wV * (wR * divR_no_hoop + wZ * divZ)
            end
            # Discretized Newtonian residual matches strong cylindrical div(tau)
            tol_ibp = T === Float64 ? 1e-3 : 2.0f-3
            @test abs(Float64(lhs_disc) - ibp_strong) / abs(ibp_strong) < tol_ibp

            # Must-fail control: dropping the hoop term breaks cylindrical IBP
            @test abs(ibp_strong_no_hoop - ibp_strong) / abs(ibp_strong) > 3e-3
            rhs_no_hoop = -sum(
                mod_ns.RW_u .* (tRR .* pERR .+ tZZ .* pEZZ .+ convert(T, 2) .* tRZ .* pERZ))
            @test abs(Float64(rhs_no_hoop) - ibp_strong) / abs(ibp_strong) > 3e-3

            # Galilean invariance contrast with JOREK on uniform vertical translation Phi = -c ln R
            mR_g = UniformMesh(32, convert(T, 1.5) .. convert(T, 2.5))
            mZ_g = UniformMesh(32, convert(T, -0.5) .. convert(T, 0.5))
            mod_ns_g = MetriplecticMHDPotential(
                mR_g, mZ_g, 3; dissipation = NewtonianViscosity(eta_c, zb_c))
            mod_jk_g = MetriplecticMHDPotential(
                mR_g, mZ_g, 3; dissipation = JorekViscosity(eta_c; order = 1))
            fs_dg = mod_ns_g.space.algebraic.phi
            R_qg = mod_ns_g.R_q
            Z_qg = mod_ns_g.Z_q
            mid_i = fld(length(R_qg), 2)
            mid_j = fld(length(Z_qg), 2)
            for c_tr in (0.7, 2.3)
                phi_tr = _mt2_uniform_vertical_phi(mod_ns_g, c_tr; pad = 5)
                tERR, tEZZ, tEphi, tERZ = Magnetohydrodynamics._mt_eval_cylindrical_strain(
                    phi_tr, fs_dg, mod_ns_g.diss_work, R_qg)
                max_strain_int = zero(T)
                for j in eachindex(Z_qg), i in eachindex(R_qg)

                    if convert(T, 1.94) <= R_qg[i] <= convert(T, 2.06) &&
                       convert(T, -0.06) <= Z_qg[j] <= convert(T, 0.06)
                        max_strain_int = max(
                            max_strain_int,
                            abs(tERR[i, j]), abs(tEZZ[i, j]),
                            abs(tEphi[i, j]), abs(tERZ[i, j]))
                    end
                end
                # Newtonian strain vanishes on uniform vertical translation; JOREK A_1 Phi = -2c does not
                A1_tr = Matrix{T}(undef, size(fs_dg)...)
                Magnetohydrodynamics._mt_apply_A1_power!(
                    A1_tr, phi_tr, 1, mod_jk_g.diss_work, mod_jk_g.M_Z_dir_T,
                    mod_jk_g.diss_work.scratch)
                A1_tr_q = fs_dg.X0T * A1_tr * fs_dg.Y0
                @test max_strain_int < (T === Float64 ? 1e-4 : 5.0f-3) * convert(T, c_tr)
                @test abs(A1_tr_q[mid_i, mid_j] + convert(T, 2 * c_tr)) <
                      convert(T, 1e-2) * convert(T, 2 * c_tr)
            end
        end
    end

    @testset "OnsagerDiffusion: Fickian/diagonal, Type A/B, dense-blob PSD, and Theorem 6.1 O(dt^3) control" begin
        for T in (Float64, Float32)
            tol_sd = T === Float64 ? 1e-12 : 3.0f-5
            tol_dg = T === Float64 ? 1e-11 : 5.0f-5
            f_abstol = T === Float64 ? 1e-13 : 2.0f-6
            f_reltol = T === Float64 ? 0.0 : 2.0f-5

            for (graded, nR, nZ) in ((false, 7, 5), (true, 6, 5))
                mR, mZ = _mt2_meshes(T, nR, nZ; graded = graded)
                mod_ideal = MetriplecticMHDPotential(mR, mZ, 2)
                u0 = _mt2_nontrivial_state(mod_ideal; seed = 41)

                # Full keyword grid: (coupling, cross_coupling)
                for (coup, cross) in Iterators.product((:type_a, :type_b), (
                    :fickian, :diagonal))
                    # Dense-blob regime: kappa < D * n / (gamma - 1)^2
                    # Here n >= 0.1 and blob peak ~0.8, so pick D = 0.04, kappa = 0.002 ->
                    # D * n / (gamma - 1)^2 >= 0.04 * 0.1 / (4/9) = 0.009 > 0.002 everywhere!
                    D_v = convert(T, 0.04)
                    kap_v = convert(T, 0.002)
                    mod = MetriplecticMHDPotential(
                        mR, mZ, 2;
                        dissipation = OnsagerDiffusion(
                            D_v, kap_v; coupling = coup, cross_coupling = cross))
                    diag = _mt2_semi_discrete_diagnostics(mod, mod_ideal, u0)
                    @test abs(diag.dH) <= tol_sd * diag.H_scale
                    @test abs(diag.dM) <= tol_sd * diag.M_scale
                    @test diag.dS > zero(T)
                    @test diag.tp_rel <= convert(T, 64) * eps(T)

                    # Type A vs Type B vorticity coupling distinction
                    lay = layout(mod)
                    rv_d = field_view(diag.r_diss, lay, :varpi)
                    rm_d = field_view(diag.r_diss, lay, :m)
                    if coup === :type_a
                        @test iszero(rv_d)
                    else
                        @test norm(rv_d) > zero(T)
                        # Type B preserves d(Phi)/dt|_diff = 0: r_varpi_diff == S_{mdot_diff} * phi
                        mdot = Matrix{T}(undef, size(rm_d)...)
                        SimpleSplines.mass_solve!(mdot, mod.M_free_mu, rm_d, mod.work.work_free)
                        S_mdot_phi = Matrix{T}(undef, size(rv_d)...)
                        Magnetohydrodynamics._mt_apply_S_m!(
                            S_mdot_phi, mod, mdot, field_view(u0, lay, :phi), mod.work; add = false)
                        @test norm(rv_d .- S_mdot_phi) <=
                              convert(T, 32) * eps(T) * max(norm(rv_d), one(T))
                    end

                    # DiscreteGradient multi-step exact conservation of H and M, and dS >= 0
                    # (requires T_bar in the mass-diffusion denominator rather than T(z_mid))
                    if !graded || (coup === :type_b && cross === :fickian)
                        dt = convert(T, 0.02)
                        pc = MetriplecticMHDPreconditioner(mod)
                        ls_od = GeometricSolvers.GMRES(;
                            maxiter = 120, restart = 60, flexible = true,
                            preconditioner = pc,
                            forcing = GeometricSolvers.EisenstatWalkerChoice2())
                        cache = init_integrator(
                            mod, DiscreteGradient(), u0, dt;
                            linsolve = ls_od,
                            f_abstol = f_abstol,
                            f_reltol = f_reltol)
                        inv0 = invariants(mod, u0)
                        u = copy(u0)
                        S_prev = inv0.entropy
                        for _ in 1:3
                            res_s = step!(u, cache)
                            @test res_s.code == GeometricSolvers.SUCCESS
                            @test eltype(u) === T
                            inv_k = invariants(mod, u)
                            @test abs(inv_k.energy - inv0.energy) <=
                                  tol_dg * max(abs(inv0.energy), one(T))
                            @test abs(inv_k.mass - inv0.mass) <=
                                  tol_dg * max(abs(inv0.mass), one(T))
                            @test inv_k.entropy > S_prev
                            S_prev = inv_k.entropy
                        end
                        @test norm(u .- u0) > zero(T)
                    end
                end

                # Pure mass diffusion (D > 0, kappa = 0) and pure heat conduction (D = 0, kappa > 0)
                if !graded
                    for (D_v, kap_v) in ((convert(T, 0.03), zero(T)), (
                        zero(T), convert(T, 0.02)))
                        mod_1 = MetriplecticMHDPotential(
                            mR, mZ, 2; dissipation = OnsagerDiffusion(D_v, kap_v))
                        diag_1 = _mt2_semi_discrete_diagnostics(mod_1, mod_ideal, u0)
                        @test abs(diag_1.dH) <= tol_sd * diag_1.H_scale
                        @test abs(diag_1.dM) <= tol_sd * diag_1.M_scale
                        @test diag_1.dS > zero(T)
                        @test diag_1.tp_rel <= convert(T, 64) * eps(T)
                    end
                end
            end

            # Dense-blob static uniform-density temperature-gradient state:
            # Phi = 0, n = const = 1.5, T varies smoothly, D = 0.4, kappa = 0.05 < D*n/(gamma-1)^2 = 1.35.
            # Fickian OnsagerDiffusion guarantees dS > 0; dropping L_mq^2/L_mm gives dS < 0.
            mR_db, mZ_db = _mt2_meshes(T, 7, 5)
            D_db = convert(T, 0.4)
            kap_db = convert(T, 0.05)
            mod_db = MetriplecticMHDPotential(
                mR_db, mZ_db, 2; n_bg = convert(T, 1.5), T_bg = convert(T, 2.0),
                dissipation = OnsagerDiffusion(
                    D_db, kap_db; coupling = :type_a, cross_coupling = :fickian))
            mod_db_id = MetriplecticMHDPotential(
                mR_db, mZ_db, 2; n_bg = convert(T, 1.5), T_bg = convert(T, 2.0))
            # Zero density blob, strong temperature blob, zero velocity
            u_db = blob_metriplectic_mhd(
                mod_db;
                blobs = ((convert(T, 9.95), convert(T, 0.05), convert(T, 0.2),
                    zero(T), convert(T, 6.0)),),
                phi0 = zero(T))
            @test kap_db < D_db * convert(T, 1.5) / (mod_db.gamma - one(T))^2
            diag_db = _mt2_semi_discrete_diagnostics(mod_db, mod_db_id, u_db)
            @test diag_db.dS > zero(T)
            @test abs(diag_db.dH) <= tol_sd * diag_db.H_scale
            @test abs(diag_db.dM) <= tol_sd * diag_db.M_scale

            # Must-fail control: setting L_qq = kappa * T^2 (without L_mq^2 / L_mm) produces dS < 0
            lay_db = layout(mod_db)
            m_db = field_view(u_db, lay_db, :m)
            st_db = field_view(u_db, lay_db, :stilde)
            phi_db = field_view(u_db, lay_db, :phi)
            Magnetohydrodynamics._mt_compute_functional_derivs!(
                mod_db, m_db, st_db, phi_db, mod_db.work)
            fs_f = mod_db.space.dynamical.m
            m_q = fs_f.X0T * m_db * fs_f.Y0
            Hm_q = fs_f.X0T * mod_db.work.H_m_hat * fs_f.Y0
            Hm_R = fs_f.X1T * mod_db.work.H_m_hat * fs_f.Y0
            Hm_Z = fs_f.X0T * mod_db.work.H_m_hat * fs_f.Y1
            T_q = fs_f.X0T * mod_db.work.T_hat * fs_f.Y0
            T_R = fs_f.X1T * mod_db.work.T_hat * fs_f.Y0
            T_Z = fs_f.X0T * mod_db.work.T_hat * fs_f.Y1
            inv_gm1 = inv(mod_db.gamma - one(T))
            dS_bad_Lqq = zero(T)
            for j in axes(m_q, 2), i in axes(m_q, 1)

                nv = m_q[i, j] * mod_db.inv_R2_q[i]
                Tv = T_q[i, j]
                invT2 = inv(Tv * Tv)
                XmR = -(Hm_R[i, j] * Tv - Hm_q[i, j] * T_R[i, j]) * invT2
                XmZ = -(Hm_Z[i, j] * Tv - Hm_q[i, j] * T_Z[i, j]) * invT2
                XqR = -T_R[i, j] * invT2
                XqZ = -T_Z[i, j] * invT2
                Lmm = D_db * nv
                Lmq = Lmm * Tv * inv_gm1
                Lqq_bad = kap_db * Tv * Tv
                JmR = Lmm * XmR + Lmq * XqR
                JmZ = Lmm * XmZ + Lmq * XqZ
                JqR = Lmq * XmR + Lqq_bad * XqR
                JqZ = Lmq * XmZ + Lqq_bad * XqZ
                dS_bad_Lqq += mod_db.RW_u[i, j] *
                              (XmR * JmR + XmZ * JmZ + XqR * JqR + XqZ * JqZ)
            end
            @test dS_bad_Lqq < -convert(T, 1e-2)

            # Explicit :diagonal vs :fickian distinction (L_mq = 0, L_qq = kappa * T^2):
            # on u_db (grad n = 0), :fickian cancels thermal-force mass flux while :diagonal
            # leaves the Soret mass flux uncancelled and matches the pointwise diagonal weak form.
            mod_db_diag = MetriplecticMHDPotential(
                mR_db, mZ_db, 2; n_bg = convert(T, 1.5), T_bg = convert(T, 2.0),
                dissipation = OnsagerDiffusion(
                    D_db, kap_db; coupling = :type_a, cross_coupling = :diagonal))
            diag_db_diag = _mt2_semi_discrete_diagnostics(mod_db_diag, mod_db_id, u_db)
            @test diag_db_diag.dS > zero(T)
            @test norm(diag_db_diag.r_diss .- diag_db.r_diss) >
                  convert(T, 0.1) * norm(diag_db.r_diss)
            rm_fick = field_view(diag_db.r_diss, lay_db, :m)
            rm_diag = field_view(diag_db_diag.r_diss, lay_db, :m)
            rst_diag = field_view(diag_db_diag.r_diss, lay_db, :stilde)
            @test norm(rm_diag) > convert(T, 5) * norm(rm_fick)

            # Independent pointwise L_mq = 0, L_qq = kappa * T^2 weak-form reference
            qm_R_ref = Matrix{T}(undef, size(m_q)...)
            qm_Z_ref = Matrix{T}(undef, size(m_q)...)
            qs_R_ref = Matrix{T}(undef, size(m_q)...)
            qs_Z_ref = Matrix{T}(undef, size(m_q)...)
            qs_0_ref = Matrix{T}(undef, size(m_q)...)
            for j in axes(m_q, 2), i in axes(m_q, 1)

                nv = m_q[i, j] * mod_db.inv_R2_q[i]
                Tv = T_q[i, j]
                Hv = Hm_q[i, j]
                alpha = Hv / Tv
                XmR = -(Hm_R[i, j] - alpha * T_R[i, j]) / Tv
                XmZ = -(Hm_Z[i, j] - alpha * T_Z[i, j]) / Tv
                XqR = -(T_R[i, j] / Tv) / Tv
                XqZ = -(T_Z[i, j] / Tv) / Tv
                Lmm = D_db * nv
                Lqq_d = kap_db * Tv * Tv
                JmR = Lmm * XmR
                JmZ = Lmm * XmZ
                JqR = Lqq_d * XqR
                JqZ = Lqq_d * XqZ
                wV = mod_db.RW_u[i, j]
                qm_R_ref[i, j] = wV * JmR
                qm_Z_ref[i, j] = wV * JmZ
                qs_R_ref[i, j] = wV * (-alpha * JmR + JqR / Tv)
                qs_Z_ref[i, j] = wV * (-alpha * JmZ + JqZ / Tv)
                qs_0_ref[i, j] = wV * (XmR * JmR + XmZ * JmZ + XqR * JqR + XqZ * JqZ)
            end
            rm_ref = fs_f.X1 * (qm_R_ref * fs_f.Y0T) + fs_f.X0 * (qm_Z_ref * fs_f.Y1T)
            rst_ref = fs_f.X1 * (qs_R_ref * fs_f.Y0T) + fs_f.X0 * (qs_Z_ref * fs_f.Y1T) +
                      fs_f.X0 * (qs_0_ref * fs_f.Y0T)
            @test norm(rm_diag .- rm_ref) <=
                  convert(T, 64) * eps(T) * max(norm(rm_ref), one(T))
            @test norm(rst_diag .- rst_ref) <=
                  convert(T, 64) * eps(T) * max(norm(rst_ref), one(T))

            # jvp! also distinguishes :diagonal from :fickian (for both :type_a and :type_b)
            n_db = state_length(mod_db)
            v_db = _mt2_random_dir(T, n_db, 241)
            jv_fick = zeros(T, n_db)
            jv_diag = zeros(T, n_db)
            jv_id = zeros(T, n_db)
            jvp!(jv_fick, mod_db, u_db, v_db)
            jvp!(jv_diag, mod_db_diag, u_db, v_db)
            jvp!(jv_id, mod_db_id, u_db, v_db)
            @test norm((jv_diag .- jv_id) .- (jv_fick .- jv_id)) >
                  convert(T, 0.5) * norm(jv_fick .- jv_id)

            mod_b_fick = MetriplecticMHDPotential(
                mR_db, mZ_db, 2;
                dissipation = OnsagerDiffusion(
                    D_db, kap_db; coupling = :type_b, cross_coupling = :fickian))
            mod_b_diag = MetriplecticMHDPotential(
                mR_db, mZ_db, 2;
                dissipation = OnsagerDiffusion(
                    D_db, kap_db; coupling = :type_b, cross_coupling = :diagonal))
            u_b = _mt2_nontrivial_state(mod_b_fick; seed = 43)
            rb_f = zeros(T, n_db)
            rb_d = zeros(T, n_db)
            jvb_f = zeros(T, n_db)
            jvb_d = zeros(T, n_db)
            residual!(rb_f, mod_b_fick, u_b)
            residual!(rb_d, mod_b_diag, u_b)
            jvp!(jvb_f, mod_b_fick, u_b, v_db)
            jvp!(jvb_d, mod_b_diag, u_b, v_db)
            @test norm(rb_d .- rb_f) > zero(T)
            @test norm(jvb_d .- jvb_f) > zero(T)

            # Must-fail control: replacing T_bar with midpoint T(z_mid) in the mass-diffusion
            # denominator breaks mass conservation with O(dt^3) per-step defect (Theorem 6.1).
            if T === Float64
                mR_c, mZ_c = _mt2_meshes(Float64, 5, 5)
                diss_c = OnsagerDiffusion(
                    0.08, 0.04; coupling = :type_a, cross_coupling = :fickian)
                mod_c = MetriplecticMHDPotential(mR_c, mZ_c, 2; dissipation = diss_c)
                mod_c_id = MetriplecticMHDPotential(mR_c, mZ_c, 2)
                u_c0 = _mt2_nontrivial_state(mod_c; seed = 59)
                M_c0 = invariants(mod_c, u_c0).mass
                H_c0 = invariants(mod_c, u_c0).energy

                # Solve 1-step DG with midpoint T(z_mid) in mass-diffusion denominator only
                function _bad_denom_step(dt_step::Float64)
                    n_c = state_length(mod_c)
                    lay_c = layout(mod_c)
                    fs_fc = mod_c.space.dynamical.m
                    dw_c = mod_c.diss_work
                    function res_bad(u_next::AbstractVector)
                        R_e = eltype(u_next)
                        F = Vector{R_e}(undef, n_c)
                        # Ideal DG residual populates w.m_mid, w.st_mid, w.H_m_hat, w.T_hat, w.phi_pad
                        Magnetohydrodynamics.dg_residual!(
                            F, mod_c_id, u_c0, u_next, dt_step)
                        w_c = Magnetohydrodynamics._get_mt_scratch(mod_c, R_e)
                        # Recompute ideal DG derivs on w_c so H_m_bar_hat and T_bar_hat are on w_c
                        up_w = Magnetohydrodynamics._promote_mt_vec(u_c0, R_e)
                        un_w = Magnetohydrodynamics._promote_mt_vec(u_next, R_e)
                        mp = field_view(up_w, lay_c, :m)
                        sp = field_view(up_w, lay_c, :stilde)
                        pp = field_view(up_w, lay_c, :phi)
                        mn = field_view(un_w, lay_c, :m)
                        sn = field_view(un_w, lay_c, :stilde)
                        pn = field_view(un_w, lay_c, :phi)
                        half_e = inv(convert(R_e, 2))
                        m_mid = half_e .* mp .+ half_e .* mn
                        st_mid = half_e .* sp .+ half_e .* sn
                        Magnetohydrodynamics._mt_compute_dg_functional_derivs!(
                            mod_c, mp, sp, pp, mn, sn, pn, w_c)
                        # Project midpoint temperature T(m_mid, st_mid) onto V^0_Free
                        m_mq = fs_fc.X0T * m_mid * fs_fc.Y0
                        st_mq = fs_fc.X0T * st_mid * fs_fc.Y0
                        q_Tmid = Matrix{R_e}(undef, size(m_mq)...)
                        g_e = convert(R_e, mod_c.gamma)
                        gm1_e = g_e - one(R_e)
                        for j in axes(m_mq, 2), i in axes(m_mq, 1)

                            mv = m_mq[i, j]
                            Tv = gm1_e * convert(R_e, mod_c.V_q[i]) * (mv^gm1_e) *
                                 exp(gm1_e * (st_mq[i, j] / mv))
                            q_Tmid[i, j] = convert(R_e, fs_fc.W_weighted[i, j]) * Tv
                        end
                        T_mid_hat = Matrix{R_e}(undef, size(fs_fc)...)
                        load_buf = fs_fc.X0 * q_Tmid * fs_fc.Y0T
                        SimpleSplines.mass_solve!(
                            T_mid_hat, mod_c.M_free_mu, load_buf, w_c.work_free)
                        F_m = field_view(F, lay_c, :m)
                        F_st = field_view(F, lay_c, :stilde)
                        F_vp = field_view(F, lay_c, :varpi)
                        phi_mid = half_e .* pp .+ half_e .* pn
                        Magnetohydrodynamics._add_onsager_residual_core!(
                            F_m, F_st, F_vp, mod_c, diss_c, dw_c,
                            m_mid, phi_mid, w_c.H_m_hat, w_c.T_hat, T_mid_hat,
                            -convert(R_e, dt_step), R_e)
                        return F
                    end
                    y = copy(u_c0)
                    for _ in 1:15
                        r = res_bad(y)
                        norm(r) < 1e-13 && break
                        J = ForwardDiff.jacobian(res_bad, y)
                        y .-= J \ r
                    end
                    @test norm(res_bad(y)) < 1e-12
                    return y
                end

                dt0 = 0.01
                y1 = _bad_denom_step(dt0)
                y2 = _bad_denom_step(dt0 / 2)
                y3 = _bad_denom_step(dt0 / 4)
                d1 = abs(invariants(mod_c, y1).mass - M_c0)
                d2 = abs(invariants(mod_c, y2).mass - M_c0)
                d3 = abs(invariants(mod_c, y3).mass - M_c0)
                @test d1 / M_c0 > 1e-8
                @test 2.5 < log2(d2 / d3) < 3.5
                # Energy degeneracy still holds even with bad denominator!
                @test abs(invariants(mod_c, y1).energy - H_c0) / abs(H_c0) < 1e-12
            end

            # wall_bc = :dirichlet activates boundary pinning for D > 0 / kappa > 0
            mR_w, mZ_w = _mt2_meshes(T, 5, 5)
            mod_dir_D = MetriplecticMHDPotential(
                mR_w, mZ_w, 2; wall_bc = :dirichlet,
                dissipation = OnsagerDiffusion(convert(T, 0.02), zero(T)))
            @test Magnetohydrodynamics._metriplectic_pin_wall_m(mod_dir_D)
            @test !Magnetohydrodynamics._metriplectic_pin_wall_stilde(mod_dir_D)

            mod_dir_k = MetriplecticMHDPotential(
                mR_w, mZ_w, 2; wall_bc = :dirichlet,
                dissipation = OnsagerDiffusion(zero(T), convert(T, 0.02)))
            @test !Magnetohydrodynamics._metriplectic_pin_wall_m(mod_dir_k)
            @test Magnetohydrodynamics._metriplectic_pin_wall_stilde(mod_dir_k)

            mod_dir_both = MetriplecticMHDPotential(
                mR_w, mZ_w, 2; wall_bc = :dirichlet,
                dissipation = OnsagerDiffusion(convert(T, 0.02), convert(T, 0.02)))
            @test Magnetohydrodynamics._metriplectic_pin_wall_m(mod_dir_both)
            @test Magnetohydrodynamics._metriplectic_pin_wall_stilde(mod_dir_both)
            u_w = _mt2_nontrivial_state(mod_dir_both; seed = 67)
            ls_w = GeometricSolvers.GMRES(;
                maxiter = 100, restart = 50, flexible = true,
                preconditioner = MetriplecticMHDPreconditioner(mod_dir_both),
                forcing = GeometricSolvers.EisenstatWalkerChoice2())
            cache_w = init_integrator(
                mod_dir_both, DiscreteGradient(), u_w, convert(T, 0.01);
                linsolve = ls_w,
                f_abstol = f_abstol, f_reltol = f_reltol)
            res_w = step!(u_w, cache_w)
            @test res_w.code == GeometricSolvers.SUCCESS
        end
    end

    @testset "CompositeDissipation: combined operators, First/Second Laws, and T-even parity" begin
        for T in (Float64, Float32)
            tol_sd = T === Float64 ? 1e-12 : 3.0f-5
            tol_dg = T === Float64 ? 1e-11 : 5.0f-5
            f_abstol = T === Float64 ? 1e-13 : 2.0f-6
            f_reltol = T === Float64 ? 0.0 : 2.0f-5

            for graded in (false, true)
                mR, mZ = _mt2_meshes(T, 6, 5; graded = graded)
                mod_ideal = MetriplecticMHDPotential(mR, mZ, 2)
                u0 = _mt2_nontrivial_state(mod_ideal; seed = 73)

                for comp in (
                    CompositeDissipation(
                    JorekViscosity(convert(T, 1e-3); order = 1),
                    NewtonianViscosity(convert(T, 1e-3), convert(T, 1.5e-3)),
                    OnsagerDiffusion(
                        convert(T, 0.02), convert(T, 0.005);
                        coupling = :type_a, cross_coupling = :fickian)),
                    CompositeDissipation(
                    JorekViscosity(convert(T, 1e-10); order = 2),
                    OnsagerDiffusion(
                        convert(T, 0.02), convert(T, 0.01);
                        coupling = :type_b, cross_coupling = :diagonal))
                )
                    mod = MetriplecticMHDPotential(mR, mZ, 2; dissipation = comp)
                    diag = _mt2_semi_discrete_diagnostics(mod, mod_ideal, u0)
                    @test abs(diag.dH) <= tol_sd * diag.H_scale
                    @test abs(diag.dM) <= tol_sd * diag.M_scale
                    @test diag.dS > zero(T)
                    @test diag.tp_rel <= convert(T, 64) * eps(T)

                    # Additive check: CompositeDissipation residual equals sum of individual operator residuals
                    r_sum = zeros(T, state_length(mod))
                    for op in comp
                        mod_i = MetriplecticMHDPotential(mR, mZ, 2; dissipation = op)
                        d_i = _mt2_semi_discrete_diagnostics(mod_i, mod_ideal, u0)
                        r_sum .+= d_i.r_diss
                    end
                    @test norm(diag.r_diss .- r_sum) <=
                          convert(T, 32) * eps(T) * max(norm(r_sum), one(T))

                    # DiscreteGradient integration
                    dt = convert(T, 0.01)
                    pc = MetriplecticMHDPreconditioner(mod)
                    ls_comp = GeometricSolvers.GMRES(;
                        maxiter = 120, restart = 60, flexible = true,
                        preconditioner = pc,
                        forcing = GeometricSolvers.EisenstatWalkerChoice2())
                    cache = init_integrator(
                        mod, DiscreteGradient(), u0, dt;
                        linsolve = ls_comp,
                        f_abstol = f_abstol, f_reltol = f_reltol)
                    inv0 = invariants(mod, u0)
                    u = copy(u0)
                    S_prev = inv0.entropy
                    for _ in 1:2
                        res_s = step!(u, cache)
                        @test res_s.code == GeometricSolvers.SUCCESS
                        @test eltype(u) === T
                        inv_k = invariants(mod, u)
                        @test abs(inv_k.energy - inv0.energy) <=
                              tol_dg * max(abs(inv0.energy), one(T))
                        @test abs(inv_k.mass - inv0.mass) <=
                              tol_dg * max(abs(inv0.mass), one(T))
                        @test inv_k.entropy > S_prev
                        S_prev = inv_k.entropy
                    end
                end
            end
        end
    end

    @testset "Analytic jvp! and dg_jvp! vs ForwardDiff (8 * eps(T)) and non-positive m/T propagation" begin
        for T in (Float64, Float32)
            tol_ad = convert(T, 8) * eps(T)
            dt = convert(T, 0.03)

            for graded in (false, true)
                mR, mZ = _mt2_meshes(T, 4, 3; graded = graded)
                cases = Any[
                    JorekViscosity(convert(T, 0.01); order = 1),
                    JorekViscosity(convert(T, 1e-5); order = 2),
                    JorekViscosity(convert(T, 1e-8); order = 3),
                    NewtonianViscosity(convert(T, 0.02), convert(T, 0.015)),
                    OnsagerDiffusion(
                        convert(T, 0.05), convert(T, 0.02);
                        coupling = :type_a, cross_coupling = :fickian),
                    OnsagerDiffusion(
                        convert(T, 0.05), convert(T, 0.02);
                        coupling = :type_a, cross_coupling = :diagonal),
                    OnsagerDiffusion(
                        convert(T, 0.05), convert(T, 0.02);
                        coupling = :type_b, cross_coupling = :fickian),
                    OnsagerDiffusion(
                        convert(T, 0.05), convert(T, 0.02);
                        coupling = :type_b, cross_coupling = :diagonal),
                    CompositeDissipation(
                        JorekViscosity(convert(T, 0.01); order = 1),
                        NewtonianViscosity(convert(T, 0.015), convert(T, 0.01)),
                        OnsagerDiffusion(
                            convert(T, 0.04), convert(T, 0.02);
                            coupling = :type_b, cross_coupling = :fickian))
                ]
                for (ci, diss) in enumerate(cases)
                    wall_bc = (ci == 5 && !graded) ? :dirichlet : :isolated
                    mod = MetriplecticMHDPotential(
                        mR, mZ, 2; dissipation = diss, wall_bc = wall_bc)
                    _mt2_check_fd_case(mod, ci, T, dt, tol_ad)
                end
            end

            # Higher and lower spline degrees p in (1, 3, 4) vs ForwardDiff
            mR_p, mZ_p = _mt2_meshes(T, 4, 4)
            for p_deg in (1, 3, 4)
                p_cases = p_deg >= 2 ?
                          Any[
                    JorekViscosity(convert(T, 0.01); order = 1),
                    NewtonianViscosity(convert(T, 0.015), convert(T, 0.01)),
                    OnsagerDiffusion(
                        convert(T, 0.04), convert(T, 0.02);
                        coupling = :type_b, cross_coupling = :fickian)
                ] :
                          Any[
                    JorekViscosity(convert(T, 0.01); order = 1),
                    OnsagerDiffusion(
                        convert(T, 0.04), convert(T, 0.02);
                        coupling = :type_b, cross_coupling = :fickian)
                ]
                for (ci, diss) in enumerate(p_cases)
                    mod_p = MetriplecticMHDPotential(mR_p, mZ_p, p_deg; dissipation = diss)
                    _mt2_check_fd_p_case(mod_p, diss, p_deg, ci, T, dt, tol_ad)
                end
            end

            # Non-positive density m <= 0 and non-positive temperature T <= 0: never silently clamped;
            # propagates NaN/Inf into NONFINITE solver status.
            mR_np, mZ_np = _mt2_meshes(T, 5, 4)
            for diss in Any[
                JorekViscosity(convert(T, 0.01); order = 1),
                NewtonianViscosity(convert(T, 0.01), convert(T, 0.01)),
                OnsagerDiffusion(convert(T, 0.02), convert(T, 0.01); coupling = :type_b)
            ]
                mod_np = MetriplecticMHDPotential(mR_np, mZ_np, 2; dissipation = diss)
                _mt2_check_nonpos_case(mod_np, T)
            end

            # Extreme normal temperature and large-scale velocity/subnormal-T stability
            T_extremes = T === Float64 ? (1.0e-160, 1.0e160) : (1.0f-20, 1.0f20)
            for T_bg_ext in T_extremes
                m_od_ext = MetriplecticMHDPotential(
                    mR_np, mZ_np, 2; T_bg = T_bg_ext,
                    dissipation = OnsagerDiffusion(
                        convert(T, 0.02), convert(T, 0.01);
                        coupling = :type_b, cross_coupling = :fickian))
                u_eq = blob_metriplectic_mhd(m_od_ext; blobs = (), phi0 = zero(T))
                n_eq = state_length(m_od_ext)
                r_eq = zeros(T, n_eq)
                jv_eq = zeros(T, n_eq)
                dgr_eq = zeros(T, n_eq)
                dgj_eq = zeros(T, n_eq)
                v_eq = ones(T, n_eq)
                residual!(r_eq, m_od_ext, u_eq)
                jvp!(jv_eq, m_od_ext, u_eq, v_eq)
                Magnetohydrodynamics.dg_residual!(dgr_eq, m_od_ext, u_eq, u_eq, dt)
                Magnetohydrodynamics.dg_jvp!(dgj_eq, m_od_ext, u_eq, u_eq, v_eq, dt)
                @test all(isfinite, r_eq)
                @test all(isfinite, jv_eq)
                @test all(isfinite, dgr_eq)
                @test all(isfinite, dgj_eq)
            end

            phi_ext, eta_ext = T === Float64 ? (1.0e160, 1.0e-200) : (1.0f20, 1.0f-25)
            for diss_ext in (
                JorekViscosity(eta_ext; order = 1),
                NewtonianViscosity(eta_ext, eta_ext)
            )
                m_v_ext = MetriplecticMHDPotential(mR_np, mZ_np, 2; dissipation = diss_ext)
                sz_f = size(m_v_ext.space.dynamical.m)
                sz_d = size(m_v_ext.space.algebraic.phi)
                rm_e = zeros(T, sz_f)
                rst_e = zeros(T, sz_f)
                rvp_e = zeros(T, sz_d)
                jvm_e = zeros(T, sz_f)
                jvst_e = zeros(T, sz_f)
                jvvp_e = zeros(T, sz_d)
                phi_big = fill(phi_ext, sz_d)
                Magnetohydrodynamics._add_metriplectic_residual!(
                    rm_e, rst_e, rvp_e, m_v_ext, m_v_ext.dissipation, m_v_ext.diss_work,
                    ones(T, sz_f), zeros(T, sz_f), zeros(T, sz_d), phi_big,
                    ones(T, sz_f), ones(T, sz_f), m_v_ext.work, T)
                Magnetohydrodynamics._add_metriplectic_jvp!(
                    jvm_e, jvst_e, jvvp_e, m_v_ext, m_v_ext.dissipation, m_v_ext.diss_work,
                    ones(T, sz_f), zeros(T, sz_f), zeros(T, sz_d), phi_big,
                    ones(T, sz_f), ones(T, sz_f),
                    ones(T, sz_f), ones(T, sz_f), zeros(T, sz_d), ones(T, sz_d),
                    ones(T, sz_f), ones(T, sz_f), m_v_ext.work, T)
                @test all(isfinite, rst_e) && all(isfinite, rvp_e)
                @test all(isfinite, jvst_e) && all(isfinite, jvvp_e)

                # Subnormal T = nextfloat(zero(T)) with zero flow stays finite in residual! and jvp!
                fill!(rst_e, zero(T))
                fill!(jvst_e, zero(T))
                T_sub = fill(nextfloat(zero(T)), sz_f)
                Magnetohydrodynamics._add_metriplectic_residual!(
                    rm_e, rst_e, rvp_e, m_v_ext, m_v_ext.dissipation, m_v_ext.diss_work,
                    ones(T, sz_f), zeros(T, sz_f), zeros(T, sz_d), zeros(T, sz_d),
                    ones(T, sz_f), T_sub, m_v_ext.work, T)
                Magnetohydrodynamics._add_metriplectic_jvp!(
                    jvm_e, jvst_e, jvvp_e, m_v_ext, m_v_ext.dissipation, m_v_ext.diss_work,
                    ones(T, sz_f), zeros(T, sz_f), zeros(T, sz_d), zeros(T, sz_d),
                    ones(T, sz_f), T_sub,
                    ones(T, sz_f), ones(T, sz_f), zeros(T, sz_d), ones(T, sz_d),
                    ones(T, sz_f), ones(T, sz_f), m_v_ext.work, T)
                @test all(isfinite, rst_e) && iszero(rst_e)
                @test all(isfinite, jvst_e) && iszero(jvst_e)

                # Non-finite tangents at zero flow and positive T propagate NaN into jvp!
                for bad in (T(NaN), T(Inf))
                    fill!(jvst_e, zero(T))
                    fill!(jvvp_e, zero(T))
                    Magnetohydrodynamics._add_metriplectic_jvp!(
                        jvm_e, jvst_e, jvvp_e, m_v_ext, m_v_ext.dissipation,
                        m_v_ext.diss_work,
                        ones(T, sz_f), zeros(T, sz_f), zeros(T, sz_d), zeros(T, sz_d),
                        ones(T, sz_f), ones(T, sz_f),
                        ones(T, sz_f), ones(T, sz_f), zeros(T, sz_d), fill(bad, sz_d),
                        ones(T, sz_f), ones(T, sz_f), m_v_ext.work, T)
                    @test any(isnan, jvst_e)

                    fill!(jvst_e, zero(T))
                    fill!(jvvp_e, zero(T))
                    Magnetohydrodynamics._add_metriplectic_jvp!(
                        jvm_e, jvst_e, jvvp_e, m_v_ext, m_v_ext.dissipation,
                        m_v_ext.diss_work,
                        ones(T, sz_f), zeros(T, sz_f), zeros(T, sz_d), zeros(T, sz_d),
                        ones(T, sz_f), ones(T, sz_f),
                        ones(T, sz_f), ones(T, sz_f), zeros(T, sz_d), ones(T, sz_d),
                        ones(T, sz_f), fill(bad, sz_f), m_v_ext.work, T)
                    @test any(isnan, jvst_e)
                end

                # Finite extreme-scale tangent that overflows deRZ alone at zero flow must
                # still propagate NaN into jvst_e
                if diss_ext isa NewtonianViscosity
                    dphi_rz = (floatmax(T) / convert(T, 500)) .*
                              ([convert(T, (-1)^i) for i in 1:sz_d[1]] *
                               convert.(T, [0.5, 1.0, 1.0, 0.5])')
                    @test all(isfinite, dphi_rz)
                    fill!(jvst_e, zero(T))
                    fill!(jvvp_e, zero(T))
                    Magnetohydrodynamics._add_metriplectic_jvp!(
                        jvm_e, jvst_e, jvvp_e, m_v_ext, m_v_ext.dissipation,
                        m_v_ext.diss_work,
                        ones(T, sz_f), zeros(T, sz_f), zeros(T, sz_d), zeros(T, sz_d),
                        ones(T, sz_f), ones(T, sz_f),
                        ones(T, sz_f), ones(T, sz_f), zeros(T, sz_d), dphi_rz,
                        ones(T, sz_f), ones(T, sz_f), m_v_ext.work, T)
                    @test any(isnan, jvst_e)
                end
            end
        end
    end

    @testset "MetriplecticMHDPreconditioner viscous Schur extension and 0-byte hot paths" begin
        for T in (Float64, Float32)
            # Constructor inference via compile-time JorekViscosity trait and inactive-JorekViscosity invariant
            mR_inf, mZ_inf = _mt2_meshes(T, 5, 4)
            mod_id_inf = MetriplecticMHDPotential(mR_inf, mZ_inf, 2)
            pc_id_inf = @inferred MetriplecticMHDPreconditioner(mod_id_inf)
            @test pc_id_inf.visc_data === nothing

            mod_od_inf = MetriplecticMHDPotential(
                mR_inf, mZ_inf, 2;
                dissipation = OnsagerDiffusion(convert(T, 0.01), convert(T, 0.005)))
            pc_od_inf = @inferred MetriplecticMHDPreconditioner(mod_od_inf)
            @test pc_od_inf.visc_data === nothing

            mod_nv_inf = MetriplecticMHDPotential(
                mR_inf, mZ_inf, 2;
                dissipation = CompositeDissipation(
                    OnsagerDiffusion(convert(T, 0.01), convert(T, 0.005)),
                    NewtonianViscosity(convert(T, 0.01), convert(T, 0.005))))
            pc_nv_inf = @inferred MetriplecticMHDPreconditioner(mod_nv_inf)
            @test pc_nv_inf.visc_data === nothing

            mod_jv_inf = MetriplecticMHDPotential(
                mR_inf, mZ_inf, 2; dissipation = JorekViscosity(convert(T, 0.02); order = 1))
            pc_jv_inf = @inferred MetriplecticMHDPreconditioner(mod_jv_inf)
            @test pc_jv_inf.visc_data !== nothing

            mod_cj_inf = MetriplecticMHDPotential(
                mR_inf, mZ_inf, 2;
                dissipation = CompositeDissipation(
                    OnsagerDiffusion(convert(T, 0.01), convert(T, 0.005)),
                    JorekViscosity(convert(T, 0.02); order = 1)))
            pc_cj_inf = @inferred MetriplecticMHDPreconditioner(mod_cj_inf)
            @test pc_cj_inf.visc_data !== nothing

            # No MetriplecticMHDPotential constructor stores an inactive JorekViscosity term
            mod_z_jv = MetriplecticMHDPotential(
                mR_inf, mZ_inf, 2; dissipation = JorekViscosity(zero(T)))
            @test mod_z_jv.dissipation === nothing
            @test (@inferred MetriplecticMHDPreconditioner(mod_z_jv)).visc_data === nothing

            mod_z_comp = MetriplecticMHDPotential(
                mR_inf, mZ_inf, 2;
                dissipation = CompositeDissipation(JorekViscosity(zero(T))))
            @test mod_z_comp.dissipation === nothing
            @test (@inferred MetriplecticMHDPreconditioner(mod_z_comp)).visc_data ===
                  nothing

            mod_z_mix = MetriplecticMHDPotential(
                mR_inf, mZ_inf, 2;
                dissipation = CompositeDissipation(
                    JorekViscosity(zero(T)),
                    OnsagerDiffusion(convert(T, 0.01), convert(T, 0.005))))
            @test mod_z_mix.dissipation isa CompositeDissipation
            @test !any(op -> op isa JorekViscosity, mod_z_mix.dissipation.operators)
            @test (@inferred MetriplecticMHDPreconditioner(mod_z_mix)).visc_data === nothing
            for graded in (false, true)
                mR, mZ = _mt2_meshes(T, 7, 5; graded = graded)
                for diss in Any[
                    JorekViscosity(convert(T, 0.02); order = 1),
                    JorekViscosity(convert(T, 1e-6); order = 2),
                    JorekViscosity(convert(T, 1e-18); order = 3),
                    CompositeDissipation(
                        JorekViscosity(convert(T, 0.02); order = 1),
                        OnsagerDiffusion(convert(T, 0.01), convert(T, 0.005)))
                ]
                    mod = MetriplecticMHDPotential(mR, mZ, 2; dissipation = diss)
                    _mt2_check_pc_visc(mod, diss, graded, T)
                end
            end

            # Stiff viscous DiscreteGradient step: preconditioned GMRES matches direct solver.
            nR_s, nZ_s = T === Float64 ? (7, 5) : (5, 4)
            mR_s, mZ_s = _mt2_meshes(T, nR_s, nZ_s)
            ls_dir = T === Float64 ? GeometricSolvers.UMFPACKFactorization() :
                     GeometricSolvers.LUFactorization()
            mod_stiff = MetriplecticMHDPotential(
                mR_s, mZ_s, 2; dissipation = JorekViscosity(convert(T, 0.05); order = 1))
            u_s0 = _mt2_nontrivial_state(mod_stiff; seed = 141)
            dt_s = convert(T, 0.05)
            f_tol = T === Float64 ? 1e-12 : 5.0f-6
            pc_s = MetriplecticMHDPreconditioner(mod_stiff)

            cache_lu = init_integrator(
                mod_stiff, DiscreteGradient(), u_s0, dt_s;
                linsolve = ls_dir,
                f_abstol = f_tol, f_reltol = f_tol)
            u_lu = copy(u_s0)
            res_lu = step!(u_lu, cache_lu)
            @test res_lu.code == GeometricSolvers.SUCCESS

            ls_pc = GeometricSolvers.GMRES(;
                maxiter = 80, restart = 40, flexible = true,
                preconditioner = pc_s,
                forcing = GeometricSolvers.EisenstatWalkerChoice2())
            cache_pc = init_integrator(
                mod_stiff, DiscreteGradient(), u_s0, dt_s;
                linsolve = ls_pc,
                f_abstol = f_tol, f_reltol = f_tol)
            u_pc = copy(u_s0)
            res_pc = step!(u_pc, cache_pc)
            @test res_pc.code == GeometricSolvers.SUCCESS
            @test norm(u_pc .- u_lu) <= (T === Float64 ? 1e-10 : 5.0f-4) * norm(u_lu)

            # ImplicitMidpoint with viscous MetriplecticMHDPreconditioner matches direct solver
            cache_im_lu = init_integrator(
                mod_stiff, ImplicitMidpoint(), u_s0, dt_s;
                linsolve = ls_dir,
                f_abstol = f_tol, f_reltol = f_tol)
            u_im_lu = copy(u_s0)
            res_im_lu = step!(u_im_lu, cache_im_lu)
            @test res_im_lu.code == GeometricSolvers.SUCCESS
            cache_im_pc = init_integrator(
                mod_stiff, ImplicitMidpoint(), u_s0, dt_s;
                linsolve = ls_pc,
                f_abstol = f_tol, f_reltol = f_tol)
            u_im_pc = copy(u_s0)
            res_im_pc = step!(u_im_pc, cache_im_pc)
            @test res_im_pc.code == GeometricSolvers.SUCCESS
            @test norm(u_im_pc .- u_im_lu) <=
                  (T === Float64 ? 1e-10 : 5.0f-4) * norm(u_im_lu)

            # Stiff order = 3 hyperviscosity (R0^8 * mu^6 scaling): preconditioned GMRES converges
            # and matches direct solver while unpreconditioned GMRES fails to converge.
            mR_k3, mZ_k3 = _mt2_meshes(T, 6, 5)
            eta_k3 = T === Float64 ? 1.0e-17 : 1.0f-19
            dt_k3 = T === Float64 ? 0.05 : 0.02f0
            f_ab_k3 = T === Float64 ? 1e-12 : 1.0f-5
            f_re_k3 = T === Float64 ? 1e-12 : 1.0f-4
            mod_k3 = MetriplecticMHDPotential(
                mR_k3, mZ_k3, 2; dissipation = JorekViscosity(eta_k3; order = 3))
            u_k3 = _mt2_nontrivial_state(mod_k3; seed = 143)
            mod_k2_cmp = MetriplecticMHDPotential(
                mR_k3, mZ_k3, 2; dissipation = JorekViscosity(eta_k3; order = 2))
            r_k3_cmp = zeros(T, state_length(mod_k3))
            r_k2_cmp = zeros(T, state_length(mod_k2_cmp))
            residual!(r_k3_cmp, mod_k3, u_k3)
            residual!(r_k2_cmp, mod_k2_cmp, u_k3)
            @test norm(r_k3_cmp .- r_k2_cmp) > convert(T, 0.5) * norm(r_k2_cmp)
            pc_k3 = MetriplecticMHDPreconditioner(mod_k3)
            ls_k3_pc = GeometricSolvers.GMRES(;
                maxiter = 100, restart = 50, flexible = true,
                preconditioner = pc_k3,
                forcing = GeometricSolvers.EisenstatWalkerChoice2())
            ls_k3_un = GeometricSolvers.GMRES(; maxiter = 10, restart = 10)
            cache_k3_lu = init_integrator(
                mod_k3, DiscreteGradient(), u_k3, dt_k3;
                linsolve = ls_dir,
                f_abstol = f_ab_k3, f_reltol = f_re_k3)
            u_k3_lu = copy(u_k3)
            res_k3_lu = step!(u_k3_lu, cache_k3_lu)
            @test res_k3_lu.code == GeometricSolvers.SUCCESS
            cache_k3_pc = init_integrator(
                mod_k3, DiscreteGradient(), u_k3, dt_k3;
                linsolve = ls_k3_pc,
                f_abstol = f_ab_k3, f_reltol = f_re_k3)
            u_k3_pc = copy(u_k3)
            res_k3_pc = step!(u_k3_pc, cache_k3_pc)
            @test res_k3_pc.code == GeometricSolvers.SUCCESS
            @test norm(u_k3_pc .- u_k3_lu) <=
                  (T === Float64 ? 1e-9 : 5.0f-4) * norm(u_k3_lu)
            cache_k3_un = init_integrator(
                mod_k3, DiscreteGradient(), u_k3, dt_k3;
                linsolve = ls_k3_un,
                f_abstol = f_ab_k3, f_reltol = f_re_k3, max_iterations = 5)
            u_k3_un = copy(u_k3)
            res_k3_un = step!(u_k3_un, cache_k3_un)
            @test res_k3_un.code != GeometricSolvers.SUCCESS

            # 0-byte hot-path allocation checks (skipped where a run forces --check-bounds=yes)
            if Base.JLOptions().check_bounds != 1
                mR_a, mZ_a = _mt2_meshes(T, 6, 5)
                u_ctrl = zeros(T, 8)
                @test min_allocated(collect, u_ctrl) > 0

                for diss in Any[
                    JorekViscosity(convert(T, 0.01); order = 1),
                    JorekViscosity(convert(T, 1e-6); order = 2),
                    NewtonianViscosity(convert(T, 0.01), convert(T, 0.01)),
                    OnsagerDiffusion(
                        convert(T, 0.02), convert(T, 0.01);
                        coupling = :type_a, cross_coupling = :fickian),
                    OnsagerDiffusion(
                        convert(T, 0.02), convert(T, 0.01);
                        coupling = :type_b, cross_coupling = :diagonal),
                    CompositeDissipation(
                        JorekViscosity(convert(T, 0.01); order = 1),
                        NewtonianViscosity(convert(T, 0.01), convert(T, 0.005)),
                        OnsagerDiffusion(
                            convert(T, 0.02), convert(T, 0.01);
                            coupling = :type_b, cross_coupling = :fickian))
                ]
                    mod_a = MetriplecticMHDPotential(mR_a, mZ_a, 2; dissipation = diss)
                    _mt2_check_allocs(
                        mod_a, T;
                        expect_step_success = !(diss isa JorekViscosity && diss.order == 2))
                end
            end
        end
    end
end
