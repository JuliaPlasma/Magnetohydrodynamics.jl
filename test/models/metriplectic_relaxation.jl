using ForwardDiff
using GeometricBase
using GeometricSolvers
using LinearAlgebra
using Magnetohydrodynamics
using Random
using SimpleSplines
using Test

function _alloc1(f::F, a::A) where {F, A}
    f(a)
    return @allocated f(a)
end

function _alloc2(f::F, a::A, b::B) where {F, A, B}
    f(a, b)
    return @allocated f(a, b)
end

function _alloc3(f::F, a::A, b::B, c::C) where {F, A, B, C}
    f(a, b, c)
    return @allocated f(a, b, c)
end

function _alloc4(f::F, a::A, b::B, c::C, d::D) where {F, A, B, C, D}
    f(a, b, c, d)
    return @allocated f(a, b, c, d)
end

function _alloc5(f::F, a::A, b::B, c::C, d::D, e::E) where {F, A, B, C, D, E}
    f(a, b, c, d, e)
    return @allocated f(a, b, c, d, e)
end

function _alloc6(f::F, a::A, b::B, c::C, d::D, e::E, g::G) where {F, A, B, C, D, E, G}
    f(a, b, c, d, e, g)
    return @allocated f(a, b, c, d, e, g)
end

function _make_mt_meshes(::Type{T}, nR::Int = 5, nZ::Int = 5) where {T}
    domR = convert(T, 9.5) .. convert(T, 10.5)
    domZ = convert(T, -0.5) .. convert(T, 0.5)
    return UniformMesh(nR, domR), UniformMesh(nZ, domZ)
end

function _make_mt_graded_meshes(::Type{T}, nR::Int = 5, nZ::Int = 5) where {T}
    domR = convert(T, 9.5) .. convert(T, 10.5)
    domZ = convert(T, -0.5) .. convert(T, 0.5)
    return GradedMesh(nR, domR), GradedMesh(nZ, domZ)
end

function _smooth_relax_blobs(::Type{T}) where {T}
    return (
        (convert(T, 9.85), convert(T, 0.08), convert(T, 0.19),
            convert(T, 0.6), convert(T, 3.0)),
        (convert(T, 10.18), convert(T, -0.11), convert(T, 0.16),
            convert(T, 0.35), convert(T, 1.5))
    )
end

# Non-trivial state with nonzero {varpi, phi} (asymmetric multi-mode streamfunction + blobs)
@noinline function _nontrivial_mt_state(model::MetriplecticMHDPotential{T};
        phi_amp = convert(T, 0.015)) where {T}
    u = blob_metriplectic_mhd(model; blobs = _smooth_relax_blobs(T), phi0 = zero(T))
    lay = model.layout
    fs_d = model.space.algebraic.phi
    R_q = model.R_q
    Z_q = model.Z_q
    L_R = model.R_max - model.R_min
    L_Z = model.Z_max - model.Z_min
    pi_T = convert(T, pi)
    Q_R, Q_Z = length(R_q), length(Z_q)

    phi_q = Matrix{T}(undef, Q_R, Q_Z)
    for j in 1:Q_Z, i in 1:Q_R

        ξ = (R_q[i] - model.R_min) / L_R
        η = (Z_q[j] - model.Z_min) / L_Z
        s1 = sin(pi_T * ξ) * sin(pi_T * η)
        s2 = sin(convert(T, 2) * pi_T * ξ) * sin(pi_T * η)
        s3 = sin(pi_T * ξ) * sin(convert(T, 2) * pi_T * η)
        val = phi_amp * (s1 + convert(T, 0.45) * s2 - convert(T, 0.35) * s3)
        phi_q[i, j] = val * fs_d.W_weighted[i, j]
    end
    p_c = field_view(u, lay, :phi)
    vp_c = field_view(u, lay, :varpi)
    m_c = field_view(u, lay, :m)
    SimpleSplines.mass_solve!(
        p_c, model.M_dir_mu, fs_d.X0 * phi_q * fs_d.Y0T, model.work.work_dir)
    Magnetohydrodynamics._mt_apply_S_m!(
        model.work.tmp_d, model, m_c, p_c, model.work; add = false)
    SimpleSplines.mass_solve!(
        vp_c, model.M_dir_mu, model.work.tmp_d, model.work.work_dir)
    project_constraints!(u, model)
    return u
end

# Reusable single-type functors (one specialization per precision across all testsets)
struct _TestAlphaFn{T <: AbstractFloat}
    mode::Symbol
    a0::T
end
function (f::_TestAlphaFn{T})(R, Z) where {T}
    if f.mode === :wall
        u = R - convert(T, 9.5)
        v = Z + convert(T, 0.5)
        pi_T = convert(T, pi)
        sR = sin(pi_T * u)
        sZ = sin(pi_T * v)
        return f.a0 * (sR * sR) * (sZ * sZ) * (one(T) + convert(T, 0.3) * cos(pi_T * u))
    elseif f.mode === :zero
        return zero(T)
    elseif f.mode === :neg_z
        return Z
    elseif f.mode === :neg_interior
        return (R > convert(T, 10.2) && Z > convert(T, 0.2)) ? -one(T) : one(T)
    elseif f.mode === :nan
        return convert(T, NaN)
    elseif f.mode === :inf
        return convert(T, Inf)
    else
        return true
    end
end

struct _TestSDCFn{T <: AbstractFloat}
    mode::Symbol
    c0::T
    beta::T
end
function (f::_TestSDCFn{T})(z) where {T}
    if f.mode === :eta
        return f.c0 * (one(T) + f.beta * z.phi + convert(T, 0.1) * z.T)
    elseif f.mode === :zb
        b = iszero(f.beta) ? convert(T, 1.5) : f.beta
        return f.c0 * (one(T) + b * z.phi + convert(T, 0.2) * z.n)
    elseif f.mode === :alpha
        return f.c0 *
               (one(T) + convert(T, 0.3) * tanh(convert(T, 0.01) * z.varpi) +
                convert(T, 0.5) * z.phi * z.phi)
    elseif f.mode === :zero
        return zero(z.T)
    elseif f.mode === :neg
        return -f.c0
    elseif f.mode === :nan
        return convert(T, NaN)
    else
        return true
    end
end

struct _TestCustomPot{T <: AbstractFloat}
    mode::Symbol
    c1::T
    c2::T
end
function (p::_TestCustomPot{T})(X, z) where {T}
    if p.mode === :quartic
        x2 = X[1] * X[1] + X[2] * X[2]
        t2 = z.T * z.T
        return convert(T, 0.5) * p.c1 * t2 * x2 + convert(T, 0.25) * p.c2 * t2 * x2 * x2
    elseif p.mode === :abs_varpi
        return p.c1 * (one(T) + abs(z.varpi)) * (X[1] * X[1] + X[2] * X[2])
    else
        return -(p.c1 * X[1] + p.c2 * X[2])
    end
end

struct _TestCustomGrad{T <: AbstractFloat}
    mode::Symbol
    c1::T
    c2::T
end
function _TestCustomGrad(c1::T, c2::T) where {T <: AbstractFloat}
    _TestCustomGrad{T}(:quartic, c1, c2)
end
function (g::_TestCustomGrad{T})(X, z) where {T}
    if g.mode === :quartic
        x2 = X[1] * X[1] + X[2] * X[2]
        factor = (z.T * z.T) * (g.c1 + g.c2 * x2)
        return (factor * X[1], factor * X[2])
    elseif g.mode === :abs_varpi
        factor = convert(T, 2) * g.c1 * (one(T) + abs(z.varpi))
        return (factor * X[1], factor * X[2])
    elseif g.mode === :bool_ret
        return (true, zero(T))
    elseif g.mode === :nan_ret
        return (convert(T, NaN), zero(T))
    else
        return (convert(T, Inf), zero(T))
    end
end

@noinline function _diss_tendency(model_diss::MetriplecticMHDPotential{T},
        model_ideal::MetriplecticMHDPotential{T}, u::Vector{T}) where {T}
    n = state_length(model_diss)
    lay = model_diss.layout
    m = field_view(u, lay, :m)
    st = field_view(u, lay, :stilde)
    vp = field_view(u, lay, :varpi)
    phi = field_view(u, lay, :phi)
    Magnetohydrodynamics._mt_compute_functional_derivs!(
        model_diss, m, st, phi, model_diss.work)
    rd = zeros(T, n)
    Magnetohydrodynamics._add_metriplectic_residual!(
        field_view(rd, lay, :m), field_view(rd, lay, :stilde), field_view(rd, lay, :varpi),
        model_diss, model_diss.dissipation, model_diss.diss_work,
        m, st, vp, phi, model_diss.work.H_m_hat, model_diss.work.T_hat, model_diss.work, T)
    # Cross-check against full residual! difference r(model_diss) - r(model_ideal)
    r_d = Vector{T}(undef, n)
    r_i = Vector{T}(undef, n)
    residual!(r_d, model_diss, u)
    residual!(r_i, model_ideal, u)
    sc = max(convert(T, norm(r_d)), convert(T, norm(r_i)), one(T))
    @test norm((r_d .- r_i) .- rd) <= convert(T, 32) * eps(T) * sc
    return rd
end

@noinline function _tendency_rates(model::MetriplecticMHDPotential{T}, u::Vector{T},
        r_d::Vector{T}) where {T}
    lay = model.layout
    m = field_view(u, lay, :m)
    st = field_view(u, lay, :stilde)
    phi = field_view(u, lay, :phi)
    Magnetohydrodynamics._mt_compute_functional_derivs!(model, m, st, phi, model.work)
    H_m_hat = copy(model.work.H_m_hat)
    T_hat = copy(model.work.T_hat)

    rm = field_view(r_d, lay, :m)
    rst = field_view(r_d, lay, :stilde)
    rvp = field_view(r_d, lay, :varpi)

    dH = convert(T, dot(phi, rvp) + dot(H_m_hat, rm) + dot(T_hat, rst))
    dH_scale = convert(T,
        sum(abs, phi .* rvp) + sum(abs, H_m_hat .* rm) + sum(abs, T_hat .* rst))
    dM = convert(T, sum(rm))
    dM_scale = convert(T, sum(abs, rm))
    dS = convert(T, sum(rst))
    dS_scale = convert(T, sum(abs, rst))
    return (; dH, dH_scale, dM, dM_scale, dS, dS_scale)
end

@noinline function _t_parity_error(model_diss::MetriplecticMHDPotential{T},
        model_ideal::MetriplecticMHDPotential{T}, u::Vector{T}) where {T}
    rd_u = _diss_tendency(model_diss, model_ideal, u)
    u_rev = time_reversal(model_diss, u)
    rd_Tu = _diss_tendency(model_diss, model_ideal, u_rev)
    Trd_u = time_reversal(model_diss, rd_u)
    lay = model_diss.layout
    n_dyn = length(field_view(rd_u, lay, :m)) +
            length(field_view(rd_u, lay, :stilde)) +
            length(field_view(rd_u, lay, :varpi))
    err = convert(T, norm(view(Trd_u, 1:n_dyn) .- view(rd_Tu, 1:n_dyn)))
    sc = max(convert(T, norm(view(rd_u, 1:n_dyn))), convert(T, norm(view(rd_Tu, 1:n_dyn))),
        one(T))
    return err, sc
end

@noinline function _check_forwarddiff_res_jvp(
        model::MetriplecticMHDPotential{T}, u::Vector{T}, v::Vector{T}) where {T}
    n = state_length(model)
    tol = convert(T, 8) * eps(T)
    Jv_an = Vector{T}(undef, n)
    jvp!(Jv_an, model, u, v)
    @test eltype(Jv_an) === T
    Jv_ad = ForwardDiff.derivative(zero(T)) do eps_val
        r_eps = Vector{typeof(eps_val)}(undef, n)
        residual!(r_eps, model, u .+ eps_val .* v)
        return r_eps
    end
    @test eltype(Jv_ad) === T
    jvp_scale = max(convert(T, norm(Jv_an)), convert(T, norm(Jv_ad)), one(T))
    @test norm(Jv_an .- Jv_ad) <= tol * jvp_scale
    return nothing
end

@noinline function _check_forwarddiff_dg_jvp(
        model::MetriplecticMHDPotential{T}, u::Vector{T}, u_next::Vector{T},
        v::Vector{T}, dt::T) where {T}
    n = state_length(model)
    tol = convert(T, 8) * eps(T)
    dgJv_an = Vector{T}(undef, n)
    Magnetohydrodynamics.dg_jvp!(dgJv_an, model, u, u_next, v, dt)
    @test eltype(dgJv_an) === T
    dgJv_ad = ForwardDiff.derivative(zero(T)) do eps_val
        F_eps = Vector{typeof(eps_val)}(undef, n)
        Magnetohydrodynamics.dg_residual!(F_eps, model, u, u_next .+ eps_val .* v, dt)
        return F_eps
    end
    @test eltype(dgJv_ad) === T
    dg_scale = max(convert(T, norm(dgJv_an)), convert(T, norm(dgJv_ad)), one(T))
    @test norm(dgJv_an .- dgJv_ad) <= tol * dg_scale
    return nothing
end

@noinline function _check_forwarddiff_jvp(model::MetriplecticMHDPotential{T},
        u::Vector{T}, u_next::Vector{T}, v::Vector{T}, dt::T) where {T}
    _check_forwarddiff_res_jvp(model, u, v)
    _check_forwarddiff_dg_jvp(model, u, u_next, v, dt)
    return nothing
end

function _det_perturbation(model::MetriplecticMHDPotential{T}, seed::Int) where {T}
    rng = MersenneTwister(seed)
    n = state_length(model)
    v = T[convert(T, randn(rng)) for _ in 1:n]
    v ./= convert(T, norm(v))
    return v
end

@noinline function _make_dg_cache(
        model::MetriplecticMHDPotential{T}, u::Vector{T}, dt::T) where {T}
    pc = MetriplecticMHDPreconditioner(model)
    f_tol = T === Float64 ? 1e-12 : 2.0f-5
    ls = GeometricSolvers.GMRES(;
        maxiter = 100, restart = 50, flexible = true,
        preconditioner = pc, forcing = GeometricSolvers.EisenstatWalkerChoice2())
    return init_integrator(
        model, DiscreteGradient(), u, dt; linsolve = ls, f_abstol = f_tol)
end

@noinline function _check_throws(re::Regex, @nospecialize(f))
    @test_throws re f()
    return nothing
end

@noinline function _check_zero_residual_match(
        model_z::MetriplecticMHDPotential{T},
        model_ideal::MetriplecticMHDPotential{T},
        u::Vector{T}, v::Vector{T}; check_jvp::Bool = false
) where {T <: AbstractFloat}
    r_id = Vector{T}(undef, state_length(model_ideal))
    r_z = Vector{T}(undef, state_length(model_z))
    residual!(r_id, model_ideal, u)
    residual!(r_z, model_z, u)
    @test r_z == r_id
    if check_jvp
        Jv_id = Vector{T}(undef, state_length(model_ideal))
        Jv_z = Vector{T}(undef, state_length(model_z))
        jvp!(Jv_id, model_ideal, u, v)
        jvp!(Jv_z, model_z, u, v)
        @test Jv_z == Jv_id
    end
    return nothing
end

# ---------------------------------------------------------------------------
# 1. MetriplecticDoubleBracket (MDB)
# ---------------------------------------------------------------------------
function _test_mdb_validation(::Type{T}) where {T <: AbstractFloat}
    mR, mZ = _make_mt_meshes(T, 5, 5)
    model_ideal = MetriplecticMHDPotential(mR, mZ, 2)

    d_int = MetriplecticDoubleBracket(0)
    @test eltype(d_int) === Float64 && iszero(d_int.alpha)
    d_neg0 = MetriplecticDoubleBracket(-zero(T))
    @test eltype(d_neg0) === T && iszero(d_neg0.alpha) && !signbit(d_neg0.alpha)
    d_rat = MetriplecticDoubleBracket(1 // 20)
    @test eltype(d_rat) === Float64 && d_rat.alpha ≈ 0.05
    d_typed = MetriplecticDoubleBracket{T}(1 // 10)
    @test eltype(d_typed) === T && d_typed.alpha == convert(T, 1 // 10)
    for a_ok in (nextfloat(zero(T)), floatmin(T), eps(T), one(T),
        floatmax(T) / convert(T, 2), floatmax(T))
        da = MetriplecticDoubleBracket(a_ok)
        @test eltype(da) === T && da.alpha == a_ok
    end
    @test MetriplecticDoubleBracket(convert(T, 0.1)) ==
          MetriplecticDoubleBracket(convert(T, 0.1))
    @test hash(MetriplecticDoubleBracket(convert(T, 0.1))) ==
          hash(MetriplecticDoubleBracket(convert(T, 0.1)))

    re_a = r"^ArgumentError: MetriplecticDoubleBracket: alpha must be"
    _check_throws(re_a, () -> MetriplecticDoubleBracket(-convert(T, 0.01)))
    _check_throws(re_a, () -> MetriplecticDoubleBracket(T(NaN)))
    _check_throws(re_a, () -> MetriplecticDoubleBracket(T(Inf)))
    _check_throws(re_a, () -> MetriplecticDoubleBracket(-T(Inf)))
    _check_throws(re_a, () -> MetriplecticDoubleBracket(true))
    _check_throws(re_a, () -> MetriplecticDoubleBracket(false))
    _check_throws(re_a, () -> MetriplecticDoubleBracket("bad"))
    _check_throws(re_a, () -> MetriplecticDoubleBracket(nothing))
    _check_throws(
        r"^ArgumentError: MetriplecticDoubleBracket: callable alpha must accept",
        () -> MetriplecticDoubleBracket(x -> x))
    _check_throws(
        r"^ArgumentError: MetriplecticDoubleBracket: type parameter T must be a concrete",
        () -> MetriplecticDoubleBracket{AbstractFloat}(0.1))

    if T === Float32
        _check_throws(
            r"^ArgumentError: MetriplecticDoubleBracket: alpha overflows in Float32",
            () -> MetriplecticMHDPotential(mR, mZ, 2; dissipation = MetriplecticDoubleBracket(1e300)))
        _check_throws(
            r"^ArgumentError: MetriplecticDoubleBracket: positive alpha underflows to zero in Float32",
            () -> MetriplecticMHDPotential(mR, mZ, 2; dissipation = MetriplecticDoubleBracket(1e-300)))
        m_mix = MetriplecticMHDPotential(
            mR, mZ, 2; dissipation = MetriplecticDoubleBracket(2e-6))
        @test eltype(m_mix.dissipation) === Float32
    end

    # Spatially varying alpha(R, Z) < 0 or non-finite or Bool on any quadrature node throws ArgumentError
    re_az = r"^ArgumentError: MetriplecticDoubleBracket: alpha\(R, Z\) must return a finite Real >= 0"
    for bad_mode in (:neg_z, :neg_interior, :nan, :inf, :bool)
        _check_throws(
            re_az,
            () -> MetriplecticMHDPotential(
                mR, mZ, 2;
                dissipation = MetriplecticDoubleBracket(_TestAlphaFn(bad_mode, one(T)))))
    end

    # alpha == 0 short-circuits bit-for-bit to ideal dynamics
    model_zero = MetriplecticMHDPotential(
        mR, mZ, 2; dissipation = MetriplecticDoubleBracket(zero(T)))
    @test model_zero.dissipation === nothing
    @test model_zero.diss_work === nothing
    u = _nontrivial_mt_state(model_ideal)
    v = _det_perturbation(model_ideal, 101)
    _check_zero_residual_match(model_zero, model_ideal, u, v; check_jvp = true)

    # Spatially varying identically-zero alpha(R, Z) = 0 also matches ideal bit-for-bit
    model_zfn = MetriplecticMHDPotential(
        mR, mZ, 2;
        dissipation = MetriplecticDoubleBracket(_TestAlphaFn(:zero, zero(T))))
    _check_zero_residual_match(model_zfn, model_ideal, u, v; check_jvp = true)
end

@noinline function _test_mdb_case_concrete(model::MetriplecticMHDPotential{T},
        model_ideal::MetriplecticMHDPotential{T},
        u::Vector{T}, v::Vector{T}) where {T <: AbstractFloat}
    tol = convert(T, 32) * eps(T)
    rd = _diss_tendency(model, model_ideal, u)
    @test eltype(rd) === T
    rates = _tendency_rates(model, u, rd)

    @test rates.dH_scale > zero(T)
    @test abs(rates.dH) <= tol * rates.dH_scale
    @test iszero(rates.dM_scale)
    @test rates.dS > zero(T)

    tp_err, tp_sc = _t_parity_error(model, model_ideal, u)
    @test tp_err <= tol * tp_sc

    u_eq = blob_metriplectic_mhd(model; blobs = _smooth_relax_blobs(T), phi0 = zero(T))
    rd_eq = _diss_tendency(model, model_ideal, u_eq)
    @test all(isfinite, rd_eq)
    @test iszero(norm(rd_eq))

    u_nan = copy(u)
    u_nan[1] = T(NaN)
    r_nan = Vector{T}(undef, state_length(model))
    residual!(r_nan, model, u_nan)
    @test any(isnan, r_nan)

    dt = convert(T, 0.01)
    cache = _make_dg_cache(model, u, dt)
    inv0 = invariants(model, u)
    u_step = copy(u)
    for _ in 1:2
        @test step!(u_step, cache).code == GeometricSolvers.SUCCESS
    end
    inv1 = invariants(model, u_step)
    @test eltype(u_step) === T
    @test u_step != u
    dg_tol = T === Float64 ? 1e-11 : 2.0f-4
    @test abs(inv1.energy - inv0.energy) <= dg_tol * abs(inv0.energy)
    @test abs(inv1.mass - inv0.mass) <= dg_tol * abs(inv0.mass)
    @test abs(inv1.m_l2 - inv0.m_l2) <= dg_tol * abs(inv0.m_l2)
    @test inv1.entropy > inv0.entropy

    _check_forwarddiff_jvp(model, u, u_step, v, dt)
    return nothing
end

function _test_mdb_case(model_ideal::MetriplecticMHDPotential{T}, diss,
        mR, mZ, u::Vector{T}, v::Vector{T}) where {T <: AbstractFloat}
    model = MetriplecticMHDPotential(mR, mZ, 2; dissipation = diss)
    return _test_mdb_case_concrete(model, model_ideal, u, v)
end

function _test_degree_conservation(mp::MetriplecticMHDPotential{T},
        mp_id::MetriplecticMHDPotential{T}, check_dM::Bool) where {T <: AbstractFloat}
    up = _nontrivial_mt_state(mp_id)
    rdp = _diss_tendency(mp, mp_id, up)
    ratesp = _tendency_rates(mp, up, rdp)
    @test abs(ratesp.dH) <= convert(T, 64) * eps(T) * ratesp.dH_scale
    if check_dM
        @test abs(ratesp.dM) <= convert(T, 64) * eps(T) * ratesp.dM_scale
    end
    @test ratesp.dS > zero(T)
    return nothing
end

function _test_mdb_laws(::Type{T}) where {T <: AbstractFloat}
    mR, mZ = _make_mt_meshes(T, 5, 5)
    model_ideal = MetriplecticMHDPotential(mR, mZ, 2)
    u = _nontrivial_mt_state(model_ideal)
    v = _det_perturbation(model_ideal, 202)
    _test_mdb_case(model_ideal, MetriplecticDoubleBracket(convert(T, 2e-6)), mR, mZ, u, v)
    _test_mdb_case(
        model_ideal, MetriplecticDoubleBracket(_TestAlphaFn(:wall, convert(T, 1e-5))),
        mR, mZ, u, v)

    for p_deg in 1:4
        mRp, mZp = _make_mt_meshes(T, 4, 4)
        mp = MetriplecticMHDPotential(
            mRp, mZp, p_deg;
            dissipation = MetriplecticDoubleBracket(convert(T, 2e-6)))
        mp_id = MetriplecticMHDPotential(mRp, mZp, p_deg)
        _test_degree_conservation(mp, mp_id, false)
    end
end

function _test_mdb_vorticity(::Type{T}) where {T <: AbstractFloat}
    mR, mZ = _make_mt_meshes(T, 10, 10)
    model_id = MetriplecticMHDPotential(mR, mZ, 3)
    fs_f = model_id.space.dynamical.m
    fs_d = model_id.space.algebraic.phi
    R_q = model_id.R_q
    Z_q = model_id.Z_q
    L_R = model_id.R_max - model_id.R_min
    L_Z = model_id.Z_max - model_id.Z_min
    pi_T = convert(T, pi)
    Q_R, Q_Z = length(R_q), length(Z_q)

    vp_load = Matrix{T}(undef, Q_R, Q_Z)
    phi_load = Matrix{T}(undef, Q_R, Q_Z)
    for j in 1:Q_Z, i in 1:Q_R

        ξ = (R_q[i] - model_id.R_min) / L_R
        η = (Z_q[j] - model_id.Z_min) / L_Z
        wval = convert(T, 0.5) +
               convert(T, 0.4) * cos(convert(T, 2) * pi_T * ξ) * cos(pi_T * η) +
               convert(T, 0.1) * cos(pi_T * ξ) * cos(convert(T, 2) * pi_T * η)
        pval = sin(pi_T * ξ) * sin(pi_T * η) * (one(T) + convert(T, 0.3) * ξ)
        vp_load[i, j] = wval * fs_f.W_weighted[i, j]
        phi_load[i, j] = pval * fs_d.W_weighted[i, j]
    end
    vp_free = Matrix{T}(undef, size(fs_f)...)
    phi_dir = Matrix{T}(undef, size(fs_d)...)
    SimpleSplines.mass_solve!(
        vp_free, model_id.M_free_mu, fs_f.X0 * vp_load * fs_f.Y0T, model_id.work.work_free)
    SimpleSplines.mass_solve!(
        phi_dir, model_id.M_dir_mu, fs_d.X0 * phi_load * fs_d.Y0T, model_id.work.work_dir)

    vp_q = fs_f.X0T * vp_free * fs_f.Y0
    vp_R = fs_f.X1T * vp_free * fs_f.Y0
    vp_Z = fs_f.X0T * vp_free * fs_f.Y1
    p_R = fs_d.X1T * phi_dir * fs_d.Y0
    p_Z = fs_d.X0T * phi_dir * fs_d.Y1
    Q_q = [R_q[i] * (vp_R[i, j] * p_Z[i, j] - vp_Z[i, j] * p_R[i, j])
           for i in 1:Q_R, j in 1:Q_Z]
    gprime = @. vp_q + vp_q * vp_q

    function strong_vorticity_functional_rate(mdb::MetriplecticDoubleBracket)
        h_load = Matrix{T}(undef, Q_R, Q_Z)
        for j in 1:Q_Z, i in 1:Q_R

            aval = mdb.alpha isa Real ? convert(T, mdb.alpha) :
                   convert(T, mdb.alpha(R_q[i], Z_q[j]))
            h_load[i, j] = (aval * Q_q[i, j]) * fs_f.W_weighted[i, j]
        end
        h_c = Matrix{T}(undef, size(fs_f)...)
        SimpleSplines.mass_solve!(
            h_c, model_id.M_free_mu, fs_f.X0 * h_load * fs_f.Y0T, model_id.work.work_free)
        h_R = fs_f.X1T * h_c * fs_f.Y0
        h_Z = fs_f.X0T * h_c * fs_f.Y1
        rate = zero(T)
        scale = zero(T)
        for j in 1:Q_Z, i in 1:Q_R

            br_val = R_q[i] * (vp_R[i, j] * h_Z[i, j] - vp_Z[i, j] * h_R[i, j])
            term = fs_f.W_weighted[i, j] * gprime[i, j] * br_val
            rate += term
            scale += abs(term)
        end
        return rate, scale
    end

    mdb_wall = MetriplecticDoubleBracket(_TestAlphaFn(:wall, convert(T, 0.05)))
    rate0, scale0 = strong_vorticity_functional_rate(mdb_wall)
    @test scale0 > zero(T)
    @test abs(rate0) < convert(T, 5e-3) * scale0

    # FAILING CONTROL: constant alpha > 0 breaks conservation of int g(varpi) dmu
    mdb_const = MetriplecticDoubleBracket(convert(T, 0.05))
    rate1, scale1 = strong_vorticity_functional_rate(mdb_const)
    @test abs(rate1) > convert(T, 0.5) * scale1
    @test abs(rate1) / scale1 > convert(T, 100) * (abs(rate0) / scale0)

    model_mdb = MetriplecticMHDPotential(mR, mZ, 3; dissipation = mdb_wall)
    model_mdb_const = MetriplecticMHDPotential(mR, mZ, 3; dissipation = mdb_const)
    model_mdb_corner = MetriplecticMHDPotential(
        mR, mZ, 3; dissipation = MetriplecticDoubleBracket(mdb_wall.alpha(R_q[1], Z_q[1])))
    _check_mdb_enstrophy_and_mu1(model_mdb, model_mdb_const, model_mdb_corner, model_id)
end

function _check_mdb_enstrophy_and_mu1(
        model_mdb::MetriplecticMHDPotential{T},
        model_mdb_const::MetriplecticMHDPotential{T},
        model_mdb_corner::MetriplecticMHDPotential{T},
        model_id::MetriplecticMHDPotential{T}
) where {T <: AbstractFloat}
    u = _nontrivial_mt_state(model_id)
    rd = _diss_tendency(model_mdb, model_id, u)
    rd_const = _diss_tendency(model_mdb_const, model_id, u)
    rd_corner = _diss_tendency(model_mdb_corner, model_id, u)
    lay = model_mdb.layout
    vp = field_view(u, lay, :varpi)
    rvp = field_view(rd, lay, :varpi)
    rvp_const = field_view(rd_const, lay, :varpi)
    rvp_corner = field_view(rd_corner, lay, :varpi)
    enstrophy_rate = abs(convert(T, dot(vp, rvp)))
    enstrophy_scale = max(convert(T, norm(vp) * norm(rvp)), one(T))
    @test enstrophy_rate <= convert(T, 32) * eps(T) * enstrophy_scale

    # Spatially varying alpha(R, Z) differs from constant corner value via residual!
    @test norm(rvp .- rvp_corner) > convert(T, 0.5) * norm(rvp)

    # Residual-level vorticity integral int varpi dmu: wall-vanishing vs constant alpha
    fs_d = model_id.space.algebraic.phi
    iota_d = fs_d.X0 * fs_d.W_weighted * fs_d.Y0T
    g1_wall = abs(convert(T, dot(iota_d, rvp))) /
              max(convert(T, norm(iota_d) * norm(rvp)), one(T))
    g1_const = abs(convert(T, dot(iota_d, rvp_const))) /
               max(convert(T, norm(iota_d) * norm(rvp_const)), one(T))
    @test g1_const > convert(T, 5) * g1_wall

    # Failing control: pure energy-losing double-bracket loses energy
    phi = field_view(u, lay, :phi)
    dH_pure_db = convert(T, dot(phi, rvp))
    @test dH_pure_db < -convert(T, 1e-10) * max(convert(T, norm(phi) * norm(rvp)), one(T))
    return nothing
end

@testset "MetriplecticDoubleBracket" begin
    @testset "Constructor validation, edge guards, and alpha = 0 short-circuit" begin
        _test_mdb_validation(Float64)
        _test_mdb_validation(Float32)
    end
    @testset "Thermodynamic laws, T-parity, equilibrium, non-finite propagation, and DiscreteGradient" begin
        _test_mdb_laws(Float64)
        _test_mdb_laws(Float32)
    end
    @testset "Vorticity functionals int g(varpi) dmu: wall-vanishing vs constant alpha & pure DB control" begin
        _test_mdb_vorticity(Float64)
        _test_mdb_vorticity(Float32)
    end
end

# ---------------------------------------------------------------------------
# 2. GlobalRelaxation (Global Cauchy-Schwarz bracket)
# ---------------------------------------------------------------------------
function _test_global_validation(::Type{T}) where {T <: AbstractFloat}
    mR, mZ = _make_mt_meshes(T, 5, 5)
    model_ideal = MetriplecticMHDPotential(mR, mZ, 2)

    g_mu = GlobalRelaxation(convert(T, 0.1))
    @test eltype(g_mu) === T && g_mu.weight === :mu
    g_V = GlobalRelaxation(convert(T, 0.1); weight = :V)
    @test eltype(g_V) === T && g_V.weight === :V
    g_neg0 = GlobalRelaxation(-zero(T))
    @test eltype(g_neg0) === T && iszero(g_neg0.gamma0) && !signbit(g_neg0.gamma0)
    g_typed = GlobalRelaxation{T}(1 // 10; weight = :V)
    @test eltype(g_typed) === T && g_typed.weight === :V
    @test g_mu == GlobalRelaxation(convert(T, 0.1); weight = :mu)
    @test hash(g_mu) == hash(GlobalRelaxation(convert(T, 0.1); weight = :mu))
    @test g_mu != g_V

    re_g = r"^ArgumentError: GlobalRelaxation: gamma0 must be"
    _check_throws(re_g, () -> GlobalRelaxation(-convert(T, 0.01)))
    _check_throws(re_g, () -> GlobalRelaxation(T(NaN)))
    _check_throws(re_g, () -> GlobalRelaxation(T(Inf)))
    _check_throws(re_g, () -> GlobalRelaxation(-T(Inf)))
    _check_throws(re_g, () -> GlobalRelaxation(true))
    _check_throws(re_g, () -> GlobalRelaxation(false))
    re_w = r"^ArgumentError: GlobalRelaxation: weight must be :mu or :V"
    _check_throws(re_w, () -> GlobalRelaxation(convert(T, 0.1); weight = :bad))
    _check_throws(re_w, () -> GlobalRelaxation(zero(T); weight = :bad))
    _check_throws(re_w, () -> GlobalRelaxation(convert(T, 0.1); weight = "mu"))
    _check_throws(re_w, () -> GlobalRelaxation{T}(convert(T, 0.1); weight = 1))
    _check_throws(
        r"^ArgumentError: GlobalRelaxation: type parameter T must be a concrete",
        () -> GlobalRelaxation{AbstractFloat}(0.1))

    if T === Float32
        _check_throws(
            r"^ArgumentError: GlobalRelaxation: gamma0 overflows in Float32",
            () -> MetriplecticMHDPotential(mR, mZ, 2; dissipation = GlobalRelaxation(1e300)))
        _check_throws(
            r"^ArgumentError: GlobalRelaxation: positive gamma0 underflows to zero in Float32",
            () -> MetriplecticMHDPotential(mR, mZ, 2; dissipation = GlobalRelaxation(1e-300)))
    end

    model_zero = MetriplecticMHDPotential(
        mR, mZ, 2; dissipation = GlobalRelaxation(zero(T)))
    @test model_zero.dissipation === nothing
    @test model_zero.diss_work === nothing
    u = _nontrivial_mt_state(model_ideal)
    v = _det_perturbation(model_ideal, 102)
    _check_zero_residual_match(model_zero, model_ideal, u, v; check_jvp = true)
end

@noinline function _test_global_case_concrete(model::MetriplecticMHDPotential{T},
        model_ideal::MetriplecticMHDPotential{T},
        u::Vector{T}, v::Vector{T}) where {T <: AbstractFloat}
    tol = convert(T, 64) * eps(T)
    rd = _diss_tendency(model, model_ideal, u)
    @test eltype(rd) === T
    rates = _tendency_rates(model, u, rd)

    @test rates.dH_scale > zero(T)
    @test rates.dM_scale > zero(T)
    @test abs(rates.dH) <= tol * rates.dH_scale
    @test abs(rates.dM) <= tol * rates.dM_scale
    @test rates.dS > zero(T)

    tp_err, tp_sc = _t_parity_error(model, model_ideal, u)
    @test tp_err <= tol * tp_sc

    u_eq = blob_metriplectic_mhd(model; blobs = (), phi0 = zero(T))
    rd_eq = _diss_tendency(model, model_ideal, u_eq)
    @test all(isfinite, rd_eq)
    @test norm(rd_eq) <= convert(T, 128) * eps(T) * max(norm(u_eq), one(T))

    u_nan = copy(u)
    u_nan[end] = T(NaN)
    r_nan = Vector{T}(undef, state_length(model))
    residual!(r_nan, model, u_nan)
    @test any(isnan, r_nan)

    dt = convert(T, 0.02)
    cache = _make_dg_cache(model, u, dt)
    inv_prev = invariants(model, u)
    u_cur = copy(u)
    for _ in 1:3
        @test step!(u_cur, cache).code == GeometricSolvers.SUCCESS
        inv_cur = invariants(model, u_cur)
        dg_tol = T === Float64 ? 1e-11 : 2.0f-4
        @test abs(inv_cur.energy - inv_prev.energy) <= dg_tol * abs(inv_prev.energy)
        @test abs(inv_cur.mass - inv_prev.mass) <= dg_tol * abs(inv_prev.mass)
        @test inv_cur.entropy > inv_prev.entropy
        inv_prev = inv_cur
    end
    _check_forwarddiff_jvp(model, u, u_cur, v, dt)
    return nothing
end

function _test_global_laws(::Type{T}) where {T <: AbstractFloat}
    mR, mZ = _make_mt_meshes(T, 5, 5)
    model_ideal = MetriplecticMHDPotential(mR, mZ, 2)
    u = _nontrivial_mt_state(model_ideal)
    v = _det_perturbation(model_ideal, 303)

    for wt in (:mu, :V)
        gamma0 = wt === :mu ? convert(T, 0.5) : convert(T, 5e-5)
        model = MetriplecticMHDPotential(
            mR, mZ, 2; dissipation = GlobalRelaxation(gamma0; weight = wt))
        _test_global_case_concrete(model, model_ideal, u, v)
    end

    # :mu and :V inner-product weights produce distinct relaxation tendencies
    m_mu_cmp = MetriplecticMHDPotential(
        mR, mZ, 2; dissipation = GlobalRelaxation(convert(T, 0.5); weight = :mu))
    m_V_cmp = MetriplecticMHDPotential(
        mR, mZ, 2; dissipation = GlobalRelaxation(convert(T, 0.5); weight = :V))
    rd_mu_cmp = _diss_tendency(m_mu_cmp, model_ideal, u)
    rd_V_cmp = _diss_tendency(m_V_cmp, model_ideal, u)
    @test norm(rd_V_cmp .- rd_mu_cmp) > convert(T, 1e-3) * norm(rd_mu_cmp)

    # Failing control: unprojected mass slot breaks mass conservation
    lay = model_ideal.layout
    Magnetohydrodynamics._mt_compute_functional_derivs!(
        model_ideal, field_view(u, lay, :m), field_view(u, lay, :stilde),
        field_view(u, lay, :phi), model_ideal.work)
    b_val = convert(T, dot(model_ideal.iota_free_mu, model_ideal.work.T_hat))
    unproj_m_rate = abs(convert(T,
        convert(T, 0.5) * b_val *
        dot(model_ideal.iota_free_mu, model_ideal.work.H_m_hat)))
    @test unproj_m_rate > convert(T, 1e-3)

    for p_deg in 1:4
        mRp, mZp = _make_mt_meshes(T, 4, 4)
        mp = MetriplecticMHDPotential(
            mRp, mZp, p_deg;
            dissipation = GlobalRelaxation(convert(T, 0.5); weight = :mu))
        mp_id = MetriplecticMHDPotential(mRp, mZp, p_deg)
        _test_degree_conservation(mp, mp_id, true)
    end
end

@testset "GlobalRelaxation" begin
    @testset "Constructor validation, weight options, and gamma0 = 0 short-circuit" begin
        _test_global_validation(Float64)
        _test_global_validation(Float32)
    end
    @testset "Conservation, monotonic entropy increase, equilibrium, mass-projection control, and JVP" begin
        _test_global_laws(Float64)
        _test_global_laws(Float32)
    end
end

# ---------------------------------------------------------------------------
# 3. StateDependentClosure with algebraic T-even symmetrization
# ---------------------------------------------------------------------------
function _check_residual_finite(model::MetriplecticMHDPotential{T}, u::Vector{T}) where {
        T <: AbstractFloat}
    r = Vector{T}(undef, state_length(model))
    residual!(r, model, u)
    @test all(isfinite, r)
    return nothing
end

function _check_residual_throws(re::Regex, model::MetriplecticMHDPotential{T},
        u::Vector{T}) where {T <: AbstractFloat}
    r = Vector{T}(undef, state_length(model))
    _check_throws(re, () -> residual!(r, model, u))
    return nothing
end

function _test_sdc_validation(::Type{T}) where {T <: AbstractFloat}
    mR, mZ = _make_mt_meshes(T, 5, 5)
    model_ideal = MetriplecticMHDPotential(mR, mZ, 2)

    c_empty = StateDependentClosure()
    m_empty = MetriplecticMHDPotential(mR, mZ, 2; dissipation = c_empty)
    @test m_empty.dissipation === nothing
    @test m_empty.diss_work === nothing

    _check_throws(
        r"^ArgumentError: StateDependentClosure: eta must be nothing or a callable",
        () -> StateDependentClosure(eta = convert(T, 0.01)))
    _check_throws(
        r"^ArgumentError: StateDependentClosure: zeta_b must be nothing or a callable",
        () -> StateDependentClosure(zeta_b = true))
    _check_throws(
        r"^ArgumentError: StateDependentClosure: alpha must be nothing or a callable",
        () -> StateDependentClosure(alpha = "bad"))
    re_sym = r"^ArgumentError: StateDependentClosure: symmetrize must be a Bool"
    _check_throws(re_sym, () -> StateDependentClosure(; symmetrize = 1))
    _check_throws(re_sym, () -> StateDependentClosure(nothing, nothing, nothing; symmetrize = "true"))

    # Shear viscosity eta requires p >= 2 (throws ArgumentError at p = 1)
    zero_sdc = _TestSDCFn(:zero, zero(T), zero(T))
    _check_throws(
        r"^ArgumentError: StateDependentClosure: shear viscosity eta requires spline degree p >= 2",
        () -> MetriplecticMHDPotential(
            mR, mZ, 1;
            dissipation = StateDependentClosure(
                eta = _TestSDCFn(:eta, convert(T, 1e-4), convert(T, 2.0)),
                zeta_b = zero_sdc, alpha = zero_sdc)))

    # zeta_b-only and alpha-only work at p = 1
    m_p1 = MetriplecticMHDPotential(
        mR, mZ, 1;
        dissipation = StateDependentClosure(
            zeta_b = _TestSDCFn(:zb, convert(T, 1e-4), zero(T)),
            alpha = _TestSDCFn(:alpha, convert(T, 2e-6), zero(T))))
    u_p1 = _nontrivial_mt_state(MetriplecticMHDPotential(mR, mZ, 1))
    _check_residual_finite(m_p1, u_p1)

    # Negative / non-finite / Bool return at background throws ArgumentError
    _check_throws(
        r"^ArgumentError: StateDependentClosure: eta\(z\) must return a finite Real >= 0",
        () -> MetriplecticMHDPotential(
            mR, mZ, 2;
            dissipation = StateDependentClosure(
                eta = _TestSDCFn(:neg, convert(T, 0.01), zero(T)),
                zeta_b = zero_sdc, alpha = zero_sdc)))
    _check_throws(
        r"^ArgumentError: StateDependentClosure: zeta_b\(z\) must return a finite Real >= 0",
        () -> MetriplecticMHDPotential(
            mR, mZ, 2;
            dissipation = StateDependentClosure(
                eta = zero_sdc,
                zeta_b = _TestSDCFn(:nan, zero(T), zero(T)),
                alpha = zero_sdc)))
    _check_throws(
        r"^ArgumentError: StateDependentClosure: alpha\(z\) must return a finite Real >= 0",
        () -> MetriplecticMHDPotential(
            mR, mZ, 2;
            dissipation = StateDependentClosure(
                eta = zero_sdc, zeta_b = zero_sdc,
                alpha = _TestSDCFn(:bool, zero(T), zero(T)))))

    # Runtime negative value on finite state throws ArgumentError
    m_neg_rt = MetriplecticMHDPotential(
        mR, mZ, 2;
        dissipation = StateDependentClosure(
            eta = _TestSDCFn(:eta, convert(T, 1e-4), -convert(T, 1e4)),
            zeta_b = zero_sdc, alpha = zero_sdc, symmetrize = true))
    u = _nontrivial_mt_state(model_ideal)
    _check_residual_throws(
        r"^ArgumentError: StateDependentClosure: eta\(z\) returned negative",
        m_neg_rt, u)
end

@noinline function _test_sdc_concrete(model_sym::MetriplecticMHDPotential{T},
        model_unsym::MetriplecticMHDPotential{T},
        model_ideal::MetriplecticMHDPotential{T},
        u::Vector{T}, v::Vector{T}) where {T <: AbstractFloat}
    tol = convert(T, 64) * eps(T)
    rd_sym = _diss_tendency(model_sym, model_ideal, u)
    @test eltype(rd_sym) === T
    rates_sym = _tendency_rates(model_sym, u, rd_sym)
    @test rates_sym.dH_scale > zero(T)
    @test abs(rates_sym.dH) <= tol * rates_sym.dH_scale
    @test iszero(rates_sym.dM_scale)
    @test rates_sym.dS > zero(T)

    # T-parity holds to machine precision under algebraic symmetrization
    tp_err_sym, tp_sc_sym = _t_parity_error(model_sym, model_ideal, u)
    @test tp_err_sym <= tol * tp_sc_sym

    # FAILING CONTROL: unsymmetrized linear-in-Phi viscosity breaks T-parity!
    tp_err_unsym, tp_sc_unsym = _t_parity_error(model_unsym, model_ideal, u)
    @test tp_err_unsym > convert(T, 1e-3) * tp_sc_unsym

    u_nan = copy(u)
    u_nan[1] = T(NaN)
    r_nan = Vector{T}(undef, state_length(model_sym))
    residual!(r_nan, model_sym, u_nan)
    @test any(isnan, r_nan)

    dt = convert(T, 0.01)
    cache = _make_dg_cache(model_sym, u, dt)
    inv0 = invariants(model_sym, u)
    u_step = copy(u)
    for _ in 1:2
        @test step!(u_step, cache).code == GeometricSolvers.SUCCESS
    end
    inv1 = invariants(model_sym, u_step)
    dg_tol = T === Float64 ? 1e-11 : 2.0f-4
    @test abs(inv1.energy - inv0.energy) <= dg_tol * abs(inv0.energy)
    @test abs(inv1.mass - inv0.mass) <= dg_tol * abs(inv0.mass)
    @test abs(inv1.m_l2 - inv0.m_l2) <= dg_tol * abs(inv0.m_l2)
    @test inv1.entropy > inv0.entropy

    _check_forwarddiff_jvp(model_sym, u, u_step, v, dt)
    return nothing
end

function _test_sdc_laws(::Type{T}) where {T <: AbstractFloat}
    mR, mZ = _make_mt_meshes(T, 5, 5)
    model_ideal = MetriplecticMHDPotential(mR, mZ, 2)
    u = _nontrivial_mt_state(model_ideal; phi_amp = convert(T, 0.02))
    v = _det_perturbation(model_ideal, 404)

    eta_fn = _TestSDCFn(:eta, convert(T, 1e-4), convert(T, 10.0))
    zetab_fn = _TestSDCFn(:zb, convert(T, 1e-4), zero(T))
    alpha_fn = _TestSDCFn(:alpha, convert(T, 2e-6), zero(T))
    zero_sdc = _TestSDCFn(:zero, zero(T), zero(T))

    closure_sym = StateDependentClosure(
        eta = eta_fn, zeta_b = zetab_fn, alpha = alpha_fn)
    @test closure_sym.symmetrize === true
    @test closure_sym == StateDependentClosure(eta_fn, zetab_fn, alpha_fn)
    @test hash(closure_sym) == hash(StateDependentClosure(eta_fn, zetab_fn, alpha_fn))
    model_sym = MetriplecticMHDPotential(mR, mZ, 2; dissipation = closure_sym)

    closure_unsym = StateDependentClosure(
        eta = eta_fn, zeta_b = zero_sdc, alpha = zero_sdc; symmetrize = false)
    model_unsym = MetriplecticMHDPotential(mR, mZ, 2; dissipation = closure_unsym)
    _test_sdc_concrete(model_sym, model_unsym, model_ideal, u, v)

    # zeta_b-only branch (eta === nothing, alpha === nothing) at p = 2 and p = 1
    zb_only_fn = _TestSDCFn(:zb, convert(T, 5e-3), convert(T, 10.0))
    zb_sym = StateDependentClosure(zeta_b = zb_only_fn)
    zb_unsym = StateDependentClosure(zeta_b = zb_only_fn; symmetrize = false)
    for p_deg in (2, 1)
        m_id_p = p_deg == 2 ? model_ideal : MetriplecticMHDPotential(mR, mZ, p_deg)
        u_p = p_deg == 2 ? u : _nontrivial_mt_state(m_id_p; phi_amp = convert(T, 0.02))
        v_p = p_deg == 2 ? v : _det_perturbation(m_id_p, 405)
        m_zb_sym = MetriplecticMHDPotential(mR, mZ, p_deg; dissipation = zb_sym)
        m_zb_unsym = MetriplecticMHDPotential(mR, mZ, p_deg; dissipation = zb_unsym)
        _test_sdc_concrete(m_zb_sym, m_zb_unsym, m_id_p, u_p, v_p)
    end
    return nothing
end

@testset "StateDependentClosure" begin
    @testset "Validation, degree guard, all-nothing short-circuit, and negative coefficient guards" begin
        _test_sdc_validation(Float64)
        _test_sdc_validation(Float32)
    end
    @testset "T-even symmetrization, linear-in-Phi failing control, laws, DiscreteGradient, and JVP" begin
        _test_sdc_laws(Float64)
        _test_sdc_laws(Float32)
    end
end

# ---------------------------------------------------------------------------
# 4. ConvexDissipationPotential (SOL heat-flux limiter & custom potentials)
# ---------------------------------------------------------------------------
function _test_cdp_validation(::Type{T}) where {T <: AbstractFloat}
    mR, mZ = _make_mt_meshes(T, 5, 5)

    sol_kw = ConvexDissipationPotential(;
        kappa = convert(T, 0.02), alpha_fs = convert(T, 0.5))
    sol_pos = ConvexDissipationPotential(convert(T, 0.02), convert(T, 0.5))
    @test eltype(sol_kw) === T && eltype(sol_pos) === T
    @test sol_kw == sol_pos && hash(sol_kw) == hash(sol_pos)

    re_k = r"^ArgumentError: ConvexDissipationPotential: kappa must be"
    _check_throws(re_k, () -> ConvexDissipationPotential(-convert(T, 0.01), convert(T, 0.5)))
    _check_throws(re_k, () -> ConvexDissipationPotential(T(NaN), convert(T, 0.5)))
    _check_throws(re_k, () -> ConvexDissipationPotential(true, convert(T, 0.5)))
    re_af = r"^ArgumentError: ConvexDissipationPotential: alpha_fs must be"
    _check_throws(re_af, () -> ConvexDissipationPotential(convert(T, 0.02), zero(T)))
    _check_throws(re_af, () -> ConvexDissipationPotential(convert(T, 0.02), -convert(T, 0.1)))
    _check_throws(re_af, () -> ConvexDissipationPotential(convert(T, 0.02), T(Inf)))
    _check_throws(re_af, () -> ConvexDissipationPotential(convert(T, 0.02), false))
    _check_throws(
        r"^ArgumentError: ConvexDissipationPotential: potential must be a callable",
        () -> ConvexDissipationPotential(1.0))
    _check_throws(
        r"^ArgumentError: ConvexDissipationPotential: gradient must be nothing or a callable",
        () -> ConvexDissipationPotential(
            _TestCustomPot(:quartic, convert(T, 0.01), convert(T, 0.02)); gradient = 1.0))

    re_g0 = r"^ArgumentError: ConvexDissipationPotential: gradient\(\(0, 0\), z\) must return a 2-tuple of finite Reals"
    for gmode in (:bool_ret, :nan_ret, :inf_ret)
        _check_throws(
            re_g0,
            () -> MetriplecticMHDPotential(
                mR, mZ, 2;
                dissipation = ConvexDissipationPotential(
                    _TestCustomPot(:quartic, convert(T, 0.01), convert(T, 0.02));
                    gradient = _TestCustomGrad{T}(gmode, one(T), one(T)))))
    end

    if T === Float32
        _check_throws(
            r"^ArgumentError: ConvexDissipationPotential: kappa overflows in Float32",
            () -> MetriplecticMHDPotential(
                mR, mZ, 2; dissipation = ConvexDissipationPotential(1e300, 0.5)))
        _check_throws(
            r"^ArgumentError: ConvexDissipationPotential: positive kappa underflows to zero in Float32",
            () -> MetriplecticMHDPotential(
                mR, mZ, 2; dissipation = ConvexDissipationPotential(1e-300, 0.5)))
        _check_throws(
            r"^ArgumentError: ConvexDissipationPotential: alpha_fs overflows in Float32",
            () -> MetriplecticMHDPotential(
                mR, mZ, 2; dissipation = ConvexDissipationPotential(0.02, 1e300)))
        _check_throws(
            r"^ArgumentError: ConvexDissipationPotential: alpha_fs underflows to zero in Float32",
            () -> MetriplecticMHDPotential(
                mR, mZ, 2; dissipation = ConvexDissipationPotential(0.02, 1e-300)))
    end

    m_zero = MetriplecticMHDPotential(
        mR, mZ, 2;
        dissipation = ConvexDissipationPotential(zero(T), convert(T, 0.5)))
    @test m_zero.dissipation === nothing
    @test m_zero.diss_work === nothing
    model_ideal = MetriplecticMHDPotential(mR, mZ, 2)
    u_z = _nontrivial_mt_state(model_ideal)
    v_z = _det_perturbation(model_ideal, 501)
    _check_zero_residual_match(m_zero, model_ideal, u_z, v_z; check_jvp = true)

    z_pt = (;
        R = convert(T, 10.0), Z = zero(T), m = convert(T, 150.0),
        stilde = convert(T, 50.0), varpi = zero(T), phi = zero(T),
        n = convert(T, 1.5), T = convert(T, 4.0))
    @test iszero(sol_kw((zero(T), zero(T)), z_pt))
    q_fs = convert(T, 0.5) * z_pt.n * (z_pt.T * sqrt(z_pt.T))

    X_small = (convert(T, 1e-4), convert(T, -2e-4))
    JR_s, JZ_s = Magnetohydrodynamics._eval_potential_flux(sol_kw, X_small, z_pt)
    q0 = convert(T, 0.02) * z_pt.T * z_pt.T
    @test isapprox(JR_s, q0 * X_small[1]; rtol = convert(T, 1e-4))
    @test isapprox(JZ_s, q0 * X_small[2]; rtol = convert(T, 1e-4))

    X_big = (convert(T, 3e5), convert(T, 4e5))
    JR_b, JZ_b = Magnetohydrodynamics._eval_potential_flux(sol_kw, X_big, z_pt)
    J_mag = hypot(JR_b, JZ_b)
    @test J_mag <= q_fs * (one(T) + convert(T, 8) * eps(T))
    @test isapprox(J_mag, q_fs; rtol = convert(T, 1e-4))
    @test sol_kw(X_big, z_pt) > zero(T)

    # Overflow-safe large-gradient rescaling (s > 1 branch avoids bx^2 overflow to Inf)
    X_huge = (sqrt(floatmax(T)) * convert(T, 100), zero(T))
    JR_h, JZ_h = Magnetohydrodynamics._eval_potential_flux(sol_kw, X_huge, z_pt)
    @test isfinite(JR_h) && isfinite(JZ_h)
    @test isapprox(JR_h, q_fs; rtol = convert(T, 1e-4))
    pot_h = sol_kw(X_huge, z_pt)
    @test isfinite(pot_h) && isapprox(pot_h, q_fs * X_huge[1]; rtol = convert(T, 1e-4))
    dn_h = convert(T, 0.1)
    dT_h = convert(T, 0.2)
    JR_hj, JZ_hj, dJR_h, dJZ_h = Magnetohydrodynamics._sol_flux_jvp(
        sol_kw.potential, X_huge[1], X_huge[2], one(T), zero(T),
        z_pt.n, dn_h, z_pt.T, dT_h)
    dq_fs_h = q_fs * (dn_h / z_pt.n + convert(T, 1.5) * dT_h / z_pt.T)
    @test isfinite(JR_hj) && isfinite(JZ_hj) && isfinite(dJR_h) && isfinite(dJZ_h)
    @test isapprox(dJR_h, dq_fs_h; rtol = convert(T, 1e-4))
    @test iszero(dJZ_h)

    # Overflow/underflow-safe SOL flux limiter at extreme X, small (n, T), and large T
    sol_bigb = ConvexDissipationPotential(;
        kappa = convert(T, 10.0), alpha_fs = convert(T, 0.01))
    z_bigb = (;
        R = convert(T, 10.0), Z = zero(T), m = convert(T, 100.0), stilde = convert(T, 10.0),
        varpi = zero(T), phi = zero(T), n = one(T), T = convert(T, 4.0))
    q_fs_bb = convert(T, 0.01) * z_bigb.n * (z_bigb.T * sqrt(z_bigb.T))
    X_fm2 = (floatmax(T) / convert(T, 2), zero(T))
    JR_bb, JZ_bb = Magnetohydrodynamics._eval_potential_flux(sol_bigb, X_fm2, z_bigb)
    @test isfinite(JR_bb) && isfinite(JZ_bb) &&
          isapprox(JR_bb, q_fs_bb; rtol = convert(T, 1e-4))
    @test isfinite(sol_bigb((floatmax(T) / convert(T, 4), zero(T)), z_bigb))
    _, _, dJR_bb, dJZ_bb = Magnetohydrodynamics._sol_flux_jvp(
        sol_bigb.potential, X_fm2[1], X_fm2[2], one(T), zero(T),
        z_bigb.n, convert(T, 0.1), z_bigb.T, convert(T, 0.2))
    @test isfinite(dJR_bb) && isfinite(dJZ_bb)

    z_small = (;
        R = convert(T, 10.0), Z = zero(T), m = convert(T, 1e-8), stilde = zero(T),
        varpi = zero(T), phi = zero(T), n = convert(T, 1e-10), T = convert(T, 1e-5))
    q_fs_sm = convert(T, 0.5) * z_small.n * (z_small.T * sqrt(z_small.T))
    X_ext_sm = T === Float32 ? (1.0f35, 0.0f0) : (1.0e290, 0.0)
    JR_sm, JZ_sm = Magnetohydrodynamics._eval_potential_flux(sol_kw, X_ext_sm, z_small)
    @test isfinite(JR_sm) && isfinite(JZ_sm) &&
          isapprox(JR_sm, q_fs_sm; rtol = convert(T, 1e-4))

    sol_c0 = ConvexDissipationPotential(;
        kappa = convert(T, 1e-12), alpha_fs = convert(T, 1e-12))
    z_c0 = (;
        R = convert(T, 10.0), Z = zero(T), m = convert(T, 1e-8), stilde = zero(T),
        varpi = zero(T), phi = zero(T), n = convert(T, 1e-12), T = convert(T, 1e-8))
    q_fs_c0 = convert(T, 1e-12) * z_c0.n * (z_c0.T * sqrt(z_c0.T))
    X_c0 = T === Float32 ? (1.0f30, 0.0f0) : (1.0e250, 0.0)
    JR_c0, JZ_c0 = Magnetohydrodynamics._eval_potential_flux(sol_c0, X_c0, z_c0)
    @test isfinite(JR_c0) && isapprox(JR_c0, q_fs_c0; rtol = convert(T, 1e-4)) &&
          iszero(JZ_c0)

    T_big = T === Float32 ? 1.0f20 : 1.0e160
    z_bigT = (;
        R = convert(T, 10.0), Z = zero(T), m = convert(T, 100.0), stilde = zero(T),
        varpi = zero(T), phi = zero(T), n = one(T), T = T_big)
    JR_bT, JZ_bT = Magnetohydrodynamics._eval_potential_flux(sol_kw, (one(T), zero(T)), z_bigT)
    @test isfinite(JR_bT) && iszero(JZ_bT)

    # Cold finite T_bg does not overflow inv(T)^2 to NaN on uniform equilibrium
    T_cold = T === Float32 ? 1.0f-20 : 1.0e-160
    m_cold = MetriplecticMHDPotential(mR, mZ, 2; T_bg = T_cold, dissipation = sol_kw)
    u_cold = blob_metriplectic_mhd(m_cold; blobs = (), phi0 = zero(T))
    r_cold = Vector{T}(undef, state_length(m_cold))
    jv_cold = Vector{T}(undef, state_length(m_cold))
    residual!(r_cold, m_cold, u_cold)
    jvp!(jv_cold, m_cold, u_cold, ones(T, state_length(m_cold)))
    @test all(isfinite, r_cold) && all(isfinite, jv_cold)

    # Scalar dual/hyperdual NaN propagation, floatmin/0^b, division, and overflow-safe hypot
    SD = Magnetohydrodynamics._ScalarDual
    SD2 = Magnetohydrodynamics._ScalarDual2
    d1 = SD{T}(one(T), convert(T, 2))
    @test max(d1, convert(T, 0.5)) === d1
    @test min(d1, convert(T, 0.5)) === SD{T}(convert(T, 0.5), zero(T))
    @test max(convert(T, 0.5), d1) === d1
    @test min(convert(T, 0.5), d1) === SD{T}(convert(T, 0.5), zero(T))
    @test sqrt(SD{T}(zero(T), zero(T))) === SD{T}(zero(T), zero(T))
    @test SD{T}(zero(T), zero(T))^convert(T, 0.5) === SD{T}(zero(T), zero(T))
    @test isnan(abs(SD{T}(T(NaN), one(T))).val)
    @test isnan(min(SD{T}(T(NaN), one(T)), one(T)).val)
    @test isnan(max(SD{T}(T(NaN), one(T)), one(T)).val)
    @test isnan(min(one(T), SD{T}(T(NaN), one(T))).val)
    @test isnan(max(one(T), SD{T}(T(NaN), one(T))).val)
    @test isfinite(inv(SD{T}(floatmin(T), zero(T))).deriv)
    p0_sd = SD{T}(zero(T), zero(T))^SD{T}(one(T), one(T))
    @test iszero(p0_sd.val) && iszero(p0_sd.deriv)
    @test hypot(SD{T}(convert(T, 3), one(T)), convert(T, 4)) ==
          SD{T}(convert(T, 5), convert(T, 0.6))
    @test isnan(hypot(SD{T}(T(Inf), zero(T)), SD{T}(T(NaN), one(T))).val)

    d2 = SD2{T}(one(T), convert(T, 2), convert(T, 3), convert(T, 4))
    @test max(d2, convert(T, 0.5)) === d2
    @test min(d2, convert(T, 0.5)) === SD2{T}(convert(T, 0.5), zero(T), zero(T), zero(T))
    @test sqrt(SD2{T}(zero(T), zero(T), zero(T), zero(T))) ===
          SD2{T}(zero(T), zero(T), zero(T), zero(T))
    @test isnan(abs(SD2{T}(T(NaN), one(T), one(T), zero(T))).val)
    @test isnan(min(SD2{T}(T(NaN), one(T), one(T), zero(T)), one(T)).val)
    @test isnan(max(SD2{T}(T(NaN), one(T), one(T), zero(T)), one(T)).val)
    @test isfinite(inv(SD2{T}(floatmin(T), zero(T), zero(T), zero(T))).d12)
    @test isfinite(log(SD2{T}(floatmin(T), zero(T), zero(T), zero(T))).d12)
    x_sm = T === Float32 ? 1.0f-15 : 1.0e-110
    q_sm = SD2{T}(x_sm, one(T), zero(T), zero(T)) / SD2{T}(x_sm, zero(T), zero(T), zero(T))
    @test isfinite(q_sm.d12) && iszero(q_sm.d12)
    h0_sd2 = hypot(
        SD2{T}(zero(T), one(T), one(T), zero(T)), SD2{T}(zero(T), zero(T), zero(T), zero(T)))
    @test isfinite(h0_sd2.d1) && isfinite(h0_sd2.d2) && isfinite(h0_sd2.d12)
    x_hi = T === Float32 ? 1.0f20 : 1.0e160
    h_hi = hypot(
        SD2{T}(x_hi, one(T), one(T), zero(T)), SD2{T}(zero(T), zero(T), zero(T), zero(T)))
    @test isfinite(h_hi.val) && h_hi.val == x_hi && h_hi.d1 == one(T) &&
          h_hi.d2 == one(T) && iszero(h_hi.d12)

    # End-to-end NaN propagation in custom ConvexDissipationPotential using abs(z.varpi)
    mod_abs_ad = MetriplecticMHDPotential(
        mR, mZ, 2;
        dissipation = ConvexDissipationPotential(_TestCustomPot(:abs_varpi, convert(T, 0.01), zero(T))))
    mod_abs_gr = MetriplecticMHDPotential(
        mR, mZ, 2;
        dissipation = ConvexDissipationPotential(
            _TestCustomPot(:abs_varpi, convert(T, 0.01), zero(T));
            gradient = _TestCustomGrad{T}(:abs_varpi, convert(T, 0.01), zero(T))))
    u_abs = blob_metriplectic_mhd(mod_abs_ad; phi0 = zero(T))
    field_view(u_abs, mod_abs_ad.layout, :varpi)[1] = T(NaN)
    r_abs_ad = similar(u_abs)
    r_abs_gr = similar(u_abs)
    jv_abs_gr = similar(u_abs)
    residual!(r_abs_ad, mod_abs_ad, u_abs)
    residual!(r_abs_gr, mod_abs_gr, u_abs)
    jvp!(jv_abs_gr, mod_abs_gr, u_abs, ones(T, state_length(mod_abs_gr)))
    @test any(isnan, field_view(r_abs_ad, mod_abs_ad.layout, :stilde))
    @test any(isnan, field_view(r_abs_gr, mod_abs_gr.layout, :stilde))
    @test any(isnan, field_view(jv_abs_gr, mod_abs_gr.layout, :stilde))
end

@noinline function _test_cdp_sol_concrete(model_sol::MetriplecticMHDPotential{T},
        model_ideal::MetriplecticMHDPotential{T},
        u::Vector{T}, v::Vector{T}, dt::T) where {T <: AbstractFloat}
    tol = convert(T, 64) * eps(T)
    rd_sol = _diss_tendency(model_sol, model_ideal, u)
    @test eltype(rd_sol) === T
    rates_sol = _tendency_rates(model_sol, u, rd_sol)
    @test rates_sol.dH_scale > zero(T)
    @test abs(rates_sol.dH) <= tol * rates_sol.dH_scale
    @test iszero(rates_sol.dM_scale)
    @test rates_sol.dS > zero(T)

    tp_err, tp_sc = _t_parity_error(model_sol, model_ideal, u)
    @test tp_err <= tol * tp_sc

    u_eq = blob_metriplectic_mhd(model_sol; blobs = (), phi0 = zero(T))
    rd_eq = _diss_tendency(model_sol, model_ideal, u_eq)
    @test all(isfinite, rd_eq)
    @test norm(rd_eq) <= convert(T, 128) * eps(T) * max(norm(u_eq), one(T))

    u_nan = copy(u)
    u_nan[1] = T(NaN)
    r_nan = Vector{T}(undef, state_length(model_sol))
    residual!(r_nan, model_sol, u_nan)
    @test any(isnan, r_nan)

    cache = _make_dg_cache(model_sol, u, dt)
    inv0 = invariants(model_sol, u)
    u_step = copy(u)
    for _ in 1:2
        @test step!(u_step, cache).code == GeometricSolvers.SUCCESS
    end
    inv1 = invariants(model_sol, u_step)
    dg_tol = T === Float64 ? 1e-11 : 2.0f-4
    @test abs(inv1.energy - inv0.energy) <= dg_tol * abs(inv0.energy)
    @test abs(inv1.mass - inv0.mass) <= dg_tol * abs(inv0.mass)
    @test abs(inv1.m_l2 - inv0.m_l2) <= dg_tol * abs(inv0.m_l2)
    @test inv1.entropy > inv0.entropy

    _check_forwarddiff_jvp(model_sol, u, u_step, v, dt)
    return u_step
end

@noinline function _test_cdp_custom_concrete(model_cust::MetriplecticMHDPotential{T},
        model_cust_g::MetriplecticMHDPotential{T},
        model_ideal::MetriplecticMHDPotential{T},
        u::Vector{T}, u_step::Vector{T}, v::Vector{T}, dt::T) where {T <: AbstractFloat}
    tol = convert(T, 64) * eps(T)
    rd_cust = _diss_tendency(model_cust, model_ideal, u)
    rates_cust = _tendency_rates(model_cust, u, rd_cust)
    @test abs(rates_cust.dH) <= tol * rates_cust.dH_scale
    @test iszero(rates_cust.dM_scale)
    @test rates_cust.dS > zero(T)

    _check_forwarddiff_jvp(model_cust_g, u, u_step, v, dt)
    jvp_tol = convert(T, 8) * eps(T)
    r_ad = Vector{T}(undef, state_length(model_cust))
    r_ag = Vector{T}(undef, state_length(model_cust_g))
    residual!(r_ad, model_cust, u)
    residual!(r_ag, model_cust_g, u)
    @test norm(r_ag .- r_ad) <= jvp_tol * max(convert(T, norm(r_ad)), one(T))
    Jv_ad_c = Vector{T}(undef, state_length(model_cust))
    Jv_ag_c = Vector{T}(undef, state_length(model_cust_g))
    jvp!(Jv_ad_c, model_cust, u, v)
    jvp!(Jv_ag_c, model_cust_g, u, v)
    @test norm(Jv_ag_c .- Jv_ad_c) <= jvp_tol * max(convert(T, norm(Jv_ad_c)), one(T))
    dgr_ad_c = Vector{T}(undef, state_length(model_cust))
    dgr_ag_c = Vector{T}(undef, state_length(model_cust_g))
    Magnetohydrodynamics.dg_residual!(dgr_ad_c, model_cust, u, u_step, dt)
    Magnetohydrodynamics.dg_residual!(dgr_ag_c, model_cust_g, u, u_step, dt)
    @test norm(dgr_ag_c .- dgr_ad_c) <= jvp_tol * max(convert(T, norm(dgr_ad_c)), one(T))
    dgJv_ad_c = Vector{T}(undef, state_length(model_cust))
    dgJv_ag_c = Vector{T}(undef, state_length(model_cust_g))
    Magnetohydrodynamics.dg_jvp!(dgJv_ad_c, model_cust, u, u_step, v, dt)
    Magnetohydrodynamics.dg_jvp!(dgJv_ag_c, model_cust_g, u, u_step, v, dt)
    @test norm(dgJv_ag_c .- dgJv_ad_c) <= jvp_tol * max(convert(T, norm(dgJv_ad_c)), one(T))
    return nothing
end

function _test_cdp_laws(::Type{T}) where {T <: AbstractFloat}
    tol = convert(T, 64) * eps(T)
    mR, mZ = _make_mt_meshes(T, 5, 5)
    model_ideal = MetriplecticMHDPotential(mR, mZ, 2)
    u = _nontrivial_mt_state(model_ideal)
    v = _det_perturbation(model_ideal, 505)
    dt = convert(T, 0.02)

    sol = ConvexDissipationPotential(;
        kappa = convert(T, 0.02), alpha_fs = convert(T, 0.25))
    model_sol = MetriplecticMHDPotential(mR, mZ, 2; dissipation = sol)
    u_step = _test_cdp_sol_concrete(model_sol, model_ideal, u, v, dt)

    # Custom non-quadratic convex potential without explicit gradient
    custom_pot = ConvexDissipationPotential(
        _TestCustomPot(:quartic, convert(T, 0.015), convert(T, 0.04)))
    z_check = (; R = convert(T, 10.0), Z = zero(T), m = convert(T, 100.0),
        stilde = zero(T), varpi = zero(T), phi = zero(T), n = one(T), T = convert(T, 2.0))
    @test iszero(custom_pot((zero(T), zero(T)), z_check))

    model_cust = MetriplecticMHDPotential(mR, mZ, 2; dissipation = custom_pot)
    custom_pot_g = ConvexDissipationPotential(
        _TestCustomPot(:quartic, convert(T, 0.015), convert(T, 0.04));
        gradient = _TestCustomGrad(convert(T, 0.015), convert(T, 0.04)))
    model_cust_g = MetriplecticMHDPotential(mR, mZ, 2; dissipation = custom_pot_g)
    _test_cdp_custom_concrete(model_cust, model_cust_g, model_ideal, u, u_step, v, dt)

    # MUST-FAIL CONTROL: linear functional Xi*(X) = -c . X violates dS/dt >= 0
    lay = model_ideal.layout
    Magnetohydrodynamics._mt_compute_functional_derivs!(
        model_ideal, field_view(u, lay, :m), field_view(u, lay, :stilde),
        field_view(u, lay, :phi), model_ideal.work)
    fs_f = model_ideal.space.dynamical.m
    T_q = fs_f.X0T * model_ideal.work.T_hat * fs_f.Y0
    TR_q = fs_f.X1T * model_ideal.work.T_hat * fs_f.Y0
    TZ_q = fs_f.X0T * model_ideal.work.T_hat * fs_f.Y1
    avg_XR = convert(T, sum(model_ideal.RW_u .* (-TR_q ./ (T_q .* T_q))))
    avg_XZ = convert(T, sum(model_ideal.RW_u .* (-TZ_q ./ (T_q .* T_q))))
    cR = avg_XR >= zero(T) ? convert(T, 0.5) : -convert(T, 0.5)
    cZ = avg_XZ >= zero(T) ? convert(T, 0.5) : -convert(T, 0.5)
    lin_pot = ConvexDissipationPotential(_TestCustomPot(:linear, cR, cZ))
    @test iszero(lin_pot((zero(T), zero(T)), z_check))
    model_lin = MetriplecticMHDPotential(mR, mZ, 2; dissipation = lin_pot)
    rd_lin = _diss_tendency(model_lin, model_ideal, u)
    rates_lin = _tendency_rates(model_lin, u, rd_lin)
    @test abs(rates_lin.dH) <= tol * max(rates_lin.dH_scale, one(T))
    @test rates_lin.dS < -convert(T, 1e-4)
end

@testset "ConvexDissipationPotential" begin
    @testset "Validation, SOL flux saturation, Xi*(0) = 0, and kappa = 0 short-circuit" begin
        _test_cdp_validation(Float64)
        _test_cdp_validation(Float32)
    end
    @testset "SOL limiter, custom convex potential, linear must-fail control, DiscreteGradient, and JVP" begin
        _test_cdp_laws(Float64)
        _test_cdp_laws(Float32)
    end
end

# ---------------------------------------------------------------------------
# 5. CompositeDissipation composition, ForwardDiff JVPs, and 0-byte hot paths
# ---------------------------------------------------------------------------
@noinline function _test_composite_concrete(model::MetriplecticMHDPotential{T},
        model_ideal::MetriplecticMHDPotential{T},
        u::Vector{T}, v::Vector{T}) where {T <: AbstractFloat}
    tol = convert(T, 64) * eps(T)
    rd = _diss_tendency(model, model_ideal, u)
    rates = _tendency_rates(model, u, rd)
    @test abs(rates.dH) <= tol * rates.dH_scale
    @test abs(rates.dM) <= tol * max(rates.dM_scale, one(T))
    @test rates.dS > zero(T)

    tp_err, tp_sc = _t_parity_error(model, model_ideal, u)
    @test tp_err <= tol * tp_sc

    dt = convert(T, 0.01)
    cache = _make_dg_cache(model, u, dt)
    inv0 = invariants(model, u)
    u_next = copy(u)
    @test step!(u_next, cache).code == GeometricSolvers.SUCCESS
    inv1 = invariants(model, u_next)
    dg_tol = T === Float64 ? 1e-11 : 2.0f-4
    @test abs(inv1.energy - inv0.energy) <= dg_tol * abs(inv0.energy)
    @test abs(inv1.mass - inv0.mass) <= dg_tol * abs(inv0.mass)
    @test inv1.entropy > inv0.entropy

    _check_forwarddiff_jvp(model, u, u_next, v, dt)
    return nothing
end

function _test_composite_laws(::Type{T}) where {T <: AbstractFloat}
    mR, mZ = _make_mt_meshes(T, 5, 5)
    model_ideal = MetriplecticMHDPotential(mR, mZ, 2)
    u = _nontrivial_mt_state(model_ideal)
    v = _det_perturbation(model_ideal, 606)

    comp = CompositeDissipation(
        MetriplecticDoubleBracket(convert(T, 2e-6)),
        GlobalRelaxation(convert(T, 0.2); weight = :mu),
        StateDependentClosure(
            eta = _TestSDCFn(:eta, convert(T, 1e-4), convert(T, 5.0)),
            zeta_b = _TestSDCFn(:zb, convert(T, 1e-4), zero(T)),
            alpha = _TestSDCFn(:alpha, convert(T, 2e-6), zero(T))
        ),
        ConvexDissipationPotential(;
            kappa = convert(T, 0.015), alpha_fs = convert(T, 0.3)),
        MetriplecticDoubleBracket(zero(T)),
        GlobalRelaxation(zero(T)),
        nothing
    )
    @test length(comp) == 4
    model = MetriplecticMHDPotential(mR, mZ, 2; dissipation = comp)
    return _test_composite_concrete(model, model_ideal, u, v)
end

function _test_composite_graded_concrete(model::MetriplecticMHDPotential{T},
        model_ideal::MetriplecticMHDPotential{T},
        u::Vector{T}) where {T <: AbstractFloat}
    tol = convert(T, 64) * eps(T)
    rd = _diss_tendency(model, model_ideal, u)
    rates = _tendency_rates(model, u, rd)
    @test abs(rates.dH) <= tol * rates.dH_scale
    @test abs(rates.dM) <= tol * max(rates.dM_scale, one(T))
    @test rates.dS > zero(T)

    tp_err, tp_sc = _t_parity_error(model, model_ideal, u)
    @test tp_err <= tol * tp_sc
    return nothing
end

function _test_composite_graded(::Type{T}) where {T <: AbstractFloat}
    mR, mZ = _make_mt_graded_meshes(T, 5, 5)
    model_ideal = MetriplecticMHDPotential(mR, mZ, 2)
    u = _nontrivial_mt_state(model_ideal)
    comp = CompositeDissipation(
        MetriplecticDoubleBracket(convert(T, 2e-6)),
        GlobalRelaxation(convert(T, 0.2); weight = :mu),
        StateDependentClosure(
            eta = _TestSDCFn(:eta, convert(T, 1e-4), convert(T, 5.0)),
            zeta_b = _TestSDCFn(:zb, convert(T, 1e-4), zero(T)),
            alpha = _TestSDCFn(:alpha, convert(T, 2e-6), zero(T))
        ),
        ConvexDissipationPotential(;
            kappa = convert(T, 0.015), alpha_fs = convert(T, 0.3))
    )
    model = MetriplecticMHDPotential(mR, mZ, 2; dissipation = comp)
    return _test_composite_graded_concrete(model, model_ideal, u)
end

function _test_alloc_concrete(model::MetriplecticMHDPotential{T}) where {T <: AbstractFloat}
    dt = convert(T, 0.01)
    u = _nontrivial_mt_state(model)
    u2 = copy(u)
    v = _det_perturbation(model, 707)
    out = Vector{T}(undef, state_length(model))

    @test _alloc3(residual!, out, model, u) == 0
    @test _alloc4(jvp!, out, model, u, v) == 0
    @test _alloc5(Magnetohydrodynamics.dg_residual!, out, model, u, u2, dt) == 0
    @test _alloc6(Magnetohydrodynamics.dg_jvp!, out, model, u, u2, v, dt) == 0
    return nothing
end

function _test_alloc_single(::Type{T}, mR, mZ, op) where {T <: AbstractFloat}
    model = MetriplecticMHDPotential(mR, mZ, 2; dissipation = op)
    return _test_alloc_concrete(model)
end

function _test_alloc_step_concrete(model::MetriplecticMHDPotential{T}) where {T <:
                                                                              AbstractFloat}
    dt = convert(T, 0.01)
    u_s = _nontrivial_mt_state(model)
    cache_s = _make_dg_cache(model, u_s, dt)
    @test _alloc2(step!, u_s, cache_s) == 0
    return nothing
end

function _test_alloc_precision(::Type{T}) where {T <: AbstractFloat}
    mR, mZ = _make_mt_meshes(T, 5, 5)

    _test_alloc_single(T, mR, mZ, MetriplecticDoubleBracket(convert(T, 2e-6)))
    _test_alloc_single(T, mR, mZ, MetriplecticDoubleBracket(_TestAlphaFn(:wall, convert(T, 1e-5))))
    _test_alloc_single(T, mR, mZ, GlobalRelaxation(convert(T, 0.2); weight = :mu))
    _test_alloc_single(T, mR, mZ, GlobalRelaxation(convert(T, 5e-5); weight = :V))
    _test_alloc_single(
        T, mR, mZ,
        StateDependentClosure(
            eta = _TestSDCFn(:eta, convert(T, 1e-4), convert(T, 5.0)),
            zeta_b = _TestSDCFn(:zb, convert(T, 1e-4), zero(T)),
            alpha = _TestSDCFn(:alpha, convert(T, 2e-6), zero(T))
        ))
    _test_alloc_single(
        T, mR, mZ,
        StateDependentClosure(zeta_b = _TestSDCFn(:zb, convert(T, 1e-4), zero(T))))
    _test_alloc_single(
        T, mR, mZ,
        ConvexDissipationPotential(; kappa = convert(T, 0.015), alpha_fs = convert(T, 0.3)))
    _test_alloc_single(
        T, mR, mZ,
        ConvexDissipationPotential(
            _TestCustomPot(:quartic, convert(T, 0.015), convert(T, 0.04))))

    comp_step = CompositeDissipation(
        MetriplecticDoubleBracket(convert(T, 2e-6)),
        GlobalRelaxation(convert(T, 0.2); weight = :mu),
        StateDependentClosure(
            eta = _TestSDCFn(:eta, convert(T, 1e-4), convert(T, 5.0)),
            zeta_b = _TestSDCFn(:zb, convert(T, 1e-4), zero(T)),
            alpha = _TestSDCFn(:alpha, convert(T, 2e-6), zero(T))
        ),
        ConvexDissipationPotential(; kappa = convert(T, 0.015), alpha_fs = convert(T, 0.3))
    )
    _test_alloc_single(T, mR, mZ, comp_step)

    m_step = MetriplecticMHDPotential(mR, mZ, 2; dissipation = comp_step)
    _test_alloc_step_concrete(m_step)
end

@testset "CompositeDissipation composition and zero-allocation hot paths" begin
    @testset "All four operators composed together" begin
        _test_composite_laws(Float64)
        _test_composite_laws(Float32)
        _test_composite_graded(Float64)
        _test_composite_graded(Float32)
    end
    @testset "Zero-allocation warm hot paths (Float64 & Float32)" begin
        @test _alloc1(collect, 1:8) > 0
        if Base.JLOptions().check_bounds != 1
            _test_alloc_precision(Float64)
            _test_alloc_precision(Float32)
        end
    end
end
