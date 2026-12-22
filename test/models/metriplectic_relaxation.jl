using ForwardDiff
using GeometricBase
using GeometricSolvers
using LinearAlgebra
using Magnetohydrodynamics
using Random
using SimpleSplines
using Test

include("../helpers/metriplectic_relaxation.jl")

# ---------------------------------------------------------------------------
# 1. MetriplecticDoubleBracket (MDB)
# ---------------------------------------------------------------------------
function _test_mdb_validation(::Type{T}) where {T <: AbstractFloat}
    mR, mZ = _make_mt_meshes(T, 5, 5)
    model_ideal = _make_model(mR, mZ, 2)

    d_int = MetriplecticDoubleBracket(0)
    @_check eltype(d_int) === Float64 && iszero(d_int.alpha)
    d_neg0 = MetriplecticDoubleBracket(-zero(T))
    @_check eltype(d_neg0) === T && iszero(d_neg0.alpha) && !signbit(d_neg0.alpha)
    d_rat = MetriplecticDoubleBracket(1 // 20)
    @_check eltype(d_rat) === Float64 && d_rat.alpha ≈ 0.05
    d_typed = MetriplecticDoubleBracket{T}(1 // 10)
    @_check eltype(d_typed) === T && d_typed.alpha == convert(T, 1 // 10)
    for a_ok in (nextfloat(zero(T)), floatmin(T), eps(T), one(T),
        floatmax(T) / convert(T, 2), floatmax(T))
        da = MetriplecticDoubleBracket(a_ok)
        @_check eltype(da) === T && da.alpha == a_ok
    end
    @_check MetriplecticDoubleBracket(convert(T, 0.1)) ==
            MetriplecticDoubleBracket(convert(T, 0.1))
    @_check hash(MetriplecticDoubleBracket(convert(T, 0.1))) ==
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
            () -> _make_model(mR, mZ, 2; dissipation = MetriplecticDoubleBracket(1e300)))
        _check_throws(
            r"^ArgumentError: MetriplecticDoubleBracket: positive alpha underflows to zero in Float32",
            () -> _make_model(mR, mZ, 2; dissipation = MetriplecticDoubleBracket(1e-300)))
        m_mix = _make_model(
            mR, mZ, 2; dissipation = MetriplecticDoubleBracket(2e-6))
        @_check eltype(m_mix.dissipation) === Float32
    end

    # Spatially varying alpha(R, Z) < 0 or non-finite or Bool on any quadrature node throws ArgumentError
    re_az = r"^ArgumentError: MetriplecticDoubleBracket: alpha\(R, Z\) must return a finite Real >= 0"
    for bad_mode in (:neg_z, :neg_interior, :nan, :inf, :bool)
        _check_throws(
            re_az,
            () -> _make_model(
                mR, mZ, 2;
                dissipation = MetriplecticDoubleBracket(_TestAlphaFn(bad_mode, one(T)))))
    end

    # alpha == 0 short-circuits bit-for-bit to ideal dynamics
    model_zero = _make_model(
        mR, mZ, 2; dissipation = MetriplecticDoubleBracket(zero(T)))
    @_check model_zero.dissipation === nothing
    @_check model_zero.diss_work === nothing
    u = _nontrivial_mt_state(model_ideal)
    v = _det_perturbation(model_ideal, 101)
    _check_zero_residual_match(model_zero, model_ideal, u, v; check_jvp = true)

    # Spatially varying identically-zero alpha(R, Z) = 0 also matches ideal bit-for-bit
    model_zfn = _make_model(
        mR, mZ, 2;
        dissipation = MetriplecticDoubleBracket(_TestAlphaFn(:zero, zero(T))))
    _check_zero_residual_match(model_zfn, model_ideal, u, v; check_jvp = true)
end

@noinline function _test_mdb_case_concrete(
        @nospecialize(model),
        @nospecialize(model_ideal),
        u::Vector{T}, v::Vector{T}
) where {T <: AbstractFloat}
    tol = convert(T, 32) * eps(T)
    rd = _diss_tendency(model, model_ideal, u)
    @_check eltype(rd) === T
    rates = _tendency_rates(model, u, rd)

    @_check rates.dH_scale > zero(T)
    @_check abs(rates.dH) <= tol * rates.dH_scale
    @_check iszero(rates.dM_scale)
    @_check rates.dS > zero(T)

    tp_err, tp_sc = _t_parity_error(model, model_ideal, u)
    @_check tp_err <= tol * tp_sc

    u_eq = blob_metriplectic_mhd(model; blobs = _smooth_relax_blobs(T), phi0 = zero(T))
    rd_eq = _diss_tendency(model, model_ideal, u_eq)
    @_check all(isfinite, rd_eq)
    @_check iszero(norm(rd_eq))

    u_nan = copy(u)
    u_nan[1] = T(NaN)
    r_nan = Vector{T}(undef, state_length(model))
    residual!(r_nan, model, u_nan)
    @_check any(isnan, r_nan)

    dt = convert(T, 0.01)
    cache = _make_dg_cache(model, u, dt)
    inv0 = invariants(model, u)
    u_step = copy(u)
    for _ in 1:2
        @_check step!(u_step, cache).code == GeometricSolvers.SUCCESS
    end
    inv1 = invariants(model, u_step)
    @_check eltype(u_step) === T
    @_check u_step != u
    dg_tol = T === Float64 ? 1e-11 : 2.0f-4
    @_check abs(inv1.energy - inv0.energy) <= dg_tol * abs(inv0.energy)
    @_check abs(inv1.mass - inv0.mass) <= dg_tol * abs(inv0.mass)
    @_check abs(inv1.m_l2 - inv0.m_l2) <= dg_tol * abs(inv0.m_l2)
    @_check inv1.entropy > inv0.entropy

    _check_forwarddiff_jvp(model, u, u_step, v, dt)
    return nothing
end

function _test_mdb_case(
        @nospecialize(model_ideal), @nospecialize(diss),
        @nospecialize(mR), @nospecialize(mZ),
        u::Vector{T}, v::Vector{T}
) where {T <: AbstractFloat}
    model = _make_model(mR, mZ, 2; dissipation = diss)
    return _test_mdb_case_concrete(model, model_ideal, u, v)
end

function _test_degree_conservation(
        @nospecialize(mp), @nospecialize(mp_id), check_dM::Bool
)
    T = eltype(mp)
    up = _nontrivial_mt_state(mp_id)
    rdp = _diss_tendency(mp, mp_id, up)
    ratesp = _tendency_rates(mp, up, rdp)
    @_check abs(ratesp.dH) <= convert(T, 64) * eps(T) * ratesp.dH_scale
    if check_dM
        @_check abs(ratesp.dM) <= convert(T, 64) * eps(T) * ratesp.dM_scale
    end
    @_check ratesp.dS > zero(T)
    return nothing
end

function _test_mdb_laws(::Type{T}) where {T <: AbstractFloat}
    mR, mZ = _make_mt_meshes(T, 5, 5)
    model_ideal = _make_model(mR, mZ, 2)
    u = _nontrivial_mt_state(model_ideal)
    v = _det_perturbation(model_ideal, 202)
    _test_mdb_case(model_ideal, MetriplecticDoubleBracket(convert(T, 2e-6)), mR, mZ, u, v)
    _test_mdb_case(
        model_ideal, MetriplecticDoubleBracket(_TestAlphaFn(:wall, convert(T, 1e-5))),
        mR, mZ, u, v)

    for p_deg in 1:4
        mRp, mZp = _make_mt_meshes(T, 4, 4)
        mp = _make_model(
            mRp, mZp, p_deg;
            dissipation = MetriplecticDoubleBracket(convert(T, 2e-6)))
        mp_id = _make_model(mRp, mZp, p_deg)
        _test_degree_conservation(mp, mp_id, false)
    end
end

function _test_mdb_vorticity(::Type{T}) where {T <: AbstractFloat}
    mR, mZ = _make_mt_meshes(T, 10, 10)
    model_id = _make_model(mR, mZ, 3)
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
    @_check scale0 > zero(T)
    @_check abs(rate0) < convert(T, 5e-3) * scale0

    # FAILING CONTROL: constant alpha > 0 breaks conservation of int g(varpi) dmu
    mdb_const = MetriplecticDoubleBracket(convert(T, 0.05))
    rate1, scale1 = strong_vorticity_functional_rate(mdb_const)
    @_check abs(rate1) > convert(T, 0.5) * scale1
    @_check abs(rate1) / scale1 > convert(T, 100) * (abs(rate0) / scale0)

    model_mdb = _make_model(mR, mZ, 3; dissipation = mdb_wall)
    model_mdb_const = _make_model(mR, mZ, 3; dissipation = mdb_const)
    model_mdb_corner = _make_model(
        mR, mZ, 3; dissipation = MetriplecticDoubleBracket(mdb_wall.alpha(R_q[1], Z_q[1])))
    _check_mdb_enstrophy_and_mu1(model_mdb, model_mdb_const, model_mdb_corner, model_id)
end

function _check_mdb_enstrophy_and_mu1(
        @nospecialize(model_mdb),
        @nospecialize(model_mdb_const),
        @nospecialize(model_mdb_corner),
        @nospecialize(model_id)
)
    T = eltype(model_id)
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
    @_check enstrophy_rate <= convert(T, 32) * eps(T) * enstrophy_scale

    # Spatially varying alpha(R, Z) differs from constant corner value via residual!
    @_check norm(rvp .- rvp_corner) > convert(T, 0.5) * norm(rvp)

    # Discrete vorticity integral rate d/dt int varpi dmu = iota_d' * (M_dir_mu \ r_varpi)
    fs_d = model_id.space.algebraic.phi
    iota_d = fs_d.X0 * fs_d.W_weighted * fs_d.Y0T
    vpdot_wall = similar(rvp)
    vpdot_const = similar(rvp_const)
    SimpleSplines.mass_solve!(vpdot_wall, model_id.M_dir_mu, rvp, model_id.work.work_dir)
    SimpleSplines.mass_solve!(
        vpdot_const, model_id.M_dir_mu, rvp_const, model_id.work.work_dir)
    g1_wall = abs(convert(T, dot(iota_d, vpdot_wall))) /
              max(convert(T, norm(iota_d) * norm(vpdot_wall)), one(T))
    g1_const = abs(convert(T, dot(iota_d, vpdot_const))) /
               max(convert(T, norm(iota_d) * norm(vpdot_const)), one(T))
    @_check g1_wall < convert(T, 5e-3)
    @_check g1_const > convert(T, 1.5) * g1_wall

    # Failing control: pure energy-losing double-bracket loses energy
    phi = field_view(u, lay, :phi)
    dH_pure_db = convert(T, dot(phi, rvp))
    @_check dH_pure_db < -convert(T, 1e-10) * max(convert(T, norm(phi) * norm(rvp)), one(T))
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
    model_ideal = _make_model(mR, mZ, 2)

    g_mu = GlobalRelaxation(convert(T, 0.1))
    @_check eltype(g_mu) === T && g_mu.weight === :mu
    g_V = GlobalRelaxation(convert(T, 0.1); weight = :V)
    @_check eltype(g_V) === T && g_V.weight === :V
    g_neg0 = GlobalRelaxation(-zero(T))
    @_check eltype(g_neg0) === T && iszero(g_neg0.gamma0) && !signbit(g_neg0.gamma0)
    g_typed = GlobalRelaxation{T}(1 // 10; weight = :V)
    @_check eltype(g_typed) === T && g_typed.weight === :V
    @_check g_mu == GlobalRelaxation(convert(T, 0.1); weight = :mu)
    @_check hash(g_mu) == hash(GlobalRelaxation(convert(T, 0.1); weight = :mu))
    @_check g_mu != g_V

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
            () -> _make_model(mR, mZ, 2; dissipation = GlobalRelaxation(1e300)))
        _check_throws(
            r"^ArgumentError: GlobalRelaxation: positive gamma0 underflows to zero in Float32",
            () -> _make_model(mR, mZ, 2; dissipation = GlobalRelaxation(1e-300)))
    end

    model_zero = _make_model(
        mR, mZ, 2; dissipation = GlobalRelaxation(zero(T)))
    @_check model_zero.dissipation === nothing
    @_check model_zero.diss_work === nothing
    u = _nontrivial_mt_state(model_ideal)
    v = _det_perturbation(model_ideal, 102)
    _check_zero_residual_match(model_zero, model_ideal, u, v; check_jvp = true)
end

@noinline function _test_global_case_concrete(
        @nospecialize(model),
        @nospecialize(model_ideal),
        u::Vector{T}, v::Vector{T}
) where {T <: AbstractFloat}
    tol = convert(T, 64) * eps(T)
    rd = _diss_tendency(model, model_ideal, u)
    @_check eltype(rd) === T
    rates = _tendency_rates(model, u, rd)

    @_check rates.dH_scale > zero(T)
    @_check rates.dM_scale > zero(T)
    @_check abs(rates.dH) <= tol * rates.dH_scale
    @_check abs(rates.dM) <= tol * rates.dM_scale
    @_check rates.dS > zero(T)

    tp_err, tp_sc = _t_parity_error(model, model_ideal, u)
    @_check tp_err <= tol * tp_sc

    u_eq = blob_metriplectic_mhd(model; blobs = (), phi0 = zero(T))
    rd_eq = _diss_tendency(model, model_ideal, u_eq)
    @_check all(isfinite, rd_eq)
    @_check norm(rd_eq) <= convert(T, 128) * eps(T) * max(norm(u_eq), one(T))

    u_nan = copy(u)
    u_nan[end] = T(NaN)
    r_nan = Vector{T}(undef, state_length(model))
    residual!(r_nan, model, u_nan)
    @_check any(isnan, r_nan)

    dt = convert(T, 0.02)
    cache = _make_dg_cache(model, u, dt)
    inv_prev = invariants(model, u)
    u_cur = copy(u)
    for _ in 1:3
        @_check step!(u_cur, cache).code == GeometricSolvers.SUCCESS
        inv_cur = invariants(model, u_cur)
        dg_tol = T === Float64 ? 1e-11 : 2.0f-4
        @_check abs(inv_cur.energy - inv_prev.energy) <= dg_tol * abs(inv_prev.energy)
        @_check abs(inv_cur.mass - inv_prev.mass) <= dg_tol * abs(inv_prev.mass)
        @_check inv_cur.entropy > inv_prev.entropy
        inv_prev = inv_cur
    end
    _check_forwarddiff_jvp(model, u, u_cur, v, dt)
    return nothing
end

function _test_global_laws(::Type{T}) where {T <: AbstractFloat}
    mR, mZ = _make_mt_meshes(T, 5, 5)
    model_ideal = _make_model(mR, mZ, 2)
    u = _nontrivial_mt_state(model_ideal)
    v = _det_perturbation(model_ideal, 303)

    for wt in (:mu, :V)
        gamma0 = wt === :mu ? convert(T, 0.5) : convert(T, 5e-5)
        model = _make_model(
            mR, mZ, 2; dissipation = GlobalRelaxation(gamma0; weight = wt))
        _test_global_case_concrete(model, model_ideal, u, v)
    end

    # :mu and :V inner-product weights produce distinct relaxation tendencies
    m_mu_cmp = _make_model(
        mR, mZ, 2; dissipation = GlobalRelaxation(convert(T, 0.5); weight = :mu))
    m_V_cmp = _make_model(
        mR, mZ, 2; dissipation = GlobalRelaxation(convert(T, 0.5); weight = :V))
    rd_mu_cmp = _diss_tendency(m_mu_cmp, model_ideal, u)
    rd_V_cmp = _diss_tendency(m_V_cmp, model_ideal, u)
    @_check norm(rd_V_cmp .- rd_mu_cmp) > convert(T, 1e-3) * norm(rd_mu_cmp)

    # Failing control: unprojected mass slot breaks mass conservation
    lay = model_ideal.layout
    Magnetohydrodynamics._mt_compute_functional_derivs!(
        model_ideal, field_view(u, lay, :m), field_view(u, lay, :stilde),
        field_view(u, lay, :phi), model_ideal.work)
    b_val = convert(T, dot(model_ideal.iota_free_mu, model_ideal.work.T_hat))
    unproj_m_rate = abs(convert(T,
        convert(T, 0.5) * b_val *
        dot(model_ideal.iota_free_mu, model_ideal.work.H_m_hat)))
    @_check unproj_m_rate > convert(T, 1e-3)

    for p_deg in 1:4
        mRp, mZp = _make_mt_meshes(T, 4, 4)
        mp = _make_model(
            mRp, mZp, p_deg;
            dissipation = GlobalRelaxation(convert(T, 0.5); weight = :mu))
        mp_id = _make_model(mRp, mZp, p_deg)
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
function _check_residual_throws(re::Regex, @nospecialize(model),
        u::Vector{T}) where {T <: AbstractFloat}
    r = Vector{T}(undef, state_length(model))
    _check_throws(re, () -> residual!(r, model, u))
    return nothing
end

function _test_sdc_validation(::Type{T}) where {T <: AbstractFloat}
    mR, mZ = _make_mt_meshes(T, 5, 5)
    model_ideal = _make_model(mR, mZ, 2)

    c_empty = StateDependentClosure()
    m_empty = _make_model(mR, mZ, 2; dissipation = c_empty)
    @_check m_empty.dissipation === nothing
    @_check m_empty.diss_work === nothing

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
        () -> _make_model(
            mR, mZ, 1;
            dissipation = StateDependentClosure(
                eta = _TestSDCFn(:eta, convert(T, 1e-4), convert(T, 2.0)),
                zeta_b = zero_sdc, alpha = zero_sdc)))

    # zeta_b-only and alpha-only work at p = 1
    m_p1 = _make_model(
        mR, mZ, 1;
        dissipation = StateDependentClosure(
            zeta_b = _TestSDCFn(:zb, convert(T, 1e-4), zero(T)),
            alpha = _TestSDCFn(:alpha, convert(T, 2e-6), zero(T))))
    u_p1 = _nontrivial_mt_state(_make_model(mR, mZ, 1))
    _check_residual_finite(m_p1, u_p1)

    # Negative / non-finite / Bool return at background throws ArgumentError
    _check_throws(
        r"^ArgumentError: StateDependentClosure: eta\(z\) must return a finite Real >= 0",
        () -> _make_model(
            mR, mZ, 2;
            dissipation = StateDependentClosure(
                eta = _TestSDCFn(:neg, convert(T, 0.01), zero(T)),
                zeta_b = zero_sdc, alpha = zero_sdc)))
    _check_throws(
        r"^ArgumentError: StateDependentClosure: zeta_b\(z\) must return a finite Real >= 0",
        () -> _make_model(
            mR, mZ, 2;
            dissipation = StateDependentClosure(
                eta = zero_sdc,
                zeta_b = _TestSDCFn(:nan, zero(T), zero(T)),
                alpha = zero_sdc)))
    _check_throws(
        r"^ArgumentError: StateDependentClosure: alpha\(z\) must return a finite Real >= 0",
        () -> _make_model(
            mR, mZ, 2;
            dissipation = StateDependentClosure(
                eta = zero_sdc, zeta_b = zero_sdc,
                alpha = _TestSDCFn(:bool, zero(T), zero(T)))))

    # Runtime negative value on finite state throws ArgumentError
    m_neg_rt = _make_model(
        mR, mZ, 2;
        dissipation = StateDependentClosure(
            eta = _TestSDCFn(:eta, convert(T, 1e-4), -convert(T, 1e4)),
            zeta_b = zero_sdc, alpha = zero_sdc, symmetrize = true))
    u = _nontrivial_mt_state(model_ideal)
    re_neg_eta = r"^ArgumentError: StateDependentClosure: eta\(z\) returned negative"
    _check_residual_throws(re_neg_eta, m_neg_rt, u)
    jv_neg = similar(u)
    v_neg = _det_perturbation(model_ideal, 408)
    _check_throws(re_neg_eta, () -> jvp!(jv_neg, m_neg_rt, u, v_neg))
    m_neg_rt_unsym = _make_model(
        mR, mZ, 2;
        dissipation = StateDependentClosure(
            eta = _TestSDCFn(:eta, convert(T, 1e-4), -convert(T, 1e4)),
            zeta_b = zero_sdc, alpha = zero_sdc, symmetrize = false))
    _check_residual_throws(re_neg_eta, m_neg_rt_unsym, u)
    _check_throws(re_neg_eta, () -> jvp!(jv_neg, m_neg_rt_unsym, u, v_neg))

    # Concrete-float-only callbacks rejected at setup; constant scalar callbacks remain valid
    re_dual_eta = r"^ArgumentError: StateDependentClosure: eta\(z\) must accept generic Real or Number \(ForwardDiff\.Dual\).*ForwardDiff\.Dual"
    re_dual_zb = r"^ArgumentError: StateDependentClosure: zeta_b\(z\) must accept generic Real or Number \(ForwardDiff\.Dual\).*ForwardDiff\.Dual"
    re_dual_al = r"^ArgumentError: StateDependentClosure: alpha\(z\) must accept generic Real or Number \(ForwardDiff\.Dual\).*ForwardDiff\.Dual"
    conc_fn = _TestSDCFn(:concrete_T, one(T), zero(T))
    _check_throws(
        re_dual_eta,
        () -> _make_model(
            mR, mZ, 2; dissipation = StateDependentClosure(eta = conc_fn)))
    _check_throws(
        re_dual_zb,
        () -> _make_model(
            mR, mZ, 2; dissipation = StateDependentClosure(zeta_b = conc_fn)))
    _check_throws(
        re_dual_al,
        () -> _make_model(
            mR, mZ, 2; dissipation = StateDependentClosure(alpha = conc_fn)))
    re_ret_eta = r"^ArgumentError: StateDependentClosure: eta\(z\) must return a compatible non-Bool Real or ForwardDiff\.Dual scalar on dual inputs"
    re_ret_zb = r"^ArgumentError: StateDependentClosure: zeta_b\(z\) must return a compatible non-Bool Real or ForwardDiff\.Dual scalar on dual inputs"
    re_ret_al = r"^ArgumentError: StateDependentClosure: alpha\(z\) must return a compatible non-Bool Real or ForwardDiff\.Dual scalar on dual inputs"
    _check_throws(
        re_ret_eta,
        () -> _make_model(
            mR, mZ, 2;
            dissipation = StateDependentClosure(
                eta = _TestSDCFn(:bool_dual, convert(T, 1e-4), zero(T)))))
    _check_throws(
        re_ret_zb,
        () -> _make_model(
            mR, mZ, 2;
            dissipation = StateDependentClosure(
                zeta_b = _TestSDCFn(:bool_dual, convert(T, 1e-4), zero(T)))))
    _check_throws(
        re_ret_al,
        () -> _make_model(
            mR, mZ, 2;
            dissipation = StateDependentClosure(
                alpha = _TestSDCFn(:bool_dual, convert(T, 1e-4), zero(T)))))

    # Incompatible ForwardDiff.Dual outputs (untagged, foreign tag, Bool-valued, zero-chunk) rejected at setup
    MHD = Magnetohydrodynamics
    T1_sdc = MHD._relax_dual1_tag(T)
    FT_sdc = typeof(ForwardDiff.Tag(_TestSDCFn, T))
    bad_duals_sdc = (
        ForwardDiff.Dual(convert(T, 1e-4), zero(T)),
        ForwardDiff.Dual(true, false),
        ForwardDiff.Dual{FT_sdc, T, 1}(convert(T, 1e-4), ForwardDiff.Partials((zero(T),))),
        ForwardDiff.Dual{T1_sdc, Bool, 1}(true, ForwardDiff.Partials((false,))),
        ForwardDiff.Dual{T1_sdc, T, 0}(convert(T, 1e-4), ForwardDiff.Partials{0, T}(()))
    )
    for bad_d in bad_duals_sdc
        bad_fn = z -> z.T isa ForwardDiff.Dual ? bad_d : convert(T, 1e-4)
        _check_throws(
            re_ret_eta,
            () -> _make_model(mR, mZ, 2; dissipation = StateDependentClosure(eta = bad_fn)))
        _check_throws(
            re_ret_zb,
            () -> _make_model(
                mR, mZ, 2; dissipation = StateDependentClosure(zeta_b = bad_fn)))
        _check_throws(
            re_ret_al,
            () -> _make_model(
                mR, mZ, 2; dissipation = StateDependentClosure(alpha = bad_fn)))
    end

    m_const_sdc = _make_model(
        mR, mZ, 2;
        dissipation = StateDependentClosure(
            eta = _TestSDCFn(:const_val, convert(T, 1e-4), zero(T)),
            zeta_b = _TestSDCFn(:const_val, convert(T, 2e-4), zero(T)),
            alpha = _TestSDCFn(:const_val, convert(T, 1e-5), zero(T))))
    v_const = _det_perturbation(model_ideal, 409)
    jv_const = similar(u)
    _check_residual_finite(m_const_sdc, u)
    jvp!(jv_const, m_const_sdc, u, v_const)
    @_check all(isfinite, jv_const)

    # Overflow-safe and subnormal-preserving T-symmetrization mean
    mkd = MHD._relax_dual1
    z_sym = MHD._sdc_state_tuple(
        convert(T, 10), zero(T), convert(T, 100), zero(T), zero(T), zero(T),
        one(T), one(T), zero(T), zero(T), zero(T), zero(T), zero(T), zero(T))
    z_sym_d = MHD._sdc_state_tuple(
        mkd(convert(T, 10), zero(T)), mkd(zero(T), zero(T)),
        mkd(convert(T, 100), zero(T)), mkd(zero(T), zero(T)),
        mkd(zero(T), zero(T)), mkd(zero(T), zero(T)),
        mkd(one(T), zero(T)), mkd(floatmax(T), floatmax(T)),
        mkd(zero(T), zero(T)), mkd(zero(T), zero(T)),
        mkd(zero(T), zero(T)), mkd(zero(T), zero(T)),
        mkd(zero(T), zero(T)), mkd(zero(T), zero(T)))
    fmax = floatmax(T)
    subn = nextfloat(zero(T))
    @_check MHD._eval_sdc_coeff(
        _TestSDCFn(:const_val, fmax, zero(T)), "eta", z_sym, true, T) == fmax
    @_check MHD._eval_sdc_coeff(
        _TestSDCFn(:const_val, subn, zero(T)), "eta", z_sym, true, T) == subn
    val_fm, der_fm = MHD._eval_sdc_coeff_dual(_sdc_get_T, "eta", z_sym_d, true, T)
    @_check val_fm == fmax && der_fm == fmax
    z_sub_d = MHD._sdc_state_tuple(
        mkd(convert(T, 10), zero(T)), mkd(zero(T), zero(T)),
        mkd(convert(T, 100), zero(T)), mkd(zero(T), zero(T)),
        mkd(zero(T), zero(T)), mkd(zero(T), zero(T)),
        mkd(one(T), zero(T)), mkd(subn, subn),
        mkd(zero(T), zero(T)), mkd(zero(T), zero(T)),
        mkd(zero(T), zero(T)), mkd(zero(T), zero(T)),
        mkd(zero(T), zero(T)), mkd(zero(T), zero(T)))
    val_sub, der_sub = MHD._eval_sdc_coeff_dual(_sdc_get_T, "eta", z_sub_d, true, T)
    @_check val_sub == subn && der_sub == subn
end

@noinline function _test_sdc_concrete(
        @nospecialize(model_sym),
        @nospecialize(model_unsym),
        @nospecialize(model_ideal),
        u::Vector{T}, v::Vector{T}
) where {T <: AbstractFloat}
    tol = convert(T, 64) * eps(T)
    rd_sym = _diss_tendency(model_sym, model_ideal, u)
    @_check eltype(rd_sym) === T
    rates_sym = _tendency_rates(model_sym, u, rd_sym)
    @_check rates_sym.dH_scale > zero(T)
    @_check abs(rates_sym.dH) <= tol * rates_sym.dH_scale
    @_check iszero(rates_sym.dM_scale)
    @_check rates_sym.dS > zero(T)

    # T-parity holds to machine precision under algebraic symmetrization
    tp_err_sym, tp_sc_sym = _t_parity_error(model_sym, model_ideal, u)
    @_check tp_err_sym <= tol * tp_sc_sym

    # FAILING CONTROL: unsymmetrized linear-in-Phi viscosity breaks T-parity!
    tp_err_unsym, tp_sc_unsym = _t_parity_error(model_unsym, model_ideal, u)
    @_check tp_err_unsym > convert(T, 1e-3) * tp_sc_unsym

    u_nan = copy(u)
    u_nan[1] = T(NaN)
    r_nan = Vector{T}(undef, state_length(model_sym))
    residual!(r_nan, model_sym, u_nan)
    @_check any(isnan, r_nan)

    dt = convert(T, 0.01)
    cache = _make_dg_cache(model_sym, u, dt)
    inv0 = invariants(model_sym, u)
    u_step = copy(u)
    for _ in 1:2
        @_check step!(u_step, cache).code == GeometricSolvers.SUCCESS
    end
    inv1 = invariants(model_sym, u_step)
    dg_tol = T === Float64 ? 1e-11 : 2.0f-4
    @_check abs(inv1.energy - inv0.energy) <= dg_tol * abs(inv0.energy)
    @_check abs(inv1.mass - inv0.mass) <= dg_tol * abs(inv0.mass)
    @_check abs(inv1.m_l2 - inv0.m_l2) <= dg_tol * abs(inv0.m_l2)
    @_check inv1.entropy > inv0.entropy

    _check_forwarddiff_jvp(model_sym, u, u_step, v, dt)
    _check_forwarddiff_jvp(model_unsym, u, u_step, v, dt)
    return u_step
end

function _test_sdc_laws(::Type{T}) where {T <: AbstractFloat}
    mR, mZ = _make_mt_meshes(T, 5, 5)
    model_ideal = _make_model(mR, mZ, 2)
    u = _nontrivial_mt_state(model_ideal; phi_amp = convert(T, 0.02))
    v = _det_perturbation(model_ideal, 404)

    eta_fn = _TestSDCFn(:eta, convert(T, 1e-4), convert(T, 10.0))
    zetab_fn = _TestSDCFn(:zb, convert(T, 1e-4), zero(T))
    alpha_fn = _TestSDCFn(:alpha, convert(T, 2e-6), zero(T))
    zero_sdc = _TestSDCFn(:zero, zero(T), zero(T))

    closure_sym = StateDependentClosure(
        eta = eta_fn, zeta_b = zetab_fn, alpha = alpha_fn)
    @_check closure_sym.symmetrize === true
    @_check closure_sym == StateDependentClosure(eta_fn, zetab_fn, alpha_fn)
    @_check hash(closure_sym) == hash(StateDependentClosure(eta_fn, zetab_fn, alpha_fn))
    model_sym = _make_model(mR, mZ, 2; dissipation = closure_sym)

    closure_unsym = StateDependentClosure(
        eta = eta_fn, zeta_b = zero_sdc, alpha = zero_sdc; symmetrize = false)
    model_unsym = _make_model(mR, mZ, 2; dissipation = closure_unsym)
    u_step = _test_sdc_concrete(model_sym, model_unsym, model_ideal, u, v)

    # zeta_b-only branch (eta === nothing, alpha === nothing) at p = 2 and p = 1
    zb_only_fn = _TestSDCFn(:zb, convert(T, 5e-3), convert(T, 10.0))
    zb_sym = StateDependentClosure(zeta_b = zb_only_fn)
    zb_unsym = StateDependentClosure(zeta_b = zb_only_fn; symmetrize = false)
    for p_deg in (2, 1)
        m_id_p = p_deg == 2 ? model_ideal : _make_model(mR, mZ, p_deg)
        u_p = p_deg == 2 ? u : _nontrivial_mt_state(m_id_p; phi_amp = convert(T, 0.02))
        v_p = p_deg == 2 ? v : _det_perturbation(m_id_p, 405)
        m_zb_sym = _make_model(mR, mZ, p_deg; dissipation = zb_sym)
        m_zb_unsym = _make_model(mR, mZ, p_deg; dissipation = zb_unsym)
        _test_sdc_concrete(m_zb_sym, m_zb_unsym, m_id_p, u_p, v_p)
    end

    # ::Real-annotated callbacks and standard math (atan, asin) match ForwardDiff JVP
    dt_ext = convert(T, 0.01)
    m_real_sdc = _make_model(
        mR, mZ, 2;
        dissipation = StateDependentClosure(
            eta = _TestSDCFn(:real_typed, convert(T, 1e-4), convert(T, 2.0)),
            zeta_b = _TestSDCFn(:real_typed, convert(T, 1e-4), convert(T, 1.5)),
            alpha = _TestSDCFn(:real_typed, convert(T, 2e-6), convert(T, 0.5))))
    _check_forwarddiff_jvp(m_real_sdc, u, u_step, v, dt_ext)

    m_math_sdc = _make_model(
        mR, mZ, 2;
        dissipation = StateDependentClosure(
            eta = _TestSDCFn(:atan_asin, convert(T, 1e-4), zero(T)),
            zeta_b = _TestSDCFn(:atan_asin, convert(T, 1e-4), zero(T)),
            alpha = _TestSDCFn(:atan_asin, convert(T, 2e-6), zero(T))))
    _check_forwarddiff_jvp(m_math_sdc, u, u_step, v, dt_ext)

    m_nested_sdc = _make_model(
        mR, mZ, 2;
        dissipation = StateDependentClosure(
            eta = _TestSDCFn(:nested_fd, convert(T, 1e-4), zero(T)),
            zeta_b = _TestSDCFn(:nested_fd, convert(T, 1e-4), zero(T)),
            alpha = _TestSDCFn(:nested_fd, convert(T, 2e-6), zero(T))))
    _check_forwarddiff_jvp(m_nested_sdc, u, u_step, v, dt_ext)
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
