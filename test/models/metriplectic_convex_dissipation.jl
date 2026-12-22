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
# 1. ConvexDissipationPotential (SOL heat-flux limiter & custom potentials)
# ---------------------------------------------------------------------------
function _test_cdp_validation(::Type{T}) where {T <: AbstractFloat}
    mR, mZ = _make_mt_meshes(T, 5, 5)

    sol_kw = ConvexDissipationPotential(;
        kappa = convert(T, 0.02), alpha_fs = convert(T, 0.5))
    sol_pos = ConvexDissipationPotential(convert(T, 0.02), convert(T, 0.5))
    @_check eltype(sol_kw) === T && eltype(sol_pos) === T
    @_check sol_kw == sol_pos && hash(sol_kw) == hash(sol_pos)
    # The type parameters are the potential's and the gradient's types, not the precision, so
    # no ConvexDissipationPotential{T}(kappa, alpha_fs) form exists.
    _check_throws(
        r"^MethodError: no method matching \(?(Magnetohydrodynamics\.)?ConvexDissipationPotential\{",
        () -> ConvexDissipationPotential{T}(convert(T, 0.02), convert(T, 0.5)))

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
            () -> _make_model(
                mR, mZ, 2;
                dissipation = ConvexDissipationPotential(
                    _TestCustomPot(:quartic, convert(T, 0.01), convert(T, 0.02));
                    gradient = _TestCustomGrad{T}(gmode, one(T), one(T)))))
    end

    if T === Float32
        _check_throws(
            r"^ArgumentError: ConvexDissipationPotential: kappa overflows in Float32",
            () -> _make_model(
                mR, mZ, 2; dissipation = ConvexDissipationPotential(1e300, 0.5)))
        _check_throws(
            r"^ArgumentError: ConvexDissipationPotential: positive kappa underflows to zero in Float32",
            () -> _make_model(
                mR, mZ, 2; dissipation = ConvexDissipationPotential(1e-300, 0.5)))
        _check_throws(
            r"^ArgumentError: ConvexDissipationPotential: alpha_fs overflows in Float32",
            () -> _make_model(
                mR, mZ, 2; dissipation = ConvexDissipationPotential(0.02, 1e300)))
        _check_throws(
            r"^ArgumentError: ConvexDissipationPotential: alpha_fs underflows to zero in Float32",
            () -> _make_model(
                mR, mZ, 2; dissipation = ConvexDissipationPotential(0.02, 1e-300)))
    end

    m_zero = _make_model(
        mR, mZ, 2;
        dissipation = ConvexDissipationPotential(zero(T), convert(T, 0.5)))
    @_check m_zero.dissipation === nothing
    @_check m_zero.diss_work === nothing
    model_ideal = _make_model(mR, mZ, 2)
    u_z = _nontrivial_mt_state(model_ideal)
    v_z = _det_perturbation(model_ideal, 501)
    _check_zero_residual_match(m_zero, model_ideal, u_z, v_z; check_jvp = true)

    z_pt = (;
        R = convert(T, 10.0), Z = zero(T), m = convert(T, 150.0),
        stilde = convert(T, 50.0), varpi = zero(T), phi = zero(T),
        n = convert(T, 1.5), T = convert(T, 4.0))
    @_check iszero(sol_kw((zero(T), zero(T)), z_pt))
    q_fs = convert(T, 0.5) * z_pt.n * (z_pt.T * sqrt(z_pt.T))

    X_small = (convert(T, 1e-4), convert(T, -2e-4))
    JR_s, JZ_s = Magnetohydrodynamics._eval_potential_flux(sol_kw, X_small, z_pt)
    q0 = convert(T, 0.02) * z_pt.T * z_pt.T
    @_check isapprox(JR_s, q0 * X_small[1]; rtol = convert(T, 1e-4))
    @_check isapprox(JZ_s, q0 * X_small[2]; rtol = convert(T, 1e-4))

    X_big = (convert(T, 3e5), convert(T, 4e5))
    JR_b, JZ_b = Magnetohydrodynamics._eval_potential_flux(sol_kw, X_big, z_pt)
    J_mag = hypot(JR_b, JZ_b)
    @_check J_mag <= q_fs * (one(T) + convert(T, 8) * eps(T))
    @_check isapprox(J_mag, q_fs; rtol = convert(T, 1e-4))
    @_check sol_kw(X_big, z_pt) > zero(T)

    # Overflow-safe large-gradient rescaling (s > 1 branch avoids bx^2 overflow to Inf)
    X_huge = (sqrt(floatmax(T)) * convert(T, 100), zero(T))
    JR_h, JZ_h = Magnetohydrodynamics._eval_potential_flux(sol_kw, X_huge, z_pt)
    @_check isfinite(JR_h) && isfinite(JZ_h)
    @_check isapprox(JR_h, q_fs; rtol = convert(T, 1e-4))
    pot_h = sol_kw(X_huge, z_pt)
    @_check isfinite(pot_h) && isapprox(pot_h, q_fs * X_huge[1]; rtol = convert(T, 1e-4))
    dn_h = convert(T, 0.1)
    dT_h = convert(T, 0.2)
    JR_hj, JZ_hj, dJR_h, dJZ_h = Magnetohydrodynamics._sol_flux_jvp(
        sol_kw.potential, X_huge[1], X_huge[2], one(T), zero(T),
        z_pt.n, dn_h, z_pt.T, dT_h)
    dq_fs_h = q_fs * (dn_h / z_pt.n + convert(T, 1.5) * dT_h / z_pt.T)
    @_check isfinite(JR_hj) && isfinite(JZ_hj) && isfinite(dJR_h) && isfinite(dJZ_h)
    @_check isapprox(dJR_h, dq_fs_h; rtol = convert(T, 1e-4))
    @_check iszero(dJZ_h)

    # Overflow/underflow-safe SOL flux limiter at extreme X, small (n, T), and large T
    sol_bigb = ConvexDissipationPotential(;
        kappa = convert(T, 10.0), alpha_fs = convert(T, 0.01))
    z_bigb = (;
        R = convert(T, 10.0), Z = zero(T), m = convert(T, 100.0), stilde = convert(T, 10.0),
        varpi = zero(T), phi = zero(T), n = one(T), T = convert(T, 4.0))
    q_fs_bb = convert(T, 0.01) * z_bigb.n * (z_bigb.T * sqrt(z_bigb.T))
    X_fm2 = (floatmax(T) / convert(T, 2), zero(T))
    JR_bb, JZ_bb = Magnetohydrodynamics._eval_potential_flux(sol_bigb, X_fm2, z_bigb)
    @_check isfinite(JR_bb) && isfinite(JZ_bb) &&
            isapprox(JR_bb, q_fs_bb; rtol = convert(T, 1e-4))
    @_check isfinite(sol_bigb((floatmax(T) / convert(T, 4), zero(T)), z_bigb))
    _, _, dJR_bb, dJZ_bb = Magnetohydrodynamics._sol_flux_jvp(
        sol_bigb.potential, X_fm2[1], X_fm2[2], one(T), zero(T),
        z_bigb.n, convert(T, 0.1), z_bigb.T, convert(T, 0.2))
    @_check isfinite(dJR_bb) && isfinite(dJZ_bb)

    z_small = (;
        R = convert(T, 10.0), Z = zero(T), m = convert(T, 1e-8), stilde = zero(T),
        varpi = zero(T), phi = zero(T), n = convert(T, 1e-10), T = convert(T, 1e-5))
    q_fs_sm = convert(T, 0.5) * z_small.n * (z_small.T * sqrt(z_small.T))
    X_ext_sm = T === Float32 ? (1.0f35, 0.0f0) : (1.0e290, 0.0)
    JR_sm, JZ_sm = Magnetohydrodynamics._eval_potential_flux(sol_kw, X_ext_sm, z_small)
    @_check isfinite(JR_sm) && isfinite(JZ_sm) &&
            isapprox(JR_sm, q_fs_sm; rtol = convert(T, 1e-4))

    sol_c0 = ConvexDissipationPotential(;
        kappa = convert(T, 1e-12), alpha_fs = convert(T, 1e-12))
    z_c0 = (;
        R = convert(T, 10.0), Z = zero(T), m = convert(T, 1e-8), stilde = zero(T),
        varpi = zero(T), phi = zero(T), n = convert(T, 1e-12), T = convert(T, 1e-8))
    q_fs_c0 = convert(T, 1e-12) * z_c0.n * (z_c0.T * sqrt(z_c0.T))
    X_c0 = T === Float32 ? (1.0f30, 0.0f0) : (1.0e250, 0.0)
    JR_c0, JZ_c0 = Magnetohydrodynamics._eval_potential_flux(sol_c0, X_c0, z_c0)
    @_check isfinite(JR_c0) && isapprox(JR_c0, q_fs_c0; rtol = convert(T, 1e-4)) &&
            iszero(JZ_c0)

    T_big = T === Float32 ? 1.0f20 : 1.0e160
    z_bigT = (;
        R = convert(T, 10.0), Z = zero(T), m = convert(T, 100.0), stilde = zero(T),
        varpi = zero(T), phi = zero(T), n = one(T), T = T_big)
    JR_bT, JZ_bT = Magnetohydrodynamics._eval_potential_flux(sol_kw, (one(T), zero(T)), z_bigT)
    @_check isfinite(JR_bT) && iszero(JZ_bT)

    # Cold finite T_bg does not overflow inv(T)^2 to NaN on uniform equilibrium or positive blob
    T_cold = T === Float32 ? 1.0f-20 : 1.0e-160
    m_cold = _make_model(mR, mZ, 2; T_bg = T_cold, dissipation = sol_kw)
    u_cold = blob_metriplectic_mhd(m_cold; blobs = (), phi0 = zero(T))
    r_cold = Vector{T}(undef, state_length(m_cold))
    jv_cold = Vector{T}(undef, state_length(m_cold))
    residual!(r_cold, m_cold, u_cold)
    jvp!(jv_cold, m_cold, u_cold, ones(T, state_length(m_cold)))
    @_check all(isfinite, r_cold) && all(isfinite, jv_cold)

    u_cold_blob = blob_metriplectic_mhd(
        m_cold;
        blobs = ((convert(T, 10.0), zero(T), convert(T, 0.25), convert(T, 0.1),
            convert(T, 0.2) * T_cold),),
        phi0 = zero(T))
    r_cb = Vector{T}(undef, state_length(m_cold))
    jv_cb = Vector{T}(undef, state_length(m_cold))
    residual!(r_cb, m_cold, u_cold_blob)
    jvp!(jv_cb, m_cold, u_cold_blob, ones(T, state_length(m_cold)))
    @_check !any(isnan, r_cb) && all(isfinite, r_cb)
    @_check !any(isnan, jv_cb) && all(isfinite, jv_cb)

    # _SOLFluxLimiter hostile, non-power-of-2, subnormal, floatmax, Inf/NaN, and Dual checks
    _test_sol_limiter_extremes(T)

    # Custom potential end-to-end edge checks, SOL cross-term checks, and setup guards
    _test_cdp_custom_and_sol_guards(T, mR, mZ)

    # End-to-end NaN propagation in custom ConvexDissipationPotential using abs(z.varpi)
    mod_abs_ad = _make_model(
        mR, mZ, 2;
        dissipation = ConvexDissipationPotential(_TestCustomPot(:abs_varpi, convert(T, 0.01), zero(T))))
    mod_abs_gr = _make_model(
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
    @_check any(isnan, field_view(r_abs_ad, mod_abs_ad.layout, :stilde))
    @_check any(isnan, field_view(r_abs_gr, mod_abs_gr.layout, :stilde))
    @_check any(isnan, field_view(jv_abs_gr, mod_abs_gr.layout, :stilde))

    # End-to-end ConvexDissipationPotential hypot JVP vs ForwardDiff
    m_hyp = _make_model(
        mR, mZ, 2;
        dissipation = ConvexDissipationPotential(
            _TestCustomPot(:hypot, convert(T, 0.015), convert(T, 1.5))))
    u_hyp = _nontrivial_mt_state(m_hyp)
    v_hyp = _det_perturbation(m_hyp, 511)
    _check_forwarddiff_jvp(m_hyp, u_hyp, u_hyp, v_hyp, convert(T, 0.02))

    # 1x1 minimal-mesh ConvexDissipationPotential residual!/jvp!/dg_residual!/dg_jvp! + ForwardDiff
    mR1, mZ1 = _make_mt_meshes(T, 1, 1)
    m_1x1 = _make_model(mR1, mZ1, 2; dissipation = sol_kw)
    u_1x1 = _nontrivial_mt_state(m_1x1)
    v_1x1 = _det_perturbation(m_1x1, 513)
    r_1x1 = Vector{T}(undef, state_length(m_1x1))
    jv_1x1 = Vector{T}(undef, state_length(m_1x1))
    residual!(r_1x1, m_1x1, u_1x1)
    jvp!(jv_1x1, m_1x1, u_1x1, v_1x1)
    @_check all(isfinite, r_1x1) && all(isfinite, jv_1x1)
    _check_forwarddiff_jvp(m_1x1, u_1x1, u_1x1, v_1x1, convert(T, 0.02))
end

function _sol_bf_ref(kappa, alpha_fs, XR, XZ, dXR, dXZ, nv, dnv, Tv, dTv)
    k = big(kappa)
    a = big(alpha_fs)
    n = big(nv)
    Tp = big(Tv)
    xr = big(XR)
    xz = big(XZ)
    dxr = big(dXR)
    dxz = big(dXZ)
    dn = big(dnv)
    dTp = big(dTv)
    beta = (k * sqrt(Tp)) / (a * n)
    u = hypot(beta * xr, beta * xz)
    D = hypot(big(1), u)
    pot = (k * Tp^2 * (xr^2 + xz^2)) / (D + big(1))
    invD = inv(D)
    jr = (k * Tp^2 * invD) * xr
    jz = (k * Tp^2 * invD) * xz
    eta2 = invD^2
    hat_uR = (beta * xr) * invD
    hat_uZ = (beta * xz) * invD
    hat_u2 = hat_uR^2 + hat_uZ^2
    dlog_J = hat_u2 * (dn / n) + (big(3) / 2 + eta2 / 2) * (dTp / Tp)
    dX_eff_R = dxr * (eta2 + hat_uZ^2) - (hat_uR * hat_uZ) * dxz
    dX_eff_Z = dxz * (eta2 + hat_uR^2) - (hat_uR * hat_uZ) * dxr
    djr = dlog_J * jr + (k * Tp^2 * invD) * dX_eff_R
    djz = dlog_J * jz + (k * Tp^2 * invD) * dX_eff_Z
    return pot, jr, jz, djr, djz
end

function _test_sol_limiter_extremes(::Type{T}) where {T <: AbstractFloat}
    MHD = Magnetohydrodynamics
    sol = ConvexDissipationPotential(; kappa = convert(T, 0.02), alpha_fs = convert(T, 0.5))
    z_mk(nv, Tv) = (;
        R = convert(T, 10), Z = zero(T), m = convert(T, 100), stilde = zero(T),
        varpi = zero(T), phi = zero(T), n = nv, T = Tv)
    z_std = z_mk(one(T), convert(T, 4.0))
    q_fs_std = convert(T, 0.5) * z_std.n * (z_std.T * sqrt(z_std.T))

    # 1. X = (+Inf, 0), (-Inf, 0), (Inf, Inf) with potential, flux, and JVP (zero and nonzero dn, dT)
    for (XR, XZ, uR0, uZ0) in (
        (T(Inf), zero(T), one(T), zero(T)),
        (-T(Inf), zero(T), -one(T), zero(T)),
        (T(Inf), T(Inf), inv(sqrt(convert(T, 2))), inv(sqrt(convert(T, 2))))
    )
        @_check sol((XR, XZ), z_std) == T(Inf)
        JR, JZ = MHD._eval_potential_flux(sol, (XR, XZ), z_std)
        @_check isfinite(JR) && isapprox(JR, q_fs_std * uR0; rtol = convert(T, 8) * eps(T))
        @_check isfinite(JZ) && isapprox(JZ, q_fs_std * uZ0; rtol = convert(T, 8) * eps(T))
        JR0, JZ0, dJR0, dJZ0 = MHD._sol_flux_jvp(
            sol.potential, XR, XZ, one(T), -one(T), z_std.n, zero(T), z_std.T, zero(T))
        @_check isapprox(JR0, q_fs_std * uR0; rtol = convert(T, 8) * eps(T))
        @_check isapprox(JZ0, q_fs_std * uZ0; rtol = convert(T, 8) * eps(T))
        @_check isfinite(dJR0) && iszero(dJR0) && isfinite(dJZ0) && iszero(dJZ0)
        dn_v, dT_v = convert(T, 0.3), convert(T, 0.7)
        _, _, dJR1, dJZ1 = MHD._sol_flux_jvp(
            sol.potential, XR, XZ, one(T), -one(T), z_std.n, dn_v, z_std.T, dT_v)
        dlog = dn_v / z_std.n + convert(T, 1.5) * dT_v / z_std.T
        @_check isapprox(dJR1, dlog * q_fs_std * uR0; rtol = convert(T, 16) * eps(T))
        @_check isapprox(dJZ1, dlog * q_fs_std * uZ0; rtol = convert(T, 16) * eps(T))
    end

    # 2. Tv = Inf, nv = Inf (D = 1), kappa = 0, NaN / non-positive guards
    z_Tinf = z_mk(one(T), T(Inf))
    @_check sol((one(T), zero(T)), z_Tinf) == T(Inf)
    JR_ti, JZ_ti = MHD._eval_potential_flux(sol, (one(T), zero(T)), z_Tinf)
    @_check JR_ti == T(Inf) && iszero(JZ_ti)
    JR_tni, JZ_tni = MHD._eval_potential_flux(sol, (-one(T), zero(T)), z_Tinf)
    @_check JR_tni == -T(Inf) && iszero(JZ_tni)
    @_check iszero(sol((zero(T), zero(T)), z_Tinf))

    z_ninf = z_mk(T(Inf), convert(T, 4.0))
    @_check isapprox(
        sol((convert(T, 3.0), convert(T, -4.0)), z_ninf),
        convert(T, 0.5) * convert(T, 0.02) * convert(T, 16.0) * convert(T, 25.0);
        rtol = convert(T, 8) * eps(T))
    JR_ni, JZ_ni, dJR_ni, dJZ_ni = MHD._sol_flux_jvp(
        sol.potential, convert(T, 3.0), convert(T, -4.0), convert(T, 0.5), convert(T, -0.2),
        T(Inf), one(T), convert(T, 4.0), convert(T, 0.4))
    kT2_ni = convert(T, 0.02) * convert(T, 16.0)
    @_check isapprox(JR_ni, kT2_ni * convert(T, 3.0); rtol = convert(T, 8) * eps(T))
    @_check isapprox(JZ_ni, kT2_ni * convert(T, -4.0); rtol = convert(T, 8) * eps(T))
    @_check isapprox(
        dJR_ni, kT2_ni *
                (convert(T, 0.5) + convert(T, 2.0) * convert(T, 0.1) * convert(T, 3.0));
        rtol = convert(T, 16) * eps(T))
    @_check isapprox(
        dJZ_ni, kT2_ni *
                (convert(T, -0.2) + convert(T, 2.0) * convert(T, 0.1) * convert(T, -4.0));
        rtol = convert(T, 16) * eps(T))

    # nv = Inf with sX = Inf
    @_check sol((T(Inf), zero(T)), z_ninf) == T(Inf)
    JR_nis, JZ_nis, dJR_nis, dJZ_nis = MHD._sol_flux_jvp(
        sol.potential, T(Inf), zero(T), one(T), zero(T),
        T(Inf), zero(T), convert(T, 4.0), zero(T))
    @_check JR_nis == T(Inf) && iszero(JZ_nis) && isnan(dJR_nis) && iszero(dJZ_nis)
    JR_nis2, JZ_nis2, dJR_nis2, dJZ_nis2 = MHD._sol_flux_jvp(
        sol.potential, -T(Inf), T(Inf), one(T), one(T),
        T(Inf), zero(T), convert(T, 4.0), zero(T))
    @_check JR_nis2 == -T(Inf) && JZ_nis2 == T(Inf) && isnan(dJR_nis2) && isnan(dJZ_nis2)

    sol_k0 = ConvexDissipationPotential(zero(T), convert(T, 0.5))
    @_check iszero(sol_k0((T(Inf), zero(T)), z_std))
    @_check MHD._eval_potential_flux(sol_k0, (T(Inf), zero(T)), z_std) == (zero(T), zero(T))
    @_check MHD._sol_flux_jvp(
        sol_k0.potential, T(Inf), zero(T), one(T), zero(T), one(T), one(T), convert(T, 4.0), one(T)) ==
            (zero(T), zero(T), zero(T), zero(T))

    for z_bad in (z_mk(one(T), T(NaN)), z_mk(one(T), -one(T)), z_mk(-one(T), one(T)))
        @_check isnan(sol((one(T), zero(T)), z_bad))
        @_check all(isnan, MHD._eval_potential_flux(sol, (one(T), zero(T)), z_bad))
        @_check all(isnan,
            MHD._sol_flux_jvp(
                sol.potential, one(T), zero(T), one(T), zero(T), z_bad.n, zero(T), z_bad.T, zero(T)))
    end
    @_check isnan(sol((T(NaN), zero(T)), z_std))
    @_check all(isnan, MHD._eval_potential_flux(sol, (zero(T), T(NaN)), z_std))

    # 3. Non-power-of-2 1e+-8 factors, subnormal/floatmin, and near-floatmax against BigFloat
    sol_np2 = ConvexDissipationPotential(; kappa = convert(T, 0.03), alpha_fs = convert(T, 0.7))
    np2_cases = (
        (convert(T, 3.1e-8), convert(T, -4.7e-8), convert(T, 1.3), convert(T, 2.7)),
        (convert(T, 3.1e8), convert(T, -4.7e8), convert(T, 1.3), convert(T, 2.7)),
        (convert(T, 3.1e-8), convert(T, -4.7e-8), convert(T, 1.3e-8), convert(T, 2.7e-8)),
        (convert(T, 3.1e8), convert(T, -4.7e8), convert(T, 1.3e8), convert(T, 2.7e8)),
        (nextfloat(zero(T)), zero(T), one(T), convert(T, 2.7)),
        (floatmin(T), -floatmin(T), convert(T, 1.3), convert(T, 2.7)),
        (convert(T, 0.8) * floatmax(T), zero(T), convert(T, 1.3), convert(T, 2.7))
    )
    for (XR, XZ, nv, Tv) in np2_cases
        dXR, dXZ, dnv, dTv = convert(T, 0.37), convert(T, -0.61),
        convert(T, 0.13) * nv, convert(T, 0.29) * Tv
        pot = sol_np2((XR, XZ), z_mk(nv, Tv))
        JR, JZ = MHD._eval_potential_flux(sol_np2, (XR, XZ), z_mk(nv, Tv))
        JRj, JZj, dJR, dJZ = MHD._sol_flux_jvp(
            sol_np2.potential, XR, XZ, dXR, dXZ, nv, dnv, Tv, dTv)
        pot_r, jr_r, jz_r, djr_r, djz_r = _sol_bf_ref(
            sol_np2.potential.kappa, sol_np2.potential.alpha_fs, XR, XZ, dXR, dXZ, nv, dnv, Tv, dTv)
        if isfinite(T(pot_r))
            @_check isapprox(pot, T(pot_r); rtol = convert(T, 32) * eps(T), atol = floatmin(T))
        end
        @_check isapprox(JR, T(jr_r); rtol = convert(T, 32) * eps(T), atol = floatmin(T))
        @_check isapprox(JZ, T(jz_r); rtol = convert(T, 32) * eps(T), atol = floatmin(T))
        @_check JRj == JR && JZj == JZ
        if isfinite(T(djr_r)) && isfinite(T(djz_r))
            @_check isapprox(dJR, T(djr_r); rtol = convert(T, 64) * eps(T), atol = floatmin(T))
            @_check isapprox(dJZ, T(djz_r); rtol = convert(T, 64) * eps(T), atol = floatmin(T))
        end
    end

    # 4. Extreme opposite-exponent scaling (eta^2, dX/sX, Tv*dX, q_fs overflow/underflow)
    # 4a. eta2 underflow when true dJR = q_fs * eta^2 / |X| is normal
    kap_e2, alp_e2, xr_e2, nv_e2, tv_e2 = T === Float32 ?
                                          (1.0f25, 1.0f10, 1.0f-7, 1.0f-5, 1.0f20) :
                                          (1.0e180, 1.0e80, 1.0e-50, 1.0e-40, 1.0e140)
    lim_e2 = ConvexDissipationPotential(kap_e2, alp_e2)
    _, _, dJR_e2, _ = MHD._sol_flux_jvp(
        lim_e2.potential, xr_e2, zero(T), one(T), zero(T), nv_e2, zero(T), tv_e2, zero(T))
    _, _, _, dJR_e2_ref, _ = _sol_bf_ref(
        kap_e2, alp_e2, xr_e2, zero(T), one(T), zero(T), nv_e2, zero(T), tv_e2, zero(T))
    @_check isfinite(dJR_e2) &&
            isapprox(dJR_e2, T(dJR_e2_ref); rtol = convert(T, 32) * eps(T))

    # 4b. dX_eff_Z / sX underflow before multiplying q_fs / D_scaled
    kap_dx, alp_dx, xr_dx, dxz_dx, tv_dx = T === Float32 ?
                                           (1.0f0, 1.0f0, 1.0f35, 1.0f-12, 1.0f20) :
                                           (1.0, 1.0, 1.0e260, 1.0e-100, 1.0e160)
    lim_dx = ConvexDissipationPotential(kap_dx, alp_dx)
    _, _, _, dJZ_dx = MHD._sol_flux_jvp(
        lim_dx.potential, xr_dx, zero(T), zero(T), dxz_dx, one(T), zero(T), tv_dx, zero(T))
    _, _, _, _, dJZ_dx_ref = _sol_bf_ref(
        kap_dx, alp_dx, xr_dx, zero(T), zero(T), dxz_dx, one(T), zero(T), tv_dx, zero(T))
    @_check isfinite(dJZ_dx) &&
            isapprox(dJZ_dx, T(dJZ_dx_ref); rtol = convert(T, 32) * eps(T))

    # 4c. tau <= 1 and sX == 0 where Tv * dXR overflows while kappa * Tv^2 * dXR is finite
    kap_a, alp_a, nv_a, tv_a, xr_a, dxr_a = T === Float32 ?
                                            (
        1.0f-30, 1.0f-5, 1.0f10, 1.0f20, 1.0f10, 1.0f20) :
                                            (
        1.0e-200, 1.0e-50, 1.0e50, 1.0e160, 1.0e50, 1.0e160)
    lim_a = ConvexDissipationPotential(kap_a, alp_a)
    _, _, djr_a, djz_a = MHD._sol_flux_jvp(
        lim_a.potential, xr_a, zero(T), dxr_a, zero(T), nv_a, zero(T), tv_a, zero(T))
    _, _, _, djr_a_ref, _ = _sol_bf_ref(
        kap_a, alp_a, xr_a, zero(T), dxr_a, zero(T), nv_a, zero(T), tv_a, zero(T))
    @_check isfinite(djr_a) &&
            isapprox(djr_a, T(djr_a_ref); rtol = convert(T, 32) * eps(T)) &&
            iszero(djz_a)
    _, _, djr_0, djz_0 = MHD._sol_flux_jvp(
        lim_a.potential, zero(T), zero(T), dxr_a, zero(T), nv_a, zero(T), tv_a, zero(T))
    _, _, _, djr_0_ref, _ = _sol_bf_ref(
        kap_a, alp_a, zero(T), zero(T), dxr_a, zero(T), nv_a, zero(T), tv_a, zero(T))
    @_check isfinite(djr_0) &&
            isapprox(djr_0, T(djr_0_ref); rtol = convert(T, 32) * eps(T)) &&
            iszero(djz_0)

    # 4d. tau <= 1 with underflowing beta, overflowing q_fs and Tv * sX
    kap_c, alp_c, tv_c, xr_c = T === Float32 ?
                               (1.0f-35, 1.0f20, 1.0f25, 1.0f20) :
                               (1.0e-250, 1.0e200, 1.0e200, 1.0e150)
    lim_c = ConvexDissipationPotential(kap_c, alp_c)
    jr_c, jz_c, djr_c, djz_c = MHD._sol_flux_jvp(
        lim_c.potential, xr_c, zero(T), one(T), zero(T), one(T), zero(T), tv_c, zero(T))
    _, jr_c_ref, _, djr_c_ref, _ = _sol_bf_ref(
        kap_c, alp_c, xr_c, zero(T), one(T), zero(T), one(T), zero(T), tv_c, zero(T))
    @_check isfinite(jr_c) && isapprox(jr_c, T(jr_c_ref); rtol = convert(T, 32) * eps(T)) &&
            iszero(jz_c)
    @_check isfinite(djr_c) &&
            isapprox(djr_c, T(djr_c_ref); rtol = convert(T, 32) * eps(T)) &&
            iszero(djz_c)

    # 4e. q_fs double-overflow and double-underflow
    kap_d, alp_d, nv_d, tv_d = T === Float32 ?
                               (1.0f20, 1.0f13, 1.0f-30, 1.0f26) :
                               (1.0e100, 1.0e100, 1.0e-200, 1.0e220)
    lim_d = ConvexDissipationPotential(kap_d, alp_d)
    pot_d = lim_d((one(T), zero(T)), z_mk(nv_d, tv_d))
    jr_d, jz_d = MHD._eval_potential_flux(lim_d, (one(T), zero(T)), z_mk(nv_d, tv_d))
    pot_d_ref, jr_d_ref, _, _, _ = _sol_bf_ref(
        kap_d, alp_d, one(T), zero(T), zero(T), zero(T), nv_d, zero(T), tv_d, zero(T))
    @_check isfinite(pot_d) && isapprox(pot_d, T(pot_d_ref); rtol = convert(T, 32) * eps(T))
    @_check isfinite(jr_d) && isapprox(jr_d, T(jr_d_ref); rtol = convert(T, 32) * eps(T)) &&
            iszero(jz_d)

    kap_qu, alp_qu, nv_qu, tv_qu, xr_qu = T === Float32 ?
                                          (1.0f0, 1.0f-15, 1.0f35, 1.0f-30, 1.0f30) :
                                          (1.0, 1.0e-120, 1.0e260, 1.0e-200, 1.0e200)
    lim_qu = ConvexDissipationPotential(kap_qu, alp_qu)
    jr_qu, _ = MHD._eval_potential_flux(lim_qu, (xr_qu, zero(T)), z_mk(nv_qu, tv_qu))
    _, jr_qu_ref, _, _, _ = _sol_bf_ref(
        kap_qu, alp_qu, xr_qu, zero(T), zero(T), zero(T), nv_qu, zero(T), tv_qu, zero(T))
    @_check isfinite(jr_qu) && isapprox(jr_qu, T(jr_qu_ref); rtol = convert(T, 32) * eps(T))
    # Saturated twin where q_fs itself avoids double-underflow in (m, e) (tau >> 1 -> JR ≈ q_fs)
    kap_qus = T === Float32 ? 1.0f10 : 1.0e80
    lim_qus = ConvexDissipationPotential(kap_qus, alp_qu)
    jr_qus, _ = MHD._eval_potential_flux(lim_qus, (xr_qu, zero(T)), z_mk(nv_qu, tv_qu))
    _, jr_qus_ref, _, _, _ = _sol_bf_ref(
        kap_qus, alp_qu, xr_qu, zero(T), zero(T), zero(T), nv_qu, zero(T), tv_qu, zero(T))
    @_check isfinite(jr_qus) &&
            isapprox(jr_qus, T(jr_qus_ref); rtol = convert(T, 32) * eps(T))

    # 4f. XR = XZ = 0.8 * floatmax(T) (hypot(XR, XZ) overflows while potential is finite)
    kap_e, alp_e, nv_e, tv_e = T === Float32 ?
                               (3.0f-29, 1.0f-10, 1.0f10, 1.0f-20) :
                               (5.0e-299, 1.0e-10, 1.0e10, 1.0e-20)
    xr_e = convert(T, 0.8) * floatmax(T)
    lim_e = ConvexDissipationPotential(kap_e, alp_e)
    pot_e = lim_e((xr_e, xr_e), z_mk(nv_e, tv_e))
    pot_e_ref, _, _, _, _ = _sol_bf_ref(
        kap_e, alp_e, xr_e, xr_e, zero(T), zero(T), nv_e, zero(T), tv_e, zero(T))
    @_check isfinite(pot_e) && isapprox(pot_e, T(pot_e_ref); rtol = convert(T, 32) * eps(T))

    # 4g. tau > 1 with small dXZ / large XR
    kap_f, alp_f, xr_f, dxz_f = T === Float32 ?
                                (1.0f20, 1.0f30, 1.0f30, 1.0f-20) :
                                (1.0e200, 1.0e200, 1.0e200, 1.0e-150)
    lim_f = ConvexDissipationPotential(kap_f, alp_f)
    _, _, _, djz_f = MHD._sol_flux_jvp(
        lim_f.potential, xr_f, zero(T), zero(T), dxz_f, one(T), zero(T), one(T), zero(T))
    _, _, _, _, djz_f_ref = _sol_bf_ref(
        kap_f, alp_f, xr_f, zero(T), zero(T), dxz_f, one(T), zero(T), one(T), zero(T))
    @_check isfinite(djz_f) && isapprox(djz_f, T(djz_f_ref); rtol = convert(T, 32) * eps(T))

    # 4h. Extreme |XR| / |XZ| ratio (Fourier, saturated, JVP cross terms, Tv = Inf)
    kap_rf, alp_rf, x_big, x_sm = T === Float32 ?
                                  (1.0f-10, 1.0f30, 1.0f30, 1.0f-20) :
                                  (1.0e-50, 1.0e200, 1.0e200, 1.0e-150)
    lim_rf = ConvexDissipationPotential(kap_rf, alp_rf)
    for (xr_r, xz_r) in ((x_big, x_sm), (x_sm, x_big), (-x_big, -x_sm))
        jr_rf, jz_rf = MHD._eval_potential_flux(lim_rf, (xr_r, xz_r), z_mk(one(T), one(T)))
        _, jr_rf_ref, jz_rf_ref, _, _ = _sol_bf_ref(
            kap_rf, alp_rf, xr_r, xz_r, zero(T), zero(T), one(T), zero(T), one(T), zero(T))
        @_check isapprox(jr_rf, T(jr_rf_ref); rtol = convert(T, 32) * eps(T))
        @_check isapprox(jz_rf, T(jz_rf_ref); rtol = convert(T, 32) * eps(T))
    end
    kap_rs, alp_rs = T === Float32 ? (1.0f0, 1.0f25) : (1.0, 1.0e180)
    lim_rs = ConvexDissipationPotential(kap_rs, alp_rs)
    for (xr_r, xz_r) in ((x_big, x_sm), (x_sm, x_big), (-x_big, -x_sm))
        for (dxr_r, dxz_r) in ((x_big, zero(T)), (zero(T), x_big))
            jr_rs, jz_rs, djr_rs, djz_rs = MHD._sol_flux_jvp(
                lim_rs.potential, xr_r, xz_r, dxr_r, dxz_r, one(T), zero(T), one(T), zero(T))
            _, jr_rs_ref, jz_rs_ref, djr_rs_ref, djz_rs_ref = _sol_bf_ref(
                kap_rs, alp_rs, xr_r, xz_r, dxr_r, dxz_r, one(T), zero(T), one(T), zero(T))
            @_check isapprox(jr_rs, T(jr_rs_ref); rtol = convert(T, 32) * eps(T))
            @_check isapprox(jz_rs, T(jz_rs_ref); rtol = convert(T, 32) * eps(T))
            @_check isapprox(djr_rs, T(djr_rs_ref); rtol = convert(T, 32) * eps(T))
            @_check isapprox(djz_rs, T(djz_rs_ref); rtol = convert(T, 32) * eps(T))
        end
    end
    jr_ti_r, jz_ti_r = MHD._eval_potential_flux(lim_rs, (x_big, x_sm), z_mk(one(T), T(Inf)))
    @_check jr_ti_r == T(Inf) && jz_ti_r == T(Inf)
    jr_ti_s, jz_ti_s = MHD._eval_potential_flux(lim_rs, (x_sm, x_big), z_mk(one(T), T(Inf)))
    @_check jr_ti_s == T(Inf) && jz_ti_s == T(Inf)
    jr_ti_n, jz_ti_n = MHD._eval_potential_flux(lim_rs, (-x_big, -x_sm), z_mk(one(T), T(Inf)))
    @_check jr_ti_n == -T(Inf) && jz_ti_n == -T(Inf)
    jr_ti_j, jz_ti_j, djr_ti_j, djz_ti_j = MHD._sol_flux_jvp(
        lim_rs.potential, x_big, zero(T), one(T), zero(T), one(T), zero(T), T(Inf), zero(T))
    @_check jr_ti_j == T(Inf) && iszero(jz_ti_j) && isnan(djr_ti_j) && iszero(djz_ti_j)
    jr_ti_j2, jz_ti_j2, djr_ti_j2, djz_ti_j2 = MHD._sol_flux_jvp(
        lim_rs.potential, x_big, x_sm, zero(T), zero(T), one(T), zero(T), T(Inf), zero(T))
    @_check jr_ti_j2 == T(Inf) && jz_ti_j2 == T(Inf) && iszero(djr_ti_j2) &&
            iszero(djz_ti_j2)
    jr_ti_inf, jz_ti_inf = MHD._eval_potential_flux(lim_rs, (T(Inf), one(T)), z_mk(one(T), T(Inf)))
    @_check jr_ti_inf == T(Inf) && iszero(jz_ti_inf)

    # 5. ForwardDiff.Dual fallback path (tau == 0, tau < 1, tau > 1)
    for (xr0, xz0) in (
        (zero(T), zero(T)),
        (convert(T, 1e-3), convert(T, -2e-3)),
        (convert(T, 3e5), convert(T, -4e5))
    )
        dxr0, dxz0, dn0, dT0 = convert(T, 0.3), convert(T, -0.7), convert(T, 0.1),
        convert(T, 0.2)
        jr_j, jz_j, djr_j, djz_j = MHD._sol_flux_jvp(
            sol.potential, xr0, xz0, dxr0, dxz0, z_std.n, dn0, z_std.T, dT0)
        djr_fd = ForwardDiff.derivative(
            t -> MHD._eval_potential_flux(
                sol, (xr0 + t * dxr0, xz0 + t * dxz0),
                z_mk(z_std.n + t * dn0, z_std.T + t * dT0))[1],
            zero(T))
        djz_fd = ForwardDiff.derivative(
            t -> MHD._eval_potential_flux(
                sol, (xr0 + t * dxr0, xz0 + t * dxz0),
                z_mk(z_std.n + t * dn0, z_std.T + t * dT0))[2],
            zero(T))
        @_check isapprox(djr_j, djr_fd; rtol = convert(T, 8) * eps(T), atol = convert(T, 8) *
                                                                              eps(T))
        @_check isapprox(djz_j, djz_fd; rtol = convert(T, 8) * eps(T), atol = convert(T, 8) *
                                                                              eps(T))
        dpot_fd = ForwardDiff.derivative(
            t -> sol((xr0 + t * dxr0, xz0 + t * dxz0), z_std), zero(T))
        @_check isapprox(
            dpot_fd, jr_j * dxr0 + jz_j * dxz0;
            rtol = convert(T, 8) * eps(T), atol = convert(T, 8) * eps(T))
    end
    return nothing
end

function _test_cdp_custom_and_sol_guards(::Type{T}, mR, mZ) where {T <: AbstractFloat}
    MHD = Magnetohydrodynamics
    fmax = floatmax(T)
    eps_fm = eps(T)
    e2_fm = -(eps_fm * eps_fm)

    # 1. End-to-end ConvexDissipationPotential with X[1]^one(T) at equilibrium (X = 0)
    mod_x1 = _make_model(
        mR, mZ, 2;
        dissipation = ConvexDissipationPotential(_TestCustomPot(:pow1, convert(T, 0.01), zero(T))))
    u_eq = blob_metriplectic_mhd(mod_x1; blobs = (), phi0 = zero(T))
    jv_x1 = similar(u_eq)
    jvp!(jv_x1, mod_x1, u_eq, ones(T, state_length(mod_x1)))
    @_check all(isfinite, jv_x1)

    cdp_p1s = ConvexDissipationPotential(_TestCustomPot(:pow1_shifted, one(T), one(T)))
    _, _, djr_p1s, djz_p1s = MHD._eval_potential_flux_jvp(
        cdp_p1s, zero(T), zero(T), one(T), zero(T),
        convert(T, 10), zero(T), convert(T, 100), zero(T),
        zero(T), zero(T), zero(T), zero(T), zero(T), zero(T),
        one(T), zero(T), one(T), zero(T))
    @_check isfinite(djr_p1s) && isfinite(djz_p1s)

    # 2. End-to-end custom potential fused FMA cancellation (:fma_cancel, :fma_abs2, :fma_cancel_e)
    cdp_fma = ConvexDissipationPotential(_TestCustomPot(:fma_cancel, zero(T), zero(T)))
    z_pt_fma = (;
        R = convert(T, 10.0), Z = zero(T), m = convert(T, 100.0),
        stilde = zero(T), varpi = zero(T), phi = zero(T),
        n = one(T), T = one(T))
    JR_fm, JZ_fm = MHD._eval_potential_flux(
        cdp_fma, (convert(T, 1.5), -convert(T, 2.5)), z_pt_fma)
    @_check isapprox(JR_fm, convert(T, 3.0); rtol = convert(T, 8) * eps(T)) &&
            isapprox(JZ_fm, -convert(T, 5.0); rtol = convert(T, 8) * eps(T))
    JR_fj, JZ_fj, dJR_fj, dJZ_fj = MHD._eval_potential_flux_jvp(
        cdp_fma, convert(T, 1.5), -convert(T, 2.5), convert(T, 0.7), -convert(T, 0.3),
        convert(T, 10), zero(T), convert(T, 100), zero(T),
        zero(T), zero(T), zero(T), zero(T), zero(T), zero(T),
        one(T), zero(T), one(T), zero(T))
    @_check isfinite(JR_fj) && isfinite(JZ_fj) && isfinite(dJR_fj) && isfinite(dJZ_fj)
    @_check isapprox(JR_fj, convert(T, 3.0); rtol = convert(T, 8) * eps(T)) &&
            isapprox(JZ_fj, -convert(T, 5.0); rtol = convert(T, 8) * eps(T)) &&
            isapprox(dJR_fj, convert(T, 1.4); rtol = convert(T, 8) * eps(T)) &&
            isapprox(dJZ_fj, -convert(T, 0.6); rtol = convert(T, 8) * eps(T))

    cdp_fma2 = ConvexDissipationPotential(_TestCustomPot(:fma_abs2, zero(T), zero(T)))
    JR_fa75, JZ_fa75 = MHD._eval_potential_flux(
        cdp_fma2, (convert(T, 0.75), zero(T)), z_pt_fma)
    @_check isfinite(JR_fa75) &&
            isapprox(JR_fa75, convert(T, 0.75); rtol = convert(T, 8) * eps(T)) &&
            iszero(JZ_fa75)
    JR_fa25, JZ_fa25, dJR_fa25, dJZ_fa25 = MHD._eval_potential_flux_jvp(
        cdp_fma2, convert(T, 0.25), zero(T), one(T), zero(T),
        convert(T, 10), zero(T), convert(T, 100), zero(T),
        zero(T), zero(T), zero(T), zero(T), zero(T), zero(T),
        one(T), zero(T), one(T), zero(T))
    @_check isfinite(JR_fa25) && isfinite(dJR_fa25) && iszero(JZ_fa25) &&
            iszero(dJZ_fa25) &&
            isapprox(JR_fa25, convert(T, 0.25); rtol = convert(T, 8) * eps(T)) &&
            isapprox(dJR_fa25, one(T); rtol = convert(T, 8) * eps(T))

    cdp_fma_e = ConvexDissipationPotential(_TestCustomPot(:fma_cancel_e, zero(T), zero(T)))
    _, _, dJR_fe, dJZ_fe = MHD._eval_potential_flux_jvp(
        cdp_fma_e, zero(T), zero(T), zero(T), one(T),
        convert(T, 10), zero(T), convert(T, 100), zero(T),
        zero(T), zero(T), zero(T), zero(T), zero(T), zero(T),
        one(T), zero(T), one(T), zero(T))
    @_check isapprox(dJR_fe, e2_fm; rtol = convert(T, 8) * eps_fm) && iszero(dJZ_fe)

    # 3. SOL flux limiter cross-term cancellation before unit-vector normalization
    kappa_rad = T === Float64 ? 1.0e20 : 1.0f12
    lim_rad = MHD._SOLFluxLimiter{T}(kappa_rad, one(T))
    XR_r, XZ_r = one(T), convert(T, 14)
    _, _, dJR_rad, dJZ_rad = MHD._sol_flux_jvp(
        lim_rad, XR_r, XZ_r, XR_r, XZ_r, one(T), zero(T), one(T), zero(T))
    @_check isfinite(dJR_rad) && isfinite(dJZ_rad)
    # Exact radial perturbation has zero transverse cross term (dJ parallel to X)
    perp_leak = abs(XZ_r * dJR_rad - XR_r * dJZ_rad) / hypot(XR_r, XZ_r)
    @_check perp_leak <= convert(T, 8) * eps(T) * hypot(dJR_rad, dJZ_rad)
    @_check hypot(dJR_rad, dJZ_rad) < (T === Float64 ? 1.0e-20 : 1.0f-12)
    # Nonparallel (orthogonal) perturbation retains full transverse response q_fs / |X|
    _, _, dJR_orth, dJZ_orth = MHD._sol_flux_jvp(
        lim_rad, XR_r, XZ_r, XZ_r, -XR_r, one(T), zero(T), one(T), zero(T))
    @_check isfinite(dJR_orth) && isfinite(dJZ_orth)
    sX_r = hypot(XR_r, XZ_r)
    @_check isapprox(dJR_orth, XZ_r / sX_r; rtol = convert(T, 16) * eps(T)) &&
            isapprox(dJZ_orth, -XR_r / sX_r; rtol = convert(T, 16) * eps(T))
    # Extreme-scale radial perturbation stays finite without overflow
    XR_ex, XZ_ex = fmax / convert(T, 32), fmax / convert(T, 4)
    _, _, dJR_ex, dJZ_ex = MHD._sol_flux_jvp(
        lim_rad, XR_ex, XZ_ex, XR_ex, XZ_ex, one(T), zero(T), one(T), zero(T))
    @_check isfinite(dJR_ex) && isfinite(dJZ_ex) && iszero(dJR_ex) && iszero(dJZ_ex)
    # Nearly parallel perturbation retains compensated determinant accuracy (no product roundoff loss)
    eps_np = eps(T)
    for (XR_np, XZ_np, dXR_np, dXZ_np) in (
        (one(T) + eps_np, one(T), one(T), one(T) - eps_np),
        (one(T), one(T) + eps_np, one(T) - eps_np, one(T))
    )
        _, _, dJR_np, dJZ_np = MHD._sol_flux_jvp(
            lim_rad, XR_np, XZ_np, dXR_np, dXZ_np, one(T), zero(T), one(T), zero(T))
        XR_b, XZ_b = big(XR_np), big(XZ_np)
        dXR_b, dXZ_b = big(dXR_np), big(dXZ_np)
        sX_b = hypot(XR_b, XZ_b)
        uR_b, uZ_b = XR_b / sX_b, XZ_b / sX_b
        tau_b = big(kappa_rad) * sX_b
        w_b = inv(tau_b)
        Ds_b = hypot(w_b, big(1))
        invDs_b = inv(Ds_b)
        hu2_b = invDs_b * invDs_b
        eta2_b = (w_b * invDs_b)^2
        pp_b = (XZ_b * dXR_b - XR_b * dXZ_b) / sX_b
        cX_b = invDs_b / sX_b
        dJR_ref = T(cX_b * (eta2_b * dXR_b + hu2_b * pp_b * uZ_b))
        dJZ_ref = T(cX_b * (eta2_b * dXZ_b - hu2_b * pp_b * uR_b))
        @_check isfinite(dJR_np) && isfinite(dJZ_np) &&
                isapprox(dJR_np, dJR_ref; rtol = convert(T, 16) * eps(T)) &&
                isapprox(dJZ_np, dJZ_ref; rtol = convert(T, 16) * eps(T))
    end
    # Exact parallel perturbation with non-unit mantissa stays parallel (zero transverse leak)
    XR_ep, XZ_ep = one(T) + eps_np, one(T)
    _, _, dJR_ep, dJZ_ep = MHD._sol_flux_jvp(
        lim_rad, XR_ep, XZ_ep, XR_ep, XZ_ep, one(T), zero(T), one(T), zero(T))
    perp_leak_ep = abs(XZ_ep * dJR_ep - XR_ep * dJZ_ep) / hypot(XR_ep, XZ_ep)
    @_check perp_leak_ep <= convert(T, 8) * eps(T) * hypot(dJR_ep, dJZ_ep)
    # Generic Dual-typed SOL JVP at extreme Tv avoids XZ*dXR overflow and q_Ds/sX underflow
    Tv_du = T === Float64 ? ldexp(one(T), -300) : ldexp(one(T), -40)
    XR_du = (one(T) / Tv_du) / Tv_du
    XZ_du = XR_du
    nv_q1 = T === Float64 ? ldexp(one(T), 450) : ldexp(one(T), 60)
    for (lim_du, nv_du, dXR_du, dXZ_du) in (
        (MHD._SOLFluxLimiter{T}(one(T), one(T)), one(T), XR_du, zero(T)),
        (MHD._SOLFluxLimiter{T}(kappa_rad, one(T)), nv_q1, XR_du, convert(T, 0.5) * XR_du)
    )
        _, _, dJR_sc, dJZ_sc = MHD._sol_flux_jvp(
            lim_du, XR_du, XZ_du, dXR_du, dXZ_du, nv_du, zero(T), Tv_du, zero(T))
        _, _, dJR_du, dJZ_du = MHD._sol_flux_jvp(
            lim_du, ForwardDiff.Dual(XR_du, zero(T)), ForwardDiff.Dual(XZ_du, zero(T)),
            ForwardDiff.Dual(dXR_du, one(T)), ForwardDiff.Dual(dXZ_du, zero(T)),
            ForwardDiff.Dual(nv_du, zero(T)), ForwardDiff.Dual(zero(T), zero(T)),
            ForwardDiff.Dual(Tv_du, zero(T)), ForwardDiff.Dual(zero(T), zero(T)))
        @_check isfinite(ForwardDiff.value(dJR_du)) &&
                isfinite(ForwardDiff.value(dJZ_du)) &&
                isfinite(ForwardDiff.partials(dJR_du, 1)) &&
                isfinite(ForwardDiff.partials(dJZ_du, 1)) &&
                isapprox(ForwardDiff.value(dJR_du), dJR_sc; rtol = convert(T, 16) *
                                                                   eps(T)) &&
                isapprox(ForwardDiff.value(dJZ_du), dJZ_sc; rtol = convert(T, 16) * eps(T))
    end

    # 4. Custom potential / gradient dual-signature setup guards and constant callbacks
    _check_throws(
        r"^ArgumentError: ConvexDissipationPotential: potential\(X, z\) must accept generic Real or Number \(ForwardDiff\.Dual\).*ForwardDiff\.Dual",
        () -> _make_model(
            mR, mZ, 2; dissipation = ConvexDissipationPotential(_TestConcretePot{T}())))
    _check_throws(
        r"^ArgumentError: ConvexDissipationPotential: potential\(X, z\) must accept generic Real or Number \(nested ForwardDiff\.Dual\).*nested ForwardDiff\.Dual",
        () -> _make_model(
            mR, mZ, 2; dissipation = ConvexDissipationPotential(_TestDualOnlyPot{T}())))
    _check_throws(
        r"^ArgumentError: ConvexDissipationPotential: gradient\(X, z\) must accept generic Real or Number \(ForwardDiff\.Dual\).*ForwardDiff\.Dual",
        () -> _make_model(
            mR, mZ, 2;
            dissipation = ConvexDissipationPotential(
                _TestCustomPot(:quartic, convert(T, 0.01), convert(T, 0.02));
                gradient = _TestConcreteGrad{T}())))
    re_pot_d1 = r"^ArgumentError: ConvexDissipationPotential: potential\(X, z\) must return a compatible non-Bool Real or ForwardDiff\.Dual scalar on dual inputs"
    re_pot_d2 = r"^ArgumentError: ConvexDissipationPotential: potential\(X, z\) must return a compatible non-Bool Real or nested ForwardDiff\.Dual scalar on nested dual inputs"
    re_grad_d1 = r"^ArgumentError: ConvexDissipationPotential: gradient\(X, z\) must return a 2-tuple of compatible non-Bool Real or ForwardDiff\.Dual scalars on dual inputs"
    _check_throws(
        re_pot_d1,
        () -> _make_model(
            mR, mZ, 2; dissipation = ConvexDissipationPotential(_TestBoolDualPot{T}())))
    _check_throws(
        re_pot_d2,
        () -> _make_model(
            mR, mZ, 2; dissipation = ConvexDissipationPotential(_TestBoolHDualPot{T}())))
    _check_throws(
        re_grad_d1,
        () -> _make_model(
            mR, mZ, 2;
            dissipation = ConvexDissipationPotential(
                _TestCustomPot(:quartic, convert(T, 0.01), convert(T, 0.02));
                gradient = _TestBoolDualGrad{T}(false))))
    _check_throws(
        re_grad_d1,
        () -> _make_model(
            mR, mZ, 2;
            dissipation = ConvexDissipationPotential(
                _TestCustomPot(:quartic, convert(T, 0.01), convert(T, 0.02));
                gradient = _TestBoolDualGrad{T}(true))))

    # Incompatible ForwardDiff.Dual outputs rejected at setup on potential (1st/2nd order) and gradient (both components)
    T1_cdp = MHD._relax_dual1_tag(T)
    T2_cdp = MHD._relax_dual2_tag(T)
    FT_cdp = typeof(ForwardDiff.Tag(_TestCustomPot, T))
    bad_duals_d1 = (
        ForwardDiff.Dual(zero(T), zero(T)),
        ForwardDiff.Dual(true, false),
        ForwardDiff.Dual{FT_cdp, T, 1}(zero(T), ForwardDiff.Partials((zero(T),))),
        ForwardDiff.Dual{T1_cdp, Bool, 1}(true, ForwardDiff.Partials((false,))),
        ForwardDiff.Dual{T1_cdp, T, 0}(zero(T), ForwardDiff.Partials{0, T}(()))
    )
    quartic_pot = _TestCustomPot(:quartic, convert(T, 0.01), convert(T, 0.02))
    for bad_d in bad_duals_d1
        _check_throws(
            re_pot_d1,
            () -> _make_model(
                mR, mZ, 2;
                dissipation = ConvexDissipationPotential(
                    (X, z) -> X[1] isa ForwardDiff.Dual ? bad_d : zero(T))))
        _check_throws(
            re_grad_d1,
            () -> _make_model(
                mR, mZ, 2;
                dissipation = ConvexDissipationPotential(
                    quartic_pot;
                    gradient = (X, z) -> X[1] isa ForwardDiff.Dual ? (bad_d, zero(T)) :
                                         (zero(T), zero(T)))))
        _check_throws(
            re_grad_d1,
            () -> _make_model(
                mR, mZ, 2;
                dissipation = ConvexDissipationPotential(
                    quartic_pot;
                    gradient = (X, z) -> X[1] isa ForwardDiff.Dual ? (zero(T), bad_d) :
                                         (zero(T), zero(T)))))
    end
    d1_bool = ForwardDiff.Dual{T1_cdp, Bool, 1}(true, ForwardDiff.Partials((false,)))
    d1_z0 = ForwardDiff.Dual{T1_cdp, T, 0}(zero(T), ForwardDiff.Partials{0, T}(()))
    d2_plain = ForwardDiff.Dual{T2_cdp, T, 1}(zero(T), ForwardDiff.Partials((zero(T),)))
    bad_duals_d2 = (
        ForwardDiff.Dual(zero(T), zero(T)),
        ForwardDiff.Dual(true, false),
        ForwardDiff.Dual{FT_cdp, T, 1}(zero(T), ForwardDiff.Partials((zero(T),))),
        ForwardDiff.Dual{T2_cdp, Bool, 1}(true, ForwardDiff.Partials((false,))),
        ForwardDiff.Dual{T2_cdp, typeof(d1_bool), 1}(d1_bool, ForwardDiff.Partials((d1_bool,))),
        ForwardDiff.Dual{T2_cdp, T, 0}(zero(T), ForwardDiff.Partials{0, T}(())),
        ForwardDiff.Dual{T2_cdp, typeof(d1_z0), 1}(d1_z0, ForwardDiff.Partials((d1_z0,))),
        ForwardDiff.Dual{T1_cdp, typeof(d2_plain), 1}(d2_plain, ForwardDiff.Partials((d2_plain,)))
    )
    for bad_h in bad_duals_d2
        _check_throws(
            re_pot_d2,
            () -> _make_model(
                mR, mZ, 2;
                dissipation = ConvexDissipationPotential(
                    (X, z) -> X[1] isa ForwardDiff.Dual &&
                              ForwardDiff.value(X[1]) isa ForwardDiff.Dual ? bad_h :
                              zero(T))))
    end
    # Direct _eval_potential_flux with outer ForwardDiff.Dual X and plain T z converts z fields to R
    d_mix = ConvexDissipationPotential(
        (X, z) -> (z.R + z.Z + z.m + z.stilde + z.varpi + z.phi + z.n + z.T) *
                  (convert(T, 0.5) * X[1] * X[1] + convert(T, 0.3) * X[2] * X[2]))
    z_mix = MHD._cdp_state_tuple(
        convert(T, 10.0), convert(T, 0.25), convert(T, 1.5), convert(T, 0.5),
        convert(T, 0.1), convert(T, 0.2), convert(T, 0.4), convert(T, 2.0))
    c_mix = convert(T, 10.0 + 0.25 + 1.5 + 0.5 + 0.1 + 0.2 + 0.4 + 2.0)
    d_jR_m = ForwardDiff.derivative(
        s -> MHD._eval_potential_flux(
            d_mix, (convert(T, 1.5) + s, convert(T, -0.5) + convert(T, 2.0) * s), z_mix)[1],
        zero(T))
    d_jZ_m = ForwardDiff.derivative(
        s -> MHD._eval_potential_flux(
            d_mix, (convert(T, 1.5) + s, convert(T, -0.5) + convert(T, 2.0) * s), z_mix)[2],
        zero(T))
    @_check isapprox(d_jR_m, c_mix; rtol = convert(T, 8) * eps(T))
    @_check isapprox(d_jZ_m, convert(T, 0.6) * c_mix * convert(T, 2.0);
        rtol = convert(T, 8) * eps(T))
    # Concrete potential paired with generic analytic gradient is valid (dual inputs only reach gradient)
    m_cg = _make_model(
        mR, mZ, 2;
        dissipation = ConvexDissipationPotential(
            _TestConcretePot{T}();
            gradient = _TestCustomGrad(convert(T, 0.01), convert(T, 0.02))))
    u_cg = _nontrivial_mt_state(m_cg)
    v_cg = _det_perturbation(m_cg, 513)
    _check_residual_finite(m_cg, u_cg)
    jv_cg = similar(u_cg)
    jvp!(jv_cg, m_cg, u_cg, v_cg)
    @_check all(isfinite, jv_cg)
    # Constant potential and constant gradient remain valid
    m_const_p = _make_model(
        mR, mZ, 2; dissipation = ConvexDissipationPotential(_TestConstPot(zero(T))))
    _check_residual_finite(m_const_p, u_cg)
    jvp!(jv_cg, m_const_p, u_cg, v_cg)
    @_check all(isfinite, jv_cg)
    m_const_g = _make_model(
        mR, mZ, 2;
        dissipation = ConvexDissipationPotential(
            _TestConstPot(zero(T)); gradient = _TestConstGrad(zero(T), zero(T))))
    _check_residual_finite(m_const_g, u_cg)
    jvp!(jv_cg, m_const_g, u_cg, v_cg)
    @_check all(isfinite, jv_cg)
    return nothing
end

@noinline function _test_cdp_sol_concrete(
        @nospecialize(model_sol),
        @nospecialize(model_ideal),
        u::Vector{T}, v::Vector{T}, dt::T
) where {T <: AbstractFloat}
    tol = convert(T, 64) * eps(T)
    rd_sol = _diss_tendency(model_sol, model_ideal, u)
    @_check eltype(rd_sol) === T
    rates_sol = _tendency_rates(model_sol, u, rd_sol)
    @_check rates_sol.dH_scale > zero(T)
    @_check abs(rates_sol.dH) <= tol * rates_sol.dH_scale
    @_check iszero(rates_sol.dM_scale)
    @_check rates_sol.dS > zero(T)

    tp_err, tp_sc = _t_parity_error(model_sol, model_ideal, u)
    @_check tp_err <= tol * tp_sc

    u_eq = blob_metriplectic_mhd(model_sol; blobs = (), phi0 = zero(T))
    rd_eq = _diss_tendency(model_sol, model_ideal, u_eq)
    @_check all(isfinite, rd_eq)
    @_check norm(rd_eq) <= convert(T, 128) * eps(T) * max(norm(u_eq), one(T))

    u_nan = copy(u)
    u_nan[1] = T(NaN)
    r_nan = Vector{T}(undef, state_length(model_sol))
    residual!(r_nan, model_sol, u_nan)
    @_check any(isnan, r_nan)

    cache = _make_dg_cache(model_sol, u, dt)
    inv0 = invariants(model_sol, u)
    u_step = copy(u)
    for _ in 1:2
        @_check step!(u_step, cache).code == GeometricSolvers.SUCCESS
    end
    inv1 = invariants(model_sol, u_step)
    dg_tol = T === Float64 ? 1e-11 : 2.0f-4
    @_check abs(inv1.energy - inv0.energy) <= dg_tol * abs(inv0.energy)
    @_check abs(inv1.mass - inv0.mass) <= dg_tol * abs(inv0.mass)
    @_check abs(inv1.m_l2 - inv0.m_l2) <= dg_tol * abs(inv0.m_l2)
    @_check inv1.entropy > inv0.entropy

    _check_forwarddiff_jvp(model_sol, u, u_step, v, dt)
    return u_step
end

@noinline function _test_cdp_custom_concrete(
        @nospecialize(model_cust),
        @nospecialize(model_cust_g),
        @nospecialize(model_ideal),
        u::Vector{T}, u_step::Vector{T}, v::Vector{T}, dt::T
) where {T <: AbstractFloat}
    tol = convert(T, 64) * eps(T)
    rd_cust = _diss_tendency(model_cust, model_ideal, u)
    rates_cust = _tendency_rates(model_cust, u, rd_cust)
    @_check abs(rates_cust.dH) <= tol * rates_cust.dH_scale
    @_check iszero(rates_cust.dM_scale)
    @_check rates_cust.dS > zero(T)

    _check_forwarddiff_jvp(model_cust, u, u_step, v, dt)
    _check_forwarddiff_jvp(model_cust_g, u, u_step, v, dt)
    jvp_tol = convert(T, 8) * eps(T)
    r_ad = Vector{T}(undef, state_length(model_cust))
    r_ag = Vector{T}(undef, state_length(model_cust_g))
    residual!(r_ad, model_cust, u)
    residual!(r_ag, model_cust_g, u)
    @_check norm(r_ag .- r_ad) <= jvp_tol * max(convert(T, norm(r_ad)), one(T))
    Jv_ad_c = Vector{T}(undef, state_length(model_cust))
    Jv_ag_c = Vector{T}(undef, state_length(model_cust_g))
    jvp!(Jv_ad_c, model_cust, u, v)
    jvp!(Jv_ag_c, model_cust_g, u, v)
    @_check norm(Jv_ag_c .- Jv_ad_c) <= jvp_tol * max(convert(T, norm(Jv_ad_c)), one(T))
    dgr_ad_c = Vector{T}(undef, state_length(model_cust))
    dgr_ag_c = Vector{T}(undef, state_length(model_cust_g))
    Magnetohydrodynamics.dg_residual!(dgr_ad_c, model_cust, u, u_step, dt)
    Magnetohydrodynamics.dg_residual!(dgr_ag_c, model_cust_g, u, u_step, dt)
    @_check norm(dgr_ag_c .- dgr_ad_c) <= jvp_tol * max(convert(T, norm(dgr_ad_c)), one(T))
    dgJv_ad_c = Vector{T}(undef, state_length(model_cust))
    dgJv_ag_c = Vector{T}(undef, state_length(model_cust_g))
    Magnetohydrodynamics.dg_jvp!(dgJv_ad_c, model_cust, u, u_step, v, dt)
    Magnetohydrodynamics.dg_jvp!(dgJv_ag_c, model_cust_g, u, u_step, v, dt)
    @_check norm(dgJv_ag_c .- dgJv_ad_c) <=
            jvp_tol * max(convert(T, norm(dgJv_ad_c)), one(T))
    return nothing
end

function _test_cdp_laws(::Type{T}) where {T <: AbstractFloat}
    tol = convert(T, 64) * eps(T)
    mR, mZ = _make_mt_meshes(T, 5, 5)
    model_ideal = _make_model(mR, mZ, 2)
    u = _nontrivial_mt_state(model_ideal)
    v = _det_perturbation(model_ideal, 505)
    dt = convert(T, 0.02)

    sol = ConvexDissipationPotential(;
        kappa = convert(T, 0.02), alpha_fs = convert(T, 0.25))
    model_sol = _make_model(mR, mZ, 2; dissipation = sol)
    u_step = _test_cdp_sol_concrete(model_sol, model_ideal, u, v, dt)

    # Custom non-quadratic convex potential without explicit gradient
    custom_pot = ConvexDissipationPotential(
        _TestCustomPot(:quartic, convert(T, 0.015), convert(T, 0.04)))
    z_check = (; R = convert(T, 10.0), Z = zero(T), m = convert(T, 100.0),
        stilde = zero(T), varpi = zero(T), phi = zero(T), n = one(T), T = convert(T, 2.0))
    @_check iszero(custom_pot((zero(T), zero(T)), z_check))

    model_cust = _make_model(mR, mZ, 2; dissipation = custom_pot)
    custom_pot_g = ConvexDissipationPotential(
        _TestCustomPot(:quartic, convert(T, 0.015), convert(T, 0.04));
        gradient = _TestCustomGrad(convert(T, 0.015), convert(T, 0.04)))
    model_cust_g = _make_model(mR, mZ, 2; dissipation = custom_pot_g)
    _test_cdp_custom_concrete(model_cust, model_cust_g, model_ideal, u, u_step, v, dt)

    # ::Real-annotated custom potential (with and without explicit gradient) & atan/asin math
    real_pot = ConvexDissipationPotential(
        _TestRealPot(convert(T, 0.015), convert(T, 0.04)))
    real_pot_g = ConvexDissipationPotential(
        _TestRealPot(convert(T, 0.015), convert(T, 0.04));
        gradient = _TestRealGrad(convert(T, 0.015), convert(T, 0.04)))
    m_real_pot = _make_model(mR, mZ, 2; dissipation = real_pot)
    m_real_pot_g = _make_model(mR, mZ, 2; dissipation = real_pot_g)
    _check_forwarddiff_jvp(m_real_pot, u, u_step, v, dt)
    _check_forwarddiff_jvp(m_real_pot_g, u, u_step, v, dt)

    math_pot = ConvexDissipationPotential(
        _TestCustomPot(:atan_asin, convert(T, 0.01), convert(T, 0.015)))
    @_check iszero(math_pot((zero(T), zero(T)), z_check))
    m_math_pot = _make_model(mR, mZ, 2; dissipation = math_pot)
    rd_math = _diss_tendency(m_math_pot, model_ideal, u)
    rates_math = _tendency_rates(m_math_pot, u, rd_math)
    @_check abs(rates_math.dH) <= tol * rates_math.dH_scale
    @_check iszero(rates_math.dM_scale)
    @_check rates_math.dS > zero(T)
    _check_forwarddiff_jvp(m_math_pot, u, u_step, v, dt)

    nested_pot = ConvexDissipationPotential(
        _TestCustomPot(:nested_fd, convert(T, 0.015), convert(T, 0.02)))
    @_check iszero(nested_pot((zero(T), zero(T)), z_check))
    m_nested_pot = _make_model(mR, mZ, 2; dissipation = nested_pot)
    _check_forwarddiff_jvp(m_nested_pot, u, u_step, v, dt)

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
    @_check iszero(lin_pot((zero(T), zero(T)), z_check))
    model_lin = _make_model(mR, mZ, 2; dissipation = lin_pot)
    rd_lin = _diss_tendency(model_lin, model_ideal, u)
    rates_lin = _tendency_rates(model_lin, u, rd_lin)
    @_check abs(rates_lin.dH) <= tol * max(rates_lin.dH_scale, one(T))
    @_check rates_lin.dS < -convert(T, 1e-4)

    # Dirichlet wall boundary condition pins stilde (leaving m active) for active conductive potentials
    _test_cdp_dirichlet_wall(T, mR, mZ, dt)
end

function _test_cdp_dirichlet_wall(::Type{T}, mR, mZ, dt::T) where {T <: AbstractFloat}
    MHD = Magnetohydrodynamics
    sol_active = ConvexDissipationPotential(;
        kappa = convert(T, 0.02), alpha_fs = convert(T, 0.25))
    sol_zero = ConvexDissipationPotential(;
        kappa = zero(T), alpha_fs = convert(T, 0.25))
    cust_active = ConvexDissipationPotential(
        _TestCustomPot(:quartic, convert(T, 0.015), convert(T, 0.04)))

    m_sol_iso = _make_model(
        mR, mZ, 2; dissipation = sol_active, wall_bc = :isolated)
    m_sol_dir = _make_model(
        mR, mZ, 2; dissipation = sol_active, wall_bc = :dirichlet)
    m_zero_dir = _make_model(
        mR, mZ, 2; dissipation = sol_zero, wall_bc = :dirichlet)
    m_cust_dir = _make_model(
        mR, mZ, 2; dissipation = cust_active, wall_bc = :dirichlet)
    m_comp_dir = _make_model(
        mR, mZ, 2;
        dissipation = CompositeDissipation(
            MetriplecticDoubleBracket(convert(T, 1e-5)), sol_active),
        wall_bc = :dirichlet)

    @_check MHD._pins_wall_stilde(sol_active)
    @_check !MHD._pins_wall_stilde(sol_zero)
    @_check MHD._pins_wall_stilde(cust_active)
    @_check !MHD._metriplectic_pin_wall_stilde(m_sol_iso)
    @_check !MHD._metriplectic_pin_wall_m(m_sol_iso)
    @_check MHD._metriplectic_pin_wall_stilde(m_sol_dir)
    @_check !MHD._metriplectic_pin_wall_m(m_sol_dir)
    @_check !MHD._metriplectic_pin_wall_stilde(m_zero_dir)
    @_check MHD._metriplectic_pin_wall_stilde(m_cust_dir)
    @_check !MHD._metriplectic_pin_wall_m(m_cust_dir)
    @_check MHD._metriplectic_pin_wall_stilde(m_comp_dir)

    for m_dir in (m_sol_dir, m_cust_dir)
        u_dir = _nontrivial_mt_state(m_dir)
        v_dir = _det_perturbation(m_dir, 519)
        Mu = Vector{T}(undef, state_length(m_dir))
        r_dir = Vector{T}(undef, state_length(m_dir))
        mass_apply!(Mu, m_dir, u_dir)
        residual!(r_dir, m_dir, u_dir)

        lay = m_dir.layout
        Mu_st = field_view(Mu, lay, :stilde)
        Mu_m = field_view(Mu, lay, :m)
        r_st = field_view(r_dir, lay, :stilde)
        st_u = field_view(u_dir, lay, :stilde)
        lift_st = m_dir.space.dynamical.stilde.lift
        nR_f, nZ_f = size(Mu_st)
        for j in 1:nZ_f, i in 1:nR_f

            if i == 1 || i == nR_f || j == 1 || j == nZ_f
                @_check iszero(Mu_st[i, j])
                @_check r_st[i, j] == -(st_u[i, j] - lift_st[i, j])
            end
        end
        # Nonzero off-lift boundary perturbation verifies exact boundary residual sign -(u - lift)
        u_off = copy(u_dir)
        st_off = field_view(u_off, lay, :stilde)
        st_off[1, 1] += convert(T, 0.25)
        st_off[2, 1] -= convert(T, 0.125)
        r_off = Vector{T}(undef, state_length(m_dir))
        residual!(r_off, m_dir, u_off)
        r_st_off = field_view(r_off, lay, :stilde)
        @_check !iszero(st_off[1, 1] - lift_st[1, 1]) &&
                r_st_off[1, 1] == -(st_off[1, 1] - lift_st[1, 1])
        @_check !iszero(st_off[2, 1] - lift_st[2, 1]) &&
                r_st_off[2, 1] == -(st_off[2, 1] - lift_st[2, 1])
        # Mass boundary DOFs remain unpinned (nonzero mass row)
        @_check abs(Mu_m[1, 1]) > zero(T)

        u_step_dir = copy(u_dir)
        cache_dir = _make_dg_cache(m_dir, u_dir, dt)
        @_check step!(u_step_dir, cache_dir).code == GeometricSolvers.SUCCESS
        st_next = field_view(u_step_dir, lay, :stilde)
        bnd_tol = T === Float64 ? 1e-11 : 1.0f-4
        for j in 1:nZ_f, i in 1:nR_f

            if i == 1 || i == nR_f || j == 1 || j == nZ_f
                @_check isapprox(st_next[i, j], lift_st[i, j]; atol = bnd_tol, rtol = bnd_tol)
            end
        end
        _check_forwarddiff_jvp(m_dir, u_dir, u_step_dir, v_dir, dt)
    end
    return nothing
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
# 2. CompositeDissipation composition, ForwardDiff JVPs, and 0-byte hot paths
# ---------------------------------------------------------------------------
@noinline function _test_composite_concrete(
        @nospecialize(model),
        @nospecialize(model_ideal),
        u::Vector{T}, v::Vector{T}
) where {T <: AbstractFloat}
    tol = convert(T, 64) * eps(T)
    rd = _diss_tendency(model, model_ideal, u)
    rates = _tendency_rates(model, u, rd)
    @_check abs(rates.dH) <= tol * rates.dH_scale
    @_check abs(rates.dM) <= tol * max(rates.dM_scale, one(T))
    @_check rates.dS > zero(T)

    tp_err, tp_sc = _t_parity_error(model, model_ideal, u)
    @_check tp_err <= tol * tp_sc

    dt = convert(T, 0.01)
    cache = _make_dg_cache(model, u, dt)
    inv0 = invariants(model, u)
    u_next = copy(u)
    @_check step!(u_next, cache).code == GeometricSolvers.SUCCESS
    inv1 = invariants(model, u_next)
    dg_tol = T === Float64 ? 1e-11 : 2.0f-4
    @_check abs(inv1.energy - inv0.energy) <= dg_tol * abs(inv0.energy)
    @_check abs(inv1.mass - inv0.mass) <= dg_tol * abs(inv0.mass)
    @_check inv1.entropy > inv0.entropy

    _check_forwarddiff_jvp(model, u, u_next, v, dt)
    return nothing
end

function _test_composite_laws(::Type{T}) where {T <: AbstractFloat}
    mR, mZ = _make_mt_meshes(T, 5, 5)
    model_ideal = _make_model(mR, mZ, 2)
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
    @_check length(comp) == 4
    model = _make_model(mR, mZ, 2; dissipation = comp)
    return _test_composite_concrete(model, model_ideal, u, v)
end

function _test_composite_graded_concrete(
        @nospecialize(model),
        @nospecialize(model_ideal),
        u::Vector{T}
) where {T <: AbstractFloat}
    tol = convert(T, 64) * eps(T)
    rd = _diss_tendency(model, model_ideal, u)
    rates = _tendency_rates(model, u, rd)
    @_check abs(rates.dH) <= tol * rates.dH_scale
    @_check abs(rates.dM) <= tol * max(rates.dM_scale, one(T))
    @_check rates.dS > zero(T)

    tp_err, tp_sc = _t_parity_error(model, model_ideal, u)
    @_check tp_err <= tol * tp_sc
    return nothing
end

function _test_composite_graded(::Type{T}) where {T <: AbstractFloat}
    mR, mZ = _make_mt_graded_meshes(T, 5, 5)
    model_ideal = _make_model(mR, mZ, 2)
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
    model = _make_model(mR, mZ, 2; dissipation = comp)
    return _test_composite_graded_concrete(model, model_ideal, u)
end

function _test_alloc_concrete(@nospecialize(model))
    T = eltype(model)
    dt = convert(T, 0.01)
    u = _nontrivial_mt_state(model)
    u2 = copy(u)
    v = _det_perturbation(model, 707)
    out = Vector{T}(undef, state_length(model))

    @_check _alloc3(residual!, out, model, u) == 0
    @_check _alloc4(jvp!, out, model, u, v) == 0
    @_check _alloc5(Magnetohydrodynamics.dg_residual!, out, model, u, u2, dt) == 0
    @_check _alloc6(Magnetohydrodynamics.dg_jvp!, out, model, u, u2, v, dt) == 0
    return nothing
end

function _test_alloc_single(
        ::Type{T}, @nospecialize(mR), @nospecialize(mZ), @nospecialize(op)
) where {T <: AbstractFloat}
    model = _make_model(mR, mZ, 2; dissipation = op)
    return _test_alloc_concrete(model)
end

@noinline function _check_alloc_step(
        u_s::Vector{T}, @nospecialize(cache_s)
) where {T <: AbstractFloat}
    @_check _alloc2(step!, u_s, cache_s) == 0
    return nothing
end

function _test_alloc_step_concrete(@nospecialize(model))
    T = eltype(model)
    dt = convert(T, 0.01)
    u_s = _nontrivial_mt_state(model)
    cache_s = _make_dg_cache(model, u_s, dt)
    _check_alloc_step(u_s, cache_s)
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
    _test_alloc_concrete(_make_model(
        mR, mZ, 2;
        dissipation = ConvexDissipationPotential(;
            kappa = convert(T, 0.015), alpha_fs = convert(T, 0.3)),
        wall_bc = :dirichlet))
    _test_alloc_concrete(_make_model(
        mR, mZ, 2;
        dissipation = ConvexDissipationPotential(
            _TestCustomPot(:quartic, convert(T, 0.015), convert(T, 0.04))),
        wall_bc = :dirichlet))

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

    m_step = _make_model(mR, mZ, 2; dissipation = comp_step)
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
        @_check _alloc1(collect, 1:8) > 0
        if Base.JLOptions().check_bounds != 1
            _test_alloc_precision(Float64)
            _test_alloc_precision(Float32)
        end
    end
end
