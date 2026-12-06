# Ideal polytropic gas thermodynamic primitives, smooth precision-safe logarithmic mean,
# and symmetric 2-variable coordinate-increment (Itoh-Abe) discrete gradient for internal energy.

# ---------------------------------------------------------------------------
# Smooth sinh(x) / x and its derivative (cancellation-free for all real x)
# ---------------------------------------------------------------------------

@inline function _sinhc_val(x::R) where {R <: Real}
    ax = abs(x)
    if ax <= one(R)
        x2 = x * x
        if eps(one(R)) < 1e-20
            acc = one(R)
            term = one(R)
            k = 1
            tol = eps(one(R))
            while true
                term = term * x2 / convert(R, (2 * k) * (2 * k + 1))
                acc += term
                abs(term) <= tol * abs(acc) && break
                k += 1
            end
            return acc
        elseif eps(one(R)) < 1e-10
            # Float64-grade Horner polynomial up to x^22 / 23!
            c11 = inv(convert(R, 25852016738884976640000.0))
            c10 = inv(convert(R, 51090942171709440000.0))
            c9 = inv(convert(R, 121645100408832000.0))
            c8 = inv(convert(R, 355687428096000.0))
            c7 = inv(convert(R, 1307674368000.0))
            c6 = inv(convert(R, 6227020800.0))
            c5 = inv(convert(R, 39916800.0))
            c4 = inv(convert(R, 362880.0))
            c3 = inv(convert(R, 5040.0))
            c2 = inv(convert(R, 120.0))
            c1 = inv(convert(R, 6.0))
            return muladd(
                x2,
                muladd(
                    x2,
                    muladd(
                        x2,
                        muladd(
                            x2,
                            muladd(
                                x2,
                                muladd(
                                    x2,
                                    muladd(
                                        x2,
                                        muladd(
                                            x2,
                                            muladd(
                                                x2,
                                                muladd(x2, muladd(x2, c11, c10), c9),
                                                c8),
                                            c7),
                                        c6),
                                    c5),
                                c4),
                            c3),
                        c2),
                    c1),
                one(R)
            )
        else
            # Float32-grade Horner polynomial up to x^10 / 11!
            c5 = inv(convert(R, 39916800.0))
            c4 = inv(convert(R, 362880.0))
            c3 = inv(convert(R, 5040.0))
            c2 = inv(convert(R, 120.0))
            c1 = inv(convert(R, 6.0))
            return muladd(
                x2,
                muladd(x2, muladd(x2, muladd(x2, muladd(x2, c5, c4), c3), c2), c1),
                one(R)
            )
        end
    end
    return sinh(x) / x
end

@inline function _sinhc_and_deriv(x::R) where {R <: Real}
    ax = abs(x)
    if ax <= one(R)
        x2 = x * x
        if eps(one(R)) < 1e-20
            acc = one(R)
            term = one(R)
            k = 1
            tol = eps(one(R))
            while true
                term = term * x2 / convert(R, (2 * k) * (2 * k + 1))
                acc += term
                abs(term) <= tol * abs(acc) && break
                k += 1
            end
            # d/dx (sinh(x) / x) = x * sum_{k >= 1} (2k) * x^(2k - 2) / (2k + 1)!
            dacc_x = zero(R)
            dterm_x = one(R)
            k = 1
            while true
                dterm_x = dterm_x / convert(R, (2 * k) * (2 * k + 1))
                contrib = convert(R, 2 * k) * dterm_x
                dacc_x += contrib
                abs(contrib) <= tol * max(abs(dacc_x), one(R)) && break
                dterm_x *= x2
                k += 1
            end
            return acc, x * dacc_x
        elseif eps(one(R)) < 1e-10
            c11 = inv(convert(R, 25852016738884976640000.0))
            c10 = inv(convert(R, 51090942171709440000.0))
            c9 = inv(convert(R, 121645100408832000.0))
            c8 = inv(convert(R, 355687428096000.0))
            c7 = inv(convert(R, 1307674368000.0))
            c6 = inv(convert(R, 6227020800.0))
            c5 = inv(convert(R, 39916800.0))
            c4 = inv(convert(R, 362880.0))
            c3 = inv(convert(R, 5040.0))
            c2 = inv(convert(R, 120.0))
            c1 = inv(convert(R, 6.0))
            val = muladd(
                x2,
                muladd(
                    x2,
                    muladd(
                        x2,
                        muladd(
                            x2,
                            muladd(
                                x2,
                                muladd(
                                    x2,
                                    muladd(
                                        x2,
                                        muladd(
                                            x2,
                                            muladd(
                                                x2,
                                                muladd(x2, muladd(x2, c11, c10), c9),
                                                c8),
                                            c7),
                                        c6),
                                    c5),
                                c4),
                            c3),
                        c2),
                    c1),
                one(R)
            )
            d11 = convert(R, 22) * c11
            d10 = convert(R, 20) * c10
            d9 = convert(R, 18) * c9
            d8 = convert(R, 16) * c8
            d7 = convert(R, 14) * c7
            d6 = convert(R, 12) * c6
            d5 = convert(R, 10) * c5
            d4 = convert(R, 8) * c4
            d3 = convert(R, 6) * c3
            d2 = convert(R, 4) * c2
            d1 = convert(R, 2) * c1
            dval = x * muladd(
                x2,
                muladd(
                    x2,
                    muladd(
                        x2,
                        muladd(
                            x2,
                            muladd(
                                x2,
                                muladd(
                                    x2,
                                    muladd(
                                        x2,
                                        muladd(
                                            x2,
                                            muladd(x2, muladd(x2, d11, d10), d9),
                                            d8),
                                        d7),
                                    d6),
                                d5),
                            d4),
                        d3),
                    d2),
                d1
            )
            return val, dval
        else
            c5 = inv(convert(R, 39916800.0))
            c4 = inv(convert(R, 362880.0))
            c3 = inv(convert(R, 5040.0))
            c2 = inv(convert(R, 120.0))
            c1 = inv(convert(R, 6.0))
            val = muladd(
                x2,
                muladd(x2, muladd(x2, muladd(x2, muladd(x2, c5, c4), c3), c2), c1),
                one(R)
            )
            d5 = convert(R, 10) * c5
            d4 = convert(R, 8) * c4
            d3 = convert(R, 6) * c3
            d2 = convert(R, 4) * c2
            d1 = convert(R, 2) * c1
            dval = x * muladd(
                x2,
                muladd(x2, muladd(x2, muladd(x2, d5, d4), d3), d2),
                d1
            )
            return val, dval
        end
    end
    sh = sinh(x)
    ch = cosh(x)
    invx = inv(x)
    return sh * invx, (x * ch - sh) * (invx * invx)
end

# ---------------------------------------------------------------------------
# Smooth precision-safe logarithmic mean and its analytic partial derivatives
# ---------------------------------------------------------------------------

@inline function _logmean_u_and_avg(a::R, b::R) where {R <: Real}
    big_thresh = floatmax(typeof(eps(one(R)))) * convert(typeof(eps(one(R))), 0.25)
    if max(a, b) > big_thresh
        half = inv(convert(R, 2))
        ha = a * half
        hb = b * half
        avg = ha + hb
        u = (hb - ha) / avg
        return u, avg
    else
        s = a + b
        avg = s * inv(convert(R, 2))
        u = (b - a) / s
        return u, avg
    end
end

@inline function _atanhc_poly(u2::R) where {R <: Real}
    if eps(one(R)) < 1e-20
        acc = one(R)
        pow = u2
        k = 1
        tol = eps(one(R))
        while true
            term = pow / convert(R, 2 * k + 1)
            acc += term
            abs(term) <= tol * abs(acc) && break
            pow *= u2
            k += 1
        end
        return acc
    elseif eps(one(R)) < 1e-10
        # 1 + u^2/3 + u^4/5 + u^6/7 + ... + u^22/23 (exact to < 1 ulp for |u| <= 0.2)
        return muladd(
            u2,
            muladd(
                u2,
                muladd(
                    u2,
                    muladd(
                        u2,
                        muladd(
                            u2,
                            muladd(
                                u2,
                                muladd(
                                    u2,
                                    muladd(
                                        u2,
                                        muladd(
                                            u2,
                                            muladd(
                                                u2,
                                                muladd(u2, inv(convert(R, 23)),
                                                    inv(convert(R, 21))),
                                                inv(convert(R, 19))),
                                            inv(convert(R, 17))),
                                        inv(convert(R, 15))),
                                    inv(convert(R, 13))),
                                inv(convert(R, 11))),
                            inv(convert(R, 9))),
                        inv(convert(R, 7))),
                    inv(convert(R, 5))),
                inv(convert(R, 3))),
            one(R)
        )
    else
        # 1 + u^2/3 + u^4/5 + u^6/7 + u^8/9 + u^10/11 (exact to < 1 ulp for |u| <= 0.2 in Float32)
        return muladd(
            u2,
            muladd(
                u2,
                muladd(
                    u2,
                    muladd(
                        u2,
                        muladd(u2, inv(convert(R, 11)), inv(convert(R, 9))),
                        inv(convert(R, 7))),
                    inv(convert(R, 5))),
                inv(convert(R, 3))),
            one(R)
        )
    end
end

@inline function _atanhc_poly_and_deriv(u::R, u2::R) where {R <: Real}
    if eps(one(R)) < 1e-20
        acc = one(R)
        dacc = zero(R)
        pow = u2
        dpow = one(R)
        k = 1
        tol = eps(one(R))
        while true
            denom = convert(R, 2 * k + 1)
            term = pow / denom
            acc += term
            dterm = convert(R, 2 * k) * dpow / denom
            dacc += dterm
            abs(term) <= tol * abs(acc) && abs(dterm) <= tol * max(abs(dacc), one(R)) &&
                break
            pow *= u2
            dpow *= u2
            k += 1
        end
        return acc, u * dacc
    elseif eps(one(R)) < 1e-10
        S = _atanhc_poly(u2)
        dS_over_u = muladd(
            u2,
            muladd(
                u2,
                muladd(
                    u2,
                    muladd(
                        u2,
                        muladd(
                            u2,
                            muladd(
                                u2,
                                muladd(
                                    u2,
                                    muladd(
                                        u2,
                                        muladd(
                                            u2,
                                            muladd(
                                                u2,
                                                convert(R, 22) / convert(R, 23),
                                                convert(R, 20) / convert(R, 21)),
                                            convert(R, 18) / convert(R, 19)),
                                        convert(R, 16) / convert(R, 17)),
                                    convert(R, 14) / convert(R, 15)),
                                convert(R, 12) / convert(R, 13)),
                            convert(R, 10) / convert(R, 11)),
                        convert(R, 8) / convert(R, 9)),
                    convert(R, 6) / convert(R, 7)),
                convert(R, 4) / convert(R, 5)),
            convert(R, 2) / convert(R, 3)
        )
        return S, u * dS_over_u
    else
        S = _atanhc_poly(u2)
        dS_over_u = muladd(
            u2,
            muladd(
                u2,
                muladd(
                    u2,
                    muladd(
                        u2,
                        convert(R, 10) / convert(R, 11),
                        convert(R, 8) / convert(R, 9)),
                    convert(R, 6) / convert(R, 7)),
                convert(R, 4) / convert(R, 5)),
            convert(R, 2) / convert(R, 3)
        )
        return S, u * dS_over_u
    end
end

@inline function _logmean_unchecked(a::R, b::R) where {R <: Real}
    u, avg = _logmean_u_and_avg(a, b)
    tau = convert(R, 0.2)
    if abs(u) <= tau
        return avg / _atanhc_poly(u * u)
    end
    r = b / a
    dlog = (isfinite(r) && r > zero(R)) ? log(r) : (log(b) - log(a))
    return (b - a) / dlog
end

@inline function _logmean_with_partials_unchecked(a::R, b::R) where {R <: Real}
    u, avg = _logmean_u_and_avg(a, b)
    tau = convert(R, 0.2)
    half = inv(convert(R, 2))
    if abs(u) <= tau
        S, dS = _atanhc_poly_and_deriv(u, u * u)
        invS = inv(S)
        lm = avg * invS
        fprime = -(invS * invS) * dS
        # d(avg * f(u))/da = 0.5 * f(u) - 0.5 * (1 + u) * f'(u)
        # d(avg * f(u))/db = 0.5 * f(u) + 0.5 * (1 - u) * f'(u)
        da = half * (invS - (one(R) + u) * fprime)
        db = half * (invS + (one(R) - u) * fprime)
        return lm, da, db
    end
    r = b / a
    dlog = (isfinite(r) && r > zero(R)) ? log(r) : (log(b) - log(a))
    inv_dlog = inv(dlog)
    lm = (b - a) * inv_dlog
    da = (lm / a - one(R)) * inv_dlog
    db = (one(R) - lm / b) * inv_dlog
    return lm, da, db
end

@doc raw"""
    logmean(a::Real, b::Real)

Compute the logarithmic mean ``\Lambda(a, b) = (b - a) / (\ln b - \ln a)`` for positive
real arguments ``a > 0`` and ``b > 0``.

Uses a smooth even Taylor expansion in ``u = (b - a) / (b + a)`` around ``a = b`` so that
`logmean(a, a) == a` and automatic differentiation through `logmean` remains accurate to
machine precision across `Float64`, `Float32`, and `BigFloat`, including near coincidence
and near extreme floating-point scales. Propagates `NaN` inputs and throws `ArgumentError`
for `Bool`, non-positive, or infinite arguments.
"""
function logmean(a::Real, b::Real)
    if a isa Bool || b isa Bool
        throw(ArgumentError(
            "logmean: arguments must be non-Bool Real numbers, got ($(repr(a)), $(repr(b)))"))
    end
    R = float(promote_type(typeof(a), typeof(b)))
    aR = convert(R, a)
    bR = convert(R, b)
    if isnan(aR) || isnan(bR)
        return convert(R, NaN)
    end
    if !(isfinite(aR) && isfinite(bR))
        throw(ArgumentError(
            "logmean: arguments must be finite positive Real numbers, got ($(repr(a)), $(repr(b)))"))
    end
    if !(aR > zero(R) && bR > zero(R))
        throw(ArgumentError(
            "logmean: arguments must be positive Real numbers, got ($(repr(a)), $(repr(b)))"))
    end
    return _logmean_unchecked(aR, bR)
end

function _logmean_with_partials(a::Real, b::Real)
    if a isa Bool || b isa Bool
        throw(ArgumentError(
            "logmean: arguments must be non-Bool Real numbers, got ($(repr(a)), $(repr(b)))"))
    end
    R = float(promote_type(typeof(a), typeof(b)))
    aR = convert(R, a)
    bR = convert(R, b)
    if isnan(aR) || isnan(bR)
        nanR = convert(R, NaN)
        return nanR, nanR, nanR
    end
    if !(isfinite(aR) && isfinite(bR))
        throw(ArgumentError(
            "logmean: arguments must be finite positive Real numbers, got ($(repr(a)), $(repr(b)))"))
    end
    if !(aR > zero(R) && bR > zero(R))
        throw(ArgumentError(
            "logmean: arguments must be positive Real numbers, got ($(repr(a)), $(repr(b)))"))
    end
    return _logmean_with_partials_unchecked(aR, bR)
end

# ---------------------------------------------------------------------------
# Ideal polytropic gas thermodynamic relations and variable conversions
# ---------------------------------------------------------------------------

# Specific entropy s = (1 / (gamma - 1)) * log(p / n^gamma) = log(T) / (gamma - 1) - log(n)
@inline function _specific_entropy(n::Real, p::Real, gamma::Real)
    nR, pR, gR = promote(n, p, gamma)
    gm1 = gR - one(gR)
    return (log(pR) - gR * log(nR)) / gm1
end

@inline function _specific_entropy_from_nT(n::Real, T_val::Real, gamma::Real)
    nR, TR, gR = promote(n, T_val, gamma)
    return log(TR) / (gR - one(gR)) - log(nR)
end

# R-independent specific entropy s = (1 / (gamma - 1)) * log(sigma / m^gamma)
@inline function _specific_entropy_from_sigma(m::Real, sigma::Real, gamma::Real)
    mR, sR, gR = promote(m, sigma, gamma)
    gm1 = gR - one(gR)
    return (log(sR) - gR * log(mR)) / gm1
end

# Internal energy density u(m, stilde) = V * m^gamma * exp((gamma - 1) * stilde / m)
@inline function _internal_energy_density(m::Real, stilde::Real, V::Real, gamma::Real)
    mR, stR, VR, gR = promote(m, stilde, V, gamma)
    gm1 = gR - one(gR)
    return VR * (mR^gR) * exp(gm1 * (stR / mR))
end

# Temperature T = du / dstilde = (gamma - 1) * V * m^(gamma - 1) * exp((gamma - 1) * stilde / m)
@inline function _temperature_from_entropy(
        m::Real, stilde::Real, V::Real, gamma::Real
)
    mR, stR, VR, gR = promote(m, stilde, V, gamma)
    gm1 = gR - one(gR)
    return gm1 * VR * (mR^gm1) * exp(gm1 * (stR / mR))
end

# Chemical potential mu_ch = du / dm = (gamma / (gamma - 1) - stilde / m) * T
@inline function _chemical_potential(m::Real, stilde::Real, V::Real, gamma::Real)
    mR, stR, VR, gR = promote(m, stilde, V, gamma)
    gm1 = gR - one(gR)
    s = stR / mR
    T_val = gm1 * VR * (mR^gm1) * exp(gm1 * s)
    return (gR / gm1 - s) * T_val
end

# Convert physical (n, T) at major radius R_val to entropy variables (m, stilde)
@inline function _physical_to_entropy_vars(
        n::Real, T_val::Real, R_val::Real, gamma::Real
)
    nR, TR, rR, gR = promote(n, T_val, R_val, gamma)
    m = nR * (rR * rR)
    s = _specific_entropy_from_nT(nR, TR, gR)
    return m, m * s
end

# Convert (m, stilde) to (sigma = m^gamma * exp((gamma - 1) * stilde / m))
@inline function _entropy_to_sigma(m::Real, stilde::Real, gamma::Real)
    mR, stR, gR = promote(m, stilde, gamma)
    gm1 = gR - one(gR)
    return (mR^gR) * exp(gm1 * (stR / mR))
end

# Convert (m, stilde) at major radius R_val to physical (n, p, T, s)
@inline function _entropy_vars_to_physical(
        m::Real, stilde::Real, R_val::Real, gamma::Real
)
    mR, stR, rR, gR = promote(m, stilde, R_val, gamma)
    R = typeof(mR)
    gm1 = gR - one(R)
    n = mR / (rR * rR)
    s = stR / mR
    V = (rR^(convert(R, 2) - convert(R, 2) * gR)) / gm1
    T_val = gm1 * V * (mR^gm1) * exp(gm1 * s)
    p = n * T_val
    return n, p, T_val, s
end

# ---------------------------------------------------------------------------
# Symmetric 2-variable coordinate-increment (Itoh-Abe) discrete gradient of u(m, stilde)
# ---------------------------------------------------------------------------

@inline function _dg_s_step_val(
        m::R, st1::R, st2::R, V::R, gamma::R
) where {R <: Real}
    gm1 = gamma - one(R)
    inv_m = inv(m)
    a1 = gm1 * st1 * inv_m
    a2 = gm1 * st2 * inv_m
    half = inv(convert(R, 2))
    abar = half * (a1 + a2)
    delta = half * (a2 - a1)
    if abs(delta) <= one(R)
        A = gm1 * V * (m^gm1) * exp(abar)
        return A * _sinhc_val(delta)
    end
    mg = V * (m^gamma)
    return mg * (exp(a2) - exp(a1)) / (st2 - st1)
end

@inline function _dg_s_step_with_partials(
        m::R, st1::R, st2::R, V::R, gamma::R
) where {R <: Real}
    gm1 = gamma - one(R)
    inv_m = inv(m)
    a1 = gm1 * st1 * inv_m
    a2 = gm1 * st2 * inv_m
    half = inv(convert(R, 2))
    abar = half * (a1 + a2)
    delta = half * (a2 - a1)
    if abs(delta) <= one(R)
        A = gm1 * V * (m^gm1) * exp(abar)
        sc, dsc = _sinhc_and_deriv(delta)
        Tb = A * sc
        dTb_ds2 = (half * gm1 * inv_m) * A * (sc + dsc)
        dTb_dm = (A * inv_m) * ((gm1 - abar) * sc - delta * dsc)
        return Tb, dTb_dm, dTb_ds2
    end
    mg = V * (m^gamma)
    u1 = mg * exp(a1)
    u2 = mg * exp(a2)
    inv_ds = inv(st2 - st1)
    Tb = (u2 - u1) * inv_ds
    T2 = (gm1 * inv_m) * u2
    dTb_ds2 = (T2 - Tb) * inv_ds
    mu1 = (gamma - a1) * (u1 * inv_m)
    mu2 = (gamma - a2) * (u2 * inv_m)
    dTb_dm = (mu2 - mu1) * inv_ds
    return Tb, dTb_dm, dTb_ds2
end

@inline function _dg_m_step_val(
        m1::R, m2::R, st::R, V::R, gamma::R
) where {R <: Real}
    gm1 = gamma - one(R)
    lm = _logmean_unchecked(m1, m2)
    psi = gamma / lm - (gm1 * st) / (m1 * m2)
    half = inv(convert(R, 2))
    delta = half * (m2 - m1) * psi
    if abs(delta) <= one(R)
        phi1 = gamma * log(m1) + gm1 * (st / m1)
        phi2 = gamma * log(m2) + gm1 * (st / m2)
        phibar = half * (phi1 + phi2)
        return V * exp(phibar) * psi * _sinhc_val(delta)
    end
    u1 = V * (m1^gamma) * exp(gm1 * (st / m1))
    u2 = V * (m2^gamma) * exp(gm1 * (st / m2))
    return (u2 - u1) / (m2 - m1)
end

@inline function _dg_m_step_with_partials(
        m1::R, m2::R, st::R, V::R, gamma::R
) where {R <: Real}
    gm1 = gamma - one(R)
    lm, _, dlm_dm2 = _logmean_with_partials_unchecked(m1, m2)
    inv_m1m2 = inv(m1 * m2)
    psi = gamma / lm - (gm1 * st) * inv_m1m2
    half = inv(convert(R, 2))
    dm = m2 - m1
    delta = half * dm * psi
    if abs(delta) <= one(R)
        inv_m1 = inv(m1)
        inv_m2 = inv(m2)
        phi1 = gamma * log(m1) + gm1 * st * inv_m1
        phi2 = gamma * log(m2) + gm1 * st * inv_m2
        phibar = half * (phi1 + phi2)
        E = V * exp(phibar)
        sc, dsc = _sinhc_and_deriv(delta)
        hm = E * psi * sc
        phi2_p = gamma * inv_m2 - (gm1 * st) * (inv_m2 * inv_m2)
        dpsi_dm2 = -(gamma / (lm * lm)) * dlm_dm2 + (gm1 * st) * (inv_m1m2 * inv_m2)
        dhm_dm2 = E * (half * phi2_p * psi * (sc + dsc) + dpsi_dm2 * sc)
        dphibar_ds = half * gm1 * (inv_m1 + inv_m2)
        ddelta_ds = -half * gm1 * dm * inv_m1m2
        dpsi_ds = -gm1 * inv_m1m2
        dhm_ds = E * (dphibar_ds * psi * sc + dpsi_ds * sc + psi * dsc * ddelta_ds)
        return hm, dhm_dm2, dhm_ds
    end
    inv_m1 = inv(m1)
    inv_m2 = inv(m2)
    a1 = gm1 * st * inv_m1
    a2 = gm1 * st * inv_m2
    u1 = V * (m1^gamma) * exp(a1)
    u2 = V * (m2^gamma) * exp(a2)
    inv_dm = inv(dm)
    hm = (u2 - u1) * inv_dm
    mu2 = (gamma - a2) * (u2 * inv_m2)
    dhm_dm2 = (mu2 - hm) * inv_dm
    T1 = (gm1 * inv_m1) * u1
    T2 = (gm1 * inv_m2) * u2
    dhm_ds = (T2 - T1) * inv_dm
    return hm, dhm_dm2, dhm_ds
end

@inline function _dg_internal_energy_unchecked(
        m1::R, st1::R, m2::R, st2::R, V::R, gamma::R
) where {R <: Real}
    if !(m1 > zero(R) && m2 > zero(R))
        nanR = convert(R, NaN)
        return nanR, nanR
    end
    half = inv(convert(R, 2))
    hm1 = _dg_m_step_val(m1, m2, st1, V, gamma)
    T1 = _dg_s_step_val(m2, st1, st2, V, gamma)
    T2 = _dg_s_step_val(m1, st1, st2, V, gamma)
    hm2 = _dg_m_step_val(m1, m2, st2, V, gamma)
    return half * (hm1 + hm2), half * (T1 + T2)
end

@inline function _dg_internal_energy_with_partials_unchecked(
        m1::R, st1::R, m2::R, st2::R, V::R, gamma::R
) where {R <: Real}
    if !(m1 > zero(R) && m2 > zero(R))
        nanR = convert(R, NaN)
        return nanR, nanR, nanR, nanR, nanR, nanR
    end
    half = inv(convert(R, 2))
    hm1, dhm1_dm2, _ = _dg_m_step_with_partials(m1, m2, st1, V, gamma)
    T1, dT1_dm2, dT1_ds2 = _dg_s_step_with_partials(m2, st1, st2, V, gamma)
    T2, _, dT2_ds2 = _dg_s_step_with_partials(m1, st1, st2, V, gamma)
    hm2, dhm2_dm2, dhm2_ds2 = _dg_m_step_with_partials(m1, m2, st2, V, gamma)
    hm = half * (hm1 + hm2)
    Tb = half * (T1 + T2)
    dhm_dm2 = half * (dhm1_dm2 + dhm2_dm2)
    dhm_ds2 = half * dhm2_ds2
    dT_dm2 = half * dT1_dm2
    dT_ds2 = half * (dT1_ds2 + dT2_ds2)
    return hm, Tb, dhm_dm2, dhm_ds2, dT_dm2, dT_ds2
end

@inline function _validate_dg_internal_energy_args(m1, st1, m2, st2, V, gamma)
    if m1 isa Bool || st1 isa Bool || m2 isa Bool || st2 isa Bool ||
       V isa Bool || gamma isa Bool
        throw(ArgumentError(
            "dg_internal_energy: arguments must be non-Bool Real numbers"))
    end
    R = float(promote_type(
        typeof(m1), typeof(st1), typeof(m2), typeof(st2), typeof(V), typeof(gamma)))
    m1R = convert(R, m1)
    st1R = convert(R, st1)
    m2R = convert(R, m2)
    st2R = convert(R, st2)
    VR = convert(R, V)
    gR = convert(R, gamma)
    if isnan(m1R) || isnan(st1R) || isnan(m2R) || isnan(st2R) || isnan(VR) || isnan(gR)
        return R, m1R, st1R, m2R, st2R, VR, gR, true
    end
    if !(isfinite(m1R) && m1R > zero(R))
        throw(ArgumentError(
            "dg_internal_energy: m1 must be positive and finite, got $(repr(m1))"))
    end
    if !(isfinite(m2R) && m2R > zero(R))
        throw(ArgumentError(
            "dg_internal_energy: m2 must be positive and finite, got $(repr(m2))"))
    end
    if !(isfinite(st1R) && isfinite(st2R))
        throw(ArgumentError(
            "dg_internal_energy: st1 and st2 must be finite, got ($(repr(st1)), $(repr(st2)))"))
    end
    if !(isfinite(VR) && VR > zero(R))
        throw(ArgumentError(
            "dg_internal_energy: V must be positive and finite, got $(repr(V))"))
    end
    if !(isfinite(gR) && gR > one(R))
        throw(ArgumentError(
            "dg_internal_energy: gamma must be > 1 and finite, got $(repr(gamma))"))
    end
    return R, m1R, st1R, m2R, st2R, VR, gR, false
end

@doc raw"""
    dg_internal_energy(m1::Real, st1::Real, m2::Real, st2::Real, V::Real, gamma::Real) -> (h_m_bar, T_bar)

Evaluate the symmetric two-variable coordinate-increment (Itoh–Abe) discrete gradient
``(\bar{h}_m, \bar{T})`` of the polytropic internal energy density
``u(m, \tilde{s}) = V\,m^\gamma \exp\bigl((\gamma - 1)\tilde{s}/m\bigr)``, averaged over both
coordinate orderings ``(m_1, \tilde{s}_1) \to (m_2, \tilde{s}_1) \to (m_2, \tilde{s}_2)`` and
``(m_1, \tilde{s}_1) \to (m_1, \tilde{s}_2) \to (m_2, \tilde{s}_2)``.

Satisfies the exact discrete chain rule
``\bar{h}_m (m_2 - m_1) + \bar{T} (\tilde{s}_2 - \tilde{s}_1) = u(m_2, \tilde{s}_2) - u(m_1, \tilde{s}_1)``,
exact symmetry in ``((m_1, \tilde{s}_1), (m_2, \tilde{s}_2))``, and smooth coincidence with
``(\mu_{\mathrm{ch}}, T)`` as ``(m_2, \tilde{s}_2) \to (m_1, \tilde{s}_1)`` across `Float64`,
`Float32`, and `BigFloat`. Propagates `NaN` inputs and throws `ArgumentError` for `Bool`,
non-positive ``m_1, m_2, V``, ``\gamma \le 1``, or infinite arguments.
"""
function dg_internal_energy(
        m1::Real, st1::Real, m2::Real, st2::Real, V::Real, gamma::Real
)
    R, m1R, st1R, m2R, st2R, VR, gR, has_nan = _validate_dg_internal_energy_args(
        m1, st1, m2, st2, V, gamma)
    if has_nan
        nanR = convert(R, NaN)
        return nanR, nanR
    end
    return _dg_internal_energy_unchecked(m1R, st1R, m2R, st2R, VR, gR)
end

function _dg_internal_energy_with_partials(
        m1::Real, st1::Real, m2::Real, st2::Real, V::Real, gamma::Real
)
    R, m1R, st1R, m2R, st2R, VR, gR, has_nan = _validate_dg_internal_energy_args(
        m1, st1, m2, st2, V, gamma)
    if has_nan
        nanR = convert(R, NaN)
        return nanR, nanR, nanR, nanR, nanR, nanR
    end
    return _dg_internal_energy_with_partials_unchecked(m1R, st1R, m2R, st2R, VR, gR)
end
