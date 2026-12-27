# Ideal polytropic gas thermodynamic primitives, smooth precision-safe logarithmic mean,
# and symmetric 2-variable coordinate-increment (Itoh-Abe) discrete gradient for internal energy.

# ---------------------------------------------------------------------------
# Smooth sinh(x) / x and its derivative (cancellation-free for all real x)
# ---------------------------------------------------------------------------

const _SINHC_C_64 = (
    1.0,
    1.0 / 6.0,
    1.0 / 120.0,
    1.0 / 5040.0,
    1.0 / 362880.0,
    1.0 / 39916800.0,
    1.0 / 6227020800.0,
    1.0 / 1307674368000.0,
    1.0 / 355687428096000.0,
    1.0 / 121645100408832000.0,
    1.0 / 51090942171709440000.0,
    1.0 / 25852016738884976640000.0
)

const _SINHC_D_64 = (
    2.0 / 6.0,
    4.0 / 120.0,
    6.0 / 5040.0,
    8.0 / 362880.0,
    10.0 / 39916800.0,
    12.0 / 6227020800.0,
    14.0 / 1307674368000.0,
    16.0 / 355687428096000.0,
    18.0 / 121645100408832000.0,
    20.0 / 51090942171709440000.0,
    22.0 / 25852016738884976640000.0
)

const _SINHC_C_32 = (
    1.0f0,
    Float32(1.0 / 6.0),
    Float32(1.0 / 120.0),
    Float32(1.0 / 5040.0),
    Float32(1.0 / 362880.0),
    Float32(1.0 / 39916800.0)
)

const _SINHC_D_32 = (
    Float32(2.0 / 6.0),
    Float32(4.0 / 120.0),
    Float32(6.0 / 5040.0),
    Float32(8.0 / 362880.0),
    Float32(10.0 / 39916800.0)
)

const _ATANHC_C_64 = (
    1.0,
    1.0 / 3.0,
    1.0 / 5.0,
    1.0 / 7.0,
    1.0 / 9.0,
    1.0 / 11.0,
    1.0 / 13.0,
    1.0 / 15.0,
    1.0 / 17.0,
    1.0 / 19.0,
    1.0 / 21.0,
    1.0 / 23.0
)

const _ATANHC_D_64 = (
    2.0 / 3.0,
    4.0 / 5.0,
    6.0 / 7.0,
    8.0 / 9.0,
    10.0 / 11.0,
    12.0 / 13.0,
    14.0 / 15.0,
    16.0 / 17.0,
    18.0 / 19.0,
    20.0 / 21.0,
    22.0 / 23.0
)

const _ATANHC_C_32 = (
    1.0f0,
    Float32(1.0 / 3.0),
    Float32(1.0 / 5.0),
    Float32(1.0 / 7.0),
    Float32(1.0 / 9.0),
    Float32(1.0 / 11.0)
)

const _ATANHC_D_32 = (
    Float32(2.0 / 3.0),
    Float32(4.0 / 5.0),
    Float32(6.0 / 7.0),
    Float32(8.0 / 9.0),
    Float32(10.0 / 11.0)
)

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
            # Float64-grade polynomial up to x^22 / 23!
            return evalpoly(x2, _SINHC_C_64)
        else
            # Float32-grade polynomial up to x^10 / 11!
            return evalpoly(x2, _SINHC_C_32)
        end
    end
    return sinh(x) / x
end

@inline function _sinhc_and_deriv(x::R) where {R <: Real}
    ax = abs(x)
    if ax <= one(R)
        x2 = x * x
        if eps(one(R)) < 1e-20
            acc = _sinhc_val(x)
            # d/dx (sinh(x) / x) = x * sum_{k >= 1} (2k) * x^(2k - 2) / (2k + 1)!
            dacc_x = zero(R)
            dterm_x = one(R)
            k = 1
            tol = eps(one(R))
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
            return evalpoly(x2, _SINHC_C_64), x * evalpoly(x2, _SINHC_D_64)
        else
            return evalpoly(x2, _SINHC_C_32), x * evalpoly(x2, _SINHC_D_32)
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
        # 1 + u^2/3 + u^4/5 + ... + u^22/23 (exact to < 1 ulp for |u| <= 0.2)
        return evalpoly(u2, _ATANHC_C_64)
    else
        # 1 + u^2/3 + u^4/5 + u^6/7 + u^8/9 + u^10/11 (exact to < 1 ulp for |u| <= 0.2 in Float32)
        return evalpoly(u2, _ATANHC_C_32)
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
        return evalpoly(u2, _ATANHC_C_64), u * evalpoly(u2, _ATANHC_D_64)
    else
        return evalpoly(u2, _ATANHC_C_32), u * evalpoly(u2, _ATANHC_D_32)
    end
end

# Degree-1 homogeneous Borchardt iteration for subnormal/near-floatmin arguments so
# automatic differentiation never forms an overflowing 1 / (a + b) or 1 / a dual partial.
@inline function _logmean_borchardt(a::R, b::R) where {R <: Real}
    P = typeof(eps(one(R)))
    half = inv(convert(R, 2))
    if a == b
        return (a + b) * half
    end
    shift = P === Float32 ? 32 : 64
    s_up = ldexp(one(P), shift)
    use_scale = max(a, b) <= floatmax(P) / (convert(P, 4) * s_up)
    if use_scale
        as = a * s_up
        bs = b * s_up
        x = half * (as + bs)
        y = sqrt(as) * sqrt(bs)
    else
        x = half * a + half * b
        y = sqrt(a) * sqrt(b)
    end
    tol = eps(one(R))
    for _ in 1:64
        x_next = half * (x + y)
        y_next = sqrt(x_next) * sqrt(y)
        x, y = x_next, y_next
        abs(x - y) <= tol * abs(x) && break
    end
    res = (x + convert(R, 2) * y) / convert(R, 3)
    return use_scale ? res / s_up : res
end

@inline function _logmean_unchecked(a::R, b::R) where {R <: Real}
    P = typeof(eps(one(R)))
    if P !== BigFloat && min(a, b) <= convert(P, 8) * floatmin(P)
        return _logmean_borchardt(a, b)
    end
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

@inline function _validate_logmean_args(a::Real, b::Real)
    if a isa Bool || b isa Bool
        throw(ArgumentError(
            "logmean: arguments must be non-Bool Real numbers, got ($(repr(a)), $(repr(b)))"))
    end
    R = float(promote_type(typeof(a), typeof(b)))
    aR = convert(R, a)
    bR = convert(R, b)
    if isnan(aR) || isnan(bR)
        return R, aR, bR, true
    end
    if !(isfinite(aR) && isfinite(bR))
        throw(ArgumentError(
            "logmean: arguments must be finite positive Real numbers, got ($(repr(a)), $(repr(b)))"))
    end
    if !(aR > zero(R) && bR > zero(R))
        throw(ArgumentError(
            "logmean: arguments must be positive Real numbers, got ($(repr(a)), $(repr(b)))"))
    end
    return R, aR, bR, false
end

@doc raw"""
    logmean(a::Real, b::Real)

Compute the logarithmic mean ``\Lambda(a, b) = (b - a) / (\ln b - \ln a)`` for positive
real arguments ``a > 0`` and ``b > 0``.

Uses a smooth even Taylor expansion in ``u = (b - a) / (b + a)`` around ``a = b`` (and a
degree-1 homogeneous Borchardt iteration near the subnormal threshold) so that
`logmean(a, a) == a` and automatic differentiation through `logmean` remains accurate to
machine precision across `Float64`, `Float32`, and `BigFloat`, including near coincidence,
at subnormal scales, and near `floatmax`. Propagates `NaN` inputs and throws
`ArgumentError` for `Bool`, non-positive, or infinite arguments.
"""
function logmean(a::Real, b::Real)
    R, aR, bR, has_nan = _validate_logmean_args(a, b)
    has_nan && return convert(R, NaN)
    return _logmean_unchecked(aR, bR)
end

function _logmean_with_partials(a::Real, b::Real)
    R, aR, bR, has_nan = _validate_logmean_args(a, b)
    if has_nan
        nanR = convert(R, NaN)
        return nanR, nanR, nanR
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
    m = (nR * rR) * rR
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
    n = (mR / rR) / rR
    s = stR / mR
    T_val = (n^gm1) * exp(gm1 * s)
    p = n * T_val
    return n, p, T_val, s
end

# ---------------------------------------------------------------------------
# Symmetric 2-variable coordinate-increment (Itoh-Abe) discrete gradient of u(m, stilde)
# ---------------------------------------------------------------------------

# Extract the plain floating-point primal value of `x` as type `P` using pure Base
# operations (preserving subnormals, floatmax, zero, Inf, and NaN without AD deps).
@inline function _dg_plain_value(x::R, ::Type{P}) where {R <: Real, P <: AbstractFloat}
    R === P && return x
    isnan(x) && return convert(P, NaN)
    if isinf(x)
        return x < zero(R) ? convert(P, -Inf) : convert(P, Inf)
    end
    if floor(x) == zero(P) && ceil(x) == zero(P)
        return zero(P)
    end
    neg = x < zero(R)
    ax = neg ? -x : x
    e = exponent(ax)
    s = (precision(P) - 1) - e
    s1 = div(s, 2)
    s2 = s - s1
    m_int = round((ax * ldexp(one(P), s1)) * ldexp(one(P), s2), RoundToZero)
    m_p = m_int isa P ? m_int : _dg_plain_value(m_int, P)
    val = ldexp(ldexp(m_p, -s2), -s1)
    return neg ? -val : val
end

# Accumulate first-order tangent term `coeff * d` onto `acc` where `d` has zero primal,
# guarding `iszero(d)` and infinite `coeff` so `Inf * 0` never corrupts the primal to NaN.
@inline function _dg_add_tangent(
        acc::R, coeff::P, d::R
) where {R <: Real, P <: AbstractFloat}
    iszero(d) && return acc
    if isfinite(coeff)
        return acc + coeff * d
    elseif isinf(coeff)
        fmax = floatmax(P)
        c1 = copysign(fmax, coeff)
        return acc + (((d * fmax) * fmax) * c1)
    end
    return acc + coeff * d
end

const _IEEEFloat = Union{Float16, Float32, Float64}

# Power-of-two rescaling shift k so ldexp(mmax, k) sits in [1, 2) whenever density
# approaches extreme scales, preventing intermediate overflow/underflow in m^gamma and 1/m^2.
@inline function _dg_scale_shift(mmax::R) where {R <: Real}
    P = typeof(eps(one(R)))
    P <: _IEEEFloat || return 0
    isfinite(mmax) || return 0
    if R === P
        iszero(mmax) && return 0
    else
        (floor(mmax) == zero(P) && ceil(mmax) == zero(P)) && return 0
    end
    e = exponent(mmax)
    thresh = P === Float32 ? 10 : 60
    abs(e) <= thresh && return 0
    return -e
end

@inline function _dg_rescale_triple(mref::R, a::R, b::R, c::R, V::R) where {R <: Real}
    if R <: _IEEEFloat
        k = _dg_scale_shift(mref)
        if k != 0
            return k, ldexp(a, k), ldexp(b, k), ldexp(c, k), one(R)
        end
    end
    return 0, a, b, c, V
end

@inline function _dg_apply_pow2_scale(
        val::P, V::P, k::Int, ex::P, extra_exp::Int = 0
) where {P <: _IEEEFloat}
    if isnan(val) || isnan(V)
        return convert(P, NaN)
    end
    if iszero(val) || isinf(val)
        return val
    end
    shift = -Float64(k) * Float64(ex)
    if !(abs(shift) <= 8192.0)
        return shift < 0.0 ? copysign(zero(P), val) : copysign(convert(P, Inf), val)
    end
    n_k = round(Int, shift)
    f_k = P === Float64 ? fma(Float64(-k), ex, Float64(-n_k)) : shift - Float64(n_k)
    mv, ev = frexp(val)
    mV, eV = frexp(V)
    return ldexp(
        convert(P, Float64(mv) * Float64(mV) * exp2(f_k)), ev + eV + n_k + extra_exp)
end

@inline function _dg_s_step_val(
        m::R, st1::R, st2::R, V::R, gamma::R
) where {R <: Real}
    k, ms, st1s, st2s, V_eff = _dg_rescale_triple(m, m, st1, st2, V)
    gm1 = gamma - one(R)
    a1 = gm1 * (st1s / ms)
    a2 = gm1 * (st2s / ms)
    half = inv(convert(R, 2))
    abar = half * (a1 + a2)
    delta = half * (a2 - a1)
    Tb = if abs(delta) <= one(R)
        A = gm1 * V_eff * (ms^gm1) * exp(abar)
        A * _sinhc_val(delta)
    else
        mg = V_eff * (ms^gamma)
        mg * (exp(a2) - exp(a1)) / (st2s - st1s)
    end
    return (R <: _IEEEFloat && k != 0) ? _dg_apply_pow2_scale(Tb, V, k, gm1) : Tb
end

@inline function _dg_s_step_with_partials(
        m::R, st1::R, st2::R, V::R, gamma::R
) where {R <: Real}
    k, ms, st1s, st2s, V_eff = _dg_rescale_triple(m, m, st1, st2, V)
    gm1 = gamma - one(R)
    a1 = gm1 * (st1s / ms)
    a2 = gm1 * (st2s / ms)
    half = inv(convert(R, 2))
    abar = half * (a1 + a2)
    delta = half * (a2 - a1)
    if abs(delta) <= one(R)
        A = gm1 * V_eff * (ms^gm1) * exp(abar)
        sc, dsc = _sinhc_and_deriv(delta)
        Tb = A * sc
        A_over_m = A / ms
        dTb_ds2 = (half * gm1) * A_over_m * (sc + dsc)
        dTb_dm = A_over_m * ((gm1 - abar) * sc - delta * dsc)
    else
        mg_m1 = V_eff * (ms^gm1)
        e1 = exp(a1)
        e2 = exp(a2)
        u1 = (mg_m1 * ms) * e1
        u2 = (mg_m1 * ms) * e2
        ds = st2s - st1s
        Tb = (u2 - u1) / ds
        T2 = gm1 * mg_m1 * e2
        dTb_ds2 = (T2 - Tb) / ds
        mu1 = (gamma - a1) * mg_m1 * e1
        mu2 = (gamma - a2) * mg_m1 * e2
        dTb_dm = (mu2 - mu1) / ds
    end
    if R <: _IEEEFloat && k != 0
        ex_der = gamma - convert(R, 2)
        return _dg_apply_pow2_scale(Tb, V, k, gm1),
        _dg_apply_pow2_scale(dTb_dm, V, k, ex_der),
        _dg_apply_pow2_scale(dTb_ds2, V, k, ex_der)
    end
    return Tb, dTb_dm, dTb_ds2
end

@inline function _dg_m_step_val(
        m1::R, m2::R, st::R, V::R, gamma::R
) where {R <: Real}
    k, m1s, m2s, sts, V_eff = _dg_rescale_triple(max(m1, m2), m1, m2, st, V)
    gm1 = gamma - one(R)
    lm = _logmean_unchecked(m1s, m2s)
    s1 = sts / m1s
    s2 = sts / m2s
    psi = gamma / lm - (gm1 * s1) / m2s
    half = inv(convert(R, 2))
    delta = half * (m2s - m1s) * psi
    hm = if abs(delta) <= one(R)
        phi1 = gamma * log(m1s) + gm1 * s1
        phi2 = gamma * log(m2s) + gm1 * s2
        phibar = half * (phi1 + phi2)
        V_eff * exp(phibar) * psi * _sinhc_val(delta)
    else
        u1 = V_eff * (m1s^gamma) * exp(gm1 * s1)
        u2 = V_eff * (m2s^gamma) * exp(gm1 * s2)
        (u2 - u1) / (m2s - m1s)
    end
    return (R <: _IEEEFloat && k != 0) ? _dg_apply_pow2_scale(hm, V, k, gm1) : hm
end

@inline function _dg_m_step_with_partials(
        m1::R, m2::R, st::R, V::R, gamma::R
) where {R <: Real}
    k, m1s, m2s, sts, V_eff = _dg_rescale_triple(max(m1, m2), m1, m2, st, V)
    gm1 = gamma - one(R)
    lm, _, dlm_dm2 = _logmean_with_partials_unchecked(m1s, m2s)
    s1 = sts / m1s
    s2 = sts / m2s
    psi = gamma / lm - (gm1 * s1) / m2s
    half = inv(convert(R, 2))
    dm = m2s - m1s
    delta = half * dm * psi
    if abs(delta) <= one(R)
        phi1 = gamma * log(m1s) + gm1 * s1
        phi2 = gamma * log(m2s) + gm1 * s2
        phibar = half * (phi1 + phi2)
        E = V_eff * exp(phibar)
        sc, dsc = _sinhc_and_deriv(delta)
        hm = E * psi * sc
        phi2_p = (gamma - gm1 * s2) / m2s
        dpsi_dm2 = -(gamma / lm) * (dlm_dm2 / lm) + ((gm1 * s1) / m2s) / m2s
        dhm_dm2 = E * (half * phi2_p * psi * (sc + dsc) + dpsi_dm2 * sc)
        E_m1 = E / m1s
        E_m2 = E / m2s
        dhm_ds = half * gm1 * (E_m1 + E_m2) * psi * sc -
                 gm1 * (E_m1 / m2s) * sc -
                 half * gm1 * (dm / m2s) * E_m1 * psi * dsc
    else
        a1 = gm1 * s1
        a2 = gm1 * s2
        u1 = V_eff * (m1s^gamma) * exp(a1)
        u2 = V_eff * (m2s^gamma) * exp(a2)
        hm = (u2 - u1) / dm
        mu2 = (gamma - a2) * (u2 / m2s)
        dhm_dm2 = (mu2 - hm) / dm
        T1 = gm1 * (u1 / m1s)
        T2 = gm1 * (u2 / m2s)
        dhm_ds = (T2 - T1) / dm
    end
    if R <: _IEEEFloat && k != 0
        ex_der = gamma - convert(R, 2)
        return _dg_apply_pow2_scale(hm, V, k, gm1),
        _dg_apply_pow2_scale(dhm_dm2, V, k, ex_der),
        _dg_apply_pow2_scale(dhm_ds, V, k, ex_der)
    end
    return hm, dhm_dm2, dhm_ds
end

@inline function _dg_internal_energy_unchecked(
        m1::R, st1::R, m2::R, st2::R, V::R, gamma::R
) where {R <: Real}
    if !(m1 > zero(R) && m2 > zero(R))
        nanR = convert(R, NaN)
        return nanR, nanR
    end
    P = typeof(eps(one(R)))
    if R !== P && P <: _IEEEFloat
        if (floor(m1) == zero(P) && ceil(m1) == zero(P)) ||
           (floor(m2) == zero(P) && ceil(m2) == zero(P))
            nanR = convert(R, NaN)
            return nanR, nanR
        end
        if _dg_scale_shift(m1) != 0 || _dg_scale_shift(m2) != 0
            m1_0 = _dg_plain_value(m1, P)
            st1_0 = _dg_plain_value(st1, P)
            m2_0 = _dg_plain_value(m2, P)
            st2_0 = _dg_plain_value(st2, P)
            V_0 = _dg_plain_value(V, P)
            g_0 = _dg_plain_value(gamma, P)
            hm0, Tb0, dhm_dm2, dhm_ds2,
            dT_dm2, dT_ds2 = _dg_internal_energy_with_partials_unchecked(
                m1_0, st1_0, m2_0, st2_0, V_0, g_0)
            dm1 = m1 - m1_0
            ds1 = st1 - st1_0
            dm2 = m2 - m2_0
            ds2 = st2 - st2_0
            dV = V - V_0
            hm = convert(R, hm0)
            Tb = convert(R, Tb0)
            hm = _dg_add_tangent(hm, dhm_dm2, dm2)
            Tb = _dg_add_tangent(Tb, dT_dm2, dm2)
            hm = _dg_add_tangent(hm, dhm_ds2, ds2)
            Tb = _dg_add_tangent(Tb, dT_ds2, ds2)
            if !iszero(dm1) || !iszero(ds1)
                _, _, dhm_dm1, dhm_ds1,
                dT_dm1, dT_ds1 = _dg_internal_energy_with_partials_unchecked(
                    m2_0, st2_0, m1_0, st1_0, V_0, g_0)
                hm = _dg_add_tangent(hm, dhm_dm1, dm1)
                Tb = _dg_add_tangent(Tb, dT_dm1, dm1)
                hm = _dg_add_tangent(hm, dhm_ds1, ds1)
                Tb = _dg_add_tangent(Tb, dT_ds1, ds1)
            end
            if !iszero(dV)
                hm_V1, Tb_V1 = _dg_internal_energy_unchecked(
                    m1_0, st1_0, m2_0, st2_0, one(P), g_0)
                hm = _dg_add_tangent(hm, hm_V1, dV)
                Tb = _dg_add_tangent(Tb, Tb_V1, dV)
            end
            return hm, Tb
        end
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

# Evaluate (hm, Tb) and directional derivatives (dhm, dTb) along (dm, dst) in one rescaled
# pass so extreme m with arbitrary V and (dm, dst) avoids intermediate overflow/underflow.
@inline function _dg_internal_energy_jvp_unchecked(
        m1::R, st1::R, m2::R, st2::R, dm::R, dst::R, V::R, gamma::R
) where {R <: Real}
    if !(m1 > zero(R) && m2 > zero(R))
        nanR = convert(R, NaN)
        return nanR, nanR, nanR, nanR
    end
    if R <: _IEEEFloat
        k = _dg_scale_shift(max(m1, m2))
        if k != 0
            m1s = ldexp(m1, k)
            st1s = ldexp(st1, k)
            m2s = ldexp(m2, k)
            st2s = ldexp(st2, k)
            hm_s, Tb_s, dhm_dm2_s, dhm_ds2_s,
            dT_dm2_s, dT_ds2_s = _dg_internal_energy_with_partials_unchecked(
                m1s, st1s, m2s, st2s, one(R), gamma)
            gm1 = gamma - one(R)
            hm = _dg_apply_pow2_scale(hm_s, V, k, gm1)
            Tb = _dg_apply_pow2_scale(Tb_s, V, k, gm1)
            md = max(abs(dm), abs(dst))
            if iszero(md) && isfinite(dhm_dm2_s) && isfinite(dhm_ds2_s) &&
               isfinite(dT_dm2_s) && isfinite(dT_ds2_s)
                return hm, Tb, zero(R), zero(R)
            end
            ex_der = gamma - convert(R, 2)
            if !iszero(md) && isfinite(md)
                kd = -exponent(md)
                dm_n = ldexp(dm, kd)
                dst_n = ldexp(dst, kd)
                dhm_s = dhm_dm2_s * dm_n + dhm_ds2_s * dst_n
                dT_s = dT_dm2_s * dm_n + dT_ds2_s * dst_n
                return hm, Tb,
                _dg_apply_pow2_scale(dhm_s, V, k, ex_der, -kd),
                _dg_apply_pow2_scale(dT_s, V, k, ex_der, -kd)
            end
            dhm_s = dhm_dm2_s * dm + dhm_ds2_s * dst
            dT_s = dT_dm2_s * dm + dT_ds2_s * dst
            return hm, Tb,
            _dg_apply_pow2_scale(dhm_s, V, k, ex_der),
            _dg_apply_pow2_scale(dT_s, V, k, ex_der)
        end
    end
    hm, Tb, dhm_dm2, dhm_ds2, dT_dm2, dT_ds2 = _dg_internal_energy_with_partials_unchecked(
        m1, st1, m2, st2, V, gamma)
    return hm, Tb, dhm_dm2 * dm + dhm_ds2 * dst, dT_dm2 * dm + dT_ds2 * dst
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
