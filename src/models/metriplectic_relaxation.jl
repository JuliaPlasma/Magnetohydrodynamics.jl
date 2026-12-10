# Metriplectic relaxation brackets, T-even state-dependent closures, and non-quadratic
# convex GENERIC dissipation potentials for MetriplecticMHDPotential.

# ---------------------------------------------------------------------------
# Shared 0-byte (mantissa, exponent::Int) scaled arithmetic for R <: AbstractFloat
# ---------------------------------------------------------------------------

@inline _sd_sc(x::R) where {R <: AbstractFloat} = frexp(x)
@inline _sd_unsc(m::R, e::Int) where {R <: AbstractFloat} = ldexp(m, e)

@inline function _sd_mul_sc(m1::R, e1::Int, m2::R, e2::Int) where {R <: AbstractFloat}
    m = m1 * m2
    if iszero(m) || !isfinite(m)
        return m, 0
    end
    mn, dm = frexp(m)
    return mn, e1 + e2 + dm
end

@inline function _sd_zmul_sc(m1::R, e1::Int, m2::R, e2::Int) where {R <: AbstractFloat}
    isnan(m1) && return m1, 0
    isnan(m2) && return m2, 0
    (iszero(m1) || iszero(m2)) && return zero(R), 0
    return _sd_mul_sc(m1, e1, m2, e2)
end

@inline function _sd_div_sc(m1::R, e1::Int, m2::R, e2::Int) where {R <: AbstractFloat}
    m = m1 / m2
    if iszero(m) || !isfinite(m)
        return m, 0
    end
    mn, dm = frexp(m)
    return mn, e1 - e2 + dm
end

@inline function _sd_add_sc(m1::R, e1::Int, m2::R, e2::Int) where {R <: AbstractFloat}
    if !isfinite(m1) || !isfinite(m2)
        return m1 + m2, 0
    end
    if iszero(m1)
        return iszero(m2) ? (m1 + m2, 0) : (m2, e2)
    end
    if iszero(m2)
        return m1, e1
    end
    if e1 >= e2
        m = m1 + ldexp(m2, e2 - e1)
        e_base = e1
    else
        m = m2 + ldexp(m1, e1 - e2)
        e_base = e2
    end
    if iszero(m) || !isfinite(m)
        return m, 0
    end
    mn, dm = frexp(m)
    return mn, e_base + dm
end

@inline function _sd_twoprod_sc(
        m1::R, e1::Int, m2::R, e2::Int) where {R <: AbstractFloat}
    p = m1 * m2
    if !isfinite(p)
        return (p, 0), (zero(R), 0)
    end
    if iszero(p)
        return (p, 0), (p, 0)
    end
    err = fma(m1, m2, -p)
    ep = e1 + e2
    mp, dp = frexp(p)
    t1 = (mp, ep + dp)
    if iszero(err)
        return t1, (zero(R), 0)
    end
    me, de = frexp(err)
    return t1, (me, ep + de)
end

function _sd_twosum_sc(
        m1::R, e1::Int, m2::R, e2::Int) where {R <: AbstractFloat}
    if iszero(m1)
        return iszero(m2) ? ((m1 + m2, 0), (zero(R), 0)) : ((m2, e2), (zero(R), 0))
    end
    if iszero(m2)
        return (m1, e1), (zero(R), 0)
    end
    if e1 < e2
        m1, m2 = m2, m1
        e1, e2 = e2, e1
    end
    diff = e1 - e2
    if diff > precision(R) + 1
        return (m1, e1), (m2, e2)
    end
    b_s = ldexp(m2, -diff)
    s = m1 + b_s
    err = b_s - (s - m1)
    if iszero(s)
        return (s, 0), (zero(R), 0)
    end
    ms, ds = frexp(s)
    t_hi = (ms, e1 + ds)
    if iszero(err)
        return t_hi, (zero(R), 0)
    end
    me, de = frexp(err)
    return t_hi, (me, e1 + de)
end

@inline function _sd_twosum_sc(
        a::Tuple{R, Int}, b::Tuple{R, Int}) where {R <: AbstractFloat}
    return _sd_twosum_sc(a[1], a[2], b[1], b[2])
end

@inline function _sd_td_step(
        q::Tuple{R, Int}, e_i::Tuple{R, Int}) where {R <: AbstractFloat}
    iszero(e_i[1]) && return (zero(R), 0), q
    iszero(q[1]) && return (zero(R), 0), e_i
    q_hi, q_lo = _sd_twosum_sc(q[1], q[2], e_i[1], e_i[2])
    return iszero(q_lo[1]) ? ((zero(R), 0), q_hi) : (q_hi, q_lo)
end

@inline function _sd_bu_step(
        q::Tuple{R, Int}, e_i::Tuple{R, Int}) where {R <: AbstractFloat}
    iszero(e_i[1]) && return q
    iszero(q[1]) && return e_i
    q_hi, _ = _sd_twosum_sc(q[1], q[2], e_i[1], e_i[2])
    return q_hi
end

function _sd_sum_check(
        terms::Tuple{Tuple{R, Int}, Vararg{Tuple{R, Int}, M}}
) where {R <: AbstractFloat, M}
    N = M + 1
    has_nf = false
    nf_acc = zero(R)
    all_zero = true
    z_acc = terms[1][1]
    @inbounds for i in 1:N
        m = terms[i][1]
        if !isfinite(m)
            nf_acc = has_nf ? (nf_acc + m) : m
            has_nf = true
        end
        if !iszero(m)
            all_zero = false
        elseif i > 1
            z_acc += m
        end
    end
    if has_nf
        return true, (nf_acc, 0)
    end
    if all_zero
        return true, (z_acc, 0)
    end
    return false, (zero(R), 0)
end

function _sd_sum_3_sc(
        t1::Tuple{R, Int}, t2::Tuple{R, Int}, t3::Tuple{R, Int}
) where {R <: AbstractFloat}
    done, res = _sd_sum_check((t1, t2, t3))
    done && return res
    e1 = t1
    e2, e1 = _sd_twosum_sc(t2, e1)
    q, e1 = _sd_twosum_sc(t3, e1)
    e3, e2 = _sd_twosum_sc(q, e2)
    d3, q = _sd_td_step(e3, e2)
    d2, q = _sd_td_step(q, e1)
    q = _sd_bu_step(q, d2)
    return _sd_bu_step(q, d3)
end

function _sd_sum_5_sc(
        t1::Tuple{R, Int}, t2::Tuple{R, Int}, t3::Tuple{R, Int},
        t4::Tuple{R, Int}, t5::Tuple{R, Int}
) where {R <: AbstractFloat}
    done, res = _sd_sum_check((t1, t2, t3, t4, t5))
    done && return res
    e1 = t1
    e2, e1 = _sd_twosum_sc(t2, e1)
    q, e1 = _sd_twosum_sc(t3, e1)
    e3, e2 = _sd_twosum_sc(q, e2)
    q, e1 = _sd_twosum_sc(t4, e1)
    q, e2 = _sd_twosum_sc(q, e2)
    e4, e3 = _sd_twosum_sc(q, e3)
    q, e1 = _sd_twosum_sc(t5, e1)
    q, e2 = _sd_twosum_sc(q, e2)
    q, e3 = _sd_twosum_sc(q, e3)
    e5, e4 = _sd_twosum_sc(q, e4)
    d5, q = _sd_td_step(e5, e4)
    d4, q = _sd_td_step(q, e3)
    d3, q = _sd_td_step(q, e2)
    d2, q = _sd_td_step(q, e1)
    q = _sd_bu_step(q, d2)
    q = _sd_bu_step(q, d3)
    q = _sd_bu_step(q, d4)
    return _sd_bu_step(q, d5)
end

function _sd_sum_9_sc(
        t1::Tuple{R, Int}, t2::Tuple{R, Int}, t3::Tuple{R, Int},
        t4::Tuple{R, Int}, t5::Tuple{R, Int}, t6::Tuple{R, Int},
        t7::Tuple{R, Int}, t8::Tuple{R, Int}, t9::Tuple{R, Int}
) where {R <: AbstractFloat}
    done, res = _sd_sum_check((t1, t2, t3, t4, t5, t6, t7, t8, t9))
    done && return res
    e1 = t1
    e2, e1 = _sd_twosum_sc(t2, e1)
    q, e1 = _sd_twosum_sc(t3, e1)
    e3, e2 = _sd_twosum_sc(q, e2)
    q, e1 = _sd_twosum_sc(t4, e1)
    q, e2 = _sd_twosum_sc(q, e2)
    e4, e3 = _sd_twosum_sc(q, e3)
    q, e1 = _sd_twosum_sc(t5, e1)
    q, e2 = _sd_twosum_sc(q, e2)
    q, e3 = _sd_twosum_sc(q, e3)
    e5, e4 = _sd_twosum_sc(q, e4)
    q, e1 = _sd_twosum_sc(t6, e1)
    q, e2 = _sd_twosum_sc(q, e2)
    q, e3 = _sd_twosum_sc(q, e3)
    q, e4 = _sd_twosum_sc(q, e4)
    e6, e5 = _sd_twosum_sc(q, e5)
    q, e1 = _sd_twosum_sc(t7, e1)
    q, e2 = _sd_twosum_sc(q, e2)
    q, e3 = _sd_twosum_sc(q, e3)
    q, e4 = _sd_twosum_sc(q, e4)
    q, e5 = _sd_twosum_sc(q, e5)
    e7, e6 = _sd_twosum_sc(q, e6)
    q, e1 = _sd_twosum_sc(t8, e1)
    q, e2 = _sd_twosum_sc(q, e2)
    q, e3 = _sd_twosum_sc(q, e3)
    q, e4 = _sd_twosum_sc(q, e4)
    q, e5 = _sd_twosum_sc(q, e5)
    q, e6 = _sd_twosum_sc(q, e6)
    e8, e7 = _sd_twosum_sc(q, e7)
    q, e1 = _sd_twosum_sc(t9, e1)
    q, e2 = _sd_twosum_sc(q, e2)
    q, e3 = _sd_twosum_sc(q, e3)
    q, e4 = _sd_twosum_sc(q, e4)
    q, e5 = _sd_twosum_sc(q, e5)
    q, e6 = _sd_twosum_sc(q, e6)
    q, e7 = _sd_twosum_sc(q, e7)
    e9, e8 = _sd_twosum_sc(q, e8)
    d9, q = _sd_td_step(e9, e8)
    d8, q = _sd_td_step(q, e7)
    d7, q = _sd_td_step(q, e6)
    d6, q = _sd_td_step(q, e5)
    d5, q = _sd_td_step(q, e4)
    d4, q = _sd_td_step(q, e3)
    d3, q = _sd_td_step(q, e2)
    d2, q = _sd_td_step(q, e1)
    q = _sd_bu_step(q, d2)
    q = _sd_bu_step(q, d3)
    q = _sd_bu_step(q, d4)
    q = _sd_bu_step(q, d5)
    q = _sd_bu_step(q, d6)
    q = _sd_bu_step(q, d7)
    q = _sd_bu_step(q, d8)
    return _sd_bu_step(q, d9)
end

@inline function _sd_fma_sc(
        m_a::R, e_a::Int, m_b::R, e_b::Int, m_c::R, e_c::Int) where {R <: AbstractFloat}
    t1, t2 = _sd_twoprod_sc(m_a, e_a, m_b, e_b)
    return _sd_sum_3_sc(t1, t2, (m_c, e_c))
end

@inline function _sd_fma_3_sc(
        a1::R, b1::R, a2::R, b2::R, c0::R) where {R <: AbstractFloat}
    t1, t2 = _sd_twoprod_sc(_sd_sc(a1)..., _sd_sc(b1)...)
    t3, t4 = _sd_twoprod_sc(_sd_sc(a2)..., _sd_sc(b2)...)
    return _sd_unsc(_sd_sum_5_sc(t1, t2, t3, t4, _sd_sc(c0))...)
end

@inline function _sd_fma_5_sc(
        a12::R, b0::R, a1::R, b2::R, a2::R, b1::R, a0::R,
        b12::R, c12::R
) where {R <: AbstractFloat}
    t1, t2 = _sd_twoprod_sc(_sd_sc(a12)..., _sd_sc(b0)...)
    t3, t4 = _sd_twoprod_sc(_sd_sc(a1)..., _sd_sc(b2)...)
    t5, t6 = _sd_twoprod_sc(_sd_sc(a2)..., _sd_sc(b1)...)
    t7, t8 = _sd_twoprod_sc(_sd_sc(a0)..., _sd_sc(b12)...)
    return _sd_unsc(_sd_sum_9_sc(t1, t2, t3, t4, t5, t6, t7, t8, _sd_sc(c12))...)
end

@inline function _sd_det_sc(
        m_a::R, e_a::Int, m_d::R, e_d::Int,
        m_b::R, e_b::Int, m_c::R, e_c::Int
) where {R <: AbstractFloat}
    if !isfinite(m_a) || !isfinite(m_d) || !isfinite(m_b) || !isfinite(m_c) ||
       iszero(m_a) || iszero(m_d) || iszero(m_b) || iszero(m_c)
        return _sd_add_sc(
            _sd_zmul_sc(m_a, e_a, m_d, e_d)...,
            _sd_zmul_sc(-m_b, e_b, m_c, e_c)...)
    end
    ep1 = e_a + e_d
    ep2 = e_b + e_c
    diff_e = ep1 - ep2
    if -2 <= diff_e <= 2
        if diff_e >= 0
            a_s = ldexp(m_a, diff_e)
            b_s = m_b
            e_base = ep2
        else
            a_s = m_a
            b_s = ldexp(m_b, -diff_e)
            e_base = ep1
        end
        w = b_s * m_c
        err = fma(-b_s, m_c, w)
        diff = fma(a_s, m_d, -w) + err
        if iszero(diff) || !isfinite(diff)
            return diff, 0
        end
        mn, dm = frexp(diff)
        return mn, e_base + dm
    end
    return _sd_add_sc(
        _sd_zmul_sc(m_a, e_a, m_d, e_d)...,
        _sd_zmul_sc(-m_b, e_b, m_c, e_c)...)
end

@inline function _sd_sqrt_sc(m::R, e::Int) where {R <: AbstractFloat}
    if iszero(m) || !isfinite(m) || m < zero(R)
        return sqrt(m), 0
    end
    if isodd(e)
        ms, dm = frexp(sqrt(ldexp(m, -1)))
        return ms, cld(e, 2) + dm
    else
        ms, dm = frexp(sqrt(m))
        return ms, (e >> 1) + dm
    end
end

const _SD_EXP_CLAMP = Int128(typemax(Int) ÷ 4)

@inline function _sd_mul_sc_128(
        m1::R, e1::Int128, m2::R, e2::Int128) where {R <: AbstractFloat}
    m = m1 * m2
    if iszero(m) || !isfinite(m)
        return m, Int128(0)
    end
    mn, dm = frexp(m)
    e = clamp(e1 + e2 + Int128(dm), -_SD_EXP_CLAMP, _SD_EXP_CLAMP)
    return mn, e
end

function _sd_pow_int_sc(m::R, e::Int, k::Unsigned) where {R <: AbstractFloat}
    rm, re0 = _sd_sc(one(R))
    re = Int128(re0)
    bm = m
    be = Int128(e)
    n = k
    while n > zero(n)
        if isodd(n)
            rm, re = _sd_mul_sc_128(rm, re, bm, be)
        end
        n >>= 1
        if n > zero(n)
            bm, be = _sd_mul_sc_128(bm, be, bm, be)
        end
    end
    return rm, Int(re)
end

function _sd_pow_p1_sc(
        a::R, b::R, p::R, m_a0::R, e_a0::Int) where {R <: AbstractFloat}
    x = b - one(R)
    p1 = a^x
    if isfinite(p1) && !iszero(p1)
        return _sd_sc(p1)
    end
    if isfinite(p) && !iszero(p)
        return _sd_div_sc(_sd_sc(p)..., m_a0, e_a0)
    end
    if isfinite(a) && !iszero(a) && isfinite(x)
        aa = abs(a)
        for k in 1:4
            s = aa^ldexp(x, -k)
            if isfinite(s) && !iszero(s)
                ms, es0 = _sd_sc(s)
                es = Int128(es0)
                for _ in 1:k
                    ms, es = _sd_mul_sc_128(ms, es, ms, es)
                end
                if a < zero(R) && isinteger(x) && !isinteger(ldexp(x, -1))
                    ms = -ms
                end
                return ms, Int(es)
            end
        end
    end
    return _sd_sc(p1)
end

@inline function _sd_inf_dir(a::R, b::R) where {R <: AbstractFloat}
    a_inf = isinf(a)
    b_inf = isinf(b)
    if a_inf && b_inf
        inv_s2 = inv(sqrt(convert(R, 2)))
        return copysign(inv_s2, a), copysign(inv_s2, b)
    elseif a_inf
        return copysign(one(R), a), zero(R)
    else
        return zero(R), copysign(one(R), b)
    end
end

@inline function _sd_zmul(c::R, x::R) where {R <: Real}
    isnan(c) && return c
    isnan(x) && return x
    (iszero(c) || iszero(x)) && return zero(R)
    return c * x
end

@inline function _sd_pow_zero_limits(b::R) where {R <: Real}
    z0 = zero(R)
    if isnan(b)
        return b, b, b, b, b, b
    elseif b > z0
        infR = convert(R, Inf)
        two = convert(R, 2)
        fa = b > one(R) ? z0 : (b == one(R) ? one(R) : infR)
        faa = b > two ? z0 :
              (b == two ? two :
               (b > one(R) ? infR : (b == one(R) ? z0 : -infR)))
        fab = b > one(R) ? z0 : -infR
        return z0, fa, z0, faa, fab, z0
    elseif iszero(b)
        infR = convert(R, Inf)
        return one(R), z0, -infR, z0, infR, infR
    else
        infR = convert(R, Inf)
        return infR, -infR, -infR, infR, infR, infR
    end
end

# ---------------------------------------------------------------------------
# Internal scalar dual and hyperdual numbers for exact zero-allocation JVPs
# of arbitrary user-supplied closures and convex dissipation potentials
# ---------------------------------------------------------------------------

struct _ScalarDual{R <: Real} <: Number
    val::R
    deriv::R
end

@inline _ScalarDual(v::R, d::S) where {R <: Real, S <: Real} = begin
    P = promote_type(R, S)
    _ScalarDual{P}(convert(P, v), convert(P, d))
end

@inline _ScalarDual{R}(x::_ScalarDual{R}) where {R <: Real} = x
@inline function _ScalarDual{R}(x::_ScalarDual) where {R <: Real}
    return _ScalarDual{R}(convert(R, x.val), convert(R, x.deriv))
end
@inline function _ScalarDual{R}(x::Real) where {R <: Real}
    return _ScalarDual{R}(convert(R, x), zero(R))
end

function Base.promote_rule(::Type{_ScalarDual{R}}, ::Type{S}) where {R <: Real, S <: Real}
    return _ScalarDual{promote_type(R, S)}
end
function Base.promote_rule(
        ::Type{_ScalarDual{R}}, ::Type{_ScalarDual{S}}) where {R <: Real, S <: Real}
    return _ScalarDual{promote_type(R, S)}
end

Base.zero(::Type{_ScalarDual{R}}) where {R <: Real} = _ScalarDual{R}(zero(R), zero(R))
Base.zero(a::_ScalarDual{R}) where {R <: Real} = _ScalarDual{R}(zero(R), zero(R))
Base.one(::Type{_ScalarDual{R}}) where {R <: Real} = _ScalarDual{R}(one(R), zero(R))
Base.one(a::_ScalarDual{R}) where {R <: Real} = _ScalarDual{R}(one(R), zero(R))
Base.float(a::_ScalarDual) = _ScalarDual(float(a.val), float(a.deriv))
Base.real(a::_ScalarDual) = a
Base.isfinite(a::_ScalarDual) = isfinite(a.val)
Base.isnan(a::_ScalarDual) = isnan(a.val)
Base.isinf(a::_ScalarDual) = isinf(a.val)
Base.iszero(a::_ScalarDual) = iszero(a.val)
Base.:(==)(a::_ScalarDual, b::_ScalarDual) = a.val == b.val
Base.hash(a::_ScalarDual, h::UInt) = hash(a.val, h)
Base.:<(a::_ScalarDual, b::_ScalarDual) = a.val < b.val
Base.:<(a::_ScalarDual, b::Real) = a.val < b
Base.:<(a::Real, b::_ScalarDual) = a < b.val
Base.:<=(a::_ScalarDual, b::_ScalarDual) = a.val <= b.val
Base.:<=(a::_ScalarDual, b::Real) = a.val <= b
Base.:<=(a::Real, b::_ScalarDual) = a <= b.val
@inline function Base.min(a::_ScalarDual{R}, b::_ScalarDual{S}) where {R <: Real, S <: Real}
    P = promote_type(R, S)
    isnan(a.val) && return _ScalarDual{P}(a)
    isnan(b.val) && return _ScalarDual{P}(b)
    return a.val <= b.val ? _ScalarDual{P}(a) : _ScalarDual{P}(b)
end
@inline Base.min(a::_ScalarDual, b::Real) = min(promote(a, b)...)
@inline Base.min(a::Real, b::_ScalarDual) = min(promote(a, b)...)
@inline function Base.max(a::_ScalarDual{R}, b::_ScalarDual{S}) where {R <: Real, S <: Real}
    P = promote_type(R, S)
    isnan(a.val) && return _ScalarDual{P}(a)
    isnan(b.val) && return _ScalarDual{P}(b)
    return a.val >= b.val ? _ScalarDual{P}(a) : _ScalarDual{P}(b)
end
@inline Base.max(a::_ScalarDual, b::Real) = max(promote(a, b)...)
@inline Base.max(a::Real, b::_ScalarDual) = max(promote(a, b)...)

@inline Base.:+(a::_ScalarDual) = a
@inline Base.:-(a::_ScalarDual) = _ScalarDual(-a.val, -a.deriv)
@inline Base.:+(a::_ScalarDual{R}, b::_ScalarDual{R}) where {R <: Real} = _ScalarDual{R}(
    a.val + b.val, a.deriv + b.deriv)
@inline Base.:-(a::_ScalarDual{R}, b::_ScalarDual{R}) where {R <: Real} = _ScalarDual{R}(
    a.val - b.val, a.deriv - b.deriv)
@inline Base.:*(a::_ScalarDual{R}, b::_ScalarDual{R}) where {R <: Real} = _ScalarDual{R}(
    a.val * b.val, a.deriv * b.val + a.val * b.deriv)
@inline function Base.:/(a::_ScalarDual{R}, b::_ScalarDual{R}) where {R <: Real}
    q = a.val / b.val
    if iszero(b.deriv)
        d = iszero(a.deriv) ? zero(R) : a.deriv / b.val
        return _ScalarDual{R}(q, d)
    end
    if R <: AbstractFloat
        m_a0, e_a0 = _sd_sc(a.val)
        m_a1, e_a1 = _sd_sc(a.deriv)
        m_b0, e_b0 = _sd_sc(b.val)
        m_b1, e_b1 = _sd_sc(b.deriv)
        m_t1, e_t1 = _sd_zmul_sc(m_a1, e_a1, m_b0, e_b0)
        m_t2, e_t2 = _sd_zmul_sc(m_a0, e_a0, m_b1, e_b1)
        m_num, e_num = _sd_add_sc(m_t1, e_t1, -m_t2, e_t2)
        m_b02, e_b02 = _sd_mul_sc(m_b0, e_b0, m_b0, e_b0)
        m_d, e_d = _sd_div_sc(m_num, e_num, m_b02, e_b02)
        return _ScalarDual{R}(q, _sd_unsc(m_d, e_d))
    end
    num = a.deriv - q * b.deriv
    d = iszero(num) ? zero(R) : num / b.val
    return _ScalarDual{R}(q, d)
end
@inline function Base.inv(a::_ScalarDual{R}) where {R <: Real}
    iv = inv(a.val)
    if iszero(a.deriv)
        return _ScalarDual{R}(iv, zero(R))
    end
    if R <: AbstractFloat
        m_a, e_a = _sd_sc(a.val)
        m_d, e_d = _sd_sc(a.deriv)
        m_a2, e_a2 = _sd_mul_sc(m_a, e_a, m_a, e_a)
        m_r, e_r = _sd_div_sc(-m_d, e_d, m_a2, e_a2)
        return _ScalarDual{R}(iv, _sd_unsc(m_r, e_r))
    end
    return _ScalarDual{R}(iv, -(a.deriv / a.val) * iv)
end
@inline function Base.abs2(a::_ScalarDual{R}) where {R <: Real}
    v = a.val * a.val
    if iszero(a.deriv)
        return _ScalarDual{R}(v, zero(R))
    end
    d = R <: AbstractFloat ? ldexp(a.val * a.deriv, 1) : (a.val + a.val) * a.deriv
    return _ScalarDual{R}(v, d)
end
@inline function Base.abs(a::_ScalarDual{R}) where {R <: Real}
    if isnan(a.val)
        return _ScalarDual{R}(a.val, a.val * a.deriv)
    elseif a.val > zero(R)
        return a
    elseif a.val < zero(R)
        return -a
    else
        return _ScalarDual{R}(zero(R), zero(R))
    end
end
@inline function Base.sqrt(a::_ScalarDual{R}) where {R <: Real}
    s = sqrt(a.val)
    d = iszero(a.deriv) ? zero(R) : a.deriv / (s + s)
    return _ScalarDual{R}(s, d)
end
@inline function Base.cbrt(a::_ScalarDual{R}) where {R <: Real}
    c = cbrt(a.val)
    d = iszero(a.deriv) ? zero(R) : a.deriv / (convert(R, 3) * c * c)
    return _ScalarDual{R}(c, d)
end
@inline function Base.hypot(a::_ScalarDual{R}, b::_ScalarDual{R}) where {R <: Real}
    if isinf(a.val) || isinf(b.val)
        if isinf(a.val) && isinf(b.val)
            inv_s2 = inv(sqrt(convert(R, 2)))
            ca = copysign(inv_s2, a.val)
            cb = copysign(inv_s2, b.val)
            d = (iszero(a.deriv) ? zero(R) : ca * a.deriv) +
                (iszero(b.deriv) ? zero(R) : cb * b.deriv)
        elseif isinf(a.val)
            d = iszero(a.deriv) ? zero(R) : copysign(one(R), a.val) * a.deriv
        else
            d = iszero(b.deriv) ? zero(R) : copysign(one(R), b.val) * b.deriv
        end
        return _ScalarDual{R}(convert(R, Inf), d)
    end
    if isnan(a.val) || isnan(b.val)
        nan = isnan(a.val) ? a.val : b.val
        return _ScalarDual{R}(nan, nan)
    end
    s = max(abs(a.val), abs(b.val))
    if iszero(s)
        return zero(_ScalarDual{R})
    end
    va = a.val / s
    vb = b.val / s
    vn = hypot(va, vb)
    h = hypot(a.val, b.val)
    if R <: AbstractFloat
        m_h, e_h = _sd_mul_sc(_sd_sc(s)..., _sd_sc(vn)...)
        m_ca, e_ca = _sd_div_sc(_sd_sc(a.val)..., m_h, e_h)
        m_cb, e_cb = _sd_div_sc(_sd_sc(b.val)..., m_h, e_h)
        m_ta, e_ta = _sd_zmul_sc(m_ca, e_ca, _sd_sc(a.deriv)...)
        m_tb, e_tb = _sd_zmul_sc(m_cb, e_cb, _sd_sc(b.deriv)...)
        return _ScalarDual{R}(h, _sd_unsc(_sd_add_sc(m_ta, e_ta, m_tb, e_tb)...))
    end
    ca = va / vn
    cb = vb / vn
    d = (iszero(a.deriv) ? zero(R) : ca * a.deriv) +
        (iszero(b.deriv) ? zero(R) : cb * b.deriv)
    return _ScalarDual{R}(h, d)
end
@inline Base.hypot(a::_ScalarDual, b::_ScalarDual) = hypot(promote(a, b)...)
@inline Base.hypot(a::_ScalarDual, b::Real) = hypot(promote(a, b)...)
@inline Base.hypot(a::Real, b::_ScalarDual) = hypot(promote(a, b)...)
@inline function Base.exp(a::_ScalarDual{R}) where {R <: Real}
    e = exp(a.val)
    return _ScalarDual{R}(e, e * a.deriv)
end
@inline function Base.expm1(a::_ScalarDual{R}) where {R <: Real}
    return _ScalarDual{R}(expm1(a.val), exp(a.val) * a.deriv)
end
@inline function Base.log(a::_ScalarDual{R}) where {R <: Real}
    return _ScalarDual{R}(log(a.val), iszero(a.deriv) ? zero(R) : a.deriv / a.val)
end
@inline function Base.log1p(a::_ScalarDual{R}) where {R <: Real}
    return _ScalarDual{R}(
        log1p(a.val), iszero(a.deriv) ? zero(R) : a.deriv / (one(R) + a.val))
end
@inline function Base.sin(a::_ScalarDual{R}) where {R <: Real}
    s, c = sincos(a.val)
    return _ScalarDual{R}(s, c * a.deriv)
end
@inline function Base.cos(a::_ScalarDual{R}) where {R <: Real}
    s, c = sincos(a.val)
    return _ScalarDual{R}(c, -s * a.deriv)
end
@inline function Base.tan(a::_ScalarDual{R}) where {R <: Real}
    t = tan(a.val)
    return _ScalarDual{R}(t, (one(R) + t * t) * a.deriv)
end
@inline Base.sinh(a::_ScalarDual{R}) where {R <: Real} = _ScalarDual{R}(
    sinh(a.val), cosh(a.val) * a.deriv)
@inline Base.cosh(a::_ScalarDual{R}) where {R <: Real} = _ScalarDual{R}(
    cosh(a.val), sinh(a.val) * a.deriv)
@inline function Base.tanh(a::_ScalarDual{R}) where {R <: Real}
    t = tanh(a.val)
    return _ScalarDual{R}(t, (one(R) - t * t) * a.deriv)
end
@inline function Base.:^(a::_ScalarDual{R}, n::Integer) where {R <: Real}
    if n == 0
        return one(_ScalarDual{R})
    elseif n == 1
        return a
    elseif n == 2
        return abs2(a)
    elseif n == -1
        return inv(a)
    end
    v = a.val^n
    if iszero(a.deriv)
        return _ScalarDual{R}(v, zero(R))
    end
    if n > 0 && iszero(a.val)
        return _ScalarDual{R}(zero(R), zero(R))
    end
    if R <: AbstractFloat
        m_a, e_a = _sd_sc(a.val)
        if n < 0
            k = unsigned(-n)
            m_inv, e_inv = _sd_div_sc(_sd_sc(one(R))..., m_a, e_a)
            m_pn, e_pn = _sd_pow_int_sc(m_inv, e_inv, k)
            m_p1_128, e_p1_128 = _sd_mul_sc_128(m_pn, Int128(e_pn), m_inv, Int128(e_inv))
            m_p1, e_p1 = m_p1_128, Int(e_p1_128)
        else
            k = unsigned(n) - oftype(unsigned(n), 1)
            m_p1, e_p1 = _sd_pow_int_sc(m_a, e_a, k)
        end
        m_df, e_df = _sd_zmul_sc(_sd_sc(convert(R, n))..., m_p1, e_p1)
        m_d, e_d = _sd_zmul_sc(m_df, e_df, _sd_sc(a.deriv)...)
        return _ScalarDual{R}(v, _sd_unsc(m_d, e_d))
    end
    if n < 0
        return inv(a)^unsigned(-n)
    end
    return _ScalarDual{R}(v, convert(R, n) * (a.val^(n - 1)) * a.deriv)
end
@inline function Base.:^(a::_ScalarDual{R}, b::_ScalarDual{R}) where {R <: Real}
    if iszero(b.deriv)
        if iszero(b.val)
            return one(_ScalarDual{R})
        elseif b.val == one(R)
            return a
        elseif b.val == convert(R, 2)
            return abs2(a)
        end
        p = a.val^b.val
        if iszero(a.deriv)
            return _ScalarDual{R}(p, zero(R))
        end
        if iszero(a.val)
            p0, fa, _, _, _, _ = _sd_pow_zero_limits(b.val)
            return _ScalarDual{R}(p0, _sd_zmul(fa, a.deriv))
        end
        if R <: AbstractFloat
            m_a0, e_a0 = _sd_sc(a.val)
            m_p1, e_p1 = _sd_pow_p1_sc(a.val, b.val, p, m_a0, e_a0)
            m_df, e_df = _sd_zmul_sc(_sd_sc(b.val)..., m_p1, e_p1)
            m_d, e_d = _sd_zmul_sc(m_df, e_df, _sd_sc(a.deriv)...)
            return _ScalarDual{R}(p, _sd_unsc(m_d, e_d))
        end
        return _ScalarDual{R}(p, b.val * (a.val^(b.val - one(R))) * a.deriv)
    end
    if iszero(a.val)
        p0, fa, fb, _, _, _ = _sd_pow_zero_limits(b.val)
        return _ScalarDual{R}(p0, _sd_zmul(fa, a.deriv) + _sd_zmul(fb, b.deriv))
    end
    p = a.val^b.val
    if R <: AbstractFloat
        m_a0, e_a0 = _sd_sc(a.val)
        m_p1, e_p1 = _sd_pow_p1_sc(a.val, b.val, p, m_a0, e_a0)
        m_p, e_p = (isfinite(p) && !iszero(p)) ? _sd_sc(p) :
                   _sd_zmul_sc(m_p1, e_p1, m_a0, e_a0)
        m_ta, e_ta = _sd_zmul_sc(
            _sd_zmul_sc(_sd_sc(b.val)..., m_p1, e_p1)..., _sd_sc(a.deriv)...)
        m_tb, e_tb = _sd_zmul_sc(
            m_p, e_p, _sd_zmul_sc(_sd_sc(b.deriv)..., _sd_sc(log(a.val))...)...)
        return _ScalarDual{R}(p, _sd_unsc(_sd_add_sc(m_ta, e_ta, m_tb, e_tb)...))
    end
    t_a = iszero(a.deriv) ? zero(R) : b.val * (a.val^(b.val - one(R))) * a.deriv
    t_b = p * b.deriv * log(a.val)
    return _ScalarDual{R}(p, t_a + t_b)
end
@inline function Base.muladd(
        a::_ScalarDual{R}, b::_ScalarDual{R}, c::_ScalarDual{R}) where {R <: Real}
    return _ScalarDual{R}(muladd(a.val, b.val, c.val), a.deriv * b.val + a.val * b.deriv +
                                                       c.deriv)
end
@inline function Base.fma(
        a::_ScalarDual{R}, b::_ScalarDual{R}, c::_ScalarDual{R}) where {R <: Real}
    if R <: AbstractFloat
        return _ScalarDual{R}(
            fma(a.val, b.val, c.val),
            _sd_fma_3_sc(a.deriv, b.val, a.val, b.deriv, c.deriv))
    end
    return _ScalarDual{R}(
        fma(a.val, b.val, c.val), a.deriv * b.val + a.val * b.deriv + c.deriv)
end

# 2-tangent hyperdual: val + d1 * e1 + d2 * e2 + d12 * e1 * e2 (e1^2 = e2^2 = 0)
struct _ScalarDual2{R <: Real} <: Number
    val::R
    d1::R
    d2::R
    d12::R
end

@inline _ScalarDual2{R}(x::_ScalarDual2{R}) where {R <: Real} = x
@inline function _ScalarDual2{R}(x::_ScalarDual2) where {R <: Real}
    return _ScalarDual2{R}(
        convert(R, x.val), convert(R, x.d1), convert(R, x.d2), convert(R, x.d12))
end
@inline function _ScalarDual2{R}(x::Real) where {R <: Real}
    z = zero(R)
    return _ScalarDual2{R}(convert(R, x), z, z, z)
end

function Base.promote_rule(::Type{_ScalarDual2{R}}, ::Type{S}) where {R <: Real, S <: Real}
    return _ScalarDual2{promote_type(R, S)}
end
function Base.promote_rule(
        ::Type{_ScalarDual2{R}}, ::Type{_ScalarDual2{S}}) where {R <: Real, S <: Real}
    return _ScalarDual2{promote_type(R, S)}
end

function Base.zero(::Type{_ScalarDual2{R}}) where {R <: Real}
    z = zero(R)
    return _ScalarDual2{R}(z, z, z, z)
end
Base.zero(a::_ScalarDual2{R}) where {R <: Real} = zero(_ScalarDual2{R})
function Base.one(::Type{_ScalarDual2{R}}) where {R <: Real}
    z = zero(R)
    return _ScalarDual2{R}(one(R), z, z, z)
end
Base.one(a::_ScalarDual2{R}) where {R <: Real} = one(_ScalarDual2{R})
function Base.float(a::_ScalarDual2)
    return _ScalarDual2(float(a.val), float(a.d1), float(a.d2), float(a.d12))
end
Base.real(a::_ScalarDual2) = a
Base.isfinite(a::_ScalarDual2) = isfinite(a.val)
Base.isnan(a::_ScalarDual2) = isnan(a.val)
Base.isinf(a::_ScalarDual2) = isinf(a.val)
Base.iszero(a::_ScalarDual2) = iszero(a.val)
Base.:(==)(a::_ScalarDual2, b::_ScalarDual2) = a.val == b.val
Base.hash(a::_ScalarDual2, h::UInt) = hash(a.val, h)
Base.:<(a::_ScalarDual2, b::_ScalarDual2) = a.val < b.val
Base.:<(a::_ScalarDual2, b::Real) = a.val < b
Base.:<(a::Real, b::_ScalarDual2) = a < b.val
Base.:<=(a::_ScalarDual2, b::_ScalarDual2) = a.val <= b.val
Base.:<=(a::_ScalarDual2, b::Real) = a.val <= b
Base.:<=(a::Real, b::_ScalarDual2) = a <= b.val
@inline function Base.min(
        a::_ScalarDual2{R}, b::_ScalarDual2{S}) where {R <: Real, S <: Real}
    P = promote_type(R, S)
    isnan(a.val) && return _ScalarDual2{P}(a)
    isnan(b.val) && return _ScalarDual2{P}(b)
    return a.val <= b.val ? _ScalarDual2{P}(a) : _ScalarDual2{P}(b)
end
@inline Base.min(a::_ScalarDual2, b::Real) = min(promote(a, b)...)
@inline Base.min(a::Real, b::_ScalarDual2) = min(promote(a, b)...)
@inline function Base.max(
        a::_ScalarDual2{R}, b::_ScalarDual2{S}) where {R <: Real, S <: Real}
    P = promote_type(R, S)
    isnan(a.val) && return _ScalarDual2{P}(a)
    isnan(b.val) && return _ScalarDual2{P}(b)
    return a.val >= b.val ? _ScalarDual2{P}(a) : _ScalarDual2{P}(b)
end
@inline Base.max(a::_ScalarDual2, b::Real) = max(promote(a, b)...)
@inline Base.max(a::Real, b::_ScalarDual2) = max(promote(a, b)...)

@inline function _hd2_chain(a::_ScalarDual2{R}, f::R, df::R, d2f::R) where {R <: Real}
    d1 = iszero(a.d1) ? zero(R) : df * a.d1
    d2 = iszero(a.d2) ? zero(R) : df * a.d2
    t1 = (iszero(a.d1) || iszero(a.d2)) ? zero(R) : d2f * a.d1 * a.d2
    t2 = iszero(a.d12) ? zero(R) : df * a.d12
    return _ScalarDual2{R}(f, d1, d2, t1 + t2)
end

@inline Base.:+(a::_ScalarDual2) = a
@inline Base.:-(a::_ScalarDual2{R}) where {R <: Real} = _ScalarDual2{R}(
    -a.val, -a.d1, -a.d2, -a.d12)
@inline function Base.:+(a::_ScalarDual2{R}, b::_ScalarDual2{R}) where {R <: Real}
    return _ScalarDual2{R}(a.val + b.val, a.d1 + b.d1, a.d2 + b.d2, a.d12 + b.d12)
end
@inline function Base.:-(a::_ScalarDual2{R}, b::_ScalarDual2{R}) where {R <: Real}
    return _ScalarDual2{R}(a.val - b.val, a.d1 - b.d1, a.d2 - b.d2, a.d12 - b.d12)
end
@inline function Base.:*(a::_ScalarDual2{R}, b::_ScalarDual2{R}) where {R <: Real}
    return _ScalarDual2{R}(
        a.val * b.val,
        a.d1 * b.val + a.val * b.d1,
        a.d2 * b.val + a.val * b.d2,
        a.d12 * b.val + a.d1 * b.d2 + a.d2 * b.d1 + a.val * b.d12
    )
end
function Base.inv(a::_ScalarDual2{R}) where {R <: Real}
    iv = inv(a.val)
    if iszero(a.d1) && iszero(a.d2) && iszero(a.d12)
        return _ScalarDual2{R}(iv)
    end
    if R <: AbstractFloat
        m_a0, e_a0 = _sd_sc(a.val)
        m_a1, e_a1 = _sd_sc(a.d1)
        m_a2, e_a2 = _sd_sc(a.d2)
        m_a12, e_a12 = _sd_sc(a.d12)
        m_a02, e_a02 = _sd_mul_sc(m_a0, e_a0, m_a0, e_a0)
        m_a03, e_a03 = _sd_mul_sc(m_a02, e_a02, m_a0, e_a0)
        m_d1, e_d1 = _sd_div_sc(-m_a1, e_a1, m_a02, e_a02)
        m_d2, e_d2 = _sd_div_sc(-m_a2, e_a2, m_a02, e_a02)
        m_p12, e_p12 = _sd_zmul_sc(m_a1, e_a1, m_a2, e_a2)
        m_2p12, e_2p12 = (iszero(m_p12) || !isfinite(m_p12)) ? (m_p12, 0) :
                         (m_p12, e_p12 + 1)
        m_a0a12, e_a0a12 = _sd_zmul_sc(m_a0, e_a0, m_a12, e_a12)
        m_num12, e_num12 = _sd_add_sc(m_2p12, e_2p12, -m_a0a12, e_a0a12)
        m_d12, e_d12 = _sd_div_sc(m_num12, e_num12, m_a03, e_a03)
        return _ScalarDual2{R}(
            iv, _sd_unsc(m_d1, e_d1), _sd_unsc(m_d2, e_d2), _sd_unsc(m_d12, e_d12))
    end
    r1 = iszero(a.d1) ? zero(R) : a.d1 / a.val
    r2 = iszero(a.d2) ? zero(R) : a.d2 / a.val
    r12 = iszero(a.d12) ? zero(R) : a.d12 / a.val
    d1 = iszero(r1) ? zero(R) : -r1 * iv
    d2 = iszero(r2) ? zero(R) : -r2 * iv
    t12 = (iszero(r1) || iszero(r2)) ? zero(R) : convert(R, 2) * (r1 * r2) * iv
    d12 = t12 - (iszero(r12) ? zero(R) : r12 * iv)
    return _ScalarDual2{R}(iv, d1, d2, d12)
end
function Base.:/(a::_ScalarDual2{R}, b::_ScalarDual2{R}) where {R <: Real}
    q0 = a.val / b.val
    if iszero(b.d1) && iszero(b.d2) && iszero(b.d12)
        return _ScalarDual2{R}(
            q0,
            iszero(a.d1) ? zero(R) : a.d1 / b.val,
            iszero(a.d2) ? zero(R) : a.d2 / b.val,
            iszero(a.d12) ? zero(R) : a.d12 / b.val)
    end
    if R <: AbstractFloat
        m_a0, e_a0 = _sd_sc(a.val)
        m_a1, e_a1 = _sd_sc(a.d1)
        m_a2, e_a2 = _sd_sc(a.d2)
        m_a12, e_a12 = _sd_sc(a.d12)
        m_b0, e_b0 = _sd_sc(b.val)
        m_b1, e_b1 = _sd_sc(b.d1)
        m_b2, e_b2 = _sd_sc(b.d2)
        m_b12, e_b12 = _sd_sc(b.d12)
        m_b02, e_b02 = _sd_mul_sc(m_b0, e_b0, m_b0, e_b0)
        m_b03, e_b03 = _sd_mul_sc(m_b02, e_b02, m_b0, e_b0)
        m_q1, e_q1 = _sd_div_sc(
            _sd_add_sc(_sd_zmul_sc(m_a1, e_a1, m_b0, e_b0)...,
                _sd_zmul_sc(-m_a0, e_a0, m_b1, e_b1)...)...,
            m_b02, e_b02)
        m_q2, e_q2 = _sd_div_sc(
            _sd_add_sc(_sd_zmul_sc(m_a2, e_a2, m_b0, e_b0)...,
                _sd_zmul_sc(-m_a0, e_a0, m_b2, e_b2)...)...,
            m_b02, e_b02)
        # 5-term q12 numerator over b0^3:
        # a12*b0^2 - a1*b0*b2 - a2*b0*b1 - a0*b0*b12 + 2*a0*b1*b2
        m_t1, e_t1 = _sd_zmul_sc(m_a12, e_a12, m_b02, e_b02)
        m_t2, e_t2 = _sd_zmul_sc(_sd_zmul_sc(-m_a1, e_a1, m_b0, e_b0)..., m_b2, e_b2)
        m_t3, e_t3 = _sd_zmul_sc(_sd_zmul_sc(-m_a2, e_a2, m_b0, e_b0)..., m_b1, e_b1)
        m_t4, e_t4 = _sd_zmul_sc(_sd_zmul_sc(-m_a0, e_a0, m_b0, e_b0)..., m_b12, e_b12)
        m_p5, e_p5 = _sd_zmul_sc(_sd_zmul_sc(m_a0, e_a0, m_b1, e_b1)..., m_b2, e_b2)
        m_t5, e_t5 = (iszero(m_p5) || !isfinite(m_p5)) ? (m_p5, 0) : (m_p5, e_p5 + 1)
        m_s12, e_s12 = _sd_add_sc(m_t1, e_t1, m_t2, e_t2)
        m_s34, e_s34 = _sd_add_sc(m_t3, e_t3, m_t4, e_t4)
        m_num12, e_num12 = _sd_add_sc(_sd_add_sc(m_s12, e_s12, m_s34, e_s34)..., m_t5, e_t5)
        m_q12, e_q12 = _sd_div_sc(m_num12, e_num12, m_b03, e_b03)
        return _ScalarDual2{R}(
            q0, _sd_unsc(m_q1, e_q1), _sd_unsc(m_q2, e_q2), _sd_unsc(m_q12, e_q12))
    end
    n1 = iszero(b.d1) ? a.d1 : a.d1 - q0 * b.d1
    q1 = iszero(n1) ? zero(R) : n1 / b.val
    n2 = iszero(b.d2) ? a.d2 : a.d2 - q0 * b.d2
    q2 = iszero(n2) ? zero(R) : n2 / b.val
    n12 = a.d12
    if !iszero(b.d2) && !iszero(q1)
        n12 -= q1 * b.d2
    end
    if !iszero(b.d1) && !iszero(q2)
        n12 -= q2 * b.d1
    end
    if !iszero(b.d12) && !iszero(q0)
        n12 -= q0 * b.d12
    end
    q12 = iszero(n12) ? zero(R) : n12 / b.val
    return _ScalarDual2{R}(q0, q1, q2, q12)
end
@inline function Base.abs2(a::_ScalarDual2{R}) where {R <: Real}
    v = a.val * a.val
    if iszero(a.d1) && iszero(a.d2) && iszero(a.d12)
        return _ScalarDual2{R}(v)
    end
    if R <: AbstractFloat
        d1 = iszero(a.d1) ? zero(R) : ldexp(a.val * a.d1, 1)
        d2 = iszero(a.d2) ? zero(R) : ldexp(a.val * a.d2, 1)
        t_12 = iszero(a.d12) ? zero(R) : ldexp(a.val * a.d12, 1)
        t_1_2 = (iszero(a.d1) || iszero(a.d2)) ? zero(R) : ldexp(a.d1 * a.d2, 1)
        return _ScalarDual2{R}(v, d1, d2, t_12 + t_1_2)
    end
    return a * a
end
@inline function Base.abs(a::_ScalarDual2{R}) where {R <: Real}
    if isnan(a.val)
        nan = a.val
        return _ScalarDual2{R}(nan, nan, nan, nan)
    elseif a.val > zero(R)
        return a
    elseif a.val < zero(R)
        return -a
    else
        return zero(_ScalarDual2{R})
    end
end
@inline function Base.sqrt(a::_ScalarDual2{R}) where {R <: Real}
    s = sqrt(a.val)
    if iszero(a.d1) && iszero(a.d2) && iszero(a.d12)
        return _ScalarDual2{R}(s)
    end
    if R <: AbstractFloat
        m_a0, e_a0 = _sd_sc(a.val)
        m_s, e_s = _sd_sc(s)
        m_2s, e_2s = (iszero(m_s) || !isfinite(m_s)) ? (m_s, 0) : (m_s, e_s + 1)
        m_a1, e_a1 = _sd_sc(a.d1)
        m_a2, e_a2 = _sd_sc(a.d2)
        m_a12, e_a12 = _sd_sc(a.d12)
        m_d1, e_d1 = _sd_div_sc(m_a1, e_a1, m_2s, e_2s)
        m_d2, e_d2 = _sd_div_sc(m_a2, e_a2, m_2s, e_2s)
        m_t2, e_t2 = _sd_div_sc(m_a12, e_a12, m_2s, e_2s)
        m_sa0, e_sa0 = _sd_mul_sc(m_s, e_s, m_a0, e_a0)
        m_4sa0, e_4sa0 = (iszero(m_sa0) || !isfinite(m_sa0)) ? (m_sa0, 0) :
                         (m_sa0, e_sa0 + 2)
        m_t1, e_t1 = _sd_div_sc(_sd_zmul_sc(-m_a1, e_a1, m_a2, e_a2)..., m_4sa0, e_4sa0)
        m_d12, e_d12 = _sd_add_sc(m_t1, e_t1, m_t2, e_t2)
        return _ScalarDual2{R}(
            s, _sd_unsc(m_d1, e_d1), _sd_unsc(m_d2, e_d2), _sd_unsc(m_d12, e_d12))
    end
    df = inv(s + s)
    d2f = -df / (a.val + a.val)
    return _hd2_chain(a, s, df, d2f)
end
@inline function Base.cbrt(a::_ScalarDual2{R}) where {R <: Real}
    c = cbrt(a.val)
    if iszero(a.d1) && iszero(a.d2) && iszero(a.d12)
        return _ScalarDual2{R}(c)
    end
    if R <: AbstractFloat
        m_a0, e_a0 = _sd_sc(a.val)
        m_c, e_c = _sd_sc(c)
        m_c2, e_c2 = _sd_mul_sc(m_c, e_c, m_c, e_c)
        m_3c2, e_3c2 = _sd_mul_sc(_sd_sc(convert(R, 3))..., m_c2, e_c2)
        m_9c2a0, e_9c2a0 = _sd_mul_sc(
            _sd_sc(convert(R, 9))..., _sd_mul_sc(m_c2, e_c2, m_a0, e_a0)...)
        m_a1, e_a1 = _sd_sc(a.d1)
        m_a2, e_a2 = _sd_sc(a.d2)
        m_a12, e_a12 = _sd_sc(a.d12)
        m_d1, e_d1 = _sd_div_sc(m_a1, e_a1, m_3c2, e_3c2)
        m_d2, e_d2 = _sd_div_sc(m_a2, e_a2, m_3c2, e_3c2)
        m_t2, e_t2 = _sd_div_sc(m_a12, e_a12, m_3c2, e_3c2)
        m_p12, e_p12 = _sd_zmul_sc(-m_a1, e_a1, m_a2, e_a2)
        m_2p12, e_2p12 = (iszero(m_p12) || !isfinite(m_p12)) ? (m_p12, 0) :
                         (m_p12, e_p12 + 1)
        m_t1, e_t1 = _sd_div_sc(m_2p12, e_2p12, m_9c2a0, e_9c2a0)
        m_d12, e_d12 = _sd_add_sc(m_t1, e_t1, m_t2, e_t2)
        return _ScalarDual2{R}(
            c, _sd_unsc(m_d1, e_d1), _sd_unsc(m_d2, e_d2), _sd_unsc(m_d12, e_d12))
    end
    df = inv(convert(R, 3) * c * c)
    d2f = -convert(R, 2) * df / (convert(R, 3) * a.val)
    return _hd2_chain(a, c, df, d2f)
end
function Base.hypot(a::_ScalarDual2{R}, b::_ScalarDual2{R}) where {R <: Real}
    if isinf(a.val) || isinf(b.val)
        if isinf(a.val) && isinf(b.val)
            inv_s2 = inv(sqrt(convert(R, 2)))
            ca = copysign(inv_s2, a.val)
            cb = copysign(inv_s2, b.val)
            d1 = (iszero(a.d1) ? zero(R) : ca * a.d1) +
                 (iszero(b.d1) ? zero(R) : cb * b.d1)
            d2 = (iszero(a.d2) ? zero(R) : ca * a.d2) +
                 (iszero(b.d2) ? zero(R) : cb * b.d2)
            d12 = (iszero(a.d12) ? zero(R) : ca * a.d12) +
                  (iszero(b.d12) ? zero(R) : cb * b.d12)
        elseif isinf(a.val)
            sa = copysign(one(R), a.val)
            d1 = iszero(a.d1) ? zero(R) : sa * a.d1
            d2 = iszero(a.d2) ? zero(R) : sa * a.d2
            d12 = iszero(a.d12) ? zero(R) : sa * a.d12
        else
            sb = copysign(one(R), b.val)
            d1 = iszero(b.d1) ? zero(R) : sb * b.d1
            d2 = iszero(b.d2) ? zero(R) : sb * b.d2
            d12 = iszero(b.d12) ? zero(R) : sb * b.d12
        end
        return _ScalarDual2{R}(convert(R, Inf), d1, d2, d12)
    end
    if isnan(a.val) || isnan(b.val)
        nan = isnan(a.val) ? a.val : b.val
        return _ScalarDual2{R}(nan, nan, nan, nan)
    end
    s = max(abs(a.val), abs(b.val))
    if iszero(s)
        return zero(_ScalarDual2{R})
    end
    va = a.val / s
    vb = b.val / s
    vn = hypot(va, vb)
    h = hypot(a.val, b.val)
    if R <: AbstractFloat
        m_h, e_h = _sd_mul_sc(_sd_sc(s)..., _sd_sc(vn)...)
        m_ca, e_ca = _sd_div_sc(_sd_sc(a.val)..., m_h, e_h)
        m_cb, e_cb = _sd_div_sc(_sd_sc(b.val)..., m_h, e_h)
        m_a1, e_a1 = _sd_sc(a.d1)
        m_b1, e_b1 = _sd_sc(b.d1)
        m_a2, e_a2 = _sd_sc(a.d2)
        m_b2, e_b2 = _sd_sc(b.d2)
        m_a12, e_a12 = _sd_sc(a.d12)
        m_b12, e_b12 = _sd_sc(b.d12)
        d1 = _sd_unsc(_sd_add_sc(
            _sd_zmul_sc(m_ca, e_ca, m_a1, e_a1)...,
            _sd_zmul_sc(m_cb, e_cb, m_b1, e_b1)...)...)
        d2 = _sd_unsc(_sd_add_sc(
            _sd_zmul_sc(m_ca, e_ca, m_a2, e_a2)...,
            _sd_zmul_sc(m_cb, e_cb, m_b2, e_b2)...)...)
        m_t1, e_t1 = _sd_add_sc(
            _sd_zmul_sc(m_cb, e_cb, m_a1, e_a1)...,
            _sd_zmul_sc(-m_ca, e_ca, m_b1, e_b1)...)
        m_t2, e_t2 = _sd_add_sc(
            _sd_zmul_sc(m_cb, e_cb, m_a2, e_a2)...,
            _sd_zmul_sc(-m_ca, e_ca, m_b2, e_b2)...)
        m_q12, e_q12 = _sd_div_sc(_sd_zmul_sc(m_t1, e_t1, m_t2, e_t2)..., m_h, e_h)
        m_lin12, e_lin12 = _sd_add_sc(
            _sd_zmul_sc(m_ca, e_ca, m_a12, e_a12)...,
            _sd_zmul_sc(m_cb, e_cb, m_b12, e_b12)...)
        d12 = _sd_unsc(_sd_add_sc(m_lin12, e_lin12, m_q12, e_q12)...)
        return _ScalarDual2{R}(h, d1, d2, d12)
    end
    ca = va / vn
    cb = vb / vn
    d1 = ca * a.d1 + cb * b.d1
    d2 = ca * a.d2 + cb * b.d2
    t1 = cb * a.d1 - ca * b.d1
    t2 = cb * a.d2 - ca * b.d2
    q12 = (iszero(t1) || iszero(t2)) ? zero(R) : (t1 / h) * t2
    d12 = ca * a.d12 + cb * b.d12 + q12
    return _ScalarDual2{R}(h, d1, d2, d12)
end
@inline Base.hypot(a::_ScalarDual2, b::_ScalarDual2) = hypot(promote(a, b)...)
@inline Base.hypot(a::_ScalarDual2, b::Real) = hypot(promote(a, b)...)
@inline Base.hypot(a::Real, b::_ScalarDual2) = hypot(promote(a, b)...)
@inline function Base.exp(a::_ScalarDual2{R}) where {R <: Real}
    e = exp(a.val)
    return _hd2_chain(a, e, e, e)
end
@inline function Base.expm1(a::_ScalarDual2{R}) where {R <: Real}
    e = exp(a.val)
    return _hd2_chain(a, expm1(a.val), e, e)
end
@inline function _sd2_log_shifted(
        v::R, u::R, a1::R, a2::R, a12::R) where {R <: Real}
    if iszero(a1) && iszero(a2) && iszero(a12)
        return _ScalarDual2{R}(v)
    end
    if R <: AbstractFloat
        m_u, e_u = _sd_sc(u)
        m_r1, e_r1 = _sd_div_sc(_sd_sc(a1)..., m_u, e_u)
        m_r2, e_r2 = _sd_div_sc(_sd_sc(a2)..., m_u, e_u)
        m_r12, e_r12 = _sd_div_sc(_sd_sc(a12)..., m_u, e_u)
        m_p12, e_p12 = _sd_zmul_sc(m_r1, e_r1, m_r2, e_r2)
        m_d12, e_d12 = _sd_add_sc(m_r12, e_r12, -m_p12, e_p12)
        return _ScalarDual2{R}(
            v, _sd_unsc(m_r1, e_r1), _sd_unsc(m_r2, e_r2), _sd_unsc(m_d12, e_d12))
    end
    r1 = iszero(a1) ? zero(R) : a1 / u
    r2 = iszero(a2) ? zero(R) : a2 / u
    r12 = iszero(a12) ? zero(R) : a12 / u
    d12 = r12 - _sd_zmul(r1, r2)
    return _ScalarDual2{R}(v, r1, r2, d12)
end
@inline function Base.log(a::_ScalarDual2{R}) where {R <: Real}
    return _sd2_log_shifted(log(a.val), a.val, a.d1, a.d2, a.d12)
end
@inline function Base.log1p(a::_ScalarDual2{R}) where {R <: Real}
    return _sd2_log_shifted(log1p(a.val), one(R) + a.val, a.d1, a.d2, a.d12)
end
@inline function Base.sin(a::_ScalarDual2{R}) where {R <: Real}
    s, c = sincos(a.val)
    return _hd2_chain(a, s, c, -s)
end
@inline function Base.cos(a::_ScalarDual2{R}) where {R <: Real}
    s, c = sincos(a.val)
    return _hd2_chain(a, c, -s, -c)
end
@inline function Base.tan(a::_ScalarDual2{R}) where {R <: Real}
    t = tan(a.val)
    sec2 = one(R) + t * t
    return _hd2_chain(a, t, sec2, convert(R, 2) * t * sec2)
end
@inline function Base.sinh(a::_ScalarDual2{R}) where {R <: Real}
    sh = sinh(a.val)
    ch = cosh(a.val)
    return _hd2_chain(a, sh, ch, sh)
end
@inline function Base.cosh(a::_ScalarDual2{R}) where {R <: Real}
    sh = sinh(a.val)
    ch = cosh(a.val)
    return _hd2_chain(a, ch, sh, ch)
end
@inline function Base.tanh(a::_ScalarDual2{R}) where {R <: Real}
    t = tanh(a.val)
    sech2 = one(R) - t * t
    return _hd2_chain(a, t, sech2, -convert(R, 2) * t * sech2)
end
function Base.:^(a::_ScalarDual2{R}, n::Integer) where {R <: Real}
    if n == 0
        return one(_ScalarDual2{R})
    elseif n == 1
        return a
    elseif n == 2
        return abs2(a)
    elseif n == -1
        return inv(a)
    end
    v = a.val^n
    if iszero(a.d1) && iszero(a.d2) && iszero(a.d12)
        return _ScalarDual2{R}(v)
    end
    if n > 0 && iszero(a.val)
        return zero(_ScalarDual2{R})
    end
    if R <: AbstractFloat
        m_a, e_a = _sd_sc(a.val)
        if n < 0
            k = unsigned(-n)
            m_inv, e_inv = _sd_div_sc(_sd_sc(one(R))..., m_a, e_a)
            m_pn, e_pn = _sd_pow_int_sc(m_inv, e_inv, k)
            m_p1_128, e_p1_128 = _sd_mul_sc_128(m_pn, Int128(e_pn), m_inv, Int128(e_inv))
            m_p2_128, e_p2_128 = _sd_mul_sc_128(m_p1_128, e_p1_128, m_inv, Int128(e_inv))
            m_p1, e_p1 = m_p1_128, Int(e_p1_128)
            m_p2, e_p2 = m_p2_128, Int(e_p2_128)
        else
            k = unsigned(n) - oftype(unsigned(n), 2)
            m_p2, e_p2 = _sd_pow_int_sc(m_a, e_a, k)
            m_p1_128, e_p1_128 = _sd_mul_sc_128(m_p2, Int128(e_p2), m_a, Int128(e_a))
            m_p1, e_p1 = m_p1_128, Int(e_p1_128)
        end
        nR = convert(R, n)
        m_n, e_n = _sd_sc(nR)
        m_nm1, e_nm1 = _sd_sc(nR - one(R))
        m_nn1, e_nn1 = _sd_mul_sc(m_n, e_n, m_nm1, e_nm1)
        m_df, e_df = _sd_zmul_sc(m_n, e_n, m_p1, e_p1)
        m_d2f, e_d2f = _sd_zmul_sc(m_nn1, e_nn1, m_p2, e_p2)
        m_a1, e_a1 = _sd_sc(a.d1)
        m_a2, e_a2 = _sd_sc(a.d2)
        m_a12, e_a12 = _sd_sc(a.d12)
        d1 = _sd_unsc(_sd_zmul_sc(m_df, e_df, m_a1, e_a1)...)
        d2 = _sd_unsc(_sd_zmul_sc(m_df, e_df, m_a2, e_a2)...)
        m_t1, e_t1 = _sd_zmul_sc(m_d2f, e_d2f, _sd_zmul_sc(m_a1, e_a1, m_a2, e_a2)...)
        m_t2, e_t2 = _sd_zmul_sc(m_df, e_df, m_a12, e_a12)
        d12 = _sd_unsc(_sd_add_sc(m_t1, e_t1, m_t2, e_t2)...)
        return _ScalarDual2{R}(v, d1, d2, d12)
    end
    if n < 0
        return inv(a)^unsigned(-n)
    end
    nR = convert(R, n)
    df = nR * (a.val^(n - 1))
    d2f = nR * (nR - one(R)) * (a.val^(n - 2))
    return _hd2_chain(a, v, df, d2f)
end
function Base.:^(a::_ScalarDual2{R}, b::_ScalarDual2{R}) where {R <: Real}
    if iszero(b.d1) && iszero(b.d2) && iszero(b.d12)
        if iszero(b.val)
            return one(_ScalarDual2{R})
        elseif b.val == one(R)
            return a
        elseif b.val == convert(R, 2)
            return abs2(a)
        end
        p = a.val^b.val
        if iszero(a.d1) && iszero(a.d2) && iszero(a.d12)
            return _ScalarDual2{R}(p)
        end
        if iszero(a.val)
            p0, fa, _, faa, _, _ = _sd_pow_zero_limits(b.val)
            d1 = _sd_zmul(fa, a.d1)
            d2 = _sd_zmul(fa, a.d2)
            t1 = if R <: AbstractFloat
                m_a1a2, e_a1a2 = _sd_zmul_sc(_sd_sc(a.d1)..., _sd_sc(a.d2)...)
                _sd_unsc(_sd_zmul_sc(_sd_sc(faa)..., m_a1a2, e_a1a2)...)
            else
                (iszero(a.d1) || iszero(a.d2)) ? zero(R) : _sd_zmul(faa, a.d1 * a.d2)
            end
            t2 = _sd_zmul(fa, a.d12)
            return _ScalarDual2{R}(p0, d1, d2, t1 + t2)
        end
        if R <: AbstractFloat
            m_a0, e_a0 = _sd_sc(a.val)
            m_p1, e_p1 = _sd_pow_p1_sc(a.val, b.val, p, m_a0, e_a0)
            m_df, e_df = _sd_zmul_sc(_sd_sc(b.val)..., m_p1, e_p1)
            m_a1, e_a1 = _sd_sc(a.d1)
            m_a2, e_a2 = _sd_sc(a.d2)
            m_a12, e_a12 = _sd_sc(a.d12)
            d1 = _sd_unsc(_sd_zmul_sc(m_df, e_df, m_a1, e_a1)...)
            d2 = _sd_unsc(_sd_zmul_sc(m_df, e_df, m_a2, e_a2)...)
            m_a1a2, e_a1a2 = _sd_zmul_sc(m_a1, e_a1, m_a2, e_a2)
            m_t1, e_t1 = if iszero(m_a1a2)
                (m_a1a2, 0)
            else
                m_p2, e_p2 = isfinite(a.val) ? _sd_div_sc(m_p1, e_p1, m_a0, e_a0) :
                             _sd_sc(a.val^(b.val - convert(R, 2)))
                m_d2f, e_d2f = _sd_zmul_sc(
                    _sd_zmul_sc(_sd_sc(b.val)..., _sd_sc(b.val - one(R))...)...,
                    m_p2, e_p2)
                _sd_zmul_sc(m_d2f, e_d2f, m_a1a2, e_a1a2)
            end
            m_t2, e_t2 = _sd_zmul_sc(m_df, e_df, m_a12, e_a12)
            d12 = _sd_unsc(_sd_add_sc(m_t1, e_t1, m_t2, e_t2)...)
            return _ScalarDual2{R}(p, d1, d2, d12)
        end
        df = b.val * (a.val^(b.val - one(R)))
        d2f = b.val * (b.val - one(R)) * (a.val^(b.val - convert(R, 2)))
        return _hd2_chain(a, p, df, d2f)
    end
    if iszero(a.val)
        p0, fa, fb, faa, fab, fbb = _sd_pow_zero_limits(b.val)
        d1 = _sd_zmul(fa, a.d1) + _sd_zmul(fb, b.d1)
        d2 = _sd_zmul(fa, a.d2) + _sd_zmul(fb, b.d2)
        if R <: AbstractFloat
            m_a1, e_a1 = _sd_sc(a.d1)
            m_a2, e_a2 = _sd_sc(a.d2)
            m_b1, e_b1 = _sd_sc(b.d1)
            m_b2, e_b2 = _sd_sc(b.d2)
            m_a1a2, e_a1a2 = _sd_zmul_sc(m_a1, e_a1, m_a2, e_a2)
            m_b1b2, e_b1b2 = _sd_zmul_sc(m_b1, e_b1, m_b2, e_b2)
            m_ab_sum, e_ab_sum = _sd_add_sc(
                _sd_zmul_sc(m_a1, e_a1, m_b2, e_b2)...,
                _sd_zmul_sc(m_a2, e_a2, m_b1, e_b1)...)
            t_aa = _sd_unsc(_sd_zmul_sc(_sd_sc(faa)..., m_a1a2, e_a1a2)...)
            t_ab = _sd_unsc(_sd_zmul_sc(_sd_sc(fab)..., m_ab_sum, e_ab_sum)...)
            t_bb = _sd_unsc(_sd_zmul_sc(_sd_sc(fbb)..., m_b1b2, e_b1b2)...)
        else
            a1b2_a2b1 = (iszero(a.d1) || iszero(b.d2) ? zero(R) : a.d1 * b.d2) +
                        (iszero(a.d2) || iszero(b.d1) ? zero(R) : a.d2 * b.d1)
            t_aa = (iszero(a.d1) || iszero(a.d2)) ? zero(R) : _sd_zmul(faa, a.d1 * a.d2)
            t_ab = _sd_zmul(fab, a1b2_a2b1)
            t_bb = (iszero(b.d1) || iszero(b.d2)) ? zero(R) : _sd_zmul(fbb, b.d1 * b.d2)
        end
        d12 = _sd_zmul(fa, a.d12) + _sd_zmul(fb, b.d12) + t_aa + t_ab + t_bb
        return _ScalarDual2{R}(p0, d1, d2, d12)
    end
    if R <: AbstractFloat
        p = a.val^b.val
        m_a0, e_a0 = _sd_sc(a.val)
        m_p1, e_p1 = _sd_pow_p1_sc(a.val, b.val, p, m_a0, e_a0)
        m_p, e_p = (isfinite(p) && !iszero(p)) ? _sd_sc(p) :
                   _sd_zmul_sc(m_p1, e_p1, m_a0, e_a0)
        la = log(a.val)
        m_la, e_la = _sd_sc(la)
        m_fa, e_fa = _sd_zmul_sc(_sd_sc(b.val)..., m_p1, e_p1)
        m_fb, e_fb = _sd_zmul_sc(m_p, e_p, m_la, e_la)
        m_a1, e_a1 = _sd_sc(a.d1)
        m_a2, e_a2 = _sd_sc(a.d2)
        m_a12, e_a12 = _sd_sc(a.d12)
        m_b1, e_b1 = _sd_sc(b.d1)
        m_b2, e_b2 = _sd_sc(b.d2)
        m_b12, e_b12 = _sd_sc(b.d12)
        d1 = _sd_unsc(_sd_add_sc(
            _sd_zmul_sc(m_fa, e_fa, m_a1, e_a1)...,
            _sd_zmul_sc(m_fb, e_fb, m_b1, e_b1)...)...)
        d2 = _sd_unsc(_sd_add_sc(
            _sd_zmul_sc(m_fa, e_fa, m_a2, e_a2)...,
            _sd_zmul_sc(m_fb, e_fb, m_b2, e_b2)...)...)
        m_lin, e_lin = _sd_add_sc(
            _sd_zmul_sc(m_fa, e_fa, m_a12, e_a12)...,
            _sd_zmul_sc(m_fb, e_fb, m_b12, e_b12)...)
        m_a1a2, e_a1a2 = _sd_zmul_sc(m_a1, e_a1, m_a2, e_a2)
        m_aa, e_aa = if iszero(m_a1a2)
            (m_a1a2, 0)
        else
            m_p2, e_p2 = isfinite(a.val) ? _sd_div_sc(m_p1, e_p1, m_a0, e_a0) :
                         _sd_sc(a.val^(b.val - convert(R, 2)))
            m_faa, e_faa = _sd_zmul_sc(
                _sd_zmul_sc(_sd_sc(b.val)..., _sd_sc(b.val - one(R))...)...,
                m_p2, e_p2)
            _sd_zmul_sc(m_faa, e_faa, m_a1a2, e_a1a2)
        end
        m_cross, e_cross = _sd_add_sc(
            _sd_zmul_sc(m_a1, e_a1, m_b2, e_b2)...,
            _sd_zmul_sc(m_a2, e_a2, m_b1, e_b1)...)
        m_1bla, e_1bla = _sd_add_sc(
            _sd_sc(one(R))..., _sd_zmul_sc(_sd_sc(b.val)..., m_la, e_la)...)
        m_ab, e_ab = _sd_zmul_sc(
            _sd_zmul_sc(m_p1, e_p1, m_1bla, e_1bla)..., m_cross, e_cross)
        m_b1b2, e_b1b2 = _sd_zmul_sc(m_b1, e_b1, m_b2, e_b2)
        m_bb, e_bb = _sd_zmul_sc(_sd_zmul_sc(m_fb, e_fb, m_la, e_la)..., m_b1b2, e_b1b2)
        m_d12, e_d12 = _sd_add_sc(
            _sd_add_sc(m_lin, e_lin, m_aa, e_aa)...,
            _sd_add_sc(m_ab, e_ab, m_bb, e_bb)...)
        return _ScalarDual2{R}(p, d1, d2, _sd_unsc(m_d12, e_d12))
    end
    return exp(b * log(a))
end
@inline function Base.muladd(
        a::_ScalarDual2{R}, b::_ScalarDual2{R}, c::_ScalarDual2{R}) where {R <: Real}
    return _ScalarDual2{R}(
        muladd(a.val, b.val, c.val),
        a.d1 * b.val + a.val * b.d1 + c.d1,
        a.d2 * b.val + a.val * b.d2 + c.d2,
        a.d12 * b.val + a.d1 * b.d2 + a.d2 * b.d1 + a.val * b.d12 + c.d12
    )
end
@inline function Base.fma(
        a::_ScalarDual2{R}, b::_ScalarDual2{R}, c::_ScalarDual2{R}) where {R <: Real}
    if R <: AbstractFloat
        return _ScalarDual2{R}(
            fma(a.val, b.val, c.val),
            _sd_fma_3_sc(a.d1, b.val, a.val, b.d1, c.d1),
            _sd_fma_3_sc(a.d2, b.val, a.val, b.d2, c.d2),
            _sd_fma_5_sc(a.d12, b.val, a.d1, b.d2, a.d2, b.d1, a.val, b.d12, c.d12)
        )
    end
    return _ScalarDual2{R}(
        fma(a.val, b.val, c.val),
        a.d1 * b.val + a.val * b.d1 + c.d1,
        a.d2 * b.val + a.val * b.d2 + c.d2,
        a.d12 * b.val + a.d1 * b.d2 + a.d2 * b.d1 + a.val * b.d12 + c.d12
    )
end

# ---------------------------------------------------------------------------
# Shared coefficient validation helpers
# ---------------------------------------------------------------------------

function _validate_relax_pos_real(
        owner::String, name::String, @nospecialize(val), ::Type{T}
) where {T <: AbstractFloat}
    if !(val isa Real) || val isa Bool || !isfinite(val) || val <= 0
        throw(ArgumentError(
            "$owner: $name must be a finite positive Real (not Bool), got $(repr(val))"))
    end
    val_f = val isa AbstractFloat ? val : float(val)
    if !(val_f isa AbstractFloat)
        throw(ArgumentError(
            "$owner: float($name) must be an AbstractFloat, got $(typeof(val_f)) for $name = $(repr(val))"))
    end
    val_T = convert(T, val)
    isfinite(val_T) || throw(ArgumentError(
        "$owner: $name overflows in $T for $name = $(repr(val))"))
    if iszero(val_T)
        throw(ArgumentError(
            "$owner: $name underflows to zero in $T for $name = $(repr(val))"))
    end
    return val_T
end

function _is_callable_nonscalar(@nospecialize(f))
    if f === nothing || f === missing || f isa Number || f isa AbstractString ||
       f isa Symbol || f isa AbstractArray || f isa Tuple || f isa NamedTuple
        return false
    end
    return !isempty(methods(f))
end

@inline function _mt_midpoint!(mid, prev, next, half::R) where {R}
    @inbounds for idx in eachindex(mid, prev, next)
        mid[idx] = half * prev[idx] + half * next[idx]
    end
    return nothing
end

@inline function _mt_midpoint_pair!(
        vp_mid, phi_mid, vp_prev, vp_next, p_prev, p_next, half::R) where {R}
    @inbounds for idx in eachindex(vp_mid, vp_prev, vp_next, p_prev, p_next)
        vp_mid[idx] = half * vp_prev[idx] + half * vp_next[idx]
        phi_mid[idx] = half * p_prev[idx] + half * p_next[idx]
    end
    return nothing
end

# ---------------------------------------------------------------------------
# 1. MetriplecticDoubleBracket (Local Casimir-preserving relaxation)
# ---------------------------------------------------------------------------

@doc raw"""
    MetriplecticDoubleBracket(alpha)
    MetriplecticDoubleBracket{T}(alpha)

Local metriplectic double-bracket dissipation operator for [`MetriplecticMHDPotential`](@ref)
parameterized by a nonnegative scalar ``\alpha \ge 0`` or a spatially varying callable
``\alpha(R, Z) \ge 0`` (including wall-vanishing profiles ``\alpha|_{\partial\Omega} = 0``).

Implements the symmetric positive-semidefinite bracket with vorticity advection operator
``\mathcal{Q}(\Psi) = \{\varpi, \Psi\}``,

```math
(F, G)_{\mathrm{MDB}} = \int_\Omega T\,\alpha\left(\{\varpi, F_\varpi\} - \frac{F_{\tilde{s}}}{T}\{\varpi, \Phi\}\right)\left(\{\varpi, G_\varpi\} - \frac{G_{\tilde{s}}}{T}\{\varpi, \Phi\}\right) d\mu,
```

conserving total energy ``H_h``, total mass ``M_h``, pure-mass Casimirs, and discrete
enstrophy ``\frac{1}{2}\int_\Omega \varpi_h^2\,d\mu`` identically while producing nonnegative
entropy ``\Delta S_h \ge 0`` under both semi-discrete evolution and
[`DiscreteGradient`](@ref). In the continuum, wall-vanishing ``\alpha|_{\partial\Omega} = 0``
removes the boundary vorticity flux so all vorticity functionals ``\int_\Omega g(\varpi)\,d\mu``
are preserved; in the discrete homogeneous Dirichlet space ``V^0_0``, general vorticity
functionals (such as ``\int_\Omega \varpi_h\,d\mu``, whose discrete rate is
``\iota_{\mathrm{dir}}^\top M_{\mathrm{dir},\mu}^{-1} r_\varpi`` because ``1 \notin V^0_0``)
incur homogeneous-Dirichlet projection error; because the operator samples ``\alpha(R, Z)``
only at interior Gauss–Legendre quadrature nodes, vanishing strictly on ``\partial\Omega``
alone does not guarantee error reduction, whereas smooth profiles decaying toward zero near
``\partial\Omega`` across the boundary elements (for example, ``\sin^2`` wall-vanishing
profiles) reduce this projection error relative to constant ``\alpha > 0``. The bracket
vanishes cleanly at equilibrium
``\{\varpi, \Phi\} = 0`` without ``0 / 0``, and short-circuits bit-for-bit to ideal dynamics
when ``\alpha = 0``.
"""
struct MetriplecticDoubleBracket{A} <: AbstractMetriplecticDissipation
    alpha::A
    function MetriplecticDoubleBracket{T}(alpha) where {T <: AbstractFloat}
        isconcretetype(T) || throw(ArgumentError(
            "MetriplecticDoubleBracket: type parameter T must be a concrete AbstractFloat type, got $T"))
        alpha_T = _validate_toroidal_diss_coeff("MetriplecticDoubleBracket", "alpha", alpha, T)
        return new{T}(alpha_T)
    end
    function MetriplecticDoubleBracket(alpha)
        if alpha isa Real
            if alpha isa Bool || !isfinite(alpha) || alpha < 0
                throw(ArgumentError(
                    "MetriplecticDoubleBracket: alpha must be a finite Real >= 0 (not Bool) or callable alpha(R, Z), got $(repr(alpha))"))
            end
            alpha_f = alpha isa AbstractFloat ? alpha : float(alpha)
            if !(alpha_f isa AbstractFloat)
                throw(ArgumentError(
                    "MetriplecticDoubleBracket: float(alpha) must be an AbstractFloat, got $(typeof(alpha_f))"))
            end
            alpha_f = iszero(alpha_f) ? zero(alpha_f) : alpha_f
            return new{typeof(alpha_f)}(alpha_f)
        elseif _is_callable_nonscalar(alpha)
            if !(applicable(alpha, 1.0, 0.0) || applicable(alpha, 1.0f0, 0.0f0))
                throw(ArgumentError(
                    "MetriplecticDoubleBracket: callable alpha must accept (R, Z) coordinates, got $(typeof(alpha))"))
            end
            return new{typeof(alpha)}(alpha)
        else
            throw(ArgumentError(
                "MetriplecticDoubleBracket: alpha must be a finite Real >= 0 (not Bool) or callable alpha(R, Z), got $(repr(alpha))"))
        end
    end
end

Base.eltype(::MetriplecticDoubleBracket{T}) where {T <: AbstractFloat} = T
Base.eltype(::Type{<:MetriplecticDoubleBracket{T}}) where {T <: AbstractFloat} = T
Base.:(==)(a::MetriplecticDoubleBracket, b::MetriplecticDoubleBracket) = a.alpha == b.alpha
function Base.hash(a::MetriplecticDoubleBracket, h::UInt)
    hash(a.alpha, hash(:MetriplecticDoubleBracket, h))
end

@inline _has_active_metriplectic_dissipation(d::MetriplecticDoubleBracket{<:AbstractFloat}) = !iszero(d.alpha)
@inline _has_active_metriplectic_dissipation(::MetriplecticDoubleBracket) = true

function _adapt_metriplectic_dissipation(
        d::MetriplecticDoubleBracket{<:AbstractFloat}, ::Type{T}, pR::Int, pZ::Int
) where {T <: AbstractFloat}
    alpha_T = _validate_toroidal_diss_coeff("MetriplecticDoubleBracket", "alpha", d.alpha, T)
    return MetriplecticDoubleBracket{T}(alpha_T)
end

function _adapt_metriplectic_dissipation(
        d::MetriplecticDoubleBracket, ::Type{T}, pR::Int, pZ::Int
) where {T <: AbstractFloat}
    return d
end

struct _MDBScratch{R}
    tmp_qR_d::Matrix{R}
    tmp_qR_f::Matrix{R}
    vp_mid::Matrix{R}
    phi_mid::Matrix{R}
    vp_R::Matrix{R}
    vp_Z::Matrix{R}
    phi_R::Matrix{R}
    phi_Z::Matrix{R}
    dvp_R::Matrix{R}
    dvp_Z::Matrix{R}
    dphi_R::Matrix{R}
    dphi_Z::Matrix{R}
    T_q::Matrix{R}
    dT_q::Matrix{R}
    G10::Matrix{R}
    G01::Matrix{R}
    G_st::Matrix{R}
end

function _MDBScratch(
        ::Type{R}, nR_d::Int, nZ_d::Int, nZ_f::Int, Q_R::Int, Q_Z::Int
) where {R}
    return _MDBScratch{R}(
        Matrix{R}(undef, Q_R, nZ_d),
        Matrix{R}(undef, Q_R, nZ_f),
        Matrix{R}(undef, nR_d, nZ_d),
        Matrix{R}(undef, nR_d, nZ_d),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z)
    )
end

struct _MDBWorkspace{T <: AbstractFloat}
    active::Bool
    alpha_q::Matrix{T}
    scratch::_MDBScratch{T}
end

@inline function _get_mdb_scratch(
        dw::_MDBWorkspace{T}, fs_f::FieldSpace, fs_d::FieldSpace, ::Type{R}
) where {T, R}
    if R === T
        return dw.scratch
    else
        nR_d, nZ_d = size(fs_d)
        _, nZ_f = size(fs_f)
        Q_R, Q_Z = size(dw.alpha_q)
        return _MDBScratch(R, nR_d, nZ_d, nZ_f, Q_R, Q_Z)
    end
end

function _eval_mdb_alpha_grid!(
        alpha_q::Matrix{T}, alpha::F, R_q::Vector{T}, Z_q::Vector{T}
) where {T <: AbstractFloat, F}
    if alpha isa AbstractFloat
        fill!(alpha_q, convert(T, alpha))
        return !iszero(alpha)
    end
    r0 = first(R_q)
    z0 = first(Z_q)
    if !applicable(alpha, r0, z0)
        throw(ArgumentError(
            "MetriplecticDoubleBracket: callable alpha must accept (R, Z) coordinates, got $(typeof(alpha))"))
    end
    any_pos = false
    for j in eachindex(Z_q), i in eachindex(R_q)

        val = alpha(R_q[i], Z_q[j])
        if !(val isa Real) || val isa Bool || !isfinite(val) || val < 0
            throw(ArgumentError(
                "MetriplecticDoubleBracket: alpha(R, Z) must return a finite Real >= 0 (not Bool) at every quadrature node, " *
                "got $(repr(val)) at (R, Z) = ($(R_q[i]), $(Z_q[j]))"))
        end
        v_T = convert(T, val)
        if !isfinite(v_T) || v_T < zero(T)
            throw(ArgumentError(
                "MetriplecticDoubleBracket: alpha(R, Z) overflows or is invalid in $T, " *
                "got $(repr(val)) at (R, Z) = ($(R_q[i]), $(Z_q[j]))"))
        end
        v_T = iszero(v_T) ? zero(T) : v_T
        alpha_q[i, j] = v_T
        any_pos |= !iszero(v_T)
    end
    return any_pos
end

function _build_metriplectic_workspace(d::MetriplecticDoubleBracket, model_data)
    fs_d = model_data.fs_dir
    fs_f = model_data.fs_m
    R_q = model_data.R_q
    Z_q = model_data.Z_q
    T = eltype(R_q)
    Q_R, Q_Z = length(R_q), length(Z_q)
    nR_d, nZ_d = size(fs_d)
    _, nZ_f = size(fs_f)

    alpha_q = Matrix{T}(undef, Q_R, Q_Z)
    active = _eval_mdb_alpha_grid!(alpha_q, d.alpha, R_q, Z_q)
    scratch = _MDBScratch(T, nR_d, nZ_d, nZ_f, Q_R, Q_Z)
    return _MDBWorkspace{T}(active, alpha_q, scratch)
end

@noinline function _eval_mdb_tendency!(
        out_stilde, out_varpi, fs_f::FieldSpace{T}, fs_d::FieldSpace{T}, R_q::Vector{T},
        dw::_MDBWorkspace{T}, vp_mat, phi_mat, T_hat, scale_R::R, sc::_MDBScratch{R}
) where {T, R}
    LinearAlgebra.mul!(sc.tmp_qR_d, fs_d.X1T, vp_mat)
    LinearAlgebra.mul!(sc.vp_R, sc.tmp_qR_d, fs_d.Y0)
    LinearAlgebra.mul!(sc.tmp_qR_d, fs_d.X0T, vp_mat)
    LinearAlgebra.mul!(sc.vp_Z, sc.tmp_qR_d, fs_d.Y1)

    LinearAlgebra.mul!(sc.tmp_qR_d, fs_d.X1T, phi_mat)
    LinearAlgebra.mul!(sc.phi_R, sc.tmp_qR_d, fs_d.Y0)
    LinearAlgebra.mul!(sc.tmp_qR_d, fs_d.X0T, phi_mat)
    LinearAlgebra.mul!(sc.phi_Z, sc.tmp_qR_d, fs_d.Y1)

    LinearAlgebra.mul!(sc.tmp_qR_f, fs_f.X0T, T_hat)
    LinearAlgebra.mul!(sc.T_q, sc.tmp_qR_f, fs_f.Y0)

    W_u = fs_f.W_unweighted
    W_w = fs_f.W_weighted
    alpha_q = dw.alpha_q
    vp_R, vp_Z = sc.vp_R, sc.vp_Z
    phi_R, phi_Z = sc.phi_R, sc.phi_Z
    T_q = sc.T_q
    G10, G01, G_st = sc.G10, sc.G01, sc.G_st

    Q_R, Q_Z = size(T_q)
    @inbounds for j in 1:Q_Z, i in 1:Q_R

        r = convert(R, R_q[i])
        al = convert(R, alpha_q[i, j])
        vR = vp_R[i, j]
        vZ = vp_Z[i, j]
        Q = r * (vR * phi_Z[i, j] - vZ * phi_R[i, j])
        c_u = convert(R, W_u[i, j]) * al * Q
        G10[i, j] = c_u * vZ
        G01[i, j] = -c_u * vR
        q_over_T = Q / T_q[i, j]
        G_st[i, j] = convert(R, W_w[i, j]) * al * (Q * q_over_T)
    end

    # Vorticity tendency: scale_R * (X1 * (G10 * Y0T) + X0 * (G01 * Y1T))
    LinearAlgebra.mul!(sc.tmp_qR_d, G10, fs_d.Y0T)
    LinearAlgebra.mul!(out_varpi, fs_d.X1, sc.tmp_qR_d, scale_R, one(R))
    LinearAlgebra.mul!(sc.tmp_qR_d, G01, fs_d.Y1T)
    LinearAlgebra.mul!(out_varpi, fs_d.X0, sc.tmp_qR_d, scale_R, one(R))

    # Entropy thermal counterterm: scale_R * (X0_f * (G_st * Y0T_f))
    LinearAlgebra.mul!(sc.tmp_qR_f, G_st, fs_f.Y0T)
    LinearAlgebra.mul!(out_stilde, fs_f.X0, sc.tmp_qR_f, scale_R, one(R))
    return nothing
end

@noinline function _eval_mdb_jvp!(
        out_stilde, out_varpi, fs_f::FieldSpace{T}, fs_d::FieldSpace{T}, R_q::Vector{T},
        dw::_MDBWorkspace{T}, vp_mat, phi_mat, T_hat,
        dvp_mat, dphi_mat, dT_hat,
        vp_scale::R, scale_R::R, sc::_MDBScratch{R}
) where {T, R}
    LinearAlgebra.mul!(sc.tmp_qR_d, fs_d.X1T, vp_mat)
    LinearAlgebra.mul!(sc.vp_R, sc.tmp_qR_d, fs_d.Y0)
    LinearAlgebra.mul!(sc.tmp_qR_d, fs_d.X0T, vp_mat)
    LinearAlgebra.mul!(sc.vp_Z, sc.tmp_qR_d, fs_d.Y1)

    LinearAlgebra.mul!(sc.tmp_qR_d, fs_d.X1T, phi_mat)
    LinearAlgebra.mul!(sc.phi_R, sc.tmp_qR_d, fs_d.Y0)
    LinearAlgebra.mul!(sc.tmp_qR_d, fs_d.X0T, phi_mat)
    LinearAlgebra.mul!(sc.phi_Z, sc.tmp_qR_d, fs_d.Y1)

    LinearAlgebra.mul!(sc.tmp_qR_d, fs_d.X1T, dvp_mat)
    LinearAlgebra.mul!(sc.dvp_R, sc.tmp_qR_d, fs_d.Y0)
    LinearAlgebra.mul!(sc.tmp_qR_d, fs_d.X0T, dvp_mat)
    LinearAlgebra.mul!(sc.dvp_Z, sc.tmp_qR_d, fs_d.Y1)

    LinearAlgebra.mul!(sc.tmp_qR_d, fs_d.X1T, dphi_mat)
    LinearAlgebra.mul!(sc.dphi_R, sc.tmp_qR_d, fs_d.Y0)
    LinearAlgebra.mul!(sc.tmp_qR_d, fs_d.X0T, dphi_mat)
    LinearAlgebra.mul!(sc.dphi_Z, sc.tmp_qR_d, fs_d.Y1)

    LinearAlgebra.mul!(sc.tmp_qR_f, fs_f.X0T, T_hat)
    LinearAlgebra.mul!(sc.T_q, sc.tmp_qR_f, fs_f.Y0)
    LinearAlgebra.mul!(sc.tmp_qR_f, fs_f.X0T, dT_hat)
    LinearAlgebra.mul!(sc.dT_q, sc.tmp_qR_f, fs_f.Y0)

    W_u = fs_f.W_unweighted
    W_w = fs_f.W_weighted
    alpha_q = dw.alpha_q
    vp_R, vp_Z = sc.vp_R, sc.vp_Z
    phi_R, phi_Z = sc.phi_R, sc.phi_Z
    dvp_R, dvp_Z = sc.dvp_R, sc.dvp_Z
    dphi_R, dphi_Z = sc.dphi_R, sc.dphi_Z
    T_q, dT_q = sc.T_q, sc.dT_q
    G10, G01, G_st = sc.G10, sc.G01, sc.G_st
    two = convert(R, 2)

    Q_R, Q_Z = size(T_q)
    @inbounds for j in 1:Q_Z, i in 1:Q_R

        r = convert(R, R_q[i])
        al = convert(R, alpha_q[i, j])
        vR = vp_R[i, j]
        vZ = vp_Z[i, j]
        pR = phi_R[i, j]
        pZ = phi_Z[i, j]
        dvR = vp_scale * dvp_R[i, j]
        dvZ = vp_scale * dvp_Z[i, j]
        dpR = vp_scale * dphi_R[i, j]
        dpZ = vp_scale * dphi_Z[i, j]

        Q = r * (vR * pZ - vZ * pR)
        dQ = r * (dvR * pZ + vR * dpZ - dvZ * pR - vZ * dpR)

        wu_al = convert(R, W_u[i, j]) * al
        G10[i, j] = wu_al * (dQ * vZ + Q * dvZ)
        G01[i, j] = -wu_al * (dQ * vR + Q * dvR)

        q_over_T = Q / T_q[i, j]
        G_st[i, j] = convert(R, W_w[i, j]) * al *
                     (q_over_T * (two * dQ - q_over_T * dT_q[i, j]))
    end

    LinearAlgebra.mul!(sc.tmp_qR_d, G10, fs_d.Y0T)
    LinearAlgebra.mul!(out_varpi, fs_d.X1, sc.tmp_qR_d, scale_R, one(R))
    LinearAlgebra.mul!(sc.tmp_qR_d, G01, fs_d.Y1T)
    LinearAlgebra.mul!(out_varpi, fs_d.X0, sc.tmp_qR_d, scale_R, one(R))

    LinearAlgebra.mul!(sc.tmp_qR_f, G_st, fs_f.Y0T)
    LinearAlgebra.mul!(out_stilde, fs_f.X0, sc.tmp_qR_f, scale_R, one(R))
    return nothing
end

function _add_metriplectic_residual!(
        r_m, r_stilde, r_varpi, model::MetriplecticMHDPotential{T},
        ::MetriplecticDoubleBracket, dw::_MDBWorkspace{T},
        m, stilde, varpi, phi, H_m_hat, T_hat, w, ::Type{R}
) where {T, R}
    dw.active || return nothing
    fs_f = model.space.dynamical.m
    fs_d = model.space.algebraic.phi
    sc = _get_mdb_scratch(dw, fs_f, fs_d, R)
    return _eval_mdb_tendency!(
        r_stilde, r_varpi, fs_f, fs_d, model.R_q, dw, varpi, phi, T_hat, one(R), sc)
end

function _add_metriplectic_jvp!(
        Jv_m, Jv_stilde, Jv_varpi, model::MetriplecticMHDPotential{T},
        ::MetriplecticDoubleBracket, dw::_MDBWorkspace{T},
        m, stilde, varpi, phi, H_m_hat, T_hat,
        dm, dstilde, dvarpi, dphi, dH_m_hat, dT_hat, w, ::Type{R}
) where {T, R}
    dw.active || return nothing
    fs_f = model.space.dynamical.m
    fs_d = model.space.algebraic.phi
    sc = _get_mdb_scratch(dw, fs_f, fs_d, R)
    return _eval_mdb_jvp!(
        Jv_stilde, Jv_varpi, fs_f, fs_d, model.R_q, dw, varpi, phi, T_hat,
        dvarpi, dphi, dT_hat, one(R), one(R), sc)
end

function _add_metriplectic_dg_residual!(
        F_m, F_stilde, F_varpi, model::MetriplecticMHDPotential{T},
        ::MetriplecticDoubleBracket, dw::_MDBWorkspace{T},
        m_prev, st_prev, vp_prev, p_prev, m_next, st_next, vp_next, p_next,
        phi_mid_pad, H_m_bar_hat, T_bar_hat, dt_R, w, ::Type{R}
) where {T, R}
    dw.active || return nothing
    fs_f = model.space.dynamical.m
    fs_d = model.space.algebraic.phi
    sc = _get_mdb_scratch(dw, fs_f, fs_d, R)
    half = inv(convert(R, 2))
    _mt_midpoint_pair!(sc.vp_mid, sc.phi_mid, vp_prev, vp_next, p_prev, p_next, half)
    return _eval_mdb_tendency!(
        F_stilde, F_varpi, fs_f, fs_d, model.R_q, dw,
        sc.vp_mid, sc.phi_mid, T_bar_hat, -dt_R, sc)
end

function _add_metriplectic_dg_jvp!(
        Jv_m, Jv_stilde, Jv_varpi, model::MetriplecticMHDPotential{T},
        ::MetriplecticDoubleBracket, dw::_MDBWorkspace{T},
        m_prev, st_prev, vp_prev, p_prev, m_next, st_next, vp_next, p_next,
        phi_mid_pad, H_m_bar_hat, T_bar_hat,
        dm, dstilde, dvarpi, dphi, dH_m_bar_hat, dT_bar_hat, dt_R, w, ::Type{R}
) where {T, R}
    dw.active || return nothing
    fs_f = model.space.dynamical.m
    fs_d = model.space.algebraic.phi
    sc = _get_mdb_scratch(dw, fs_f, fs_d, R)
    half = inv(convert(R, 2))
    _mt_midpoint_pair!(sc.vp_mid, sc.phi_mid, vp_prev, vp_next, p_prev, p_next, half)
    return _eval_mdb_jvp!(
        Jv_stilde, Jv_varpi, fs_f, fs_d, model.R_q, dw,
        sc.vp_mid, sc.phi_mid, T_bar_hat,
        dvarpi, dphi, dT_bar_hat, half, -dt_R, sc)
end

# ---------------------------------------------------------------------------
# 2. GlobalRelaxation (Global Cauchy-Schwarz bracket with mass projection)
# ---------------------------------------------------------------------------

@doc raw"""
    GlobalRelaxation(gamma0; weight = :mu)
    GlobalRelaxation{T}(gamma0; weight = :mu)

Global Cauchy–Schwarz relaxation bracket for [`MetriplecticMHDPotential`](@ref) parameterized
by nonnegative relaxation strength ``\gamma_0 \ge 0`` and inner-product measure
`weight ∈ (:mu, :V)` (``d\mu = dR\,dZ / R`` or ``dV = R\,dR\,dZ``).

Implements

```math
(F, G)_{\mathrm{glob}} = \gamma_0\Bigl(\langle \delta F, \delta G \rangle_W\,\langle \delta H, \delta H \rangle_W - \langle \delta F, \delta H \rangle_W\,\langle \delta G, \delta H \rangle_W\Bigr),
```

with ``W``-orthogonal mass-preserving projection on the density functional derivative slot so
that ``(F, H)_{\mathrm{glob}} = 0`` and ``(F, M)_{\mathrm{glob}} = 0`` hold identically while
``S_h`` increases monotonically toward isoenergetic equilibrium (``\delta S \parallel \delta H``).
Vanishes cleanly at equilibrium without ``0 / 0`` or catastrophic cancellation, and short-circuits
bit-for-bit to ideal dynamics when ``\gamma_0 = 0``.
"""
struct GlobalRelaxation{T <: AbstractFloat} <: AbstractMetriplecticDissipation
    gamma0::T
    weight::Symbol
    function GlobalRelaxation{T}(gamma0; weight = :mu) where {T <: AbstractFloat}
        isconcretetype(T) || throw(ArgumentError(
            "GlobalRelaxation: type parameter T must be a concrete AbstractFloat type, got $T"))
        if weight !== :mu && weight !== :V
            throw(ArgumentError(
                "GlobalRelaxation: weight must be :mu or :V, got $(repr(weight))"))
        end
        g_T = _validate_toroidal_diss_coeff("GlobalRelaxation", "gamma0", gamma0, T)
        return new{T}(g_T, weight)
    end
end

function GlobalRelaxation(gamma0; weight = :mu)
    if weight !== :mu && weight !== :V
        throw(ArgumentError(
            "GlobalRelaxation: weight must be :mu or :V, got $(repr(weight))"))
    end
    if !(gamma0 isa Real) || gamma0 isa Bool || !isfinite(gamma0) || gamma0 < 0
        throw(ArgumentError(
            "GlobalRelaxation: gamma0 must be a finite Real >= 0 (not Bool), got $(repr(gamma0))"))
    end
    g_f = gamma0 isa AbstractFloat ? gamma0 : float(gamma0)
    if !(g_f isa AbstractFloat)
        throw(ArgumentError(
            "GlobalRelaxation: float(gamma0) must be an AbstractFloat, got $(typeof(g_f))"))
    end
    return GlobalRelaxation{typeof(g_f)}(gamma0; weight = weight)
end

Base.eltype(::GlobalRelaxation{T}) where {T} = T
Base.eltype(::Type{<:GlobalRelaxation{T}}) where {T} = T
function Base.:(==)(a::GlobalRelaxation, b::GlobalRelaxation)
    a.gamma0 == b.gamma0 && a.weight === b.weight
end
function Base.hash(a::GlobalRelaxation, h::UInt)
    hash(a.weight, hash(a.gamma0, hash(:GlobalRelaxation, h)))
end

@inline _has_active_metriplectic_dissipation(d::GlobalRelaxation) = !iszero(d.gamma0)

function _adapt_metriplectic_dissipation(
        d::GlobalRelaxation, ::Type{T}, pR::Int, pZ::Int
) where {T <: AbstractFloat}
    g_T = _validate_toroidal_diss_coeff("GlobalRelaxation", "gamma0", d.gamma0, T)
    return GlobalRelaxation{T}(g_T; weight = d.weight)
end

struct _GlobalRelaxScratch{R}
    phi_mid::Matrix{R}
    tmp_d::Matrix{R}
    w_phi::Matrix{R}
    dw_phi::Matrix{R}
    tmp_f::Matrix{R}
    hm_perp::Matrix{R}
    w_hm::Matrix{R}
    dhm_perp::Matrix{R}
    dw_hm::Matrix{R}
    T_perp::Matrix{R}
    w_T::Matrix{R}
    dT_perp::Matrix{R}
    dw_T::Matrix{R}
end

function _GlobalRelaxScratch(
        ::Type{R}, nR_f::Int, nZ_f::Int, nR_d::Int, nZ_d::Int) where {R}
    return _GlobalRelaxScratch{R}(
        Matrix{R}(undef, nR_d, nZ_d),
        Matrix{R}(undef, nR_d, nZ_d),
        Matrix{R}(undef, nR_d, nZ_d),
        Matrix{R}(undef, nR_d, nZ_d),
        Matrix{R}(undef, nR_f, nZ_f),
        Matrix{R}(undef, nR_f, nZ_f),
        Matrix{R}(undef, nR_f, nZ_f),
        Matrix{R}(undef, nR_f, nZ_f),
        Matrix{R}(undef, nR_f, nZ_f),
        Matrix{R}(undef, nR_f, nZ_f),
        Matrix{R}(undef, nR_f, nZ_f),
        Matrix{R}(undef, nR_f, nZ_f),
        Matrix{R}(undef, nR_f, nZ_f)
    )
end

struct _GlobalRelaxWorkspace{T <: AbstractFloat}
    M_R_f::SparseArrays.SparseMatrixCSC{T, Int}
    M_Z_f_T::SparseArrays.SparseMatrixCSC{T, Int}
    M_R_d::SparseArrays.SparseMatrixCSC{T, Int}
    M_Z_d_T::SparseArrays.SparseMatrixCSC{T, Int}
    iota_W::Matrix{T}
    inv_mu_tot::T
    scratch::_GlobalRelaxScratch{T}
end

@inline function _get_global_scratch(
        dw::_GlobalRelaxWorkspace{T}, model::MetriplecticMHDPotential{T}, ::Type{R}
) where {T, R}
    if R === T
        return dw.scratch
    else
        nR_f, nZ_f = size(model.space.dynamical.m)
        nR_d, nZ_d = size(model.space.algebraic.phi)
        return _GlobalRelaxScratch(R, nR_f, nZ_f, nR_d, nZ_d)
    end
end

function _build_metriplectic_workspace(d::GlobalRelaxation, model_data)
    fs_f = model_data.fs_m
    fs_d = model_data.fs_dir
    T = eltype(model_data.R_q)
    nR_f, nZ_f = size(fs_f)
    nR_d, nZ_d = size(fs_d)

    if d.weight === :mu
        M_R_f = model_data.M_R_free_mu
        M_Z_f_T = model_data.M_Z_free_T
        M_R_d = model_data.M_R_dir_mu
        M_Z_d_T = model_data.M_Z_dir_T
        iota_W = Matrix{T}(fs_f.X0 * fs_f.W_weighted * fs_f.Y0T)
    else
        qR_f, _ = SimpleSplines.quadratures(fs_f.quadrature)
        qR_d, _ = SimpleSplines.quadratures(fs_d.quadrature)
        M_R_f = SparseArrays.SparseMatrixCSC{T, Int}(
            SimpleSplines.weighted_matrix(qR_f, identity, 0, 0))
        M_Z_f_T = model_data.M_Z_free_T
        M_R_d = SparseArrays.SparseMatrixCSC{T, Int}(
            SimpleSplines.weighted_matrix(qR_d, identity, 0, 0))
        M_Z_d_T = model_data.M_Z_dir_T
        iota_W = Matrix{T}(fs_f.X0 * model_data.RW_u * fs_f.Y0T)
    end
    mu_tot = sum(iota_W)
    inv_mu_tot = inv(convert(T, mu_tot))
    scratch = _GlobalRelaxScratch(T, nR_f, nZ_f, nR_d, nZ_d)
    return _GlobalRelaxWorkspace{T}(
        M_R_f, M_Z_f_T, M_R_d, M_Z_d_T, iota_W, inv_mu_tot, scratch)
end

@inline function _mt_dot_mat(A::AbstractMatrix, B::AbstractMatrix, ::Type{R}) where {R}
    acc = zero(R)
    @inbounds for idx in eachindex(A, B)
        acc += convert(R, A[idx]) * convert(R, B[idx])
    end
    return acc
end

@noinline function _eval_global_relax_tendency!(
        out_m, out_stilde, out_varpi, dw::_GlobalRelaxWorkspace{T},
        gamma0_R::R, phi_mat, H_m_hat, T_hat, scale_R::R, sc::_GlobalRelaxScratch{R}
) where {T, R}
    iota_W = dw.iota_W
    inv_mu = convert(R, dw.inv_mu_tot)

    # Mass-preserving projection on H_m_hat: H_m_perp = H_m_hat - (iota_W . H_m_hat / mu_tot) * 1
    h_bar = _mt_dot_mat(iota_W, H_m_hat, R) * inv_mu
    @inbounds for idx in eachindex(sc.hm_perp, H_m_hat)
        sc.hm_perp[idx] = H_m_hat[idx] - h_bar
    end

    # Cancellation-free decomposition T_hat = T_bar * 1 + T_perp
    b = _mt_dot_mat(iota_W, T_hat, R)
    T_bar = b * inv_mu
    @inbounds for idx in eachindex(sc.T_perp, T_hat)
        sc.T_perp[idx] = T_hat[idx] - T_bar
    end

    _apply_mass!(sc.w_phi, sc.tmp_d, dw.M_R_d, dw.M_Z_d_T, phi_mat)
    _apply_mass!(sc.w_hm, sc.tmp_f, dw.M_R_f, dw.M_Z_f_T, sc.hm_perp)
    _apply_mass!(sc.w_T, sc.tmp_f, dw.M_R_f, dw.M_Z_f_T, sc.T_perp)

    a_perp = _mt_dot_mat(phi_mat, sc.w_phi, R) +
             _mt_dot_mat(sc.hm_perp, sc.w_hm, R) +
             _mt_dot_mat(sc.T_perp, sc.w_T, R)

    g_sc = scale_R * gamma0_R
    neg_gb = -g_sc * b
    ga_perp = g_sc * a_perp

    @inbounds for idx in eachindex(out_varpi, sc.w_phi)
        out_varpi[idx] += neg_gb * sc.w_phi[idx]
    end
    @inbounds for idx in eachindex(out_m, sc.w_hm)
        out_m[idx] += neg_gb * sc.w_hm[idx]
    end
    @inbounds for idx in eachindex(out_stilde, iota_W, sc.w_T)
        out_stilde[idx] += ga_perp * convert(R, iota_W[idx]) + neg_gb * sc.w_T[idx]
    end
    return nothing
end

@noinline function _eval_global_relax_jvp!(
        out_m, out_stilde, out_varpi, dw::_GlobalRelaxWorkspace{T},
        gamma0_R::R, phi_mat, H_m_hat, T_hat,
        dphi_mat, dH_m_hat, dT_hat, phi_scale::R, scale_R::R,
        sc::_GlobalRelaxScratch{R}
) where {T, R}
    iota_W = dw.iota_W
    inv_mu = convert(R, dw.inv_mu_tot)
    two = convert(R, 2)

    h_bar = _mt_dot_mat(iota_W, H_m_hat, R) * inv_mu
    dh_bar = _mt_dot_mat(iota_W, dH_m_hat, R) * inv_mu
    @inbounds for idx in eachindex(sc.hm_perp, H_m_hat, dH_m_hat)
        sc.hm_perp[idx] = H_m_hat[idx] - h_bar
        sc.dhm_perp[idx] = dH_m_hat[idx] - dh_bar
    end

    b = _mt_dot_mat(iota_W, T_hat, R)
    db = _mt_dot_mat(iota_W, dT_hat, R)
    T_bar = b * inv_mu
    dT_bar = db * inv_mu
    @inbounds for idx in eachindex(sc.T_perp, T_hat, dT_hat)
        sc.T_perp[idx] = T_hat[idx] - T_bar
        sc.dT_perp[idx] = dT_hat[idx] - dT_bar
    end

    _apply_mass!(sc.w_phi, sc.tmp_d, dw.M_R_d, dw.M_Z_d_T, phi_mat)
    _apply_mass!(sc.dw_phi, sc.tmp_d, dw.M_R_d, dw.M_Z_d_T, dphi_mat)
    _apply_mass!(sc.w_hm, sc.tmp_f, dw.M_R_f, dw.M_Z_f_T, sc.hm_perp)
    _apply_mass!(sc.dw_hm, sc.tmp_f, dw.M_R_f, dw.M_Z_f_T, sc.dhm_perp)
    _apply_mass!(sc.w_T, sc.tmp_f, dw.M_R_f, dw.M_Z_f_T, sc.T_perp)
    _apply_mass!(sc.dw_T, sc.tmp_f, dw.M_R_f, dw.M_Z_f_T, sc.dT_perp)

    da_perp = two * (phi_scale * _mt_dot_mat(dphi_mat, sc.w_phi, R) +
               _mt_dot_mat(sc.dhm_perp, sc.w_hm, R) +
               _mt_dot_mat(sc.dT_perp, sc.w_T, R))

    g_sc = scale_R * gamma0_R
    neg_gdb = -g_sc * db
    neg_gb = -g_sc * b
    neg_gb_phi = neg_gb * phi_scale
    gda_perp = g_sc * da_perp

    @inbounds for idx in eachindex(out_varpi, sc.w_phi, sc.dw_phi)
        out_varpi[idx] += neg_gdb * sc.w_phi[idx] + neg_gb_phi * sc.dw_phi[idx]
    end
    @inbounds for idx in eachindex(out_m, sc.w_hm, sc.dw_hm)
        out_m[idx] += neg_gdb * sc.w_hm[idx] + neg_gb * sc.dw_hm[idx]
    end
    @inbounds for idx in eachindex(out_stilde, iota_W, sc.w_T, sc.dw_T)
        out_stilde[idx] += gda_perp * convert(R, iota_W[idx]) +
                           neg_gdb * sc.w_T[idx] + neg_gb * sc.dw_T[idx]
    end
    return nothing
end

function _add_metriplectic_residual!(
        r_m, r_stilde, r_varpi, model::MetriplecticMHDPotential{T},
        d::GlobalRelaxation{T}, dw::_GlobalRelaxWorkspace{T},
        m, stilde, varpi, phi, H_m_hat, T_hat, w, ::Type{R}
) where {T, R}
    sc = _get_global_scratch(dw, model, R)
    return _eval_global_relax_tendency!(
        r_m, r_stilde, r_varpi, dw, convert(R, d.gamma0), phi, H_m_hat, T_hat, one(R), sc)
end

function _add_metriplectic_jvp!(
        Jv_m, Jv_stilde, Jv_varpi, model::MetriplecticMHDPotential{T},
        d::GlobalRelaxation{T}, dw::_GlobalRelaxWorkspace{T},
        m, stilde, varpi, phi, H_m_hat, T_hat,
        dm, dstilde, dvarpi, dphi, dH_m_hat, dT_hat, w, ::Type{R}
) where {T, R}
    sc = _get_global_scratch(dw, model, R)
    return _eval_global_relax_jvp!(
        Jv_m, Jv_stilde, Jv_varpi, dw, convert(R, d.gamma0),
        phi, H_m_hat, T_hat, dphi, dH_m_hat, dT_hat, one(R), one(R), sc)
end

function _add_metriplectic_dg_residual!(
        F_m, F_stilde, F_varpi, model::MetriplecticMHDPotential{T},
        d::GlobalRelaxation{T}, dw::_GlobalRelaxWorkspace{T},
        m_prev, st_prev, vp_prev, p_prev, m_next, st_next, vp_next, p_next,
        phi_mid_pad, H_m_bar_hat, T_bar_hat, dt_R, w, ::Type{R}
) where {T, R}
    sc = _get_global_scratch(dw, model, R)
    half = inv(convert(R, 2))
    _mt_midpoint!(sc.phi_mid, p_prev, p_next, half)
    return _eval_global_relax_tendency!(
        F_m, F_stilde, F_varpi, dw, convert(R, d.gamma0),
        sc.phi_mid, H_m_bar_hat, T_bar_hat, -dt_R, sc)
end

function _add_metriplectic_dg_jvp!(
        Jv_m, Jv_stilde, Jv_varpi, model::MetriplecticMHDPotential{T},
        d::GlobalRelaxation{T}, dw::_GlobalRelaxWorkspace{T},
        m_prev, st_prev, vp_prev, p_prev, m_next, st_next, vp_next, p_next,
        phi_mid_pad, H_m_bar_hat, T_bar_hat,
        dm, dstilde, dvarpi, dphi, dH_m_bar_hat, dT_bar_hat, dt_R, w, ::Type{R}
) where {T, R}
    sc = _get_global_scratch(dw, model, R)
    half = inv(convert(R, 2))
    _mt_midpoint!(sc.phi_mid, p_prev, p_next, half)
    return _eval_global_relax_jvp!(
        Jv_m, Jv_stilde, Jv_varpi, dw, convert(R, d.gamma0),
        sc.phi_mid, H_m_bar_hat, T_bar_hat, dphi, dH_m_bar_hat, dT_bar_hat, half, -dt_R, sc)
end

# ---------------------------------------------------------------------------
# 3. StateDependentClosure (T-even symmetrized state-dependent closures)
# ---------------------------------------------------------------------------

@doc raw"""
    StateDependentClosure(; eta = nothing, zeta_b = nothing, alpha = nothing, symmetrize = true)
    StateDependentClosure(eta, zeta_b, alpha; symmetrize = true)

State-dependent metriplectic transport closure for [`MetriplecticMHDPotential`](@ref)
wrapping user-supplied nonnegative coefficient functions ``(\eta(z), \zeta_b(z), \alpha(z))``
for cylindrical Newtonian shear viscosity, bulk viscosity, and local metriplectic double-bracket
relaxation.

Each callable receives a stack-allocated local state `NamedTuple`
`z = (; R, Z, m, stilde, varpi, phi, n, T, phi_R, phi_Z, varpi_R, varpi_Z, v_R, v_Z)` at each
quadrature point. During `residual!`/`dg_residual!` the fields of `z` are plain scalars of
model precision `T`, whereas `jvp!`/`dg_jvp!` pass internal scalar dual `Number`s; each
callable must therefore accept generic `Number` inputs (untyped or `::Number`, not concrete
`::Float64`/`::Float32` or `::Real`), while constant callbacks returning ordinary `Real`
scalars remain valid. Workspace setup probes both plain and dual invocation and throws an
`ArgumentError` if a callback rejects dual inputs. With `symmetrize = true` (the default),
every coefficient is algebraically symmetrized under the Onsager–Casimir time-reversal
involution ``\mathcal{T}``,

```math
\mathcal{R}^{\mathcal{T}}(z) = \frac{1}{2}\bigl(\mathcal{R}(z) + \mathcal{R}(\mathcal{T}z)\bigr),
```

guaranteeing exact ``\mathcal{T}``-even dissipative parity alongside exact First Law
(``\Delta H_h = 0``), mass conservation (``\Delta M_h = 0``), and Second Law
(``\Delta S_h \ge 0``). Shear viscosity `eta` requires spline degree ``p \ge 2`` on both axes
(`ArgumentError` at ``p = 1``); `zeta_b`-only and `alpha`-only closures support ``p \in 1:4``.
"""
struct StateDependentClosure{FE, FZ, FA} <: AbstractMetriplecticDissipation
    eta::FE
    zeta_b::FZ
    alpha::FA
    symmetrize::Bool
    function StateDependentClosure(eta, zeta_b, alpha; symmetrize = true)
        if !(symmetrize isa Bool)
            throw(ArgumentError(
                "StateDependentClosure: symmetrize must be a Bool, got $(repr(symmetrize))"))
        end
        if eta !== nothing && !_is_callable_nonscalar(eta)
            throw(ArgumentError(
                "StateDependentClosure: eta must be nothing or a callable eta(z), got $(repr(eta))"))
        end
        if zeta_b !== nothing && !_is_callable_nonscalar(zeta_b)
            throw(ArgumentError(
                "StateDependentClosure: zeta_b must be nothing or a callable zeta_b(z), got $(repr(zeta_b))"))
        end
        if alpha !== nothing && !_is_callable_nonscalar(alpha)
            throw(ArgumentError(
                "StateDependentClosure: alpha must be nothing or a callable alpha(z), got $(repr(alpha))"))
        end
        return new{typeof(eta), typeof(zeta_b), typeof(alpha)}(eta, zeta_b, alpha, symmetrize)
    end
end

function StateDependentClosure(;
        eta = nothing, zeta_b = nothing, alpha = nothing, symmetrize = true
)
    return StateDependentClosure(eta, zeta_b, alpha; symmetrize = symmetrize)
end

function Base.:(==)(a::StateDependentClosure, b::StateDependentClosure)
    a.eta == b.eta && a.zeta_b == b.zeta_b && a.alpha == b.alpha &&
        a.symmetrize == b.symmetrize
end
function Base.hash(a::StateDependentClosure, h::UInt)
    hash(a.symmetrize, hash(a.alpha, hash(a.zeta_b, hash(a.eta, hash(:StateDependentClosure, h)))))
end

@inline function _has_active_metriplectic_dissipation(d::StateDependentClosure)
    return d.eta !== nothing || d.zeta_b !== nothing || d.alpha !== nothing
end

function _adapt_metriplectic_dissipation(
        d::StateDependentClosure, ::Type{T}, pR::Int, pZ::Int
) where {T <: AbstractFloat}
    if d.eta !== nothing && (pR < 2 || pZ < 2)
        throw(ArgumentError(
            "StateDependentClosure: shear viscosity eta requires spline degree p >= 2 on both axes, got ($pR, $pZ)"))
    end
    return d
end

@noinline function _throw_sdc_negative(name::String, val)
    throw(ArgumentError(
        "StateDependentClosure: $(name)(z) returned negative value $(repr(val)) on a finite state"))
end

@inline function _sdc_state_tuple(
        R_val, Z_val, mv, stv, vpv, pv, nv, Tv, pR, pZ, vpR, vpZ, vR, vZ
)
    return (;
        R = R_val, Z = Z_val, m = mv, stilde = stv, varpi = vpv, phi = pv,
        n = nv, T = Tv, phi_R = pR, phi_Z = pZ,
        varpi_R = vpR, varpi_Z = vpZ, v_R = vR, v_Z = vZ
    )
end

@inline function _sdc_trev_tuple(z)
    return (;
        R = z.R, Z = z.Z, m = z.m, stilde = z.stilde, varpi = -z.varpi, phi = -z.phi,
        n = z.n, T = z.T, phi_R = -z.phi_R, phi_Z = -z.phi_Z,
        varpi_R = -z.varpi_R, varpi_Z = -z.varpi_Z, v_R = -z.v_R, v_Z = -z.v_Z
    )
end

@inline function _sdc_all_finite(z)
    return isfinite(z.m) && isfinite(z.stilde) && isfinite(z.varpi) && isfinite(z.phi) &&
           isfinite(z.T) && isfinite(z.phi_R) && isfinite(z.phi_Z) &&
           isfinite(z.varpi_R) && isfinite(z.varpi_Z)
end

@inline function _safe_half_sum(a::R, b::R) where {R <: Real}
    half = inv(convert(R, 2))
    s = a + b
    return isfinite(s) ? half * s : half * a + half * b
end

@inline function _eval_sdc_coeff(
        ::Nothing, name::String, z, symmetrize::Bool, ::Type{R}
) where {R}
    return zero(R)
end

@inline function _eval_sdc_coeff(
        f::F, name::String, z, symmetrize::Bool, ::Type{R}
) where {F, R}
    cz = convert(R, f(z))
    if symmetrize
        cTz = convert(R, f(_sdc_trev_tuple(z)))
        if (cz < zero(R) || cTz < zero(R)) && _sdc_all_finite(z)
            _throw_sdc_negative(name, cz < zero(R) ? cz : cTz)
        end
        return _safe_half_sum(cz, cTz)
    else
        if cz < zero(R) && _sdc_all_finite(z)
            _throw_sdc_negative(name, cz)
        end
        return cz
    end
end

@inline function _eval_sdc_coeff_dual(
        ::Nothing, name::String, z_dual, symmetrize::Bool, ::Type{R}
) where {R}
    return zero(R), zero(R)
end

@inline function _eval_sdc_coeff_dual(
        f::F, name::String, z_dual, symmetrize::Bool, ::Type{R}
) where {F, R}
    cz = convert(_ScalarDual{R}, f(z_dual))
    if symmetrize
        cTz = convert(_ScalarDual{R}, f(_sdc_trev_tuple(z_dual)))
        if (cz.val < zero(R) || cTz.val < zero(R)) && _sdc_all_finite(z_dual)
            _throw_sdc_negative(name, cz.val < zero(R) ? cz.val : cTz.val)
        end
        return _safe_half_sum(cz.val, cTz.val), _safe_half_sum(cz.deriv, cTz.deriv)
    else
        if cz.val < zero(R) && _sdc_all_finite(z_dual)
            _throw_sdc_negative(name, cz.val)
        end
        return cz.val, cz.deriv
    end
end

function _probe_sdc_fn(
        f, name::String, z_bg, z_bg_dual, ::Type{T}) where {T <: AbstractFloat}
    f === nothing && return nothing
    if !applicable(f, z_bg)
        throw(ArgumentError(
            "StateDependentClosure: $name must accept local state NamedTuple z, got $(typeof(f))"))
    end
    val = f(z_bg)
    if !(val isa Real) || val isa Bool || !isfinite(val) || val < 0
        throw(ArgumentError(
            "StateDependentClosure: $(name)(z) must return a finite Real >= 0 (not Bool), got $(repr(val))"))
    end
    v_T = convert(T, val)
    if !isfinite(v_T) || v_T < zero(T)
        throw(ArgumentError(
            "StateDependentClosure: $(name)(z) overflows or is invalid in $T, got $(repr(val))"))
    end
    val_d = try
        f(z_bg_dual)
    catch err
        if err isa MethodError
            throw(ArgumentError(
                "StateDependentClosure: $(name)(z) must accept generic Number (dual) state fields for JVP differentiation; got MethodError on _ScalarDual{$T}"))
        end
        rethrow()
    end
    if !((val_d isa Real && !(val_d isa Bool)) || val_d isa _ScalarDual)
        throw(ArgumentError(
            "StateDependentClosure: $(name)(z) must return a Real (not Bool) or dual scalar on dual inputs, got $(typeof(val_d))"))
    end
    return nothing
end

struct _StateDepScratch{R}
    tmp_qR_d::Matrix{R}
    tmp_qR_f::Matrix{R}
    vp_mid::Matrix{R}
    phi_mid::Matrix{R}
    m_q::Matrix{R}
    st_q::Matrix{R}
    T_q::Matrix{R}
    vp_q::Matrix{R}
    vp_R::Matrix{R}
    vp_Z::Matrix{R}
    phi_q::Matrix{R}
    phi_R::Matrix{R}
    phi_Z::Matrix{R}
    phi_RR::Matrix{R}
    phi_RZ::Matrix{R}
    phi_ZZ::Matrix{R}
    dm_q::Matrix{R}
    dst_q::Matrix{R}
    dT_q::Matrix{R}
    dvp_q::Matrix{R}
    dvp_R::Matrix{R}
    dvp_Z::Matrix{R}
    dphi_q::Matrix{R}
    dphi_R::Matrix{R}
    dphi_Z::Matrix{R}
    dphi_RR::Matrix{R}
    dphi_RZ::Matrix{R}
    dphi_ZZ::Matrix{R}
    G_R::Matrix{R}
    G_Z::Matrix{R}
    G_RR::Matrix{R}
    G_RZ::Matrix{R}
    G_ZZ::Matrix{R}
    G_st::Matrix{R}
end

function _StateDepScratch(
        ::Type{R}, nR_d::Int, nZ_d::Int, nZ_f::Int, Q_R::Int, Q_Z::Int
) where {R}
    return _StateDepScratch{R}(
        Matrix{R}(undef, Q_R, nZ_d),
        Matrix{R}(undef, Q_R, nZ_f),
        Matrix{R}(undef, nR_d, nZ_d),
        Matrix{R}(undef, nR_d, nZ_d),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z)
    )
end

struct _StateDepWorkspace{T <: AbstractFloat}
    has_second_derivs::Bool
    X2::SparseArrays.SparseMatrixCSC{T, Int}
    X2T::SparseArrays.SparseMatrixCSC{T, Int}
    Y2::SparseArrays.SparseMatrixCSC{T, Int}
    Y2T::SparseArrays.SparseMatrixCSC{T, Int}
    scratch::_StateDepScratch{T}
end

@inline function _get_sdc_scratch(
        dw::_StateDepWorkspace{T}, model::MetriplecticMHDPotential{T}, ::Type{R}
) where {T, R}
    if R === T
        return dw.scratch
    else
        nR_d, nZ_d = size(model.space.algebraic.phi)
        _, nZ_f = size(model.space.dynamical.m)
        Q_R, Q_Z = size(model.RW_u)
        return _StateDepScratch(R, nR_d, nZ_d, nZ_f, Q_R, Q_Z)
    end
end

function _build_metriplectic_workspace(d::StateDependentClosure, model_data)
    fs_d = model_data.fs_dir
    fs_f = model_data.fs_m
    T = eltype(model_data.R_q)
    nR_d, nZ_d = size(fs_d)
    _, nZ_f = size(fs_f)
    Q_R, Q_Z = length(model_data.R_q), length(model_data.Z_q)

    # Probe closures at background state to catch bad signatures / negative / non-finite values
    R0 = model_data.R0
    Z0 = inv(convert(T, 2)) * (model_data.Z_min + model_data.Z_max)
    n_bg = model_data.n_bg
    T_bg = model_data.T_bg
    m_bg = n_bg * (R0 * R0)
    s_bg = _specific_entropy_from_nT(n_bg, T_bg, model_data.gamma)
    st_bg = m_bg * s_bg
    z0 = zero(T)
    z_bg = _sdc_state_tuple(R0, Z0, m_bg, st_bg, z0, z0, n_bg, T_bg, z0, z0, z0, z0, z0, z0)
    sd0 = _ScalarDual{T}(z0, z0)
    z_bg_dual = _sdc_state_tuple(
        _ScalarDual{T}(R0, z0), _ScalarDual{T}(Z0, z0),
        _ScalarDual{T}(m_bg, z0), _ScalarDual{T}(st_bg, z0),
        sd0, sd0, _ScalarDual{T}(n_bg, z0), _ScalarDual{T}(T_bg, z0),
        sd0, sd0, sd0, sd0, sd0, sd0)
    _probe_sdc_fn(d.eta, "eta", z_bg, z_bg_dual, T)
    _probe_sdc_fn(d.zeta_b, "zeta_b", z_bg, z_bg_dual, T)
    _probe_sdc_fn(d.alpha, "alpha", z_bg, z_bg_dual, T)

    has_d2 = d.eta !== nothing
    if has_d2
        qR_d, qZ_d = SimpleSplines.quadratures(fs_d.quadrature)
        X2 = SparseArrays.SparseMatrixCSC{T, Int}(SimpleSplines.basis_values(qR_d, 2))
        Y2 = SparseArrays.SparseMatrixCSC{T, Int}(SimpleSplines.basis_values(qZ_d, 2))
        X2T = SparseArrays.SparseMatrixCSC{T, Int}(transpose(X2))
        Y2T = SparseArrays.SparseMatrixCSC{T, Int}(transpose(Y2))
    else
        X2 = SparseArrays.spzeros(T, nR_d, Q_R)
        X2T = SparseArrays.spzeros(T, Q_R, nR_d)
        Y2 = SparseArrays.spzeros(T, nZ_d, Q_Z)
        Y2T = SparseArrays.spzeros(T, Q_Z, nZ_d)
    end
    scratch = _StateDepScratch(T, nR_d, nZ_d, nZ_f, Q_R, Q_Z)
    return _StateDepWorkspace{T}(has_d2, X2, X2T, Y2, Y2T, scratch)
end

function _eval_sdc_fields!(
        sc::_StateDepScratch{R}, fs_f::FieldSpace, fs_d::FieldSpace,
        dw::_StateDepWorkspace{T}, m_mat, st_mat, vp_mat, phi_mat, T_hat
) where {T, R}
    LinearAlgebra.mul!(sc.tmp_qR_f, fs_f.X0T, m_mat)
    LinearAlgebra.mul!(sc.m_q, sc.tmp_qR_f, fs_f.Y0)
    LinearAlgebra.mul!(sc.tmp_qR_f, fs_f.X0T, st_mat)
    LinearAlgebra.mul!(sc.st_q, sc.tmp_qR_f, fs_f.Y0)
    LinearAlgebra.mul!(sc.tmp_qR_f, fs_f.X0T, T_hat)
    LinearAlgebra.mul!(sc.T_q, sc.tmp_qR_f, fs_f.Y0)

    LinearAlgebra.mul!(sc.tmp_qR_d, fs_d.X0T, vp_mat)
    LinearAlgebra.mul!(sc.vp_q, sc.tmp_qR_d, fs_d.Y0)
    LinearAlgebra.mul!(sc.vp_Z, sc.tmp_qR_d, fs_d.Y1)
    LinearAlgebra.mul!(sc.tmp_qR_d, fs_d.X1T, vp_mat)
    LinearAlgebra.mul!(sc.vp_R, sc.tmp_qR_d, fs_d.Y0)

    LinearAlgebra.mul!(sc.tmp_qR_d, fs_d.X0T, phi_mat)
    LinearAlgebra.mul!(sc.phi_q, sc.tmp_qR_d, fs_d.Y0)
    LinearAlgebra.mul!(sc.phi_Z, sc.tmp_qR_d, fs_d.Y1)
    if dw.has_second_derivs
        LinearAlgebra.mul!(sc.phi_ZZ, sc.tmp_qR_d, dw.Y2)
    end
    LinearAlgebra.mul!(sc.tmp_qR_d, fs_d.X1T, phi_mat)
    LinearAlgebra.mul!(sc.phi_R, sc.tmp_qR_d, fs_d.Y0)
    if dw.has_second_derivs
        LinearAlgebra.mul!(sc.phi_RZ, sc.tmp_qR_d, fs_d.Y1)
        LinearAlgebra.mul!(sc.tmp_qR_d, dw.X2T, phi_mat)
        LinearAlgebra.mul!(sc.phi_RR, sc.tmp_qR_d, fs_d.Y0)
    end
    return nothing
end

function _eval_sdc_dfields!(
        sc::_StateDepScratch{R}, fs_f::FieldSpace, fs_d::FieldSpace,
        dw::_StateDepWorkspace{T}, dm_mat, dst_mat, dvp_mat, dphi_mat, dT_hat
) where {T, R}
    LinearAlgebra.mul!(sc.tmp_qR_f, fs_f.X0T, dm_mat)
    LinearAlgebra.mul!(sc.dm_q, sc.tmp_qR_f, fs_f.Y0)
    LinearAlgebra.mul!(sc.tmp_qR_f, fs_f.X0T, dst_mat)
    LinearAlgebra.mul!(sc.dst_q, sc.tmp_qR_f, fs_f.Y0)
    LinearAlgebra.mul!(sc.tmp_qR_f, fs_f.X0T, dT_hat)
    LinearAlgebra.mul!(sc.dT_q, sc.tmp_qR_f, fs_f.Y0)

    LinearAlgebra.mul!(sc.tmp_qR_d, fs_d.X0T, dvp_mat)
    LinearAlgebra.mul!(sc.dvp_q, sc.tmp_qR_d, fs_d.Y0)
    LinearAlgebra.mul!(sc.dvp_Z, sc.tmp_qR_d, fs_d.Y1)
    LinearAlgebra.mul!(sc.tmp_qR_d, fs_d.X1T, dvp_mat)
    LinearAlgebra.mul!(sc.dvp_R, sc.tmp_qR_d, fs_d.Y0)

    LinearAlgebra.mul!(sc.tmp_qR_d, fs_d.X0T, dphi_mat)
    LinearAlgebra.mul!(sc.dphi_q, sc.tmp_qR_d, fs_d.Y0)
    LinearAlgebra.mul!(sc.dphi_Z, sc.tmp_qR_d, fs_d.Y1)
    if dw.has_second_derivs
        LinearAlgebra.mul!(sc.dphi_ZZ, sc.tmp_qR_d, dw.Y2)
    end
    LinearAlgebra.mul!(sc.tmp_qR_d, fs_d.X1T, dphi_mat)
    LinearAlgebra.mul!(sc.dphi_R, sc.tmp_qR_d, fs_d.Y0)
    if dw.has_second_derivs
        LinearAlgebra.mul!(sc.dphi_RZ, sc.tmp_qR_d, fs_d.Y1)
        LinearAlgebra.mul!(sc.tmp_qR_d, dw.X2T, dphi_mat)
        LinearAlgebra.mul!(sc.dphi_RR, sc.tmp_qR_d, fs_d.Y0)
    end
    return nothing
end

function _assemble_sdc_tendency!(
        out_stilde, out_varpi, fs_f::FieldSpace, fs_d::FieldSpace,
        dw::_StateDepWorkspace{T}, scale_R::R, sc::_StateDepScratch{R}
) where {T, R}
    LinearAlgebra.mul!(sc.tmp_qR_d, sc.G_R, fs_d.Y0T)
    LinearAlgebra.mul!(out_varpi, fs_d.X1, sc.tmp_qR_d, scale_R, one(R))
    LinearAlgebra.mul!(sc.tmp_qR_d, sc.G_Z, fs_d.Y1T)
    LinearAlgebra.mul!(out_varpi, fs_d.X0, sc.tmp_qR_d, scale_R, one(R))
    if dw.has_second_derivs
        LinearAlgebra.mul!(sc.tmp_qR_d, sc.G_RR, fs_d.Y0T)
        LinearAlgebra.mul!(out_varpi, dw.X2, sc.tmp_qR_d, scale_R, one(R))
        LinearAlgebra.mul!(sc.tmp_qR_d, sc.G_RZ, fs_d.Y1T)
        LinearAlgebra.mul!(out_varpi, fs_d.X1, sc.tmp_qR_d, scale_R, one(R))
        LinearAlgebra.mul!(sc.tmp_qR_d, sc.G_ZZ, dw.Y2T)
        LinearAlgebra.mul!(out_varpi, fs_d.X0, sc.tmp_qR_d, scale_R, one(R))
    end
    LinearAlgebra.mul!(sc.tmp_qR_f, sc.G_st, fs_f.Y0T)
    LinearAlgebra.mul!(out_stilde, fs_f.X0, sc.tmp_qR_f, scale_R, one(R))
    return nothing
end

@noinline function _eval_sdc_tendency!(
        out_stilde, out_varpi, fs_f::FieldSpace{T}, fs_d::FieldSpace{T},
        R_q::Vector{T}, Z_q::Vector{T}, inv_R2_q::Vector{T}, W_V::Matrix{T},
        d::StateDependentClosure, dw::_StateDepWorkspace{T},
        m_mat, st_mat, vp_mat, phi_mat, T_hat, scale_R::R, sc::_StateDepScratch{R}
) where {T, R}
    _eval_sdc_fields!(sc, fs_f, fs_d, dw, m_mat, st_mat, vp_mat, phi_mat, T_hat)

    W_u = fs_f.W_unweighted
    W_w = fs_f.W_weighted

    has_eta = d.eta !== nothing
    has_zb = d.zeta_b !== nothing
    has_al = d.alpha !== nothing
    sym = d.symmetrize
    half = inv(convert(R, 2))
    two = convert(R, 2)
    two_thirds = convert(R, 2) / convert(R, 3)

    Q_R, Q_Z = size(sc.T_q)
    @inbounds for j in 1:Q_Z, i in 1:Q_R

        r = convert(R, R_q[i])
        z_coord = convert(R, Z_q[j])
        mv = sc.m_q[i, j]
        stv = sc.st_q[i, j]
        Tv = sc.T_q[i, j]
        nv = mv * convert(R, inv_R2_q[i])
        vpv = sc.vp_q[i, j]
        vpR = sc.vp_R[i, j]
        vpZ = sc.vp_Z[i, j]
        pv = sc.phi_q[i, j]
        pR = sc.phi_R[i, j]
        pZ = sc.phi_Z[i, j]
        vR = r * pZ
        vZ = -r * pR

        z_loc = _sdc_state_tuple(
            r, z_coord, mv, stv, vpv, pv, nv, Tv, pR, pZ, vpR, vpZ, vR, vZ)

        gR = zero(R)
        gZ = zero(R)
        gRR = zero(R)
        gRZ = zero(R)
        gZZ = zero(R)
        g_st = zero(R)

        wV = convert(R, W_V[i, j])
        if has_eta
            eta_v = _eval_sdc_coeff(d.eta, "eta", z_loc, sym, R)
            zb_v = has_zb ? _eval_sdc_coeff(d.zeta_b, "zeta_b", z_loc, sym, R) : zero(R)

            pRR = sc.phi_RR[i, j]
            pRZ = sc.phi_RZ[i, j]
            pZZ = sc.phi_ZZ[i, j]
            ERR = pZ + r * pRZ
            EZZ = -r * pRZ
            Epp = pZ
            ERZ = half * (r * pZZ - pR - r * pRR)
            trE = two * pZ
            c_iso = (zb_v - two_thirds * eta_v) * trE
            tRR = two * eta_v * ERR + c_iso
            tZZ = two * eta_v * EZZ + c_iso
            tpp = two * eta_v * Epp + c_iso
            tRZ = two * eta_v * ERZ

            gR += wV * tRZ
            gZ += -wV * (tRR + tpp)
            r_tRZ = r * tRZ
            gRR += wV * r_tRZ
            gRZ += -wV * (r * (tRR - tZZ))
            gZZ += -wV * r_tRZ

            diss_visc = tRR * ERR + tZZ * EZZ + tpp * Epp + two * tRZ * ERZ
            g_st += wV * (diss_visc / Tv)
        elseif has_zb
            zb_v = _eval_sdc_coeff(d.zeta_b, "zeta_b", z_loc, sym, R)
            trE = two * pZ
            # tau_RR = tau_pp = zb * trE => -(tau_RR + tau_pp) = -2 * zb * trE = -4 * zb * pZ
            gZ += -wV * (two * zb_v * trE)
            g_st += wV * (zb_v * trE * (trE / Tv))
        end

        if has_al
            al_v = _eval_sdc_coeff(d.alpha, "alpha", z_loc, sym, R)
            Q = r * (vpR * pZ - vpZ * pR)
            c_u = convert(R, W_u[i, j]) * al_v * Q
            gR += c_u * vpZ
            gZ += -c_u * vpR
            q_over_T = Q / Tv
            g_st += convert(R, W_w[i, j]) * al_v * (Q * q_over_T)
        end

        sc.G_R[i, j] = gR
        sc.G_Z[i, j] = gZ
        if has_eta
            sc.G_RR[i, j] = gRR
            sc.G_RZ[i, j] = gRZ
            sc.G_ZZ[i, j] = gZZ
        end
        sc.G_st[i, j] = g_st
    end

    return _assemble_sdc_tendency!(out_stilde, out_varpi, fs_f, fs_d, dw, scale_R, sc)
end

@noinline function _eval_sdc_jvp!(
        out_stilde, out_varpi, fs_f::FieldSpace{T}, fs_d::FieldSpace{T},
        R_q::Vector{T}, Z_q::Vector{T}, inv_R2_q::Vector{T}, W_V::Matrix{T},
        d::StateDependentClosure, dw::_StateDepWorkspace{T},
        m_mat, st_mat, vp_mat, phi_mat, T_hat,
        dm_mat, dst_mat, dvp_mat, dphi_mat, dT_hat,
        state_scale::R, scale_R::R, sc::_StateDepScratch{R}
) where {T, R}
    _eval_sdc_fields!(sc, fs_f, fs_d, dw, m_mat, st_mat, vp_mat, phi_mat, T_hat)
    _eval_sdc_dfields!(sc, fs_f, fs_d, dw, dm_mat, dst_mat, dvp_mat, dphi_mat, dT_hat)

    W_u = fs_f.W_unweighted
    W_w = fs_f.W_weighted

    has_eta = d.eta !== nothing
    has_zb = d.zeta_b !== nothing
    has_al = d.alpha !== nothing
    sym = d.symmetrize
    half = inv(convert(R, 2))
    two = convert(R, 2)
    two_thirds = convert(R, 2) / convert(R, 3)

    Q_R, Q_Z = size(sc.T_q)
    @inbounds for j in 1:Q_Z, i in 1:Q_R

        r = convert(R, R_q[i])
        z_coord = convert(R, Z_q[j])
        inv_r2 = convert(R, inv_R2_q[i])

        mv = sc.m_q[i, j]
        dmv = state_scale * sc.dm_q[i, j]
        stv = sc.st_q[i, j]
        dstv = state_scale * sc.dst_q[i, j]
        Tv = sc.T_q[i, j]
        dTv = sc.dT_q[i, j]
        nv = mv * inv_r2
        dnv = dmv * inv_r2

        vpv = sc.vp_q[i, j]
        dvpv = state_scale * sc.dvp_q[i, j]
        vpR = sc.vp_R[i, j]
        dvpR = state_scale * sc.dvp_R[i, j]
        vpZ = sc.vp_Z[i, j]
        dvpZ = state_scale * sc.dvp_Z[i, j]

        pv = sc.phi_q[i, j]
        dpv = state_scale * sc.dphi_q[i, j]
        pR = sc.phi_R[i, j]
        dpR = state_scale * sc.dphi_R[i, j]
        pZ = sc.phi_Z[i, j]
        dpZ = state_scale * sc.dphi_Z[i, j]

        vR = r * pZ
        dvR = r * dpZ
        vZ = -r * pR
        dvZ = -r * dpR

        z_dual = _sdc_state_tuple(
            _ScalarDual{R}(r, zero(R)),
            _ScalarDual{R}(z_coord, zero(R)),
            _ScalarDual{R}(mv, dmv),
            _ScalarDual{R}(stv, dstv),
            _ScalarDual{R}(vpv, dvpv),
            _ScalarDual{R}(pv, dpv),
            _ScalarDual{R}(nv, dnv),
            _ScalarDual{R}(Tv, dTv),
            _ScalarDual{R}(pR, dpR),
            _ScalarDual{R}(pZ, dpZ),
            _ScalarDual{R}(vpR, dvpR),
            _ScalarDual{R}(vpZ, dvpZ),
            _ScalarDual{R}(vR, dvR),
            _ScalarDual{R}(vZ, dvZ)
        )

        dgR = zero(R)
        dgZ = zero(R)
        dgRR = zero(R)
        dgRZ = zero(R)
        dgZZ = zero(R)
        dg_st = zero(R)

        wV = convert(R, W_V[i, j])
        if has_eta
            eta_v, deta_v = _eval_sdc_coeff_dual(d.eta, "eta", z_dual, sym, R)
            zb_v, dzb_v = has_zb ?
                          _eval_sdc_coeff_dual(d.zeta_b, "zeta_b", z_dual, sym, R) :
                          (zero(R), zero(R))

            pRR = sc.phi_RR[i, j]
            pRZ = sc.phi_RZ[i, j]
            pZZ = sc.phi_ZZ[i, j]
            dpRR = state_scale * sc.dphi_RR[i, j]
            dpRZ = state_scale * sc.dphi_RZ[i, j]
            dpZZ = state_scale * sc.dphi_ZZ[i, j]

            ERR = pZ + r * pRZ
            EZZ = -r * pRZ
            Epp = pZ
            ERZ = half * (r * pZZ - pR - r * pRR)
            trE = two * pZ

            dERR = dpZ + r * dpRZ
            dEZZ = -r * dpRZ
            dEpp = dpZ
            dERZ = half * (r * dpZZ - dpR - r * dpRR)
            dtrE = two * dpZ

            c_iso = (zb_v - two_thirds * eta_v) * trE
            dc_iso = (dzb_v - two_thirds * deta_v) * trE +
                     (zb_v - two_thirds * eta_v) * dtrE

            tRR = two * eta_v * ERR + c_iso
            tZZ = two * eta_v * EZZ + c_iso
            tpp = two * eta_v * Epp + c_iso
            tRZ = two * eta_v * ERZ

            dtRR = two * (deta_v * ERR + eta_v * dERR) + dc_iso
            dtZZ = two * (deta_v * EZZ + eta_v * dEZZ) + dc_iso
            dtpp = two * (deta_v * Epp + eta_v * dEpp) + dc_iso
            dtRZ = two * (deta_v * ERZ + eta_v * dERZ)

            dgR += wV * dtRZ
            dgZ += -wV * (dtRR + dtpp)
            r_dtRZ = r * dtRZ
            dgRR += wV * r_dtRZ
            dgRZ += -wV * (r * (dtRR - dtZZ))
            dgZZ += -wV * r_dtRZ

            diss_visc = tRR * ERR + tZZ * EZZ + tpp * Epp + two * tRZ * ERZ
            ddiss_visc = dtRR * ERR + tRR * dERR + dtZZ * EZZ + tZZ * dEZZ +
                         dtpp * Epp + tpp * dEpp + two * (dtRZ * ERZ + tRZ * dERZ)
            dg_st += wV * (ddiss_visc - (diss_visc / Tv) * dTv) / Tv
        elseif has_zb
            zb_v, dzb_v = _eval_sdc_coeff_dual(d.zeta_b, "zeta_b", z_dual, sym, R)
            trE = two * pZ
            dtrE = two * dpZ
            dgZ += -wV * two * (dzb_v * trE + zb_v * dtrE)
            trE_over_T = trE / Tv
            dg_st += wV *
                     (dzb_v * trE * trE_over_T +
                      zb_v * trE_over_T * (two * dtrE - trE_over_T * dTv))
        end

        if has_al
            al_v, dal_v = _eval_sdc_coeff_dual(d.alpha, "alpha", z_dual, sym, R)
            Q = r * (vpR * pZ - vpZ * pR)
            dQ = r * (dvpR * pZ + vpR * dpZ - dvpZ * pR - vpZ * dpR)
            wu = convert(R, W_u[i, j])
            c_u = wu * al_v * Q
            dc_u = wu * (dal_v * Q + al_v * dQ)
            dgR += dc_u * vpZ + c_u * dvpZ
            dgZ += -(dc_u * vpR + c_u * dvpR)
            q_over_T = Q / Tv
            dg_st += convert(R, W_w[i, j]) *
                     (dal_v * Q * q_over_T + al_v * q_over_T * (two * dQ - q_over_T * dTv))
        end

        sc.G_R[i, j] = dgR
        sc.G_Z[i, j] = dgZ
        if has_eta
            sc.G_RR[i, j] = dgRR
            sc.G_RZ[i, j] = dgRZ
            sc.G_ZZ[i, j] = dgZZ
        end
        sc.G_st[i, j] = dg_st
    end

    return _assemble_sdc_tendency!(out_stilde, out_varpi, fs_f, fs_d, dw, scale_R, sc)
end

function _add_metriplectic_residual!(
        r_m, r_stilde, r_varpi, model::MetriplecticMHDPotential{T},
        d::StateDependentClosure, dw::_StateDepWorkspace{T},
        m, stilde, varpi, phi, H_m_hat, T_hat, w, ::Type{R}
) where {T, R}
    sc = _get_sdc_scratch(dw, model, R)
    return _eval_sdc_tendency!(
        r_stilde, r_varpi, model.space.dynamical.m, model.space.algebraic.phi,
        model.R_q, model.Z_q, model.inv_R2_q, model.RW_u,
        d, dw, m, stilde, varpi, phi, T_hat, one(R), sc)
end

function _add_metriplectic_jvp!(
        Jv_m, Jv_stilde, Jv_varpi, model::MetriplecticMHDPotential{T},
        d::StateDependentClosure, dw::_StateDepWorkspace{T},
        m, stilde, varpi, phi, H_m_hat, T_hat,
        dm, dstilde, dvarpi, dphi, dH_m_hat, dT_hat, w, ::Type{R}
) where {T, R}
    sc = _get_sdc_scratch(dw, model, R)
    return _eval_sdc_jvp!(
        Jv_stilde, Jv_varpi, model.space.dynamical.m, model.space.algebraic.phi,
        model.R_q, model.Z_q, model.inv_R2_q, model.RW_u,
        d, dw, m, stilde, varpi, phi, T_hat,
        dm, dstilde, dvarpi, dphi, dT_hat, one(R), one(R), sc)
end

function _add_metriplectic_dg_residual!(
        F_m, F_stilde, F_varpi, model::MetriplecticMHDPotential{T},
        d::StateDependentClosure, dw::_StateDepWorkspace{T},
        m_prev, st_prev, vp_prev, p_prev, m_next, st_next, vp_next, p_next,
        phi_mid_pad, H_m_bar_hat, T_bar_hat, dt_R, w, ::Type{R}
) where {T, R}
    sc = _get_sdc_scratch(dw, model, R)
    half = inv(convert(R, 2))
    _mt_midpoint_pair!(sc.vp_mid, sc.phi_mid, vp_prev, vp_next, p_prev, p_next, half)
    return _eval_sdc_tendency!(
        F_stilde, F_varpi, model.space.dynamical.m, model.space.algebraic.phi,
        model.R_q, model.Z_q, model.inv_R2_q, model.RW_u,
        d, dw, w.m_mid, w.st_mid, sc.vp_mid, sc.phi_mid, T_bar_hat, -dt_R, sc)
end

function _add_metriplectic_dg_jvp!(
        Jv_m, Jv_stilde, Jv_varpi, model::MetriplecticMHDPotential{T},
        d::StateDependentClosure, dw::_StateDepWorkspace{T},
        m_prev, st_prev, vp_prev, p_prev, m_next, st_next, vp_next, p_next,
        phi_mid_pad, H_m_bar_hat, T_bar_hat,
        dm, dstilde, dvarpi, dphi, dH_m_bar_hat, dT_bar_hat, dt_R, w, ::Type{R}
) where {T, R}
    sc = _get_sdc_scratch(dw, model, R)
    half = inv(convert(R, 2))
    _mt_midpoint_pair!(sc.vp_mid, sc.phi_mid, vp_prev, vp_next, p_prev, p_next, half)
    return _eval_sdc_jvp!(
        Jv_stilde, Jv_varpi, model.space.dynamical.m, model.space.algebraic.phi,
        model.R_q, model.Z_q, model.inv_R2_q, model.RW_u,
        d, dw, w.m_mid, w.st_mid, sc.vp_mid, sc.phi_mid, T_bar_hat,
        dm, dstilde, dvarpi, dphi, dT_bar_hat, half, -dt_R, sc)
end

# ---------------------------------------------------------------------------
# 4. ConvexDissipationPotential (Non-quadratic GENERIC & SOL flux limiter)
# ---------------------------------------------------------------------------

struct _SOLFluxLimiter{T <: AbstractFloat}
    kappa::T
    alpha_fs::T
end

@inline _sol_pack(::Val{:pot}, pot, JR, JZ, dJR, dJZ) = pot
@inline _sol_pack(::Val{:flux}, pot, JR, JZ, dJR, dJZ) = (JR, JZ)
@inline _sol_pack(::Val{:jvp}, pot, JR, JZ, dJR, dJZ) = (JR, JZ, dJR, dJZ)

@inline function _sol_dir_norm_sc(XR::R, XZ::R, sX::R) where {R <: AbstractFloat}
    vR = XR / sX
    vZ = XZ / sX
    vn = hypot(vR, vZ)
    m_sX, e_sX = _sd_sc(sX)
    m_vn, e_vn = _sd_sc(vn)
    m_vR, e_vR = _sd_div_sc(_sd_sc(XR)..., m_sX, e_sX)
    m_vZ, e_vZ = _sd_div_sc(_sd_sc(XZ)..., m_sX, e_sX)
    m_uR, e_uR = _sd_div_sc(m_vR, e_vR, m_vn, e_vn)
    m_uZ, e_uZ = _sd_div_sc(m_vZ, e_vZ, m_vn, e_vn)
    m_X, e_X = _sd_mul_sc(m_sX, e_sX, m_vn, e_vn)
    return m_uR, e_uR, m_uZ, e_uZ, m_X, e_X
end

function _sol_scaled_eval(
        kappa::R, alpha_fs::R,
        XR::R, XZ::R, dXR::R, dXZ::R,
        nv::R, dnv::R, Tv::R, dTv::R,
        ::Val{MODE}
) where {R <: AbstractFloat, MODE}
    if !(Tv > zero(R) && nv > zero(R)) || isnan(XR) || isnan(XZ)
        nanR = convert(R, NaN)
        return _sol_pack(Val(MODE), nanR, nanR, nanR, nanR, nanR)
    end
    if iszero(kappa)
        z0 = zero(R)
        return _sol_pack(Val(MODE), z0, z0, z0, z0, z0)
    end
    sX = max(abs(XR), abs(XZ))
    if !isfinite(Tv) || !isfinite(nv)
        if isinf(Tv)
            z0 = zero(R)
            if iszero(sX)
                dJR = isnan(dXR) ? dXR : (iszero(dXR) ? z0 : copysign(R(Inf), dXR))
                dJZ = isnan(dXZ) ? dXZ : (iszero(dXZ) ? z0 : copysign(R(Inf), dXZ))
                return _sol_pack(Val(MODE), z0, z0, z0, dJR, dJZ)
            end
            all_dz0 = iszero(dXR) && iszero(dXZ) && iszero(dnv) && iszero(dTv)
            if isinf(sX)
                uR0, uZ0 = _sd_inf_dir(XR, XZ)
                JR = iszero(uR0) ? z0 : copysign(R(Inf), uR0)
                JZ = iszero(uZ0) ? z0 : copysign(R(Inf), uZ0)
                dJR = all_dz0 ? z0 : (iszero(uR0) && iszero(dXR) ? z0 : convert(R, NaN))
                dJZ = all_dz0 ? z0 : (iszero(uZ0) && iszero(dXZ) ? z0 : convert(R, NaN))
            else
                JR = iszero(XR) ? z0 : copysign(R(Inf), XR)
                JZ = iszero(XZ) ? z0 : copysign(R(Inf), XZ)
                dJR = all_dz0 ? z0 : (iszero(XR) && iszero(dXR) ? z0 : convert(R, NaN))
                dJZ = all_dz0 ? z0 : (iszero(XZ) && iszero(dXZ) ? z0 : convert(R, NaN))
            end
            return _sol_pack(Val(MODE), R(Inf), JR, JZ, dJR, dJZ)
        else
            # nv = Inf with finite Tv > 0 -> beta = 0, D = 1 (pure Fourier limit)
            m_k, e_k = _sd_sc(kappa)
            m_T, e_T = _sd_sc(Tv)
            m_kT2, e_kT2 = _sd_mul_sc(m_k, e_k, _sd_mul_sc(m_T, e_T, m_T, e_T)...)
            z0 = zero(R)
            if iszero(sX)
                dJR = MODE === :jvp ?
                      _sd_unsc(_sd_mul_sc(m_kT2, e_kT2, _sd_sc(dXR)...)...) : z0
                dJZ = MODE === :jvp ?
                      _sd_unsc(_sd_mul_sc(m_kT2, e_kT2, _sd_sc(dXZ)...)...) : z0
                return _sol_pack(Val(MODE), z0, z0, z0, dJR, dJZ)
            elseif isinf(sX)
                uR0, uZ0 = _sd_inf_dir(XR, XZ)
                JR = iszero(uR0) ? z0 : copysign(R(Inf), uR0)
                JZ = iszero(uZ0) ? z0 : copysign(R(Inf), uZ0)
                dJR = iszero(uR0) ? z0 : convert(R, NaN)
                dJZ = iszero(uZ0) ? z0 : convert(R, NaN)
                return _sol_pack(Val(MODE), R(Inf), JR, JZ, dJR, dJZ)
            end
            _, _, _, _, m_X, e_X = _sol_dir_norm_sc(XR, XZ, sX)
            pot = z0
            if MODE === :pot
                m_X2, e_X2 = _sd_mul_sc(m_X, e_X, m_X, e_X)
                m_pot, e_pot = _sd_mul_sc(m_kT2, e_kT2, m_X2, e_X2)
                pot = _sd_unsc(m_pot, (iszero(m_pot) || !isfinite(m_pot)) ? 0 : e_pot - 1)
            end
            m_JR, e_JR = _sd_mul_sc(m_kT2, e_kT2, _sd_sc(XR)...)
            m_JZ, e_JZ = _sd_mul_sc(m_kT2, e_kT2, _sd_sc(XZ)...)
            JR = _sd_unsc(m_JR, e_JR)
            JZ = _sd_unsc(m_JZ, e_JZ)
            dJR = z0
            dJZ = z0
            if MODE === :jvp
                m_dTT, e_dTT = _sd_div_sc(_sd_sc(dTv)..., m_T, e_T)
                m_2dTT, e_2dTT = (iszero(m_dTT) || !isfinite(m_dTT)) ? (m_dTT, 0) :
                                 (m_dTT, e_dTT + 1)
                m_dJR, e_dJR = _sd_add_sc(
                    _sd_mul_sc(m_2dTT, e_2dTT, m_JR, e_JR)...,
                    _sd_mul_sc(m_kT2, e_kT2, _sd_sc(dXR)...)...)
                m_dJZ, e_dJZ = _sd_add_sc(
                    _sd_mul_sc(m_2dTT, e_2dTT, m_JZ, e_JZ)...,
                    _sd_mul_sc(m_kT2, e_kT2, _sd_sc(dXZ)...)...)
                dJR = _sd_unsc(m_dJR, e_dJR)
                dJZ = _sd_unsc(m_dJZ, e_dJZ)
            end
            return _sol_pack(Val(MODE), pot, JR, JZ, dJR, dJZ)
        end
    end
    if iszero(sX)
        z0 = zero(R)
        if MODE === :jvp
            m_k, e_k = _sd_sc(kappa)
            m_T, e_T = _sd_sc(Tv)
            m_kT2, e_kT2 = _sd_mul_sc(m_k, e_k, _sd_mul_sc(m_T, e_T, m_T, e_T)...)
            dJR = _sd_unsc(_sd_mul_sc(m_kT2, e_kT2, _sd_sc(dXR)...)...)
            dJZ = _sd_unsc(_sd_mul_sc(m_kT2, e_kT2, _sd_sc(dXZ)...)...)
            return _sol_pack(Val(:jvp), z0, z0, z0, dJR, dJZ)
        end
        return _sol_pack(Val(MODE), z0, z0, z0, z0, z0)
    end
    m_a, e_a = _sd_sc(alpha_fs)
    m_n, e_n = _sd_sc(nv)
    m_T, e_T = _sd_sc(Tv)
    m_sT, e_sT = _sd_sqrt_sc(m_T, e_T)
    m_an, e_an = _sd_mul_sc(m_a, e_a, m_n, e_n)
    m_T32, e_T32 = _sd_mul_sc(m_T, e_T, m_sT, e_sT)
    m_qfs, e_qfs = _sd_mul_sc(m_an, e_an, m_T32, e_T32)
    if isinf(sX)
        uR0, uZ0 = _sd_inf_dir(XR, XZ)
        m_JR, e_JR = _sd_mul_sc(m_qfs, e_qfs, _sd_sc(uR0)...)
        m_JZ, e_JZ = _sd_mul_sc(m_qfs, e_qfs, _sd_sc(uZ0)...)
        JR = _sd_unsc(m_JR, e_JR)
        JZ = _sd_unsc(m_JZ, e_JZ)
        dJR = zero(R)
        dJZ = zero(R)
        if MODE === :jvp
            m_dnn, e_dnn = _sd_div_sc(_sd_sc(dnv)..., m_n, e_n)
            m_dTT, e_dTT = _sd_div_sc(_sd_sc(dTv)..., m_T, e_T)
            m_32dT, e_32dT = _sd_mul_sc(_sd_sc(convert(R, 1.5))..., m_dTT, e_dTT)
            m_dlog, e_dlog = _sd_add_sc(m_dnn, e_dnn, m_32dT, e_32dT)
            dJR = _sd_unsc(_sd_mul_sc(m_dlog, e_dlog, m_JR, e_JR)...)
            dJZ = _sd_unsc(_sd_mul_sc(m_dlog, e_dlog, m_JZ, e_JZ)...)
        end
        return _sol_pack(Val(MODE), R(Inf), JR, JZ, dJR, dJZ)
    end

    m_uR, e_uR, m_uZ, e_uZ, m_X, e_X = _sol_dir_norm_sc(XR, XZ, sX)
    m_k, e_k = _sd_sc(kappa)
    m_kT2, e_kT2 = _sd_mul_sc(m_k, e_k, _sd_mul_sc(m_T, e_T, m_T, e_T)...)
    m_beta, e_beta = _sd_div_sc(_sd_mul_sc(m_k, e_k, m_sT, e_sT)..., m_an, e_an)
    m_tau, e_tau = _sd_mul_sc(m_beta, e_beta, m_X, e_X)

    if e_tau <= 0
        tau_f = ldexp(m_tau, e_tau)
        D = sqrt(one(R) + tau_f * tau_f)
        if MODE === :pot
            m_X2, e_X2 = _sd_mul_sc(m_X, e_X, m_X, e_X)
            m_pot, e_pot = _sd_div_sc(
                _sd_mul_sc(m_kT2, e_kT2, m_X2, e_X2)..., _sd_sc(D + one(R))...)
            return _sol_pack(
                Val(:pot), _sd_unsc(m_pot, e_pot), zero(R), zero(R), zero(R), zero(R))
        end
        m_D, e_D = _sd_sc(D)
        m_cX, e_cX = _sd_div_sc(m_kT2, e_kT2, m_D, e_D)
        m_Jmag, e_Jmag = _sd_mul_sc(m_cX, e_cX, m_X, e_X)
        m_eta, e_eta = _sd_sc(inv(D))
        m_hu, e_hu = _sd_div_sc(m_tau, e_tau, m_D, e_D)
    else
        w = ldexp(inv(m_tau), -e_tau)
        D_scaled = sqrt(w * w + one(R))
        if MODE === :pot
            m_pot, e_pot = _sd_div_sc(
                _sd_mul_sc(m_qfs, e_qfs, m_X, e_X)..., _sd_sc(D_scaled + w)...)
            return _sol_pack(
                Val(:pot), _sd_unsc(m_pot, e_pot), zero(R), zero(R), zero(R), zero(R))
        end
        m_Ds, e_Ds = _sd_sc(D_scaled)
        m_Jmag, e_Jmag = _sd_div_sc(m_qfs, e_qfs, m_Ds, e_Ds)
        m_cX, e_cX = _sd_div_sc(m_Jmag, e_Jmag, m_X, e_X)
        m_w, e_w = _sd_div_sc(_sd_sc(one(R))..., m_tau, e_tau)
        m_eta, e_eta = _sd_div_sc(m_w, e_w, m_Ds, e_Ds)
        m_hu, e_hu = _sd_sc(inv(D_scaled))
    end

    m_JR, e_JR = _sd_zmul_sc(m_Jmag, e_Jmag, m_uR, e_uR)
    m_JZ, e_JZ = _sd_zmul_sc(m_Jmag, e_Jmag, m_uZ, e_uZ)
    JR = _sd_unsc(m_JR, e_JR)
    JZ = _sd_unsc(m_JZ, e_JZ)
    if MODE !== :jvp
        return _sol_pack(Val(MODE), zero(R), JR, JZ, zero(R), zero(R))
    end
    m_eta2, e_eta2 = _sd_mul_sc(m_eta, e_eta, m_eta, e_eta)
    m_hu2, e_hu2 = _sd_mul_sc(m_hu, e_hu, m_hu, e_hu)
    m_dnn, e_dnn = _sd_div_sc(_sd_sc(dnv)..., m_n, e_n)
    m_dTT, e_dTT = _sd_div_sc(_sd_sc(dTv)..., m_T, e_T)
    coef_T = convert(R, 1.5) + convert(R, 0.5) * _sd_unsc(m_eta2, e_eta2)
    m_dlog, e_dlog = _sd_add_sc(
        _sd_mul_sc(m_hu2, e_hu2, m_dnn, e_dnn)...,
        _sd_mul_sc(_sd_sc(coef_T)..., m_dTT, e_dTT)...)
    m_c_eta2, e_c_eta2 = _sd_mul_sc(m_cX, e_cX, m_eta2, e_eta2)
    m_c_hu2, e_c_hu2 = _sd_mul_sc(m_cX, e_cX, m_hu2, e_hu2)
    m_XR, e_XR = _sd_sc(XR)
    m_XZ, e_XZ = _sd_sc(XZ)
    m_dXR, e_dXR = _sd_sc(dXR)
    m_dXZ, e_dXZ = _sd_sc(dXZ)
    m_det, e_det = _sd_det_sc(m_XZ, e_XZ, m_dXR, e_dXR, m_XR, e_XR, m_dXZ, e_dXZ)
    m_pp, e_pp = _sd_div_sc(m_det, e_det, m_X, e_X)
    m_chp, e_chp = _sd_mul_sc(m_c_hu2, e_c_hu2, m_pp, e_pp)
    m_dXR_term, e_dXR_term = _sd_add_sc(
        _sd_mul_sc(m_c_eta2, e_c_eta2, m_dXR, e_dXR)...,
        _sd_mul_sc(m_chp, e_chp, m_uZ, e_uZ)...)
    m_dXZ_term, e_dXZ_term = _sd_add_sc(
        _sd_mul_sc(m_c_eta2, e_c_eta2, m_dXZ, e_dXZ)...,
        _sd_mul_sc(m_chp, e_chp, -m_uR, e_uR)...)
    m_dJR, e_dJR = _sd_add_sc(
        _sd_mul_sc(m_dlog, e_dlog, m_JR, e_JR)..., m_dXR_term, e_dXR_term)
    m_dJZ, e_dJZ = _sd_add_sc(
        _sd_mul_sc(m_dlog, e_dlog, m_JZ, e_JZ)..., m_dXZ_term, e_dXZ_term)
    return _sol_pack(
        Val(:jvp), zero(R), JR, JZ, _sd_unsc(m_dJR, e_dJR), _sd_unsc(m_dJZ, e_dJZ))
end

function _sol_dual_eval(
        kappa::R, alpha_fs::R,
        XR::R, XZ::R, dXR::R, dXZ::R,
        nv::R, dnv::R, Tv::R, dTv::R,
        ::Val{MODE}
) where {R <: Real, MODE}
    if !(Tv > zero(R) && nv > zero(R)) || isnan(XR) || isnan(XZ)
        nanR = convert(R, NaN)
        return _sol_pack(Val(MODE), nanR, nanR, nanR, nanR, nanR)
    end
    if iszero(kappa)
        z0 = zero(R)
        return _sol_pack(Val(MODE), z0, z0, z0, z0, z0)
    end
    sqrtT = sqrt(Tv)
    beta = (kappa * sqrtT) / (alpha_fs * nv)
    bx = beta * XR
    bz = beta * XZ
    if abs(bx) <= one(R) && abs(bz) <= one(R)
        D = sqrt(one(R) + bx * bx + bz * bz)
        kT = kappa * Tv
        kT_D = kT / D
        pot = MODE === :pot ? (kT / (D + one(R))) * (Tv * (XR * XR + XZ * XZ)) : zero(R)
        JR = kT_D * (Tv * XR)
        JZ = kT_D * (Tv * XZ)
        if MODE !== :jvp
            return _sol_pack(Val(MODE), pot, JR, JZ, zero(R), zero(R))
        end
        invD = inv(D)
        eta2 = invD * invD
        hat_uR = bx * invD
        hat_uZ = bz * invD
        hat_u2 = hat_uR * hat_uR + hat_uZ * hat_uZ
        half = inv(convert(R, 2))
        dlog = hat_u2 * (dnv / nv) + (convert(R, 3) * half + half * eta2) * (dTv / Tv)
        dX_eff_R = dXR * (eta2 + hat_uZ * hat_uZ) - (hat_uR * hat_uZ) * dXZ
        dX_eff_Z = dXZ * (eta2 + hat_uR * hat_uR) - (hat_uR * hat_uZ) * dXR
        dJR = dlog * JR + kT_D * (Tv * dX_eff_R)
        dJZ = dlog * JZ + kT_D * (Tv * dX_eff_Z)
        return _sol_pack(Val(:jvp), pot, JR, JZ, dJR, dJZ)
    else
        q_fs = (alpha_fs * nv) * (Tv * sqrtT)
        sX = hypot(XR, XZ)
        uR0 = XR / sX
        uZ0 = XZ / sX
        u = hypot(bx, bz)
        w = inv(u)
        D_s = hypot(w, one(R))
        pot = MODE === :pot ? (q_fs * sX) / (D_s + w) : zero(R)
        q_Ds = q_fs / D_s
        JR = q_Ds * uR0
        JZ = q_Ds * uZ0
        if MODE !== :jvp
            return _sol_pack(Val(MODE), pot, JR, JZ, zero(R), zero(R))
        end
        invDs = inv(D_s)
        eta = w * invDs
        eta2 = eta * eta
        hu2 = invDs * invDs
        half = inv(convert(R, 2))
        dlog = hu2 * (dnv / nv) + (convert(R, 3) * half + half * eta2) * (dTv / Tv)
        dXR_s = dXR / sX
        dXZ_s = dXZ / sX
        p_perp_s = uZ0 * dXR_s - uR0 * dXZ_s
        dJR = dlog * JR + q_Ds * (eta2 * dXR_s + hu2 * p_perp_s * uZ0)
        dJZ = dlog * JZ + q_Ds * (eta2 * dXZ_s - hu2 * p_perp_s * uR0)
        return _sol_pack(Val(:jvp), pot, JR, JZ, dJR, dJZ)
    end
end

@inline function (lim::_SOLFluxLimiter)(X::NTuple{2, R}, z) where {R <: Real}
    kappa = convert(R, lim.kappa)
    alpha_fs = convert(R, lim.alpha_fs)
    Tv = convert(R, z.T)
    nv = convert(R, z.n)
    z0 = zero(R)
    if R <: AbstractFloat
        return _sol_scaled_eval(
            kappa, alpha_fs, X[1], X[2], z0, z0, nv, z0, Tv, z0, Val(:pot))
    end
    return _sol_dual_eval(kappa, alpha_fs, X[1], X[2], z0, z0, nv, z0, Tv, z0, Val(:pot))
end

@inline function _sol_flux(lim::_SOLFluxLimiter, X::NTuple{2, R}, z) where {R <: Real}
    kappa = convert(R, lim.kappa)
    alpha_fs = convert(R, lim.alpha_fs)
    Tv = convert(R, z.T)
    nv = convert(R, z.n)
    z0 = zero(R)
    if R <: AbstractFloat
        return _sol_scaled_eval(
            kappa, alpha_fs, X[1], X[2], z0, z0, nv, z0, Tv, z0, Val(:flux))
    end
    return _sol_dual_eval(kappa, alpha_fs, X[1], X[2], z0, z0, nv, z0, Tv, z0, Val(:flux))
end

@inline function _sol_flux_jvp(
        lim::_SOLFluxLimiter,
        XR::R, XZ::R, dXR::R, dXZ::R,
        nv::R, dnv::R, Tv::R, dTv::R
) where {R <: Real}
    kappa = convert(R, lim.kappa)
    alpha_fs = convert(R, lim.alpha_fs)
    if R <: AbstractFloat
        return _sol_scaled_eval(
            kappa, alpha_fs, XR, XZ, dXR, dXZ, nv, dnv, Tv, dTv, Val(:jvp))
    end
    return _sol_dual_eval(kappa, alpha_fs, XR, XZ, dXR, dXZ, nv, dnv, Tv, dTv, Val(:jvp))
end

@doc raw"""
    ConvexDissipationPotential(; kappa, alpha_fs)
    ConvexDissipationPotential(kappa::Real, alpha_fs::Real)
    ConvexDissipationPotential{T}(kappa, alpha_fs)
    ConvexDissipationPotential(potential; gradient = nothing)

Non-quadratic GENERIC dissipation potential operator ``\Xi^*(\vec{X}; z)`` for
[`MetriplecticMHDPotential`](@ref) acting on the energy-degenerate heat affinity
``\mathcal{B}_F = \nabla(F_{\tilde{s}} / \bar{T})`` with thermodynamic force
``\mathcal{X}_S = \nabla(1 / \bar{T}) = -\nabla\bar{T} / \bar{T}^2``.

- **Concrete SOL heat-flux limiter** (`ConvexDissipationPotential(; kappa, alpha_fs)` or
  `ConvexDissipationPotential(kappa, alpha_fs)`): implements the smooth strictly convex
  pseudo-Huber potential

```math
\Xi^*_{\mathrm{SOL}}(\vec{X}; n, T) = \frac{q_{\mathrm{fs}}^2}{\kappa T^2}\left(\sqrt{1 + \left(\frac{\kappa T^2 |\vec{X}|}{q_{\mathrm{fs}}}\right)^2} - 1\right), \qquad q_{\mathrm{fs}} = \alpha_{\mathrm{fs}}\,n\,T^{3/2},
```

  which satisfies ``\Xi^*_{\mathrm{SOL}}(0) = 0``, recovers Fourier conduction
  ``\vec{q} = -\kappa\nabla T`` for small gradients, and saturates at the free-streaming
  heat-flux limit ``q_{\mathrm{fs}}`` for steep gradients. Setting ``\kappa = 0`` short-circuits
  bit-for-bit to ideal dynamics.
- **Custom potential** (`ConvexDissipationPotential(potential; gradient = nothing)`): wraps any
  callable `potential(X, z)` taking `X = (XR, XZ)` and local state `z = (; R, Z, m, stilde,
  varpi, phi, n, T)` (with optional analytic `gradient(X, z) -> (JR, JZ)`). Calling
  `op(X, z)` evaluates ``\Xi^*(X, z)``. When `gradient === nothing`, `potential(X, z)` must
  accept generic `NTuple{2, Number}` forces and generic `Number` state fields (internal scalar
  dual numbers in `residual!`/`dg_residual!` and hyperdual numbers in `jvp!`/`dg_jvp!`);
  constant callbacks returning ordinary `Real` scalars remain valid. Supplying an analytic
  `gradient` moves the dual-input requirement from `potential` to `gradient` (called with plain
  scalars in `residual!`/`dg_residual!` and internal scalar dual `Number`s in
  `jvp!`/`dg_jvp!`). Workspace setup checks these signatures and throws an `ArgumentError` if a
  required callback rejects dual or hyperdual inputs. Inside custom potentials, avoid literal
  negative integer powers such as `a^(-2)` (which lower via `Base.literal_pow` to `inv(a)^2`
  and can overflow mixed tangents at extreme scales); bind an integer variable instead
  (`n = -2; a^n`) to dispatch to the scaled integer-power path.

Under isolated closed-system boundaries (`wall_bc = :isolated`), every potential satisfies
exact discrete energy conservation ``\dot{H}_h = 0`` and mass conservation ``\dot{M}_h = 0``
(and ``\Delta H_h = \Delta M_h = 0`` under [`DiscreteGradient`](@ref)), and nonnegative
convex potentials with ``\Xi^*(0) = 0`` satisfy ``\dot{S}_h \ge 0``. Under
`wall_bc = :dirichlet`, any active potential pins boundary DOFs of ``\tilde{s}`` to their
`FieldSpace.lift` background values (fixed-temperature heat exchange at the wall), keeping
mass conserved while total energy and entropy are no longer closed-system invariants.
"""
struct ConvexDissipationPotential{P, G} <: AbstractMetriplecticDissipation
    potential::P
    gradient::G
    function ConvexDissipationPotential{T}(kappa, alpha_fs) where {T <: AbstractFloat}
        isconcretetype(T) || throw(ArgumentError(
            "ConvexDissipationPotential: type parameter T must be a concrete AbstractFloat type, got $T"))
        k_T = _validate_toroidal_diss_coeff("ConvexDissipationPotential", "kappa", kappa, T)
        a_T = _validate_relax_pos_real("ConvexDissipationPotential", "alpha_fs", alpha_fs, T)
        lim = _SOLFluxLimiter{T}(k_T, a_T)
        return new{_SOLFluxLimiter{T}, Nothing}(lim, nothing)
    end
    function ConvexDissipationPotential(potential; gradient = nothing)
        if !_is_callable_nonscalar(potential)
            throw(ArgumentError(
                "ConvexDissipationPotential: potential must be a callable potential(X, z), got $(repr(potential))"))
        end
        if gradient !== nothing && !_is_callable_nonscalar(gradient)
            throw(ArgumentError(
                "ConvexDissipationPotential: gradient must be nothing or a callable gradient(X, z), got $(repr(gradient))"))
        end
        return new{typeof(potential), typeof(gradient)}(potential, gradient)
    end
end

function ConvexDissipationPotential(kappa::Real, alpha_fs::Real)
    if kappa isa Bool || !isfinite(kappa) || kappa < 0
        throw(ArgumentError(
            "ConvexDissipationPotential: kappa must be a finite Real >= 0 (not Bool), got $(repr(kappa))"))
    end
    if alpha_fs isa Bool || !isfinite(alpha_fs) || alpha_fs <= 0
        throw(ArgumentError(
            "ConvexDissipationPotential: alpha_fs must be a finite positive Real (not Bool), got $(repr(alpha_fs))"))
    end
    k_f = kappa isa AbstractFloat ? kappa : float(kappa)
    a_f = alpha_fs isa AbstractFloat ? alpha_fs : float(alpha_fs)
    if !(k_f isa AbstractFloat) || !(a_f isa AbstractFloat)
        throw(ArgumentError(
            "ConvexDissipationPotential: float(kappa) and float(alpha_fs) must be AbstractFloats"))
    end
    T = promote_type(typeof(k_f), typeof(a_f))
    return ConvexDissipationPotential{T}(kappa, alpha_fs)
end

function ConvexDissipationPotential(; kappa, alpha_fs)
    return ConvexDissipationPotential(kappa, alpha_fs)
end

(d::ConvexDissipationPotential)(X::NTuple{2, Real}, z) = d.potential(X, z)

Base.eltype(::ConvexDissipationPotential{_SOLFluxLimiter{T}, Nothing}) where {T} = T
Base.eltype(::Type{<:ConvexDissipationPotential{_SOLFluxLimiter{T}, Nothing}}) where {T} = T
function Base.:(==)(a::ConvexDissipationPotential, b::ConvexDissipationPotential)
    a.potential == b.potential && a.gradient == b.gradient
end
function Base.hash(a::ConvexDissipationPotential, h::UInt)
    hash(a.gradient, hash(a.potential, hash(:ConvexDissipationPotential, h)))
end

@inline function _has_active_metriplectic_dissipation(
        d::ConvexDissipationPotential{_SOLFluxLimiter{T}, Nothing}) where {T}
    return !iszero(d.potential.kappa)
end
@inline _has_active_metriplectic_dissipation(::ConvexDissipationPotential) = true
@inline function _pins_wall_stilde(
        d::ConvexDissipationPotential{_SOLFluxLimiter{T}, Nothing}) where {T}
    return !iszero(d.potential.kappa)
end
@inline _pins_wall_stilde(::ConvexDissipationPotential) = true

function _adapt_metriplectic_dissipation(
        d::ConvexDissipationPotential{_SOLFluxLimiter{S}, Nothing},
        ::Type{T}, pR::Int, pZ::Int
) where {S <: AbstractFloat, T <: AbstractFloat}
    k_T = _validate_toroidal_diss_coeff("ConvexDissipationPotential", "kappa", d.potential.kappa, T)
    a_T = _validate_relax_pos_real(
        "ConvexDissipationPotential", "alpha_fs", d.potential.alpha_fs, T)
    return ConvexDissipationPotential{T}(k_T, a_T)
end

function _adapt_metriplectic_dissipation(
        d::ConvexDissipationPotential, ::Type{T}, pR::Int, pZ::Int
) where {T <: AbstractFloat}
    return d
end

@inline function _cdp_state_tuple(R_val, Z_val, mv, stv, vpv, pv, nv, Tv)
    return (;
        R = R_val, Z = Z_val, m = mv, stilde = stv, varpi = vpv, phi = pv, n = nv, T = Tv)
end

@inline function _eval_potential_flux(
        d::ConvexDissipationPotential{_SOLFluxLimiter{S}, Nothing},
        X::NTuple{2, R}, z
) where {S, R <: Real}
    return _sol_flux(d.potential, X, z)
end

@inline function _eval_potential_flux(
        d::ConvexDissipationPotential{P, Nothing},
        X::NTuple{2, R}, z
) where {P, R <: Real}
    z0 = zero(R)
    z_d = _cdp_state_tuple(
        _ScalarDual{R}(z.R, z0), _ScalarDual{R}(z.Z, z0),
        _ScalarDual{R}(z.m, z0), _ScalarDual{R}(z.stilde, z0),
        _ScalarDual{R}(z.varpi, z0), _ScalarDual{R}(z.phi, z0),
        _ScalarDual{R}(z.n, z0), _ScalarDual{R}(z.T, z0)
    )
    r1 = convert(_ScalarDual{R}, d.potential(
        (
            _ScalarDual{R}(X[1], one(R)), _ScalarDual{R}(X[2], z0)), z_d))
    r2 = convert(_ScalarDual{R}, d.potential(
        (
            _ScalarDual{R}(X[1], z0), _ScalarDual{R}(X[2], one(R))), z_d))
    return r1.deriv, r2.deriv
end

@inline function _eval_potential_flux(
        d::ConvexDissipationPotential{P, G},
        X::NTuple{2, R}, z
) where {P, G, R <: Real}
    JR, JZ = d.gradient(X, z)
    return convert(R, JR), convert(R, JZ)
end

@inline function _eval_potential_flux_jvp(
        d::ConvexDissipationPotential{_SOLFluxLimiter{S}, Nothing},
        XR::R, XZ::R, dXR::R, dXZ::R,
        r::R, z_coord::R, mv::R, dmv::R, stv::R, dstv::R,
        vpv::R, dvpv::R, pv::R, dpv::R, nv::R, dnv::R, Tv::R, dTv::R
) where {S, R <: Real}
    return _sol_flux_jvp(d.potential, XR, XZ, dXR, dXZ, nv, dnv, Tv, dTv)
end

@inline function _eval_potential_flux_jvp(
        d::ConvexDissipationPotential{P, Nothing},
        XR::R, XZ::R, dXR::R, dXZ::R,
        r::R, z_coord::R, mv::R, dmv::R, stv::R, dstv::R,
        vpv::R, dvpv::R, pv::R, dpv::R, nv::R, dnv::R, Tv::R, dTv::R
) where {P, R <: Real}
    z0 = zero(R)
    z_h = _cdp_state_tuple(
        _ScalarDual2{R}(r, z0, z0, z0),
        _ScalarDual2{R}(z_coord, z0, z0, z0),
        _ScalarDual2{R}(mv, z0, dmv, z0),
        _ScalarDual2{R}(stv, z0, dstv, z0),
        _ScalarDual2{R}(vpv, z0, dvpv, z0),
        _ScalarDual2{R}(pv, z0, dpv, z0),
        _ScalarDual2{R}(nv, z0, dnv, z0),
        _ScalarDual2{R}(Tv, z0, dTv, z0)
    )
    res1 = convert(
        _ScalarDual2{R},
        d.potential(
            (_ScalarDual2{R}(XR, one(R), dXR, z0), _ScalarDual2{R}(XZ, z0, dXZ, z0)), z_h))
    res2 = convert(
        _ScalarDual2{R},
        d.potential(
            (_ScalarDual2{R}(XR, z0, dXR, z0), _ScalarDual2{R}(XZ, one(R), dXZ, z0)), z_h))
    return res1.d1, res2.d1, res1.d12, res2.d12
end

@inline function _eval_potential_flux_jvp(
        d::ConvexDissipationPotential{P, G},
        XR::R, XZ::R, dXR::R, dXZ::R,
        r::R, z_coord::R, mv::R, dmv::R, stv::R, dstv::R,
        vpv::R, dvpv::R, pv::R, dpv::R, nv::R, dnv::R, Tv::R, dTv::R
) where {P, G, R <: Real}
    z0 = zero(R)
    z_d = _cdp_state_tuple(
        _ScalarDual{R}(r, z0),
        _ScalarDual{R}(z_coord, z0),
        _ScalarDual{R}(mv, dmv),
        _ScalarDual{R}(stv, dstv),
        _ScalarDual{R}(vpv, dvpv),
        _ScalarDual{R}(pv, dpv),
        _ScalarDual{R}(nv, dnv),
        _ScalarDual{R}(Tv, dTv)
    )
    JR_d, JZ_d = d.gradient((_ScalarDual{R}(XR, dXR), _ScalarDual{R}(XZ, dXZ)), z_d)
    JR_c = convert(_ScalarDual{R}, JR_d)
    JZ_c = convert(_ScalarDual{R}, JZ_d)
    return JR_c.val, JZ_c.val, JR_c.deriv, JZ_c.deriv
end

struct _ConvexPotScratch{R}
    tmp_qR_f::Matrix{R}
    tmp_qR_d::Matrix{R}
    vp_mid::Matrix{R}
    phi_mid::Matrix{R}
    m_q::Matrix{R}
    st_q::Matrix{R}
    vp_q::Matrix{R}
    phi_q::Matrix{R}
    T_q::Matrix{R}
    T_R::Matrix{R}
    T_Z::Matrix{R}
    dm_q::Matrix{R}
    dst_q::Matrix{R}
    dvp_q::Matrix{R}
    dphi_q::Matrix{R}
    dT_q::Matrix{R}
    dT_R::Matrix{R}
    dT_Z::Matrix{R}
    G00::Matrix{R}
    G10::Matrix{R}
    G01::Matrix{R}
end

function _ConvexPotScratch(
        ::Type{R}, nR_d::Int, nZ_d::Int, nZ_f::Int, Q_R::Int, Q_Z::Int
) where {R}
    return _ConvexPotScratch{R}(
        Matrix{R}(undef, Q_R, nZ_f),
        Matrix{R}(undef, Q_R, nZ_d),
        Matrix{R}(undef, nR_d, nZ_d),
        Matrix{R}(undef, nR_d, nZ_d),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z)
    )
end

struct _ConvexPotWorkspace{T <: AbstractFloat}
    scratch::_ConvexPotScratch{T}
end

@inline function _get_cdp_scratch(
        dw::_ConvexPotWorkspace{T}, model::MetriplecticMHDPotential{T}, ::Type{R}
) where {T, R}
    if R === T
        return dw.scratch
    else
        nR_d, nZ_d = size(model.space.algebraic.phi)
        _, nZ_f = size(model.space.dynamical.m)
        Q_R, Q_Z = size(model.RW_u)
        return _ConvexPotScratch(R, nR_d, nZ_d, nZ_f, Q_R, Q_Z)
    end
end

function _build_metriplectic_workspace(d::ConvexDissipationPotential, model_data)
    fs_d = model_data.fs_dir
    fs_f = model_data.fs_m
    T = eltype(model_data.R_q)
    nR_d, nZ_d = size(fs_d)
    _, nZ_f = size(fs_f)
    Q_R, Q_Z = length(model_data.R_q), length(model_data.Z_q)

    # Probe custom potential/gradient at origin (0, 0) on background state
    if !(d.potential isa _SOLFluxLimiter)
        R0 = model_data.R0
        Z0 = inv(convert(T, 2)) * (model_data.Z_min + model_data.Z_max)
        n_bg = model_data.n_bg
        T_bg = model_data.T_bg
        m_bg = n_bg * (R0 * R0)
        st_bg = m_bg * _specific_entropy_from_nT(n_bg, T_bg, model_data.gamma)
        z_bg = _cdp_state_tuple(R0, Z0, m_bg, st_bg, zero(T), zero(T), n_bg, T_bg)
        X0 = (zero(T), zero(T))
        if !applicable(d.potential, X0, z_bg)
            throw(ArgumentError(
                "ConvexDissipationPotential: potential must accept ((XR, XZ), z), got $(typeof(d.potential))"))
        end
        v0 = d.potential(X0, z_bg)
        if !(v0 isa Real) || v0 isa Bool || !isfinite(v0)
            throw(ArgumentError(
                "ConvexDissipationPotential: potential((0, 0), z) must return a finite Real, got $(repr(v0))"))
        end
        if d.gradient === nothing
            sd0 = _ScalarDual{T}(zero(T), zero(T))
            z_bg_d = _cdp_state_tuple(
                _ScalarDual{T}(R0, zero(T)), _ScalarDual{T}(Z0, zero(T)),
                _ScalarDual{T}(m_bg, zero(T)), _ScalarDual{T}(st_bg, zero(T)),
                sd0, sd0, _ScalarDual{T}(n_bg, zero(T)), _ScalarDual{T}(T_bg, zero(T)))
            X0_d = (sd0, sd0)
            vd = try
                d.potential(X0_d, z_bg_d)
            catch err
                if err isa MethodError
                    throw(ArgumentError(
                        "ConvexDissipationPotential: potential(X, z) must accept generic Number (dual) inputs for residual! differentiation; got MethodError on _ScalarDual{$T}"))
                end
                rethrow()
            end
            if !((vd isa Real && !(vd isa Bool)) || vd isa _ScalarDual)
                throw(ArgumentError(
                    "ConvexDissipationPotential: potential(X, z) must return a Real (not Bool) or dual scalar on dual inputs, got $(typeof(vd))"))
            end
            hd0 = _ScalarDual2{T}(zero(T))
            z_bg_h = _cdp_state_tuple(
                _ScalarDual2{T}(R0), _ScalarDual2{T}(Z0),
                _ScalarDual2{T}(m_bg), _ScalarDual2{T}(st_bg),
                hd0, hd0, _ScalarDual2{T}(n_bg), _ScalarDual2{T}(T_bg))
            X0_h = (hd0, hd0)
            vh = try
                d.potential(X0_h, z_bg_h)
            catch err
                if err isa MethodError
                    throw(ArgumentError(
                        "ConvexDissipationPotential: potential(X, z) must accept generic Number (hyperdual) inputs for JVP differentiation; got MethodError on _ScalarDual2{$T}"))
                end
                rethrow()
            end
            if !((vh isa Real && !(vh isa Bool)) || vh isa _ScalarDual2)
                throw(ArgumentError(
                    "ConvexDissipationPotential: potential(X, z) must return a Real (not Bool) or hyperdual scalar on hyperdual inputs, got $(typeof(vh))"))
            end
        else
            if !applicable(d.gradient, X0, z_bg)
                throw(ArgumentError(
                    "ConvexDissipationPotential: gradient must accept ((XR, XZ), z), got $(typeof(d.gradient))"))
            end
            g0 = d.gradient(X0, z_bg)
            if !(g0 isa Tuple) || length(g0) != 2 || !(g0[1] isa Real) ||
               !(g0[2] isa Real) ||
               g0[1] isa Bool || g0[2] isa Bool || !isfinite(g0[1]) || !isfinite(g0[2])
                throw(ArgumentError(
                    "ConvexDissipationPotential: gradient((0, 0), z) must return a 2-tuple of finite Reals (not Bool), got $(repr(g0))"))
            end
            sd0 = _ScalarDual{T}(zero(T), zero(T))
            z_bg_d = _cdp_state_tuple(
                _ScalarDual{T}(R0, zero(T)), _ScalarDual{T}(Z0, zero(T)),
                _ScalarDual{T}(m_bg, zero(T)), _ScalarDual{T}(st_bg, zero(T)),
                sd0, sd0, _ScalarDual{T}(n_bg, zero(T)), _ScalarDual{T}(T_bg, zero(T)))
            X0_d = (sd0, sd0)
            gd = try
                d.gradient(X0_d, z_bg_d)
            catch err
                if err isa MethodError
                    throw(ArgumentError(
                        "ConvexDissipationPotential: gradient(X, z) must accept generic Number (dual) inputs for JVP differentiation; got MethodError on _ScalarDual{$T}"))
                end
                rethrow()
            end
            if !(gd isa Tuple) || length(gd) != 2 ||
               !((gd[1] isa Real && !(gd[1] isa Bool)) || gd[1] isa _ScalarDual) ||
               !((gd[2] isa Real && !(gd[2] isa Bool)) || gd[2] isa _ScalarDual)
                throw(ArgumentError(
                    "ConvexDissipationPotential: gradient(X, z) must return a 2-tuple of Real (not Bool) or dual scalars on dual inputs, got $(typeof(gd))"))
            end
        end
    end
    return _ConvexPotWorkspace{T}(_ConvexPotScratch(T, nR_d, nZ_d, nZ_f, Q_R, Q_Z))
end

@noinline function _eval_cdp_tendency!(
        out_stilde, fs_f::FieldSpace{T}, fs_d::FieldSpace{T},
        R_q::Vector{T}, Z_q::Vector{T}, inv_R2_q::Vector{T}, W_V::Matrix{T},
        d::ConvexDissipationPotential,
        m_mat, st_mat, vp_mat, phi_mat, T_hat, scale_R::R, sc::_ConvexPotScratch{R}
) where {T, R}
    LinearAlgebra.mul!(sc.tmp_qR_f, fs_f.X0T, m_mat)
    LinearAlgebra.mul!(sc.m_q, sc.tmp_qR_f, fs_f.Y0)
    LinearAlgebra.mul!(sc.tmp_qR_f, fs_f.X0T, st_mat)
    LinearAlgebra.mul!(sc.st_q, sc.tmp_qR_f, fs_f.Y0)

    LinearAlgebra.mul!(sc.tmp_qR_f, fs_f.X0T, T_hat)
    LinearAlgebra.mul!(sc.T_q, sc.tmp_qR_f, fs_f.Y0)
    LinearAlgebra.mul!(sc.T_Z, sc.tmp_qR_f, fs_f.Y1)
    LinearAlgebra.mul!(sc.tmp_qR_f, fs_f.X1T, T_hat)
    LinearAlgebra.mul!(sc.T_R, sc.tmp_qR_f, fs_f.Y0)

    LinearAlgebra.mul!(sc.tmp_qR_d, fs_d.X0T, vp_mat)
    LinearAlgebra.mul!(sc.vp_q, sc.tmp_qR_d, fs_d.Y0)
    LinearAlgebra.mul!(sc.tmp_qR_d, fs_d.X0T, phi_mat)
    LinearAlgebra.mul!(sc.phi_q, sc.tmp_qR_d, fs_d.Y0)

    Q_R, Q_Z = size(sc.T_q)
    @inbounds for j in 1:Q_Z, i in 1:Q_R

        r = convert(R, R_q[i])
        z_coord = convert(R, Z_q[j])
        mv = sc.m_q[i, j]
        stv = sc.st_q[i, j]
        vpv = sc.vp_q[i, j]
        pv = sc.phi_q[i, j]
        nv = mv * convert(R, inv_R2_q[i])
        Tv = sc.T_q[i, j]
        TR = sc.T_R[i, j]
        TZ = sc.T_Z[i, j]

        XR = -(TR / Tv) / Tv
        XZ = -(TZ / Tv) / Tv

        z_loc = _cdp_state_tuple(r, z_coord, mv, stv, vpv, pv, nv, Tv)
        JR, JZ = _eval_potential_flux(d, (XR, XZ), z_loc)

        wV = convert(R, W_V[i, j])
        sc.G10[i, j] = wV * (JR / Tv)
        sc.G01[i, j] = wV * (JZ / Tv)
        sc.G00[i, j] = wV * (XR * JR + XZ * JZ)
    end

    # Entropy tendency: scale_R * (X0 * (G00 * Y0T + G01 * Y1T) + X1 * (G10 * Y0T))
    LinearAlgebra.mul!(sc.tmp_qR_f, sc.G00, fs_f.Y0T)
    LinearAlgebra.mul!(sc.tmp_qR_f, sc.G01, fs_f.Y1T, one(R), one(R))
    LinearAlgebra.mul!(out_stilde, fs_f.X0, sc.tmp_qR_f, scale_R, one(R))
    LinearAlgebra.mul!(sc.tmp_qR_f, sc.G10, fs_f.Y0T)
    LinearAlgebra.mul!(out_stilde, fs_f.X1, sc.tmp_qR_f, scale_R, one(R))
    return nothing
end

@noinline function _eval_cdp_jvp!(
        out_stilde, fs_f::FieldSpace{T}, fs_d::FieldSpace{T},
        R_q::Vector{T}, Z_q::Vector{T}, inv_R2_q::Vector{T}, W_V::Matrix{T},
        d::ConvexDissipationPotential,
        m_mat, st_mat, vp_mat, phi_mat, T_hat,
        dm_mat, dst_mat, dvp_mat, dphi_mat, dT_hat,
        state_scale::R, scale_R::R, sc::_ConvexPotScratch{R}
) where {T, R}
    LinearAlgebra.mul!(sc.tmp_qR_f, fs_f.X0T, m_mat)
    LinearAlgebra.mul!(sc.m_q, sc.tmp_qR_f, fs_f.Y0)
    LinearAlgebra.mul!(sc.tmp_qR_f, fs_f.X0T, st_mat)
    LinearAlgebra.mul!(sc.st_q, sc.tmp_qR_f, fs_f.Y0)
    LinearAlgebra.mul!(sc.tmp_qR_f, fs_f.X0T, T_hat)
    LinearAlgebra.mul!(sc.T_q, sc.tmp_qR_f, fs_f.Y0)
    LinearAlgebra.mul!(sc.T_Z, sc.tmp_qR_f, fs_f.Y1)
    LinearAlgebra.mul!(sc.tmp_qR_f, fs_f.X1T, T_hat)
    LinearAlgebra.mul!(sc.T_R, sc.tmp_qR_f, fs_f.Y0)

    LinearAlgebra.mul!(sc.tmp_qR_f, fs_f.X0T, dm_mat)
    LinearAlgebra.mul!(sc.dm_q, sc.tmp_qR_f, fs_f.Y0)
    LinearAlgebra.mul!(sc.tmp_qR_f, fs_f.X0T, dst_mat)
    LinearAlgebra.mul!(sc.dst_q, sc.tmp_qR_f, fs_f.Y0)
    LinearAlgebra.mul!(sc.tmp_qR_f, fs_f.X0T, dT_hat)
    LinearAlgebra.mul!(sc.dT_q, sc.tmp_qR_f, fs_f.Y0)
    LinearAlgebra.mul!(sc.dT_Z, sc.tmp_qR_f, fs_f.Y1)
    LinearAlgebra.mul!(sc.tmp_qR_f, fs_f.X1T, dT_hat)
    LinearAlgebra.mul!(sc.dT_R, sc.tmp_qR_f, fs_f.Y0)

    LinearAlgebra.mul!(sc.tmp_qR_d, fs_d.X0T, vp_mat)
    LinearAlgebra.mul!(sc.vp_q, sc.tmp_qR_d, fs_d.Y0)
    LinearAlgebra.mul!(sc.tmp_qR_d, fs_d.X0T, phi_mat)
    LinearAlgebra.mul!(sc.phi_q, sc.tmp_qR_d, fs_d.Y0)
    LinearAlgebra.mul!(sc.tmp_qR_d, fs_d.X0T, dvp_mat)
    LinearAlgebra.mul!(sc.dvp_q, sc.tmp_qR_d, fs_d.Y0)
    LinearAlgebra.mul!(sc.tmp_qR_d, fs_d.X0T, dphi_mat)
    LinearAlgebra.mul!(sc.dphi_q, sc.tmp_qR_d, fs_d.Y0)

    two = convert(R, 2)

    Q_R, Q_Z = size(sc.T_q)
    @inbounds for j in 1:Q_Z, i in 1:Q_R

        r = convert(R, R_q[i])
        z_coord = convert(R, Z_q[j])
        inv_r2 = convert(R, inv_R2_q[i])
        mv = sc.m_q[i, j]
        dmv = state_scale * sc.dm_q[i, j]
        stv = sc.st_q[i, j]
        dstv = state_scale * sc.dst_q[i, j]
        vpv = sc.vp_q[i, j]
        dvpv = state_scale * sc.dvp_q[i, j]
        pv = sc.phi_q[i, j]
        dpv = state_scale * sc.dphi_q[i, j]
        nv = mv * inv_r2
        dnv = dmv * inv_r2
        Tv = sc.T_q[i, j]
        dTv = sc.dT_q[i, j]
        TR = sc.T_R[i, j]
        TZ = sc.T_Z[i, j]
        dTR = sc.dT_R[i, j]
        dTZ = sc.dT_Z[i, j]

        XR = -(TR / Tv) / Tv
        XZ = -(TZ / Tv) / Tv
        dXR = -(dTR / Tv + two * XR * dTv) / Tv
        dXZ = -(dTZ / Tv + two * XZ * dTv) / Tv

        JR, JZ, dJR, dJZ = _eval_potential_flux_jvp(
            d, XR, XZ, dXR, dXZ,
            r, z_coord, mv, dmv, stv, dstv, vpv, dvpv, pv, dpv, nv, dnv, Tv, dTv)

        wV = convert(R, W_V[i, j])
        dT_invT = dTv / Tv
        sc.G10[i, j] = wV * ((dJR - (iszero(JR) ? zero(R) : JR * dT_invT)) / Tv)
        sc.G01[i, j] = wV * ((dJZ - (iszero(JZ) ? zero(R) : JZ * dT_invT)) / Tv)
        sc.G00[i, j] = wV * (dXR * JR + XR * dJR + dXZ * JZ + XZ * dJZ)
    end

    LinearAlgebra.mul!(sc.tmp_qR_f, sc.G00, fs_f.Y0T)
    LinearAlgebra.mul!(sc.tmp_qR_f, sc.G01, fs_f.Y1T, one(R), one(R))
    LinearAlgebra.mul!(out_stilde, fs_f.X0, sc.tmp_qR_f, scale_R, one(R))
    LinearAlgebra.mul!(sc.tmp_qR_f, sc.G10, fs_f.Y0T)
    LinearAlgebra.mul!(out_stilde, fs_f.X1, sc.tmp_qR_f, scale_R, one(R))
    return nothing
end

function _add_metriplectic_residual!(
        r_m, r_stilde, r_varpi, model::MetriplecticMHDPotential{T},
        d::ConvexDissipationPotential, dw::_ConvexPotWorkspace{T},
        m, stilde, varpi, phi, H_m_hat, T_hat, w, ::Type{R}
) where {T, R}
    sc = _get_cdp_scratch(dw, model, R)
    return _eval_cdp_tendency!(
        r_stilde, model.space.dynamical.m, model.space.algebraic.phi,
        model.R_q, model.Z_q, model.inv_R2_q, model.RW_u,
        d, m, stilde, varpi, phi, T_hat, one(R), sc)
end

function _add_metriplectic_jvp!(
        Jv_m, Jv_stilde, Jv_varpi, model::MetriplecticMHDPotential{T},
        d::ConvexDissipationPotential, dw::_ConvexPotWorkspace{T},
        m, stilde, varpi, phi, H_m_hat, T_hat,
        dm, dstilde, dvarpi, dphi, dH_m_hat, dT_hat, w, ::Type{R}
) where {T, R}
    sc = _get_cdp_scratch(dw, model, R)
    return _eval_cdp_jvp!(
        Jv_stilde, model.space.dynamical.m, model.space.algebraic.phi,
        model.R_q, model.Z_q, model.inv_R2_q, model.RW_u,
        d, m, stilde, varpi, phi, T_hat,
        dm, dstilde, dvarpi, dphi, dT_hat, one(R), one(R), sc)
end

function _add_metriplectic_dg_residual!(
        F_m, F_stilde, F_varpi, model::MetriplecticMHDPotential{T},
        d::ConvexDissipationPotential, dw::_ConvexPotWorkspace{T},
        m_prev, st_prev, vp_prev, p_prev, m_next, st_next, vp_next, p_next,
        phi_mid_pad, H_m_bar_hat, T_bar_hat, dt_R, w, ::Type{R}
) where {T, R}
    sc = _get_cdp_scratch(dw, model, R)
    half = inv(convert(R, 2))
    _mt_midpoint_pair!(sc.vp_mid, sc.phi_mid, vp_prev, vp_next, p_prev, p_next, half)
    return _eval_cdp_tendency!(
        F_stilde, model.space.dynamical.m, model.space.algebraic.phi,
        model.R_q, model.Z_q, model.inv_R2_q, model.RW_u,
        d, w.m_mid, w.st_mid, sc.vp_mid, sc.phi_mid, T_bar_hat, -dt_R, sc)
end

function _add_metriplectic_dg_jvp!(
        Jv_m, Jv_stilde, Jv_varpi, model::MetriplecticMHDPotential{T},
        d::ConvexDissipationPotential, dw::_ConvexPotWorkspace{T},
        m_prev, st_prev, vp_prev, p_prev, m_next, st_next, vp_next, p_next,
        phi_mid_pad, H_m_bar_hat, T_bar_hat,
        dm, dstilde, dvarpi, dphi, dH_m_bar_hat, dT_bar_hat, dt_R, w, ::Type{R}
) where {T, R}
    sc = _get_cdp_scratch(dw, model, R)
    half = inv(convert(R, 2))
    _mt_midpoint_pair!(sc.vp_mid, sc.phi_mid, vp_prev, vp_next, p_prev, p_next, half)
    return _eval_cdp_jvp!(
        Jv_stilde, model.space.dynamical.m, model.space.algebraic.phi,
        model.R_q, model.Z_q, model.inv_R2_q, model.RW_u,
        d, w.m_mid, w.st_mid, sc.vp_mid, sc.phi_mid, T_bar_hat,
        dm, dstilde, dvarpi, dphi, dT_bar_hat, half, -dt_R, sc)
end
