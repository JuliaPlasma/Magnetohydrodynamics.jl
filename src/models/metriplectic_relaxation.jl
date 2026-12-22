# Metriplectic relaxation brackets, T-even state-dependent closures, and non-quadratic
# convex GENERIC dissipation potentials for MetriplecticMHDPotential.

# ---------------------------------------------------------------------------
# 0-byte (mantissa, exponent::Int) scaled arithmetic for _SOLFluxLimiter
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

# ---------------------------------------------------------------------------
# Tagged ForwardDiff.Dual helpers for 0-byte first- and second-order AD
# ---------------------------------------------------------------------------

struct _RelaxDual1 end
struct _RelaxDual2 end

@inline function _relax_dual1_tag(::Type{R}) where {R <: Real}
    return typeof(ForwardDiff.Tag(_RelaxDual1(), R))
end

@inline function _relax_dual1_type(::Type{R}) where {R <: Real}
    return ForwardDiff.Dual{_relax_dual1_tag(R), R, 1}
end

@inline function _relax_dual2_tag(::Type{R}) where {R <: Real}
    return typeof(ForwardDiff.Tag(_RelaxDual2(), _relax_dual1_type(R)))
end

@inline function _relax_dual1(v::R, d::R) where {R <: Real}
    T1 = _relax_dual1_tag(R)
    return ForwardDiff.Dual{T1, R, 1}(v, ForwardDiff.Partials((d,)))
end

@inline function _relax_dual2(v::R, d1::R, d2::R) where {R <: Real}
    D1 = _relax_dual1_type(R)
    T2 = _relax_dual2_tag(R)
    return ForwardDiff.Dual{T2, D1, 1}(
        _relax_dual1(v, d1),
        ForwardDiff.Partials((_relax_dual1(d2, zero(R)),)))
end
@inline _relax_dual2(v::R) where {R <: Real} = _relax_dual2(v, zero(R), zero(R))

@inline function _relax_dual1_val_deriv(::Type{R}, y) where {R <: Real}
    T1 = _relax_dual1_tag(R)
    return convert(R, ForwardDiff.value(T1, y)), convert(R, ForwardDiff.partials(T1, y, 1))
end

@inline function _relax_dual2_d1_d12(::Type{R}, y) where {R <: Real}
    T1 = _relax_dual1_tag(R)
    T2 = _relax_dual2_tag(R)
    v2 = ForwardDiff.value(T2, y)
    p2 = ForwardDiff.partials(T2, y, 1)
    return convert(R, ForwardDiff.partials(T1, v2, 1)),
    convert(R, ForwardDiff.partials(T1, p2, 1))
end

_contains_bool_scalar(x::Bool) = true
function _contains_bool_scalar(x::ForwardDiff.Dual)
    return _contains_bool_scalar(ForwardDiff.value(x)) ||
           any(_contains_bool_scalar, ForwardDiff.partials(x))
end
_contains_bool_scalar(::Any) = false

function _is_valid_relax_dual1(::Type{T}, y) where {T <: AbstractFloat}
    (y isa Real && !_contains_bool_scalar(y)) || return false
    if y isa ForwardDiff.Dual
        T1 = _relax_dual1_tag(T)
        (y isa ForwardDiff.Dual{T1} && !isempty(ForwardDiff.partials(y))) || return false
        (ForwardDiff.value(y) isa ForwardDiff.Dual ||
         ForwardDiff.partials(y, 1) isa ForwardDiff.Dual) && return false
    end
    try
        _relax_dual1_val_deriv(T, y)
        return true
    catch err
        if err isa MethodError || err isa InexactError
            return false
        end
        rethrow()
    end
end

function _is_valid_relax_dual2(::Type{T}, y) where {T <: AbstractFloat}
    (y isa Real && !_contains_bool_scalar(y)) || return false
    if y isa ForwardDiff.Dual
        T2 = _relax_dual2_tag(T)
        if y isa ForwardDiff.Dual{T2}
            !isempty(ForwardDiff.partials(y)) || return false
            (_is_valid_relax_dual1(T, ForwardDiff.value(y)) &&
             _is_valid_relax_dual1(T, ForwardDiff.partials(y, 1))) || return false
        else
            _is_valid_relax_dual1(T, y) || return false
        end
    end
    try
        _relax_dual2_d1_d12(T, y)
        return true
    catch err
        if err isa MethodError || err isa InexactError
            return false
        end
        rethrow()
    end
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
        dw::_MDBWorkspace{T}, fs_f::_ScalarOps{T}, fs_d::_ScalarOps{T}, ::Type{R}
) where {T, R}
    if R === T
        return dw.scratch
    else
        nR_d, nZ_d = fs_d.sz
        _, nZ_f = fs_f.sz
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
        out_stilde, out_varpi, fs_f::_ScalarOps{T}, fs_d::_ScalarOps{T}, R_q::Vector{T},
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
        out_stilde, out_varpi, fs_f::_ScalarOps{T}, fs_d::_ScalarOps{T}, R_q::Vector{T},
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

@inline function _add_metriplectic_residual!(
        r_m, r_stilde, r_varpi, model::MetriplecticMHDPotential{T},
        ::MetriplecticDoubleBracket, dw::_MDBWorkspace{T},
        m, stilde, varpi, phi, H_m_hat, T_hat, w, ::Type{R}
) where {T, R}
    dw.active || return nothing
    g = model.geom
    sc = _get_mdb_scratch(dw, g.fs_m, g.fs_dir, R)
    return _eval_mdb_tendency!(
        r_stilde, r_varpi, g.fs_m, g.fs_dir, g.R_q, dw, varpi, phi, T_hat, one(R), sc)
end

@inline function _add_metriplectic_jvp!(
        Jv_m, Jv_stilde, Jv_varpi, model::MetriplecticMHDPotential{T},
        ::MetriplecticDoubleBracket, dw::_MDBWorkspace{T},
        m, stilde, varpi, phi, H_m_hat, T_hat,
        dm, dstilde, dvarpi, dphi, dH_m_hat, dT_hat, w, ::Type{R}
) where {T, R}
    dw.active || return nothing
    g = model.geom
    sc = _get_mdb_scratch(dw, g.fs_m, g.fs_dir, R)
    return _eval_mdb_jvp!(
        Jv_stilde, Jv_varpi, g.fs_m, g.fs_dir, g.R_q, dw, varpi, phi, T_hat,
        dvarpi, dphi, dT_hat, one(R), one(R), sc)
end

@inline function _add_metriplectic_dg_residual!(
        F_m, F_stilde, F_varpi, model::MetriplecticMHDPotential{T},
        ::MetriplecticDoubleBracket, dw::_MDBWorkspace{T},
        m_prev, st_prev, vp_prev, p_prev, m_next, st_next, vp_next, p_next,
        phi_mid_pad, H_m_bar_hat, T_bar_hat, dt_R, w, ::Type{R}
) where {T, R}
    dw.active || return nothing
    g = model.geom
    sc = _get_mdb_scratch(dw, g.fs_m, g.fs_dir, R)
    half = inv(convert(R, 2))
    _mt_midpoint_pair!(sc.vp_mid, sc.phi_mid, vp_prev, vp_next, p_prev, p_next, half)
    return _eval_mdb_tendency!(
        F_stilde, F_varpi, g.fs_m, g.fs_dir, g.R_q, dw,
        sc.vp_mid, sc.phi_mid, T_bar_hat, -dt_R, sc)
end

@inline function _add_metriplectic_dg_jvp!(
        Jv_m, Jv_stilde, Jv_varpi, model::MetriplecticMHDPotential{T},
        ::MetriplecticDoubleBracket, dw::_MDBWorkspace{T},
        m_prev, st_prev, vp_prev, p_prev, m_next, st_next, vp_next, p_next,
        phi_mid_pad, H_m_bar_hat, T_bar_hat,
        dm, dstilde, dvarpi, dphi, dH_m_bar_hat, dT_bar_hat, dt_R, w, ::Type{R}
) where {T, R}
    dw.active || return nothing
    g = model.geom
    sc = _get_mdb_scratch(dw, g.fs_m, g.fs_dir, R)
    half = inv(convert(R, 2))
    _mt_midpoint_pair!(sc.vp_mid, sc.phi_mid, vp_prev, vp_next, p_prev, p_next, half)
    return _eval_mdb_jvp!(
        Jv_stilde, Jv_varpi, g.fs_m, g.fs_dir, g.R_q, dw,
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
        dw::_GlobalRelaxWorkspace{T}, g::_MetriplecticPotentialGeom{T}, ::Type{R}
) where {T, R}
    if R === T
        return dw.scratch
    else
        nR_f, nZ_f = g.fs_m.sz
        nR_d, nZ_d = g.fs_dir.sz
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

@inline function _add_metriplectic_residual!(
        r_m, r_stilde, r_varpi, model::MetriplecticMHDPotential{T},
        d::GlobalRelaxation{T}, dw::_GlobalRelaxWorkspace{T},
        m, stilde, varpi, phi, H_m_hat, T_hat, w, ::Type{R}
) where {T, R}
    sc = _get_global_scratch(dw, model.geom, R)
    return _eval_global_relax_tendency!(
        r_m, r_stilde, r_varpi, dw, convert(R, d.gamma0), phi, H_m_hat, T_hat, one(R), sc)
end

@inline function _add_metriplectic_jvp!(
        Jv_m, Jv_stilde, Jv_varpi, model::MetriplecticMHDPotential{T},
        d::GlobalRelaxation{T}, dw::_GlobalRelaxWorkspace{T},
        m, stilde, varpi, phi, H_m_hat, T_hat,
        dm, dstilde, dvarpi, dphi, dH_m_hat, dT_hat, w, ::Type{R}
) where {T, R}
    sc = _get_global_scratch(dw, model.geom, R)
    return _eval_global_relax_jvp!(
        Jv_m, Jv_stilde, Jv_varpi, dw, convert(R, d.gamma0),
        phi, H_m_hat, T_hat, dphi, dH_m_hat, dT_hat, one(R), one(R), sc)
end

@inline function _add_metriplectic_dg_residual!(
        F_m, F_stilde, F_varpi, model::MetriplecticMHDPotential{T},
        d::GlobalRelaxation{T}, dw::_GlobalRelaxWorkspace{T},
        m_prev, st_prev, vp_prev, p_prev, m_next, st_next, vp_next, p_next,
        phi_mid_pad, H_m_bar_hat, T_bar_hat, dt_R, w, ::Type{R}
) where {T, R}
    sc = _get_global_scratch(dw, model.geom, R)
    half = inv(convert(R, 2))
    _mt_midpoint!(sc.phi_mid, p_prev, p_next, half)
    return _eval_global_relax_tendency!(
        F_m, F_stilde, F_varpi, dw, convert(R, d.gamma0),
        sc.phi_mid, H_m_bar_hat, T_bar_hat, -dt_R, sc)
end

@inline function _add_metriplectic_dg_jvp!(
        Jv_m, Jv_stilde, Jv_varpi, model::MetriplecticMHDPotential{T},
        d::GlobalRelaxation{T}, dw::_GlobalRelaxWorkspace{T},
        m_prev, st_prev, vp_prev, p_prev, m_next, st_next, vp_next, p_next,
        phi_mid_pad, H_m_bar_hat, T_bar_hat,
        dm, dstilde, dvarpi, dphi, dH_m_bar_hat, dT_bar_hat, dt_R, w, ::Type{R}
) where {T, R}
    sc = _get_global_scratch(dw, model.geom, R)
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
model precision `T`, whereas `jvp!`/`dg_jvp!` pass tagged `ForwardDiff.Dual` scalars; each
callable must therefore accept generic `Real` or `Number` inputs (untyped, `::Real`, or
`::Number`, not concrete `::Float64`/`::Float32`), while constant callbacks returning ordinary
`Real` scalars remain valid. Workspace setup probes both plain and dual invocation and throws an
`ArgumentError` if a callback rejects `ForwardDiff.Dual` inputs. With `symmetrize = true` (the default),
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
    cz_val, cz_der = _relax_dual1_val_deriv(R, f(z_dual))
    if symmetrize
        cTz_val, cTz_der = _relax_dual1_val_deriv(R, f(_sdc_trev_tuple(z_dual)))
        if (cz_val < zero(R) || cTz_val < zero(R)) && _sdc_all_finite(z_dual)
            _throw_sdc_negative(name, cz_val < zero(R) ? cz_val : cTz_val)
        end
        return _safe_half_sum(cz_val, cTz_val), _safe_half_sum(cz_der, cTz_der)
    else
        if cz_val < zero(R) && _sdc_all_finite(z_dual)
            _throw_sdc_negative(name, cz_val)
        end
        return cz_val, cz_der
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
                "StateDependentClosure: $(name)(z) must accept generic Real or Number (ForwardDiff.Dual) state fields for JVP differentiation; got MethodError on ForwardDiff.Dual ($T)"))
        end
        rethrow()
    end
    if !_is_valid_relax_dual1(T, val_d)
        throw(ArgumentError(
            "StateDependentClosure: $(name)(z) must return a compatible non-Bool Real or ForwardDiff.Dual scalar on dual inputs, got $(typeof(val_d))"))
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
        dw::_StateDepWorkspace{T}, g::_MetriplecticPotentialGeom{T}, ::Type{R}
) where {T, R}
    if R === T
        return dw.scratch
    else
        nR_d, nZ_d = g.fs_dir.sz
        _, nZ_f = g.fs_m.sz
        Q_R, Q_Z = size(g.RW_u)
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
    sd0 = _relax_dual1(z0, z0)
    z_bg_dual = _sdc_state_tuple(
        _relax_dual1(R0, z0), _relax_dual1(Z0, z0),
        _relax_dual1(m_bg, z0), _relax_dual1(st_bg, z0),
        sd0, sd0, _relax_dual1(n_bg, z0), _relax_dual1(T_bg, z0),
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
        sc::_StateDepScratch{R}, fs_f::_ScalarOps{T}, fs_d::_ScalarOps{T},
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
        sc::_StateDepScratch{R}, fs_f::_ScalarOps{T}, fs_d::_ScalarOps{T},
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
        out_stilde, out_varpi, fs_f::_ScalarOps{T}, fs_d::_ScalarOps{T},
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
        out_stilde, out_varpi, fs_f::_ScalarOps{T}, fs_d::_ScalarOps{T},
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
        out_stilde, out_varpi, fs_f::_ScalarOps{T}, fs_d::_ScalarOps{T},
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
            _relax_dual1(r, zero(R)),
            _relax_dual1(z_coord, zero(R)),
            _relax_dual1(mv, dmv),
            _relax_dual1(stv, dstv),
            _relax_dual1(vpv, dvpv),
            _relax_dual1(pv, dpv),
            _relax_dual1(nv, dnv),
            _relax_dual1(Tv, dTv),
            _relax_dual1(pR, dpR),
            _relax_dual1(pZ, dpZ),
            _relax_dual1(vpR, dvpR),
            _relax_dual1(vpZ, dvpZ),
            _relax_dual1(vR, dvR),
            _relax_dual1(vZ, dvZ)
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

@inline function _add_metriplectic_residual!(
        r_m, r_stilde, r_varpi, model::MetriplecticMHDPotential{T},
        d::StateDependentClosure, dw::_StateDepWorkspace{T},
        m, stilde, varpi, phi, H_m_hat, T_hat, w, ::Type{R}
) where {T, R}
    g = model.geom
    sc = _get_sdc_scratch(dw, g, R)
    return _eval_sdc_tendency!(
        r_stilde, r_varpi, g.fs_m, g.fs_dir,
        g.R_q, g.Z_q, g.inv_R2_q, g.RW_u,
        d, dw, m, stilde, varpi, phi, T_hat, one(R), sc)
end

@inline function _add_metriplectic_jvp!(
        Jv_m, Jv_stilde, Jv_varpi, model::MetriplecticMHDPotential{T},
        d::StateDependentClosure, dw::_StateDepWorkspace{T},
        m, stilde, varpi, phi, H_m_hat, T_hat,
        dm, dstilde, dvarpi, dphi, dH_m_hat, dT_hat, w, ::Type{R}
) where {T, R}
    g = model.geom
    sc = _get_sdc_scratch(dw, g, R)
    return _eval_sdc_jvp!(
        Jv_stilde, Jv_varpi, g.fs_m, g.fs_dir,
        g.R_q, g.Z_q, g.inv_R2_q, g.RW_u,
        d, dw, m, stilde, varpi, phi, T_hat,
        dm, dstilde, dvarpi, dphi, dT_hat, one(R), one(R), sc)
end

@inline function _add_metriplectic_dg_residual!(
        F_m, F_stilde, F_varpi, model::MetriplecticMHDPotential{T},
        d::StateDependentClosure, dw::_StateDepWorkspace{T},
        m_prev, st_prev, vp_prev, p_prev, m_next, st_next, vp_next, p_next,
        phi_mid_pad, H_m_bar_hat, T_bar_hat, dt_R, w, ::Type{R}
) where {T, R}
    g = model.geom
    sc = _get_sdc_scratch(dw, g, R)
    half = inv(convert(R, 2))
    _mt_midpoint_pair!(sc.vp_mid, sc.phi_mid, vp_prev, vp_next, p_prev, p_next, half)
    return _eval_sdc_tendency!(
        F_stilde, F_varpi, g.fs_m, g.fs_dir,
        g.R_q, g.Z_q, g.inv_R2_q, g.RW_u,
        d, dw, w.m_mid, w.st_mid, sc.vp_mid, sc.phi_mid, T_bar_hat, -dt_R, sc)
end

@inline function _add_metriplectic_dg_jvp!(
        Jv_m, Jv_stilde, Jv_varpi, model::MetriplecticMHDPotential{T},
        d::StateDependentClosure, dw::_StateDepWorkspace{T},
        m_prev, st_prev, vp_prev, p_prev, m_next, st_next, vp_next, p_next,
        phi_mid_pad, H_m_bar_hat, T_bar_hat,
        dm, dstilde, dvarpi, dphi, dH_m_bar_hat, dT_bar_hat, dt_R, w, ::Type{R}
) where {T, R}
    g = model.geom
    sc = _get_sdc_scratch(dw, g, R)
    half = inv(convert(R, 2))
    _mt_midpoint_pair!(sc.vp_mid, sc.phi_mid, vp_prev, vp_next, p_prev, p_next, half)
    return _eval_sdc_jvp!(
        Jv_stilde, Jv_varpi, g.fs_m, g.fs_dir,
        g.R_q, g.Z_q, g.inv_R2_q, g.RW_u,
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
  accept generic `NTuple{2, Real}` (or `NTuple{2, Number}`) forces and generic `Real` (or
  `Number`) state fields (tagged `ForwardDiff.Dual` scalars in `residual!`/`dg_residual!` and
  nested second-order `ForwardDiff.Dual` scalars in `jvp!`/`dg_jvp!`, not concrete
  `::Float64`/`::Float32`); constant callbacks returning ordinary `Real` scalars remain valid.
  Supplying an analytic `gradient` moves the dual-input requirement from `potential` to
  `gradient` (called with plain scalars in `residual!`/`dg_residual!` and tagged
  `ForwardDiff.Dual` scalars in `jvp!`/`dg_jvp!`). Workspace setup checks these signatures and
  throws an `ArgumentError` if a required callback rejects first- or second-order
  `ForwardDiff.Dual` inputs.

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
    return _sol_dissipation_potential(T, kappa, alpha_fs)
end

# A `ConvexDissipationPotential` wrapping the SOL heat-flux limiter in precision T,
# with kappa and alpha_fs validated and converted to T.
function _sol_dissipation_potential(::Type{T}, kappa, alpha_fs) where {T <: AbstractFloat}
    k_T = _validate_toroidal_diss_coeff("ConvexDissipationPotential", "kappa", kappa, T)
    a_T = _validate_relax_pos_real("ConvexDissipationPotential", "alpha_fs", alpha_fs, T)
    return ConvexDissipationPotential(_SOLFluxLimiter{T}(k_T, a_T))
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
    return _sol_dissipation_potential(T, d.potential.kappa, d.potential.alpha_fs)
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
        _relax_dual1(convert(R, z.R), z0), _relax_dual1(convert(R, z.Z), z0),
        _relax_dual1(convert(R, z.m), z0), _relax_dual1(convert(R, z.stilde), z0),
        _relax_dual1(convert(R, z.varpi), z0), _relax_dual1(convert(R, z.phi), z0),
        _relax_dual1(convert(R, z.n), z0), _relax_dual1(convert(R, z.T), z0)
    )
    _, d1 = _relax_dual1_val_deriv(
        R, d.potential((_relax_dual1(X[1], one(R)), _relax_dual1(X[2], z0)), z_d))
    _, d2 = _relax_dual1_val_deriv(
        R, d.potential((_relax_dual1(X[1], z0), _relax_dual1(X[2], one(R))), z_d))
    return d1, d2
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
        _relax_dual2(r),
        _relax_dual2(z_coord),
        _relax_dual2(mv, z0, dmv),
        _relax_dual2(stv, z0, dstv),
        _relax_dual2(vpv, z0, dvpv),
        _relax_dual2(pv, z0, dpv),
        _relax_dual2(nv, z0, dnv),
        _relax_dual2(Tv, z0, dTv)
    )
    JR, dJR = _relax_dual2_d1_d12(
        R,
        d.potential(
            (_relax_dual2(XR, one(R), dXR), _relax_dual2(XZ, z0, dXZ)), z_h))
    JZ, dJZ = _relax_dual2_d1_d12(
        R,
        d.potential(
            (_relax_dual2(XR, z0, dXR), _relax_dual2(XZ, one(R), dXZ)), z_h))
    return JR, JZ, dJR, dJZ
end

@inline function _eval_potential_flux_jvp(
        d::ConvexDissipationPotential{P, G},
        XR::R, XZ::R, dXR::R, dXZ::R,
        r::R, z_coord::R, mv::R, dmv::R, stv::R, dstv::R,
        vpv::R, dvpv::R, pv::R, dpv::R, nv::R, dnv::R, Tv::R, dTv::R
) where {P, G, R <: Real}
    z0 = zero(R)
    z_d = _cdp_state_tuple(
        _relax_dual1(r, z0),
        _relax_dual1(z_coord, z0),
        _relax_dual1(mv, dmv),
        _relax_dual1(stv, dstv),
        _relax_dual1(vpv, dvpv),
        _relax_dual1(pv, dpv),
        _relax_dual1(nv, dnv),
        _relax_dual1(Tv, dTv)
    )
    JR_d, JZ_d = d.gradient((_relax_dual1(XR, dXR), _relax_dual1(XZ, dXZ)), z_d)
    JR, dJR = _relax_dual1_val_deriv(R, JR_d)
    JZ, dJZ = _relax_dual1_val_deriv(R, JZ_d)
    return JR, JZ, dJR, dJZ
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
        dw::_ConvexPotWorkspace{T}, g::_MetriplecticPotentialGeom{T}, ::Type{R}
) where {T, R}
    if R === T
        return dw.scratch
    else
        nR_d, nZ_d = g.fs_dir.sz
        _, nZ_f = g.fs_m.sz
        Q_R, Q_Z = size(g.RW_u)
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
            sd0 = _relax_dual1(zero(T), zero(T))
            z_bg_d = _cdp_state_tuple(
                _relax_dual1(R0, zero(T)), _relax_dual1(Z0, zero(T)),
                _relax_dual1(m_bg, zero(T)), _relax_dual1(st_bg, zero(T)),
                sd0, sd0, _relax_dual1(n_bg, zero(T)), _relax_dual1(T_bg, zero(T)))
            X0_d = (sd0, sd0)
            vd = try
                d.potential(X0_d, z_bg_d)
            catch err
                if err isa MethodError
                    throw(ArgumentError(
                        "ConvexDissipationPotential: potential(X, z) must accept generic Real or Number (ForwardDiff.Dual) inputs for residual! differentiation; got MethodError on ForwardDiff.Dual ($T)"))
                end
                rethrow()
            end
            if !_is_valid_relax_dual1(T, vd)
                throw(ArgumentError(
                    "ConvexDissipationPotential: potential(X, z) must return a compatible non-Bool Real or ForwardDiff.Dual scalar on dual inputs, got $(typeof(vd))"))
            end
            hd0 = _relax_dual2(zero(T))
            z_bg_h = _cdp_state_tuple(
                _relax_dual2(R0), _relax_dual2(Z0),
                _relax_dual2(m_bg), _relax_dual2(st_bg),
                hd0, hd0, _relax_dual2(n_bg), _relax_dual2(T_bg))
            X0_h = (hd0, hd0)
            vh = try
                d.potential(X0_h, z_bg_h)
            catch err
                if err isa MethodError
                    throw(ArgumentError(
                        "ConvexDissipationPotential: potential(X, z) must accept generic Real or Number (nested ForwardDiff.Dual) inputs for JVP differentiation; got MethodError on nested ForwardDiff.Dual ($T)"))
                end
                rethrow()
            end
            if !_is_valid_relax_dual2(T, vh)
                throw(ArgumentError(
                    "ConvexDissipationPotential: potential(X, z) must return a compatible non-Bool Real or nested ForwardDiff.Dual scalar on nested dual inputs, got $(typeof(vh))"))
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
            sd0 = _relax_dual1(zero(T), zero(T))
            z_bg_d = _cdp_state_tuple(
                _relax_dual1(R0, zero(T)), _relax_dual1(Z0, zero(T)),
                _relax_dual1(m_bg, zero(T)), _relax_dual1(st_bg, zero(T)),
                sd0, sd0, _relax_dual1(n_bg, zero(T)), _relax_dual1(T_bg, zero(T)))
            X0_d = (sd0, sd0)
            gd = try
                d.gradient(X0_d, z_bg_d)
            catch err
                if err isa MethodError
                    throw(ArgumentError(
                        "ConvexDissipationPotential: gradient(X, z) must accept generic Real or Number (ForwardDiff.Dual) inputs for JVP differentiation; got MethodError on ForwardDiff.Dual ($T)"))
                end
                rethrow()
            end
            if !(gd isa Tuple) || length(gd) != 2 ||
               !_is_valid_relax_dual1(T, gd[1]) || !_is_valid_relax_dual1(T, gd[2])
                throw(ArgumentError(
                    "ConvexDissipationPotential: gradient(X, z) must return a 2-tuple of compatible non-Bool Real or ForwardDiff.Dual scalars on dual inputs, got $(typeof(gd))"))
            end
        end
    end
    return _ConvexPotWorkspace{T}(_ConvexPotScratch(T, nR_d, nZ_d, nZ_f, Q_R, Q_Z))
end

@noinline function _eval_cdp_tendency!(
        out_stilde, fs_f::_ScalarOps{T}, fs_d::_ScalarOps{T},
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
        out_stilde, fs_f::_ScalarOps{T}, fs_d::_ScalarOps{T},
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

@inline function _add_metriplectic_residual!(
        r_m, r_stilde, r_varpi, model::MetriplecticMHDPotential{T},
        d::ConvexDissipationPotential, dw::_ConvexPotWorkspace{T},
        m, stilde, varpi, phi, H_m_hat, T_hat, w, ::Type{R}
) where {T, R}
    g = model.geom
    sc = _get_cdp_scratch(dw, g, R)
    return _eval_cdp_tendency!(
        r_stilde, g.fs_m, g.fs_dir,
        g.R_q, g.Z_q, g.inv_R2_q, g.RW_u,
        d, m, stilde, varpi, phi, T_hat, one(R), sc)
end

@inline function _add_metriplectic_jvp!(
        Jv_m, Jv_stilde, Jv_varpi, model::MetriplecticMHDPotential{T},
        d::ConvexDissipationPotential, dw::_ConvexPotWorkspace{T},
        m, stilde, varpi, phi, H_m_hat, T_hat,
        dm, dstilde, dvarpi, dphi, dH_m_hat, dT_hat, w, ::Type{R}
) where {T, R}
    g = model.geom
    sc = _get_cdp_scratch(dw, g, R)
    return _eval_cdp_jvp!(
        Jv_stilde, g.fs_m, g.fs_dir,
        g.R_q, g.Z_q, g.inv_R2_q, g.RW_u,
        d, m, stilde, varpi, phi, T_hat,
        dm, dstilde, dvarpi, dphi, dT_hat, one(R), one(R), sc)
end

@inline function _add_metriplectic_dg_residual!(
        F_m, F_stilde, F_varpi, model::MetriplecticMHDPotential{T},
        d::ConvexDissipationPotential, dw::_ConvexPotWorkspace{T},
        m_prev, st_prev, vp_prev, p_prev, m_next, st_next, vp_next, p_next,
        phi_mid_pad, H_m_bar_hat, T_bar_hat, dt_R, w, ::Type{R}
) where {T, R}
    g = model.geom
    sc = _get_cdp_scratch(dw, g, R)
    half = inv(convert(R, 2))
    _mt_midpoint_pair!(sc.vp_mid, sc.phi_mid, vp_prev, vp_next, p_prev, p_next, half)
    return _eval_cdp_tendency!(
        F_stilde, g.fs_m, g.fs_dir,
        g.R_q, g.Z_q, g.inv_R2_q, g.RW_u,
        d, w.m_mid, w.st_mid, sc.vp_mid, sc.phi_mid, T_bar_hat, -dt_R, sc)
end

@inline function _add_metriplectic_dg_jvp!(
        Jv_m, Jv_stilde, Jv_varpi, model::MetriplecticMHDPotential{T},
        d::ConvexDissipationPotential, dw::_ConvexPotWorkspace{T},
        m_prev, st_prev, vp_prev, p_prev, m_next, st_next, vp_next, p_next,
        phi_mid_pad, H_m_bar_hat, T_bar_hat,
        dm, dstilde, dvarpi, dphi, dH_m_bar_hat, dT_bar_hat, dt_R, w, ::Type{R}
) where {T, R}
    g = model.geom
    sc = _get_cdp_scratch(dw, g, R)
    half = inv(convert(R, 2))
    _mt_midpoint_pair!(sc.vp_mid, sc.phi_mid, vp_prev, vp_next, p_prev, p_next, half)
    return _eval_cdp_jvp!(
        Jv_stilde, g.fs_m, g.fs_dir,
        g.R_q, g.Z_q, g.inv_R2_q, g.RW_u,
        d, w.m_mid, w.st_mid, sc.vp_mid, sc.phi_mid, T_bar_hat,
        dm, dstilde, dvarpi, dphi, dT_bar_hat, half, -dt_R, sc)
end
