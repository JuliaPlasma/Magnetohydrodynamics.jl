"""
    AbstractFieldModel

Abstract supertype for semi-discrete multi-field PDE models solved in flat coefficient-vector
form.

Concrete subtypes implement [`field_space`](@ref), [`layout`](@ref), [`mass_apply!`](@ref),
[`residual!`](@ref), [`jvp!`](@ref), [`project_constraints!`](@ref), and
[`invariants`](@ref), and override [`has_gauge`](@ref) when the flat state carries an appended
scalar gauge multiplier.
"""
abstract type AbstractFieldModel end

"""
    field_space(model::AbstractFieldModel)

Return the [`MultiFieldSpace`](@ref) describing the dynamical and algebraic fields of `model`.
"""
function field_space end

"""
    layout(model::AbstractFieldModel)

Return the [`FieldLayout`](@ref) mapping field names of `model` to contiguous slices of a flat
state vector.
"""
function layout end

"""
    has_gauge(model::AbstractFieldModel) -> Bool

Return `true` when the flat state vector of `model` carries a trailing scalar gauge multiplier
slot beyond `length(layout(model))`, and `false` otherwise.
"""
has_gauge(::AbstractFieldModel) = false

"""
    state_length(model::AbstractFieldModel) -> Int

Return the total length of the flat state vector of `model`, equal to
`length(layout(model)) + (has_gauge(model) ? 1 : 0)`.
"""
state_length(model::AbstractFieldModel) = length(layout(model)) + (has_gauge(model) ? 1 : 0)

dynamical_fields(model::AbstractFieldModel) = dynamical_fields(layout(model))
algebraic_fields(model::AbstractFieldModel) = algebraic_fields(layout(model))
Base.eltype(model::AbstractFieldModel) = eltype(field_space(model))

"""
    mass_apply!(out::AbstractVector, model::AbstractFieldModel, u::AbstractVector)

Apply the semi-discrete mass operator of `model` to flat state vector `u`, writing the result
into `out` and returning `out`.
"""
function mass_apply! end

"""
    residual!(r::AbstractVector, model::AbstractFieldModel, u::AbstractVector)

Evaluate the semi-discrete residual of `model` at flat state vector `u`, writing the result
into `r` and returning `r`.
"""
function residual! end

"""
    jvp!(Jv::AbstractVector, model::AbstractFieldModel, u::AbstractVector, v::AbstractVector)

Evaluate the analytic Jacobian-vector product ``(\\partial r / \\partial u)(u)\\,v`` of
`model`, writing the result into `Jv` and returning `Jv`.
"""
function jvp! end

# ---------------------------------------------------------------------------
# Shared constructor validators and vector/precision throw helpers
# ---------------------------------------------------------------------------

function _validate_model_degree(name::String, p)
    if p isa Integer
        if !(p isa Bool) && 1 <= p <= typemax(Int)
            pi = Int(p)
            return (pi, pi)
        end
    elseif p isa Tuple && length(p) == 2
        pR, pZ = p
        if pR isa Integer && !(pR isa Bool) && 1 <= pR <= typemax(Int) &&
           pZ isa Integer && !(pZ isa Bool) && 1 <= pZ <= typemax(Int)
            return (Int(pR), Int(pZ))
        end
    end
    throw(ArgumentError(
        "$name: p must be a positive Integer or 2-tuple of positive Integers (not Bool), got $(repr(p))"))
end

function _validate_model_nq(name::String, nq, pR::Int, pZ::Int)
    if nq === nothing
        return (
            max(pR, SimpleSplines.quadrature_order(pR)),
            max(pZ, SimpleSplines.quadrature_order(pZ))
        )
    elseif nq isa Integer
        if !(nq isa Bool) && 1 <= nq <= typemax(Int)
            ni = Int(nq)
            return (ni, ni)
        end
    elseif nq isa Tuple && length(nq) == 2
        nR, nZ = nq
        if nR isa Integer && !(nR isa Bool) && 1 <= nR <= typemax(Int) &&
           nZ isa Integer && !(nZ isa Bool) && 1 <= nZ <= typemax(Int)
            return (Int(nR), Int(nZ))
        end
    end
    throw(ArgumentError(
        "$name: nq must be nothing, a positive Integer, or a 2-tuple of positive Integers (not Bool), got $(repr(nq))"))
end

function _validate_model_pos_real(
        model_name::String, arg_name::String, @nospecialize(val), ::Type{T}
) where {T}
    if !(val isa Real) || val isa Bool || !isfinite(val) || val <= 0
        throw(ArgumentError(
            "$model_name: $arg_name must be a finite positive Real representable in $T (not Bool), got $(repr(val))"))
    end
    v = convert(T, val)
    if !isfinite(v) || v <= zero(T)
        throw(ArgumentError(
            "$model_name: $arg_name must be a finite positive Real representable in $T (not Bool), got $(repr(val))"))
    end
    return v
end

function _validate_model_gamma(model_name::String, @nospecialize(val), ::Type{T}) where {T}
    if !(val isa Real) || val isa Bool || !isfinite(val) || val <= 1
        throw(ArgumentError(
            "$model_name: gamma must be a finite Real > 1 representable in $T (not Bool), got $(repr(val))"))
    end
    g = convert(T, val)
    if !isfinite(g) || g <= one(T) || !isfinite(inv(g - one(T)))
        throw(ArgumentError(
            "$model_name: gamma must be a finite Real > 1 representable in $T (not Bool), got $(repr(val))"))
    end
    return g
end

@noinline function _throw_model_offset(fn::String, arg::String)
    throw(ArgumentError("$fn: $arg must use 1-based indexing"))
end

@noinline function _throw_model_length(fn::String, arg::String, got::Int, expected::Int)
    throw(DimensionMismatch("$fn: $arg has length $got, expected $expected"))
end

@noinline function _throw_model_alias(fn::String, arg::String)
    throw(ArgumentError("$fn: output aliases input $arg"))
end

@noinline function _throw_model_narrow(fn::String, outT::Type, reqT::Type)
    throw(ArgumentError(
        "$fn: output element type $outT cannot hold element type $reqT without narrowing"))
end

@noinline function _throw_model_precision(fn::String, arg::String, gotT::Type, modelT::Type)
    throw(ArgumentError(
        "$fn: $arg element type $gotT cannot be represented at model precision $modelT without narrowing"))
end

@noinline function _throw_model_state_eltype(fn::String, gotT::Type, modelT::Type)
    throw(ArgumentError(
        "$fn: state element type $gotT must match model element type $modelT"))
end

@noinline function _throw_model_input_eltype(fn::String, arg::String, gotT::Type)
    throw(ArgumentError("$fn: $arg element type $gotT must be a non-Bool Real"))
end

@noinline function _throw_model_nonfinite(fn::String, field_desc::String)
    throw(ArgumentError("$fn: $field_desc contains non-finite entries"))
end

@inline function _check_field_finite(arr, fn::String, field_desc::String)
    @inbounds for idx in eachindex(arr)
        isfinite(arr[idx]) || _throw_model_nonfinite(fn, field_desc)
    end
    return nothing
end

@noinline function _throw_dg_dt(fn::String, dt)
    throw(ArgumentError(
        "$fn: dt must be a finite positive Real (not Bool), got $(repr(dt))"))
end

@noinline function _throw_dg_narrow(fn::String, outT::Type, reqT::Type)
    throw(ArgumentError(
        "$fn: output element type $outT cannot hold promoted element type $reqT without narrowing"))
end

@inline function _check_dg_vec(fn::String, arg::String, v::AbstractVector, n::Int)
    Base.has_offset_axes(v) && _throw_model_offset(fn, arg)
    length(v) == n || _throw_model_length(fn, arg, length(v), n)
    V = eltype(v)
    (!(V <: Real) || V === Bool) && _throw_model_input_eltype(fn, arg, V)
    return nothing
end

@inline function _check_dg_dt(fn::String, dt)
    if !(dt isa Real) || dt isa Bool || !isfinite(dt) || dt <= 0
        _throw_dg_dt(fn, dt)
    end
    return nothing
end

function _dg_midpoint_residual!(
        F::AbstractVector,
        model::AbstractFieldModel,
        u_prev::AbstractVector,
        u_next::AbstractVector,
        dt::Real,
        u_mid::AbstractVector,
        diff::AbstractVector,
        res_buf::AbstractVector
)
    R = promote_type(eltype(model), eltype(u_prev), eltype(u_next), typeof(dt))
    half = inv(convert(R, 2))
    dt_R = convert(R, dt)
    @inbounds for i in eachindex(u_mid, diff, u_prev, u_next)
        ui = convert(R, u_prev[i])
        xi = convert(R, u_next[i])
        u_mid[i] = half * ui + half * xi
        diff[i] = xi - ui
    end
    mass_apply!(F, model, diff)
    residual!(res_buf, model, u_mid)
    @inbounds for i in eachindex(F, res_buf)
        F[i] -= dt_R * res_buf[i]
    end
    return F
end

function _dg_midpoint_jvp!(
        Jv::AbstractVector,
        model::AbstractFieldModel,
        u_prev::AbstractVector,
        u_next::AbstractVector,
        v::AbstractVector,
        dt::Real,
        u_mid::AbstractVector,
        res_buf::AbstractVector
)
    R = promote_type(
        eltype(model), eltype(u_prev), eltype(u_next), eltype(v), typeof(dt))
    half = inv(convert(R, 2))
    c = half * convert(R, dt)
    @inbounds for i in eachindex(u_mid, u_prev, u_next)
        u_mid[i] = half * convert(R, u_prev[i]) + half * convert(R, u_next[i])
    end
    mass_apply!(Jv, model, v)
    jvp!(res_buf, model, u_mid, v)
    @inbounds for i in eachindex(Jv, res_buf)
        Jv[i] -= c * res_buf[i]
    end
    return Jv
end

# Optional two-point discrete-gradient step residual F(u_prev, u_next; dt).
# Defaults to the implicit midpoint residual M*(u_next - u_prev) - dt*r(0.5*(u_prev + u_next)),
# which is exact for quadratic-energy models. Models with non-quadratic energy override this
# hook together with dg_jvp!.
function dg_residual!(
        F::AbstractVector,
        model::AbstractFieldModel,
        u_prev::AbstractVector,
        u_next::AbstractVector,
        dt::Real
)
    n = state_length(model)
    _check_dg_vec("dg_residual!", "F", F, n)
    _check_dg_vec("dg_residual!", "u_prev", u_prev, n)
    _check_dg_vec("dg_residual!", "u_next", u_next, n)
    _arrays_alias(F, u_prev) && _throw_model_alias("dg_residual!", "u_prev")
    _arrays_alias(F, u_next) && _throw_model_alias("dg_residual!", "u_next")
    _check_dg_dt("dg_residual!", dt)
    R = promote_type(eltype(model), eltype(u_prev), eltype(u_next), typeof(dt))
    promote_type(eltype(F), R) === eltype(F) ||
        _throw_dg_narrow("dg_residual!", eltype(F), R)
    u_mid = Vector{R}(undef, n)
    diff = Vector{R}(undef, n)
    res_buf = Vector{R}(undef, n)
    return _dg_midpoint_residual!(F, model, u_prev, u_next, dt, u_mid, diff, res_buf)
end

# Optional analytic directional derivative (dF / du_next)(u_prev, u_next; dt) * v of
# dg_residual! with respect to u_next along v. Defaults to the implicit midpoint JVP
# M*v - (dt / 2) * (dr / du)(0.5*(u_prev + u_next)) * v.
function dg_jvp!(
        Jv::AbstractVector,
        model::AbstractFieldModel,
        u_prev::AbstractVector,
        u_next::AbstractVector,
        v::AbstractVector,
        dt::Real
)
    n = state_length(model)
    _check_dg_vec("dg_jvp!", "Jv", Jv, n)
    _check_dg_vec("dg_jvp!", "u_prev", u_prev, n)
    _check_dg_vec("dg_jvp!", "u_next", u_next, n)
    _check_dg_vec("dg_jvp!", "v", v, n)
    _arrays_alias(Jv, u_prev) && _throw_model_alias("dg_jvp!", "u_prev")
    _arrays_alias(Jv, u_next) && _throw_model_alias("dg_jvp!", "u_next")
    _arrays_alias(Jv, v) && _throw_model_alias("dg_jvp!", "v")
    _check_dg_dt("dg_jvp!", dt)
    R = promote_type(
        eltype(model), eltype(u_prev), eltype(u_next), eltype(v), typeof(dt))
    promote_type(eltype(Jv), R) === eltype(Jv) || _throw_dg_narrow("dg_jvp!", eltype(Jv), R)
    u_mid = Vector{R}(undef, n)
    res_buf = Vector{R}(undef, n)
    return _dg_midpoint_jvp!(Jv, model, u_prev, u_next, v, dt, u_mid, res_buf)
end

"""
    project_constraints!(u::AbstractVector, model::AbstractFieldModel)

Project the algebraic (and gauge, when present) components of flat state vector `u` onto the
elliptic constraint manifold of `model` in place, and return `u`.
"""
function project_constraints! end

"""
    time_reversal!(out::AbstractVector, model::AbstractFieldModel, u::AbstractVector)

Apply the Onsager–Casimir time-reversal involution ``\\mathcal{T}`` of `model` to flat state
vector `u`, writing the reversed state into `out` and returning `out`.
"""
function time_reversal! end

@inline function _int_fits_float_type(::Type{I}, ::Type{F}) where {
        I <: Integer, F <: AbstractFloat}
    isconcretetype(I) || return false
    I === Bool && return false
    isbitstype(I) || return false
    bits = sizeof(I) * 8 - (I <: Signed ? 1 : 0)
    return bits <= precision(F)
end

"""
    time_reversal(model::AbstractFieldModel, u::AbstractVector) -> Vector

Return a fresh flat state vector equal to the Onsager–Casimir time-reversal involution
``\\mathcal{T}(u)`` of `model`, delegating to [`time_reversal!`](@ref).
"""
function time_reversal(model::AbstractFieldModel, u::AbstractVector)
    Base.has_offset_axes(u) && _throw_model_offset("time_reversal", "u")
    n = state_length(model)
    length(u) == n || _throw_model_length("time_reversal", "u", length(u), n)
    V = eltype(u)
    if !isconcretetype(V) || !(V <: Real) || V === Bool
        throw(ArgumentError(
            "time_reversal: u element type $V must be a concrete non-Bool Real"))
    end
    T = eltype(model)
    if V <: Integer && T <: AbstractFloat && !_int_fits_float_type(V, T)
        throw(ArgumentError(
            "time_reversal: u element type $V cannot be represented in $T without narrowing"))
    end
    R = promote_type(T, V)
    out = Vector{R}(undef, n)
    return time_reversal!(out, model, u)
end

# Deterministic SplitMix64 fill for reproducible structure checks without external RNG deps.
function _det_fill!(A::AbstractArray{T}, seed::UInt64) where {T}
    s = seed
    for i in eachindex(A)
        s += 0x9e3779b97f4a7c15
        z = s
        z = (z ⊻ (z >> 30)) * 0xbf58476d1ce4e5b9
        z = (z ⊻ (z >> 27)) * 0x94d049bb133111eb
        z = z ⊻ (z >> 31)
        u = Float64(z >> 11) * 0x1.0p-53
        A[i] = convert(T, 2.0 * u - 1.0)
    end
    return A
end

# Internal tolerance checks with true absolute/relative semantics: abs_err <= max(atol, rtol * scale).
@inline function _check_tol(abs_err::T, scale::T, atol::T, rtol::T) where {T}
    isfinite(abs_err) && isfinite(scale) || return false
    abs_err <= atol && return true
    scale > zero(T) || return false
    rel_err = abs_err / scale
    return isfinite(rel_err) && rel_err <= rtol
end

@inline function _check_scaled_tol(
        abs_hat::T, scale_hat::T, mult::Float64, atol::T, rtol::T
) where {T}
    isfinite(abs_hat) && isfinite(scale_hat) || return false
    iszero(abs_hat) && return true
    atol > zero(T) && Float64(abs_hat) * mult <= Float64(atol) && return true
    scale_hat > zero(T) || return false
    rel_err = abs_hat / scale_hat
    return isfinite(rel_err) && rel_err <= rtol
end

# Overflow-safe unit normalization: pre-scale by m = maximum(abs, u) so norm(u) cannot
# overflow to Inf when entries approach floatmax(T).
function _normalize_state(u::Vector{T}) where {T}
    m = isempty(u) ? zero(T) : maximum(abs, u)
    iszero(m) && return u, 0.0
    u_m = u ./ m
    s_m = convert(T, LinearAlgebra.norm(u_m))
    û = u_m ./ s_m
    return û, Float64(m) * Float64(s_m)
end

# Internal verification hooks extended by concrete models such as ReducedMHD.
_is_cubic_residual(::AbstractFieldModel) = false
_verify_bracket_error(model::AbstractFieldModel) = zero(eltype(model))
_verify_elliptic_error(model::AbstractFieldModel, ::AbstractVector) = zero(eltype(model))
_verify_invariant_errors(::AbstractFieldModel, ::AbstractVector) = NamedTuple()
function _verify_jvp_scale_floor(model::AbstractFieldModel, ::AbstractVector, ::AbstractVector)
    zero(eltype(model))
end

function _verify_bracket(model::AbstractFieldModel, atol::T, rtol::T) where {T}
    err = convert(T, _verify_bracket_error(model))
    ok = isfinite(err) && (err <= atol || err <= rtol)
    return ok, err
end

function _verify_elliptic(
        model::AbstractFieldModel, u::Vector{T}, atol::T, rtol::T
) where {T}
    err = convert(T, _verify_elliptic_error(model, u))
    ok = isfinite(err) && (err <= atol || err <= rtol)
    return ok, err
end

function _verify_invariants(
        model::AbstractFieldModel, u::Vector{T}, atol::T, rtol::T
) where {T}
    errs = _verify_invariant_errors(model, u)
    ok = all(e -> isfinite(e) && (e <= atol || e <= rtol), values(errs))
    return ok, errs
end

function _verify_jvp(model::AbstractFieldModel, u::Vector{T}, atol::T, rtol::T) where {T}
    n = state_length(model)
    v = Vector{T}(undef, n)
    u_plus = Vector{T}(undef, n)
    u_minus = Vector{T}(undef, n)
    r_plus = Vector{T}(undef, n)
    r_minus = Vector{T}(undef, n)
    jv = Vector{T}(undef, n)
    jv_fd = Vector{T}(undef, n)
    cubic = _is_cubic_residual(model)
    d_half = cubic ? Vector{T}(undef, n) : Vector{T}(undef, 0)

    u_max = isempty(u) ? zero(T) : maximum(abs, u)
    u_norm = convert(T, LinearAlgebra.norm(u))
    h_sub = cubic ? T(2) * floatmin(T) : floatmin(T)
    h_enlarged = T(16) * floatmin(T) * max(one(T), convert(T, sqrt(T(n))))
    max_rel = zero(T)
    all_ok = true
    for k in 1:2
        _det_fill!(v, UInt64(0x6d68645f6a767000) + UInt64(k))
        if cubic && k == 2 && u_norm >= h_sub && applicable(layout, model)
            # Scale each field block of v to its own magnitude in u so multi-scale cubic
            # models do not blow up small fields in r(u ± h * v).
            lay = layout(model)
            nf = length(lay)
            uf = view(u, 1:nf)
            vf = view(v, 1:nf)
            min_nz = zero(T)
            for name in keys(lay)
                uv = field_view(uf, lay, name)
                fn = convert(T, LinearAlgebra.norm(uv))
                if !iszero(fn)
                    min_nz = iszero(min_nz) ? fn : min(min_nz, fn)
                end
            end
            zero_scale = iszero(min_nz) ? one(T) : min(min_nz, one(T))
            for name in keys(lay)
                uv = field_view(uf, lay, name)
                vv = field_view(vf, lay, name)
                fn_raw = convert(T, LinearAlgebra.norm(uv))
                fn = iszero(fn_raw) ? zero_scale : fn_raw
                vn_raw = convert(T, LinearAlgebra.norm(vv))
                vn_blk = iszero(vn_raw) ? one(T) : vn_raw
                vv .*= (fn / vn_blk)
            end
            if n > nf
                ug = abs(u[n])
                v[n] = (iszero(ug) ? zero_scale : ug) * (v[n] >= zero(T) ? one(T) : -one(T))
            end
            v_norm = convert(T, LinearAlgebra.norm(v))
            if !iszero(v_norm) && isfinite(v_norm)
                v ./= v_norm
                h = v_norm
            else
                h = isfinite(u_norm) ? u_norm : u_max
            end
        else
            v_norm = LinearAlgebra.norm(v)
            if !iszero(v_norm)
                v ./= v_norm
            end
            # Unit-norm v: step matches ||u|| (or 1 when u == 0) so u ± h*v stays at scale ||u||.
            h = iszero(u_norm) ? one(T) : (isfinite(u_norm) ? u_norm : u_max)
        end
        # Only enlarge subnormal steps so normal states keep their natural step scale while
        # subnormal states still keep h / 2, h * v, and linear residual samples normal.
        h_raw = h
        if h_raw < h_sub
            h = h_enlarged
        end
        @. u_plus = u + h * v
        @. u_minus = u - h * v
        residual!(r_plus, model, u_plus)
        residual!(r_minus, model, u_minus)
        @. jv_fd = (r_plus - r_minus) / (T(2) * h)
        fd_scale = convert(T,
            (LinearAlgebra.norm(r_plus) + LinearAlgebra.norm(r_minus)) / (T(2) * h))

        if cubic
            h_half = h / T(2)
            @. u_plus = u + h_half * v
            @. u_minus = u - h_half * v
            residual!(r_plus, model, u_plus)
            residual!(r_minus, model, u_minus)
            @. d_half = (r_plus - r_minus) / (T(2) * h_half)
            @. jv_fd = d_half + (d_half / T(3) - jv_fd / T(3))
            fd_scale_half = convert(T,
                (LinearAlgebra.norm(r_plus) + LinearAlgebra.norm(r_minus)) /
                (T(2) * h_half))
            fd_scale = max(
                fd_scale,
                fd_scale_half,
                convert(T, fd_scale_half + fd_scale_half / T(3) + fd_scale / T(3))
            )
        end

        jvp!(jv, model, u, v)

        abs_err = convert(T, LinearAlgebra.norm(jv .- jv_fd))
        jv_norm = convert(T, LinearAlgebra.norm(jv))
        jv_fd_norm = convert(T, LinearAlgebra.norm(jv_fd))
        floor_scale = convert(T, _verify_jvp_scale_floor(model, u, v))
        deriv_scale = max(jv_norm, jv_fd_norm, floor_scale)
        scale = max(deriv_scale, fd_scale)
        rel_err = iszero(scale) ? abs_err : abs_err / scale
        enlarged_dominated = (h > h_raw) && !iszero(jv_fd_norm) &&
                             !_check_tol(abs_err, deriv_scale, atol, rtol) &&
                             _check_tol(jv_fd_norm, fd_scale, atol, rtol)
        if enlarged_dominated
            rel_err = max(rel_err, abs_err / deriv_scale)
        end
        all_ok &= _check_tol(abs_err, scale, atol, rtol) && !enlarged_dominated
        max_rel = max(max_rel, rel_err)
    end
    return all_ok, convert(T, max_rel)
end

function _validate_tol(name::String, val, ::Type{T}) where {T}
    if !(val isa Real) || val isa Bool || !isfinite(val) || val < 0
        throw(ArgumentError(
            "verify_structure: $name must be a finite non-negative Real (not Bool), got $(repr(val))"))
    end
    v = convert(T, val)
    isfinite(v) || throw(ArgumentError(
        "verify_structure: $name overflows $T for value $(repr(val))"))
    return v
end

"""
    verify_structure(model::AbstractFieldModel, state::AbstractVector;
                     atol = nothing, rtol = nothing, throw_on_failure::Bool = false)

Run pre-flight structural verification checks on `model` at `state`:
1. bracket total antisymmetry on deterministic pseudo-random fields (when applicable);
2. elliptic operator symmetry, gauge condition, and elliptic constraint residuals;
3. analytic [`jvp!`](@ref) accuracy against exact polynomial central differences (one-step
   central differences for quadratic residuals, two-step Richardson extrapolation for cubic
   residuals);
4. semi-discrete conservation of the model invariants at `state`; with active dissipation a
   model may skip these checks or replace them with a dissipation law of its own.

Each check passes when `abs_err <= max(atol, rtol * scale)` (equivalently `abs_err <= atol`
or `rel_err <= rtol`). When both `atol` and `rtol` are `nothing`, `atol = zero(T)` and
`rtol = 128 * eps(T)` are used where `T = eltype(model)`; passing only one sets the other to
`zero(T)`.

Returns a `NamedTuple` `(; passed, bracket_error, elliptic_error, jvp_error, invariant_errors)`
reporting the relative errors of the four checks. When `!passed && throw_on_failure`, throws
`AssertionError`.
"""
function verify_structure(
        model::AbstractFieldModel,
        state::AbstractVector;
        atol = nothing,
        rtol = nothing,
        throw_on_failure::Bool = false
)
    Base.has_offset_axes(state) && throw(ArgumentError(
        "verify_structure: state must use 1-based indexing"))
    n = state_length(model)
    length(state) == n || throw(DimensionMismatch(
        "verify_structure: state has length $(length(state)), expected $n"))
    all(isfinite, state) || throw(ArgumentError(
        "verify_structure: state contains non-finite entries"))

    T = eltype(model)
    u = Vector{T}(undef, n)
    @inbounds for i in 1:n
        val = convert(T, state[i])
        isfinite(val) || throw(ArgumentError(
            "verify_structure: state entry overflows $T to non-finite value"))
        u[i] = val
    end

    atol_T = atol === nothing ? zero(T) : _validate_tol("atol", atol, T)
    rtol_T = rtol === nothing ? (atol === nothing ? T(128) * eps(T) : zero(T)) :
             _validate_tol("rtol", rtol, T)

    bracket_ok, bracket_error = _verify_bracket(model, atol_T, rtol_T)
    elliptic_ok, elliptic_error = _verify_elliptic(model, u, atol_T, rtol_T)
    jvp_ok, jvp_error = _verify_jvp(model, u, atol_T, rtol_T)
    invariants_ok, invariant_errors = _verify_invariants(model, u, atol_T, rtol_T)

    passed = bracket_ok && isfinite(bracket_error) &&
             elliptic_ok && isfinite(elliptic_error) &&
             jvp_ok && isfinite(jvp_error) &&
             invariants_ok && all(isfinite, values(invariant_errors))

    if !passed && throw_on_failure
        throw(AssertionError(
            "verify_structure failed (atol = $atol_T, rtol = $rtol_T): " *
            "bracket_error = $bracket_error, elliptic_error = $elliptic_error, " *
            "jvp_error = $jvp_error, invariant_errors = $invariant_errors"))
    end

    return (; passed, bracket_error, elliptic_error, jvp_error, invariant_errors)
end
