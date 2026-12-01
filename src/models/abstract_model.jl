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

"""
    project_constraints!(u::AbstractVector, model::AbstractFieldModel)

Project the algebraic (and gauge, when present) components of flat state vector `u` onto the
elliptic constraint manifold of `model` in place, and return `u`.
"""
function project_constraints! end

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

# Internal verification hooks extended by concrete models such as ReducedMHD.
_verify_bracket_error(model::AbstractFieldModel) = zero(eltype(model))
_verify_elliptic_error(model::AbstractFieldModel, ::AbstractVector) = zero(eltype(model))
_verify_invariant_errors(::AbstractFieldModel, ::AbstractVector) = NamedTuple()

function _verify_jvp_error(model::AbstractFieldModel, state::AbstractVector)
    T = eltype(model)
    n = state_length(model)
    u = Vector{T}(state)
    v = Vector{T}(undef, n)
    u_plus = Vector{T}(undef, n)
    u_minus = Vector{T}(undef, n)
    r_plus = Vector{T}(undef, n)
    r_minus = Vector{T}(undef, n)
    jv = Vector{T}(undef, n)
    jv_fd = Vector{T}(undef, n)

    u_norm = LinearAlgebra.norm(u)
    max_err = zero(T)
    for k in 1:2
        _det_fill!(v, UInt64(0x6d68645f6a767000) + UInt64(k))
        v_norm = LinearAlgebra.norm(v)
        h = iszero(v_norm) ? one(T) : max(u_norm, one(T)) / v_norm
        @. u_plus = u + h * v
        @. u_minus = u - h * v
        residual!(r_plus, model, u_plus)
        residual!(r_minus, model, u_minus)
        @. jv_fd = (r_plus - r_minus) / (T(2) * h)
        jvp!(jv, model, u, v)

        diff_norm = LinearAlgebra.norm(jv .- jv_fd)
        scale = max(
            LinearAlgebra.norm(jv),
            LinearAlgebra.norm(jv_fd),
            (LinearAlgebra.norm(r_plus) + LinearAlgebra.norm(r_minus)) / (T(2) * h)
        )
        err = iszero(scale) ? diff_norm : diff_norm / scale
        max_err = max(max_err, err)
    end
    return max_err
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
3. analytic [`jvp!`](@ref) accuracy against exact quadratic central differences;
4. semi-discrete conservation of all model invariants at `state`.

Returns a `NamedTuple` `(; passed, bracket_error, elliptic_error, jvp_error, invariant_errors)`.
When `!passed && throw_on_failure`, throws `AssertionError`.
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
    tol = if atol === nothing && rtol === nothing
        T(128) * eps(T)
    elseif atol !== nothing && rtol === nothing
        _validate_tol("atol", atol, T)
    elseif atol === nothing && rtol !== nothing
        _validate_tol("rtol", rtol, T)
    else
        max(_validate_tol("atol", atol, T), _validate_tol("rtol", rtol, T))
    end

    bracket_error = _verify_bracket_error(model)
    elliptic_error = _verify_elliptic_error(model, state)
    jvp_error = _verify_jvp_error(model, state)
    invariant_errors = _verify_invariant_errors(model, state)

    passed = isfinite(bracket_error) && bracket_error <= tol &&
             isfinite(elliptic_error) && elliptic_error <= tol &&
             isfinite(jvp_error) && jvp_error <= tol &&
             all(e -> isfinite(e) && e <= tol, values(invariant_errors))

    if !passed && throw_on_failure
        throw(AssertionError(
            "verify_structure failed (tol = $tol): " *
            "bracket_error = $bracket_error, elliptic_error = $elliptic_error, " *
            "jvp_error = $jvp_error, invariant_errors = $invariant_errors"))
    end

    return (; passed, bracket_error, elliptic_error, jvp_error, invariant_errors)
end
