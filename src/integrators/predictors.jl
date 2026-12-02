"""
    AbstractPredictor

Abstract supertype for warm-start initial-guess predictors used by implicit time integrators.

Concrete subtypes are [`PreviousState`](@ref), [`LinearExtrapolation`](@ref), and
[`HermiteExtrapolation`](@ref).
"""
abstract type AbstractPredictor end

"""
    PreviousState()

Zero-order predictor that initializes the next state (or every internal Runge–Kutta stage) to
the last accepted state ``u^n``.
"""
struct PreviousState <: AbstractPredictor end

"""
    LinearExtrapolation()

First-order variable-step linear predictor. Falls back to [`PreviousState`](@ref) on the first
step and extrapolates linearly through ``(t_{n-1}, u^{n-1})`` and ``(t_n, u^n)`` to
``t_n + c\\,\\Delta t`` on subsequent steps.
"""
struct LinearExtrapolation <: AbstractPredictor end

"""
    HermiteExtrapolation()

Four-point variable-step cubic polynomial predictor (equivalently, cubic Hermite extrapolation
through ``(t_{n-3}, u^{n-3})``, ``(t_{n-2}, u^{n-2})``, ``(t_{n-1}, u^{n-1})``, and
``(t_n, u^n)``). Ramps polynomial degree ``0 \\to 1 \\to 2 \\to 3`` across accepted steps
``1 \\to 2 \\to 3 \\to \\ge 4`` using stored step sizes, requires no mass-matrix inversion,
works identically on ODEs and DAEs, and allocates zero bytes per warm step.
"""
struct HermiteExtrapolation <: AbstractPredictor end

mutable struct _PredictorHistory{T, P <: AbstractPredictor}
    predictor::P
    count::Int
    dt1::T
    dt2::T
    dt3::T
    u1::Vector{T}
    u2::Vector{T}
    u3::Vector{T}
end

function _PredictorHistory(predictor::PreviousState, ::Type{T}, ::Int) where {T}
    return _PredictorHistory{T, PreviousState}(
        predictor, 0, zero(T), zero(T), zero(T), Vector{T}(), Vector{T}(), Vector{T}())
end

function _PredictorHistory(predictor::LinearExtrapolation, ::Type{T}, n::Int) where {T}
    return _PredictorHistory{T, LinearExtrapolation}(
        predictor, 0, zero(T), zero(T), zero(T), zeros(T, n), Vector{T}(), Vector{T}())
end

function _PredictorHistory(predictor::HermiteExtrapolation, ::Type{T}, n::Int) where {T}
    return _PredictorHistory{T, HermiteExtrapolation}(
        predictor, 0, zero(T), zero(T), zero(T), zeros(T, n), zeros(T, n), zeros(T, n))
end

function _reset_history!(hist::_PredictorHistory{T}) where {T}
    hist.count = 0
    hist.dt1 = zero(T)
    hist.dt2 = zero(T)
    hist.dt3 = zero(T)
    fill!(hist.u1, zero(T))
    fill!(hist.u2, zero(T))
    fill!(hist.u3, zero(T))
    return hist
end

@inline function _push_history!(
        hist::_PredictorHistory{T, PreviousState}, ::AbstractVector{T}, ::T
) where {T}
    return hist
end

@inline function _push_history!(
        hist::_PredictorHistory{T, LinearExtrapolation}, u_prev::AbstractVector{T}, dt::T
) where {T}
    copyto!(hist.u1, u_prev)
    hist.dt1 = dt
    hist.count = 1
    return hist
end

@inline function _push_history!(
        hist::_PredictorHistory{T, HermiteExtrapolation}, u_prev::AbstractVector{T}, dt::T
) where {T}
    # Rotate buffer references in O(1) without allocation: recycle u3 to hold u_prev.
    tmp = hist.u3
    hist.u3 = hist.u2
    hist.u2 = hist.u1
    hist.u1 = tmp
    copyto!(hist.u1, u_prev)
    hist.dt3 = hist.dt2
    hist.dt2 = hist.dt1
    hist.dt1 = dt
    hist.count = min(hist.count + 1, 3)
    return hist
end

# Write polynomial extrapolation at t_n + c * dt into dst (length n).
# All Lagrange basis weights are computed from positive step-size sums scaled by max step size
# to avoid catastrophic cancellation and overflow/underflow.
@inline function _predict_at!(
        dst::AbstractVector{T},
        u::AbstractVector{T},
        ::_PredictorHistory{T, PreviousState},
        ::T,
        ::T
) where {T}
    copyto!(dst, u)
    return dst
end

@inline function _predict_linear!(
        dst::AbstractVector{T},
        u::AbstractVector{T},
        u1::AbstractVector{T},
        h1::T,
        tau::T
) where {T}
    s = max(tau, h1)
    w1 = -(tau / s) / (h1 / s)
    if !isfinite(w1)
        copyto!(dst, u)
        return dst
    end
    @inbounds for i in eachindex(dst, u, u1)
        ui = u[i]
        val = ui + w1 * (u1[i] - ui)
        if !isfinite(val)
            copyto!(dst, u)
            return dst
        end
        dst[i] = val
    end
    return dst
end

@inline function _predict_quadratic!(
        dst::AbstractVector{T},
        u::AbstractVector{T},
        u1::AbstractVector{T},
        u2::AbstractVector{T},
        h1::T,
        h2::T,
        tau::T
) where {T}
    s = max(tau, h1, h2)
    ts = tau / s
    a1 = h1 / s
    a2 = h2 / s
    a12 = a1 + a2

    l1 = -(ts * (ts + a12)) / (a1 * a2)
    l2 = (ts * (ts + a1)) / (a12 * a2)
    if !(isfinite(l1) && isfinite(l2))
        return _predict_linear!(dst, u, u1, h1, tau)
    end
    @inbounds for i in eachindex(dst, u, u1, u2)
        ui = u[i]
        val = ui + l1 * (u1[i] - ui) + l2 * (u2[i] - ui)
        if !isfinite(val)
            return _predict_linear!(dst, u, u1, h1, tau)
        end
        dst[i] = val
    end
    return dst
end

@inline function _predict_cubic!(
        dst::AbstractVector{T},
        u::AbstractVector{T},
        u1::AbstractVector{T},
        u2::AbstractVector{T},
        u3::AbstractVector{T},
        h1::T,
        h2::T,
        h3::T,
        tau::T
) where {T}
    s = max(tau, h1, h2, h3)
    ts = tau / s
    a1 = h1 / s
    a2 = h2 / s
    a3 = h3 / s
    a12 = a1 + a2
    a23 = a2 + a3
    a123 = a12 + a3

    t1 = ts + a1
    t12 = ts + a12
    t123 = ts + a123

    l1 = -(ts * t12 * t123) / (a1 * a2 * a23)
    l2 = (ts * t1 * t123) / (a12 * a2 * a3)
    l3 = -(ts * t1 * t12) / (a123 * a23 * a3)
    if !(isfinite(l1) && isfinite(l2) && isfinite(l3))
        return _predict_quadratic!(dst, u, u1, u2, h1, h2, tau)
    end
    @inbounds for i in eachindex(dst, u, u1, u2, u3)
        ui = u[i]
        val = ui + l1 * (u1[i] - ui) + l2 * (u2[i] - ui) + l3 * (u3[i] - ui)
        if !isfinite(val)
            return _predict_quadratic!(dst, u, u1, u2, h1, h2, tau)
        end
        dst[i] = val
    end
    return dst
end

@inline function _predict_at!(
        dst::AbstractVector{T},
        u::AbstractVector{T},
        hist::_PredictorHistory{T, LinearExtrapolation},
        dt::T,
        c::T
) where {T}
    if hist.count < 1
        copyto!(dst, u)
        return dst
    end
    return _predict_linear!(dst, u, hist.u1, hist.dt1, c * dt)
end

@inline function _predict_at!(
        dst::AbstractVector{T},
        u::AbstractVector{T},
        hist::_PredictorHistory{T, HermiteExtrapolation},
        dt::T,
        c::T
) where {T}
    cnt = hist.count
    if cnt <= 0
        copyto!(dst, u)
        return dst
    elseif cnt == 1
        return _predict_linear!(dst, u, hist.u1, hist.dt1, c * dt)
    elseif cnt == 2
        return _predict_quadratic!(dst, u, hist.u1, hist.u2, hist.dt1, hist.dt2, c * dt)
    else
        return _predict_cubic!(
            dst, u, hist.u1, hist.u2, hist.u3, hist.dt1, hist.dt2, hist.dt3, c * dt)
    end
end
