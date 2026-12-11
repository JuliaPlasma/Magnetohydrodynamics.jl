"""
    AbstractDissipation

Abstract supertype for composable dissipation operators attached to semi-discrete field
models, such as [`DoubleBracketDissipation`](@ref).
"""
abstract type AbstractDissipation end

@doc raw"""
    DoubleBracketDissipation(nu)
    DoubleBracketDissipation{T}(nu)

Energy-dissipating, Casimir-preserving double-bracket dissipation operator parameterized by
non-negative dissipation strength ``\nu \ge 0``.

When attached to [`ReducedMHD`](@ref) (`dissipation = DoubleBracketDissipation(nu)`), adds
the weak-form nested-bracket tendencies

```math
\Delta r_\omega = +\nu\bigl(R(\omega, Z_1) + R(\bar{\psi}, Z_2)\bigr), \qquad
\Delta r_{\bar{\psi}} = +\nu\,R(\bar{\psi}, Z_1),
```

with ``Z_1 = \mathbb{M}^{-1}\bigl(R(\omega, \phi) + R(\psi, j)\bigr)`` and
``Z_2 = \mathbb{M}^{-1} R(\bar{\psi}, \phi)``, yielding exact semi-discrete energy
dissipation ``\dot{E}_{\mathrm{DB}} = -\nu\bigl(Z_1^\top \mathbb{M} Z_1 + Z_2^\top \mathbb{M} Z_2\bigr) \le 0``
while preserving ``C_{L^2}`` and ``C_{\mathrm{CH}}`` on all spline spaces (and ``C_{\mathrm{MH}}``
and circulation on periodic spaces) for every ``d_e \ge 0``.

`DoubleBracketDissipation(nu)` converts integer and rational inputs via `float(nu)` and
preserves `AbstractFloat` precision. Setting ``\nu = 0`` short-circuits dissipation
evaluation and matches the ideal model bit-for-bit.
"""
struct DoubleBracketDissipation{T <: AbstractFloat} <: AbstractDissipation
    nu::T
    function DoubleBracketDissipation{T}(nu) where {T <: AbstractFloat}
        isconcretetype(T) || throw(ArgumentError(
            "DoubleBracketDissipation: type parameter T must be a concrete AbstractFloat type, got $T"))
        if !(nu isa Real) || nu isa Bool || !isfinite(nu) || nu < 0
            throw(ArgumentError(
                "DoubleBracketDissipation: nu must be a finite Real >= 0 (not Bool), got $(repr(nu))"))
        end
        nu_f = nu isa AbstractFloat ? nu : float(nu)
        if !(nu_f isa AbstractFloat)
            throw(ArgumentError(
                "DoubleBracketDissipation: float(nu) must be an AbstractFloat, got $(typeof(nu_f)) for nu = $(repr(nu))"))
        end
        nu_T = convert(T, nu)
        isfinite(nu_T) || throw(ArgumentError(
            "DoubleBracketDissipation: nu overflows in $T for nu = $(repr(nu))"))
        if nu > 0 && iszero(nu_T)
            throw(ArgumentError(
                "DoubleBracketDissipation: positive nu underflows to zero in $T for nu = $(repr(nu))"))
        end
        nu_T = iszero(nu_T) ? zero(T) : nu_T
        return new{T}(nu_T)
    end
end

function DoubleBracketDissipation(nu)
    if !(nu isa Real) || nu isa Bool || !isfinite(nu) || nu < 0
        throw(ArgumentError(
            "DoubleBracketDissipation: nu must be a finite Real >= 0 (not Bool), got $(repr(nu))"))
    end
    nu_f = nu isa AbstractFloat ? nu : float(nu)
    if !(nu_f isa AbstractFloat)
        throw(ArgumentError(
            "DoubleBracketDissipation: float(nu) must be an AbstractFloat, got $(typeof(nu_f)) for nu = $(repr(nu))"))
    end
    return DoubleBracketDissipation{typeof(nu_f)}(nu)
end

Base.eltype(::DoubleBracketDissipation{T}) where {T} = T
Base.eltype(::Type{<:DoubleBracketDissipation{T}}) where {T} = T

@inline _has_active_dissipation(::Nothing) = false
@inline _has_active_dissipation(d::DoubleBracketDissipation) = !iszero(d.nu)

struct _DoubleBracketWorkspace{T}
    Z1::Matrix{T}
    Z2::Matrix{T}
    dZ1::Matrix{T}
    dZ2::Matrix{T}
    db_tmp1::Matrix{T}
    db_tmp2::Matrix{T}
end

function _DoubleBracketWorkspace(::Type{T}, nx::Int, ny::Int) where {T}
    return _DoubleBracketWorkspace{T}(
        Matrix{T}(undef, nx, ny),
        Matrix{T}(undef, nx, ny),
        Matrix{T}(undef, nx, ny),
        Matrix{T}(undef, nx, ny),
        Matrix{T}(undef, nx, ny),
        Matrix{T}(undef, nx, ny)
    )
end

function _validate_rmhd_dissipation(dissipation, ::Type{T}) where {T}
    dissipation === nothing && return nothing
    if !(dissipation isa DoubleBracketDissipation)
        throw(ArgumentError(
            "ReducedMHD: unsupported dissipation $(typeof(dissipation)), " *
            "expected nothing or DoubleBracketDissipation"))
    end
    nu = dissipation.nu
    nu_T = convert(T, nu)
    isfinite(nu_T) || throw(ArgumentError(
        "ReducedMHD: dissipation nu overflows in $T for nu = $(repr(nu))"))
    if nu > 0 && iszero(nu_T)
        throw(ArgumentError(
            "ReducedMHD: positive dissipation nu underflows to zero in $T for nu = $(repr(nu))"))
    end
    nu_T = iszero(nu_T) ? zero(T) : nu_T
    return DoubleBracketDissipation{T}(nu_T)
end

@noinline function _add_db_residual!(
        nu::T,
        dbw::_DoubleBracketWorkspace{T},
        br_ops::_BracketOps{T},
        r_ω::AbstractMatrix,
        r_ψ̄::AbstractMatrix,
        ω::AbstractMatrix,
        ψ̄::AbstractMatrix
) where {T}
    # Δr_ω = +ν (R(ω, Z1) + R(ψ̄, Z2)), Δr_ψ̄ = +ν R(ψ̄, Z1)
    _bracket_ops!(dbw.db_tmp1, br_ops, ω, dbw.Z1)
    _bracket_ops!(dbw.db_tmp2, br_ops, ψ̄, dbw.Z2)
    @. r_ω = r_ω + nu * (dbw.db_tmp1 + dbw.db_tmp2)

    _bracket_ops!(dbw.db_tmp1, br_ops, ψ̄, dbw.Z1)
    @. r_ψ̄ = r_ψ̄ + nu * dbw.db_tmp1
    return nothing
end

@inline function _add_double_bracket_residual!(
        ::Nothing,
        ::Nothing,
        ::_BracketOps,
        ::Any,
        ::AbstractMatrix,
        ::AbstractMatrix,
        ::AbstractMatrix,
        ::AbstractMatrix
)
    return nothing
end

@noinline function _add_double_bracket_residual!(
        diss::DoubleBracketDissipation{T},
        dbw::Union{Nothing, _DoubleBracketWorkspace{T}},
        br_ops::_BracketOps{T},
        mass_solver,
        r_ω::AbstractMatrix,
        r_ψ̄::AbstractMatrix,
        ω::AbstractMatrix,
        ψ̄::AbstractMatrix
) where {T}
    nu = diss.nu
    (iszero(nu) || dbw === nothing) && return nothing

    # Solve Z1 = M^{-1} r_ω^ideal and Z2 = M^{-1} r_ψ̄^ideal through contiguous Matrix{T} scratch.
    copyto!(dbw.db_tmp1, r_ω)
    PoissonSolvers.solve!(dbw.Z1, mass_solver, dbw.db_tmp1)
    copyto!(dbw.db_tmp1, r_ψ̄)
    PoissonSolvers.solve!(dbw.Z2, mass_solver, dbw.db_tmp1)

    return _add_db_residual!(nu, dbw, br_ops, r_ω, r_ψ̄, ω, ψ̄)
end

@noinline function _add_db_jvp!(
        nu::T,
        dbw::_DoubleBracketWorkspace{T},
        br_ops::_BracketOps{T},
        Jv_ω::AbstractMatrix,
        Jv_ψ̄::AbstractMatrix,
        ω::AbstractMatrix,
        ψ̄::AbstractMatrix,
        δω::AbstractMatrix,
        δψ̄::AbstractMatrix
) where {T}
    # ΔJv_ω = +ν (jvp_R(ω, Z1, δω, δZ1) + jvp_R(ψ̄, Z2, δψ̄, δZ2)), ΔJv_ψ̄ = +ν jvp_R(ψ̄, Z1, δψ̄, δZ1)
    _bracket_jvp_ops!(dbw.db_tmp1, br_ops, ω, dbw.Z1, δω, dbw.dZ1)
    _bracket_jvp_ops!(dbw.db_tmp2, br_ops, ψ̄, dbw.Z2, δψ̄, dbw.dZ2)
    @. Jv_ω = Jv_ω + nu * (dbw.db_tmp1 + dbw.db_tmp2)

    _bracket_jvp_ops!(dbw.db_tmp1, br_ops, ψ̄, dbw.Z1, δψ̄, dbw.dZ1)
    @. Jv_ψ̄ = Jv_ψ̄ + nu * dbw.db_tmp1
    return nothing
end

@inline function _add_double_bracket_jvp!(
        ::Nothing,
        ::Nothing,
        ::_BracketOps,
        ::Any,
        ::AbstractMatrix,
        ::AbstractMatrix,
        ::AbstractMatrix,
        ::AbstractMatrix,
        ::AbstractMatrix,
        ::AbstractMatrix,
        ::AbstractMatrix,
        ::AbstractMatrix,
        ::AbstractMatrix
)
    return nothing
end

@noinline function _add_double_bracket_jvp!(
        diss::DoubleBracketDissipation{T},
        dbw::Union{Nothing, _DoubleBracketWorkspace{T}},
        br_ops::_BracketOps{T},
        mass_solver,
        Jv_ω::AbstractMatrix,
        Jv_ψ̄::AbstractMatrix,
        ω::AbstractMatrix,
        ψ::AbstractMatrix,
        ψ̄::AbstractMatrix,
        φ::AbstractMatrix,
        j::AbstractMatrix,
        δω::AbstractMatrix,
        δψ̄::AbstractMatrix
) where {T}
    nu = diss.nu
    (iszero(nu) || dbw === nothing) && return nothing

    # Solve δZ1 = M^{-1} Jv_ω^ideal and δZ2 = M^{-1} Jv_ψ̄^ideal before updating Jv_ω, Jv_ψ̄.
    copyto!(dbw.db_tmp1, Jv_ω)
    PoissonSolvers.solve!(dbw.dZ1, mass_solver, dbw.db_tmp1)
    copyto!(dbw.db_tmp1, Jv_ψ̄)
    PoissonSolvers.solve!(dbw.dZ2, mass_solver, dbw.db_tmp1)

    # Compute base Z1 = M^{-1} (R(ω, φ) + R(ψ, j)) and Z2 = M^{-1} R(ψ̄, φ).
    _bracket_ops!(dbw.db_tmp1, br_ops, ω, φ)
    _bracket_ops!(dbw.db_tmp2, br_ops, ψ, j)
    dbw.db_tmp1 .+= dbw.db_tmp2
    PoissonSolvers.solve!(dbw.Z1, mass_solver, dbw.db_tmp1)

    _bracket_ops!(dbw.db_tmp1, br_ops, ψ̄, φ)
    PoissonSolvers.solve!(dbw.Z2, mass_solver, dbw.db_tmp1)

    return _add_db_jvp!(nu, dbw, br_ops, Jv_ω, Jv_ψ̄, ω, ψ̄, δω, δψ̄)
end
