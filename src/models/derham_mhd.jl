# Shared supertypes and methods of IdealMHD and InertialMHD, the two incompressible MHD models
# in primitive differential-form variables on a SimpleSplines.DeRhamComplex(V0; form = :curl),
# and of their preconditioners. Each model keeps its own residual, JVP, mass action,
# invariants and preconditioner kernel (`_apply_derham_precond!`).

abstract type _AbstractDeRhamMHDModel{T} <: AbstractFieldModel end

abstract type _AbstractDeRhamMHDPreconditioner{T} end

Base.eltype(::_AbstractDeRhamMHDModel{T}) where {T} = T
Base.eltype(::Type{<:_AbstractDeRhamMHDModel{T}}) where {T} = T
field_space(model::_AbstractDeRhamMHDModel) = model.space
layout(model::_AbstractDeRhamMHDModel) = model.layout
has_gauge(model::_AbstractDeRhamMHDModel) = model.gauge

Base.eltype(::_AbstractDeRhamMHDPreconditioner{T}) where {T} = T
Base.eltype(::Type{<:_AbstractDeRhamMHDPreconditioner{T}}) where {T} = T

# ---------------------------------------------------------------------------
# Constructor guards: `M` is the model type that names itself in the messages
# ---------------------------------------------------------------------------

function _check_derham_mhd_bc(
        ::Type{M}, V0::SimpleSplines.TensorProductBasis
) where {M <: _AbstractDeRhamMHDModel}
    bx, by = SimpleSplines.bases(V0)
    bcx = SimpleSplines.boundary(bx)
    bcy = SimpleSplines.boundary(by)
    if bcx isa SimpleSplines.Periodic && bcy isa SimpleSplines.Periodic
        return true
    elseif bcx == (SimpleSplines.Dirichlet(), SimpleSplines.Dirichlet()) &&
           bcy == (SimpleSplines.Dirichlet(), SimpleSplines.Dirichlet())
        return false
    end
    throw(ArgumentError(
        "$(nameof(M)): unsupported boundary conditions ($bcx, $bcy); expected Periodic() on " *
        "both axes or homogeneous Dirichlet() on both axes"))
end

function _validate_derham_nq(::Type{M}, nq) where {M <: _AbstractDeRhamMHDModel}
    nq === nothing && return nothing
    if nq isa Bool
        throw(ArgumentError(
            "$(nameof(M)): nq must be nothing, a positive Integer (not Bool), or a 2-tuple of positive Integers, got $(repr(nq))"))
    elseif nq isa Integer
        (nq >= 1 && nq <= typemax(Int)) || throw(ArgumentError(
            "$(nameof(M)): nq must be a positive Integer in 1:$(typemax(Int)), got $(repr(nq))"))
        return Int(nq)
    elseif nq isa Tuple
        length(nq) == 2 || throw(ArgumentError(
            "$(nameof(M)): nq tuple must have length 2, got length $(length(nq))"))
        a, b = nq
        if !(a isa Integer) || a isa Bool || a < 1 || a > typemax(Int) ||
           !(b isa Integer) || b isa Bool || b < 1 || b > typemax(Int)
            throw(ArgumentError(
                "$(nameof(M)): nq tuple entries must be positive Integers (not Bool), got $(repr(nq))"))
        end
        return (Int(a), Int(b))
    else
        throw(ArgumentError(
            "$(nameof(M)): nq must be nothing, a positive Integer, or a 2-tuple of positive Integers, got $(repr(nq))"))
    end
end

# ---------------------------------------------------------------------------
# Internal vector guard helpers
# ---------------------------------------------------------------------------

@inline function _check_derham_unary(
        fn::String, out_name::String, out::AbstractVector,
        model::_AbstractDeRhamMHDModel{T}, u::AbstractVector
) where {T}
    n = state_length(model)
    _check_vec(fn, out_name, out, n)
    _check_vec(fn, "u", u, n)
    _arrays_alias(out, u) && _throw_rmhd_alias(fn, "u")
    R = promote_type(T, eltype(u))
    promote_type(eltype(out), R) === eltype(out) || _throw_rmhd_narrow(fn, eltype(out), R)
    return R
end

@inline function _check_derham_jvp(
        Jv::AbstractVector, model::_AbstractDeRhamMHDModel{T}, u::AbstractVector,
        v::AbstractVector
) where {T}
    n = state_length(model)
    _check_vec("jvp!", "Jv", Jv, n)
    _check_vec("jvp!", "u", u, n)
    _check_vec("jvp!", "v", v, n)
    _arrays_alias(Jv, u) && _throw_rmhd_alias("jvp!", "u")
    _arrays_alias(Jv, v) && _throw_rmhd_alias("jvp!", "v")
    R = promote_type(T, eltype(u), eltype(v))
    promote_type(eltype(Jv), R) === eltype(Jv) || _throw_rmhd_narrow("jvp!", eltype(Jv), R)
    return R
end

# ---------------------------------------------------------------------------
# Weak divergence G' * M1 * U of a 1-form U = (ux, uy)
# ---------------------------------------------------------------------------

# `w` is the model's workspace of eltype `R` (`_IdealMHDWorkspace` or `_InertialMHDWorkspace`).
@inline function _weak_div!(
        out::AbstractMatrix,
        model::_AbstractDeRhamMHDModel,
        w,
        ux::AbstractMatrix,
        uy::AbstractMatrix,
        ::Type{R}
) where {R}
    LinearAlgebra.mul!(w.gpx, model.M_mx, ux)
    LinearAlgebra.mul!(w.mvx, w.gpx, model.M_byT)
    LinearAlgebra.mul!(out, model.DxT, w.mvx)
    LinearAlgebra.mul!(w.gpy, model.M_bx, uy)
    LinearAlgebra.mul!(w.mvy, w.gpy, model.M_myT)
    LinearAlgebra.mul!(out, w.mvy, model.Dy, one(R), one(R))
    return out
end

function _weak_div(model::_AbstractDeRhamMHDModel, ux::AbstractMatrix, uy::AbstractMatrix)
    mux = model.M_mx * ux * model.M_byT
    muy = model.M_bx * uy * model.M_myT
    return model.DxT * mux + muy * model.Dy, mux, muy
end

# ---------------------------------------------------------------------------
# Preconditioner refresh and application
# ---------------------------------------------------------------------------

@noinline function _throw_derham_pc_c(@nospecialize(c), ::Type{T}) where {T}
    throw(ArgumentError(
        "refresh!: c must be a finite positive Real representable in $T (not Bool), got $(repr(c))"))
end

@noinline function _throw_derham_pc_alias()
    throw(ArgumentError("apply_preconditioner!: z must not alias r"))
end

function GeometricSolvers.refresh!(
        pc::_AbstractDeRhamMHDPreconditioner{T}, u::AbstractVector, c
) where {T}
    n = state_length(pc.model)
    _check_pc_vec("refresh!", "u", u, n, T)
    if !(c isa Real) || c isa Bool || !isfinite(c) || c <= 0
        _throw_derham_pc_c(c, T)
    end
    c_T = convert(T, c)
    if !isfinite(c_T) || c_T <= zero(T)
        _throw_derham_pc_c(c, T)
    end
    pc.c = c_T
    pc.ready = true
    return nothing
end

function GeometricSolvers.refresh!(
        pc::_AbstractDeRhamMHDPreconditioner{T}, prob, x::AbstractVector, Fx, p
) where {T}
    if !(hasproperty(p, :model) && hasproperty(p, :u_prev) && hasproperty(p, :dt))
        _throw_pc_params()
    end
    p.model === pc.model || _throw_pc_model_mismatch()
    _check_one_stage_pc(string(nameof(typeof(pc))), p)

    dt = p.dt
    if !(dt isa Real) || dt isa Bool || !isfinite(dt) || dt <= 0
        _throw_pc_dt(dt, T)
    end
    dt_T = convert(T, dt)
    c = dt_T * inv(convert(T, 2))
    if !isfinite(c) || c <= zero(T)
        _throw_pc_dt(dt, T)
    end

    u_prev = p.u_prev
    u_prev isa AbstractVector || _throw_pc_params()
    n = state_length(pc.model)
    _check_pc_vec("refresh!", "x", x, n, T)
    _check_pc_vec("refresh!", "u_prev", u_prev, n, T)

    pc.c = c
    pc.ready = true
    return nothing
end

function GeometricSolvers.apply_preconditioner!(
        z::AbstractVector, pc::_AbstractDeRhamMHDPreconditioner{T}, r::AbstractVector
) where {T}
    pc.ready || _throw_pc_not_refreshed()
    n = state_length(pc.model)
    _check_pc_vec("apply_preconditioner!", "z", z, n, T)
    _check_pc_vec("apply_preconditioner!", "r", r, n, T)
    _arrays_alias(z, r) && _throw_derham_pc_alias()

    all_zero = true
    @inbounds for i in eachindex(r)
        ri = r[i]
        if !isfinite(ri)
            fill!(z, T(NaN))
            return z
        end
        if !iszero(ri)
            all_zero = false
        end
    end
    if all_zero
        fill!(z, zero(T))
        return z
    end
    return _apply_derham_precond!(z, pc, pc.model, r)
end

# ---------------------------------------------------------------------------
# Helpers of the benchmark initial conditions
# ---------------------------------------------------------------------------

function _derham_domain_extents(model::_AbstractDeRhamMHDModel{T}) where {T}
    bx, by = SimpleSplines.bases(model.complex.V0)
    dx = SimpleSplines.domain(bx)
    dy = SimpleSplines.domain(by)
    xmin = convert(T, SimpleSplines.leftendpoint(dx))
    xmax = convert(T, SimpleSplines.rightendpoint(dx))
    ymin = convert(T, SimpleSplines.leftendpoint(dy))
    ymax = convert(T, SimpleSplines.rightendpoint(dy))
    return xmin, xmax, ymin, ymax
end

# Leray/Hodge weak divergence projection: U <- U - G * phi with K0 * phi = G' * M1 * U
function _project_weak_divfree!(
        ux::AbstractMatrix{T}, uy::AbstractMatrix{T}, model::_AbstractDeRhamMHDModel{T}
) where {T}
    rhs, _, _ = _weak_div(model, ux, uy)
    phi = Matrix{T}(undef, size(model.complex.V0))
    PoissonSolvers.solve!(phi, model.poisson_solver, rhs)
    ux .-= model.Dx * phi
    uy .-= phi * model.DyT
    return nothing
end
