struct _RMHDWorkspace{T}
    tmp::Matrix{T}
    rhs::Matrix{T}
    phi::Matrix{T}
    psi::Matrix{T}
    j::Matrix{T}
    dphi::Matrix{T}
    dpsi::Matrix{T}
    dj::Matrix{T}
    psi_bar::Matrix{T}
    dpsi_bar::Matrix{T}
    br_tmp::Matrix{T}
end

function _RMHDWorkspace(::Type{T}, nx::Int, ny::Int) where {T}
    return _RMHDWorkspace{T}(
        Matrix{T}(undef, nx, ny),
        Matrix{T}(undef, nx, ny),
        Matrix{T}(undef, nx, ny),
        Matrix{T}(undef, nx, ny),
        Matrix{T}(undef, nx, ny),
        Matrix{T}(undef, nx, ny),
        Matrix{T}(undef, nx, ny),
        Matrix{T}(undef, nx, ny),
        Matrix{T}(undef, nx, ny),
        Matrix{T}(undef, nx, ny),
        Matrix{T}(undef, nx, ny)
    )
end

function _is_periodic_space(space::FieldSpace)
    bx, by = SimpleSplines.bases(SimpleSplines.basis(space))
    return bx isa SimpleSplines.PeriodicBSplineBasis &&
           by isa SimpleSplines.PeriodicBSplineBasis
end

@doc raw"""
    ReducedMHD(space::FieldSpace{T};
               de = zero(T),
               formulation::Symbol = :reduced,
               bracket = CyclicBracket(space))

Galerkin weak-form Ideal (``d_e = 0``) and Inertial (``d_e > 0``) 2D Reduced
Magnetohydrodynamics model on a scalar [`FieldSpace`](@ref) `space`.

Two formulations are supported:
- `formulation = :reduced`: 2-field system with dynamical fields `(:omega, :psi_bar)` and no
  algebraic fields (`has_gauge == false`, `state_length == 2 * nbasis(space)`), eliminating
  ``\phi``, ``\psi``, and ``j`` via fast 2D spline elliptic solves.
- `formulation = :coupled`: 4-field DAE system with dynamical fields `(:omega, :psi)`,
  algebraic fields `(:phi, :j)`, and an appended scalar Lagrange multiplier ``\lambda``
  enforcing ``\int_\Omega \phi\,dx\,dy = 0`` when both axes of `space` are periodic
  (`has_gauge == true`, `state_length == 4 * nbasis(space) + 1`), or without a gauge slot on
  homogeneous Dirichlet spaces (`has_gauge == false`, `state_length == 4 * nbasis(space)`).

The preallocated workspace makes [`mass_apply!`](@ref), [`residual!`](@ref), [`jvp!`](@ref),
and [`project_constraints!`](@ref) allocation-free on matching `Vector{T}` buffers. One model
instance belongs to one task.
"""
struct ReducedMHD{
    T,
    F,
    LAY <: FieldLayout,
    BR <: AbstractBracket{T},
    PS,
    MS
} <: AbstractFieldModel
    layout::LAY
    bracket::BR
    de::T
    formulation::Symbol
    periodic::Bool
    gauge::Bool
    M1::SparseArrays.SparseMatrixCSC{T, Int}
    K1::SparseArrays.SparseMatrixCSC{T, Int}
    M2T::SparseArrays.SparseMatrixCSC{T, Int}
    K2T::SparseArrays.SparseMatrixCSC{T, Int}
    iota::Matrix{T}
    area::T
    poisson_solver::PS
    helmholtz_solver::Union{Nothing, MS}
    mass_solver::MS
    work::_RMHDWorkspace{T}
end

function ReducedMHD(
        space::FieldSpace{T};
        de = zero(T),
        formulation::Symbol = :reduced,
        bracket = CyclicBracket(space)
) where {T}
    if !(de isa Real) || de isa Bool || !isfinite(de) || de < 0
        throw(ArgumentError(
            "ReducedMHD: de must be a finite Real >= 0 (not Bool), got $(repr(de))"))
    end
    de_T = convert(T, de)
    isfinite(de_T) || throw(ArgumentError(
        "ReducedMHD: de overflows in $T for de = $(repr(de))"))
    de_T = iszero(de_T) ? zero(T) : de_T
    de2 = de_T * de_T
    isfinite(de2) || throw(ArgumentError(
        "ReducedMHD: de^2 overflows in $T for de = $(repr(de))"))

    if formulation !== :reduced && formulation !== :coupled
        throw(ArgumentError(
            "ReducedMHD: unknown formulation $(repr(formulation)), expected :reduced or :coupled"))
    end

    if !(bracket isa AbstractBracket)
        throw(ArgumentError(
            "ReducedMHD: bracket must be an AbstractBracket, got $(typeof(bracket))"))
    end
    bracket.space === space || throw(ArgumentError(
        "ReducedMHD: bracket space does not match model FieldSpace"))

    b = SimpleSplines.basis(space)
    # Build PoissonSolverSpline first to reject singular non-periodic bases (Free/Neumann).
    poisson_solver = PoissonSolvers.PoissonSolverSpline(b)
    mass_solver = PoissonSolvers.HelmholtzSolverSpline(b, one(T), zero(T))
    helmholtz_solver = iszero(de_T) ? nothing :
                       PoissonSolvers.HelmholtzSolverSpline(b, one(T), de2)

    # Extract 1D mass/stiffness operators from the default basis quadrature so factored M, K,
    # and ι match PoissonSolverSpline and HelmholtzSolverSpline even when space uses custom nq.
    elliptic_quad = SimpleSplines.TensorProductQuadrature(b)
    qx, qy = SimpleSplines.quadratures(elliptic_quad)
    M1 = SparseArrays.SparseMatrixCSC{T, Int}(SimpleSplines.mass_matrix(qx))
    K1 = SparseArrays.SparseMatrixCSC{T, Int}(SimpleSplines.stiffness_matrix(qx))
    M2 = SimpleSplines.mass_matrix(qy)
    K2 = SimpleSplines.stiffness_matrix(qy)
    M2T = SparseArrays.SparseMatrixCSC{T, Int}(transpose(M2))
    K2T = SparseArrays.SparseMatrixCSC{T, Int}(transpose(K2))

    ix = SimpleSplines.basis_integrals(qx)
    iy = SimpleSplines.basis_integrals(qy)
    iota = Matrix{T}(ix * transpose(iy))
    area = sum(iota)

    periodic = _is_periodic_space(space)
    gauge = (formulation === :coupled) && periodic

    mfs = if formulation === :reduced
        MultiFieldSpace((; omega = space, psi_bar = space))
    else
        MultiFieldSpace((; omega = space, psi = space), (; phi = space, j = space))
    end
    lay = FieldLayout(mfs)
    nx, ny = size(space)
    work = _RMHDWorkspace(T, nx, ny)

    return ReducedMHD{
        T,
        formulation,
        typeof(lay),
        typeof(bracket),
        typeof(poisson_solver),
        typeof(mass_solver)
    }(
        lay, bracket, de_T, formulation, periodic, gauge,
        M1, K1, M2T, K2T, iota, area,
        poisson_solver, helmholtz_solver, mass_solver, work
    )
end

@inline _scalar_space(model::ReducedMHD) = model.bracket.space

function field_space(model::ReducedMHD{T, :reduced}) where {T}
    sp = _scalar_space(model)
    return MultiFieldSpace((; omega = sp, psi_bar = sp))
end

function field_space(model::ReducedMHD{T, :coupled}) where {T}
    sp = _scalar_space(model)
    return MultiFieldSpace((; omega = sp, psi = sp), (; phi = sp, j = sp))
end

layout(model::ReducedMHD) = model.layout
has_gauge(model::ReducedMHD) = model.gauge

# ---------------------------------------------------------------------------
# Internal vector guards and factored 2D operator helpers
# ---------------------------------------------------------------------------

@noinline function _throw_rmhd_offset(fn::String, arg::String)
    throw(ArgumentError("$fn: $arg must use 1-based indexing"))
end

@noinline function _throw_rmhd_length(fn::String, arg::String, got::Int, expected::Int)
    throw(DimensionMismatch("$fn: $arg has length $got, expected $expected"))
end

@noinline function _throw_rmhd_alias(fn::String, arg::String)
    throw(ArgumentError("$fn: output aliases input $arg"))
end

@noinline function _throw_rmhd_narrow(fn::String, outT::Type, reqT::Type)
    throw(ArgumentError(
        "$fn: output element type $outT cannot hold promoted element type $reqT without narrowing"))
end

@inline function _check_vec(fn::String, arg::String, v::AbstractVector, n::Int)
    Base.has_offset_axes(v) && _throw_rmhd_offset(fn, arg)
    length(v) == n || _throw_rmhd_length(fn, arg, length(v), n)
    return nothing
end

@inline function _apply_mass!(
        out::AbstractMatrix,
        tmp::AbstractMatrix,
        M1::SparseArrays.SparseMatrixCSC{T, Int},
        M2T::SparseArrays.SparseMatrixCSC{T, Int},
        U::AbstractMatrix
) where {T}
    LinearAlgebra.mul!(tmp, M1, U)
    LinearAlgebra.mul!(out, tmp, M2T)
    return out
end

@inline function _apply_stiffness!(
        out::AbstractMatrix,
        tmp::AbstractMatrix,
        M1::SparseArrays.SparseMatrixCSC{T, Int},
        K1::SparseArrays.SparseMatrixCSC{T, Int},
        M2T::SparseArrays.SparseMatrixCSC{T, Int},
        K2T::SparseArrays.SparseMatrixCSC{T, Int},
        U::AbstractMatrix
) where {T}
    R = eltype(out)
    LinearAlgebra.mul!(tmp, K1, U)
    LinearAlgebra.mul!(out, tmp, M2T)
    LinearAlgebra.mul!(tmp, M1, U)
    LinearAlgebra.mul!(out, tmp, K2T, one(R), one(R))
    return out
end

@inline function _solve_reduced_phi_j_ideal!(
        phi::Matrix{T},
        j::Matrix{T},
        rhs::Matrix{T},
        tmp::Matrix{T},
        model::ReducedMHD{T, :reduced},
        ω::AbstractMatrix,
        ψ̄::AbstractMatrix
) where {T}
    _apply_mass!(rhs, tmp, model.M1, model.M2T, ω)
    PoissonSolvers.solve!(phi, model.poisson_solver, rhs)
    _apply_stiffness!(rhs, tmp, model.M1, model.K1, model.M2T, model.K2T, ψ̄)
    PoissonSolvers.solve!(j, model.mass_solver, rhs)
    return nothing
end

@inline function _solve_reduced_phi_psi_j_inertial!(
        phi::Matrix{T},
        psi::Matrix{T},
        j::Matrix{T},
        rhs::Matrix{T},
        tmp::Matrix{T},
        model::ReducedMHD{T, :reduced},
        hs,
        ω::AbstractMatrix,
        ψ̄::AbstractMatrix
) where {T}
    _apply_mass!(rhs, tmp, model.M1, model.M2T, ω)
    PoissonSolvers.solve!(phi, model.poisson_solver, rhs)
    _apply_mass!(rhs, tmp, model.M1, model.M2T, ψ̄)
    PoissonSolvers.solve!(psi, hs, rhs)
    _apply_stiffness!(rhs, tmp, model.M1, model.K1, model.M2T, model.K2T, psi)
    PoissonSolvers.solve!(j, model.mass_solver, rhs)
    return nothing
end

# ---------------------------------------------------------------------------
# mass_apply!
# ---------------------------------------------------------------------------

function mass_apply!(
        out::AbstractVector, model::ReducedMHD{T, :reduced}, u::AbstractVector
) where {T}
    n = state_length(model)
    _check_vec("mass_apply!", "out", out, n)
    _check_vec("mass_apply!", "u", u, n)
    _arrays_alias(out, u) && _throw_rmhd_alias("mass_apply!", "u")
    R = promote_type(T, eltype(u))
    promote_type(eltype(out), R) === eltype(out) ||
        _throw_rmhd_narrow("mass_apply!", eltype(out), R)

    lay = model.layout
    ω = field_view(u, lay, :omega)
    ψ̄ = field_view(u, lay, :psi_bar)
    out_ω = field_view(out, lay, :omega)
    out_ψ̄ = field_view(out, lay, :psi_bar)
    tmp = R === T ? model.work.tmp : Matrix{R}(undef, size(_scalar_space(model))...)

    _apply_mass!(out_ω, tmp, model.M1, model.M2T, ω)
    _apply_mass!(out_ψ̄, tmp, model.M1, model.M2T, ψ̄)
    return out
end

function mass_apply!(
        out::AbstractVector, model::ReducedMHD{T, :coupled}, u::AbstractVector
) where {T}
    n = state_length(model)
    _check_vec("mass_apply!", "out", out, n)
    _check_vec("mass_apply!", "u", u, n)
    _arrays_alias(out, u) && _throw_rmhd_alias("mass_apply!", "u")
    R = promote_type(T, eltype(u))
    promote_type(eltype(out), R) === eltype(out) ||
        _throw_rmhd_narrow("mass_apply!", eltype(out), R)

    lay = model.layout
    n_fields = length(lay)
    uf = view(u, 1:n_fields)
    of = view(out, 1:n_fields)
    ω = field_view(uf, lay, :omega)
    ψ = field_view(uf, lay, :psi)
    j = field_view(uf, lay, :j)
    out_ω = field_view(of, lay, :omega)
    out_ψ = field_view(of, lay, :psi)
    out_φ = field_view(of, lay, :phi)
    out_j = field_view(of, lay, :j)

    sz = size(_scalar_space(model))
    tmp = R === T ? model.work.tmp : Matrix{R}(undef, sz...)
    _apply_mass!(out_ω, tmp, model.M1, model.M2T, ω)

    if iszero(model.de)
        _apply_mass!(out_ψ, tmp, model.M1, model.M2T, ψ)
    else
        de2 = model.de * model.de
        psi_bar = R === T ? model.work.psi_bar : Matrix{R}(undef, sz...)
        @. psi_bar = ψ + de2 * j
        _apply_mass!(out_ψ, tmp, model.M1, model.M2T, psi_bar)
    end

    fill!(out_φ, zero(eltype(out)))
    fill!(out_j, zero(eltype(out)))
    if model.gauge
        @inbounds out[n] = zero(eltype(out))
    end
    return out
end

# ---------------------------------------------------------------------------
# residual!
# ---------------------------------------------------------------------------

function residual!(
        r::AbstractVector, model::ReducedMHD{T, :reduced}, u::AbstractVector
) where {T}
    n = state_length(model)
    _check_vec("residual!", "r", r, n)
    _check_vec("residual!", "u", u, n)
    _arrays_alias(r, u) && _throw_rmhd_alias("residual!", "u")
    R = promote_type(T, eltype(u))
    promote_type(eltype(r), R) === eltype(r) ||
        _throw_rmhd_narrow("residual!", eltype(r), R)

    lay = model.layout
    ω = field_view(u, lay, :omega)
    ψ̄ = field_view(u, lay, :psi_bar)
    r_ω = field_view(r, lay, :omega)
    r_ψ̄ = field_view(r, lay, :psi_bar)
    w = model.work
    hs = model.helmholtz_solver

    if hs === nothing
        _solve_reduced_phi_j_ideal!(w.phi, w.j, w.rhs, w.tmp, model, ω, ψ̄)
        bracket!(r_ω, model.bracket, ω, w.phi)
        bracket!(w.br_tmp, model.bracket, ψ̄, w.j)
    else
        _solve_reduced_phi_psi_j_inertial!(w.phi, w.psi, w.j, w.rhs, w.tmp, model, hs, ω, ψ̄)
        bracket!(r_ω, model.bracket, ω, w.phi)
        bracket!(w.br_tmp, model.bracket, w.psi, w.j)
    end
    r_ω .+= w.br_tmp
    bracket!(r_ψ̄, model.bracket, ψ̄, w.phi)
    return r
end

function residual!(
        r::AbstractVector, model::ReducedMHD{T, :coupled}, u::AbstractVector
) where {T}
    n = state_length(model)
    _check_vec("residual!", "r", r, n)
    _check_vec("residual!", "u", u, n)
    _arrays_alias(r, u) && _throw_rmhd_alias("residual!", "u")
    R = promote_type(T, eltype(u))
    promote_type(eltype(r), R) === eltype(r) ||
        _throw_rmhd_narrow("residual!", eltype(r), R)

    lay = model.layout
    n_fields = length(lay)
    uf = view(u, 1:n_fields)
    rf = view(r, 1:n_fields)
    ω = field_view(uf, lay, :omega)
    ψ = field_view(uf, lay, :psi)
    φ = field_view(uf, lay, :phi)
    j = field_view(uf, lay, :j)
    r_ω = field_view(rf, lay, :omega)
    r_ψ = field_view(rf, lay, :psi)
    r_φ = field_view(rf, lay, :phi)
    r_j = field_view(rf, lay, :j)

    sz = size(_scalar_space(model))
    tmp = R === T ? model.work.tmp : Matrix{R}(undef, sz...)
    br_tmp = R === T ? model.work.br_tmp : Matrix{R}(undef, sz...)

    # Vorticity residual: R(ω, φ) + R(ψ, j)
    bracket!(r_ω, model.bracket, ω, φ)
    bracket!(br_tmp, model.bracket, ψ, j)
    r_ω .+= br_tmp

    # Ohm's law residual: R(ψ + d_e^2 * j, φ)
    if iszero(model.de)
        bracket!(r_ψ, model.bracket, ψ, φ)
    else
        de2 = model.de * model.de
        psi_bar = R === T ? model.work.psi_bar : Matrix{R}(undef, sz...)
        @. psi_bar = ψ + de2 * j
        bracket!(r_ψ, model.bracket, psi_bar, φ)
    end

    # Poisson constraint: K * φ + λ * ι - M * ω (omitting λ * ι when !has_gauge)
    _apply_stiffness!(r_φ, tmp, model.M1, model.K1, model.M2T, model.K2T, φ)
    _apply_mass!(br_tmp, tmp, model.M1, model.M2T, ω)
    if model.gauge
        λ = @inbounds u[n]
        @. r_φ = r_φ + λ * model.iota - br_tmp
    else
        @. r_φ = r_φ - br_tmp
    end

    # Current constraint: M * j - K * ψ
    _apply_mass!(r_j, tmp, model.M1, model.M2T, j)
    _apply_stiffness!(br_tmp, tmp, model.M1, model.K1, model.M2T, model.K2T, ψ)
    @. r_j = r_j - br_tmp

    # Gauge constraint: dot(ι, φ)
    if model.gauge
        @inbounds r[n] = LinearAlgebra.dot(model.iota, φ)
    end
    return r
end

# ---------------------------------------------------------------------------
# jvp!
# ---------------------------------------------------------------------------

function jvp!(
        Jv::AbstractVector,
        model::ReducedMHD{T, :reduced},
        u::AbstractVector,
        v::AbstractVector
) where {T}
    n = state_length(model)
    _check_vec("jvp!", "Jv", Jv, n)
    _check_vec("jvp!", "u", u, n)
    _check_vec("jvp!", "v", v, n)
    _arrays_alias(Jv, u) && _throw_rmhd_alias("jvp!", "u")
    _arrays_alias(Jv, v) && _throw_rmhd_alias("jvp!", "v")
    R = promote_type(T, eltype(u), eltype(v))
    promote_type(eltype(Jv), R) === eltype(Jv) ||
        _throw_rmhd_narrow("jvp!", eltype(Jv), R)

    lay = model.layout
    ω = field_view(u, lay, :omega)
    ψ̄ = field_view(u, lay, :psi_bar)
    δω = field_view(v, lay, :omega)
    δψ̄ = field_view(v, lay, :psi_bar)
    Jv_ω = field_view(Jv, lay, :omega)
    Jv_ψ̄ = field_view(Jv, lay, :psi_bar)
    w = model.work
    hs = model.helmholtz_solver

    if hs === nothing
        _solve_reduced_phi_j_ideal!(w.phi, w.j, w.rhs, w.tmp, model, ω, ψ̄)
        _solve_reduced_phi_j_ideal!(w.dphi, w.dj, w.rhs, w.tmp, model, δω, δψ̄)
        bracket_jvp!(Jv_ω, model.bracket, ω, w.phi, δω, w.dphi)
        bracket_jvp!(w.br_tmp, model.bracket, ψ̄, w.j, δψ̄, w.dj)
    else
        _solve_reduced_phi_psi_j_inertial!(w.phi, w.psi, w.j, w.rhs, w.tmp, model, hs, ω, ψ̄)
        _solve_reduced_phi_psi_j_inertial!(
            w.dphi, w.dpsi, w.dj, w.rhs, w.tmp, model, hs, δω, δψ̄)
        bracket_jvp!(Jv_ω, model.bracket, ω, w.phi, δω, w.dphi)
        bracket_jvp!(w.br_tmp, model.bracket, w.psi, w.j, w.dpsi, w.dj)
    end
    Jv_ω .+= w.br_tmp
    bracket_jvp!(Jv_ψ̄, model.bracket, ψ̄, w.phi, δψ̄, w.dphi)
    return Jv
end

function jvp!(
        Jv::AbstractVector,
        model::ReducedMHD{T, :coupled},
        u::AbstractVector,
        v::AbstractVector
) where {T}
    n = state_length(model)
    _check_vec("jvp!", "Jv", Jv, n)
    _check_vec("jvp!", "u", u, n)
    _check_vec("jvp!", "v", v, n)
    _arrays_alias(Jv, u) && _throw_rmhd_alias("jvp!", "u")
    _arrays_alias(Jv, v) && _throw_rmhd_alias("jvp!", "v")
    R = promote_type(T, eltype(u), eltype(v))
    promote_type(eltype(Jv), R) === eltype(Jv) ||
        _throw_rmhd_narrow("jvp!", eltype(Jv), R)

    lay = model.layout
    n_fields = length(lay)
    uf = view(u, 1:n_fields)
    vf = view(v, 1:n_fields)
    jf = view(Jv, 1:n_fields)

    ω = field_view(uf, lay, :omega)
    ψ = field_view(uf, lay, :psi)
    φ = field_view(uf, lay, :phi)
    j = field_view(uf, lay, :j)

    δω = field_view(vf, lay, :omega)
    δψ = field_view(vf, lay, :psi)
    δφ = field_view(vf, lay, :phi)
    δj = field_view(vf, lay, :j)

    Jv_ω = field_view(jf, lay, :omega)
    Jv_ψ = field_view(jf, lay, :psi)
    Jv_φ = field_view(jf, lay, :phi)
    Jv_j = field_view(jf, lay, :j)

    sz = size(_scalar_space(model))
    tmp = R === T ? model.work.tmp : Matrix{R}(undef, sz...)
    br_tmp = R === T ? model.work.br_tmp : Matrix{R}(undef, sz...)

    # Vorticity JVP
    bracket_jvp!(Jv_ω, model.bracket, ω, φ, δω, δφ)
    bracket_jvp!(br_tmp, model.bracket, ψ, j, δψ, δj)
    Jv_ω .+= br_tmp

    # Ohm's law JVP
    if iszero(model.de)
        bracket_jvp!(Jv_ψ, model.bracket, ψ, φ, δψ, δφ)
    else
        de2 = model.de * model.de
        psi_bar = R === T ? model.work.psi_bar : Matrix{R}(undef, sz...)
        dpsi_bar = R === T ? model.work.dpsi_bar : Matrix{R}(undef, sz...)
        @. psi_bar = ψ + de2 * j
        @. dpsi_bar = δψ + de2 * δj
        bracket_jvp!(Jv_ψ, model.bracket, psi_bar, φ, dpsi_bar, δφ)
    end

    # Linearized Poisson constraint
    _apply_stiffness!(Jv_φ, tmp, model.M1, model.K1, model.M2T, model.K2T, δφ)
    _apply_mass!(br_tmp, tmp, model.M1, model.M2T, δω)
    if model.gauge
        δλ = @inbounds v[n]
        @. Jv_φ = Jv_φ + δλ * model.iota - br_tmp
    else
        @. Jv_φ = Jv_φ - br_tmp
    end

    # Linearized current constraint
    _apply_mass!(Jv_j, tmp, model.M1, model.M2T, δj)
    _apply_stiffness!(br_tmp, tmp, model.M1, model.K1, model.M2T, model.K2T, δψ)
    @. Jv_j = Jv_j - br_tmp

    # Linearized gauge constraint
    if model.gauge
        @inbounds Jv[n] = LinearAlgebra.dot(model.iota, δφ)
    end
    return Jv
end

# ---------------------------------------------------------------------------
# project_constraints!
# ---------------------------------------------------------------------------

function project_constraints!(
        u::AbstractVector, model::ReducedMHD{T, :reduced}
) where {T}
    _check_vec("project_constraints!", "u", u, state_length(model))
    return u
end

function project_constraints!(
        u::AbstractVector, model::ReducedMHD{T, :coupled}
) where {T}
    n = state_length(model)
    _check_vec("project_constraints!", "u", u, n)

    lay = model.layout
    uf = view(u, 1:length(lay))
    ω = field_view(uf, lay, :omega)
    ψ = field_view(uf, lay, :psi)
    φ = field_view(uf, lay, :phi)
    j = field_view(uf, lay, :j)
    w = model.work

    _apply_mass!(w.rhs, w.tmp, model.M1, model.M2T, ω)
    PoissonSolvers.solve!(φ, model.poisson_solver, w.rhs)

    _apply_stiffness!(w.rhs, w.tmp, model.M1, model.K1, model.M2T, model.K2T, ψ)
    PoissonSolvers.solve!(j, model.mass_solver, w.rhs)

    if model.gauge
        @inbounds u[n] = LinearAlgebra.dot(model.iota, ω) / model.area
    end
    return u
end

# ---------------------------------------------------------------------------
# GeometricBase.invariants
# ---------------------------------------------------------------------------

function _eval_rmhd_invariants(
        model::ReducedMHD{T},
        ω::AbstractMatrix,
        ψ̄::AbstractMatrix,
        φ::AbstractMatrix,
        ψ::AbstractMatrix,
        j::AbstractMatrix
) where {T}
    w = model.work
    half = inv(convert(T, 2))

    _apply_stiffness!(w.br_tmp, w.tmp, model.M1, model.K1, model.M2T, model.K2T, φ)
    kinetic_energy = convert(T, half * LinearAlgebra.dot(φ, w.br_tmp))

    _apply_stiffness!(w.br_tmp, w.tmp, model.M1, model.K1, model.M2T, model.K2T, ψ)
    magnetic_energy = convert(T, half * LinearAlgebra.dot(ψ, w.br_tmp))

    inertial_energy = if iszero(model.de)
        zero(T)
    else
        _apply_mass!(w.br_tmp, w.tmp, model.M1, model.M2T, j)
        convert(T, half * (model.de * model.de) * LinearAlgebra.dot(j, w.br_tmp))
    end

    energy = convert(T, kinetic_energy + magnetic_energy + inertial_energy)
    magnetic_helicity = convert(T, LinearAlgebra.dot(model.iota, ψ̄))

    _apply_mass!(w.br_tmp, w.tmp, model.M1, model.M2T, ψ̄)
    psi_l2 = convert(T, LinearAlgebra.dot(ψ̄, w.br_tmp))
    cross_helicity = convert(T, LinearAlgebra.dot(ω, w.br_tmp))
    circulation = convert(T, LinearAlgebra.dot(model.iota, ω))

    return (;
        energy,
        magnetic_energy,
        kinetic_energy,
        inertial_energy,
        magnetic_helicity,
        psi_l2,
        cross_helicity,
        circulation
    )
end

@doc raw"""
    invariants(model::ReducedMHD, u::AbstractVector)

Extends `GeometricBase.invariants` for [`ReducedMHD`](@ref), returning the `NamedTuple`
`(; energy, magnetic_energy, kinetic_energy, inertial_energy, magnetic_helicity, psi_l2, cross_helicity, circulation)`
with element type `eltype(model)`:

- `kinetic_energy` = ``\frac{1}{2} \phi^\top \mathbb{K} \phi``,
- `magnetic_energy` = ``\frac{1}{2} \psi^\top \mathbb{K} \psi``,
- `inertial_energy` = ``\frac{1}{2} d_e^2 j^\top \mathbb{M} j`` (`zero(T)` when ``d_e = 0``),
- `energy` = `kinetic_energy + magnetic_energy + inertial_energy`,
- `magnetic_helicity` = ``\iota^\top \bar{\psi}``,
- `psi_l2` = ``\bar{\psi}^\top \mathbb{M} \bar{\psi}``,
- `cross_helicity` = ``\omega^\top \mathbb{M} \bar{\psi}``,
- `circulation` = ``\iota^\top \omega``.
"""
function invariants(model::ReducedMHD{T, :reduced}, u::AbstractVector) where {T}
    _check_vec("invariants", "u", u, state_length(model))
    lay = model.layout
    ω = field_view(u, lay, :omega)
    ψ̄ = field_view(u, lay, :psi_bar)
    w = model.work
    hs = model.helmholtz_solver
    if hs === nothing
        _solve_reduced_phi_j_ideal!(w.phi, w.j, w.rhs, w.tmp, model, ω, ψ̄)
        return _eval_rmhd_invariants(model, ω, ψ̄, w.phi, ψ̄, w.j)
    else
        _solve_reduced_phi_psi_j_inertial!(w.phi, w.psi, w.j, w.rhs, w.tmp, model, hs, ω, ψ̄)
        return _eval_rmhd_invariants(model, ω, ψ̄, w.phi, w.psi, w.j)
    end
end

function invariants(model::ReducedMHD{T, :coupled}, u::AbstractVector) where {T}
    _check_vec("invariants", "u", u, state_length(model))
    lay = model.layout
    uf = view(u, 1:length(lay))
    ω = field_view(uf, lay, :omega)
    ψ = field_view(uf, lay, :psi)
    φ = field_view(uf, lay, :phi)
    j = field_view(uf, lay, :j)
    if iszero(model.de)
        return _eval_rmhd_invariants(model, ω, ψ, φ, ψ, j)
    else
        de2 = model.de * model.de
        @. model.work.psi_bar = ψ + de2 * j
        return _eval_rmhd_invariants(model, ω, model.work.psi_bar, φ, ψ, j)
    end
end

# ---------------------------------------------------------------------------
# Structure-verification hooks for ReducedMHD
# ---------------------------------------------------------------------------

function _verify_bracket_error(model::ReducedMHD{T}) where {T}
    sz = size(_scalar_space(model))
    a = Matrix{T}(undef, sz...)
    b = Matrix{T}(undef, sz...)
    c = Matrix{T}(undef, sz...)
    br = model.bracket
    max_err = zero(T)

    for trial in 1:4
        base_seed = UInt64(0x6d68645f62720000) + UInt64(3 * trial)
        _det_fill!(a, base_seed)
        _det_fill!(b, base_seed + UInt64(1))
        _det_fill!(c, base_seed + UInt64(2))

        t_abc = trilinear_form(br, a, b, c)
        t_bca = trilinear_form(br, b, c, a)
        t_cab = trilinear_form(br, c, a, b)
        t_acb = trilinear_form(br, a, c, b)
        t_aab = trilinear_form(br, a, a, b)

        scale = max(abs(t_abc), abs(t_bca), abs(t_cab), abs(t_acb))
        num = max(
            abs(t_abc - t_bca),
            abs(t_abc - t_cab),
            abs(t_abc + t_acb),
            abs(t_aab)
        )
        err = iszero(scale) ? num : num / scale
        max_err = max(max_err, err)
    end
    return max_err
end

function _operator_symmetry_error(model::ReducedMHD{T}) where {T}
    sym_err(A) = begin
        nA = LinearAlgebra.norm(A)
        d = LinearAlgebra.norm(A - transpose(A))
        iszero(nA) ? d : d / nA
    end
    return convert(T, max(
        sym_err(model.M1),
        sym_err(model.K1),
        sym_err(model.M2T),
        sym_err(model.K2T)
    ))
end

function _verify_elliptic_error(model::ReducedMHD{T, :reduced}, state::AbstractVector) where {T}
    max_err = _operator_symmetry_error(model)
    lay = model.layout
    u = Vector{T}(state)
    ω = field_view(u, lay, :omega)
    ψ̄ = field_view(u, lay, :psi_bar)
    sz = size(_scalar_space(model))

    tmp = Matrix{T}(undef, sz...)
    Mω = _apply_mass!(Matrix{T}(undef, sz...), tmp, model.M1, model.M2T, ω)
    φ = Matrix{T}(undef, sz...)
    PoissonSolvers.solve!(φ, model.poisson_solver, Mω)
    Kφ = _apply_stiffness!(Matrix{T}(undef, sz...), tmp, model.M1, model.K1, model.M2T,
        model.K2T, φ)

    λ = model.periodic ? LinearAlgebra.dot(model.iota, ω) / model.area : zero(T)
    res_φ_num = LinearAlgebra.norm(Kφ .+ λ .* model.iota .- Mω)
    res_φ_den = LinearAlgebra.norm(Kφ) + LinearAlgebra.norm(Mω) +
                abs(λ) * LinearAlgebra.norm(model.iota)
    max_err = max(max_err, iszero(res_φ_den) ? res_φ_num : res_φ_num / res_φ_den)

    if model.periodic
        g_num = abs(LinearAlgebra.dot(model.iota, φ))
        g_den = LinearAlgebra.norm(model.iota) * LinearAlgebra.norm(φ)
        max_err = max(max_err, iszero(g_den) ? g_num : g_num / g_den)
    end

    if model.helmholtz_solver === nothing
        ψ = ψ̄
    else
        Mψ̄ = _apply_mass!(Matrix{T}(undef, sz...), tmp, model.M1, model.M2T, ψ̄)
        ψ = Matrix{T}(undef, sz...)
        PoissonSolvers.solve!(ψ, model.helmholtz_solver, Mψ̄)
        Mψ = _apply_mass!(Matrix{T}(undef, sz...), tmp, model.M1, model.M2T, ψ)
        Kψ_h = _apply_stiffness!(Matrix{T}(undef, sz...), tmp, model.M1, model.K1,
            model.M2T, model.K2T, ψ)
        de2 = model.de * model.de
        h_num = LinearAlgebra.norm(Mψ .+ de2 .* Kψ_h .- Mψ̄)
        h_den = LinearAlgebra.norm(Mψ) + de2 * LinearAlgebra.norm(Kψ_h) +
                LinearAlgebra.norm(Mψ̄)
        max_err = max(max_err, iszero(h_den) ? h_num : h_num / h_den)
    end

    Kψ = _apply_stiffness!(Matrix{T}(undef, sz...), tmp, model.M1, model.K1, model.M2T,
        model.K2T, ψ)
    j = Matrix{T}(undef, sz...)
    PoissonSolvers.solve!(j, model.mass_solver, Kψ)
    Mj = _apply_mass!(Matrix{T}(undef, sz...), tmp, model.M1, model.M2T, j)
    j_num = LinearAlgebra.norm(Mj .- Kψ)
    j_den = LinearAlgebra.norm(Mj) + LinearAlgebra.norm(Kψ)
    max_err = max(max_err, iszero(j_den) ? j_num : j_num / j_den)
    return convert(T, max_err)
end

function _verify_elliptic_error(model::ReducedMHD{T, :coupled}, state::AbstractVector) where {T}
    max_err = _operator_symmetry_error(model)
    n = state_length(model)
    u = Vector{T}(state)
    r = Vector{T}(undef, n)
    residual!(r, model, u)

    lay = model.layout
    n_fields = length(lay)
    uf = view(u, 1:n_fields)
    rf = view(r, 1:n_fields)
    ω = field_view(uf, lay, :omega)
    ψ = field_view(uf, lay, :psi)
    φ = field_view(uf, lay, :phi)
    j = field_view(uf, lay, :j)
    r_φ = field_view(rf, lay, :phi)
    r_j = field_view(rf, lay, :j)

    sz = size(_scalar_space(model))
    tmp = Matrix{T}(undef, sz...)
    Mω = _apply_mass!(Matrix{T}(undef, sz...), tmp, model.M1, model.M2T, ω)
    Kφ = _apply_stiffness!(Matrix{T}(undef, sz...), tmp, model.M1, model.K1, model.M2T,
        model.K2T, φ)
    Mj = _apply_mass!(Matrix{T}(undef, sz...), tmp, model.M1, model.M2T, j)
    Kψ = _apply_stiffness!(Matrix{T}(undef, sz...), tmp, model.M1, model.K1, model.M2T,
        model.K2T, ψ)

    scale_φ = LinearAlgebra.norm(Kφ) + LinearAlgebra.norm(Mω) +
              (model.gauge ? abs(u[n]) * LinearAlgebra.norm(model.iota) : zero(T))
    rφ_norm = LinearAlgebra.norm(r_φ)
    max_err = max(max_err, iszero(scale_φ) ? rφ_norm : rφ_norm / scale_φ)

    scale_j = LinearAlgebra.norm(Mj) + LinearAlgebra.norm(Kψ)
    rj_norm = LinearAlgebra.norm(r_j)
    max_err = max(max_err, iszero(scale_j) ? rj_norm : rj_norm / scale_j)

    if model.gauge
        g_num = abs(r[n])
        g_den = LinearAlgebra.norm(model.iota) * LinearAlgebra.norm(φ)
        max_err = max(max_err, iszero(g_den) ? g_num : g_num / g_den)
    end
    return convert(T, max_err)
end

function _semi_discrete_rate(model::ReducedMHD{T, :reduced}, u::Vector{T}) where {T}
    r = Vector{T}(undef, state_length(model))
    residual!(r, model, u)
    lay = model.layout
    u̇ = zeros(T, state_length(model))
    r_ω = field_view(r, lay, :omega)
    r_ψ̄ = field_view(r, lay, :psi_bar)
    ω̇ = field_view(u̇, lay, :omega)
    ψ̄̇ = field_view(u̇, lay, :psi_bar)
    PoissonSolvers.solve!(ω̇, model.mass_solver, r_ω)
    PoissonSolvers.solve!(ψ̄̇, model.mass_solver, r_ψ̄)
    ω = field_view(u, lay, :omega)
    ψ̄ = field_view(u, lay, :psi_bar)
    r_ω_norm = LinearAlgebra.norm(r_ω)
    r_ψ_norm = LinearAlgebra.norm(r_ψ̄)
    e_scale = LinearAlgebra.norm(model.work.phi) * r_ω_norm +
              LinearAlgebra.norm(model.work.j) * r_ψ_norm
    l2_scale = convert(T, 2) * LinearAlgebra.norm(ψ̄) * r_ψ_norm
    ch_scale = LinearAlgebra.norm(ψ̄) * r_ω_norm + LinearAlgebra.norm(ω) * r_ψ_norm
    dyn_num = LinearAlgebra.norm(ω)^2 + LinearAlgebra.norm(ψ̄)^2
    dyn_den = LinearAlgebra.norm(ω̇)^2 + LinearAlgebra.norm(ψ̄̇)^2
    return (; u̇, ω̇_norm = LinearAlgebra.norm(ω̇), ψ̄̇_norm = LinearAlgebra.norm(ψ̄̇),
        e_scale, l2_scale, ch_scale, dyn_num, dyn_den)
end

function _semi_discrete_rate(model::ReducedMHD{T, :coupled}, u::Vector{T}) where {T}
    n = state_length(model)
    r = Vector{T}(undef, n)
    residual!(r, model, u)
    lay = model.layout
    n_fields = length(lay)
    uf_in = view(u, 1:n_fields)
    rf = view(r, 1:n_fields)
    u̇ = zeros(T, n)
    uf = view(u̇, 1:n_fields)
    r_ω = field_view(rf, lay, :omega)
    r_ψ = field_view(rf, lay, :psi)
    ω̇ = field_view(uf, lay, :omega)
    ψ̇ = field_view(uf, lay, :psi)
    φ̇ = field_view(uf, lay, :phi)
    j̇ = field_view(uf, lay, :j)

    PoissonSolvers.solve!(ω̇, model.mass_solver, r_ω)
    PoissonSolvers.solve!(φ̇, model.poisson_solver, r_ω)
    if model.helmholtz_solver === nothing
        PoissonSolvers.solve!(ψ̇, model.mass_solver, r_ψ)
    else
        PoissonSolvers.solve!(ψ̇, model.helmholtz_solver, r_ψ)
    end
    sz = size(_scalar_space(model))
    tmp = Matrix{T}(undef, sz...)
    Kψ̇ = _apply_stiffness!(Matrix{T}(undef, sz...), tmp, model.M1, model.K1, model.M2T,
        model.K2T, ψ̇)
    PoissonSolvers.solve!(j̇, model.mass_solver, Kψ̇)
    if model.gauge
        u̇[n] = LinearAlgebra.dot(model.iota, ω̇) / model.area
    end

    ω = field_view(uf_in, lay, :omega)
    ψ = field_view(uf_in, lay, :psi)
    φ = field_view(uf_in, lay, :phi)
    j = field_view(uf_in, lay, :j)
    ψ̄_norm = if iszero(model.de)
        LinearAlgebra.norm(ψ)
    else
        LinearAlgebra.norm(ψ .+ (model.de * model.de) .* j)
    end
    ψ̄̇_norm = if iszero(model.de)
        LinearAlgebra.norm(ψ̇)
    else
        LinearAlgebra.norm(ψ̇ .+ (model.de * model.de) .* j̇)
    end
    ω̇_norm = LinearAlgebra.norm(ω̇)
    r_ω_norm = LinearAlgebra.norm(r_ω)
    r_ψ_norm = LinearAlgebra.norm(r_ψ)
    e_scale = LinearAlgebra.norm(φ) * r_ω_norm + LinearAlgebra.norm(j) * r_ψ_norm
    l2_scale = convert(T, 2) * ψ̄_norm * r_ψ_norm
    ch_scale = ψ̄_norm * r_ω_norm + LinearAlgebra.norm(ω) * r_ψ_norm
    dyn_num = LinearAlgebra.norm(ω)^2 + ψ̄_norm^2
    dyn_den = ω̇_norm^2 + ψ̄̇_norm^2
    return (; u̇, ω̇_norm, ψ̄̇_norm, e_scale, l2_scale, ch_scale, dyn_num, dyn_den)
end

function _verify_invariant_errors(model::ReducedMHD{T}, state::AbstractVector) where {T}
    u = Vector{T}(state)
    rt = _semi_discrete_rate(model, u)
    u̇ = rt.u̇
    u̇_norm = LinearAlgebra.norm(u̇)

    if iszero(u̇_norm)
        z = zero(T)
        if model.periodic
            return (; energy = z, magnetic_helicity = z, psi_l2 = z,
                cross_helicity = z, circulation = z)
        else
            return (; energy = z, psi_l2 = z, cross_helicity = z)
        end
    end

    iu = invariants(model, u)
    iud = invariants(model, u̇)
    two = convert(T, 2)

    # Energy rate via exact quadratic central difference at optimal step h_E = sqrt(E(u)/E(u̇))
    h_E = (iu.energy > zero(T) && iud.energy > zero(T)) ?
          sqrt(iu.energy / iud.energy) : one(T)
    ip_E = invariants(model, u .+ h_E .* u̇)
    im_E = invariants(model, u .- h_E .* u̇)
    e_rate = abs(ip_E.energy - im_E.energy) / (two * h_E)
    energy = convert(T, iszero(rt.e_scale) ? e_rate : e_rate / rt.e_scale)

    # psi_l2 rate via exact quadratic central difference at optimal step h_L2 = sqrt(L2(u)/L2(u̇))
    h_L2 = (iu.psi_l2 > zero(T) && iud.psi_l2 > zero(T)) ?
           sqrt(iu.psi_l2 / iud.psi_l2) : one(T)
    ip_L2 = invariants(model, u .+ h_L2 .* u̇)
    im_L2 = invariants(model, u .- h_L2 .* u̇)
    l2_rate = abs(ip_L2.psi_l2 - im_L2.psi_l2) / (two * h_L2)
    psi_l2 = convert(T, iszero(rt.l2_scale) ? l2_rate : l2_rate / rt.l2_scale)

    # cross_helicity rate via exact bilinear central difference at dynamical step h_dyn
    h_dyn = (rt.dyn_num > zero(T) && rt.dyn_den > zero(T)) ?
            sqrt(rt.dyn_num / rt.dyn_den) : one(T)
    ip_D = invariants(model, u .+ h_dyn .* u̇)
    im_D = invariants(model, u .- h_dyn .* u̇)
    ch_rate = abs(ip_D.cross_helicity - im_D.cross_helicity) / (two * h_dyn)
    cross_helicity = convert(T, iszero(rt.ch_scale) ? ch_rate : ch_rate / rt.ch_scale)

    if model.periodic
        iota_norm = LinearAlgebra.norm(model.iota)
        mh_scale = iota_norm * rt.ψ̄̇_norm
        mh_rate = abs(iud.magnetic_helicity)
        magnetic_helicity = convert(T, iszero(mh_scale) ? mh_rate : mh_rate / mh_scale)

        c_scale = iota_norm * rt.ω̇_norm
        c_rate = abs(iud.circulation)
        circulation = convert(T, iszero(c_scale) ? c_rate : c_rate / c_scale)
        return (; energy, magnetic_helicity, psi_l2, cross_helicity, circulation)
    else
        return (; energy, psi_l2, cross_helicity)
    end
end
