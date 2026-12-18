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
               formulation = :reduced,
               bracket = CyclicBracket(space),
               dissipation = nothing)

Galerkin weak-form Ideal (``d_e = 0``) and Inertial (``d_e > 0``) 2D Reduced
Magnetohydrodynamics model on a scalar [`FieldSpace`](@ref) `space`, with optional composable
dissipation `dissipation` (`nothing` or [`DoubleBracketDissipation`](@ref)).

Two formulations are supported:
- `formulation = :reduced`: 2-field system with dynamical fields `(:omega, :psi_bar)` and no
  algebraic fields (`has_gauge == false`, `state_length == 2 * nbasis(space)`), eliminating
  ``\phi``, ``\psi``, and ``j`` via fast 2D spline elliptic solves.
- `formulation = :coupled`: 4-field DAE system with dynamical fields `(:omega, :psi)`,
  algebraic fields `(:phi, :j)`, and an appended scalar Lagrange multiplier ``\lambda``
  enforcing ``\int_\Omega \phi\,dx\,dy = 0`` when both axes of `space` are periodic
  (`has_gauge == true`, `state_length == 4 * nbasis(space) + 1`), or without a gauge slot on
  homogeneous Dirichlet (or mixed Dirichlet) spaces (`has_gauge == false`,
  `state_length == 4 * nbasis(space)`).

The preallocated workspace makes [`mass_apply!`](@ref), [`residual!`](@ref), [`jvp!`](@ref),
and [`project_constraints!`](@ref) allocation-free on matching `Vector{T}` buffers. When
`dissipation === nothing` (the default), no dissipation workspace is allocated and no runtime
overhead is incurred. Because the internal `PoissonSolvers` factorizations operate at
precision `T`, `:reduced` [`residual!`](@ref) and [`jvp!`](@ref), `:coupled`
[`residual!`](@ref) and [`jvp!`](@ref) with active dissipation (``\nu > 0``), and
[`invariants`](@ref) require real inputs representable in `T` without narrowing, and
[`project_constraints!`](@ref) requires `eltype(u) === T`; ideal (`dissipation === nothing`
or ``\nu = 0``) `:coupled` [`mass_apply!`](@ref), [`residual!`](@ref), and [`jvp!`](@ref)
(and `:reduced` [`mass_apply!`](@ref)) accept wider element types such as `ForwardDiff.Dual`.
One model instance belongs to one task.
"""
struct ReducedMHD{
    T,
    F,
    MFS <: MultiFieldSpace{T},
    LAY <: FieldLayout,
    BR <: AbstractBracket{T},
    PS,
    MS,
    D <: Union{Nothing, DoubleBracketDissipation{T}}
} <: AbstractFieldModel
    space::MFS
    layout::LAY
    bracket::BR
    br_ops::_BracketOps{T}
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
    dissipation::D
    db_work::Union{Nothing, _DoubleBracketWorkspace{T}}
end

function ReducedMHD(
        space::FieldSpace{T};
        de = zero(T),
        formulation = :reduced,
        bracket = CyclicBracket(space),
        dissipation = nothing
) where {T}
    if !(de isa Real) || de isa Bool || !isfinite(de) || de < 0
        throw(ArgumentError(
            "ReducedMHD: de must be a finite Real >= 0 (not Bool), got $(repr(de))"))
    end
    de_T = convert(T, de)
    isfinite(de_T) || throw(ArgumentError(
        "ReducedMHD: de overflows in $T for de = $(repr(de))"))
    if de > 0 && iszero(de_T)
        throw(ArgumentError(
            "ReducedMHD: positive de underflows to zero in $T for de = $(repr(de))"))
    end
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

    diss = _validate_rmhd_dissipation(dissipation, T)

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
    db_work = _has_active_dissipation(diss) ? _DoubleBracketWorkspace(T, nx, ny) : nothing

    return ReducedMHD{
        T,
        formulation,
        typeof(mfs),
        typeof(lay),
        typeof(bracket),
        typeof(poisson_solver),
        typeof(mass_solver),
        typeof(diss)
    }(
        mfs, lay, bracket, bracket.ops, de_T, formulation, periodic, gauge,
        M1, K1, M2T, K2T, iota, area,
        poisson_solver, helmholtz_solver, mass_solver, work,
        diss, db_work
    )
end

@inline _scalar_space(model::ReducedMHD) = model.bracket.space
@inline _is_cubic_residual(model::ReducedMHD) = _has_active_dissipation(model.dissipation)

Base.eltype(::ReducedMHD{T}) where {T} = T
Base.eltype(::Type{<:ReducedMHD{T}}) where {T} = T
field_space(model::ReducedMHD) = model.space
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

@noinline function _throw_rmhd_input_eltype(
        fn::String, arg::String, gotT::Type, modelT::Type
)
    throw(ArgumentError(
        "$fn: $arg element type $gotT cannot be represented at model precision $modelT " *
        "without narrowing; elliptic solves operate at precision $modelT"))
end

@noinline function _throw_rmhd_state_eltype(fn::String, gotT::Type, modelT::Type)
    throw(ArgumentError(
        "$fn: state element type $gotT must match model element type $modelT"))
end

@inline function _check_vec(fn::String, arg::String, v::AbstractVector, n::Int)
    Base.has_offset_axes(v) && _throw_rmhd_offset(fn, arg)
    length(v) == n || _throw_rmhd_length(fn, arg, length(v), n)
    return nothing
end

@inline function _check_precision_input(
        fn::String, arg::String, v::AbstractVector, ::Type{T}
) where {T}
    V = eltype(v)
    if !(V <: Real) || V === Bool || promote_type(T, V) !== T
        _throw_rmhd_input_eltype(fn, arg, V, T)
    end
    return nothing
end

@inline function _check_unary_op(
        fn::String, out_name::String, out::AbstractVector,
        model::ReducedMHD{T}, u::AbstractVector;
        check_precision::Bool = false
) where {T}
    n = state_length(model)
    _check_vec(fn, out_name, out, n)
    _check_vec(fn, "u", u, n)
    _arrays_alias(out, u) && _throw_rmhd_alias(fn, "u")
    check_precision && _check_precision_input(fn, "u", u, T)
    R = promote_type(T, eltype(u))
    promote_type(eltype(out), R) === eltype(out) || _throw_rmhd_narrow(fn, eltype(out), R)
    return R
end

@inline function _check_jvp_op(
        Jv::AbstractVector, model::ReducedMHD{T}, u::AbstractVector, v::AbstractVector;
        check_precision::Bool = false
) where {T}
    n = state_length(model)
    _check_vec("jvp!", "Jv", Jv, n)
    _check_vec("jvp!", "u", u, n)
    _check_vec("jvp!", "v", v, n)
    _arrays_alias(Jv, u) && _throw_rmhd_alias("jvp!", "u")
    _arrays_alias(Jv, v) && _throw_rmhd_alias("jvp!", "v")
    if check_precision
        _check_precision_input("jvp!", "u", u, T)
        _check_precision_input("jvp!", "v", v, T)
    end
    R = promote_type(T, eltype(u), eltype(v))
    promote_type(eltype(Jv), R) === eltype(Jv) || _throw_rmhd_narrow("jvp!", eltype(Jv), R)
    return R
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
        ψ̄::AbstractMatrix,
        restore_mean::Bool
) where {T}
    _apply_mass!(rhs, tmp, model.M1, model.M2T, ω)
    PoissonSolvers.solve!(phi, model.poisson_solver, rhs)
    if model.periodic
        # Deflate the constant mode before Helmholtz/stiffness so K * ψ does not differentiate
        # roundoff in ψ_mean when de >> 1.
        ψ_mean = convert(T, LinearAlgebra.dot(model.iota, ψ̄)) / model.area
        @. psi = ψ̄ - ψ_mean
        _apply_mass!(rhs, tmp, model.M1, model.M2T, psi)
        PoissonSolvers.solve!(psi, hs, rhs)
        _apply_stiffness!(rhs, tmp, model.M1, model.K1, model.M2T, model.K2T, psi)
        PoissonSolvers.solve!(j, model.mass_solver, rhs)
        if restore_mean
            @. psi = psi + ψ_mean
        end
    else
        _apply_mass!(rhs, tmp, model.M1, model.M2T, ψ̄)
        PoissonSolvers.solve!(psi, hs, rhs)
        _apply_stiffness!(rhs, tmp, model.M1, model.K1, model.M2T, model.K2T, psi)
        PoissonSolvers.solve!(j, model.mass_solver, rhs)
    end
    return nothing
end

# ---------------------------------------------------------------------------
# mass_apply!
# ---------------------------------------------------------------------------

@noinline function _rmhd_reduced_mass_apply!(
        out::AbstractVector,
        u::AbstractVector,
        lay::FieldLayout{2, 2, 0},
        M1::SparseArrays.SparseMatrixCSC{T, Int},
        M2T::SparseArrays.SparseMatrixCSC{T, Int},
        sz::Tuple{Int, Int},
        work::_RMHDWorkspace{T},
        ::Type{R}
) where {T, R}
    ω = field_view(u, lay, :omega)
    ψ̄ = field_view(u, lay, :psi_bar)
    out_ω = field_view(out, lay, :omega)
    out_ψ̄ = field_view(out, lay, :psi_bar)
    tmp = R === T ? work.tmp : Matrix{R}(undef, sz...)

    _apply_mass!(out_ω, tmp, M1, M2T, ω)
    _apply_mass!(out_ψ̄, tmp, M1, M2T, ψ̄)
    return out
end

@noinline function mass_apply!(
        out::AbstractVector, model::ReducedMHD{T, :reduced}, u::AbstractVector
) where {T}
    R = _check_unary_op("mass_apply!", "out", out, model, u)
    return _rmhd_reduced_mass_apply!(
        out, u, model.layout, model.M1, model.M2T, model.br_ops.ops.sz, model.work, R)
end

@noinline function _rmhd_coupled_mass_apply!(
        out::AbstractVector,
        u::AbstractVector,
        lay::FieldLayout{4, 2, 2},
        gauge::Bool,
        M1::SparseArrays.SparseMatrixCSC{T, Int},
        M2T::SparseArrays.SparseMatrixCSC{T, Int},
        de::T,
        sz::Tuple{Int, Int},
        work::_RMHDWorkspace{T},
        ::Type{R}
) where {T, R}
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

    tmp = R === T ? work.tmp : Matrix{R}(undef, sz...)
    _apply_mass!(out_ω, tmp, M1, M2T, ω)

    if iszero(de)
        _apply_mass!(out_ψ, tmp, M1, M2T, ψ)
    else
        de2 = de * de
        psi_bar = R === T ? work.psi_bar : Matrix{R}(undef, sz...)
        @. psi_bar = ψ + de2 * j
        _apply_mass!(out_ψ, tmp, M1, M2T, psi_bar)
    end

    fill!(out_φ, zero(eltype(out)))
    fill!(out_j, zero(eltype(out)))
    if gauge
        @inbounds out[n_fields + 1] = zero(eltype(out))
    end
    return out
end

@noinline function mass_apply!(
        out::AbstractVector, model::ReducedMHD{T, :coupled}, u::AbstractVector
) where {T}
    R = _check_unary_op("mass_apply!", "out", out, model, u)
    return _rmhd_coupled_mass_apply!(
        out, u, model.layout, model.gauge, model.M1, model.M2T, model.de,
        model.br_ops.ops.sz, model.work, R)
end

# ---------------------------------------------------------------------------
# residual!
# ---------------------------------------------------------------------------

@noinline function residual!(
        r::AbstractVector, model::ReducedMHD{T, :reduced}, u::AbstractVector
) where {T}
    n = state_length(model)
    _check_vec("residual!", "r", r, n)
    _check_vec("residual!", "u", u, n)
    _arrays_alias(r, u) && _throw_rmhd_alias("residual!", "u")
    _check_precision_input("residual!", "u", u, T)
    promote_type(eltype(r), T) === eltype(r) ||
        _throw_rmhd_narrow("residual!", eltype(r), T)

    lay = model.layout
    ω = field_view(u, lay, :omega)
    ψ̄ = field_view(u, lay, :psi_bar)
    r_ω = field_view(r, lay, :omega)
    r_ψ̄ = field_view(r, lay, :psi_bar)
    w = model.work
    hs = model.helmholtz_solver
    br_ops = model.br_ops

    if hs === nothing
        _solve_reduced_phi_j_ideal!(w.phi, w.j, w.rhs, w.tmp, model, ω, ψ̄)
        _bracket_ops!(r_ω, br_ops, ω, w.phi)
        _bracket_ops!(w.br_tmp, br_ops, ψ̄, w.j)
    else
        _solve_reduced_phi_psi_j_inertial!(
            w.phi, w.psi, w.j, w.rhs, w.tmp, model, hs, ω, ψ̄, true)
        _bracket_ops!(r_ω, br_ops, ω, w.phi)
        _bracket_ops!(w.br_tmp, br_ops, w.psi, w.j)
    end
    r_ω .+= w.br_tmp
    _bracket_ops!(r_ψ̄, br_ops, ψ̄, w.phi)
    _add_double_bracket_residual!(
        model.dissipation, model.db_work, br_ops, model.mass_solver,
        r_ω, r_ψ̄, ω, ψ̄)
    return r
end

@noinline function _rmhd_coupled_rev_residual!(
        r::AbstractVector,
        u::AbstractVector,
        lay::FieldLayout{4, 2, 2},
        gauge::Bool,
        M1::SparseArrays.SparseMatrixCSC{T, Int},
        K1::SparseArrays.SparseMatrixCSC{T, Int},
        M2T::SparseArrays.SparseMatrixCSC{T, Int},
        K2T::SparseArrays.SparseMatrixCSC{T, Int},
        iota::Matrix{T},
        br_ops::_BracketOps{T},
        de::T,
        work::_RMHDWorkspace{T},
        ::Type{R}
) where {T, R}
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

    sz = br_ops.ops.sz
    tmp = R === T ? work.tmp : Matrix{R}(undef, sz...)
    br_tmp = R === T ? work.br_tmp : Matrix{R}(undef, sz...)

    # Vorticity residual: R(ω, φ) + R(ψ, j)
    _bracket_ops!(r_ω, br_ops, ω, φ)
    _bracket_ops!(br_tmp, br_ops, ψ, j)
    r_ω .+= br_tmp

    # Ohm's law residual: R(ψ + d_e^2 * j, φ)
    if iszero(de)
        _bracket_ops!(r_ψ, br_ops, ψ, φ)
    else
        de2 = de * de
        psi_bar = R === T ? work.psi_bar : Matrix{R}(undef, sz...)
        @. psi_bar = ψ + de2 * j
        _bracket_ops!(r_ψ, br_ops, psi_bar, φ)
    end

    # Poisson constraint: K * φ + λ * ι - M * ω (omitting λ * ι when !has_gauge)
    _apply_stiffness!(r_φ, tmp, M1, K1, M2T, K2T, φ)
    _apply_mass!(br_tmp, tmp, M1, M2T, ω)
    if gauge
        λ = @inbounds u[n_fields + 1]
        @. r_φ = r_φ + λ * iota - br_tmp
    else
        @. r_φ = r_φ - br_tmp
    end

    # Current constraint: M * j - K * ψ
    _apply_mass!(r_j, tmp, M1, M2T, j)
    _apply_stiffness!(br_tmp, tmp, M1, K1, M2T, K2T, ψ)
    @. r_j = r_j - br_tmp

    # Gauge constraint: dot(ι, φ)
    if gauge
        @inbounds r[n_fields + 1] = LinearAlgebra.dot(iota, φ)
    end
    return r
end

@noinline function residual!(
        r::AbstractVector, model::ReducedMHD{T, :coupled}, u::AbstractVector
) where {T}
    R = _check_unary_op("residual!", "r", r, model, u;
        check_precision = _has_active_dissipation(model.dissipation))
    lay = model.layout
    _rmhd_coupled_rev_residual!(
        r, u, lay, model.gauge, model.M1, model.K1, model.M2T, model.K2T,
        model.iota, model.br_ops, model.de, model.work, R)
    if _has_active_dissipation(model.dissipation)
        n_fields = length(lay)
        uf = view(u, 1:n_fields)
        rf = view(r, 1:n_fields)
        ω = field_view(uf, lay, :omega)
        r_ω = field_view(rf, lay, :omega)
        r_ψ = field_view(rf, lay, :psi)
        if iszero(model.de)
            ψ = field_view(uf, lay, :psi)
            _add_double_bracket_residual!(
                model.dissipation, model.db_work, model.br_ops, model.mass_solver,
                r_ω, r_ψ, ω, ψ)
        else
            _add_double_bracket_residual!(
                model.dissipation, model.db_work, model.br_ops, model.mass_solver,
                r_ω, r_ψ, ω, model.work.psi_bar)
        end
    end
    return r
end

# ---------------------------------------------------------------------------
# jvp!
# ---------------------------------------------------------------------------

@noinline function jvp!(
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
    _check_precision_input("jvp!", "u", u, T)
    _check_precision_input("jvp!", "v", v, T)
    promote_type(eltype(Jv), T) === eltype(Jv) ||
        _throw_rmhd_narrow("jvp!", eltype(Jv), T)

    lay = model.layout
    ω = field_view(u, lay, :omega)
    ψ̄ = field_view(u, lay, :psi_bar)
    δω = field_view(v, lay, :omega)
    δψ̄ = field_view(v, lay, :psi_bar)
    Jv_ω = field_view(Jv, lay, :omega)
    Jv_ψ̄ = field_view(Jv, lay, :psi_bar)
    w = model.work
    hs = model.helmholtz_solver
    br_ops = model.br_ops

    if hs === nothing
        _solve_reduced_phi_j_ideal!(w.phi, w.j, w.rhs, w.tmp, model, ω, ψ̄)
        _solve_reduced_phi_j_ideal!(w.dphi, w.dj, w.rhs, w.tmp, model, δω, δψ̄)
        _bracket_jvp_ops!(Jv_ω, br_ops, ω, w.phi, δω, w.dphi)
        _bracket_jvp_ops!(w.br_tmp, br_ops, ψ̄, w.j, δψ̄, w.dj)
        Jv_ω .+= w.br_tmp
        _bracket_jvp_ops!(Jv_ψ̄, br_ops, ψ̄, w.phi, δψ̄, w.dphi)
        _add_double_bracket_jvp!(
            model.dissipation, model.db_work, br_ops, model.mass_solver,
            Jv_ω, Jv_ψ̄, ω, ψ̄, ψ̄, w.phi, w.j, δω, δψ̄)
    else
        _solve_reduced_phi_psi_j_inertial!(
            w.phi, w.psi, w.j, w.rhs, w.tmp, model, hs, ω, ψ̄, true)
        _solve_reduced_phi_psi_j_inertial!(
            w.dphi, w.dpsi, w.dj, w.rhs, w.tmp, model, hs, δω, δψ̄, true)
        _bracket_jvp_ops!(Jv_ω, br_ops, ω, w.phi, δω, w.dphi)
        _bracket_jvp_ops!(w.br_tmp, br_ops, w.psi, w.j, w.dpsi, w.dj)
        Jv_ω .+= w.br_tmp
        _bracket_jvp_ops!(Jv_ψ̄, br_ops, ψ̄, w.phi, δψ̄, w.dphi)
        _add_double_bracket_jvp!(
            model.dissipation, model.db_work, br_ops, model.mass_solver,
            Jv_ω, Jv_ψ̄, ω, w.psi, ψ̄, w.phi, w.j, δω, δψ̄)
    end
    return Jv
end

@noinline function _rmhd_coupled_rev_jvp!(
        Jv::AbstractVector,
        u::AbstractVector,
        v::AbstractVector,
        lay::FieldLayout{4, 2, 2},
        gauge::Bool,
        M1::SparseArrays.SparseMatrixCSC{T, Int},
        K1::SparseArrays.SparseMatrixCSC{T, Int},
        M2T::SparseArrays.SparseMatrixCSC{T, Int},
        K2T::SparseArrays.SparseMatrixCSC{T, Int},
        iota::Matrix{T},
        br_ops::_BracketOps{T},
        de::T,
        work::_RMHDWorkspace{T},
        ::Type{R}
) where {T, R}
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

    sz = br_ops.ops.sz
    tmp = R === T ? work.tmp : Matrix{R}(undef, sz...)
    br_tmp = R === T ? work.br_tmp : Matrix{R}(undef, sz...)

    # Vorticity JVP
    _bracket_jvp_ops!(Jv_ω, br_ops, ω, φ, δω, δφ)
    _bracket_jvp_ops!(br_tmp, br_ops, ψ, j, δψ, δj)
    Jv_ω .+= br_tmp

    # Ohm's law JVP
    if iszero(de)
        _bracket_jvp_ops!(Jv_ψ, br_ops, ψ, φ, δψ, δφ)
    else
        de2 = de * de
        psi_bar = R === T ? work.psi_bar : Matrix{R}(undef, sz...)
        dpsi_bar = R === T ? work.dpsi_bar : Matrix{R}(undef, sz...)
        @. psi_bar = ψ + de2 * j
        @. dpsi_bar = δψ + de2 * δj
        _bracket_jvp_ops!(Jv_ψ, br_ops, psi_bar, φ, dpsi_bar, δφ)
    end

    # Linearized Poisson constraint
    _apply_stiffness!(Jv_φ, tmp, M1, K1, M2T, K2T, δφ)
    _apply_mass!(br_tmp, tmp, M1, M2T, δω)
    if gauge
        δλ = @inbounds v[n_fields + 1]
        @. Jv_φ = Jv_φ + δλ * iota - br_tmp
    else
        @. Jv_φ = Jv_φ - br_tmp
    end

    # Linearized current constraint
    _apply_mass!(Jv_j, tmp, M1, M2T, δj)
    _apply_stiffness!(br_tmp, tmp, M1, K1, M2T, K2T, δψ)
    @. Jv_j = Jv_j - br_tmp

    # Linearized gauge constraint
    if gauge
        @inbounds Jv[n_fields + 1] = LinearAlgebra.dot(iota, δφ)
    end
    return Jv
end

@noinline function jvp!(
        Jv::AbstractVector,
        model::ReducedMHD{T, :coupled},
        u::AbstractVector,
        v::AbstractVector
) where {T}
    R = _check_jvp_op(Jv, model, u, v;
        check_precision = _has_active_dissipation(model.dissipation))
    lay = model.layout
    _rmhd_coupled_rev_jvp!(
        Jv, u, v, lay, model.gauge, model.M1, model.K1, model.M2T, model.K2T,
        model.iota, model.br_ops, model.de, model.work, R)
    if _has_active_dissipation(model.dissipation)
        n_fields = length(lay)
        uf = view(u, 1:n_fields)
        vf = view(v, 1:n_fields)
        jf = view(Jv, 1:n_fields)
        ω = field_view(uf, lay, :omega)
        ψ = field_view(uf, lay, :psi)
        φ = field_view(uf, lay, :phi)
        j = field_view(uf, lay, :j)
        δω = field_view(vf, lay, :omega)
        Jv_ω = field_view(jf, lay, :omega)
        Jv_ψ = field_view(jf, lay, :psi)
        if iszero(model.de)
            δψ = field_view(vf, lay, :psi)
            _add_double_bracket_jvp!(
                model.dissipation, model.db_work, model.br_ops, model.mass_solver,
                Jv_ω, Jv_ψ, ω, ψ, ψ, φ, j, δω, δψ)
        else
            _add_double_bracket_jvp!(
                model.dissipation, model.db_work, model.br_ops, model.mass_solver,
                Jv_ω, Jv_ψ, ω, ψ, model.work.psi_bar, φ, j, δω, model.work.dpsi_bar)
        end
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
    eltype(u) === T || _throw_rmhd_state_eltype("project_constraints!", eltype(u), T)
    return u
end

function project_constraints!(
        u::AbstractVector, model::ReducedMHD{T, :coupled}
) where {T}
    n = state_length(model)
    _check_vec("project_constraints!", "u", u, n)
    eltype(u) === T || _throw_rmhd_state_eltype("project_constraints!", eltype(u), T)

    lay = model.layout
    uf = view(u, 1:length(lay))
    ω = field_view(uf, lay, :omega)
    ψ = field_view(uf, lay, :psi)
    φ = field_view(uf, lay, :phi)
    j = field_view(uf, lay, :j)
    w = model.work

    _apply_mass!(w.rhs, w.tmp, model.M1, model.M2T, ω)
    PoissonSolvers.solve!(φ, model.poisson_solver, w.rhs)

    if model.periodic
        ψ_mean = convert(T, LinearAlgebra.dot(model.iota, ψ)) / model.area
        @. w.psi = ψ - ψ_mean
        _apply_stiffness!(w.rhs, w.tmp, model.M1, model.K1, model.M2T, model.K2T, w.psi)
    else
        _apply_stiffness!(w.rhs, w.tmp, model.M1, model.K1, model.M2T, model.K2T, ψ)
    end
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

    if model.periodic
        ψ_mean = convert(T, LinearAlgebra.dot(model.iota, ψ)) / model.area
        @. w.rhs = ψ - ψ_mean
        _apply_stiffness!(w.br_tmp, w.tmp, model.M1, model.K1, model.M2T, model.K2T, w.rhs)
        magnetic_energy = convert(T, half * LinearAlgebra.dot(w.rhs, w.br_tmp))
    else
        _apply_stiffness!(w.br_tmp, w.tmp, model.M1, model.K1, model.M2T, model.K2T, ψ)
        magnetic_energy = convert(T, half * LinearAlgebra.dot(ψ, w.br_tmp))
    end

    inertial_energy = if iszero(model.de)
        zero(T)
    else
        # Scale j by de before the inner product so large de does not underflow dot(j, M * j).
        @. w.rhs = model.de * j
        _apply_mass!(w.br_tmp, w.tmp, model.M1, model.M2T, w.rhs)
        convert(T, half * LinearAlgebra.dot(w.rhs, w.br_tmp))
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
- `inertial_energy` = ``\frac{1}{2} (d_e j)^\top \mathbb{M} (d_e j)`` (`zero(T)` when ``d_e = 0``),
- `energy` = `kinetic_energy + magnetic_energy + inertial_energy`,
- `magnetic_helicity` = ``\iota^\top \bar{\psi}``,
- `psi_l2` = ``\bar{\psi}^\top \mathbb{M} \bar{\psi}``,
- `cross_helicity` = ``\omega^\top \mathbb{M} \bar{\psi}``,
- `circulation` = ``\iota^\top \omega``.

Input `u` must have real elements representable at `eltype(model)` without narrowing.
"""
function invariants(model::ReducedMHD{T, :reduced}, u::AbstractVector) where {T}
    _check_vec("invariants", "u", u, state_length(model))
    _check_precision_input("invariants", "u", u, T)
    lay = model.layout
    ω = field_view(u, lay, :omega)
    ψ̄ = field_view(u, lay, :psi_bar)
    w = model.work
    hs = model.helmholtz_solver
    if hs === nothing
        _solve_reduced_phi_j_ideal!(w.phi, w.j, w.rhs, w.tmp, model, ω, ψ̄)
        return _eval_rmhd_invariants(model, ω, ψ̄, w.phi, ψ̄, w.j)
    else
        # Keep ψ mean-deflated on periodic spaces: K * 1 = 0, so dot(ψ_osc, K * ψ_osc) avoids
        # differentiating ψ_mean at large de.
        _solve_reduced_phi_psi_j_inertial!(
            w.phi, w.psi, w.j, w.rhs, w.tmp, model, hs, ω, ψ̄, false)
        return _eval_rmhd_invariants(model, ω, ψ̄, w.phi, w.psi, w.j)
    end
end

function invariants(model::ReducedMHD{T, :coupled}, u::AbstractVector) where {T}
    _check_vec("invariants", "u", u, state_length(model))
    _check_precision_input("invariants", "u", u, T)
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

function _bracket_trilinear_scale(
        fs::FieldSpace{T},
        W::AbstractMatrix{T},
        a::AbstractMatrix,
        b::AbstractMatrix,
        c::AbstractMatrix
) where {T}
    a0 = fs.X0T * a * fs.Y0
    ax = fs.X1T * a * fs.Y0
    ay = fs.X0T * a * fs.Y1
    b0 = fs.X0T * b * fs.Y0
    bx = fs.X1T * b * fs.Y0
    by = fs.X0T * b * fs.Y1
    c0 = fs.X0T * c * fs.Y0
    cx = fs.X1T * c * fs.Y0
    cy = fs.X0T * c * fs.Y1
    s1 = sum(@. abs(W) * abs(a0) * (abs(bx * cy) + abs(by * cx)))
    s2 = sum(@. abs(W) * abs(b0) * (abs(cx * ay) + abs(cy * ax)))
    s3 = sum(@. abs(W) * abs(c0) * (abs(ax * by) + abs(ay * bx)))
    return convert(T, (s1 + s2 + s3) / convert(T, 3))
end

function _bracket_abs_bound(
        br::CyclicBracket{T}, a::AbstractMatrix, b::AbstractMatrix
) where {T}
    fs = br.space
    Wa = abs.(br.W)
    A0 = fs.X0T * a * fs.Y0
    Ax = fs.X1T * a * fs.Y0
    Ay = fs.X0T * a * fs.Y1
    B0 = fs.X0T * b * fs.Y0
    Bx = fs.X1T * b * fs.Y0
    By = fs.X0T * b * fs.Y1
    G00 = @. Wa * (abs(Ax * By) + abs(Ay * Bx))
    G01 = @. Wa * (abs(A0 * Bx) + abs(B0 * Ax))
    G10 = @. Wa * (abs(B0 * Ay) + abs(A0 * By))
    X0a = abs.(fs.X0)
    X1a = abs.(fs.X1)
    Y0Ta = abs.(fs.Y0T)
    Y1Ta = abs.(fs.Y1T)
    B_mat = (X0a * (G00 * Y0Ta + G01 * Y1Ta) + X1a * (G10 * Y0Ta)) ./ convert(T, 3)
    return convert(T, LinearAlgebra.norm(B_mat))
end

function _bracket_abs_bound(
        br::RawBracket{T}, a::AbstractMatrix, b::AbstractMatrix
) where {T}
    fs = br.space
    Wa = abs.(br.W)
    Ax = fs.X1T * a * fs.Y0
    Ay = fs.X0T * a * fs.Y1
    Bx = fs.X1T * b * fs.Y0
    By = fs.X0T * b * fs.Y1
    G00 = @. Wa * (abs(Ax * By) + abs(Ay * Bx))
    return convert(T, LinearAlgebra.norm(abs.(fs.X0) * (G00 * abs.(fs.Y0T))))
end

function _verify_bracket(model::ReducedMHD{T}, atol::T, rtol::T) where {T}
    fs = _scalar_space(model)
    sz = size(fs)
    a = Matrix{T}(undef, sz...)
    b = Matrix{T}(undef, sz...)
    c = Matrix{T}(undef, sz...)
    br = model.bracket
    max_rel = zero(T)
    all_ok = true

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

        scale_abc = _bracket_trilinear_scale(fs, br.W, a, b, c)
        num_abc = max(abs(t_abc - t_bca), abs(t_abc - t_cab), abs(t_abc + t_acb))
        rel_abc = iszero(scale_abc) ? num_abc : num_abc / scale_abc
        all_ok &= _check_tol(num_abc, scale_abc, atol, rtol)

        scale_aab = _bracket_trilinear_scale(fs, br.W, a, a, b)
        num_aab = abs(t_aab)
        rel_aab = iszero(scale_aab) ? num_aab : num_aab / scale_aab
        all_ok &= _check_tol(num_aab, scale_aab, atol, rtol)

        max_rel = max(max_rel, rel_abc, rel_aab)
    end
    return all_ok, convert(T, max_rel)
end

function _stiffness_abs_bound(model::ReducedMHD{T}, U::AbstractMatrix) where {T}
    Ua = abs.(U)
    K_abs = abs.(model.K1) * Ua * abs.(model.M2T) + abs.(model.M1) * Ua * abs.(model.K2T)
    return convert(T, LinearAlgebra.norm(K_abs))
end

function _operator_symmetry_check(model::ReducedMHD{T}, atol::T, rtol::T) where {T}
    max_rel = zero(T)
    all_ok = true
    for A in (model.M1, model.K1, model.M2T, model.K2T)
        nA = convert(T, LinearAlgebra.norm(A))
        d = convert(T, LinearAlgebra.norm(A - transpose(A)))
        rel = iszero(nA) ? d : d / nA
        all_ok &= _check_tol(d, nA, atol, rtol)
        max_rel = max(max_rel, rel)
    end
    return all_ok, max_rel
end

function _verify_elliptic(
        model::ReducedMHD{T, :reduced}, u::Vector{T}, atol::T, rtol::T
) where {T}
    all_ok, max_rel = _operator_symmetry_check(model, atol, rtol)
    û, mult = _normalize_state(u)
    iszero(mult) && return all_ok, max_rel

    lay = model.layout
    ω = field_view(û, lay, :omega)
    ψ̄ = field_view(û, lay, :psi_bar)
    sz = size(_scalar_space(model))

    tmp = Matrix{T}(undef, sz...)
    Mω = _apply_mass!(Matrix{T}(undef, sz...), tmp, model.M1, model.M2T, ω)
    φ = Matrix{T}(undef, sz...)
    PoissonSolvers.solve!(φ, model.poisson_solver, Mω)
    Kφ = _apply_stiffness!(Matrix{T}(undef, sz...), tmp, model.M1, model.K1, model.M2T,
        model.K2T, φ)

    λ = model.periodic ? LinearAlgebra.dot(model.iota, ω) / model.area : zero(T)
    res_φ_num = convert(T, LinearAlgebra.norm(Kφ .+ λ .* model.iota .- Mω))
    res_φ_den = convert(T,
        LinearAlgebra.norm(Kφ) + LinearAlgebra.norm(Mω) +
        abs(λ) * LinearAlgebra.norm(model.iota))
    all_ok &= _check_scaled_tol(res_φ_num, res_φ_den, mult, atol, rtol)
    max_rel = max(max_rel, iszero(res_φ_den) ? res_φ_num : res_φ_num / res_φ_den)

    if model.periodic
        g_num = convert(T, abs(LinearAlgebra.dot(model.iota, φ)))
        k_op = LinearAlgebra.norm(model.K1) * LinearAlgebra.norm(model.M2T) +
               LinearAlgebra.norm(model.M1) * LinearAlgebra.norm(model.K2T)
        φ_scale = max(LinearAlgebra.norm(φ), iszero(k_op) ? zero(T) :
                                             LinearAlgebra.norm(Mω) / k_op)
        g_den = convert(T, LinearAlgebra.norm(model.iota) * φ_scale)
        all_ok &= _check_scaled_tol(g_num, g_den, mult, atol, rtol)
        max_rel = max(max_rel, iszero(g_den) ? g_num : g_num / g_den)
    end

    if model.helmholtz_solver === nothing
        Kψ = _apply_stiffness!(Matrix{T}(undef, sz...), tmp, model.M1, model.K1, model.M2T,
            model.K2T, ψ̄)
        kψ_bound = _stiffness_abs_bound(model, ψ̄)
    else
        ψ_in = if model.periodic
            ψ_mean = convert(T, LinearAlgebra.dot(model.iota, ψ̄)) / model.area
            ψ̄ .- ψ_mean
        else
            ψ̄
        end
        Mψ̄ = _apply_mass!(Matrix{T}(undef, sz...), tmp, model.M1, model.M2T, ψ_in)
        ψ_sol = Matrix{T}(undef, sz...)
        PoissonSolvers.solve!(ψ_sol, model.helmholtz_solver, Mψ̄)
        Mψ = _apply_mass!(Matrix{T}(undef, sz...), tmp, model.M1, model.M2T, ψ_sol)
        Kψ = _apply_stiffness!(Matrix{T}(undef, sz...), tmp, model.M1, model.K1,
            model.M2T, model.K2T, ψ_sol)
        kψ_bound = _stiffness_abs_bound(model, ψ_sol)
        de2 = model.de * model.de
        h_num = convert(T, LinearAlgebra.norm(Mψ .+ de2 .* Kψ .- Mψ̄))
        h_den = convert(T,
            LinearAlgebra.norm(Mψ) + de2 * LinearAlgebra.norm(Kψ) +
            LinearAlgebra.norm(Mψ̄))
        all_ok &= _check_scaled_tol(h_num, h_den, mult, atol, rtol)
        max_rel = max(max_rel, iszero(h_den) ? h_num : h_num / h_den)
    end

    j = Matrix{T}(undef, sz...)
    PoissonSolvers.solve!(j, model.mass_solver, Kψ)
    Mj = _apply_mass!(Matrix{T}(undef, sz...), tmp, model.M1, model.M2T, j)
    j_num = convert(T, LinearAlgebra.norm(Mj .- Kψ))
    j_den = convert(T, LinearAlgebra.norm(Mj) + max(LinearAlgebra.norm(Kψ), kψ_bound))
    all_ok &= _check_scaled_tol(j_num, j_den, mult, atol, rtol)
    max_rel = max(max_rel, iszero(j_den) ? j_num : j_num / j_den)
    return all_ok, convert(T, max_rel)
end

function _verify_elliptic(
        model::ReducedMHD{T, :coupled}, u::Vector{T}, atol::T, rtol::T
) where {T}
    all_ok, max_rel = _operator_symmetry_check(model, atol, rtol)
    û, mult = _normalize_state(u)
    iszero(mult) && return all_ok, max_rel

    n = state_length(model)
    lay = model.layout
    n_fields = length(lay)
    uf = view(û, 1:n_fields)
    ω = field_view(uf, lay, :omega)
    ψ = field_view(uf, lay, :psi)
    φ = field_view(uf, lay, :phi)
    j = field_view(uf, lay, :j)

    sz = size(_scalar_space(model))
    tmp = Matrix{T}(undef, sz...)
    Mω = _apply_mass!(Matrix{T}(undef, sz...), tmp, model.M1, model.M2T, ω)
    Kφ = _apply_stiffness!(Matrix{T}(undef, sz...), tmp, model.M1, model.K1, model.M2T,
        model.K2T, φ)
    Mj = _apply_mass!(Matrix{T}(undef, sz...), tmp, model.M1, model.M2T, j)
    Kψ = _apply_stiffness!(Matrix{T}(undef, sz...), tmp, model.M1, model.K1, model.M2T,
        model.K2T, ψ)

    r_φ = model.gauge ? (Kφ .+ û[n] .* model.iota .- Mω) : (Kφ .- Mω)
    scale_φ = convert(T,
        LinearAlgebra.norm(Kφ) + LinearAlgebra.norm(Mω) +
        (model.gauge ? abs(û[n]) * LinearAlgebra.norm(model.iota) : zero(T)))
    rφ_norm = convert(T, LinearAlgebra.norm(r_φ))
    all_ok &= _check_scaled_tol(rφ_norm, scale_φ, mult, atol, rtol)
    max_rel = max(max_rel, iszero(scale_φ) ? rφ_norm : rφ_norm / scale_φ)

    scale_j = convert(T,
        LinearAlgebra.norm(Mj) +
        max(LinearAlgebra.norm(Kψ), _stiffness_abs_bound(model, ψ)))
    rj_norm = convert(T, LinearAlgebra.norm(Mj .- Kψ))
    all_ok &= _check_scaled_tol(rj_norm, scale_j, mult, atol, rtol)
    max_rel = max(max_rel, iszero(scale_j) ? rj_norm : rj_norm / scale_j)

    if model.gauge
        g_num = convert(T, abs(LinearAlgebra.dot(model.iota, φ)))
        k_op = LinearAlgebra.norm(model.K1) * LinearAlgebra.norm(model.M2T) +
               LinearAlgebra.norm(model.M1) * LinearAlgebra.norm(model.K2T)
        φ_scale = max(LinearAlgebra.norm(φ), iszero(k_op) ? zero(T) :
                                             LinearAlgebra.norm(Mω) / k_op)
        g_den = convert(T, LinearAlgebra.norm(model.iota) * φ_scale)
        all_ok &= _check_scaled_tol(g_num, g_den, mult, atol, rtol)
        max_rel = max(max_rel, iszero(g_den) ? g_num : g_num / g_den)
    end
    return all_ok, convert(T, max_rel)
end

function _dissipation_jvp_scale_floor(
        model::ReducedMHD{T},
        ω::AbstractMatrix,
        ψ::AbstractMatrix,
        ψ̄::AbstractMatrix,
        φ::AbstractMatrix,
        j::AbstractMatrix,
        δω::AbstractMatrix,
        δψ::AbstractMatrix,
        δψ̄::AbstractMatrix,
        δφ::AbstractMatrix,
        δj::AbstractMatrix
) where {T}
    diss = model.dissipation
    _has_active_dissipation(diss) || return zero(T), zero(T)
    nu = diss.nu
    br = model.bracket
    sz = size(_scalar_space(model))

    r_ω_ideal = bracket(br, ω, φ) .+ bracket(br, ψ, j)
    r_ψ_ideal = bracket(br, ψ̄, φ)
    Z1 = Matrix{T}(undef, sz...)
    Z2 = Matrix{T}(undef, sz...)
    PoissonSolvers.solve!(Z1, model.mass_solver, r_ω_ideal)
    PoissonSolvers.solve!(Z2, model.mass_solver, r_ψ_ideal)

    jv_ω_ideal = bracket_jvp(br, ω, φ, δω, δφ) .+ bracket_jvp(br, ψ, j, δψ, δj)
    jv_ψ_ideal = bracket_jvp(br, ψ̄, φ, δψ̄, δφ)
    dZ1 = Matrix{T}(undef, sz...)
    dZ2 = Matrix{T}(undef, sz...)
    PoissonSolvers.solve!(dZ1, model.mass_solver, jv_ω_ideal)
    PoissonSolvers.solve!(dZ2, model.mass_solver, jv_ψ_ideal)

    df_ω = nu * (_bracket_abs_bound(br, δω, Z1) + _bracket_abs_bound(br, ω, dZ1) +
            _bracket_abs_bound(br, δψ̄, Z2) + _bracket_abs_bound(br, ψ̄, dZ2))
    df_ψ = nu * (_bracket_abs_bound(br, δψ̄, Z1) + _bracket_abs_bound(br, ψ̄, dZ1))
    return convert(T, df_ω), convert(T, df_ψ)
end

function _verify_jvp_scale_floor(
        model::ReducedMHD{T, :reduced}, u::AbstractVector, v::AbstractVector
) where {T}
    lay = model.layout
    ω = field_view(u, lay, :omega)
    ψ̄ = field_view(u, lay, :psi_bar)
    δω = field_view(v, lay, :omega)
    δψ̄ = field_view(v, lay, :psi_bar)
    w = model.work
    hs = model.helmholtz_solver
    br = model.bracket

    if hs === nothing
        _solve_reduced_phi_j_ideal!(w.phi, w.j, w.rhs, w.tmp, model, ω, ψ̄)
        _solve_reduced_phi_j_ideal!(w.dphi, w.dj, w.rhs, w.tmp, model, δω, δψ̄)
        f_ω = _bracket_abs_bound(br, δω, w.phi) + _bracket_abs_bound(br, ω, w.dphi) +
              _bracket_abs_bound(br, δψ̄, w.j) + _bracket_abs_bound(br, ψ̄, w.dj)
        df_ω, df_ψ = _dissipation_jvp_scale_floor(
            model, ω, ψ̄, ψ̄, w.phi, w.j, δω, δψ̄, δψ̄, w.dphi, w.dj)
    else
        _solve_reduced_phi_psi_j_inertial!(
            w.phi, w.psi, w.j, w.rhs, w.tmp, model, hs, ω, ψ̄, true)
        _solve_reduced_phi_psi_j_inertial!(
            w.dphi, w.dpsi, w.dj, w.rhs, w.tmp, model, hs, δω, δψ̄, true)
        f_ω = _bracket_abs_bound(br, δω, w.phi) + _bracket_abs_bound(br, ω, w.dphi) +
              _bracket_abs_bound(br, w.dpsi, w.j) + _bracket_abs_bound(br, w.psi, w.dj)
        df_ω, df_ψ = _dissipation_jvp_scale_floor(
            model, ω, w.psi, ψ̄, w.phi, w.j, δω, w.dpsi, δψ̄, w.dphi, w.dj)
    end
    f_ψ = _bracket_abs_bound(br, δψ̄, w.phi) + _bracket_abs_bound(br, ψ̄, w.dphi)
    return convert(T, hypot(f_ω + df_ω, f_ψ + df_ψ))
end

function _verify_jvp_scale_floor(
        model::ReducedMHD{T, :coupled}, u::AbstractVector, v::AbstractVector
) where {T}
    lay = model.layout
    n_fields = length(lay)
    uf = view(u, 1:n_fields)
    vf = view(v, 1:n_fields)
    ω = field_view(uf, lay, :omega)
    ψ = field_view(uf, lay, :psi)
    φ = field_view(uf, lay, :phi)
    j = field_view(uf, lay, :j)
    δω = field_view(vf, lay, :omega)
    δψ = field_view(vf, lay, :psi)
    δφ = field_view(vf, lay, :phi)
    δj = field_view(vf, lay, :j)
    br = model.bracket

    f_ω = _bracket_abs_bound(br, δω, φ) + _bracket_abs_bound(br, ω, δφ) +
          _bracket_abs_bound(br, δψ, j) + _bracket_abs_bound(br, ψ, δj)
    if iszero(model.de)
        f_ψ = _bracket_abs_bound(br, δψ, φ) + _bracket_abs_bound(br, ψ, δφ)
        df_ω, df_ψ = _dissipation_jvp_scale_floor(
            model, ω, ψ, ψ, φ, j, δω, δψ, δψ, δφ, δj)
    else
        de2 = model.de * model.de
        ψ̄ = ψ .+ de2 .* j
        δψ̄ = δψ .+ de2 .* δj
        f_ψ = _bracket_abs_bound(br, δψ̄, φ) + _bracket_abs_bound(br, ψ̄, δφ)
        df_ω, df_ψ = _dissipation_jvp_scale_floor(
            model, ω, ψ, ψ̄, φ, j, δω, δψ, δψ̄, δφ, δj)
    end
    return convert(T, hypot(f_ω + df_ω, f_ψ + df_ψ))
end

function _rmhd_rate_fields(
        model::ReducedMHD{T}, r_ω::AbstractMatrix, r_ψ::AbstractMatrix
) where {T}
    sz = size(_scalar_space(model))
    tmp = Matrix{T}(undef, sz...)
    rhs = Matrix{T}(undef, sz...)
    ω̇ = Matrix{T}(undef, sz...)
    φ̇ = Matrix{T}(undef, sz...)
    ψ̄̇ = Matrix{T}(undef, sz...)
    PoissonSolvers.solve!(ω̇, model.mass_solver, r_ω)
    PoissonSolvers.solve!(φ̇, model.poisson_solver, r_ω)
    PoissonSolvers.solve!(ψ̄̇, model.mass_solver, r_ψ)

    if model.helmholtz_solver === nothing
        if model.periodic
            ψ̄̇_mean = convert(T, LinearAlgebra.dot(model.iota, ψ̄̇)) / model.area
            ψ̇_osc = ψ̄̇ .- ψ̄̇_mean
        else
            ψ̇_osc = copy(ψ̄̇)
        end
        j̇ = zeros(T, sz...)
    else
        ψ̇_osc = Matrix{T}(undef, sz...)
        j̇ = Matrix{T}(undef, sz...)
        if model.periodic
            ψ̄̇_mean = convert(T, LinearAlgebra.dot(model.iota, ψ̄̇)) / model.area
            @. ψ̇_osc = ψ̄̇ - ψ̄̇_mean
            _apply_mass!(rhs, tmp, model.M1, model.M2T, ψ̇_osc)
            PoissonSolvers.solve!(ψ̇_osc, model.helmholtz_solver, rhs)
        else
            PoissonSolvers.solve!(ψ̇_osc, model.helmholtz_solver, r_ψ)
        end
        _apply_stiffness!(rhs, tmp, model.M1, model.K1, model.M2T, model.K2T, ψ̇_osc)
        PoissonSolvers.solve!(j̇, model.mass_solver, rhs)
    end
    return (; ω̇, φ̇, ψ̄̇, ψ̇_osc, j̇)
end

function _dissipation_verify_terms(
        model::ReducedMHD{T},
        ω::AbstractMatrix,
        ψ::AbstractMatrix,
        ψ̄::AbstractMatrix,
        φ::AbstractMatrix,
        j::AbstractMatrix
) where {T}
    diss = model.dissipation
    _has_active_dissipation(diss) || return zero(T), zero(T), zero(T)
    nu = diss.nu
    br = model.bracket
    sz = size(_scalar_space(model))
    tmp = Matrix{T}(undef, sz...)

    r_ω_ideal = bracket(br, ω, φ) .+ bracket(br, ψ, j)
    r_ψ_ideal = bracket(br, ψ̄, φ)
    Z1 = Matrix{T}(undef, sz...)
    Z2 = Matrix{T}(undef, sz...)
    PoissonSolvers.solve!(Z1, model.mass_solver, r_ω_ideal)
    PoissonSolvers.solve!(Z2, model.mass_solver, r_ψ_ideal)

    MZ1 = _apply_mass!(Matrix{T}(undef, sz...), tmp, model.M1, model.M2T, Z1)
    MZ2 = _apply_mass!(Matrix{T}(undef, sz...), tmp, model.M1, model.M2T, Z2)
    dE_expected = convert(T, -nu *
                             (LinearAlgebra.dot(Z1, MZ1) + LinearAlgebra.dot(Z2, MZ2)))

    dr_ω_floor = convert(T, nu *
                            (_bracket_abs_bound(br, ω, Z1) + _bracket_abs_bound(br, ψ̄, Z2)))
    dr_ψ_floor = convert(T, nu * _bracket_abs_bound(br, ψ̄, Z1))
    return dE_expected, dr_ω_floor, dr_ψ_floor
end

function _rmhd_verify_fields(
        model::ReducedMHD{T, :reduced},
        û::Vector{T};
        eval_model::AbstractFieldModel = model
) where {T}
    sz = size(_scalar_space(model))
    lay = model.layout
    r = Vector{T}(undef, state_length(model))
    residual!(r, eval_model, û)
    r_ω = field_view(r, lay, :omega)
    r_ψ = field_view(r, lay, :psi_bar)

    ω = field_view(û, lay, :omega)
    ψ̄ = field_view(û, lay, :psi_bar)

    tmp = Matrix{T}(undef, sz...)
    rhs = Matrix{T}(undef, sz...)
    φ = Matrix{T}(undef, sz...)
    j = Matrix{T}(undef, sz...)
    if model.helmholtz_solver === nothing
        _solve_reduced_phi_j_ideal!(φ, j, rhs, tmp, model, ω, ψ̄)
        ψ_osc = if model.periodic
            ψ_mean = convert(T, LinearAlgebra.dot(model.iota, ψ̄)) / model.area
            ψ̄ .- ψ_mean
        else
            copy(ψ̄)
        end
        ψ_used = ψ̄
    else
        ψ_osc = Matrix{T}(undef, sz...)
        _solve_reduced_phi_psi_j_inertial!(
            φ, ψ_osc, j, rhs, tmp, model, model.helmholtz_solver, ω, ψ̄, false)
        if model.periodic
            # The solve leaves a rounding residue in the mean; remove it as
            # _eval_rmhd_invariants does, so that _rmhd_verify_invariants evaluates its
            # operator energies on the same field.
            ψ_osc .-= convert(T, LinearAlgebra.dot(model.iota, ψ_osc)) / model.area
        end
        ψ_used = if model.periodic
            ψ_mean = convert(T, LinearAlgebra.dot(model.iota, ψ̄)) / model.area
            ψ_osc .+ ψ_mean
        else
            ψ_osc
        end
    end

    rates = _rmhd_rate_fields(model, r_ω, r_ψ)
    br = model.bracket
    dE_expected, dr_ω_floor, dr_ψ_floor = _dissipation_verify_terms(
        model, ω, ψ_used, ψ̄, φ, j)
    r_ω_floor = _bracket_abs_bound(br, ω, φ) + _bracket_abs_bound(br, ψ_used, j) +
                dr_ω_floor
    r_ψ_floor = _bracket_abs_bound(br, ψ̄, φ) + dr_ψ_floor
    r_ω_eff = max(convert(T, LinearAlgebra.norm(r_ω)), r_ω_floor)
    r_ψ_eff = max(convert(T, LinearAlgebra.norm(r_ψ)), r_ψ_floor)

    e_scale = max(
        convert(T, LinearAlgebra.norm(φ) * r_ω_eff + LinearAlgebra.norm(j) * r_ψ_eff),
        abs(dE_expected)
    )
    l2_scale = convert(T, convert(T, 2) * LinearAlgebra.norm(ψ̄) * r_ψ_eff)
    ch_scale = convert(T, LinearAlgebra.norm(ψ̄) * r_ω_eff + LinearAlgebra.norm(ω) * r_ψ_eff)
    iota_norm = convert(T, LinearAlgebra.norm(model.iota))
    sqrt_n = sqrt(convert(T, length(model.iota)))
    mh_scale = max(convert(T, iota_norm * LinearAlgebra.norm(rates.ψ̄̇)), sqrt_n * r_ψ_floor)
    c_scale = max(convert(T, iota_norm * LinearAlgebra.norm(rates.ω̇)), sqrt_n * r_ω_floor)

    return (;
        ω, ψ̄, φ, ψ_osc, j,
        rates.ω̇, rates.φ̇, rates.ψ̄̇, rates.ψ̇_osc, rates.j̇,
        e_scale, l2_scale, ch_scale, mh_scale, c_scale, iota_norm, dE_expected
    )
end

function _rmhd_verify_fields(
        model::ReducedMHD{T, :coupled},
        û::Vector{T};
        eval_model::AbstractFieldModel = model
) where {T}
    n = state_length(model)
    lay = model.layout
    nf = length(lay)
    r = Vector{T}(undef, n)
    residual!(r, eval_model, û)
    uf = view(û, 1:nf)
    rf = view(r, 1:nf)
    r_ω = field_view(rf, lay, :omega)
    r_ψ = field_view(rf, lay, :psi)

    ω = field_view(uf, lay, :omega)
    ψ = field_view(uf, lay, :psi)
    φ = field_view(uf, lay, :phi)
    j = field_view(uf, lay, :j)
    de2 = model.de * model.de
    ψ̄ = iszero(model.de) ? copy(ψ) : (ψ .+ de2 .* j)
    ψ_osc = if model.periodic
        ψ_mean = convert(T, LinearAlgebra.dot(model.iota, ψ)) / model.area
        ψ .- ψ_mean
    else
        copy(ψ)
    end

    rates = _rmhd_rate_fields(model, r_ω, r_ψ)
    br = model.bracket
    dE_expected, dr_ω_floor, dr_ψ_floor = _dissipation_verify_terms(
        model, ω, ψ, ψ̄, φ, j)
    r_ω_floor = _bracket_abs_bound(br, ω, φ) + _bracket_abs_bound(br, ψ, j) + dr_ω_floor
    r_ψ_floor = _bracket_abs_bound(br, ψ̄, φ) + dr_ψ_floor
    r_ω_eff = max(convert(T, LinearAlgebra.norm(r_ω)), r_ω_floor)
    r_ψ_eff = max(convert(T, LinearAlgebra.norm(r_ψ)), r_ψ_floor)

    e_scale = max(
        convert(T, LinearAlgebra.norm(φ) * r_ω_eff + LinearAlgebra.norm(j) * r_ψ_eff),
        abs(dE_expected)
    )
    l2_scale = convert(T, convert(T, 2) * LinearAlgebra.norm(ψ̄) * r_ψ_eff)
    ch_scale = convert(T, LinearAlgebra.norm(ψ̄) * r_ω_eff + LinearAlgebra.norm(ω) * r_ψ_eff)
    iota_norm = convert(T, LinearAlgebra.norm(model.iota))
    sqrt_n = sqrt(convert(T, length(model.iota)))
    mh_scale = max(convert(T, iota_norm * LinearAlgebra.norm(rates.ψ̄̇)), sqrt_n * r_ψ_floor)
    c_scale = max(convert(T, iota_norm * LinearAlgebra.norm(rates.ω̇)), sqrt_n * r_ω_floor)

    return (;
        ω, ψ̄, φ, ψ_osc, j,
        rates.ω̇, rates.φ̇, rates.ψ̄̇, rates.ψ̇_osc, rates.j̇,
        e_scale, l2_scale, ch_scale, mh_scale, c_scale, iota_norm, dE_expected
    )
end

function _zero_invariant_errors(model::ReducedMHD{T}) where {T}
    z = zero(T)
    if model.periodic
        return (; energy = z, magnetic_helicity = z, psi_l2 = z,
            cross_helicity = z, circulation = z)
    else
        return (; energy = z, psi_l2 = z, cross_helicity = z)
    end
end

function _verify_invariants(
        model::ReducedMHD{T}, u::Vector{T}, atol::T, rtol::T
) where {T}
    return _rmhd_verify_invariants(model, u, atol, rtol)
end

function _rmhd_verify_invariants(
        model::ReducedMHD{T},
        u::Vector{T},
        atol::T,
        rtol::T;
        eval_model::AbstractFieldModel = model
) where {T}
    û, mult = _normalize_state(u)
    iszero(mult) && return true, _zero_invariant_errors(model)

    active_db = _has_active_dissipation(model.dissipation)
    mult_u1 = mult
    mult_u2 = mult * mult
    mult_quad = mult_u2 * mult
    mult_lin = mult_u2
    mult_rate_quad = active_db ? max(mult_quad, mult_quad * mult) : mult_quad
    mult_rate_lin = active_db ? max(mult_lin, mult_lin * mult) : mult_lin

    iu = invariants(model, û)
    f = _rmhd_verify_fields(model, û; eval_model = eval_model)

    sz = size(_scalar_space(model))
    tmp = Matrix{T}(undef, sz...)
    half = inv(convert(T, 2))
    two = convert(T, 2)

    # Direct bilinear invariant values for single-call operator-consistency check against iu.
    Kφ = _apply_stiffness!(
        Matrix{T}(undef, sz...), tmp, model.M1, model.K1, model.M2T, model.K2T, f.φ)
    ke_op = convert(T, half * LinearAlgebra.dot(f.φ, Kφ))
    Kψ_osc = _apply_stiffness!(
        Matrix{T}(undef, sz...), tmp, model.M1, model.K1, model.M2T, model.K2T, f.ψ_osc)
    me_op = convert(T, half * LinearAlgebra.dot(f.ψ_osc, Kψ_osc))
    if iszero(model.de)
        ie_op = zero(T)
    else
        de_j = model.de .* f.j
        M_dej = _apply_mass!(Matrix{T}(undef, sz...), tmp, model.M1, model.M2T, de_j)
        ie_op = convert(T, half * LinearAlgebra.dot(de_j, M_dej))
    end
    e_op = convert(T, ke_op + me_op + ie_op)

    Mψ̄ = _apply_mass!(Matrix{T}(undef, sz...), tmp, model.M1, model.M2T, f.ψ̄)
    l2_op = convert(T, LinearAlgebra.dot(f.ψ̄, Mψ̄))
    ch_op = convert(T, LinearAlgebra.dot(f.ω, Mψ̄))
    mh_op = convert(T, LinearAlgebra.dot(model.iota, f.ψ̄))
    c_op = convert(T, LinearAlgebra.dot(model.iota, f.ω))

    e_sum = iu.kinetic_energy + iu.magnetic_energy + iu.inertial_energy
    e_cons_abs = convert(T,
        max(
            abs(iu.energy - e_sum),
            abs(iu.energy - e_op),
            abs(iu.kinetic_energy - ke_op),
            abs(iu.magnetic_energy - me_op),
            abs(iu.inertial_energy - ie_op)
        ))
    e_cons_scale = convert(T,
        max(
            abs(iu.energy),
            abs(e_op),
            abs(iu.kinetic_energy) + abs(iu.magnetic_energy) + abs(iu.inertial_energy)
        ))
    l2_cons_abs = convert(T, abs(iu.psi_l2 - l2_op))
    l2_cons_scale = convert(T, max(abs(iu.psi_l2), abs(l2_op)))
    ch_cons_abs = convert(T, abs(iu.cross_helicity - ch_op))
    ch_cons_scale = convert(T,
        max(abs(iu.cross_helicity), abs(ch_op),
            LinearAlgebra.norm(f.ω) * LinearAlgebra.norm(Mψ̄)))
    mh_cons_abs = convert(T, abs(iu.magnetic_helicity - mh_op))
    mh_cons_scale = convert(T,
        max(abs(iu.magnetic_helicity), abs(mh_op),
            f.iota_norm * LinearAlgebra.norm(f.ψ̄)))
    c_cons_abs = convert(T, abs(iu.circulation - c_op))
    c_cons_scale = convert(T,
        max(abs(iu.circulation), abs(c_op),
            f.iota_norm * LinearAlgebra.norm(f.ω)))

    # Direct bilinear semi-discrete invariant rates on normalized (û, u̇) fields.
    Kφ̇ = _apply_stiffness!(
        Matrix{T}(undef, sz...), tmp, model.M1, model.K1, model.M2T, model.K2T, f.φ̇)
    Kψ̇_osc = _apply_stiffness!(
        Matrix{T}(undef, sz...), tmp, model.M1, model.K1, model.M2T, model.K2T, f.ψ̇_osc)
    dE_ie = if iszero(model.de)
        zero(T)
    else
        de_j = model.de .* f.j
        de_j̇ = model.de .* f.j̇
        M_dej̇ = _apply_mass!(Matrix{T}(undef, sz...), tmp, model.M1, model.M2T, de_j̇)
        convert(T, LinearAlgebra.dot(de_j, M_dej̇))
    end
    e_rate_signed = convert(T,
        LinearAlgebra.dot(f.φ, Kφ̇) + LinearAlgebra.dot(f.ψ_osc, Kψ̇_osc) + dE_ie)
    if active_db
        e_id_err = convert(T, abs(e_rate_signed - f.dE_expected))
        e_pos_err = convert(T, max(zero(T), e_rate_signed))
        e_rate = max(e_id_err, e_pos_err)
        e_rate_ok = _check_scaled_tol(e_id_err, f.e_scale, mult_rate_quad, atol, rtol) &&
                    _check_scaled_tol(e_pos_err, f.e_scale, mult_rate_quad, atol, rtol)
    else
        e_rate = convert(T, abs(e_rate_signed))
        e_rate_ok = _check_scaled_tol(e_rate, f.e_scale, mult_rate_quad, atol, rtol)
    end

    Mψ̄̇ = _apply_mass!(Matrix{T}(undef, sz...), tmp, model.M1, model.M2T, f.ψ̄̇)
    l2_rate = convert(T, two * abs(LinearAlgebra.dot(f.ψ̄, Mψ̄̇)))
    ch_rate = convert(T, abs(LinearAlgebra.dot(f.ω̇, Mψ̄) + LinearAlgebra.dot(f.ω, Mψ̄̇)))

    e_cons_rel = convert(T, iszero(e_cons_scale) ? e_cons_abs : e_cons_abs / e_cons_scale)
    l2_cons_rel = convert(T,
        iszero(l2_cons_scale) ? l2_cons_abs : l2_cons_abs / l2_cons_scale)
    ch_cons_rel = convert(T,
        iszero(ch_cons_scale) ? ch_cons_abs : ch_cons_abs / ch_cons_scale)
    mh_cons_rel = convert(T,
        iszero(mh_cons_scale) ? mh_cons_abs : mh_cons_abs / mh_cons_scale)
    c_cons_rel = convert(T, iszero(c_cons_scale) ? c_cons_abs : c_cons_abs / c_cons_scale)

    e_rate_rel = convert(T, iszero(f.e_scale) ? e_rate : e_rate / f.e_scale)
    l2_rate_rel = convert(T, iszero(f.l2_scale) ? l2_rate : l2_rate / f.l2_scale)
    ch_rate_rel = convert(T, iszero(f.ch_scale) ? ch_rate : ch_rate / f.ch_scale)

    energy = max(e_cons_rel, e_rate_rel)
    psi_l2 = max(l2_cons_rel, l2_rate_rel)
    cross_helicity = max(ch_cons_rel, ch_rate_rel)

    all_ok = _check_scaled_tol(e_cons_abs, e_cons_scale, mult_u2, atol, rtol) &&
             _check_scaled_tol(l2_cons_abs, l2_cons_scale, mult_u2, atol, rtol) &&
             _check_scaled_tol(ch_cons_abs, ch_cons_scale, mult_u2, atol, rtol) &&
             _check_scaled_tol(mh_cons_abs, mh_cons_scale, mult_u1, atol, rtol) &&
             _check_scaled_tol(c_cons_abs, c_cons_scale, mult_u1, atol, rtol) &&
             e_rate_ok &&
             _check_scaled_tol(l2_rate, f.l2_scale, mult_rate_quad, atol, rtol) &&
             _check_scaled_tol(ch_rate, f.ch_scale, mult_rate_quad, atol, rtol)

    if model.periodic
        mh_rate = convert(T, abs(LinearAlgebra.dot(model.iota, f.ψ̄̇)))
        c_rate = convert(T, abs(LinearAlgebra.dot(model.iota, f.ω̇)))
        mh_rate_rel = convert(T, iszero(f.mh_scale) ? mh_rate : mh_rate / f.mh_scale)
        c_rate_rel = convert(T, iszero(f.c_scale) ? c_rate : c_rate / f.c_scale)
        magnetic_helicity = max(mh_cons_rel, mh_rate_rel)
        circulation = max(c_cons_rel, c_rate_rel)
        all_ok &= _check_scaled_tol(mh_rate, f.mh_scale, mult_rate_lin, atol, rtol) &&
                  _check_scaled_tol(c_rate, f.c_scale, mult_rate_lin, atol, rtol)
        return all_ok, (; energy, magnetic_helicity, psi_l2, cross_helicity, circulation)
    else
        return all_ok, (; energy, psi_l2, cross_helicity)
    end
end
