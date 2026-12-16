# 2D Inertial Incompressible MHD in primitive differential-form variables on a
# SimpleSplines.DeRhamComplex(V0; form = :curl), with coupled (V, B_bar, B, P) Newton
# residual, block-triangular KroneckerMass + PoissonSolvers + SPD curl-curl preconditioner,
# and collisionless reconnection benchmark initial condition.

struct _InertialMHDWorkspace{T}
    dV::Matrix{T}
    dB::Matrix{T}
    f2::Matrix{T}
    m2_tmp::Matrix{T}
    m2_dB::Matrix{T}
    gpx::Matrix{T}
    mvx::Matrix{T}
    gpy::Matrix{T}
    mvy::Matrix{T}
    diff_bx::Matrix{T}
    diff_by::Matrix{T}
    tmp_qx_ny0::Matrix{T}
    tmp_qx_ny1::Matrix{T}
    vx_q::Matrix{T}
    vy_q::Matrix{T}
    bbar_x_q::Matrix{T}
    bbar_y_q::Matrix{T}
    dV_q::Matrix{T}
    dB_q::Matrix{T}
    dvx_q::Matrix{T}
    dvy_q::Matrix{T}
    dbbar_x_q::Matrix{T}
    dbbar_y_q::Matrix{T}
    ddV_q::Matrix{T}
    ddB_q::Matrix{T}
    q_tmp1::Matrix{T}
    q_tmp2::Matrix{T}
    sb_rhs64::Vector{Float64}
    sb_sol64::Vector{Float64}
end

function _InertialMHDWorkspace(
        ::Type{T}, nx0::Int, ny0::Int, nx1::Int, ny1::Int, qx::Int, qy::Int
) where {T}
    n1 = nx1 * ny0 + nx0 * ny1
    return _InertialMHDWorkspace{T}(
        Matrix{T}(undef, nx1, ny1),
        Matrix{T}(undef, nx1, ny1),
        Matrix{T}(undef, nx1, ny1),
        Matrix{T}(undef, nx1, ny1),
        Matrix{T}(undef, nx1, ny1),
        Matrix{T}(undef, nx1, ny0),
        Matrix{T}(undef, nx1, ny0),
        Matrix{T}(undef, nx0, ny1),
        Matrix{T}(undef, nx0, ny1),
        Matrix{T}(undef, nx1, ny0),
        Matrix{T}(undef, nx0, ny1),
        Matrix{T}(undef, qx, ny0),
        Matrix{T}(undef, qx, ny1),
        Matrix{T}(undef, qx, qy),
        Matrix{T}(undef, qx, qy),
        Matrix{T}(undef, qx, qy),
        Matrix{T}(undef, qx, qy),
        Matrix{T}(undef, qx, qy),
        Matrix{T}(undef, qx, qy),
        Matrix{T}(undef, qx, qy),
        Matrix{T}(undef, qx, qy),
        Matrix{T}(undef, qx, qy),
        Matrix{T}(undef, qx, qy),
        Matrix{T}(undef, qx, qy),
        Matrix{T}(undef, qx, qy),
        Matrix{T}(undef, qx, qy),
        Matrix{T}(undef, qx, qy),
        Vector{Float64}(undef, n1),
        Vector{Float64}(undef, n1)
    )
end

function _check_inertial_mhd_bc(V0::SimpleSplines.TensorProductBasis)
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
        "InertialMHD: unsupported boundary conditions ($bcx, $bcy); expected Periodic() on " *
        "both axes or homogeneous Dirichlet() on both axes"))
end

function _validate_inertial_nq(nq)
    nq === nothing && return nothing
    if nq isa Bool
        throw(ArgumentError(
            "InertialMHD: nq must be nothing, a positive Integer (not Bool), or a 2-tuple of positive Integers, got $(repr(nq))"))
    elseif nq isa Integer
        (nq >= 1 && nq <= typemax(Int)) || throw(ArgumentError(
            "InertialMHD: nq must be a positive Integer in 1:$(typemax(Int)), got $(repr(nq))"))
        return Int(nq)
    elseif nq isa Tuple
        length(nq) == 2 || throw(ArgumentError(
            "InertialMHD: nq tuple must have length 2, got length $(length(nq))"))
        a, b = nq
        if !(a isa Integer) || a isa Bool || a < 1 || a > typemax(Int) ||
           !(b isa Integer) || b isa Bool || b < 1 || b > typemax(Int)
            throw(ArgumentError(
                "InertialMHD: nq tuple entries must be positive Integers (not Bool), got $(repr(nq))"))
        end
        return (Int(a), Int(b))
    else
        throw(ArgumentError(
            "InertialMHD: nq must be nothing, a positive Integer, or a 2-tuple of positive Integers, got $(repr(nq))"))
    end
end

function _validate_inertial_de(de, ::Type{T}) where {T}
    if !(de isa Real) || de isa Bool || !isfinite(de) || de < 0
        throw(ArgumentError(
            "InertialMHD: de must be a finite Real >= 0 (not Bool), got $(repr(de))"))
    end
    de_T = convert(T, de)
    isfinite(de_T) || throw(ArgumentError(
        "InertialMHD: de overflows in $T for de = $(repr(de))"))
    if de > 0 && iszero(de_T)
        throw(ArgumentError(
            "InertialMHD: positive de underflows to zero in $T for de = $(repr(de))"))
    end
    de_T = iszero(de_T) ? zero(T) : de_T
    de2 = de_T * de_T
    isfinite(de2) || throw(ArgumentError(
        "InertialMHD: de^2 overflows in $T for de = $(repr(de))"))
    if de > 0 && iszero(de2)
        throw(ArgumentError(
            "InertialMHD: positive de^2 underflows to zero in $T for de = $(repr(de))"))
    end
    return de_T, de2
end

@doc raw"""
    InertialMHD(dr::SimpleSplines.DeRhamComplex{T}; de = zero(T))
    InertialMHD(V0::SimpleSplines.TensorProductBasis{T, 2}; de = zero(T), nq = nothing)

Structure-preserving 2D Inertial Incompressible Magnetohydrodynamics model in primitive
differential-form variables
``(V, \bar{B}, B, P) \in V^1_h \times V^1_h \times V^1_h \times V^0_h`` on a compatible 2D
B-spline de Rham complex `DeRhamComplex(V0; form = :curl)` with electron skin depth
``d_e \ge 0``.

Accepts periodic (`Periodic() × Periodic()`) and homogeneous Dirichlet
(`(Dirichlet(), Dirichlet()) × (Dirichlet(), Dirichlet())`) 0-form bases. On periodic
domains, `has_gauge(model) == true` appends one scalar Lagrange multiplier ``\lambda`` at
`u[end]` enforcing ``\int_\Omega P\,dx\,dy = 0``; on homogeneous Dirichlet domains,
`has_gauge(model) == false`.

The coupled weak semi-discrete DAE system ``\mathbb{M}_{\mathrm{sys}}\,\dot{u} = r(u)``
keeps ``\bar{B}`` and ``B`` coupled via the algebraic electron-inertia relation
``\mathbb{M}_1(\bar{B} - B) - d_e^2 C^\top \mathbb{M}_2 (C B) = 0`` (with zero nested
solves inside [`residual!`](@ref)) and evaluates all paired trilinear forms
``\langle \mathrm{d}V, V \wedge \alpha \rangle``,
``\langle \mathrm{d}B, \bar{B} \wedge \alpha \rangle``, and
``\langle V \wedge \bar{B}, \mathrm{d}\beta \rangle`` on the shared quadrature grid of `dr`,
conserving total energy ``\bar{E}``, cross helicity ``\bar{C}_{\mathrm{CH}}`` (for weakly
divergence-free ``\bar{B}``), weak ``\nabla \cdot \bar{B} = 0``, weak
``\nabla \cdot B = 0``, and periodic magnetic fluxes to solver tolerance under symplectic
time integrators ([`ImplicitMidpoint`](@ref), [`GaussLegendreRK`](@ref)). At ``d_e = 0``,
the dynamical equations and invariants reduce identically to [`IdealMHD`](@ref).

The preallocated workspace makes [`mass_apply!`](@ref), [`residual!`](@ref), and
[`jvp!`](@ref) allocation-free on matching `Vector{T}` buffers (and [`project_constraints!`](@ref)
allocation-free at ``d_e = 0``). One model instance belongs to one task.

```jldoctest
julia> V0 = BSplineBasis(UniformMesh(6, 0.0 .. 2π), 2, Periodic()) ⊗
            BSplineBasis(UniformMesh(6, 0.0 .. 2π), 2, Periodic());

julia> m = InertialMHD(V0; de = 0.2);

julia> (dynamical_fields(m), algebraic_fields(m), has_gauge(m))
((:vx, :vy, :bbar_x, :bbar_y), (:bx, :by, :p), true)
```
"""
struct InertialMHD{T, SB <: Union{Nothing, LinearAlgebra.Factorization{Float64}}} <:
       AbstractFieldModel
    complex::SimpleSplines.DeRhamComplex{T}
    space::MultiFieldSpace{T}
    layout::FieldLayout{7, 4, 3}
    de::T
    de2::T
    periodic::Bool
    gauge::Bool
    Dx::SparseArrays.SparseMatrixCSC{T, Int}
    DxT::SparseArrays.SparseMatrixCSC{T, Int}
    Dy::SparseArrays.SparseMatrixCSC{T, Int}
    DyT::SparseArrays.SparseMatrixCSC{T, Int}
    M_bx::SparseArrays.SparseMatrixCSC{T, Int}
    M_mx::SparseArrays.SparseMatrixCSC{T, Int}
    M_byT::SparseArrays.SparseMatrixCSC{T, Int}
    M_myT::SparseArrays.SparseMatrixCSC{T, Int}
    X0_b::SparseArrays.SparseMatrixCSC{T, Int}
    X0T_b::SparseArrays.SparseMatrixCSC{T, Int}
    X0_m::SparseArrays.SparseMatrixCSC{T, Int}
    X0T_m::SparseArrays.SparseMatrixCSC{T, Int}
    Y0_b::SparseArrays.SparseMatrixCSC{T, Int}
    Y0T_b::SparseArrays.SparseMatrixCSC{T, Int}
    Y0_m::SparseArrays.SparseMatrixCSC{T, Int}
    Y0T_m::SparseArrays.SparseMatrixCSC{T, Int}
    W::Matrix{T}
    iota0::Matrix{T}
    iota1x::Matrix{T}
    iota1y::Matrix{T}
    iota2::Matrix{T}
    area::T
    area2::T
    M1x_op::SimpleSplines.KroneckerMass{T, 2}
    M1y_op::SimpleSplines.KroneckerMass{T, 2}
    M2_op::SimpleSplines.KroneckerMass{T, 2}
    e2_const::Matrix{T}
    e1x_const::Matrix{T}
    e1y_const::Matrix{T}
    poisson_solver::PoissonSolvers.PoissonSolverSpline{T, 2}
    Vx_eig::Matrix{T}
    Vy_eig::Matrix{T}
    lam_x::Vector{T}
    lam_y::Vector{T}
    S_B::Union{Nothing, SparseArrays.SparseMatrixCSC{Float64, Int}}
    S_B_chol::SB
    work::_InertialMHDWorkspace{T}
end

function InertialMHD(
        dr::SimpleSplines.DeRhamComplex{T};
        de = zero(T)
) where {T}
    dr.form === :curl || throw(ArgumentError(
        "InertialMHD: DeRhamComplex must have form === :curl, got $(repr(dr.form))"))
    periodic = _check_inertial_mhd_bc(dr.V0)
    de_T, de2 = _validate_inertial_de(de, T)
    gauge = periodic

    qx0, qy0 = SimpleSplines.quadratures(dr.Q0)
    qxm, qyb = SimpleSplines.quadratures(dr.Q1[1])
    qxb, qym = SimpleSplines.quadratures(dr.Q1[2])

    bx_basis, by_basis = SimpleSplines.bases(dr.V0)
    ncx = SimpleSplines.ncells(SimpleSplines.mesh(bx_basis))
    ncy = SimpleSplines.ncells(SimpleSplines.mesh(by_basis))
    nqx = length(SimpleSplines.quadrature_nodes(qx0)) ÷ ncx
    nqy = length(SimpleSplines.quadrature_nodes(qy0)) ÷ ncy
    nqs = (nqx, nqy)

    fs_v1x = FieldSpace(dr.V1[1]; nq = nqs, dmax = 1)
    fs_v1y = FieldSpace(dr.V1[2]; nq = nqs, dmax = 1)
    fs_v0 = FieldSpace(dr.V0; nq = nqs, dmax = 1)
    mfs = MultiFieldSpace(
        (; vx = fs_v1x, vy = fs_v1y, bbar_x = fs_v1x, bbar_y = fs_v1y),
        (; bx = fs_v1x, by = fs_v1y, p = fs_v0)
    )
    lay = FieldLayout(mfs)

    Dx = dr.Dx
    DxT = SparseArrays.SparseMatrixCSC{T, Int}(transpose(Dx))
    Dy = dr.Dy
    DyT = SparseArrays.SparseMatrixCSC{T, Int}(transpose(Dy))

    M_bx = SparseArrays.SparseMatrixCSC{T, Int}(SimpleSplines.mass_matrix(qxb))
    M_mx = SparseArrays.SparseMatrixCSC{T, Int}(SimpleSplines.mass_matrix(qxm))
    M_byT = SparseArrays.SparseMatrixCSC{T, Int}(transpose(SimpleSplines.mass_matrix(qyb)))
    M_myT = SparseArrays.SparseMatrixCSC{T, Int}(transpose(SimpleSplines.mass_matrix(qym)))

    X0_b = SparseArrays.SparseMatrixCSC{T, Int}(SimpleSplines.basis_values(qxb, 0))
    X0T_b = SparseArrays.SparseMatrixCSC{T, Int}(transpose(X0_b))
    X0_m = SparseArrays.SparseMatrixCSC{T, Int}(SimpleSplines.basis_values(qxm, 0))
    X0T_m = SparseArrays.SparseMatrixCSC{T, Int}(transpose(X0_m))
    Y0_b = SparseArrays.SparseMatrixCSC{T, Int}(SimpleSplines.basis_values(qyb, 0))
    Y0T_b = SparseArrays.SparseMatrixCSC{T, Int}(transpose(Y0_b))
    Y0_m = SparseArrays.SparseMatrixCSC{T, Int}(SimpleSplines.basis_values(qym, 0))
    Y0T_m = SparseArrays.SparseMatrixCSC{T, Int}(transpose(Y0_m))

    wx = SimpleSplines.quadrature_weights(qx0)
    wy = SimpleSplines.quadrature_weights(qy0)
    W = Matrix{T}(wx * transpose(wy))

    ix0 = SimpleSplines.basis_integrals(qx0)
    iy0 = SimpleSplines.basis_integrals(qy0)
    ixm = SimpleSplines.basis_integrals(qxm)
    iym = SimpleSplines.basis_integrals(qym)
    iota0 = Matrix{T}(ix0 * transpose(iy0))
    iota1x = Matrix{T}(ixm * transpose(iy0))
    iota1y = Matrix{T}(ix0 * transpose(iym))
    iota2 = Matrix{T}(ixm * transpose(iym))
    area = sum(iota0)

    M1x_op = SimpleSplines.mass_operator(dr.Q1[1])
    M1y_op = SimpleSplines.mass_operator(dr.Q1[2])
    M2_op = SimpleSplines.mass_operator(dr.Q2)
    e2_const = Matrix{T}(M2_op \ iota2)
    area2 = convert(T, LinearAlgebra.dot(iota2, e2_const))
    e1x_const = periodic ? Matrix{T}(M1x_op \ iota1x) : Matrix{T}(undef, 0, 0)
    e1y_const = periodic ? Matrix{T}(M1y_op \ iota1y) : Matrix{T}(undef, 0, 0)

    poisson_solver = PoissonSolvers.PoissonSolverSpline(dr.V0)

    # 1D eigendecompositions of Lx = Dx * Dx' and Ly = Dy * Dy' for exact least-squares
    # weak generalized potential reconstruction C' * M2 * a_hat = M1 * (B_bar - B_bar_mean).
    Lx64 = LinearAlgebra.Symmetric(Matrix{Float64}(Dx * transpose(Dx)))
    Ly64 = LinearAlgebra.Symmetric(Matrix{Float64}(Dy * transpose(Dy)))
    ex = LinearAlgebra.eigen(Lx64)
    ey = LinearAlgebra.eigen(Ly64)
    Vx_eig = Matrix{T}(ex.vectors)
    Vy_eig = Matrix{T}(ey.vectors)
    lam_x = Vector{T}(ex.values)
    lam_y = Vector{T}(ey.values)
    lam_x[1] = zero(T)
    lam_y[1] = zero(T)

    # Pre-factor SPD curl-curl electron-inertia operator S_B = M1 + de^2 * C' * M2 * C in Float64
    # via CHOLMOD when de > 0 (serves both Float64 and Float32 on uniform and graded meshes).
    S_B, S_B_chol = if iszero(de2)
        nothing, nothing
    else
        M1x_sp = SparseArrays.SparseMatrixCSC{Float64, Int}(
            SimpleSplines.mixed_matrix(dr.Q1[1]))
        M1y_sp = SparseArrays.SparseMatrixCSC{Float64, Int}(
            SimpleSplines.mixed_matrix(dr.Q1[2]))
        M2_sp = SparseArrays.SparseMatrixCSC{Float64, Int}(
            SimpleSplines.mixed_matrix(dr.Q2))
        M1_sp = SparseArrays.blockdiag(M1x_sp, M1y_sp)
        C_sp = SparseArrays.SparseMatrixCSC{Float64, Int}(dr.C)
        de64 = Float64(de_T)
        sb64 = M1_sp + (de64 * de64) * (transpose(C_sp) * M2_sp * C_sp)
        all(isfinite, SparseArrays.nonzeros(sb64)) || throw(ArgumentError(
            "InertialMHD: electron-inertia operator S_B overflows for de = $(repr(de))"))
        F = LinearAlgebra.cholesky(LinearAlgebra.Symmetric(sb64); check = false)
        LinearAlgebra.issuccess(F) || throw(ArgumentError(
            "InertialMHD: electron-inertia operator S_B is not positive definite for de = $(repr(de))"))
        sb64, F
    end

    nx0, ny0 = size(dr.V0)
    nx1, ny1 = size(dr.V2)
    qx, qy = size(W)
    work = _InertialMHDWorkspace(T, nx0, ny0, nx1, ny1, qx, qy)

    return InertialMHD{T, typeof(S_B_chol)}(
        dr, mfs, lay, de_T, de2, periodic, gauge,
        Dx, DxT, Dy, DyT,
        M_bx, M_mx, M_byT, M_myT,
        X0_b, X0T_b, X0_m, X0T_m,
        Y0_b, Y0T_b, Y0_m, Y0T_m,
        W, iota0, iota1x, iota1y, iota2, area, area2,
        M1x_op, M1y_op, M2_op,
        e2_const, e1x_const, e1y_const,
        poisson_solver,
        Vx_eig, Vy_eig, lam_x, lam_y,
        S_B, S_B_chol,
        work
    )
end

function InertialMHD(
        V0::SimpleSplines.TensorProductBasis{T, 2};
        de = zero(T),
        nq = nothing
) where {T}
    _check_inertial_mhd_bc(V0)
    _validate_inertial_de(de, T)
    nqs = _validate_inertial_nq(nq)
    dr = SimpleSplines.DeRhamComplex(V0; form = :curl, nq = nqs, dmax = 1)
    return InertialMHD(dr; de = de)
end

Base.eltype(::InertialMHD{T}) where {T} = T
Base.eltype(::Type{<:InertialMHD{T}}) where {T} = T
field_space(model::InertialMHD) = model.space
layout(model::InertialMHD) = model.layout
has_gauge(model::InertialMHD) = model.gauge

# ---------------------------------------------------------------------------
# Internal vector guard and workspace helpers for InertialMHD
# ---------------------------------------------------------------------------

@inline function _check_inertial_unary(
        fn::String, out_name::String, out::AbstractVector,
        model::InertialMHD{T}, u::AbstractVector
) where {T}
    n = state_length(model)
    _check_vec(fn, out_name, out, n)
    _check_vec(fn, "u", u, n)
    _arrays_alias(out, u) && _throw_rmhd_alias(fn, "u")
    R = promote_type(T, eltype(u))
    promote_type(eltype(out), R) === eltype(out) || _throw_rmhd_narrow(fn, eltype(out), R)
    return R
end

@inline function _check_inertial_jvp(
        Jv::AbstractVector, model::InertialMHD{T}, u::AbstractVector, v::AbstractVector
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

@inline function _inertial_workspace(model::InertialMHD{T}, ::Type{R}) where {T, R}
    if R === T
        return model.work
    else
        nx0, ny0 = size(model.complex.V0)
        nx1, ny1 = size(model.complex.V2)
        qx, qy = size(model.W)
        return _InertialMHDWorkspace(R, nx0, ny0, nx1, ny1, qx, qy)
    end
end

@inline function _solve_sb_chol!(
        bx::AbstractMatrix{T},
        by::AbstractMatrix{T},
        chol::LinearAlgebra.Factorization{Float64},
        rhs_x::AbstractMatrix{T},
        rhs_y::AbstractMatrix{T},
        rhs64::Vector{Float64},
        sol64::Vector{Float64}
) where {T}
    n1x = length(rhs_x)
    @inbounds for i in 1:n1x
        rhs64[i] = Float64(rhs_x[i])
    end
    n1y = length(rhs_y)
    @inbounds for i in 1:n1y
        rhs64[n1x + i] = Float64(rhs_y[i])
    end
    LinearAlgebra.ldiv!(sol64, chol, rhs64)
    @inbounds for i in 1:n1x
        bx[i] = convert(T, sol64[i])
    end
    @inbounds for i in 1:n1y
        by[i] = convert(T, sol64[n1x + i])
    end
    return nothing
end

# ---------------------------------------------------------------------------
# mass_apply!
# ---------------------------------------------------------------------------

function mass_apply!(
        out::AbstractVector, model::InertialMHD{T}, u::AbstractVector
) where {T}
    R = _check_inertial_unary("mass_apply!", "out", out, model, u)
    n = state_length(model)
    lay = model.layout
    nf = length(lay)

    uf = view(u, 1:nf)
    of = view(out, 1:nf)
    vx = field_view(uf, lay, :vx)
    vy = field_view(uf, lay, :vy)
    bbar_x = field_view(uf, lay, :bbar_x)
    bbar_y = field_view(uf, lay, :bbar_y)

    out_vx = field_view(of, lay, :vx)
    out_vy = field_view(of, lay, :vy)
    out_bbar_x = field_view(of, lay, :bbar_x)
    out_bbar_y = field_view(of, lay, :bbar_y)
    out_bx = field_view(of, lay, :bx)
    out_by = field_view(of, lay, :by)
    out_p = field_view(of, lay, :p)

    w = _inertial_workspace(model, R)
    _apply_mass!(out_vx, w.gpx, model.M_mx, model.M_byT, vx)
    _apply_mass!(out_vy, w.gpy, model.M_bx, model.M_myT, vy)
    _apply_mass!(out_bbar_x, w.gpx, model.M_mx, model.M_byT, bbar_x)
    _apply_mass!(out_bbar_y, w.gpy, model.M_bx, model.M_myT, bbar_y)

    z = zero(eltype(out))
    fill!(out_bx, z)
    fill!(out_by, z)
    fill!(out_p, z)
    if model.gauge
        @inbounds out[n] = z
    end
    return out
end

@inline function _eval_inertial_quad!(
        vx_q::AbstractMatrix, vy_q::AbstractMatrix,
        bbar_x_q::AbstractMatrix, bbar_y_q::AbstractMatrix,
        dV_q::AbstractMatrix, dB_q::AbstractMatrix,
        model::InertialMHD, w::_InertialMHDWorkspace,
        vx::AbstractMatrix, vy::AbstractMatrix,
        bbar_x::AbstractMatrix, bbar_y::AbstractMatrix,
        bx::AbstractMatrix, by::AbstractMatrix,
        ::Type{R}
) where {R}
    # Discrete exterior derivatives dV = C * V and dB = C * B in V2
    LinearAlgebra.mul!(w.dV, model.Dx, vy)
    LinearAlgebra.mul!(w.dV, vx, model.DyT, -one(R), one(R))
    LinearAlgebra.mul!(w.dB, model.Dx, by)
    LinearAlgebra.mul!(w.dB, bx, model.DyT, -one(R), one(R))

    # Evaluate V, B_bar, dV, dB on shared quadrature grid (Qx, Qy)
    LinearAlgebra.mul!(w.tmp_qx_ny0, model.X0T_m, vx)
    LinearAlgebra.mul!(vx_q, w.tmp_qx_ny0, model.Y0_b)
    LinearAlgebra.mul!(w.tmp_qx_ny1, model.X0T_b, vy)
    LinearAlgebra.mul!(vy_q, w.tmp_qx_ny1, model.Y0_m)

    LinearAlgebra.mul!(w.tmp_qx_ny0, model.X0T_m, bbar_x)
    LinearAlgebra.mul!(bbar_x_q, w.tmp_qx_ny0, model.Y0_b)
    LinearAlgebra.mul!(w.tmp_qx_ny1, model.X0T_b, bbar_y)
    LinearAlgebra.mul!(bbar_y_q, w.tmp_qx_ny1, model.Y0_m)

    LinearAlgebra.mul!(w.tmp_qx_ny1, model.X0T_m, w.dV)
    LinearAlgebra.mul!(dV_q, w.tmp_qx_ny1, model.Y0_m)
    LinearAlgebra.mul!(w.tmp_qx_ny1, model.X0T_m, w.dB)
    LinearAlgebra.mul!(dB_q, w.tmp_qx_ny1, model.Y0_m)
    return nothing
end

@inline function _weak_div!(
        out::AbstractMatrix,
        model::InertialMHD,
        w::_InertialMHDWorkspace,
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

function _weak_div(model::InertialMHD, ux::AbstractMatrix, uy::AbstractMatrix)
    mux = model.M_mx * ux * model.M_byT
    muy = model.M_bx * uy * model.M_myT
    return model.DxT * mux + muy * model.Dy, mux, muy
end

# ---------------------------------------------------------------------------
# residual!
# ---------------------------------------------------------------------------

function residual!(
        r::AbstractVector, model::InertialMHD{T}, u::AbstractVector
) where {T}
    R = _check_inertial_unary("residual!", "r", r, model, u)
    n = state_length(model)
    lay = model.layout
    nf = length(lay)

    uf = view(u, 1:nf)
    rf = view(r, 1:nf)
    vx = field_view(uf, lay, :vx)
    vy = field_view(uf, lay, :vy)
    bbar_x = field_view(uf, lay, :bbar_x)
    bbar_y = field_view(uf, lay, :bbar_y)
    bx = field_view(uf, lay, :bx)
    by = field_view(uf, lay, :by)
    p = field_view(uf, lay, :p)

    r_vx = field_view(rf, lay, :vx)
    r_vy = field_view(rf, lay, :vy)
    r_bbar_x = field_view(rf, lay, :bbar_x)
    r_bbar_y = field_view(rf, lay, :bbar_y)
    r_bx = field_view(rf, lay, :bx)
    r_by = field_view(rf, lay, :by)
    r_p = field_view(rf, lay, :p)

    w = _inertial_workspace(model, R)
    W = model.W

    _eval_inertial_quad!(
        w.vx_q, w.vy_q, w.bbar_x_q, w.bbar_y_q, w.dV_q, w.dB_q,
        model, w, vx, vy, bbar_x, bbar_y, bx, by, R
    )

    # Momentum: r_Vx = <dV*Vy - dB*Bbar_y, alpha_x> - M1x*(Dx*P)
    #           r_Vy = <-dV*Vx + dB*Bbar_x, alpha_y> - M1y*(P*Dy')
    @. w.q_tmp1 = W * (w.dV_q * w.vy_q - w.dB_q * w.bbar_y_q)
    LinearAlgebra.mul!(w.tmp_qx_ny0, w.q_tmp1, model.Y0T_b)
    LinearAlgebra.mul!(r_vx, model.X0_m, w.tmp_qx_ny0)
    LinearAlgebra.mul!(w.gpx, model.Dx, p)
    LinearAlgebra.mul!(w.mvx, model.M_mx, w.gpx)
    LinearAlgebra.mul!(r_vx, w.mvx, model.M_byT, -one(R), one(R))

    @. w.q_tmp2 = W * (-w.dV_q * w.vx_q + w.dB_q * w.bbar_x_q)
    LinearAlgebra.mul!(w.tmp_qx_ny1, w.q_tmp2, model.Y0T_m)
    LinearAlgebra.mul!(r_vy, model.X0_b, w.tmp_qx_ny1)
    LinearAlgebra.mul!(w.gpy, p, model.DyT)
    LinearAlgebra.mul!(w.mvy, model.M_bx, w.gpy)
    LinearAlgebra.mul!(r_vy, w.mvy, model.M_myT, -one(R), one(R))

    # Induction: r_Bbar = C' * f2(V ^ B_bar)
    @. w.q_tmp1 = W * (w.vx_q * w.bbar_y_q - w.vy_q * w.bbar_x_q)
    LinearAlgebra.mul!(w.tmp_qx_ny1, w.q_tmp1, model.Y0T_m)
    LinearAlgebra.mul!(w.f2, model.X0_m, w.tmp_qx_ny1)
    LinearAlgebra.mul!(r_bbar_x, w.f2, model.Dy, -one(R), zero(R))
    LinearAlgebra.mul!(r_bbar_y, model.DxT, w.f2)

    # Electron-inertia algebraic relation: r_B = M1 * (B_bar - B) - de^2 * C' * M2 * (C * B)
    _apply_inertia_residual!(r_bx, r_by, model, w, bbar_x, bbar_y, bx, by, R)

    # Weak divergence: r_P = G' * (M1 * V) + lambda * iota0
    _weak_div!(r_p, model, w, vx, vy, R)

    if model.gauge
        λ = @inbounds u[n]
        @. r_p = r_p + λ * model.iota0
        @inbounds r[n] = LinearAlgebra.dot(model.iota0, p)
    end
    return r
end

# Evaluate M1 * (B_bar - B) - de^2 * C' * M2 * (C * B) into (out_bx, out_by),
# reusing w.dB = C * B populated by _eval_inertial_quad!.
@inline function _apply_inertia_residual!(
        out_bx, out_by, model::InertialMHD, w::_InertialMHDWorkspace,
        bbar_x, bbar_y, bx, by, ::Type{R}
) where {R}
    @. w.diff_bx = bbar_x - bx
    @. w.diff_by = bbar_y - by
    _apply_mass!(out_bx, w.gpx, model.M_mx, model.M_byT, w.diff_bx)
    _apply_mass!(out_by, w.gpy, model.M_bx, model.M_myT, w.diff_by)
    if !iszero(model.de2)
        de2_R = convert(R, model.de2)
        _apply_mass!(w.m2_dB, w.m2_tmp, model.M_mx, model.M_myT, w.dB)
        LinearAlgebra.mul!(out_bx, w.m2_dB, model.Dy, de2_R, one(R))
        LinearAlgebra.mul!(out_by, model.DxT, w.m2_dB, -de2_R, one(R))
    end
    return nothing
end

# ---------------------------------------------------------------------------
# jvp!
# ---------------------------------------------------------------------------

function jvp!(
        Jv::AbstractVector,
        model::InertialMHD{T},
        u::AbstractVector,
        v::AbstractVector
) where {T}
    R = _check_inertial_jvp(Jv, model, u, v)
    n = state_length(model)
    lay = model.layout
    nf = length(lay)

    uf = view(u, 1:nf)
    vf = view(v, 1:nf)
    jf = view(Jv, 1:nf)

    vx = field_view(uf, lay, :vx)
    vy = field_view(uf, lay, :vy)
    bbar_x = field_view(uf, lay, :bbar_x)
    bbar_y = field_view(uf, lay, :bbar_y)
    bx = field_view(uf, lay, :bx)
    by = field_view(uf, lay, :by)

    dvx = field_view(vf, lay, :vx)
    dvy = field_view(vf, lay, :vy)
    dbbar_x = field_view(vf, lay, :bbar_x)
    dbbar_y = field_view(vf, lay, :bbar_y)
    dbx = field_view(vf, lay, :bx)
    dby = field_view(vf, lay, :by)
    dp = field_view(vf, lay, :p)

    j_vx = field_view(jf, lay, :vx)
    j_vy = field_view(jf, lay, :vy)
    j_bbar_x = field_view(jf, lay, :bbar_x)
    j_bbar_y = field_view(jf, lay, :bbar_y)
    j_bx = field_view(jf, lay, :bx)
    j_by = field_view(jf, lay, :by)
    j_p = field_view(jf, lay, :p)

    w = _inertial_workspace(model, R)
    W = model.W

    # Primal and perturbed 2-forms and shared quadrature evaluations (leaves w.dB = ddB)
    _eval_inertial_quad!(
        w.vx_q, w.vy_q, w.bbar_x_q, w.bbar_y_q, w.dV_q, w.dB_q,
        model, w, vx, vy, bbar_x, bbar_y, bx, by, R
    )
    _eval_inertial_quad!(
        w.dvx_q, w.dvy_q, w.dbbar_x_q, w.dbbar_y_q, w.ddV_q, w.ddB_q,
        model, w, dvx, dvy, dbbar_x, dbbar_y, dbx, dby, R
    )

    # Linearized momentum
    @. w.q_tmp1 = W * (w.ddV_q * w.vy_q + w.dV_q * w.dvy_q -
                   w.ddB_q * w.bbar_y_q - w.dB_q * w.dbbar_y_q)
    LinearAlgebra.mul!(w.tmp_qx_ny0, w.q_tmp1, model.Y0T_b)
    LinearAlgebra.mul!(j_vx, model.X0_m, w.tmp_qx_ny0)
    LinearAlgebra.mul!(w.gpx, model.Dx, dp)
    LinearAlgebra.mul!(w.mvx, model.M_mx, w.gpx)
    LinearAlgebra.mul!(j_vx, w.mvx, model.M_byT, -one(R), one(R))

    @. w.q_tmp2 = W * (-w.ddV_q * w.vx_q - w.dV_q * w.dvx_q +
                   w.ddB_q * w.bbar_x_q + w.dB_q * w.dbbar_x_q)
    LinearAlgebra.mul!(w.tmp_qx_ny1, w.q_tmp2, model.Y0T_m)
    LinearAlgebra.mul!(j_vy, model.X0_b, w.tmp_qx_ny1)
    LinearAlgebra.mul!(w.gpy, dp, model.DyT)
    LinearAlgebra.mul!(w.mvy, model.M_bx, w.gpy)
    LinearAlgebra.mul!(j_vy, w.mvy, model.M_myT, -one(R), one(R))

    # Linearized induction
    @. w.q_tmp1 = W * (w.dvx_q * w.bbar_y_q + w.vx_q * w.dbbar_y_q -
                   w.dvy_q * w.bbar_x_q - w.vy_q * w.dbbar_x_q)
    LinearAlgebra.mul!(w.tmp_qx_ny1, w.q_tmp1, model.Y0T_m)
    LinearAlgebra.mul!(w.f2, model.X0_m, w.tmp_qx_ny1)
    LinearAlgebra.mul!(j_bbar_x, w.f2, model.Dy, -one(R), zero(R))
    LinearAlgebra.mul!(j_bbar_y, model.DxT, w.f2)

    # Linearized electron-inertia algebraic relation (w.dB currently holds ddB = C * dB)
    _apply_inertia_residual!(j_bx, j_by, model, w, dbbar_x, dbbar_y, dbx, dby, R)

    # Linearized weak divergence and gauge
    _weak_div!(j_p, model, w, dvx, dvy, R)

    if model.gauge
        δλ = @inbounds v[n]
        @. j_p = j_p + δλ * model.iota0
        @inbounds Jv[n] = LinearAlgebra.dot(model.iota0, dp)
    end
    return Jv
end

# ---------------------------------------------------------------------------
# project_constraints!
# ---------------------------------------------------------------------------

function project_constraints!(
        u::AbstractVector, model::InertialMHD{T}
) where {T}
    n = state_length(model)
    _check_vec("project_constraints!", "u", u, n)
    eltype(u) === T || _throw_rmhd_state_eltype("project_constraints!", eltype(u), T)

    lay = model.layout
    uf = view(u, 1:length(lay))
    bbar_x = field_view(uf, lay, :bbar_x)
    bbar_y = field_view(uf, lay, :bbar_y)
    bx = field_view(uf, lay, :bx)
    by = field_view(uf, lay, :by)

    chol = model.S_B_chol
    if chol === nothing
        copyto!(bx, bbar_x)
        copyto!(by, bbar_y)
    else
        w = model.work
        _apply_mass!(w.mvx, w.gpx, model.M_mx, model.M_byT, bbar_x)
        _apply_mass!(w.mvy, w.gpy, model.M_bx, model.M_myT, bbar_y)
        _solve_sb_chol!(bx, by, chol, w.mvx, w.mvy, w.sb_rhs64, w.sb_sol64)
    end

    if model.gauge
        p = field_view(uf, lay, :p)
        p_mean = convert(T, LinearAlgebra.dot(model.iota0, p)) / model.area
        @. p = p - p_mean
        @inbounds u[n] = zero(T)
    end
    return u
end

# ---------------------------------------------------------------------------
# Weak generalized magnetic potential reconstruction and invariants
# ---------------------------------------------------------------------------

@doc raw"""
    reconstruct_potential(model::InertialMHD{T}, u::AbstractVector) -> Matrix{T}

Reconstruct the zero-mean generalized magnetic potential coefficient matrix
``\tilde{\bar{A}} \in V^2_h`` solving the weak curl relation

```math
C^\top \mathbb{M}_2 \tilde{\bar{A}} = \mathbb{M}_1 (\bar{B} - \bar{B}_{\mathrm{mean}}),
```

where ``\bar{B}_{\mathrm{mean}}`` is the constant harmonic mean of ``\bar{B}`` on periodic
domains and zero on homogeneous Dirichlet domains. Input `u` must have length
`state_length(model)`, 1-based indexing, and real element type representable in `T` without
narrowing.
"""
function reconstruct_potential(model::InertialMHD{T}, u::AbstractVector) where {T}
    _check_vec("reconstruct_potential", "u", u, state_length(model))
    _check_precision_input("reconstruct_potential", "u", u, T)

    lay = model.layout
    uf = view(u, 1:length(lay))
    bbar_x = field_view(uf, lay, :bbar_x)
    bbar_y = field_view(uf, lay, :bbar_y)

    rx = Matrix{T}(undef, size(bbar_x))
    ry = Matrix{T}(undef, size(bbar_y))
    tx = Matrix{T}(undef, size(bbar_x))
    ty = Matrix{T}(undef, size(bbar_y))
    _apply_mass!(rx, tx, model.M_mx, model.M_byT, bbar_x)
    _apply_mass!(ry, ty, model.M_bx, model.M_myT, bbar_y)

    if model.periodic
        bx_mean = convert(T, LinearAlgebra.dot(model.iota1x, bbar_x)) / model.area
        by_mean = convert(T, LinearAlgebra.dot(model.iota1y, bbar_y)) / model.area
        @. rx = rx - bx_mean * model.iota1x
        @. ry = ry - by_mean * model.iota1y
    end

    Cr = model.Dx * ry - rx * model.DyT
    Zhat = transpose(model.Vx_eig) * Cr * model.Vy_eig
    @inbounds for j in axes(Zhat, 2), i in axes(Zhat, 1)

        if i == 1 && j == 1
            Zhat[i, j] = zero(T)
        else
            Zhat[i, j] /= (model.lam_x[i] + model.lam_y[j])
        end
    end
    Z = model.Vx_eig * Zhat * transpose(model.Vy_eig)
    a_hat = Matrix{T}(model.M2_op \ Z)

    a_mean = convert(T, LinearAlgebra.dot(model.iota2, a_hat)) / model.area2
    @. a_hat = a_hat - a_mean * model.e2_const
    return a_hat
end

@doc raw"""
    invariants(model::InertialMHD{T}, u::AbstractVector)

Extends `GeometricBase.invariants` for [`InertialMHD`](@ref), returning the `NamedTuple`
`(; energy, kinetic_energy, magnetic_energy, inertial_energy, cross_helicity, div_v_norm,
div_bbar_norm, div_b_norm, magnetic_flux_x, magnetic_flux_y, magnetic_potential_l2)` with
every entry of type `T`:

- `kinetic_energy` = ``\frac{1}{2} V^\top \mathbb{M}_1 V``,
- `magnetic_energy` = ``\frac{1}{2} B^\top \mathbb{M}_1 B``,
- `inertial_energy` = ``\frac{d_e^2}{2} (C B)^\top \mathbb{M}_2 (C B)``,
- `energy` = ``\frac{1}{2} V^\top \mathbb{M}_1 V + \frac{1}{2} B^\top \mathbb{M}_1 \bar{B}``,
- `cross_helicity` = ``V^\top \mathbb{M}_1 \bar{B}``,
- `div_v_norm` = ``\|G^\top \mathbb{M}_1 V\|_\infty``,
- `div_bbar_norm` = ``\|G^\top \mathbb{M}_1 \bar{B}\|_\infty``,
- `div_b_norm` = ``\|G^\top \mathbb{M}_1 B\|_\infty``,
- `magnetic_flux_x` = ``\iota_{1x}^\top \bar{B}^x``,
  `magnetic_flux_y` = ``\iota_{1y}^\top \bar{B}^y``,
- `magnetic_potential_l2` = ``\frac{1}{2} \tilde{\bar{A}}^\top \mathbb{M}_2 \tilde{\bar{A}}``
  from [`reconstruct_potential`](@ref).
"""
function invariants(model::InertialMHD{T}, u::AbstractVector) where {T}
    _check_vec("invariants", "u", u, state_length(model))
    _check_precision_input("invariants", "u", u, T)

    lay = model.layout
    uf = view(u, 1:length(lay))
    vx = field_view(uf, lay, :vx)
    vy = field_view(uf, lay, :vy)
    bbar_x = field_view(uf, lay, :bbar_x)
    bbar_y = field_view(uf, lay, :bbar_y)
    bx = field_view(uf, lay, :bx)
    by = field_view(uf, lay, :by)

    w = model.work
    half = inv(convert(T, 2))

    # M1 * V
    _apply_mass!(w.mvx, w.gpx, model.M_mx, model.M_byT, vx)
    _apply_mass!(w.mvy, w.gpy, model.M_bx, model.M_myT, vy)
    kinetic_energy = convert(
        T, half * (LinearAlgebra.dot(vx, w.mvx) + LinearAlgebra.dot(vy, w.mvy))
    )
    cross_helicity = convert(
        T, LinearAlgebra.dot(bbar_x, w.mvx) + LinearAlgebra.dot(bbar_y, w.mvy)
    )
    div_v = model.DxT * w.mvx + w.mvy * model.Dy
    div_v_norm = convert(T, LinearAlgebra.norm(div_v, Inf))

    # M1 * B_bar
    _apply_mass!(w.mvx, w.gpx, model.M_mx, model.M_byT, bbar_x)
    _apply_mass!(w.mvy, w.gpy, model.M_bx, model.M_myT, bbar_y)
    energy = convert(
        T,
        kinetic_energy +
        half * (LinearAlgebra.dot(bx, w.mvx) + LinearAlgebra.dot(by, w.mvy))
    )
    div_bbar = model.DxT * w.mvx + w.mvy * model.Dy
    div_bbar_norm = convert(T, LinearAlgebra.norm(div_bbar, Inf))

    # M1 * B
    _apply_mass!(w.mvx, w.gpx, model.M_mx, model.M_byT, bx)
    _apply_mass!(w.mvy, w.gpy, model.M_bx, model.M_myT, by)
    magnetic_energy = convert(
        T, half * (LinearAlgebra.dot(bx, w.mvx) + LinearAlgebra.dot(by, w.mvy))
    )
    div_b = model.DxT * w.mvx + w.mvy * model.Dy
    div_b_norm = convert(T, LinearAlgebra.norm(div_b, Inf))

    # Inertial magnetic energy: (de^2 / 2) * dot(C * B, M2 * (C * B))
    inertial_energy = if iszero(model.de2)
        zero(T)
    else
        LinearAlgebra.mul!(w.dB, model.Dx, by)
        LinearAlgebra.mul!(w.dB, bx, model.DyT, -one(T), one(T))
        _apply_mass!(w.m2_dB, w.m2_tmp, model.M_mx, model.M_myT, w.dB)
        convert(T, half * model.de2 * LinearAlgebra.dot(w.dB, w.m2_dB))
    end

    magnetic_flux_x = convert(T, LinearAlgebra.dot(model.iota1x, bbar_x))
    magnetic_flux_y = convert(T, LinearAlgebra.dot(model.iota1y, bbar_y))

    a_hat = reconstruct_potential(model, u)
    ma_tmp = model.M_mx * a_hat
    ma = ma_tmp * model.M_myT
    magnetic_potential_l2 = convert(T, half * LinearAlgebra.dot(a_hat, ma))

    return (;
        energy,
        kinetic_energy,
        magnetic_energy,
        inertial_energy,
        cross_helicity,
        div_v_norm,
        div_bbar_norm,
        div_b_norm,
        magnetic_flux_x,
        magnetic_flux_y,
        magnetic_potential_l2
    )
end

# ---------------------------------------------------------------------------
# Structure-verification hooks for InertialMHD
# ---------------------------------------------------------------------------

@inline function _check_sym_err(A, atol, rtol)
    TA = eltype(A)
    nA = convert(TA, LinearAlgebra.norm(A))
    d = convert(TA, LinearAlgebra.norm(A - transpose(A)))
    rel = iszero(nA) ? d : d / nA
    return _check_tol(d, nA, convert(TA, atol), convert(TA, rtol)), rel
end

function _verify_elliptic(
        model::InertialMHD{T}, u::Vector{T}, atol::T, rtol::T
) where {T}
    all_ok = true
    max_rel = zero(T)

    # Symmetry of 1D mass factors and SPD electron-inertia operator S_B
    for A in (model.M_bx, model.M_mx, model.M_byT, model.M_myT)
        ok_A, rel_A = _check_sym_err(A, atol, rtol)
        all_ok &= ok_A
        max_rel = max(max_rel, rel_A)
    end
    if model.S_B !== nothing
        ok_S, rel_S = _check_sym_err(model.S_B, atol, rtol)
        all_ok &= ok_S
        max_rel = max(max_rel, convert(T, rel_S))
    end

    # Complex exactness C * G == 0
    cg_err = convert(T, LinearAlgebra.norm(model.complex.C * model.complex.G))
    all_ok &= _check_tol(cg_err, one(T), atol, rtol)
    max_rel = max(max_rel, cg_err)

    û, mult = _normalize_state(u)
    iszero(mult) && return all_ok, convert(T, max_rel)

    lay = model.layout
    uf = view(û, 1:length(lay))
    vx = field_view(uf, lay, :vx)
    vy = field_view(uf, lay, :vy)
    bbar_x = field_view(uf, lay, :bbar_x)
    bbar_y = field_view(uf, lay, :bbar_y)
    bx = field_view(uf, lay, :bx)
    by = field_view(uf, lay, :by)
    p = field_view(uf, lay, :p)

    # Weak divergence of V: G' * M1 * V == 0
    div_v, mvx, mvy = _weak_div(model, vx, vy)
    dv_num = convert(T, LinearAlgebra.norm(div_v))
    dv_den = convert(
        T,
        LinearAlgebra.norm(model.DxT) * LinearAlgebra.norm(mvx) +
        LinearAlgebra.norm(mvy) * LinearAlgebra.norm(model.Dy)
    )
    all_ok &= _check_scaled_tol(dv_num, dv_den, mult, atol, rtol)
    max_rel = max(max_rel, iszero(dv_den) ? dv_num : dv_num / dv_den)

    # Electron-inertia algebraic relation: M1 * (B_bar - B) - de^2 * C' * M2 * (C * B) == 0
    mbbar_x = model.M_mx * bbar_x * model.M_byT
    mbbar_y = model.M_bx * bbar_y * model.M_myT
    mb_x = model.M_mx * bx * model.M_byT
    mb_y = model.M_bx * by * model.M_myT
    rb_x = mbbar_x - mb_x
    rb_y = mbbar_y - mb_y
    rb_den = convert(
        T,
        hypot(LinearAlgebra.norm(mbbar_x), LinearAlgebra.norm(mbbar_y)) +
        hypot(LinearAlgebra.norm(mb_x), LinearAlgebra.norm(mb_y))
    )
    if !iszero(model.de2)
        dB = model.Dx * by - bx * model.DyT
        m2_dB = model.M_mx * dB * model.M_myT
        cx = model.de2 .* (m2_dB * model.Dy)
        cy = (-model.de2) .* (model.DxT * m2_dB)
        rb_x .+= cx
        rb_y .+= cy
        rb_den += convert(T, hypot(LinearAlgebra.norm(cx), LinearAlgebra.norm(cy)))
    end
    rb_num = convert(T, hypot(LinearAlgebra.norm(rb_x), LinearAlgebra.norm(rb_y)))
    all_ok &= _check_scaled_tol(rb_num, rb_den, mult, atol, rtol)
    max_rel = max(max_rel, iszero(rb_den) ? rb_num : rb_num / rb_den)

    # Periodic pressure gauge: dot(iota0, P) == 0 (floor norm(p) by 1 on unit-normalized û)
    if model.gauge
        g_num = convert(T, abs(LinearAlgebra.dot(model.iota0, p)))
        p_scale = max(convert(T, LinearAlgebra.norm(p)), one(T))
        g_den = convert(T, LinearAlgebra.norm(model.iota0) * p_scale)
        all_ok &= _check_scaled_tol(g_num, g_den, mult, atol, rtol)
        max_rel = max(max_rel, iszero(g_den) ? g_num : g_num / g_den)
    end

    return all_ok, convert(T, max_rel)
end

function _zero_inertial_invariant_errors(model::InertialMHD{T}) where {T}
    z = zero(T)
    if model.periodic
        return (;
            energy = z,
            cross_helicity = z,
            div_bbar = z,
            magnetic_flux_x = z,
            magnetic_flux_y = z
        )
    else
        return (; energy = z, cross_helicity = z, div_bbar = z)
    end
end

function _verify_invariants(
        model::InertialMHD{T}, u::Vector{T}, atol::T, rtol::T
) where {T}
    return _inertial_mhd_verify_invariants(model, u, atol, rtol)
end

function _inertial_mhd_verify_invariants(
        model::InertialMHD{T},
        u::Vector{T},
        atol::T,
        rtol::T;
        eval_model::AbstractFieldModel = model
) where {T}
    û, mult = _normalize_state(u)
    iszero(mult) && return true, _zero_inertial_invariant_errors(model)

    mult_rate = mult * mult * mult
    mult_lin = mult * mult

    r = Vector{T}(undef, state_length(model))
    residual!(r, eval_model, û)

    lay = model.layout
    nf = length(lay)
    uf = view(û, 1:nf)
    rf = view(r, 1:nf)

    vx = field_view(uf, lay, :vx)
    vy = field_view(uf, lay, :vy)
    bbar_x = field_view(uf, lay, :bbar_x)
    bbar_y = field_view(uf, lay, :bbar_y)
    bx = field_view(uf, lay, :bx)
    by = field_view(uf, lay, :by)
    p = field_view(uf, lay, :p)

    r_vx = field_view(rf, lay, :vx)
    r_vy = field_view(rf, lay, :vy)
    r_bbar_x = field_view(rf, lay, :bbar_x)
    r_bbar_y = field_view(rf, lay, :bbar_y)

    # Scale floors based on uncancelled nonlinear force terms
    dV = model.Dx * vy - vx * model.DyT
    dB = model.Dx * by - bx * model.DyT
    vx_q = model.X0T_m * vx * model.Y0_b
    vy_q = model.X0T_b * vy * model.Y0_m
    bbar_x_q = model.X0T_m * bbar_x * model.Y0_b
    bbar_y_q = model.X0T_b * bbar_y * model.Y0_m
    dV_q = model.X0T_m * dV * model.Y0_m
    dB_q = model.X0T_m * dB * model.Y0_m
    Wa = abs.(model.W)

    f_vx_scale = LinearAlgebra.norm(
        abs.(model.X0_m) * (Wa .* (abs.(dV_q .* vy_q) .+ abs.(dB_q .* bbar_y_q))) *
        abs.(model.Y0T_b)
    )
    f_vy_scale = LinearAlgebra.norm(
        abs.(model.X0_b) * (Wa .* (abs.(dV_q .* vx_q) .+ abs.(dB_q .* bbar_x_q))) *
        abs.(model.Y0T_m)
    )
    f_b_q = Wa .* (abs.(vx_q .* bbar_y_q) .+ abs.(vy_q .* bbar_x_q))
    f2_abs = abs.(model.X0_m) * f_b_q * abs.(model.Y0T_m)
    f_bbar_x_scale = LinearAlgebra.norm(f2_abs * abs.(model.Dy))
    f_bbar_y_scale = LinearAlgebra.norm(abs.(model.DxT) * f2_abs)

    rvx_eff = max(convert(T, LinearAlgebra.norm(r_vx)), convert(T, f_vx_scale))
    rvy_eff = max(convert(T, LinearAlgebra.norm(r_vy)), convert(T, f_vy_scale))
    rbbx_eff = max(convert(T, LinearAlgebra.norm(r_bbar_x)), convert(T, f_bbar_x_scale))
    rbby_eff = max(convert(T, LinearAlgebra.norm(r_bbar_y)), convert(T, f_bbar_y_scale))

    # Energy rate: dE_bar/dt = V' * r_V + B' * r_Bbar
    e_num = convert(
        T,
        abs(
            LinearAlgebra.dot(vx, r_vx) + LinearAlgebra.dot(vy, r_vy) +
            LinearAlgebra.dot(bx, r_bbar_x) + LinearAlgebra.dot(by, r_bbar_y)
        )
    )
    e_den = convert(
        T,
        LinearAlgebra.norm(vx) * rvx_eff + LinearAlgebra.norm(vy) * rvy_eff +
        LinearAlgebra.norm(bx) * rbbx_eff + LinearAlgebra.norm(by) * rbby_eff
    )
    e_ok = _check_scaled_tol(e_num, e_den, mult_rate, atol, rtol)
    energy = convert(T, iszero(e_den) ? e_num : e_num / e_den)

    # Cross helicity rate: dC_CH/dt = B_bar' * r_V + V' * r_Bbar (on weakly div-free B_bar)
    div_bbar_mat, mbbx, mbby = _weak_div(model, bbar_x, bbar_y)
    div_bbar_state = convert(T, LinearAlgebra.norm(div_bbar_mat))
    div_bbar_scale = convert(
        T,
        LinearAlgebra.norm(model.DxT) * LinearAlgebra.norm(mbbx) +
        LinearAlgebra.norm(mbby) * LinearAlgebra.norm(model.Dy)
    )
    bbar_is_divfree = _check_scaled_tol(div_bbar_state, div_bbar_scale, mult, atol, rtol)

    ch_raw = LinearAlgebra.dot(bbar_x, r_vx) + LinearAlgebra.dot(bbar_y, r_vy) +
             LinearAlgebra.dot(vx, r_bbar_x) + LinearAlgebra.dot(vy, r_bbar_y)
    if !bbar_is_divfree
        # Remove the -P' * (G' * M1 * B_bar) pressure work when B_bar is not weakly div-free
        gp_x = model.M_mx * (model.Dx * p) * model.M_byT
        gp_y = model.M_bx * (p * model.DyT) * model.M_myT
        ch_raw += LinearAlgebra.dot(bbar_x, gp_x) + LinearAlgebra.dot(bbar_y, gp_y)
    end
    ch_num = convert(T, abs(ch_raw))
    ch_den = convert(
        T,
        LinearAlgebra.norm(bbar_x) * rvx_eff + LinearAlgebra.norm(bbar_y) * rvy_eff +
        LinearAlgebra.norm(vx) * rbbx_eff + LinearAlgebra.norm(vy) * rbby_eff
    )
    ch_ok = _check_scaled_tol(ch_num, ch_den, mult_rate, atol, rtol)
    cross_helicity = convert(T, iszero(ch_den) ? ch_num : ch_num / ch_den)

    # Weak div B_bar rate: d/dt (G' * M1 * B_bar) = G' * r_Bbar == 0
    div_bbar_rate = model.DxT * r_bbar_x + r_bbar_y * model.Dy
    db_num = convert(T, LinearAlgebra.norm(div_bbar_rate))
    db_den = convert(
        T,
        LinearAlgebra.norm(model.DxT) * rbbx_eff + rbby_eff * LinearAlgebra.norm(model.Dy)
    )
    db_ok = _check_scaled_tol(db_num, db_den, mult_lin, atol, rtol)
    div_bbar = convert(T, iszero(db_den) ? db_num : db_num / db_den)

    all_ok = e_ok && ch_ok && db_ok
    if model.periodic
        fx_num = convert(T, abs(LinearAlgebra.dot(model.e1x_const, r_bbar_x)))
        fx_den = convert(T, LinearAlgebra.norm(model.e1x_const) * rbbx_eff)
        fy_num = convert(T, abs(LinearAlgebra.dot(model.e1y_const, r_bbar_y)))
        fy_den = convert(T, LinearAlgebra.norm(model.e1y_const) * rbby_eff)
        all_ok &= _check_scaled_tol(fx_num, fx_den, mult_lin, atol, rtol) &&
                  _check_scaled_tol(fy_num, fy_den, mult_lin, atol, rtol)
        magnetic_flux_x = convert(T, iszero(fx_den) ? fx_num : fx_num / fx_den)
        magnetic_flux_y = convert(T, iszero(fy_den) ? fy_num : fy_num / fy_den)
        return all_ok,
        (; energy, cross_helicity, div_bbar, magnetic_flux_x, magnetic_flux_y)
    else
        return all_ok, (; energy, cross_helicity, div_bbar)
    end
end

# ---------------------------------------------------------------------------
# InertialMHDPreconditioner: KroneckerMass + PoissonSolvers Schur + SPD S_B
# ---------------------------------------------------------------------------

struct _InertialMHDPrecondWorkspace{T, W1X, W1Y}
    work_v1x::W1X
    work_v1y::W1Y
    rhs_p::Matrix{T}
    p_sol::Matrix{T}
    rhs_bx::Matrix{T}
    rhs_by::Matrix{T}
    sb_rhs64::Vector{Float64}
    sb_sol64::Vector{Float64}
end

@doc raw"""
    InertialMHDPreconditioner(model::InertialMHD{T})

Block-triangular right preconditioner for the one-stage DAE Jacobian pencil
``\mathbb{M}_{\mathrm{sys}} - c\,\partial r/\partial u`` of [`InertialMHD`](@ref) under
[`ImplicitMidpoint`](@ref), [`DiscreteGradient`](@ref), and [`GaussLegendreRK`](@ref)`(1)`
(``c = \Delta t / 2``). `refresh!` throws `ArgumentError` for `GaussLegendreRK(s)` with
``s \ge 2``.

Inverts the ``(V, P, \lambda)`` saddle-point subsystem via `SimpleSplines.mass_solve!` and
exact `PoissonSolvers.PoissonSolverSpline` pressure-Schur solves, and inverts the lower
block-triangular ``(\bar{B}, B)`` subsystem exactly:
``\delta\bar{B} = \mathbb{M}_1^{-1} r_{\bar{B}}`` followed by
``(\mathbb{M}_1 + d_e^2 C^\top \mathbb{M}_2 C)\,\delta B = \frac{1}{c} r_B + r_{\bar{B}}``
(using `SimpleSplines.mass_solve!` when ``d_e = 0`` and the pre-factored sparse SPD
Cholesky factor of ``S_B`` when ``d_e > 0``).

Implements `GeometricSolvers.refresh!` (both the five-argument `Newton`/`GMRES` callback
`refresh!(pc, prob, x, Fx, p)` and the standalone `refresh!(pc, u, c)`) and
`GeometricSolvers.apply_preconditioner!(z, pc, r)`. Owns its own mass operators, Poisson
solver, and workspaces so `apply_preconditioner!` allocates zero bytes on `Vector{T}` and
`SubArray` views at ``d_e = 0`` on uniform periodic and homogeneous Dirichlet meshes (when
``d_e > 0``, SuiteSparse CHOLMOD allocates temporary solve buffers). One instance belongs
to one task.
"""
mutable struct InertialMHDPreconditioner{
    T,
    M <: InertialMHD{T},
    M1X <: SimpleSplines.KroneckerMass{T, 2},
    M1Y <: SimpleSplines.KroneckerMass{T, 2},
    PS,
    SB <: Union{Nothing, LinearAlgebra.Factorization{Float64}},
    WK <: _InertialMHDPrecondWorkspace{T}
}
    model::M
    M1x_op::M1X
    M1y_op::M1Y
    poisson_solver::PS
    S_B_chol::SB
    c::T
    ready::Bool
    work::WK
end

function InertialMHDPreconditioner(model::InertialMHD{T}) where {T}
    dr = model.complex
    M1x_op = SimpleSplines.mass_operator(dr.Q1[1])
    M1y_op = SimpleSplines.mass_operator(dr.Q1[2])
    ps = PoissonSolvers.PoissonSolverSpline(dr.V0)
    nx0, ny0 = size(dr.V0)
    nx1, ny1 = size(dr.V2)
    n1 = nx1 * ny0 + nx0 * ny1
    w1x = SimpleSplines.mass_workspace(M1x_op, T)
    w1y = SimpleSplines.mass_workspace(M1y_op, T)
    work = _InertialMHDPrecondWorkspace{T, typeof(w1x), typeof(w1y)}(
        w1x,
        w1y,
        Matrix{T}(undef, nx0, ny0),
        Matrix{T}(undef, nx0, ny0),
        Matrix{T}(undef, nx1, ny0),
        Matrix{T}(undef, nx0, ny1),
        Vector{Float64}(undef, n1),
        Vector{Float64}(undef, n1)
    )
    chol = model.S_B_chol
    return InertialMHDPreconditioner{
        T, typeof(model), typeof(M1x_op), typeof(M1y_op),
        typeof(ps), typeof(chol), typeof(work)
    }(
        model, M1x_op, M1y_op, ps, chol, zero(T), false, work
    )
end

Base.eltype(::InertialMHDPreconditioner{T}) where {T} = T
Base.eltype(::Type{<:InertialMHDPreconditioner{T}}) where {T} = T

function GeometricSolvers.refresh!(
        pc::InertialMHDPreconditioner{T}, u::AbstractVector, c
) where {T}
    n = state_length(pc.model)
    _check_pc_vec("refresh!", "u", u, n, T)
    if !(c isa Real) || c isa Bool || !isfinite(c) || c <= 0
        _throw_ideal_pc_c(c, T)
    end
    c_T = convert(T, c)
    if !isfinite(c_T) || c_T <= zero(T)
        _throw_ideal_pc_c(c, T)
    end
    pc.c = c_T
    pc.ready = true
    return nothing
end

function GeometricSolvers.refresh!(
        pc::InertialMHDPreconditioner{T}, prob, x::AbstractVector, Fx, p
) where {T}
    if !(hasproperty(p, :model) && hasproperty(p, :u_prev) && hasproperty(p, :dt))
        _throw_pc_params()
    end
    p.model === pc.model || _throw_pc_model_mismatch()
    _check_one_stage_pc("InertialMHDPreconditioner", p)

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

function _apply_inertial_precond!(
        z::AbstractVector{T},
        pc::InertialMHDPreconditioner{T},
        model::InertialMHD{T},
        r::AbstractVector{T}
) where {T}
    w = pc.work
    c = pc.c
    inv_c = inv(c)
    lay = model.layout
    nf = length(lay)
    n = state_length(model)

    rf = view(r, 1:nf)
    zf = view(z, 1:nf)

    r_vx = field_view(rf, lay, :vx)
    r_vy = field_view(rf, lay, :vy)
    r_bbar_x = field_view(rf, lay, :bbar_x)
    r_bbar_y = field_view(rf, lay, :bbar_y)
    r_bx = field_view(rf, lay, :bx)
    r_by = field_view(rf, lay, :by)
    r_p = field_view(rf, lay, :p)

    z_vx = field_view(zf, lay, :vx)
    z_vy = field_view(zf, lay, :vy)
    z_bbar_x = field_view(zf, lay, :bbar_x)
    z_bbar_y = field_view(zf, lay, :bbar_y)
    z_bx = field_view(zf, lay, :bx)
    z_by = field_view(zf, lay, :by)
    z_p = field_view(zf, lay, :p)

    # Lower block-triangular (B_bar, B) subsystem:
    # M1 * dB_bar = r_Bbar, then S_B * dB = (1 / c) * r_B + r_Bbar
    SimpleSplines.mass_solve!(z_bbar_x, pc.M1x_op, r_bbar_x, w.work_v1x)
    SimpleSplines.mass_solve!(z_bbar_y, pc.M1y_op, r_bbar_y, w.work_v1y)

    @. w.rhs_bx = inv_c * r_bx + r_bbar_x
    @. w.rhs_by = inv_c * r_by + r_bbar_y
    chol = pc.S_B_chol
    if chol === nothing
        SimpleSplines.mass_solve!(z_bx, pc.M1x_op, w.rhs_bx, w.work_v1x)
        SimpleSplines.mass_solve!(z_by, pc.M1y_op, w.rhs_by, w.work_v1y)
    else
        _solve_sb_chol!(z_bx, z_by, chol, w.rhs_bx, w.rhs_by, w.sb_rhs64, w.sb_sol64)
    end

    # Pressure Schur RHS: b_p = r_p + c * G' * r_V
    copyto!(w.rhs_p, r_p)
    LinearAlgebra.mul!(w.rhs_p, model.DxT, r_vx, c, one(T))
    LinearAlgebra.mul!(w.rhs_p, r_vy, model.Dy, c, one(T))

    # Solve c^2 * K0 * dP - c * dlambda * iota0 = b_p
    if model.gauge
        sum_bp = zero(T)
        @inbounds for i in eachindex(w.rhs_p)
            sum_bp += w.rhs_p[i]
        end
        shift = -(sum_bp / model.area)
        δλ = shift * inv_c
        p_bar = -((@inbounds r[n]) / model.area) * inv_c
        # Deflate constant mode before PoissonSolverSpline transform to limit cancellation at large δλ
        @. w.rhs_p = w.rhs_p + shift * model.iota0
        PoissonSolvers.solve!(w.p_sol, pc.poisson_solver, w.rhs_p)
        z_p .= (w.p_sol .* inv_c) .* inv_c .+ p_bar
        @inbounds z[n] = δλ
    else
        PoissonSolvers.solve!(w.p_sol, pc.poisson_solver, w.rhs_p)
        z_p .= (w.p_sol .* inv_c) .* inv_c
    end

    # Velocity back-substitution: dV = M1 \ r_V - (1 / c) * G * p_sol
    SimpleSplines.mass_solve!(z_vx, pc.M1x_op, r_vx, w.work_v1x)
    LinearAlgebra.mul!(z_vx, model.Dx, w.p_sol, -inv_c, one(T))
    SimpleSplines.mass_solve!(z_vy, pc.M1y_op, r_vy, w.work_v1y)
    LinearAlgebra.mul!(z_vy, w.p_sol, model.DyT, -inv_c, one(T))
    return z
end

function GeometricSolvers.apply_preconditioner!(
        z::AbstractVector, pc::InertialMHDPreconditioner{T}, r::AbstractVector
) where {T}
    pc.ready || _throw_pc_not_refreshed()
    n = state_length(pc.model)
    _check_pc_vec("apply_preconditioner!", "z", z, n, T)
    _check_pc_vec("apply_preconditioner!", "r", r, n, T)
    _arrays_alias(z, r) && _throw_ideal_pc_alias()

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
    return _apply_inertial_precond!(z, pc, pc.model, r)
end

# ---------------------------------------------------------------------------
# Collisionless magnetic reconnection benchmark for 2D Inertial MHD
# ---------------------------------------------------------------------------

function _inertial_domain_extents(model::InertialMHD{T}) where {T}
    bx, by = SimpleSplines.bases(model.complex.V0)
    dx = SimpleSplines.domain(bx)
    dy = SimpleSplines.domain(by)
    xmin = convert(T, SimpleSplines.leftendpoint(dx))
    xmax = convert(T, SimpleSplines.rightendpoint(dx))
    ymin = convert(T, SimpleSplines.leftendpoint(dy))
    ymax = convert(T, SimpleSplines.rightendpoint(dy))
    return xmin, xmax, ymin, ymax
end

function _project_weak_divfree!(
        ux::AbstractMatrix{T}, uy::AbstractMatrix{T}, model::InertialMHD{T}
) where {T}
    rhs, _, _ = _weak_div(model, ux, uy)
    phi = Matrix{T}(undef, size(model.complex.V0))
    PoissonSolvers.solve!(phi, model.poisson_solver, rhs)
    ux .-= model.Dx * phi
    uy .-= phi * model.DyT
    return nothing
end

function _validate_reconnection_nfourier(nfourier)
    if !(nfourier isa Integer) || nfourier isa Bool || nfourier < 1 ||
       nfourier > typemax(Int)
        throw(ArgumentError(
            "reconnection_inertial_mhd: nfourier must be a positive Integer in 1:$(typemax(Int)) (not Bool), got $(repr(nfourier))"))
    end
    return Int(nfourier)
end

@doc raw"""
    reconnection_inertial_mhd(model::InertialMHD{T};
                              A0 = convert(T, 1.29),
                              phi0 = convert(T, 1e-3),
                              nfourier = 22,
                              P0 = one(T)) -> Vector{T}

Construct the 2D collisionless magnetic reconnection initial state on `model` (linearly
mapped onto the canonical domain ``\Omega = [-\pi, \pi]^2``):

```math
V(\xi, \eta) = \bigl(\phi_0 (\sin(\xi + \eta) + \sin(\xi - \eta)),\;
                      \phi_0 (\sin(\xi - \eta) - \sin(\xi + \eta))\bigr),
```
```math
B(\xi, \eta) = \bigl(0,\; B^y_M(\xi)\bigr), \qquad
B^y_M(\xi) = A'_M(\xi) = -\sum_{k=1}^{M} k\,a_k \sin(k\xi), \qquad
P(\xi, \eta) = P_0,
```

where ``a_k`` are the `nfourier`-mode Fourier cosine coefficients of
``A(\xi) = A_0 / \cosh^2(\xi)`` on ``[-\pi, \pi]``.

Projects ``V`` and ``B`` onto `(V1x, V1y)` with weak divergence projection, computes the
exact consistent generalized magnetic field
``\bar{B} = B + d_e^2 \mathbb{M}_1^{-1} (C^\top \mathbb{M}_2 C B)``, and applies
[`project_constraints!`](@ref) so ``r_B(u) = 0``, weak ``\nabla \cdot V = 0``, weak
``\nabla \cdot B = 0``, weak ``\nabla \cdot \bar{B} = 0``, and the periodic pressure gauge
all hold to machine precision. Throws `ArgumentError` for invalid parameters.
"""
function reconnection_inertial_mhd(
        model::InertialMHD{T};
        A0 = convert(T, 1.29),
        phi0 = convert(T, 1e-3),
        nfourier = 22,
        P0 = one(T)
) where {T}
    A0_T = _validate_bench_real("reconnection_inertial_mhd", "A0", A0, T)
    phi0_T = _validate_bench_real("reconnection_inertial_mhd", "phi0", phi0, T)
    nf = _validate_reconnection_nfourier(nfourier)
    P0_T = _validate_bench_real("reconnection_inertial_mhd", "P0", P0, T)

    xmin, xmax, ymin, ymax = _inertial_domain_extents(model)
    two = convert(T, 2)
    two_pi = convert(T, 2π)
    xc = (xmin + xmax) / two
    yc = (ymin + ymax) / two
    sx = two_pi / (xmax - xmin)
    sy = two_pi / (ymax - ymin)

    coeffs = _sech2_fourier_cosine_coeffs(Float64(A0_T), nf)
    neg_k_ak = Vector{Float64}(undef, nf)
    @inbounds for k in 1:nf
        neg_k_ak[k] = -k * coeffs[k + 1]
    end

    # sin(ξ + η) + sin(ξ - η) == 2*sin(ξ)*cos(η); sin(ξ - η) - sin(ξ + η) == -2*cos(ξ)*sin(η)
    vx_fn = (x, y) -> begin
        xi = sx * (convert(T, x) - xc)
        eta = sy * (convert(T, y) - yc)
        two * phi0_T * sin(xi) * cos(eta)
    end
    vy_fn = (x, y) -> begin
        xi = sx * (convert(T, x) - xc)
        eta = sy * (convert(T, y) - yc)
        -two * phi0_T * cos(xi) * sin(eta)
    end
    bx_fn = (x, y) -> zero(T)
    by_fn = (x, y) -> begin
        xi64 = Float64(sx * (convert(T, x) - xc))
        # accumulated in Float64 like neg_k_ak and xi64; convert(T, s) rounds once
        s = zero(Float64)
        @inbounds for k in 1:nf
            s += neg_k_ak[k] * sin(k * xi64)
        end
        return convert(T, s)
    end
    p_fn = (x, y) -> P0_T

    dr = model.complex
    lay = model.layout
    u = zeros(T, state_length(model))
    uf = view(u, 1:length(lay))

    vx = field_view(uf, lay, :vx)
    vy = field_view(uf, lay, :vy)
    bbar_x = field_view(uf, lay, :bbar_x)
    bbar_y = field_view(uf, lay, :bbar_y)
    bx = field_view(uf, lay, :bx)
    by = field_view(uf, lay, :by)
    p = field_view(uf, lay, :p)

    n1x = length(vx)
    v_coeffs = SimpleSplines.project_1form(dr, vx_fn, vy_fn)
    copyto!(vx, reshape(view(v_coeffs, 1:n1x), size(vx)))
    copyto!(vy, reshape(view(v_coeffs, (n1x + 1):length(v_coeffs)), size(vy)))
    _project_weak_divfree!(vx, vy, model)

    b_coeffs = SimpleSplines.project_1form(dr, bx_fn, by_fn)
    copyto!(bx, reshape(view(b_coeffs, 1:n1x), size(bx)))
    copyto!(by, reshape(view(b_coeffs, (n1x + 1):length(b_coeffs)), size(by)))
    _project_weak_divfree!(bx, by, model)

    if iszero(model.de2)
        copyto!(bbar_x, bx)
        copyto!(bbar_y, by)
    else
        dB = model.Dx * by - bx * model.DyT
        m2_dB = model.M_mx * dB * model.M_myT
        rhs_x = -m2_dB * model.Dy
        rhs_y = model.DxT * m2_dB
        cur_x = model.M1x_op \ rhs_x
        cur_y = model.M1y_op \ rhs_y
        @. bbar_x = bx + model.de2 * cur_x
        @. bbar_y = by + model.de2 * cur_y
    end

    p_coeffs = SimpleSplines.project_0form(dr, p_fn)
    copyto!(p, reshape(p_coeffs, size(p)))
    project_constraints!(u, model)
    return u
end
