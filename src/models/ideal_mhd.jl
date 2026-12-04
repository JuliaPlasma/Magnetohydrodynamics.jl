# 2D Ideal Incompressible MHD in primitive differential-form variables on a
# SimpleSplines.DeRhamComplex(V0; form = :curl), with block-diagonal KroneckerMass +
# PoissonSolvers pressure-Schur preconditioner and benchmark initial conditions.

struct _IdealMHDWorkspace{T}
    dV::Matrix{T}
    dB::Matrix{T}
    f2::Matrix{T}
    gpx::Matrix{T}
    mvx::Matrix{T}
    gpy::Matrix{T}
    mvy::Matrix{T}
    tmp_qx_ny0::Matrix{T}
    tmp_qx_ny1::Matrix{T}
    vx_q::Matrix{T}
    vy_q::Matrix{T}
    bx_q::Matrix{T}
    by_q::Matrix{T}
    dV_q::Matrix{T}
    dB_q::Matrix{T}
    dvx_q::Matrix{T}
    dvy_q::Matrix{T}
    dbx_q::Matrix{T}
    dby_q::Matrix{T}
    ddV_q::Matrix{T}
    ddB_q::Matrix{T}
    q_tmp1::Matrix{T}
    q_tmp2::Matrix{T}
end

function _IdealMHDWorkspace(
        ::Type{T}, nx0::Int, ny0::Int, nx1::Int, ny1::Int, qx::Int, qy::Int
) where {T}
    return _IdealMHDWorkspace{T}(
        Matrix{T}(undef, nx1, ny1),
        Matrix{T}(undef, nx1, ny1),
        Matrix{T}(undef, nx1, ny1),
        Matrix{T}(undef, nx1, ny0),
        Matrix{T}(undef, nx1, ny0),
        Matrix{T}(undef, nx0, ny1),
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
        Matrix{T}(undef, qx, qy)
    )
end

function _check_ideal_mhd_bc(V0::SimpleSplines.TensorProductBasis)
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
        "IdealMHD: unsupported boundary conditions ($bcx, $bcy); expected Periodic() on " *
        "both axes or homogeneous Dirichlet() on both axes"))
end

function _validate_ideal_nq(nq)
    nq === nothing && return nothing
    if nq isa Bool
        throw(ArgumentError(
            "IdealMHD: nq must be nothing, a positive Integer (not Bool), or a 2-tuple of positive Integers, got $(repr(nq))"))
    elseif nq isa Integer
        (nq >= 1 && nq <= typemax(Int)) || throw(ArgumentError(
            "IdealMHD: nq must be a positive Integer in 1:$(typemax(Int)), got $(repr(nq))"))
        return Int(nq)
    elseif nq isa Tuple
        length(nq) == 2 || throw(ArgumentError(
            "IdealMHD: nq tuple must have length 2, got length $(length(nq))"))
        a, b = nq
        if !(a isa Integer) || a isa Bool || a < 1 || a > typemax(Int) ||
           !(b isa Integer) || b isa Bool || b < 1 || b > typemax(Int)
            throw(ArgumentError(
                "IdealMHD: nq tuple entries must be positive Integers (not Bool), got $(repr(nq))"))
        end
        return (Int(a), Int(b))
    else
        throw(ArgumentError(
            "IdealMHD: nq must be nothing, a positive Integer, or a 2-tuple of positive Integers, got $(repr(nq))"))
    end
end

@doc raw"""
    IdealMHD(dr::SimpleSplines.DeRhamComplex{T})
    IdealMHD(V0::SimpleSplines.TensorProductBasis{T, 2}; nq = nothing)

Structure-preserving 2D Ideal Incompressible Magnetohydrodynamics model in primitive
differential-form variables ``(V, B, P) \in V^1_h \times V^1_h \times V^0_h`` on a
compatible 2D B-spline de Rham complex `DeRhamComplex(V0; form = :curl)`.

Accepts periodic (`Periodic() × Periodic()`) and homogeneous Dirichlet
(`(Dirichlet(), Dirichlet()) × (Dirichlet(), Dirichlet())`) 0-form bases. On periodic
domains, `has_gauge(model) == true` appends one scalar Lagrange multiplier ``\lambda`` at
`u[end]` enforcing ``\int_\Omega P\,dx\,dy = 0``; on homogeneous Dirichlet domains,
`has_gauge(model) == false`.

The weak semi-discrete DAE system ``\mathbb{M}_{\mathrm{sys}}\,\dot{u} = r(u)`` evaluates
all paired trilinear forms ``\langle \mathrm{d}V, V \wedge \alpha \rangle``,
``\langle \mathrm{d}B, B \wedge \alpha \rangle``, and ``\langle V \wedge B, \mathrm{d}\beta \rangle``
on the shared quadrature grid of `dr`, conserving total energy, cross helicity (for weakly
divergence-free ``B``), weak ``\nabla \cdot B = 0``, and periodic magnetic fluxes to solver
tolerance under symplectic time integrators ([`ImplicitMidpoint`](@ref),
[`GaussLegendreRK`](@ref)).

The preallocated workspace makes [`mass_apply!`](@ref), [`residual!`](@ref), [`jvp!`](@ref),
and [`project_constraints!`](@ref) allocation-free on matching `Vector{T}` buffers. One model
instance belongs to one task.

```jldoctest
julia> V0 = BSplineBasis(UniformMesh(6, 0.0 .. 2π), 2, Periodic()) ⊗
            BSplineBasis(UniformMesh(6, 0.0 .. 2π), 2, Periodic());

julia> m = IdealMHD(V0);

julia> (dynamical_fields(m), algebraic_fields(m), has_gauge(m))
((:vx, :vy, :bx, :by), (:p,), true)
```
"""
struct IdealMHD{T} <: AbstractFieldModel
    complex::SimpleSplines.DeRhamComplex{T}
    space::MultiFieldSpace{T}
    layout::FieldLayout{5, 4, 1}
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
    work::_IdealMHDWorkspace{T}
end

function IdealMHD(dr::SimpleSplines.DeRhamComplex{T}) where {T}
    dr.form === :curl || throw(ArgumentError(
        "IdealMHD: DeRhamComplex must have form === :curl, got $(repr(dr.form))"))
    periodic = _check_ideal_mhd_bc(dr.V0)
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
        (; vx = fs_v1x, vy = fs_v1y, bx = fs_v1x, by = fs_v1y),
        (; p = fs_v0)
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
    # weak potential reconstruction C' * M2 * a_hat = M1 * (B - B_bar).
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

    nx0, ny0 = size(dr.V0)
    nx1, ny1 = size(dr.V2)
    qx, qy = size(W)
    work = _IdealMHDWorkspace(T, nx0, ny0, nx1, ny1, qx, qy)

    return IdealMHD{T}(
        dr, mfs, lay, periodic, gauge,
        Dx, DxT, Dy, DyT,
        M_bx, M_mx, M_byT, M_myT,
        X0_b, X0T_b, X0_m, X0T_m,
        Y0_b, Y0T_b, Y0_m, Y0T_m,
        W, iota0, iota1x, iota1y, iota2, area, area2,
        M1x_op, M1y_op, M2_op,
        e2_const, e1x_const, e1y_const,
        poisson_solver,
        Vx_eig, Vy_eig, lam_x, lam_y,
        work
    )
end

function IdealMHD(V0::SimpleSplines.TensorProductBasis{T, 2}; nq = nothing) where {T}
    _check_ideal_mhd_bc(V0)
    nqs = _validate_ideal_nq(nq)
    dr = SimpleSplines.DeRhamComplex(V0; form = :curl, nq = nqs, dmax = 1)
    return IdealMHD(dr)
end

Base.eltype(::IdealMHD{T}) where {T} = T
Base.eltype(::Type{<:IdealMHD{T}}) where {T} = T
field_space(model::IdealMHD) = model.space
layout(model::IdealMHD) = model.layout
has_gauge(model::IdealMHD) = model.gauge

# ---------------------------------------------------------------------------
# Internal vector guard helpers for IdealMHD
# ---------------------------------------------------------------------------

@inline function _check_ideal_unary(
        fn::String, out_name::String, out::AbstractVector,
        model::IdealMHD{T}, u::AbstractVector
) where {T}
    n = state_length(model)
    _check_vec(fn, out_name, out, n)
    _check_vec(fn, "u", u, n)
    _arrays_alias(out, u) && _throw_rmhd_alias(fn, "u")
    R = promote_type(T, eltype(u))
    promote_type(eltype(out), R) === eltype(out) || _throw_rmhd_narrow(fn, eltype(out), R)
    return R
end

@inline function _check_ideal_jvp(
        Jv::AbstractVector, model::IdealMHD{T}, u::AbstractVector, v::AbstractVector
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

@inline function _ideal_workspace(model::IdealMHD{T}, ::Type{R}) where {T, R}
    if R === T
        return model.work
    else
        nx0, ny0 = size(model.complex.V0)
        nx1, ny1 = size(model.complex.V2)
        qx, qy = size(model.W)
        return _IdealMHDWorkspace(R, nx0, ny0, nx1, ny1, qx, qy)
    end
end

# ---------------------------------------------------------------------------
# mass_apply!
# ---------------------------------------------------------------------------

function mass_apply!(
        out::AbstractVector, model::IdealMHD{T}, u::AbstractVector
) where {T}
    R = _check_ideal_unary("mass_apply!", "out", out, model, u)
    n = state_length(model)
    lay = model.layout
    nf = length(lay)

    uf = view(u, 1:nf)
    of = view(out, 1:nf)
    vx = field_view(uf, lay, :vx)
    vy = field_view(uf, lay, :vy)
    bx = field_view(uf, lay, :bx)
    by = field_view(uf, lay, :by)

    out_vx = field_view(of, lay, :vx)
    out_vy = field_view(of, lay, :vy)
    out_bx = field_view(of, lay, :bx)
    out_by = field_view(of, lay, :by)
    out_p = field_view(of, lay, :p)

    w = _ideal_workspace(model, R)
    _apply_mass!(out_vx, w.gpx, model.M_mx, model.M_byT, vx)
    _apply_mass!(out_vy, w.gpy, model.M_bx, model.M_myT, vy)
    _apply_mass!(out_bx, w.gpx, model.M_mx, model.M_byT, bx)
    _apply_mass!(out_by, w.gpy, model.M_bx, model.M_myT, by)

    fill!(out_p, zero(eltype(out)))
    if model.gauge
        @inbounds out[n] = zero(eltype(out))
    end
    return out
end

# ---------------------------------------------------------------------------
# residual!
# ---------------------------------------------------------------------------

function residual!(
        r::AbstractVector, model::IdealMHD{T}, u::AbstractVector
) where {T}
    R = _check_ideal_unary("residual!", "r", r, model, u)
    n = state_length(model)
    lay = model.layout
    nf = length(lay)

    uf = view(u, 1:nf)
    rf = view(r, 1:nf)
    vx = field_view(uf, lay, :vx)
    vy = field_view(uf, lay, :vy)
    bx = field_view(uf, lay, :bx)
    by = field_view(uf, lay, :by)
    p = field_view(uf, lay, :p)

    r_vx = field_view(rf, lay, :vx)
    r_vy = field_view(rf, lay, :vy)
    r_bx = field_view(rf, lay, :bx)
    r_by = field_view(rf, lay, :by)
    r_p = field_view(rf, lay, :p)

    w = _ideal_workspace(model, R)
    W = model.W

    # Discrete exterior derivatives dV = C * V, dB = C * B in V2
    LinearAlgebra.mul!(w.dV, model.Dx, vy)
    LinearAlgebra.mul!(w.dV, vx, model.DyT, -one(R), one(R))
    LinearAlgebra.mul!(w.dB, model.Dx, by)
    LinearAlgebra.mul!(w.dB, bx, model.DyT, -one(R), one(R))

    # Evaluate V, B, dV, dB on shared quadrature grid (Qx, Qy)
    LinearAlgebra.mul!(w.tmp_qx_ny0, model.X0T_m, vx)
    LinearAlgebra.mul!(w.vx_q, w.tmp_qx_ny0, model.Y0_b)
    LinearAlgebra.mul!(w.tmp_qx_ny1, model.X0T_b, vy)
    LinearAlgebra.mul!(w.vy_q, w.tmp_qx_ny1, model.Y0_m)

    LinearAlgebra.mul!(w.tmp_qx_ny0, model.X0T_m, bx)
    LinearAlgebra.mul!(w.bx_q, w.tmp_qx_ny0, model.Y0_b)
    LinearAlgebra.mul!(w.tmp_qx_ny1, model.X0T_b, by)
    LinearAlgebra.mul!(w.by_q, w.tmp_qx_ny1, model.Y0_m)

    LinearAlgebra.mul!(w.tmp_qx_ny1, model.X0T_m, w.dV)
    LinearAlgebra.mul!(w.dV_q, w.tmp_qx_ny1, model.Y0_m)
    LinearAlgebra.mul!(w.tmp_qx_ny1, model.X0T_m, w.dB)
    LinearAlgebra.mul!(w.dB_q, w.tmp_qx_ny1, model.Y0_m)

    # Momentum: r_Vx = <dV*Vy - dB*By, alpha_x> - M1x*(Dx*P)
    #           r_Vy = <-dV*Vx + dB*Bx, alpha_y> - M1y*(P*Dy')
    @. w.q_tmp1 = W * (w.dV_q * w.vy_q - w.dB_q * w.by_q)
    LinearAlgebra.mul!(w.tmp_qx_ny0, w.q_tmp1, model.Y0T_b)
    LinearAlgebra.mul!(r_vx, model.X0_m, w.tmp_qx_ny0)
    LinearAlgebra.mul!(w.gpx, model.Dx, p)
    LinearAlgebra.mul!(w.mvx, model.M_mx, w.gpx)
    LinearAlgebra.mul!(r_vx, w.mvx, model.M_byT, -one(R), one(R))

    @. w.q_tmp2 = W * (-w.dV_q * w.vx_q + w.dB_q * w.bx_q)
    LinearAlgebra.mul!(w.tmp_qx_ny1, w.q_tmp2, model.Y0T_m)
    LinearAlgebra.mul!(r_vy, model.X0_b, w.tmp_qx_ny1)
    LinearAlgebra.mul!(w.gpy, p, model.DyT)
    LinearAlgebra.mul!(w.mvy, model.M_bx, w.gpy)
    LinearAlgebra.mul!(r_vy, w.mvy, model.M_myT, -one(R), one(R))

    # Induction: r_B = C' * f2(V ^ B)
    @. w.q_tmp1 = W * (w.vx_q * w.by_q - w.vy_q * w.bx_q)
    LinearAlgebra.mul!(w.tmp_qx_ny1, w.q_tmp1, model.Y0T_m)
    LinearAlgebra.mul!(w.f2, model.X0_m, w.tmp_qx_ny1)
    LinearAlgebra.mul!(r_bx, w.f2, model.Dy, -one(R), zero(R))
    LinearAlgebra.mul!(r_by, model.DxT, w.f2)

    # Weak divergence: r_P = G' * (M1 * V) + lambda * iota0
    LinearAlgebra.mul!(w.gpx, model.M_mx, vx)
    LinearAlgebra.mul!(w.mvx, w.gpx, model.M_byT)
    LinearAlgebra.mul!(r_p, model.DxT, w.mvx)
    LinearAlgebra.mul!(w.gpy, model.M_bx, vy)
    LinearAlgebra.mul!(w.mvy, w.gpy, model.M_myT)
    LinearAlgebra.mul!(r_p, w.mvy, model.Dy, one(R), one(R))

    if model.gauge
        λ = @inbounds u[n]
        @. r_p = r_p + λ * model.iota0
        @inbounds r[n] = LinearAlgebra.dot(model.iota0, p)
    end
    return r
end

# ---------------------------------------------------------------------------
# jvp!
# ---------------------------------------------------------------------------

function jvp!(
        Jv::AbstractVector,
        model::IdealMHD{T},
        u::AbstractVector,
        v::AbstractVector
) where {T}
    R = _check_ideal_jvp(Jv, model, u, v)
    n = state_length(model)
    lay = model.layout
    nf = length(lay)

    uf = view(u, 1:nf)
    vf = view(v, 1:nf)
    jf = view(Jv, 1:nf)

    vx = field_view(uf, lay, :vx)
    vy = field_view(uf, lay, :vy)
    bx = field_view(uf, lay, :bx)
    by = field_view(uf, lay, :by)

    dvx = field_view(vf, lay, :vx)
    dvy = field_view(vf, lay, :vy)
    dbx = field_view(vf, lay, :bx)
    dby = field_view(vf, lay, :by)
    dp = field_view(vf, lay, :p)

    j_vx = field_view(jf, lay, :vx)
    j_vy = field_view(jf, lay, :vy)
    j_bx = field_view(jf, lay, :bx)
    j_by = field_view(jf, lay, :by)
    j_p = field_view(jf, lay, :p)

    w = _ideal_workspace(model, R)
    W = model.W

    # Primal 2-forms and shared quadrature evaluations
    LinearAlgebra.mul!(w.dV, model.Dx, vy)
    LinearAlgebra.mul!(w.dV, vx, model.DyT, -one(R), one(R))
    LinearAlgebra.mul!(w.dB, model.Dx, by)
    LinearAlgebra.mul!(w.dB, bx, model.DyT, -one(R), one(R))

    LinearAlgebra.mul!(w.tmp_qx_ny0, model.X0T_m, vx)
    LinearAlgebra.mul!(w.vx_q, w.tmp_qx_ny0, model.Y0_b)
    LinearAlgebra.mul!(w.tmp_qx_ny1, model.X0T_b, vy)
    LinearAlgebra.mul!(w.vy_q, w.tmp_qx_ny1, model.Y0_m)

    LinearAlgebra.mul!(w.tmp_qx_ny0, model.X0T_m, bx)
    LinearAlgebra.mul!(w.bx_q, w.tmp_qx_ny0, model.Y0_b)
    LinearAlgebra.mul!(w.tmp_qx_ny1, model.X0T_b, by)
    LinearAlgebra.mul!(w.by_q, w.tmp_qx_ny1, model.Y0_m)

    LinearAlgebra.mul!(w.tmp_qx_ny1, model.X0T_m, w.dV)
    LinearAlgebra.mul!(w.dV_q, w.tmp_qx_ny1, model.Y0_m)
    LinearAlgebra.mul!(w.tmp_qx_ny1, model.X0T_m, w.dB)
    LinearAlgebra.mul!(w.dB_q, w.tmp_qx_ny1, model.Y0_m)

    # Perturbed 2-forms and shared quadrature evaluations
    LinearAlgebra.mul!(w.dV, model.Dx, dvy)
    LinearAlgebra.mul!(w.dV, dvx, model.DyT, -one(R), one(R))
    LinearAlgebra.mul!(w.dB, model.Dx, dby)
    LinearAlgebra.mul!(w.dB, dbx, model.DyT, -one(R), one(R))

    LinearAlgebra.mul!(w.tmp_qx_ny0, model.X0T_m, dvx)
    LinearAlgebra.mul!(w.dvx_q, w.tmp_qx_ny0, model.Y0_b)
    LinearAlgebra.mul!(w.tmp_qx_ny1, model.X0T_b, dvy)
    LinearAlgebra.mul!(w.dvy_q, w.tmp_qx_ny1, model.Y0_m)

    LinearAlgebra.mul!(w.tmp_qx_ny0, model.X0T_m, dbx)
    LinearAlgebra.mul!(w.dbx_q, w.tmp_qx_ny0, model.Y0_b)
    LinearAlgebra.mul!(w.tmp_qx_ny1, model.X0T_b, dby)
    LinearAlgebra.mul!(w.dby_q, w.tmp_qx_ny1, model.Y0_m)

    LinearAlgebra.mul!(w.tmp_qx_ny1, model.X0T_m, w.dV)
    LinearAlgebra.mul!(w.ddV_q, w.tmp_qx_ny1, model.Y0_m)
    LinearAlgebra.mul!(w.tmp_qx_ny1, model.X0T_m, w.dB)
    LinearAlgebra.mul!(w.ddB_q, w.tmp_qx_ny1, model.Y0_m)

    # Linearized momentum
    @. w.q_tmp1 = W * (w.ddV_q * w.vy_q + w.dV_q * w.dvy_q -
                   w.ddB_q * w.by_q - w.dB_q * w.dby_q)
    LinearAlgebra.mul!(w.tmp_qx_ny0, w.q_tmp1, model.Y0T_b)
    LinearAlgebra.mul!(j_vx, model.X0_m, w.tmp_qx_ny0)
    LinearAlgebra.mul!(w.gpx, model.Dx, dp)
    LinearAlgebra.mul!(w.mvx, model.M_mx, w.gpx)
    LinearAlgebra.mul!(j_vx, w.mvx, model.M_byT, -one(R), one(R))

    @. w.q_tmp2 = W * (-w.ddV_q * w.vx_q - w.dV_q * w.dvx_q +
                   w.ddB_q * w.bx_q + w.dB_q * w.dbx_q)
    LinearAlgebra.mul!(w.tmp_qx_ny1, w.q_tmp2, model.Y0T_m)
    LinearAlgebra.mul!(j_vy, model.X0_b, w.tmp_qx_ny1)
    LinearAlgebra.mul!(w.gpy, dp, model.DyT)
    LinearAlgebra.mul!(w.mvy, model.M_bx, w.gpy)
    LinearAlgebra.mul!(j_vy, w.mvy, model.M_myT, -one(R), one(R))

    # Linearized induction
    @. w.q_tmp1 = W * (w.dvx_q * w.by_q + w.vx_q * w.dby_q -
                   w.dvy_q * w.bx_q - w.vy_q * w.dbx_q)
    LinearAlgebra.mul!(w.tmp_qx_ny1, w.q_tmp1, model.Y0T_m)
    LinearAlgebra.mul!(w.f2, model.X0_m, w.tmp_qx_ny1)
    LinearAlgebra.mul!(j_bx, w.f2, model.Dy, -one(R), zero(R))
    LinearAlgebra.mul!(j_by, model.DxT, w.f2)

    # Linearized weak divergence and gauge
    LinearAlgebra.mul!(w.gpx, model.M_mx, dvx)
    LinearAlgebra.mul!(w.mvx, w.gpx, model.M_byT)
    LinearAlgebra.mul!(j_p, model.DxT, w.mvx)
    LinearAlgebra.mul!(w.gpy, model.M_bx, dvy)
    LinearAlgebra.mul!(w.mvy, w.gpy, model.M_myT)
    LinearAlgebra.mul!(j_p, w.mvy, model.Dy, one(R), one(R))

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
        u::AbstractVector, model::IdealMHD{T}
) where {T}
    n = state_length(model)
    _check_vec("project_constraints!", "u", u, n)
    eltype(u) === T || _throw_rmhd_state_eltype("project_constraints!", eltype(u), T)
    if model.gauge
        lay = model.layout
        uf = view(u, 1:length(lay))
        p = field_view(uf, lay, :p)
        p_mean = convert(T, LinearAlgebra.dot(model.iota0, p)) / model.area
        @. p = p - p_mean
        @inbounds u[n] = zero(T)
    end
    return u
end

# ---------------------------------------------------------------------------
# Weak magnetic potential reconstruction and invariants
# ---------------------------------------------------------------------------

@doc raw"""
    reconstruct_potential(model::IdealMHD{T}, u::AbstractVector) -> Matrix{T}

Reconstruct the zero-mean magnetic potential coefficient matrix ``\tilde{A} \in V^2_h``
solving the weak curl relation

```math
C^\top \mathbb{M}_2 \tilde{A} = \mathbb{M}_1 (B - \bar{B}),
```

where ``\bar{B}`` is the constant harmonic mean magnetic field on periodic domains and zero
on homogeneous Dirichlet domains. Input `u` must have length `state_length(model)`, 1-based
indexing, and real element type representable in `T` without narrowing.
"""
function reconstruct_potential(model::IdealMHD{T}, u::AbstractVector) where {T}
    _check_vec("reconstruct_potential", "u", u, state_length(model))
    _check_precision_input("reconstruct_potential", "u", u, T)

    lay = model.layout
    uf = view(u, 1:length(lay))
    bx = field_view(uf, lay, :bx)
    by = field_view(uf, lay, :by)

    rx = Matrix{T}(undef, size(bx))
    ry = Matrix{T}(undef, size(by))
    tx = Matrix{T}(undef, size(bx))
    ty = Matrix{T}(undef, size(by))
    _apply_mass!(rx, tx, model.M_mx, model.M_byT, bx)
    _apply_mass!(ry, ty, model.M_bx, model.M_myT, by)

    if model.periodic
        bx_bar = convert(T, LinearAlgebra.dot(model.iota1x, bx)) / model.area
        by_bar = convert(T, LinearAlgebra.dot(model.iota1y, by)) / model.area
        @. rx = rx - bx_bar * model.iota1x
        @. ry = ry - by_bar * model.iota1y
    end

    # Solve normal equations (C * C') * Z = C * r via 1D eigendecompositions of Lx, Ly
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

    # Project onto exact zero mean: dot(iota2, a_hat) == 0
    a_mean = convert(T, LinearAlgebra.dot(model.iota2, a_hat)) / model.area2
    @. a_hat = a_hat - a_mean * model.e2_const
    return a_hat
end

@doc raw"""
    invariants(model::IdealMHD{T}, u::AbstractVector)

Extends `GeometricBase.invariants` for [`IdealMHD`](@ref), returning the `NamedTuple`
`(; energy, kinetic_energy, magnetic_energy, cross_helicity, div_v_norm, div_b_norm,
magnetic_flux_x, magnetic_flux_y, magnetic_potential_l2)` with every entry of type `T`:

- `kinetic_energy` = ``\frac{1}{2} V^\top \mathbb{M}_1 V``,
- `magnetic_energy` = ``\frac{1}{2} B^\top \mathbb{M}_1 B``,
- `energy` = `kinetic_energy + magnetic_energy`,
- `cross_helicity` = ``V^\top \mathbb{M}_1 B``,
- `div_v_norm` = ``\|G^\top \mathbb{M}_1 V\|_\infty``,
- `div_b_norm` = ``\|G^\top \mathbb{M}_1 B\|_\infty``,
- `magnetic_flux_x` = ``\iota_{1x}^\top B^x``, `magnetic_flux_y` = ``\iota_{1y}^\top B^y``,
- `magnetic_potential_l2` = ``\frac{1}{2} \tilde{A}^\top \mathbb{M}_2 \tilde{A}`` from
  [`reconstruct_potential`](@ref).
"""
function invariants(model::IdealMHD{T}, u::AbstractVector) where {T}
    _check_vec("invariants", "u", u, state_length(model))
    _check_precision_input("invariants", "u", u, T)

    lay = model.layout
    uf = view(u, 1:length(lay))
    vx = field_view(uf, lay, :vx)
    vy = field_view(uf, lay, :vy)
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
        T, LinearAlgebra.dot(bx, w.mvx) + LinearAlgebra.dot(by, w.mvy)
    )
    div_v = model.DxT * w.mvx + w.mvy * model.Dy
    div_v_norm = convert(T, LinearAlgebra.norm(div_v, Inf))

    # M1 * B
    _apply_mass!(w.mvx, w.gpx, model.M_mx, model.M_byT, bx)
    _apply_mass!(w.mvy, w.gpy, model.M_bx, model.M_myT, by)
    magnetic_energy = convert(
        T, half * (LinearAlgebra.dot(bx, w.mvx) + LinearAlgebra.dot(by, w.mvy))
    )
    energy = convert(T, kinetic_energy + magnetic_energy)
    div_b = model.DxT * w.mvx + w.mvy * model.Dy
    div_b_norm = convert(T, LinearAlgebra.norm(div_b, Inf))

    magnetic_flux_x = convert(T, LinearAlgebra.dot(model.iota1x, bx))
    magnetic_flux_y = convert(T, LinearAlgebra.dot(model.iota1y, by))

    a_hat = reconstruct_potential(model, u)
    ma_tmp = model.M_mx * a_hat
    ma = ma_tmp * model.M_myT
    magnetic_potential_l2 = convert(T, half * LinearAlgebra.dot(a_hat, ma))

    return (;
        energy,
        kinetic_energy,
        magnetic_energy,
        cross_helicity,
        div_v_norm,
        div_b_norm,
        magnetic_flux_x,
        magnetic_flux_y,
        magnetic_potential_l2
    )
end

# ---------------------------------------------------------------------------
# Structure-verification hooks for IdealMHD
# ---------------------------------------------------------------------------

function _verify_elliptic(
        model::IdealMHD{T}, u::Vector{T}, atol::T, rtol::T
) where {T}
    all_ok = true
    max_rel = zero(T)

    # Symmetry of 1D mass factors
    for A in (model.M_bx, model.M_mx, model.M_byT, model.M_myT)
        nA = convert(T, LinearAlgebra.norm(A))
        d = convert(T, LinearAlgebra.norm(A - transpose(A)))
        rel = iszero(nA) ? d : d / nA
        all_ok &= _check_tol(d, nA, atol, rtol)
        max_rel = max(max_rel, rel)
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
    p = field_view(uf, lay, :p)

    # Weak divergence of V: G' * M1 * V == 0
    mvx = model.M_mx * vx * model.M_byT
    mvy = model.M_bx * vy * model.M_myT
    div_v = model.DxT * mvx + mvy * model.Dy
    dv_num = convert(T, LinearAlgebra.norm(div_v))
    dv_den = convert(
        T,
        LinearAlgebra.norm(model.DxT) * LinearAlgebra.norm(mvx) +
        LinearAlgebra.norm(mvy) * LinearAlgebra.norm(model.Dy)
    )
    all_ok &= _check_scaled_tol(dv_num, dv_den, mult, atol, rtol)
    max_rel = max(max_rel, iszero(dv_den) ? dv_num : dv_num / dv_den)

    # Periodic pressure gauge: dot(iota0, P) == 0
    if model.gauge
        g_num = convert(T, abs(LinearAlgebra.dot(model.iota0, p)))
        g_den = convert(T, LinearAlgebra.norm(model.iota0) * LinearAlgebra.norm(p))
        all_ok &= _check_scaled_tol(g_num, g_den, mult, atol, rtol)
        max_rel = max(max_rel, iszero(g_den) ? g_num : g_num / g_den)
    end

    return all_ok, convert(T, max_rel)
end

function _zero_ideal_invariant_errors(model::IdealMHD{T}) where {T}
    z = zero(T)
    if model.periodic
        return (;
            energy = z,
            cross_helicity = z,
            div_b = z,
            magnetic_flux_x = z,
            magnetic_flux_y = z
        )
    else
        return (; energy = z, cross_helicity = z, div_b = z)
    end
end

function _verify_invariants(
        model::IdealMHD{T}, u::Vector{T}, atol::T, rtol::T
) where {T}
    return _ideal_mhd_verify_invariants(model, u, atol, rtol)
end

function _ideal_mhd_verify_invariants(
        model::IdealMHD{T},
        u::Vector{T},
        atol::T,
        rtol::T;
        eval_model::AbstractFieldModel = model
) where {T}
    û, mult = _normalize_state(u)
    iszero(mult) && return true, _zero_ideal_invariant_errors(model)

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
    bx = field_view(uf, lay, :bx)
    by = field_view(uf, lay, :by)
    p = field_view(uf, lay, :p)

    r_vx = field_view(rf, lay, :vx)
    r_vy = field_view(rf, lay, :vy)
    r_bx = field_view(rf, lay, :bx)
    r_by = field_view(rf, lay, :by)

    # Scale floors based on uncancelled nonlinear force terms
    dV = model.Dx * vy - vx * model.DyT
    dB = model.Dx * by - bx * model.DyT
    vx_q = model.X0T_m * vx * model.Y0_b
    vy_q = model.X0T_b * vy * model.Y0_m
    bx_q = model.X0T_m * bx * model.Y0_b
    by_q = model.X0T_b * by * model.Y0_m
    dV_q = model.X0T_m * dV * model.Y0_m
    dB_q = model.X0T_m * dB * model.Y0_m
    Wa = abs.(model.W)

    f_vx_scale = LinearAlgebra.norm(
        abs.(model.X0_m) * (Wa .* (abs.(dV_q .* vy_q) .+ abs.(dB_q .* by_q))) *
        abs.(model.Y0T_b)
    )
    f_vy_scale = LinearAlgebra.norm(
        abs.(model.X0_b) * (Wa .* (abs.(dV_q .* vx_q) .+ abs.(dB_q .* bx_q))) *
        abs.(model.Y0T_m)
    )
    f_b_q = Wa .* (abs.(vx_q .* by_q) .+ abs.(vy_q .* bx_q))
    f2_abs = abs.(model.X0_m) * f_b_q * abs.(model.Y0T_m)
    f_bx_scale = LinearAlgebra.norm(f2_abs * abs.(model.Dy))
    f_by_scale = LinearAlgebra.norm(abs.(model.DxT) * f2_abs)

    rvx_eff = max(convert(T, LinearAlgebra.norm(r_vx)), convert(T, f_vx_scale))
    rvy_eff = max(convert(T, LinearAlgebra.norm(r_vy)), convert(T, f_vy_scale))
    rbx_eff = max(convert(T, LinearAlgebra.norm(r_bx)), convert(T, f_bx_scale))
    rby_eff = max(convert(T, LinearAlgebra.norm(r_by)), convert(T, f_by_scale))

    # Energy rate: dE/dt = V' * r_V + B' * r_B
    e_num = convert(
        T,
        abs(
            LinearAlgebra.dot(vx, r_vx) + LinearAlgebra.dot(vy, r_vy) +
            LinearAlgebra.dot(bx, r_bx) + LinearAlgebra.dot(by, r_by)
        )
    )
    e_den = convert(
        T,
        LinearAlgebra.norm(vx) * rvx_eff + LinearAlgebra.norm(vy) * rvy_eff +
        LinearAlgebra.norm(bx) * rbx_eff + LinearAlgebra.norm(by) * rby_eff
    )
    e_ok = _check_scaled_tol(e_num, e_den, mult_rate, atol, rtol)
    energy = convert(T, iszero(e_den) ? e_num : e_num / e_den)

    # Cross helicity rate: dH_c/dt = B' * r_V + V' * r_B (on weakly div-free B)
    mbx = model.M_mx * bx * model.M_byT
    mby = model.M_bx * by * model.M_myT
    div_b_state = convert(T, LinearAlgebra.norm(model.DxT * mbx + mby * model.Dy))
    div_b_scale = convert(
        T,
        LinearAlgebra.norm(model.DxT) * LinearAlgebra.norm(mbx) +
        LinearAlgebra.norm(mby) * LinearAlgebra.norm(model.Dy)
    )
    b_is_divfree = _check_scaled_tol(div_b_state, div_b_scale, mult, atol, rtol)

    ch_raw = LinearAlgebra.dot(bx, r_vx) + LinearAlgebra.dot(by, r_vy) +
             LinearAlgebra.dot(vx, r_bx) + LinearAlgebra.dot(vy, r_by)
    if !b_is_divfree
        # Remove the -P' * (G' * M1 * B) pressure work when B is not weakly divergence-free
        gp_x = model.M_mx * (model.Dx * p) * model.M_byT
        gp_y = model.M_bx * (p * model.DyT) * model.M_myT
        ch_raw += LinearAlgebra.dot(bx, gp_x) + LinearAlgebra.dot(by, gp_y)
    end
    ch_num = convert(T, abs(ch_raw))
    ch_den = convert(
        T,
        LinearAlgebra.norm(bx) * rvx_eff + LinearAlgebra.norm(by) * rvy_eff +
        LinearAlgebra.norm(vx) * rbx_eff + LinearAlgebra.norm(vy) * rby_eff
    )
    ch_ok = _check_scaled_tol(ch_num, ch_den, mult_rate, atol, rtol)
    cross_helicity = convert(T, iszero(ch_den) ? ch_num : ch_num / ch_den)

    # Weak div B rate: d/dt (G' * M1 * B) = G' * r_B == 0
    div_b_rate = model.DxT * r_bx + r_by * model.Dy
    db_num = convert(T, LinearAlgebra.norm(div_b_rate))
    db_den = convert(
        T,
        LinearAlgebra.norm(model.DxT) * rbx_eff + rby_eff * LinearAlgebra.norm(model.Dy)
    )
    db_ok = _check_scaled_tol(db_num, db_den, mult_lin, atol, rtol)
    div_b = convert(T, iszero(db_den) ? db_num : db_num / db_den)

    all_ok = e_ok && ch_ok && db_ok
    if model.periodic
        fx_num = convert(T, abs(LinearAlgebra.dot(model.e1x_const, r_bx)))
        fx_den = convert(T, LinearAlgebra.norm(model.e1x_const) * rbx_eff)
        fy_num = convert(T, abs(LinearAlgebra.dot(model.e1y_const, r_by)))
        fy_den = convert(T, LinearAlgebra.norm(model.e1y_const) * rby_eff)
        all_ok &= _check_scaled_tol(fx_num, fx_den, mult_lin, atol, rtol) &&
                  _check_scaled_tol(fy_num, fy_den, mult_lin, atol, rtol)
        magnetic_flux_x = convert(T, iszero(fx_den) ? fx_num : fx_num / fx_den)
        magnetic_flux_y = convert(T, iszero(fy_den) ? fy_num : fy_num / fy_den)
        return all_ok, (; energy, cross_helicity, div_b, magnetic_flux_x, magnetic_flux_y)
    else
        return all_ok, (; energy, cross_helicity, div_b)
    end
end

# ---------------------------------------------------------------------------
# IdealMHDPreconditioner: block-diagonal KroneckerMass + PoissonSolvers Schur
# ---------------------------------------------------------------------------

struct _IdealMHDPrecondWorkspace{T, W1X, W1Y}
    work_v1x::W1X
    work_v1y::W1Y
    rhs_p::Matrix{T}
    p_sol::Matrix{T}
end

@doc raw"""
    IdealMHDPreconditioner(model::IdealMHD{T})

Block-diagonal `KroneckerMass` and exact `PoissonSolvers.PoissonSolverSpline` pressure-Schur
right preconditioner for the midpoint or Runge–Kutta stage DAE Jacobian pencil
``\mathbb{M}_{\mathrm{sys}} - c\,\partial r/\partial u`` of [`IdealMHD`](@ref).

Inverts the velocity and magnetic 1-form mass blocks via `SimpleSplines.mass_solve!` on
`M1x`, `M1y`, and inverts the exact pressure Schur complement
``S = c^2 G^\top \mathbb{M}_1 G = c^2 \mathbb{K}_0`` via `PoissonSolverSpline(dr.V0)`
(handling the periodic pressure Lagrange multiplier ``\lambda`` and zero-mean gauge
analytically via ``\iota_0``).

Implements `GeometricSolvers.refresh!` (both the five-argument `Newton`/`GMRES` callback
`refresh!(pc, prob, x, Fx, p)` and the standalone `refresh!(pc, u, c)`) and
`GeometricSolvers.apply_preconditioner!(z, pc, r)`. Owns its own mass operators, Poisson
solver, and workspaces so `apply_preconditioner!` allocates zero bytes on `Vector{T}` and
`SubArray` views on uniform periodic and homogeneous Dirichlet meshes. One instance belongs
to one task.
"""
mutable struct IdealMHDPreconditioner{
    T,
    M1X <: SimpleSplines.KroneckerMass{T, 2},
    M1Y <: SimpleSplines.KroneckerMass{T, 2},
    PS,
    WK <: _IdealMHDPrecondWorkspace{T}
}
    model::IdealMHD{T}
    M1x_op::M1X
    M1y_op::M1Y
    poisson_solver::PS
    c::T
    ready::Bool
    work::WK
end

function IdealMHDPreconditioner(model::IdealMHD{T}) where {T}
    dr = model.complex
    M1x_op = SimpleSplines.mass_operator(dr.Q1[1])
    M1y_op = SimpleSplines.mass_operator(dr.Q1[2])
    ps = PoissonSolvers.PoissonSolverSpline(dr.V0)
    nx0, ny0 = size(dr.V0)
    w1x = SimpleSplines.mass_workspace(M1x_op, T)
    w1y = SimpleSplines.mass_workspace(M1y_op, T)
    work = _IdealMHDPrecondWorkspace{T, typeof(w1x), typeof(w1y)}(
        w1x,
        w1y,
        Matrix{T}(undef, nx0, ny0),
        Matrix{T}(undef, nx0, ny0)
    )
    return IdealMHDPreconditioner{
        T, typeof(M1x_op), typeof(M1y_op), typeof(ps), typeof(work)
    }(
        model, M1x_op, M1y_op, ps, zero(T), false, work
    )
end

Base.eltype(::IdealMHDPreconditioner{T}) where {T} = T
Base.eltype(::Type{<:IdealMHDPreconditioner{T}}) where {T} = T

@noinline function _throw_ideal_pc_c(@nospecialize(c), ::Type{T}) where {T}
    throw(ArgumentError(
        "refresh!: c must be a finite positive Real representable in $T (not Bool), got $(repr(c))"))
end

@noinline function _throw_ideal_pc_alias()
    throw(ArgumentError("apply_preconditioner!: z must not alias r"))
end

function GeometricSolvers.refresh!(
        pc::IdealMHDPreconditioner{T}, u::AbstractVector, c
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
        pc::IdealMHDPreconditioner{T}, prob, x::AbstractVector, Fx, p
) where {T}
    if !(hasproperty(p, :model) && hasproperty(p, :u_prev) && hasproperty(p, :dt))
        _throw_pc_params()
    end
    p.model === pc.model || _throw_pc_model_mismatch()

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

function _apply_ideal_precond!(
        z::AbstractVector{T},
        pc::IdealMHDPreconditioner{T},
        model::IdealMHD{T},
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
    r_bx = field_view(rf, lay, :bx)
    r_by = field_view(rf, lay, :by)
    r_p = field_view(rf, lay, :p)

    z_vx = field_view(zf, lay, :vx)
    z_vy = field_view(zf, lay, :vy)
    z_bx = field_view(zf, lay, :bx)
    z_by = field_view(zf, lay, :by)
    z_p = field_view(zf, lay, :p)

    # Magnetic block: exact KroneckerMass inverse
    SimpleSplines.mass_solve!(z_bx, pc.M1x_op, r_bx, w.work_v1x)
    SimpleSplines.mass_solve!(z_by, pc.M1y_op, r_by, w.work_v1y)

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
        @. w.rhs_p = w.rhs_p + shift * model.iota0
        PoissonSolvers.solve!(w.p_sol, pc.poisson_solver, w.rhs_p)
        p_sol_mean = convert(T, LinearAlgebra.dot(model.iota0, w.p_sol)) / model.area
        @. w.p_sol = w.p_sol - p_sol_mean
        @. z_p = (w.p_sol * inv_c) * inv_c + p_bar
        @inbounds z[n] = δλ
    else
        PoissonSolvers.solve!(w.p_sol, pc.poisson_solver, w.rhs_p)
        @. z_p = (w.p_sol * inv_c) * inv_c
    end

    # Velocity back-substitution: dV = M1 \ r_V - (1 / c) * G * p_sol
    SimpleSplines.mass_solve!(z_vx, pc.M1x_op, r_vx, w.work_v1x)
    LinearAlgebra.mul!(z_vx, model.Dx, w.p_sol, -inv_c, one(T))
    SimpleSplines.mass_solve!(z_vy, pc.M1y_op, r_vy, w.work_v1y)
    LinearAlgebra.mul!(z_vy, w.p_sol, model.DyT, -inv_c, one(T))
    return z
end

function GeometricSolvers.apply_preconditioner!(
        z::AbstractVector, pc::IdealMHDPreconditioner{T}, r::AbstractVector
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
    return _apply_ideal_precond!(z, pc, pc.model, r)
end

# ---------------------------------------------------------------------------
# Benchmark initial conditions for 2D Ideal MHD
# ---------------------------------------------------------------------------

function _ideal_domain_extents(model::IdealMHD{T}) where {T}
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
        ux::AbstractMatrix{T}, uy::AbstractMatrix{T}, model::IdealMHD{T}
) where {T}
    mux = model.M_mx * ux * model.M_byT
    muy = model.M_bx * uy * model.M_myT
    rhs = model.DxT * mux + muy * model.Dy
    phi = Matrix{T}(undef, size(model.complex.V0))
    PoissonSolvers.solve!(phi, model.poisson_solver, rhs)
    ux .-= model.Dx * phi
    uy .-= phi * model.DyT
    return nothing
end

function _assemble_ideal_state(
        model::IdealMHD{T},
        vx_fn,
        vy_fn,
        bx_fn,
        by_fn,
        p_fn;
        b_from_potential_fn = nothing
) where {T}
    dr = model.complex
    lay = model.layout
    u = zeros(T, state_length(model))
    uf = view(u, 1:length(lay))

    vx = field_view(uf, lay, :vx)
    vy = field_view(uf, lay, :vy)
    bx = field_view(uf, lay, :bx)
    by = field_view(uf, lay, :by)
    p = field_view(uf, lay, :p)

    n1x = length(vx)
    v_coeffs = SimpleSplines.project_1form(dr, vx_fn, vy_fn)
    copyto!(vx, reshape(view(v_coeffs, 1:n1x), size(vx)))
    copyto!(vy, reshape(view(v_coeffs, (n1x + 1):length(v_coeffs)), size(vy)))
    _project_weak_divfree!(vx, vy, model)

    if b_from_potential_fn === nothing
        b_coeffs = SimpleSplines.project_1form(dr, bx_fn, by_fn)
        copyto!(bx, reshape(view(b_coeffs, 1:n1x), size(bx)))
        copyto!(by, reshape(view(b_coeffs, (n1x + 1):length(b_coeffs)), size(by)))
        _project_weak_divfree!(bx, by, model)
    else
        # Exact weak curl B = M1 \ (C' * f2(A)) so G' * M1 * B == 0 identically
        qx2, qy2 = SimpleSplines.quadratures(dr.Q2)
        xs = SimpleSplines.quadrature_nodes(qx2)
        ys = SimpleSplines.quadrature_nodes(qy2)
        A_q = Matrix{T}(undef, length(xs), length(ys))
        for j in eachindex(ys), i in eachindex(xs)

            A_q[i, j] = convert(T, b_from_potential_fn(xs[i], ys[j]))
        end
        f2 = model.X0_m * (model.W .* A_q) * model.Y0T_m
        rhs_bx = -f2 * model.Dy
        rhs_by = model.DxT * f2
        copyto!(bx, model.M1x_op \ rhs_bx)
        copyto!(by, model.M1y_op \ rhs_by)
    end

    p_coeffs = SimpleSplines.project_0form(dr, p_fn)
    copyto!(p, reshape(p_coeffs, size(p)))
    project_constraints!(u, model)
    return u
end

@doc raw"""
    alfven_wave_ideal_mhd(model::IdealMHD{T};
                          B0 = one(T), amplitude = one(T), P0 = T(0.1)) -> Vector{T}

Construct the 2D shear Alfvén wave initial state on `model`:

```math
V(x, y) = \bigl(0,\; A \sin(2\pi (x - x_{\min}) / L_x)\bigr), \qquad
B(x, y) = \bigl(B_0,\; A \sin(2\pi (x - x_{\min}) / L_x)\bigr), \qquad
P(x, y) = P_0,
```

projected onto the de Rham complex with weak divergence projection and
[`project_constraints!`](@ref).
"""
function alfven_wave_ideal_mhd(
        model::IdealMHD{T};
        B0 = one(T),
        amplitude = one(T),
        P0 = convert(T, 0.1)
) where {T}
    B0_T = _validate_bench_real("alfven_wave_ideal_mhd", "B0", B0, T)
    A_T = _validate_bench_real("alfven_wave_ideal_mhd", "amplitude", amplitude, T)
    P0_T = _validate_bench_real("alfven_wave_ideal_mhd", "P0", P0, T)
    xmin, xmax, _, _ = _ideal_domain_extents(model)
    kx = convert(T, 2π) / (xmax - xmin)
    return _assemble_ideal_state(
        model,
        (x, y) -> zero(T),
        (x, y) -> A_T * sin(kx * (convert(T, x) - xmin)),
        (x, y) -> B0_T,
        (x, y) -> A_T * sin(kx * (convert(T, x) - xmin)),
        (x, y) -> P0_T
    )
end

@doc raw"""
    orszag_tang_ideal_mhd(model::IdealMHD{T}; P0 = T(0.1)) -> Vector{T}

Construct the 2D incompressible Orszag–Tang vortex initial state on `model` (rescaled to the
domain of `model`, matching ``\Omega = [0, 2\pi]^2``):

```math
V(x, y) = (2 \cos \tilde{y},\; -2 \sin \tilde{x}), \qquad
B(x, y) = (-2 \sin(2\tilde{y}),\; -2 \sin \tilde{x}), \qquad
P(x, y) = P_0,
```

projected onto the de Rham complex with weak divergence projection and
[`project_constraints!`](@ref).
"""
function orszag_tang_ideal_mhd(
        model::IdealMHD{T};
        P0 = convert(T, 0.1)
) where {T}
    P0_T = _validate_bench_real("orszag_tang_ideal_mhd", "P0", P0, T)
    xmin, xmax, ymin, ymax = _ideal_domain_extents(model)
    two_pi = convert(T, 2π)
    sx = two_pi / (xmax - xmin)
    sy = two_pi / (ymax - ymin)
    two = convert(T, 2)
    return _assemble_ideal_state(
        model,
        (x, y) -> two * cos(sy * (convert(T, y) - ymin)),
        (x, y) -> -two * sin(sx * (convert(T, x) - xmin)),
        (x, y) -> -two * sin(two * sy * (convert(T, y) - ymin)),
        (x, y) -> -two * sin(sx * (convert(T, x) - xmin)),
        (x, y) -> P0_T
    )
end

@doc raw"""
    loop_advection_ideal_mhd(model::IdealMHD{T};
                             variant = :smooth,
                             A0 = T(1e-3),
                             R = T(0.3),
                             vx = T(2),
                             vy = variant === :smooth ? T(2) : T(1),
                             P0 = T(0.1)) -> Vector{T}

Construct the 2D magnetic loop advection initial state on `model` with constant advection
velocity ``(v_x, v_y)`` and magnetic field ``B`` obtained from the exact weak curl of the
magnetic vector potential ``A(x, y)`` so ``G^\top \mathbb{M}_1 B = 0`` identically:

- `variant = :smooth`: ``A(x, y) = A_0 \exp(\cos(\pi \xi) + \cos(\pi \eta))`` with normalized
  coordinates ``(\xi, \eta) \in [-1, 1]^2``.
- `variant = :cone`: ``A(x, y) = A_0 \max(R - \sqrt{(x - x_c)^2 + (y - y_c)^2}, 0)``
  centered at the domain midpoint ``(x_c, y_c)``.

Throws `ArgumentError` for unknown `variant` or invalid parameters.
"""
function loop_advection_ideal_mhd(
        model::IdealMHD{T};
        variant::Symbol = :smooth,
        A0 = convert(T, 1e-3),
        R = convert(T, 0.3),
        vx = convert(T, 2),
        vy = variant === :smooth ? convert(T, 2) : convert(T, 1),
        P0 = convert(T, 0.1)
) where {T}
    if variant !== :smooth && variant !== :cone
        throw(ArgumentError(
            "loop_advection_ideal_mhd: unknown variant $(repr(variant)), expected :smooth or :cone"))
    end
    A0_T = _validate_bench_real("loop_advection_ideal_mhd", "A0", A0, T)
    R_T = _validate_bench_real("loop_advection_ideal_mhd", "R", R, T; positive = true)
    vx_T = _validate_bench_real("loop_advection_ideal_mhd", "vx", vx, T)
    vy_T = _validate_bench_real("loop_advection_ideal_mhd", "vy", vy, T)
    P0_T = _validate_bench_real("loop_advection_ideal_mhd", "P0", P0, T)

    xmin, xmax, ymin, ymax = _ideal_domain_extents(model)
    Lx = xmax - xmin
    Ly = ymax - ymin
    xc = (xmin + xmax) / convert(T, 2)
    yc = (ymin + ymax) / convert(T, 2)
    pi_T = convert(T, π)

    A_fn = if variant === :smooth
        (x, y) -> begin
            xi = convert(T, 2) * (convert(T, x) - xc) / Lx
            eta = convert(T, 2) * (convert(T, y) - yc) / Ly
            A0_T * exp(cos(pi_T * xi) + cos(pi_T * eta))
        end
    else
        (x, y) -> begin
            r = hypot(convert(T, x) - xc, convert(T, y) - yc)
            A0_T * max(R_T - r, zero(T))
        end
    end

    return _assemble_ideal_state(
        model,
        (x, y) -> vx_T,
        (x, y) -> vy_T,
        nothing,
        nothing,
        (x, y) -> P0_T;
        b_from_potential_fn = A_fn
    )
end

@doc raw"""
    current_sheet_ideal_mhd(model::IdealMHD{T};
                            variant = :smooth,
                            V0 = T(0.1),
                            beta = T(10),
                            P0 = T(0.1)) -> Vector{T}

Construct the 2D double current sheet initial state on `model` (rescaled to the domain of
`model`, matching ``\Omega = [0, 2]^2`` with sheet transitions at ``x_1 = 0.5, x_2 = 1.5``):

```math
V(x, y) = (V_0 \sin(\pi \tau),\, 0), \qquad B^x = 0, \qquad P = P_0,
```

with ``B^y`` equal to ``\pm 1`` (`variant = :sharp`) or periodic ``\pm \tanh(\beta (s - x_{1,2}))``
(`variant = :smooth`), projected onto the de Rham complex with weak divergence projection
and [`project_constraints!`](@ref). Throws `ArgumentError` for unknown `variant` or invalid
parameters.
"""
function current_sheet_ideal_mhd(
        model::IdealMHD{T};
        variant::Symbol = :smooth,
        V0 = convert(T, 0.1),
        beta = convert(T, 10),
        P0 = convert(T, 0.1)
) where {T}
    if variant !== :smooth && variant !== :sharp
        throw(ArgumentError(
            "current_sheet_ideal_mhd: unknown variant $(repr(variant)), expected :smooth or :sharp"))
    end
    V0_T = _validate_bench_real("current_sheet_ideal_mhd", "V0", V0, T)
    beta_T = _validate_bench_real(
        "current_sheet_ideal_mhd", "beta", beta, T; positive = true)
    P0_T = _validate_bench_real("current_sheet_ideal_mhd", "P0", P0, T)

    xmin, xmax, ymin, ymax = _ideal_domain_extents(model)
    Lx = xmax - xmin
    Ly = ymax - ymin
    two = convert(T, 2)
    pi_T = convert(T, π)
    half = convert(T, 0.5)
    three_half = convert(T, 1.5)

    by_fn = if variant === :sharp
        (x, y) -> begin
            s = mod(two * (convert(T, x) - xmin) / Lx, two)
            (half <= s && s < three_half) ? one(T) : -one(T)
        end
    else
        (x, y) -> begin
            s = mod(two * (convert(T, x) - xmin) / Lx, two)
            s < one(T) ? tanh(beta_T * (s - half)) : -tanh(beta_T * (s - three_half))
        end
    end

    return _assemble_ideal_state(
        model,
        (x, y) -> V0_T * sin(pi_T * two * (convert(T, y) - ymin) / Ly),
        (x, y) -> zero(T),
        (x, y) -> zero(T),
        by_fn,
        (x, y) -> P0_T
    )
end
