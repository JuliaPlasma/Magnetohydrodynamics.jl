using Test
using LinearAlgebra
using Random
using SparseArrays
using ForwardDiff
using SimpleSplines
using PoissonSolvers
using GeometricBase
using GeometricSolvers
using Magnetohydrodynamics

struct _IdealOffsetVec{T} <: AbstractVector{T}
    data::Vector{T}
end
Base.size(v::_IdealOffsetVec) = size(v.data)
Base.axes(v::_IdealOffsetVec) = (0:(length(v.data) - 1),)
Base.getindex(v::_IdealOffsetVec, i::Int) = v.data[i + 1]
Base.setindex!(v::_IdealOffsetVec, x, i::Int) = (v.data[i + 1] = x)

_ideal_alloc_ctrl(f::F, x::X) where {F, X} = (f(x); @allocated f(x))

function _ideal_alloc_mass!(out::O, model::M, u::U) where {O, M, U}
    mass_apply!(out, model, u)
    return @allocated mass_apply!(out, model, u)
end

function _ideal_alloc_residual!(out::O, model::M, u::U) where {O, M, U}
    residual!(out, model, u)
    return @allocated residual!(out, model, u)
end

function _ideal_alloc_jvp!(out::O, model::M, u::U, v::V) where {O, M, U, V}
    jvp!(out, model, u, v)
    return @allocated jvp!(out, model, u, v)
end

function _ideal_alloc_project!(u::U, model::M) where {U, M}
    project_constraints!(u, model)
    return @allocated project_constraints!(u, model)
end

function _ideal_alloc_pc!(z::Z, pc::P, r::R) where {Z, P, R}
    GeometricSolvers.apply_preconditioner!(z, pc, r)
    return @allocated GeometricSolvers.apply_preconditioner!(z, pc, r)
end

struct _IdealJVPTag end

function _forwarddiff_jvp(@nospecialize(model), u::Vector{T}, v::Vector{T}) where {T}
    n = state_length(model)
    u_dual = [ForwardDiff.Dual{_IdealJVPTag}(u[i], v[i]) for i in 1:n]
    r_dual = Vector{eltype(u_dual)}(undef, n)
    residual!(r_dual, model, u_dual)
    return T[ForwardDiff.partials(r_dual[i], 1) for i in 1:n]
end

function _dense_midpoint_pencil(@nospecialize(model), u::Vector{T}, c::T) where {T}
    n = state_length(model)
    A = Matrix{T}(undef, n, n)
    e = zeros(T, n)
    m_col = Vector{T}(undef, n)
    j_col = Vector{T}(undef, n)
    for k in 1:n
        e[k] = one(T)
        mass_apply!(m_col, model, e)
        jvp!(j_col, model, u, e)
        e[k] = zero(T)
        @inbounds for i in 1:n
            A[i, k] = m_col[i] - c * j_col[i]
        end
    end
    return A
end

# Helper to build a weakly divergence-free random state satisfying project_constraints!.
function _random_divfree_state(model::IdealMHD{T}, rng::AbstractRNG;
        guide_bx::T = zero(T), guide_by::T = zero(T)) where {T}
    dr = model.complex
    lay = layout(model)
    n = state_length(model)
    u = zeros(T, n)
    uf = view(u, 1:length(lay))

    vx = field_view(uf, lay, :vx)
    vy = field_view(uf, lay, :vy)
    bx = field_view(uf, lay, :bx)
    by = field_view(uf, lay, :by)
    p = field_view(uf, lay, :p)

    # Generate weakly divergence-free fields via exact weak curl: M1 * U = C' * M2 * a
    M1x_op = SimpleSplines.mass_operator(dr.Q1[1])
    M1y_op = SimpleSplines.mass_operator(dr.Q1[2])
    M2 = SimpleSplines.mixed_matrix(dr.Q2)

    a_v = randn(rng, T, size(dr.V2))
    rhs_v = dr.C' * (M2 * vec(a_v))
    n1x = length(vx)
    copyto!(vx, M1x_op \ reshape(rhs_v[1:n1x], size(vx)))
    copyto!(vy, M1y_op \ reshape(rhs_v[(n1x + 1):end], size(vy)))

    a_b = randn(rng, T, size(dr.V2))
    rhs_b = dr.C' * (M2 * vec(a_b))
    copyto!(bx, M1x_op \ reshape(rhs_b[1:n1x], size(bx)))
    copyto!(by, M1y_op \ reshape(rhs_b[(n1x + 1):end], size(by)))

    if has_gauge(model) && (!iszero(guide_bx) || !iszero(guide_by))
        qx1x, qy1x = SimpleSplines.quadratures(dr.Q1[1])
        qx1y, qy1y = SimpleSplines.quadratures(dr.Q1[2])
        ι1x = SimpleSplines.basis_integrals(qx1x) *
              transpose(SimpleSplines.basis_integrals(qy1x))
        ι1y = SimpleSplines.basis_integrals(qx1y) *
              transpose(SimpleSplines.basis_integrals(qy1y))
        bx .+= guide_bx .* (M1x_op \ ι1x)
        by .+= guide_by .* (M1y_op \ ι1y)
    end

    randn!(rng, p)
    project_constraints!(u, model)
    return u
end

# Corrupted JVP wrapper for verify_structure negative tests.
struct _CorruptedIdealJVP{M <: IdealMHD} <: AbstractFieldModel
    inner::M
end
Magnetohydrodynamics.field_space(m::_CorruptedIdealJVP) = field_space(m.inner)
Magnetohydrodynamics.layout(m::_CorruptedIdealJVP) = layout(m.inner)
Magnetohydrodynamics.state_length(m::_CorruptedIdealJVP) = state_length(m.inner)
Magnetohydrodynamics.has_gauge(m::_CorruptedIdealJVP) = has_gauge(m.inner)
function Magnetohydrodynamics.mass_apply!(out, m::_CorruptedIdealJVP, u)
    mass_apply!(out, m.inner, u)
end
Magnetohydrodynamics.residual!(r, m::_CorruptedIdealJVP, u) = residual!(r, m.inner, u)
GeometricBase.invariants(m::_CorruptedIdealJVP, u) = invariants(m.inner, u)
function Magnetohydrodynamics.jvp!(Jv, m::_CorruptedIdealJVP, u, v)
    jvp!(Jv, m.inner, u, v)
    T = eltype(Jv)
    Jv .*= T(1.2)
    Jv .+= T(0.05) .* v
    return Jv
end

# Flipped Lorentz sign wrapper (+<dB, B ^ alpha> -> -<dB, B ^ alpha>) for verify_structure.
struct _FlippedLorentzIdeal{M <: IdealMHD} <: AbstractFieldModel
    inner::M
end
Magnetohydrodynamics.field_space(m::_FlippedLorentzIdeal) = field_space(m.inner)
Magnetohydrodynamics.layout(m::_FlippedLorentzIdeal) = layout(m.inner)
Magnetohydrodynamics.state_length(m::_FlippedLorentzIdeal) = state_length(m.inner)
Magnetohydrodynamics.has_gauge(m::_FlippedLorentzIdeal) = has_gauge(m.inner)
function Magnetohydrodynamics.mass_apply!(out, m::_FlippedLorentzIdeal, u)
    mass_apply!(out, m.inner, u)
end
GeometricBase.invariants(m::_FlippedLorentzIdeal, u) = invariants(m.inner, u)
function Magnetohydrodynamics.residual!(r, m::_FlippedLorentzIdeal, u)
    # Flip sign on the Lorentz term by calling residual! and subtracting 2x the Lorentz term.
    residual!(r, m.inner, u)
    T = eltype(r)
    lay = layout(m.inner)
    nf = length(lay)
    uf = view(u, 1:nf)
    rf = view(r, 1:nf)
    bx = field_view(uf, lay, :bx)
    by = field_view(uf, lay, :by)
    rvx = field_view(rf, lay, :vx)
    rvy = field_view(rf, lay, :vy)
    dr = m.inner.complex
    dB = -bx * transpose(dr.Dy) + dr.Dx * by
    bx_q = m.inner.X0T_m * bx * m.inner.Y0_b
    by_q = m.inner.X0T_b * by * m.inner.Y0_m
    dB_q = m.inner.X0T_m * dB * m.inner.Y0_m
    W = m.inner.W
    # Original Lorentz in rvx is -dB*by, in rvy is +dB*bx; flipping adds +2*dB*by and -2*dB*bx
    rvx .+= T(2) .* (m.inner.X0_m * (W .* (dB_q .* by_q)) * m.inner.Y0T_b)
    rvy .-= T(2) .* (m.inner.X0_b * (W .* (dB_q .* bx_q)) * m.inner.Y0T_m)
    return r
end
function Magnetohydrodynamics.jvp!(Jv, m::_FlippedLorentzIdeal, u, v)
    T = eltype(Jv)
    n = length(u)
    u_dual = [ForwardDiff.Dual{_IdealJVPTag}(u[i], v[i]) for i in 1:n]
    r_dual = Vector{eltype(u_dual)}(undef, n)
    residual!(r_dual, m, u_dual)
    for i in 1:n
        Jv[i] = convert(T, ForwardDiff.partials(r_dual[i], 1))
    end
    return Jv
end
function Magnetohydrodynamics._verify_invariants(
        m::_FlippedLorentzIdeal, u::Vector{T}, atol::T, rtol::T
) where {T}
    return Magnetohydrodynamics._ideal_mhd_verify_invariants(
        m.inner, u, atol, rtol; eval_model = m
    )
end

# Mismatched quadrature control: induction uses coarser quadrature (nq = (1, 1)) than momentum.
struct _MismatchedQuadIdeal{T, M <: IdealMHD{T}} <: AbstractFieldModel
    inner::M
    X0T_m_c::SparseMatrixCSC{T, Int}
    Y0_b_c::SparseMatrixCSC{T, Int}
    X0T_b_c::SparseMatrixCSC{T, Int}
    Y0_m_c::SparseMatrixCSC{T, Int}
    X0_m_c::SparseMatrixCSC{T, Int}
    Y0T_m_c::SparseMatrixCSC{T, Int}
    W_c::Matrix{T}
end

function _MismatchedQuadIdeal(inner::IdealMHD{T}) where {T}
    dr = inner.complex
    q1x_c = SimpleSplines.TensorProductQuadrature(dr.V1[1]; nq = (1, 1), dmax = 1)
    q1y_c = SimpleSplines.TensorProductQuadrature(dr.V1[2]; nq = (1, 1), dmax = 1)
    q2_c = SimpleSplines.TensorProductQuadrature(dr.V2; nq = (1, 1), dmax = 1)
    qxm, qyb = SimpleSplines.quadratures(q1x_c)
    qxb, qym = SimpleSplines.quadratures(q1y_c)
    qx2, qy2 = SimpleSplines.quadratures(q2_c)
    X0_m = SimpleSplines.basis_values(qxm, 0)
    Y0_b = SimpleSplines.basis_values(qyb, 0)
    X0_b = SimpleSplines.basis_values(qxb, 0)
    Y0_m = SimpleSplines.basis_values(qym, 0)
    W_c = Matrix{T}(SimpleSplines.quadrature_weights(qx2) *
                    transpose(SimpleSplines.quadrature_weights(qy2)))
    return _MismatchedQuadIdeal{T, typeof(inner)}(
        inner,
        SparseMatrixCSC(transpose(X0_m)),
        Y0_b,
        SparseMatrixCSC(transpose(X0_b)),
        Y0_m,
        X0_m,
        SparseMatrixCSC(transpose(Y0_m)),
        W_c
    )
end
Base.eltype(::_MismatchedQuadIdeal{T}) where {T} = T
Magnetohydrodynamics.field_space(m::_MismatchedQuadIdeal) = field_space(m.inner)
Magnetohydrodynamics.layout(m::_MismatchedQuadIdeal) = layout(m.inner)
Magnetohydrodynamics.state_length(m::_MismatchedQuadIdeal) = state_length(m.inner)
Magnetohydrodynamics.has_gauge(m::_MismatchedQuadIdeal) = has_gauge(m.inner)
function Magnetohydrodynamics.mass_apply!(out, m::_MismatchedQuadIdeal, u)
    mass_apply!(out, m.inner, u)
end
function Magnetohydrodynamics.project_constraints!(u, m::_MismatchedQuadIdeal)
    project_constraints!(u, m.inner)
end
GeometricBase.invariants(m::_MismatchedQuadIdeal, u) = invariants(m.inner, u)
function Magnetohydrodynamics.residual!(r, m::_MismatchedQuadIdeal, u)
    residual!(r, m.inner, u)
    lay = layout(m.inner)
    nf = length(lay)
    uf = view(u, 1:nf)
    rf = view(r, 1:nf)
    vx = field_view(uf, lay, :vx)
    vy = field_view(uf, lay, :vy)
    bx = field_view(uf, lay, :bx)
    by = field_view(uf, lay, :by)
    rbx = field_view(rf, lay, :bx)
    rby = field_view(rf, lay, :by)

    vx_q = m.X0T_m_c * vx * m.Y0_b_c
    vy_q = m.X0T_b_c * vy * m.Y0_m_c
    bx_q = m.X0T_m_c * bx * m.Y0_b_c
    by_q = m.X0T_b_c * by * m.Y0_m_c
    f2_c = m.X0_m_c * (m.W_c .* (vx_q .* by_q .- vy_q .* bx_q)) * m.Y0T_m_c
    dr = m.inner.complex
    rbx .= -f2_c * dr.Dy
    rby .= transpose(dr.Dx) * f2_c
    return r
end
function Magnetohydrodynamics.jvp!(Jv, m::_MismatchedQuadIdeal, u, v)
    jvp!(Jv, m.inner, u, v)
    lay = layout(m.inner)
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
    jbx = field_view(jf, lay, :bx)
    jby = field_view(jf, lay, :by)

    vx_q = m.X0T_m_c * vx * m.Y0_b_c
    vy_q = m.X0T_b_c * vy * m.Y0_m_c
    bx_q = m.X0T_m_c * bx * m.Y0_b_c
    by_q = m.X0T_b_c * by * m.Y0_m_c
    dvx_q = m.X0T_m_c * dvx * m.Y0_b_c
    dvy_q = m.X0T_b_c * dvy * m.Y0_m_c
    dbx_q = m.X0T_m_c * dbx * m.Y0_b_c
    dby_q = m.X0T_b_c * dby * m.Y0_m_c
    df2_c = m.X0_m_c *
            (m.W_c .* (dvx_q .* by_q .+ vx_q .* dby_q .-
                       dvy_q .* bx_q .- vy_q .* dbx_q)) * m.Y0T_m_c
    dr = m.inner.complex
    jbx .= -df2_c * dr.Dy
    jby .= transpose(dr.Dx) * df2_c
    return Jv
end

@testset "IdealMHD construction, layout, and boundary validation" begin
    for T in (Float64, Float32)
        for p in 1:4
            V0_per = BSplineBasis(UniformMesh(6, zero(T) .. T(2π)), p, Periodic()) ⊗
                     BSplineBasis(UniformMesh(5, zero(T) .. T(2π)), p, Periodic())
            dr_per = DeRhamComplex(V0_per; form = :curl)
            m_per = IdealMHD(dr_per)
            m_per2 = IdealMHD(V0_per)

            @test m_per isa AbstractFieldModel
            @test eltype(m_per) === T
            @test eltype(typeof(m_per)) === T
            @test dynamical_fields(m_per) == (:vx, :vy, :bx, :by)
            @test algebraic_fields(m_per) == (:p,)
            @test has_gauge(m_per) === true
            @test state_length(m_per) == length(layout(m_per)) + 1
            @test state_length(m_per2) == state_length(m_per)
            @test field_space(m_per) isa MultiFieldSpace{T}
            @test SimpleSplines.quadrature_nodes(field_space(m_per)[:vx].quadrature) ==
                  SimpleSplines.quadrature_nodes(dr_per.Q2)
            @test SimpleSplines.quadrature_nodes(field_space(m_per)[:vy].quadrature) ==
                  SimpleSplines.quadrature_nodes(dr_per.Q2)

            V0_dir = BSplineBasis(UniformMesh(6, zero(T) .. one(T)), p, Dirichlet()) ⊗
                     BSplineBasis(UniformMesh(5, zero(T) .. T(1.5)), p, Dirichlet())
            m_dir = IdealMHD(V0_dir)
            @test eltype(m_dir) === T
            @test dynamical_fields(m_dir) == (:vx, :vy, :bx, :by)
            @test algebraic_fields(m_dir) == (:p,)
            @test has_gauge(m_dir) === false
            @test state_length(m_dir) == length(layout(m_dir))

            # Explicit custom nq forwarded cleanly (both scalar and 2-tuple)
            m_nq = IdealMHD(V0_per; nq = (p + 2, p + 3))
            @test state_length(m_nq) == state_length(m_per)
            @test size(m_nq.W) == (6 * (p + 2), 5 * (p + 3))
            m_nq_scalar = IdealMHD(V0_per; nq = p + 2)
            @test size(m_nq_scalar.W) == (6 * (p + 2), 5 * (p + 2))
        end

        # Reject invalid nq
        V0_nq = BSplineBasis(UniformMesh(5, zero(T) .. one(T)), 2, Periodic()) ⊗
                BSplineBasis(UniformMesh(5, zero(T) .. one(T)), 2, Periodic())
        for bad_nq in (true, false, 0, -1, (2,), (2, 0), (true, 2), (2, false), "3")
            @test_throws r"^ArgumentError: IdealMHD: nq" IdealMHD(V0_nq; nq = bad_nq)
        end

        # Reject form = :div
        V0 = BSplineBasis(UniformMesh(5, zero(T) .. one(T)), 2, Periodic()) ⊗
             BSplineBasis(UniformMesh(5, zero(T) .. one(T)), 2, Periodic())
        dr_div = DeRhamComplex(V0; form = :div)
        @test_throws r"^ArgumentError: IdealMHD: DeRhamComplex must have form === :curl" IdealMHD(dr_div)

        # Reject Free() and unsupported mixed boundary conditions
        for bad_V0 in (
            BSplineBasis(UniformMesh(5, zero(T) .. one(T)), 2, Free()) ⊗
            BSplineBasis(UniformMesh(5, zero(T) .. one(T)), 2, Free()),
            BSplineBasis(UniformMesh(5, zero(T) .. one(T)), 2, Periodic()) ⊗
            BSplineBasis(UniformMesh(5, zero(T) .. one(T)), 2, Dirichlet()),
            BSplineBasis(UniformMesh(5, zero(T) .. one(T)), 2, Dirichlet()) ⊗
            BSplineBasis(UniformMesh(5, zero(T) .. one(T)), 2, Periodic()),
            BSplineBasis(UniformMesh(5, zero(T) .. one(T)), 2, Periodic()) ⊗
            BSplineBasis(UniformMesh(5, zero(T) .. one(T)), 2, Free()),
            BSplineBasis(UniformMesh(5, zero(T) .. one(T)), 2, (Dirichlet(), Free())) ⊗
            BSplineBasis(UniformMesh(5, zero(T) .. one(T)), 2, Dirichlet())
        )
            dr_bad = DeRhamComplex(bad_V0; form = :curl)
            @test_throws r"^ArgumentError: IdealMHD: unsupported boundary conditions" IdealMHD(dr_bad)
            @test_throws r"^ArgumentError: IdealMHD: unsupported boundary conditions" IdealMHD(bad_V0)
        end
    end
end

@testset "IdealMHD vector guards and hostile inputs" begin
    rng = MersenneTwister(101)
    for T in (Float64, Float32)
        V0 = BSplineBasis(UniformMesh(5, zero(T) .. T(2π)), 2, Periodic()) ⊗
             BSplineBasis(UniformMesh(4, zero(T) .. T(2π)), 2, Periodic())
        m = IdealMHD(V0)
        n = state_length(m)
        u = _random_divfree_state(m, rng)
        v = randn(rng, T, n)
        out = zeros(T, n)
        sentinel = fill(T(42), n)

        # Return identity and gauge-slot zeroing / constraint projection
        out .= sentinel
        @test mass_apply!(out, m, u) === out
        @test iszero(out[end])
        @test residual!(out, m, u) === out
        @test jvp!(out, m, u, v) === out
        u_proj = copy(u)
        lay_m = layout(m)
        field_view(view(u_proj, 1:length(lay_m)), lay_m, :p) .+= T(2.5)
        u_proj[end] = T(3.7)
        @test project_constraints!(u_proj, m) === u_proj
        @test iszero(u_proj[end])
        @test abs(dot(m.iota0, field_view(view(u_proj, 1:length(lay_m)), lay_m, :p))) <=
              T(64) * eps(T) * norm(m.iota0) * max(norm(u_proj), one(T))

        # Length mismatch (DimensionMismatch) and out untouched
        short = zeros(T, n - 1)
        long = zeros(T, n + 1)
        out .= sentinel
        @test_throws r"^DimensionMismatch: mass_apply!: out has length" mass_apply!(short, m, u)
        @test_throws r"^DimensionMismatch: mass_apply!: u has length" mass_apply!(out, m, long)
        @test out == sentinel
        @test_throws r"^DimensionMismatch: residual!: r has length" residual!(short, m, u)
        @test_throws r"^DimensionMismatch: residual!: u has length" residual!(out, m, long)
        @test out == sentinel
        @test_throws r"^DimensionMismatch: jvp!: Jv has length" jvp!(short, m, u, v)
        @test_throws r"^DimensionMismatch: jvp!: u has length" jvp!(out, m, long, v)
        @test_throws r"^DimensionMismatch: jvp!: v has length" jvp!(out, m, u, short)
        @test out == sentinel
        @test_throws r"^DimensionMismatch: project_constraints!: u has length" project_constraints!(
            short, m)
        @test_throws r"^DimensionMismatch: invariants: u has length" invariants(m, long)
        @test_throws r"^DimensionMismatch: reconstruct_potential: u has length" reconstruct_potential(
            m, short)

        # Offset vectors (ArgumentError)
        u_off = _IdealOffsetVec(copy(u))
        v_off = _IdealOffsetVec(copy(v))
        out_off = _IdealOffsetVec(copy(out))
        @test_throws r"^ArgumentError: mass_apply!: out must use 1-based indexing" mass_apply!(out_off, m, u)
        @test_throws r"^ArgumentError: mass_apply!: u must use 1-based indexing" mass_apply!(out, m, u_off)
        @test_throws r"^ArgumentError: residual!: r must use 1-based indexing" residual!(out_off, m, u)
        @test_throws r"^ArgumentError: residual!: u must use 1-based indexing" residual!(out, m, u_off)
        @test_throws r"^ArgumentError: jvp!: Jv must use 1-based indexing" jvp!(out_off, m, u, v)
        @test_throws r"^ArgumentError: jvp!: u must use 1-based indexing" jvp!(out, m, u_off, v)
        @test_throws r"^ArgumentError: jvp!: v must use 1-based indexing" jvp!(out, m, u, v_off)
        @test_throws r"^ArgumentError: project_constraints!: u must use 1-based indexing" project_constraints!(
            u_off, m)
        @test_throws r"^ArgumentError: invariants: u must use 1-based indexing" invariants(m, u_off)
        @test_throws r"^ArgumentError: reconstruct_potential: u must use 1-based indexing" reconstruct_potential(
            m, u_off)

        # Aliasing (ArgumentError)
        @test_throws r"^ArgumentError: mass_apply!: output aliases input u" mass_apply!(u, m, u)
        @test_throws r"^ArgumentError: residual!: output aliases input u" residual!(u, m, u)
        @test_throws r"^ArgumentError: jvp!: output aliases input u" jvp!(u, m, u, v)
        @test_throws r"^ArgumentError: jvp!: output aliases input v" jvp!(v, m, u, v)
        buf = zeros(T, n + 2)
        @test_throws r"^ArgumentError: residual!: output aliases input u" residual!(
            view(buf, 1:n), m, view(buf, 2:(n + 1))
        )

        # Element-type / narrowing guards matching ReducedMHD
        if T === Float64
            narrow_out = zeros(Float32, n)
            @test_throws r"^ArgumentError: mass_apply!: output element type" mass_apply!(narrow_out, m, u)
            @test_throws r"^ArgumentError: residual!: output element type" residual!(narrow_out, m, u)
            @test_throws r"^ArgumentError: jvp!: output element type" jvp!(narrow_out, m, u, v)
            @test_throws r"^ArgumentError: project_constraints!: state element type" project_constraints!(
                narrow_out, m)
        else
            wide_u = Float64.(u)
            @test_throws r"^ArgumentError: mass_apply!: output element type" mass_apply!(out, m, wide_u)
            @test_throws r"^ArgumentError: residual!: output element type" residual!(out, m, wide_u)
            @test_throws r"^ArgumentError: jvp!: output element type" jvp!(out, m, wide_u, v)
            @test_throws r"^ArgumentError: project_constraints!: state element type" project_constraints!(
                wide_u, m)
            @test_throws r"^ArgumentError: invariants: u element type" invariants(m, wide_u)
            @test_throws r"^ArgumentError: reconstruct_potential: u element type" reconstruct_potential(
                m, wide_u)
        end
        @test_throws r"^ArgumentError: invariants: u element type" invariants(m, fill(true, n))
        @test_throws r"^ArgumentError: invariants: u element type" invariants(m, Complex{T}.(u))
        @test_throws r"^ArgumentError: reconstruct_potential: u element type" reconstruct_potential(
            m, Complex{T}.(u))

        # Hostile inputs: zero, -zero, subnormal, floatmin, eps, scale family, Inf, NaN
        for val in (zero(T), -zero(T), nextfloat(zero(T)), floatmin(T), eps(T), one(T))
            u_h = fill(val, n)
            mass_apply!(out, m, u_h)
            @test all(isfinite, out)
            residual!(out, m, u_h)
            @test all(isfinite, out)
            jvp!(out, m, u_h, u_h)
            @test all(isfinite, out)
        end
        # Mass linearity across scales
        m_ref = zeros(T, n)
        mass_apply!(m_ref, m, u)
        for k in (-8, -4, 4, 8)
            s = T(10.0^k)
            mass_apply!(out, m, s .* u)
            @test norm(out .- s .* m_ref) <= T(32) * eps(T) * norm(s .* m_ref)
        end
        # Non-finite propagation in residual! / mass_apply! / jvp!
        u_nan = copy(u)
        u_nan[1] = T(NaN)
        residual!(out, m, u_nan)
        @test any(isnan, out)
        u_inf = copy(u)
        u_inf[1] = T(Inf)
        mass_apply!(out, m, u_inf)
        @test any(!isfinite, out)
    end
end

@testset "IdealMHD analytic JVP and midpoint DAE pencil rank" begin
    rng = MersenneTwister(202)
    for T in (Float64, Float32)
        for p in 1:4
            cases = (
                BSplineBasis(UniformMesh(6, zero(T) .. T(2π)), p, Periodic()) ⊗
                BSplineBasis(UniformMesh(5, zero(T) .. T(1.8π)), p, Periodic()),
                BSplineBasis(GradedMesh(6, zero(T) .. T(2π)), p, Periodic()) ⊗
                BSplineBasis(GradedMesh(5, zero(T) .. T(2π)), p, Periodic()),
                BSplineBasis(UniformMesh(6, zero(T) .. one(T)), p, Dirichlet()) ⊗
                BSplineBasis(UniformMesh(5, zero(T) .. T(1.3)), p, Dirichlet()),
                BSplineBasis(GradedMesh(6, zero(T) .. one(T)), p, Dirichlet()) ⊗
                BSplineBasis(GradedMesh(5, zero(T) .. T(1.3)), p, Dirichlet())
            )
            for V0 in cases
                m = IdealMHD(V0)
                n = state_length(m)
                u = randn(rng, T, n) .+ T(0.3)
                v = randn(rng, T, n) .- T(0.2)
                Jv = Vector{T}(undef, n)
                jvp!(Jv, m, u, v)
                Jv_fd = _forwarddiff_jvp(m, u, v)
                rel_err = norm(Jv .- Jv_fd) / max(norm(Jv_fd), eps(T))
                @test rel_err <= T(8) * eps(T)
            end
        end

        # Full-rank midpoint DAE pencil check on periodic (with gauge) and Dirichlet (without gauge)
        for (V0, expect_gauge) in (
            (
            BSplineBasis(UniformMesh(5, zero(T) .. T(2π)), 2, Periodic()) ⊗
            BSplineBasis(UniformMesh(4, zero(T) .. T(2π)), 2, Periodic()),
            true),
            (
            BSplineBasis(GradedMesh(5, zero(T) .. T(2π)), 2, Periodic()) ⊗
            BSplineBasis(GradedMesh(4, zero(T) .. T(2π)), 2, Periodic()),
            true),
            (
            BSplineBasis(UniformMesh(5, zero(T) .. one(T)), 2, Dirichlet()) ⊗
            BSplineBasis(UniformMesh(4, zero(T) .. T(1.2)), 2, Dirichlet()),
            false)
        )
            m = IdealMHD(V0)
            @test has_gauge(m) === expect_gauge
            u = _random_divfree_state(m, rng)
            u ./= max(norm(u), one(T))
            project_constraints!(u, m)
            for c in (T(0.05), T(0.25))
                A = _dense_midpoint_pencil(m, u, c)
                sv = svdvals(A)
                @test rank(A) == state_length(m)
                @test minimum(sv) > T(10) * eps(T) * maximum(sv)
            end
        end
    end
end

@testset "IdealMHD hot-path zero allocations" begin
    rng = MersenneTwister(303)
    for T in (Float64, Float32)
        for N in (5, 7)
            for V0 in (
                BSplineBasis(UniformMesh(N, zero(T) .. T(2π)), 2, Periodic()) ⊗
                BSplineBasis(UniformMesh(N, zero(T) .. T(2π)), 2, Periodic()),
                BSplineBasis(UniformMesh(N, zero(T) .. one(T)), 2, Dirichlet()) ⊗
                BSplineBasis(UniformMesh(N, zero(T) .. one(T)), 2, Dirichlet()),
                BSplineBasis(GradedMesh(N, zero(T) .. one(T)), 2, Dirichlet()) ⊗
                BSplineBasis(GradedMesh(N, zero(T) .. one(T)), 2, Dirichlet())
            )
                m = @inferred IdealMHD(V0)
                n = state_length(m)
                u = _random_divfree_state(m, rng)
                v = randn(rng, T, n)
                out = Vector{T}(undef, n)

                # Constructors, accessors and hot paths infer concretely
                @test @inferred(field_space(m)) === m.space
                @test @inferred(IdealMHDPreconditioner(m)) isa IdealMHDPreconditioner{T}
                @test @inferred(mass_apply!(out, m, u)) === out
                @test @inferred(residual!(out, m, u)) === out
                @test @inferred(jvp!(out, m, u, v)) === out

                # Guarded against --check-bounds=yes (skipped where a run forces --check-bounds=yes)
                if Base.JLOptions().check_bounds != 1
                    @test _ideal_alloc_ctrl(collect, u) > 0
                    @test _ideal_alloc_mass!(out, m, u) == 0
                    @test _ideal_alloc_residual!(out, m, u) == 0
                    @test _ideal_alloc_jvp!(out, m, u, v) == 0
                    @test _ideal_alloc_project!(u, m) == 0
                end
            end
        end
    end
end

@testset "IdealMHD verify_structure" begin
    rng = MersenneTwister(404)
    for T in (Float64, Float32)
        for V0 in (
            BSplineBasis(UniformMesh(5, zero(T) .. T(2π)), 2, Periodic()) ⊗
            BSplineBasis(UniformMesh(4, zero(T) .. T(2π)), 3, Periodic()),
            BSplineBasis(GradedMesh(5, zero(T) .. T(2π)), 2, Periodic()) ⊗
            BSplineBasis(GradedMesh(4, zero(T) .. T(2π)), 2, Periodic()),
            BSplineBasis(UniformMesh(5, zero(T) .. one(T)), 2, Dirichlet()) ⊗
            BSplineBasis(UniformMesh(4, zero(T) .. T(1.3)), 2, Dirichlet())
        )
            m = IdealMHD(V0)
            u = _random_divfree_state(m, rng; guide_bx = T(0.8), guide_by = T(-0.5))
            res = verify_structure(m, u)
            @test res.passed === true
            @test res.jvp_error <= T(128) * eps(T)
            @test res.elliptic_error <= T(128) * eps(T)
            @test all(e -> e <= T(128) * eps(T), values(res.invariant_errors))
            @test haskey(res.invariant_errors, :energy)
            @test haskey(res.invariant_errors, :cross_helicity)
            @test haskey(res.invariant_errors, :div_b)
            if has_gauge(m)
                @test haskey(res.invariant_errors, :magnetic_flux_x)
                @test haskey(res.invariant_errors, :magnetic_flux_y)
            end

            # Corrupted JVP must fail
            res_bad_jvp = verify_structure(_CorruptedIdealJVP(m), u)
            @test res_bad_jvp.passed === false
            @test res_bad_jvp.jvp_error > T(0.1)
            @test_throws r"^AssertionError: verify_structure failed" verify_structure(
                _CorruptedIdealJVP(m), u; throw_on_failure = true
            )

            # Flipped Lorentz sign must fail energy conservation
            res_bad_lor = verify_structure(_FlippedLorentzIdeal(m), u)
            @test res_bad_lor.passed === false
            @test res_bad_lor.invariant_errors.energy > T(1e-3)
            @test_throws r"^AssertionError: verify_structure failed" verify_structure(
                _FlippedLorentzIdeal(m), u; throw_on_failure = true
            )

            # Non-divergence-free B with nonzero P: pressure work subtraction preserves cross-helicity check
            u_nondiv_b = copy(u)
            lay_m = layout(m)
            uf_nb = view(u_nondiv_b, 1:length(lay_m))
            randn!(rng, field_view(uf_nb, lay_m, :bx))
            randn!(rng, field_view(uf_nb, lay_m, :by))
            randn!(rng, field_view(uf_nb, lay_m, :p))
            project_constraints!(u_nondiv_b, m)
            res_nb = verify_structure(m, u_nondiv_b)
            @test res_nb.passed === true
            @test res_nb.invariant_errors.cross_helicity <= T(128) * eps(T)

            # Periodic pressure gauge: projected constant P0 passes, unprojected constant P fails
            if has_gauge(m)
                u_const_p = copy(u)
                fill!(field_view(view(u_const_p, 1:length(lay_m)), lay_m, :p), T(0.1))
                project_constraints!(u_const_p, m)
                res_const_p = verify_structure(m, u_const_p)
                @test res_const_p.passed === true
                @test res_const_p.elliptic_error <= T(128) * eps(T)

                u_bad_p = copy(u)
                field_view(view(u_bad_p, 1:length(lay_m)), lay_m, :p) .+= one(T)
                res_bad_p = verify_structure(m, u_bad_p)
                @test res_bad_p.passed === false
                @test res_bad_p.elliptic_error > T(0.1)
            end
        end
    end
end

@testset "IdealMHD weak potential reconstruction and invariants" begin
    rng = MersenneTwister(505)
    expected_keys = (
        :energy, :kinetic_energy, :magnetic_energy, :cross_helicity,
        :div_v_norm, :div_b_norm, :magnetic_flux_x, :magnetic_flux_y,
        :magnetic_potential_l2
    )
    for T in (Float64, Float32)
        for p in 1:4
            for (V0, gbx, gby) in (
                (
                BSplineBasis(UniformMesh(6, zero(T) .. T(2π)), p, Periodic()) ⊗
                BSplineBasis(UniformMesh(5, zero(T) .. T(2π)), p, Periodic()),
                T(1.3),
                T(-0.7)),
                (
                BSplineBasis(GradedMesh(6, zero(T) .. T(2π)), p, Periodic()) ⊗
                BSplineBasis(GradedMesh(5, zero(T) .. T(2π)), p, Periodic()),
                T(1.3),
                T(-0.7)),
                (
                BSplineBasis(UniformMesh(6, zero(T) .. one(T)), p, Dirichlet()) ⊗
                BSplineBasis(UniformMesh(5, zero(T) .. T(1.4)), p, Dirichlet()),
                zero(T),
                zero(T))
            )
                m = IdealMHD(V0)
                dr = m.complex
                u = _random_divfree_state(m, rng; guide_bx = gbx, guide_by = gby)
                a_hat = reconstruct_potential(m, u)

                @test size(a_hat) == size(dr.V2)
                @test eltype(a_hat) === T

                lay = layout(m)
                uf = view(u, 1:length(lay))
                vx = field_view(uf, lay, :vx)
                vy = field_view(uf, lay, :vy)
                bx = field_view(uf, lay, :bx)
                by = field_view(uf, lay, :by)

                M1x = SimpleSplines.mixed_matrix(dr.Q1[1])
                M1y = SimpleSplines.mixed_matrix(dr.Q1[2])
                M1 = blockdiag(M1x, M1y)
                M2 = SimpleSplines.mixed_matrix(dr.Q2)

                qx1x, qy1x = SimpleSplines.quadratures(dr.Q1[1])
                qx1y, qy1y = SimpleSplines.quadratures(dr.Q1[2])
                ι1x = kron(SimpleSplines.basis_integrals(qy1x), SimpleSplines.basis_integrals(qx1x))
                ι1y = kron(SimpleSplines.basis_integrals(qy1y), SimpleSplines.basis_integrals(qx1y))
                qx0, qy0 = SimpleSplines.quadratures(dr.Q0)
                area = sum(SimpleSplines.basis_integrals(qx0)) *
                       sum(SimpleSplines.basis_integrals(qy0))

                rhs = vcat(M1x * vec(bx), M1y * vec(by))
                if has_gauge(m)
                    rhs[1:length(bx)] .-= (dot(ι1x, vec(bx)) / area) .* ι1x
                    rhs[(length(bx) + 1):end] .-= (dot(ι1y, vec(by)) / area) .* ι1y
                end
                pot_rel = norm(dr.C' * (M2 * vec(a_hat)) .- rhs) / norm(rhs)
                @test pot_rel <= T(128) * eps(T)

                qx2, qy2 = SimpleSplines.quadratures(dr.Q2)
                ι2 = SimpleSplines.basis_integrals(qx2) *
                     transpose(SimpleSplines.basis_integrals(qy2))
                @test abs(dot(ι2, a_hat)) <= T(128) * eps(T) * norm(ι2) * norm(a_hat)

                inv_u = invariants(m, u)
                @test keys(inv_u) == expected_keys
                for val in values(inv_u)
                    @test typeof(val) === T
                    @test isfinite(val)
                end

                # Independent dense verification of every invariant
                ke_ref = (dot(vec(vx), M1x * vec(vx)) + dot(vec(vy), M1y * vec(vy))) / T(2)
                me_ref = (dot(vec(bx), M1x * vec(bx)) + dot(vec(by), M1y * vec(by))) / T(2)
                ch_ref = dot(vec(vx), M1x * vec(bx)) + dot(vec(vy), M1y * vec(by))
                dv_ref = norm(dr.G' * (M1 * vcat(vec(vx), vec(vy))), Inf)
                db_ref = norm(dr.G' * (M1 * vcat(vec(bx), vec(by))), Inf)
                fx_ref = dot(ι1x, vec(bx))
                fy_ref = dot(ι1y, vec(by))
                ap_ref = dot(vec(a_hat), M2 * vec(a_hat)) / T(2)

                @test isapprox(inv_u.kinetic_energy, ke_ref; rtol = T(32) * eps(T))
                @test isapprox(inv_u.magnetic_energy, me_ref; rtol = T(32) * eps(T))
                @test isapprox(inv_u.energy, ke_ref + me_ref; rtol = T(32) * eps(T))
                # Cross helicity has no fixed sign and cancels: its rounding scales with the
                # Cauchy–Schwarz magnitude of the two dot products, not with its value
                ch_cs = norm(vec(vx)) * norm(M1x * vec(bx)) +
                        norm(vec(vy)) * norm(M1y * vec(by))
                @test isapprox(inv_u.cross_helicity, ch_ref; atol = T(32) * eps(T) * ch_cs)
                @test isapprox(inv_u.div_v_norm, dv_ref; atol = T(32) * eps(T) *
                                                                norm(vcat(vec(vx), vec(vy))))
                @test isapprox(inv_u.div_b_norm, db_ref; atol = T(32) * eps(T) *
                                                                norm(vcat(vec(bx), vec(by))))
                @test isapprox(inv_u.magnetic_flux_x, fx_ref; rtol = T(32) * eps(T), atol = T(32) *
                                                                                            eps(T))
                @test isapprox(inv_u.magnetic_flux_y, fy_ref; rtol = T(32) * eps(T), atol = T(32) *
                                                                                            eps(T))
                @test isapprox(inv_u.magnetic_potential_l2, ap_ref; rtol = T(32) * eps(T))
            end
        end
    end
end

@noinline function _ideal_check_im_conservation(
        @nospecialize(m), rng::AbstractRNG, ::Type{T},
        dt::T, nsteps::Int, f_abstol::T, bound::T
) where {T}
    u0 = _random_divfree_state(m, rng; guide_bx = T(0.6), guide_by = T(-0.4))
    # Normalize initial state to O(1) physical energy so f_abstol is uniform across meshes
    e_init = invariants(m, u0).energy
    u0 .*= sqrt(T(0.25) / e_init)
    project_constraints!(u0, m)
    i0 = invariants(m, u0)

    pc = IdealMHDPreconditioner(m)
    linsolve = GeometricSolvers.GMRES(;
        maxiter = 100, restart = 50, flexible = true,
        forcing = GeometricSolvers.EisenstatWalkerChoice2(),
        preconditioner = pc
    )
    u = copy(u0)
    cache = init_integrator(
        m, ImplicitMidpoint(), u, dt; linsolve = linsolve, f_abstol = f_abstol
    )
    res = integrate!(u, cache, nsteps)
    @test res.converged === true
    @test res.steps == nsteps
    @test norm(u .- u0) > T(1e-4) * norm(u0)

    i1 = invariants(m, u)
    @test abs(i1.energy - i0.energy) / abs(i0.energy) <= bound
    ch_denom = max(abs(i0.cross_helicity), i0.energy)
    @test abs(i1.cross_helicity - i0.cross_helicity) / ch_denom <= bound
    @test i1.div_v_norm <= bound
    @test i1.div_b_norm <= bound
    if has_gauge(m)
        fx_denom = max(abs(i0.magnetic_flux_x), one(T))
        fy_denom = max(abs(i0.magnetic_flux_y), one(T))
        @test abs(i1.magnetic_flux_x - i0.magnetic_flux_x) / fx_denom <= bound
        @test abs(i1.magnetic_flux_y - i0.magnetic_flux_y) / fy_denom <= bound
    end
    return nothing
end

@noinline function _ideal_check_gl_conservation(
        @nospecialize(m), rng::AbstractRNG, ::Type{T},
        dt::T, nsteps::Int, f_abstol::T, bound::T
) where {T}
    u0 = _random_divfree_state(m, rng; guide_bx = T(0.5), guide_by = T(-0.3))
    e_init = invariants(m, u0).energy
    u0 .*= sqrt(T(0.25) / e_init)
    project_constraints!(u0, m)
    i0 = invariants(m, u0)

    linsolve = T === Float64 ? GeometricSolvers.UMFPACKFactorization() :
               GeometricSolvers.LUFactorization()
    u = copy(u0)
    cache = init_integrator(
        m, GaussLegendreRK(2), u, dt; linsolve = linsolve, f_abstol = f_abstol
    )
    res = integrate!(u, cache, nsteps)
    @test res.converged === true
    @test res.steps == nsteps
    @test norm(u .- u0) > T(1e-4) * norm(u0)
    i1 = invariants(m, u)
    @test abs(i1.energy - i0.energy) / abs(i0.energy) <= bound
    @test abs(i1.cross_helicity - i0.cross_helicity) /
          max(abs(i0.cross_helicity), i0.energy) <= bound
    @test i1.div_v_norm <= bound
    @test i1.div_b_norm <= bound
    if has_gauge(m)
        fx_denom = max(abs(i0.magnetic_flux_x), one(T))
        fy_denom = max(abs(i0.magnetic_flux_y), one(T))
        @test abs(i1.magnetic_flux_x - i0.magnetic_flux_x) / fx_denom <= bound
        @test abs(i1.magnetic_flux_y - i0.magnetic_flux_y) / fy_denom <= bound
    end
    return nothing
end

@testset "IdealMHD multi-step conservation and quadrature-mismatch control" begin
    rng = MersenneTwister(606)
    for T in (Float64, Float32)
        bound = T === Float64 ? 1e-11 : 5.0f-4
        f_abstol = T === Float64 ? 1e-13 : 2.0f-6
        dt = T(0.02)

        # ImplicitMidpoint conservation across p in 1:4 on periodic & Dirichlet (uniform & graded):
        # 100 steps on representative p == 2, 20 steps on p in (1, 3, 4)
        for p in 1:4
            nsteps_im = p == 2 ? 100 : 20
            mesh_cases = Any[
                BSplineBasis(UniformMesh(5, zero(T) .. T(2π)), p, Periodic()) ⊗ BSplineBasis(
                    UniformMesh(5, zero(T) .. T(2π)), p, Periodic()),
                BSplineBasis(GradedMesh(5, zero(T) .. T(2π)), p, Periodic()) ⊗ BSplineBasis(
                    GradedMesh(5, zero(T) .. T(2π)), p, Periodic()),
                BSplineBasis(UniformMesh(5, zero(T) .. T(2.0)), p, Dirichlet()) ⊗ BSplineBasis(
                    UniformMesh(5, zero(T) .. T(2.0)), p, Dirichlet()),
                BSplineBasis(GradedMesh(5, zero(T) .. T(2.0)), p, Dirichlet()) ⊗ BSplineBasis(
                    GradedMesh(5, zero(T) .. T(2.0)), p, Dirichlet())
            ]
            for V0 in mesh_cases
                _ideal_check_im_conservation(
                    IdealMHD(V0), rng, T, dt, nsteps_im, f_abstol, bound)
            end
        end

        # Verify GaussLegendreRK(2) conservation across p in 1:4 on uniform & graded periodic & Dirichlet:
        # 50 steps on representative p == 2, 20 steps on p in (1, 3, 4)
        for p in 1:4
            nsteps_gl = p == 2 ? 50 : 20
            np = max(4, p + 1)
            for V0 in Any[
                BSplineBasis(UniformMesh(np, zero(T) .. T(2π)), p, Periodic()) ⊗ BSplineBasis(
                    UniformMesh(np, zero(T) .. T(2π)), p, Periodic()),
                BSplineBasis(GradedMesh(np, zero(T) .. T(2π)), p, Periodic()) ⊗ BSplineBasis(
                    GradedMesh(np, zero(T) .. T(2π)), p, Periodic()),
                BSplineBasis(UniformMesh(4, zero(T) .. T(2.0)), p, Dirichlet()) ⊗ BSplineBasis(
                    UniformMesh(4, zero(T) .. T(2.0)), p, Dirichlet()),
                BSplineBasis(GradedMesh(4, zero(T) .. T(2.0)), p, Dirichlet()) ⊗ BSplineBasis(
                    GradedMesh(4, zero(T) .. T(2.0)), p, Dirichlet())
            ]
                _ideal_check_gl_conservation(
                    IdealMHD(V0), rng, T, dt, nsteps_gl, f_abstol, bound)
            end
        end

        # Quadrature-mismatch must-fail control: breaks energy conservation by > 1e4x passing bound
        V0_ctrl = BSplineBasis(UniformMesh(5, zero(T) .. one(T)), 3, Periodic()) ⊗
                  BSplineBasis(UniformMesh(5, zero(T) .. one(T)), 3, Periodic())
        m_good = IdealMHD(V0_ctrl)
        m_bad = _MismatchedQuadIdeal(m_good)
        u0_c = orszag_tang_ideal_mhd(m_good)
        u0_c .*= T(1.5) / max(norm(u0_c), one(T))
        project_constraints!(u0_c, m_good)
        i0_c = invariants(m_good, u0_c)

        # Verify valid shared-quadrature model conserves energy on this exact state
        pc_c = IdealMHDPreconditioner(m_good)
        u_good = copy(u0_c)
        cache_good = init_integrator(
            m_good, ImplicitMidpoint(), u_good, T(0.02);
            linsolve = GeometricSolvers.GMRES(;
                maxiter = 100, restart = 50, flexible = true,
                forcing = GeometricSolvers.EisenstatWalkerChoice2(),
                preconditioner = pc_c
            ),
            f_abstol = f_abstol
        )
        res_good = integrate!(u_good, cache_good, 150)
        @test res_good.converged === true
        i1_good = invariants(m_good, u_good)
        @test abs(i1_good.energy - i0_c.energy) / abs(i0_c.energy) <= bound

        # Mismatched quadrature breaks energy conservation dramatically in both precisions
        u_bad = copy(u0_c)
        cache_bad = init_integrator(
            m_bad, ImplicitMidpoint(), u_bad, T(0.02);
            linsolve = GeometricSolvers.LUFactorization(),
            f_abstol = f_abstol
        )
        res_bad = integrate!(u_bad, cache_bad, 150)
        @test res_bad.converged === true
        i1_bad = invariants(m_good, u_bad)
        bad_drift = abs(i1_bad.energy - i0_c.energy) / abs(i0_c.energy)
        @test bad_drift > 1e4 * bound
    end
end

@testset "IdealMHDPreconditioner exactness, guards, allocations, and FGMRES" begin
    rng = MersenneTwister(707)
    u_ref64_holder = Ref{Vector{Float64}}(Float64[])
    for T in (Float64, Float32)
        V0_per = BSplineBasis(UniformMesh(6, zero(T) .. T(2π)), 2, Periodic()) ⊗
                 BSplineBasis(UniformMesh(5, zero(T) .. T(2π)), 2, Periodic())
        m_per = IdealMHD(V0_per)
        pc = IdealMHDPreconditioner(m_per)
        @test eltype(pc) === T
        @test eltype(typeof(pc)) === T

        n = state_length(m_per)
        u = zeros(T, n)
        r = randn(rng, T, n)
        z = zeros(T, n)

        # Unrefreshed guard
        @test_throws r"^ArgumentError: apply_preconditioner!: preconditioner has not been refreshed" GeometricSolvers.apply_preconditioner!(
            z, pc, r)

        # Invalid refresh! arguments
        @test_throws r"^ArgumentError: refresh!: c must be a finite positive Real" GeometricSolvers.refresh!(
            pc, u, zero(T))
        @test_throws r"^ArgumentError: refresh!: c must be a finite positive Real" GeometricSolvers.refresh!(
            pc, u, -one(T))
        @test_throws r"^ArgumentError: refresh!: c must be a finite positive Real" GeometricSolvers.refresh!(
            pc, u, T(NaN))
        @test_throws r"^ArgumentError: refresh!: c must be a finite positive Real" GeometricSolvers.refresh!(
            pc, u, true)
        @test_throws r"^DimensionMismatch: refresh!: u has length" GeometricSolvers.refresh!(
            pc, zeros(T, n - 1), T(0.1))
        @test_throws r"^ArgumentError: refresh!: u must use 1-based indexing" GeometricSolvers.refresh!(
            pc, _IdealOffsetVec(u), T(0.1))
        @test_throws r"^ArgumentError: refresh!: p must expose model, u_prev, and dt" GeometricSolvers.refresh!(
            pc, nothing, u, r, (;))
        m_other = IdealMHD(V0_per)
        @test_throws r"^ArgumentError: refresh!: p.model does not match preconditioner model" GeometricSolvers.refresh!(
            pc, nothing, u, r, (; model = m_other, u_prev = u, dt = T(0.1))
        )
        for bad_dt in (zero(T), -T(0.1), T(NaN), true)
            @test_throws r"^ArgumentError: refresh!: dt must yield" GeometricSolvers.refresh!(
                pc, nothing, u, r, (; model = m_per, u_prev = u, dt = bad_dt)
            )
        end

        # The pencil is one-stage: one-stage methods step, GaussLegendreRK(s >= 2) is rejected
        u_st = _random_divfree_state(m_per, rng; guide_bx = T(0.5), guide_by = T(-0.3))
        u_st .*= T(0.5) / norm(u_st)
        project_constraints!(u_st, m_per)
        for method in (ImplicitMidpoint(), DiscreteGradient(), GaussLegendreRK(1))
            c_one = init_integrator(m_per, method, u_st, T(0.01);
                linsolve = GMRES(; flexible = true, preconditioner = IdealMHDPreconditioner(m_per)))
            u_one = copy(u_st)
            @test step!(u_one, c_one).code == GeometricSolvers.SUCCESS
            @test u_one != u_st
        end
        for s in (2, 3)
            c_multi = init_integrator(m_per, GaussLegendreRK(s), u_st, T(0.01);
                linsolve = GMRES(; flexible = true, preconditioner = IdealMHDPreconditioner(m_per)))
            @test_throws Regex("^ArgumentError: refresh!: IdealMHDPreconditioner supports ImplicitMidpoint, DiscreteGradient and GaussLegendreRK\\(1\\), got GaussLegendreRK\\($s\\)") step!(
                copy(u_st), c_multi)
        end
        # Cross-precision underflow/overflow after convert(T, c) and dt / 2 underflow
        @test_throws r"^ArgumentError: refresh!: dt must yield" GeometricSolvers.refresh!(
            pc, nothing, u, r, (; model = m_per, u_prev = u, dt = nextfloat(zero(T)))
        )
        if T === Float32
            @test_throws r"^ArgumentError: refresh!: c must be a finite positive Real" GeometricSolvers.refresh!(
                pc, u, 1e-46)
            @test_throws r"^ArgumentError: refresh!: c must be a finite positive Real" GeometricSolvers.refresh!(
                pc, u, 1e40)
            @test_throws r"^ArgumentError: refresh!: dt must yield" GeometricSolvers.refresh!(
                pc, nothing, u, r, (; model = m_per, u_prev = u, dt = 1e-46)
            )
            @test_throws r"^ArgumentError: refresh!: dt must yield" GeometricSolvers.refresh!(
                pc, nothing, u, r, (; model = m_per, u_prev = u, dt = 1e40)
            )
        end

        # Direct 3-arg refresh! and exact linear DAE inverse check
        c = T(0.15)
        GeometricSolvers.refresh!(pc, u, c)
        @test GeometricSolvers.apply_preconditioner!(z, pc, r) === z

        # Zero and non-finite RHS fast paths
        z_zero = fill(one(T), n)
        GeometricSolvers.apply_preconditioner!(z_zero, pc, zeros(T, n))
        @test iszero(z_zero)
        r_nan = copy(r)
        r_nan[1] = T(NaN)
        GeometricSolvers.apply_preconditioner!(z_zero, pc, r_nan)
        @test all(isnan, z_zero)

        # Vector guards on apply_preconditioner!
        @test_throws r"^DimensionMismatch: apply_preconditioner!: z has length" GeometricSolvers.apply_preconditioner!(
            zeros(T, n - 1), pc, r)
        @test_throws r"^DimensionMismatch: apply_preconditioner!: r has length" GeometricSolvers.apply_preconditioner!(
            z, pc, zeros(T, n + 1))
        @test_throws r"^ArgumentError: apply_preconditioner!: z must use 1-based indexing" GeometricSolvers.apply_preconditioner!(
            _IdealOffsetVec(z), pc, r)
        @test_throws r"^ArgumentError: apply_preconditioner!: r must use 1-based indexing" GeometricSolvers.apply_preconditioner!(
            z, pc, _IdealOffsetVec(r))
        @test_throws r"^ArgumentError: apply_preconditioner!: z must not alias r" GeometricSolvers.apply_preconditioner!(
            r, pc, r)
        buf = zeros(T, n + 2)
        @test_throws r"^ArgumentError: apply_preconditioner!: z must not alias r" GeometricSolvers.apply_preconditioner!(
            view(buf, 1:n), pc, view(buf, 2:(n + 1))
        )
        other_T = T === Float64 ? Float32 : Float64
        @test_throws r"^ArgumentError: apply_preconditioner!: z element type" GeometricSolvers.apply_preconditioner!(
            zeros(other_T, n), pc, r)
        @test_throws r"^ArgumentError: apply_preconditioner!: r element type" GeometricSolvers.apply_preconditioner!(
            z, pc, zeros(other_T, n))

        # Exact linear DAE pencil inverse across periodic (uniform & graded) and Dirichlet
        for V0_ex in (
            V0_per,
            BSplineBasis(GradedMesh(6, zero(T) .. T(2π)), 2, Periodic()) ⊗
            BSplineBasis(GradedMesh(5, zero(T) .. T(2π)), 2, Periodic()),
            BSplineBasis(UniformMesh(6, zero(T) .. one(T)), 2, Dirichlet()) ⊗
            BSplineBasis(UniformMesh(5, zero(T) .. T(1.3)), 2, Dirichlet()),
            BSplineBasis(GradedMesh(6, zero(T) .. one(T)), 2, Dirichlet()) ⊗
            BSplineBasis(GradedMesh(5, zero(T) .. T(1.3)), 2, Dirichlet())
        )
            m_ex = IdealMHD(V0_ex)
            pc_ex = IdealMHDPreconditioner(m_ex)
            ne = state_length(m_ex)
            u0_e = zeros(T, ne)
            r_e = randn(rng, T, ne)
            z_e = Vector{T}(undef, ne)
            GeometricSolvers.refresh!(pc_ex, u0_e, c)
            GeometricSolvers.apply_preconditioner!(z_e, pc_ex, r_e)
            A_lin = _dense_midpoint_pencil(m_ex, u0_e, c)
            @test norm(A_lin * z_e .- r_e) / norm(r_e) <= T(256) * eps(T)
        end

        # Constant-mode pre-solve deflation on graded periodic mesh with large Lagrange multiplier
        V0_gp = BSplineBasis(GradedMesh(6, zero(T) .. T(2π)), 2, Periodic()) ⊗
                BSplineBasis(GradedMesh(5, zero(T) .. T(2π)), 2, Periodic())
        m_gp = IdealMHD(V0_gp)
        pc_gp = IdealMHDPreconditioner(m_gp)
        ngp = state_length(m_gp)
        c_gp = T(0.1)
        GeometricSolvers.refresh!(pc_gp, zeros(T, ngp), c_gp)
        z_true = randn(MersenneTwister(42), T, ngp)
        z_true[end] = T === Float64 ? 1e4 : 1.0f3
        m_col = Vector{T}(undef, ngp)
        j_col = Vector{T}(undef, ngp)
        mass_apply!(m_col, m_gp, z_true)
        jvp!(j_col, m_gp, zeros(T, ngp), z_true)
        r_gp = m_col .- c_gp .* j_col
        z_gp = Vector{T}(undef, ngp)
        GeometricSolvers.apply_preconditioner!(z_gp, pc_gp, r_gp)
        lay_gp = layout(m_gp)
        zp_got = field_view(view(z_gp, 1:length(lay_gp)), lay_gp, :p)
        zp_true = field_view(view(z_true, 1:length(lay_gp)), lay_gp, :p)
        @test norm(zp_got .- zp_true) / norm(zp_true) <= (T === Float64 ? 4e-11 : 2.0f-3)

        # 0-byte allocation check on uniform periodic and Dirichlet (uniform & graded)
        for V0_a in (
            V0_per,
            BSplineBasis(UniformMesh(6, zero(T) .. one(T)), 2, Dirichlet()) ⊗
            BSplineBasis(UniformMesh(5, zero(T) .. one(T)), 2, Dirichlet()),
            BSplineBasis(GradedMesh(6, zero(T) .. one(T)), 2, Dirichlet()) ⊗
            BSplineBasis(GradedMesh(5, zero(T) .. one(T)), 2, Dirichlet())
        )
            m_a = IdealMHD(V0_a)
            pc_a = IdealMHDPreconditioner(m_a)
            na = state_length(m_a)
            u_a = zeros(T, na)
            z_a = Vector{T}(undef, na)
            r_a = randn(rng, T, na)
            R_mat = randn(rng, T, na, 2)
            r_sub = @view R_mat[:, 2]
            GeometricSolvers.refresh!(pc_a, u_a, c)
            if Base.JLOptions().check_bounds != 1
                @test _ideal_alloc_pc!(z_a, pc_a, r_a) == 0
                @test _ideal_alloc_pc!(z_a, pc_a, r_sub) == 0
            end
        end

        # 16x16 periodic Orszag-Tang step: FGMRES with IdealMHDPreconditioner reduces
        # iterations relative to unpreconditioned GMRES and matches reference direct solver.
        V0_ot = BSplineBasis(UniformMesh(16, zero(T) .. T(2π)), 2, Periodic()) ⊗
                BSplineBasis(UniformMesh(16, zero(T) .. T(2π)), 2, Periodic())
        m_ot = IdealMHD(V0_ot)
        u0_ot = orszag_tang_ideal_mhd(m_ot)
        dt_ot = T(0.05)
        f_abstol = T === Float64 ? 1e-13 : 2.0f-6

        pc_ot = IdealMHDPreconditioner(m_ot)
        u_pc = copy(u0_ot)
        c_pc = init_integrator(
            m_ot, ImplicitMidpoint(), u_pc, dt_ot;
            linsolve = GeometricSolvers.GMRES(;
                maxiter = 200, restart = 60, flexible = true,
                forcing = GeometricSolvers.EisenstatWalkerChoice2(),
                preconditioner = pc_ot
            ),
            f_abstol = f_abstol
        )
        r_pc = integrate!(u_pc, c_pc, 1)
        @test r_pc.converged === true

        u_un = copy(u0_ot)
        c_un = init_integrator(
            m_ot, ImplicitMidpoint(), u_un, dt_ot;
            linsolve = GeometricSolvers.GMRES(;
                maxiter = 400, restart = 100, flexible = true,
                forcing = GeometricSolvers.EisenstatWalkerChoice2()
            ),
            f_abstol = f_abstol
        )
        r_un = integrate!(u_un, c_un, 1)
        @test r_un.converged === true
        @test r_pc.total_jvp_calls < r_un.total_jvp_calls

        if T === Float64
            u_ref = copy(u0_ot)
            c_ref = init_integrator(
                m_ot, ImplicitMidpoint(), u_ref, dt_ot;
                linsolve = GeometricSolvers.UMFPACKFactorization(),
                f_abstol = f_abstol
            )
            r_ref = integrate!(u_ref, c_ref, 1)
            @test r_ref.converged === true
            @test norm(u_pc .- u_ref) / norm(u_ref) <= 1e-11
            u_ref64_holder[] = u_ref
        else
            u_ref64 = u_ref64_holder[]
            @test !isempty(u_ref64)
            @test norm(Float64.(u_pc) .- u_ref64) / norm(u_ref64) <= 1e-4
        end
    end
end

@testset "IdealMHD benchmark initial conditions and Alfvén phase speed" begin
    for T in (Float64, Float32)
        f_abstol = T === Float64 ? 1e-13 : 2.0f-6
        bound = T === Float64 ? 1e-11 : 5.0f-4

        V0_2 = BSplineBasis(UniformMesh(8, zero(T) .. T(2)), 2, Periodic()) ⊗
               BSplineBasis(UniformMesh(8, zero(T) .. T(2)), 2, Periodic())
        m_2 = IdealMHD(V0_2)

        V0_2pi = BSplineBasis(UniformMesh(8, zero(T) .. T(2π)), 2, Periodic()) ⊗
                 BSplineBasis(UniformMesh(8, zero(T) .. T(2π)), 2, Periodic())
        m_2pi = IdealMHD(V0_2pi)

        V0_loop = BSplineBasis(UniformMesh(8, -one(T) .. one(T)), 2, Periodic()) ⊗
                  BSplineBasis(UniformMesh(8, -one(T) .. one(T)), 2, Periodic())
        m_loop = IdealMHD(V0_loop)

        bench_cases = (
            ("alfven", m_2, alfven_wave_ideal_mhd(m_2)),
            ("orszag_tang", m_2pi, orszag_tang_ideal_mhd(m_2pi)),
            ("loop_smooth", m_loop, loop_advection_ideal_mhd(m_loop; variant = :smooth)),
            ("loop_cone", m_loop, loop_advection_ideal_mhd(m_loop; variant = :cone)),
            ("cs_smooth", m_2, current_sheet_ideal_mhd(m_2; variant = :smooth)),
            ("cs_sharp", m_2, current_sheet_ideal_mhd(m_2; variant = :sharp))
        )

        for (_, m, u0) in bench_cases
            @test u0 isa Vector{T}
            @test length(u0) == state_length(m)
            @test all(isfinite, u0)

            lay = layout(m)
            uf = view(u0, 1:length(lay))
            v_norm = hypot(norm(field_view(uf, lay, :vx)), norm(field_view(uf, lay, :vy)))
            b_norm = hypot(norm(field_view(uf, lay, :bx)), norm(field_view(uf, lay, :by)))
            i0 = invariants(m, u0)
            @test i0.div_v_norm <= T(64) * eps(T) * max(v_norm, one(T))
            @test i0.div_b_norm <= T(64) * eps(T) * max(b_norm, one(T))

            u_chk = copy(u0)
            project_constraints!(u_chk, m)
            @test norm(u_chk .- u0) <= T(16) * eps(T) * max(norm(u0), one(T))

            # verify_structure passes directly on every projected benchmark initial condition
            vs_res = verify_structure(m, u0)
            @test vs_res.passed === true
            @test vs_res.elliptic_error <= T(128) * eps(T)

            # Advance 5 steps under ImplicitMidpoint with IdealMHDPreconditioner
            pc = IdealMHDPreconditioner(m)
            u = copy(u0)
            cache = init_integrator(
                m, ImplicitMidpoint(), u, T(0.02);
                linsolve = GeometricSolvers.GMRES(;
                    maxiter = 100, restart = 50, flexible = true,
                    forcing = GeometricSolvers.EisenstatWalkerChoice2(),
                    preconditioner = pc
                ),
                f_abstol = f_abstol
            )
            res = integrate!(u, cache, 5)
            @test res.converged === true
            i1 = invariants(m, u)
            @test abs(i1.energy - i0.energy) / abs(i0.energy) <= bound
            @test i1.div_v_norm <= bound
            @test i1.div_b_norm <= bound
        end

        # verify_structure on graded periodic benchmarks as well
        for (m_g, u_g) in (
            (
            IdealMHD(BSplineBasis(GradedMesh(8, zero(T) .. T(2)), 2, Periodic()) ⊗
                     BSplineBasis(GradedMesh(8, zero(T) .. T(2)), 2, Periodic())),
            alfven_wave_ideal_mhd
        ),
            (
            IdealMHD(BSplineBasis(GradedMesh(8, zero(T) .. T(2π)), 2, Periodic()) ⊗
                     BSplineBasis(GradedMesh(8, zero(T) .. T(2π)), 2, Periodic())),
            orszag_tang_ideal_mhd
        ),
            (
            IdealMHD(BSplineBasis(GradedMesh(8, -one(T) .. one(T)), 2, Periodic()) ⊗
                     BSplineBasis(GradedMesh(8, -one(T) .. one(T)), 2, Periodic())),
            loop_advection_ideal_mhd
        ),
            (
            IdealMHD(BSplineBasis(GradedMesh(8, zero(T) .. T(2)), 2, Periodic()) ⊗
                     BSplineBasis(GradedMesh(8, zero(T) .. T(2)), 2, Periodic())),
            current_sheet_ideal_mhd
        )
        )
            @test verify_structure(m_g, u_g(m_g)).passed === true
        end

        # Direct weak divergence projection check on non-solenoidal V and B
        u_nondiv = Magnetohydrodynamics._assemble_ideal_state(
            m_2pi,
            (x, y) -> cos(x) * cos(y),
            (x, y) -> sin(x) * cos(y),
            (x, y) -> sin(x) * sin(y),
            (x, y) -> cos(x) * sin(y),
            (x, y) -> T(0.1)
        )
        lay_nd = layout(m_2pi)
        uf_nd = view(u_nondiv, 1:length(lay_nd))
        v_nd_norm = hypot(norm(field_view(uf_nd, lay_nd, :vx)), norm(field_view(uf_nd, lay_nd, :vy)))
        b_nd_norm = hypot(norm(field_view(uf_nd, lay_nd, :bx)), norm(field_view(uf_nd, lay_nd, :by)))
        i_nd = invariants(m_2pi, u_nondiv)
        @test i_nd.div_v_norm <= T(64) * eps(T) * max(v_nd_norm, one(T))
        @test i_nd.div_b_norm <= T(64) * eps(T) * max(b_nd_norm, one(T))

        # Quantitative analytic field value checks for all four benchmarks
        ftol = T === Float64 ? 2e-4 : 3.0f-4
        m_alf_q = IdealMHD(BSplineBasis(UniformMesh(16, zero(T) .. T(2)), 3, Periodic()) ⊗
                           BSplineBasis(UniformMesh(8, zero(T) .. T(2)), 3, Periodic()))
        u_alf_q = alfven_wave_ideal_mhd(m_alf_q; B0 = T(1.3), amplitude = T(0.7))
        lay_aq = layout(m_alf_q)
        uf_aq = view(u_alf_q, 1:length(lay_aq))
        V1xa, V1ya = m_alf_q.complex.V1
        for (x, y) in ((T(0.35), T(0.6)), (T(1.45), T(1.3)))
            s_ex = T(0.7) * sin(T(π) * x)
            @test abs(SimpleSplines.evaluate(V1xa, field_view(uf_aq, lay_aq, :vx), (
                x, y))) < ftol
            @test abs(SimpleSplines.evaluate(V1ya, field_view(uf_aq, lay_aq, :vy), (x, y)) -
                      s_ex) <
                  ftol
            @test abs(SimpleSplines.evaluate(V1xa, field_view(uf_aq, lay_aq, :bx), (x, y)) -
                      T(1.3)) <
                  ftol
            @test abs(SimpleSplines.evaluate(V1ya, field_view(uf_aq, lay_aq, :by), (x, y)) -
                      s_ex) <
                  ftol
        end

        m_ot_q = IdealMHD(BSplineBasis(UniformMesh(16, zero(T) .. T(2π)), 3, Periodic()) ⊗
                          BSplineBasis(UniformMesh(16, zero(T) .. T(2π)), 3, Periodic()))
        u_ot_q = orszag_tang_ideal_mhd(m_ot_q)
        lay_oq = layout(m_ot_q)
        uf_oq = view(u_ot_q, 1:length(lay_oq))
        V1xo, V1yo = m_ot_q.complex.V1
        # B-spline projection error of sin(2y) on 16x16 p=3 (2h ≈ 0.785) is ~2e-3; sign flip is O(2)
        ftol_ot = T(5e-3)
        for (x, y) in ((T(0.7), T(1.1)), (T(2.3), T(4.1)), (T(5.2), T(2.8)))
            @test abs(SimpleSplines.evaluate(V1xo, field_view(uf_oq, lay_oq, :vx), (x, y)) -
                      T(2) * cos(y)) < ftol_ot
            @test abs(SimpleSplines.evaluate(V1yo, field_view(uf_oq, lay_oq, :vy), (x, y)) -
                      (-T(2) * sin(x))) < ftol_ot
            @test abs(SimpleSplines.evaluate(V1xo, field_view(uf_oq, lay_oq, :bx), (x, y)) -
                      (-T(2) * sin(T(2) * y))) < ftol_ot
            @test abs(SimpleSplines.evaluate(V1yo, field_view(uf_oq, lay_oq, :by), (x, y)) -
                      (-T(2) * sin(x))) < ftol_ot
        end

        m_lp_q = IdealMHD(BSplineBasis(UniformMesh(16, -one(T) .. one(T)), 3, Periodic()) ⊗
                          BSplineBasis(UniformMesh(16, -one(T) .. one(T)), 3, Periodic()))
        u_lp_q = loop_advection_ideal_mhd(m_lp_q; variant = :smooth)
        lay_lq = layout(m_lp_q)
        uf_lq = view(u_lp_q, 1:length(lay_lq))
        V1xl, V1yl = m_lp_q.complex.V1
        for (x, y) in ((T(0.35), T(-0.25)), (T(-0.6), T(0.4)))
            Axy = T(1e-3) * exp(cos(T(π) * x) + cos(T(π) * y))
            bx_ex = -T(π) * sin(T(π) * y) * Axy
            by_ex = T(π) * sin(T(π) * x) * Axy
            @test abs(SimpleSplines.evaluate(V1xl, field_view(uf_lq, lay_lq, :vx), (x, y)) -
                      T(2)) <
                  ftol
            @test abs(SimpleSplines.evaluate(V1yl, field_view(uf_lq, lay_lq, :vy), (x, y)) -
                      T(2)) <
                  ftol
            @test abs(SimpleSplines.evaluate(V1xl, field_view(uf_lq, lay_lq, :bx), (x, y)) -
                      bx_ex) <
                  T(2e-5)
            @test abs(SimpleSplines.evaluate(V1yl, field_view(uf_lq, lay_lq, :by), (x, y)) -
                      by_ex) <
                  T(2e-5)
        end
        a_lp_q = reconstruct_potential(m_lp_q, u_lp_q)
        @test SimpleSplines.evaluate(m_lp_q.complex.V2, a_lp_q, (zero(T), zero(T))) >
              SimpleSplines.evaluate(m_lp_q.complex.V2, a_lp_q, (T(0.95), T(0.95)))
        u_lc_q = loop_advection_ideal_mhd(m_lp_q; variant = :cone)
        a_lc_q = reconstruct_potential(m_lp_q, u_lc_q)
        @test SimpleSplines.evaluate(m_lp_q.complex.V2, a_lc_q, (zero(T), zero(T))) >
              SimpleSplines.evaluate(m_lp_q.complex.V2, a_lc_q, (T(0.6), T(0.6)))

        m_cs_q = IdealMHD(BSplineBasis(UniformMesh(24, zero(T) .. T(2)), 3, Periodic()) ⊗
                          BSplineBasis(UniformMesh(8, zero(T) .. T(2)), 3, Periodic()))
        u_cs_sq = current_sheet_ideal_mhd(m_cs_q; variant = :smooth)
        lay_cq = layout(m_cs_q)
        uf_cq = view(u_cs_sq, 1:length(lay_cq))
        V1xc, V1yc = m_cs_q.complex.V1
        for x in (T(0.25), T(0.75), T(1.25), T(1.75))
            by_ex = x < one(T) ? tanh(T(10) * (x - T(0.5))) : -tanh(T(10) * (x - T(1.5)))
            @test abs(SimpleSplines.evaluate(V1yc, field_view(uf_cq, lay_cq, :by), (
                x, T(0.5))) -
                      by_ex) < T(5e-3)
            @test abs(SimpleSplines.evaluate(V1xc, field_view(uf_cq, lay_cq, :vx), (
                x, T(0.25))) -
                      T(0.1) * sin(T(π) * T(0.25))) < T(2e-4)
        end
        # Smooth double current sheet is periodic across x = 0 / 2 and has zero net By flux
        by_left = SimpleSplines.evaluate(V1yc, field_view(uf_cq, lay_cq, :by), (
            T(0.01), T(0.5)))
        by_right = SimpleSplines.evaluate(V1yc, field_view(uf_cq, lay_cq, :by), (
            T(1.99), T(0.5)))
        @test abs(by_left - by_right) < T(1e-2)
        @test abs(invariants(m_cs_q, u_cs_sq).magnetic_flux_y) <= T(1e-2)

        # Non-default parameter sensitivity and variant defaults
        @test alfven_wave_ideal_mhd(m_2; B0 = T(1.7), amplitude = T(0.4)) !=
              alfven_wave_ideal_mhd(m_2)
        u_ls = loop_advection_ideal_mhd(m_loop; variant = :smooth)
        u_lc = loop_advection_ideal_mhd(m_loop; variant = :cone)
        # Default velocity is (2, 2) for :smooth (KE = 16 on [-1,1]^2) and (2, 1) for :cone (KE = 10)
        @test isapprox(invariants(m_loop, u_ls).kinetic_energy, T(16); rtol = T(1e-4))
        @test isapprox(invariants(m_loop, u_lc).kinetic_energy, T(10); rtol = T(1e-4))
        @test loop_advection_ideal_mhd(
            m_loop; variant = :smooth, A0 = T(2e-3), vx = T(1.3), vy = T(-0.8)) != u_ls
        @test loop_advection_ideal_mhd(m_loop; variant = :cone, R = T(0.45)) != u_lc
        u_cs_s = current_sheet_ideal_mhd(m_2; variant = :smooth)
        u_cs_h = current_sheet_ideal_mhd(m_2; variant = :sharp)
        # Balanced double current sheet across x1 = 0.5, x2 = 1.5 has zero net By flux
        @test abs(invariants(m_2, u_cs_s).magnetic_flux_y) <= T(1e-2)
        @test abs(invariants(m_2, u_cs_h).magnetic_flux_y) <= T(1e-2)
        @test current_sheet_ideal_mhd(m_2; variant = :smooth, V0 = T(0.25), beta = T(5)) !=
              u_cs_s

        # Invalid variant and invalid scalar arguments
        @test_throws r"^ArgumentError: loop_advection_ideal_mhd: unknown variant" loop_advection_ideal_mhd(
            m_loop; variant = :bogus)
        @test_throws r"^ArgumentError: current_sheet_ideal_mhd: unknown variant" current_sheet_ideal_mhd(
            m_2; variant = :bogus)
        @test_throws r"^ArgumentError: loop_advection_ideal_mhd: R must be a finite positive Real" loop_advection_ideal_mhd(
            m_loop; R = zero(T))
        @test_throws r"^ArgumentError: current_sheet_ideal_mhd: beta must be a finite positive Real" current_sheet_ideal_mhd(
            m_2; beta = zero(T))
        @test_throws r"^ArgumentError: alfven_wave_ideal_mhd: B0 must be a finite Real" alfven_wave_ideal_mhd(
            m_2; B0 = T(NaN))
        @test_throws r"^ArgumentError: orszag_tang_ideal_mhd: P0 must be a finite Real" orszag_tang_ideal_mhd(
            m_2pi; P0 = T(Inf))
    end

    # Quantitative Alfvén phase-velocity test: |v_phase - 1| < 0.005 for p >= 2
    for p in (2, 3)
        Nx, Ny = 16, 4
        V0 = BSplineBasis(UniformMesh(Nx, 0.0 .. 2.0), p, Periodic()) ⊗
             BSplineBasis(UniformMesh(Ny, 0.0 .. 2.0), p, Periodic())
        m = IdealMHD(V0)
        u0 = alfven_wave_ideal_mhd(m; B0 = 1.0, amplitude = 0.25)

        dt = 0.01
        nsteps = 50
        T_final = dt * nsteps
        u = copy(u0)
        pc = IdealMHDPreconditioner(m)
        cache = init_integrator(
            m, ImplicitMidpoint(), u, dt;
            linsolve = GeometricSolvers.GMRES(;
                maxiter = 100, restart = 50, flexible = true,
                forcing = GeometricSolvers.EisenstatWalkerChoice2(),
                preconditioner = pc
            ),
            f_abstol = 1e-13
        )
        res = integrate!(u, cache, nsteps)
        @test res.converged === true

        # Evaluate Vy(x, y0) at fine sample points in x and extract mode-1 phase shift
        lay = layout(m)
        vy0 = field_view(view(u0, 1:length(lay)), lay, :vy)
        vy1 = field_view(view(u, 1:length(lay)), lay, :vy)
        V1y = m.complex.V1[2]
        M = 128
        xs = [2.0 * (j - 1) / M for j in 1:M]
        s0 = [SimpleSplines.evaluate(V1y, vy0, (x, 0.5)) for x in xs]
        s1 = [SimpleSplines.evaluate(V1y, vy1, (x, 0.5)) for x in xs]
        k = π # 2π / Lx with Lx = 2.0
        c0 = sum(s0[j] * cis(-k * xs[j]) for j in 1:M)
        c1 = sum(s1[j] * cis(-k * xs[j]) for j in 1:M)
        dphi = angle(c1 / c0)
        # Wave travels at v_A = 1.0 (phase shift |dphi| = k * v_phase * T_final)
        v_phase = abs(dphi) / (k * T_final)
        @test abs(v_phase - 1.0) < 0.005
    end
end
