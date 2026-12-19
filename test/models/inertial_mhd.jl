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

struct _InertialOffsetVec{T} <: AbstractVector{T}
    data::Vector{T}
end
Base.size(v::_InertialOffsetVec) = size(v.data)
Base.axes(v::_InertialOffsetVec) = (0:(length(v.data) - 1),)
Base.getindex(v::_InertialOffsetVec, i::Int) = v.data[i + 1]
Base.setindex!(v::_InertialOffsetVec, x, i::Int) = (v.data[i + 1] = x)

_inertial_alloc_ctrl(f::F, x::X) where {F, X} = (f(x); @allocated f(x))

function _inertial_alloc_mass!(out::O, model::M, u::U) where {O, M, U}
    mass_apply!(out, model, u)
    return @allocated mass_apply!(out, model, u)
end

function _inertial_alloc_residual!(out::O, model::M, u::U) where {O, M, U}
    residual!(out, model, u)
    return @allocated residual!(out, model, u)
end

function _inertial_alloc_jvp!(out::O, model::M, u::U, v::V) where {O, M, U, V}
    jvp!(out, model, u, v)
    return @allocated jvp!(out, model, u, v)
end

function _inertial_alloc_project!(u::U, model::M) where {U, M}
    project_constraints!(u, model)
    return @allocated project_constraints!(u, model)
end

function _inertial_alloc_pc!(z::Z, pc::P, r::R) where {Z, P, R}
    GeometricSolvers.apply_preconditioner!(z, pc, r)
    return @allocated GeometricSolvers.apply_preconditioner!(z, pc, r)
end

struct _InertialJVPTag end

function _forwarddiff_jvp(@nospecialize(model), u::Vector{T}, v::Vector{T}) where {T}
    n = state_length(model)
    u_dual = [ForwardDiff.Dual{_InertialJVPTag}(u[i], v[i]) for i in 1:n]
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

# Build a weakly divergence-free random state satisfying project_constraints!.
function _random_inertial_state(model::InertialMHD{T}, rng::AbstractRNG;
        guide_bx::T = zero(T), guide_by::T = zero(T)) where {T}
    dr = model.complex
    lay = layout(model)
    n = state_length(model)
    u = zeros(T, n)
    uf = view(u, 1:length(lay))

    vx = field_view(uf, lay, :vx)
    vy = field_view(uf, lay, :vy)
    bbar_x = field_view(uf, lay, :bbar_x)
    bbar_y = field_view(uf, lay, :bbar_y)
    p = field_view(uf, lay, :p)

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
    copyto!(bbar_x, M1x_op \ reshape(rhs_b[1:n1x], size(bbar_x)))
    copyto!(bbar_y, M1y_op \ reshape(rhs_b[(n1x + 1):end], size(bbar_y)))

    if has_gauge(model) && (!iszero(guide_bx) || !iszero(guide_by))
        qx1x, qy1x = SimpleSplines.quadratures(dr.Q1[1])
        qx1y, qy1y = SimpleSplines.quadratures(dr.Q1[2])
        ι1x = SimpleSplines.basis_integrals(qx1x) *
              transpose(SimpleSplines.basis_integrals(qy1x))
        ι1y = SimpleSplines.basis_integrals(qx1y) *
              transpose(SimpleSplines.basis_integrals(qy1y))
        bbar_x .+= guide_bx .* (M1x_op \ ι1x)
        bbar_y .+= guide_by .* (M1y_op \ ι1y)
    end

    randn!(rng, p)
    project_constraints!(u, model)
    return u
end

# Corrupted JVP wrapper for verify_structure negative tests.
struct _CorruptedInertialJVP{M <: InertialMHD} <: AbstractFieldModel
    inner::M
end
Base.eltype(m::_CorruptedInertialJVP) = eltype(m.inner)
Magnetohydrodynamics.field_space(m::_CorruptedInertialJVP) = field_space(m.inner)
Magnetohydrodynamics.layout(m::_CorruptedInertialJVP) = layout(m.inner)
Magnetohydrodynamics.state_length(m::_CorruptedInertialJVP) = state_length(m.inner)
Magnetohydrodynamics.has_gauge(m::_CorruptedInertialJVP) = has_gauge(m.inner)
function Magnetohydrodynamics.mass_apply!(out, m::_CorruptedInertialJVP, u)
    mass_apply!(out, m.inner, u)
end
Magnetohydrodynamics.residual!(r, m::_CorruptedInertialJVP, u) = residual!(r, m.inner, u)
GeometricBase.invariants(m::_CorruptedInertialJVP, u) = invariants(m.inner, u)
function Magnetohydrodynamics.jvp!(Jv, m::_CorruptedInertialJVP, u, v)
    jvp!(Jv, m.inner, u, v)
    T = eltype(Jv)
    Jv .*= T(1.2)
    Jv .+= T(0.05) .* v
    return Jv
end

# Swapped-Lorentz wrapper (<dB_bar, B ^ alpha> instead of <dB, B_bar ^ alpha>) for verify_structure.
struct _SwappedLorentzInertial{M <: InertialMHD} <: AbstractFieldModel
    inner::M
end
Base.eltype(m::_SwappedLorentzInertial) = eltype(m.inner)
Magnetohydrodynamics.field_space(m::_SwappedLorentzInertial) = field_space(m.inner)
Magnetohydrodynamics.layout(m::_SwappedLorentzInertial) = layout(m.inner)
Magnetohydrodynamics.state_length(m::_SwappedLorentzInertial) = state_length(m.inner)
Magnetohydrodynamics.has_gauge(m::_SwappedLorentzInertial) = has_gauge(m.inner)
function Magnetohydrodynamics.mass_apply!(out, m::_SwappedLorentzInertial, u)
    mass_apply!(out, m.inner, u)
end
GeometricBase.invariants(m::_SwappedLorentzInertial, u) = invariants(m.inner, u)
function Magnetohydrodynamics.residual!(r, m::_SwappedLorentzInertial, u)
    residual!(r, m.inner, u)
    lay = layout(m.inner)
    nf = length(lay)
    uf = view(u, 1:nf)
    rf = view(r, 1:nf)
    bbar_x = field_view(uf, lay, :bbar_x)
    bbar_y = field_view(uf, lay, :bbar_y)
    bx = field_view(uf, lay, :bx)
    by = field_view(uf, lay, :by)
    rvx = field_view(rf, lay, :vx)
    rvy = field_view(rf, lay, :vy)
    dr = m.inner.complex
    dB = -bx * transpose(dr.Dy) + dr.Dx * by
    dBbar = -bbar_x * transpose(dr.Dy) + dr.Dx * bbar_y
    bx_q = m.inner.X0T_m * bx * m.inner.Y0_b
    by_q = m.inner.X0T_b * by * m.inner.Y0_m
    bbar_x_q = m.inner.X0T_m * bbar_x * m.inner.Y0_b
    bbar_y_q = m.inner.X0T_b * bbar_y * m.inner.Y0_m
    dB_q = m.inner.X0T_m * dB * m.inner.Y0_m
    dBbar_q = m.inner.X0T_m * dBbar * m.inner.Y0_m
    W = m.inner.W
    # Replace -dB*bbar_y with -dBbar*by in rvx, and +dB*bbar_x with +dBbar*bx in rvy
    rvx .+= m.inner.X0_m * (W .* (dB_q .* bbar_y_q .- dBbar_q .* by_q)) * m.inner.Y0T_b
    rvy .+= m.inner.X0_b * (W .* (dBbar_q .* bx_q .- dB_q .* bbar_x_q)) * m.inner.Y0T_m
    return r
end
function Magnetohydrodynamics.jvp!(Jv, m::_SwappedLorentzInertial, u, v)
    T = eltype(Jv)
    n = length(u)
    u_dual = [ForwardDiff.Dual{_InertialJVPTag}(u[i], v[i]) for i in 1:n]
    r_dual = Vector{eltype(u_dual)}(undef, n)
    residual!(r_dual, m, u_dual)
    for i in 1:n
        Jv[i] = convert(T, ForwardDiff.partials(r_dual[i], 1))
    end
    return Jv
end
function Magnetohydrodynamics._verify_invariants(
        m::_SwappedLorentzInertial, u::Vector{T}, atol::T, rtol::T
) where {T}
    return Magnetohydrodynamics._inertial_mhd_verify_invariants(
        m.inner, u, atol, rtol; eval_model = m
    )
end

# Mismatched quadrature control: induction uses coarser quadrature (nq = (1, 1)) than momentum.
struct _MismatchedQuadInertial{T, M <: InertialMHD{T}} <: AbstractFieldModel
    inner::M
    X0T_m_c::SparseMatrixCSC{T, Int}
    Y0_b_c::SparseMatrixCSC{T, Int}
    X0T_b_c::SparseMatrixCSC{T, Int}
    Y0_m_c::SparseMatrixCSC{T, Int}
    X0_m_c::SparseMatrixCSC{T, Int}
    Y0T_m_c::SparseMatrixCSC{T, Int}
    W_c::Matrix{T}
end

function _MismatchedQuadInertial(inner::InertialMHD{T}) where {T}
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
    return _MismatchedQuadInertial{T, typeof(inner)}(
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
Base.eltype(::_MismatchedQuadInertial{T}) where {T} = T
Magnetohydrodynamics.field_space(m::_MismatchedQuadInertial) = field_space(m.inner)
Magnetohydrodynamics.layout(m::_MismatchedQuadInertial) = layout(m.inner)
Magnetohydrodynamics.state_length(m::_MismatchedQuadInertial) = state_length(m.inner)
Magnetohydrodynamics.has_gauge(m::_MismatchedQuadInertial) = has_gauge(m.inner)
function Magnetohydrodynamics.mass_apply!(out, m::_MismatchedQuadInertial, u)
    mass_apply!(out, m.inner, u)
end
function Magnetohydrodynamics.project_constraints!(u, m::_MismatchedQuadInertial)
    project_constraints!(u, m.inner)
end
GeometricBase.invariants(m::_MismatchedQuadInertial, u) = invariants(m.inner, u)
function Magnetohydrodynamics.residual!(r, m::_MismatchedQuadInertial, u)
    residual!(r, m.inner, u)
    lay = layout(m.inner)
    nf = length(lay)
    uf = view(u, 1:nf)
    rf = view(r, 1:nf)
    vx = field_view(uf, lay, :vx)
    vy = field_view(uf, lay, :vy)
    bbar_x = field_view(uf, lay, :bbar_x)
    bbar_y = field_view(uf, lay, :bbar_y)
    rbbar_x = field_view(rf, lay, :bbar_x)
    rbbar_y = field_view(rf, lay, :bbar_y)

    vx_q = m.X0T_m_c * vx * m.Y0_b_c
    vy_q = m.X0T_b_c * vy * m.Y0_m_c
    bbar_x_q = m.X0T_m_c * bbar_x * m.Y0_b_c
    bbar_y_q = m.X0T_b_c * bbar_y * m.Y0_m_c
    f2_c = m.X0_m_c * (m.W_c .* (vx_q .* bbar_y_q .- vy_q .* bbar_x_q)) * m.Y0T_m_c
    dr = m.inner.complex
    rbbar_x .= -f2_c * dr.Dy
    rbbar_y .= transpose(dr.Dx) * f2_c
    return r
end
function Magnetohydrodynamics.jvp!(Jv, m::_MismatchedQuadInertial, u, v)
    jvp!(Jv, m.inner, u, v)
    lay = layout(m.inner)
    nf = length(lay)
    uf = view(u, 1:nf)
    vf = view(v, 1:nf)
    jf = view(Jv, 1:nf)
    vx = field_view(uf, lay, :vx)
    vy = field_view(uf, lay, :vy)
    bbar_x = field_view(uf, lay, :bbar_x)
    bbar_y = field_view(uf, lay, :bbar_y)
    dvx = field_view(vf, lay, :vx)
    dvy = field_view(vf, lay, :vy)
    dbbar_x = field_view(vf, lay, :bbar_x)
    dbbar_y = field_view(vf, lay, :bbar_y)
    jbbar_x = field_view(jf, lay, :bbar_x)
    jbbar_y = field_view(jf, lay, :bbar_y)

    vx_q = m.X0T_m_c * vx * m.Y0_b_c
    vy_q = m.X0T_b_c * vy * m.Y0_m_c
    bbar_x_q = m.X0T_m_c * bbar_x * m.Y0_b_c
    bbar_y_q = m.X0T_b_c * bbar_y * m.Y0_m_c
    dvx_q = m.X0T_m_c * dvx * m.Y0_b_c
    dvy_q = m.X0T_b_c * dvy * m.Y0_m_c
    dbbar_x_q = m.X0T_m_c * dbbar_x * m.Y0_b_c
    dbbar_y_q = m.X0T_b_c * dbbar_y * m.Y0_m_c
    df2_c = m.X0_m_c *
            (m.W_c .* (dvx_q .* bbar_y_q .+ vx_q .* dbbar_y_q .-
              dvy_q .* bbar_x_q .- vy_q .* dbbar_x_q)) * m.Y0T_m_c
    dr = m.inner.complex
    jbbar_x .= -df2_c * dr.Dy
    jbbar_y .= transpose(dr.Dx) * df2_c
    return Jv
end

@testset "InertialMHD construction, layout, and validation" begin
    for T in (Float64, Float32)
        for p in 1:4
            V0_per = BSplineBasis(UniformMesh(6, zero(T) .. T(2π)), p, Periodic()) ⊗
                     BSplineBasis(UniformMesh(5, zero(T) .. T(2π)), p, Periodic())
            dr_per = DeRhamComplex(V0_per; form = :curl)
            for de in (zero(T), T(0.2))
                m_per = InertialMHD(dr_per; de = de)
                m_per2 = InertialMHD(V0_per; de = de)

                @test m_per isa AbstractFieldModel
                @test eltype(m_per) === T
                @test eltype(typeof(m_per)) === T
                @test m_per.de === de
                @test dynamical_fields(m_per) == (:vx, :vy, :bbar_x, :bbar_y)
                @test algebraic_fields(m_per) == (:bx, :by, :p)
                @test has_gauge(m_per) === true
                @test state_length(m_per) == length(layout(m_per)) + 1
                @test state_length(m_per2) == state_length(m_per)
                @test field_space(m_per) isa MultiFieldSpace{T}
                @test SimpleSplines.quadrature_nodes(field_space(m_per)[:vx].quadrature) ==
                      SimpleSplines.quadrature_nodes(dr_per.Q2)
                @test SimpleSplines.quadrature_nodes(field_space(m_per)[:bbar_x].quadrature) ==
                      SimpleSplines.quadrature_nodes(dr_per.Q2)
                @test SimpleSplines.quadrature_nodes(field_space(m_per)[:bx].quadrature) ==
                      SimpleSplines.quadrature_nodes(dr_per.Q2)
            end

            # -zero(T) normalizes cleanly to +zero(T)
            m_negz = InertialMHD(dr_per; de = -zero(T))
            @test iszero(m_negz.de) && !signbit(m_negz.de)

            V0_dir = BSplineBasis(UniformMesh(6, zero(T) .. one(T)), p, Dirichlet()) ⊗
                     BSplineBasis(UniformMesh(5, zero(T) .. T(1.5)), p, Dirichlet())
            m_dir = InertialMHD(V0_dir; de = T(0.2))
            @test eltype(m_dir) === T
            @test dynamical_fields(m_dir) == (:vx, :vy, :bbar_x, :bbar_y)
            @test algebraic_fields(m_dir) == (:bx, :by, :p)
            @test has_gauge(m_dir) === false
            @test state_length(m_dir) == length(layout(m_dir))

            # Explicit custom nq forwarded cleanly (both scalar and 2-tuple)
            m_nq = InertialMHD(V0_per; de = T(0.2), nq = (p + 2, p + 3))
            @test state_length(m_nq) == state_length(InertialMHD(V0_per; de = T(0.2)))
            @test size(m_nq.W) == (6 * (p + 2), 5 * (p + 3))
            m_nq_scalar = InertialMHD(V0_per; de = T(0.2), nq = p + 2)
            @test size(m_nq_scalar.W) == (6 * (p + 2), 5 * (p + 2))
        end

        V0_chk = BSplineBasis(UniformMesh(5, zero(T) .. one(T)), 2, Periodic()) ⊗
                 BSplineBasis(UniformMesh(5, zero(T) .. one(T)), 2, Periodic())
        dr_chk = DeRhamComplex(V0_chk; form = :curl)

        # Reject invalid nq
        for bad_nq in (true, false, 0, -1, (2,), (2, 0), (true, 2), (2, false), "3")
            @test_throws r"^ArgumentError: InertialMHD: nq" InertialMHD(V0_chk; nq = bad_nq)
        end

        # Reject invalid de
        for bad_de in (true, false, 1 + 0im, "0.2", T(NaN), T(Inf), -T(Inf), -T(0.1))
            @test_throws r"^ArgumentError: InertialMHD: de must be a finite Real >= 0" InertialMHD(
                dr_chk; de = bad_de)
            @test_throws r"^ArgumentError: InertialMHD: de must be a finite Real >= 0" InertialMHD(
                V0_chk; de = bad_de)
        end
        if T === Float32
            @test_throws r"^ArgumentError: InertialMHD: de overflows in Float32" InertialMHD(
                dr_chk; de = 1e40)
            @test_throws r"^ArgumentError: InertialMHD: de\^2 overflows in Float32" InertialMHD(
                dr_chk; de = 1e20)
            @test_throws r"^ArgumentError: InertialMHD: positive de underflows to zero in Float32" InertialMHD(
                dr_chk; de = 1e-46)
            @test_throws r"^ArgumentError: InertialMHD: positive de\^2 underflows to zero in Float32" InertialMHD(
                dr_chk; de = 1e-25)

            # Float64 assembly of S_B preserves positive definiteness on stiff Float32 scales
            V0_stiff32 = BSplineBasis(UniformMesh(5, 0.0f0 .. Float32(2π)), 2, Periodic()) ⊗
                         BSplineBasis(UniformMesh(5, 0.0f0 .. Float32(2π)), 2, Periodic())
            m_stiff32 = InertialMHD(V0_stiff32; de = 10000.0f0)
            @test m_stiff32 isa InertialMHD{Float32}
            u_stiff32 = zeros(Float32, state_length(m_stiff32))
            @test project_constraints!(u_stiff32, m_stiff32) === u_stiff32

            V0_tiny32 = BSplineBasis(UniformMesh(5, 0.0f0 .. 1.0f-4), 2, Periodic()) ⊗
                        BSplineBasis(UniformMesh(5, 0.0f0 .. 1.0f-4), 2, Periodic())
            m_tiny32 = InertialMHD(V0_tiny32; de = 0.2f0)
            @test m_tiny32 isa InertialMHD{Float32}
            u_tiny32 = zeros(Float32, state_length(m_tiny32))
            @test project_constraints!(u_tiny32, m_tiny32) === u_tiny32
        else
            @test_throws r"^ArgumentError: InertialMHD: de\^2 overflows in Float64" InertialMHD(
                dr_chk; de = 1e200)
            @test_throws r"^ArgumentError: InertialMHD: positive de\^2 underflows to zero in Float64" InertialMHD(
                dr_chk; de = nextfloat(0.0))

            # S_B assembly overflow on a small domain with extreme finite de
            V0_tiny64 = BSplineBasis(UniformMesh(5, 0.0 .. 1.0e-4), 2, Periodic()) ⊗
                        BSplineBasis(UniformMesh(5, 0.0 .. 1.0e-4), 2, Periodic())
            @test_throws r"^ArgumentError: InertialMHD: electron-inertia operator S_B overflows" InertialMHD(
                V0_tiny64; de = 1.0e150)
        end

        # Numerically singular S_B at extreme finite de throws ArgumentError instead of PosDefException
        V0_ext = BSplineBasis(UniformMesh(5, zero(T) .. T(2π)), 2, Periodic()) ⊗
                 BSplineBasis(UniformMesh(5, zero(T) .. T(2π)), 2, Periodic())
        @test_throws r"^ArgumentError: InertialMHD: electron-inertia operator S_B is not positive definite" InertialMHD(
            V0_ext; de = T(1e10))

        # Reject form = :div
        dr_div = DeRhamComplex(V0_chk; form = :div)
        @test_throws r"^ArgumentError: InertialMHD: DeRhamComplex must have form === :curl" InertialMHD(dr_div)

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
            @test_throws r"^ArgumentError: InertialMHD: unsupported boundary conditions" InertialMHD(dr_bad)
            @test_throws r"^ArgumentError: InertialMHD: unsupported boundary conditions" InertialMHD(bad_V0)
        end
    end
end

@testset "InertialMHD vector guards and hostile inputs" begin
    rng = MersenneTwister(1101)
    for T in (Float64, Float32)
        V0 = BSplineBasis(UniformMesh(5, zero(T) .. T(2π)), 2, Periodic()) ⊗
             BSplineBasis(UniformMesh(4, zero(T) .. T(2π)), 2, Periodic())
        for de in (zero(T), T(0.2))
            m = InertialMHD(V0; de = de)
            n = state_length(m)
            u = _random_inertial_state(m, rng)
            v = randn(rng, T, n)
            out = zeros(T, n)
            sentinel = fill(T(42), n)

            # Return identity and zeroing of algebraic + gauge slots in mass_apply!
            out .= sentinel
            @test mass_apply!(out, m, u) === out
            lay_m = layout(m)
            of = view(out, 1:length(lay_m))
            @test iszero(field_view(of, lay_m, :bx))
            @test iszero(field_view(of, lay_m, :by))
            @test iszero(field_view(of, lay_m, :p))
            @test iszero(out[end])

            @test residual!(out, m, u) === out
            @test jvp!(out, m, u, v) === out

            # project_constraints! enforces inertia relation, zero-mean P, and zero lambda
            u_proj = copy(u)
            uf_p = view(u_proj, 1:length(lay_m))
            field_view(uf_p, lay_m, :bx) .+= T(1.5)
            field_view(uf_p, lay_m, :by) .-= T(0.8)
            field_view(uf_p, lay_m, :p) .+= T(2.5)
            u_proj[end] = T(3.7)
            @test project_constraints!(u_proj, m) === u_proj
            @test iszero(u_proj[end])
            @test abs(dot(m.iota0, field_view(uf_p, lay_m, :p))) <=
                  T(64) * eps(T) * norm(m.iota0) * max(norm(u_proj), one(T))
            residual!(out, m, u_proj)
            rb_norm = hypot(
                norm(field_view(of, lay_m, :bx)), norm(field_view(of, lay_m, :by))
            )
            @test rb_norm <= T(128) * eps(T) * max(norm(u_proj), one(T))
            if iszero(de)
                @test field_view(uf_p, lay_m, :bx) == field_view(uf_p, lay_m, :bbar_x)
                @test field_view(uf_p, lay_m, :by) == field_view(uf_p, lay_m, :bbar_y)
            else
                @test norm(field_view(uf_p, lay_m, :bx) .-
                           field_view(uf_p, lay_m, :bbar_x)) > T(1e-3)
            end

            # Length mismatch (DimensionMismatch) and out untouched
            short = zeros(T, n - 1)
            long = zeros(T, n + 1)
            out .= sentinel
            @test_throws r"^DimensionMismatch: mass_apply!: out has length" mass_apply!(
                short, m, u)
            @test_throws r"^DimensionMismatch: mass_apply!: u has length" mass_apply!(
                out, m, long)
            @test out == sentinel
            @test_throws r"^DimensionMismatch: residual!: r has length" residual!(
                short, m, u)
            @test_throws r"^DimensionMismatch: residual!: u has length" residual!(
                out, m, long)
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
            u_off = _InertialOffsetVec(copy(u))
            v_off = _InertialOffsetVec(copy(v))
            out_off = _InertialOffsetVec(copy(out))
            @test_throws r"^ArgumentError: mass_apply!: out must use 1-based indexing" mass_apply!(
                out_off, m, u)
            @test_throws r"^ArgumentError: mass_apply!: u must use 1-based indexing" mass_apply!(
                out, m, u_off)
            @test_throws r"^ArgumentError: residual!: r must use 1-based indexing" residual!(
                out_off, m, u)
            @test_throws r"^ArgumentError: residual!: u must use 1-based indexing" residual!(
                out, m, u_off)
            @test_throws r"^ArgumentError: jvp!: Jv must use 1-based indexing" jvp!(
                out_off, m, u, v)
            @test_throws r"^ArgumentError: jvp!: u must use 1-based indexing" jvp!(
                out, m, u_off, v)
            @test_throws r"^ArgumentError: jvp!: v must use 1-based indexing" jvp!(
                out, m, u, v_off)
            @test_throws r"^ArgumentError: project_constraints!: u must use 1-based indexing" project_constraints!(
                u_off, m)
            @test_throws r"^ArgumentError: invariants: u must use 1-based indexing" invariants(
                m, u_off)
            @test_throws r"^ArgumentError: reconstruct_potential: u must use 1-based indexing" reconstruct_potential(
                m, u_off)

            # Aliasing (ArgumentError)
            @test_throws r"^ArgumentError: mass_apply!: output aliases input u" mass_apply!(
                u, m, u)
            @test_throws r"^ArgumentError: residual!: output aliases input u" residual!(
                u, m, u)
            @test_throws r"^ArgumentError: jvp!: output aliases input u" jvp!(u, m, u, v)
            @test_throws r"^ArgumentError: jvp!: output aliases input v" jvp!(v, m, u, v)
            buf = zeros(T, n + 2)
            @test_throws r"^ArgumentError: residual!: output aliases input u" residual!(
                view(buf, 1:n), m, view(buf, 2:(n + 1))
            )

            # Element-type / narrowing guards matching IdealMHD
            if T === Float64
                narrow_out = zeros(Float32, n)
                @test_throws r"^ArgumentError: mass_apply!: output element type" mass_apply!(
                    narrow_out, m, u)
                @test_throws r"^ArgumentError: residual!: output element type" residual!(
                    narrow_out, m, u)
                @test_throws r"^ArgumentError: jvp!: output element type" jvp!(
                    narrow_out, m, u, v)
                @test_throws r"^ArgumentError: project_constraints!: state element type" project_constraints!(
                    narrow_out, m)
            else
                wide_u = Float64.(u)
                @test_throws r"^ArgumentError: mass_apply!: output element type" mass_apply!(
                    out, m, wide_u)
                @test_throws r"^ArgumentError: residual!: output element type" residual!(
                    out, m, wide_u)
                @test_throws r"^ArgumentError: jvp!: output element type" jvp!(
                    out, m, wide_u, v)
                @test_throws r"^ArgumentError: project_constraints!: state element type" project_constraints!(
                    wide_u, m)
                @test_throws r"^ArgumentError: invariants: u element type" invariants(
                    m, wide_u)
                @test_throws r"^ArgumentError: reconstruct_potential: u element type" reconstruct_potential(
                    m, wide_u)
            end
            @test_throws r"^ArgumentError: invariants: u element type" invariants(
                m, fill(true, n))
            @test_throws r"^ArgumentError: invariants: u element type" invariants(
                m, Complex{T}.(u))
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
            m_ref = zeros(T, n)
            mass_apply!(m_ref, m, u)
            for k in (-8, -4, 4, 8)
                s = T(10.0^k)
                mass_apply!(out, m, s .* u)
                @test norm(out .- s .* m_ref) <= T(32) * eps(T) * norm(s .* m_ref)
            end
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
end

@testset "InertialMHD exact d_e = 0 reduction to IdealMHD" begin
    rng = MersenneTwister(1202)
    for T in (Float64, Float32)
        f_abstol = T === Float64 ? 1e-13 : 2.0f-6
        for p in 1:4
            mesh_cases = (
                BSplineBasis(UniformMesh(6, zero(T) .. T(2π)), p, Periodic()) ⊗
                BSplineBasis(UniformMesh(5, zero(T) .. T(2π)), p, Periodic()),
                BSplineBasis(GradedMesh(6, zero(T) .. T(2π)), p, Periodic()) ⊗
                BSplineBasis(GradedMesh(5, zero(T) .. T(2π)), p, Periodic()),
                BSplineBasis(UniformMesh(5, zero(T) .. one(T)), p, Dirichlet()) ⊗
                BSplineBasis(UniformMesh(4, zero(T) .. T(1.3)), p, Dirichlet()),
                BSplineBasis(GradedMesh(5, zero(T) .. one(T)), p, Dirichlet()) ⊗
                BSplineBasis(GradedMesh(4, zero(T) .. T(1.3)), p, Dirichlet())
            )
            for V0 in mesh_cases
                dr = DeRhamComplex(V0; form = :curl)
                m_id = IdealMHD(dr)
                m_in = InertialMHD(dr; de = zero(T))

                u_in = _random_inertial_state(m_in, rng; guide_bx = T(0.6), guide_by = T(-0.4))
                e_init = invariants(m_in, u_in).energy
                u_in .*= sqrt(T(0.25) / e_init)
                project_constraints!(u_in, m_in)

                lay_id = layout(m_id)
                lay_in = layout(m_in)
                u_id = zeros(T, state_length(m_id))
                uf_id = view(u_id, 1:length(lay_id))
                uf_in = view(u_in, 1:length(lay_in))
                copyto!(field_view(uf_id, lay_id, :vx), field_view(uf_in, lay_in, :vx))
                copyto!(field_view(uf_id, lay_id, :vy), field_view(uf_in, lay_in, :vy))
                copyto!(field_view(uf_id, lay_id, :bx), field_view(uf_in, lay_in, :bbar_x))
                copyto!(field_view(uf_id, lay_id, :by), field_view(uf_in, lay_in, :bbar_y))
                copyto!(field_view(uf_id, lay_id, :p), field_view(uf_in, lay_in, :p))
                if has_gauge(m_id)
                    u_id[end] = u_in[end]
                end

                # Residual comparison
                r_id = Vector{T}(undef, state_length(m_id))
                r_in = Vector{T}(undef, state_length(m_in))
                residual!(r_id, m_id, u_id)
                residual!(r_in, m_in, u_in)
                rf_id = view(r_id, 1:length(lay_id))
                rf_in = view(r_in, 1:length(lay_in))
                r_scale = max(norm(r_id), one(T))
                @test norm(field_view(rf_in, lay_in, :vx) .-
                           field_view(rf_id, lay_id, :vx)) <=
                      T(64) * eps(T) * r_scale
                @test norm(field_view(rf_in, lay_in, :vy) .-
                           field_view(rf_id, lay_id, :vy)) <=
                      T(64) * eps(T) * r_scale
                @test norm(field_view(rf_in, lay_in, :bbar_x) .-
                           field_view(rf_id, lay_id, :bx)) <= T(64) * eps(T) * r_scale
                @test norm(field_view(rf_in, lay_in, :bbar_y) .-
                           field_view(rf_id, lay_id, :by)) <= T(64) * eps(T) * r_scale
                @test norm(field_view(rf_in, lay_in, :bx)) <= T(64) * eps(T) * r_scale
                @test norm(field_view(rf_in, lay_in, :by)) <= T(64) * eps(T) * r_scale
                @test norm(field_view(rf_in, lay_in, :p) .-
                           field_view(rf_id, lay_id, :p)) <=
                      T(64) * eps(T) * r_scale
                if has_gauge(m_id)
                    @test abs(r_in[end] - r_id[end]) <= T(64) * eps(T) * r_scale
                end

                # Invariants comparison
                inv_id = invariants(m_id, u_id)
                inv_in = invariants(m_in, u_in)
                @test iszero(inv_in.inertial_energy)
                for k in (:energy, :kinetic_energy, :magnetic_energy, :cross_helicity,
                    :magnetic_flux_x, :magnetic_flux_y, :magnetic_potential_l2)
                    v_id = getfield(inv_id, k)
                    v_in = getfield(inv_in, k)
                    @test abs(v_in - v_id) <= T(64) * eps(T) * max(abs(v_id), one(T))
                end
                @test abs(inv_in.div_v_norm - inv_id.div_v_norm) <= T(64) * eps(T)
                @test abs(inv_in.div_bbar_norm - inv_id.div_b_norm) <= T(64) * eps(T)
                @test abs(inv_in.div_b_norm - inv_id.div_b_norm) <= T(64) * eps(T)

                # 10-step ImplicitMidpoint trajectory comparison (only on p = 2 uniform/graded)
                if p == 2
                    dt = T(0.02)
                    linsolve = T === Float64 ? GeometricSolvers.UMFPACKFactorization() :
                               GeometricSolvers.LUFactorization()
                    u_id_t = copy(u_id)
                    u_in_t = copy(u_in)
                    c_id = init_integrator(
                        m_id, ImplicitMidpoint(), u_id_t, dt;
                        linsolve = linsolve, f_abstol = f_abstol
                    )
                    c_in = init_integrator(
                        m_in, ImplicitMidpoint(), u_in_t, dt;
                        linsolve = linsolve, f_abstol = f_abstol
                    )
                    res_id = integrate!(u_id_t, c_id, 10)
                    res_in = integrate!(u_in_t, c_in, 10)
                    @test res_id.converged === true
                    @test res_in.converged === true
                    @test norm(u_in_t .- u_in) > T(1e-4) * norm(u_in)

                    uf_id_t = view(u_id_t, 1:length(lay_id))
                    uf_in_t = view(u_in_t, 1:length(lay_in))
                    u_scale = max(norm(u_id_t), one(T))
                    tol_traj = T(64) * eps(T) * u_scale
                    @test norm(field_view(uf_in_t, lay_in, :vx) .-
                               field_view(uf_id_t, lay_id, :vx)) <= tol_traj
                    @test norm(field_view(uf_in_t, lay_in, :vy) .-
                               field_view(uf_id_t, lay_id, :vy)) <= tol_traj
                    @test norm(field_view(uf_in_t, lay_in, :bbar_x) .-
                               field_view(uf_id_t, lay_id, :bx)) <= tol_traj
                    @test norm(field_view(uf_in_t, lay_in, :bbar_y) .-
                               field_view(uf_id_t, lay_id, :by)) <= tol_traj
                    @test norm(field_view(uf_in_t, lay_in, :bx) .-
                               field_view(uf_id_t, lay_id, :bx)) <= tol_traj
                    @test norm(field_view(uf_in_t, lay_in, :by) .-
                               field_view(uf_id_t, lay_id, :by)) <= tol_traj
                end
            end
        end
    end
end

@testset "InertialMHD analytic JVP and midpoint DAE pencil rank" begin
    rng = MersenneTwister(1303)
    for T in (Float64, Float32)
        for p in 1:4
            cases = (
                BSplineBasis(UniformMesh(6, zero(T) .. T(2π)), p, Periodic()) ⊗
                BSplineBasis(UniformMesh(5, zero(T) .. T(1.8π)), p, Periodic()),
                BSplineBasis(GradedMesh(6, zero(T) .. T(2π)), p, Periodic()) ⊗
                BSplineBasis(GradedMesh(5, zero(T) .. T(2π)), p, Periodic()),
                BSplineBasis(UniformMesh(5, zero(T) .. one(T)), p, Dirichlet()) ⊗
                BSplineBasis(UniformMesh(4, zero(T) .. T(1.3)), p, Dirichlet()),
                BSplineBasis(GradedMesh(5, zero(T) .. one(T)), p, Dirichlet()) ⊗
                BSplineBasis(GradedMesh(4, zero(T) .. T(1.3)), p, Dirichlet())
            )
            for V0 in cases, de in (zero(T), T(0.2))

                m = InertialMHD(V0; de = de)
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
            for de in (zero(T), T(0.2))
                m = InertialMHD(V0; de = de)
                @test has_gauge(m) === expect_gauge
                u = _random_inertial_state(m, rng)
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
end

@testset "InertialMHD hot-path zero allocations" begin
    rng = MersenneTwister(1404)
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
                for de in (zero(T), T(0.2))
                    m = @inferred InertialMHD(V0; de = de)
                    n = state_length(m)
                    u = _random_inertial_state(m, rng)
                    v = randn(rng, T, n)
                    out = Vector{T}(undef, n)

                    # Constructors, accessors and hot paths infer concretely for both d_e branches
                    @test @inferred(field_space(m)) === m.space
                    @test @inferred(InertialMHDPreconditioner(m)) isa
                          InertialMHDPreconditioner{T}
                    @test @inferred(mass_apply!(out, m, u)) === out
                    @test @inferred(residual!(out, m, u)) === out
                    @test @inferred(jvp!(out, m, u, v)) === out

                    # Guarded against --check-bounds=yes (skipped where a run forces --check-bounds=yes)
                    if Base.JLOptions().check_bounds != 1
                        @test _inertial_alloc_ctrl(collect, u) > 0
                        @test _inertial_alloc_mass!(out, m, u) == 0
                        @test _inertial_alloc_residual!(out, m, u) == 0
                        @test _inertial_alloc_jvp!(out, m, u, v) == 0
                        if iszero(de)
                            @test _inertial_alloc_project!(u, m) == 0
                        end
                    end
                end
            end
        end
    end
end

@testset "InertialMHD verify_structure" begin
    rng = MersenneTwister(1505)
    for T in (Float64, Float32)
        for V0 in (
            BSplineBasis(UniformMesh(5, zero(T) .. T(2π)), 2, Periodic()) ⊗
            BSplineBasis(UniformMesh(4, zero(T) .. T(2π)), 3, Periodic()),
            BSplineBasis(GradedMesh(5, zero(T) .. T(2π)), 2, Periodic()) ⊗
            BSplineBasis(GradedMesh(4, zero(T) .. T(2π)), 2, Periodic()),
            BSplineBasis(UniformMesh(5, zero(T) .. one(T)), 2, Dirichlet()) ⊗
            BSplineBasis(UniformMesh(4, zero(T) .. T(1.3)), 2, Dirichlet())
        )
            for de in (zero(T), T(0.2))
                m = InertialMHD(V0; de = de)
                u = _random_inertial_state(m, rng; guide_bx = T(0.8), guide_by = T(-0.5))
                res = verify_structure(m, u)
                @test res.passed === true
                @test res.jvp_error <= T(128) * eps(T)
                @test res.elliptic_error <= T(128) * eps(T)
                @test all(e -> e <= T(128) * eps(T), values(res.invariant_errors))
                @test haskey(res.invariant_errors, :energy)
                @test haskey(res.invariant_errors, :cross_helicity)
                @test haskey(res.invariant_errors, :div_bbar)
                if has_gauge(m)
                    @test haskey(res.invariant_errors, :magnetic_flux_x)
                    @test haskey(res.invariant_errors, :magnetic_flux_y)
                end

                # Corrupted JVP must fail
                res_bad_jvp = verify_structure(_CorruptedInertialJVP(m), u)
                @test res_bad_jvp.passed === false
                @test res_bad_jvp.jvp_error > T(0.1)
                @test_throws r"^AssertionError: verify_structure failed" verify_structure(
                    _CorruptedInertialJVP(m), u; throw_on_failure = true
                )

                # Broken inertia relation (B != S_B^{-1} M1 B_bar) must fail elliptic check
                lay_m = layout(m)
                u_bad_b = copy(u)
                field_view(view(u_bad_b, 1:length(lay_m)), lay_m, :bx) .+= T(0.5)
                res_bad_b = verify_structure(m, u_bad_b)
                @test res_bad_b.passed === false
                @test res_bad_b.elliptic_error > T(1e-2)

                # Swapped Lorentz coupling must fail energy and cross helicity when de > 0
                if !iszero(de)
                    res_swap = verify_structure(_SwappedLorentzInertial(m), u)
                    @test res_swap.passed === false
                    @test res_swap.invariant_errors.energy > T(1e-4)
                    @test res_swap.invariant_errors.cross_helicity > T(5e-6)
                    @test_throws r"^AssertionError: verify_structure failed" verify_structure(
                        _SwappedLorentzInertial(m), u; throw_on_failure = true
                    )

                    # Asymmetric electron-inertia operator S_B must fail elliptic check
                    sb_asym = copy(m.S_B)
                    sb_asym[1, 2] += max(norm(m.S_B), 1.0)
                    m_asym_sb = typeof(m)(
                        (fn === :S_B ? sb_asym : getfield(m, fn)
                    for fn in fieldnames(InertialMHD))...
                    )
                    res_asym = verify_structure(m_asym_sb, u)
                    @test res_asym.passed === false
                    @test res_asym.elliptic_error > T(0.1)
                    @test_throws r"^AssertionError: verify_structure failed" verify_structure(
                        m_asym_sb, u; throw_on_failure = true
                    )
                end

                # Non-divergence-free B_bar with nonzero P: pressure work subtraction preserves cross helicity
                u_nondiv = copy(u)
                uf_nd = view(u_nondiv, 1:length(lay_m))
                randn!(rng, field_view(uf_nd, lay_m, :bbar_x))
                randn!(rng, field_view(uf_nd, lay_m, :bbar_y))
                randn!(rng, field_view(uf_nd, lay_m, :p))
                project_constraints!(u_nondiv, m)
                res_nd = verify_structure(m, u_nondiv)
                @test res_nd.passed === true
                @test res_nd.invariant_errors.cross_helicity <= T(128) * eps(T)

                # Periodic pressure gauge: projected constant P0 = 1 passes, unprojected fails
                if has_gauge(m)
                    u_const_p = copy(u)
                    fill!(field_view(view(u_const_p, 1:length(lay_m)), lay_m, :p), one(T))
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
end

@testset "InertialMHD weak potential reconstruction and invariants" begin
    rng = MersenneTwister(1606)
    expected_keys = (
        :energy, :kinetic_energy, :magnetic_energy, :inertial_energy,
        :cross_helicity, :div_v_norm, :div_bbar_norm, :div_b_norm,
        :magnetic_flux_x, :magnetic_flux_y, :magnetic_potential_l2
    )
    for T in (Float64, Float32)
        de = T(0.2)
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
                m = InertialMHD(V0; de = de)
                dr = m.complex
                u = _random_inertial_state(m, rng; guide_bx = gbx, guide_by = gby)
                a_hat = reconstruct_potential(m, u)

                @test size(a_hat) == size(dr.V2)
                @test eltype(a_hat) === T

                lay = layout(m)
                uf = view(u, 1:length(lay))
                vx = field_view(uf, lay, :vx)
                vy = field_view(uf, lay, :vy)
                bbar_x = field_view(uf, lay, :bbar_x)
                bbar_y = field_view(uf, lay, :bbar_y)
                bx = field_view(uf, lay, :bx)
                by = field_view(uf, lay, :by)

                M1x = SimpleSplines.mixed_matrix(dr.Q1[1])
                M1y = SimpleSplines.mixed_matrix(dr.Q1[2])
                M1 = blockdiag(M1x, M1y)
                M2 = SimpleSplines.mixed_matrix(dr.Q2)

                qx1x, qy1x = SimpleSplines.quadratures(dr.Q1[1])
                qx1y, qy1y = SimpleSplines.quadratures(dr.Q1[2])
                ι1x = kron(
                    SimpleSplines.basis_integrals(qy1x),
                    SimpleSplines.basis_integrals(qx1x)
                )
                ι1y = kron(
                    SimpleSplines.basis_integrals(qy1y),
                    SimpleSplines.basis_integrals(qx1y)
                )
                qx0, qy0 = SimpleSplines.quadratures(dr.Q0)
                area = sum(SimpleSplines.basis_integrals(qx0)) *
                       sum(SimpleSplines.basis_integrals(qy0))

                rhs = vcat(M1x * vec(bbar_x), M1y * vec(bbar_y))
                if has_gauge(m)
                    rhs[1:length(bbar_x)] .-= (dot(ι1x, vec(bbar_x)) / area) .* ι1x
                    rhs[(length(bbar_x) + 1):end] .-= (dot(ι1y, vec(bbar_y)) / area) .* ι1y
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
                cb = dr.C * vcat(vec(bx), vec(by))
                ie_ref = (de * de / T(2)) * dot(cb, M2 * cb)
                e_ref = ke_ref +
                        (dot(vec(bx), M1x * vec(bbar_x)) +
                         dot(vec(by), M1y * vec(bbar_y))) /
                        T(2)
                ch_ref = dot(vec(vx), M1x * vec(bbar_x)) + dot(vec(vy), M1y * vec(bbar_y))
                dv_ref = norm(dr.G' * (M1 * vcat(vec(vx), vec(vy))), Inf)
                dbbar_ref = norm(dr.G' * (M1 * vcat(vec(bbar_x), vec(bbar_y))), Inf)
                db_ref = norm(dr.G' * (M1 * vcat(vec(bx), vec(by))), Inf)
                fx_ref = dot(ι1x, vec(bbar_x))
                fy_ref = dot(ι1y, vec(bbar_y))
                ap_ref = dot(vec(a_hat), M2 * vec(a_hat)) / T(2)

                @test isapprox(inv_u.kinetic_energy, ke_ref; rtol = T(32) * eps(T))
                @test isapprox(inv_u.magnetic_energy, me_ref; rtol = T(32) * eps(T))
                @test isapprox(inv_u.inertial_energy, ie_ref; rtol = T(32) * eps(T))
                @test inv_u.inertial_energy > zero(T)
                @test isapprox(inv_u.energy, e_ref; rtol = T(32) * eps(T))
                @test isapprox(
                    inv_u.energy,
                    inv_u.kinetic_energy + inv_u.magnetic_energy + inv_u.inertial_energy;
                    rtol = T(64) * eps(T)
                )
                @test isapprox(inv_u.cross_helicity, ch_ref; rtol = T(32) * eps(T))
                @test isapprox(
                    inv_u.div_v_norm, dv_ref;
                    atol = T(32) * eps(T) * norm(vcat(vec(vx), vec(vy)))
                )
                @test isapprox(
                    inv_u.div_bbar_norm, dbbar_ref;
                    atol = T(32) * eps(T) * norm(vcat(vec(bbar_x), vec(bbar_y)))
                )
                @test isapprox(
                    inv_u.div_b_norm, db_ref;
                    atol = T(32) * eps(T) * norm(vcat(vec(bx), vec(by)))
                )
                @test isapprox(
                    inv_u.magnetic_flux_x, fx_ref;
                    rtol = T(32) * eps(T), atol = T(32) * eps(T)
                )
                @test isapprox(
                    inv_u.magnetic_flux_y, fy_ref;
                    rtol = T(32) * eps(T), atol = T(32) * eps(T)
                )
                @test isapprox(inv_u.magnetic_potential_l2, ap_ref; rtol = T(32) * eps(T))
            end
        end
    end
end

@noinline function _inertial_check_im_conservation(
        @nospecialize(m), rng::AbstractRNG, ::Type{T},
        dt::T, nsteps::Int, f_abstol::T, bound::T
) where {T}
    u0 = _random_inertial_state(m, rng; guide_bx = T(0.6), guide_by = T(-0.4))
    e_init = invariants(m, u0).energy
    u0 .*= sqrt(T(0.25) / e_init)
    project_constraints!(u0, m)
    i0 = invariants(m, u0)

    pc = InertialMHDPreconditioner(m)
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
    @test isapprox(
        i1.energy,
        i1.kinetic_energy + i1.magnetic_energy + i1.inertial_energy;
        rtol = T(128) * eps(T)
    )
    ch_denom = max(abs(i0.cross_helicity), i0.energy)
    @test abs(i1.cross_helicity - i0.cross_helicity) / ch_denom <= bound
    @test i1.div_v_norm <= bound
    @test i1.div_bbar_norm <= bound
    @test i1.div_b_norm <= bound
    if has_gauge(m)
        fx_denom = max(abs(i0.magnetic_flux_x), one(T))
        fy_denom = max(abs(i0.magnetic_flux_y), one(T))
        @test abs(i1.magnetic_flux_x - i0.magnetic_flux_x) / fx_denom <= bound
        @test abs(i1.magnetic_flux_y - i0.magnetic_flux_y) / fy_denom <= bound
    end
    return nothing
end

@noinline function _inertial_check_gl_conservation(
        @nospecialize(m), rng::AbstractRNG, ::Type{T},
        dt::T, nsteps::Int, f_abstol::T, bound::T
) where {T}
    u0 = _random_inertial_state(m, rng; guide_bx = T(0.5), guide_by = T(-0.3))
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
    @test i1.div_bbar_norm <= bound
    @test i1.div_b_norm <= bound
    if has_gauge(m)
        fx_denom = max(abs(i0.magnetic_flux_x), one(T))
        fy_denom = max(abs(i0.magnetic_flux_y), one(T))
        @test abs(i1.magnetic_flux_x - i0.magnetic_flux_x) / fx_denom <= bound
        @test abs(i1.magnetic_flux_y - i0.magnetic_flux_y) / fy_denom <= bound
    end
    return nothing
end

@testset "InertialMHD multi-step conservation and quadrature-mismatch control" begin
    rng = MersenneTwister(1707)
    for T in (Float64, Float32)
        de = T(0.2)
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
                _inertial_check_im_conservation(
                    InertialMHD(V0; de = de), rng, T, dt, nsteps_im, f_abstol, bound)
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
                _inertial_check_gl_conservation(
                    InertialMHD(V0; de = de), rng, T, dt, nsteps_gl, f_abstol, bound)
            end
        end

        # Quadrature-mismatch must-fail control: breaks energy conservation by > 1e4x passing bound
        V0_ctrl = BSplineBasis(UniformMesh(5, zero(T) .. one(T)), 3, Periodic()) ⊗
                  BSplineBasis(UniformMesh(5, zero(T) .. one(T)), 3, Periodic())
        m_good = InertialMHD(V0_ctrl; de = de)
        m_bad = _MismatchedQuadInertial(m_good)
        u0_c = _random_inertial_state(m_good, MersenneTwister(1799))
        e_init_c = invariants(m_good, u0_c).energy
        u0_c .*= sqrt(T(2.0) / e_init_c)
        project_constraints!(u0_c, m_good)
        i0_c = invariants(m_good, u0_c)

        pc_c = InertialMHDPreconditioner(m_good)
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

@testset "InertialMHDPreconditioner exactness, guards, allocations, and FGMRES" begin
    rng = MersenneTwister(1808)
    u_ref64_holder = Ref{Vector{Float64}}(Float64[])
    for T in (Float64, Float32)
        V0_per = BSplineBasis(UniformMesh(6, zero(T) .. T(2π)), 2, Periodic()) ⊗
                 BSplineBasis(UniformMesh(5, zero(T) .. T(2π)), 2, Periodic())
        m_per = InertialMHD(V0_per; de = T(0.2))
        pc = InertialMHDPreconditioner(m_per)
        @test eltype(pc) === T
        @test eltype(typeof(pc)) === T

        n = state_length(m_per)
        u = zeros(T, n)
        r = randn(rng, T, n)
        z = zeros(T, n)

        # Unrefreshed guard
        @test_throws r"^ArgumentError: apply_preconditioner!: preconditioner has not been refreshed" GeometricSolvers.apply_preconditioner!(
            z, pc, r)

        # Invalid refresh! arguments (3-arg and 5-arg)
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
            pc, _InertialOffsetVec(u), T(0.1))
        @test_throws r"^ArgumentError: refresh!: p must expose model, u_prev, and dt" GeometricSolvers.refresh!(
            pc, nothing, u, r, (;))
        m_other = InertialMHD(V0_per; de = T(0.2))
        @test_throws r"^ArgumentError: refresh!: p.model does not match preconditioner model" GeometricSolvers.refresh!(
            pc, nothing, u, r, (; model = m_other, u_prev = u, dt = T(0.1))
        )
        for bad_dt in (zero(T), -T(0.1), T(NaN), true)
            @test_throws r"^ArgumentError: refresh!: dt must yield" GeometricSolvers.refresh!(
                pc, nothing, u, r, (; model = m_per, u_prev = u, dt = bad_dt)
            )
        end

        # The pencil is one-stage: one-stage methods step, GaussLegendreRK(s >= 2) is rejected
        u_st = _random_inertial_state(m_per, rng; guide_bx = T(0.5), guide_by = T(-0.3))
        u_st .*= T(0.5) / norm(u_st)
        project_constraints!(u_st, m_per)
        for method in (ImplicitMidpoint(), DiscreteGradient(), GaussLegendreRK(1))
            c_one = init_integrator(m_per, method, u_st, T(0.01);
                linsolve = GMRES(; flexible = true, preconditioner = InertialMHDPreconditioner(m_per)))
            u_one = copy(u_st)
            @test step!(u_one, c_one).code == GeometricSolvers.SUCCESS
            @test u_one != u_st
        end
        for s in (2, 3)
            c_multi = init_integrator(m_per, GaussLegendreRK(s), u_st, T(0.01);
                linsolve = GMRES(; flexible = true, preconditioner = InertialMHDPreconditioner(m_per)))
            @test_throws Regex("^ArgumentError: refresh!: InertialMHDPreconditioner supports ImplicitMidpoint, DiscreteGradient and GaussLegendreRK\\(1\\), got GaussLegendreRK\\($s\\)") step!(
                copy(u_st), c_multi)
        end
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

        # Direct 3-arg refresh! and return identity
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
            _InertialOffsetVec(z), pc, r)
        @test_throws r"^ArgumentError: apply_preconditioner!: r must use 1-based indexing" GeometricSolvers.apply_preconditioner!(
            z, pc, _InertialOffsetVec(r))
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

        # Exact linearized zero-state DAE pencil inverse across meshes and de in (0, 0.2)
        for V0_ex in (
            V0_per,
            BSplineBasis(GradedMesh(6, zero(T) .. T(2π)), 2, Periodic()) ⊗
            BSplineBasis(GradedMesh(5, zero(T) .. T(2π)), 2, Periodic()),
            BSplineBasis(UniformMesh(6, zero(T) .. one(T)), 2, Dirichlet()) ⊗
            BSplineBasis(UniformMesh(5, zero(T) .. T(1.3)), 2, Dirichlet()),
            BSplineBasis(GradedMesh(6, zero(T) .. one(T)), 2, Dirichlet()) ⊗
            BSplineBasis(GradedMesh(5, zero(T) .. T(1.3)), 2, Dirichlet())
        )
            for de_ex in (zero(T), T(0.2))
                m_ex = InertialMHD(V0_ex; de = de_ex)
                pc_ex = InertialMHDPreconditioner(m_ex)
                ne = state_length(m_ex)
                u0_e = zeros(T, ne)
                r_e = randn(rng, T, ne)
                z_e = Vector{T}(undef, ne)
                GeometricSolvers.refresh!(pc_ex, u0_e, c)
                GeometricSolvers.apply_preconditioner!(z_e, pc_ex, r_e)
                A_lin = _dense_midpoint_pencil(m_ex, u0_e, c)
                @test norm(A_lin * z_e .- r_e) / norm(r_e) <= T(256) * eps(T)
            end
        end

        # Constant-mode pre-solve deflation on graded periodic mesh with large Lagrange multiplier
        V0_gp = BSplineBasis(GradedMesh(6, zero(T) .. T(2π)), 2, Periodic()) ⊗
                BSplineBasis(GradedMesh(5, zero(T) .. T(2π)), 2, Periodic())
        m_gp = InertialMHD(V0_gp; de = T(0.2))
        pc_gp = InertialMHDPreconditioner(m_gp)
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

        # 0-byte allocation check at de == 0 on uniform periodic and Dirichlet (uniform & graded)
        for V0_a in (
            V0_per,
            BSplineBasis(UniformMesh(6, zero(T) .. one(T)), 2, Dirichlet()) ⊗
            BSplineBasis(UniformMesh(5, zero(T) .. one(T)), 2, Dirichlet()),
            BSplineBasis(GradedMesh(6, zero(T) .. one(T)), 2, Dirichlet()) ⊗
            BSplineBasis(GradedMesh(5, zero(T) .. one(T)), 2, Dirichlet())
        )
            m_a = InertialMHD(V0_a; de = zero(T))
            pc_a = InertialMHDPreconditioner(m_a)
            na = state_length(m_a)
            u_a = zeros(T, na)
            z_a = Vector{T}(undef, na)
            r_a = randn(rng, T, na)
            R_mat = randn(rng, T, na, 2)
            r_sub = @view R_mat[:, 2]
            GeometricSolvers.refresh!(pc_a, u_a, c)
            if Base.JLOptions().check_bounds != 1
                @test _inertial_alloc_pc!(z_a, pc_a, r_a) == 0
                @test _inertial_alloc_pc!(z_a, pc_a, r_sub) == 0
            end
        end

        # 16x16 periodic reconnection_inertial_mhd step at de = 0.2: FGMRES reduces iterations
        # vs unpreconditioned GMRES and matches UMFPACKFactorization.
        V0_rec = BSplineBasis(UniformMesh(16, -T(π) .. T(π)), 2, Periodic()) ⊗
                 BSplineBasis(UniformMesh(16, -T(π) .. T(π)), 2, Periodic())
        m_rec = InertialMHD(V0_rec; de = T(0.2))
        u0_rec = reconnection_inertial_mhd(m_rec)
        dt_rec = T(0.05)
        f_abstol = T === Float64 ? 1e-13 : 2.0f-6

        pc_rec = InertialMHDPreconditioner(m_rec)
        u_pc = copy(u0_rec)
        c_pc = init_integrator(
            m_rec, ImplicitMidpoint(), u_pc, dt_rec;
            linsolve = GeometricSolvers.GMRES(;
                maxiter = 200, restart = 60, flexible = true,
                forcing = GeometricSolvers.EisenstatWalkerChoice2(),
                preconditioner = pc_rec
            ),
            f_abstol = f_abstol
        )
        r_pc = integrate!(u_pc, c_pc, 1)
        @test r_pc.converged === true

        u_un = copy(u0_rec)
        c_un = init_integrator(
            m_rec, ImplicitMidpoint(), u_un, dt_rec;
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
            u_ref = copy(u0_rec)
            c_ref = init_integrator(
                m_rec, ImplicitMidpoint(), u_ref, dt_rec;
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

@testset "Collisionless reconnection benchmark and coupled Newton at dt = 0.05" begin
    for T in (Float64, Float32)
        de = T(0.2)
        f_abstol = T === Float64 ? 1e-13 : 2.0f-6
        bound = T === Float64 ? 1e-11 : 5.0f-4

        # Canonical [-pi, pi]^2 domain
        V0 = BSplineBasis(UniformMesh(16, -T(π) .. T(π)), 3, Periodic()) ⊗
             BSplineBasis(UniformMesh(16, -T(π) .. T(π)), 3, Periodic())
        m = InertialMHD(V0; de = de)
        u0 = reconnection_inertial_mhd(m)

        @test u0 isa Vector{T}
        @test length(u0) == state_length(m)
        @test all(isfinite, u0)

        lay = layout(m)
        uf = view(u0, 1:length(lay))
        v_norm = hypot(norm(field_view(uf, lay, :vx)), norm(field_view(uf, lay, :vy)))
        b_norm = hypot(norm(field_view(uf, lay, :bx)), norm(field_view(uf, lay, :by)))
        bbar_norm = hypot(
            norm(field_view(uf, lay, :bbar_x)), norm(field_view(uf, lay, :bbar_y))
        )
        i0 = invariants(m, u0)
        @test i0.div_v_norm <= T(64) * eps(T) * max(v_norm, one(T))
        @test i0.div_b_norm <= T(64) * eps(T) * max(b_norm, one(T))
        @test i0.div_bbar_norm <= T(64) * eps(T) * max(bbar_norm, one(T))
        @test i0.inertial_energy > zero(T)

        # Inertia algebraic residual r_B(u0) == 0 to machine precision
        r0 = Vector{T}(undef, state_length(m))
        residual!(r0, m, u0)
        rf0 = view(r0, 1:length(lay))
        rb0_norm = hypot(norm(field_view(rf0, lay, :bx)), norm(field_view(rf0, lay, :by)))
        @test rb0_norm <= T(128) * eps(T) * max(bbar_norm, one(T))

        # verify_structure passes directly on reconnection_inertial_mhd with default P0 = one(T)
        vs = verify_structure(m, u0)
        @test vs.passed === true
        @test vs.elliptic_error <= T(128) * eps(T)

        # Graded periodic reconnection_inertial_mhd also passes verify_structure
        V0_g = BSplineBasis(GradedMesh(10, -T(π) .. T(π)), 2, Periodic()) ⊗
               BSplineBasis(GradedMesh(10, -T(π) .. T(π)), 2, Periodic())
        m_g = InertialMHD(V0_g; de = de)
        @test verify_structure(m_g, reconnection_inertial_mhd(m_g)).passed === true

        # Quantitative analytic field value checks against exact formulas
        V1x, V1y = m.complex.V1
        coeffs = Magnetohydrodynamics._sech2_fourier_cosine_coeffs(1.29, 22)
        by_exact = xi -> begin
            s = 0.0
            for k in 1:22
                s -= k * coeffs[k + 1] * sin(k * xi)
            end
            return convert(T, s)
        end
        phi0_T = T(1e-3)
        for (x, y) in ((T(0.45), T(-0.8)), (T(-1.1), T(1.3)), (T(2.1), T(0.6)))
            vx_ex = phi0_T * (sin(x + y) + sin(x - y))
            vy_ex = phi0_T * (sin(x - y) - sin(x + y))
            @test abs(SimpleSplines.evaluate(V1x, field_view(uf, lay, :vx), (x, y)) -
                      vx_ex) < T(1e-5)
            @test abs(SimpleSplines.evaluate(V1y, field_view(uf, lay, :vy), (x, y)) -
                      vy_ex) < T(1e-5)
            @test abs(SimpleSplines.evaluate(V1x, field_view(uf, lay, :bx), (x, y))) <
                  T(1e-5)
            @test abs(SimpleSplines.evaluate(V1y, field_view(uf, lay, :by), (x, y)) -
                      by_exact(Float64(x))) < T(1e-2)
        end

        # Arbitrary shifted/scaled periodic domain linearly maps to [-pi, pi]^2
        V0_map = BSplineBasis(UniformMesh(16, zero(T) .. T(4)), 3, Periodic()) ⊗
                 BSplineBasis(UniformMesh(16, -one(T) .. T(3)), 3, Periodic())
        m_map = InertialMHD(V0_map; de = de)
        u_map = reconnection_inertial_mhd(m_map)
        @test verify_structure(m_map, u_map).passed === true
        lay_map = layout(m_map)
        uf_map = view(u_map, 1:length(lay_map))
        V1x_map, V1y_map = m_map.complex.V1
        for (x, y) in ((T(0.6), T(1.8)), (T(2.7), T(-0.3)), (T(3.4), T(2.2)))
            xi = T(2π / 4) * (x - T(2))
            eta = T(2π / 4) * (y - one(T))
            vx_ex = phi0_T * (sin(xi + eta) + sin(xi - eta))
            vy_ex = phi0_T * (sin(xi - eta) - sin(xi + eta))
            @test abs(SimpleSplines.evaluate(V1x_map, field_view(uf_map, lay_map, :vx), (
                x, y)) -
                      vx_ex) < T(1e-5)
            @test abs(SimpleSplines.evaluate(V1y_map, field_view(uf_map, lay_map, :vy), (
                x, y)) -
                      vy_ex) < T(1e-5)
            @test abs(SimpleSplines.evaluate(V1x_map, field_view(uf_map, lay_map, :bx), (
                x, y))) <
                  T(1e-5)
            @test abs(SimpleSplines.evaluate(V1y_map, field_view(uf_map, lay_map, :by), (
                x, y)) -
                      by_exact(Float64(xi))) < T(1e-2)
        end

        # Unequal-aspect periodic domain [0, 4] x [-1, 5]: B = (0, B^y_M(xi)) is identically div-free
        V0_an = BSplineBasis(UniformMesh(16, zero(T) .. T(4)), 3, Periodic()) ⊗
                BSplineBasis(UniformMesh(16, -one(T) .. T(5)), 3, Periodic())
        m_an = InertialMHD(V0_an; de = de)
        u_an = reconnection_inertial_mhd(m_an)
        @test verify_structure(m_an, u_an).passed === true
        lay_an = layout(m_an)
        uf_an = view(u_an, 1:length(lay_an))
        V1x_an, V1y_an = m_an.complex.V1
        for (x, y) in ((T(0.6), T(1.8)), (T(2.7), T(-0.3)), (T(3.4), T(2.2)))
            xi = T(2π / 4) * (x - T(2))
            @test abs(SimpleSplines.evaluate(V1x_an, field_view(uf_an, lay_an, :bx), (
                x, y))) <
                  T(1e-5)
            @test abs(SimpleSplines.evaluate(V1y_an, field_view(uf_an, lay_an, :by), (
                x, y)) -
                      by_exact(Float64(xi))) < T(1e-2)
        end

        # Non-default parameter sensitivity
        @test reconnection_inertial_mhd(m_g; A0 = T(0.8)) != reconnection_inertial_mhd(m_g)
        @test reconnection_inertial_mhd(m_g; phi0 = T(5e-3)) !=
              reconnection_inertial_mhd(m_g)
        @test reconnection_inertial_mhd(m_g; nfourier = 6) != reconnection_inertial_mhd(m_g)
        @test reconnection_inertial_mhd(m_g; P0 = T(2.5)) isa Vector{T}

        # Invalid parameter guards
        for bad_val in (T(NaN), T(Inf), -T(Inf), true, false, "1.0")
            @test_throws r"^ArgumentError: reconnection_inertial_mhd: A0 must be a finite Real" reconnection_inertial_mhd(
                m_g; A0 = bad_val)
            @test_throws r"^ArgumentError: reconnection_inertial_mhd: phi0 must be a finite Real" reconnection_inertial_mhd(
                m_g; phi0 = bad_val)
            @test_throws r"^ArgumentError: reconnection_inertial_mhd: P0 must be a finite Real" reconnection_inertial_mhd(
                m_g; P0 = bad_val)
        end
        for bad_nf in (0, -3, true, false, nothing, 2.5, "22")
            @test_throws r"^ArgumentError: reconnection_inertial_mhd: nfourier must be a positive Integer" reconnection_inertial_mhd(
                m_g; nfourier = bad_nf)
        end

        # Coupled Newton under ImplicitMidpoint at de = 0.2 and dt = 0.05 converges cleanly
        V0_run = BSplineBasis(UniformMesh(12, -T(π) .. T(π)), 2, Periodic()) ⊗
                 BSplineBasis(UniformMesh(12, -T(π) .. T(π)), 2, Periodic())
        m_run = InertialMHD(V0_run; de = de)
        u0_run = reconnection_inertial_mhd(m_run)
        i0_run = invariants(m_run, u0_run)

        u_run = copy(u0_run)
        pc_run = InertialMHDPreconditioner(m_run)
        cache_run = init_integrator(
            m_run, ImplicitMidpoint(), u_run, T(0.05);
            linsolve = GeometricSolvers.GMRES(;
                maxiter = 200, restart = 60, flexible = true,
                forcing = GeometricSolvers.EisenstatWalkerChoice2(),
                preconditioner = pc_run
            ),
            f_abstol = f_abstol
        )
        res_run = integrate!(u_run, cache_run, 10)
        @test res_run.converged === true
        @test res_run.steps == 10
        @test norm(u_run .- u0_run) > T(1e-5) * norm(u0_run)

        i1_run = invariants(m_run, u_run)
        @test abs(i1_run.energy - i0_run.energy) / abs(i0_run.energy) <= bound
        @test abs(i1_run.cross_helicity - i0_run.cross_helicity) /
              max(abs(i0_run.cross_helicity), i0_run.energy) <= bound
        @test i1_run.div_v_norm <= bound
        @test i1_run.div_bbar_norm <= bound
        @test i1_run.div_b_norm <= bound
        @test abs(i1_run.magnetic_flux_x - i0_run.magnetic_flux_x) /
              max(abs(i0_run.magnetic_flux_x), one(T)) <= bound
        @test abs(i1_run.magnetic_flux_y - i0_run.magnetic_flux_y) /
              max(abs(i0_run.magnetic_flux_y), one(T)) <= bound
    end
end
