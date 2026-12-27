using ForwardDiff
using GeometricSolvers
using LinearAlgebra
using Magnetohydrodynamics
using Random
using SimpleSplines
using SparseArrays
using Test

include("../helpers/allocations.jl")

struct _ToroidalDissOffsetVec{T} <: AbstractVector{T}
    data::Vector{T}
end
Base.size(v::_ToroidalDissOffsetVec) = (length(v.data),)
Base.axes(v::_ToroidalDissOffsetVec) = (0:(length(v.data) - 1),)
Base.getindex(v::_ToroidalDissOffsetVec, i::Int) = v.data[i + 1]
Base.setindex!(v::_ToroidalDissOffsetVec, x, i::Int) = (v.data[i + 1] = x)

struct _ToroidalDissJVPTag end

function _make_diss_meshes(::Type{T}, nR::Int, nZ::Int; graded::Bool = false) where {T}
    aR, bR = convert(T, 9.5), convert(T, 10.5)
    aZ, bZ = convert(T, -0.5), convert(T, 0.5)
    if graded
        return GradedMesh(nR, aR .. bR), GradedMesh(nZ, aZ .. bZ)
    else
        return UniformMesh(nR, aR .. bR), UniformMesh(nZ, aZ .. bZ)
    end
end

function _diss_smooth_blobs(::Type{T}) where {T}
    return ((convert(T, 9.85), convert(T, 0.05), convert(T, 0.18),
        convert(T, 0.5), convert(T, 2.0)),)
end

function _diss_forwarddiff_jvp(
        @nospecialize(model), u::Vector{T}, v::Vector{T}
) where {T}
    n = state_length(model)
    u_dual = [ForwardDiff.Dual{_ToroidalDissJVPTag}(u[i], v[i]) for i in 1:n]
    r_dual = similar(u_dual)
    residual!(r_dual, model, u_dual)
    return T[ForwardDiff.partials(r_dual[i], 1) for i in 1:n]
end

function _diss_forwarddiff_dg_jvp(
        @nospecialize(model), u_prev::Vector{T}, u_next::Vector{T},
        v::Vector{T}, dt::T
) where {T}
    n = state_length(model)
    u_dual = [ForwardDiff.Dual{_ToroidalDissJVPTag}(u_next[i], v[i]) for i in 1:n]
    F_dual = similar(u_dual)
    Magnetohydrodynamics.dg_residual!(F_dual, model, u_prev, u_dual, dt)
    return T[ForwardDiff.partials(F_dual[i], 1) for i in 1:n]
end

function _boundary_max_err(A::AbstractMatrix{T}, B::AbstractMatrix{T}) where {T}
    nR, nZ = size(A)
    err = zero(T)
    for j in 1:nZ
        err = max(err, abs(A[1, j] - B[1, j]), abs(A[nR, j] - B[nR, j]))
    end
    for i in 2:(nR - 1)
        err = max(err, abs(A[i, 1] - B[i, 1]), abs(A[i, nZ] - B[i, nZ]))
    end
    return err
end

function _boundary_max_abs(A::AbstractMatrix{T}) where {T}
    nR, nZ = size(A)
    err = zero(T)
    for j in 1:nZ
        err = max(err, abs(A[1, j]), abs(A[nR, j]))
    end
    for i in 2:(nR - 1)
        err = max(err, abs(A[i, 1]), abs(A[i, nZ]))
    end
    return err
end

function _build_dense_B_eta(@nospecialize(model))
    T = eltype(model)
    fs_d = field_space(model)[:phi]
    qR_d, qZ_d = SimpleSplines.quadratures(fs_d.quadrature)
    M_R_r3 = Matrix{T}(SimpleSplines.weighted_matrix(qR_d, r -> r * r * r, 0, 0))
    K_R_r3 = Matrix{T}(SimpleSplines.weighted_matrix(qR_d, r -> r * r * r, 1, 1))
    M_Z = Matrix{T}(SimpleSplines.mass_matrix(qZ_d))
    K_Z = Matrix{T}(SimpleSplines.weighted_matrix(qZ_d, z -> one(T), 1, 1))
    S1 = kron(M_Z, K_R_r3) + kron(K_Z, M_R_r3)
    Mr3 = kron(M_Z, M_R_r3)
    eta = model.dissipation.eta
    B_eta = eta .* (S1 * (Mr3 \ S1))
    return S1, B_eta
end

struct _DissCorruptJVPModel{M <: AbstractFieldModel} <: AbstractFieldModel
    inner::M
end
Magnetohydrodynamics.field_space(m::_DissCorruptJVPModel) = field_space(m.inner)
Magnetohydrodynamics.layout(m::_DissCorruptJVPModel) = layout(m.inner)
Magnetohydrodynamics.has_gauge(m::_DissCorruptJVPModel) = has_gauge(m.inner)
Base.eltype(m::_DissCorruptJVPModel) = eltype(m.inner)
function Magnetohydrodynamics.mass_apply!(out, m::_DissCorruptJVPModel, u)
    mass_apply!(
        out, m.inner, u)
end
Magnetohydrodynamics.residual!(r, m::_DissCorruptJVPModel, u) = residual!(r, m.inner, u)
function Magnetohydrodynamics.jvp!(Jv, m::_DissCorruptJVPModel, u, v)
    jvp!(Jv, m.inner, u, v)
    Jv .*= convert(eltype(m.inner), 0.9)
    return Jv
end
function Magnetohydrodynamics.project_constraints!(u, m::_DissCorruptJVPModel)
    project_constraints!(u, m.inner)
end
Magnetohydrodynamics.invariants(m::_DissCorruptJVPModel, u) = invariants(m.inner, u)
function Magnetohydrodynamics._verify_jvp(
        m::_DissCorruptJVPModel{<:ToroidalMHDPotential{T}}, u::Vector{T}, atol::T, rtol::T
) where {T}
    return Magnetohydrodynamics._verify_toroidal_dissipative_jvp(m, m.inner, u, atol, rtol)
end

@testset "ToroidalMHDDissipation construction, validation, and model attachment guards" begin
    d_def = ToroidalMHDDissipation()
    @test d_def isa AbstractDissipation
    @test d_def isa ToroidalMHDDissipation{Float64}
    @test eltype(d_def) === Float64
    @test eltype(ToroidalMHDDissipation{Float32}) === Float32
    @test d_def.D === 0.0 && d_def.eta === 0.0 && d_def.chi === 0.0
    @test !Magnetohydrodynamics._has_active_dissipation(d_def)

    for T in (Float64, Float32)
        d1 = ToroidalMHDDissipation(convert(T, 1e-3), convert(T, 2e-3), convert(T, 3e-3))
        @test d1 isa ToroidalMHDDissipation{T}
        @test d1.D === convert(T, 1e-3)
        @test d1.eta === convert(T, 2e-3)
        @test d1.chi === convert(T, 3e-3)
        @test Magnetohydrodynamics._has_active_dissipation(d1)

        d_kw = ToroidalMHDDissipation(; D = convert(T, 1e-3), eta = zero(T), chi = zero(T))
        @test d_kw isa ToroidalMHDDissipation{T}
        @test Magnetohydrodynamics._has_active_dissipation(d_kw)

        d_neg0 = ToroidalMHDDissipation(-zero(T), -zero(T), -zero(T))
        @test d_neg0.D === zero(T) && !signbit(d_neg0.D)
        @test d_neg0.eta === zero(T) && !signbit(d_neg0.eta)
        @test d_neg0.chi === zero(T) && !signbit(d_neg0.chi)
        @test !Magnetohydrodynamics._has_active_dissipation(d_neg0)

        d_typed = ToroidalMHDDissipation{T}(0, 1 // 100, -0.0)
        @test d_typed isa ToroidalMHDDissipation{T}
        @test d_typed.D === zero(T) && !signbit(d_typed.D)
        @test d_typed.eta === convert(T, 1 // 100)
        @test d_typed.chi === zero(T) && !signbit(d_typed.chi)

        # Single-channel active checks
        @test Magnetohydrodynamics._has_active_dissipation(ToroidalMHDDissipation{T}(
            convert(T, 1e-4), zero(T), zero(T)))
        @test Magnetohydrodynamics._has_active_dissipation(ToroidalMHDDissipation{T}(
            zero(T), convert(T, 1e-4), zero(T)))
        @test Magnetohydrodynamics._has_active_dissipation(ToroidalMHDDissipation{T}(
            zero(T), zero(T), convert(T, 1e-4)))

        # Hostile inputs: negative, NaN, Inf, -Inf, Bool, non-Real
        for bad in (convert(T, -1e-4), T(NaN), T(Inf), -T(Inf), true, false)
            @test_throws r"^ArgumentError: ToroidalMHDDissipation: D must be a finite Real >= 0" ToroidalMHDDissipation(
                bad, zero(T), zero(T))
            @test_throws r"^ArgumentError: ToroidalMHDDissipation: eta must be a finite Real >= 0" ToroidalMHDDissipation(
                zero(T), bad, zero(T))
            @test_throws r"^ArgumentError: ToroidalMHDDissipation: chi must be a finite Real >= 0" ToroidalMHDDissipation(
                zero(T), zero(T), bad)
            @test_throws r"^ArgumentError: ToroidalMHDDissipation: D must be a finite Real >= 0" ToroidalMHDDissipation{T}(
                bad, zero(T), zero(T))
        end
        @test_throws r"^ArgumentError: ToroidalMHDDissipation: D must be a finite Real >= 0" ToroidalMHDDissipation(
            "bad", 0.0, 0.0)
    end

    # Mixed precision promotion and integer/rational conversion
    d_mix = ToroidalMHDDissipation(1, 0.01f0, 1 // 20)
    @test d_mix isa ToroidalMHDDissipation{Float64}
    d_int = ToroidalMHDDissipation(0, 1, 2)
    @test d_int isa ToroidalMHDDissipation{Float64}

    # Non-concrete T, overflow, underflow
    @test_throws r"^ArgumentError: ToroidalMHDDissipation: type parameter T must be a concrete AbstractFloat" ToroidalMHDDissipation{AbstractFloat}(
        0.0, 0.0, 0.0)
    @test_throws r"^ArgumentError: ToroidalMHDDissipation: D overflows in Float32" ToroidalMHDDissipation{Float32}(
        1e50, 0.0, 0.0)
    @test_throws r"^ArgumentError: ToroidalMHDDissipation: eta overflows in Float32" ToroidalMHDDissipation{Float32}(
        0.0, 1e50, 0.0)
    @test_throws r"^ArgumentError: ToroidalMHDDissipation: chi overflows in Float32" ToroidalMHDDissipation{Float32}(
        0.0, 0.0, 1e50)
    @test_throws r"^ArgumentError: ToroidalMHDDissipation: positive D underflows to zero in Float32" ToroidalMHDDissipation{Float32}(
        1e-60, 0.0, 0.0)
    @test_throws r"^ArgumentError: ToroidalMHDDissipation: positive eta underflows to zero in Float32" ToroidalMHDDissipation{Float32}(
        0.0, 1e-60, 0.0)
    @test_throws r"^ArgumentError: ToroidalMHDDissipation: positive chi underflows to zero in Float32" ToroidalMHDDissipation{Float32}(
        0.0, 0.0, 1e-60)

    # Model attachment guards (unsupported dissipation, overflow/underflow into Float32 model)
    mR32, mZ32 = _make_diss_meshes(Float32, 6, 5; graded = false)
    @test_throws r"^ArgumentError: ToroidalMHDPotential: unsupported dissipation" ToroidalMHDPotential(
        mR32, mZ32, 2; dissipation = DoubleBracketDissipation(0.01f0))
    @test_throws r"^ArgumentError: ToroidalMHDPotential: dissipation D overflows in Float32" ToroidalMHDPotential(
        mR32, mZ32, 2; dissipation = ToroidalMHDDissipation(1e50, 0.0, 0.0))
    @test_throws r"^ArgumentError: ToroidalMHDPotential: positive dissipation eta underflows to zero in Float32" ToroidalMHDPotential(
        mR32, mZ32, 2; dissipation = ToroidalMHDDissipation(0.0, 1e-60, 0.0))
    @test_throws r"^ArgumentError: ToroidalMHDPotential: positive dissipation chi underflows to zero in Float32" ToroidalMHDPotential(
        mR32, mZ32, 2; dissipation = ToroidalMHDDissipation(0.0, 0.0, 1e-60))

    # TensorProductBasis constructor forwards dissipation
    b_free = BSplineBasis(mR32, 2, Free()) ⊗ BSplineBasis(mZ32, 2, Free())
    m_b = ToroidalMHDPotential(b_free; dissipation = ToroidalMHDDissipation(1.0f-3, 2.0f-3, 3.0f-3))
    @test m_b.dissipation isa ToroidalMHDDissipation{Float32}
    @test m_b.diss_work !== nothing

    # Extreme-R Float32 and Float64 domains where R^3 operators overflow or underflow must throw
    for Rdom32 in (1.0f10 .. 2.0f10, 1.0f-12 .. 2.0f-12, 1.0f-13 .. 2.0f-13)
        @test_throws r"^ArgumentError: ToroidalMHDPotential: dissipative R\^3 operators overflow or underflow Float32" ToroidalMHDPotential(
            UniformMesh(5, Rdom32), UniformMesh(5, -0.5f0 .. 0.5f0), 2;
            dissipation = ToroidalMHDDissipation(1.0f-3, 1.0f-3, 1.0f-3))
    end
    for Rdom64 in (1.0e80 .. 2.0e80, 1.0e-90 .. 2.0e-90)
        @test_throws r"^ArgumentError: ToroidalMHDPotential: dissipative R\^3 operators overflow or underflow Float64" ToroidalMHDPotential(
            UniformMesh(5, Rdom64), UniformMesh(5, -0.5 .. 0.5), 2;
            dissipation = ToroidalMHDDissipation(1e-3, 1e-3, 1e-3))
    end
    # Non-uniform GeneralMesh radial domains where M_R_r3/K_R_r3 stay finite while inv_R3_q overflows
    # (gamma = 5/4 keeps background r^(2*gamma) finite while inv_R3_q = r^(-3) overflows)
    for bps32 in (Float32[1.0f-14, 1.0f-13, 1.0f0], Float32[1.0f-13, 2.0f-13, 1.0f0])
        @test_throws r"^ArgumentError: ToroidalMHDPotential: dissipative R\^3 operators overflow or underflow Float32" ToroidalMHDPotential(
            SimpleSplines.GeneralMesh(bps32), UniformMesh(2, -0.5f0 .. 0.5f0), 2;
            gamma = 1.25f0,
            dissipation = ToroidalMHDDissipation(1.0f-3, 1.0f-3, 1.0f-3))
    end
    for bps64 in (Float64[1e-104, 1e-103, 1.0], Float64[1e-103, 2e-103, 1.0])
        @test_throws r"^ArgumentError: ToroidalMHDPotential: dissipative R\^3 operators overflow or underflow Float64" ToroidalMHDPotential(
            SimpleSplines.GeneralMesh(bps64), UniformMesh(2, -0.5 .. 0.5), 2;
            gamma = 1.25,
            dissipation = ToroidalMHDDissipation(1e-3, 1e-3, 1e-3))
    end
end

@testset "Zero-dissipation ToroidalMHDDissipation(0, 0, 0) reduces bit-for-bit to ideal ToroidalMHDPotential" begin
    for T in (Float64, Float32), graded in (false, true)

        mR, mZ = _make_diss_meshes(T, 6, 5; graded = graded)
        m_ideal = ToroidalMHDPotential(mR, mZ, 2)
        m_zero = ToroidalMHDPotential(
            mR, mZ, 2; dissipation = ToroidalMHDDissipation(zero(T), zero(T), zero(T)))

        @test m_ideal.dissipation === nothing
        @test m_ideal.diss_work === nothing
        @test m_zero.dissipation == ToroidalMHDDissipation{T}(zero(T), zero(T), zero(T))
        @test m_zero.diss_work === nothing

        u = blob_toroidal_mhd(m_ideal; blobs = _diss_smooth_blobs(T), phi0 = convert(T, 0.03))
        u_z = blob_toroidal_mhd(m_zero; blobs = _diss_smooth_blobs(T), phi0 = convert(T, 0.03))
        @test u_z == u

        rng = MersenneTwister(1234)
        n = state_length(m_ideal)
        v = randn(rng, T, n)
        u2 = u .+ convert(T, 0.01) .* randn(rng, T, n)
        dt = convert(T, 0.05)

        out1 = similar(u)
        out2 = similar(u)
        @test mass_apply!(out1, m_ideal, u) == mass_apply!(out2, m_zero, u)
        @test residual!(out1, m_ideal, u) == residual!(out2, m_zero, u)
        @test jvp!(out1, m_ideal, u, v) == jvp!(out2, m_zero, u, v)
        @test Magnetohydrodynamics.dg_residual!(out1, m_ideal, u, u2, dt) ==
              Magnetohydrodynamics.dg_residual!(out2, m_zero, u, u2, dt)
        @test Magnetohydrodynamics.dg_jvp!(out1, m_ideal, u, u2, v, dt) ==
              Magnetohydrodynamics.dg_jvp!(out2, m_zero, u, u2, v, dt)

        u_p1 = copy(u)
        u_p2 = copy(u)
        @test project_constraints!(u_p1, m_ideal) == project_constraints!(u_p2, m_zero)

        # Bit-for-bit identical preconditioner and step!
        pc1 = ToroidalMHDPreconditioner(m_ideal)
        pc2 = ToroidalMHDPreconditioner(m_zero)
        GeometricSolvers.refresh!(pc1, u, dt / convert(T, 2))
        GeometricSolvers.refresh!(pc2, u, dt / convert(T, 2))
        @test GeometricSolvers.apply_preconditioner!(out1, pc1, v) ==
              GeometricSolvers.apply_preconditioner!(out2, pc2, v)

        if !graded
            c1 = init_integrator(m_ideal, DiscreteGradient(), u, dt)
            c2 = init_integrator(m_zero, DiscreteGradient(), u, dt)
            st1 = step!(c1)
            st2 = step!(c2)
            @test st1.code == GeometricSolvers.SUCCESS &&
                  st2.code == GeometricSolvers.SUCCESS
            @test c1.u == c2.u
        end
    end
end

@testset "ForwardDiff analytic JVPs (residual!/jvp! and dg_residual!/dg_jvp!) across all (D, eta, chi)" begin
    combos = (
        (true, false, false),
        (false, true, false),
        (false, false, true),
        (true, true, false),
        (true, false, true),
        (false, true, true),
        (true, true, true)
    )
    for T in (Float64, Float32), graded in (false, true)

        mR, mZ = _make_diss_meshes(T, 6, 5; graded = graded)
        active_combos = graded ? ((true, true, true),) : combos
        for (hasD, hasE, hasC) in active_combos
            D = hasD ? convert(T, 0.007) : zero(T)
            eta = hasE ? convert(T, 0.004) : zero(T)
            chi = hasC ? convert(T, 0.009) : zero(T)
            m = ToroidalMHDPotential(mR, mZ, 2; dissipation = ToroidalMHDDissipation(D, eta, chi))
            u1 = blob_toroidal_mhd(m; blobs = _diss_smooth_blobs(T), phi0 = convert(T, 0.03))
            rng = MersenneTwister(4100 + 4 * hasD + 2 * hasE + hasC)
            n = state_length(m)
            # Small positive-preserving perturbation for u2 so m_mid > 0 everywhere
            u2 = copy(u1)
            lay = layout(m)
            field_view(u2, lay, :m) .*= (one(T) .+
                                         convert(T, 0.02) .*
                                         randn(rng, T, size(field_view(u1, lay, :m))))
            field_view(u2, lay, :sigma) .*= (one(T) .+
                                             convert(T, 0.02) .*
                                             randn(rng, T, size(field_view(u1, lay, :sigma))))
            field_view(u2, lay, :zeta) .+= convert(T, 0.02) .*
                                           randn(rng, T, size(field_view(u1, lay, :zeta)))
            field_view(u2, lay, :phi) .+= convert(T, 0.02) .*
                                          randn(rng, T, size(field_view(u1, lay, :phi)))

            v = randn(rng, T, n)
            dt = convert(T, 0.07)

            Jv = similar(u1)
            jvp!(Jv, m, u1, v)
            Jv_ad = _diss_forwarddiff_jvp(m, u1, v)
            @test eltype(Jv) === T
            @test norm(Jv .- Jv_ad) <= 8 * eps(T) * max(norm(Jv_ad), one(T))

            dgJv = similar(u1)
            Magnetohydrodynamics.dg_jvp!(dgJv, m, u1, u2, v, dt)
            dgJv_ad = _diss_forwarddiff_dg_jvp(m, u1, u2, v, dt)
            @test eltype(dgJv) === T
            @test norm(dgJv .- dgJv_ad) <= 8 * eps(T) * max(norm(dgJv_ad), one(T))
        end
    end

    # Extra check across p = 1:4 with full dissipation (including nonzero dm & dsigma in rational chi)
    for T in (Float64, Float32), p in 1:4

        mR, mZ = _make_diss_meshes(T, 5, 5; graded = false)
        m = ToroidalMHDPotential(mR, mZ, p;
            dissipation = ToroidalMHDDissipation(convert(T, 0.005), convert(T, 0.003), convert(T, 0.008)))
        u = blob_toroidal_mhd(m; blobs = _diss_smooth_blobs(T), phi0 = convert(T, 0.025))
        rng = MersenneTwister(4200 + p)
        n = state_length(m)
        v = randn(rng, T, n)
        # Ensure nonzero dm and dsigma components
        lay = layout(m)
        field_view(v, lay, :m) .+= convert(T, 0.5)
        field_view(v, lay, :sigma) .-= convert(T, 0.3)

        Jv = similar(u)
        jvp!(Jv, m, u, v)
        Jv_ad = _diss_forwarddiff_jvp(m, u, v)
        @test norm(Jv .- Jv_ad) <= 8 * eps(T) * max(norm(Jv_ad), one(T))

        # Verify pure-dm tangent in chi > 0 is nonzero
        v_dm_only = zeros(T, n)
        field_view(v_dm_only, lay, :m) .= convert(T, 0.5) .*
                                          randn(rng, T, size(field_view(u, lay, :m)))
        Jv_dm = similar(u)
        jvp!(Jv_dm, m, u, v_dm_only)
        Jv_dm_ad = _diss_forwarddiff_jvp(m, u, v_dm_only)
        @test norm(field_view(Jv_dm, lay, :sigma)) > zero(T)
        @test norm(Jv_dm .- Jv_dm_ad) <= 8 * eps(T) * max(norm(Jv_dm_ad), one(T))
    end
end

@testset "Wall-Dirichlet boundary pinning across operators and integrators" begin
    for T in (Float64, Float32)
        mR, mZ = _make_diss_meshes(T, 6, 5; graded = false)
        m_full = ToroidalMHDPotential(mR, mZ, 2;
            dissipation = ToroidalMHDDissipation(convert(T, 0.005), convert(T, 0.002), convert(T, 0.006)))
        m_D_only = ToroidalMHDPotential(mR, mZ, 2;
            dissipation = ToroidalMHDDissipation(convert(T, 0.005), zero(T), zero(T)))
        m_chi_only = ToroidalMHDPotential(mR, mZ, 2;
            dissipation = ToroidalMHDDissipation(zero(T), zero(T), convert(T, 0.006)))

        lay = layout(m_full)
        m_bg = field_space(m_full)[:m].lift
        s_bg = field_space(m_full)[:sigma].lift
        n = state_length(m_full)

        # blob_toroidal_mhd pins boundary DOFs of m (D > 0) and sigma (chi > 0)
        u_full = blob_toroidal_mhd(m_full; blobs = _diss_smooth_blobs(T), phi0 = convert(T, 0.02))
        @test _boundary_max_err(field_view(u_full, lay, :m), m_bg) == zero(T)
        @test _boundary_max_err(field_view(u_full, lay, :sigma), s_bg) == zero(T)

        # Perturb boundary DOFs to verify mass_apply!, residual!, jvp!, dg_residual!, dg_jvp!, project_constraints!
        u_pert = copy(u_full)
        field_view(u_pert, lay, :m)[1, 1] += convert(T, 0.25)
        field_view(u_pert, lay, :sigma)[end, end] -= convert(T, 0.4)
        v = ones(T, n)
        dt = convert(T, 0.08)
        c = dt / convert(T, 2)

        # mass_apply!: zero on pinned boundary DOFs, nonzero on active Free() boundary DOFs
        mu = similar(u_pert)
        mass_apply!(mu, m_full, u_pert)
        @test _boundary_max_abs(field_view(mu, lay, :m)) == zero(T)
        @test _boundary_max_abs(field_view(mu, lay, :sigma)) == zero(T)

        mass_apply!(mu, m_D_only, u_pert)
        @test _boundary_max_abs(field_view(mu, lay, :m)) == zero(T)
        @test _boundary_max_abs(field_view(mu, lay, :sigma)) > zero(T)

        mass_apply!(mu, m_chi_only, u_pert)
        @test _boundary_max_abs(field_view(mu, lay, :m)) > zero(T)
        @test _boundary_max_abs(field_view(mu, lay, :sigma)) == zero(T)

        # residual! / jvp! boundary rows: -(u_bnd - lift_bnd) and -du_bnd
        r = similar(u_pert)
        residual!(r, m_full, u_pert)
        @test field_view(r, lay, :m)[1, 1] ==
              -(field_view(u_pert, lay, :m)[1, 1] - m_bg[1, 1])
        @test field_view(r, lay, :sigma)[end, end] ==
              -(field_view(u_pert, lay, :sigma)[end, end] - s_bg[end, end])

        Jv = similar(u_pert)
        jvp!(Jv, m_full, u_pert, v)
        @test field_view(Jv, lay, :m)[1, 1] == -one(T)
        @test field_view(Jv, lay, :sigma)[end, end] == -one(T)

        # dg_residual! / dg_jvp! boundary rows: +c*(u_next_bnd - lift_bnd) and +c*du_bnd
        F = similar(u_pert)
        Magnetohydrodynamics.dg_residual!(F, m_full, u_full, u_pert, dt)
        @test isapprox(field_view(F, lay, :m)[1, 1],
            c * (field_view(u_pert, lay, :m)[1, 1] - m_bg[1, 1]); rtol = 8 * eps(T))
        @test isapprox(field_view(F, lay, :sigma)[end, end],
            c * (field_view(u_pert, lay, :sigma)[end, end] - s_bg[end, end]); rtol = 8 *
                                                                                     eps(T))

        dgJv = similar(u_pert)
        Magnetohydrodynamics.dg_jvp!(dgJv, m_full, u_full, u_pert, v, dt)
        @test isapprox(field_view(dgJv, lay, :m)[1, 1], c; rtol = 8 * eps(T))
        @test isapprox(field_view(dgJv, lay, :sigma)[end, end], c; rtol = 8 * eps(T))

        # project_constraints! pins boundary DOFs before solving S_m * phi = -M_dir_mu * zeta
        u_proj = copy(u_pert)
        project_constraints!(u_proj, m_full)
        @test _boundary_max_err(field_view(u_proj, lay, :m), m_bg) == zero(T)
        @test _boundary_max_err(field_view(u_proj, lay, :sigma), s_bg) == zero(T)

        # Time stepping under both DiscreteGradient and ImplicitMidpoint maintains wall pinning
        for method in (DiscreteGradient(), ImplicitMidpoint())
            pc = ToroidalMHDPreconditioner(m_full)
            ls = GMRES(; maxiter = 100, restart = 50, flexible = true, preconditioner = pc)
            f_tol = T === Float64 ? 1e-12 : 2.0f-6
            cache = init_integrator(m_full, method, u_full, convert(T, 0.02);
                linsolve = ls, f_abstol = f_tol)
            res = integrate!(cache, 3)
            @test res.converged
            @test _boundary_max_err(field_view(cache.u, lay, :m), m_bg) <=
                  16 * eps(T) * norm(m_bg)
            @test _boundary_max_err(field_view(cache.u, lay, :sigma), s_bg) <=
                  16 * eps(T) * norm(s_bg)
        end
    end
end

@testset "Pure viscosity kinetic-energy decay and pure diffusion dPhi/dt = 0" begin
    # 1. Pure viscosity: dK_visc/dt = -phi' * B_eta * phi <= 0 across p in 1:4 and monotone energy decay
    for T in (Float64, Float32), p in 1:4

        mR, mZ = _make_diss_meshes(T, 6, 5; graded = false)
        m_visc = ToroidalMHDPotential(mR, mZ, p;
            dissipation = ToroidalMHDDissipation(zero(T), convert(T, 0.01), zero(T)))
        m_ideal = ToroidalMHDPotential(mR, mZ, p)
        u = blob_toroidal_mhd(m_visc; blobs = _diss_smooth_blobs(T), phi0 = convert(T, 0.05))
        lay = layout(m_visc)
        phi = field_view(u, lay, :phi)

        r_visc = similar(u)
        r_ideal = similar(u)
        residual!(r_visc, m_visc, u)
        residual!(r_ideal, m_ideal, u)

        r_zeta_visc = field_view(r_visc, lay, :zeta) .- field_view(r_ideal, lay, :zeta)
        _, B_eta_dense = _build_dense_B_eta(m_visc)
        r_zeta_ref = reshape(B_eta_dense * vec(phi), size(phi))
        @test norm(r_zeta_visc .- r_zeta_ref) <=
              (T === Float64 ? 1e-11 : 2.0f-3) * norm(r_zeta_ref)

        # dK_visc/dt = -dot(phi, r_zeta_visc) <= 0 (strictly < 0 for nonzero phi)
        dK_visc = -dot(phi, r_zeta_visc)
        @test dK_visc < zero(T)
        @test verify_structure(m_visc, u).passed
    end

    # Monotone energy decay under DiscreteGradient and ImplicitMidpoint
    for T in (Float64, Float32), method in (DiscreteGradient(), ImplicitMidpoint())

        mR, mZ = _make_diss_meshes(T, 6, 5; graded = false)
        m_visc = ToroidalMHDPotential(mR, mZ, 2;
            dissipation = ToroidalMHDDissipation(zero(T), convert(T, 0.005), zero(T)))
        u0 = blob_toroidal_mhd(m_visc; blobs = _diss_smooth_blobs(T), phi0 = convert(T, 0.05))
        pc = ToroidalMHDPreconditioner(m_visc)
        ls = GMRES(; maxiter = 100, restart = 50, flexible = true, preconditioner = pc)
        f_tol = T === Float64 ? 1e-12 : 2.0f-5
        cache = init_integrator(m_visc, method, u0, convert(T, 0.02);
            linsolve = ls, f_abstol = f_tol)
        E_prev = invariants(m_visc, cache.u).energy
        for _ in 1:5
            st = step!(cache)
            @test st.code == GeometricSolvers.SUCCESS
            E_curr = invariants(m_visc, cache.u).energy
            @test E_curr < E_prev
            E_prev = E_curr
        end
    end

    # 2. Pure particle diffusion: exact dPhi_diff/dt = 0
    for T in (Float64, Float32), p in 1:4

        mR, mZ = _make_diss_meshes(T, 6, 5; graded = false)
        m_diff = ToroidalMHDPotential(mR, mZ, p;
            dissipation = ToroidalMHDDissipation(convert(T, 0.01), zero(T), zero(T)))
        m_ideal = ToroidalMHDPotential(mR, mZ, p)
        u = blob_toroidal_mhd(m_diff; blobs = _diss_smooth_blobs(T), phi0 = convert(T, 0.05))
        lay = layout(m_diff)
        phi = field_view(u, lay, :phi)

        r_diff = similar(u)
        r_ideal = similar(u)
        residual!(r_diff, m_diff, u)
        residual!(r_ideal, m_ideal, u)

        # Pure diffusion interior r_m_diff and momentum correction r_zeta_mom
        r_m_diff_int = (field_view(r_diff, lay, :m) .- field_view(r_ideal, lay, :m))[2:(end - 1), 2:(end - 1)]
        r_zeta_mom = field_view(r_diff, lay, :zeta) .- field_view(r_ideal, lay, :zeta)
        @test norm(r_m_diff_int) > zero(T)
        @test norm(r_zeta_mom) > zero(T)

        # Solve M_dir_mu * mdot_int = r_m_diff_int, pad to Free, then check S_{mdot_diff} * phi + r_zeta_mom == 0
        mdot_int = similar(r_m_diff_int)
        SimpleSplines.mass_solve!(mdot_int, m_diff.M_dir_mu, r_m_diff_int, m_diff.work.work_dir)
        mdot_pad = zeros(T, size(field_view(u, lay, :m)))
        Magnetohydrodynamics._pad_dirichlet!(mdot_pad, mdot_int)
        S_mdot_phi = similar(phi)
        Magnetohydrodynamics._apply_S_m!(
            S_mdot_phi, m_diff, mdot_pad, phi, m_diff.work; add = false)

        # Differentiating S_m * phi + M_dir_mu * zeta = 0 gives S_m * phi_dot_diff = -(S_{mdot_diff} * phi + r_zeta_mom) = 0
        phi_dot_rhs = S_mdot_phi .+ r_zeta_mom
        @test norm(phi_dot_rhs) <= 32 * eps(T) * max(norm(S_mdot_phi), one(T))
        @test verify_structure(m_diff, u).passed
    end

    # 3. Equilibrium vanishing: D * Delta n vanishes on m_bg = n_bg * R^2 (p >= 2),
    #    and chi * Delta T vanishes on constant T = T_bg (m_bg, sigma_bg) for p >= 3.
    for T in (Float64, Float32)
        mR, mZ = _make_diss_meshes(T, 6, 5; graded = false)
        m_eq = ToroidalMHDPotential(mR, mZ, 3;
            dissipation = ToroidalMHDDissipation(convert(T, 0.01), zero(T), convert(T, 0.01)))
        lay = layout(m_eq)
        u_eq = zeros(T, state_length(m_eq))
        m_bg = field_space(m_eq)[:m].lift
        s_bg = field_space(m_eq)[:sigma].lift
        copyto!(field_view(u_eq, lay, :m), m_bg)
        copyto!(field_view(u_eq, lay, :sigma), s_bg)
        r_eq = similar(u_eq)
        residual!(r_eq, m_eq, u_eq)
        r_m_int = field_view(r_eq, lay, :m)[2:(end - 1), 2:(end - 1)]
        r_s_int = field_view(r_eq, lay, :sigma)[2:(end - 1), 2:(end - 1)]
        @test norm(r_m_int) <= (T === Float64 ? 1e-11 : 2.0f-4) * max(norm(m_bg), one(T))
        @test norm(r_s_int) <= (T === Float64 ? 1e-6 : 5.0f-3) * max(norm(s_bg), one(T))

        # Direct check of axisymmetric radial diffusion D * div(R grad n) on linear n(R) = n_bg + 0.5*(R - R_min):
        # m(R) = n(R)*R^2 is degree 3 (exact in p = 3), and div(R grad n) = d/dR(0.5*R) = 0.5,
        # so interior weak r_m_diff equals +D * 0.5 * \int psi_I dR dZ (catches missing -2*m/R^3 term).
        fs_f = field_space(m_eq)[:m]
        R_q = m_eq.R_q
        W_w = fs_f.W_weighted
        u_gradn = copy(u_eq)
        m_load = Matrix{T}(undef, size(W_w)...)
        for j in axes(W_w, 2), i in axes(W_w, 1)

            r = R_q[i]
            n_lin = m_eq.n_bg + convert(T, 0.5) * (r - m_eq.R_min)
            m_load[i, j] = (n_lin * r * r) * W_w[i, j]
        end
        SimpleSplines.mass_solve!(
            field_view(u_gradn, lay, :m), m_eq.M_free_mu,
            fs_f.X0 * m_load * fs_f.Y0T, m_eq.work.work_free)
        r_gn = similar(u_gradn)
        residual!(r_gn, m_eq, u_gradn)
        r_m_ref = (m_eq.dissipation.D * convert(T, 0.5)) .*
                  (fs_f.X0 * fs_f.W_unweighted * fs_f.Y0T)[2:(end - 1), 2:(end - 1)]
        r_m_got = field_view(r_gn, lay, :m)[2:(end - 1), 2:(end - 1)]
        @test norm(r_m_got .- r_m_ref) <= (T === Float64 ? 1e-11 : 5.0f-4) * norm(r_m_ref)

        # Direct check of weak heat conduction term (2*gamma-2)*R^(2*gamma-2)*psi*dR_T on non-constant T(R)
        u_gradT = copy(u_eq)
        exp_2g = convert(T, 2) * m_eq.gamma
        s_load = Matrix{T}(undef, size(W_w)...)
        for j in axes(W_w, 2), i in axes(W_w, 1)

            r = R_q[i]
            T_lin = m_eq.T_bg + convert(T, 0.5) * (r - m_eq.R_min)
            s_load[i, j] = (m_eq.n_bg * T_lin * (r^exp_2g)) * W_w[i, j]
        end
        SimpleSplines.mass_solve!(
            field_view(u_gradT, lay, :sigma), m_eq.M_free_mu,
            fs_f.X0 * s_load * fs_f.Y0T, m_eq.work.work_free)
        r_gt = similar(u_gradT)
        residual!(r_gt, m_eq, u_gradT)
        # On n = n_bg, T(R) = T_bg + 0.5*(R - R_min):
        # div(R grad T) = d/dR(R * 0.5) = 0.5, so weak chi*Delta T on interior DOFs equals
        # +chi * \int psi_I * R^(2*gamma-2) * 0.5 dR dZ (independent strong-form reference!).
        two_gm2 = convert(T, 2) * m_eq.gamma - convert(T, 2)
        rhs_strong_q = Matrix{T}(undef, size(W_w)...)
        for j in axes(W_w, 2), i in axes(W_w, 1)

            rhs_strong_q[i, j] = m_eq.dissipation.chi * convert(T, 0.5) *
                                 (R_q[i]^two_gm2) * fs_f.W_unweighted[i, j]
        end
        r_s_ref = (fs_f.X0 * rhs_strong_q * fs_f.Y0T)[2:(end - 1), 2:(end - 1)]
        r_s_got = field_view(r_gt, lay, :sigma)[2:(end - 1), 2:(end - 1)]
        # Cubic B-spline L2 projection of non-polynomial R^(2*gamma) * T_lin has O(h^4) error
        # (~5e-6 on 6 cells in Float64), orders of magnitude below omitting the (2*gamma-2) term (~1).
        @test norm(r_s_got .- r_s_ref) <= (T === Float64 ? 1e-4 : 1.0f-2) * norm(r_s_ref)
    end
end

@testset "Non-clamped non-positive density under chi > 0 propagates NONFINITE cleanly" begin
    for T in (Float64, Float32)
        mR, mZ = _make_diss_meshes(T, 6, 5; graded = false)
        m_cond = ToroidalMHDPotential(mR, mZ, 2;
            dissipation = ToroidalMHDDissipation(convert(T, 1e-3), convert(T, 1e-3), convert(T, 1e-2)))
        u0 = blob_toroidal_mhd(m_cond; blobs = _diss_smooth_blobs(T), phi0 = convert(T, 0.01))
        lay = layout(m_cond)

        for bad_kind in (:zero_m, :neg_m)
            u_bad = copy(u0)
            m_v = field_view(u_bad, lay, :m)
            if bad_kind === :zero_m
                fill!(m_v, zero(T))
            else
                m_v[3, 3] = -convert(T, 5.0) .* m_v[3, 3]
            end
            u_snapshot = copy(u_bad)

            # residual! propagates Inf/NaN without clamping
            r = similar(u_bad)
            residual!(r, m_cond, u_bad)
            @test !all(isfinite, field_view(r, lay, :sigma))
            @test u_bad == u_snapshot

            # jvp! and dg_jvp! propagate NaN on interior sigma matching residual! and ForwardDiff
            v_ones = ones(T, state_length(m_cond))
            jv_bad = similar(u_bad)
            jvp!(jv_bad, m_cond, u_bad, v_ones)
            dg_r_bad = similar(u_bad)
            Magnetohydrodynamics.dg_residual!(
                dg_r_bad, m_cond, u_bad, u_bad, convert(T, 0.02))
            dg_jv_bad = similar(u_bad)
            Magnetohydrodynamics.dg_jvp!(
                dg_jv_bad, m_cond, u_bad, u_bad, v_ones, convert(T, 0.02))
            if bad_kind === :zero_m
                @test all(isnan, field_view(r, lay, :sigma)[2:(end - 1), 2:(end - 1)])
                @test all(isnan, field_view(jv_bad, lay, :sigma)[2:(end - 1), 2:(end - 1)])
                @test all(isnan, field_view(dg_r_bad, lay, :sigma)[2:(end - 1), 2:(end - 1)])
                @test all(isnan, field_view(dg_jv_bad, lay, :sigma)[2:(end - 1), 2:(end - 1)])
            else
                @test any(isnan, field_view(jv_bad, lay, :sigma)[2:(end - 1), 2:(end - 1)])
                @test any(isnan, field_view(dg_jv_bad, lay, :sigma)[2:(end - 1), 2:(end - 1)])
            end

            # step! under DiscreteGradient and ImplicitMidpoint returns NONFINITE without mutating u
            for method in (DiscreteGradient(), ImplicitMidpoint())
                cache = init_integrator(m_cond, method, u0, convert(T, 0.02))
                st = step!(u_bad, cache)
                @test st.code == GeometricSolvers.NONFINITE
                @test u_bad == u_snapshot
            end
        end

        # Uniformly negative m matches ForwardDiff NaN parity across residual!/jvp!/dg_jvp!
        u_neg = copy(u0)
        fill!(field_view(u_neg, lay, :m), -one(T))
        v_neg = ones(T, state_length(m_cond))
        jv_neg = similar(u_neg)
        jvp!(jv_neg, m_cond, u_neg, v_neg)
        dg_jv_neg = similar(u_neg)
        Magnetohydrodynamics.dg_jvp!(
            dg_jv_neg, m_cond, u_neg, u_neg, v_neg, convert(T, 0.01))
        jv_neg_ad = _diss_forwarddiff_jvp(m_cond, u_neg, v_neg)
        @test all(isnan, field_view(jv_neg_ad, lay, :sigma)[2:(end - 1), 2:(end - 1)])
        @test all(isnan, field_view(jv_neg, lay, :sigma)[2:(end - 1), 2:(end - 1)])
        @test all(isnan, field_view(dg_jv_neg, lay, :sigma)[2:(end - 1), 2:(end - 1)])
    end
end

@testset "verify_structure on dissipative ToroidalMHDPotential (including chi > 0 and corrupt JVP)" begin
    for T in (Float64, Float32), graded in (false, true)

        mR, mZ = _make_diss_meshes(T, 6, 5; graded = graded)
        m = ToroidalMHDPotential(mR, mZ, 2;
            dissipation = ToroidalMHDDissipation(convert(T, 0.005), convert(T, 0.003), convert(T, 0.007)))
        u = blob_toroidal_mhd(m; blobs = _diss_smooth_blobs(T), phi0 = convert(T, 0.03))
        rep = verify_structure(m, u)
        @test rep.passed
        @test rep.bracket_error <= 128 * eps(T)
        @test rep.elliptic_error <= 128 * eps(T)
        @test rep.jvp_error <= 128 * eps(T)

        # Corrupt JVP must fail verify_structure even with chi > 0
        m_corrupt = _DissCorruptJVPModel(m)
        rep_bad = verify_structure(m_corrupt, u)
        @test rep_bad.jvp_error > 128 * eps(T)
        @test !rep_bad.passed
    end
end

@testset "Zero-allocation hot paths for dissipative ToroidalMHDPotential and viscous ToroidalMHDPreconditioner" begin
    # Allocation detector control (shows min_allocated detects heap allocations)
    @test min_allocated(collect, 1:8) > 0

    for T in (Float64, Float32), graded in (false, true)

        mR, mZ = _make_diss_meshes(T, 6, 5; graded = graded)
        m = ToroidalMHDPotential(mR, mZ, 2;
            dissipation = ToroidalMHDDissipation(convert(T, 0.005), convert(T, 0.003), convert(T, 0.007)))
        u = blob_toroidal_mhd(m; blobs = _diss_smooth_blobs(T), phi0 = convert(T, 0.03))
        u2 = copy(u)
        n = state_length(m)
        rng = MersenneTwister(5500)
        v = randn(rng, T, n)
        out = similar(u)
        dt = convert(T, 0.05)

        pc = ToroidalMHDPreconditioner(m)
        GeometricSolvers.refresh!(pc, u, dt / convert(T, 2))
        V = zeros(T, n, 2)
        V[:, 2] .= v
        v_sub = @view V[:, 2]

        # Skipped where a run forces --check-bounds=yes
        if Base.JLOptions().check_bounds != 1
            @test min_allocated(mass_apply!, out, m, u) == 0
            @test min_allocated(residual!, out, m, u) == 0
            @test min_allocated(jvp!, out, m, u, v) == 0
            @test min_allocated(Magnetohydrodynamics.dg_residual!, out, m, u, u2, dt) == 0
            @test min_allocated(Magnetohydrodynamics.dg_jvp!, out, m, u, u2, v, dt) == 0
            @test min_allocated(project_constraints!, u2, m) == 0
            @test min_allocated(GeometricSolvers.apply_preconditioner!, out, pc, v) == 0
            @test min_allocated(GeometricSolvers.apply_preconditioner!, out, pc, v_sub) == 0
        end
    end
end

@testset "Viscous Schur and pinned-boundary ToroidalMHDPreconditioner exactness, guards, and 16x16 FGMRES" begin
    # 1. Uniform density n = n_bg exactness for pinned mass blocks and viscous Schur block
    for T in (Float64, Float32), graded in (false, true)

        mR, mZ = _make_diss_meshes(T, 6, 5; graded = graded)
        D = convert(T, 0.004)
        eta = convert(T, 0.008)
        chi = convert(T, 0.006)
        m = ToroidalMHDPotential(mR, mZ, 2; dissipation = ToroidalMHDDissipation(D, eta, chi))
        pc = ToroidalMHDPreconditioner(m)
        @test eltype(pc) === T

        lay = layout(m)
        n = state_length(m)
        # Uniform background state u_bg (m = m_bg, sigma = sigma_bg, zeta = 0, phi = 0)
        u_bg = zeros(T, n)
        copyto!(field_view(u_bg, lay, :m), field_space(m)[:m].lift)
        copyto!(field_view(u_bg, lay, :sigma), field_space(m)[:sigma].lift)

        c = convert(T, 0.05)
        GeometricSolvers.refresh!(pc, u_bg, c)

        rng = MersenneTwister(6100)
        r = randn(rng, T, n)
        z = similar(r)
        GeometricSolvers.apply_preconditioner!(z, pc, r)
        @test eltype(z) === T

        # Check pinned mass+BC block exactness on m and sigma:
        # (M_free_mu * z_m)[int] == r_m[int] and c * z_m[bnd] == r_m[bnd]
        r_m = field_view(r, lay, :m)
        z_m = field_view(z, lay, :m)
        r_s = field_view(r, lay, :sigma)
        z_s = field_view(z, lay, :sigma)
        Mz_m = m.M_R_free_mu * z_m * m.M_Z_free_T
        Mz_s = m.M_R_free_mu * z_s * m.M_Z_free_T
        @test norm(Mz_m[2:(end - 1), 2:(end - 1)] .- r_m[2:(end - 1), 2:(end - 1)]) <=
              64 * eps(T) * norm(r_m)
        @test _boundary_max_err(c .* z_m, r_m) <= 64 * eps(T) * norm(r_m)
        @test norm(Mz_s[2:(end - 1), 2:(end - 1)] .- r_s[2:(end - 1), 2:(end - 1)]) <=
              64 * eps(T) * norm(r_s)
        @test _boundary_max_err(c .* z_s, r_s) <= 64 * eps(T) * norm(r_s)

        # Check exact viscous Schur (n_bg * S_1 + c * B_eta)^{-1} and z_zeta back-substitution
        r_z = field_view(r, lay, :zeta)
        r_p = field_view(r, lay, :phi)
        z_z = field_view(z, lay, :zeta)
        z_p = field_view(z, lay, :phi)

        S1, B_eta = _build_dense_B_eta(m)
        A_schur = m.n_bg .* S1 .+ c .* B_eta
        rhs_phi = -(vec(r_z) .+ (inv(c)) .* vec(r_p))
        z_p_ref = reshape(A_schur \ rhs_phi, size(z_p))
        @test norm(z_p .- z_p_ref) <= 64 * eps(T) * norm(z_p_ref)

        # Verify M_dir_mu * z_z - c * B_eta * z_p == r_z
        Mz_z = m.M_R_dir_mu * z_z * m.M_Z_dir_T
        res_z = vec(Mz_z) .- c .* (B_eta * vec(z_p)) .- vec(r_z)
        @test norm(res_z) <= 64 * eps(T) * (norm(r_z) + c * norm(B_eta * vec(z_p)))

        # SubArray view matches Vector bit-for-bit
        V = zeros(T, n, 2)
        V[:, 2] .= r
        z_sub = similar(r)
        GeometricSolvers.apply_preconditioner!(z_sub, pc, @view V[:, 2])
        @test z_sub == z

        # Extreme small valid c = floatmin(T) keeps viscous back-substitution finite
        if !graded
            GeometricSolvers.refresh!(pc, u_bg, floatmin(T))
            z_fm = similar(r)
            GeometricSolvers.apply_preconditioner!(z_fm, pc, ones(T, n))
            @test all(isfinite, z_fm)
        end
    end

    # 2. Guard checks on viscous ToroidalMHDPreconditioner
    mR, mZ = _make_diss_meshes(Float64, 6, 5; graded = false)
    m_g = ToroidalMHDPotential(mR, mZ, 2; dissipation = ToroidalMHDDissipation(1e-3, 1e-3, 1e-3))
    pc_g = ToroidalMHDPreconditioner(m_g)
    n_g = state_length(m_g)
    r_g = ones(Float64, n_g)
    z_g = similar(r_g)
    @test_throws r"^ArgumentError: apply_preconditioner!: preconditioner has not been refreshed" GeometricSolvers.apply_preconditioner!(
        z_g, pc_g, r_g)
    u_g = blob_toroidal_mhd(m_g; blobs = _diss_smooth_blobs(Float64), phi0 = 0.01)
    @test_throws r"^ArgumentError: refresh!: c must be a finite positive Real" GeometricSolvers.refresh!(
        pc_g, u_g, 0.0)
    @test_throws r"^ArgumentError: refresh!: c must be a finite positive Real" GeometricSolvers.refresh!(
        pc_g, u_g, -0.1)
    @test_throws r"^ArgumentError: refresh!: c must be a finite positive Real" GeometricSolvers.refresh!(
        pc_g, u_g, NaN)
    GeometricSolvers.refresh!(pc_g, u_g, 0.05)
    @test_throws r"^ArgumentError: apply_preconditioner!: z must not alias r" GeometricSolvers.apply_preconditioner!(
        z_g, pc_g, z_g)
    @test_throws r"^ArgumentError: apply_preconditioner!: z must use 1-based indexing" GeometricSolvers.apply_preconditioner!(
        _ToroidalDissOffsetVec(z_g), pc_g, r_g)
    @test_throws r"^DimensionMismatch: apply_preconditioner!: r has length" GeometricSolvers.apply_preconditioner!(
        z_g, pc_g, ones(Float64, n_g - 1))

    # 3. 16x16 dissipative ToroidalMHDPotential: preconditioned FGMRES strictly reduces JVP calls
    #    vs unpreconditioned GMRES and matches UMFPACKFactorization in Float64 and Float32.
    mR64, mZ64 = _make_diss_meshes(Float64, 16, 16; graded = false)
    m64 = ToroidalMHDPotential(mR64, mZ64, 1; dissipation = ToroidalMHDDissipation(2e-4, 5e-4, 2e-4))
    u0_64 = blob_toroidal_mhd(m64; phi0 = 0.01)
    dt64 = 0.005

    pc64 = ToroidalMHDPreconditioner(m64)
    ls_pc64 = GMRES(; maxiter = 300, restart = 60, flexible = true,
        forcing = EisenstatWalkerChoice2(), preconditioner = pc64)
    ls_un64 = GMRES(; maxiter = 300, restart = 60, flexible = true,
        forcing = EisenstatWalkerChoice2())
    c_pc64 = init_integrator(m64, DiscreteGradient(), u0_64, dt64;
        linsolve = ls_pc64, f_abstol = 1e-12)
    c_un64 = init_integrator(m64, DiscreteGradient(), u0_64, dt64;
        linsolve = ls_un64, f_abstol = 1e-12)
    c_umf64 = init_integrator(m64, DiscreteGradient(), u0_64, dt64;
        linsolve = UMFPACKFactorization(), f_abstol = 1e-12)

    r_pc64 = integrate!(c_pc64, 1)
    r_un64 = integrate!(c_un64, 1)
    r_umf64 = integrate!(c_umf64, 1)
    @test r_pc64.converged
    @test r_un64.converged
    @test r_umf64.converged
    @test r_pc64.total_jvp_calls < r_un64.total_jvp_calls
    @test norm(c_pc64.u .- c_umf64.u) <= 1e-11 * max(norm(c_umf64.u), 1.0)
    @test norm(c_pc64.u .- u0_64) > 0.0

    # Float32 16x16 FGMRES vs unpreconditioned GMRES and Float64 UMFPACK reference
    mR32, mZ32 = _make_diss_meshes(Float32, 16, 16; graded = false)
    m32 = ToroidalMHDPotential(mR32, mZ32, 1; dissipation = ToroidalMHDDissipation(2.0f-4, 5.0f-4, 2.0f-4))
    u0_32 = blob_toroidal_mhd(m32; phi0 = 0.01f0)
    dt32 = 0.005f0
    pc32 = ToroidalMHDPreconditioner(m32)
    ls_pc32 = GMRES(; maxiter = 300, restart = 60, flexible = true,
        forcing = EisenstatWalkerChoice2(), preconditioner = pc32)
    ls_un32 = GMRES(; maxiter = 300, restart = 60, flexible = true,
        forcing = EisenstatWalkerChoice2())
    c_pc32 = init_integrator(m32, DiscreteGradient(), u0_32, dt32;
        linsolve = ls_pc32, f_abstol = 2.0f-6)
    c_un32 = init_integrator(m32, DiscreteGradient(), u0_32, dt32;
        linsolve = ls_un32, f_abstol = 2.0f-6)
    c_lu32 = init_integrator(m32, DiscreteGradient(), u0_32, dt32;
        linsolve = LUFactorization(), f_abstol = 2.0f-6)
    r_pc32 = integrate!(c_pc32, 1)
    r_un32 = integrate!(c_un32, 1)
    r_lu32 = integrate!(c_lu32, 1)
    @test r_pc32.converged
    @test r_un32.converged
    @test r_lu32.converged
    @test eltype(c_pc32.u) === Float32
    @test r_pc32.total_jvp_calls < r_un32.total_jvp_calls
    @test norm(c_pc32.u .- Float32.(c_umf64.u)) <=
          1.0f-4 * max(norm(Float32.(c_umf64.u)), 1.0f0)
    @test norm(c_pc32.u .- c_lu32.u) <= 1.0f-5 * max(norm(c_lu32.u), 1.0f0)
end

@testset "multi_blob_toroidal_mhd determinism, validation, positivity, and dissipative evolution" begin
    for T in (Float64, Float32)
        mR, mZ = _make_diss_meshes(T, 16, 16; graded = false)
        m_ideal = ToroidalMHDPotential(mR, mZ, 2)
        m_diss = ToroidalMHDPotential(mR, mZ, 2;
            dissipation = ToroidalMHDDissipation(convert(T, 2e-4), convert(T, 5e-4), convert(T, 2e-4)))

        # Determinism in seed and difference across seeds / n_blobs
        u1 = multi_blob_toroidal_mhd(m_ideal; n_blobs = 3, seed = 42)
        u2 = multi_blob_toroidal_mhd(m_ideal; n_blobs = 3, seed = 42)
        u3 = multi_blob_toroidal_mhd(m_ideal; n_blobs = 3, seed = 99)
        u4 = multi_blob_toroidal_mhd(m_ideal; n_blobs = 5, seed = 42)
        @test eltype(u1) === T
        @test u1 == u2
        @test u1 != u3
        @test u1 != u4

        iv1 = invariants(m_ideal, u1)
        @test iv1.min_density > zero(T)
        @test iv1.min_temperature > zero(T)
        @test iv1.excess_mass > zero(T)
        @test verify_structure(m_ideal, u1).passed

        # Dissipative model with phi0 != 0: wall pinning + positivity + interchange evolution
        u_d = multi_blob_toroidal_mhd(m_diss; n_blobs = 3, seed = 42, phi0 = convert(T, 0.01))
        lay = layout(m_diss)
        @test _boundary_max_err(field_view(u_d, lay, :m), field_space(m_diss)[:m].lift) ==
              zero(T)
        @test _boundary_max_err(field_view(u_d, lay, :sigma), field_space(m_diss)[:sigma].lift) ==
              zero(T)
        iv_d0 = invariants(m_diss, u_d)
        @test iv_d0.min_density > zero(T)
        @test iv_d0.min_temperature > zero(T)
        @test verify_structure(m_diss, u_d).passed

        pc = ToroidalMHDPreconditioner(m_diss)
        ls = GMRES(; maxiter = 100, restart = 50, flexible = true,
            forcing = EisenstatWalkerChoice2(), preconditioner = pc)
        f_tol = T === Float64 ? 1e-11 : 5.0f-6
        cache = init_integrator(m_diss, DiscreteGradient(), u_d, convert(T, 0.005);
            linsolve = ls, f_abstol = f_tol)
        res = integrate!(cache, 3)
        @test res.converged
        iv_d1 = invariants(m_diss, cache.u)
        @test iv_d1.min_density > zero(T)
        @test iv_d1.min_temperature > zero(T)
        @test iv_d1.kinetic_energy > zero(T)
        @test norm(cache.u .- u_d) > zero(T)
        @test _boundary_max_err(field_view(cache.u, lay, :m), field_space(m_diss)[:m].lift) <=
              32 * eps(T) * norm(field_space(m_diss)[:m].lift)
        @test _boundary_max_err(field_view(cache.u, lay, :sigma), field_space(m_diss)[:sigma].lift) <=
              32 * eps(T) * norm(field_space(m_diss)[:sigma].lift)

        # Custom domain scaling (verifies blobs actually land inside [4, 6] x [-2, 2])
        mR_sc = UniformMesh(16, convert(T, 4.0) .. convert(T, 6.0))
        mZ_sc = UniformMesh(16, convert(T, -2.0) .. convert(T, 2.0))
        m_sc = ToroidalMHDPotential(mR_sc, mZ_sc, 2)
        u_sc = multi_blob_toroidal_mhd(m_sc; n_blobs = 2, seed = 7)
        iv_sc = invariants(m_sc, u_sc)
        @test iv_sc.min_density > zero(T)
        @test iv_sc.min_temperature > zero(T)
        @test iv_sc.excess_mass > zero(T)
        @test maximum(abs, field_view(u_sc, layout(m_sc), :m) .-
                           field_space(m_sc)[:m].lift) >
              zero(T)
        @test verify_structure(m_sc, u_sc).passed

        # Unclamped width sampling on 16x16 spans w_k < 0.09 across seeds
        sampled_ws = T[]
        for sd in 1:10
            sb = Magnetohydrodynamics._sample_toroidal_multi_blobs(m_ideal, 3, sd)
            for b in sb
                push!(sampled_ws, b[3])
            end
        end
        @test any(w -> w < convert(T, 0.09), sampled_ws)
        @test all(w -> convert(T, 0.02) <= w <= convert(T, 0.10), sampled_ws)
        sb42 = Magnetohydrodynamics._sample_toroidal_multi_blobs(m_ideal, 3, 42)
        @test multi_blob_toroidal_mhd(m_ideal; n_blobs = 3, seed = 42) ==
              multi_blob_toroidal_mhd(m_ideal; blobs = sb42)

        # Coarse, anisotropic, graded, and high-degree meshes preserve strict positivity
        for (nr, nz, Rdom, Zdom, p, nb, sd) in (
            (
            6, 6, convert(T, 9.5) .. convert(T, 10.5), convert(T, -0.5) .. convert(T, 0.5),
            2, 3, 42),
            (
            8, 8, convert(T, 9.5) .. convert(T, 10.5), convert(T, -0.5) .. convert(T, 0.5),
            2, 3, 42),
            (10, 10, convert(T, 9.5) .. convert(T, 10.5),
            convert(T, -0.5) .. convert(T, 0.5),
            2, 3, 42),
            (12, 12, convert(T, 9.5) .. convert(T, 10.5),
            convert(T, -0.5) .. convert(T, 0.5),
            2, 3, 42),
            (6, 8, convert(T, 1.0) .. convert(T, 2.0), convert(T, -5.0) .. convert(T, 5.0),
            2, 3, 42),
            (16, 16, convert(T, 9.5) .. convert(T, 10.5),
            convert(T, -0.5) .. convert(T, 0.5),
            4, 1, 1),
            (16, 16, convert(T, 9.5) .. convert(T, 10.5),
            convert(T, -0.5) .. convert(T, 0.5),
            4, 1, 3)
        )
            m_pos = ToroidalMHDPotential(UniformMesh(nr, Rdom), UniformMesh(nz, Zdom), p;
                dissipation = ToroidalMHDDissipation(
                    convert(T, 2e-4), convert(T, 5e-4), convert(T, 2e-4)))
            u_pos = multi_blob_toroidal_mhd(m_pos; n_blobs = nb, seed = sd)
            iv_pos = invariants(m_pos, u_pos)
            @test iv_pos.min_density > zero(T)
            @test iv_pos.min_temperature > zero(T)
        end

        # Sharp JOREK/BOUT++ blob (w = 0.02, AT = 72) stays positive on 16x16 p = 2
        sharp = ((convert(T, 9.85), zero(T), convert(T, 0.02),
            convert(T, 2.0), convert(T, 72.0)),)
        u_sharp = multi_blob_toroidal_mhd(m_diss; blobs = sharp)
        iv_sharp = invariants(m_diss, u_sharp)
        @test iv_sharp.min_density > zero(T)
        @test iv_sharp.min_temperature > zero(T)
        @test iv_sharp.excess_mass > zero(T)

        # Zero-excess explicit blob reproduces exact consistent L2 FieldSpace.lift
        m_zero_ex = ToroidalMHDPotential(
            UniformMesh(6, convert(T, 9.5) .. convert(T, 10.5)),
            UniformMesh(6, convert(T, -0.5) .. convert(T, 0.5)), 2)
        u_zero_ex = multi_blob_toroidal_mhd(
            m_zero_ex; blobs = ((convert(T, 9.85), zero(T), convert(T, 0.1),
                zero(T), zero(T)),))
        @test field_view(u_zero_ex, layout(m_zero_ex), :m) ==
              field_space(m_zero_ex)[:m].lift
        @test field_view(u_zero_ex, layout(m_zero_ex), :sigma) ==
              field_space(m_zero_ex)[:sigma].lift

        # Negative-excess explicit blob with n, T > 0 falls back to total lumped-mass positivity
        m_neg_ex = ToroidalMHDPotential(
            UniformMesh(6, convert(T, 0.05) .. convert(T, 0.5)),
            UniformMesh(6, convert(T, -0.5) .. convert(T, 0.5)), 1)
        u_neg_ex = multi_blob_toroidal_mhd(
            m_neg_ex;
            blobs = ((convert(T, 0.1), zero(T), convert(T, 0.2),
                convert(T, -0.0999999), convert(T, -0.999999)),))
        iv_neg_ex = invariants(m_neg_ex, u_neg_ex)
        @test iv_neg_ex.min_density > zero(T)
        @test iv_neg_ex.min_temperature > zero(T)

        # Explicit blobs override preserves positivity, total mass, and structure
        custom = ((
            convert(T, 9.85), zero(T), convert(T, 0.12), convert(T, 1.5), convert(T, 15.0)),)
        u_cust = multi_blob_toroidal_mhd(m_ideal; blobs = custom)
        iv_cust = invariants(m_ideal, u_cust)
        iv_blob = invariants(m_ideal, blob_toroidal_mhd(m_ideal; blobs = custom))
        @test iv_cust.min_density > zero(T)
        @test iv_cust.min_temperature > zero(T)
        @test iv_cust.excess_mass > zero(T)
        @test isapprox(iv_cust.mass, iv_blob.mass; rtol = 16 * eps(T))
        @test verify_structure(m_ideal, u_cust).passed

        # Parameter guards
        for bad_n in (0, -1, 11, true, false, 2.5)
            @test_throws r"^ArgumentError: multi_blob_toroidal_mhd: n_blobs must be an Integer in 1:10" multi_blob_toroidal_mhd(
                m_ideal; n_blobs = bad_n)
        end
        for bad_seed in (-1, true, false, 1.5)
            @test_throws r"^ArgumentError: multi_blob_toroidal_mhd: seed must be a non-negative Integer" multi_blob_toroidal_mhd(
                m_ideal; seed = bad_seed)
        end
        for bad_phi0 in (T(NaN), T(Inf), true)
            @test_throws r"^ArgumentError: multi_blob_toroidal_mhd: phi0 must be a finite Real" multi_blob_toroidal_mhd(
                m_ideal; phi0 = bad_phi0)
        end
        @test_throws r"^ArgumentError: multi_blob_toroidal_mhd: blobs must contain at least one blob" multi_blob_toroidal_mhd(
            m_ideal; blobs = ())
        @test_throws r"^ArgumentError: multi_blob_toroidal_mhd: each blob must be a 5-tuple" multi_blob_toroidal_mhd(
            m_ideal; blobs = ((convert(T, 9.8), zero(T), convert(T, 0.1)),))

        # Domain positivity guards (negative and exact-zero density and temperature) and overflow guard
        @test_throws r"^ArgumentError: multi_blob_toroidal_mhd: density n\(R, Z\) must be strictly positive" multi_blob_toroidal_mhd(
            m_ideal;
            blobs = ((
                convert(T, 9.85), zero(T), convert(T, 0.2), convert(T, -1.0), one(T)),))
        @test_throws r"^ArgumentError: multi_blob_toroidal_mhd: density n\(R, Z\) must be strictly positive" multi_blob_toroidal_mhd(
            m_ideal;
            blobs = ((
                m_ideal.R_q[1], m_ideal.Z_q[1], convert(T, 0.2), -m_ideal.n_bg, zero(T)),))
        @test_throws r"^ArgumentError: multi_blob_toroidal_mhd: temperature T\(R, Z\) must be strictly positive" multi_blob_toroidal_mhd(
            m_ideal;
            blobs = ((
                convert(T, 9.85), zero(T), convert(T, 0.2), zero(T), convert(T, -5.0)),))
        @test_throws r"^ArgumentError: multi_blob_toroidal_mhd: temperature T\(R, Z\) must be strictly positive" multi_blob_toroidal_mhd(
            m_ideal;
            blobs = ((
                m_ideal.R_q[1], m_ideal.Z_q[1], convert(T, 0.2), zero(T), -m_ideal.T_bg),))
        ovf_blobs = ((
            convert(T, 9.85), zero(T), convert(T, 0.5),
            floatmax(T) / convert(T, 10), one(T)),)
        if T === Float64
            @test_throws r"^ArgumentError: multi_blob_toroidal_mhd: blob state overflows Float64" multi_blob_toroidal_mhd(
                m_ideal; blobs = ovf_blobs)
        else
            @test_throws r"^ArgumentError: multi_blob_toroidal_mhd: blob state overflows Float32" multi_blob_toroidal_mhd(
                m_ideal; blobs = ovf_blobs)
        end
    end
end

@testset "scripts/verify_toroidal_mhd.jl argument parsing and smoke run" begin
    script_path = normpath(joinpath(
        @__DIR__, "..", "..", "scripts", "verify_toroidal_mhd.jl"))
    @test isfile(script_path)

    mod = Module(:_VerifyToroidalScriptTest)
    Base.include(mod, script_path)

    opts_def = mod.parse_toroidal_args(String[])
    @test endswith(opts_def.runs_dir, "runs")
    @test endswith(opts_def.results_dir, "results")
    @test opts_def.dt == 0.005

    mktempdir() do tmp
        rdir = joinpath(tmp, "runs_out")
        resdir = joinpath(tmp, "results_out")
        opts1 = mod.parse_toroidal_args(["--runs-dir", rdir, "--results-dir=$resdir",
            "--nr", "8", "--nz=8", "--degree", "2", "--nt", "2", "--dt=0.01"])
        @test opts1.runs_dir == rdir
        @test opts1.results_dir == resdir
        @test opts1.nr == 8 && opts1.nz == 8 && opts1.degree == 2 && opts1.nt == 2
        @test opts1.dt == 0.01

        # Reject invalid flags and missing/empty/out-of-range values
        @test_throws r"^ArgumentError: verify_toroidal_mhd: unknown argument" mod.parse_toroidal_args(["--bogus"])
        @test_throws r"^ArgumentError: verify_toroidal_mhd: unknown argument" mod.parse_toroidal_args(["--bogus=1"])
        @test_throws r"^ArgumentError: verify_toroidal_mhd: missing value for --runs-dir" mod.parse_toroidal_args(["--runs-dir"])
        @test_throws r"^ArgumentError: verify_toroidal_mhd: empty value for --results-dir" mod.parse_toroidal_args(["--results-dir="])
        @test_throws r"^ArgumentError: verify_toroidal_mhd: nr must be >= 6" mod.parse_toroidal_args([
            "--nr", "2"])
        @test_throws r"^ArgumentError: verify_toroidal_mhd: nt must be >= 1" mod.parse_toroidal_args([
            "--nt", "0"])
        @test_throws r"^ArgumentError: verify_toroidal_mhd: dt must be finite and > 0" mod.parse_toroidal_args([
            "--dt", "-0.1"])

        # Fast smoke execution on minimal 6x6 grid verifying all outputs and thresholds
        smoke_opts = mod.parse_toroidal_args([
            "--runs-dir", rdir, "--results-dir", resdir,
            "--nr", "6", "--nz", "6", "--degree", "2", "--nt", "2", "--dt", "0.005"])
        summary = mod.run_toroidal_verification(smoke_opts)
        @test summary.ideal_energy_drift < 1e-11
        @test summary.clebsch_equiv_ok
        @test summary.dissipative_min_density > 0.0
        @test summary.dissipative_min_temperature > 0.0
        @test isfile(joinpath(rdir, "toroidal_mhd_verification.csv"))
        @test isfile(joinpath(rdir, "toroidal_mhd_verification.h5"))
        @test isfile(joinpath(resdir, "toroidal_mhd_summary.png"))
        @test isfile(joinpath(resdir, "toroidal_mhd_report.md"))
    end
end
