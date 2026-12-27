using ForwardDiff
using GeometricSolvers
using LinearAlgebra
using Magnetohydrodynamics
using PoissonSolvers
using Random
using SimpleSplines
using SparseArrays
using Test

include("../helpers/allocations.jl")

struct _ToroidalOffsetVec{T} <: AbstractVector{T}
    data::Vector{T}
end
Base.size(v::_ToroidalOffsetVec) = (length(v.data),)
Base.axes(v::_ToroidalOffsetVec) = (0:(length(v.data) - 1),)
Base.getindex(v::_ToroidalOffsetVec, i::Int) = v.data[i + 1]
Base.setindex!(v::_ToroidalOffsetVec, x, i::Int) = (v.data[i + 1] = x)

struct _ToroidalJVPTag end

function _make_toroidal_meshes(::Type{T}, nR::Int, nZ::Int; graded::Bool = false) where {T}
    aR, bR = convert(T, 9.5), convert(T, 10.5)
    aZ, bZ = convert(T, -0.5), convert(T, 0.5)
    if graded
        return GradedMesh(nR, aR .. bR), GradedMesh(nZ, aZ .. bZ)
    else
        return UniformMesh(nR, aR .. bR), UniformMesh(nZ, aZ .. bZ)
    end
end

function _smooth_blobs(::Type{T}) where {T}
    return ((convert(T, 9.85), convert(T, 0.05), convert(T, 0.18),
        convert(T, 0.5), convert(T, 2.0)),)
end

function _forwarddiff_residual_jvp(
        @nospecialize(model), u::Vector{T}, v::Vector{T}
) where {T}
    n = state_length(model)
    u_dual = [ForwardDiff.Dual{_ToroidalJVPTag}(u[i], v[i]) for i in 1:n]
    r_dual = similar(u_dual)
    residual!(r_dual, model, u_dual)
    return T[ForwardDiff.partials(r_dual[i], 1) for i in 1:n]
end

function _forwarddiff_dg_jvp(
        @nospecialize(model), u_prev::Vector{T}, u_next::Vector{T},
        v::Vector{T}, dt::T
) where {T}
    n = state_length(model)
    u_dual = [ForwardDiff.Dual{_ToroidalJVPTag}(u_next[i], v[i]) for i in 1:n]
    F_dual = similar(u_dual)
    Magnetohydrodynamics.dg_residual!(F_dual, model, u_prev, u_dual, dt)
    return T[ForwardDiff.partials(F_dual[i], 1) for i in 1:n]
end

struct _CorruptJVPModel{M <: AbstractFieldModel} <: AbstractFieldModel
    inner::M
end
Magnetohydrodynamics.field_space(m::_CorruptJVPModel) = field_space(m.inner)
Magnetohydrodynamics.layout(m::_CorruptJVPModel) = layout(m.inner)
Magnetohydrodynamics.has_gauge(m::_CorruptJVPModel) = has_gauge(m.inner)
Base.eltype(m::_CorruptJVPModel) = eltype(m.inner)
Magnetohydrodynamics.mass_apply!(out, m::_CorruptJVPModel, u) = mass_apply!(out, m.inner, u)
Magnetohydrodynamics.residual!(r, m::_CorruptJVPModel, u) = residual!(r, m.inner, u)
function Magnetohydrodynamics.jvp!(Jv, m::_CorruptJVPModel, u, v)
    jvp!(Jv, m.inner, u, v)
    Jv .*= convert(eltype(m.inner), 0.9)
    return Jv
end
function Magnetohydrodynamics.project_constraints!(u, m::_CorruptJVPModel)
    project_constraints!(u, m.inner)
end
Magnetohydrodynamics.invariants(m::_CorruptJVPModel, u) = invariants(m.inner, u)
function Magnetohydrodynamics._is_cubic_residual(m::_CorruptJVPModel)
    Magnetohydrodynamics._is_cubic_residual(m.inner)
end

struct _MinimalCubicNoLayoutModel{T <: AbstractFloat} <: AbstractFieldModel
    c::T
end
Base.eltype(::_MinimalCubicNoLayoutModel{T}) where {T} = T
Magnetohydrodynamics.state_length(::_MinimalCubicNoLayoutModel) = 1
Magnetohydrodynamics._is_cubic_residual(::_MinimalCubicNoLayoutModel) = true
function Magnetohydrodynamics.mass_apply!(
        out::AbstractVector, ::_MinimalCubicNoLayoutModel, u::AbstractVector)
    copyto!(out, u)
    return out
end
function Magnetohydrodynamics.residual!(
        r::AbstractVector, m::_MinimalCubicNoLayoutModel, u::AbstractVector)
    r[1] = m.c * u[1]
    return r
end
function Magnetohydrodynamics.jvp!(
        jv::AbstractVector, m::_MinimalCubicNoLayoutModel,
        ::AbstractVector, v::AbstractVector)
    jv[1] = m.c * v[1]
    return jv
end
function Magnetohydrodynamics.invariants(
        ::_MinimalCubicNoLayoutModel{T}, u::AbstractVector) where {T}
    return (; energy = convert(T, u[1]^2))
end

@testset "ToroidalMHDPotential construction, layout, and parameter guards" begin
    for T in (Float64, Float32)
        mR, mZ = _make_toroidal_meshes(T, 6, 5; graded = false)
        m1 = ToroidalMHDPotential(mR, mZ, 2)
        @test m1 isa AbstractFieldModel
        @test eltype(m1) === T
        @test has_gauge(m1) === false
        @test dynamical_fields(m1) == (:m, :sigma, :zeta)
        @test algebraic_fields(m1) == (:phi,)
        @test state_length(m1) == length(layout(m1))
        @test Magnetohydrodynamics._is_cubic_residual(m1) === true

        # Convenience basis constructor with anisotropic degrees matches mesh constructor
        b_free = BSplineBasis(mR, 3, Free()) ⊗ BSplineBasis(mZ, 2, Free())
        m2 = ToroidalMHDPotential(b_free; gamma = convert(T, 2.0), n_bg = convert(T, 0.2),
            T_bg = convert(T, 1.5))
        m2_ref = ToroidalMHDPotential(mR, mZ, (3, 2); gamma = convert(T, 2.0),
            n_bg = convert(T, 0.2), T_bg = convert(T, 1.5))
        @test state_length(m2) == state_length(m2_ref)
        @test field_space(m2)[:m].lift ≈ field_space(m2_ref)[:m].lift rtol = 8 * eps(T)
        @test field_space(m2)[:sigma].lift ≈ field_space(m2_ref)[:sigma].lift rtol = 8 *
                                                                                     eps(T)
        @test field_space(m2)[:zeta].lift === nothing
        @test field_space(m2)[:phi].lift === nothing

        # Invalid domain (R_min <= 0)
        mR_zero = UniformMesh(6, zero(T) .. one(T))
        mR_neg = UniformMesh(6, convert(T, -1.0) .. one(T))
        @test_throws r"^ArgumentError: ToroidalMHDPotential: mR must satisfy R_min > 0" ToroidalMHDPotential(
            mR_zero, mZ, 2)
        @test_throws r"^ArgumentError: ToroidalMHDPotential: mR must satisfy R_min > 0" ToroidalMHDPotential(
            mR_neg, mZ, 2)

        # Invalid degree p
        for bad_p in (0, -1, true, (0, 2), (2, false))
            @test_throws r"^ArgumentError: ToroidalMHDPotential: p must be a positive Integer" ToroidalMHDPotential(
                mR, mZ, bad_p)
        end

        # Invalid gamma, n_bg, T_bg
        for bad_g in (one(T), convert(T, 0.5), zero(T), -one(T), T(NaN), T(Inf), true)
            @test_throws r"^ArgumentError: ToroidalMHDPotential: gamma must be a finite Real > 1" ToroidalMHDPotential(
                mR, mZ, 2; gamma = bad_g)
        end
        for bad_n in (zero(T), convert(T, -0.1), T(NaN), T(Inf), true)
            @test_throws r"^ArgumentError: ToroidalMHDPotential: n_bg must be a finite positive Real" ToroidalMHDPotential(
                mR, mZ, 2; n_bg = bad_n)
            @test_throws r"^ArgumentError: ToroidalMHDPotential: T_bg must be a finite positive Real" ToroidalMHDPotential(
                mR, mZ, 2; T_bg = bad_n)
        end

        # Invalid nq and bracket
        for bad_nq in (0, -2, true, (2, 0), (2, true), (2, 2, 2), 1.5)
            @test_throws r"^ArgumentError: ToroidalMHDPotential: nq must be" ToroidalMHDPotential(
                mR, mZ, 2; nq = bad_nq)
        end
        # Rank-deficient quadrature (fewer quadrature points than Free() basis functions)
        mR_2 = UniformMesh(2, convert(T, 9.5) .. convert(T, 10.5))
        mZ_2 = UniformMesh(2, convert(T, -0.5) .. convert(T, 0.5))
        @test_throws r"^ArgumentError: ToroidalMHDPotential: quadrature order nq" ToroidalMHDPotential(
            mR_2, mZ_2, 1; nq = 1)
        @test_throws r"^ArgumentError: ToroidalMHDPotential: bracket must be :cyclic or :raw" ToroidalMHDPotential(
            mR, mZ, 2; bracket = :bogus)

        # Background pressure n_bg * T_bg underflow rejected in Float32
        if T === Float32
            @test_throws r"^ArgumentError: ToroidalMHDPotential: background pressure n_bg \* T_bg" ToroidalMHDPotential(
                mR, mZ, 2; n_bg = 1.0f-25, T_bg = 1.0f-25)
        end

        # Non-Free basis rejected in basis constructor
        b_dir = BSplineBasis(mR, 2, Dirichlet()) ⊗ BSplineBasis(mZ, 2, Dirichlet())
        b_per = BSplineBasis(mR, 2, Periodic()) ⊗ BSplineBasis(mZ, 2, Periodic())
        b_mix = BSplineBasis(mR, 2, Free()) ⊗ BSplineBasis(mZ, 2, Dirichlet())
        @test_throws r"^ArgumentError: ToroidalMHDPotential: b_free must have Free\(\) boundary conditions" ToroidalMHDPotential(
            b_dir)
        @test_throws r"^ArgumentError: ToroidalMHDPotential: b_free must have Free\(\) boundary conditions" ToroidalMHDPotential(
            b_per)
        @test_throws r"^ArgumentError: ToroidalMHDPotential: b_free must have Free\(\) boundary conditions" ToroidalMHDPotential(
            b_mix)
    end
end

@testset "ToroidalMHDPotential vector, aliasing, and precision guards" begin
    for T in (Float64, Float32)
        mR, mZ = _make_toroidal_meshes(T, 5, 4)
        m = ToroidalMHDPotential(mR, mZ, 2)
        n = state_length(m)
        u = blob_toroidal_mhd(m; blobs = _smooth_blobs(T), phi0 = convert(T, 1e-2))
        v = copy(u)
        out = similar(u)
        dt = convert(T, 0.05)

        # Length mismatches
        short = zeros(T, n - 1)
        @test_throws r"^DimensionMismatch: mass_apply!: out has length" mass_apply!(short, m, u)
        @test_throws r"^DimensionMismatch: residual!: u has length" residual!(out, m, short)
        @test_throws r"^DimensionMismatch: jvp!: v has length" jvp!(out, m, u, short)
        @test_throws r"^DimensionMismatch: dg_residual!: u_next has length" Magnetohydrodynamics.dg_residual!(
            out, m, u, short, dt)
        @test_throws r"^DimensionMismatch: dg_jvp!: v has length" Magnetohydrodynamics.dg_jvp!(
            out, m, u, u, short, dt)
        @test_throws r"^DimensionMismatch: project_constraints!: u has length" project_constraints!(
            short, m)
        @test_throws r"^DimensionMismatch: invariants: u has length" invariants(m, short)

        # Offset vectors
        off = _ToroidalOffsetVec(copy(u))
        @test_throws r"^ArgumentError: mass_apply!: out must use 1-based indexing" mass_apply!(
            off, m, u)
        @test_throws r"^ArgumentError: residual!: u must use 1-based indexing" residual!(
            out, m, off)
        @test_throws r"^ArgumentError: jvp!: Jv must use 1-based indexing" jvp!(off, m, u, v)
        @test_throws r"^ArgumentError: dg_residual!: u_prev must use 1-based indexing" Magnetohydrodynamics.dg_residual!(
            out, m, off, u, dt)
        @test_throws r"^ArgumentError: dg_jvp!: u_next must use 1-based indexing" Magnetohydrodynamics.dg_jvp!(
            out, m, u, off, v, dt)
        @test_throws r"^ArgumentError: project_constraints!: u must use 1-based indexing" project_constraints!(
            off, m)
        @test_throws r"^ArgumentError: invariants: u must use 1-based indexing" invariants(m, off)

        # Aliasing output with input
        @test_throws r"^ArgumentError: mass_apply!: output aliases input" mass_apply!(u, m, u)
        @test_throws r"^ArgumentError: residual!: output aliases input" residual!(u, m, u)
        @test_throws r"^ArgumentError: jvp!: output aliases input" jvp!(u, m, u, v)
        @test_throws r"^ArgumentError: jvp!: output aliases input" jvp!(v, m, u, v)
        @test_throws r"^ArgumentError: dg_residual!: output aliases input" Magnetohydrodynamics.dg_residual!(
            u, m, u, v, dt)
        @test_throws r"^ArgumentError: dg_residual!: output aliases input" Magnetohydrodynamics.dg_residual!(
            v, m, u, v, dt)
        @test_throws r"^ArgumentError: dg_jvp!: output aliases input" Magnetohydrodynamics.dg_jvp!(
            u, m, u, v, copy(v), dt)
        @test_throws r"^ArgumentError: dg_jvp!: output aliases input" Magnetohydrodynamics.dg_jvp!(
            v, m, u, copy(v), v, dt)

        # Non-positive density rejected cleanly in project_constraints! (no silent clamping)
        u_neg = copy(u)
        field_view(u_neg, layout(m), :m) .= convert(T, -1.0)
        u_neg_saved = copy(u_neg)
        @test_throws r"^ArgumentError: project_constraints!: density m must be finite and strictly positive" project_constraints!(
            u_neg, m)
        @test u_neg == u_neg_saved

        u_zero = copy(u)
        field_view(u_zero, layout(m), :m) .= zero(T)
        @test_throws r"^ArgumentError: project_constraints!: density m must be finite and strictly positive" project_constraints!(
            u_zero, m)

        # Negative boundary corner only (positive at all interior Greville nodes, negative at
        # boundary quadrature nodes) must still be rejected without clamping
        u_corner = copy(u)
        field_view(u_corner, layout(m), :m)[1, 1] = convert(T, -10.0)
        @test_throws r"^ArgumentError: project_constraints!: density m must be finite and strictly positive" project_constraints!(
            u_corner, m)

        # Narrowing / incompatible element types
        @test_throws r"^ArgumentError: project_constraints!: state element type" project_constraints!(
            zeros(T === Float64 ? Float32 : Float64, n), m)
        if T === Float32
            @test_throws r"^ArgumentError: residual!: output element type Float32 cannot hold" residual!(
                zeros(Float32, n), m, Float64.(u))
            @test_throws r"^ArgumentError: residual!: output element type Float32 cannot hold" residual!(
                zeros(Float32, n), m, fill(Int64(10^9), n))
            @test_throws r"^ArgumentError: invariants: u element type Float64 cannot be represented" invariants(
                m, Float64.(u))
            @test_throws r"^ArgumentError: invariants: u element type Int64 cannot be represented" invariants(
                m, fill(Int64(10^9), n))

            # Int32 input into Float64 output on a Float32 model must compute in Float64 without narrowing
            u_i32 = Int32[Int32(10^9 + (i % 7)) for i in 1:n]
            v_i32 = Int32[Int32(10^8 + i) for i in 1:n]
            r_i32 = zeros(Float64, n)
            r_f64 = zeros(Float64, n)
            residual!(r_i32, m, u_i32)
            residual!(r_f64, m, Float64.(u_i32))
            @test norm(r_i32 .- r_f64) <= 16 * eps(Float64) * max(norm(r_f64), 1.0)

            jv_i32 = zeros(Float64, n)
            jv_f64 = zeros(Float64, n)
            jvp!(jv_i32, m, u_i32, v_i32)
            jvp!(jv_f64, m, Float64.(u_i32), Float64.(v_i32))
            @test norm(jv_i32 .- jv_f64) <= 16 * eps(Float64) * max(norm(jv_f64), 1.0)
        else
            @test_throws r"^ArgumentError: residual!: output element type Float32 cannot hold" residual!(
                zeros(Float32, n), m, u)
        end
        @test_throws r"^ArgumentError: residual!: u element type" residual!(
            out, m, fill(true, n))

        # Subnormal and floatmin(T) zeta in project_constraints! must not overflow inv(b_max)
        # (exercise both warm-start phi == 0 and rejected-guess phi == 1 paths)
        for z_tiny in (floatmin(T), floatmin(T) / convert(T, 1e4))
            for phi_init in (zero(T), one(T))
                u_tiny = blob_toroidal_mhd(m; blobs = _smooth_blobs(T), phi0 = zero(T))
                fill!(field_view(u_tiny, layout(m), :zeta), z_tiny)
                fill!(field_view(u_tiny, layout(m), :phi), phi_init)
                @test project_constraints!(u_tiny, m) === u_tiny
                @test all(isfinite, u_tiny)
            end
        end
        u_small_norm = blob_toroidal_mhd(m; blobs = _smooth_blobs(T), phi0 = zero(T))
        fill!(field_view(u_small_norm, layout(m), :zeta), convert(T, 1e6) * floatmin(T))
        @test project_constraints!(u_small_norm, m) === u_small_norm
        @test verify_structure(m, u_small_norm).passed

        # Overflowing RHS b = -M_dir_mu * zeta must throw at the RHS finiteness check
        mR_ov = UniformMesh(3, convert(T, 1.0) .. convert(T, 100.0))
        mZ_ov = UniformMesh(3, convert(T, -50.0) .. convert(T, 50.0))
        m_ov = ToroidalMHDPotential(mR_ov, mZ_ov, 1)
        u_huge = blob_toroidal_mhd(m_ov;
            blobs = ((convert(T, 50.0), zero(T), convert(T, 20.0),
                convert(T, 0.5), convert(T, 1.0)),),
            phi0 = zero(T))
        fill!(field_view(u_huge, layout(m_ov), :zeta), floatmax(T))
        @test_throws r"^ArgumentError: project_constraints!: elliptic right-hand side is non-finite" project_constraints!(
            u_huge, m_ov)
    end
end

@testset "ToroidalMHDPotential constraint PCG reaches the true residual and reports non-convergence" begin
    # A cold solve on 16x16, p = 3 with density contrast 1e6 leaves a true residual of
    # S_m phi = b near 1e-11 after one PCG pass; the refinement pass brings it to a few tens of
    # eps.
    m = ToroidalMHDPotential(UniformMesh(16, 9.5 .. 10.5), UniformMesh(16, -0.5 .. 0.5), 3)
    u = blob_toroidal_mhd(m; blobs = ((9.85, 0.02, 0.15, 1e6, 2.0),), phi0 = 0.05)
    phi = field_view(u, layout(m), :phi)
    fill!(phi, 0.0)
    project_constraints!(u, m)
    pw = m.pcg_work
    Ap = similar(pw.rhs)
    Magnetohydrodynamics._apply_S_m_precomputed!(Ap, m.geom.fs_dir, phi, m.work)
    @test norm(Ap .- pw.rhs) / norm(pw.rhs) <= 100 * eps(Float64)

    # An exact warm start stays exact: the solve scales by a power of two, so the scaled guess
    # carries no rounding error that S_m could amplify above the PCG tolerance.
    m32 = ToroidalMHDPotential(
        UniformMesh(64, 9.5f0 .. 10.5f0), UniformMesh(64, -0.5f0 .. 0.5f0), 2)
    u32 = blob_toroidal_mhd(m32; phi0 = 0.05f0)
    phi32 = copy(field_view(u32, layout(m32), :phi))
    Magnetohydrodynamics._apply_S_m_precomputed!(
        m32.pcg_work.rhs, m32.geom.fs_dir, phi32, m32.work)
    phi32_in = copy(phi32)
    Magnetohydrodynamics._elliptic_pcg_solve!(
        phi32, m32.geom.fs_dir, m32.work, m32.pcg_work)
    @test phi32 == phi32_in

    # A PCG capped at one iteration per pass cannot converge, and the solve says so.
    for T in (Float64, Float32)
        m_T = ToroidalMHDPotential(
            UniformMesh(8, T(9.5) .. T(10.5)), UniformMesh(8, T(-0.5) .. T(0.5)), 2)
        u_T = blob_toroidal_mhd(m_T; phi0 = T(0.05))
        project_constraints!(u_T, m_T)
        phi_T = zeros(T, size(field_view(u_T, layout(m_T), :phi)))
        @test_throws r"^ArgumentError: project_constraints!: elliptic PCG did not converge" Magnetohydrodynamics._elliptic_pcg_solve!(
            phi_T, m_T.geom.fs_dir, m_T.work, m_T.pcg_work; maxiter = 1)
    end
end

@testset "Constraint PCG preconditioner: declared solver types and one cold pass within its iteration bound" begin
    # CG converges with any SPD preconditioner, so only an iteration bound sees a Poisson
    # preconditioner that stops solving. On this model, mesh and blob, one cold pass takes 46-47
    # iterations in Float64 and 20 in Float32 with the Poisson solve, and 77-78 and 38-39 with
    # the solve replaced by a copy of its right-hand side; the default maxiter hides the gap.
    for (T, maxiter) in ((Float64, 60), (Float32, 28)), M in (UniformMesh, GradedMesh)

        m = ToroidalMHDPotential(M(16, T(9.5) .. T(10.5)), M(16, T(-0.5) .. T(0.5)), 2)
        pc = ToroidalMHDPreconditioner(m)
        @test fieldtype(typeof(m.pcg_work), :poisson_solver) ===
              PoissonSolvers.SplineOperator2DEigen{T}
        @test fieldtype(typeof(pc), :poisson_solver) ===
              PoissonSolvers.SplineOperator2DEigen{T}
        @test isconcretetype(fieldtype(typeof(m), :pcg_work))

        u = blob_toroidal_mhd(
            m; blobs = ((T(9.85), T(0.02), T(0.15), T(2), T(2)),), phi0 = T(0.05))
        project_constraints!(u, m)
        pw = m.pcg_work
        phi = zeros(T, size(pw.rhs))
        converged = Magnetohydrodynamics._elliptic_pcg_pass!(
            phi, m.geom.fs_dir, m.work, pw, maxiter)
        @test converged
        @test norm(phi) > zero(T)
    end
end

@testset "ToroidalMHDPreconditioner subnormal n_bg and non-finite or zero residual" begin
    # Subnormal n_bg = 1.0f-39 with an O(1) density ratio: the congruent scaling divides
    # n / n_bg, so neither the state, nor D, nor z overflows in Float32.
    mR32, mZ32 = _make_toroidal_meshes(Float32, 5, 5)
    blobs_sub = ((9.85f0, 0.0f0, 0.08f0, 1.5f-39, 1.0f12),)
    m_pot = ToroidalMHDPotential(mR32, mZ32, 2; n_bg = 1.0f-39, T_bg = 1.0f12)
    m_cl = ToroidalMHDClebsch(mR32, mZ32, 2; n_bg = 1.0f-39, T_bg = 1.0f12)
    cases = ((m_pot, (; phi0 = 1.0f-4)), (m_cl, (; alpha0 = 1.0f-4, beta0 = -1.0f-4)))
    for (m_sub, potential) in cases
        u_sub = blob_toroidal_mhd(m_sub; blobs = blobs_sub, potential...)
        @test all(isfinite, u_sub)
        pc_sub = ToroidalMHDPreconditioner(m_sub)
        GeometricSolvers.refresh!(pc_sub, u_sub, 0.025f0)
        @test all(isfinite, pc_sub.D)
        n_sub = state_length(m_sub)
        z_sub = zeros(Float32, n_sub)
        GeometricSolvers.apply_preconditioner!(z_sub, pc_sub, ones(Float32, n_sub))
        @test all(isfinite, z_sub)
    end

    # A non-finite residual entry gives an all-NaN z; an all-zero residual gives z = 0.
    for T in (Float64, Float32)
        mR, mZ = _make_toroidal_meshes(T, 6, 5)
        for m in (ToroidalMHDPotential(mR, mZ, 2), ToroidalMHDClebsch(mR, mZ, 2))
            u = blob_toroidal_mhd(m; blobs = _smooth_blobs(T))
            pc = ToroidalMHDPreconditioner(m)
            GeometricSolvers.refresh!(pc, u, convert(T, 0.025))
            n = state_length(m)
            z = zeros(T, n)
            for bad in (T(NaN), T(Inf), -T(Inf))
                r = ones(T, n)
                r[1] = bad
                fill!(z, zero(T))
                GeometricSolvers.apply_preconditioner!(z, pc, r)
                @test all(isnan, z)
            end
            fill!(z, T(NaN))
            GeometricSolvers.apply_preconditioner!(z, pc, zeros(T, n))
            @test all(iszero, z)
        end
    end
end

@testset "ToroidalMHDPotential analytic jvp! and dg_jvp! vs ForwardDiff" begin
    for T in (Float64, Float32)
        for graded in (false, true)
            for p in 1:4
                mR, mZ = _make_toroidal_meshes(T, 5, 4; graded = graded)
                m = ToroidalMHDPotential(mR, mZ, p; gamma = convert(T, 1.8),
                    n_bg = convert(T, 0.15), T_bg = convert(T, 1.3))
                n = state_length(m)
                rng = MersenneTwister(1000 * p + (graded ? 10 : 0) +
                                      (T === Float64 ? 1 : 2))
                u = blob_toroidal_mhd(m; blobs = _smooth_blobs(T), phi0 = convert(T, 0.05))
                u_prev = copy(u) .+ convert(T, 0.02) .* randn(rng, T, n)
                u_next = copy(u) .+ convert(T, 0.03) .* randn(rng, T, n)
                dt = convert(T, 0.13)

                Jv = similar(u)
                Jv_dg = similar(u)
                for k in 1:2
                    v = randn(rng, T, n)
                    @test jvp!(Jv, m, u, v) === Jv
                    Jv_ad = _forwarddiff_residual_jvp(m, u, v)
                    @test eltype(Jv) === T
                    @test norm(Jv .- Jv_ad) <= 16 * eps(T) * max(norm(Jv_ad), one(T))

                    @test Magnetohydrodynamics.dg_jvp!(Jv_dg, m, u_prev, u_next, v, dt) ===
                          Jv_dg
                    Jv_dg_ad = _forwarddiff_dg_jvp(m, u_prev, u_next, v, dt)
                    @test eltype(Jv_dg) === T
                    @test norm(Jv_dg .- Jv_dg_ad) <=
                          16 * eps(T) * max(norm(Jv_dg_ad), one(T))
                end
            end
        end
    end
end

@testset "ToroidalMHDPotential hot-path 0-byte allocations" begin
    # Skipped where a run forces --check-bounds=yes.
    if Base.JLOptions().check_bounds != 1
        @test min_allocated(collect, ones(Float64, 4)) > 0
        for T in (Float64, Float32)
            for graded in (false, true)
                mR, mZ = _make_toroidal_meshes(T, 6, 5; graded = graded)
                m = ToroidalMHDPotential(mR, mZ, 2)
                n = state_length(m)
                u = blob_toroidal_mhd(m; blobs = _smooth_blobs(T), phi0 = convert(T, 0.02))
                u2 = copy(u)
                v = randn(MersenneTwister(42), T, n)
                out = similar(u)
                dt = convert(T, 0.05)

                @test min_allocated(mass_apply!, out, m, u) == 0
                @test min_allocated(residual!, out, m, u) == 0
                @test min_allocated(jvp!, out, m, u, v) == 0
                @test min_allocated(
                    Magnetohydrodynamics.dg_residual!, out, m, u, u2, dt) == 0
                @test min_allocated(
                    Magnetohydrodynamics.dg_jvp!, out, m, u, u2, v, dt) == 0
                @test min_allocated(project_constraints!, u2, m) == 0
            end
        end
    end
end

@testset "ToroidalMHDPotential verify_structure pass and must-fail controls" begin
    for T in (Float64, Float32)
        for graded in (false, true)
            mR, mZ = _make_toroidal_meshes(T, 6, 5; graded = graded)
            m = ToroidalMHDPotential(mR, mZ, 2; gamma = convert(T, 5) / convert(T, 3))
            # Projected state with nonzero flow exercises all terms including baroclinic -{m, k}
            u_flow = blob_toroidal_mhd(m; blobs = _smooth_blobs(T), phi0 = convert(T, 0.05))
            vs = verify_structure(m, u_flow)
            @test vs.passed
            @test haskey(vs.invariant_errors, :energy)
            @test haskey(vs.invariant_errors, :mass)
            @test haskey(vs.invariant_errors, :sigma_integral)
            @test haskey(vs.invariant_errors, :m_l2)
            @test haskey(vs.invariant_errors, :sigma_l2)
            @test haskey(vs.invariant_errors, :m_sigma_cross)

            # Also passes from rest (phi0 = 0)
            u_rest = blob_toroidal_mhd(m; blobs = _smooth_blobs(T), phi0 = zero(T))
            @test verify_structure(m, u_rest).passed

            # Must fail on broken elliptic constraint
            u_bad = copy(u_flow)
            field_view(u_bad, layout(m), :phi) .+= convert(T, 0.1)
            vs_bad = verify_structure(m, u_bad)
            @test !vs_bad.passed
            @test vs_bad.elliptic_error > convert(T, 1e-2)

            # Must fail on corrupted JVP
            vs_jvp = verify_structure(_CorruptJVPModel(m), u_flow)
            @test !vs_jvp.passed
            @test vs_jvp.jvp_error > convert(T, 1e-2)

            # Must fail on RawBracket
            m_raw = ToroidalMHDPotential(mR, mZ, 2; bracket = :raw)
            vs_raw = verify_structure(m_raw, u_flow)
            @test !vs_raw.passed
            @test vs_raw.bracket_error > convert(T, 1e-2)
        end

        # Minimal cubic AbstractFieldModel without layout(model) must pass verify_structure
        m_min = _MinimalCubicNoLayoutModel(convert(T, 0.3) * floatmax(T))
        @test verify_structure(m_min, T[one(T)]).passed
    end

    # Multi-scale gamma = 1 + 1e-6 (large V(R) ~ 1e6) must still pass verify_structure
    mR_g, mZ_g = _make_toroidal_meshes(Float64, 5, 5; graded = false)
    m_gam = ToroidalMHDPotential(mR_g, mZ_g, 2; gamma = 1.0 + 1e-6)
    u_gam = blob_toroidal_mhd(m_gam; blobs = _smooth_blobs(Float64), phi0 = 0.02)
    @test verify_structure(m_gam, u_gam).passed
end

@testset "DiscreteGradient 15-step exact conservation, order, ImplicitMidpoint comparison, and RawBracket control" begin
    # 15-step conservation across p in 1:4 on uniform and graded meshes in Float64 and Float32
    for T in (Float64, Float32)
        abstol = T === Float64 ? 1e-13 : 2.0f-6
        bound = T === Float64 ? 1e-11 : 5.0f-4
        dt = T === Float64 ? 0.01 : 0.01f0
        for graded in (false, true)
            for p in 1:4
                N = p <= 2 ? 5 : 4
                mR, mZ = _make_toroidal_meshes(T, N, N; graded = graded)
                m = ToroidalMHDPotential(mR, mZ, p)
                u0 = blob_toroidal_mhd(m; blobs = _smooth_blobs(T), phi0 = convert(T, 0.03))
                inv0 = invariants(m, u0)
                @test typeof(inv0.energy) === T

                u = copy(u0)
                pc = ToroidalMHDPreconditioner(m)
                ls = GeometricSolvers.GMRES(;
                    maxiter = 100, restart = 50, flexible = true,
                    preconditioner = pc,
                    forcing = GeometricSolvers.EisenstatWalkerChoice2()
                )
                cache = init_integrator(m, DiscreteGradient(), u, dt;
                    linsolve = ls, f_abstol = abstol)
                res = integrate!(u, cache, 15)
                @test res.converged
                @test res.steps == 15
                @test norm(u .- u0) > zero(T)

                inv1 = invariants(m, u)
                for key in (:energy, :mass, :sigma_integral, :m_l2, :sigma_l2, :m_sigma_cross)
                    v0 = getfield(inv0, key)
                    v1 = getfield(inv1, key)
                    rel = abs(v1 - v0) / max(abs(v0), one(T))
                    @test rel <= bound
                end
            end
        end
    end

    # ImplicitMidpoint vs DiscreteGradient energy oscillation + RawBracket must-fail control
    for T in (Float64, Float32)
        abstol = T === Float64 ? 1e-13 : 2.0f-6
        bound = T === Float64 ? 1e-11 : 5.0f-4
        mR, mZ = _make_toroidal_meshes(T, 6, 6; graded = false)
        m_cyc = ToroidalMHDPotential(mR, mZ, 2; bracket = :cyclic)
        u0 = blob_toroidal_mhd(m_cyc; blobs = _smooth_blobs(T), phi0 = convert(T, 0.08))
        inv0 = invariants(m_cyc, u0)
        dt = convert(T, 0.04)

        # DiscreteGradient exact energy
        u_dg = copy(u0)
        pc_dg = ToroidalMHDPreconditioner(m_cyc)
        ls_dg = GeometricSolvers.GMRES(; maxiter = 100, restart = 50, flexible = true,
            preconditioner = pc_dg, forcing = GeometricSolvers.EisenstatWalkerChoice2())
        c_dg = init_integrator(m_cyc, DiscreteGradient(), u_dg, dt;
            linsolve = ls_dg, f_abstol = abstol)
        max_dg_e = zero(T)
        for _ in 1:15
            st = step!(u_dg, c_dg)
            @test st.code == GeometricSolvers.SUCCESS
            invi = invariants(m_cyc, u_dg)
            max_dg_e = max(max_dg_e, abs(invi.energy - inv0.energy) / abs(inv0.energy))
        end
        @test max_dg_e <= bound

        # ImplicitMidpoint exhibits O(dt^2) energy oscillation strictly larger than DiscreteGradient
        # while conserving mass and quadratic Casimirs
        u_mid = copy(u0)
        pc_mid = ToroidalMHDPreconditioner(m_cyc)
        ls_mid = GeometricSolvers.GMRES(; maxiter = 100, restart = 50, flexible = true,
            preconditioner = pc_mid, forcing = GeometricSolvers.EisenstatWalkerChoice2())
        c_mid = init_integrator(m_cyc, ImplicitMidpoint(), u_mid, dt;
            linsolve = ls_mid, f_abstol = abstol)
        max_mid_e = zero(T)
        for _ in 1:15
            st = step!(u_mid, c_mid)
            @test st.code == GeometricSolvers.SUCCESS
            invi = invariants(m_cyc, u_mid)
            max_mid_e = max(max_mid_e, abs(invi.energy - inv0.energy) / abs(inv0.energy))
        end
        inv_mid = invariants(m_cyc, u_mid)
        @test max_mid_e > max(convert(T, 10) * max_dg_e, bound)
        for key in (:mass, :sigma_integral, :m_l2, :sigma_l2, :m_sigma_cross)
            v0 = getfield(inv0, key)
            v1 = getfield(inv_mid, key)
            @test abs(v1 - v0) / max(abs(v0), one(T)) <= bound
        end

        # RawBracket control at nq = p = 2 over 50 steps at dt = 0.01: CyclicBracket conserves
        # all invariants while RawBracket under-integrates triple products and breaks conservation
        m_cyc_q = ToroidalMHDPotential(mR, mZ, 2; nq = 2, bracket = :cyclic)
        m_raw_q = ToroidalMHDPotential(mR, mZ, 2; nq = 2, bracket = :raw)
        u0_q = blob_toroidal_mhd(m_cyc_q; blobs = _smooth_blobs(T), phi0 = convert(T, 0.08))
        inv0_q = invariants(m_cyc_q, u0_q)
        dt_q = convert(T, 0.01)

        u_cq = copy(u0_q)
        pc_cq = ToroidalMHDPreconditioner(m_cyc_q)
        ls_cq = GeometricSolvers.GMRES(; maxiter = 100, restart = 50, flexible = true,
            preconditioner = pc_cq, forcing = GeometricSolvers.EisenstatWalkerChoice2())
        c_cq = init_integrator(m_cyc_q, DiscreteGradient(), u_cq, dt_q;
            linsolve = ls_cq, f_abstol = abstol)
        res_cq = integrate!(u_cq, c_cq, 50)
        @test res_cq.converged
        @test res_cq.steps == 50
        inv_cq = invariants(m_cyc_q, u_cq)
        max_cq_drift = maximum(
            abs(getfield(inv_cq, k) - getfield(inv0_q, k)) /
            max(abs(getfield(inv0_q, k)), one(T))
        for k in (:energy, :mass, :sigma_integral, :m_l2, :sigma_l2, :m_sigma_cross)
        )
        @test max_cq_drift <= bound

        u_raw = copy(u0_q)
        pc_raw = ToroidalMHDPreconditioner(m_raw_q)
        ls_raw = GeometricSolvers.GMRES(; maxiter = 100, restart = 50, flexible = true,
            preconditioner = pc_raw, forcing = GeometricSolvers.EisenstatWalkerChoice2())
        c_raw = init_integrator(m_raw_q, DiscreteGradient(), u_raw, dt_q;
            linsolve = ls_raw, f_abstol = abstol)
        res_raw = integrate!(u_raw, c_raw, 50)
        @test res_raw.converged
        @test res_raw.steps == 50
        inv_raw = invariants(m_raw_q, u_raw)
        max_raw_drift = maximum(
            abs(getfield(inv_raw, k) - getfield(inv0_q, k)) /
            max(abs(getfield(inv0_q, k)), one(T))
        for k in (:energy, :mass, :sigma_integral, :m_l2, :sigma_l2, :m_sigma_cross)
        )
        if T === Float64
            @test max_raw_drift > 1e3 * bound
        else
            @test max_raw_drift > convert(T, 20) * bound
            @test max_raw_drift > convert(T, 1e3) * max(max_cq_drift, eps(T))
        end
    end

    # Classical temporal convergence order 2.0 ± 0.15 on ToroidalMHDPotential
    mR, mZ = _make_toroidal_meshes(Float64, 5, 5; graded = false)
    m = ToroidalMHDPotential(mR, mZ, 2)
    u0 = blob_toroidal_mhd(m; blobs = _smooth_blobs(Float64), phi0 = 0.03)
    T_end = 0.16

    u_ref = copy(u0)
    pc_ref = ToroidalMHDPreconditioner(m)
    ls_ref = GeometricSolvers.GMRES(; maxiter = 100, restart = 50, flexible = true,
        preconditioner = pc_ref, forcing = GeometricSolvers.EisenstatWalkerChoice2())
    c_ref = init_integrator(m, DiscreteGradient(), u_ref, T_end / 64;
        linsolve = ls_ref, f_abstol = 1e-13)
    @test integrate!(u_ref, c_ref, 64).converged

    errs = Float64[]
    for ns in (4, 8, 16)
        u = copy(u0)
        pc = ToroidalMHDPreconditioner(m)
        ls = GeometricSolvers.GMRES(; maxiter = 100, restart = 50, flexible = true,
            preconditioner = pc, forcing = GeometricSolvers.EisenstatWalkerChoice2())
        c = init_integrator(m, DiscreteGradient(), u, T_end / ns;
            linsolve = ls, f_abstol = 1e-13)
        @test integrate!(u, c, ns).converged
        push!(errs, norm(u .- u_ref) / norm(u_ref))
    end
    @test abs(log2(errs[1] / errs[2]) - 2.0) <= 0.15
    @test abs(log2(errs[2] / errs[3]) - 2.0) <= 0.15
end

@testset "DiscreteGradient sparse Jacobian prototype from rest" begin
    # Starting from rest (phi0 = 0): UMFPACKFactorization must converge across step 1, 2, and 3
    mR_s, mZ_s = _make_toroidal_meshes(Float64, 5, 5; graded = false)
    m_s = ToroidalMHDPotential(mR_s, mZ_s, 1)
    u_rest_umf = blob_toroidal_mhd(m_s; blobs = _smooth_blobs(Float64), phi0 = 0.0)
    u_rest_pc = copy(u_rest_umf)
    c_rest_umf = init_integrator(m_s, DiscreteGradient(), u_rest_umf, 0.01;
        linsolve = GeometricSolvers.UMFPACKFactorization(), f_abstol = 1e-13)
    c_rest_pc = init_integrator(m_s, DiscreteGradient(), u_rest_pc, 0.01;
        linsolve = GeometricSolvers.GMRES(;
            maxiter = 100, restart = 50, flexible = true,
            preconditioner = ToroidalMHDPreconditioner(m_s),
            forcing = GeometricSolvers.EisenstatWalkerChoice2()),
        f_abstol = 1e-13)
    @test integrate!(u_rest_umf, c_rest_umf, 3).converged
    @test integrate!(u_rest_pc, c_rest_pc, 3).converged
    @test norm(u_rest_umf .- u_rest_pc) <= 1e-11 * max(norm(u_rest_pc), 1.0)

    # Sparse prototype must include nonlocal k_DG entries so sparse and dense Jacobians agree
    # at nonzero two-point states (u_prev, u_next)
    u_nz1 = blob_toroidal_mhd(m_s; blobs = _smooth_blobs(Float64), phi0 = 0.05)
    u_nz2 = blob_toroidal_mhd(m_s; blobs = _smooth_blobs(Float64), phi0 = 0.08)
    copyto!(c_rest_umf.params.u_prev, u_nz1)
    c_rest_umf.params.dt = 0.05
    J_sp = Magnetohydrodynamics._build_dg_sparse_jacobian_prototype(m_s)
    Magnetohydrodynamics._dg_sparse_jac!(J_sp, u_nz2, c_rest_umf.params)
    J_dn = zeros(Float64, state_length(m_s), state_length(m_s))
    Magnetohydrodynamics._dg_dense_jac!(J_dn, u_nz2, c_rest_umf.params)
    @test norm(Matrix(J_sp) .- J_dn) <= 16 * eps(Float64) * max(norm(J_dn), 1.0)
end

@testset "ToroidalMHDPreconditioner SPD symmetry, guards, 0-byte apply, and 16x16 FGMRES reduction" begin
    for T in (Float64, Float32)
        for graded in (false, true)
            mR, mZ = _make_toroidal_meshes(T, 6, 5; graded = graded)
            m = ToroidalMHDPotential(mR, mZ, 2)
            pc = ToroidalMHDPreconditioner(m)
            @test eltype(pc) === T

            n = state_length(m)
            u = blob_toroidal_mhd(m; blobs = _smooth_blobs(T), phi0 = convert(T, 0.02))
            z = zeros(T, n)
            r = randn(MersenneTwister(33), T, n)

            # Unrefreshed guard
            @test_throws r"^ArgumentError: apply_preconditioner!: preconditioner has not been refreshed" GeometricSolvers.apply_preconditioner!(
                z, pc, r)

            # Invalid density_exponent
            for bad_de in (T(NaN), T(Inf), -T(Inf), true)
                @test_throws r"^ArgumentError: ToroidalMHDPreconditioner: density_exponent must be a finite Real" ToroidalMHDPreconditioner(
                    m; density_exponent = bad_de)
            end

            # 3-arg refresh! and SPD symmetry of P_phi block
            GeometricSolvers.refresh!(pc, u, convert(T, 0.05))
            lay = layout(m)
            r_a = zeros(T, n)
            r_b = zeros(T, n)
            z_a = zeros(T, n)
            z_b = zeros(T, n)
            rng = MersenneTwister(77)
            field_view(r_a, lay, :phi) .= randn(rng, T, size(field_space(m)[:phi])...)
            field_view(r_b, lay, :phi) .= randn(rng, T, size(field_space(m)[:phi])...)
            GeometricSolvers.apply_preconditioner!(z_a, pc, r_a)
            GeometricSolvers.apply_preconditioner!(z_b, pc, r_b)
            # Recall z_phi = -P_phi * (r_zeta + r_phi / c), so -c * z_phi = P_phi * r_phi
            c_val = convert(T, 0.05)
            pa = -c_val .* vec(field_view(z_a, lay, :phi))
            pb = -c_val .* vec(field_view(z_b, lay, :phi))
            ra_phi = vec(field_view(r_a, lay, :phi))
            rb_phi = vec(field_view(r_b, lay, :phi))
            @test dot(ra_phi, pa) > zero(T)
            @test dot(rb_phi, pb) > zero(T)
            sym_err = abs(dot(ra_phi, pb) - dot(rb_phi, pa)) /
                      max(abs(dot(ra_phi, pb)), abs(dot(rb_phi, pa)), one(T))
            @test sym_err <= 64 * eps(T)

            # Verify congruent density scaling D_ij = (n_ij / n_bg)^(-density_exponent) * (n_bg * R0^3)^(-1/2)
            # at interior Greville nodes and coupled (zeta, phi) block elimination with nonzero r_zeta
            b_free = SimpleSplines.basis(field_space(m)[:m])
            b_dir = SimpleSplines.basis(field_space(m)[:phi])
            bR_d, bZ_d = SimpleSplines.bases(b_dir)
            R_nodes = collect(T, SimpleSplines.nodes(bR_d))
            Z_nodes = collect(T, SimpleSplines.nodes(bZ_d))
            m_sp = SimpleSplines.Spline(b_free, Matrix(field_view(u, lay, :m)))
            qR_d,
            qZ_d = SimpleSplines.quadratures(SimpleSplines.TensorProductQuadrature(b_dir))
            K0_ref = kron(Matrix{Float64}(SimpleSplines.mass_matrix(qZ_d)),
                Matrix{Float64}(SimpleSplines.stiffness_matrix(qR_d))) +
                     kron(Matrix{Float64}(SimpleSplines.stiffness_matrix(qZ_d)),
                Matrix{Float64}(SimpleSplines.mass_matrix(qR_d)))
            inv_sqrt_nR3_ref = (inv(sqrt(m.n_bg)) * inv(m.R0)) * inv(sqrt(m.R0))

            for gamma_p in (zero(T), convert(T, 0.5))
                pc_g = ToroidalMHDPreconditioner(m; density_exponent = gamma_p)
                GeometricSolvers.refresh!(pc_g, u, c_val)
                D_ref = Matrix{T}(undef, length(R_nodes), length(Z_nodes))
                for j in eachindex(Z_nodes), i in eachindex(R_nodes)

                    n_ij = m_sp((R_nodes[i], Z_nodes[j])) / (R_nodes[i]^2)
                    D_ref[i, j] = ((n_ij / m.n_bg)^(-gamma_p)) * inv_sqrt_nR3_ref
                end
                @test norm(pc_g.D .- D_ref) <= 64 * eps(T) * max(norm(D_ref), one(T))

                # Check r_zeta != 0, r_phi == 0: z_phi = -D * K0^(-1) * D * r_zeta
                r_zonly = zeros(T, n)
                field_view(r_zonly, lay, :zeta) .= randn(rng, T, size(b_dir)...)
                z_zonly = zeros(T, n)
                GeometricSolvers.apply_preconditioner!(z_zonly, pc_g, r_zonly)
                D64 = Matrix{Float64}(D_ref)
                rhs_z = -D64 .* Matrix{Float64}(field_view(r_zonly, lay, :zeta))
                phi_z_ref = D64 .* reshape(K0_ref \ vec(rhs_z), size(rhs_z))
                z_phi_zonly = Matrix(field_view(z_zonly, lay, :phi))
                @test norm(z_phi_zonly) > zero(T)
                @test norm(z_phi_zonly .- phi_z_ref) <= 64 * eps(T) * norm(phi_z_ref)

                # Check full nonzero (r_m, r_sigma, r_zeta, r_phi): mass solves + coupled (zeta, phi)
                r_full = randn(rng, T, n)
                z_full = zeros(T, n)
                GeometricSolvers.apply_preconditioner!(z_full, pc_g, r_full)
                Mz = similar(z_full)
                mass_apply!(Mz, m, z_full)
                for fld in (:m, :sigma, :zeta)
                    @test norm(field_view(Mz, lay, fld) .- field_view(r_full, lay, fld)) <=
                          64 * eps(T) * max(norm(field_view(r_full, lay, fld)), one(T))
                end
                rhs_full = -D64 .* (Matrix{Float64}(field_view(r_full, lay, :zeta)) .+
                            Matrix{Float64}(field_view(r_full, lay, :phi)) ./
                            Float64(c_val))
                phi_full_ref = D64 .* reshape(K0_ref \ vec(rhs_full), size(rhs_full))
                z_phi_full = Matrix(field_view(z_full, lay, :phi))
                @test norm(z_phi_full .- phi_full_ref) <= 64 * eps(T) * norm(phi_full_ref)
            end

            # Distinct density_exponent (0.5 vs 0.0) must materially scale apply_preconditioner! output
            pc_0 = ToroidalMHDPreconditioner(m; density_exponent = zero(T))
            pc_half = ToroidalMHDPreconditioner(m; density_exponent = convert(T, 0.5))
            GeometricSolvers.refresh!(pc_0, u, c_val)
            GeometricSolvers.refresh!(pc_half, u, c_val)
            z_0 = zeros(T, n)
            z_half = zeros(T, n)
            GeometricSolvers.apply_preconditioner!(z_0, pc_0, r_a)
            GeometricSolvers.apply_preconditioner!(z_half, pc_half, r_a)
            zp0 = field_view(z_0, lay, :phi)
            zph = field_view(z_half, lay, :phi)
            @test norm(zph .- zp0) / norm(zp0) > convert(T, 0.1)

            # 0-byte apply_preconditioner! on Vector and SubArray
            # Skipped where a run forces --check-bounds=yes.
            if Base.JLOptions().check_bounds != 1
                @test min_allocated(GeometricSolvers.apply_preconditioner!, z, pc, r) == 0
                Rmat = randn(rng, T, n, 3)
                Zmat = similar(Rmat)
                r_sub = @view Rmat[:, 2]
                z_sub = @view Zmat[:, 2]
                @test min_allocated(
                    GeometricSolvers.apply_preconditioner!, z_sub, pc, r_sub) == 0
            end

            # 5-arg refresh! and guards
            p_ok = (; model = m, u_prev = u, dt = convert(T, 0.1))
            GeometricSolvers.refresh!(pc, nothing, u, r, p_ok)
            GeometricSolvers.apply_preconditioner!(z, pc, r)
            @test all(isfinite, z)

            # Non-positive density rejected without silent clamping
            u_neg = copy(u)
            field_view(u_neg, lay, :m) .= convert(T, -0.5)
            @test_throws r"^ArgumentError: refresh!: evaluated density n must be finite and strictly positive" GeometricSolvers.refresh!(
                pc, u_neg, convert(T, 0.05))
            @test_throws r"^ArgumentError: refresh!: evaluated density n must be finite and strictly positive" GeometricSolvers.refresh!(
                pc, nothing, u_neg, r, (; model = m, u_prev = u_neg, dt = convert(T, 0.1)))

            # Invalid c / dt (including subnormal c whose inv(c) overflows), mismatched model, length, offset, aliasing
            for bad_c in (zero(T), convert(T, -0.1), T(NaN), T(Inf), true,
                nextfloat(zero(T)), convert(T, 2) * nextfloat(zero(T)))
                @test_throws r"^ArgumentError: refresh!: c must be a finite positive Real" GeometricSolvers.refresh!(
                    pc, u, bad_c)
                @test_throws r"^ArgumentError: refresh!: dt must yield a finite positive c" GeometricSolvers.refresh!(
                    pc, nothing, u, r, (; model = m, u_prev = u, dt = bad_c))
            end
            m_other = ToroidalMHDPotential(mR, mZ, 2)
            @test_throws r"^ArgumentError: refresh!: p\.model does not match preconditioner model" GeometricSolvers.refresh!(
                pc, nothing, u, r, (; model = m_other, u_prev = u, dt = convert(T, 0.1)))
            @test_throws r"^ArgumentError: refresh!: p must expose model, u_prev, and dt" GeometricSolvers.refresh!(
                pc, nothing, u, r, (; foo = 1))
            for s in (2, 3)
                c_multi = init_integrator(m, GaussLegendreRK(s), u, convert(T, 0.1);
                    linsolve = GMRES(; flexible = true, preconditioner = ToroidalMHDPreconditioner(m)))
                @test_throws Regex("^ArgumentError: refresh!: ToroidalMHDPreconditioner supports ImplicitMidpoint, DiscreteGradient and GaussLegendreRK\\(1\\), got GaussLegendreRK\\($s\\)") step!(
                    copy(u), c_multi)
            end
            @test_throws r"^DimensionMismatch: apply_preconditioner!: z has length" GeometricSolvers.apply_preconditioner!(
                zeros(T, n - 1), pc, r)
            @test_throws r"^ArgumentError: apply_preconditioner!: r must use 1-based indexing" GeometricSolvers.apply_preconditioner!(
                z, pc, _ToroidalOffsetVec(copy(r)))
            @test_throws r"^ArgumentError: apply_preconditioner!: z must not alias r" GeometricSolvers.apply_preconditioner!(
                r, pc, r)
        end
    end

    # Large R0 in Float32 where R0^3 overflows Float32 but sqrt(n_bg)*R0*sqrt(R0) is finite
    mR_big = UniformMesh(4, 1.5f13 .. (1.5f13 + 1.0f7))
    mZ_big = UniformMesh(4, -5.0f6 .. 5.0f6)
    m_big = ToroidalMHDPotential(
        mR_big, mZ_big, 2; gamma = 1.1f0, n_bg = 0.1f0, T_bg = 1.0f0)
    u_big = blob_toroidal_mhd(
        m_big; blobs = ((1.5f13 + 5.0f6, 0.0f0, 2.0f6, 0.05f0, 0.5f0),), phi0 = 0.0f0)
    @test isinf(m_big.R0^3)
    @test all(isfinite, u_big)
    pc_big = ToroidalMHDPreconditioner(m_big)
    GeometricSolvers.refresh!(pc_big, u_big, 0.01f0)
    z_big = zeros(Float32, state_length(m_big))
    r_big = ones(Float32, state_length(m_big))
    GeometricSolvers.apply_preconditioner!(z_big, pc_big, r_big)
    @test all(isfinite, z_big)

    # 16x16 blob_toroidal_mhd step: FGMRES strictly reduces total GMRES iterations vs unpreconditioned
    # GMRES and matches the UMFPACKFactorization reference (cast to Float32 for Float32)
    for method in (DiscreteGradient(), ImplicitMidpoint())
        # Float64 16x16
        mR64, mZ64 = _make_toroidal_meshes(Float64, 16, 16; graded = false)
        m64 = ToroidalMHDPotential(mR64, mZ64, 1)
        u0_64 = blob_toroidal_mhd(m64; phi0 = 0.01)
        dt64 = 0.005

        u_nopc = copy(u0_64)
        ls_nopc = GeometricSolvers.GMRES(; maxiter = 300, restart = 60, flexible = true,
            forcing = GeometricSolvers.EisenstatWalkerChoice2())
        c_nopc = init_integrator(
            m64, method, u_nopc, dt64; linsolve = ls_nopc, f_abstol = 1e-13)
        r_nopc = integrate!(u_nopc, c_nopc, 1)
        @test r_nopc.converged

        u_pc = copy(u0_64)
        pc64 = ToroidalMHDPreconditioner(m64)
        ls_pc = GeometricSolvers.GMRES(; maxiter = 300, restart = 60, flexible = true,
            preconditioner = pc64, forcing = GeometricSolvers.EisenstatWalkerChoice2())
        c_pc = init_integrator(m64, method, u_pc, dt64; linsolve = ls_pc, f_abstol = 1e-13)
        r_pc = integrate!(u_pc, c_pc, 1)
        @test r_pc.converged
        @test r_pc.total_jvp_calls < r_nopc.total_jvp_calls

        u_umf = copy(u0_64)
        c_umf = init_integrator(m64, method, u_umf, dt64;
            linsolve = GeometricSolvers.UMFPACKFactorization(), f_abstol = 1e-13)
        r_umf = integrate!(u_umf, c_umf, 1)
        @test r_umf.converged
        @test norm(u_pc .- u_umf) <= 1e-11 * max(norm(u_umf), 1.0)

        # Float32 16x16
        mR32, mZ32 = _make_toroidal_meshes(Float32, 16, 16; graded = false)
        m32 = ToroidalMHDPotential(mR32, mZ32, 1)
        u0_32 = blob_toroidal_mhd(m32; phi0 = 0.01f0)
        dt32 = 0.005f0

        u_nopc32 = copy(u0_32)
        ls_nopc32 = GeometricSolvers.GMRES(; maxiter = 300, restart = 60, flexible = true,
            forcing = GeometricSolvers.EisenstatWalkerChoice2())
        c_nopc32 = init_integrator(m32, method, u_nopc32, dt32;
            linsolve = ls_nopc32, f_abstol = 2.0f-6)
        r_nopc32 = integrate!(u_nopc32, c_nopc32, 1)
        @test r_nopc32.converged

        u_pc32 = copy(u0_32)
        pc32 = ToroidalMHDPreconditioner(m32)
        ls_pc32 = GeometricSolvers.GMRES(; maxiter = 300, restart = 60, flexible = true,
            preconditioner = pc32, forcing = GeometricSolvers.EisenstatWalkerChoice2())
        c_pc32 = init_integrator(m32, method, u_pc32, dt32;
            linsolve = ls_pc32, f_abstol = 2.0f-6)
        r_pc32 = integrate!(u_pc32, c_pc32, 1)
        @test r_pc32.converged
        @test r_pc32.total_jvp_calls < r_nopc32.total_jvp_calls
        @test norm(u_pc32 .- Float32.(u_umf)) <= 1.0f-4 * max(norm(Float32.(u_umf)), 1.0f0)
    end
end

@testset "blob_toroidal_mhd field evaluation, positivity, interchange evolution, and parameter guards" begin
    for T in (Float64, Float32)
        mR, mZ = _make_toroidal_meshes(T, 16, 16; graded = false)
        m = ToroidalMHDPotential(mR, mZ, 2)

        # Default single blob starting from rest (phi0 = 0)
        u0 = blob_toroidal_mhd(m)
        @test eltype(u0) === T
        @test verify_structure(m, u0).passed

        inv0 = invariants(m, u0)
        @test inv0.min_density > zero(T)
        @test inv0.min_temperature > zero(T)
        @test inv0.min_m > zero(T)
        @test inv0.min_sigma > zero(T)
        @test inv0.kinetic_energy == zero(T)
        @test inv0.excess_mass > zero(T)
        @test inv0.excess_energy > zero(T)

        # Direct value checks for internal_energy, excess_mass, excess_energy, and quadrature
        # minima (including R^(-2) and R^(2 - 2*gamma) factors and un-clamped negative values)
        for gamma_val in (convert(T, 5) / convert(T, 3), convert(T, 2))
            mR_i, mZ_i = _make_toroidal_meshes(T, 6, 5; graded = true)
            m_i = ToroidalMHDPotential(mR_i, mZ_i, 2; gamma = gamma_val,
                n_bg = convert(T, 0.2), T_bg = convert(T, 1.5))
            u_i = blob_toroidal_mhd(m_i; blobs = _smooth_blobs(T), phi0 = convert(T, 0.04))
            inv_i = invariants(m_i, u_i)

            fs_i = field_space(m_i)[:m]
            lay_i = layout(m_i)
            qR_i, _ = SimpleSplines.quadratures(fs_i.quadrature)
            R_q = collect(T, SimpleSplines.quadrature_nodes(qR_i))
            W_w = fs_i.W_weighted
            m_q = fs_i.X0T * field_view(u_i, lay_i, :m) * fs_i.Y0
            s_q = fs_i.X0T * field_view(u_i, lay_i, :sigma) * fs_i.Y0
            m_bg_q = fs_i.X0T * fs_i.lift * fs_i.Y0
            s_bg_q = fs_i.X0T * field_space(m_i)[:sigma].lift * fs_i.Y0
            V_q = [r^(convert(T, 2) - convert(T, 2) * gamma_val) / (gamma_val - one(T))
                   for r in R_q]

            U_ref = convert(T, sum(W_w[i, j] * s_q[i, j] * V_q[i]
            for i in axes(W_w, 1), j in axes(W_w, 2)))
            ex_m_ref = convert(T,
                sum(W_w[i, j] * (m_q[i, j] - m_bg_q[i, j])
                for i in axes(W_w, 1), j in axes(W_w, 2)))
            ex_e_ref = convert(T,
                inv_i.kinetic_energy +
                sum(W_w[i, j] * (s_q[i, j] - s_bg_q[i, j]) * V_q[i]
                for i in axes(W_w, 1), j in axes(W_w, 2)))
            min_n_ref = minimum(m_q[i, j] / (R_q[i]^2)
            for i in axes(m_q, 1), j in axes(m_q, 2))
            min_T_ref = minimum((s_q[i, j] / m_q[i, j]) *
                                (R_q[i]^(convert(T, 2) - convert(T, 2) * gamma_val))
            for i in axes(m_q, 1), j in axes(m_q, 2))

            @test isapprox(inv_i.internal_energy, U_ref; rtol = 64 * eps(T))
            @test isapprox(inv_i.energy, inv_i.kinetic_energy + inv_i.internal_energy;
                rtol = 64 * eps(T))
            @test isapprox(inv_i.excess_mass, ex_m_ref; rtol = 64 * eps(T))
            @test abs(inv_i.mass - inv_i.excess_mass) > convert(T, 0.1) * abs(inv_i.mass)
            @test isapprox(inv_i.excess_energy, ex_e_ref; rtol = 64 * eps(T))
            @test abs(inv_i.energy - inv_i.excess_energy) >
                  convert(T, 0.1) * abs(inv_i.energy)
            @test isapprox(inv_i.min_m, minimum(m_q); rtol = 64 * eps(T))
            @test isapprox(inv_i.min_sigma, minimum(s_q); rtol = 64 * eps(T))
            @test isapprox(inv_i.min_density, min_n_ref; rtol = 64 * eps(T))
            @test isapprox(inv_i.min_temperature, min_T_ref; rtol = 64 * eps(T))
            @test abs(inv_i.min_temperature - minimum(s_q ./ m_q)) >
                  convert(T, 0.5) * abs(inv_i.min_temperature)

            # Negative field values must NOT be clamped at zero
            u_neg = copy(u_i)
            field_view(u_neg, lay_i, :m)[1, 1] = convert(T, -50.0)
            field_view(u_neg, lay_i, :sigma)[1, 1] = convert(T, -5.0e4)
            inv_neg = invariants(m_i, u_neg)
            m_q_neg = fs_i.X0T * field_view(u_neg, lay_i, :m) * fs_i.Y0
            s_q_neg = fs_i.X0T * field_view(u_neg, lay_i, :sigma) * fs_i.Y0
            @test inv_neg.min_m < zero(T)
            @test inv_neg.min_sigma < zero(T)
            @test inv_neg.min_density < zero(T)
            @test inv_neg.min_temperature < zero(T)
            @test isapprox(inv_neg.min_m, minimum(m_q_neg); rtol = 64 * eps(T))
            @test isapprox(inv_neg.min_sigma, minimum(s_q_neg); rtol = 64 * eps(T))
            @test isapprox(inv_neg.min_density,
                minimum(m_q_neg[i, j] / (R_q[i]^2)
                for i in axes(m_q_neg, 1), j in axes(m_q_neg, 2));
                rtol = 64 * eps(T))
            @test isapprox(inv_neg.min_temperature,
                minimum((s_q_neg[i, j] / m_q_neg[i, j]) *
                        (R_q[i]^(convert(T, 2) - convert(T, 2) * gamma_val))
                for i in axes(m_q_neg, 1), j in axes(m_q_neg, 2));
                rtol = 64 * eps(T))
        end

        # Evaluate projected m(R, Z) and sigma(R, Z) against analytical Gaussian formulas
        # and verify L2(Omega, mu) convergence from 12x12 to 24x24
        gamma_T = convert(T, 5) / convert(T, 3)
        n_bg_T = convert(T, 0.1)
        T_bg_T = one(T)
        R_b, Z_b, w_b, A_n, A_T = convert(T, 9.85), zero(T), convert(T, 0.08),
        one(T), convert(T, 20.0)
        l2_errs_m = T[]
        l2_errs_s = T[]
        for N_ref in (12, 24)
            mR_r, mZ_r = _make_toroidal_meshes(T, N_ref, N_ref; graded = false)
            m_r = ToroidalMHDPotential(mR_r, mZ_r, 2)
            u_r = blob_toroidal_mhd(m_r)
            fs_r = field_space(m_r)[:m]
            qR_r, qZ_r = SimpleSplines.quadratures(fs_r.quadrature)
            R_qr = collect(T, SimpleSplines.quadrature_nodes(qR_r))
            Z_qr = collect(T, SimpleSplines.quadrature_nodes(qZ_r))
            m_qr = fs_r.X0T * field_view(u_r, layout(m_r), :m) * fs_r.Y0
            s_qr = fs_r.X0T * field_view(u_r, layout(m_r), :sigma) * fs_r.Y0
            err_m_sq = zero(T)
            err_s_sq = zero(T)
            for j in eachindex(Z_qr), i in eachindex(R_qr)

                r_pt, z_pt = R_qr[i], Z_qr[j]
                g = exp(-((r_pt - R_b)^2 + (z_pt - Z_b)^2) / (convert(T, 2) * w_b^2))
                n_ex = n_bg_T + A_n * g
                T_ex = T_bg_T + A_T * g
                m_ex = n_ex * r_pt^2
                s_ex = n_ex * T_ex * r_pt^(convert(T, 2) * gamma_T)
                w_ij = fs_r.W_weighted[i, j]
                err_m_sq += w_ij * (m_qr[i, j] - m_ex)^2
                err_s_sq += w_ij * (s_qr[i, j] - s_ex)^2
            end
            push!(l2_errs_m, sqrt(err_m_sq))
            push!(l2_errs_s, sqrt(err_s_sq))
            if N_ref == 24
                b_free = SimpleSplines.basis(fs_r)
                m_sp = SimpleSplines.Spline(b_free, Matrix(field_view(u_r, layout(m_r), :m)))
                s_sp = SimpleSplines.Spline(
                    b_free, Matrix(field_view(u_r, layout(m_r), :sigma)))
                for (R_pt, Z_pt) in ((convert(T, 9.85), zero(T)),
                    (convert(T, 9.93), convert(T, 0.04)),
                    (convert(T, 10.3), convert(T, -0.3)))
                    g = exp(-((R_pt - R_b)^2 + (Z_pt - Z_b)^2) / (convert(T, 2) * w_b^2))
                    n_ex = n_bg_T + A_n * g
                    T_ex = T_bg_T + A_T * g
                    m_ex = n_ex * R_pt^2
                    s_ex = n_ex * T_ex * R_pt^(convert(T, 2) * gamma_T)
                    @test abs(m_sp((R_pt, Z_pt)) - m_ex) / abs(m_ex) <= convert(T, 5e-3)
                    @test abs(s_sp((R_pt, Z_pt)) - s_ex) / abs(s_ex) <= convert(T, 5e-3)
                end
            end
        end
        @test l2_errs_m[2] < l2_errs_m[1] / convert(T, 4)
        @test l2_errs_s[2] < l2_errs_s[1] / convert(T, 4)

        # Starting from rest (phi0 = 0) generates nonzero interchange-driven kinetic energy
        # while conserving total energy
        u = copy(u0)
        pc = ToroidalMHDPreconditioner(m)
        ls = GeometricSolvers.GMRES(; maxiter = 100, restart = 50, flexible = true,
            preconditioner = pc, forcing = GeometricSolvers.EisenstatWalkerChoice2())
        abstol = T === Float64 ? 1e-13 : 2.0f-6
        bound = T === Float64 ? 1e-11 : 5.0f-4
        c = init_integrator(m, DiscreteGradient(), u, convert(T, 0.005);
            linsolve = ls, f_abstol = abstol)
        res = integrate!(u, c, 5)
        @test res.converged
        inv1 = invariants(m, u)
        @test inv1.kinetic_energy > zero(T)
        @test abs(inv1.energy - inv0.energy) / abs(inv0.energy) <= bound

        # Multi-blob constructor
        two_blobs = (
            (convert(T, 9.8), convert(T, -0.15),
                convert(T, 0.1), convert(T, 0.5), convert(T, 5.0)),
            (convert(T, 10.1), convert(T, 0.15),
                convert(T, 0.1), convert(T, 0.4), convert(T, 4.0))
        )
        u_multi = blob_toroidal_mhd(m; blobs = two_blobs, phi0 = convert(T, 0.01))
        @test verify_structure(m, u_multi).passed
        inv_multi = invariants(m, u_multi)
        @test inv_multi.min_density > zero(T)
        @test inv_multi.min_temperature > zero(T)
        @test inv_multi.kinetic_energy > zero(T)

        # Invalid blob parameters throw ArgumentError
        @test_throws r"^ArgumentError: blob_toroidal_mhd: blob width w must be a finite positive Real" blob_toroidal_mhd(
            m; blobs = ((convert(T, 9.85), zero(T), zero(T), one(T), one(T)),))
        @test_throws r"^ArgumentError: blob_toroidal_mhd: blob width w must be a finite positive Real" blob_toroidal_mhd(
            m; blobs = ((convert(T, 9.85), zero(T), convert(T, -0.05), one(T), one(T)),))
        @test_throws r"^ArgumentError: blob_toroidal_mhd: blob parameters must be finite Reals" blob_toroidal_mhd(
            m; blobs = ((T(NaN), zero(T), convert(T, 0.1), one(T), one(T)),))
        @test_throws r"^ArgumentError: blob_toroidal_mhd: density n\(R, Z\) must be strictly positive" blob_toroidal_mhd(
            m; blobs = ((
                convert(T, 9.85), zero(T), convert(T, 0.1), convert(T, -1.0), one(T)),))
        @test_throws r"^ArgumentError: blob_toroidal_mhd: temperature T\(R, Z\) must be strictly positive" blob_toroidal_mhd(
            m; blobs = ((
                convert(T, 9.85), zero(T), convert(T, 0.1), one(T), convert(T, -5.0)),))
        @test_throws r"^ArgumentError: blob_toroidal_mhd: phi0 must be a finite Real" blob_toroidal_mhd(
            m; phi0 = T(Inf))
        @test_throws r"^ArgumentError: blob_toroidal_mhd: each blob must be a 5-tuple" blob_toroidal_mhd(
            m; blobs = ((convert(T, 9.85), zero(T), convert(T, 0.1)),))
    end
end

@testset "ToroidalMHDClebsch construction, layout, and parameter guards" begin
    for T in (Float64, Float32)
        mR, mZ = _make_toroidal_meshes(T, 6, 5; graded = false)
        m1 = ToroidalMHDClebsch(mR, mZ, 2)
        @test m1 isa AbstractFieldModel
        @test eltype(m1) === T
        @test has_gauge(m1) === false
        @test dynamical_fields(m1) == (:m, :sigma, :alpha, :beta)
        @test algebraic_fields(m1) == (:phi,)
        @test state_length(m1) == length(layout(m1))
        @test Magnetohydrodynamics._is_cubic_residual(m1) === false

        # Convenience basis constructor with anisotropic degrees matches mesh constructor
        b_free = BSplineBasis(mR, 3, Free()) ⊗ BSplineBasis(mZ, 2, Free())
        m2 = ToroidalMHDClebsch(b_free; gamma = convert(T, 2.0), n_bg = convert(T, 0.2),
            T_bg = convert(T, 1.5))
        m2_ref = ToroidalMHDClebsch(mR, mZ, (3, 2); gamma = convert(T, 2.0),
            n_bg = convert(T, 0.2), T_bg = convert(T, 1.5))
        @test state_length(m2) == state_length(m2_ref)
        @test field_space(m2)[:m].lift ≈ field_space(m2_ref)[:m].lift rtol = 8 * eps(T)
        @test field_space(m2)[:sigma].lift ≈ field_space(m2_ref)[:sigma].lift rtol = 8 *
                                                                                     eps(T)
        @test field_space(m2)[:alpha].lift === nothing
        @test field_space(m2)[:beta].lift === nothing
        @test field_space(m2)[:phi].lift === nothing

        # Invalid domain (R_min <= 0)
        mR_zero = UniformMesh(6, zero(T) .. one(T))
        mR_neg = UniformMesh(6, convert(T, -1.0) .. one(T))
        @test_throws r"^ArgumentError: ToroidalMHDClebsch: mR must satisfy R_min > 0" ToroidalMHDClebsch(
            mR_zero, mZ, 2)
        @test_throws r"^ArgumentError: ToroidalMHDClebsch: mR must satisfy R_min > 0" ToroidalMHDClebsch(
            mR_neg, mZ, 2)

        # Invalid degree p
        for bad_p in (0, -1, true, (0, 2), (2, false))
            @test_throws r"^ArgumentError: ToroidalMHDClebsch: p must be a positive Integer" ToroidalMHDClebsch(
                mR, mZ, bad_p)
        end

        # Invalid gamma, n_bg, T_bg
        for bad_g in (one(T), convert(T, 0.5), zero(T), -one(T), T(NaN), T(Inf), true)
            @test_throws r"^ArgumentError: ToroidalMHDClebsch: gamma must be a finite Real > 1" ToroidalMHDClebsch(
                mR, mZ, 2; gamma = bad_g)
        end
        for bad_n in (zero(T), convert(T, -0.1), T(NaN), T(Inf), true)
            @test_throws r"^ArgumentError: ToroidalMHDClebsch: n_bg must be a finite positive Real" ToroidalMHDClebsch(
                mR, mZ, 2; n_bg = bad_n)
            @test_throws r"^ArgumentError: ToroidalMHDClebsch: T_bg must be a finite positive Real" ToroidalMHDClebsch(
                mR, mZ, 2; T_bg = bad_n)
        end

        # Invalid nq, rank-deficient quadrature, and bracket
        for bad_nq in (0, -2, true, (2, 0), (2, true), (2, 2, 2), 1.5)
            @test_throws r"^ArgumentError: ToroidalMHDClebsch: nq must be" ToroidalMHDClebsch(
                mR, mZ, 2; nq = bad_nq)
        end
        mR_2 = UniformMesh(2, convert(T, 9.5) .. convert(T, 10.5))
        mZ_2 = UniformMesh(2, convert(T, -0.5) .. convert(T, 0.5))
        @test_throws r"^ArgumentError: ToroidalMHDClebsch: quadrature order nq" ToroidalMHDClebsch(
            mR_2, mZ_2, 1; nq = 1)
        @test_throws r"^ArgumentError: ToroidalMHDClebsch: bracket must be :cyclic or :raw" ToroidalMHDClebsch(
            mR, mZ, 2; bracket = :bogus)

        # Background pressure n_bg * T_bg underflow rejected in Float32
        if T === Float32
            @test_throws r"^ArgumentError: ToroidalMHDClebsch: background pressure n_bg \* T_bg" ToroidalMHDClebsch(
                mR, mZ, 2; n_bg = 1.0f-25, T_bg = 1.0f-25)
        end

        # Non-Free basis rejected in basis constructor
        b_dir = BSplineBasis(mR, 2, Dirichlet()) ⊗ BSplineBasis(mZ, 2, Dirichlet())
        b_per = BSplineBasis(mR, 2, Periodic()) ⊗ BSplineBasis(mZ, 2, Periodic())
        b_mix = BSplineBasis(mR, 2, Free()) ⊗ BSplineBasis(mZ, 2, Dirichlet())
        @test_throws r"^ArgumentError: ToroidalMHDClebsch: b_free must have Free\(\) boundary conditions" ToroidalMHDClebsch(
            b_dir)
        @test_throws r"^ArgumentError: ToroidalMHDClebsch: b_free must have Free\(\) boundary conditions" ToroidalMHDClebsch(
            b_per)
        @test_throws r"^ArgumentError: ToroidalMHDClebsch: b_free must have Free\(\) boundary conditions" ToroidalMHDClebsch(
            b_mix)
    end
end

@testset "ToroidalMHDClebsch vector, aliasing, and precision guards" begin
    for T in (Float64, Float32)
        mR, mZ = _make_toroidal_meshes(T, 5, 4)
        m = ToroidalMHDClebsch(mR, mZ, 2)
        n = state_length(m)
        u = blob_toroidal_mhd(m; blobs = _smooth_blobs(T),
            alpha0 = convert(T, 1e-2), beta0 = convert(T, 1e-2))
        v = copy(u)
        out = similar(u)
        dt = convert(T, 0.05)

        # Length mismatches
        short = zeros(T, n - 1)
        @test_throws r"^DimensionMismatch: mass_apply!: out has length" mass_apply!(short, m, u)
        @test_throws r"^DimensionMismatch: residual!: u has length" residual!(out, m, short)
        @test_throws r"^DimensionMismatch: jvp!: v has length" jvp!(out, m, u, short)
        @test_throws r"^DimensionMismatch: dg_residual!: u_next has length" Magnetohydrodynamics.dg_residual!(
            out, m, u, short, dt)
        @test_throws r"^DimensionMismatch: dg_jvp!: v has length" Magnetohydrodynamics.dg_jvp!(
            out, m, u, u, short, dt)
        @test_throws r"^DimensionMismatch: project_constraints!: u has length" project_constraints!(
            short, m)
        @test_throws r"^DimensionMismatch: invariants: u has length" invariants(m, short)
        @test_throws r"^DimensionMismatch: momentum_map: u has length" momentum_map(m, short)

        # Offset vectors
        off = _ToroidalOffsetVec(copy(u))
        @test_throws r"^ArgumentError: mass_apply!: out must use 1-based indexing" mass_apply!(
            off, m, u)
        @test_throws r"^ArgumentError: residual!: u must use 1-based indexing" residual!(
            out, m, off)
        @test_throws r"^ArgumentError: jvp!: Jv must use 1-based indexing" jvp!(off, m, u, v)
        @test_throws r"^ArgumentError: dg_residual!: u_prev must use 1-based indexing" Magnetohydrodynamics.dg_residual!(
            out, m, off, u, dt)
        @test_throws r"^ArgumentError: dg_jvp!: u_next must use 1-based indexing" Magnetohydrodynamics.dg_jvp!(
            out, m, u, off, v, dt)
        @test_throws r"^ArgumentError: project_constraints!: u must use 1-based indexing" project_constraints!(
            off, m)
        @test_throws r"^ArgumentError: invariants: u must use 1-based indexing" invariants(m, off)
        @test_throws r"^ArgumentError: momentum_map: u must use 1-based indexing" momentum_map(
            m, off)

        # Aliasing output with input
        @test_throws r"^ArgumentError: mass_apply!: output aliases input" mass_apply!(u, m, u)
        @test_throws r"^ArgumentError: residual!: output aliases input" residual!(u, m, u)
        @test_throws r"^ArgumentError: jvp!: output aliases input" jvp!(u, m, u, v)
        @test_throws r"^ArgumentError: jvp!: output aliases input" jvp!(v, m, u, v)
        @test_throws r"^ArgumentError: dg_residual!: output aliases input" Magnetohydrodynamics.dg_residual!(
            u, m, u, v, dt)
        @test_throws r"^ArgumentError: dg_residual!: output aliases input" Magnetohydrodynamics.dg_residual!(
            v, m, u, v, dt)
        @test_throws r"^ArgumentError: dg_jvp!: output aliases input" Magnetohydrodynamics.dg_jvp!(
            u, m, u, v, copy(v), dt)
        @test_throws r"^ArgumentError: dg_jvp!: output aliases input" Magnetohydrodynamics.dg_jvp!(
            v, m, u, copy(v), v, dt)

        # Non-positive density rejected cleanly in project_constraints! without mutating u
        u_neg = copy(u)
        field_view(u_neg, layout(m), :m) .= convert(T, -1.0)
        u_neg_saved = copy(u_neg)
        @test_throws r"^ArgumentError: project_constraints!: density m must be finite and strictly positive" project_constraints!(
            u_neg, m)
        @test u_neg == u_neg_saved

        u_zero = copy(u)
        field_view(u_zero, layout(m), :m) .= zero(T)
        @test_throws r"^ArgumentError: project_constraints!: density m must be finite and strictly positive" project_constraints!(
            u_zero, m)

        u_corner = copy(u)
        field_view(u_corner, layout(m), :m)[1, 1] = convert(T, -10.0)
        @test_throws r"^ArgumentError: project_constraints!: density m must be finite and strictly positive" project_constraints!(
            u_corner, m)

        # Non-finite sigma, alpha, beta rejected before mutating u
        for fld in (:sigma, :alpha, :beta)
            u_nf = copy(u)
            field_view(u_nf, layout(m), fld)[1, 1] = T(NaN)
            u_nf_saved = copy(u_nf)
            @test_throws r"^ArgumentError: project_constraints!: .* contains non-finite entries" project_constraints!(
                u_nf, m)
            @test isequal(u_nf, u_nf_saved)
        end

        # Starting from rest (alpha = beta = 0) produces exact phi == 0 even from nonzero phi guess
        u_rest = blob_toroidal_mhd(m; blobs = _smooth_blobs(T))
        field_view(u_rest, layout(m), :phi) .= one(T)
        @test project_constraints!(u_rest, m) === u_rest
        @test all(iszero, field_view(u_rest, layout(m), :phi))

        # Narrowing / incompatible element types
        @test_throws r"^ArgumentError: project_constraints!: state element type" project_constraints!(
            zeros(T === Float64 ? Float32 : Float64, n), m)
        if T === Float32
            @test_throws r"^ArgumentError: residual!: output element type Float32 cannot hold" residual!(
                zeros(Float32, n), m, Float64.(u))
            @test_throws r"^ArgumentError: residual!: output element type Float32 cannot hold" residual!(
                zeros(Float32, n), m, fill(Int64(10^9), n))
            @test_throws r"^ArgumentError: invariants: u element type Float64 cannot be represented" invariants(
                m, Float64.(u))
            @test_throws r"^ArgumentError: invariants: u element type Int64 cannot be represented" invariants(
                m, fill(Int64(10^9), n))
            @test_throws r"^ArgumentError: momentum_map: u element type Float64 cannot be represented" momentum_map(
                m, Float64.(u))
            @test_throws r"^ArgumentError: momentum_map: u element type Int64 cannot be represented" momentum_map(
                m, fill(Int64(10^9), n))

            # Non-Float32-representable Int32 inputs into Float64 output must compute in Float64
            u_i32 = Int32[Int32(10^9 + (i % 7)) for i in 1:n]
            v_i32 = Int32[Int32(10^8 + i) for i in 1:n]
            r_i32 = zeros(Float64, n)
            r_f64 = zeros(Float64, n)
            residual!(r_i32, m, u_i32)
            residual!(r_f64, m, Float64.(u_i32))
            @test norm(r_i32 .- r_f64) <= 16 * eps(Float64) * max(norm(r_f64), 1.0)

            jv_i32 = zeros(Float64, n)
            jv_f64 = zeros(Float64, n)
            jvp!(jv_i32, m, u_i32, v_i32)
            jvp!(jv_f64, m, Float64.(u_i32), Float64.(v_i32))
            @test norm(jv_i32 .- jv_f64) <= 16 * eps(Float64) * max(norm(jv_f64), 1.0)
        else
            @test_throws r"^ArgumentError: residual!: output element type Float32 cannot hold" residual!(
                zeros(Float32, n), m, u)
        end
        @test_throws r"^ArgumentError: residual!: u element type" residual!(
            out, m, fill(true, n))
        @test_throws r"^ArgumentError: momentum_map: u element type" momentum_map(
            m, fill(true, n))

        # Subnormal and floatmin(T) alpha/beta in project_constraints! must not overflow inv(b_max)
        for ab_tiny in (floatmin(T), floatmin(T) / convert(T, 1e4))
            for phi_init in (zero(T), one(T))
                u_tiny = blob_toroidal_mhd(m; blobs = _smooth_blobs(T))
                rng_t = MersenneTwister(19)
                field_view(u_tiny, layout(m), :alpha) .= ab_tiny .*
                                                         randn(rng_t, T,
                    size(field_space(m)[:alpha])...)
                field_view(u_tiny, layout(m), :beta) .= ab_tiny .*
                                                        randn(rng_t, T,
                    size(field_space(m)[:beta])...)
                fill!(field_view(u_tiny, layout(m), :phi), phi_init)
                @test project_constraints!(u_tiny, m) === u_tiny
                @test all(isfinite, u_tiny)
            end
        end

        # Overflowing RHS in project_constraints! must throw at the RHS finiteness check
        u_huge = blob_toroidal_mhd(m; blobs = _smooth_blobs(T))
        rng_h = MersenneTwister(23)
        field_view(u_huge, layout(m), :alpha) .= (floatmax(T) / convert(T, 4)) .*
                                                 (rand(rng_h, T,
            size(field_space(m)[:alpha])...) .- convert(T, 0.5))
        @test_throws r"^ArgumentError: project_constraints!: elliptic right-hand side is non-finite" project_constraints!(
            u_huge, m)
    end
end

@testset "ToroidalMHDClebsch analytic jvp! and dg_jvp! vs ForwardDiff" begin
    for T in (Float64, Float32)
        for graded in (false, true)
            for p in 1:4
                mR, mZ = _make_toroidal_meshes(T, 5, 4; graded = graded)
                m = ToroidalMHDClebsch(mR, mZ, p; gamma = convert(T, 1.8),
                    n_bg = convert(T, 0.15), T_bg = convert(T, 1.3))
                n = state_length(m)
                rng = MersenneTwister(2000 * p + (graded ? 10 : 0) +
                                      (T === Float64 ? 1 : 2))
                u = blob_toroidal_mhd(m; blobs = _smooth_blobs(T),
                    alpha0 = convert(T, 0.05), beta0 = convert(T, 0.03))
                u_prev = copy(u) .+ convert(T, 0.02) .* randn(rng, T, n)
                u_next = copy(u) .+ convert(T, 0.03) .* randn(rng, T, n)
                dt = convert(T, 0.13)

                Jv = similar(u)
                Jv_dg = similar(u)
                for _ in 1:2
                    v = randn(rng, T, n)
                    @test jvp!(Jv, m, u, v) === Jv
                    Jv_ad = _forwarddiff_residual_jvp(m, u, v)
                    @test eltype(Jv) === T
                    @test norm(Jv .- Jv_ad) <= 8 * eps(T) * max(norm(Jv_ad), one(T))

                    @test Magnetohydrodynamics.dg_jvp!(Jv_dg, m, u_prev, u_next, v, dt) ===
                          Jv_dg
                    Jv_dg_ad = _forwarddiff_dg_jvp(m, u_prev, u_next, v, dt)
                    @test eltype(Jv_dg) === T
                    @test norm(Jv_dg .- Jv_dg_ad) <=
                          8 * eps(T) * max(norm(Jv_dg_ad), one(T))
                end
            end
        end
    end
end

@testset "ToroidalMHDClebsch hot-path 0-byte allocations" begin
    # Skipped where a run forces --check-bounds=yes.
    if Base.JLOptions().check_bounds != 1
        @test min_allocated(collect, ones(Float64, 4)) > 0
        for T in (Float64, Float32)
            for graded in (false, true)
                mR, mZ = _make_toroidal_meshes(T, 6, 5; graded = graded)
                m = ToroidalMHDClebsch(mR, mZ, 2)
                n = state_length(m)
                u = blob_toroidal_mhd(m; blobs = _smooth_blobs(T),
                    alpha0 = convert(T, 0.02), beta0 = convert(T, 0.01))
                u2 = copy(u)
                v = randn(MersenneTwister(43), T, n)
                out = similar(u)
                dt = convert(T, 0.05)

                @test min_allocated(mass_apply!, out, m, u) == 0
                @test min_allocated(residual!, out, m, u) == 0
                @test min_allocated(jvp!, out, m, u, v) == 0
                @test min_allocated(
                    Magnetohydrodynamics.dg_residual!, out, m, u, u2, dt) == 0
                @test min_allocated(
                    Magnetohydrodynamics.dg_jvp!, out, m, u, u2, v, dt) == 0
                @test min_allocated(project_constraints!, u2, m) == 0
                @test min_allocated(invariants, m, u) == 0
            end
        end
    end
end

@testset "ToroidalMHDClebsch verify_structure, invariants, momentum_map, and blob_toroidal_mhd" begin
    for T in (Float64, Float32)
        for graded in (false, true)
            mR, mZ = _make_toroidal_meshes(T, 6, 5; graded = graded)
            m = ToroidalMHDClebsch(mR, mZ, 2; gamma = convert(T, 5) / convert(T, 3))

            # From rest (alpha0 = beta0 = 0): exact alpha = beta = phi = 0 and momentum_map == 0
            u_rest = blob_toroidal_mhd(m; blobs = _smooth_blobs(T))
            @test eltype(u_rest) === T
            @test all(iszero, field_view(u_rest, layout(m), :alpha))
            @test all(iszero, field_view(u_rest, layout(m), :beta))
            @test all(iszero, field_view(u_rest, layout(m), :phi))
            w_rest = momentum_map(m, u_rest)
            @test eltype(w_rest) === T
            @test size(w_rest) == size(field_space(m)[:phi])
            @test all(iszero, w_rest)
            @test verify_structure(m, u_rest).passed

            # Nonzero alpha0 and beta0 exercises all terms including +k in r_alpha and -V in r_beta
            u_flow = blob_toroidal_mhd(m; blobs = _smooth_blobs(T),
                alpha0 = convert(T, 0.05), beta0 = convert(T, 0.03))
            inv_flow = invariants(m, u_flow)
            @test inv_flow.kinetic_energy > zero(T)
            @test inv_flow.min_density > zero(T)
            @test inv_flow.min_temperature > zero(T)
            w_flow = momentum_map(m, u_flow)
            @test eltype(w_flow) === T
            @test norm(w_flow) > zero(T)
            # Check M_dir_mu * momentum_map(m, u) == S_m * phi on projected state
            Sphi = similar(w_flow)
            Magnetohydrodynamics._apply_S_m!(
                Sphi, m, field_view(u_flow, layout(m), :m),
                field_view(u_flow, layout(m), :phi), m.work; add = false)
            Mw = m.M_R_dir_mu * w_flow * m.M_Z_dir_T
            @test norm(Sphi .- Mw) <=
                  (T === Float64 ? 1e-11 : 1.0f-4) * max(norm(Mw), one(T))

            vs = verify_structure(m, u_flow)
            @test vs.passed
            for key in (:energy, :mass, :sigma_integral, :m_l2, :sigma_l2, :m_sigma_cross)
                @test haskey(vs.invariant_errors, key)
            end

            # Must fail on broken elliptic constraint
            u_bad = copy(u_flow)
            field_view(u_bad, layout(m), :phi) .+= convert(T, 0.1)
            vs_bad = verify_structure(m, u_bad)
            @test !vs_bad.passed
            @test vs_bad.elliptic_error > convert(T, 1e-2)

            # Must fail on corrupted JVP
            vs_jvp = verify_structure(_CorruptJVPModel(m), u_flow)
            @test !vs_jvp.passed
            @test vs_jvp.jvp_error > convert(T, 1e-2)

            # Must fail on RawBracket
            m_raw = ToroidalMHDClebsch(mR, mZ, 2; bracket = :raw)
            vs_raw = verify_structure(m_raw, u_flow)
            @test !vs_raw.passed
            @test vs_raw.bracket_error > convert(T, 1e-2)
        end

        # All 14 invariants fields numerically against quadrature reference, including negative-field
        # un-clamped minima
        for gamma_val in (convert(T, 5) / convert(T, 3), convert(T, 2))
            mR_i, mZ_i = _make_toroidal_meshes(T, 6, 5; graded = true)
            m_i = ToroidalMHDClebsch(mR_i, mZ_i, 2; gamma = gamma_val,
                n_bg = convert(T, 0.2), T_bg = convert(T, 1.5))
            u_i = blob_toroidal_mhd(m_i; blobs = _smooth_blobs(T),
                alpha0 = convert(T, 0.04), beta0 = convert(T, 0.02))
            inv_i = invariants(m_i, u_i)
            for v in values(inv_i)
                @test typeof(v) === T
            end

            fs_i = field_space(m_i)[:m]
            lay_i = layout(m_i)
            qR_i, _ = SimpleSplines.quadratures(fs_i.quadrature)
            R_q = collect(T, SimpleSplines.quadrature_nodes(qR_i))
            W_w = fs_i.W_weighted
            m_q = fs_i.X0T * field_view(u_i, lay_i, :m) * fs_i.Y0
            s_q = fs_i.X0T * field_view(u_i, lay_i, :sigma) * fs_i.Y0
            m_bg_q = fs_i.X0T * fs_i.lift * fs_i.Y0
            s_bg_q = fs_i.X0T * field_space(m_i)[:sigma].lift * fs_i.Y0
            V_q = [r^(convert(T, 2) - convert(T, 2) * gamma_val) / (gamma_val - one(T))
                   for r in R_q]

            U_ref = convert(T, sum(W_w[i, j] * s_q[i, j] * V_q[i]
            for i in axes(W_w, 1), j in axes(W_w, 2)))
            ex_m_ref = convert(T,
                sum(W_w[i, j] * (m_q[i, j] - m_bg_q[i, j])
                for i in axes(W_w, 1), j in axes(W_w, 2)))
            ex_e_ref = convert(T,
                inv_i.kinetic_energy +
                sum(W_w[i, j] * (s_q[i, j] - s_bg_q[i, j]) * V_q[i]
                for i in axes(W_w, 1), j in axes(W_w, 2)))
            min_n_ref = minimum(m_q[i, j] / (R_q[i]^2)
            for i in axes(m_q, 1), j in axes(m_q, 2))
            min_T_ref = minimum((s_q[i, j] / m_q[i, j]) *
                                (R_q[i]^(convert(T, 2) - convert(T, 2) * gamma_val))
            for i in axes(m_q, 1), j in axes(m_q, 2))

            @test isapprox(inv_i.internal_energy, U_ref; rtol = 64 * eps(T))
            @test isapprox(inv_i.energy, inv_i.kinetic_energy + inv_i.internal_energy;
                rtol = 64 * eps(T))
            @test isapprox(inv_i.excess_mass, ex_m_ref; rtol = 64 * eps(T))
            @test isapprox(inv_i.excess_energy, ex_e_ref; rtol = 64 * eps(T))
            @test isapprox(inv_i.min_m, minimum(m_q); rtol = 64 * eps(T))
            @test isapprox(inv_i.min_sigma, minimum(s_q); rtol = 64 * eps(T))
            @test isapprox(inv_i.min_density, min_n_ref; rtol = 64 * eps(T))
            @test isapprox(inv_i.min_temperature, min_T_ref; rtol = 64 * eps(T))

            u_neg = copy(u_i)
            field_view(u_neg, lay_i, :m)[1, 1] = convert(T, -50.0)
            field_view(u_neg, lay_i, :sigma)[1, 1] = convert(T, -5.0e4)
            inv_neg = invariants(m_i, u_neg)
            @test inv_neg.min_m < zero(T)
            @test inv_neg.min_sigma < zero(T)
            @test inv_neg.min_density < zero(T)
            @test inv_neg.min_temperature < zero(T)
        end

        # Starting from rest (alpha0 = beta0 = 0) generates interchange-driven kinetic energy
        # via {sigma, beta} coupling in r_phi / project_constraints!
        mR_e, mZ_e = _make_toroidal_meshes(T, 10, 10; graded = false)
        m_e = ToroidalMHDClebsch(mR_e, mZ_e, 2)
        u0_e = blob_toroidal_mhd(m_e)
        inv0_e = invariants(m_e, u0_e)
        @test inv0_e.kinetic_energy == zero(T)
        u_e = copy(u0_e)
        pc_e = ToroidalMHDPreconditioner(m_e)
        ls_e = GeometricSolvers.GMRES(; maxiter = 100, restart = 50, flexible = true,
            preconditioner = pc_e, forcing = GeometricSolvers.EisenstatWalkerChoice2())
        abstol = T === Float64 ? 1e-13 : 2.0f-6
        bound = T === Float64 ? 1e-11 : 5.0f-4
        c_e = init_integrator(m_e, DiscreteGradient(), u_e, convert(T, 0.005);
            linsolve = ls_e, f_abstol = abstol)
        @test integrate!(u_e, c_e, 5).converged
        inv1_e = invariants(m_e, u_e)
        @test inv1_e.kinetic_energy > zero(T)
        @test abs(inv1_e.energy - inv0_e.energy) / abs(inv0_e.energy) <= bound

        # Multi-blob and parameter guards for alpha0, beta0, blobs
        two_blobs = (
            (convert(T, 9.8), convert(T, -0.15),
                convert(T, 0.1), convert(T, 0.5), convert(T, 5.0)),
            (convert(T, 10.1), convert(T, 0.15),
                convert(T, 0.1), convert(T, 0.4), convert(T, 4.0))
        )
        u_multi = blob_toroidal_mhd(m_e; blobs = two_blobs,
            alpha0 = convert(T, 0.01), beta0 = convert(T, 0.01))
        @test verify_structure(m_e, u_multi).passed
        @test invariants(m_e, u_multi).kinetic_energy > zero(T)

        for bad_ab in (T(NaN), T(Inf), -T(Inf), true)
            @test_throws r"^ArgumentError: blob_toroidal_mhd: alpha0 must be a finite Real" blob_toroidal_mhd(
                m_e; alpha0 = bad_ab)
            @test_throws r"^ArgumentError: blob_toroidal_mhd: beta0 must be a finite Real" blob_toroidal_mhd(
                m_e; beta0 = bad_ab)
        end
        @test_throws r"^ArgumentError: blob_toroidal_mhd: blob width w must be a finite positive Real" blob_toroidal_mhd(
            m_e; blobs = ((convert(T, 9.85), zero(T), zero(T), one(T), one(T)),))
    end

    # Multi-scale gamma = 1 + 1e-6 passes verify_structure
    mR_g, mZ_g = _make_toroidal_meshes(Float64, 5, 5; graded = false)
    m_gam = ToroidalMHDClebsch(mR_g, mZ_g, 2; gamma = 1.0 + 1e-6)
    u_gam = blob_toroidal_mhd(m_gam; blobs = _smooth_blobs(Float64), alpha0 = 0.02, beta0 = 0.01)
    @test verify_structure(m_gam, u_gam).passed
end

@testset "ToroidalMHDClebsch symplectic ImplicitMidpoint, GaussLegendreRK(s), and canonical 2-form" begin
    # 1. Symplectic ImplicitMidpoint and GaussLegendreRK(1, 2, 3): Casimir conservation in Float64 & Float32
    for T in (Float64, Float32)
        abstol = T === Float64 ? 1e-13 : 2.0f-6
        bound = T === Float64 ? 1e-11 : 5.0f-4
        dt = convert(T, 0.01)
        for graded in (false, true)
            mR, mZ = _make_toroidal_meshes(T, 5, 5; graded = graded)
            m = ToroidalMHDClebsch(mR, mZ, 2)
            u0 = blob_toroidal_mhd(m; blobs = _smooth_blobs(T),
                alpha0 = convert(T, 0.03), beta0 = convert(T, 0.02))

            for method in (ImplicitMidpoint(), GaussLegendreRK(1),
                GaussLegendreRK(2), GaussLegendreRK(3))
                m_use = if method isa ImplicitMidpoint || method isa GaussLegendreRK{1}
                    m
                else
                    mR_rk, mZ_rk = _make_toroidal_meshes(T, 4, 4; graded = graded)
                    ToroidalMHDClebsch(mR_rk, mZ_rk, 1)
                end
                u_init = if m_use === m
                    u0
                else
                    blob_toroidal_mhd(m_use; blobs = _smooth_blobs(T),
                        alpha0 = convert(T, 0.03), beta0 = convert(T, 0.02))
                end
                inv_init = invariants(m_use, u_init)
                u = copy(u_init)
                ls = if method isa ImplicitMidpoint || method isa GaussLegendreRK{1}
                    GeometricSolvers.GMRES(; maxiter = 100, restart = 50, flexible = true,
                        preconditioner = ToroidalMHDPreconditioner(m_use),
                        forcing = GeometricSolvers.EisenstatWalkerChoice2())
                else
                    T === Float64 ? GeometricSolvers.UMFPACKFactorization() :
                    GeometricSolvers.LUFactorization()
                end
                c = init_integrator(m_use, method, u, dt; linsolve = ls, f_abstol = abstol)
                res = integrate!(u, c, 5)
                @test res.converged
                @test norm(u .- u_init) > zero(T)
                inv1 = invariants(m_use, u)
                for key in (:mass, :sigma_integral, :m_l2, :sigma_l2, :m_sigma_cross)
                    v0 = getfield(inv_init, key)
                    v1 = getfield(inv1, key)
                    @test abs(v1 - v0) / max(abs(v0), one(T)) <= bound
                end
            end
        end
    end

    # 2. Classical temporal convergence order 2s ± 0.15 and bounded O(dt^(2s)) energy hierarchy
    mR, mZ = _make_toroidal_meshes(Float64, 4, 4; graded = false)
    m64 = ToroidalMHDClebsch(mR, mZ, 1)
    u0_64 = blob_toroidal_mhd(m64; blobs = _smooth_blobs(Float64), alpha0 = 0.01, beta0 = 0.005)
    inv0_64 = invariants(m64, u0_64)
    T_end = 0.08

    # Fine reference via GaussLegendreRK(3)
    u_ref = copy(u0_64)
    c_ref = init_integrator(m64, GaussLegendreRK(3), u_ref, T_end / 16;
        linsolve = GeometricSolvers.UMFPACKFactorization(), f_abstol = 1e-14)
    @test integrate!(u_ref, c_ref, 16).converged

    energy_osc = Float64[]
    for (method, expected_order, step_counts) in (
        (ImplicitMidpoint(), 2.0, (4, 8, 16)),
        (GaussLegendreRK(1), 2.0, (4, 8, 16)),
        (GaussLegendreRK(2), 4.0, (2, 4, 8)),
        (GaussLegendreRK(3), 6.0, (1, 2, 4))
    )
        errs = Float64[]
        for ns in step_counts
            u = copy(u0_64)
            c = init_integrator(m64, method, u, T_end / ns;
                linsolve = GeometricSolvers.UMFPACKFactorization(), f_abstol = 1e-14)
            @test integrate!(u, c, ns).converged
            push!(errs, norm(u .- u_ref) / norm(u_ref))
        end
        @test abs(log2(errs[1] / errs[2]) - expected_order) <= 0.15
        @test abs(log2(errs[2] / errs[3]) - expected_order) <= 0.15

        # Measure energy oscillation at equal dt = 0.02 over 6 steps
        if method isa GaussLegendreRK
            u_e = copy(u0_64)
            c_e = init_integrator(m64, method, u_e, 0.02;
                linsolve = GeometricSolvers.UMFPACKFactorization(), f_abstol = 1e-14)
            max_e = 0.0
            for _ in 1:6
                @test step!(u_e, c_e).code == GeometricSolvers.SUCCESS
                invi = invariants(m64, u_e)
                max_e = max(max_e, abs(invi.energy - inv0_64.energy) / abs(inv0_64.energy))
            end
            push!(energy_osc, max_e)
        end
    end
    @test energy_osc[2] < energy_osc[1]
    @test energy_osc[3] < energy_osc[2]

    # Float32 ImplicitMidpoint temporal order 2.0 ± 0.15
    mR32, mZ32 = _make_toroidal_meshes(Float32, 4, 4; graded = false)
    m32 = ToroidalMHDClebsch(mR32, mZ32, 1)
    u0_32 = blob_toroidal_mhd(m32; blobs = _smooth_blobs(Float32),
        alpha0 = 0.01f0, beta0 = 0.005f0)
    T_end32 = 0.12f0
    u_ref32 = copy(u0_32)
    ls_ref32 = GeometricSolvers.GMRES(; maxiter = 100, restart = 50, flexible = true,
        preconditioner = ToroidalMHDPreconditioner(m32),
        forcing = GeometricSolvers.EisenstatWalkerChoice2())
    c_ref32 = init_integrator(m32, ImplicitMidpoint(), u_ref32, T_end32 / 32;
        linsolve = ls_ref32, f_abstol = 1.0f-6)
    @test integrate!(u_ref32, c_ref32, 32).converged
    errs32 = Float32[]
    for ns in (2, 4, 8)
        u = copy(u0_32)
        ls = GeometricSolvers.GMRES(; maxiter = 100, restart = 50, flexible = true,
            preconditioner = ToroidalMHDPreconditioner(m32),
            forcing = GeometricSolvers.EisenstatWalkerChoice2())
        c = init_integrator(m32, ImplicitMidpoint(), u, T_end32 / ns;
            linsolve = ls, f_abstol = 1.0f-6)
        @test integrate!(u, c, ns).converged
        push!(errs32, norm(u .- u_ref32) / norm(u_ref32))
    end
    @test abs(log2(errs32[1] / errs32[2]) - 2.0f0) <= 0.15f0
    @test abs(log2(errs32[2] / errs32[3]) - 2.0f0) <= 0.15f0

    # 3. Discrete canonical symplectic 2-form preservation Omega(du1, du2) under ImplicitMidpoint()
    let
        lay = layout(m64)
        n = state_length(m64)
        M_R = m64.M_R_free_mu
        M_ZT = m64.M_Z_free_T
        function canonical_2form(v1::Vector{Float64}, v2::Vector{Float64})
            dm1 = field_view(v1, lay, :m)
            ds1 = field_view(v1, lay, :sigma)
            da1 = field_view(v1, lay, :alpha)
            db1 = field_view(v1, lay, :beta)
            dm2 = field_view(v2, lay, :m)
            ds2 = field_view(v2, lay, :sigma)
            da2 = field_view(v2, lay, :alpha)
            db2 = field_view(v2, lay, :beta)
            return dot(dm1, M_R * da2 * M_ZT) - dot(dm2, M_R * da1 * M_ZT) +
                   dot(ds1, M_R * db2 * M_ZT) - dot(ds2, M_R * db1 * M_ZT)
        end

        phi_idx = (length(lay) - prod(size(field_space(m64)[:phi])) + 1):n
        dyn_idx = 1:(phi_idx[1] - 1)
        rng = MersenneTwister(909)
        v1_0 = zeros(Float64, n)
        v2_0 = zeros(Float64, n)
        v1_0[dyn_idx] .= randn(rng, Float64, length(dyn_idx))
        v2_0[dyn_idx] .= randn(rng, Float64, length(dyn_idx))
        omega0 = canonical_2form(v1_0, v2_0)
        @test abs(omega0) > 1e-2

        # Assemble mass matrix once and propagate tangent vectors through the exact
        # ImplicitMidpoint() reduced symplectic map over 5 steps
        M_mat = Matrix{Float64}(undef, n, n)
        e_k = zeros(Float64, n)
        col = Vector{Float64}(undef, n)
        for k in 1:n
            e_k[k] = 1.0
            mass_apply!(col, m64, e_k)
            e_k[k] = 0.0
            M_mat[:, k] .= col
        end
        M_dd = M_mat[dyn_idx, dyn_idx]

        dt_s = 0.02
        u_cur = copy(u0_64)
        v1 = copy(v1_0)
        v2 = copy(v2_0)
        c_s = init_integrator(m64, ImplicitMidpoint(), u_cur, dt_s;
            linsolve = GeometricSolvers.UMFPACKFactorization(), f_abstol = 1e-14)
        Jm = Matrix{Float64}(undef, n, n)
        for _ in 1:5
            @test step!(u_cur, c_s).code == GeometricSolvers.SUCCESS
            u_mid = copy(c_s.params.u_mid)
            project_constraints!(u_mid, m64)
            for k in 1:n
                e_k[k] = 1.0
                jvp!(col, m64, u_mid, e_k)
                e_k[k] = 0.0
                Jm[:, k] .= col
            end
            J_red = Jm[dyn_idx, dyn_idx] .-
                    Jm[dyn_idx, phi_idx] * (Jm[phi_idx, phi_idx] \ Jm[phi_idx, dyn_idx])
            F_dd = lu(M_dd .- 0.5 * dt_s .* J_red)
            R_dd = M_dd .+ 0.5 * dt_s .* J_red
            v1[dyn_idx] .= F_dd \ (R_dd * v1[dyn_idx])
            v2[dyn_idx] .= F_dd \ (R_dd * v2[dyn_idx])
        end
        omega1 = canonical_2form(v1, v2)
        @test abs(omega1 - omega0) / abs(omega0) <= 1e-10
    end
end

@testset "ToroidalMHDClebsch DiscreteGradient 15-step conservation, order, and RawBracket control" begin
    # 15-step exact energy & Casimir conservation across p in 1:4, uniform & graded, Float64 & Float32
    for T in (Float64, Float32)
        abstol = T === Float64 ? 1e-13 : 2.0f-6
        bound = T === Float64 ? 1e-11 : 5.0f-4
        dt = convert(T, 0.01)
        for graded in (false, true)
            for p in 1:4
                N = p == 1 ? 5 : 4
                mR_d, mZ_d = _make_toroidal_meshes(T, N, N; graded = graded)
                m = ToroidalMHDClebsch(mR_d, mZ_d, p)
                u0 = blob_toroidal_mhd(m; blobs = _smooth_blobs(T),
                    alpha0 = convert(T, 0.02), beta0 = convert(T, 0.01))
                inv0 = invariants(m, u0)

                u = copy(u0)
                pc = ToroidalMHDPreconditioner(m)
                ls = GeometricSolvers.GMRES(; maxiter = 100, restart = 50, flexible = true,
                    preconditioner = pc, forcing = GeometricSolvers.EisenstatWalkerChoice2())
                c = init_integrator(m, DiscreteGradient(), u, dt;
                    linsolve = ls, f_abstol = abstol)
                res = integrate!(u, c, 15)
                @test res.converged
                @test res.steps == 15
                @test norm(u .- u0) > zero(T)

                inv1 = invariants(m, u)
                for key in (:energy, :mass, :sigma_integral, :m_l2, :sigma_l2, :m_sigma_cross)
                    v0 = getfield(inv0, key)
                    v1 = getfield(inv1, key)
                    @test abs(v1 - v0) / max(abs(v0), one(T)) <= bound
                end
            end
        end

        # RawBracket control at nq = 2 over 50 steps at dt = 0.01
        mR_r, mZ_r = _make_toroidal_meshes(T, 6, 6; graded = false)
        m_cyc_q = ToroidalMHDClebsch(mR_r, mZ_r, 2; nq = 2, bracket = :cyclic)
        m_raw_q = ToroidalMHDClebsch(mR_r, mZ_r, 2; nq = 2, bracket = :raw)
        u0_q = blob_toroidal_mhd(m_cyc_q; blobs = _smooth_blobs(T),
            alpha0 = convert(T, 0.04), beta0 = convert(T, 0.02))
        inv0_q = invariants(m_cyc_q, u0_q)
        dt_q = convert(T, 0.01)

        u_cq = copy(u0_q)
        c_cq = init_integrator(m_cyc_q, DiscreteGradient(), u_cq, dt_q;
            linsolve = GeometricSolvers.GMRES(;
                maxiter = 100, restart = 50, flexible = true,
                preconditioner = ToroidalMHDPreconditioner(m_cyc_q),
                forcing = GeometricSolvers.EisenstatWalkerChoice2()),
            f_abstol = abstol)
        @test integrate!(u_cq, c_cq, 50).converged
        inv_cq = invariants(m_cyc_q, u_cq)
        max_cq_drift = maximum(
            abs(getfield(inv_cq, k) - getfield(inv0_q, k)) /
            max(abs(getfield(inv0_q, k)), one(T))
        for k in (:energy, :mass, :sigma_integral, :m_l2, :sigma_l2, :m_sigma_cross)
        )
        @test max_cq_drift <= bound

        u_raw = copy(u0_q)
        c_raw = init_integrator(m_raw_q, DiscreteGradient(), u_raw, dt_q;
            linsolve = GeometricSolvers.GMRES(;
                maxiter = 100, restart = 50, flexible = true,
                preconditioner = ToroidalMHDPreconditioner(m_raw_q),
                forcing = GeometricSolvers.EisenstatWalkerChoice2()),
            f_abstol = abstol)
        @test integrate!(u_raw, c_raw, 50).converged
        inv_raw = invariants(m_raw_q, u_raw)
        max_raw_drift = maximum(
            abs(getfield(inv_raw, k) - getfield(inv0_q, k)) /
            max(abs(getfield(inv0_q, k)), one(T))
        for k in (:energy, :mass, :sigma_integral, :m_l2, :sigma_l2, :m_sigma_cross)
        )
        if T === Float64
            @test max_raw_drift > 1e3 * bound
        else
            @test max_raw_drift > convert(T, 20) * bound
            @test max_raw_drift > convert(T, 1e3) * max(max_cq_drift, eps(T))
        end
    end

    # DiscreteGradient temporal order 2.0 ± 0.15 on ToroidalMHDClebsch
    let
        mR_o, mZ_o = _make_toroidal_meshes(Float64, 4, 4; graded = false)
        m_o = ToroidalMHDClebsch(mR_o, mZ_o, 1)
        u0_o = blob_toroidal_mhd(m_o; blobs = _smooth_blobs(Float64), alpha0 = 0.01, beta0 = 0.005)
        T_end_o = 0.08
        u_ref_dg = copy(u0_o)
        c_ref_dg = init_integrator(m_o, DiscreteGradient(), u_ref_dg, T_end_o / 64;
            linsolve = GeometricSolvers.UMFPACKFactorization(), f_abstol = 1e-14)
        @test integrate!(u_ref_dg, c_ref_dg, 64).converged
        errs_dg = Float64[]
        for ns in (4, 8, 16)
            u = copy(u0_o)
            c = init_integrator(m_o, DiscreteGradient(), u, T_end_o / ns;
                linsolve = GeometricSolvers.UMFPACKFactorization(), f_abstol = 1e-14)
            @test integrate!(u, c, ns).converged
            push!(errs_dg, norm(u .- u_ref_dg) / norm(u_ref_dg))
        end
        @test abs(log2(errs_dg[1] / errs_dg[2]) - 2.0) <= 0.15
        @test abs(log2(errs_dg[2] / errs_dg[3]) - 2.0) <= 0.15
    end
end

@testset "ToroidalMHDClebsch momentum_map and O(h^(p+1)) equivalence with ToroidalMHDPotential" begin
    # Starting from rest (alpha = beta = phi = 0) with a compactly supported interior blob
    # (vanishing to < 1e-8 on the walls so exact vorticity respects the Dirichlet space V^0_0),
    # momentum_map agrees with -zeta_pot at t = 0 and converges to -zeta_pot (along with m,
    # sigma, phi) at spatial rate >= p + 1 - 0.25.
    dt = 0.005
    nsteps = 2
    blobs = ((10.0, 0.0, 0.08, 1.0, 5.0),)

    for p in 1:3
        err_varpi = Float64[]
        err_m = Float64[]
        err_sigma = Float64[]
        err_phi = Float64[]

        for N in (12, 24)
            mR, mZ = _make_toroidal_meshes(Float64, N, N; graded = false)
            m_cl = ToroidalMHDClebsch(mR, mZ, p)
            m_pot = ToroidalMHDPotential(mR, mZ, p)

            u_cl = blob_toroidal_mhd(m_cl; blobs = blobs)
            u_pot = blob_toroidal_mhd(m_pot; blobs = blobs)

            # Exact t = 0 agreement from rest
            @test all(iszero, momentum_map(m_cl, u_cl))
            @test all(iszero, field_view(u_pot, layout(m_pot), :zeta))
            @test norm(field_view(u_cl, layout(m_cl), :m) .-
                       field_view(u_pot, layout(m_pot), :m)) <=
                  16 * eps(Float64) * norm(field_view(u_pot, layout(m_pot), :m))

            c_cl = init_integrator(m_cl, DiscreteGradient(), u_cl, dt;
                linsolve = GeometricSolvers.GMRES(; maxiter = 150, restart = 60,
                    flexible = true, preconditioner = ToroidalMHDPreconditioner(m_cl),
                    forcing = GeometricSolvers.EisenstatWalkerChoice2()),
                f_abstol = 1e-13)
            c_pot = init_integrator(m_pot, DiscreteGradient(), u_pot, dt;
                linsolve = GeometricSolvers.GMRES(; maxiter = 150, restart = 60,
                    flexible = true, preconditioner = ToroidalMHDPreconditioner(m_pot),
                    forcing = GeometricSolvers.EisenstatWalkerChoice2()),
                f_abstol = 1e-13)
            @test integrate!(u_cl, c_cl, nsteps).converged
            @test integrate!(u_pot, c_pot, nsteps).converged

            # L2(Omega, mu) norms via exact mass matrices on the shared spline spaces
            lay_cl = layout(m_cl)
            lay_pot = layout(m_pot)
            w_cl = momentum_map(m_cl, u_cl)
            neg_zeta = .-Matrix(field_view(u_pot, lay_pot, :zeta))
            dw = w_cl .- neg_zeta
            dm = Matrix(field_view(u_cl, lay_cl, :m)) .-
                 Matrix(field_view(u_pot, lay_pot, :m))
            ds = Matrix(field_view(u_cl, lay_cl, :sigma)) .-
                 Matrix(field_view(u_pot, lay_pot, :sigma))
            dp = Matrix(field_view(u_cl, lay_cl, :phi)) .-
                 Matrix(field_view(u_pot, lay_pot, :phi))

            l2_free(X) = sqrt(max(dot(X, m_cl.M_R_free_mu * X * m_cl.M_Z_free_T), 0.0))
            l2_dir(X) = sqrt(max(dot(X, m_cl.M_R_dir_mu * X * m_cl.M_Z_dir_T), 0.0))

            push!(err_varpi, l2_dir(dw) / max(l2_dir(neg_zeta), 1e-30))
            push!(err_m, l2_free(dm) / l2_free(Matrix(field_view(u_pot, lay_pot, :m))))
            push!(err_sigma,
                l2_free(ds) / l2_free(Matrix(field_view(u_pot, lay_pot, :sigma))))
            push!(err_phi,
                l2_dir(dp) / max(l2_dir(Matrix(field_view(u_pot, lay_pot, :phi))), 1e-30))
        end

        min_rate = p + 1 - 0.25
        @test log2(err_varpi[1] / err_varpi[2]) >= min_rate
        @test log2(err_m[1] / err_m[2]) >= min_rate
        @test log2(err_sigma[1] / err_sigma[2]) >= min_rate
        @test log2(err_phi[1] / err_phi[2]) >= min_rate
    end
end

@testset "ToroidalMHDPreconditioner for ToroidalMHDClebsch: SPD symmetry, scaling, 0-byte apply, guards, and 16x16 FGMRES" begin
    for T in (Float64, Float32)
        for graded in (false, true)
            mR, mZ = _make_toroidal_meshes(T, 6, 5; graded = graded)
            m = ToroidalMHDClebsch(mR, mZ, 2)
            pc = ToroidalMHDPreconditioner(m)
            @test eltype(pc) === T

            n = state_length(m)
            lay = layout(m)
            u = blob_toroidal_mhd(m; blobs = _smooth_blobs(T),
                alpha0 = convert(T, 0.02), beta0 = convert(T, 0.01))
            z = zeros(T, n)
            r = randn(MersenneTwister(34), T, n)

            # Unrefreshed guard
            @test_throws r"^ArgumentError: apply_preconditioner!: preconditioner has not been refreshed" GeometricSolvers.apply_preconditioner!(
                z, pc, r)

            # Invalid density_exponent
            for bad_de in (T(NaN), T(Inf), -T(Inf), true)
                @test_throws r"^ArgumentError: ToroidalMHDPreconditioner: density_exponent must be a finite Real" ToroidalMHDPreconditioner(
                    m; density_exponent = bad_de)
            end

            # 3-arg refresh! and SPD symmetry of P_phi block
            c_val = convert(T, 0.05)
            GeometricSolvers.refresh!(pc, u, c_val)
            rng = MersenneTwister(78)
            r_a = zeros(T, n)
            r_b = zeros(T, n)
            z_a = zeros(T, n)
            z_b = zeros(T, n)
            field_view(r_a, lay, :phi) .= randn(rng, T, size(field_space(m)[:phi])...)
            field_view(r_b, lay, :phi) .= randn(rng, T, size(field_space(m)[:phi])...)
            GeometricSolvers.apply_preconditioner!(z_a, pc, r_a)
            GeometricSolvers.apply_preconditioner!(z_b, pc, r_b)
            # z_phi = -(1/c) * P_phi * r_phi => -c * z_phi = P_phi * r_phi
            pa = -c_val .* vec(field_view(z_a, lay, :phi))
            pb = -c_val .* vec(field_view(z_b, lay, :phi))
            ra_phi = vec(field_view(r_a, lay, :phi))
            rb_phi = vec(field_view(r_b, lay, :phi))
            @test dot(ra_phi, pa) > zero(T)
            @test dot(rb_phi, pb) > zero(T)
            sym_err = abs(dot(ra_phi, pb) - dot(rb_phi, pa)) /
                      max(abs(dot(ra_phi, pb)), abs(dot(rb_phi, pa)), one(T))
            @test sym_err <= 64 * eps(T)

            # Exact Greville-node congruent scaling and full block action
            b_free = SimpleSplines.basis(field_space(m)[:m])
            b_dir = SimpleSplines.basis(field_space(m)[:phi])
            bR_d, bZ_d = SimpleSplines.bases(b_dir)
            R_nodes = collect(T, SimpleSplines.nodes(bR_d))
            Z_nodes = collect(T, SimpleSplines.nodes(bZ_d))
            m_sp = SimpleSplines.Spline(b_free, Matrix(field_view(u, lay, :m)))
            qR_d,
            qZ_d = SimpleSplines.quadratures(SimpleSplines.TensorProductQuadrature(b_dir))
            K0_ref = kron(Matrix{Float64}(SimpleSplines.mass_matrix(qZ_d)),
                Matrix{Float64}(SimpleSplines.stiffness_matrix(qR_d))) +
                     kron(Matrix{Float64}(SimpleSplines.stiffness_matrix(qZ_d)),
                Matrix{Float64}(SimpleSplines.mass_matrix(qR_d)))
            inv_sqrt_nR3_ref = (inv(sqrt(m.n_bg)) * inv(m.R0)) * inv(sqrt(m.R0))

            for gamma_p in (zero(T), convert(T, 0.5))
                pc_g = ToroidalMHDPreconditioner(m; density_exponent = gamma_p)
                GeometricSolvers.refresh!(pc_g, u, c_val)
                D_ref = Matrix{T}(undef, length(R_nodes), length(Z_nodes))
                for j in eachindex(Z_nodes), i in eachindex(R_nodes)

                    n_ij = m_sp((R_nodes[i], Z_nodes[j])) / (R_nodes[i]^2)
                    D_ref[i, j] = ((n_ij / m.n_bg)^(-gamma_p)) * inv_sqrt_nR3_ref
                end
                @test norm(pc_g.D .- D_ref) <= 64 * eps(T) * max(norm(D_ref), one(T))

                r_full = randn(rng, T, n)
                z_full = zeros(T, n)
                GeometricSolvers.apply_preconditioner!(z_full, pc_g, r_full)
                Mz = similar(z_full)
                mass_apply!(Mz, m, z_full)
                for fld in (:m, :sigma, :alpha, :beta)
                    @test norm(field_view(Mz, lay, fld) .- field_view(r_full, lay, fld)) <=
                          64 * eps(T) * max(norm(field_view(r_full, lay, fld)), one(T))
                end
                D64 = Matrix{Float64}(D_ref)
                rhs_full = -D64 .* (Matrix{Float64}(field_view(r_full, lay, :phi)) ./
                            Float64(c_val))
                phi_full_ref = D64 .* reshape(K0_ref \ vec(rhs_full), size(rhs_full))
                z_phi_full = Matrix(field_view(z_full, lay, :phi))
                @test norm(z_phi_full .- phi_full_ref) <= 64 * eps(T) * norm(phi_full_ref)
            end

            # Distinct density_exponent (0.5 vs 0.0) materially changes output
            pc_0 = ToroidalMHDPreconditioner(m; density_exponent = zero(T))
            pc_half = ToroidalMHDPreconditioner(m; density_exponent = convert(T, 0.5))
            GeometricSolvers.refresh!(pc_0, u, c_val)
            GeometricSolvers.refresh!(pc_half, u, c_val)
            z_0 = zeros(T, n)
            z_half = zeros(T, n)
            GeometricSolvers.apply_preconditioner!(z_0, pc_0, r_a)
            GeometricSolvers.apply_preconditioner!(z_half, pc_half, r_a)
            zp0 = field_view(z_0, lay, :phi)
            zph = field_view(z_half, lay, :phi)
            @test norm(zph .- zp0) / norm(zp0) > convert(T, 0.1)

            # 0-byte apply_preconditioner! on Vector and SubArray
            # Skipped where a run forces --check-bounds=yes.
            if Base.JLOptions().check_bounds != 1
                @test min_allocated(GeometricSolvers.apply_preconditioner!, z, pc, r) == 0
                Rmat = randn(rng, T, n, 3)
                Zmat = similar(Rmat)
                r_sub = @view Rmat[:, 2]
                z_sub = @view Zmat[:, 2]
                @test min_allocated(
                    GeometricSolvers.apply_preconditioner!, z_sub, pc, r_sub) == 0
            end

            # 5-arg refresh! for ImplicitMidpoint, DiscreteGradient, and GaussLegendreRK(1)
            # Verify GaussLegendreRK(1) evaluates D at stage x directly rather than (u_prev + x)/2
            u_alt = copy(u)
            field_view(u_alt, lay, :m) .*= convert(T, 2.0)
            c_rk1 = init_integrator(m, GaussLegendreRK(1), u, convert(T, 0.1))
            pc_rk1 = ToroidalMHDPreconditioner(m; density_exponent = convert(T, 0.5))
            pc_direct = ToroidalMHDPreconditioner(m; density_exponent = convert(T, 0.5))
            GeometricSolvers.refresh!(pc_rk1, nothing, u_alt, r, c_rk1.params)
            GeometricSolvers.refresh!(pc_direct, u_alt, convert(T, 0.05))
            @test norm(pc_rk1.D .- pc_direct.D) <= 64 * eps(T) * norm(pc_direct.D)

            c_mid = init_integrator(m, ImplicitMidpoint(), u, convert(T, 0.1))
            pc_mid = ToroidalMHDPreconditioner(m; density_exponent = convert(T, 0.5))
            GeometricSolvers.refresh!(pc_mid, nothing, u_alt, r, c_mid.params)
            @test norm(pc_mid.D .- pc_direct.D) > convert(T, 1e-2) * norm(pc_direct.D)

            # Guards: non-positive density, invalid c/dt (incl. subnormal), mismatch, offset, aliasing
            u_neg = copy(u)
            field_view(u_neg, lay, :m) .= convert(T, -0.5)
            @test_throws r"^ArgumentError: refresh!: evaluated density n must be finite and strictly positive" GeometricSolvers.refresh!(
                pc, u_neg, convert(T, 0.05))
            for bad_c in (zero(T), convert(T, -0.1), T(NaN), T(Inf), true,
                nextfloat(zero(T)))
                @test_throws r"^ArgumentError: refresh!: c must be a finite positive Real" GeometricSolvers.refresh!(
                    pc, u, bad_c)
                @test_throws r"^ArgumentError: refresh!: dt must yield a finite positive c" GeometricSolvers.refresh!(
                    pc, nothing, u, r, (; model = m, u_prev = u, dt = bad_c))
            end
            m_other = ToroidalMHDClebsch(mR, mZ, 2)
            @test_throws r"^ArgumentError: refresh!: p\.model does not match preconditioner model" GeometricSolvers.refresh!(
                pc, nothing, u, r, (; model = m_other, u_prev = u, dt = convert(T, 0.1)))
            @test_throws r"^ArgumentError: refresh!: p must expose model, u_prev, and dt" GeometricSolvers.refresh!(
                pc, nothing, u, r, (; foo = 1))
            @test_throws r"^DimensionMismatch: apply_preconditioner!: z has length" GeometricSolvers.apply_preconditioner!(
                zeros(T, n - 1), pc, r)
            @test_throws r"^ArgumentError: apply_preconditioner!: r must use 1-based indexing" GeometricSolvers.apply_preconditioner!(
                z, pc, _ToroidalOffsetVec(copy(r)))
            @test_throws r"^ArgumentError: apply_preconditioner!: z must not alias r" GeometricSolvers.apply_preconditioner!(
                r, pc, r)
        end
    end

    # 16x16 blob_toroidal_mhd(model_clebsch) step: FGMRES strictly reduces total GMRES iterations
    # vs unpreconditioned GMRES and matches the UMFPACKFactorization reference (cast to Float32 for Float32)
    for method in (DiscreteGradient(), ImplicitMidpoint())
        # Float64 16x16
        mR64, mZ64 = _make_toroidal_meshes(Float64, 16, 16; graded = false)
        m64 = ToroidalMHDClebsch(mR64, mZ64, 1)
        u0_64 = blob_toroidal_mhd(m64; alpha0 = 0.01, beta0 = 0.01)
        dt64 = 0.005

        u_nopc = copy(u0_64)
        ls_nopc = GeometricSolvers.GMRES(; maxiter = 300, restart = 60, flexible = true,
            forcing = GeometricSolvers.EisenstatWalkerChoice2())
        c_nopc = init_integrator(
            m64, method, u_nopc, dt64; linsolve = ls_nopc, f_abstol = 1e-13)
        r_nopc = integrate!(u_nopc, c_nopc, 1)
        @test r_nopc.converged

        u_pc = copy(u0_64)
        pc64 = ToroidalMHDPreconditioner(m64)
        ls_pc = GeometricSolvers.GMRES(; maxiter = 300, restart = 60, flexible = true,
            preconditioner = pc64, forcing = GeometricSolvers.EisenstatWalkerChoice2())
        c_pc = init_integrator(m64, method, u_pc, dt64; linsolve = ls_pc, f_abstol = 1e-13)
        r_pc = integrate!(u_pc, c_pc, 1)
        @test r_pc.converged
        @test r_pc.total_jvp_calls < r_nopc.total_jvp_calls

        u_umf = copy(u0_64)
        c_umf = init_integrator(m64, method, u_umf, dt64;
            linsolve = GeometricSolvers.UMFPACKFactorization(), f_abstol = 1e-13)
        r_umf = integrate!(u_umf, c_umf, 1)
        @test r_umf.converged
        @test norm(u_pc .- u_umf) <= 1e-11 * max(norm(u_umf), 1.0)

        # Float32 16x16
        mR32, mZ32 = _make_toroidal_meshes(Float32, 16, 16; graded = false)
        m32 = ToroidalMHDClebsch(mR32, mZ32, 1)
        u0_32 = blob_toroidal_mhd(m32; alpha0 = 0.01f0, beta0 = 0.01f0)
        dt32 = 0.005f0

        u_nopc32 = copy(u0_32)
        ls_nopc32 = GeometricSolvers.GMRES(; maxiter = 300, restart = 60, flexible = true,
            forcing = GeometricSolvers.EisenstatWalkerChoice2())
        c_nopc32 = init_integrator(m32, method, u_nopc32, dt32;
            linsolve = ls_nopc32, f_abstol = 2.0f-6)
        r_nopc32 = integrate!(u_nopc32, c_nopc32, 1)
        @test r_nopc32.converged

        u_pc32 = copy(u0_32)
        pc32 = ToroidalMHDPreconditioner(m32)
        ls_pc32 = GeometricSolvers.GMRES(; maxiter = 300, restart = 60, flexible = true,
            preconditioner = pc32, forcing = GeometricSolvers.EisenstatWalkerChoice2())
        c_pc32 = init_integrator(m32, method, u_pc32, dt32;
            linsolve = ls_pc32, f_abstol = 2.0f-6)
        r_pc32 = integrate!(u_pc32, c_pc32, 1)
        @test r_pc32.converged
        @test r_pc32.total_jvp_calls < r_nopc32.total_jvp_calls
        @test norm(u_pc32 .- Float32.(u_umf)) <= 1.0f-4 * max(norm(Float32.(u_umf)), 1.0f0)

        # Native Float32 LUFactorization reference check
        u_lu32 = copy(u0_32)
        c_lu32 = init_integrator(m32, method, u_lu32, dt32;
            linsolve = GeometricSolvers.LUFactorization(), f_abstol = 2.0f-6)
        r_lu32 = integrate!(u_lu32, c_lu32, 1)
        @test r_lu32.converged
        @test norm(u_pc32 .- u_lu32) <= 1.0f-5 * max(norm(u_lu32), 1.0f0)
    end
end

@testset "ToroidalMHDPotential ToroidalMHDDissipation attachment check" begin
    for T in (Float64, Float32)
        mR, mZ = _make_toroidal_meshes(T, 6, 6; graded = false)
        diss = ToroidalMHDDissipation(convert(T, 2e-4), convert(T, 5e-4), convert(T, 2e-4))
        m = ToroidalMHDPotential(mR, mZ, 2; dissipation = diss)
        @test m.dissipation === ToroidalMHDDissipation{T}(
            convert(T, 2e-4), convert(T, 5e-4), convert(T, 2e-4))
    end
end
