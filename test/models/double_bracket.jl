using Test
using LinearAlgebra
using Random
using ForwardDiff
using SimpleSplines
using PoissonSolvers
using GeometricBase
using GeometricSolvers
using Magnetohydrodynamics

struct _UnsupportedDissipation <: AbstractDissipation end

struct _CorruptedDissipativeJVPModel{M <: AbstractFieldModel} <: AbstractFieldModel
    inner::M
end
Magnetohydrodynamics.field_space(m::_CorruptedDissipativeJVPModel) = field_space(m.inner)
Magnetohydrodynamics.layout(m::_CorruptedDissipativeJVPModel) = layout(m.inner)
Magnetohydrodynamics.state_length(m::_CorruptedDissipativeJVPModel) = state_length(m.inner)
Magnetohydrodynamics.has_gauge(m::_CorruptedDissipativeJVPModel) = has_gauge(m.inner)
function Magnetohydrodynamics._is_cubic_residual(m::_CorruptedDissipativeJVPModel)
    return Magnetohydrodynamics._is_cubic_residual(m.inner)
end
function Magnetohydrodynamics.mass_apply!(out, m::_CorruptedDissipativeJVPModel, u)
    return mass_apply!(out, m.inner, u)
end
function Magnetohydrodynamics.residual!(r, m::_CorruptedDissipativeJVPModel, u)
    return residual!(r, m.inner, u)
end
GeometricBase.invariants(m::_CorruptedDissipativeJVPModel, u) = invariants(m.inner, u)
function Magnetohydrodynamics.jvp!(Jv, m::_CorruptedDissipativeJVPModel, u, v)
    jvp!(Jv, m.inner, u, v)
    T = eltype(Jv)
    Jv .*= T(1.25)
    Jv .+= T(0.1) .* v
    return Jv
end

# Wrapper flipping the dissipation sign (+nu -> -nu) in both residual! and jvp! so JVP
# remains consistent with the flipped residual while verify_structure must catch energy growth.
struct _FlippedDissipationModel{M <: AbstractFieldModel, MI <: AbstractFieldModel} <:
       AbstractFieldModel
    inner::M
    ideal::MI
end
Magnetohydrodynamics.field_space(m::_FlippedDissipationModel) = field_space(m.inner)
Magnetohydrodynamics.layout(m::_FlippedDissipationModel) = layout(m.inner)
Magnetohydrodynamics.state_length(m::_FlippedDissipationModel) = state_length(m.inner)
Magnetohydrodynamics.has_gauge(m::_FlippedDissipationModel) = has_gauge(m.inner)
function Magnetohydrodynamics._is_cubic_residual(m::_FlippedDissipationModel)
    return Magnetohydrodynamics._is_cubic_residual(m.inner)
end
function Magnetohydrodynamics._verify_invariants(
        m::_FlippedDissipationModel, u::Vector{T}, atol::T, rtol::T
) where {T}
    return Magnetohydrodynamics._rmhd_verify_invariants(
        m.inner, u, atol, rtol; eval_model = m)
end
function Magnetohydrodynamics.mass_apply!(out, m::_FlippedDissipationModel, u)
    return mass_apply!(out, m.inner, u)
end
GeometricBase.invariants(m::_FlippedDissipationModel, u) = invariants(m.inner, u)
function Magnetohydrodynamics.residual!(r, m::_FlippedDissipationModel, u)
    r_ideal = similar(r)
    residual!(r_ideal, m.ideal, u)
    residual!(r, m.inner, u)
    # r_inner = r_ideal + dr_db  =>  2*r_ideal - r_inner = r_ideal - dr_db
    @. r = 2 * r_ideal - r
    return r
end
function Magnetohydrodynamics.jvp!(Jv, m::_FlippedDissipationModel, u, v)
    Jv_ideal = similar(Jv)
    jvp!(Jv_ideal, m.ideal, u, v)
    jvp!(Jv, m.inner, u, v)
    @. Jv = 2 * Jv_ideal - Jv
    return Jv
end

# Wrapper injecting a purely cubic constant-mode vorticity residual into a periodic ReducedMHD
# model. On states with zero-mean psi_bar, this perturbs only the periodic circulation rate
# (with exact cubic JVP) so verify_structure's cubic mult^3 linear-rate atol scaling is isolated.
struct _CubicCirculationDriftModel{M <: ReducedMHD, T} <: AbstractFieldModel
    inner::M
    alpha::T
end
Magnetohydrodynamics.field_space(m::_CubicCirculationDriftModel) = field_space(m.inner)
Magnetohydrodynamics.layout(m::_CubicCirculationDriftModel) = layout(m.inner)
Magnetohydrodynamics.state_length(m::_CubicCirculationDriftModel) = state_length(m.inner)
Magnetohydrodynamics.has_gauge(m::_CubicCirculationDriftModel) = has_gauge(m.inner)
function Magnetohydrodynamics._is_cubic_residual(m::_CubicCirculationDriftModel)
    return Magnetohydrodynamics._is_cubic_residual(m.inner)
end
function Magnetohydrodynamics._verify_invariants(
        m::_CubicCirculationDriftModel, u::Vector{T}, atol::T, rtol::T
) where {T}
    return Magnetohydrodynamics._rmhd_verify_invariants(
        m.inner, u, atol, rtol; eval_model = m)
end
function Magnetohydrodynamics.mass_apply!(out, m::_CubicCirculationDriftModel, u)
    return mass_apply!(out, m.inner, u)
end
GeometricBase.invariants(m::_CubicCirculationDriftModel, u) = invariants(m.inner, u)
function Magnetohydrodynamics.residual!(r, m::_CubicCirculationDriftModel, u)
    residual!(r, m.inner, u)
    lay = layout(m.inner)
    r_ω = field_view(r, lay, :omega)
    s = m.alpha * dot(u, u) * u[1]
    @. r_ω = r_ω + s * m.inner.iota
    return r
end
function Magnetohydrodynamics.jvp!(Jv, m::_CubicCirculationDriftModel, u, v)
    jvp!(Jv, m.inner, u, v)
    lay = layout(m.inner)
    Jv_ω = field_view(Jv, lay, :omega)
    ds = m.alpha * (2 * dot(u, v) * u[1] + dot(u, u) * v[1])
    @. Jv_ω = Jv_ω + ds * m.inner.iota
    return Jv
end

# Wrapper returning a zero residual so _rmhd_verify_fields relies entirely on its scale floors.
struct _ZeroResidualModel{M <: ReducedMHD} <: AbstractFieldModel
    inner::M
end
Magnetohydrodynamics.field_space(m::_ZeroResidualModel) = field_space(m.inner)
Magnetohydrodynamics.layout(m::_ZeroResidualModel) = layout(m.inner)
Magnetohydrodynamics.state_length(m::_ZeroResidualModel) = state_length(m.inner)
Magnetohydrodynamics.has_gauge(m::_ZeroResidualModel) = has_gauge(m.inner)
function Magnetohydrodynamics.residual!(r, ::_ZeroResidualModel, ::AbstractVector)
    fill!(r, zero(eltype(r)))
    return r
end

# Synthetic 1-DOF cubic model whose residual vanishes at u0 ± h*v = ±1 while reaching O(1)
# at u0 ± (h/2)*v = ±1/2 with an O(eps(T)) odd-step asymmetry, isolating fd_scale_half and
# its Richardson-amplified scale term in _verify_jvp.
struct _HalfStepScaleCubicModel{T <: AbstractFloat} <: AbstractFieldModel end
Base.eltype(::_HalfStepScaleCubicModel{T}) where {T} = T
Magnetohydrodynamics.state_length(::_HalfStepScaleCubicModel) = 1
Magnetohydrodynamics._is_cubic_residual(::_HalfStepScaleCubicModel) = true
function Magnetohydrodynamics.residual!(
        r::AbstractVector, ::_HalfStepScaleCubicModel{T}, u::AbstractVector
) where {T}
    x = u[1]
    base = one(T) - x * x
    asym = x > zero(T) ? T(160) * eps(T) : zero(T)
    r[1] = base * (one(T) + asym)
    return r
end
function Magnetohydrodynamics.jvp!(
        jv::AbstractVector, ::_HalfStepScaleCubicModel{T}, ::AbstractVector, ::AbstractVector
) where {T}
    jv[1] = zero(T)
    return jv
end

# Synthetic 1-DOF cubic-flagged model whose residual stays finite near floatmax(T)/2 so
# naive 4*d_half and 4*fd_scale_half products would overflow while the overflow-safe
# Richardson form stays finite and accurate.
struct _NearFloatMaxCubicModel{T <: AbstractFloat} <: AbstractFieldModel
    c::T
end
Base.eltype(::_NearFloatMaxCubicModel{T}) where {T} = T
Magnetohydrodynamics.state_length(::_NearFloatMaxCubicModel) = 1
Magnetohydrodynamics._is_cubic_residual(::_NearFloatMaxCubicModel) = true
function Magnetohydrodynamics.residual!(
        r::AbstractVector, m::_NearFloatMaxCubicModel, u::AbstractVector
)
    r[1] = m.c * u[1]
    return r
end
function Magnetohydrodynamics.jvp!(
        jv::AbstractVector, m::_NearFloatMaxCubicModel, ::AbstractVector, v::AbstractVector
)
    jv[1] = m.c * v[1]
    return jv
end

# Synthetic n-DOF cubic-flagged model r(u) = u / 4 + u.^3 with an optional zero-JVP corruption
# flag so subnormal states test that _verify_jvp floors h into the normal range and still
# catches a broken JVP instead of accepting underflowed zero samples.
struct _SubnormalLinearCubicModel{T <: AbstractFloat} <: AbstractFieldModel
    n::Int
    zero_jvp::Bool
end
Base.eltype(::_SubnormalLinearCubicModel{T}) where {T} = T
Magnetohydrodynamics.state_length(m::_SubnormalLinearCubicModel) = m.n
Magnetohydrodynamics._is_cubic_residual(::_SubnormalLinearCubicModel) = true
function Magnetohydrodynamics.residual!(
        r::AbstractVector, ::_SubnormalLinearCubicModel{T}, u::AbstractVector
) where {T}
    inv4 = inv(T(4))
    @. r = inv4 * u + u * u * u
    return r
end
function Magnetohydrodynamics.jvp!(
        jv::AbstractVector, m::_SubnormalLinearCubicModel{T}, u::AbstractVector,
        v::AbstractVector
) where {T}
    if m.zero_jvp
        fill!(jv, zero(T))
    else
        inv4 = inv(T(4))
        @. jv = (inv4 + T(3) * u * u) * v
    end
    return jv
end

# Synthetic 1-DOF quadratic model r(x) = (c * x) * x with huge c and tiny u = 1 / c so
# normal tiny states keep their natural step scale and enlarged subnormal steps cannot
# mask a zero JVP behind an inflated fd_scale.
struct _ScaledQuadraticModel{T <: AbstractFloat} <: AbstractFieldModel
    c::T
    zero_jvp::Bool
end
Base.eltype(::_ScaledQuadraticModel{T}) where {T} = T
Magnetohydrodynamics.state_length(::_ScaledQuadraticModel) = 1
function Magnetohydrodynamics.residual!(
        r::AbstractVector, m::_ScaledQuadraticModel, u::AbstractVector
)
    r[1] = (m.c * u[1]) * u[1]
    return r
end
function Magnetohydrodynamics.jvp!(
        jv::AbstractVector, m::_ScaledQuadraticModel{T}, u::AbstractVector,
        v::AbstractVector
) where {T}
    jv[1] = m.zero_jvp ? zero(T) : (T(2) * (m.c * u[1])) * v[1]
    return jv
end

include("../helpers/allocations.jl")

# Shared per-precision spline spaces (uniform/graded x periodic/dirichlet plus RawBracket space)
# reused across testsets to keep monomorphizations and compile time compact.
function _build_shared_spaces(::Type{T}) where {T}
    lx = T(2π)
    ly = T(7)
    fs_up = FieldSpace(
        BSplineBasis(UniformMesh(5, zero(T) .. lx), 2, Periodic()) ⊗
        BSplineBasis(UniformMesh(6, zero(T) .. ly), 2, Periodic())
    )
    fs_gp = FieldSpace(
        BSplineBasis(GradedMesh(5, zero(T) .. lx), 2, Periodic()) ⊗
        BSplineBasis(GradedMesh(6, zero(T) .. ly), 2, Periodic())
    )
    fs_ud = FieldSpace(
        BSplineBasis(UniformMesh(5, zero(T) .. lx), 2, Dirichlet()) ⊗
        BSplineBasis(UniformMesh(6, zero(T) .. ly), 2, Dirichlet())
    )
    fs_gd = FieldSpace(
        BSplineBasis(GradedMesh(5, zero(T) .. lx), 2, Dirichlet()) ⊗
        BSplineBasis(GradedMesh(6, zero(T) .. ly), 2, Dirichlet())
    )
    fs_raw = FieldSpace(
        BSplineBasis(UniformMesh(6, zero(T) .. lx), 3, Periodic()) ⊗
        BSplineBasis(UniformMesh(7, zero(T) .. ly), 3, Periodic());
        nq = 2
    )
    return (;
        uniform = (; periodic = fs_up, dirichlet = fs_ud),
        graded = (; periodic = fs_gp, dirichlet = fs_gd),
        raw = fs_raw
    )
end

const _DB_SPACES = (
    Float64 = _build_shared_spaces(Float64),
    Float32 = _build_shared_spaces(Float32)
)

@inline _get_space(::Type{Float64}, mk::Symbol, bk::Symbol) = getproperty(
    getproperty(_DB_SPACES.Float64, mk), bk)
@inline _get_space(::Type{Float32}, mk::Symbol, bk::Symbol) = getproperty(
    getproperty(_DB_SPACES.Float32, mk), bk)
@inline _get_raw_space(::Type{Float64}) = _DB_SPACES.Float64.raw
@inline _get_raw_space(::Type{Float32}) = _DB_SPACES.Float32.raw

# Tag-preserving linear solve for ForwardDiff.Dual matrices using PoissonSolvers.
function _db_solve_linear_dual(
        @nospecialize(solver), rhs::AbstractMatrix{ForwardDiff.Dual{Tag, T, N}}
) where {Tag, T, N}
    sz = size(rhs)
    val_in = Matrix{T}(undef, sz)
    val_out = Matrix{T}(undef, sz)
    for i in eachindex(rhs)
        val_in[i] = ForwardDiff.value(rhs[i])
    end
    PoissonSolvers.solve!(val_out, solver, val_in)

    part_outs = ntuple(N) do k
        pin = Matrix{T}(undef, sz)
        pout = Matrix{T}(undef, sz)
        for i in eachindex(rhs)
            pin[i] = ForwardDiff.partials(rhs[i], k)
        end
        PoissonSolvers.solve!(pout, solver, pin)
        pout
    end

    out = Matrix{ForwardDiff.Dual{Tag, T, N}}(undef, sz)
    for i in eachindex(out)
        ps = ntuple(k -> part_outs[k][i], N)
        out[i] = ForwardDiff.Dual{Tag}(val_out[i], ForwardDiff.Partials(ps))
    end
    return out
end

function _db_residual_dual(@nospecialize(model), u::AbstractVector)
    if model.formulation === :reduced
        lay = layout(model)
        ω = field_view(u, lay, :omega)
        ψ̄ = field_view(u, lay, :psi_bar)

        M1, K1 = model.M1, model.K1
        M2T, K2T = model.M2T, model.K2T
        Mω = M1 * ω * M2T
        φ = _db_solve_linear_dual(model.poisson_solver, Mω)
        if model.helmholtz_solver === nothing
            ψ = ψ̄
            Kψ = K1 * ψ * M2T + M1 * ψ * K2T
        elseif model.periodic
            ψ_mean = sum(model.iota .* ψ̄) / model.area
            ψ_osc_in = ψ̄ .- ψ_mean
            Mψ̄ = M1 * ψ_osc_in * M2T
            ψ_osc = _db_solve_linear_dual(model.helmholtz_solver, Mψ̄)
            Kψ = K1 * ψ_osc * M2T + M1 * ψ_osc * K2T
            ψ = ψ_osc .+ ψ_mean
        else
            Mψ̄ = M1 * ψ̄ * M2T
            ψ = _db_solve_linear_dual(model.helmholtz_solver, Mψ̄)
            Kψ = K1 * ψ * M2T + M1 * ψ * K2T
        end
        j = _db_solve_linear_dual(model.mass_solver, Kψ)

        r_ω = bracket(model.bracket, ω, φ) .+ bracket(model.bracket, ψ, j)
        r_ψ̄ = bracket(model.bracket, ψ̄, φ)

        diss = model.dissipation
        if diss isa DoubleBracketDissipation && !iszero(diss.nu)
            nu = diss.nu
            Z1 = _db_solve_linear_dual(model.mass_solver, r_ω)
            Z2 = _db_solve_linear_dual(model.mass_solver, r_ψ̄)
            r_ω = r_ω .+
                  nu .* (bracket(model.bracket, ω, Z1) .+ bracket(model.bracket, ψ̄, Z2))
            r_ψ̄ = r_ψ̄ .+ nu .* bracket(model.bracket, ψ̄, Z1)
        end
        return vcat(vec(r_ω), vec(r_ψ̄))
    else
        n = state_length(model)
        lay = layout(model)
        nf = length(lay)
        uf = view(u, 1:nf)
        ω = field_view(uf, lay, :omega)
        ψ = field_view(uf, lay, :psi)
        φ = field_view(uf, lay, :phi)
        j = field_view(uf, lay, :j)
        de2 = model.de * model.de
        ψ̄ = iszero(model.de) ? ψ : (ψ .+ de2 .* j)

        r_ω = bracket(model.bracket, ω, φ) .+ bracket(model.bracket, ψ, j)
        r_ψ = bracket(model.bracket, ψ̄, φ)

        diss = model.dissipation
        if diss isa DoubleBracketDissipation && !iszero(diss.nu)
            nu = diss.nu
            Z1 = _db_solve_linear_dual(model.mass_solver, r_ω)
            Z2 = _db_solve_linear_dual(model.mass_solver, r_ψ)
            r_ω = r_ω .+
                  nu .* (bracket(model.bracket, ω, Z1) .+ bracket(model.bracket, ψ̄, Z2))
            r_ψ = r_ψ .+ nu .* bracket(model.bracket, ψ̄, Z1)
        end

        M1, K1 = model.M1, model.K1
        M2T, K2T = model.M2T, model.K2T
        Kφ = K1 * φ * M2T + M1 * φ * K2T
        Mω = M1 * ω * M2T
        r_φ = model.gauge ? (Kφ .+ u[n] .* model.iota .- Mω) : (Kφ .- Mω)
        r_j = M1 * j * M2T .- (K1 * ψ * M2T + M1 * ψ * K2T)

        if model.gauge
            r_λ = sum(model.iota .* φ)
            return vcat(vec(r_ω), vec(r_ψ), vec(r_φ), vec(r_j), [r_λ])
        else
            return vcat(vec(r_ω), vec(r_ψ), vec(r_φ), vec(r_j))
        end
    end
end

struct _DBJVPTag end

function _db_ad_jvp(@nospecialize(model), u::Vector{T}, v::Vector{T}) where {T}
    u_dual = [ForwardDiff.Dual{_DBJVPTag}(u[i], v[i]) for i in eachindex(u, v)]
    r_dual = _db_residual_dual(model, u_dual)
    return T[ForwardDiff.partials(r_dual[i], 1) for i in eachindex(r_dual)]
end

function _make_smooth_state(@nospecialize(model))
    T = eltype(model)
    fs = field_space(model)[:omega]
    nx, ny = size(fs)
    u = zeros(T, state_length(model))
    lay = layout(model)
    if model.formulation === :reduced
        ω = field_view(u, lay, :omega)
        ψ̄ = field_view(u, lay, :psi_bar)
        for j in 1:ny, i in 1:nx

            x = T(2π) * T(i) / T(nx + 1)
            y = T(2π) * T(j) / T(ny + 1)
            ω[i, j] = T(1.3) * sin(x) * cos(y) + T(0.7) * cos(T(2) * x - y) +
                      T(0.25) * sin(y)
            ψ̄[i, j] = T(0.9) * cos(x) * sin(y) + T(0.6) * sin(x + T(2) * y) +
                      T(0.35) * cos(x)
        end
    else
        uf = view(u, 1:length(lay))
        ω = field_view(uf, lay, :omega)
        ψ = field_view(uf, lay, :psi)
        for j in 1:ny, i in 1:nx

            x = T(2π) * T(i) / T(nx + 1)
            y = T(2π) * T(j) / T(ny + 1)
            ω[i, j] = T(1.3) * sin(x) * cos(y) + T(0.7) * cos(T(2) * x - y) +
                      T(0.25) * sin(y)
            ψ[i, j] = T(0.9) * cos(x) * sin(y) + T(0.6) * sin(x + T(2) * y) +
                      T(0.35) * cos(x)
        end
        project_constraints!(u, model)
    end
    return u
end

# Exact semi-discrete double-bracket energy rate dE/dt = -nu * (Z1' M Z1 + Z2' M Z2) at state u.
function _exact_db_energy_rate(@nospecialize(model), u::Vector{T}) where {T}
    diss = model.dissipation
    (diss === nothing || iszero(diss.nu)) && return zero(T)
    nu = diss.nu
    lay = layout(model)
    sz = size(field_space(model)[:omega])
    M1, K1, M2T, K2T = model.M1, model.K1, model.M2T, model.K2T
    if model.formulation === :reduced
        ω = field_view(u, lay, :omega)
        ψ̄ = field_view(u, lay, :psi_bar)
        φ = Matrix{T}(undef, sz...)
        PoissonSolvers.solve!(φ, model.poisson_solver, M1 * ω * M2T)
        if model.helmholtz_solver === nothing
            ψ = ψ̄
            Kψ = K1 * ψ * M2T + M1 * ψ * K2T
        elseif model.periodic
            ψ_mean = convert(T, dot(model.iota, ψ̄)) / model.area
            ψ_osc = Matrix{T}(undef, sz...)
            PoissonSolvers.solve!(ψ_osc, model.helmholtz_solver, M1 * (ψ̄ .- ψ_mean) * M2T)
            Kψ = K1 * ψ_osc * M2T + M1 * ψ_osc * K2T
            ψ = ψ_osc .+ ψ_mean
        else
            ψ = Matrix{T}(undef, sz...)
            PoissonSolvers.solve!(ψ, model.helmholtz_solver, M1 * ψ̄ * M2T)
            Kψ = K1 * ψ * M2T + M1 * ψ * K2T
        end
        j = Matrix{T}(undef, sz...)
        PoissonSolvers.solve!(j, model.mass_solver, Kψ)
    else
        uf = view(u, 1:length(lay))
        ω = field_view(uf, lay, :omega)
        ψ = field_view(uf, lay, :psi)
        φ = field_view(uf, lay, :phi)
        j = field_view(uf, lay, :j)
        ψ̄ = iszero(model.de) ? ψ : (ψ .+ (model.de * model.de) .* j)
    end
    r_ω_ideal = bracket(model.bracket, ω, φ) .+ bracket(model.bracket, ψ, j)
    r_ψ_ideal = bracket(model.bracket, ψ̄, φ)
    Z1 = Matrix{T}(undef, sz...)
    Z2 = Matrix{T}(undef, sz...)
    PoissonSolvers.solve!(Z1, model.mass_solver, r_ω_ideal)
    PoissonSolvers.solve!(Z2, model.mass_solver, r_ψ_ideal)
    MZ1 = M1 * Z1 * M2T
    MZ2 = M1 * Z2 * M2T
    return convert(T, -nu * (dot(Z1, MZ1) + dot(Z2, MZ2)))
end

@testset "DoubleBracketDissipation construction and attachment guards" begin
    # Valid constructions and eltype conversions
    d0_int = DoubleBracketDissipation(0)
    @test d0_int isa AbstractDissipation
    @test d0_int isa DoubleBracketDissipation{Float64}
    @test d0_int.nu === 0.0
    @test eltype(d0_int) === Float64
    @test eltype(typeof(d0_int)) === Float64

    d_neg0 = DoubleBracketDissipation(-0.0)
    @test d_neg0.nu === 0.0
    @test !signbit(d_neg0.nu)

    d_neg0_f32 = DoubleBracketDissipation(-0.0f0)
    @test d_neg0_f32 isa DoubleBracketDissipation{Float32}
    @test d_neg0_f32.nu === 0.0f0
    @test !signbit(d_neg0_f32.nu)

    d_f32 = DoubleBracketDissipation(0.05f0)
    @test d_f32 isa DoubleBracketDissipation{Float32}
    @test d_f32.nu === 0.05f0
    @test eltype(d_f32) === Float32

    d_rat = DoubleBracketDissipation(1 // 20)
    @test d_rat isa DoubleBracketDissipation{Float64}
    @test d_rat.nu === 0.05

    d_big = DoubleBracketDissipation(BigFloat("0.025"))
    @test d_big isa DoubleBracketDissipation{BigFloat}
    @test eltype(d_big) === BigFloat

    d_typed = DoubleBracketDissipation{Float32}(0.05)
    @test d_typed isa DoubleBracketDissipation{Float32}
    @test d_typed.nu === 0.05f0

    d_typed_neg0 = DoubleBracketDissipation{Float32}(-0.0)
    @test d_typed_neg0.nu === 0.0f0
    @test !signbit(d_typed_neg0.nu)

    # Hostile valid finite non-negative floats
    for T in (Float64, Float32)
        for val in (zero(T), -zero(T), nextfloat(zero(T)), floatmin(T), eps(T),
            one(T), floatmax(T) / T(2), floatmax(T))
            d = DoubleBracketDissipation(val)
            @test d isa DoubleBracketDissipation{T}
            @test d.nu == (iszero(val) ? zero(T) : val)
            @test !signbit(d.nu)
        end
    end

    # Rejected nu inputs (negative, non-finite, Bool, non-Real, non-AbstractFloat Real,
    # non-concrete type parameter, overflow, positive underflow)
    for bad in (-1, -0.01, -1.0f-5, -nextfloat(0.0), -nextfloat(0.0f0),
        NaN, NaN32, Inf, -Inf, Inf32, -Inf32, true, false, "0.01", :nu, nothing,
        1.0 + 0.0im)
        @test_throws r"^ArgumentError: DoubleBracketDissipation: nu must be a finite Real >= 0" DoubleBracketDissipation(bad)
        @test_throws r"^ArgumentError: DoubleBracketDissipation: nu must be a finite Real >= 0" DoubleBracketDissipation{Float64}(bad)
    end
    for bad_dual in (ForwardDiff.Dual(0.01, 1.0), ForwardDiff.Dual(0.01f0, 1.0f0))
        @test_throws r"^ArgumentError: DoubleBracketDissipation: float\(nu\) must be an AbstractFloat" DoubleBracketDissipation(bad_dual)
        @test_throws r"^ArgumentError: DoubleBracketDissipation: float\(nu\) must be an AbstractFloat" DoubleBracketDissipation{Float64}(bad_dual)
    end
    @test_throws r"^ArgumentError: DoubleBracketDissipation: type parameter T must be a concrete AbstractFloat type" DoubleBracketDissipation{AbstractFloat}(0.01)
    @test_throws r"^ArgumentError: DoubleBracketDissipation: type parameter T must be a concrete AbstractFloat type" DoubleBracketDissipation{Union{
        Float32, Float64}}(0.01)
    @test_throws r"^ArgumentError: DoubleBracketDissipation: nu overflows in Float32" DoubleBracketDissipation{Float32}(1e40)
    @test_throws r"^ArgumentError: DoubleBracketDissipation: nu overflows in Float32" DoubleBracketDissipation{Float32}(floatmax(Float64))
    @test_throws r"^ArgumentError: DoubleBracketDissipation: positive nu underflows to zero in Float32" DoubleBracketDissipation{Float32}(1e-50)
    @test_throws r"^ArgumentError: DoubleBracketDissipation: positive nu underflows to zero in Float32" DoubleBracketDissipation{Float32}(floatmin(Float64))
    @test_throws r"^ArgumentError: DoubleBracketDissipation: positive nu underflows to zero in Float64" DoubleBracketDissipation{Float64}(big"1e-400")

    # Attachment to ReducedMHD
    for T in (Float64, Float32)
        fs = _get_space(T, :uniform, :periodic)

        for formulation in (:reduced, :coupled)
            @test fieldtype(ReducedMHD{T, formulation}, :dissipation) ==
                  Union{Nothing, DoubleBracketDissipation{T}}
        end

        m_none = ReducedMHD(fs)
        @test m_none.dissipation === nothing
        @test m_none.db_work === nothing

        m_zero = ReducedMHD(fs; dissipation = DoubleBracketDissipation(0))
        @test m_zero.dissipation isa DoubleBracketDissipation{T}
        @test iszero(m_zero.dissipation.nu)
        @test m_zero.db_work === nothing

        m_pos = ReducedMHD(fs; dissipation = DoubleBracketDissipation(0.02))
        @test m_pos.dissipation isa DoubleBracketDissipation{T}
        @test m_pos.dissipation.nu === T(0.02)
        @test m_pos.db_work !== nothing

        for bad_d in (_UnsupportedDissipation(), 0.01, :double_bracket, true)
            @test_throws r"^ArgumentError: ReducedMHD: unsupported dissipation" ReducedMHD(
                fs; dissipation = bad_d)
        end
    end

    # Precision overflow / positive underflow when attaching to ReducedMHD
    fs32 = _get_space(Float32, :uniform, :periodic)
    @test_throws r"^ArgumentError: ReducedMHD: dissipation nu overflows in Float32" ReducedMHD(
        fs32; dissipation = DoubleBracketDissipation(1e40))
    @test_throws r"^ArgumentError: ReducedMHD: positive dissipation nu underflows to zero in Float32" ReducedMHD(
        fs32; dissipation = DoubleBracketDissipation(1e-50))

    fs64 = _get_space(Float64, :uniform, :periodic)
    @test_throws r"^ArgumentError: ReducedMHD: dissipation nu overflows in Float64" ReducedMHD(
        fs64; dissipation = DoubleBracketDissipation(big"1e400"))
    @test_throws r"^ArgumentError: ReducedMHD: positive dissipation nu underflows to zero in Float64" ReducedMHD(
        fs64; dissipation = DoubleBracketDissipation(big"1e-400"))

    # Coupled precision input guard when nu > 0 vs Dual generality when nu == 0
    mc32_pos = ReducedMHD(fs32; de = 0.2f0, formulation = :coupled,
        dissipation = DoubleBracketDissipation(0.02f0))
    nc32 = state_length(mc32_pos)
    r32 = fill(9.0f0, nc32)
    r64 = fill(9.0, nc32)
    u32 = _make_smooth_state(mc32_pos)
    u64 = Float64.(u32)
    u_dual = ForwardDiff.Dual.(u32, 1.0f0)
    r_dual = similar(u_dual)
    @test_throws r"^ArgumentError: residual!: u element type Float64 cannot be represented at model precision Float32" residual!(
        r32, mc32_pos, u64)
    @test r32 == fill(9.0f0, nc32)
    @test_throws r"^ArgumentError: residual!: u element type Float64 cannot be represented at model precision Float32" residual!(
        r64, mc32_pos, u64)
    @test r64 == fill(9.0, nc32)
    @test_throws r"^ArgumentError: residual!: u element type .*Dual.* cannot be represented at model precision Float32" residual!(
        r_dual, mc32_pos, u_dual)
    @test_throws r"^ArgumentError: jvp!: u element type Float64 cannot be represented at model precision Float32" jvp!(
        r64, mc32_pos, u64, u32)
    @test_throws r"^ArgumentError: jvp!: v element type Float64 cannot be represented at model precision Float32" jvp!(
        r64, mc32_pos, u32, u64)
    @test_throws r"^ArgumentError: jvp!: u element type .*Dual.* cannot be represented at model precision Float32" jvp!(
        r_dual, mc32_pos, u_dual, u_dual)

    # Wider output buffer works on active dissipative models
    m32_wide = ReducedMHD(fs32; de = 0.2f0, formulation = :reduced,
        dissipation = DoubleBracketDissipation(0.02f0))
    u_m = _make_smooth_state(m32_wide)
    v_m = copy(u_m) .* 0.5f0
    r_f32 = similar(u_m)
    r_f64 = Vector{Float64}(undef, length(u_m))
    jv_f32 = similar(u_m)
    jv_f64 = Vector{Float64}(undef, length(u_m))
    residual!(r_f32, m32_wide, u_m)
    residual!(r_f64, m32_wide, u_m)
    jvp!(jv_f32, m32_wide, u_m, v_m)
    jvp!(jv_f64, m32_wide, u_m, v_m)
    @test isapprox(r_f64, Float64.(r_f32); rtol = 8 * eps(Float32))
    @test isapprox(jv_f64, Float64.(jv_f32); rtol = 8 * eps(Float32))

    # Ideal nu == 0 preserves coupled ForwardDiff.Dual generality
    mc32_zero = ReducedMHD(fs32; de = 0.2f0, formulation = :coupled,
        dissipation = DoubleBracketDissipation(0.0f0))
    residual!(r_dual, mc32_zero, u_dual)
    @test eltype(r_dual) === eltype(u_dual)
    jvp!(r_dual, mc32_zero, u_dual, u_dual)
    @test eltype(r_dual) === eltype(u_dual)
end

@testset "Reduced and coupled residual equivalence and exact ForwardDiff JVP" begin
    rng = MersenneTwister(20260502)
    for T in (Float64, Float32)
        for (mk, bk, de, nu) in Iterators.product(
            (:uniform, :graded), (:periodic, :dirichlet),
            (zero(T), T(0.2)), (T(0.01), T(0.07))
        )
            fs = _get_space(T, mk, bk)
            diss = DoubleBracketDissipation(nu)
            m_red = ReducedMHD(fs; de = de, formulation = :reduced, dissipation = diss)
            m_cpl = ReducedMHD(fs; de = de, formulation = :coupled, dissipation = diss)
            m_cpl_ideal = ReducedMHD(fs; de = de, formulation = :coupled)

            # Build matching projected :coupled and :reduced states
            u_cpl = randn(rng, T, state_length(m_cpl)) .+ T(0.25)
            project_constraints!(u_cpl, m_cpl)
            lay_c = layout(m_cpl)
            lay_r = layout(m_red)
            uf = view(u_cpl, 1:length(lay_c))
            ω_c = field_view(uf, lay_c, :omega)
            ψ_c = field_view(uf, lay_c, :psi)
            j_c = field_view(uf, lay_c, :j)

            u_red = zeros(T, state_length(m_red))
            copyto!(field_view(u_red, lay_r, :omega), ω_c)
            ψ̄_r = field_view(u_red, lay_r, :psi_bar)
            if iszero(de)
                copyto!(ψ̄_r, ψ_c)
            else
                @. ψ̄_r = ψ_c + (de * de) * j_c
            end

            # Reduced vs coupled residual equivalence and unchanged algebraic blocks
            r_red = similar(u_red)
            r_cpl = similar(u_cpl)
            r_cpl_ideal = similar(u_cpl)
            residual!(r_red, m_red, u_red)
            residual!(r_cpl, m_cpl, u_cpl)
            residual!(r_cpl_ideal, m_cpl_ideal, u_cpl)

            @test eltype(r_red) === T
            @test eltype(r_cpl) === T

            rf = view(r_cpl, 1:length(lay_c))
            rf_ideal = view(r_cpl_ideal, 1:length(lay_c))
            @test isapprox(field_view(rf, lay_c, :omega),
                field_view(r_red, lay_r, :omega); rtol = 64 * eps(T))
            @test isapprox(field_view(rf, lay_c, :psi),
                field_view(r_red, lay_r, :psi_bar); rtol = 64 * eps(T))
            @test field_view(rf, lay_c, :phi) == field_view(rf_ideal, lay_c, :phi)
            @test field_view(rf, lay_c, :j) == field_view(rf_ideal, lay_c, :j)
            if has_gauge(m_cpl)
                @test r_cpl[end] == r_cpl_ideal[end]
            end

            # Exact ForwardDiff JVP comparison on both formulations across 2 directions
            for _ in 1:2
                v_red = randn(rng, T, state_length(m_red))
                jv_red = similar(v_red)
                jvp!(jv_red, m_red, u_red, v_red)
                jv_red_ad = _db_ad_jvp(m_red, u_red, v_red)
                @test eltype(jv_red) === T
                @test norm(jv_red - jv_red_ad) <= T(16) * eps(T) * norm(jv_red_ad)

                v_cpl = randn(rng, T, state_length(m_cpl))
                jv_cpl = similar(v_cpl)
                jv_cpl_ideal = similar(v_cpl)
                jvp!(jv_cpl, m_cpl, u_cpl, v_cpl)
                jvp!(jv_cpl_ideal, m_cpl_ideal, u_cpl, v_cpl)
                jv_cpl_ad = _db_ad_jvp(m_cpl, u_cpl, v_cpl)
                @test eltype(jv_cpl) === T
                @test norm(jv_cpl - jv_cpl_ad) <= T(16) * eps(T) * norm(jv_cpl_ad)

                # Algebraic constraint JVP blocks untouched by dissipation
                jf = view(jv_cpl, 1:length(lay_c))
                jf_ideal = view(jv_cpl_ideal, 1:length(lay_c))
                @test field_view(jf, lay_c, :phi) == field_view(jf_ideal, lay_c, :phi)
                @test field_view(jf, lay_c, :j) == field_view(jf_ideal, lay_c, :j)
                if has_gauge(m_cpl)
                    @test jv_cpl[end] == jv_cpl_ideal[end]
                end
            end
        end
    end
end

@testset "Pre-flight verify_structure, scale floors, and RawBracket must-fail control" begin
    rng = MersenneTwister(20260504)
    for T in (Float64, Float32)
        for (mk, bk, form, de) in Iterators.product(
            (:uniform, :graded), (:periodic, :dirichlet),
            (:reduced, :coupled), (zero(T), T(0.2))
        )
            fs = _get_space(T, mk, bk)
            is_per = bk === :periodic
            nu = T(0.1)
            m = ReducedMHD(fs; de = de, formulation = form,
                dissipation = DoubleBracketDissipation(nu))
            u = randn(rng, T, state_length(m)) .+ T(0.3)
            form === :coupled && project_constraints!(u, m)

            res = verify_structure(m, u)
            @test res.passed === true
            @test typeof(res.bracket_error) === T
            @test typeof(res.elliptic_error) === T
            @test typeof(res.jvp_error) === T
            expected_keys = is_per ?
                            (:energy, :magnetic_helicity, :psi_l2,
                :cross_helicity, :circulation) :
                            (:energy, :psi_l2, :cross_helicity)
            @test keys(res.invariant_errors) == expected_keys
            for v in values(res.invariant_errors)
                @test typeof(v) === T
                @test isfinite(v)
            end
            @test verify_structure(m, u; throw_on_failure = true).passed === true

            if mk === :uniform && form === :reduced && !iszero(de)
                m_ideal = ReducedMHD(fs; de = de, formulation = form)
                # Corrupted JVP caught by cubic Richardson check
                bad_jvp = _CorruptedDissipativeJVPModel(m)
                res_jvp = verify_structure(bad_jvp, u)
                @test res_jvp.passed === false
                @test res_jvp.jvp_error > T(1e-3)
                @test_throws AssertionError verify_structure(
                    bad_jvp, u; throw_on_failure = true)

                # Flipped dissipation sign (+nu -> -nu) caught by energy dissipation law
                flipped = _FlippedDissipationModel(m, m_ideal)
                res_flip = verify_structure(flipped, u)
                @test res_flip.jvp_error <= T(128) * eps(T)
                @test res_flip.invariant_errors.energy > T(1e-3)
                @test res_flip.passed === false
                @test_throws AssertionError verify_structure(
                    flipped, u; throw_on_failure = true)
            end
        end

        # Zero and constant states pass on both periodic and Dirichlet meshes without 0/0
        for (bk, form) in Iterators.product((:periodic, :dirichlet), (:reduced, :coupled))
            fs = _get_space(T, :uniform, bk)
            m_db = ReducedMHD(fs; de = T(0.2), formulation = form,
                dissipation = DoubleBracketDissipation(T(0.05)))
            for u_edge in (zeros(T, state_length(m_db)), ones(T, state_length(m_db)))
                form === :coupled && project_constraints!(u_edge, m_db)
                @test verify_structure(m_db, u_edge).passed === true
            end
        end

        # Scale sweep verifies stability under both small and large states
        fs_per = _get_space(T, :uniform, :periodic)
        m_sc = ReducedMHD(fs_per; de = T(0.2), formulation = :reduced,
            dissipation = DoubleBracketDissipation(T(0.01)))
        u_base = randn(rng, T, state_length(m_sc))
        exps = T === Float64 ? (-4, 0, 4) : (-2, 0, 2)
        for k in exps
            u_s = (T(10)^k) .* u_base
            @test verify_structure(m_sc, u_s).passed === true
        end

        # Subnormal cubic states floor h above the subnormal regime so Richardson refinement
        # stays accurate and rejects broken JVPs (both on ReducedMHD and linear+cubic models)
        u_sub = zeros(T, state_length(m_sc))
        u_sub[1] = nextfloat(zero(T))
        res_sub = verify_structure(m_sc, u_sub)
        @test res_sub.passed === true
        @test isfinite(res_sub.jvp_error)
        @test typeof(res_sub.jvp_error) === T
        res_sub_bad = verify_structure(_CorruptedDissipativeJVPModel(m_sc), u_sub)
        @test res_sub_bad.passed === false
        @test res_sub_bad.jvp_error > T(0.5)

        for n_lin in (1, 5)
            u_lin_sub = zeros(T, n_lin)
            u_lin_sub[1] = nextfloat(zero(T))
            res_lin_ok = verify_structure(
                _SubnormalLinearCubicModel{T}(n_lin, false), u_lin_sub)
            @test res_lin_ok.passed === true
            @test isfinite(res_lin_ok.jvp_error)
            @test typeof(res_lin_ok.jvp_error) === T
            @test res_lin_ok.jvp_error <= T(128) * eps(T)
            res_lin_bad = verify_structure(
                _SubnormalLinearCubicModel{T}(n_lin, true), u_lin_sub)
            @test res_lin_bad.passed === false
            @test res_lin_bad.jvp_error >= T(0.5)
        end
        res_fmin_ok = verify_structure(
            _SubnormalLinearCubicModel{T}(1, false), T[floatmin(T)])
        @test res_fmin_ok.passed === true
        res_fmin_bad = verify_structure(
            _SubnormalLinearCubicModel{T}(1, true), T[floatmin(T)])
        @test res_fmin_bad.passed === false
        @test res_fmin_bad.jvp_error >= T(0.5)

        # Near-floatmin quadratic negative controls: natural step keeps fd_scale = O(1),
        # and an enlarged subnormal step cannot mask a zero JVP behind an inflated fd_scale
        c_quad = T === Float64 ? ldexp(one(T), 1020) : ldexp(one(T), 124)
        u_quad = T[inv(c_quad)]
        res_quad_ok = verify_structure(_ScaledQuadraticModel{T}(c_quad, false), u_quad)
        @test res_quad_ok.passed === true
        @test res_quad_ok.jvp_error <= T(128) * eps(T)
        res_quad_bad = verify_structure(_ScaledQuadraticModel{T}(c_quad, true), u_quad)
        @test res_quad_bad.passed === false
        @test res_quad_bad.jvp_error >= T(0.5)
        u_quad_sub = T[ldexp(floatmin(T), T === Float64 ? -44 : -15)]
        res_quad_sub_ok = verify_structure(
            _ScaledQuadraticModel{T}(c_quad, false), u_quad_sub)
        @test res_quad_sub_ok.passed === true
        @test res_quad_sub_ok.jvp_error <= T(128) * eps(T)
        res_quad_sub_bad = verify_structure(
            _ScaledQuadraticModel{T}(c_quad, true), u_quad_sub)
        @test res_quad_sub_bad.passed === false
        @test res_quad_sub_bad.jvp_error >= T(0.5)

        # Overflow-free cubic Richardson check near floatmax(T)/2
        m_fmax = _NearFloatMaxCubicModel(T(0.3) * floatmax(T))
        res_fmax = verify_structure(m_fmax, T[one(T)])
        @test res_fmax.passed === true
        @test typeof(res_fmax.jvp_error) === T
        @test isfinite(res_fmax.jvp_error)

        # Half-step fd_scale_half and Richardson scale amplification in _verify_jvp
        m_half = _HalfStepScaleCubicModel{T}()
        res_half = verify_structure(m_half, T[zero(T)])
        @test res_half.passed === true
        @test typeof(res_half.jvp_error) === T
        @test verify_structure(m_half, T[zero(T)]; rtol = T(100) * eps(T)).passed === true

        # Inhomogeneous mult^4 atol scaling for cubic dissipative energy rate
        m_sc_ideal = ReducedMHD(fs_per; de = T(0.2), formulation = :reduced)
        m_sc_flip = _FlippedDissipationModel(m_sc, m_sc_ideal)
        u_unit = u_base ./ norm(u_base)
        dE_unit = T(2) * abs(_exact_db_energy_rate(m_sc, u_unit))
        mult_e = T === Float64 ? T(100) : T(20)
        u_scaled_e = mult_e .* u_unit
        atol_mid_e = dE_unit * (mult_e^3) * sqrt(mult_e)
        @test verify_structure(m_sc_flip, u_scaled_e; atol = atol_mid_e, rtol = zero(T)).passed ===
              false

        # Inhomogeneous mult^3 atol scaling for periodic circulation rate on dissipative model
        u_zm = copy(u_base)
        ψ̄_zm = field_view(u_zm, layout(m_sc), :psi_bar)
        ψ̄_zm .-= convert(T, dot(m_sc.iota, ψ̄_zm)) / m_sc.area
        u_zm ./= norm(u_zm)
        if abs(u_zm[1]) < T(0.1)
            u_zm[1] = T(0.5)
            u_zm ./= norm(u_zm)
        end
        alpha_c = T(0.2)
        m_circ = _CubicCirculationDriftModel(m_sc, alpha_c)
        c_rate_unit = abs(alpha_c * dot(u_zm, u_zm) * u_zm[1]) * m_sc.area
        mult_c = T === Float64 ? T(100) : T(30)
        u_scaled_c = mult_c .* u_zm
        atol_mid_c = c_rate_unit * (mult_c^2) * sqrt(mult_c)
        atol_hi_c = c_rate_unit * (mult_c^3) * T(10)
        @test verify_structure(m_circ, u_scaled_c; atol = atol_mid_c, rtol = zero(T)).passed ===
              false
        @test verify_structure(m_circ, u_scaled_c; atol = atol_hi_c, rtol = zero(T)).passed ===
              true

        # Double-bracket JVP and invariant residual scale floors
        for (bk, form, de) in Iterators.product(
            (:periodic, :dirichlet), (:reduced, :coupled), (zero(T), T(0.2))
        )
            fs = _get_space(T, :uniform, bk)
            m_id = ReducedMHD(fs; de = de, formulation = form)
            m_db = ReducedMHD(fs; de = de, formulation = form,
                dissipation = DoubleBracketDissipation(T(0.5)))
            u_fl = randn(rng, T, state_length(m_db)) .+ T(0.25)
            form === :coupled && project_constraints!(u_fl, m_db)
            u_fl ./= norm(u_fl)
            v_fl = randn(rng, T, state_length(m_db))
            v_fl ./= norm(v_fl)

            # JVP scale floor strictly increases with active dissipation
            jvp_fl_id = Magnetohydrodynamics._verify_jvp_scale_floor(m_id, u_fl, v_fl)
            jvp_fl_db = Magnetohydrodynamics._verify_jvp_scale_floor(m_db, u_fl, v_fl)
            @test typeof(jvp_fl_db) === T
            @test jvp_fl_db > jvp_fl_id

            # Invariant verification scale floors strictly increase when residuals cancel
            f_id = Magnetohydrodynamics._rmhd_verify_fields(
                m_id, u_fl; eval_model = _ZeroResidualModel(m_id))
            f_db = Magnetohydrodynamics._rmhd_verify_fields(
                m_db, u_fl; eval_model = _ZeroResidualModel(m_db))
            @test typeof(f_db.dE_expected) === T
            @test f_db.dE_expected < zero(T)
            @test f_db.l2_scale > f_id.l2_scale
            @test f_db.ch_scale > f_id.ch_scale
            @test f_db.e_scale > f_id.e_scale
            if bk === :periodic
                @test f_db.mh_scale > f_id.mh_scale
                @test f_db.c_scale > f_id.c_scale
            end
        end

        # Direct component-wise check on _dissipation_jvp_scale_floor and _dissipation_verify_terms
        m_fl_c = ReducedMHD(fs_per; de = T(0.2), formulation = :coupled,
            dissipation = DoubleBracketDissipation(T(0.5)))
        u_fl_c = _make_smooth_state(m_fl_c)
        v_fl_c = randn(rng, T, state_length(m_fl_c))
        lay_fc = layout(m_fl_c)
        uf_c = view(u_fl_c, 1:length(lay_fc))
        vf_c = view(v_fl_c, 1:length(lay_fc))
        ω_fc = field_view(uf_c, lay_fc, :omega)
        ψ_fc = field_view(uf_c, lay_fc, :psi)
        φ_fc = field_view(uf_c, lay_fc, :phi)
        j_fc = field_view(uf_c, lay_fc, :j)
        ψ̄_fc = ψ_fc .+ (m_fl_c.de * m_fl_c.de) .* j_fc
        δω_fc = field_view(vf_c, lay_fc, :omega)
        δψ_fc = field_view(vf_c, lay_fc, :psi)
        δφ_fc = field_view(vf_c, lay_fc, :phi)
        δj_fc = field_view(vf_c, lay_fc, :j)
        δψ̄_fc = δψ_fc .+ (m_fl_c.de * m_fl_c.de) .* δj_fc
        df_ω, df_ψ = Magnetohydrodynamics._dissipation_jvp_scale_floor(
            m_fl_c, ω_fc, ψ_fc, ψ̄_fc, φ_fc, j_fc, δω_fc, δψ_fc, δψ̄_fc, δφ_fc, δj_fc)
        @test typeof(df_ω) === T && df_ω > zero(T)
        @test typeof(df_ψ) === T && df_ψ > zero(T)
        dE_fc, dr_ω_fl, dr_ψ_fl = Magnetohydrodynamics._dissipation_verify_terms(
            m_fl_c, ω_fc, ψ_fc, ψ̄_fc, φ_fc, j_fc)
        @test typeof(dE_fc) === T && dE_fc < zero(T)
        @test typeof(dr_ω_fl) === T && dr_ω_fl > zero(T)
        @test typeof(dr_ψ_fl) === T && dr_ψ_fl > zero(T)

        # RawBracket must-fail control (p = 3, nq = 2) breaks Casimirs and energy identity
        fs_raw = _get_raw_space(T)
        for (form, de) in Iterators.product((:reduced, :coupled), (zero(T), T(0.2)))
            m_raw = ReducedMHD(fs_raw; de = de, formulation = form,
                bracket = RawBracket(fs_raw),
                dissipation = DoubleBracketDissipation(T(0.02)))
            u_raw = _make_smooth_state(m_raw)
            res_raw = verify_structure(m_raw, u_raw)
            @test res_raw.passed === false
            @test res_raw.bracket_error > T(1e-4)
            @test res_raw.invariant_errors.energy > T(1e-4)
            @test res_raw.invariant_errors.psi_l2 > T(1e-4)
            @test res_raw.invariant_errors.cross_helicity > T(1e-4)
        end
    end
end

@testset "Zero-allocation dissipative residual! and jvp!" begin
    # Skipped where a run forces --check-bounds=yes
    if Base.JLOptions().check_bounds != 1
        rng = MersenneTwister(20260503)
        for T in (Float64, Float32)
            lx, ly = T(2π), T(7)
            for (bk, bc) in ((:periodic, Periodic()), (:dirichlet, Dirichlet()))
                fs_small = _get_space(T, :uniform, bk)
                fs_large = FieldSpace(
                    BSplineBasis(UniformMesh(7, zero(T) .. lx), 2, bc) ⊗
                    BSplineBasis(UniformMesh(6, zero(T) .. ly), 2, bc)
                )
                for fs in (fs_small, fs_large)
                    for (form, de, nu) in Iterators.product(
                        (:reduced, :coupled), (zero(T), T(0.2)), (zero(T), T(0.01))
                    )
                        m = ReducedMHD(fs; de = de, formulation = form,
                            dissipation = DoubleBracketDissipation(nu))
                        n = state_length(m)
                        u = randn(rng, T, n)
                        v = randn(rng, T, n)
                        out = Vector{T}(undef, n)

                        @test min_allocated(collect, u) > 0
                        @test min_allocated(residual!, out, m, u) == 0
                        @test min_allocated(jvp!, out, m, u, v) == 0
                    end
                end
            end
        end
    else
        @test true
    end
end

@testset "Zero-dissipation bit-for-bit ideal equivalence and short-circuit" begin
    rng = MersenneTwister(20260501)
    for T in (Float64, Float32)
        for (mk, bk, form, de) in Iterators.product(
            (:uniform, :graded), (:periodic, :dirichlet),
            (:reduced, :coupled), (zero(T), T(0.2))
        )
            fs = _get_space(T, mk, bk)
            m_ideal = ReducedMHD(fs; de = de, formulation = form)
            m_zero = ReducedMHD(fs; de = de, formulation = form,
                dissipation = DoubleBracketDissipation(zero(T)))
            @test m_zero.db_work === nothing

            u = _make_smooth_state(m_ideal)
            v = randn(rng, T, state_length(m_ideal))
            r_ideal = similar(u)
            r_zero = similar(u)
            jv_ideal = similar(u)
            jv_zero = similar(u)

            residual!(r_ideal, m_ideal, u)
            residual!(r_zero, m_zero, u)
            jvp!(jv_ideal, m_ideal, u, v)
            jvp!(jv_zero, m_zero, u, v)

            @test r_zero == r_ideal
            @test jv_zero == jv_ideal
            @test eltype(r_zero) === T
            @test eltype(jv_zero) === T
        end

        # ImplicitMidpoint trajectory bit-for-bit equivalence at nu = 0
        dt = T(0.03)
        for (bk, de) in Iterators.product((:periodic, :dirichlet), (zero(T), T(0.2)))
            fs = _get_space(T, :uniform, bk)
            m_ideal = ReducedMHD(fs; de = de, formulation = :reduced)
            m_zero = ReducedMHD(fs; de = de, formulation = :reduced,
                dissipation = DoubleBracketDissipation(zero(T)))
            u = _make_smooth_state(m_ideal)
            c_ideal = init_integrator(m_ideal, ImplicitMidpoint(), u, dt)
            c_zero = init_integrator(m_zero, ImplicitMidpoint(), u, dt)
            u_ideal = copy(u)
            u_zero = copy(u)
            res_ideal = integrate!(u_ideal, c_ideal, 3)
            res_zero = integrate!(u_zero, c_zero, 3)
            @test res_ideal.converged && res_zero.converged
            @test res_zero == res_ideal
            @test u_zero == u_ideal
            @test eltype(u_zero) === T
            @test norm(u_zero - u) > zero(T)
        end
    end
end

@testset "Multi-step ImplicitMidpoint monotonic energy decay and Casimir conservation" begin
    for T in (Float64, Float32)
        tol = T === Float64 ? 1e-11 : 1.0f-4
        f_abstol = T === Float64 ? 1e-13 : 1.0f-6
        dt = T(0.05)
        nu = T(0.05)
        nsteps = 6

        for (mk, bk, form, de) in Iterators.product(
            (:uniform, :graded), (:periodic, :dirichlet),
            (:reduced, :coupled), (zero(T), T(0.2))
        )
            fs = _get_space(T, mk, bk)
            is_per = bk === :periodic
            m = ReducedMHD(fs; de = de, formulation = form,
                dissipation = DoubleBracketDissipation(nu))
            u = _make_smooth_state(m)
            inv0 = invariants(m, u)
            @test typeof(inv0.energy) === T
            E0 = inv0.energy
            @test E0 > zero(T)

            l2_scale = max(abs(inv0.psi_l2), one(T))
            ch_scale = max(abs(inv0.cross_helicity), one(T))
            mh_scale = max(abs(inv0.magnetic_helicity), one(T))
            c_scale = max(abs(inv0.circulation), one(T))

            cache = init_integrator(m, ImplicitMidpoint(), u, dt; f_abstol = f_abstol)

            u_prev = copy(u)
            E_prev = E0
            for _ in 1:nsteps
                step!(u, cache)
                @test eltype(u) === T
                @test norm(u - u_prev) > zero(T)

                inv_k = invariants(m, u)
                E_k = inv_k.energy
                # Monotonic energy decay within floating-point roundoff
                @test E_k <= E_prev + T(16) * eps(T) * E0

                # Exact discrete midpoint energy dissipation identity
                u_mid = (u_prev .+ u) ./ T(2)
                dE_expected = dt * _exact_db_energy_rate(m, u_mid)
                @test dE_expected < zero(T)
                @test abs((E_k - E_prev) - dE_expected) <= tol * max(E0, one(T))

                # Casimir conservation
                @test abs(inv_k.psi_l2 - inv0.psi_l2) / l2_scale <= tol
                @test abs(inv_k.cross_helicity - inv0.cross_helicity) / ch_scale <= tol
                if is_per
                    @test abs(inv_k.magnetic_helicity - inv0.magnetic_helicity) /
                          mh_scale <= tol
                    @test abs(inv_k.circulation - inv0.circulation) / c_scale <= tol
                end

                copyto!(u_prev, u)
                E_prev = E_k
            end

            # Strict net energy dissipation over the trajectory
            @test E_prev < E0 * (one(T) - T(1e-4))
        end

        # RawBracket multi-step must-fail control: Casimirs and energy identity drift loudly
        fs_raw = _get_raw_space(T)
        m_raw = ReducedMHD(fs_raw; de = T(0.2), formulation = :reduced,
            bracket = RawBracket(fs_raw),
            dissipation = DoubleBracketDissipation(T(0.05)))
        u_raw = _make_smooth_state(m_raw)
        inv_raw0 = invariants(m_raw, u_raw)
        dt_raw = T(0.02)
        cache_raw = init_integrator(m_raw, ImplicitMidpoint(), u_raw, dt_raw;
            f_abstol = f_abstol)
        u_raw_prev = copy(u_raw)
        max_casimir_drift = zero(T)
        max_energy_id_err = zero(T)
        for _ in 1:5
            step!(u_raw, cache_raw)
            @test eltype(u_raw) === T
            inv_k = invariants(m_raw, u_raw)
            u_mid = (u_raw_prev .+ u_raw) ./ T(2)
            dE_exp = dt_raw * _exact_db_energy_rate(m_raw, u_mid)
            max_energy_id_err = max(max_energy_id_err,
                abs((inv_k.energy - invariants(m_raw, u_raw_prev).energy) - dE_exp))
            max_casimir_drift = max(max_casimir_drift,
                abs(inv_k.psi_l2 - inv_raw0.psi_l2) / max(abs(inv_raw0.psi_l2), one(T)),
                abs(inv_k.cross_helicity - inv_raw0.cross_helicity) /
                max(abs(inv_raw0.cross_helicity), one(T)))
            copyto!(u_raw_prev, u_raw)
        end
        @test typeof(max_casimir_drift) === T
        @test typeof(max_energy_id_err) === T
        @test max_casimir_drift > T(1e-4)
        @test max_energy_id_err > T(1e-5)
    end
end

@testset "ChaconPreconditioner with dissipative ReducedMHD" begin
    for T in (Float64, Float32)
        for (bk, form, de) in Iterators.product(
            (:periodic, :dirichlet), (:reduced, :coupled), (zero(T), T(0.2))
        )
            fs = _get_space(T, :uniform, bk)
            m_pc = ReducedMHD(fs; de = de, formulation = form,
                dissipation = DoubleBracketDissipation(T(0.02)))
            pc = ChaconPreconditioner(m_pc)
            @test pc isa ChaconPreconditioner
            u0_pc = _make_smooth_state(m_pc)
            cache_pc = init_integrator(m_pc, ImplicitMidpoint(), u0_pc, T(0.05))
            GeometricSolvers.refresh!(
                pc, cache_pc.solver.prob, u0_pc, u0_pc, cache_pc.params)
            z_pc = similar(u0_pc)
            GeometricSolvers.apply_preconditioner!(z_pc, pc, u0_pc)
            @test eltype(z_pc) === T
            @test all(isfinite, z_pc)
            @test norm(z_pc) > zero(T)
        end
    end
end
