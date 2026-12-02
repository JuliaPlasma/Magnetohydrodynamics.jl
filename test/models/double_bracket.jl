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

_db_alloc_collect(a) = (collect(a); @allocated collect(a))
function _db_alloc_residual!(out::O, model::M, u::U) where {O, M, U}
    residual!(out, model, u)
    return @allocated residual!(out, model, u)
end
function _db_alloc_jvp!(out::O, model::M, u::U, v::V) where {O, M, U, V}
    jvp!(out, model, u, v)
    return @allocated jvp!(out, model, u, v)
end

# Tag-preserving linear solve for ForwardDiff.Dual matrices using PoissonSolvers.
function _db_solve_linear_dual(
        solver, rhs::AbstractMatrix{ForwardDiff.Dual{Tag, T, N}}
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

function _db_residual_dual(model::ReducedMHD{T, :reduced}, u::AbstractVector) where {T}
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
        r_ω = r_ω .+ nu .* (bracket(model.bracket, ω, Z1) .+ bracket(model.bracket, ψ̄, Z2))
        r_ψ̄ = r_ψ̄ .+ nu .* bracket(model.bracket, ψ̄, Z1)
    end
    return vcat(vec(r_ω), vec(r_ψ̄))
end

function _db_residual_dual(model::ReducedMHD{T, :coupled}, u::AbstractVector) where {T}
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
        r_ω = r_ω .+ nu .* (bracket(model.bracket, ω, Z1) .+ bracket(model.bracket, ψ̄, Z2))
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

struct _DBJVPTag end

function _db_ad_jvp(model::ReducedMHD{T}, u::Vector{T}, v::Vector{T}) where {T}
    u_dual = [ForwardDiff.Dual{_DBJVPTag}(u[i], v[i]) for i in eachindex(u, v)]
    r_dual = _db_residual_dual(model, u_dual)
    return T[ForwardDiff.partials(r_dual[i], 1) for i in eachindex(r_dual)]
end

function _make_smooth_state(model::ReducedMHD{T}) where {T}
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
function _exact_db_energy_rate(model::ReducedMHD{T}, u::Vector{T}) where {T}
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

    # Rejected nu inputs (negative, non-finite, Bool, non-Real, overflow, positive underflow)
    for bad in (-1, -0.01, -1.0f-5, -nextfloat(0.0), -nextfloat(0.0f0),
        NaN, NaN32, Inf, -Inf, Inf32, -Inf32, true, false, "0.01", :nu, nothing, 1.0 +
                                                                                 0.0im)
        @test_throws r"^ArgumentError: DoubleBracketDissipation: nu must be a finite Real >= 0" DoubleBracketDissipation(bad)
        @test_throws r"^ArgumentError: DoubleBracketDissipation: nu must be a finite Real >= 0" DoubleBracketDissipation{Float64}(bad)
    end
    @test_throws r"^ArgumentError: DoubleBracketDissipation: nu overflows in Float32" DoubleBracketDissipation{Float32}(1e40)
    @test_throws r"^ArgumentError: DoubleBracketDissipation: nu overflows in Float32" DoubleBracketDissipation{Float32}(floatmax(Float64))
    @test_throws r"^ArgumentError: DoubleBracketDissipation: positive nu underflows to zero in Float32" DoubleBracketDissipation{Float32}(1e-50)
    @test_throws r"^ArgumentError: DoubleBracketDissipation: positive nu underflows to zero in Float32" DoubleBracketDissipation{Float32}(floatmin(Float64))
    @test_throws r"^ArgumentError: DoubleBracketDissipation: positive nu underflows to zero in Float64" DoubleBracketDissipation{Float64}(big"1e-400")

    # Attachment to ReducedMHD
    for T in (Float64, Float32)
        B = BSplineBasis(UniformMesh(5, zero(T) .. T(2π)), 2, Periodic()) ⊗
            BSplineBasis(UniformMesh(5, zero(T) .. T(2π)), 2, Periodic())
        fs = FieldSpace(B)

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

        # Unsupported dissipation values rejected
        for bad_d in (_UnsupportedDissipation(), 0.01, :double_bracket, true)
            @test_throws r"^ArgumentError: ReducedMHD: unsupported dissipation" ReducedMHD(
                fs; dissipation = bad_d)
        end
    end

    # Precision overflow / positive underflow when attaching to ReducedMHD
    B32 = BSplineBasis(UniformMesh(5, 0.0f0 .. Float32(2π)), 2, Periodic()) ⊗
          BSplineBasis(UniformMesh(5, 0.0f0 .. Float32(2π)), 2, Periodic())
    fs32 = FieldSpace(B32)
    @test_throws r"^ArgumentError: ReducedMHD: dissipation nu overflows in Float32" ReducedMHD(
        fs32; dissipation = DoubleBracketDissipation(1e40))
    @test_throws r"^ArgumentError: ReducedMHD: positive dissipation nu underflows to zero in Float32" ReducedMHD(
        fs32; dissipation = DoubleBracketDissipation(1e-50))

    B64 = BSplineBasis(UniformMesh(5, 0.0 .. 2π), 2, Periodic()) ⊗
          BSplineBasis(UniformMesh(5, 0.0 .. 2π), 2, Periodic())
    fs64 = FieldSpace(B64)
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

    # ChaconPreconditioner works cleanly with dissipative ReducedMHD
    for T in (Float64, Float32)
        B = BSplineBasis(UniformMesh(5, zero(T) .. T(2π)), 2, Periodic()) ⊗
            BSplineBasis(UniformMesh(5, zero(T) .. T(2π)), 2, Periodic())
        fs = FieldSpace(B)
        for form in (:reduced, :coupled), de in (zero(T), T(0.2))

            m_db = ReducedMHD(fs; de = de, formulation = form,
                dissipation = DoubleBracketDissipation(T(0.02)))
            pc = ChaconPreconditioner(m_db)
            @test pc isa ChaconPreconditioner
        end
    end
    B_pc = BSplineBasis(UniformMesh(5, 0.0 .. 2π), 2, Periodic()) ⊗
           BSplineBasis(UniformMesh(5, 0.0 .. 2π), 2, Periodic())
    fs_pc = FieldSpace(B_pc)
    for form in (:reduced, :coupled)
        m_pc = ReducedMHD(fs_pc; de = 0.2, formulation = form,
            dissipation = DoubleBracketDissipation(0.02))
        pc = ChaconPreconditioner(m_pc)
        u0_pc = _make_smooth_state(m_pc)
        cache_pc = init_integrator(m_pc, ImplicitMidpoint(), u0_pc, 0.05)
        GeometricSolvers.refresh!(
            pc, cache_pc.solver.prob, u0_pc, u0_pc, cache_pc.params)
        z_pc = similar(u0_pc)
        GeometricSolvers.apply_preconditioner!(z_pc, pc, u0_pc)
        @test eltype(z_pc) === Float64
        @test all(isfinite, z_pc)
        @test norm(z_pc) > 0.0
    end
end

@testset "Zero-dissipation bit-for-bit ideal equivalence and short-circuit" begin
    rng = MersenneTwister(20260501)
    for T in (Float64, Float32)
        B_per = BSplineBasis(UniformMesh(5, zero(T) .. T(2π)), 2, Periodic()) ⊗
                BSplineBasis(UniformMesh(5, zero(T) .. T(2π)), 2, Periodic())
        B_dir = BSplineBasis(UniformMesh(5, zero(T) .. one(T)), 2, Dirichlet()) ⊗
                BSplineBasis(UniformMesh(5, zero(T) .. T(1.2)), 2, Dirichlet())
        bases_z = T === Float64 ? (B_per, B_dir) : (B_per,)
        for B in bases_z
            fs = FieldSpace(B)
            for form in (:reduced, :coupled), de in (zero(T), T(0.2))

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
        end

        # ImplicitMidpoint trajectory bit-for-bit equivalence at nu = 0
        fs_per = FieldSpace(B_per)
        dt = T(0.03)
        m_ideal = ReducedMHD(fs_per; de = T(0.2), formulation = :reduced)
        m_zero = ReducedMHD(fs_per; de = T(0.2), formulation = :reduced,
            dissipation = DoubleBracketDissipation(zero(T)))
        u = _make_smooth_state(m_ideal)
        c_ideal = init_integrator(m_ideal, ImplicitMidpoint(), u, dt)
        c_zero = init_integrator(m_zero, ImplicitMidpoint(), u, dt)
        u_ideal = integrate!(copy(u), c_ideal, 3)
        u_zero = integrate!(copy(u), c_zero, 3)
        @test u_zero == u_ideal
    end
end

@testset "Reduced and coupled residual equivalence and exact ForwardDiff JVP" begin
    rng = MersenneTwister(20260502)
    for T in (Float64, Float32)
        B_per_unif = BSplineBasis(UniformMesh(5, zero(T) .. T(1.3)), 2, Periodic()) ⊗
                     BSplineBasis(UniformMesh(6, zero(T) .. T(1.7)), 3, Periodic())
        B_per_grad = BSplineBasis(GradedMesh(5, zero(T) .. T(1.3)), 2, Periodic()) ⊗
                     BSplineBasis(GradedMesh(5, zero(T) .. T(1.7)), 2, Periodic())
        B_dir_unif = BSplineBasis(UniformMesh(5, zero(T) .. one(T)), 2, Dirichlet()) ⊗
                     BSplineBasis(UniformMesh(6, zero(T) .. T(1.2)), 2, Dirichlet())

        bases = T === Float64 ? (B_per_unif, B_per_grad, B_dir_unif) :
                (B_per_unif, B_dir_unif)
        for B in bases
            fs = FieldSpace(B)
            for de in (zero(T), T(0.2)), nu in (T(0.01), T(0.07))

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
end

@testset "Zero-allocation dissipative residual! and jvp!" begin
    # Skipped where a run forces --check-bounds=yes
    if Base.JLOptions().check_bounds != 1
        rng = MersenneTwister(20260503)
        for T in (Float64, Float32)
            for (nx, ny) in ((6, 6), (8, 7))
                B = BSplineBasis(UniformMesh(nx, zero(T) .. T(2π)), 2, Periodic()) ⊗
                    BSplineBasis(UniformMesh(ny, zero(T) .. T(2π)), 2, Periodic())
                fs = FieldSpace(B)
                for form in (:reduced, :coupled), de in (zero(T), T(0.2)),
                    nu in (zero(T), T(0.01))
                    m = ReducedMHD(fs; de = de, formulation = form,
                        dissipation = DoubleBracketDissipation(nu))
                    n = state_length(m)
                    u = randn(rng, T, n)
                    v = randn(rng, T, n)
                    out = Vector{T}(undef, n)

                    @test _db_alloc_collect(u) > 0
                    @test _db_alloc_residual!(out, m, u) == 0
                    @test _db_alloc_jvp!(out, m, u, v) == 0
                end
            end
        end
    else
        @test true
    end
end

@testset "Pre-flight verify_structure and RawBracket must-fail control" begin
    rng = MersenneTwister(20260504)
    for T in (Float64, Float32)
        B_per = BSplineBasis(UniformMesh(6, zero(T) .. T(1.3)), 2, Periodic()) ⊗
                BSplineBasis(UniformMesh(6, zero(T) .. T(1.7)), 3, Periodic())
        B_dir = BSplineBasis(UniformMesh(5, zero(T) .. one(T)), 2, Dirichlet()) ⊗
                BSplineBasis(UniformMesh(6, zero(T) .. T(1.2)), 2, Dirichlet())
        B_per_grad = BSplineBasis(GradedMesh(5, zero(T) .. T(1.3)), 2, Periodic()) ⊗
                     BSplineBasis(GradedMesh(5, zero(T) .. T(1.7)), 2, Periodic())

        B_dir_grad = BSplineBasis(GradedMesh(5, zero(T) .. one(T)), 2, Dirichlet()) ⊗
                     BSplineBasis(GradedMesh(5, zero(T) .. T(1.2)), 2, Dirichlet())

        v_cases = T === Float64 ?
                  ((B_per, true, true), (B_dir, false, true),
            (B_per_grad, true, false), (B_dir_grad, false, false)) :
                  ((B_per, true, true), (B_dir, false, true))
        for (B, is_per, check_wrappers) in v_cases
            fs = FieldSpace(B)
            forms_v = (B === B_dir_grad) ? (:reduced,) : (:reduced, :coupled)
            for form in forms_v, de in (zero(T), T(0.2))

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

                if check_wrappers && !iszero(de) &&
                   ((T === Float64 && is_per) ||
                    (T === Float32 && !is_per && form === :reduced))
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
        end

        # Zero and constant states pass without 0/0 or cubic Richardson false-FAIL
        fs_per = FieldSpace(B_per)
        for form in (:reduced, :coupled)
            m_db = ReducedMHD(fs_per; de = T(0.2), formulation = form,
                dissipation = DoubleBracketDissipation(T(0.05)))
            for u_edge in (zeros(T, state_length(m_db)), ones(T, state_length(m_db)))
                form === :coupled && project_constraints!(u_edge, m_db)
                @test verify_structure(m_db, u_edge).passed === true
            end
        end

        # Scale sweep verifies stability under both small and large states
        m_sc = ReducedMHD(fs_per; de = T(0.2), formulation = :reduced,
            dissipation = DoubleBracketDissipation(T(0.01)))
        u_base = randn(rng, T, state_length(m_sc))
        exps = T === Float64 ? (-4, 0, 4) : (-2, 0, 2)
        for k in exps
            u_s = (T(10)^k) .* u_base
            @test verify_structure(m_sc, u_s).passed === true
        end

        # Inhomogeneous mult^4 atol scaling for cubic dissipative energy rate
        if T === Float64
            m_sc_ideal = ReducedMHD(fs_per; de = 0.2, formulation = :reduced)
            m_sc_flip = _FlippedDissipationModel(m_sc, m_sc_ideal)
            u_unit = u_base ./ norm(u_base)
            # On unit state, dE_flip_err = 2 * |dE_expected(u_unit)|
            dE_unit = 2 * abs(_exact_db_energy_rate(m_sc, u_unit))
            # Scale by mult = 100: ideal scaling gives mult^3 = 1e6, cubic scaling gives mult^4 = 1e8.
            # Set atol strictly between dE_unit * 1e6 and dE_unit * 1e8 with rtol = 0.
            u_100 = 100.0 .* u_unit
            atol_mid = dE_unit * 1e7
            @test verify_structure(m_sc_flip, u_100; atol = atol_mid, rtol = 0.0).passed ===
                  false
        end

        # RawBracket must-fail control (p = 3, nq = 2) breaks Casimirs and energy identity
        B_raw = BSplineBasis(UniformMesh(7, zero(T) .. T(1.3)), 3, Periodic()) ⊗
                BSplineBasis(UniformMesh(8, zero(T) .. T(1.7)), 3, Periodic())
        fs_raw = FieldSpace(B_raw; nq = 2)
        raw_forms = T === Float64 ? (:reduced, :coupled) : (:reduced,)
        for de in (zero(T), T(0.2)), form in raw_forms

            m_raw = ReducedMHD(fs_raw; de = de, formulation = form,
                bracket = RawBracket(fs_raw),
                dissipation = DoubleBracketDissipation(T(0.02)))
            u_raw = randn(rng, T, state_length(m_raw))
            form === :coupled && project_constraints!(u_raw, m_raw)
            res_raw = verify_structure(m_raw, u_raw)
            @test res_raw.passed === false
            @test res_raw.bracket_error > T(1e-4)
            @test res_raw.invariant_errors.energy > T(1e-4)
            @test res_raw.invariant_errors.psi_l2 > T(1e-4)
            @test res_raw.invariant_errors.cross_helicity > T(1e-4)
        end
    end
end

@testset "Multi-step ImplicitMidpoint monotonic energy decay and Casimir conservation" begin
    for T in (Float64, Float32)
        tol = T === Float64 ? 1e-11 : 1.0f-4
        f_abstol = T === Float64 ? 1e-13 : 1.0f-6
        dt = T(0.05)
        nu = T(0.05)
        nsteps = 8

        cases = if T === Float64
            (
                (
                    BSplineBasis(UniformMesh(5, zero(T) .. T(2π)), 2, Periodic()) ⊗
                    BSplineBasis(UniformMesh(5, zero(T) .. T(2π)), 2, Periodic()),
                    true, (:reduced, :coupled), (zero(T), T(0.2))),
                (
                    BSplineBasis(GradedMesh(5, zero(T) .. T(2π)), 2, Periodic()) ⊗
                    BSplineBasis(GradedMesh(5, zero(T) .. T(2π)), 2, Periodic()),
                    true, (:reduced,), (zero(T), T(0.2))),
                (
                    BSplineBasis(UniformMesh(5, zero(T) .. T(2π)), 2, Dirichlet()) ⊗
                    BSplineBasis(UniformMesh(5, zero(T) .. T(2π)), 2, Dirichlet()),
                    false, (:reduced, :coupled), (zero(T), T(0.2)))
            )
        else
            (
                (
                    BSplineBasis(UniformMesh(5, zero(T) .. T(2π)), 2, Periodic()) ⊗
                    BSplineBasis(UniformMesh(5, zero(T) .. T(2π)), 2, Periodic()),
                    true, (:reduced, :coupled), (zero(T), T(0.2))),
                (
                    BSplineBasis(UniformMesh(5, zero(T) .. T(2π)), 2, Dirichlet()) ⊗
                    BSplineBasis(UniformMesh(5, zero(T) .. T(2π)), 2, Dirichlet()),
                    false, (:reduced,), (zero(T), T(0.2)))
            )
        end

        for (B, is_per, forms, des) in cases
            fs = FieldSpace(B)
            for form in forms, de in des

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

                cache = init_integrator(m, ImplicitMidpoint(), u, dt;
                    f_abstol = f_abstol)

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
        end
    end

    # RawBracket multi-step must-fail control: Casimirs and energy identity drift loudly
    B_raw = BSplineBasis(UniformMesh(6, 0.0 .. 2π), 3, Periodic()) ⊗
            BSplineBasis(UniformMesh(6, 0.0 .. 2π), 3, Periodic())
    fs_raw = FieldSpace(B_raw; nq = 2)
    m_raw = ReducedMHD(fs_raw; de = 0.2, formulation = :reduced,
        bracket = RawBracket(fs_raw),
        dissipation = DoubleBracketDissipation(0.05))
    u_raw = _make_smooth_state(m_raw)
    inv_raw0 = invariants(m_raw, u_raw)
    cache_raw = init_integrator(m_raw, ImplicitMidpoint(), u_raw, 0.02;
        f_abstol = 1e-13)
    u_raw_prev = copy(u_raw)
    max_casimir_drift = 0.0
    max_energy_id_err = 0.0
    for _ in 1:5
        step!(u_raw, cache_raw)
        inv_k = invariants(m_raw, u_raw)
        u_mid = 0.5 .* (u_raw_prev .+ u_raw)
        dE_exp = 0.02 * _exact_db_energy_rate(m_raw, u_mid)
        max_energy_id_err = max(max_energy_id_err,
            abs((inv_k.energy - invariants(m_raw, u_raw_prev).energy) - dE_exp))
        max_casimir_drift = max(max_casimir_drift,
            abs(inv_k.psi_l2 - inv_raw0.psi_l2) / max(abs(inv_raw0.psi_l2), 1.0),
            abs(inv_k.cross_helicity - inv_raw0.cross_helicity) /
            max(abs(inv_raw0.cross_helicity), 1.0))
        copyto!(u_raw_prev, u_raw)
    end
    @test max_casimir_drift > 1e-4
    @test max_energy_id_err > 1e-5
end
