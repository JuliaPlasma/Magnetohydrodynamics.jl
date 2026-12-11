using Test
using LinearAlgebra
using Random
using SparseArrays
using ForwardDiff
using SimpleSplines
using PoissonSolvers
using GeometricBase
using Magnetohydrodynamics

struct ZeroBasedVector{T} <: AbstractVector{T}
    data::Vector{T}
end
Base.size(v::ZeroBasedVector) = size(v.data)
Base.axes(v::ZeroBasedVector) = (0:(length(v.data) - 1),)
Base.getindex(v::ZeroBasedVector, i::Int) = v.data[i + 1]
Base.setindex!(v::ZeroBasedVector, x, i::Int) = (v.data[i + 1] = x)

struct CorruptedJVPModel{M <: AbstractFieldModel} <: AbstractFieldModel
    inner::M
end
Magnetohydrodynamics.field_space(m::CorruptedJVPModel) = field_space(m.inner)
Magnetohydrodynamics.layout(m::CorruptedJVPModel) = layout(m.inner)
Magnetohydrodynamics.state_length(m::CorruptedJVPModel) = state_length(m.inner)
Magnetohydrodynamics.has_gauge(m::CorruptedJVPModel) = has_gauge(m.inner)
function Magnetohydrodynamics.mass_apply!(out, m::CorruptedJVPModel, u)
    mass_apply!(out, m.inner, u)
end
Magnetohydrodynamics.residual!(r, m::CorruptedJVPModel, u) = residual!(r, m.inner, u)
GeometricBase.invariants(m::CorruptedJVPModel, u) = invariants(m.inner, u)
function Magnetohydrodynamics.jvp!(Jv, m::CorruptedJVPModel, u, v)
    jvp!(Jv, m.inner, u, v)
    T = eltype(Jv)
    Jv .*= T(1.25)
    Jv .+= T(0.1) .* v
    return Jv
end

struct ZeroJVPModel{M <: AbstractFieldModel} <: AbstractFieldModel
    inner::M
end
Magnetohydrodynamics.field_space(m::ZeroJVPModel) = field_space(m.inner)
Magnetohydrodynamics.layout(m::ZeroJVPModel) = layout(m.inner)
Magnetohydrodynamics.state_length(m::ZeroJVPModel) = state_length(m.inner)
Magnetohydrodynamics.has_gauge(m::ZeroJVPModel) = has_gauge(m.inner)
Magnetohydrodynamics.mass_apply!(out, m::ZeroJVPModel, u) = mass_apply!(out, m.inner, u)
Magnetohydrodynamics.residual!(r, m::ZeroJVPModel, u) = residual!(r, m.inner, u)
GeometricBase.invariants(m::ZeroJVPModel, u) = invariants(m.inner, u)
Magnetohydrodynamics.jvp!(Jv, m::ZeroJVPModel, u, v) = (fill!(Jv, zero(eltype(Jv))); Jv)

struct ScaledJVPModel{M <: AbstractFieldModel, S} <: AbstractFieldModel
    inner::M
    factor::S
end
Magnetohydrodynamics.field_space(m::ScaledJVPModel) = field_space(m.inner)
Magnetohydrodynamics.layout(m::ScaledJVPModel) = layout(m.inner)
Magnetohydrodynamics.state_length(m::ScaledJVPModel) = state_length(m.inner)
Magnetohydrodynamics.has_gauge(m::ScaledJVPModel) = has_gauge(m.inner)
Magnetohydrodynamics.mass_apply!(out, m::ScaledJVPModel, u) = mass_apply!(out, m.inner, u)
Magnetohydrodynamics.residual!(r, m::ScaledJVPModel, u) = residual!(r, m.inner, u)
GeometricBase.invariants(m::ScaledJVPModel, u) = invariants(m.inner, u)
function Magnetohydrodynamics.jvp!(Jv, m::ScaledJVPModel, u, v)
    jvp!(Jv, m.inner, u, v)
    Jv .*= m.factor
    return Jv
end

@noinline _alloc_collect(a) = (collect(a); @allocated collect(a))
@noinline _alloc_field_space(model::M) where {M} = (
    field_space(model); @allocated field_space(model))
@noinline _alloc_eltype(model::M) where {M} = (eltype(model); @allocated eltype(model))
@noinline function _alloc_mass!(out::O, model::M, u::U) where {O, M, U}
    mass_apply!(out, model, u)
    return @allocated mass_apply!(out, model, u)
end
@noinline function _alloc_residual!(out::O, model::M, u::U) where {O, M, U}
    residual!(out, model, u)
    return @allocated residual!(out, model, u)
end
@noinline function _alloc_jvp!(out::O, model::M, u::U, v::V) where {O, M, U, V}
    jvp!(out, model, u, v)
    return @allocated jvp!(out, model, u, v)
end
@noinline function _alloc_project!(u::U, model::M) where {U, M}
    project_constraints!(u, model)
    return @allocated project_constraints!(u, model)
end

# ForwardDiff helper for :reduced residual, applying PoissonSolvers linear solves
# separately to primal and partial parts while preserving the ForwardDiff.Tag.
function _solve_linear_dual(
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

function _reduced_residual_dual(@nospecialize(model), u::AbstractVector)
    lay = layout(model)
    ω = field_view(u, lay, :omega)
    ψ̄ = field_view(u, lay, :psi_bar)

    M1, K1 = model.M1, model.K1
    M2T, K2T = model.M2T, model.K2T
    Mω = M1 * ω * M2T
    φ = _solve_linear_dual(model.poisson_solver, Mω)
    if model.helmholtz_solver === nothing
        ψ = ψ̄
        Kψ = K1 * ψ * M2T + M1 * ψ * K2T
    elseif model.periodic
        ψ_mean = sum(model.iota .* ψ̄) / model.area
        ψ_osc_in = ψ̄ .- ψ_mean
        Mψ̄ = M1 * ψ_osc_in * M2T
        ψ_osc = _solve_linear_dual(model.helmholtz_solver, Mψ̄)
        Kψ = K1 * ψ_osc * M2T + M1 * ψ_osc * K2T
        ψ = ψ_osc .+ ψ_mean
    else
        Mψ̄ = M1 * ψ̄ * M2T
        ψ = _solve_linear_dual(model.helmholtz_solver, Mψ̄)
        Kψ = K1 * ψ * M2T + M1 * ψ * K2T
    end
    j = _solve_linear_dual(model.mass_solver, Kψ)

    r_ω = bracket(model.bracket, ω, φ) .+ bracket(model.bracket, ψ, j)
    r_ψ̄ = bracket(model.bracket, ψ̄, φ)
    return vcat(vec(r_ω), vec(r_ψ̄))
end

struct _RMHDJVPTag end

function _ad_jvp_coupled(@nospecialize(model), u::Vector{T}, v::Vector{T}) where {T}
    u_dual = [ForwardDiff.Dual{_RMHDJVPTag}(u[i], v[i]) for i in eachindex(u, v)]
    r_dual = similar(u_dual)
    residual!(r_dual, model, u_dual)
    return T[ForwardDiff.partials(r_dual[i], 1) for i in eachindex(r_dual)]
end

function _ad_jvp_reduced(@nospecialize(model), u::Vector{T}, v::Vector{T}) where {T}
    u_dual = [ForwardDiff.Dual{_RMHDJVPTag}(u[i], v[i]) for i in eachindex(u, v)]
    r_dual = _reduced_residual_dual(model, u_dual)
    return T[ForwardDiff.partials(r_dual[i], 1) for i in eachindex(r_dual)]
end

# Compute exact semi-discrete relative invariant drift rates for a ReducedMHD model on state u.
function _semi_discrete_invariant_drifts(@nospecialize(model), u::AbstractVector{T}) where {T}
    m = isempty(u) ? zero(T) : maximum(abs, u)
    if iszero(m)
        z = zero(T)
        return (; energy = z, magnetic_helicity = z, psi_l2 = z,
            cross_helicity = z, circulation = z)
    end
    u_m = Vector{T}(u) ./ m
    u_vec = u_m ./ norm(u_m)
    iu = invariants(model, u_vec)

    r = similar(u_vec)
    residual!(r, model, u_vec)
    lay = layout(model)
    sz = size(field_space(model)[:omega])
    M1, K1, M2T, K2T = model.M1, model.K1, model.M2T, model.K2T
    half = inv(convert(T, 2))
    two = convert(T, 2)

    if model.formulation === :reduced
        r_ω = field_view(r, lay, :omega)
        r_ψ = field_view(r, lay, :psi_bar)
        ω = field_view(u_vec, lay, :omega)
        ψ̄ = field_view(u_vec, lay, :psi_bar)
        φ = Matrix{T}(undef, sz...)
        PoissonSolvers.solve!(φ, model.poisson_solver, M1 * ω * M2T)
        if model.helmholtz_solver === nothing
            ψ_osc = model.periodic ? (ψ̄ .- (dot(model.iota, ψ̄) / model.area)) : copy(ψ̄)
        else
            ψ_in = model.periodic ? (ψ̄ .- (dot(model.iota, ψ̄) / model.area)) : ψ̄
            ψ_osc = Matrix{T}(undef, sz...)
            PoissonSolvers.solve!(ψ_osc, model.helmholtz_solver, M1 * ψ_in * M2T)
        end
        Kψ_osc = K1 * ψ_osc * M2T + M1 * ψ_osc * K2T
        j = Matrix{T}(undef, sz...)
        PoissonSolvers.solve!(j, model.mass_solver, Kψ_osc)
    else
        nf = length(lay)
        uf_in = view(u_vec, 1:nf)
        rf = view(r, 1:nf)
        r_ω = field_view(rf, lay, :omega)
        r_ψ = field_view(rf, lay, :psi)
        ω = field_view(uf_in, lay, :omega)
        ψ = field_view(uf_in, lay, :psi)
        φ = field_view(uf_in, lay, :phi)
        j = field_view(uf_in, lay, :j)
        ψ̄ = iszero(model.de) ? copy(ψ) : (ψ .+ (model.de * model.de) .* j)
        ψ_osc = model.periodic ? (ψ .- (dot(model.iota, ψ) / model.area)) : copy(ψ)
        Kψ_osc = K1 * ψ_osc * M2T + M1 * ψ_osc * K2T
    end

    ω̇ = Matrix{T}(undef, sz...)
    φ̇ = Matrix{T}(undef, sz...)
    ψ̄̇ = Matrix{T}(undef, sz...)
    PoissonSolvers.solve!(ω̇, model.mass_solver, r_ω)
    PoissonSolvers.solve!(φ̇, model.poisson_solver, r_ω)
    PoissonSolvers.solve!(ψ̄̇, model.mass_solver, r_ψ)

    if model.helmholtz_solver === nothing
        ψ̇_osc = model.periodic ? (ψ̄̇ .- (dot(model.iota, ψ̄̇) / model.area)) : copy(ψ̄̇)
        j̇ = zeros(T, sz...)
    else
        ψ̇_osc = Matrix{T}(undef, sz...)
        if model.periodic
            ψ̄̇_osc = ψ̄̇ .- (dot(model.iota, ψ̄̇) / model.area)
            PoissonSolvers.solve!(ψ̇_osc, model.helmholtz_solver, M1 * ψ̄̇_osc * M2T)
        else
            PoissonSolvers.solve!(ψ̇_osc, model.helmholtz_solver, r_ψ)
        end
        Kψ̇_osc_rhs = K1 * ψ̇_osc * M2T + M1 * ψ̇_osc * K2T
        j̇ = Matrix{T}(undef, sz...)
        PoissonSolvers.solve!(j̇, model.mass_solver, Kψ̇_osc_rhs)
    end

    Kφ = K1 * φ * M2T + M1 * φ * K2T
    ke_op = convert(T, half * dot(φ, Kφ))
    me_op = convert(T, half * dot(ψ_osc, Kψ_osc))
    if iszero(model.de)
        ie_op = zero(T)
        dE_ie = zero(T)
    else
        de_j = model.de .* j
        de_j̇ = model.de .* j̇
        ie_op = convert(T, half * dot(de_j, M1 * de_j * M2T))
        dE_ie = convert(T, dot(de_j, M1 * de_j̇ * M2T))
    end
    e_op = convert(T, ke_op + me_op + ie_op)
    Mψ̄ = M1 * ψ̄ * M2T
    l2_op = convert(T, dot(ψ̄, Mψ̄))
    ch_op = convert(T, dot(ω, Mψ̄))
    mh_op = convert(T, dot(model.iota, ψ̄))
    c_op = convert(T, dot(model.iota, ω))

    e_sum = iu.kinetic_energy + iu.magnetic_energy + iu.inertial_energy
    e_cons_abs = max(abs(iu.energy - e_sum), abs(iu.energy - e_op),
        abs(iu.kinetic_energy - ke_op), abs(iu.magnetic_energy - me_op),
        abs(iu.inertial_energy - ie_op))
    e_cons_scale = max(abs(iu.energy), abs(e_op),
        abs(iu.kinetic_energy) + abs(iu.magnetic_energy) + abs(iu.inertial_energy))
    e_cons_rel = iszero(e_cons_scale) ? e_cons_abs : e_cons_abs / e_cons_scale

    l2_cons_abs = abs(iu.psi_l2 - l2_op)
    l2_cons_scale = max(abs(iu.psi_l2), abs(l2_op))
    l2_cons_rel = iszero(l2_cons_scale) ? l2_cons_abs : l2_cons_abs / l2_cons_scale

    ch_cons_abs = abs(iu.cross_helicity - ch_op)
    ch_cons_scale = max(abs(iu.cross_helicity), abs(ch_op), norm(ω) * norm(Mψ̄))
    ch_cons_rel = iszero(ch_cons_scale) ? ch_cons_abs : ch_cons_abs / ch_cons_scale

    iota_norm = norm(model.iota)
    mh_cons_abs = abs(iu.magnetic_helicity - mh_op)
    mh_cons_scale = max(abs(iu.magnetic_helicity), abs(mh_op), iota_norm * norm(ψ̄))
    mh_cons_rel = iszero(mh_cons_scale) ? mh_cons_abs : mh_cons_abs / mh_cons_scale

    c_cons_abs = abs(iu.circulation - c_op)
    c_cons_scale = max(abs(iu.circulation), abs(c_op), iota_norm * norm(ω))
    c_cons_rel = iszero(c_cons_scale) ? c_cons_abs : c_cons_abs / c_cons_scale

    Kφ̇ = K1 * φ̇ * M2T + M1 * φ̇ * K2T
    Kψ̇_osc = K1 * ψ̇_osc * M2T + M1 * ψ̇_osc * K2T
    Mψ̄̇ = M1 * ψ̄̇ * M2T

    r_ω_norm, r_ψ_norm = norm(r_ω), norm(r_ψ)
    e_scale = norm(φ) * r_ω_norm + norm(j) * r_ψ_norm
    l2_scale = two * norm(ψ̄) * r_ψ_norm
    ch_scale = norm(ψ̄) * r_ω_norm + norm(ω) * r_ψ_norm

    e_rate = abs(dot(φ, Kφ̇) + dot(ψ_osc, Kψ̇_osc) + dE_ie)
    l2_rate = two * abs(dot(ψ̄, Mψ̄̇))
    ch_rate = abs(dot(ω̇, Mψ̄) + dot(ω, Mψ̄̇))
    mh_rate = abs(dot(model.iota, ψ̄̇))
    c_rate = abs(dot(model.iota, ω̇))

    e_rel = max(e_cons_rel, iszero(e_scale) ? e_rate : e_rate / e_scale)
    l2_rel = max(l2_cons_rel, iszero(l2_scale) ? l2_rate : l2_rate / l2_scale)
    ch_rel = max(ch_cons_rel, iszero(ch_scale) ? ch_rate : ch_rate / ch_scale)
    mh_den = iota_norm * norm(ψ̄̇)
    mh_rel = max(mh_cons_rel, iszero(mh_den) ? mh_rate : mh_rate / mh_den)
    c_den = iota_norm * norm(ω̇)
    circ_rel = max(c_cons_rel, iszero(c_den) ? c_rate : c_rate / c_den)

    return (;
        energy = convert(T, e_rel),
        magnetic_helicity = convert(T, mh_rel),
        psi_l2 = convert(T, l2_rel),
        cross_helicity = convert(T, ch_rel),
        circulation = convert(T, circ_rel)
    )
end

# Build matching (:reduced, :coupled) state pair satisfying elliptic constraints.
function _matching_states(
        rng::AbstractRNG, @nospecialize(m_red), @nospecialize(m_cpl);
        nonzero_mean::Bool = true
)
    T = eltype(m_red)
    sz = size(field_space(m_red)[:omega])
    ω = randn(rng, T, sz...) .+ (nonzero_mean ? T(0.65) : zero(T))
    ψ = randn(rng, T, sz...) .+ (nonzero_mean ? T(-0.45) : zero(T))

    u_cpl = zeros(T, state_length(m_cpl))
    lay_c = layout(m_cpl)
    uf_c = view(u_cpl, 1:length(lay_c))
    copyto!(field_view(uf_c, lay_c, :omega), ω)
    copyto!(field_view(uf_c, lay_c, :psi), ψ)
    project_constraints!(u_cpl, m_cpl)

    j = field_view(uf_c, lay_c, :j)
    de = m_red.de
    ψ̄ = iszero(de) ? ψ : ψ .+ (de * de) .* j

    u_red = zeros(T, state_length(m_red))
    lay_r = layout(m_red)
    copyto!(field_view(u_red, lay_r, :omega), ω)
    copyto!(field_view(u_red, lay_r, :psi_bar), ψ̄)
    return u_red, u_cpl
end

@testset "AbstractFieldModel interface and ReducedMHD construction" begin
    for T in (Float64, Float32)
        B_per = BSplineBasis(UniformMesh(6, zero(T) .. T(1.3)), 2, Periodic()) ⊗
                BSplineBasis(UniformMesh(8, zero(T) .. T(1.7)), 3, Periodic())
        B_dir = BSplineBasis(UniformMesh(6, zero(T) .. T(1.3)), 2, Dirichlet()) ⊗
                BSplineBasis(UniformMesh(8, zero(T) .. T(1.7)), 2, Dirichlet())
        B_mix = BSplineBasis(UniformMesh(6, zero(T) .. T(1.3)), 2, Periodic()) ⊗
                BSplineBasis(UniformMesh(8, zero(T) .. T(1.7)), 2, Dirichlet())

        fs_per = FieldSpace(B_per)
        fs_dir = FieldSpace(B_dir)
        fs_mix = FieldSpace(B_mix)

        # Reduced formulation on periodic and Dirichlet
        for fs in (fs_per, fs_dir)
            m0 = ReducedMHD(fs; de = zero(T), formulation = :reduced)
            @test m0 isa AbstractFieldModel
            @test eltype(m0) === T
            @test eltype(typeof(m0)) === T
            @test field_space(m0) isa MultiFieldSpace{T}
            @test field_space(m0) === m0.space
            @test layout(m0) isa FieldLayout
            @test dynamical_fields(m0) == (:omega, :psi_bar)
            @test algebraic_fields(m0) == ()
            @test !has_gauge(m0)
            @test state_length(m0) == 2 * nbasis(fs)
            @test state_length(m0) == length(layout(m0))
            @test m0.helmholtz_solver === nothing
            @test m0.bracket isa CyclicBracket{T}

            m_neg0 = ReducedMHD(fs; de = -zero(T), formulation = :reduced)
            @test m_neg0.de === zero(T)
            @test m_neg0.helmholtz_solver === nothing

            m_de = ReducedMHD(fs; de = T(0.2), formulation = :reduced)
            @test m_de.de === T(0.2)
            @test m_de.helmholtz_solver !== nothing

            # Mixed real type for de converts to T
            m_int = ReducedMHD(fs; de = 0, formulation = :reduced)
            @test m_int.de === zero(T)
            @test m_int.helmholtz_solver === nothing
            m_f64 = ReducedMHD(fs; de = 0.25, formulation = :reduced)
            @test m_f64.de === T(0.25)

            # Hostile small positive de (underflows de^2 to 0 cleanly)
            m_tiny = ReducedMHD(fs; de = nextfloat(zero(T)), formulation = :reduced)
            @test m_tiny.de === nextfloat(zero(T))
            m_fmin = ReducedMHD(fs; de = floatmin(T), formulation = :reduced)
            @test m_fmin.de === floatmin(T)

            # Custom RawBracket accepted
            raw = RawBracket(fs)
            m_raw = ReducedMHD(fs; de = T(0.2), formulation = :reduced, bracket = raw)
            @test m_raw.bracket === raw
        end

        # Coupled formulation: gauge true iff both axes periodic
        mc_per = ReducedMHD(fs_per; de = zero(T), formulation = :coupled)
        @test mc_per isa AbstractFieldModel
        @test eltype(mc_per) === T
        @test eltype(typeof(mc_per)) === T
        @test field_space(mc_per) isa MultiFieldSpace{T}
        @test field_space(mc_per) === mc_per.space
        @test layout(mc_per) isa FieldLayout
        @test dynamical_fields(mc_per) == (:omega, :psi)
        @test algebraic_fields(mc_per) == (:phi, :j)
        @test has_gauge(mc_per)
        @test state_length(mc_per) == 4 * nbasis(fs_per) + 1
        @test state_length(mc_per) == length(layout(mc_per)) + 1

        mc_dir = ReducedMHD(fs_dir; de = T(0.2), formulation = :coupled)
        @test dynamical_fields(mc_dir) == (:omega, :psi)
        @test algebraic_fields(mc_dir) == (:phi, :j)
        @test !has_gauge(mc_dir)
        @test state_length(mc_dir) == 4 * nbasis(fs_dir)
        @test state_length(mc_dir) == length(layout(mc_dir))

        mc_mix = ReducedMHD(fs_mix; de = zero(T), formulation = :coupled)
        @test !has_gauge(mc_mix)
        @test state_length(mc_mix) == 4 * nbasis(fs_mix)
    end
end

@testset "ReducedMHD guards and input validation" begin
    for T in (Float64, Float32)
        B = BSplineBasis(UniformMesh(6, zero(T) .. one(T)), 2, Periodic()) ⊗
            BSplineBasis(UniformMesh(6, zero(T) .. one(T)), 2, Periodic())
        fs = FieldSpace(B)
        fs_other = FieldSpace(B)
        B_diff = BSplineBasis(UniformMesh(7, zero(T) .. one(T)), 2, Periodic()) ⊗
                 BSplineBasis(UniformMesh(6, zero(T) .. one(T)), 2, Periodic())
        fs_diff = FieldSpace(B_diff)

        # Constructor guards
        @test_throws r"^ArgumentError: ReducedMHD: de must be" ReducedMHD(fs; de = -T(0.1))
        @test_throws r"^ArgumentError: ReducedMHD: de must be" ReducedMHD(fs; de = -1)
        @test_throws r"^ArgumentError: ReducedMHD: de must be" ReducedMHD(fs; de = T(NaN))
        @test_throws r"^ArgumentError: ReducedMHD: de must be" ReducedMHD(fs; de = T(Inf))
        @test_throws r"^ArgumentError: ReducedMHD: de must be" ReducedMHD(fs; de = -T(Inf))
        @test_throws r"^ArgumentError: ReducedMHD: de must be" ReducedMHD(fs; de = true)
        @test_throws r"^ArgumentError: ReducedMHD: de must be" ReducedMHD(fs; de = false)
        @test_throws r"^ArgumentError: ReducedMHD: de must be" ReducedMHD(fs; de = "0.2")
        @test_throws r"^ArgumentError: ReducedMHD: de\^2 overflows" ReducedMHD(
            fs; de = floatmax(T))
        @test_throws r"^ArgumentError: ReducedMHD: unknown formulation" ReducedMHD(
            fs; formulation = :invalid)
        @test_throws r"^ArgumentError: ReducedMHD: unknown formulation" ReducedMHD(
            fs; formulation = "reduced")
        @test_throws r"^ArgumentError: ReducedMHD: bracket must be" ReducedMHD(
            fs; bracket = :not_a_bracket)
        @test_throws r"^ArgumentError: ReducedMHD: bracket space does not match" ReducedMHD(
            fs; bracket = CyclicBracket(fs_other))
        @test_throws r"^ArgumentError: ReducedMHD: bracket space does not match" ReducedMHD(
            fs; bracket = CyclicBracket(fs_diff))

        # Singular non-periodic BCs rejected with ArgumentError
        for (bcx, bcy) in (
            (Free(), Free()),
            (Neumann(), Neumann()),
            (Periodic(), Free()),
            (Periodic(), Neumann())
        )
            B_sing = BSplineBasis(UniformMesh(6, zero(T) .. one(T)), 2, bcx) ⊗
                     BSplineBasis(UniformMesh(6, zero(T) .. one(T)), 2, bcy)
            @test_throws r"^ArgumentError: the 2D stiffness matrix of this basis is singular:" ReducedMHD(FieldSpace(B_sing))
        end

        # Runtime guards on both :reduced and :coupled
        for form in (:reduced, :coupled)
            m = ReducedMHD(fs; de = T(0.2), formulation = form)
            n = state_length(m)
            u = ones(T, n)
            v = fill(T(2), n)
            out = fill(T(7), n)
            out_orig = copy(out)
            short = zeros(T, n - 1)
            long = zeros(T, n + 1)
            empty_v = T[]
            zb = ZeroBasedVector(ones(T, n))

            # Length mismatches do not mutate out
            for bad in (short, long, empty_v)
                @test_throws r"^DimensionMismatch: mass_apply!: u has length" mass_apply!(
                    out, m, bad)
                @test out == out_orig
                @test_throws r"^DimensionMismatch: mass_apply!: out has length" mass_apply!(
                    bad, m, u)
                @test_throws r"^DimensionMismatch: residual!: u has length" residual!(
                    out, m, bad)
                @test out == out_orig
                @test_throws r"^DimensionMismatch: residual!: r has length" residual!(
                    bad, m, u)
                @test_throws r"^DimensionMismatch: jvp!: u has length" jvp!(out, m, bad, v)
                @test out == out_orig
                @test_throws r"^DimensionMismatch: jvp!: v has length" jvp!(out, m, u, bad)
                @test out == out_orig
                @test_throws r"^DimensionMismatch: jvp!: Jv has length" jvp!(bad, m, u, v)
                @test_throws r"^DimensionMismatch: project_constraints!: u has length" project_constraints!(
                    bad, m)
                @test_throws r"^DimensionMismatch: invariants: u has length" invariants(m, bad)
                @test_throws r"^DimensionMismatch: verify_structure: state has length" verify_structure(
                    m, bad)
            end

            # Offset axes rejected without mutating out
            @test_throws r"^ArgumentError: mass_apply!: u must use 1-based indexing" mass_apply!(
                out, m, zb)
            @test out == out_orig
            @test_throws r"^ArgumentError: mass_apply!: out must use 1-based indexing" mass_apply!(
                zb, m, u)
            @test_throws r"^ArgumentError: residual!: u must use 1-based indexing" residual!(
                out, m, zb)
            @test out == out_orig
            @test_throws r"^ArgumentError: residual!: r must use 1-based indexing" residual!(
                zb, m, u)
            @test_throws r"^ArgumentError: jvp!: u must use 1-based indexing" jvp!(
                out, m, zb, v)
            @test out == out_orig
            @test_throws r"^ArgumentError: jvp!: v must use 1-based indexing" jvp!(
                out, m, u, zb)
            @test out == out_orig
            @test_throws r"^ArgumentError: jvp!: Jv must use 1-based indexing" jvp!(
                zb, m, u, v)
            @test_throws r"^ArgumentError: project_constraints!: u must use 1-based indexing" project_constraints!(
                zb, m)
            @test_throws r"^ArgumentError: invariants: u must use 1-based indexing" invariants(
                m, zb)
            @test_throws r"^ArgumentError: verify_structure: state must use 1-based indexing" verify_structure(
                m, zb)

            # Aliasing rejected without mutating input
            u_orig = copy(u)
            @test_throws r"^ArgumentError: mass_apply!: output aliases" mass_apply!(u, m, u)
            @test u == u_orig
            @test_throws r"^ArgumentError: residual!: output aliases" residual!(u, m, u)
            @test u == u_orig
            @test_throws r"^ArgumentError: jvp!: output aliases" jvp!(u, m, u, v)
            @test u == u_orig
            @test_throws r"^ArgumentError: jvp!: output aliases" jvp!(v, m, u, v)
            @test v == fill(T(2), n)

            # Overlapping view aliasing rejected, disjoint views allowed
            buf = ones(T, 2 * n)
            v1 = view(buf, 1:n)
            v_ov = view(buf, 2:(n + 1))
            v2 = view(buf, (n + 1):(2 * n))
            @test_throws r"^ArgumentError: residual!: output aliases" residual!(v_ov, m, v1)
            @test residual!(v2, m, v1) === v2
            @test mass_apply!(v2, m, v1) === v2
            # u === v in jvp! is allowed when out is disjoint
            @test jvp!(v2, m, v1, v1) === v2

            # verify_structure guard checks
            u_nan = copy(u)
            u_nan[1] = T(NaN)
            @test_throws r"^ArgumentError: verify_structure: state" verify_structure(m, u_nan)
            u_inf = copy(u)
            u_inf[1] = T(Inf)
            @test_throws r"^ArgumentError: verify_structure: state" verify_structure(m, u_inf)
            @test_throws r"^ArgumentError: verify_structure: atol" verify_structure(
                m, u; atol = -T(1e-3))
            @test_throws r"^ArgumentError: verify_structure: rtol" verify_structure(
                m, u; rtol = T(NaN))
            @test_throws r"^ArgumentError: verify_structure: atol" verify_structure(
                m, u; atol = true)
        end
    end

    # Narrowing output element type rejected
    B64 = BSplineBasis(UniformMesh(6, 0.0 .. 1.0), 2, Periodic()) ⊗
          BSplineBasis(UniformMesh(6, 0.0 .. 1.0), 2, Periodic())
    m64 = ReducedMHD(FieldSpace(B64); de = 0.2, formulation = :reduced)
    m64_c = ReducedMHD(FieldSpace(B64); de = 0.2, formulation = :coupled)
    u64 = ones(Float64, state_length(m64))
    out32 = fill(7.0f0, state_length(m64))
    @test_throws r"^ArgumentError: mass_apply!: output element type Float32 cannot hold" mass_apply!(
        out32, m64, u64)
    @test out32 == fill(7.0f0, state_length(m64))
    @test_throws r"^ArgumentError: residual!: output element type Float32 cannot hold" residual!(
        out32, m64, u64)
    @test out32 == fill(7.0f0, state_length(m64))
    @test_throws r"^ArgumentError: jvp!: output element type Float32 cannot hold" jvp!(
        out32, m64, u64, u64)
    @test out32 == fill(7.0f0, state_length(m64))
    @test_throws r"^ArgumentError: project_constraints!: state element type Float32 must match model element type Float64" project_constraints!(
        ones(Float32, state_length(m64_c)), m64_c)
    @test_throws r"^ArgumentError: project_constraints!: state element type Int" project_constraints!(
        ones(Int, state_length(m64_c)), m64_c)

    # Float64 de values that underflow or overflow in Float32, plus mixed-precision guards
    B32 = BSplineBasis(UniformMesh(6, 0.0f0 .. 1.0f0), 2, Periodic()) ⊗
          BSplineBasis(UniformMesh(6, 0.0f0 .. 1.0f0), 2, Periodic())
    fs32 = FieldSpace(B32)
    @test_throws r"^ArgumentError: ReducedMHD: de must be" ReducedMHD(fs32; de = -1e-50)
    @test_throws r"^ArgumentError: ReducedMHD: positive de underflows" ReducedMHD(
        fs32; de = 1e-50)
    @test_throws r"^ArgumentError: ReducedMHD: de overflows" ReducedMHD(fs32; de = 1e40)

    # Mixed-precision input guards: elliptic-solve paths refuse wider Float64 on Float32 model
    # cleanly at entry without crashing inside bracket! or silently narrowing.
    for de in (0.0f0, 0.2f0)
        m32_r = ReducedMHD(fs32; de = de, formulation = :reduced)
        nr = state_length(m32_r)
        u64_r = ones(Float64, nr)
        u32_r = ones(Float32, nr)
        out64_r = fill(9.0, nr)
        @test mass_apply!(out64_r, m32_r, u64_r) === out64_r
        out64_snap = copy(out64_r)
        @test_throws r"^ArgumentError: residual!: u element type Float64 cannot be represented at model precision Float32" residual!(
            out64_r, m32_r, u64_r)
        @test out64_r == out64_snap
        @test_throws r"^ArgumentError: jvp!: u element type Float64 cannot be represented at model precision Float32" jvp!(
            out64_r, m32_r, u64_r, u32_r)
        @test out64_r == out64_snap
        @test_throws r"^ArgumentError: jvp!: v element type Float64 cannot be represented at model precision Float32" jvp!(
            out64_r, m32_r, u32_r, u64_r)
        @test out64_r == out64_snap
        @test_throws r"^ArgumentError: invariants: u element type Float64 cannot be represented at model precision Float32" invariants(
            m32_r, u64_r)
        @test_throws r"^ArgumentError: project_constraints!: state element type Float64 must match model element type Float32" project_constraints!(
            u64_r, m32_r)
        @test_throws r"^ArgumentError: project_constraints!: state element type Int" project_constraints!(
            ones(Int, nr), m32_r)

        m32_c = ReducedMHD(fs32; de = de, formulation = :coupled)
        nc = state_length(m32_c)
        u64_c = ones(Float64, nc)
        v64_c = fill(2.0, nc)
        out64_c = zeros(Float64, nc)
        # :coupled algebraic-free operators support wider promoted Float64 cleanly
        @test mass_apply!(out64_c, m32_c, u64_c) === out64_c
        @test residual!(out64_c, m32_c, u64_c) === out64_c
        @test jvp!(out64_c, m32_c, u64_c, v64_c) === out64_c
        # project_constraints! and invariants guard precision cleanly without mutating u
        u64_c_snap = copy(u64_c)
        @test_throws r"^ArgumentError: project_constraints!: state element type Float64 must match model element type Float32" project_constraints!(
            u64_c, m32_c)
        @test u64_c == u64_c_snap
        u_int_c = ones(Int, nc)
        @test_throws r"^ArgumentError: project_constraints!: state element type Int" project_constraints!(
            u_int_c, m32_c)
        @test u_int_c == ones(Int, nc)
        @test_throws r"^ArgumentError: invariants: u element type Float64 cannot be represented at model precision Float32" invariants(
            m32_c, u64_c)
    end

    # verify_structure rejects Float64 state that overflows Float32 upon conversion
    m32_ov = ReducedMHD(fs32; de = 0.2f0, formulation = :reduced)
    @test_throws r"^ArgumentError: verify_structure: state entry overflows Float32" verify_structure(
        m32_ov, fill(1e40, state_length(m32_ov)))
end

@testset "Reduced vs Coupled equivalence, mass_apply!, and project_constraints!" begin
    rng = MersenneTwister(202601)

    for T in (Float64, Float32)
        spaces = [
            FieldSpace(
                BSplineBasis(UniformMesh(7, zero(T) .. T(1.3)), 2, Periodic()) ⊗
                BSplineBasis(UniformMesh(8, zero(T) .. T(1.7)), 3, Periodic())),
            FieldSpace(
                BSplineBasis(GradedMesh(7, zero(T) .. T(1.3)), 2, Periodic()) ⊗
                BSplineBasis(GradedMesh(8, zero(T) .. T(1.7)), 3, Periodic())),
            FieldSpace(
                BSplineBasis(UniformMesh(7, zero(T) .. T(1.3)), 2, Dirichlet()) ⊗
                BSplineBasis(UniformMesh(8, zero(T) .. T(1.7)), 2, Dirichlet())),
            FieldSpace(
                BSplineBasis(GradedMesh(7, zero(T) .. T(1.3)), 2, Dirichlet()) ⊗
                BSplineBasis(GradedMesh(8, zero(T) .. T(1.7)), 3, Dirichlet())),
            FieldSpace(
                BSplineBasis(UniformMesh(7, zero(T) .. T(1.3)), 2, Periodic()) ⊗
                BSplineBasis(UniformMesh(8, zero(T) .. T(1.7)), 3, Dirichlet())),
            FieldSpace(
                BSplineBasis(UniformMesh(7, zero(T) .. T(1.3)), 2, Dirichlet()) ⊗
                BSplineBasis(UniformMesh(8, zero(T) .. T(1.7)), 3, Periodic())),
            FieldSpace(
                BSplineBasis(UniformMesh(7, zero(T) .. T(1.3)), 2, Dirichlet()) ⊗
                BSplineBasis(UniformMesh(8, zero(T) .. T(1.7)), 2, Free())),
            FieldSpace(
                BSplineBasis(UniformMesh(7, zero(T) .. T(1.3)), 2, Dirichlet()) ⊗
                BSplineBasis(UniformMesh(8, zero(T) .. T(1.7)), 2, Neumann()))
        ]

        for fs in spaces, de in (zero(T), T(0.2))

            m_red = ReducedMHD(fs; de = de, formulation = :reduced)
            m_cpl = ReducedMHD(fs; de = de, formulation = :coupled)

            u_red, u_cpl = _matching_states(rng, m_red, m_cpl; nonzero_mean = true)

            # project_constraints! on :reduced is a validated no-op
            u_red_copy = copy(u_red)
            @test project_constraints!(u_red, m_red) === u_red
            @test u_red == u_red_copy

            # Residuals and return identity
            r_red = similar(u_red)
            r_cpl = similar(u_cpl)
            @test residual!(r_red, m_red, u_red) === r_red
            @test residual!(r_cpl, m_cpl, u_cpl) === r_cpl
            @test eltype(r_red) === T
            @test eltype(r_cpl) === T

            lay_r = layout(m_red)
            lay_c = layout(m_cpl)
            rf_c = view(r_cpl, 1:length(lay_c))
            uf_c = view(u_cpl, 1:length(lay_c))

            r_om_red = field_view(r_red, lay_r, :omega)
            r_pb_red = field_view(r_red, lay_r, :psi_bar)
            r_om_cpl = field_view(rf_c, lay_c, :omega)
            r_ps_cpl = field_view(rf_c, lay_c, :psi)
            r_ph_cpl = field_view(rf_c, lay_c, :phi)
            r_j_cpl = field_view(rf_c, lay_c, :j)

            # Dynamical residuals agree between :reduced and :coupled to <= 32 * eps(T)
            @test norm(r_om_red - r_om_cpl) <=
                  32 * eps(T) * max(norm(r_om_red), norm(r_om_cpl))
            @test norm(r_pb_red - r_ps_cpl) <=
                  32 * eps(T) * max(norm(r_pb_red), norm(r_ps_cpl))

            # Algebraic constraint residuals vanish to <= 64 * eps(T) relative
            ω_c = field_view(uf_c, lay_c, :omega)
            ψ_c = field_view(uf_c, lay_c, :psi)
            φ_c = field_view(uf_c, lay_c, :phi)
            j_c = field_view(uf_c, lay_c, :j)
            Mω = m_cpl.M1 * ω_c * m_cpl.M2T
            Kφ = m_cpl.K1 * φ_c * m_cpl.M2T + m_cpl.M1 * φ_c * m_cpl.K2T
            Mj = m_cpl.M1 * j_c * m_cpl.M2T
            Kψ = m_cpl.K1 * ψ_c * m_cpl.M2T + m_cpl.M1 * ψ_c * m_cpl.K2T

            scale_φ = norm(Kφ) + norm(Mω) +
                      (has_gauge(m_cpl) ? abs(u_cpl[end]) * norm(m_cpl.iota) : zero(T))
            scale_j = norm(Mj) + norm(Kψ)
            @test norm(r_ph_cpl) <= 64 * eps(T) * scale_φ
            @test norm(r_j_cpl) <= 64 * eps(T) * scale_j
            if has_gauge(m_cpl)
                @test abs(r_cpl[end]) <= 64 * eps(T) * norm(m_cpl.iota) * norm(φ_c)
                λ_expected = dot(m_cpl.iota, ω_c) / m_cpl.area
                @test isapprox(u_cpl[end], λ_expected; rtol = 32 * eps(T))
            end

            # mass_apply! matches dense operators, zeroes algebraic/gauge slots, and agrees across formulations
            mu_red = similar(u_red)
            mu_cpl = similar(u_cpl)
            @test mass_apply!(mu_red, m_red, u_red) === mu_red
            @test mass_apply!(mu_cpl, m_cpl, u_cpl) === mu_cpl
            mf_c = view(mu_cpl, 1:length(lay_c))
            @test norm(field_view(mu_red, lay_r, :omega) -
                       field_view(mf_c, lay_c, :omega)) <=
                  16 * eps(T) * norm(Mω)
            @test norm(field_view(mu_red, lay_r, :psi_bar) -
                       field_view(mf_c, lay_c, :psi)) <=
                  16 * eps(T) * norm(field_view(mu_red, lay_r, :psi_bar))
            @test iszero(field_view(mf_c, lay_c, :phi))
            @test iszero(field_view(mf_c, lay_c, :j))
            if has_gauge(m_cpl)
                @test iszero(mu_cpl[end])
            end

            # Quadratic homogeneity under scaling on :reduced
            for s in (T(1e-2), T(1e2))
                r_scaled = similar(u_red)
                residual!(r_scaled, m_red, s .* u_red)
                @test norm(r_scaled - (s * s) .* r_red) <=
                      64 * eps(T) * (s * s) * norm(r_red)
            end
        end
    end
end

@testset "Analytic jvp! vs ForwardDiff" begin
    rng = MersenneTwister(202602)

    for T in (Float64, Float32)
        spaces = [
            FieldSpace(
                BSplineBasis(UniformMesh(6, zero(T) .. T(1.3)), 2, Periodic()) ⊗
                BSplineBasis(UniformMesh(7, zero(T) .. T(1.5)), 3, Periodic())),
            FieldSpace(
                BSplineBasis(GradedMesh(6, zero(T) .. T(1.3)), 2, Periodic()) ⊗
                BSplineBasis(GradedMesh(7, zero(T) .. T(1.5)), 2, Periodic())),
            FieldSpace(
                BSplineBasis(UniformMesh(6, zero(T) .. T(1.3)), 2, Dirichlet()) ⊗
                BSplineBasis(UniformMesh(7, zero(T) .. T(1.5)), 2, Dirichlet()))
        ]

        for fs in spaces, de in (zero(T), T(0.2)), form in (:reduced, :coupled)
            m = ReducedMHD(fs; de = de, formulation = form)
            n = state_length(m)
            u = randn(rng, T, n) .+ T(0.3)
            form === :coupled && project_constraints!(u, m)
            v = randn(rng, T, n)

            jv = similar(u)
            @test jvp!(jv, m, u, v) === jv
            @test eltype(jv) === T

            if form === :coupled
                jv_ad = _ad_jvp_coupled(m, u, v)
            else
                jv_ad = _ad_jvp_reduced(m, u, v)
            end

            # Direct relative error <= 16 * eps(T) and operator-norm-scaled <= 8 * eps(T)
            err = norm(jv - jv_ad)
            @test err <= 16 * eps(T) * max(norm(jv), norm(jv_ad))

            # Estimate operator norm scale via several unit directions
            op_est = norm(jv) / norm(v)
            for _ in 1:4
                w = randn(rng, T, n)
                jw = similar(u)
                jvp!(jw, m, u, w)
                op_est = max(op_est, norm(jw) / norm(w))
            end
            @test err <= 8 * eps(T) * op_est * norm(v)

            # u === v aliasing allowed, and zero state works
            jv_same = similar(u)
            @test jvp!(jv_same, m, u, u) === jv_same
            r_u = similar(u)
            residual!(r_u, m, u)
            if form === :reduced
                # Purely quadratic: J(u) * u == 2 * r(u)
                @test norm(jv_same - T(2) .* r_u) <= 32 * eps(T) * norm(r_u)
            end

            u0 = zeros(T, n)
            jv0 = similar(u)
            @test jvp!(jv0, m, u0, v) === jv0
            if form === :reduced
                @test iszero(jv0)
            end
        end
    end
end

@testset "Periodic coupled DAE pencil nonsingularity" begin
    rng = MersenneTwister(202603)

    for T in (Float64, Float32)
        for (mx, my) in (
            (UniformMesh(4, zero(T) .. T(1.1)), UniformMesh(5, zero(T) .. T(1.3))),
            (GradedMesh(4, zero(T) .. T(1.1)), GradedMesh(5, zero(T) .. T(1.3)))
        )
            B = BSplineBasis(mx, 2, Periodic()) ⊗ BSplineBasis(my, 2, Periodic())
            fs = FieldSpace(B)
            N = nbasis(fs)

            for de in (zero(T), T(0.2))
                m = ReducedMHD(fs; de = de, formulation = :coupled)
                n = state_length(m)
                @test n == 4 * N + 1

                u = randn(rng, T, n) .+ T(0.5)
                project_constraints!(u, m)

                M_sys = Matrix{T}(undef, n, n)
                J_sys = Matrix{T}(undef, n, n)
                ej = zeros(T, n)
                col_m = similar(u)
                col_j = similar(u)
                for k in 1:n
                    fill!(ej, zero(T))
                    ej[k] = one(T)
                    mass_apply!(col_m, m, ej)
                    jvp!(col_j, m, u, ej)
                    M_sys[:, k] .= col_m
                    J_sys[:, k] .= col_j
                end

                c = T(0.1)
                P = Float64.(M_sys .- c .* J_sys)
                sv = svdvals(P)
                @test length(sv) == 4 * N + 1
                @test rank(P) == 4 * N + 1
                @test isfinite(cond(P))
                @test last(sv) > 1e-9 * first(sv)
            end
        end
    end
end

@testset "GeometricBase.invariants and semi-discrete conservation" begin
    rng = MersenneTwister(202604)

    expected_keys = (
        :energy,
        :magnetic_energy,
        :kinetic_energy,
        :inertial_energy,
        :magnetic_helicity,
        :psi_l2,
        :cross_helicity,
        :circulation
    )

    for T in (Float64, Float32)
        # Sweep p in 1:4, mixed (2, 3), uniform & graded periodic, and Dirichlet
        periodic_configs = [
            (1, 1, UniformMesh(6, zero(T) .. T(1.2)), UniformMesh(7, zero(T) .. T(1.5))),
            (2, 2, UniformMesh(6, zero(T) .. T(1.2)), UniformMesh(7, zero(T) .. T(1.5))),
            (3, 3, UniformMesh(6, zero(T) .. T(1.2)), UniformMesh(7, zero(T) .. T(1.5))),
            (4, 4, UniformMesh(6, zero(T) .. T(1.2)), UniformMesh(7, zero(T) .. T(1.5))),
            (2, 3, GradedMesh(6, zero(T) .. T(1.2)), GradedMesh(7, zero(T) .. T(1.5)))
        ]

        for (px, py, mx, my) in periodic_configs
            B = BSplineBasis(mx, px, Periodic()) ⊗ BSplineBasis(my, py, Periodic())
            fs = FieldSpace(B)

            for de in (zero(T), T(0.2))
                m_red = ReducedMHD(fs; de = de, formulation = :reduced)
                m_cpl = ReducedMHD(fs; de = de, formulation = :coupled)
                u_red, u_cpl = _matching_states(rng, m_red, m_cpl; nonzero_mean = true)

                inv_red = invariants(m_red, u_red)
                inv_cpl = invariants(m_cpl, u_cpl)
                @test keys(inv_red) == expected_keys
                @test keys(inv_cpl) == expected_keys
                for k in expected_keys
                    @test typeof(inv_red[k]) === T
                    @test typeof(inv_cpl[k]) === T
                    scale_k = max(abs(inv_red[k]), abs(inv_cpl[k]), one(T))
                    @test abs(inv_red[k] - inv_cpl[k]) <= 32 * eps(T) * scale_k
                end

                if iszero(de)
                    @test inv_red.inertial_energy === zero(T)
                    @test inv_cpl.inertial_energy === zero(T)
                else
                    @test inv_red.inertial_energy > zero(T)
                    @test inv_cpl.inertial_energy > zero(T)
                end
                @test isapprox(
                    inv_red.energy,
                    inv_red.kinetic_energy + inv_red.magnetic_energy +
                    inv_red.inertial_energy;
                    rtol = 8 * eps(T))

                # Exact semi-discrete conservation for all five invariants
                for (m, u) in ((m_red, u_red), (m_cpl, u_cpl))
                    drifts = _semi_discrete_invariant_drifts(m, u)
                    for k in (:energy, :magnetic_helicity, :psi_l2, :cross_helicity,
                        :circulation)
                        @test drifts[k] <= 32 * eps(T)
                    end
                end
            end
        end

        # Homogeneous Dirichlet and mixed BCs: energy, psi_l2, cross_helicity conserved
        for (mx, my, bcx, bcy) in (
            (UniformMesh(6, zero(T) .. T(1.2)), UniformMesh(7, zero(T) .. T(1.5)),
            Dirichlet(), Dirichlet()),
            (GradedMesh(6, zero(T) .. T(1.2)), GradedMesh(7, zero(T) .. T(1.5)),
            Dirichlet(), Dirichlet()),
            (UniformMesh(6, zero(T) .. T(1.2)), UniformMesh(7, zero(T) .. T(1.5)),
            Periodic(), Dirichlet()),
            (UniformMesh(6, zero(T) .. T(1.2)), UniformMesh(7, zero(T) .. T(1.5)),
            Dirichlet(), Periodic()),
            (UniformMesh(6, zero(T) .. T(1.2)), UniformMesh(7, zero(T) .. T(1.5)),
            Dirichlet(), Free()),
            (UniformMesh(6, zero(T) .. T(1.2)), UniformMesh(7, zero(T) .. T(1.5)),
            Dirichlet(), Neumann())
        )
            B_dir = BSplineBasis(mx, 2, bcx) ⊗ BSplineBasis(my, 3, bcy)
            fs_dir = FieldSpace(B_dir)

            for de in (zero(T), T(0.2))
                m_red = ReducedMHD(fs_dir; de = de, formulation = :reduced)
                m_cpl = ReducedMHD(fs_dir; de = de, formulation = :coupled)
                u_red, u_cpl = _matching_states(rng, m_red, m_cpl; nonzero_mean = false)

                for (m, u) in ((m_red, u_red), (m_cpl, u_cpl))
                    drifts = _semi_discrete_invariant_drifts(m, u)
                    for k in (:energy, :psi_l2, :cross_helicity)
                        @test drifts[k] <= 32 * eps(T)
                    end
                end
            end
        end

        # Large de on periodic spaces (periodic constant-mean deflation keeps accuracy for both formulations)
        B_lde = BSplineBasis(UniformMesh(6, zero(T) .. T(1.3)), 2, Periodic()) ⊗
                BSplineBasis(UniformMesh(7, zero(T) .. T(1.7)), 3, Periodic())
        fs_lde = FieldSpace(B_lde)
        for de in (T(10), T(100), T(1000))
            m_lde_r = ReducedMHD(fs_lde; de = de, formulation = :reduced)
            m_lde_c = ReducedMHD(fs_lde; de = de, formulation = :coupled)
            u_lde_r = randn(rng, T, state_length(m_lde_r)) .+ T(0.5)

            lay_r = layout(m_lde_r)
            ω_l = field_view(u_lde_r, lay_r, :omega)
            ψ̄_l = field_view(u_lde_r, lay_r, :psi_bar)
            ψ_mean_l = dot(m_lde_r.iota, ψ̄_l) / m_lde_r.area
            ψ_osc_l = similar(ψ̄_l)
            PoissonSolvers.solve!(
                ψ_osc_l, m_lde_r.helmholtz_solver,
                m_lde_r.M1 * (ψ̄_l .- ψ_mean_l) * m_lde_r.M2T)
            ψ_l = ψ_osc_l .+ ψ_mean_l

            u_lde_c = zeros(T, state_length(m_lde_c))
            lay_c = layout(m_lde_c)
            uf_c = view(u_lde_c, 1:length(lay_c))
            copyto!(field_view(uf_c, lay_c, :omega), ω_l)
            copyto!(field_view(uf_c, lay_c, :psi), ψ_l)
            project_constraints!(u_lde_c, m_lde_c)

            for (m_lde, u_lde) in ((m_lde_r, u_lde_r), (m_lde_c, u_lde_c))
                inv_lde = invariants(m_lde, u_lde)
                @test inv_lde.inertial_energy > zero(T)
                @test verify_structure(m_lde, u_lde).passed === true
                drifts_lde = _semi_discrete_invariant_drifts(m_lde, u_lde)
                for k in (:energy, :magnetic_helicity, :psi_l2, :cross_helicity, :circulation)
                    @test drifts_lde[k] <= 32 * eps(T)
                end
            end
        end

        # Must-fail control: RawBracket on uniform periodic nq = 2, p = 3 violates conservation > 1e-4
        # while CyclicBracket stays <= 32 * eps(T)
        B_ctrl = BSplineBasis(UniformMesh(7, zero(T) .. T(1.3)), 3, Periodic()) ⊗
                 BSplineBasis(UniformMesh(8, zero(T) .. T(1.7)), 3, Periodic())
        fs_ctrl = FieldSpace(B_ctrl; nq = 2)
        for de in (zero(T), T(0.2)), form in (:reduced, :coupled)

            m_cyc = ReducedMHD(fs_ctrl; de = de, formulation = form,
                bracket = CyclicBracket(fs_ctrl))
            m_raw = ReducedMHD(fs_ctrl; de = de, formulation = form,
                bracket = RawBracket(fs_ctrl))

            max_raw = Dict(:energy => zero(T), :psi_l2 => zero(T), :cross_helicity =>
                zero(T))
            for _ in 1:3
                u = randn(rng, T, state_length(m_cyc))
                form === :coupled && project_constraints!(u, m_cyc)

                drifts_cyc = _semi_discrete_invariant_drifts(m_cyc, u)
                drifts_raw = _semi_discrete_invariant_drifts(m_raw, u)
                for k in (:energy, :psi_l2, :cross_helicity)
                    @test drifts_cyc[k] <= 32 * eps(T)
                    max_raw[k] = max(max_raw[k], drifts_raw[k])
                end
                for k in (:magnetic_helicity, :circulation)
                    @test drifts_cyc[k] <= 32 * eps(T)
                end
            end
            for k in (:energy, :psi_l2, :cross_helicity)
                @test max_raw[k] > T(1e-4)
            end
        end
    end

    # Large de = 1.0f12 on Dirichlet Float32: inertial_energy must not underflow to 0.0f0
    B_d32 = BSplineBasis(UniformMesh(6, 0.0f0 .. 1.3f0), 2, Dirichlet()) ⊗
            BSplineBasis(UniformMesh(7, 0.0f0 .. 1.7f0), 2, Dirichlet())
    B_d64 = BSplineBasis(UniformMesh(6, 0.0 .. 1.3), 2, Dirichlet()) ⊗
            BSplineBasis(UniformMesh(7, 0.0 .. 1.7), 2, Dirichlet())
    m_d32 = ReducedMHD(FieldSpace(B_d32); de = 1.0f12, formulation = :reduced)
    m_d64 = ReducedMHD(FieldSpace(B_d64); de = 1.0e12, formulation = :reduced)
    u_d32 = randn(rng, Float32, state_length(m_d32)) .+ 0.5f0
    u_d64 = Float64.(u_d32)
    inv_d32 = invariants(m_d32, u_d32)
    inv_d64 = invariants(m_d64, u_d64)
    @test inv_d32.inertial_energy > 0.0f0
    @test isapprox(Float64(inv_d32.inertial_energy), inv_d64.inertial_energy;
        rtol = 128 * eps(Float32))
    @test verify_structure(m_d32, u_d32).passed === true
end

@testset "Pre-flight verify_structure and must-fail controls" begin
    rng = MersenneTwister(202605)

    for T in (Float64, Float32)
        B_per = BSplineBasis(UniformMesh(6, zero(T) .. T(1.3)), 2, Periodic()) ⊗
                BSplineBasis(UniformMesh(7, zero(T) .. T(1.7)), 3, Periodic())
        B_dir = BSplineBasis(UniformMesh(6, zero(T) .. T(1.3)), 2, Dirichlet()) ⊗
                BSplineBasis(UniformMesh(7, zero(T) .. T(1.7)), 2, Dirichlet())

        for B in (B_per, B_dir), de in (zero(T), T(0.2)), form in (:reduced, :coupled)
            fs = FieldSpace(B)
            m = ReducedMHD(fs; de = de, formulation = form)
            u = randn(rng, T, state_length(m)) .+ T(0.35)
            form === :coupled && project_constraints!(u, m)

            res = verify_structure(m, u)
            @test keys(res) ==
                  (:passed, :bracket_error, :elliptic_error, :jvp_error, :invariant_errors)
            @test res.passed === true
            @test typeof(res.bracket_error) === T
            @test typeof(res.elliptic_error) === T
            @test typeof(res.jvp_error) === T
            @test res.invariant_errors isa NamedTuple
            for v in values(res.invariant_errors)
                @test typeof(v) === T
            end

            res_throw = verify_structure(m, u; throw_on_failure = true)
            @test res_throw.passed === true

            # Tight zero tolerance fails on a nontrivial state
            res_zero_tol = verify_structure(m, u; atol = zero(T), rtol = zero(T))
            @test res_zero_tol.passed === false
            @test_throws AssertionError verify_structure(
                m, u; atol = zero(T), rtol = zero(T), throw_on_failure = true)

            # Corrupted-JVP wrapper subtype of AbstractFieldModel must fail loudly
            bad_jvp = CorruptedJVPModel(m)
            res_bad_jvp = verify_structure(bad_jvp, u)
            @test res_bad_jvp.passed === false
            @test res_bad_jvp.jvp_error > T(1e-2)
            @test_throws AssertionError verify_structure(bad_jvp, u; throw_on_failure = true)
        end

        # Corrupted bracket control: RawBracket on uniform periodic nq = 2, p = 3
        B_raw = BSplineBasis(UniformMesh(7, zero(T) .. T(1.3)), 3, Periodic()) ⊗
                BSplineBasis(UniformMesh(8, zero(T) .. T(1.7)), 3, Periodic())
        fs_raw = FieldSpace(B_raw; nq = 2)
        for de in (zero(T), T(0.2)), form in (:reduced, :coupled)

            m_raw = ReducedMHD(fs_raw; de = de, formulation = form,
                bracket = RawBracket(fs_raw))
            u = randn(rng, T, state_length(m_raw))
            form === :coupled && project_constraints!(u, m_raw)

            res_raw = verify_structure(m_raw, u)
            @test res_raw.passed === false
            @test res_raw.bracket_error > T(1e-4)
            @test res_raw.invariant_errors.energy > T(1e-4)
            @test res_raw.invariant_errors.psi_l2 > T(1e-4)
            @test res_raw.invariant_errors.cross_helicity > T(1e-4)
            @test_throws AssertionError verify_structure(m_raw, u; throw_on_failure = true)
        end

        # Unprojected :coupled state violates elliptic constraints and fails verify_structure
        fs_per = FieldSpace(B_per)
        mc = ReducedMHD(fs_per; de = T(0.2), formulation = :coupled)
        u_unproj = randn(rng, T, state_length(mc)) .+ T(0.5)
        res_unproj = verify_structure(mc, u_unproj)
        @test res_unproj.passed === false
        @test res_unproj.elliptic_error > T(1e-2)
        @test_throws AssertionError verify_structure(mc, u_unproj; throw_on_failure = true)

        # Constant-shifted φ isolates elliptic_error: bracket, JVP, and invariants all pass
        u_gauge_bad = copy(u_unproj)
        project_constraints!(u_gauge_bad, mc)
        lay_c = layout(mc)
        field_view(view(u_gauge_bad, 1:length(lay_c)), lay_c, :phi) .+= one(T)
        res_gb = verify_structure(mc, u_gauge_bad)
        @test res_gb.bracket_error <= 128 * eps(T)
        @test res_gb.jvp_error <= 128 * eps(T)
        @test all(<=(128 * eps(T)), values(res_gb.invariant_errors))
        @test res_gb.elliptic_error > T(0.5)
        @test res_gb.passed === false
        @test_throws AssertionError verify_structure(mc, u_gauge_bad; throw_on_failure = true)

        # Small-scale state: valid model passes while ZeroJVPModel fails loudly
        m_small = ReducedMHD(fs_per; de = T(0.2), formulation = :reduced)
        small_s = T === Float32 ? 1.0f-8 : 1e-15
        u_small = small_s .* randn(rng, T, state_length(m_small))
        @test verify_structure(m_small, u_small).passed === true
        res_zero_jvp = verify_structure(ZeroJVPModel(m_small), u_small)
        @test res_zero_jvp.passed === false
        @test res_zero_jvp.jvp_error > T(0.1)

        # Large-scale valid ReducedMHD (s = 1e8) must not overflow to NaN/Inf
        for form in (:reduced, :coupled)
            m_big = ReducedMHD(fs_per; de = T(0.2), formulation = form)
            u_big = T(1e8) .* randn(rng, T, state_length(m_big))
            project_constraints!(u_big, m_big)
            res_big = verify_structure(m_big, u_big)
            @test res_big.passed === true
            @test all(isfinite, values(res_big.invariant_errors))
        end

        # Unbalanced ||ω|| << ||ψ|| states must not suffer energy-rate cancellation false-FAIL
        eps_w = T === Float32 ? 1.0f-4 : 1e-10
        for form in (:reduced, :coupled), de in (zero(T), T(0.2))

            m_unb = ReducedMHD(fs_per; de = de, formulation = form)
            lay_u = layout(m_unb)
            u_unb = zeros(T, state_length(m_unb))
            if form === :reduced
                copyto!(field_view(u_unb, lay_u, :omega), eps_w .*
                                                          randn(rng, T, size(fs_per)...))
                copyto!(field_view(u_unb, lay_u, :psi_bar), randn(rng, T, size(fs_per)...))
            else
                uf_u = view(u_unb, 1:length(lay_u))
                copyto!(field_view(uf_u, lay_u, :omega), eps_w .*
                                                         randn(rng, T, size(fs_per)...))
                copyto!(field_view(uf_u, lay_u, :psi), randn(rng, T, size(fs_per)...))
                project_constraints!(u_unb, m_unb)
            end
            @test verify_structure(m_unb, u_unb).passed === true
        end

        # Unbalanced ||ψ|| << ||ω|| at de = 0: valid model passes while ZeroJVPModel fails loudly
        eps_p = T === Float32 ? 1.0f-4 : 1e-10
        for B_up in (B_per, B_dir)
            fs_up = FieldSpace(B_up)
            m_up = ReducedMHD(fs_up; de = zero(T), formulation = :reduced)
            lay_up = layout(m_up)
            u_up = zeros(T, state_length(m_up))
            copyto!(field_view(u_up, lay_up, :omega), randn(rng, T, size(fs_up)...))
            copyto!(field_view(u_up, lay_up, :psi_bar),
                eps_p .* randn(rng, T, size(fs_up)...))
            @test verify_structure(m_up, u_up).passed === true
            res_up_zero = verify_structure(ZeroJVPModel(m_up), u_up)
            @test res_up_zero.passed === false
            @test res_up_zero.jvp_error > T(1e-4)
        end

        # Extreme-magnitude state fill(floatmax(T) / 2, n) must not zero out û via norm overflow
        res_fmax = verify_structure(mc, fill(floatmax(T) / 2, state_length(mc)))
        @test res_fmax.passed === false
        @test res_fmax.elliptic_error > T(0.1)

        # Uncancelled bracket normalization on Periodic×Dirichlet and Graded p=4 Dirichlet
        for (B_br, form, de) in (
            (
            BSplineBasis(UniformMesh(6, zero(T) .. T(1.3)), 2, Periodic()) ⊗
            BSplineBasis(UniformMesh(7, zero(T) .. T(1.7)), 3, Dirichlet()),
            :reduced, zero(T)),
            (
            BSplineBasis(GradedMesh(6, zero(T) .. T(1.3)), 4, Dirichlet()) ⊗
            BSplineBasis(GradedMesh(7, zero(T) .. T(1.7)), 4, Dirichlet()),
            :coupled, T(0.2))
        )
            m_br = ReducedMHD(FieldSpace(B_br); de = de, formulation = form)
            u_br = randn(rng, T, state_length(m_br)) .+ T(0.3)
            project_constraints!(u_br, m_br)
            @test verify_structure(m_br, u_br).passed === true
        end

        # Degenerate 1-DOF grids and constant/zero states pass cleanly without 0/0 false-FAIL
        for B_deg in (
            BSplineBasis(UniformMesh(1, zero(T) .. one(T)), 2, Dirichlet()) ⊗
            BSplineBasis(UniformMesh(1, zero(T) .. one(T)), 2, Dirichlet()),
            BSplineBasis(UniformMesh(2, zero(T) .. one(T)), 1, Periodic()) ⊗
            BSplineBasis(UniformMesh(2, zero(T) .. one(T)), 1, Periodic())
        )
            fs_deg = FieldSpace(B_deg)
            for form in (:reduced, :coupled)
                m_deg = ReducedMHD(fs_deg; de = T(0.2), formulation = form)
                u_deg = randn(rng, T, state_length(m_deg)) .+ T(0.5)
                project_constraints!(u_deg, m_deg)
                @test verify_structure(m_deg, u_deg).passed === true
            end
        end
        for form in (:reduced, :coupled),
            u_const in (
                zeros(T, state_length(ReducedMHD(fs_per; de = T(0.2), formulation = form))),
                ones(T, state_length(ReducedMHD(fs_per; de = T(0.2), formulation = form)))
            )

            m_const = ReducedMHD(fs_per; de = T(0.2), formulation = form)
            project_constraints!(u_const, m_const)
            @test verify_structure(m_const, u_const).passed === true
        end
    end

    # True atol / rtol semantics: abs_err <= max(atol, rtol * scale)
    B64_tol = BSplineBasis(UniformMesh(6, 0.0 .. 1.3), 2, Periodic()) ⊗
              BSplineBasis(UniformMesh(7, 0.0 .. 1.7), 3, Periodic())
    m64_tol = ReducedMHD(FieldSpace(B64_tol); de = 0.2, formulation = :reduced)
    m64_scaled = ScaledJVPModel(m64_tol, 1.0 + 1e-6)
    u_large = randn(rng, Float64, state_length(m64_tol)) .* 1e3
    # rel_err ~ 1e-6 >> rtol = 1e-12 AND abs_err >> atol = 1e-4 => must FAIL
    res_tol_fail = verify_structure(m64_scaled, u_large; atol = 1e-4, rtol = 1e-12)
    @test res_tol_fail.passed === false
    # Small state where abs_err << atol = 1e-4 (even though rel_err ~ 1e-6 > rtol = 1e-12) => PASS via atol
    u_tiny = randn(rng, Float64, state_length(m64_tol)) .* 1e-6
    res_tol_pass = verify_structure(m64_scaled, u_tiny; atol = 1e-4, rtol = 1e-12)
    @test res_tol_pass.passed === true
    # atol only (rtol = nothing => rtol = 0) fails on large state when abs_err > atol
    @test verify_structure(m64_scaled, u_large; atol = 1e-4).passed === false
    # rtol only (atol = nothing => atol = 0) fails on tiny state when rel_err > rtol
    @test verify_structure(m64_scaled, u_tiny; rtol = 1e-12).passed === false

    # Scaled-state atol semantics in _check_scaled_tol (elliptic and invariant paths)
    mc64_tol = ReducedMHD(FieldSpace(B64_tol); de = 0.2, formulation = :coupled)
    u_c64 = randn(rng, Float64, state_length(mc64_tol)) .+ 0.5
    project_constraints!(u_c64, mc64_tol)
    lay_c64 = layout(mc64_tol)
    # Large scale: elliptic_error < 1e-4, abs_err ~ 1e-2 >> atol = 1e-4 -> must FAIL
    u_c64_big = u_c64 .* 1e4
    field_view(view(u_c64_big, 1:length(lay_c64)), lay_c64, :phi) .+= 1e-2
    res_c64_big = verify_structure(mc64_tol, u_c64_big; atol = 1e-4, rtol = 1e-12)
    @test res_c64_big.elliptic_error < 1e-4
    @test res_c64_big.passed === false
    # Tiny scale: elliptic_error > 1e-4, abs_err ~ 1e-9 <= atol = 1e-4 -> must PASS
    u_c64_tiny = u_c64 .* 1e-6
    field_view(view(u_c64_tiny, 1:length(lay_c64)), lay_c64, :phi) .+= 1e-9
    res_c64_tiny = verify_structure(mc64_tol, u_c64_tiny; atol = 1e-4, rtol = 1e-12)
    @test res_c64_tiny.elliptic_error > 1e-4
    @test res_c64_tiny.passed === true

    # Scaled-state atol semantics on invariant-rate check (_verify_invariants)
    B64_raw_tol = BSplineBasis(UniformMesh(7, 0.0 .. 1.3), 3, Periodic()) ⊗
                  BSplineBasis(UniformMesh(8, 0.0 .. 1.7), 3, Periodic())
    fs64_raw_tol = FieldSpace(B64_raw_tol; nq = 2)
    m64_raw_tol = ReducedMHD(fs64_raw_tol; de = 0.2, formulation = :reduced,
        bracket = RawBracket(fs64_raw_tol))
    u_raw_base = randn(rng, Float64, state_length(m64_raw_tol))
    inv_ok_big, _ = Magnetohydrodynamics._verify_invariants(
        m64_raw_tol, u_raw_base .* 1e4, 1e-1, 1e-12)
    inv_ok_tiny, _ = Magnetohydrodynamics._verify_invariants(
        m64_raw_tol, u_raw_base .* 1e-4, 1e-1, 1e-12)
    @test inv_ok_big === false
    @test inv_ok_tiny === true

    # _check_tol / _check_scaled_tol: abs <= atol passes even when abs / scale overflows to Inf,
    # while non-finite inputs always fail.
    @test Magnetohydrodynamics._check_tol(10.0f0, 1.0f-38, 20.0f0, 0.0f0) === true
    @test Magnetohydrodynamics._check_scaled_tol(10.0f0, 1.0f-38, 1.0, 20.0f0, 0.0f0) ===
          true
    @test Magnetohydrodynamics._check_tol(10.0f0, 1.0f-38, 5.0f0, 0.0f0) === false
    @test Magnetohydrodynamics._check_scaled_tol(10.0f0, 1.0f-38, 1.0, 5.0f0, 0.0f0) ===
          false
    @test Magnetohydrodynamics._check_tol(NaN32, 1.0f0, 20.0f0, 1.0f0) === false
    @test Magnetohydrodynamics._check_tol(0.0f0, Inf32, 20.0f0, 1.0f0) === false
    @test Magnetohydrodynamics._check_scaled_tol(NaN32, 1.0f0, 1.0, 20.0f0, 1.0f0) === false
    @test Magnetohydrodynamics._check_scaled_tol(0.0f0, Inf32, 1.0, 20.0f0, 1.0f0) === false
end

@testset "Zero-allocation hot paths" begin
    rng = MersenneTwister(202606)

    # Allocating control verifies the barrier observes allocations
    @test _alloc_collect(ones(Float64, 16)) > 0
    @test _alloc_collect(ones(Float32, 16)) > 0

    if Base.JLOptions().check_bounds != 1
        for T in (Float64, Float32)
            spaces = [
                FieldSpace(
                    BSplineBasis(UniformMesh(6, zero(T) .. T(1.3)), 2, Periodic()) ⊗
                    BSplineBasis(UniformMesh(8, zero(T) .. T(1.7)), 3, Periodic())),
                FieldSpace(
                    BSplineBasis(GradedMesh(6, zero(T) .. T(1.3)), 2, Periodic()) ⊗
                    BSplineBasis(GradedMesh(8, zero(T) .. T(1.7)), 2, Periodic())),
                FieldSpace(
                    BSplineBasis(UniformMesh(6, zero(T) .. T(1.3)), 2, Dirichlet()) ⊗
                    BSplineBasis(UniformMesh(8, zero(T) .. T(1.7)), 2, Dirichlet()))
            ]

            for fs in spaces, de in (zero(T), T(0.2)), form in (:reduced, :coupled)
                m = ReducedMHD(fs; de = de, formulation = form)
                n = state_length(m)
                u = randn(rng, T, n)
                v = randn(rng, T, n)
                out = zeros(T, n)
                project_constraints!(u, m)

                @test _alloc_field_space(m) == 0
                @test _alloc_eltype(m) == 0
                @test _alloc_mass!(out, m, u) == 0
                @test _alloc_residual!(out, m, u) == 0
                @test _alloc_jvp!(out, m, u, v) == 0
                @test _alloc_project!(u, m) == 0
            end
        end
    end
end
