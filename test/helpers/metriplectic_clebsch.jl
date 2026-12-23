using ForwardDiff
using GeometricSolvers
using LinearAlgebra
using Magnetohydrodynamics
using Random
using SimpleSplines
using Test

include("allocations.jl")
include("clebsch_metric_bracket.jl")

@noinline _mt6_alloc1(f::F, a::A) where {F, A} = min_allocated(f, a)
@noinline _mt6_alloc2(f::F, a::A, b::B) where {F, A, B} = min_allocated(f, a, b)
@noinline function _mt6_alloc_step(u::U, cache::C, n::Int = 5) where {U, C}
    n >= 1 || throw(ArgumentError("_mt6_alloc_step requires n >= 1, got $n"))
    res_warm = step!(u, cache)
    res = res_warm
    bytes = typemax(Int)
    meas_code = GeometricSolvers.SUCCESS
    for _ in 1:n
        b = @allocated (res = step!(u, cache))
        bytes = min(bytes, b)
        if res.code !== GeometricSolvers.SUCCESS && meas_code === GeometricSolvers.SUCCESS
            meas_code = res.code
        end
    end
    return bytes, res_warm.code, meas_code
end
@noinline function _mt6_alloc3(f::F, a::A, b::B, c::C) where {F, A, B, C}
    return min_allocated(f, a, b, c)
end
@noinline function _mt6_alloc4(f::F, a::A, b::B, c::C, d::D) where {F, A, B, C, D}
    return min_allocated(f, a, b, c, d)
end
@noinline function _mt6_alloc5(f::F, a::A, b::B, c::C, d::D, e::E) where {F, A, B, C, D, E}
    return min_allocated(f, a, b, c, d, e)
end
@noinline function _mt6_alloc6(
        f::F, a::A, b::B, c::C, d::D, e::E, g::G
) where {F, A, B, C, D, E, G}
    return min_allocated(f, a, b, c, d, e, g)
end

struct _MT6OffsetVector{T} <: AbstractVector{T}
    data::Vector{T}
end
Base.size(v::_MT6OffsetVector) = size(v.data)
Base.axes(v::_MT6OffsetVector) = (0:(length(v.data) - 1),)
Base.getindex(v::_MT6OffsetVector, i::Int) = v.data[i + 1]
Base.setindex!(v::_MT6OffsetVector, x, i::Int) = (v.data[i + 1] = x)

struct _MT6DummyDissipation <: AbstractMetriplecticDissipation end

function _mt6_gmres(pc)
    return GeometricSolvers.GMRES(;
        maxiter = 100, restart = 50, flexible = true,
        preconditioner = pc, forcing = GeometricSolvers.EisenstatWalkerChoice2())
end

function _mt6_mesh(::Type{T}, nR::Int, nZ::Int; graded::Bool = false) where {T}
    if graded
        return GradedMesh(nR, convert(T, 9.5) .. convert(T, 10.5)),
        GradedMesh(nZ, convert(T, -0.5) .. convert(T, 0.5))
    else
        return UniformMesh(nR, convert(T, 9.5) .. convert(T, 10.5)),
        UniformMesh(nZ, convert(T, -0.5) .. convert(T, 0.5))
    end
end

function _mt6_smooth_blobs(::Type{T}) where {T}
    return ((convert(T, 9.95), convert(T, 0.04), convert(T, 0.18),
        convert(T, 0.7), convert(T, 8.0)),)
end

function _mt6_asymmetric_blobs(::Type{T}) where {T}
    return (
        (convert(T, 9.90), convert(T, 0.06), convert(T, 0.18),
            convert(T, 0.7), convert(T, 8.0)),
        (convert(T, 10.12), convert(T, -0.08), convert(T, 0.20),
            convert(T, 0.4), convert(T, 5.0))
    )
end

function _mt6_eval_label_jacobian(model::MetriplecticMHDAugmentedClebsch{T}, u) where {T}
    lay = model.layout
    fs_f = model.space.dynamical.m
    a_c = field_view(u, lay, :a)
    b_c = field_view(u, lay, :b)
    aR = fs_f.X1T * a_c * fs_f.Y0
    aZ = fs_f.X0T * a_c * fs_f.Y1
    bR = fs_f.X1T * b_c * fs_f.Y0
    bZ = fs_f.X0T * b_c * fs_f.Y1
    R_q = model.R_q
    ab = [R_q[i] * (aR[i, j] * bZ[i, j] - aZ[i, j] * bR[i, j])
          for i in eachindex(R_q), j in axes(aR, 2)]
    return ab
end

function _mt6_deform_labels!(
        u::Vector{T}, model::MetriplecticMHDAugmentedClebsch{T};
        eps_a = convert(T, 0.12), eps_b = convert(T, 0.09)
) where {T}
    lay = model.layout
    fs_f = model.space.dynamical.m
    R_q, Z_q = model.R_q, model.Z_q
    W_w = fs_f.W_weighted
    pi_T = convert(T, π)
    two = convert(T, 2)
    a_q = [log(R_q[i]) + eps_a * sin(pi_T * Z_q[j])
           for i in eachindex(R_q), j in eachindex(Z_q)]
    b_q = [Z_q[j] + eps_b * cos(two * pi_T * a_q[i, j])
           for i in eachindex(R_q), j in eachindex(Z_q)]
    a_c = field_view(u, lay, :a)
    b_c = field_view(u, lay, :b)
    SimpleSplines.mass_solve!(
        a_c, model.M_free_mu, fs_f.X0 * (a_q .* W_w) * fs_f.Y0T, model.work.work_free)
    SimpleSplines.mass_solve!(
        b_c, model.M_free_mu, fs_f.X0 * (b_q .* W_w) * fs_f.Y0T, model.work.work_free)
    return u
end

function _mt6_make_nontrivial_state(
        model::MetriplecticMHDClebsch{T};
        alpha0 = convert(T, 0.08),
        lambda0 = convert(T, -0.06)
) where {T}
    return blob_metriplectic_mhd(
        model; blobs = _mt6_asymmetric_blobs(T), alpha0 = alpha0, lambda0 = lambda0)
end

function _mt6_make_nontrivial_state(
        model::MetriplecticMHDAugmentedClebsch{T};
        alpha0 = convert(T, 0.07),
        lambda0 = convert(T, -0.05),
        pi_a0 = convert(T, 0.05),
        pi_b0 = convert(T, -0.04),
        deform = false
) where {T}
    u = blob_metriplectic_mhd(
        model;
        blobs = _mt6_asymmetric_blobs(T),
        alpha0 = alpha0, lambda0 = lambda0,
        pi_a0 = pi_a0, pi_b0 = pi_b0)
    if deform
        _mt6_deform_labels!(u, model)
        project_constraints!(u, model)
    end
    return u
end

function _mt6_spectral_norm_lb(J_mat::Matrix{Float64})
    n = size(J_mat, 2)
    x = fill(inv(sqrt(Float64(n))), n)
    y = Vector{Float64}(undef, size(J_mat, 1))
    sigma = 0.0
    for _ in 1:16
        mul!(y, J_mat, x)
        ny = norm(y)
        (isfinite(ny) && ny > 0.0) || break
        sigma = ny
        mul!(x, transpose(J_mat), y)
        nx = norm(x)
        (isfinite(nx) && nx > 0.0) || break
        x ./= nx
    end
    return sigma
end

function _mt6_check_forwarddiff_jvp(
        @nospecialize(model), u::Vector{T}, v::Vector{T}; tol_ulps = convert(T, 8)
) where {T}
    n = state_length(model)
    Jv = Vector{T}(undef, n)
    jvp!(Jv, model, u, v)
    @test eltype(Jv) === T
    @test all(isfinite, Jv)

    # Exact ForwardDiff directional derivative using a shared Dual tag
    D = ForwardDiff.Dual{Nothing, T, 1}
    u_d = D[D(u[i], ForwardDiff.Partials((v[i],))) for i in 1:n]
    r_d = Vector{D}(undef, n)
    residual!(r_d, model, u_d)
    Jv_ad = T[ForwardDiff.partials(r_d[i], 1) for i in 1:n]
    @test eltype(Jv_ad) === T
    @test all(isfinite, Jv_ad)

    scale = max(norm(Jv_ad), one(T))
    err = norm(Jv .- Jv_ad)
    @test isfinite(err) && isfinite(scale)
    if isfinite(err) && isfinite(scale) && err > tol_ulps * eps(T) * scale
        # Rigorous spectral-norm lower bound sigma <= ||J||_2 via power iteration (no LAPACK SVD)
        J_mat = Matrix{Float64}(undef, n, n)
        e_k = zeros(T, n)
        col = Vector{T}(undef, n)
        for k in 1:n
            e_k[k] = one(T)
            jvp!(col, model, u, e_k)
            e_k[k] = zero(T)
            J_mat[:, k] .= Float64.(col)
        end
        scale = max(scale, convert(T, _mt6_spectral_norm_lb(J_mat)) * norm(v))
    end
    @test isfinite(err) && isfinite(scale)
    @test err <= tol_ulps * eps(T) * scale
    return err / scale
end

function _mt6_check_forwarddiff_dg_jvp(
        @nospecialize(model), u_prev::Vector{T}, u_next::Vector{T}, v::Vector{T}, dt::T;
        tol_ulps = convert(T, 8)
) where {T}
    n = state_length(model)
    Jv = Vector{T}(undef, n)
    Magnetohydrodynamics.dg_jvp!(Jv, model, u_prev, u_next, v, dt)
    @test eltype(Jv) === T
    @test all(isfinite, Jv)

    D = ForwardDiff.Dual{Nothing, T, 1}
    un_d = D[D(u_next[i], ForwardDiff.Partials((v[i],))) for i in 1:n]
    F_d = Vector{D}(undef, n)
    Magnetohydrodynamics.dg_residual!(F_d, model, u_prev, un_d, dt)
    Jv_ad = T[ForwardDiff.partials(F_d[i], 1) for i in 1:n]
    @test eltype(Jv_ad) === T
    @test all(isfinite, Jv_ad)

    scale = max(norm(Jv_ad), one(T))
    err = norm(Jv .- Jv_ad)
    @test isfinite(err) && isfinite(scale)
    if isfinite(err) && isfinite(scale) && err > tol_ulps * eps(T) * scale
        J_mat = Matrix{Float64}(undef, n, n)
        e_k = zeros(T, n)
        col = Vector{T}(undef, n)
        for k in 1:n
            e_k[k] = one(T)
            Magnetohydrodynamics.dg_jvp!(col, model, u_prev, u_next, e_k, dt)
            e_k[k] = zero(T)
            J_mat[:, k] .= Float64.(col)
        end
        scale = max(scale, convert(T, _mt6_spectral_norm_lb(J_mat)) * norm(v))
    end
    @test isfinite(err) && isfinite(scale)
    @test err <= tol_ulps * eps(T) * scale
    return err / scale
end
