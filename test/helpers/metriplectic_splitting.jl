using ForwardDiff
using GeometricBase
using GeometricSolvers
using LinearAlgebra
using Magnetohydrodynamics
using Random
using SimpleSplines
using SparseArrays
using Test

struct _MT4OffsetVec{T} <: AbstractVector{T}
    data::Vector{T}
end
Base.size(v::_MT4OffsetVec) = (length(v.data),)
Base.axes(v::_MT4OffsetVec) = (0:(length(v.data) - 1),)
Base.getindex(v::_MT4OffsetVec, i::Int) = v.data[i + 1]
Base.setindex!(v::_MT4OffsetVec, x, i::Int) = (v.data[i + 1] = x)

struct _MT4DualTag end

@noinline function _mt4_alloc1(f::F, a::A) where {F, A}
    f(a)
    return @allocated f(a)
end

@noinline function _mt4_alloc2(f::F, a::A, b::B) where {F, A, B}
    f(a, b)
    return @allocated f(a, b)
end

@noinline function _mt4_alloc4(f::F, a::A, b::B, c::C, d::D) where {F, A, B, C, D}
    f(a, b, c, d)
    return @allocated f(a, b, c, d)
end

@noinline function _mt4_alloc6(
        f::F, a::A, b::B, c::C, d::D, e::E, g::G) where {F, A, B, C, D, E, G}
    f(a, b, c, d, e, g)
    return @allocated f(a, b, c, d, e, g)
end

function _mt4_meshes(::Type{T}, nR::Int, nZ::Int; graded::Bool = false) where {T}
    domR = convert(T, 9.5) .. convert(T, 10.5)
    domZ = convert(T, -0.5) .. convert(T, 0.5)
    if graded
        return GradedMesh(nR, domR), GradedMesh(nZ, domZ)
    else
        return UniformMesh(nR, domR), UniformMesh(nZ, domZ)
    end
end

function _mt4_blob_state(
        model::MetriplecticMHDPotential{T};
        phi0 = convert(T, 0.08),
        seed::Int = 23,
        vp_amp = convert(T, 0.0)
) where {T}
    blobs = ((convert(T, 9.85), convert(T, 0.05), convert(T, 0.18),
        convert(T, 0.7), convert(T, 3.0)),)
    u = blob_metriplectic_mhd(model; blobs = blobs, phi0 = convert(T, phi0))
    if !iszero(vp_amp)
        rng = MersenneTwister(seed)
        vp = field_view(u, layout(model), :varpi)
        for idx in eachindex(vp)
            vp[idx] += convert(T, Float64(vp_amp) * randn(rng))
        end
        project_constraints!(u, model)
    end
    return u
end

function _mt4_chain_laplacian(::Type{T}, n::Int; weights = nothing) where {T}
    L = zeros(T, n, n)
    for i in 1:(n - 1)
        w = weights === nothing ? one(T) : convert(T, weights[i])
        L[i, i] += w
        L[i + 1, i + 1] += w
        L[i, i + 1] -= w
        L[i + 1, i] -= w
    end
    return L
end

function _mt4_quad_temperatures(model::MetriplecticMHDPotential{T}, u::AbstractVector{T}) where {T}
    lay = layout(model)
    fs_f = model.space.dynamical.m
    m = field_view(u, lay, :m)
    st = field_view(u, lay, :stilde)
    m_q = fs_f.X0T * m * fs_f.Y0
    st_q = fs_f.X0T * st * fs_f.Y0
    gm1 = model.gamma - one(T)
    T_q = similar(m_q)
    for j in axes(m_q, 2), i in axes(m_q, 1)

        mv = m_q[i, j]
        T_q[i, j] = gm1 * model.V_q[i] * (mv^gm1) * exp(gm1 * (st_q[i, j] / mv))
    end
    return T_q
end

function _mt4_dual_mh_residual_generic(
        y::AbstractVector{R},
        m_prev::AbstractVector{T},
        T_prev::AbstractVector{T},
        st_prev::AbstractVector{T},
        R_vec::AbstractVector{T},
        V_vec::AbstractVector{T},
        mu_vec::AbstractVector{T},
        L::AbstractMatrix{T},
        dt::T,
        D::T,
        kappa::T,
        gamma::T,
        cross_coupling::Symbol
) where {T <: AbstractFloat, R <: Real}
    n = length(m_prev)
    gR = convert(R, gamma)
    inv_gm1 = inv(gR - one(R))
    g_ratio = gR * inv_gm1
    two = convert(R, 2)
    dt_R = convert(R, dt)
    D_R = convert(R, D)
    kap_R = convert(R, kappa)
    fickian = cross_coupling === :fickian

    m_c = Vector{R}(undef, n)
    T_c = Vector{R}(undef, n)
    n_bar = Vector{R}(undef, n)
    Tb = Vector{R}(undef, n)
    a = Vector{R}(undef, n)
    b = Vector{R}(undef, n)
    for i in 1:n
        xim = y[i]
        th = y[n + i]
        r_i = convert(R, R_vec[i])
        inv_r2 = inv(r_i * r_i)
        log_m = (th - gR) * inv_gm1 + two * log(r_i) - xim
        mi = exp(log_m)
        Ti = exp(th)
        si = xim + g_ratio
        sti = mi * si
        m_c[i] = mi
        T_c[i] = Ti
        n0_i = convert(R, m_prev[i]) * inv_r2
        ni = mi * inv_r2
        n_bar[i] = Magnetohydrodynamics._logmean_unchecked(n0_i, ni)
        hmi, Tbi = Magnetohydrodynamics._dg_internal_energy_unchecked(
            convert(R, m_prev[i]), convert(R, st_prev[i]), mi, sti,
            convert(R, V_vec[i]), gR)
        Tb[i] = Tbi
        a[i] = -hmi / Tbi
        b[i] = inv(Tbi)
    end

    div_Jm = zeros(R, n)
    div_Jq = zeros(R, n)
    for i in 1:(n - 1), j in (i + 1):n

        w_e = -convert(R, L[i, j])
        w_e > zero(R) || continue
        n_e = Magnetohydrodynamics._logmean_unchecked(n_bar[i], n_bar[j])
        Xm = a[j] - a[i]
        dT_ij = Tb[i] - Tb[j]
        Lmm = w_e * D_R * n_e
        if fickian
            sq_i = sqrt(Tb[i])
            sq_j = sqrt(Tb[j])
            T_e = sq_i * sq_j
            r_ij = sq_i / sq_j
            c_mq = Lmm * inv_gm1
            L_eff = w_e * kap_R + c_mq * inv_gm1
            Jm = Lmm * Xm + c_mq * (r_ij - inv(r_ij))
            Jq = (c_mq * T_e) * Xm + L_eff * dT_ij
        else
            Jm = Lmm * Xm
            Jq = (w_e * kap_R) * dT_ij
        end
        div_Jm[i] -= Jm
        div_Jm[j] += Jm
        div_Jq[i] -= Jq
        div_Jq[j] += Jq
    end

    F = Vector{R}(undef, 2 * n)
    for i in 1:n
        mui = convert(R, mu_vec[i])
        ui = (m_c[i] * T_c[i]) * inv_gm1
        up_i = (convert(R, m_prev[i]) * convert(R, T_prev[i])) * inv_gm1
        F[i] = mui * (m_c[i] - convert(R, m_prev[i])) - dt_R * div_Jm[i]
        F[n + i] = mui * (ui - up_i) - dt_R * div_Jq[i]
    end
    return F
end

function _mt4_elliptic_residual(model::MetriplecticMHDPotential{T}, u::AbstractVector{T}) where {T}
    lay = layout(model)
    m = field_view(u, lay, :m)
    vp = field_view(u, lay, :varpi)
    phi = field_view(u, lay, :phi)
    w = model.work
    Sm_phi = similar(phi)
    M_vp = similar(vp)
    Magnetohydrodynamics._mt_apply_S_m!(Sm_phi, model, m, phi, w; add = false)
    Magnetohydrodynamics._apply_mass!(M_vp, w.tmp_d, model.M_R_dir_mu, model.M_Z_dir_T, vp)
    return norm(Sm_phi .- M_vp) / max(norm(M_vp), one(T))
end
