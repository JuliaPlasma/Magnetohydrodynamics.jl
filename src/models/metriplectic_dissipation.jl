# Local physical metriplectic dissipation operators for MetriplecticMHDPotential:
#   - JorekViscosity(eta; order = 1): metriplectic completion of JOREK A_1^k hyperviscosity
#   - NewtonianViscosity(eta, zeta_b): 3D axisymmetric cylindrical Navier-Stokes stress tensor
#   - OnsagerDiffusion(D, kappa; coupling, cross_coupling): 2x2 PSD Onsager mass-heat four-bracket
#
# All operators implement exact discrete First Law (dH = 0), mass conservation (dM = 0),
# Second Law (dS >= 0), Onsager-Casimir T-even parity, exact analytic jvp! / dg_jvp!,
# non-clamped non-positive density/temperature propagation, and 0-byte hot paths.

# ---------------------------------------------------------------------------
# Shared parameter validation helpers
# ---------------------------------------------------------------------------

function _promote_mt_diss_arg(owner::String, name::String, val)
    if !(val isa Real) || val isa Bool || !isfinite(val) || val < 0
        throw(ArgumentError(
            "$owner: $name must be a finite Real >= 0 (not Bool), got $(repr(val))"))
    end
    val_f = val isa AbstractFloat ? val : float(val)
    if !(val_f isa AbstractFloat)
        throw(ArgumentError(
            "$owner: float($name) must be an AbstractFloat, got $(typeof(val_f)) for $name = $(repr(val))"))
    end
    return val_f
end

function _validate_mt_diss_coeff(
        owner::String, name::String, val, ::Type{T}
) where {T <: AbstractFloat}
    _promote_mt_diss_arg(owner, name, val)
    val_T = convert(T, val)
    isfinite(val_T) || throw(ArgumentError(
        "$owner: $name overflows in $T for $name = $(repr(val))"))
    if val > 0 && iszero(val_T)
        throw(ArgumentError(
            "$owner: positive $name underflows to zero in $T for $name = $(repr(val))"))
    end
    return iszero(val_T) ? zero(T) : val_T
end

# ---------------------------------------------------------------------------
# 1. JorekViscosity(eta; order = 1)
# ---------------------------------------------------------------------------

@doc raw"""
    JorekViscosity(eta; order = 1)
    JorekViscosity(; eta = 0.0, order = 1)
    JorekViscosity{T}(eta; order = 1)
    JorekViscosity{T}(; eta = zero(T), order = 1)

Metriplectic completion of JOREK ``A_1``-viscosity and hyperviscosity ``A_1^k``
(``k = \text{order} \ge 1``) for [`MetriplecticMHDPotential`](@ref).

Uses the discrete ``L^2(\Omega, dV)``-projected scalar operator
``A_{1,h} = -\mathbb{M}_{V,\mathrm{dir}}^{-1}\mathbb{S}_1`` on homogeneous `Dirichlet()`
``V^0_0`` to form the positive-semidefinite four-bracket operator
``\mathbb{B}_{\eta,k} = \eta (A_{1,h}^k)^\top \mathbb{M}_{\mu,\mathrm{dir}} A_{1,h}^k``
(without alternating ``(-1)^{k+1}`` signs so kinetic energy decays for every ``k \ge 1``)
paired with exact nonnegative viscous heating
``r_{\tilde{s},I} = \sum_q W_{\mu,q} B_{\mathrm{free},I}(x_q)\,(\eta / \bar{T}_h(x_q))(A_{1,h}^k \bar{\Phi})(x_q)^2``.

Conserves total energy ``H_h`` and total mass ``M_h`` to solver tolerance with
``\Delta S_h \ge 0`` under [`DiscreteGradient`](@ref) and satisfies ``\mathcal{T}``-even
Onsager–Casimir parity. Setting ``\eta = 0`` short-circuits cleanly and matches ideal
[`MetriplecticMHDPotential`](@ref) bit-for-bit.
"""
struct JorekViscosity{T <: AbstractFloat} <: AbstractMetriplecticDissipation
    eta::T
    order::Int
    function JorekViscosity{T}(eta; order = 1) where {T <: AbstractFloat}
        isconcretetype(T) || throw(ArgumentError(
            "JorekViscosity: type parameter T must be a concrete AbstractFloat type, got $T"))
        eta_T = _validate_mt_diss_coeff("JorekViscosity", "eta", eta, T)
        if !(order isa Integer) || order isa Bool || order < 1 || order > typemax(Int)
            throw(ArgumentError(
                "JorekViscosity: order must be an Integer >= 1 (not Bool), got $(repr(order))"))
        end
        return new{T}(eta_T, Int(order))
    end
end

function JorekViscosity(eta; order = 1)
    eta_f = _promote_mt_diss_arg("JorekViscosity", "eta", eta)
    return JorekViscosity{typeof(eta_f)}(eta; order = order)
end

JorekViscosity(; eta = 0.0, order = 1) = JorekViscosity(eta; order = order)
function JorekViscosity{T}(; eta = zero(T), order = 1) where {T <: AbstractFloat}
    return JorekViscosity{T}(eta; order = order)
end

Base.eltype(::JorekViscosity{T}) where {T} = T
Base.eltype(::Type{<:JorekViscosity{T}}) where {T} = T
Base.:(==)(a::JorekViscosity, b::JorekViscosity) = a.eta == b.eta && a.order == b.order
function Base.hash(d::JorekViscosity, h::UInt)
    return hash(d.order, hash(d.eta, hash(:JorekViscosity, h)))
end
@inline _has_active_metriplectic_dissipation(d::JorekViscosity) = !iszero(d.eta)

function _adapt_metriplectic_dissipation(
        d::JorekViscosity, ::Type{T}, pR::Int, pZ::Int
) where {T}
    eta_T = _validate_mt_diss_coeff("MetriplecticMHDPotential", "dissipation eta", d.eta, T)
    return JorekViscosity{T}(eta_T; order = d.order)
end

struct _JorekViscosityScratch{R, WV}
    u_cur::Matrix{R}
    u_next::Matrix{R}
    du_cur::Matrix{R}
    du_next::Matrix{R}
    tmp_d1::Matrix{R}
    tmp_d2::Matrix{R}
    tmp_qR_d::Matrix{R}
    tmp_qR_f::Matrix{R}
    u_q::Matrix{R}
    du_q::Matrix{R}
    T_q::Matrix{R}
    dT_q::Matrix{R}
    q_heat::Matrix{R}
    r_st_buf::Matrix{R}
    work_V::WV
end

function _JorekViscosityScratch(
        ::Type{R},
        nR_f::Int, nZ_f::Int,
        nR_d::Int, nZ_d::Int,
        Q_R::Int, Q_Z::Int,
        M_V_dir::SimpleSplines.KroneckerMass
) where {R}
    wv = SimpleSplines.mass_workspace(M_V_dir, R)
    return _JorekViscosityScratch{R, typeof(wv)}(
        Matrix{R}(undef, nR_d, nZ_d),
        Matrix{R}(undef, nR_d, nZ_d),
        Matrix{R}(undef, nR_d, nZ_d),
        Matrix{R}(undef, nR_d, nZ_d),
        Matrix{R}(undef, nR_d, nZ_d),
        Matrix{R}(undef, nR_d, nZ_d),
        Matrix{R}(undef, Q_R, nZ_d),
        Matrix{R}(undef, Q_R, nZ_f),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, nR_f, nZ_f),
        wv
    )
end

struct _JorekViscosityWorkspace{T, MV <: SimpleSplines.KroneckerMass{T, 2}, WV}
    M_R_r3::SparseArrays.SparseMatrixCSC{T, Int}
    K_R_r3::SparseArrays.SparseMatrixCSC{T, Int}
    K_Z_dir_T::SparseArrays.SparseMatrixCSC{T, Int}
    M_V_dir::MV
    scratch::_JorekViscosityScratch{T, WV}
end

function _build_mt_r3_dir_operators(fs_d::FieldSpace{T}) where {T}
    qR_d, qZ_d = SimpleSplines.quadratures(fs_d.quadrature)
    M_R_r3 = SparseArrays.SparseMatrixCSC{T, Int}(
        SimpleSplines.weighted_matrix(qR_d, r -> r * r * r, 0, 0))
    K_R_r3 = SparseArrays.SparseMatrixCSC{T, Int}(
        SimpleSplines.weighted_matrix(qR_d, r -> r * r * r, 1, 1))
    K_Z_dir = SimpleSplines.weighted_matrix(qZ_d, z -> one(T), 1, 1)
    K_Z_dir_T = SparseArrays.SparseMatrixCSC{T, Int}(transpose(K_Z_dir))
    M_R_V = SparseArrays.SparseMatrixCSC{T, Int}(
        SimpleSplines.weighted_matrix(qR_d, identity, 0, 0))

    if !(all(isfinite, M_R_r3.nzval) && all(isfinite, K_R_r3.nzval) &&
         all(isfinite, K_Z_dir_T.nzval) && all(isfinite, M_R_V.nzval) &&
         all(i -> M_R_r3[i, i] > zero(T), 1:size(M_R_r3, 1)) &&
         all(i -> M_R_V[i, i] > zero(T), 1:size(M_R_V, 1)))
        throw(ArgumentError(
            "MetriplecticMHDPotential: JorekViscosity R^3 operators overflow or underflow $T on the given domain"))
    end

    M_V_dir = SimpleSplines.KroneckerMass(
        SimpleSplines.BandedMass(M_R_V),
        SimpleSplines.mass_operator(qZ_d)
    )
    return M_R_r3, K_R_r3, K_Z_dir, K_Z_dir_T, M_V_dir
end

@inline function _add_free_load_mu!(
        out::AbstractMatrix,
        q_mat::Matrix{R},
        tmp_qR_f::Matrix{R},
        r_buf::Matrix{R},
        fs_f::Union{FieldSpace{T}, _ScalarOps{T}}
) where {T, R}
    LinearAlgebra.mul!(tmp_qR_f, q_mat, fs_f.Y0T)
    LinearAlgebra.mul!(r_buf, fs_f.X0, tmp_qR_f)
    @inbounds for idx in eachindex(out, r_buf)
        out[idx] += r_buf[idx]
    end
    return out
end

function _build_metriplectic_workspace(d::JorekViscosity{T}, model_data) where {T}
    fs_f = model_data.fs_m
    fs_d = model_data.fs_dir
    nR_f, nZ_f = size(fs_f)
    nR_d, nZ_d = size(fs_d)
    Q_R, Q_Z = size(fs_f.W_unweighted)

    M_R_r3, K_R_r3, _, K_Z_dir_T, M_V_dir = _build_mt_r3_dir_operators(fs_d)
    scratch = _JorekViscosityScratch(T, nR_f, nZ_f, nR_d, nZ_d, Q_R, Q_Z, M_V_dir)
    return _JorekViscosityWorkspace{T, typeof(M_V_dir), typeof(scratch.work_V)}(
        M_R_r3, K_R_r3, K_Z_dir_T, M_V_dir, scratch)
end

@inline function _get_jorek_scratch(
        dw::_JorekViscosityWorkspace{T}, ::Type{R},
        nR_f::Int, nZ_f::Int, nR_d::Int, nZ_d::Int, Q_R::Int, Q_Z::Int
) where {T, R}
    if R === T
        return dw.scratch
    else
        return _JorekViscosityScratch(R, nR_f, nZ_f, nR_d, nZ_d, Q_R, Q_Z, dw.M_V_dir)
    end
end

# Apply A_{1,h}^k * in_mat = (-M_V_dir^{-1} S_1)^k * in_mat on b_dir into out.
function _mt_apply_A1_power!(
        out::Matrix{R},
        in_mat::AbstractMatrix,
        order::Int,
        M_R_r3::SparseArrays.SparseMatrixCSC{T, Int},
        K_R_r3::SparseArrays.SparseMatrixCSC{T, Int},
        M_Z_dir_T::SparseArrays.SparseMatrixCSC{T, Int},
        K_Z_dir_T::SparseArrays.SparseMatrixCSC{T, Int},
        M_V_dir::SimpleSplines.KroneckerMass{T, 2},
        tmp_d1::Matrix{R},
        tmp_d2::Matrix{R},
        work_V
) where {T, R}
    _apply_stiffness!(tmp_d2, tmp_d1, M_R_r3, K_R_r3, M_Z_dir_T, K_Z_dir_T, in_mat)
    SimpleSplines.mass_solve!(out, M_V_dir, tmp_d2, work_V)
    @inbounds for idx in eachindex(out)
        out[idx] = -out[idx]
    end
    for _ in 2:order
        _apply_stiffness!(tmp_d2, tmp_d1, M_R_r3, K_R_r3, M_Z_dir_T, K_Z_dir_T, out)
        SimpleSplines.mass_solve!(out, M_V_dir, tmp_d2, work_V)
        @inbounds for idx in eachindex(out)
            out[idx] = -out[idx]
        end
    end
    return out
end

function _mt_apply_A1_power!(
        out::Matrix{R},
        in_mat::AbstractMatrix,
        order::Int,
        dw::_JorekViscosityWorkspace{T},
        M_Z_dir_T::SparseArrays.SparseMatrixCSC{T, Int},
        ds::_JorekViscosityScratch{R}
) where {T, R}
    return _mt_apply_A1_power!(
        out, in_mat, order, dw.M_R_r3, dw.K_R_r3, M_Z_dir_T, dw.K_Z_dir_T,
        dw.M_V_dir, ds.tmp_d1, ds.tmp_d2, ds.work_V)
end

# Apply (A_{1,h}^k)' * in_mat = (-S_1 M_V_dir^{-1})^k * in_mat on b_dir into out.
function _mt_apply_A1T_power!(
        out::Matrix{R},
        in_mat::AbstractMatrix,
        order::Int,
        M_R_r3::SparseArrays.SparseMatrixCSC{T, Int},
        K_R_r3::SparseArrays.SparseMatrixCSC{T, Int},
        M_Z_dir_T::SparseArrays.SparseMatrixCSC{T, Int},
        K_Z_dir_T::SparseArrays.SparseMatrixCSC{T, Int},
        M_V_dir::SimpleSplines.KroneckerMass{T, 2},
        tmp_d1::Matrix{R},
        tmp_d2::Matrix{R},
        work_V
) where {T, R}
    SimpleSplines.mass_solve!(tmp_d2, M_V_dir, in_mat, work_V)
    _apply_stiffness!(out, tmp_d1, M_R_r3, K_R_r3, M_Z_dir_T, K_Z_dir_T, tmp_d2)
    @inbounds for idx in eachindex(out)
        out[idx] = -out[idx]
    end
    for _ in 2:order
        SimpleSplines.mass_solve!(tmp_d2, M_V_dir, out, work_V)
        _apply_stiffness!(out, tmp_d1, M_R_r3, K_R_r3, M_Z_dir_T, K_Z_dir_T, tmp_d2)
        @inbounds for idx in eachindex(out)
            out[idx] = -out[idx]
        end
    end
    return out
end

@noinline function _add_jorek_residual!(
        r_stilde::AbstractMatrix,
        r_varpi::AbstractMatrix,
        g::_MetriplecticPotentialGeom{T},
        diss::JorekViscosity{T},
        dw::_JorekViscosityWorkspace{T},
        phi_eval::AbstractMatrix,
        T_hat::AbstractMatrix,
        scale::R,
        ::Type{R}
) where {T, R}
    fs_f = g.fs_stilde
    fs_d = g.fs_dir
    nR_f, nZ_f = size(r_stilde)
    nR_d, nZ_d = size(r_varpi)
    Q_R, Q_Z = size(fs_f.W_weighted)
    ds = _get_jorek_scratch(dw, R, nR_f, nZ_f, nR_d, nZ_d, Q_R, Q_Z)

    eta_R = convert(R, diss.eta)
    k = diss.order

    # 1. u = A_{1,h}^k * phi_eval
    _mt_apply_A1_power!(ds.u_cur, phi_eval, k, dw, g.M_Z_dir_T, ds)

    # 2. r_varpi_visc = -eta * (A_{1,h}^k)' * M_dir_mu * u
    _apply_mass!(ds.u_next, ds.tmp_d1, g.M_R_dir_mu, g.M_Z_dir_T, ds.u_cur)
    _mt_apply_A1T_power!(
        ds.tmp_d2, ds.u_next, k, dw.M_R_r3, dw.K_R_r3, g.M_Z_dir_T, dw.K_Z_dir_T,
        dw.M_V_dir, ds.tmp_d1, ds.du_cur, ds.work_V)
    neg_scale_eta = -scale * eta_R
    @inbounds for idx in eachindex(r_varpi, ds.tmp_d2)
        r_varpi[idx] += neg_scale_eta * ds.tmp_d2[idx]
    end

    # 3. Viscous heating into stilde: +scale * load_mu(eta * u^2 / T_h)
    LinearAlgebra.mul!(ds.tmp_qR_d, fs_d.X0T, ds.u_cur)
    LinearAlgebra.mul!(ds.u_q, ds.tmp_qR_d, fs_d.Y0)
    LinearAlgebra.mul!(ds.tmp_qR_f, fs_f.X0T, T_hat)
    LinearAlgebra.mul!(ds.T_q, ds.tmp_qR_f, fs_f.Y0)

    u_q = ds.u_q
    T_q = ds.T_q
    q_heat = ds.q_heat
    W_w = fs_f.W_weighted
    scale_eta = scale * eta_R
    nanR = convert(R, NaN)
    @inbounds for idx in eachindex(q_heat, u_q, T_q, W_w)
        Tv = T_q[idx]
        if Tv > zero(R)
            uv = u_q[idx]
            c_wt = scale_eta * convert(R, W_w[idx])
            q_heat[idx] = (c_wt * uv) * (uv / Tv)
        else
            q_heat[idx] = nanR
        end
    end

    _add_free_load_mu!(r_stilde, q_heat, ds.tmp_qR_f, ds.r_st_buf, fs_f)
    return nothing
end

@inline function _add_jorek_residual!(
        r_stilde::AbstractMatrix,
        r_varpi::AbstractMatrix,
        model::MetriplecticMHDPotential{T},
        diss::JorekViscosity{T},
        dw::_JorekViscosityWorkspace{T},
        phi_eval::AbstractMatrix,
        T_hat::AbstractMatrix,
        scale::R,
        ::Type{R}
) where {T, R}
    return _add_jorek_residual!(
        r_stilde, r_varpi, model.geom, diss, dw, phi_eval, T_hat, scale, R)
end

@noinline function _add_jorek_jvp!(
        Jv_stilde::AbstractMatrix,
        Jv_varpi::AbstractMatrix,
        g::_MetriplecticPotentialGeom{T},
        diss::JorekViscosity{T},
        dw::_JorekViscosityWorkspace{T},
        phi_eval::AbstractMatrix,
        T_hat::AbstractMatrix,
        dphi_in::AbstractMatrix,
        dT_hat::AbstractMatrix,
        scale::R,
        phi_scale::R,
        ::Type{R}
) where {T, R}
    fs_f = g.fs_stilde
    fs_d = g.fs_dir
    nR_f, nZ_f = size(Jv_stilde)
    nR_d, nZ_d = size(Jv_varpi)
    Q_R, Q_Z = size(fs_f.W_weighted)
    ds = _get_jorek_scratch(dw, R, nR_f, nZ_f, nR_d, nZ_d, Q_R, Q_Z)

    eta_R = convert(R, diss.eta)
    k = diss.order

    # u = A_{1,h}^k * phi_eval, du = phi_scale * A_{1,h}^k * dphi_in
    _mt_apply_A1_power!(ds.u_cur, phi_eval, k, dw, g.M_Z_dir_T, ds)
    _mt_apply_A1_power!(ds.du_cur, dphi_in, k, dw, g.M_Z_dir_T, ds)
    if phi_scale != one(R)
        @inbounds for idx in eachindex(ds.du_cur)
            ds.du_cur[idx] *= phi_scale
        end
    end

    # Tangent of r_varpi_visc = -scale * eta * (A_{1,h}^k)' * M_dir_mu * du
    _apply_mass!(ds.u_next, ds.tmp_d1, g.M_R_dir_mu, g.M_Z_dir_T, ds.du_cur)
    _mt_apply_A1T_power!(
        ds.tmp_d2, ds.u_next, k, dw.M_R_r3, dw.K_R_r3, g.M_Z_dir_T, dw.K_Z_dir_T,
        dw.M_V_dir, ds.tmp_d1, ds.du_next, ds.work_V)
    neg_scale_eta = -scale * eta_R
    @inbounds for idx in eachindex(Jv_varpi, ds.tmp_d2)
        Jv_varpi[idx] += neg_scale_eta * ds.tmp_d2[idx]
    end

    # Tangent of viscous heating: scale * eta * (2 * u * du / T - u^2 * dT / T^2)
    LinearAlgebra.mul!(ds.tmp_qR_d, fs_d.X0T, ds.u_cur)
    LinearAlgebra.mul!(ds.u_q, ds.tmp_qR_d, fs_d.Y0)
    LinearAlgebra.mul!(ds.tmp_qR_d, fs_d.X0T, ds.du_cur)
    LinearAlgebra.mul!(ds.du_q, ds.tmp_qR_d, fs_d.Y0)
    LinearAlgebra.mul!(ds.tmp_qR_f, fs_f.X0T, T_hat)
    LinearAlgebra.mul!(ds.T_q, ds.tmp_qR_f, fs_f.Y0)
    LinearAlgebra.mul!(ds.tmp_qR_f, fs_f.X0T, dT_hat)
    LinearAlgebra.mul!(ds.dT_q, ds.tmp_qR_f, fs_f.Y0)

    u_q = ds.u_q
    du_q = ds.du_q
    T_q = ds.T_q
    dT_q = ds.dT_q
    q_heat = ds.q_heat
    W_w = fs_f.W_weighted
    scale_eta = scale * eta_R
    two = convert(R, 2)
    nanR = convert(R, NaN)
    @inbounds for idx in eachindex(q_heat, u_q, du_q, T_q, dT_q, W_w)
        Tv = T_q[idx]
        if Tv > zero(R)
            uv = u_q[idx]
            duv = du_q[idx]
            dTv = dT_q[idx]
            if iszero(uv) && isfinite(duv) && isfinite(dTv)
                q_heat[idx] = zero(R)
            else
                c_wt = scale_eta * convert(R, W_w[idx])
                u_over_T = uv / Tv
                q_heat[idx] = (two * (c_wt * duv)) * u_over_T -
                              ((c_wt * uv) * u_over_T) * (dTv / Tv)
            end
        else
            q_heat[idx] = nanR
        end
    end

    _add_free_load_mu!(Jv_stilde, q_heat, ds.tmp_qR_f, ds.r_st_buf, fs_f)
    return nothing
end

@inline function _add_jorek_jvp!(
        Jv_stilde::AbstractMatrix,
        Jv_varpi::AbstractMatrix,
        model::MetriplecticMHDPotential{T},
        diss::JorekViscosity{T},
        dw::_JorekViscosityWorkspace{T},
        phi_eval::AbstractMatrix,
        T_hat::AbstractMatrix,
        dphi_in::AbstractMatrix,
        dT_hat::AbstractMatrix,
        scale::R,
        phi_scale::R,
        ::Type{R}
) where {T, R}
    return _add_jorek_jvp!(
        Jv_stilde, Jv_varpi, model.geom, diss, dw,
        phi_eval, T_hat, dphi_in, dT_hat, scale, phi_scale, R)
end

@inline function _add_metriplectic_residual!(
        r_m, r_stilde, r_varpi, model, diss::JorekViscosity, diss_work,
        m, stilde, varpi, phi, H_m_hat, T_hat, w, ::Type{R}
) where {R}
    return _add_jorek_residual!(
        r_stilde, r_varpi, model.geom, diss, diss_work, phi, T_hat, one(R), R)
end

@inline function _add_metriplectic_jvp!(
        Jv_m, Jv_stilde, Jv_varpi, model, diss::JorekViscosity, diss_work,
        m, stilde, varpi, phi, H_m_hat, T_hat,
        dm, dstilde, dvarpi, dphi, dH_m_hat, dT_hat, w, ::Type{R}
) where {R}
    return _add_jorek_jvp!(
        Jv_stilde, Jv_varpi, model.geom, diss, diss_work,
        phi, T_hat, dphi, dT_hat, one(R), one(R), R)
end

@inline function _add_metriplectic_dg_residual!(
        F_m, F_stilde, F_varpi, model, diss::JorekViscosity, diss_work,
        m_prev, st_prev, vp_prev, p_prev, m_next, st_next, vp_next, p_next,
        phi_mid_pad, H_m_bar_hat, T_bar_hat, dt_R, w, ::Type{R}
) where {R}
    nR_f, nZ_f = size(phi_mid_pad)
    phi_mid = @view phi_mid_pad[2:(nR_f - 1), 2:(nZ_f - 1)]
    return _add_jorek_residual!(
        F_stilde, F_varpi, model.geom, diss, diss_work, phi_mid, T_bar_hat, -dt_R, R)
end

@inline function _add_metriplectic_dg_jvp!(
        Jv_m, Jv_stilde, Jv_varpi, model, diss::JorekViscosity, diss_work,
        m_prev, st_prev, vp_prev, p_prev, m_next, st_next, vp_next, p_next,
        phi_mid_pad, H_m_bar_hat, T_bar_hat,
        dm, dstilde, dvarpi, dphi, dH_m_bar_hat, dT_bar_hat, dt_R, w, ::Type{R}
) where {R}
    nR_f, nZ_f = size(phi_mid_pad)
    phi_mid = @view phi_mid_pad[2:(nR_f - 1), 2:(nZ_f - 1)]
    return _add_jorek_jvp!(
        Jv_stilde, Jv_varpi, model.geom, diss, diss_work,
        phi_mid, T_bar_hat, dphi, dT_bar_hat, -dt_R, inv(convert(R, 2)), R)
end

# ---------------------------------------------------------------------------
# 2. NewtonianViscosity(eta, zeta_b)
# ---------------------------------------------------------------------------

@doc raw"""
    NewtonianViscosity(eta, zeta_b)
    NewtonianViscosity(; eta = 0.0, zeta_b = 0.0)
    NewtonianViscosity{T}(eta, zeta_b)
    NewtonianViscosity{T}(; eta = zero(T), zeta_b = zero(T))

Full 3D axisymmetric cylindrical Navier–Stokes viscous metric four-bracket for
[`MetriplecticMHDPotential`](@ref) with shear viscosity ``\eta \ge 0`` and active bulk
viscosity ``\zeta_b \ge 0``.

Evaluates the complete 3D cylindrical strain-rate tensor
``E_{RR} = \partial_Z\Phi + R\partial_{RZ}\Phi``, ``E_{ZZ} = -R\partial_{RZ}\Phi``,
``E_{\varphi\varphi} = \partial_Z\Phi``,
``E_{RZ} = \tfrac{1}{2}(R\partial_{ZZ}\Phi - \partial_R\Phi - R\partial_{RR}\Phi)``
using second-derivative B-spline tabulations on `fs_dir.quadrature` (requiring spline
degree ``p \ge 2`` on both axes; throws `ArgumentError` when attached to a ``p = 1``
model), satisfying ``\mathrm{tr}\,\mathbf{E} = \nabla\cdot\vec{v} = 2 v_R / R``, exact
discrete cylindrical integration by parts, Galilean invariance on uniform vertical
translations ``\Phi = -c \ln R``, exact First Law and mass conservation, nonnegative
entropy production, and ``\mathcal{T}``-even parity. Setting ``\eta = \zeta_b = 0``
short-circuits cleanly and matches ideal [`MetriplecticMHDPotential`](@ref) bit-for-bit.
"""
struct NewtonianViscosity{T <: AbstractFloat} <: AbstractMetriplecticDissipation
    eta::T
    zeta_b::T
    function NewtonianViscosity{T}(eta, zeta_b) where {T <: AbstractFloat}
        isconcretetype(T) || throw(ArgumentError(
            "NewtonianViscosity: type parameter T must be a concrete AbstractFloat type, got $T"))
        eta_T = _validate_mt_diss_coeff("NewtonianViscosity", "eta", eta, T)
        zb_T = _validate_mt_diss_coeff("NewtonianViscosity", "zeta_b", zeta_b, T)
        return new{T}(eta_T, zb_T)
    end
end

function NewtonianViscosity(eta, zeta_b)
    eta_f = _promote_mt_diss_arg("NewtonianViscosity", "eta", eta)
    zb_f = _promote_mt_diss_arg("NewtonianViscosity", "zeta_b", zeta_b)
    T = promote_type(typeof(eta_f), typeof(zb_f))
    return NewtonianViscosity{T}(eta, zeta_b)
end

NewtonianViscosity(; eta = 0.0, zeta_b = 0.0) = NewtonianViscosity(eta, zeta_b)
function NewtonianViscosity{T}(; eta = zero(T), zeta_b = zero(T)) where {T <: AbstractFloat}
    return NewtonianViscosity{T}(eta, zeta_b)
end

Base.eltype(::NewtonianViscosity{T}) where {T} = T
Base.eltype(::Type{<:NewtonianViscosity{T}}) where {T} = T
function Base.:(==)(a::NewtonianViscosity, b::NewtonianViscosity)
    return a.eta == b.eta && a.zeta_b == b.zeta_b
end
function Base.hash(d::NewtonianViscosity, h::UInt)
    return hash(d.zeta_b, hash(d.eta, hash(:NewtonianViscosity, h)))
end
@inline function _has_active_metriplectic_dissipation(d::NewtonianViscosity)
    return !iszero(d.eta) || !iszero(d.zeta_b)
end

function _adapt_metriplectic_dissipation(
        d::NewtonianViscosity, ::Type{T}, pR::Int, pZ::Int
) where {T}
    if pR < 2 || pZ < 2
        throw(ArgumentError(
            "NewtonianViscosity requires spline degree p >= 2 on both axes, got ($pR, $pZ)"))
    end
    eta_T = _validate_mt_diss_coeff("MetriplecticMHDPotential", "dissipation eta", d.eta, T)
    zb_T = _validate_mt_diss_coeff(
        "MetriplecticMHDPotential", "dissipation zeta_b", d.zeta_b, T)
    return NewtonianViscosity{T}(eta_T, zb_T)
end

struct _NewtonianViscosityScratch{R}
    tmp_qR_d::Matrix{R}
    tmp_qR_f::Matrix{R}
    phi_R::Matrix{R}
    phi_Z::Matrix{R}
    phi_RR::Matrix{R}
    phi_RZ::Matrix{R}
    phi_ZZ::Matrix{R}
    dphi_R::Matrix{R}
    dphi_Z::Matrix{R}
    dphi_RR::Matrix{R}
    dphi_RZ::Matrix{R}
    dphi_ZZ::Matrix{R}
    T_q::Matrix{R}
    dT_q::Matrix{R}
    q_R::Matrix{R}
    q_Z::Matrix{R}
    q_RR::Matrix{R}
    q_RZ::Matrix{R}
    q_ZZ::Matrix{R}
    q_heat::Matrix{R}
    r_vp_buf::Matrix{R}
    r_st_buf::Matrix{R}
end

function _NewtonianViscosityScratch(
        ::Type{R},
        nR_f::Int, nZ_f::Int,
        nR_d::Int, nZ_d::Int,
        Q_R::Int, Q_Z::Int
) where {R}
    return _NewtonianViscosityScratch{R}(
        Matrix{R}(undef, Q_R, nZ_d),
        Matrix{R}(undef, Q_R, nZ_f),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, nR_d, nZ_d),
        Matrix{R}(undef, nR_f, nZ_f)
    )
end

struct _NewtonianViscosityWorkspace{T}
    X2::SparseArrays.SparseMatrixCSC{T, Int}
    X2T::SparseArrays.SparseMatrixCSC{T, Int}
    Y2::SparseArrays.SparseMatrixCSC{T, Int}
    Y2T::SparseArrays.SparseMatrixCSC{T, Int}
    scratch::_NewtonianViscosityScratch{T}
end

function _build_metriplectic_workspace(d::NewtonianViscosity{T}, model_data) where {T}
    fs_f = model_data.fs_m
    fs_d = model_data.fs_dir
    nR_f, nZ_f = size(fs_f)
    nR_d, nZ_d = size(fs_d)
    Q_R, Q_Z = size(fs_f.W_unweighted)
    qR_d, qZ_d = SimpleSplines.quadratures(fs_d.quadrature)

    X2 = SparseArrays.SparseMatrixCSC{T, Int}(SimpleSplines.basis_values(qR_d, 2))
    Y2 = SparseArrays.SparseMatrixCSC{T, Int}(SimpleSplines.basis_values(qZ_d, 2))
    X2T = SparseArrays.SparseMatrixCSC{T, Int}(transpose(X2))
    Y2T = SparseArrays.SparseMatrixCSC{T, Int}(transpose(Y2))

    scratch = _NewtonianViscosityScratch(T, nR_f, nZ_f, nR_d, nZ_d, Q_R, Q_Z)
    return _NewtonianViscosityWorkspace{T}(X2, X2T, Y2, Y2T, scratch)
end

@inline function _get_newtonian_scratch(
        dw::_NewtonianViscosityWorkspace{T}, ::Type{R},
        nR_f::Int, nZ_f::Int, nR_d::Int, nZ_d::Int, Q_R::Int, Q_Z::Int
) where {T, R}
    if R === T
        return dw.scratch
    else
        return _NewtonianViscosityScratch(R, nR_f, nZ_f, nR_d, nZ_d, Q_R, Q_Z)
    end
end

@inline function _eval_dir_derivs2!(
        pR::Matrix{R}, pZ::Matrix{R}, pRR::Matrix{R}, pRZ::Matrix{R}, pZZ::Matrix{R},
        tmp_qR::Matrix{R}, fs_d::Union{FieldSpace{T}, _ScalarOps{T}},
        dw::_NewtonianViscosityWorkspace{T},
        phi_mat::AbstractMatrix
) where {T, R}
    LinearAlgebra.mul!(tmp_qR, fs_d.X0T, phi_mat)
    LinearAlgebra.mul!(pZ, tmp_qR, fs_d.Y1)
    LinearAlgebra.mul!(pZZ, tmp_qR, dw.Y2)
    LinearAlgebra.mul!(tmp_qR, fs_d.X1T, phi_mat)
    LinearAlgebra.mul!(pR, tmp_qR, fs_d.Y0)
    LinearAlgebra.mul!(pRZ, tmp_qR, fs_d.Y1)
    LinearAlgebra.mul!(tmp_qR, dw.X2T, phi_mat)
    LinearAlgebra.mul!(pRR, tmp_qR, fs_d.Y0)
    return nothing
end

# Pointwise 3D axisymmetric cylindrical strain-rate tensor E(v(phi)).
# Retaining the hoop component E_phiphi = pZ is mandatory for tr(E) = div(v) and cylindrical IBP.
@inline function _cylindrical_strain_pt(
        pR::R, pZ::R, pRR::R, pRZ::R, pZZ::R, r::R
) where {R}
    half = inv(convert(R, 2))
    eRR = pZ + r * pRZ
    eZZ = -r * pRZ
    ephi = pZ
    eRZ = half * (r * pZZ - pR - r * pRR)
    return eRR, eZZ, ephi, eRZ
end

function _mt_eval_cylindrical_strain(
        phi_mat::AbstractMatrix{T},
        fs_d::FieldSpace{T},
        dw::_NewtonianViscosityWorkspace{T},
        R_q::Vector{T}
) where {T}
    Q_R, Q_Z = size(fs_d.W_unweighted)
    nR_f = size(fs_d, 1) + 2
    nZ_f = size(fs_d, 2) + 2
    ds = _NewtonianViscosityScratch(T, nR_f, nZ_f, size(fs_d, 1), size(fs_d, 2), Q_R, Q_Z)
    _eval_dir_derivs2!(
        ds.phi_R, ds.phi_Z, ds.phi_RR, ds.phi_RZ, ds.phi_ZZ,
        ds.tmp_qR_d, fs_d, dw, phi_mat)
    ERR = Matrix{T}(undef, Q_R, Q_Z)
    EZZ = Matrix{T}(undef, Q_R, Q_Z)
    Ephi = Matrix{T}(undef, Q_R, Q_Z)
    ERZ = Matrix{T}(undef, Q_R, Q_Z)
    @inbounds for j in 1:Q_Z, i in 1:Q_R

        eRR, eZZ, ephi, eRZ = _cylindrical_strain_pt(
            ds.phi_R[i, j], ds.phi_Z[i, j], ds.phi_RR[i, j],
            ds.phi_RZ[i, j], ds.phi_ZZ[i, j], R_q[i])
        ERR[i, j] = eRR
        EZZ[i, j] = eZZ
        Ephi[i, j] = ephi
        ERZ[i, j] = eRZ
    end
    return ERR, EZZ, Ephi, ERZ
end

function _assemble_newtonian_vp!(
        r_vp_buf::Matrix{R},
        q_R::Matrix{R}, q_Z::Matrix{R}, q_RR::Matrix{R}, q_RZ::Matrix{R}, q_ZZ::Matrix{R},
        tmp_qR_d::Matrix{R}, fs_d::Union{FieldSpace{T}, _ScalarOps{T}},
        dw::_NewtonianViscosityWorkspace{T}
) where {T, R}
    LinearAlgebra.mul!(tmp_qR_d, q_R, fs_d.Y0T)
    LinearAlgebra.mul!(tmp_qR_d, q_RZ, fs_d.Y1T, one(R), one(R))
    LinearAlgebra.mul!(r_vp_buf, fs_d.X1, tmp_qR_d)

    LinearAlgebra.mul!(tmp_qR_d, q_Z, fs_d.Y1T)
    LinearAlgebra.mul!(tmp_qR_d, q_ZZ, dw.Y2T, one(R), one(R))
    LinearAlgebra.mul!(r_vp_buf, fs_d.X0, tmp_qR_d, one(R), one(R))

    LinearAlgebra.mul!(tmp_qR_d, q_RR, fs_d.Y0T)
    LinearAlgebra.mul!(r_vp_buf, dw.X2, tmp_qR_d, one(R), one(R))
    return r_vp_buf
end

@noinline function _add_newtonian_residual!(
        r_stilde::AbstractMatrix,
        r_varpi::AbstractMatrix,
        g::_MetriplecticPotentialGeom{T},
        diss::NewtonianViscosity{T},
        dw::_NewtonianViscosityWorkspace{T},
        phi_eval::AbstractMatrix,
        T_hat::AbstractMatrix,
        scale::R,
        ::Type{R}
) where {T, R}
    fs_f = g.fs_stilde
    fs_d = g.fs_dir
    nR_f, nZ_f = size(r_stilde)
    nR_d, nZ_d = size(r_varpi)
    Q_R, Q_Z = size(g.RW_u)
    ds = _get_newtonian_scratch(dw, R, nR_f, nZ_f, nR_d, nZ_d, Q_R, Q_Z)

    _eval_dir_derivs2!(
        ds.phi_R, ds.phi_Z, ds.phi_RR, ds.phi_RZ, ds.phi_ZZ,
        ds.tmp_qR_d, fs_d, dw, phi_eval)
    LinearAlgebra.mul!(ds.tmp_qR_f, fs_f.X0T, T_hat)
    LinearAlgebra.mul!(ds.T_q, ds.tmp_qR_f, fs_f.Y0)

    pR = ds.phi_R
    pZ = ds.phi_Z
    pRR = ds.phi_RR
    pRZ = ds.phi_RZ
    pZZ = ds.phi_ZZ
    T_q = ds.T_q
    q_R = ds.q_R
    q_Z = ds.q_Z
    q_RR = ds.q_RR
    q_RZ = ds.q_RZ
    q_ZZ = ds.q_ZZ
    q_heat = ds.q_heat
    R_q = g.R_q
    RW_u = g.RW_u

    eta_R = convert(R, diss.eta)
    zb_R = convert(R, diss.zeta_b)
    two = convert(R, 2)
    two_eta = two * eta_R
    third = inv(convert(R, 3))
    c_iso_coeff = zb_R - two_eta * third
    nanR = convert(R, NaN)

    @inbounds for j in 1:Q_Z, i in 1:Q_R

        r = convert(R, R_q[i])
        wV = scale * convert(R, RW_u[i, j])
        eRR, eZZ, ephi, eRZ = _cylindrical_strain_pt(
            pR[i, j], pZ[i, j], pRR[i, j], pRZ[i, j], pZZ[i, j], r)
        trE = eRR + eZZ + ephi
        c_iso = c_iso_coeff * trE
        tRR = two_eta * eRR + c_iso
        tZZ = two_eta * eZZ + c_iso
        tphi = two_eta * ephi + c_iso
        tRZ = two_eta * eRZ

        # Weak pairing: -int tau : E(psi) dV (exact transpose of _cylindrical_strain_pt)
        q_R[i, j] = wV * tRZ
        q_Z[i, j] = -wV * (tRR + tphi)
        q_RR[i, j] = (wV * r) * tRZ
        q_RZ[i, j] = -(wV * r) * (tRR - tZZ)
        q_ZZ[i, j] = -(wV * r) * tRZ

        Tv = T_q[i, j]
        if Tv > zero(R)
            # Manifestly nonnegative contraction tau : E = 2*eta*|E^0|^2 + zeta_b*(tr E)^2
            tr_third = third * trE
            dRR = eRR - tr_third
            dZZ = eZZ - tr_third
            dphi = ephi - tr_third
            c_eta = wV * two_eta
            c_zb = wV * zb_R
            q_heat[i, j] = ((c_eta * dRR) * (dRR / Tv) + (c_eta * dZZ) * (dZZ / Tv) +
                            (c_eta * dphi) * (dphi / Tv) +
                            (two * c_eta * eRZ) * (eRZ / Tv)) +
                           (c_zb * trE) * (trE / Tv)
        else
            q_heat[i, j] = nanR
        end
    end

    _assemble_newtonian_vp!(
        ds.r_vp_buf, q_R, q_Z, q_RR, q_RZ, q_ZZ, ds.tmp_qR_d, fs_d, dw)
    @inbounds for idx in eachindex(r_varpi, ds.r_vp_buf)
        r_varpi[idx] += ds.r_vp_buf[idx]
    end

    _add_free_load_mu!(r_stilde, q_heat, ds.tmp_qR_f, ds.r_st_buf, fs_f)
    return nothing
end

@inline function _add_newtonian_residual!(
        r_stilde::AbstractMatrix,
        r_varpi::AbstractMatrix,
        model::MetriplecticMHDPotential{T},
        diss::NewtonianViscosity{T},
        dw::_NewtonianViscosityWorkspace{T},
        phi_eval::AbstractMatrix,
        T_hat::AbstractMatrix,
        scale::R,
        ::Type{R}
) where {T, R}
    return _add_newtonian_residual!(
        r_stilde, r_varpi, model.geom, diss, dw, phi_eval, T_hat, scale, R)
end

@noinline function _add_newtonian_jvp!(
        Jv_stilde::AbstractMatrix,
        Jv_varpi::AbstractMatrix,
        g::_MetriplecticPotentialGeom{T},
        diss::NewtonianViscosity{T},
        dw::_NewtonianViscosityWorkspace{T},
        phi_eval::AbstractMatrix,
        T_hat::AbstractMatrix,
        dphi_in::AbstractMatrix,
        dT_hat::AbstractMatrix,
        scale::R,
        phi_scale::R,
        ::Type{R}
) where {T, R}
    fs_f = g.fs_stilde
    fs_d = g.fs_dir
    nR_f, nZ_f = size(Jv_stilde)
    nR_d, nZ_d = size(Jv_varpi)
    Q_R, Q_Z = size(g.RW_u)
    ds = _get_newtonian_scratch(dw, R, nR_f, nZ_f, nR_d, nZ_d, Q_R, Q_Z)

    _eval_dir_derivs2!(
        ds.phi_R, ds.phi_Z, ds.phi_RR, ds.phi_RZ, ds.phi_ZZ,
        ds.tmp_qR_d, fs_d, dw, phi_eval)
    _eval_dir_derivs2!(
        ds.dphi_R, ds.dphi_Z, ds.dphi_RR, ds.dphi_RZ, ds.dphi_ZZ,
        ds.tmp_qR_d, fs_d, dw, dphi_in)
    LinearAlgebra.mul!(ds.tmp_qR_f, fs_f.X0T, T_hat)
    LinearAlgebra.mul!(ds.T_q, ds.tmp_qR_f, fs_f.Y0)
    LinearAlgebra.mul!(ds.tmp_qR_f, fs_f.X0T, dT_hat)
    LinearAlgebra.mul!(ds.dT_q, ds.tmp_qR_f, fs_f.Y0)

    pR = ds.phi_R
    pZ = ds.phi_Z
    pRR = ds.phi_RR
    pRZ = ds.phi_RZ
    pZZ = ds.phi_ZZ
    dpR = ds.dphi_R
    dpZ = ds.dphi_Z
    dpRR = ds.dphi_RR
    dpRZ = ds.dphi_RZ
    dpZZ = ds.dphi_ZZ
    T_q = ds.T_q
    dT_q = ds.dT_q
    q_R = ds.q_R
    q_Z = ds.q_Z
    q_RR = ds.q_RR
    q_RZ = ds.q_RZ
    q_ZZ = ds.q_ZZ
    q_heat = ds.q_heat
    R_q = g.R_q
    RW_u = g.RW_u

    eta_R = convert(R, diss.eta)
    zb_R = convert(R, diss.zeta_b)
    two = convert(R, 2)
    two_eta = two * eta_R
    third = inv(convert(R, 3))
    c_iso_coeff = zb_R - two_eta * third
    nanR = convert(R, NaN)

    @inbounds for j in 1:Q_Z, i in 1:Q_R

        r = convert(R, R_q[i])
        wV = scale * convert(R, RW_u[i, j])
        eRR, eZZ, ephi, eRZ = _cylindrical_strain_pt(
            pR[i, j], pZ[i, j], pRR[i, j], pRZ[i, j], pZZ[i, j], r)
        deRR_raw, deZZ_raw, dephi_raw, deRZ_raw = _cylindrical_strain_pt(
            dpR[i, j], dpZ[i, j], dpRR[i, j], dpRZ[i, j], dpZZ[i, j], r)
        deRR = phi_scale * deRR_raw
        deZZ = phi_scale * deZZ_raw
        dephi = phi_scale * dephi_raw
        deRZ = phi_scale * deRZ_raw

        trE = eRR + eZZ + ephi
        c_iso = c_iso_coeff * trE
        tRR = two_eta * eRR + c_iso
        tZZ = two_eta * eZZ + c_iso
        tphi = two_eta * ephi + c_iso
        tRZ = two_eta * eRZ

        dtrE = deRR + deZZ + dephi
        dc_iso = c_iso_coeff * dtrE
        dtRR = two_eta * deRR + dc_iso
        dtZZ = two_eta * deZZ + dc_iso
        dtphi = two_eta * dephi + dc_iso
        dtRZ = two_eta * deRZ

        q_R[i, j] = wV * dtRZ
        q_Z[i, j] = -wV * (dtRR + dtphi)
        q_RR[i, j] = (wV * r) * dtRZ
        q_RZ[i, j] = -(wV * r) * (dtRR - dtZZ)
        q_ZZ[i, j] = -(wV * r) * dtRZ

        Tv = T_q[i, j]
        if Tv > zero(R)
            dTv = dT_q[i, j]
            if iszero(eRR) && iszero(eZZ) && iszero(ephi) && iszero(eRZ) &&
               isfinite(deRR) && isfinite(deZZ) && isfinite(dephi) && isfinite(deRZ) &&
               isfinite(dTv)
                q_heat[i, j] = zero(R)
            else
                tr_third = third * trE
                dRR = eRR - tr_third
                dZZ = eZZ - tr_third
                dphi = ephi - tr_third
                c_eta = wV * two_eta
                c_zb = wV * zb_R
                diss_over_T = ((c_eta * dRR) * (dRR / Tv) + (c_eta * dZZ) * (dZZ / Tv) +
                               (c_eta * dphi) * (dphi / Tv) +
                               (two * c_eta * eRZ) * (eRZ / Tv)) +
                              (c_zb * trE) * (trE / Tv)
                ddiss_over_T = two * (wV * tRR * (deRR / Tv) + wV * tZZ * (deZZ / Tv) +
                                wV * tphi * (dephi / Tv) +
                                two * (wV * tRZ * (deRZ / Tv)))
                q_heat[i, j] = ddiss_over_T - diss_over_T * (dTv / Tv)
            end
        else
            q_heat[i, j] = nanR
        end
    end

    _assemble_newtonian_vp!(
        ds.r_vp_buf, q_R, q_Z, q_RR, q_RZ, q_ZZ, ds.tmp_qR_d, fs_d, dw)
    @inbounds for idx in eachindex(Jv_varpi, ds.r_vp_buf)
        Jv_varpi[idx] += ds.r_vp_buf[idx]
    end

    _add_free_load_mu!(Jv_stilde, q_heat, ds.tmp_qR_f, ds.r_st_buf, fs_f)
    return nothing
end

@inline function _add_newtonian_jvp!(
        Jv_stilde::AbstractMatrix,
        Jv_varpi::AbstractMatrix,
        model::MetriplecticMHDPotential{T},
        diss::NewtonianViscosity{T},
        dw::_NewtonianViscosityWorkspace{T},
        phi_eval::AbstractMatrix,
        T_hat::AbstractMatrix,
        dphi_in::AbstractMatrix,
        dT_hat::AbstractMatrix,
        scale::R,
        phi_scale::R,
        ::Type{R}
) where {T, R}
    return _add_newtonian_jvp!(
        Jv_stilde, Jv_varpi, model.geom, diss, dw,
        phi_eval, T_hat, dphi_in, dT_hat, scale, phi_scale, R)
end

@inline function _add_metriplectic_residual!(
        r_m, r_stilde, r_varpi, model, diss::NewtonianViscosity, diss_work,
        m, stilde, varpi, phi, H_m_hat, T_hat, w, ::Type{R}
) where {R}
    return _add_newtonian_residual!(
        r_stilde, r_varpi, model.geom, diss, diss_work, phi, T_hat, one(R), R)
end

@inline function _add_metriplectic_jvp!(
        Jv_m, Jv_stilde, Jv_varpi, model, diss::NewtonianViscosity, diss_work,
        m, stilde, varpi, phi, H_m_hat, T_hat,
        dm, dstilde, dvarpi, dphi, dH_m_hat, dT_hat, w, ::Type{R}
) where {R}
    return _add_newtonian_jvp!(
        Jv_stilde, Jv_varpi, model.geom, diss, diss_work,
        phi, T_hat, dphi, dT_hat, one(R), one(R), R)
end

@inline function _add_metriplectic_dg_residual!(
        F_m, F_stilde, F_varpi, model, diss::NewtonianViscosity, diss_work,
        m_prev, st_prev, vp_prev, p_prev, m_next, st_next, vp_next, p_next,
        phi_mid_pad, H_m_bar_hat, T_bar_hat, dt_R, w, ::Type{R}
) where {R}
    nR_f, nZ_f = size(phi_mid_pad)
    phi_mid = @view phi_mid_pad[2:(nR_f - 1), 2:(nZ_f - 1)]
    return _add_newtonian_residual!(
        F_stilde, F_varpi, model.geom, diss, diss_work, phi_mid, T_bar_hat, -dt_R, R)
end

@inline function _add_metriplectic_dg_jvp!(
        Jv_m, Jv_stilde, Jv_varpi, model, diss::NewtonianViscosity, diss_work,
        m_prev, st_prev, vp_prev, p_prev, m_next, st_next, vp_next, p_next,
        phi_mid_pad, H_m_bar_hat, T_bar_hat,
        dm, dstilde, dvarpi, dphi, dH_m_bar_hat, dT_bar_hat, dt_R, w, ::Type{R}
) where {R}
    nR_f, nZ_f = size(phi_mid_pad)
    phi_mid = @view phi_mid_pad[2:(nR_f - 1), 2:(nZ_f - 1)]
    return _add_newtonian_jvp!(
        Jv_stilde, Jv_varpi, model.geom, diss, diss_work,
        phi_mid, T_bar_hat, dphi, dT_bar_hat, -dt_R, inv(convert(R, 2)), R)
end

# ---------------------------------------------------------------------------
# 3. OnsagerDiffusion(D, kappa; coupling = :type_a, cross_coupling = :fickian)
# ---------------------------------------------------------------------------

@doc raw"""
    OnsagerDiffusion(D, kappa; coupling = :type_a, cross_coupling = :fickian)
    OnsagerDiffusion(; D = 0.0, kappa = 0.0, coupling = :type_a, cross_coupling = :fickian)
    OnsagerDiffusion{T}(D, kappa; coupling = :type_a, cross_coupling = :fickian)
    OnsagerDiffusion{T}(; D = zero(T), kappa = zero(T), coupling = :type_a, cross_coupling = :fickian)

Coupled ``2 \times 2`` positive-semidefinite Onsager mass–heat four-bracket for
[`MetriplecticMHDPotential`](@ref) parameterized by particle diffusivity ``D \ge 0`` and
thermal conductivity ``\kappa \ge 0``.

With `cross_coupling = :fickian` (default), constructs the symmetric positive-semidefinite
Onsager mobility matrix
``L_{mm} = D n``, ``L_{mq} = D n T / (\gamma - 1)``, and
``L_{qq} = \kappa T^2 + L_{mq}^2 / L_{mm}``, which cancels the Soret thermodiffusion term
in the mass flux and guarantees ``\det\mathbf{L} = D n \kappa T^2 \ge 0`` for every
``D, \kappa \ge 0`` including the dense-blob regime ``\kappa < D n / (\gamma - 1)^2``.
With `cross_coupling = :diagonal`, sets ``L_{mq} = 0`` and ``L_{qq} = \kappa T^2``.

Supports both momentum-conserving Type A (`coupling = :type_a`, ``\varpi``-fixed) and
velocity-conserving Type B (`coupling = :type_b`, ``\Phi``-fixed via the exact B-spline
chain-rule shift ``\mathcal{P}_{\mathrm{B}}(\psi_\varpi) = \mathbb{M}_{\mu,\mathrm{free}}^{-1}\mathrm{load}_\mu(R^2 \nabla\psi_\varpi\cdot\nabla\bar{\Phi})``).
Under `wall_bc = :isolated` and [`DiscreteGradient`](@ref), conserves total energy ``H_h``
and total mass ``M_h`` to solver tolerance with ``\Delta S_h \ge 0`` and ``\mathcal{T}``-even
parity. Setting ``D = \kappa = 0`` short-circuits cleanly and matches ideal
[`MetriplecticMHDPotential`](@ref) bit-for-bit.
"""
struct OnsagerDiffusion{T <: AbstractFloat} <: AbstractMetriplecticDissipation
    D::T
    kappa::T
    coupling::Symbol
    cross_coupling::Symbol
    function OnsagerDiffusion{T}(
            D, kappa; coupling = :type_a,
            cross_coupling = :fickian
    ) where {T <: AbstractFloat}
        isconcretetype(T) || throw(ArgumentError(
            "OnsagerDiffusion: type parameter T must be a concrete AbstractFloat type, got $T"))
        D_T = _validate_mt_diss_coeff("OnsagerDiffusion", "D", D, T)
        kap_T = _validate_mt_diss_coeff("OnsagerDiffusion", "kappa", kappa, T)
        if coupling !== :type_a && coupling !== :type_b
            throw(ArgumentError(
                "OnsagerDiffusion: coupling must be :type_a or :type_b, got $(repr(coupling))"))
        end
        if cross_coupling !== :fickian && cross_coupling !== :diagonal
            throw(ArgumentError(
                "OnsagerDiffusion: cross_coupling must be :fickian or :diagonal, got $(repr(cross_coupling))"))
        end
        return new{T}(D_T, kap_T, coupling, cross_coupling)
    end
end

function OnsagerDiffusion(D, kappa; coupling = :type_a, cross_coupling = :fickian)
    D_f = _promote_mt_diss_arg("OnsagerDiffusion", "D", D)
    kap_f = _promote_mt_diss_arg("OnsagerDiffusion", "kappa", kappa)
    T = promote_type(typeof(D_f), typeof(kap_f))
    return OnsagerDiffusion{T}(D, kappa; coupling = coupling, cross_coupling = cross_coupling)
end

function OnsagerDiffusion(; D = 0.0, kappa = 0.0, coupling = :type_a, cross_coupling = :fickian)
    return OnsagerDiffusion(D, kappa; coupling = coupling, cross_coupling = cross_coupling)
end

function OnsagerDiffusion{T}(;
        D = zero(T), kappa = zero(T), coupling = :type_a,
        cross_coupling = :fickian
) where {T <: AbstractFloat}
    return OnsagerDiffusion{T}(D, kappa; coupling = coupling, cross_coupling = cross_coupling)
end

Base.eltype(::OnsagerDiffusion{T}) where {T} = T
Base.eltype(::Type{<:OnsagerDiffusion{T}}) where {T} = T
function Base.:(==)(a::OnsagerDiffusion, b::OnsagerDiffusion)
    return a.D == b.D && a.kappa == b.kappa &&
           a.coupling === b.coupling && a.cross_coupling === b.cross_coupling
end
function Base.hash(d::OnsagerDiffusion, h::UInt)
    return hash(d.cross_coupling,
        hash(d.coupling, hash(d.kappa, hash(d.D, hash(:OnsagerDiffusion, h)))))
end
@inline function _has_active_metriplectic_dissipation(d::OnsagerDiffusion)
    return !iszero(d.D) || !iszero(d.kappa)
end
@inline _pins_wall_m(d::OnsagerDiffusion) = !iszero(d.D)
@inline _pins_wall_stilde(d::OnsagerDiffusion) = !iszero(d.kappa)

function _adapt_metriplectic_dissipation(
        d::OnsagerDiffusion, ::Type{T}, pR::Int, pZ::Int
) where {T}
    D_T = _validate_mt_diss_coeff("MetriplecticMHDPotential", "dissipation D", d.D, T)
    kap_T = _validate_mt_diss_coeff("MetriplecticMHDPotential", "dissipation kappa", d.kappa, T)
    return OnsagerDiffusion{T}(
        D_T, kap_T; coupling = d.coupling, cross_coupling = d.cross_coupling)
end

struct _OnsagerDiffusionScratch{R, WF}
    tmp_qR_f::Matrix{R}
    tmp_qR_d::Matrix{R}
    m_q::Matrix{R}
    dm_q::Matrix{R}
    Hm_hat_B::Matrix{R}
    dHm_hat_B::Matrix{R}
    load_buf::Matrix{R}
    Hm_q::Matrix{R}
    Hm_R::Matrix{R}
    Hm_Z::Matrix{R}
    dHm_q::Matrix{R}
    dHm_R::Matrix{R}
    dHm_Z::Matrix{R}
    T_q::Matrix{R}
    T_R::Matrix{R}
    T_Z::Matrix{R}
    dT_q::Matrix{R}
    dT_R::Matrix{R}
    dT_Z::Matrix{R}
    Tden_q::Matrix{R}
    Tden_R::Matrix{R}
    Tden_Z::Matrix{R}
    phi_R::Matrix{R}
    phi_Z::Matrix{R}
    dphi_R::Matrix{R}
    dphi_Z::Matrix{R}
    qm_R::Matrix{R}
    qm_Z::Matrix{R}
    qm_0::Matrix{R}
    dqm_R::Matrix{R}
    dqm_Z::Matrix{R}
    dqm_0::Matrix{R}
    qs_R::Matrix{R}
    qs_Z::Matrix{R}
    qs_0::Matrix{R}
    r_m_buf::Matrix{R}
    dr_m_buf::Matrix{R}
    r_st_buf::Matrix{R}
    mdot::Matrix{R}
    dmdot::Matrix{R}
    r_vp_buf::Matrix{R}
    coeff_q::Matrix{R}
    q_sbuf::Matrix{R}
    work_free::WF
end

function _OnsagerDiffusionScratch(
        ::Type{R},
        nR_f::Int, nZ_f::Int,
        nR_d::Int, nZ_d::Int,
        Q_R::Int, Q_Z::Int,
        M_free_mu::SimpleSplines.KroneckerMass
) where {R}
    wf = SimpleSplines.mass_workspace(M_free_mu, R)
    return _OnsagerDiffusionScratch{R, typeof(wf)}(
        Matrix{R}(undef, Q_R, nZ_f),
        Matrix{R}(undef, Q_R, nZ_d),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, nR_f, nZ_f),
        Matrix{R}(undef, nR_f, nZ_f),
        Matrix{R}(undef, nR_f, nZ_f),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, nR_f, nZ_f),
        Matrix{R}(undef, nR_f, nZ_f),
        Matrix{R}(undef, nR_f, nZ_f),
        Matrix{R}(undef, nR_f, nZ_f),
        Matrix{R}(undef, nR_f, nZ_f),
        Matrix{R}(undef, nR_d, nZ_d),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        wf
    )
end

struct _OnsagerDiffusionWorkspace{T, WF}
    scratch::_OnsagerDiffusionScratch{T, WF}
end

function _build_metriplectic_workspace(d::OnsagerDiffusion{T}, model_data) where {T}
    fs_f = model_data.fs_m
    fs_d = model_data.fs_dir
    nR_f, nZ_f = size(fs_f)
    nR_d, nZ_d = size(fs_d)
    Q_R, Q_Z = size(fs_f.W_unweighted)
    scratch = _OnsagerDiffusionScratch(
        T, nR_f, nZ_f, nR_d, nZ_d, Q_R, Q_Z, model_data.M_free_mu)
    return _OnsagerDiffusionWorkspace{T, typeof(scratch.work_free)}(scratch)
end

@inline function _get_onsager_scratch(
        dw::_OnsagerDiffusionWorkspace{T}, ::Type{R},
        nR_f::Int, nZ_f::Int, nR_d::Int, nZ_d::Int, Q_R::Int, Q_Z::Int,
        M_free_mu::SimpleSplines.KroneckerMass
) where {T, R}
    if R === T
        return dw.scratch
    else
        return _OnsagerDiffusionScratch(R, nR_f, nZ_f, nR_d, nZ_d, Q_R, Q_Z, M_free_mu)
    end
end

# Temperature-scaled Onsager mobility coefficients:
# L_mm = D*n, L_mq / T = c_fick * D*n / (gamma - 1), L_qq / T^2 = kappa + (L_mq / T)^2 / L_mm.
# Pairing with X_q_s = T * X_q = -grad(T) / T eliminates T^2 and 1/T^2 overflows algebraically.
@inline function _onsager_scaled_mobility_pt(
        D_R::R, kap_R::R, nv::R, inv_gm1::R, is_fickian::Bool
) where {R}
    Lmm = D_R * nv
    Lmq_s = is_fickian ? Lmm * inv_gm1 : zero(R)
    Lqq_cross_s = is_fickian ? Lmq_s * inv_gm1 : zero(R)
    Lqq_s = kap_R + Lqq_cross_s
    return Lmm, Lmq_s, Lqq_s
end

@inline function _onsager_PB_shift!(
        out_B::Matrix{R},
        phi_eval::AbstractMatrix,
        Hm_A_hat::AbstractMatrix,
        g::_MetriplecticPotentialGeom{T},
        ds::_OnsagerDiffusionScratch{R},
        ::Type{R}
) where {T, R}
    fs_f = g.fs_m
    fs_d = g.fs_dir
    LinearAlgebra.mul!(ds.tmp_qR_d, fs_d.X1T, phi_eval)
    LinearAlgebra.mul!(ds.phi_R, ds.tmp_qR_d, fs_d.Y0)
    LinearAlgebra.mul!(ds.tmp_qR_d, fs_d.X0T, phi_eval)
    LinearAlgebra.mul!(ds.phi_Z, ds.tmp_qR_d, fs_d.Y1)
    R2_W_w = g.R2_W_w
    @inbounds for idx in eachindex(ds.q_sbuf, ds.phi_R, ds.phi_Z, R2_W_w)
        pr = ds.phi_R[idx]
        pz = ds.phi_Z[idx]
        ds.q_sbuf[idx] = convert(R, R2_W_w[idx]) * (pr * pr + pz * pz)
    end
    LinearAlgebra.mul!(ds.tmp_qR_f, ds.q_sbuf, fs_f.Y0T)
    LinearAlgebra.mul!(ds.load_buf, fs_f.X0, ds.tmp_qR_f)
    SimpleSplines.mass_solve!(out_B, g.M_free_mu, ds.load_buf, ds.work_free)
    @inbounds for idx in eachindex(out_B, Hm_A_hat)
        out_B[idx] += Hm_A_hat[idx]
    end
    return out_B
end

@inline function _onsager_apply_S_local!(
        out::Matrix{R},
        g::_MetriplecticPotentialGeom{T},
        m_mat::Matrix{R},
        phi_R::Matrix{R},
        phi_Z::Matrix{R},
        ds::_OnsagerDiffusionScratch{R};
        add::Bool = false
) where {T, R}
    fs_f = g.fs_m
    fs_d = g.fs_dir
    LinearAlgebra.mul!(ds.tmp_qR_f, fs_f.X0T, m_mat)
    LinearAlgebra.mul!(ds.coeff_q, ds.tmp_qR_f, fs_f.Y0)
    RW_u = g.RW_u
    coeff_q = ds.coeff_q
    q_sbuf = ds.q_sbuf
    @inbounds for idx in eachindex(coeff_q, RW_u)
        coeff_q[idx] *= convert(R, RW_u[idx])
    end
    @inbounds for idx in eachindex(q_sbuf, coeff_q, phi_R)
        q_sbuf[idx] = coeff_q[idx] * phi_R[idx]
    end
    LinearAlgebra.mul!(ds.tmp_qR_d, q_sbuf, fs_d.Y0T)
    if add
        LinearAlgebra.mul!(out, fs_d.X1, ds.tmp_qR_d, one(R), one(R))
    else
        LinearAlgebra.mul!(out, fs_d.X1, ds.tmp_qR_d)
    end
    @inbounds for idx in eachindex(q_sbuf, coeff_q, phi_Z)
        q_sbuf[idx] = coeff_q[idx] * phi_Z[idx]
    end
    LinearAlgebra.mul!(ds.tmp_qR_d, q_sbuf, fs_d.Y1T)
    LinearAlgebra.mul!(out, fs_d.X0, ds.tmp_qR_d, one(R), one(R))
    return out
end

@inline function _onsager_assemble_free!(
        out::Matrix{R},
        qR::Matrix{R}, qZ::Matrix{R}, q0::Matrix{R},
        tmp_qR_f::Matrix{R}, fs_f::Union{FieldSpace{T}, _ScalarOps{T}}
) where {T, R}
    LinearAlgebra.mul!(tmp_qR_f, qR, fs_f.Y0T)
    LinearAlgebra.mul!(out, fs_f.X1, tmp_qR_f)
    LinearAlgebra.mul!(tmp_qR_f, qZ, fs_f.Y1T)
    LinearAlgebra.mul!(out, fs_f.X0, tmp_qR_f, one(R), one(R))
    LinearAlgebra.mul!(tmp_qR_f, q0, fs_f.Y0T)
    LinearAlgebra.mul!(out, fs_f.X0, tmp_qR_f, one(R), one(R))
    return out
end

# Core Onsager four-bracket residual.
# Mass-diffusion affinity denominator is T_den_hat (= T_hat for exact mass conservation).
@noinline function _add_onsager_residual_core!(
        r_m::AbstractMatrix,
        r_stilde::AbstractMatrix,
        r_varpi::AbstractMatrix,
        g::_MetriplecticPotentialGeom{T},
        diss::OnsagerDiffusion{T},
        dw::_OnsagerDiffusionWorkspace{T},
        m_eval::AbstractMatrix,
        phi_eval::AbstractMatrix,
        Hm_A_hat::AbstractMatrix,
        T_hat::AbstractMatrix,
        T_den_hat::AbstractMatrix,
        scale::R,
        ::Type{R}
) where {T, R}
    fs_f = g.fs_m
    nR_f, nZ_f = size(r_m)
    nR_d, nZ_d = size(r_varpi)
    Q_R, Q_Z = size(g.RW_u)
    ds = _get_onsager_scratch(dw, R, nR_f, nZ_f, nR_d, nZ_d, Q_R, Q_Z, g.M_free_mu)

    is_type_b = diss.coupling === :type_b
    is_fickian = diss.cross_coupling === :fickian

    # For Type B, shift H_m by P_B(phi) = M_free_mu^{-1} load_mu(R^2 |grad phi|^2)
    Hm_use = if is_type_b
        _onsager_PB_shift!(ds.Hm_hat_B, phi_eval, Hm_A_hat, g, ds, R)
    else
        Hm_A_hat
    end

    LinearAlgebra.mul!(ds.tmp_qR_f, fs_f.X0T, m_eval)
    LinearAlgebra.mul!(ds.m_q, ds.tmp_qR_f, fs_f.Y0)
    _eval_free_val_grad!(ds.Hm_q, ds.Hm_R, ds.Hm_Z, ds.tmp_qR_f, fs_f, Hm_use)
    _eval_free_val_grad!(ds.T_q, ds.T_R, ds.T_Z, ds.tmp_qR_f, fs_f, T_hat)

    same_T = (T_den_hat === T_hat)
    if !same_T
        _eval_free_val_grad!(ds.Tden_q, ds.Tden_R, ds.Tden_Z, ds.tmp_qR_f, fs_f, T_den_hat)
    end
    Tden_q = same_T ? ds.T_q : ds.Tden_q
    Tden_R = same_T ? ds.T_R : ds.Tden_R
    Tden_Z = same_T ? ds.T_Z : ds.Tden_Z

    m_q = ds.m_q
    Hm_q = ds.Hm_q
    Hm_R = ds.Hm_R
    Hm_Z = ds.Hm_Z
    T_q = ds.T_q
    T_R = ds.T_R
    T_Z = ds.T_Z
    qm_R = ds.qm_R
    qm_Z = ds.qm_Z
    qm_0 = ds.qm_0
    qs_R = ds.qs_R
    qs_Z = ds.qs_Z
    qs_0 = ds.qs_0
    inv_R2_q = g.inv_R2_q
    RW_u = g.RW_u

    D_R = convert(R, diss.D)
    kap_R = convert(R, diss.kappa)
    inv_gm1 = inv(convert(R, g.gamma) - one(R))
    nanR = convert(R, NaN)

    @inbounds for j in 1:Q_Z, i in 1:Q_R

        mv = m_q[i, j]
        Tv = T_q[i, j]
        Tdv = same_T ? Tv : Tden_q[i, j]
        if !(mv > zero(R) && Tv > zero(R) && Tdv > zero(R))
            qm_R[i, j] = nanR
            qm_Z[i, j] = nanR
            qm_0[i, j] = nanR
            qs_R[i, j] = nanR
            qs_Z[i, j] = nanR
            qs_0[i, j] = nanR
            continue
        end
        nv = mv * convert(R, inv_R2_q[i])
        Hv = Hm_q[i, j]
        HR = Hm_R[i, j]
        HZ = Hm_Z[i, j]
        TR = T_R[i, j]
        TZ = T_Z[i, j]

        if same_T
            TdR = TR
            TdZ = TZ
            rho = one(R)
            rhoR = zero(R)
            rhoZ = zero(R)
        else
            TdR = Tden_R[i, j]
            TdZ = Tden_Z[i, j]
            rho = Tv / Tdv
            rhoR = (TR - rho * TdR) / Tdv
            rhoZ = (TZ - rho * TdZ) / Tdv
        end

        alpha = Hv / Tdv
        XmR = -(HR - alpha * TdR) / Tdv
        XmZ = -(HZ - alpha * TdZ) / Tdv
        XqR_s = -TR / Tv
        XqZ_s = -TZ / Tv

        Lmm, Lmq_s, Lqq_s = _onsager_scaled_mobility_pt(D_R, kap_R, nv, inv_gm1, is_fickian)
        JmR = Lmm * XmR + Lmq_s * XqR_s
        JmZ = Lmm * XmZ + Lmq_s * XqZ_s
        JqR_s = Lmq_s * XmR + Lqq_s * XqR_s
        JqZ_s = Lmq_s * XmZ + Lqq_s * XqZ_s

        wV = convert(R, RW_u[i, j])
        qm_R[i, j] = wV * (rho * JmR)
        qm_Z[i, j] = wV * (rho * JmZ)
        qm_0[i, j] = wV * (rhoR * JmR + rhoZ * JmZ)
        qs_R[i, j] = wV * (-alpha * JmR + JqR_s)
        qs_Z[i, j] = wV * (-alpha * JmZ + JqZ_s)
        qs_0[i, j] = wV * (XmR * JmR + XmZ * JmZ + XqR_s * JqR_s + XqZ_s * JqZ_s)
    end

    _onsager_assemble_free!(ds.r_m_buf, qm_R, qm_Z, qm_0, ds.tmp_qR_f, fs_f)
    _onsager_assemble_free!(ds.r_st_buf, qs_R, qs_Z, qs_0, ds.tmp_qR_f, fs_f)
    @inbounds for idx in eachindex(r_m, ds.r_m_buf)
        r_m[idx] += scale * ds.r_m_buf[idx]
    end
    @inbounds for idx in eachindex(r_stilde, ds.r_st_buf)
        r_stilde[idx] += scale * ds.r_st_buf[idx]
    end

    # Type B vorticity coupling: r_varpi_diff = +S_{M_free_mu^{-1} r_m_diff} * phi_eval
    if is_type_b
        SimpleSplines.mass_solve!(ds.mdot, g.M_free_mu, ds.r_m_buf, ds.work_free)
        _onsager_apply_S_local!(
            ds.r_vp_buf, g, ds.mdot, ds.phi_R, ds.phi_Z, ds; add = false)
        @inbounds for idx in eachindex(r_varpi, ds.r_vp_buf)
            r_varpi[idx] += scale * ds.r_vp_buf[idx]
        end
    end
    return nothing
end

@inline function _add_onsager_residual_core!(
        r_m::AbstractMatrix,
        r_stilde::AbstractMatrix,
        r_varpi::AbstractMatrix,
        model::MetriplecticMHDPotential{T},
        diss::OnsagerDiffusion{T},
        dw::_OnsagerDiffusionWorkspace{T},
        m_eval::AbstractMatrix,
        phi_eval::AbstractMatrix,
        Hm_A_hat::AbstractMatrix,
        T_hat::AbstractMatrix,
        T_den_hat::AbstractMatrix,
        scale::R,
        ::Type{R}
) where {T, R}
    return _add_onsager_residual_core!(
        r_m, r_stilde, r_varpi, model.geom, diss, dw,
        m_eval, phi_eval, Hm_A_hat, T_hat, T_den_hat, scale, R)
end

# Exact analytic JVP of _add_onsager_residual_core! (with T_den_hat === T_hat).
@noinline function _add_onsager_jvp_core!(
        Jv_m::AbstractMatrix,
        Jv_stilde::AbstractMatrix,
        Jv_varpi::AbstractMatrix,
        g::_MetriplecticPotentialGeom{T},
        diss::OnsagerDiffusion{T},
        dw::_OnsagerDiffusionWorkspace{T},
        m_eval::AbstractMatrix,
        phi_eval::AbstractMatrix,
        Hm_A_hat::AbstractMatrix,
        T_hat::AbstractMatrix,
        dm_in::AbstractMatrix,
        dphi_in::AbstractMatrix,
        dHm_A_hat::AbstractMatrix,
        dT_hat::AbstractMatrix,
        scale::R,
        m_scale::R,
        phi_scale::R,
        ::Type{R}
) where {T, R}
    fs_f = g.fs_m
    fs_d = g.fs_dir
    nR_f, nZ_f = size(Jv_m)
    nR_d, nZ_d = size(Jv_varpi)
    Q_R, Q_Z = size(g.RW_u)
    ds = _get_onsager_scratch(dw, R, nR_f, nZ_f, nR_d, nZ_d, Q_R, Q_Z, g.M_free_mu)

    is_type_b = diss.coupling === :type_b
    is_fickian = diss.cross_coupling === :fickian
    two = convert(R, 2)

    # Type B shift P_B(phi) and its directional variation dP_B(phi; dphi)
    Hm_use, dHm_use = if is_type_b
        _onsager_PB_shift!(ds.Hm_hat_B, phi_eval, Hm_A_hat, g, ds, R)
        LinearAlgebra.mul!(ds.tmp_qR_d, fs_d.X1T, dphi_in)
        LinearAlgebra.mul!(ds.dphi_R, ds.tmp_qR_d, fs_d.Y0)
        LinearAlgebra.mul!(ds.tmp_qR_d, fs_d.X0T, dphi_in)
        LinearAlgebra.mul!(ds.dphi_Z, ds.tmp_qR_d, fs_d.Y1)
        if phi_scale != one(R)
            @inbounds for idx in eachindex(ds.dphi_R, ds.dphi_Z)
                ds.dphi_R[idx] *= phi_scale
                ds.dphi_Z[idx] *= phi_scale
            end
        end
        R2_W_w = g.R2_W_w
        @inbounds for idx in eachindex(
            ds.q_sbuf, ds.phi_R, ds.phi_Z, ds.dphi_R, ds.dphi_Z, R2_W_w)
            ds.q_sbuf[idx] = (two * convert(R, R2_W_w[idx])) *
                             (ds.phi_R[idx] * ds.dphi_R[idx] +
                              ds.phi_Z[idx] * ds.dphi_Z[idx])
        end
        LinearAlgebra.mul!(ds.tmp_qR_f, ds.q_sbuf, fs_f.Y0T)
        LinearAlgebra.mul!(ds.load_buf, fs_f.X0, ds.tmp_qR_f)
        SimpleSplines.mass_solve!(ds.dHm_hat_B, g.M_free_mu, ds.load_buf, ds.work_free)
        @inbounds for idx in eachindex(ds.dHm_hat_B, dHm_A_hat)
            ds.dHm_hat_B[idx] += dHm_A_hat[idx]
        end
        ds.Hm_hat_B, ds.dHm_hat_B
    else
        Hm_A_hat, dHm_A_hat
    end

    LinearAlgebra.mul!(ds.tmp_qR_f, fs_f.X0T, m_eval)
    LinearAlgebra.mul!(ds.m_q, ds.tmp_qR_f, fs_f.Y0)
    LinearAlgebra.mul!(ds.tmp_qR_f, fs_f.X0T, dm_in)
    LinearAlgebra.mul!(ds.dm_q, ds.tmp_qR_f, fs_f.Y0)
    _eval_free_val_grad!(ds.Hm_q, ds.Hm_R, ds.Hm_Z, ds.tmp_qR_f, fs_f, Hm_use)
    _eval_free_val_grad!(ds.dHm_q, ds.dHm_R, ds.dHm_Z, ds.tmp_qR_f, fs_f, dHm_use)
    _eval_free_val_grad!(ds.T_q, ds.T_R, ds.T_Z, ds.tmp_qR_f, fs_f, T_hat)
    _eval_free_val_grad!(ds.dT_q, ds.dT_R, ds.dT_Z, ds.tmp_qR_f, fs_f, dT_hat)

    m_q = ds.m_q
    dm_q = ds.dm_q
    Hm_q = ds.Hm_q
    Hm_R = ds.Hm_R
    Hm_Z = ds.Hm_Z
    dHm_q = ds.dHm_q
    dHm_R = ds.dHm_R
    dHm_Z = ds.dHm_Z
    T_q = ds.T_q
    T_R = ds.T_R
    T_Z = ds.T_Z
    dT_q = ds.dT_q
    dT_R = ds.dT_R
    dT_Z = ds.dT_Z
    qm_R = ds.qm_R
    qm_Z = ds.qm_Z
    qm_0 = ds.qm_0
    dqm_R = ds.dqm_R
    dqm_Z = ds.dqm_Z
    dqm_0 = ds.dqm_0
    qs_R = ds.qs_R
    qs_Z = ds.qs_Z
    qs_0 = ds.qs_0
    inv_R2_q = g.inv_R2_q
    RW_u = g.RW_u

    D_R = convert(R, diss.D)
    kap_R = convert(R, diss.kappa)
    inv_gm1 = inv(convert(R, g.gamma) - one(R))
    nanR = convert(R, NaN)

    @inbounds for j in 1:Q_Z, i in 1:Q_R

        mv = m_q[i, j]
        Tv = T_q[i, j]
        if !(mv > zero(R) && Tv > zero(R))
            qm_R[i, j] = nanR
            qm_Z[i, j] = nanR
            qm_0[i, j] = nanR
            dqm_R[i, j] = nanR
            dqm_Z[i, j] = nanR
            dqm_0[i, j] = nanR
            qs_R[i, j] = nanR
            qs_Z[i, j] = nanR
            qs_0[i, j] = nanR
            continue
        end
        inv_r2 = convert(R, inv_R2_q[i])
        nv = mv * inv_r2
        dnv = (m_scale * dm_q[i, j]) * inv_r2
        dTv = dT_q[i, j]
        TR = T_R[i, j]
        TZ = T_Z[i, j]
        dTR = dT_R[i, j]
        dTZ = dT_Z[i, j]
        Hv = Hm_q[i, j]
        HR = Hm_R[i, j]
        HZ = Hm_Z[i, j]
        dHv = dHm_q[i, j]
        dHR = dHm_R[i, j]
        dHZ = dHm_Z[i, j]

        alpha = Hv / Tv
        dalpha = (dHv - alpha * dTv) / Tv
        XmR = -(HR - alpha * TR) / Tv
        XmZ = -(HZ - alpha * TZ) / Tv
        dXmR = -(dHR + XmR * dTv - dalpha * TR - alpha * dTR) / Tv
        dXmZ = -(dHZ + XmZ * dTv - dalpha * TZ - alpha * dTZ) / Tv

        XqR_s = -TR / Tv
        XqZ_s = -TZ / Tv
        dXqR_s = -(dTR + XqR_s * dTv) / Tv
        dXqZ_s = -(dTZ + XqZ_s * dTv) / Tv

        Lmm, Lmq_s, Lqq_s = _onsager_scaled_mobility_pt(D_R, kap_R, nv, inv_gm1, is_fickian)
        dLmm = D_R * dnv
        dLmq_s = is_fickian ? dLmm * inv_gm1 : zero(R)
        dLqq_s = is_fickian ? dLmq_s * inv_gm1 : zero(R)

        JmR = Lmm * XmR + Lmq_s * XqR_s
        JmZ = Lmm * XmZ + Lmq_s * XqZ_s
        JqR_s = Lmq_s * XmR + Lqq_s * XqR_s
        JqZ_s = Lmq_s * XmZ + Lqq_s * XqZ_s

        dJmR = dLmm * XmR + Lmm * dXmR + dLmq_s * XqR_s + Lmq_s * dXqR_s
        dJmZ = dLmm * XmZ + Lmm * dXmZ + dLmq_s * XqZ_s + Lmq_s * dXqZ_s
        dJqR_s = dLmq_s * XmR + Lmq_s * dXmR + dLqq_s * XqR_s + Lqq_s * dXqR_s
        dJqZ_s = dLmq_s * XmZ + Lmq_s * dXmZ + dLqq_s * XqZ_s + Lqq_s * dXqZ_s

        wV = convert(R, RW_u[i, j])
        if is_type_b
            qm_R[i, j] = wV * JmR
            qm_Z[i, j] = wV * JmZ
            qm_0[i, j] = zero(R)
        end
        dqm_R[i, j] = wV * dJmR
        dqm_Z[i, j] = wV * dJmZ
        dqm_0[i, j] = zero(R)
        qs_R[i, j] = wV * (-dalpha * JmR - alpha * dJmR + dJqR_s)
        qs_Z[i, j] = wV * (-dalpha * JmZ - alpha * dJmZ + dJqZ_s)
        qs_0[i, j] = wV * (dXmR * JmR + XmR * dJmR + dXmZ * JmZ + XmZ * dJmZ +
                      dXqR_s * JqR_s + XqR_s * dJqR_s + dXqZ_s * JqZ_s + XqZ_s * dJqZ_s)
    end

    _onsager_assemble_free!(ds.dr_m_buf, dqm_R, dqm_Z, dqm_0, ds.tmp_qR_f, fs_f)
    _onsager_assemble_free!(ds.r_st_buf, qs_R, qs_Z, qs_0, ds.tmp_qR_f, fs_f)
    @inbounds for idx in eachindex(Jv_m, ds.dr_m_buf)
        Jv_m[idx] += scale * ds.dr_m_buf[idx]
    end
    @inbounds for idx in eachindex(Jv_stilde, ds.r_st_buf)
        Jv_stilde[idx] += scale * ds.r_st_buf[idx]
    end

    # Type B vorticity tangent: S_{d(mdot_diff)} * phi_eval + S_{mdot_diff} * dphi_eval
    if is_type_b
        _onsager_assemble_free!(ds.r_m_buf, qm_R, qm_Z, qm_0, ds.tmp_qR_f, fs_f)
        SimpleSplines.mass_solve!(ds.mdot, g.M_free_mu, ds.r_m_buf, ds.work_free)
        SimpleSplines.mass_solve!(ds.dmdot, g.M_free_mu, ds.dr_m_buf, ds.work_free)
        _onsager_apply_S_local!(
            ds.r_vp_buf, g, ds.dmdot, ds.phi_R, ds.phi_Z, ds; add = false)
        _onsager_apply_S_local!(
            ds.r_vp_buf, g, ds.mdot, ds.dphi_R, ds.dphi_Z, ds; add = true)
        @inbounds for idx in eachindex(Jv_varpi, ds.r_vp_buf)
            Jv_varpi[idx] += scale * ds.r_vp_buf[idx]
        end
    end
    return nothing
end

@inline function _add_onsager_jvp_core!(
        Jv_m::AbstractMatrix,
        Jv_stilde::AbstractMatrix,
        Jv_varpi::AbstractMatrix,
        model::MetriplecticMHDPotential{T},
        diss::OnsagerDiffusion{T},
        dw::_OnsagerDiffusionWorkspace{T},
        m_eval::AbstractMatrix,
        phi_eval::AbstractMatrix,
        Hm_A_hat::AbstractMatrix,
        T_hat::AbstractMatrix,
        dm_in::AbstractMatrix,
        dphi_in::AbstractMatrix,
        dHm_A_hat::AbstractMatrix,
        dT_hat::AbstractMatrix,
        scale::R,
        m_scale::R,
        phi_scale::R,
        ::Type{R}
) where {T, R}
    return _add_onsager_jvp_core!(
        Jv_m, Jv_stilde, Jv_varpi, model.geom, diss, dw,
        m_eval, phi_eval, Hm_A_hat, T_hat,
        dm_in, dphi_in, dHm_A_hat, dT_hat,
        scale, m_scale, phi_scale, R)
end

@inline function _add_metriplectic_residual!(
        r_m, r_stilde, r_varpi, model, diss::OnsagerDiffusion, diss_work,
        m, stilde, varpi, phi, H_m_hat, T_hat, w, ::Type{R}
) where {R}
    return _add_onsager_residual_core!(
        r_m, r_stilde, r_varpi, model.geom, diss, diss_work,
        m, phi, H_m_hat, T_hat, T_hat, one(R), R)
end

@inline function _add_metriplectic_jvp!(
        Jv_m, Jv_stilde, Jv_varpi, model, diss::OnsagerDiffusion, diss_work,
        m, stilde, varpi, phi, H_m_hat, T_hat,
        dm, dstilde, dvarpi, dphi, dH_m_hat, dT_hat, w, ::Type{R}
) where {R}
    return _add_onsager_jvp_core!(
        Jv_m, Jv_stilde, Jv_varpi, model.geom, diss, diss_work,
        m, phi, H_m_hat, T_hat, dm, dphi, dH_m_hat, dT_hat,
        one(R), one(R), one(R), R)
end

@inline function _add_metriplectic_dg_residual!(
        F_m, F_stilde, F_varpi, model, diss::OnsagerDiffusion, diss_work,
        m_prev, st_prev, vp_prev, p_prev, m_next, st_next, vp_next, p_next,
        phi_mid_pad, H_m_bar_hat, T_bar_hat, dt_R, w, ::Type{R}
) where {R}
    nR_f, nZ_f = size(phi_mid_pad)
    phi_mid = @view phi_mid_pad[2:(nR_f - 1), 2:(nZ_f - 1)]
    T_den_hat = T_bar_hat
    return _add_onsager_residual_core!(
        F_m, F_stilde, F_varpi, model.geom, diss, diss_work,
        w.m_mid, phi_mid, H_m_bar_hat, T_bar_hat, T_den_hat, -dt_R, R)
end

@inline function _add_metriplectic_dg_jvp!(
        Jv_m, Jv_stilde, Jv_varpi, model, diss::OnsagerDiffusion, diss_work,
        m_prev, st_prev, vp_prev, p_prev, m_next, st_next, vp_next, p_next,
        phi_mid_pad, H_m_bar_hat, T_bar_hat,
        dm, dstilde, dvarpi, dphi, dH_m_bar_hat, dT_bar_hat, dt_R, w, ::Type{R}
) where {R}
    nR_f, nZ_f = size(phi_mid_pad)
    phi_mid = @view phi_mid_pad[2:(nR_f - 1), 2:(nZ_f - 1)]
    half = inv(convert(R, 2))
    return _add_onsager_jvp_core!(
        Jv_m, Jv_stilde, Jv_varpi, model.geom, diss, diss_work,
        w.m_mid, phi_mid, H_m_bar_hat, T_bar_hat,
        dm, dphi, dH_m_bar_hat, dT_bar_hat,
        -dt_R, half, half, R)
end
