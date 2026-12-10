# Axisymmetric toroidal canonical Clebsch metriplectic reduced MHD models:
#   - MetriplecticMHDClebsch (Formulation IIIa): minimal 2-pair thermal-displacement Clebsch
#     (m, stilde, alpha, lambda, phi) with Noether-momentum entropy S = int stilde dmu.
#   - MetriplecticMHDAugmentedClebsch (Formulation IIIb): 8-dynamical-field Lin-label Clebsch
#     (m, stilde, a, b, alpha, lambda, pi_a, pi_b, phi) with domain-averaged {a, b} == 1
#     (pointwise {a, b} approx 1 to B-spline approximation accuracy), polynomial
#     singularity-free metriplectic lift, gauge-compensated dissipative force supporting
#     JorekViscosity, NewtonianViscosity, OnsagerDiffusion, and CompositeDissipation,
#     and exact gauge re-initialization reinitialize_labels!.

# ---------------------------------------------------------------------------
# Internal helpers: 1D spectral K_R solver, cumulative GL integration, and
# endpoint-exact canonical Lin-label initialization (a = ln(R / R_min), b = Z)
# ---------------------------------------------------------------------------

struct _ClebschKRData{T}
    lamR::Vector{T}
    lamZ::Vector{T}
    VR::Matrix{T}
    VRT::Matrix{T}
    VZ::Matrix{T}
    VZT::Matrix{T}
end

# Build the discrete projected stiffness eigenpairs (K_R_proj, M_R_1) and (K_Z_proj, M_Z_1)
# where K_R_proj = D_R' M_{R,free,mu}^{-1} D_R and K_Z_proj = D_Z' M_{Z,free}^{-1} D_Z match
# the exact discrete composition (T_bar(a, M_free_mu^{-1} r_pia) + T_bar(b, M_free_mu^{-1} r_pib))
# on canonical Lin labels (a, b) = (ln(R / R_min), Z).
function _build_clebsch_kr_data(fs_f::FieldSpace{T}, fs_d::FieldSpace{T}) where {T}
    qR_f, qZ_f = SimpleSplines.quadratures(fs_f.quadrature)
    qR_d, qZ_d = SimpleSplines.quadratures(fs_d.quadrature)
    wR = collect(Float64, SimpleSplines.quadrature_weights(qR_f))
    wZ = collect(Float64, SimpleSplines.quadrature_weights(qZ_f))

    M_R_f_mu = Matrix{Float64}(SimpleSplines.weighted_matrix(qR_f, inv, 0, 0))
    M_Z_f = Matrix{Float64}(SimpleSplines.mass_matrix(qZ_f))
    M_R_1 = Matrix{Float64}(SimpleSplines.weighted_matrix(qR_d, identity, 0, 0))
    M_Z_1 = Matrix{Float64}(SimpleSplines.mass_matrix(qZ_d))

    D_R = Matrix{Float64}(fs_f.X0) *
          (LinearAlgebra.Diagonal(wR) * Matrix{Float64}(fs_d.X1)')
    D_Z = Matrix{Float64}(fs_f.Y0T)' *
          (LinearAlgebra.Diagonal(wZ) * Matrix{Float64}(fs_d.Y1T))
    K_R_proj = D_R' * (M_R_f_mu \ D_R)
    K_Z_proj = D_Z' * (M_Z_f \ D_Z)

    egR = LinearAlgebra.eigen(
        LinearAlgebra.Symmetric(K_R_proj), LinearAlgebra.Symmetric(M_R_1))
    egZ = LinearAlgebra.eigen(
        LinearAlgebra.Symmetric(K_Z_proj), LinearAlgebra.Symmetric(M_Z_1))
    lamR = T[convert(T, v) for v in egR.values]
    lamZ = T[convert(T, v) for v in egZ.values]
    if !(all(v -> isfinite(v) && v > zero(T), lamR) &&
         all(v -> isfinite(v) && v > zero(T), lamZ))
        throw(ArgumentError(
            "MetriplecticMHDAugmentedClebsch: R-weighted Dirichlet stiffness eigenpairs are not strictly positive"))
    end
    VR = Matrix{T}(egR.vectors)
    VRT = Matrix{T}(transpose(VR))
    VZ = Matrix{T}(egZ.vectors)
    VZT = Matrix{T}(transpose(VZ))
    return _ClebschKRData{T}(lamR, lamZ, VR, VRT, VZ, VZT)
end

struct _ClebschOps{T}
    X0::SparseArrays.SparseMatrixCSC{T, Int}
    X1::SparseArrays.SparseMatrixCSC{T, Int}
    Y0::SparseArrays.SparseMatrixCSC{T, Int}
    Y1::SparseArrays.SparseMatrixCSC{T, Int}
    X0T::SparseArrays.SparseMatrixCSC{T, Int}
    X1T::SparseArrays.SparseMatrixCSC{T, Int}
    Y0T::SparseArrays.SparseMatrixCSC{T, Int}
    Y1T::SparseArrays.SparseMatrixCSC{T, Int}
    W_weighted::Matrix{T}
end

function _ClebschOps(fs::FieldSpace{T}) where {T}
    return _ClebschOps{T}(
        fs.X0, fs.X1, fs.Y0, fs.Y1, fs.X0T, fs.X1T, fs.Y0T, fs.Y1T, fs.W_weighted)
end

@inline function _add_free_load_mu!(
        out::AbstractMatrix,
        q_mat::Matrix{R},
        tmp_qR_f::Matrix{R},
        r_buf::Matrix{R},
        fs_f::_ClebschOps{T}
) where {T, R}
    LinearAlgebra.mul!(tmp_qR_f, q_mat, fs_f.Y0T)
    LinearAlgebra.mul!(r_buf, fs_f.X0, tmp_qR_f)
    @inbounds for idx in eachindex(out, r_buf)
        out[idx] += r_buf[idx]
    end
    return out
end

@inline function _eval_dir_derivs2!(
        pR::Matrix{R}, pZ::Matrix{R}, pRR::Matrix{R}, pRZ::Matrix{R}, pZZ::Matrix{R},
        tmp_qR::Matrix{R}, fs_d::_ClebschOps{T}, dw::_NewtonianViscosityWorkspace{T},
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

@inline function _assemble_newtonian_vp!(
        r_vp_buf::Matrix{R},
        q_R::Matrix{R}, q_Z::Matrix{R}, q_RR::Matrix{R}, q_RZ::Matrix{R}, q_ZZ::Matrix{R},
        tmp_qR_d::Matrix{R}, fs_d::_ClebschOps{T}, dw::_NewtonianViscosityWorkspace{T}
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

@inline function _onsager_assemble_free!(
        out::Matrix{R},
        qR::Matrix{R}, qZ::Matrix{R}, q0::Matrix{R},
        tmp_qR_f::Matrix{R}, fs_f::_ClebschOps{T}
) where {T, R}
    LinearAlgebra.mul!(tmp_qR_f, qR, fs_f.Y0T)
    LinearAlgebra.mul!(out, fs_f.X1, tmp_qR_f)
    LinearAlgebra.mul!(tmp_qR_f, qZ, fs_f.Y1T)
    LinearAlgebra.mul!(out, fs_f.X0, tmp_qR_f, one(R), one(R))
    LinearAlgebra.mul!(tmp_qR_f, q0, fs_f.Y0T)
    LinearAlgebra.mul!(out, fs_f.X0, tmp_qR_f, one(R), one(R))
    return out
end

@inline function _eval_free_val_grad!(
        val_q::Matrix{R},
        dR_q::Matrix{R},
        dZ_q::Matrix{R},
        tmp_qR::Matrix{R},
        fs_f::_ClebschOps{T},
        mat::AbstractMatrix
) where {T, R}
    LinearAlgebra.mul!(tmp_qR, fs_f.X0T, mat)
    LinearAlgebra.mul!(val_q, tmp_qR, fs_f.Y0)
    LinearAlgebra.mul!(dZ_q, tmp_qR, fs_f.Y1)
    LinearAlgebra.mul!(tmp_qR, fs_f.X1T, mat)
    LinearAlgebra.mul!(dR_q, tmp_qR, fs_f.Y0)
    return nothing
end

struct _ClebschGeom{T, MF <: SimpleSplines.KroneckerMass{T, 2}}
    fs_m::_ClebschOps{T}
    fs_stilde::_ClebschOps{T}
    fs_dir::_ClebschOps{T}
    M_free_mu::MF
    M_R_dir_mu::SparseArrays.SparseMatrixCSC{T, Int}
    M_Z_dir_T::SparseArrays.SparseMatrixCSC{T, Int}
    R_q::Vector{T}
    inv_R2_q::Vector{T}
    V_q::Vector{T}
    RW_u::Matrix{T}
    half_R2_W_w::Matrix{T}
    R2_W_w::Matrix{T}
    gamma::T
end

function _clebsch_solve_KR!(
        out::Matrix{R},
        kr::_ClebschKRData{T},
        rhs::AbstractMatrix,
        tmp_spec::Matrix{R},
        hat::Matrix{R}
) where {T, R}
    LinearAlgebra.mul!(tmp_spec, kr.VRT, rhs)
    LinearAlgebra.mul!(hat, tmp_spec, kr.VZ)
    lamR = kr.lamR
    lamZ = kr.lamZ
    nR_d, nZ_d = size(hat)
    @inbounds for j in 1:nZ_d
        lz = convert(R, lamZ[j])
        for i in 1:nR_d
            hat[i, j] /= (convert(R, lamR[i]) + lz)
        end
    end
    LinearAlgebra.mul!(tmp_spec, kr.VR, hat)
    LinearAlgebra.mul!(out, tmp_spec, kr.VZT)
    return out
end

struct _CumInt1D{T}
    Qref::Matrix{T}
    h::Vector{T}
    wts::Vector{T}
end

function _build_cumint_1d(q1d, ::Type{T}) where {T}
    bp = SimpleSplines.breakpoints(SimpleSplines.mesh(SimpleSplines.basis(q1d)))
    nodes = collect(Float64, SimpleSplines.quadrature_nodes(q1d))
    wts64 = collect(Float64, SimpleSplines.quadrature_weights(q1d))
    ncells = length(bp) - 1
    Q = length(nodes)
    nq = Q ÷ ncells

    a1, b1 = Float64(bp[1]), Float64(bp[2])
    xi = [2.0 * (nodes[k] - a1) / (b1 - a1) - 1.0 for k in 1:nq]
    V = [xi[k]^(m - 1) for k in 1:nq, m in 1:nq]
    Iref = [(xi[k]^m - (-1.0)^m) / m for k in 1:nq, m in 1:nq]
    Qref = Matrix{T}((Iref / V) .* 0.5)
    h = T[convert(T, Float64(bp[c + 1]) - Float64(bp[c])) for c in 1:ncells]
    wts = Vector{T}(wts64)
    return _CumInt1D{T}(Qref, h, wts)
end

function _apply_cumint_R!(
        out::Matrix{T}, ci::_CumInt1D{T}, f::Matrix{T}
) where {T}
    Qref = ci.Qref
    h = ci.h
    wts = ci.wts
    nq = size(Qref, 1)
    ncells = length(h)
    Q_Z = size(f, 2)
    @inbounds for j in 1:Q_Z
        prefix = zero(T)
        for c in 1:ncells
            base = (c - 1) * nq
            hc = h[c]
            for k in 1:nq
                acc = zero(T)
                for l in 1:nq
                    acc += Qref[k, l] * f[base + l, j]
                end
                out[base + k, j] = prefix + hc * acc
            end
            for l in 1:nq
                prefix += wts[base + l] * f[base + l, j]
            end
        end
    end
    return out
end

function _apply_cumint_Z!(
        out::Matrix{T}, f::Matrix{T}, ci::_CumInt1D{T}
) where {T}
    Qref = ci.Qref
    h = ci.h
    wts = ci.wts
    nq = size(Qref, 1)
    ncells = length(h)
    Q_R = size(f, 1)
    prefix = zeros(T, Q_R)
    @inbounds for c in 1:ncells
        base = (c - 1) * nq
        hc = h[c]
        for k in 1:nq
            for i in 1:Q_R
                out[i, base + k] = prefix[i]
            end
            for l in 1:nq
                c_kl = hc * Qref[k, l]
                for i in 1:Q_R
                    out[i, base + k] += c_kl * f[i, base + l]
                end
            end
        end
        for l in 1:nq
            wl = wts[base + l]
            for i in 1:Q_R
                prefix[i] += wl * f[i, base + l]
            end
        end
    end
    return out
end

# Stable log(R_hi / R_lo) for 0 < R_lo <= R_hi avoiding log(R_hi) - log(R_lo) cancellation
# on narrow radial domains (R_hi <= 2 * R_lo) and ratio overflow when R_hi / R_lo > floatmax(T).
@inline function _log_ratio(R_hi::T, R_lo::T) where {T <: AbstractFloat}
    if R_hi <= convert(T, 2) * R_lo
        return log1p((R_hi - R_lo) / R_lo)
    end
    q = R_hi / R_lo
    return isfinite(q) && q > zero(T) ? log(q) : log(R_hi) - log(R_lo)
end

# Build canonical Lin labels (a_init, b_init) representing (ln(R / R_min), Z) on b_free.
# Shifting a(R) = ln(R) - ln(R_min) = ln(R / R_min) leaves da/dR = 1/R and {a, b} = 1
# identical while eliminating log(R_max) - log(R_min) cancellation on narrow radial domains.
# Endpoint values a(R_min) = 0 and a(R_max) = ln(R_max / R_min) are pinned while interior
# DOFs solve the SPD L^2(dR/R) projection.
function _build_canonical_lin_labels(
        fs_f::FieldSpace{T},
        M_free_mu::SimpleSplines.KroneckerMass{T, 2},
        R_min::T, R_max::T,
        R_q::Vector{T}, Z_q::Vector{T}
) where {T}
    qR_f, _ = SimpleSplines.quadratures(fs_f.quadrature)
    M_R_mu = Matrix{Float64}(SimpleSplines.weighted_matrix(qR_f, inv, 0, 0))
    X0_R = Matrix{Float64}(SimpleSplines.basis_values(qR_f, 0))
    wR = collect(Float64, SimpleSplines.quadrature_weights(qR_f))
    R_min64 = Float64(R_min)
    R_max64 = Float64(R_max)
    R64 = Float64.(R_q)
    rhs_R = X0_R * ((_log_ratio.(R64, R_min64) ./ R64) .* wR)

    nR_f, nZ_f = size(fs_f)
    a_1d = Vector{Float64}(undef, nR_f)
    a_1d[1] = 0.0
    a_1d[nR_f] = _log_ratio(R_max64, R_min64)
    if nR_f > 2
        rhs_int = rhs_R[2:(nR_f - 1)] .-
                  M_R_mu[2:(nR_f - 1), nR_f] .* a_1d[nR_f]
        a_1d[2:(nR_f - 1)] .= M_R_mu[2:(nR_f - 1), 2:(nR_f - 1)] \ rhs_int
    end
    a_init = Matrix{T}(undef, nR_f, nZ_f)
    @inbounds for j in 1:nZ_f, i in 1:nR_f

        a_init[i, j] = convert(T, a_1d[i])
    end

    W_w = fs_f.W_weighted
    Q_R, Q_Z = length(R_q), length(Z_q)
    b_load_q = Matrix{T}(undef, Q_R, Q_Z)
    @inbounds for j in 1:Q_Z, i in 1:Q_R

        b_load_q[i, j] = Z_q[j] * W_w[i, j]
    end
    b_init = Matrix{T}(undef, nR_f, nZ_f)
    wf = SimpleSplines.mass_workspace(M_free_mu, T)
    SimpleSplines.mass_solve!(b_init, M_free_mu, fs_f.X0 * b_load_q * fs_f.Y0T, wf)
    return a_init, b_init
end

# ---------------------------------------------------------------------------
# Preallocated workspace for 0-byte hot paths (and generic Dual/wider scratch)
# ---------------------------------------------------------------------------

struct _MetriplecticClebschWorkspace{R, WF, WD}
    base::_MetriplecticMHDWorkspace{R, WF, WD}
    a_mid::Matrix{R}
    b_mid::Matrix{R}
    al_mid::Matrix{R}
    la_mid::Matrix{R}
    pia_mid::Matrix{R}
    pib_mid::Matrix{R}
    rm_diss::Matrix{R}
    rst_diss::Matrix{R}
    rvp_diss::Matrix{R}
    drm_diss::Matrix{R}
    drst_diss::Matrix{R}
    drvp_diss::Matrix{R}
    mdot_hat::Matrix{R}
    sdot_hat::Matrix{R}
    dmdot_hat::Matrix{R}
    dsdot_hat::Matrix{R}
    chi_hat::Matrix{R}
    dchi_hat::Matrix{R}
    kr_tmp::Matrix{R}
    kr_hat::Matrix{R}
    r_pia_buf::Matrix{R}
    r_pib_buf::Matrix{R}
    mdot_q::Matrix{R}
    sdot_q::Matrix{R}
    dmdot_q::Matrix{R}
    dsdot_q::Matrix{R}
    chi_R::Matrix{R}
    chi_Z::Matrix{R}
    dchi_R::Matrix{R}
    dchi_Z::Matrix{R}
    a_R::Matrix{R}
    a_Z::Matrix{R}
    da_R::Matrix{R}
    da_Z::Matrix{R}
    b_R::Matrix{R}
    b_Z::Matrix{R}
    db_R::Matrix{R}
    db_Z::Matrix{R}
    al_R::Matrix{R}
    al_Z::Matrix{R}
    dal_R::Matrix{R}
    dal_Z::Matrix{R}
    la_R::Matrix{R}
    la_Z::Matrix{R}
    dla_R::Matrix{R}
    dla_Z::Matrix{R}
    q_pia::Matrix{R}
    q_pib::Matrix{R}
    work_free::WF
    work_dir::WD
end

function _MetriplecticClebschWorkspace(
        ::Type{R},
        nR_f::Int, nZ_f::Int,
        nR_d::Int, nZ_d::Int,
        Q_R::Int, Q_Z::Int,
        M_free_mu::SimpleSplines.KroneckerMass,
        M_dir_mu::SimpleSplines.KroneckerMass
) where {R}
    base = _MetriplecticMHDWorkspace(
        R, nR_f, nZ_f, nR_d, nZ_d, Q_R, Q_Z, M_free_mu, M_dir_mu)
    return _MetriplecticClebschWorkspace{R, typeof(base.work_free), typeof(base.work_dir)}(
        base,
        Matrix{R}(undef, nR_f, nZ_f),
        Matrix{R}(undef, nR_f, nZ_f),
        Matrix{R}(undef, nR_f, nZ_f),
        Matrix{R}(undef, nR_f, nZ_f),
        Matrix{R}(undef, nR_f, nZ_f),
        Matrix{R}(undef, nR_f, nZ_f),
        Matrix{R}(undef, nR_f, nZ_f),
        Matrix{R}(undef, nR_f, nZ_f),
        Matrix{R}(undef, nR_d, nZ_d),
        Matrix{R}(undef, nR_f, nZ_f),
        Matrix{R}(undef, nR_f, nZ_f),
        Matrix{R}(undef, nR_d, nZ_d),
        Matrix{R}(undef, nR_f, nZ_f),
        Matrix{R}(undef, nR_f, nZ_f),
        Matrix{R}(undef, nR_f, nZ_f),
        Matrix{R}(undef, nR_f, nZ_f),
        Matrix{R}(undef, nR_d, nZ_d),
        Matrix{R}(undef, nR_d, nZ_d),
        Matrix{R}(undef, nR_d, nZ_d),
        Matrix{R}(undef, nR_d, nZ_d),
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
        base.work_free,
        base.work_dir
    )
end

# ---------------------------------------------------------------------------
# MetriplecticMHDClebsch (Formulation IIIa) and
# MetriplecticMHDAugmentedClebsch (Formulation IIIb) structs and constructors
# ---------------------------------------------------------------------------

@doc raw"""
    MetriplecticMHDClebsch(mR::SimpleSplines.Mesh{T},
                           mZ::SimpleSplines.Mesh{T},
                           p::Union{Integer, Tuple{Integer, Integer}};
                           gamma = convert(T, 5) / convert(T, 3),
                           n_bg = convert(T, 0.1),
                           T_bg = one(T),
                           nq = nothing,
                           bracket = :cyclic)
    MetriplecticMHDClebsch(b_free::SimpleSplines.TensorProductBasis{T, 2};
                           gamma = convert(T, 5) / convert(T, 3),
                           n_bg = convert(T, 0.1),
                           T_bg = one(T),
                           nq = nothing,
                           bracket = :cyclic)

Minimal two-pair canonical thermal-displacement Clebsch formulation (Formulation IIIa) of
ideal axisymmetric toroidal reduced MHD in flat state ``(m, \tilde{s}, \alpha, \lambda, \Phi)``
on `Free()`/`Dirichlet()` B-spline spaces with geometric measure ``d\mu = dR\,dZ / R``.

Dynamical canonical pairs ``q = (m, \tilde{s})`` and ``p = (\alpha, \lambda)`` live on
`Free()` ``V^0_{\mathrm{Free}}`` with canonical Poisson bracket
``\{F, G\}_{\mathrm{can}} = \int (F_m G_\alpha - G_m F_\alpha + F_{\tilde{s}} G_\lambda - G_{\tilde{s}} F_\lambda)\,d\mu``,
coupled to the algebraic streamfunction ``\Phi \in V^0_0`` via the weak momentum map
``\mathbb{S}_m \hat{\Phi} = R_{\mathrm{dir}}^\top(\bar{T}(m, \alpha) + \bar{T}(\tilde{s}, \lambda))``
([`momentum_map`](@ref)). Total physical entropy ``\tilde{S} = \int \tilde{s}\,d\mu`` is the
Noether momentum map of thermal-displacement shifts ``\lambda \mapsto \lambda + c``,
conserved identically alongside total mass ``M_h`` and total energy ``H_h`` under
[`DiscreteGradient`](@ref), and compatible with symplectic [`ImplicitMidpoint`](@ref) and
[`GaussLegendreRK`](@ref). Supports anti-symplectic time-reversal parity via
[`time_reversal!`](@ref) and [`time_reversal`](@ref). One model instance belongs to one task.
"""
struct MetriplecticMHDClebsch{
    T,
    MFS <: MultiFieldSpace{T},
    LAY <: FieldLayout,
    BR <: AbstractBracket{T},
    MF <: SimpleSplines.KroneckerMass{T, 2},
    MD <: SimpleSplines.KroneckerMass{T, 2},
    WK <: _MetriplecticMHDWorkspace{T},
    PCW <: _MetriplecticPCGWorkspace{T}
} <: AbstractFieldModel
    space::MFS
    layout::LAY
    bracket::BR
    gamma::T
    n_bg::T
    T_bg::T
    R_min::T
    R_max::T
    Z_min::T
    Z_max::T
    R0::T
    M_R_free_mu::SparseArrays.SparseMatrixCSC{T, Int}
    M_Z_free_T::SparseArrays.SparseMatrixCSC{T, Int}
    M_R_dir_mu::SparseArrays.SparseMatrixCSC{T, Int}
    M_Z_dir_T::SparseArrays.SparseMatrixCSC{T, Int}
    M_free_mu::MF
    M_dir_mu::MD
    iota_free_mu::Matrix{T}
    R_q::Vector{T}
    Z_q::Vector{T}
    inv_R2_q::Vector{T}
    V_q::Vector{T}
    RW_u::Matrix{T}
    half_R2_W_w::Matrix{T}
    R2_W_w::Matrix{T}
    geom::_ClebschGeom{T, MF}
    work::WK
    pcg_work::PCW
end

@doc raw"""
    MetriplecticMHDAugmentedClebsch(mR::SimpleSplines.Mesh{T},
                                    mZ::SimpleSplines.Mesh{T},
                                    p::Union{Integer, Tuple{Integer, Integer}};
                                    gamma = convert(T, 5) / convert(T, 3),
                                    n_bg = convert(T, 0.1),
                                    T_bg = one(T),
                                    nq = nothing,
                                    bracket = :cyclic,
                                    dissipation = nothing,
                                    wall_bc = :isolated)
    MetriplecticMHDAugmentedClebsch(b_free::SimpleSplines.TensorProductBasis{T, 2};
                                    gamma = convert(T, 5) / convert(T, 3),
                                    n_bg = convert(T, 0.1),
                                    T_bg = one(T),
                                    nq = nothing,
                                    bracket = :cyclic,
                                    dissipation = nothing,
                                    wall_bc = :isolated)

Augmented four-pair Lin-label canonical Clebsch metriplectic reduced MHD model
(Formulation IIIb) in flat state ``(m, \tilde{s}, a, b, \alpha, \lambda, \pi_a, \pi_b, \Phi)``
on `Free()`/`Dirichlet()` B-spline spaces with geometric measure ``d\mu = dR\,dZ / R``.

Augments the minimal thermal-displacement pairs ``(m, \tilde{s}; \alpha, \lambda)`` with
advected Lin (Lagrangian) label fields ``(a, b)`` initialized to endpoint-pinned
``(\ln(R / R_{\min}), Z)`` (shifted by constant ``-\ln R_{\min}`` so ``\partial_R a = 1 / R``
is unchanged without narrow-domain log cancellation; domain-averaged ``\{a, b\} = 1`` to
floating-point/spline-solve accuracy and pointwise ``\{a, b\} \approx 1`` to B-spline
approximation accuracy) and conjugate momenta ``(\pi_a, \pi_b)``, with
momentum map
``\varpi = \{m, \alpha\} + \{\tilde{s}, \lambda\} + \{a, \pi_a\} + \{b, \pi_b\}``
([`momentum_map`](@ref)). Supports [`JorekViscosity`](@ref), [`NewtonianViscosity`](@ref)
(requiring ``p \ge 2``), [`OnsagerDiffusion`](@ref) (Type A and Type B), and
[`CompositeDissipation`](@ref) via the polynomial singularity-free dissipative lift and
gauge-compensated force
``\vec{G}_{\mathrm{diss}} = R^2\vec{f}_{\mathrm{visc}} - \dot{m}_{\mathrm{diss}}\nabla\alpha - \dot{\tilde{s}}_{\mathrm{diss}}\nabla\lambda``,
preserving ``D_t a = D_t b = 0`` (advecting ``(a, b)`` purely with the flow so ``\{a, b\} \approx 1``
remains invariant in the continuum and accurate to B-spline approximation and time-discretization
error), total mass ``M_h``, total energy ``H_h`` (to ``\{a, b\} = 1`` accuracy), nonnegative
entropy production ``\Delta S_h \ge 0``, and anti-symplectic ``\mathcal{T}``-parity
``\mathcal{T}(q; p) = (q; -p)`` with ``J_{\mathrm{aug}}\circ\mathcal{T} = \mathcal{T}\circ J_{\mathrm{aug}}``.
Supports exact gauge re-initialization via [`reinitialize_labels!`](@ref). One model instance belongs to
one task.
"""
struct MetriplecticMHDAugmentedClebsch{
    T,
    MFS <: MultiFieldSpace{T},
    LAY <: FieldLayout,
    BR <: AbstractBracket{T},
    MF <: SimpleSplines.KroneckerMass{T, 2},
    MD <: SimpleSplines.KroneckerMass{T, 2},
    WF,
    WD,
    PCW <: _MetriplecticPCGWorkspace{T},
    DISS <: Union{Nothing, AbstractMetriplecticDissipation},
    DW
} <: AbstractFieldModel
    space::MFS
    layout::LAY
    bracket::BR
    wall_bc::Symbol
    gamma::T
    n_bg::T
    T_bg::T
    R_min::T
    R_max::T
    Z_min::T
    Z_max::T
    R0::T
    M_R_free_mu::SparseArrays.SparseMatrixCSC{T, Int}
    M_Z_free_T::SparseArrays.SparseMatrixCSC{T, Int}
    M_R_dir_mu::SparseArrays.SparseMatrixCSC{T, Int}
    M_Z_dir_T::SparseArrays.SparseMatrixCSC{T, Int}
    M_free_mu::MF
    M_dir_mu::MD
    iota_free_mu::Matrix{T}
    R_q::Vector{T}
    Z_q::Vector{T}
    inv_R2_q::Vector{T}
    V_q::Vector{T}
    RW_u::Matrix{T}
    half_R2_W_w::Matrix{T}
    R2_W_w::Matrix{T}
    a_init::Matrix{T}
    b_init::Matrix{T}
    Q_R_int::_CumInt1D{T}
    Q_Z_int::_CumInt1D{T}
    kr_data::_ClebschKRData{T}
    geom::_ClebschGeom{T, MF}
    work::_MetriplecticMHDWorkspace{T, WF, WD}
    cwork::_MetriplecticClebschWorkspace{T, WF, WD}
    pcg_work::PCW
    dissipation::DISS
    diss_work::DW
end

const _MetriplecticClebschModel{T} = Union{
    MetriplecticMHDClebsch{T},
    MetriplecticMHDAugmentedClebsch{T}
}

const _MetriplecticMHDModel{T} = Union{
    MetriplecticMHDPotential{T},
    MetriplecticMHDClebsch{T},
    MetriplecticMHDAugmentedClebsch{T}
}

function _validate_clebsch_supported_diss(d::AbstractMetriplecticDissipation)
    if d isa JorekViscosity || d isa NewtonianViscosity || d isa OnsagerDiffusion
        return nothing
    elseif d isa CompositeDissipation
        for op in d.operators
            _validate_clebsch_supported_diss(op)
        end
        return nothing
    else
        throw(ArgumentError(
            "MetriplecticMHDAugmentedClebsch: unsupported dissipation operator $(typeof(d)); " *
            "expected JorekViscosity, NewtonianViscosity, OnsagerDiffusion, or CompositeDissipation"))
    end
end

function _validate_clebsch_dissipation(dissipation, ::Type{T}, pR::Int, pZ::Int) where {T}
    dissipation === nothing && return nothing
    if !(dissipation isa AbstractMetriplecticDissipation)
        throw(ArgumentError(
            "MetriplecticMHDAugmentedClebsch: dissipation must be nothing or an " *
            "AbstractMetriplecticDissipation, got $(typeof(dissipation))"))
    end
    _validate_clebsch_supported_diss(dissipation)
    adapted = _adapt_metriplectic_dissipation(dissipation, T, pR, pZ)
    return _has_active_metriplectic_dissipation(adapted) ? adapted : nothing
end

# Shared grid, basis, quadrature, and background builder for both Clebsch models.
function _build_mt_clebsch_common(
        model_name::String,
        mR::SimpleSplines.Mesh{T},
        mZ::SimpleSplines.Mesh{T},
        p::Union{Integer, Tuple{Integer, Integer}};
        gamma, n_bg, T_bg, nq, bracket
) where {T <: AbstractFloat}
    bpR = SimpleSplines.breakpoints(mR)
    bpZ = SimpleSplines.breakpoints(mZ)
    if isempty(bpR) || !all(isfinite, bpR) || first(bpR) <= zero(T)
        throw(ArgumentError(
            "$model_name: mR must satisfy R_min > 0 with finite breakpoints, " *
            "got R_min = $(isempty(bpR) ? nothing : first(bpR))"))
    end
    if isempty(bpZ) || !all(isfinite, bpZ)
        throw(ArgumentError("$model_name: mZ must have finite breakpoints"))
    end

    pR, pZ = _validate_mt_degree(model_name, p)
    gamma_T = _validate_mt_gamma(model_name, gamma, T)
    n_bg_T = _validate_mt_pos_real(model_name, "n_bg", n_bg, T)
    T_bg_T = _validate_mt_pos_real(model_name, "T_bg", T_bg, T)
    nq_tuple = _validate_mt_nq(model_name, nq, pR, pZ)

    if bracket !== :cyclic && bracket !== :raw
        throw(ArgumentError(
            "$model_name: bracket must be :cyclic or :raw, got $(repr(bracket))"))
    end

    bR_free = SimpleSplines.BSplineBasis(mR, pR, SimpleSplines.Free())
    bZ_free = SimpleSplines.BSplineBasis(mZ, pZ, SimpleSplines.Free())
    bR_dir = SimpleSplines.BSplineBasis(mR, pR, SimpleSplines.Dirichlet())
    bZ_dir = SimpleSplines.BSplineBasis(mZ, pZ, SimpleSplines.Dirichlet())
    if SimpleSplines.nbasis(bR_dir) < 1 || SimpleSplines.nbasis(bZ_dir) < 1
        throw(ArgumentError(
            "$model_name: Dirichlet space must have at least one interior basis function per axis"))
    end
    nR_free = SimpleSplines.nbasis(bR_free)
    nZ_free = SimpleSplines.nbasis(bZ_free)
    Q_R_chk = nq_tuple[1] * (length(bpR) - 1)
    Q_Z_chk = nq_tuple[2] * (length(bpZ) - 1)
    if Q_R_chk < nR_free || Q_Z_chk < nZ_free
        throw(ArgumentError(
            "$model_name: quadrature order nq = $nq_tuple yields fewer quadrature points " *
            "($Q_R_chk, $Q_Z_chk) than Free() basis functions ($nR_free, $nZ_free)"))
    end

    b_free = SimpleSplines.:⊗(bR_free, bZ_free)
    b_dir = SimpleSplines.:⊗(bR_dir, bZ_dir)

    weight_fn = (R, Z) -> inv(R)
    fs_free = FieldSpace(b_free; nq = nq_tuple, dmax = 1, weight = weight_fn)
    dmax_dir = (min(pR, 2), min(pZ, 2))
    fs_dir = FieldSpace(b_dir; nq = nq_tuple, dmax = dmax_dir, weight = weight_fn)

    qR_f, qZ_f = SimpleSplines.quadratures(fs_free.quadrature)
    qR_d, qZ_d = SimpleSplines.quadratures(fs_dir.quadrature)

    M_R_free_mu = SparseArrays.SparseMatrixCSC{T, Int}(
        SimpleSplines.weighted_matrix(qR_f, inv, 0, 0))
    M_Z_free_T = SparseArrays.SparseMatrixCSC{T, Int}(
        transpose(SimpleSplines.mass_matrix(qZ_f)))
    M_R_dir_mu = SparseArrays.SparseMatrixCSC{T, Int}(
        SimpleSplines.weighted_matrix(qR_d, inv, 0, 0))
    M_Z_dir_T = SparseArrays.SparseMatrixCSC{T, Int}(
        transpose(SimpleSplines.mass_matrix(qZ_d)))

    M_free_mu = SimpleSplines.KroneckerMass(
        SimpleSplines.BandedMass(M_R_free_mu),
        SimpleSplines.mass_operator(qZ_f)
    )
    M_dir_mu = SimpleSplines.KroneckerMass(
        SimpleSplines.BandedMass(M_R_dir_mu),
        SimpleSplines.mass_operator(qZ_d)
    )

    R_q = collect(T, SimpleSplines.quadrature_nodes(qR_f))
    Z_q = collect(T, SimpleSplines.quadrature_nodes(qZ_f))
    Q_R, Q_Z = length(R_q), length(Z_q)
    W_u = fs_free.W_unweighted
    W_w = fs_free.W_weighted

    inv_R2_q = T[inv(r * r) for r in R_q]
    exp_2m2g = convert(T, 2) - convert(T, 2) * gamma_T
    inv_gm1 = inv(gamma_T - one(T))
    V_q = T[(r^exp_2m2g) * inv_gm1 for r in R_q]

    s_bg = _specific_entropy_from_nT(n_bg_T, T_bg_T, gamma_T)
    if !isfinite(s_bg)
        throw(ArgumentError(
            "$model_name: background specific entropy overflows $T for n_bg = $n_bg_T, T_bg = $T_bg_T"))
    end
    m_bg_q = Matrix{T}(undef, Q_R, Q_Z)
    st_bg_q = Matrix{T}(undef, Q_R, Q_Z)
    for j in 1:Q_Z, i in 1:Q_R

        r = R_q[i]
        m_val = n_bg_T * (r * r)
        st_val = m_val * s_bg
        v_val = V_q[i]
        if !(isfinite(m_val) && m_val > zero(T) && isfinite(st_val) &&
             isfinite(v_val) && v_val > zero(T))
            throw(ArgumentError(
                "$model_name: background or potential overflows or underflows $T on the given domain"))
        end
        m_bg_q[i, j] = m_val * W_w[i, j]
        st_bg_q[i, j] = st_val * W_w[i, j]
    end

    wf_init = SimpleSplines.mass_workspace(M_free_mu, T)
    nR_f, nZ_f = size(b_free)
    nR_d, nZ_d = size(b_dir)

    m_bg_mat = Matrix{T}(undef, nR_f, nZ_f)
    st_bg_mat = Matrix{T}(undef, nR_f, nZ_f)
    SimpleSplines.mass_solve!(
        m_bg_mat, M_free_mu, fs_free.X0 * m_bg_q * fs_free.Y0T, wf_init)
    SimpleSplines.mass_solve!(
        st_bg_mat, M_free_mu, fs_free.X0 * st_bg_q * fs_free.Y0T, wf_init)

    fs_m = FieldSpace(b_free; nq = nq_tuple, dmax = 1, lift = m_bg_mat, weight = weight_fn)
    fs_stilde = FieldSpace(
        b_free; nq = nq_tuple, dmax = 1, lift = st_bg_mat, weight = weight_fn)
    br = bracket === :cyclic ? CyclicBracket(fs_m; weighted = false) :
         RawBracket(fs_m; weighted = false)
    iota_free_mu = Matrix{T}(fs_m.X0 * W_w * fs_m.Y0T)

    RW_u = Matrix{T}(undef, Q_R, Q_Z)
    half_R2_W_w = Matrix{T}(undef, Q_R, Q_Z)
    R2_W_w = Matrix{T}(undef, Q_R, Q_Z)
    half = inv(convert(T, 2))
    for j in 1:Q_Z, i in 1:Q_R

        r = R_q[i]
        r2 = r * r
        RW_u[i, j] = r * W_u[i, j]
        r2w = r2 * W_w[i, j]
        R2_W_w[i, j] = r2w
        half_R2_W_w[i, j] = half * r2w
    end

    R_min = first(bpR)
    R_max = last(bpR)
    Z_min = first(bpZ)
    Z_max = last(bpZ)
    R0 = half * (R_min + R_max)
    pcg_work = _build_metriplectic_pcg_workspace(b_free, b_dir)
    geom = _ClebschGeom(
        _ClebschOps(fs_m), _ClebschOps(fs_stilde), _ClebschOps(fs_dir),
        M_free_mu, M_R_dir_mu, M_Z_dir_T,
        R_q, inv_R2_q, V_q, RW_u, half_R2_W_w, R2_W_w, gamma_T)

    return (;
        pR, pZ, b_free, b_dir, fs_free, fs_m, fs_stilde, fs_dir, br,
        gamma_T, n_bg_T, T_bg_T, R_min, R_max, Z_min, Z_max, R0,
        M_R_free_mu, M_Z_free_T, M_R_dir_mu, M_Z_dir_T, M_free_mu, M_dir_mu,
        iota_free_mu, R_q, Z_q, inv_R2_q, V_q, RW_u, half_R2_W_w, R2_W_w,
        nR_f, nZ_f, nR_d, nZ_d, Q_R, Q_Z, geom, pcg_work
    )
end

function MetriplecticMHDClebsch(
        mR::SimpleSplines.Mesh{T},
        mZ::SimpleSplines.Mesh{T},
        p::Union{Integer, Tuple{Integer, Integer}};
        gamma = convert(T, 5) / convert(T, 3),
        n_bg = convert(T, 0.1),
        T_bg = one(T),
        nq = nothing,
        bracket = :cyclic
) where {T <: AbstractFloat}
    c = _build_mt_clebsch_common(
        "MetriplecticMHDClebsch", mR, mZ, p;
        gamma = gamma, n_bg = n_bg, T_bg = T_bg, nq = nq, bracket = bracket)
    mfs = MultiFieldSpace(
        (; m = c.fs_m, stilde = c.fs_stilde, alpha = c.fs_free, lambda = c.fs_free),
        (; phi = c.fs_dir))
    lay = FieldLayout(mfs)
    work = _MetriplecticMHDWorkspace(
        T, c.nR_f, c.nZ_f, c.nR_d, c.nZ_d, c.Q_R, c.Q_Z, c.M_free_mu, c.M_dir_mu)
    return MetriplecticMHDClebsch{
        T, typeof(mfs), typeof(lay), typeof(c.br),
        typeof(c.M_free_mu), typeof(c.M_dir_mu), typeof(work), typeof(c.pcg_work)
    }(
        mfs, lay, c.br, c.gamma_T, c.n_bg_T, c.T_bg_T,
        c.R_min, c.R_max, c.Z_min, c.Z_max, c.R0,
        c.M_R_free_mu, c.M_Z_free_T, c.M_R_dir_mu, c.M_Z_dir_T,
        c.M_free_mu, c.M_dir_mu, c.iota_free_mu,
        c.R_q, c.Z_q, c.inv_R2_q, c.V_q, c.RW_u, c.half_R2_W_w, c.R2_W_w,
        c.geom, work, c.pcg_work
    )
end

function MetriplecticMHDClebsch(
        b_free::SimpleSplines.TensorProductBasis{T, 2};
        gamma = convert(T, 5) / convert(T, 3),
        n_bg = convert(T, 0.1),
        T_bg = one(T),
        nq = nothing,
        bracket = :cyclic
) where {T}
    bR, bZ = SimpleSplines.bases(b_free)
    free_bc = (SimpleSplines.Free(), SimpleSplines.Free())
    if SimpleSplines.boundary(bR) != free_bc || SimpleSplines.boundary(bZ) != free_bc
        throw(ArgumentError(
            "MetriplecticMHDClebsch: b_free must have Free() boundary conditions on both axes, " *
            "got $(SimpleSplines.boundary(b_free))"))
    end
    return MetriplecticMHDClebsch(
        SimpleSplines.mesh(bR), SimpleSplines.mesh(bZ), SimpleSplines.degree(b_free);
        gamma = gamma, n_bg = n_bg, T_bg = T_bg, nq = nq, bracket = bracket)
end

function MetriplecticMHDAugmentedClebsch(
        mR::SimpleSplines.Mesh{T},
        mZ::SimpleSplines.Mesh{T},
        p::Union{Integer, Tuple{Integer, Integer}};
        gamma = convert(T, 5) / convert(T, 3),
        n_bg = convert(T, 0.1),
        T_bg = one(T),
        nq = nothing,
        bracket = :cyclic,
        dissipation = nothing,
        wall_bc = :isolated
) where {T <: AbstractFloat}
    if wall_bc !== :isolated && wall_bc !== :dirichlet
        throw(ArgumentError(
            "MetriplecticMHDAugmentedClebsch: wall_bc must be :isolated or :dirichlet, " *
            "got $(repr(wall_bc))"))
    end
    pR_chk, pZ_chk = _validate_mt_degree("MetriplecticMHDAugmentedClebsch", p)
    diss = _validate_clebsch_dissipation(dissipation, T, pR_chk, pZ_chk)

    c = _build_mt_clebsch_common(
        "MetriplecticMHDAugmentedClebsch", mR, mZ, p;
        gamma = gamma, n_bg = n_bg, T_bg = T_bg, nq = nq, bracket = bracket)
    mfs = MultiFieldSpace(
        (;
            m = c.fs_m, stilde = c.fs_stilde,
            a = c.fs_free, b = c.fs_free,
            alpha = c.fs_free, lambda = c.fs_free,
            pi_a = c.fs_free, pi_b = c.fs_free
        ),
        (; phi = c.fs_dir))
    lay = FieldLayout(mfs)

    a_init, b_init = _build_canonical_lin_labels(
        c.fs_free, c.M_free_mu, c.R_min, c.R_max, c.R_q, c.Z_q)
    qR_f, qZ_f = SimpleSplines.quadratures(c.fs_free.quadrature)
    Q_R_int = _build_cumint_1d(qR_f, T)
    Q_Z_int = _build_cumint_1d(qZ_f, T)
    kr_data = _build_clebsch_kr_data(c.fs_free, c.fs_dir)

    cwork = _MetriplecticClebschWorkspace(
        T, c.nR_f, c.nZ_f, c.nR_d, c.nZ_d, c.Q_R, c.Q_Z, c.M_free_mu, c.M_dir_mu)
    work = cwork.base

    model_data = (;
        fs_m = c.fs_m, fs_stilde = c.fs_stilde, fs_dir = c.fs_dir,
        gamma = c.gamma_T, n_bg = c.n_bg_T, T_bg = c.T_bg_T,
        R_q = c.R_q, Z_q = c.Z_q, inv_R2_q = c.inv_R2_q, V_q = c.V_q,
        RW_u = c.RW_u, half_R2_W_w = c.half_R2_W_w, R2_W_w = c.R2_W_w,
        M_R_free_mu = c.M_R_free_mu, M_Z_free_T = c.M_Z_free_T,
        M_R_dir_mu = c.M_R_dir_mu, M_Z_dir_T = c.M_Z_dir_T,
        M_free_mu = c.M_free_mu, M_dir_mu = c.M_dir_mu,
        wall_bc = wall_bc, R_min = c.R_min, R_max = c.R_max,
        Z_min = c.Z_min, Z_max = c.Z_max, R0 = c.R0
    )
    diss_work = _build_metriplectic_workspace(diss, model_data)

    return MetriplecticMHDAugmentedClebsch{
        T, typeof(mfs), typeof(lay), typeof(c.br),
        typeof(c.M_free_mu), typeof(c.M_dir_mu), typeof(work.work_free), typeof(work.work_dir),
        typeof(c.pcg_work), typeof(diss), typeof(diss_work)
    }(
        mfs, lay, c.br, wall_bc, c.gamma_T, c.n_bg_T, c.T_bg_T,
        c.R_min, c.R_max, c.Z_min, c.Z_max, c.R0,
        c.M_R_free_mu, c.M_Z_free_T, c.M_R_dir_mu, c.M_Z_dir_T,
        c.M_free_mu, c.M_dir_mu, c.iota_free_mu,
        c.R_q, c.Z_q, c.inv_R2_q, c.V_q, c.RW_u, c.half_R2_W_w, c.R2_W_w,
        a_init, b_init, Q_R_int, Q_Z_int, kr_data,
        c.geom, work, cwork, c.pcg_work, diss, diss_work
    )
end

function MetriplecticMHDAugmentedClebsch(
        b_free::SimpleSplines.TensorProductBasis{T, 2};
        gamma = convert(T, 5) / convert(T, 3),
        n_bg = convert(T, 0.1),
        T_bg = one(T),
        nq = nothing,
        bracket = :cyclic,
        dissipation = nothing,
        wall_bc = :isolated
) where {T}
    bR, bZ = SimpleSplines.bases(b_free)
    free_bc = (SimpleSplines.Free(), SimpleSplines.Free())
    if SimpleSplines.boundary(bR) != free_bc || SimpleSplines.boundary(bZ) != free_bc
        throw(ArgumentError(
            "MetriplecticMHDAugmentedClebsch: b_free must have Free() boundary conditions on both axes, " *
            "got $(SimpleSplines.boundary(b_free))"))
    end
    return MetriplecticMHDAugmentedClebsch(
        SimpleSplines.mesh(bR), SimpleSplines.mesh(bZ), SimpleSplines.degree(b_free);
        gamma = gamma, n_bg = n_bg, T_bg = T_bg, nq = nq,
        bracket = bracket, dissipation = dissipation, wall_bc = wall_bc)
end

Base.eltype(::_MetriplecticClebschModel{T}) where {T} = T
Base.eltype(::Type{<:_MetriplecticClebschModel{T}}) where {T} = T
field_space(model::_MetriplecticClebschModel) = model.space
layout(model::_MetriplecticClebschModel) = model.layout
has_gauge(::_MetriplecticClebschModel) = false

@inline _metriplectic_pin_wall_m(::MetriplecticMHDClebsch) = false
@inline _metriplectic_pin_wall_stilde(::MetriplecticMHDClebsch) = false
@inline function _metriplectic_pin_wall_m(model::MetriplecticMHDAugmentedClebsch)
    return model.wall_bc === :dirichlet && _pins_wall_m(model.dissipation)
end
@inline function _metriplectic_pin_wall_stilde(model::MetriplecticMHDAugmentedClebsch)
    return model.wall_bc === :dirichlet && _pins_wall_stilde(model.dissipation)
end
@inline function _metriplectic_pin_wall(model::MetriplecticMHDAugmentedClebsch)
    return _metriplectic_pin_wall_m(model) || _metriplectic_pin_wall_stilde(model)
end

@inline function _get_mt_scratch(model::_MetriplecticClebschModel{T}, ::Type{R}) where {
        T, R}
    if R === T
        return model.work
    else
        nR_f, nZ_f = size(model.space.dynamical.m)
        nR_d, nZ_d = size(model.space.algebraic.phi)
        Q_R, Q_Z = size(model.RW_u)
        return _MetriplecticMHDWorkspace(
            R, nR_f, nZ_f, nR_d, nZ_d, Q_R, Q_Z, model.M_free_mu, model.M_dir_mu)
    end
end

@inline function _get_mt_cscratch(
        model::MetriplecticMHDAugmentedClebsch{T}, ::Type{R}
) where {T, R}
    if R === T
        return model.cwork
    else
        nR_f, nZ_f = size(model.space.dynamical.m)
        nR_d, nZ_d = size(model.space.algebraic.phi)
        Q_R, Q_Z = size(model.RW_u)
        return _MetriplecticClebschWorkspace(
            R, nR_f, nZ_f, nR_d, nZ_d, Q_R, Q_Z, model.M_free_mu, model.M_dir_mu)
    end
end

# ---------------------------------------------------------------------------
# Shared S_m and thermodynamic load evaluators for Clebsch models
# ---------------------------------------------------------------------------

function _mt_clebsch_apply_S_m_precomputed!(
        out::AbstractMatrix,
        g::_ClebschGeom{T},
        phi_mat::AbstractMatrix,
        w::_MetriplecticMHDWorkspace{R};
        add::Bool = false
) where {T, R}
    fs_d = g.fs_dir
    LinearAlgebra.mul!(w.tmp_qR_d, fs_d.X1T, phi_mat)
    LinearAlgebra.mul!(w.phi_R, w.tmp_qR_d, fs_d.Y0)
    LinearAlgebra.mul!(w.tmp_qR_d, fs_d.X0T, phi_mat)
    LinearAlgebra.mul!(w.phi_Z, w.tmp_qR_d, fs_d.Y1)

    coeff_q = w.coeff_q
    q_buf = w.q_buf1
    phi_R = w.phi_R
    phi_Z = w.phi_Z
    @inbounds for idx in eachindex(q_buf, coeff_q, phi_R)
        q_buf[idx] = coeff_q[idx] * phi_R[idx]
    end
    LinearAlgebra.mul!(w.tmp_qR_d, q_buf, fs_d.Y0T)
    if add
        LinearAlgebra.mul!(out, fs_d.X1, w.tmp_qR_d, one(R), one(R))
    else
        LinearAlgebra.mul!(out, fs_d.X1, w.tmp_qR_d)
    end
    @inbounds for idx in eachindex(q_buf, coeff_q, phi_Z)
        q_buf[idx] = coeff_q[idx] * phi_Z[idx]
    end
    LinearAlgebra.mul!(w.tmp_qR_d, q_buf, fs_d.Y1T)
    LinearAlgebra.mul!(out, fs_d.X0, w.tmp_qR_d, one(R), one(R))
    return out
end

@inline function _mt_clebsch_apply_S_m_precomputed!(
        out::AbstractMatrix,
        model::_MetriplecticClebschModel{T},
        phi_mat::AbstractMatrix,
        w::_MetriplecticMHDWorkspace{R};
        add::Bool = false
) where {T, R}
    return _mt_clebsch_apply_S_m_precomputed!(out, model.geom, phi_mat, w; add = add)
end

function _mt_clebsch_apply_S_m!(
        out::AbstractMatrix,
        g::_ClebschGeom{T},
        m_mat::AbstractMatrix,
        phi_mat::AbstractMatrix,
        w::_MetriplecticMHDWorkspace{R};
        add::Bool = false
) where {T, R}
    fs_f = g.fs_m
    LinearAlgebra.mul!(w.tmp_qR_f, fs_f.X0T, m_mat)
    LinearAlgebra.mul!(w.m_q, w.tmp_qR_f, fs_f.Y0)

    RW_u = g.RW_u
    m_q = w.m_q
    coeff_q = w.coeff_q
    @inbounds for idx in eachindex(coeff_q, m_q, RW_u)
        coeff_q[idx] = m_q[idx] * RW_u[idx]
    end
    return _mt_clebsch_apply_S_m_precomputed!(out, g, phi_mat, w; add = add)
end
@inline function _mt_clebsch_apply_S_m!(
        out::AbstractMatrix,
        model::_MetriplecticClebschModel{T},
        m_mat::AbstractMatrix,
        phi_mat::AbstractMatrix,
        w::_MetriplecticMHDWorkspace{R};
        add::Bool = false
) where {T, R}
    return _mt_clebsch_apply_S_m!(out, model.geom, m_mat, phi_mat, w; add = add)
end

# Compute weak loads load_hm = load_mu(mu_ch - k) and load_T = load_mu(T), and optionally
# their L^2(Omega, mu) projections H_m_hat, T_hat.
@noinline function _mt_clebsch_compute_loads!(
        g::_ClebschGeom{T},
        m_mat::AbstractMatrix,
        st_mat::AbstractMatrix,
        phi_mat::AbstractMatrix,
        w::_MetriplecticMHDWorkspace{R};
        project::Bool = false
) where {T, R}
    fs_f = g.fs_m
    fs_d = g.fs_dir

    LinearAlgebra.mul!(w.tmp_qR_f, fs_f.X0T, m_mat)
    LinearAlgebra.mul!(w.m_q, w.tmp_qR_f, fs_f.Y0)
    LinearAlgebra.mul!(w.tmp_qR_f, fs_f.X0T, st_mat)
    LinearAlgebra.mul!(w.st_q, w.tmp_qR_f, fs_f.Y0)

    LinearAlgebra.mul!(w.tmp_qR_d, fs_d.X1T, phi_mat)
    LinearAlgebra.mul!(w.phi_R, w.tmp_qR_d, fs_d.Y0)
    LinearAlgebra.mul!(w.tmp_qR_d, fs_d.X0T, phi_mat)
    LinearAlgebra.mul!(w.phi_Z, w.tmp_qR_d, fs_d.Y1)

    m_q = w.m_q
    st_q = w.st_q
    phi_R = w.phi_R
    phi_Z = w.phi_Z
    V_q = g.V_q
    W_w = fs_f.W_weighted
    half_R2_W_w = g.half_R2_W_w
    q_hm = w.q_buf1
    q_T = w.q_buf2

    gamma = convert(R, g.gamma)
    gm1 = gamma - one(R)
    log_gm1 = log(gm1)
    g_over_gm1 = gamma / gm1
    nanR = convert(R, NaN)

    Q_R, Q_Z = size(m_q)
    @inbounds for j in 1:Q_Z, i in 1:Q_R

        mv = m_q[i, j]
        stv = st_q[i, j]
        pr = phi_R[i, j]
        pz = phi_Z[i, j]
        if mv > zero(R)
            s = stv / mv
            Tv = exp(log_gm1 + log(convert(R, V_q[i])) + gm1 * (s + log(mv)))
            much = iszero(Tv) ? zero(R) : (g_over_gm1 - s) * Tv
            w_ij = convert(R, W_w[i, j])
            q_hm[i, j] = w_ij * much - convert(R, half_R2_W_w[i, j]) * (pr * pr + pz * pz)
            q_T[i, j] = w_ij * Tv
        else
            q_hm[i, j] = nanR
            q_T[i, j] = nanR
        end
    end

    LinearAlgebra.mul!(w.tmp_qR_f, q_hm, fs_f.Y0T)
    LinearAlgebra.mul!(w.load_hm, fs_f.X0, w.tmp_qR_f)
    LinearAlgebra.mul!(w.tmp_qR_f, q_T, fs_f.Y0T)
    LinearAlgebra.mul!(w.load_T, fs_f.X0, w.tmp_qR_f)
    if project
        SimpleSplines.mass_solve!(w.H_m_hat, g.M_free_mu, w.load_hm, w.work_free)
        SimpleSplines.mass_solve!(w.T_hat, g.M_free_mu, w.load_T, w.work_free)
    end
    return nothing
end
@inline function _mt_clebsch_compute_loads!(
        model::_MetriplecticClebschModel{T},
        m_mat::AbstractMatrix,
        st_mat::AbstractMatrix,
        phi_mat::AbstractMatrix,
        w::_MetriplecticMHDWorkspace{R};
        project::Bool = false
) where {T, R}
    return _mt_clebsch_compute_loads!(
        model.geom, m_mat, st_mat, phi_mat, w; project = project)
end

@noinline function _mt_clebsch_compute_loads_and_jvp!(
        g::_ClebschGeom{T},
        m_mat::AbstractMatrix,
        st_mat::AbstractMatrix,
        phi_mat::AbstractMatrix,
        dm_mat::AbstractMatrix,
        dst_mat::AbstractMatrix,
        dphi_mat::AbstractMatrix,
        w::_MetriplecticMHDWorkspace{R};
        project::Bool = false
) where {T, R}
    fs_f = g.fs_m
    fs_d = g.fs_dir

    LinearAlgebra.mul!(w.tmp_qR_f, fs_f.X0T, m_mat)
    LinearAlgebra.mul!(w.m_q, w.tmp_qR_f, fs_f.Y0)
    LinearAlgebra.mul!(w.tmp_qR_f, fs_f.X0T, st_mat)
    LinearAlgebra.mul!(w.st_q, w.tmp_qR_f, fs_f.Y0)
    LinearAlgebra.mul!(w.tmp_qR_f, fs_f.X0T, dm_mat)
    LinearAlgebra.mul!(w.dm_q, w.tmp_qR_f, fs_f.Y0)
    LinearAlgebra.mul!(w.tmp_qR_f, fs_f.X0T, dst_mat)
    LinearAlgebra.mul!(w.dst_q, w.tmp_qR_f, fs_f.Y0)

    LinearAlgebra.mul!(w.tmp_qR_d, fs_d.X1T, phi_mat)
    LinearAlgebra.mul!(w.phi_R, w.tmp_qR_d, fs_d.Y0)
    LinearAlgebra.mul!(w.tmp_qR_d, fs_d.X0T, phi_mat)
    LinearAlgebra.mul!(w.phi_Z, w.tmp_qR_d, fs_d.Y1)
    LinearAlgebra.mul!(w.tmp_qR_d, fs_d.X1T, dphi_mat)
    LinearAlgebra.mul!(w.phi2_R, w.tmp_qR_d, fs_d.Y0)
    LinearAlgebra.mul!(w.tmp_qR_d, fs_d.X0T, dphi_mat)
    LinearAlgebra.mul!(w.phi2_Z, w.tmp_qR_d, fs_d.Y1)

    m_q = w.m_q
    st_q = w.st_q
    dm_q = w.dm_q
    dst_q = w.dst_q
    phi_R = w.phi_R
    phi_Z = w.phi_Z
    dphi_R = w.phi2_R
    dphi_Z = w.phi2_Z
    V_q = g.V_q
    W_w = fs_f.W_weighted
    half_R2_W_w = g.half_R2_W_w
    R2_W_w = g.R2_W_w
    q_hm = w.q_buf1
    q_T = w.q_buf2
    q_dhm = w.q_buf3
    q_dT = w.q_buf4

    gamma = convert(R, g.gamma)
    gm1 = gamma - one(R)
    log_gm1 = log(gm1)
    g_over_gm1 = gamma / gm1
    nanR = convert(R, NaN)

    Q_R, Q_Z = size(m_q)
    @inbounds for j in 1:Q_Z, i in 1:Q_R

        mv = m_q[i, j]
        stv = st_q[i, j]
        dmv = dm_q[i, j]
        dstv = dst_q[i, j]
        pr = phi_R[i, j]
        pz = phi_Z[i, j]
        dpr = dphi_R[i, j]
        dpz = dphi_Z[i, j]
        if mv > zero(R)
            s = stv / mv
            Tv = exp(log_gm1 + log(convert(R, V_q[i])) + gm1 * (s + log(mv)))
            if iszero(Tv)
                much = zero(R)
                dTv = zero(R)
                dmuch = zero(R)
            else
                much = (g_over_gm1 - s) * Tv
                d_dm = _mt_mul_div(Tv, dmv, mv)
                d_dst = _mt_mul_div(Tv, dstv, mv)
                one_m_s = one(R) - s
                dTv = gm1 * (one_m_s * d_dm + d_dst)
                dmuch = d_dm + gm1 * one_m_s * (one_m_s * d_dm + d_dst)
            end
            w_ij = convert(R, W_w[i, j])
            q_hm[i, j] = w_ij * much - convert(R, half_R2_W_w[i, j]) * (pr * pr + pz * pz)
            q_T[i, j] = w_ij * Tv
            q_dhm[i, j] = w_ij * dmuch - convert(R, R2_W_w[i, j]) * (pr * dpr + pz * dpz)
            q_dT[i, j] = w_ij * dTv
        else
            q_hm[i, j] = nanR
            q_T[i, j] = nanR
            q_dhm[i, j] = nanR
            q_dT[i, j] = nanR
        end
    end

    LinearAlgebra.mul!(w.tmp_qR_f, q_dhm, fs_f.Y0T)
    LinearAlgebra.mul!(w.load_dhm, fs_f.X0, w.tmp_qR_f)
    LinearAlgebra.mul!(w.tmp_qR_f, q_dT, fs_f.Y0T)
    LinearAlgebra.mul!(w.load_dT, fs_f.X0, w.tmp_qR_f)
    if project
        LinearAlgebra.mul!(w.tmp_qR_f, q_hm, fs_f.Y0T)
        LinearAlgebra.mul!(w.load_hm, fs_f.X0, w.tmp_qR_f)
        LinearAlgebra.mul!(w.tmp_qR_f, q_T, fs_f.Y0T)
        LinearAlgebra.mul!(w.load_T, fs_f.X0, w.tmp_qR_f)
        SimpleSplines.mass_solve!(w.H_m_hat, g.M_free_mu, w.load_hm, w.work_free)
        SimpleSplines.mass_solve!(w.T_hat, g.M_free_mu, w.load_T, w.work_free)
        SimpleSplines.mass_solve!(w.dH_m_hat, g.M_free_mu, w.load_dhm, w.work_free)
        SimpleSplines.mass_solve!(w.dT_hat, g.M_free_mu, w.load_dT, w.work_free)
    end
    return nothing
end
@inline function _mt_clebsch_compute_loads_and_jvp!(
        model::_MetriplecticClebschModel{T},
        m_mat::AbstractMatrix, st_mat::AbstractMatrix, phi_mat::AbstractMatrix,
        dm_mat::AbstractMatrix, dst_mat::AbstractMatrix, dphi_mat::AbstractMatrix,
        w::_MetriplecticMHDWorkspace{R};
        project::Bool = false
) where {T, R}
    return _mt_clebsch_compute_loads_and_jvp!(
        model.geom, m_mat, st_mat, phi_mat, dm_mat, dst_mat, dphi_mat, w; project = project)
end

@noinline function _mt_clebsch_compute_dg_loads!(
        g::_ClebschGeom{T},
        m_prev::AbstractMatrix, st_prev::AbstractMatrix, phi_prev::AbstractMatrix,
        m_next::AbstractMatrix, st_next::AbstractMatrix, phi_next::AbstractMatrix,
        w::_MetriplecticMHDWorkspace{R};
        project::Bool = false
) where {T, R}
    fs_f = g.fs_m
    fs_d = g.fs_dir

    LinearAlgebra.mul!(w.tmp_qR_f, fs_f.X0T, m_prev)
    LinearAlgebra.mul!(w.m_q, w.tmp_qR_f, fs_f.Y0)
    LinearAlgebra.mul!(w.tmp_qR_f, fs_f.X0T, st_prev)
    LinearAlgebra.mul!(w.st_q, w.tmp_qR_f, fs_f.Y0)
    LinearAlgebra.mul!(w.tmp_qR_f, fs_f.X0T, m_next)
    LinearAlgebra.mul!(w.m2_q, w.tmp_qR_f, fs_f.Y0)
    LinearAlgebra.mul!(w.tmp_qR_f, fs_f.X0T, st_next)
    LinearAlgebra.mul!(w.st2_q, w.tmp_qR_f, fs_f.Y0)

    LinearAlgebra.mul!(w.tmp_qR_d, fs_d.X1T, phi_prev)
    LinearAlgebra.mul!(w.phi_R, w.tmp_qR_d, fs_d.Y0)
    LinearAlgebra.mul!(w.tmp_qR_d, fs_d.X0T, phi_prev)
    LinearAlgebra.mul!(w.phi_Z, w.tmp_qR_d, fs_d.Y1)
    LinearAlgebra.mul!(w.tmp_qR_d, fs_d.X1T, phi_next)
    LinearAlgebra.mul!(w.phi2_R, w.tmp_qR_d, fs_d.Y0)
    LinearAlgebra.mul!(w.tmp_qR_d, fs_d.X0T, phi_next)
    LinearAlgebra.mul!(w.phi2_Z, w.tmp_qR_d, fs_d.Y1)

    m1_q = w.m_q
    st1_q = w.st_q
    m2_q = w.m2_q
    st2_q = w.st2_q
    p1_R = w.phi_R
    p1_Z = w.phi_Z
    p2_R = w.phi2_R
    p2_Z = w.phi2_Z
    V_q = g.V_q
    W_w = fs_f.W_weighted
    half_R2_W_w = g.half_R2_W_w
    q_hm = w.q_buf1
    q_T = w.q_buf2

    gamma = convert(R, g.gamma)
    Q_R, Q_Z = size(m1_q)
    @inbounds for j in 1:Q_Z, i in 1:Q_R

        hm_b, T_b = _dg_internal_energy_unchecked(
            m1_q[i, j], st1_q[i, j], m2_q[i, j], st2_q[i, j], convert(R, V_q[i]), gamma)
        w_ij = convert(R, W_w[i, j])
        q_hm[i, j] = w_ij * hm_b -
                     convert(R, half_R2_W_w[i, j]) *
                     (p1_R[i, j] * p2_R[i, j] + p1_Z[i, j] * p2_Z[i, j])
        q_T[i, j] = w_ij * T_b
    end

    LinearAlgebra.mul!(w.tmp_qR_f, q_hm, fs_f.Y0T)
    LinearAlgebra.mul!(w.load_hm, fs_f.X0, w.tmp_qR_f)
    LinearAlgebra.mul!(w.tmp_qR_f, q_T, fs_f.Y0T)
    LinearAlgebra.mul!(w.load_T, fs_f.X0, w.tmp_qR_f)
    if project
        SimpleSplines.mass_solve!(w.H_m_hat, g.M_free_mu, w.load_hm, w.work_free)
        SimpleSplines.mass_solve!(w.T_hat, g.M_free_mu, w.load_T, w.work_free)
    end
    return nothing
end
@inline function _mt_clebsch_compute_dg_loads!(
        model::_MetriplecticClebschModel{T},
        m_prev::AbstractMatrix, st_prev::AbstractMatrix, phi_prev::AbstractMatrix,
        m_next::AbstractMatrix, st_next::AbstractMatrix, phi_next::AbstractMatrix,
        w::_MetriplecticMHDWorkspace{R};
        project::Bool = false
) where {T, R}
    return _mt_clebsch_compute_dg_loads!(
        model.geom, m_prev, st_prev, phi_prev, m_next, st_next, phi_next, w;
        project = project)
end

@noinline function _mt_clebsch_compute_dg_loads_and_jvp!(
        g::_ClebschGeom{T},
        m_prev::AbstractMatrix, st_prev::AbstractMatrix, phi_prev::AbstractMatrix,
        m_next::AbstractMatrix, st_next::AbstractMatrix, phi_next::AbstractMatrix,
        dm_mat::AbstractMatrix, dst_mat::AbstractMatrix, dphi_mat::AbstractMatrix,
        w::_MetriplecticMHDWorkspace{R};
        project::Bool = false
) where {T, R}
    fs_f = g.fs_m
    fs_d = g.fs_dir

    LinearAlgebra.mul!(w.tmp_qR_f, fs_f.X0T, m_prev)
    LinearAlgebra.mul!(w.m_q, w.tmp_qR_f, fs_f.Y0)
    LinearAlgebra.mul!(w.tmp_qR_f, fs_f.X0T, st_prev)
    LinearAlgebra.mul!(w.st_q, w.tmp_qR_f, fs_f.Y0)
    LinearAlgebra.mul!(w.tmp_qR_f, fs_f.X0T, m_next)
    LinearAlgebra.mul!(w.m2_q, w.tmp_qR_f, fs_f.Y0)
    LinearAlgebra.mul!(w.tmp_qR_f, fs_f.X0T, st_next)
    LinearAlgebra.mul!(w.st2_q, w.tmp_qR_f, fs_f.Y0)
    LinearAlgebra.mul!(w.tmp_qR_f, fs_f.X0T, dm_mat)
    LinearAlgebra.mul!(w.dm_q, w.tmp_qR_f, fs_f.Y0)
    LinearAlgebra.mul!(w.tmp_qR_f, fs_f.X0T, dst_mat)
    LinearAlgebra.mul!(w.dst_q, w.tmp_qR_f, fs_f.Y0)

    LinearAlgebra.mul!(w.tmp_qR_d, fs_d.X1T, phi_prev)
    LinearAlgebra.mul!(w.phi_R, w.tmp_qR_d, fs_d.Y0)
    LinearAlgebra.mul!(w.tmp_qR_d, fs_d.X0T, phi_prev)
    LinearAlgebra.mul!(w.phi_Z, w.tmp_qR_d, fs_d.Y1)
    LinearAlgebra.mul!(w.tmp_qR_d, fs_d.X1T, phi_next)
    LinearAlgebra.mul!(w.phi2_R, w.tmp_qR_d, fs_d.Y0)
    LinearAlgebra.mul!(w.tmp_qR_d, fs_d.X0T, phi_next)
    LinearAlgebra.mul!(w.phi2_Z, w.tmp_qR_d, fs_d.Y1)

    m1_q = w.m_q
    st1_q = w.st_q
    m2_q = w.m2_q
    st2_q = w.st2_q
    dm_q = w.dm_q
    dst_q = w.dst_q
    p1_R = w.phi_R
    p1_Z = w.phi_Z
    p2_R = w.phi2_R
    p2_Z = w.phi2_Z
    V_q = g.V_q
    W_w = fs_f.W_weighted
    half_R2_W_w = g.half_R2_W_w
    q_hm = w.q_buf1
    q_T = w.q_buf2
    q_dhm = w.q_buf3
    q_dT = w.q_buf4

    gamma = convert(R, g.gamma)
    Q_R, Q_Z = size(m1_q)
    @inbounds for j in 1:Q_Z, i in 1:Q_R

        hm_b, T_b, dhm_v, dT_v = _dg_internal_energy_jvp_unchecked(
            m1_q[i, j], st1_q[i, j], m2_q[i, j], st2_q[i, j],
            dm_q[i, j], dst_q[i, j], convert(R, V_q[i]), gamma)
        w_ij = convert(R, W_w[i, j])
        q_hm[i, j] = w_ij * hm_b -
                     convert(R, half_R2_W_w[i, j]) *
                     (p1_R[i, j] * p2_R[i, j] + p1_Z[i, j] * p2_Z[i, j])
        q_T[i, j] = w_ij * T_b
        q_dhm[i, j] = w_ij * dhm_v
        q_dT[i, j] = w_ij * dT_v
    end

    LinearAlgebra.mul!(w.tmp_qR_d, fs_d.X1T, dphi_mat)
    LinearAlgebra.mul!(w.phi2_R, w.tmp_qR_d, fs_d.Y0)
    LinearAlgebra.mul!(w.tmp_qR_d, fs_d.X0T, dphi_mat)
    LinearAlgebra.mul!(w.phi2_Z, w.tmp_qR_d, fs_d.Y1)
    @inbounds for j in 1:Q_Z, i in 1:Q_R

        q_dhm[i, j] -= convert(R, half_R2_W_w[i, j]) *
                       (p1_R[i, j] * p2_R[i, j] + p1_Z[i, j] * p2_Z[i, j])
    end

    LinearAlgebra.mul!(w.tmp_qR_f, q_dhm, fs_f.Y0T)
    LinearAlgebra.mul!(w.load_dhm, fs_f.X0, w.tmp_qR_f)
    LinearAlgebra.mul!(w.tmp_qR_f, q_dT, fs_f.Y0T)
    LinearAlgebra.mul!(w.load_dT, fs_f.X0, w.tmp_qR_f)
    if project
        LinearAlgebra.mul!(w.tmp_qR_f, q_hm, fs_f.Y0T)
        LinearAlgebra.mul!(w.load_hm, fs_f.X0, w.tmp_qR_f)
        LinearAlgebra.mul!(w.tmp_qR_f, q_T, fs_f.Y0T)
        LinearAlgebra.mul!(w.load_T, fs_f.X0, w.tmp_qR_f)
        SimpleSplines.mass_solve!(w.H_m_hat, g.M_free_mu, w.load_hm, w.work_free)
        SimpleSplines.mass_solve!(w.T_hat, g.M_free_mu, w.load_T, w.work_free)
        SimpleSplines.mass_solve!(w.dH_m_hat, g.M_free_mu, w.load_dhm, w.work_free)
        SimpleSplines.mass_solve!(w.dT_hat, g.M_free_mu, w.load_dT, w.work_free)
    end
    return nothing
end
@inline function _mt_clebsch_compute_dg_loads_and_jvp!(
        model::_MetriplecticClebschModel{T},
        m_prev::AbstractMatrix, st_prev::AbstractMatrix, phi_prev::AbstractMatrix,
        m_next::AbstractMatrix, st_next::AbstractMatrix, phi_next::AbstractMatrix,
        dm_mat::AbstractMatrix, dst_mat::AbstractMatrix, dphi_mat::AbstractMatrix,
        w::_MetriplecticMHDWorkspace{R};
        project::Bool = false
) where {T, R}
    return _mt_clebsch_compute_dg_loads_and_jvp!(
        model.geom, m_prev, st_prev, phi_prev, m_next, st_next, phi_next,
        dm_mat, dst_mat, dphi_mat, w; project = project)
end

# ---------------------------------------------------------------------------
# Dissipative operators on MetriplecticMHDAugmentedClebsch (unit scale +1)
# ---------------------------------------------------------------------------

@noinline function _clebsch_add_jorek_res!(
        r_stilde::Matrix{R},
        r_varpi::Matrix{R},
        g::_ClebschGeom{T},
        diss::JorekViscosity{T},
        dw::_JorekViscosityWorkspace{T},
        phi_eval::AbstractMatrix,
        T_hat::AbstractMatrix,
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
    _mt_apply_A1_power!(ds.u_cur, phi_eval, k, dw, g.M_Z_dir_T, ds)
    _apply_mass!(ds.u_next, ds.tmp_d1, g.M_R_dir_mu, g.M_Z_dir_T, ds.u_cur)
    _mt_apply_A1T_power!(
        ds.tmp_d2, ds.u_next, k, dw.M_R_r3, dw.K_R_r3, g.M_Z_dir_T, dw.K_Z_dir_T,
        dw.M_V_dir, ds.tmp_d1, ds.du_cur, ds.work_V)
    neg_eta = -eta_R
    @inbounds for idx in eachindex(r_varpi, ds.tmp_d2)
        r_varpi[idx] += neg_eta * ds.tmp_d2[idx]
    end

    LinearAlgebra.mul!(ds.tmp_qR_d, fs_d.X0T, ds.u_cur)
    LinearAlgebra.mul!(ds.u_q, ds.tmp_qR_d, fs_d.Y0)
    LinearAlgebra.mul!(ds.tmp_qR_f, fs_f.X0T, T_hat)
    LinearAlgebra.mul!(ds.T_q, ds.tmp_qR_f, fs_f.Y0)

    u_q = ds.u_q
    T_q = ds.T_q
    q_heat = ds.q_heat
    W_w = fs_f.W_weighted
    nanR = convert(R, NaN)
    @inbounds for idx in eachindex(q_heat, u_q, T_q, W_w)
        Tv = T_q[idx]
        if Tv > zero(R)
            uv = u_q[idx]
            c_wt = eta_R * convert(R, W_w[idx])
            q_heat[idx] = (c_wt * uv) * (uv / Tv)
        else
            q_heat[idx] = nanR
        end
    end
    _add_free_load_mu!(r_stilde, q_heat, ds.tmp_qR_f, ds.r_st_buf, fs_f)
    return nothing
end

@noinline function _clebsch_add_jorek_jvp!(
        Jv_stilde::Matrix{R},
        Jv_varpi::Matrix{R},
        g::_ClebschGeom{T},
        diss::JorekViscosity{T},
        dw::_JorekViscosityWorkspace{T},
        phi_eval::AbstractMatrix,
        T_hat::AbstractMatrix,
        dphi_in::AbstractMatrix,
        dT_hat::AbstractMatrix,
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
    _mt_apply_A1_power!(ds.u_cur, phi_eval, k, dw, g.M_Z_dir_T, ds)
    _mt_apply_A1_power!(ds.du_cur, dphi_in, k, dw, g.M_Z_dir_T, ds)
    if phi_scale != one(R)
        @inbounds for idx in eachindex(ds.du_cur)
            ds.du_cur[idx] *= phi_scale
        end
    end
    _apply_mass!(ds.u_next, ds.tmp_d1, g.M_R_dir_mu, g.M_Z_dir_T, ds.du_cur)
    _mt_apply_A1T_power!(
        ds.tmp_d2, ds.u_next, k, dw.M_R_r3, dw.K_R_r3, g.M_Z_dir_T, dw.K_Z_dir_T,
        dw.M_V_dir, ds.tmp_d1, ds.du_next, ds.work_V)
    neg_eta = -eta_R
    @inbounds for idx in eachindex(Jv_varpi, ds.tmp_d2)
        Jv_varpi[idx] += neg_eta * ds.tmp_d2[idx]
    end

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
                c_wt = eta_R * convert(R, W_w[idx])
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

@noinline function _clebsch_add_newtonian_res!(
        r_stilde::Matrix{R},
        r_varpi::Matrix{R},
        g::_ClebschGeom{T},
        diss::NewtonianViscosity{T},
        dw::_NewtonianViscosityWorkspace{T},
        phi_eval::AbstractMatrix,
        T_hat::AbstractMatrix,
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
        wV = convert(R, RW_u[i, j])
        eRR, eZZ, ephi, eRZ = _cylindrical_strain_pt(
            pR[i, j], pZ[i, j], pRR[i, j], pRZ[i, j], pZZ[i, j], r)
        trE = eRR + eZZ + ephi
        c_iso = c_iso_coeff * trE
        tRR = two_eta * eRR + c_iso
        tZZ = two_eta * eZZ + c_iso
        tphi = two_eta * ephi + c_iso
        tRZ = two_eta * eRZ

        q_R[i, j] = wV * tRZ
        q_Z[i, j] = -wV * (tRR + tphi)
        q_RR[i, j] = (wV * r) * tRZ
        q_RZ[i, j] = -(wV * r) * (tRR - tZZ)
        q_ZZ[i, j] = -(wV * r) * tRZ

        Tv = T_q[i, j]
        if Tv > zero(R)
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

@noinline function _clebsch_add_newtonian_jvp!(
        Jv_stilde::Matrix{R},
        Jv_varpi::Matrix{R},
        g::_ClebschGeom{T},
        diss::NewtonianViscosity{T},
        dw::_NewtonianViscosityWorkspace{T},
        phi_eval::AbstractMatrix,
        T_hat::AbstractMatrix,
        dphi_in::AbstractMatrix,
        dT_hat::AbstractMatrix,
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
        wV = convert(R, RW_u[i, j])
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

function _clebsch_onsager_PB_shift!(
        out_B::Matrix{R},
        phi_eval::AbstractMatrix,
        Hm_A_hat::AbstractMatrix,
        g::_ClebschGeom{T},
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

function _clebsch_onsager_apply_S_local!(
        out::Matrix{R},
        g::_ClebschGeom{T},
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

@noinline function _clebsch_add_onsager_res!(
        r_m::Matrix{R},
        r_stilde::Matrix{R},
        r_varpi::Matrix{R},
        g::_ClebschGeom{T},
        diss::OnsagerDiffusion{T},
        dw::_OnsagerDiffusionWorkspace{T},
        m_eval::AbstractMatrix,
        phi_eval::AbstractMatrix,
        Hm_A_hat::AbstractMatrix,
        T_hat::AbstractMatrix,
        ::Type{R}
) where {T, R}
    fs_f = g.fs_m
    nR_f, nZ_f = size(r_m)
    nR_d, nZ_d = size(r_varpi)
    Q_R, Q_Z = size(g.RW_u)
    ds = _get_onsager_scratch(dw, R, nR_f, nZ_f, nR_d, nZ_d, Q_R, Q_Z, g.M_free_mu)

    is_type_b = diss.coupling === :type_b
    is_fickian = diss.cross_coupling === :fickian
    Hm_use = is_type_b ?
             _clebsch_onsager_PB_shift!(ds.Hm_hat_B, phi_eval, Hm_A_hat, g, ds, R) :
             Hm_A_hat

    LinearAlgebra.mul!(ds.tmp_qR_f, fs_f.X0T, m_eval)
    LinearAlgebra.mul!(ds.m_q, ds.tmp_qR_f, fs_f.Y0)
    _eval_free_val_grad!(ds.Hm_q, ds.Hm_R, ds.Hm_Z, ds.tmp_qR_f, fs_f, Hm_use)
    _eval_free_val_grad!(ds.T_q, ds.T_R, ds.T_Z, ds.tmp_qR_f, fs_f, T_hat)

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
        if !(mv > zero(R) && Tv > zero(R))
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
        alpha = Hv / Tv
        XmR = -(HR - alpha * TR) / Tv
        XmZ = -(HZ - alpha * TZ) / Tv
        XqR_s = -TR / Tv
        XqZ_s = -TZ / Tv
        Lmm, Lmq_s, Lqq_s = _onsager_scaled_mobility_pt(D_R, kap_R, nv, inv_gm1, is_fickian)
        JmR = Lmm * XmR + Lmq_s * XqR_s
        JmZ = Lmm * XmZ + Lmq_s * XqZ_s
        JqR_s = Lmq_s * XmR + Lqq_s * XqR_s
        JqZ_s = Lmq_s * XmZ + Lqq_s * XqZ_s
        wV = convert(R, RW_u[i, j])
        qm_R[i, j] = wV * JmR
        qm_Z[i, j] = wV * JmZ
        qm_0[i, j] = zero(R)
        qs_R[i, j] = wV * (-alpha * JmR + JqR_s)
        qs_Z[i, j] = wV * (-alpha * JmZ + JqZ_s)
        qs_0[i, j] = wV * (XmR * JmR + XmZ * JmZ + XqR_s * JqR_s + XqZ_s * JqZ_s)
    end

    _onsager_assemble_free!(ds.r_m_buf, qm_R, qm_Z, qm_0, ds.tmp_qR_f, fs_f)
    _onsager_assemble_free!(ds.r_st_buf, qs_R, qs_Z, qs_0, ds.tmp_qR_f, fs_f)
    @inbounds for idx in eachindex(r_m, ds.r_m_buf)
        r_m[idx] += ds.r_m_buf[idx]
    end
    @inbounds for idx in eachindex(r_stilde, ds.r_st_buf)
        r_stilde[idx] += ds.r_st_buf[idx]
    end
    if is_type_b
        SimpleSplines.mass_solve!(ds.mdot, g.M_free_mu, ds.r_m_buf, ds.work_free)
        _clebsch_onsager_apply_S_local!(
            ds.r_vp_buf, g, ds.mdot, ds.phi_R, ds.phi_Z, ds; add = false)
        @inbounds for idx in eachindex(r_varpi, ds.r_vp_buf)
            r_varpi[idx] += ds.r_vp_buf[idx]
        end
    end
    return nothing
end

@noinline function _clebsch_add_onsager_jvp!(
        Jv_m::Matrix{R},
        Jv_stilde::Matrix{R},
        Jv_varpi::Matrix{R},
        g::_ClebschGeom{T},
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

    Hm_use, dHm_use = if is_type_b
        _clebsch_onsager_PB_shift!(ds.Hm_hat_B, phi_eval, Hm_A_hat, g, ds, R)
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
        Jv_m[idx] += ds.dr_m_buf[idx]
    end
    @inbounds for idx in eachindex(Jv_stilde, ds.r_st_buf)
        Jv_stilde[idx] += ds.r_st_buf[idx]
    end
    if is_type_b
        _onsager_assemble_free!(ds.r_m_buf, qm_R, qm_Z, qm_0, ds.tmp_qR_f, fs_f)
        SimpleSplines.mass_solve!(ds.mdot, g.M_free_mu, ds.r_m_buf, ds.work_free)
        SimpleSplines.mass_solve!(ds.dmdot, g.M_free_mu, ds.dr_m_buf, ds.work_free)
        _clebsch_onsager_apply_S_local!(
            ds.r_vp_buf, g, ds.dmdot, ds.phi_R, ds.phi_Z, ds; add = false)
        _clebsch_onsager_apply_S_local!(
            ds.r_vp_buf, g, ds.mdot, ds.dphi_R, ds.dphi_Z, ds; add = true)
        @inbounds for idx in eachindex(Jv_varpi, ds.r_vp_buf)
            Jv_varpi[idx] += ds.r_vp_buf[idx]
        end
    end
    return nothing
end

# Dispatch over concrete dissipation types and tuples (zero-allocation tuple recursion)
function _clebsch_eval_diss_res!(
        rm, rst, rvp, g::_ClebschGeom, ::Nothing, ::Nothing,
        m_eval, phi_eval, Hm_hat, T_hat, ::Type{R}
) where {R}
    return nothing
end
function _clebsch_eval_diss_res!(
        rm, rst, rvp, g::_ClebschGeom, d::JorekViscosity, dw,
        m_eval, phi_eval, Hm_hat, T_hat, ::Type{R}
) where {R}
    return _clebsch_add_jorek_res!(rst, rvp, g, d, dw, phi_eval, T_hat, R)
end
function _clebsch_eval_diss_res!(
        rm, rst, rvp, g::_ClebschGeom, d::NewtonianViscosity, dw,
        m_eval, phi_eval, Hm_hat, T_hat, ::Type{R}
) where {R}
    return _clebsch_add_newtonian_res!(rst, rvp, g, d, dw, phi_eval, T_hat, R)
end
function _clebsch_eval_diss_res!(
        rm, rst, rvp, g::_ClebschGeom, d::OnsagerDiffusion, dw,
        m_eval, phi_eval, Hm_hat, T_hat, ::Type{R}
) where {R}
    return _clebsch_add_onsager_res!(
        rm, rst, rvp, g, d, dw, m_eval, phi_eval, Hm_hat, T_hat, R)
end
function _clebsch_eval_diss_res_tuple!(
        ::Tuple{}, ::Tuple{}, rm, rst, rvp, g::_ClebschGeom,
        m_eval, phi_eval, Hm_hat, T_hat, ::Type{R}
) where {R}
    return nothing
end
function _clebsch_eval_diss_res_tuple!(
        ops::Tuple, works::Tuple, rm, rst, rvp, g::_ClebschGeom,
        m_eval, phi_eval, Hm_hat, T_hat, ::Type{R}
) where {R}
    _clebsch_eval_diss_res!(
        rm, rst, rvp, g, first(ops), first(works),
        m_eval, phi_eval, Hm_hat, T_hat, R)
    return _clebsch_eval_diss_res_tuple!(
        Base.tail(ops), Base.tail(works), rm, rst, rvp, g,
        m_eval, phi_eval, Hm_hat, T_hat, R)
end
function _clebsch_eval_diss_res!(
        rm, rst, rvp, g::_ClebschGeom, c::CompositeDissipation, works::Tuple,
        m_eval, phi_eval, Hm_hat, T_hat, ::Type{R}
) where {R}
    return _clebsch_eval_diss_res_tuple!(
        c.operators, works, rm, rst, rvp, g, m_eval, phi_eval, Hm_hat, T_hat, R)
end

function _clebsch_eval_diss_jvp!(
        drm, drst, drvp, g::_ClebschGeom, ::Nothing, ::Nothing,
        m_eval, phi_eval, Hm_hat, T_hat,
        dm_in, dphi_in, dHm_hat, dT_hat, m_scale, phi_scale, ::Type{R}
) where {R}
    return nothing
end
function _clebsch_eval_diss_jvp!(
        drm, drst, drvp, g::_ClebschGeom, d::JorekViscosity, dw,
        m_eval, phi_eval, Hm_hat, T_hat,
        dm_in, dphi_in, dHm_hat, dT_hat, m_scale, phi_scale, ::Type{R}
) where {R}
    return _clebsch_add_jorek_jvp!(
        drst, drvp, g, d, dw, phi_eval, T_hat, dphi_in, dT_hat, phi_scale, R)
end
function _clebsch_eval_diss_jvp!(
        drm, drst, drvp, g::_ClebschGeom, d::NewtonianViscosity, dw,
        m_eval, phi_eval, Hm_hat, T_hat,
        dm_in, dphi_in, dHm_hat, dT_hat, m_scale, phi_scale, ::Type{R}
) where {R}
    return _clebsch_add_newtonian_jvp!(
        drst, drvp, g, d, dw, phi_eval, T_hat, dphi_in, dT_hat, phi_scale, R)
end
function _clebsch_eval_diss_jvp!(
        drm, drst, drvp, g::_ClebschGeom, d::OnsagerDiffusion, dw,
        m_eval, phi_eval, Hm_hat, T_hat,
        dm_in, dphi_in, dHm_hat, dT_hat, m_scale, phi_scale, ::Type{R}
) where {R}
    return _clebsch_add_onsager_jvp!(
        drm, drst, drvp, g, d, dw, m_eval, phi_eval, Hm_hat, T_hat,
        dm_in, dphi_in, dHm_hat, dT_hat, m_scale, phi_scale, R)
end
function _clebsch_eval_diss_jvp_tuple!(
        ::Tuple{}, ::Tuple{}, drm, drst, drvp, g::_ClebschGeom,
        m_eval, phi_eval, Hm_hat, T_hat,
        dm_in, dphi_in, dHm_hat, dT_hat, m_scale, phi_scale, ::Type{R}
) where {R}
    return nothing
end
function _clebsch_eval_diss_jvp_tuple!(
        ops::Tuple, works::Tuple, drm, drst, drvp, g::_ClebschGeom,
        m_eval, phi_eval, Hm_hat, T_hat,
        dm_in, dphi_in, dHm_hat, dT_hat, m_scale, phi_scale, ::Type{R}
) where {R}
    _clebsch_eval_diss_jvp!(
        drm, drst, drvp, g, first(ops), first(works),
        m_eval, phi_eval, Hm_hat, T_hat,
        dm_in, dphi_in, dHm_hat, dT_hat, m_scale, phi_scale, R)
    return _clebsch_eval_diss_jvp_tuple!(
        Base.tail(ops), Base.tail(works), drm, drst, drvp, g,
        m_eval, phi_eval, Hm_hat, T_hat,
        dm_in, dphi_in, dHm_hat, dT_hat, m_scale, phi_scale, R)
end
function _clebsch_eval_diss_jvp!(
        drm, drst, drvp, g::_ClebschGeom, c::CompositeDissipation, works::Tuple,
        m_eval, phi_eval, Hm_hat, T_hat,
        dm_in, dphi_in, dHm_hat, dT_hat, m_scale, phi_scale, ::Type{R}
) where {R}
    return _clebsch_eval_diss_jvp_tuple!(
        c.operators, works, drm, drst, drvp, g,
        m_eval, phi_eval, Hm_hat, T_hat,
        dm_in, dphi_in, dHm_hat, dT_hat, m_scale, phi_scale, R)
end

@inline function _eval_free_grad!(
        fR::Matrix{R}, fZ::Matrix{R}, tmp_qR::Matrix{R},
        fs_f::Union{FieldSpace{T}, _ClebschOps{T}}, mat::AbstractMatrix
) where {T, R}
    LinearAlgebra.mul!(tmp_qR, fs_f.X1T, mat)
    LinearAlgebra.mul!(fR, tmp_qR, fs_f.Y0)
    LinearAlgebra.mul!(tmp_qR, fs_f.X0T, mat)
    LinearAlgebra.mul!(fZ, tmp_qR, fs_f.Y1)
    return nothing
end

# Solve for effective dissipative rate (mdot_hat or sdot_hat) consistent with wall pinning:
# when boundary DOFs are pinned (dm/dt|_wall = 0 or dstilde/dt|_wall = 0), solve only on the
# interior Dirichlet block M_dir_mu and zero boundary tendencies so G_diss matches the actual
# pinned evolution.
@inline function _clebsch_solve_diss_rate!(
        out_hat::Matrix{R},
        rhs_free::Matrix{R},
        M_free_mu::SimpleSplines.KroneckerMass{T, 2},
        M_dir_mu::SimpleSplines.KroneckerMass{T, 2},
        work_free,
        work_dir,
        tmp_d::Matrix{R},
        tmp_d2::Matrix{R},
        pin_wall::Bool
) where {T, R}
    if pin_wall
        nR_f, nZ_f = size(out_hat)
        nR_d = nR_f - 2
        nZ_d = nZ_f - 2
        @inbounds for j in 1:nZ_d, i in 1:nR_d

            tmp_d[i, j] = rhs_free[i + 1, j + 1]
        end
        SimpleSplines.mass_solve!(tmp_d2, M_dir_mu, tmp_d, work_dir)
        fill!(out_hat, zero(R))
        @inbounds for j in 1:nZ_d, i in 1:nR_d

            out_hat[i + 1, j + 1] = tmp_d2[i, j]
        end
    else
        SimpleSplines.mass_solve!(out_hat, M_free_mu, rhs_free, work_free)
    end
    return out_hat
end

@noinline function _lift_aug_clebsch_dissipation_res!(
        r_m::AbstractMatrix,
        r_st::AbstractMatrix,
        r_pia::AbstractMatrix,
        r_pib::AbstractMatrix,
        g::_ClebschGeom{T},
        M_dir_mu::SimpleSplines.KroneckerMass{T, 2},
        kr::_ClebschKRData{T},
        a_eval::AbstractMatrix,
        b_eval::AbstractMatrix,
        al_eval::AbstractMatrix,
        la_eval::AbstractMatrix,
        cw::_MetriplecticClebschWorkspace{R},
        scale::R,
        pin_m::Bool,
        pin_st::Bool,
        ::Type{R}
) where {T, R}
    w = cw.base
    fs_f = g.fs_m
    fs_d = g.fs_dir

    @inbounds for idx in eachindex(r_m, cw.rm_diss)
        r_m[idx] += scale * cw.rm_diss[idx]
    end
    @inbounds for idx in eachindex(r_st, cw.rst_diss)
        r_st[idx] += scale * cw.rst_diss[idx]
    end

    _clebsch_solve_diss_rate!(
        cw.mdot_hat, cw.rm_diss, g.M_free_mu, M_dir_mu,
        cw.work_free, cw.work_dir, w.tmp_d, w.tmp_d2, pin_m)
    _clebsch_solve_diss_rate!(
        cw.sdot_hat, cw.rst_diss, g.M_free_mu, M_dir_mu,
        cw.work_free, cw.work_dir, w.tmp_d, w.tmp_d2, pin_st)
    _clebsch_solve_KR!(cw.chi_hat, kr, cw.rvp_diss, cw.kr_tmp, cw.kr_hat)

    LinearAlgebra.mul!(w.tmp_qR_f, fs_f.X0T, cw.mdot_hat)
    LinearAlgebra.mul!(cw.mdot_q, w.tmp_qR_f, fs_f.Y0)
    LinearAlgebra.mul!(w.tmp_qR_f, fs_f.X0T, cw.sdot_hat)
    LinearAlgebra.mul!(cw.sdot_q, w.tmp_qR_f, fs_f.Y0)

    LinearAlgebra.mul!(w.tmp_qR_d, fs_d.X1T, cw.chi_hat)
    LinearAlgebra.mul!(cw.chi_R, w.tmp_qR_d, fs_d.Y0)
    LinearAlgebra.mul!(w.tmp_qR_d, fs_d.X0T, cw.chi_hat)
    LinearAlgebra.mul!(cw.chi_Z, w.tmp_qR_d, fs_d.Y1)

    _eval_free_grad!(cw.a_R, cw.a_Z, w.tmp_qR_f, fs_f, a_eval)
    _eval_free_grad!(cw.b_R, cw.b_Z, w.tmp_qR_f, fs_f, b_eval)
    _eval_free_grad!(cw.al_R, cw.al_Z, w.tmp_qR_f, fs_f, al_eval)
    _eval_free_grad!(cw.la_R, cw.la_Z, w.tmp_qR_f, fs_f, la_eval)

    R_q = g.R_q
    W_w = fs_f.W_weighted
    mdot_q = cw.mdot_q
    sdot_q = cw.sdot_q
    chi_R = cw.chi_R
    chi_Z = cw.chi_Z
    a_R = cw.a_R
    a_Z = cw.a_Z
    b_R = cw.b_R
    b_Z = cw.b_Z
    al_R = cw.al_R
    al_Z = cw.al_Z
    la_R = cw.la_R
    la_Z = cw.la_Z
    q_pia = cw.q_pia
    q_pib = cw.q_pib
    Q_R, Q_Z = size(q_pia)

    @inbounds for j in 1:Q_Z, i in 1:Q_R

        r = convert(R, R_q[i])
        f_visc_R = r * chi_Z[i, j]
        f_visc_Z = -r * chi_R[i, j]
        G_R = f_visc_R - mdot_q[i, j] * al_R[i, j] - sdot_q[i, j] * la_R[i, j]
        G_Z = f_visc_Z - mdot_q[i, j] * al_Z[i, j] - sdot_q[i, j] * la_Z[i, j]
        Xb_R = r * b_Z[i, j]
        Xb_Z = -r * b_R[i, j]
        Xa_R = r * a_Z[i, j]
        Xa_Z = -r * a_R[i, j]
        w_ij = scale * convert(R, W_w[i, j])
        q_pia[i, j] = -w_ij * (Xb_R * G_R + Xb_Z * G_Z)
        q_pib[i, j] = w_ij * (Xa_R * G_R + Xa_Z * G_Z)
    end

    _add_free_load_mu!(r_pia, q_pia, w.tmp_qR_f, cw.r_pia_buf, fs_f)
    _add_free_load_mu!(r_pib, q_pib, w.tmp_qR_f, cw.r_pib_buf, fs_f)
    return nothing
end

# Lift reduced dissipative rates (rm_diss, rst_diss, rvp_diss) onto augmented Clebsch
# residuals (r_m, r_stilde, r_pia, r_pib) with scalar multiplier `scale` (+1 in residual!,
# -dt in dg_residual!) using the gauge-compensated force
#   G_diss = R^2 f_visc - mdot_diss * grad(alpha) - sdot_diss * grad(lambda).
function _add_aug_clebsch_dissipation_res!(
        r_m::AbstractMatrix,
        r_st::AbstractMatrix,
        r_pia::AbstractMatrix,
        r_pib::AbstractMatrix,
        model::MetriplecticMHDAugmentedClebsch{T},
        m_eval::AbstractMatrix,
        phi_eval::AbstractMatrix,
        a_eval::AbstractMatrix,
        b_eval::AbstractMatrix,
        al_eval::AbstractMatrix,
        la_eval::AbstractMatrix,
        Hm_hat::AbstractMatrix,
        T_hat::AbstractMatrix,
        cw::_MetriplecticClebschWorkspace{R},
        scale::R,
        ::Type{R}
) where {T, R}
    model.dissipation === nothing && return nothing
    fill!(cw.rm_diss, zero(R))
    fill!(cw.rst_diss, zero(R))
    fill!(cw.rvp_diss, zero(R))
    _clebsch_eval_diss_res!(
        cw.rm_diss, cw.rst_diss, cw.rvp_diss, model.geom, model.dissipation, model.diss_work,
        m_eval, phi_eval, Hm_hat, T_hat, R)
    return _lift_aug_clebsch_dissipation_res!(
        r_m, r_st, r_pia, r_pib, model.geom, model.M_dir_mu, model.kr_data,
        a_eval, b_eval, al_eval, la_eval, cw, scale,
        _metriplectic_pin_wall_m(model), _metriplectic_pin_wall_stilde(model), R)
end

@noinline function _lift_aug_clebsch_dissipation_jvp!(
        Jv_m::AbstractMatrix,
        Jv_st::AbstractMatrix,
        Jv_pia::AbstractMatrix,
        Jv_pib::AbstractMatrix,
        g::_ClebschGeom{T},
        M_dir_mu::SimpleSplines.KroneckerMass{T, 2},
        kr::_ClebschKRData{T},
        a_eval::AbstractMatrix,
        b_eval::AbstractMatrix,
        al_eval::AbstractMatrix,
        la_eval::AbstractMatrix,
        da_in::AbstractMatrix,
        db_in::AbstractMatrix,
        dal_in::AbstractMatrix,
        dla_in::AbstractMatrix,
        cw::_MetriplecticClebschWorkspace{R},
        scale::R,
        mid_scale::R,
        pin_m::Bool,
        pin_st::Bool,
        ::Type{R}
) where {T, R}
    w = cw.base
    fs_f = g.fs_m
    fs_d = g.fs_dir

    @inbounds for idx in eachindex(Jv_m, cw.drm_diss)
        Jv_m[idx] += scale * cw.drm_diss[idx]
    end
    @inbounds for idx in eachindex(Jv_st, cw.drst_diss)
        Jv_st[idx] += scale * cw.drst_diss[idx]
    end

    _clebsch_solve_diss_rate!(
        cw.mdot_hat, cw.rm_diss, g.M_free_mu, M_dir_mu,
        cw.work_free, cw.work_dir, w.tmp_d, w.tmp_d2, pin_m)
    _clebsch_solve_diss_rate!(
        cw.sdot_hat, cw.rst_diss, g.M_free_mu, M_dir_mu,
        cw.work_free, cw.work_dir, w.tmp_d, w.tmp_d2, pin_st)
    _clebsch_solve_diss_rate!(
        cw.dmdot_hat, cw.drm_diss, g.M_free_mu, M_dir_mu,
        cw.work_free, cw.work_dir, w.tmp_d, w.tmp_d2, pin_m)
    _clebsch_solve_diss_rate!(
        cw.dsdot_hat, cw.drst_diss, g.M_free_mu, M_dir_mu,
        cw.work_free, cw.work_dir, w.tmp_d, w.tmp_d2, pin_st)
    _clebsch_solve_KR!(cw.chi_hat, kr, cw.rvp_diss, cw.kr_tmp, cw.kr_hat)
    _clebsch_solve_KR!(cw.dchi_hat, kr, cw.drvp_diss, cw.kr_tmp, cw.kr_hat)

    LinearAlgebra.mul!(w.tmp_qR_f, fs_f.X0T, cw.mdot_hat)
    LinearAlgebra.mul!(cw.mdot_q, w.tmp_qR_f, fs_f.Y0)
    LinearAlgebra.mul!(w.tmp_qR_f, fs_f.X0T, cw.sdot_hat)
    LinearAlgebra.mul!(cw.sdot_q, w.tmp_qR_f, fs_f.Y0)
    LinearAlgebra.mul!(w.tmp_qR_f, fs_f.X0T, cw.dmdot_hat)
    LinearAlgebra.mul!(cw.dmdot_q, w.tmp_qR_f, fs_f.Y0)
    LinearAlgebra.mul!(w.tmp_qR_f, fs_f.X0T, cw.dsdot_hat)
    LinearAlgebra.mul!(cw.dsdot_q, w.tmp_qR_f, fs_f.Y0)

    LinearAlgebra.mul!(w.tmp_qR_d, fs_d.X1T, cw.chi_hat)
    LinearAlgebra.mul!(cw.chi_R, w.tmp_qR_d, fs_d.Y0)
    LinearAlgebra.mul!(w.tmp_qR_d, fs_d.X0T, cw.chi_hat)
    LinearAlgebra.mul!(cw.chi_Z, w.tmp_qR_d, fs_d.Y1)
    LinearAlgebra.mul!(w.tmp_qR_d, fs_d.X1T, cw.dchi_hat)
    LinearAlgebra.mul!(cw.dchi_R, w.tmp_qR_d, fs_d.Y0)
    LinearAlgebra.mul!(w.tmp_qR_d, fs_d.X0T, cw.dchi_hat)
    LinearAlgebra.mul!(cw.dchi_Z, w.tmp_qR_d, fs_d.Y1)

    _eval_free_grad!(cw.a_R, cw.a_Z, w.tmp_qR_f, fs_f, a_eval)
    _eval_free_grad!(cw.b_R, cw.b_Z, w.tmp_qR_f, fs_f, b_eval)
    _eval_free_grad!(cw.al_R, cw.al_Z, w.tmp_qR_f, fs_f, al_eval)
    _eval_free_grad!(cw.la_R, cw.la_Z, w.tmp_qR_f, fs_f, la_eval)
    _eval_free_grad!(cw.da_R, cw.da_Z, w.tmp_qR_f, fs_f, da_in)
    _eval_free_grad!(cw.db_R, cw.db_Z, w.tmp_qR_f, fs_f, db_in)
    _eval_free_grad!(cw.dal_R, cw.dal_Z, w.tmp_qR_f, fs_f, dal_in)
    _eval_free_grad!(cw.dla_R, cw.dla_Z, w.tmp_qR_f, fs_f, dla_in)

    R_q = g.R_q
    W_w = fs_f.W_weighted
    mdot_q = cw.mdot_q
    sdot_q = cw.sdot_q
    dmdot_q = cw.dmdot_q
    dsdot_q = cw.dsdot_q
    chi_R = cw.chi_R
    chi_Z = cw.chi_Z
    dchi_R = cw.dchi_R
    dchi_Z = cw.dchi_Z
    a_R = cw.a_R
    a_Z = cw.a_Z
    b_R = cw.b_R
    b_Z = cw.b_Z
    al_R = cw.al_R
    al_Z = cw.al_Z
    la_R = cw.la_R
    la_Z = cw.la_Z
    da_R = cw.da_R
    da_Z = cw.da_Z
    db_R = cw.db_R
    db_Z = cw.db_Z
    dal_R = cw.dal_R
    dal_Z = cw.dal_Z
    dla_R = cw.dla_R
    dla_Z = cw.dla_Z
    q_pia = cw.q_pia
    q_pib = cw.q_pib
    Q_R, Q_Z = size(q_pia)

    @inbounds for j in 1:Q_Z, i in 1:Q_R

        r = convert(R, R_q[i])
        mdv = mdot_q[i, j]
        sdv = sdot_q[i, j]
        dmdv = dmdot_q[i, j]
        dsdv = dsdot_q[i, j]

        G_R = r * chi_Z[i, j] - mdv * al_R[i, j] - sdv * la_R[i, j]
        G_Z = -r * chi_R[i, j] - mdv * al_Z[i, j] - sdv * la_Z[i, j]
        dG_R = r * dchi_Z[i, j] - dmdv * al_R[i, j] - mdv * (mid_scale * dal_R[i, j]) -
               dsdv * la_R[i, j] - sdv * (mid_scale * dla_R[i, j])
        dG_Z = -r * dchi_R[i, j] - dmdv * al_Z[i, j] - mdv * (mid_scale * dal_Z[i, j]) -
               dsdv * la_Z[i, j] - sdv * (mid_scale * dla_Z[i, j])

        Xb_R = r * b_Z[i, j]
        Xb_Z = -r * b_R[i, j]
        Xa_R = r * a_Z[i, j]
        Xa_Z = -r * a_R[i, j]
        dXb_R = r * (mid_scale * db_Z[i, j])
        dXb_Z = -r * (mid_scale * db_R[i, j])
        dXa_R = r * (mid_scale * da_Z[i, j])
        dXa_Z = -r * (mid_scale * da_R[i, j])

        w_ij = scale * convert(R, W_w[i, j])
        q_pia[i, j] = -w_ij * (dXb_R * G_R + Xb_R * dG_R + dXb_Z * G_Z + Xb_Z * dG_Z)
        q_pib[i, j] = w_ij * (dXa_R * G_R + Xa_R * dG_R + dXa_Z * G_Z + Xa_Z * dG_Z)
    end

    _add_free_load_mu!(Jv_pia, q_pia, w.tmp_qR_f, cw.r_pia_buf, fs_f)
    _add_free_load_mu!(Jv_pib, q_pib, w.tmp_qR_f, cw.r_pib_buf, fs_f)
    return nothing
end

function _add_aug_clebsch_dissipation_jvp!(
        Jv_m::AbstractMatrix,
        Jv_st::AbstractMatrix,
        Jv_pia::AbstractMatrix,
        Jv_pib::AbstractMatrix,
        model::MetriplecticMHDAugmentedClebsch{T},
        m_eval::AbstractMatrix,
        phi_eval::AbstractMatrix,
        a_eval::AbstractMatrix,
        b_eval::AbstractMatrix,
        al_eval::AbstractMatrix,
        la_eval::AbstractMatrix,
        Hm_hat::AbstractMatrix,
        T_hat::AbstractMatrix,
        dm_in::AbstractMatrix,
        dphi_in::AbstractMatrix,
        da_in::AbstractMatrix,
        db_in::AbstractMatrix,
        dal_in::AbstractMatrix,
        dla_in::AbstractMatrix,
        dHm_hat::AbstractMatrix,
        dT_hat::AbstractMatrix,
        cw::_MetriplecticClebschWorkspace{R},
        scale::R,
        mid_scale::R,
        ::Type{R}
) where {T, R}
    model.dissipation === nothing && return nothing
    fill!(cw.rm_diss, zero(R))
    fill!(cw.rst_diss, zero(R))
    fill!(cw.rvp_diss, zero(R))
    _clebsch_eval_diss_res!(
        cw.rm_diss, cw.rst_diss, cw.rvp_diss, model.geom, model.dissipation, model.diss_work,
        m_eval, phi_eval, Hm_hat, T_hat, R)

    fill!(cw.drm_diss, zero(R))
    fill!(cw.drst_diss, zero(R))
    fill!(cw.drvp_diss, zero(R))
    _clebsch_eval_diss_jvp!(
        cw.drm_diss, cw.drst_diss, cw.drvp_diss, model.geom, model.dissipation, model.diss_work,
        m_eval, phi_eval, Hm_hat, T_hat,
        dm_in, dphi_in, dHm_hat, dT_hat, mid_scale, mid_scale, R)

    return _lift_aug_clebsch_dissipation_jvp!(
        Jv_m, Jv_st, Jv_pia, Jv_pib, model.geom, model.M_dir_mu, model.kr_data,
        a_eval, b_eval, al_eval, la_eval, da_in, db_in, dal_in, dla_in,
        cw, scale, mid_scale,
        _metriplectic_pin_wall_m(model), _metriplectic_pin_wall_stilde(model), R)
end

# ---------------------------------------------------------------------------
# Polynomial singularity-free Clebsch lift and lifted metric bracket
# ---------------------------------------------------------------------------

# Pointwise polynomial lift (w_F, Fhat_m, Fhat_stilde) of any functional derivative tuple
# F_derivs = (; F_m, F_st, F_pia, F_pib) on quadrature nodes.
function _clebsch_lift(
        model::MetriplecticMHDAugmentedClebsch{T}, u::AbstractVector, F_derivs
) where {T}
    lay = model.layout
    fs_f = model.space.dynamical.m
    a_c = field_view(u, lay, :a)
    b_c = field_view(u, lay, :b)
    al_c = field_view(u, lay, :alpha)
    la_c = field_view(u, lay, :lambda)

    a_R = fs_f.X1T * a_c * fs_f.Y0
    a_Z = fs_f.X0T * a_c * fs_f.Y1
    b_R = fs_f.X1T * b_c * fs_f.Y0
    b_Z = fs_f.X0T * b_c * fs_f.Y1
    al_R = fs_f.X1T * al_c * fs_f.Y0
    al_Z = fs_f.X0T * al_c * fs_f.Y1
    la_R = fs_f.X1T * la_c * fs_f.Y0
    la_Z = fs_f.X0T * la_c * fs_f.Y1

    F_m = F_derivs.F_m
    F_st = F_derivs.F_st
    F_pia = F_derivs.F_pia
    F_pib = F_derivs.F_pib

    R_q = model.R_q
    Q_R, Q_Z = size(F_m)
    w_R = Matrix{T}(undef, Q_R, Q_Z)
    w_Z = Matrix{T}(undef, Q_R, Q_Z)
    Fhat_m = Matrix{T}(undef, Q_R, Q_Z)
    Fhat_st = Matrix{T}(undef, Q_R, Q_Z)

    @inbounds for j in 1:Q_Z, i in 1:Q_R

        r = R_q[i]
        Xb_R = r * b_Z[i, j]
        Xb_Z = -r * b_R[i, j]
        Xa_R = r * a_Z[i, j]
        Xa_Z = -r * a_R[i, j]
        wR = -F_pia[i, j] * Xb_R + F_pib[i, j] * Xa_R
        wZ = -F_pia[i, j] * Xb_Z + F_pib[i, j] * Xa_Z
        w_R[i, j] = wR
        w_Z[i, j] = wZ
        Fhat_m[i, j] = F_m[i, j] - (wR * al_R[i, j] + wZ * al_Z[i, j])
        Fhat_st[i, j] = F_st[i, j] - (wR * la_R[i, j] + wZ * la_Z[i, j])
    end
    return (; w_R, w_Z, Fhat_m, Fhat_st)
end

# Exact pullback functional derivatives of Htilde = H o J_aug on quadrature nodes:
#   Htilde_pia = {Phi, a}, Htilde_pib = {Phi, b},
#   Htilde_m = (mu_ch - k) + {alpha, Phi}, Htilde_stilde = T + {lambda, Phi}.
function _clebsch_hamiltonian_pullback_derivs(
        model::MetriplecticMHDAugmentedClebsch{T}, u::AbstractVector
) where {T}
    lay = model.layout
    fs_f = model.space.dynamical.m
    fs_d = model.space.algebraic.phi

    m_c = field_view(u, lay, :m)
    st_c = field_view(u, lay, :stilde)
    a_c = field_view(u, lay, :a)
    b_c = field_view(u, lay, :b)
    al_c = field_view(u, lay, :alpha)
    la_c = field_view(u, lay, :lambda)
    phi_c = field_view(u, lay, :phi)

    m_q = fs_f.X0T * m_c * fs_f.Y0
    st_q = fs_f.X0T * st_c * fs_f.Y0
    a_R = fs_f.X1T * a_c * fs_f.Y0
    a_Z = fs_f.X0T * a_c * fs_f.Y1
    b_R = fs_f.X1T * b_c * fs_f.Y0
    b_Z = fs_f.X0T * b_c * fs_f.Y1
    al_R = fs_f.X1T * al_c * fs_f.Y0
    al_Z = fs_f.X0T * al_c * fs_f.Y1
    la_R = fs_f.X1T * la_c * fs_f.Y0
    la_Z = fs_f.X0T * la_c * fs_f.Y1
    p_R = fs_d.X1T * phi_c * fs_d.Y0
    p_Z = fs_d.X0T * phi_c * fs_d.Y1

    R_q = model.R_q
    V_q = model.V_q
    gamma = model.gamma
    gm1 = gamma - one(T)
    log_gm1 = log(gm1)
    g_over_gm1 = gamma / gm1
    half = inv(convert(T, 2))
    Q_R, Q_Z = size(m_q)

    F_m = Matrix{T}(undef, Q_R, Q_Z)
    F_st = Matrix{T}(undef, Q_R, Q_Z)
    F_pia = Matrix{T}(undef, Q_R, Q_Z)
    F_pib = Matrix{T}(undef, Q_R, Q_Z)

    @inbounds for j in 1:Q_Z, i in 1:Q_R

        r = R_q[i]
        mv = m_q[i, j]
        stv = st_q[i, j]
        pr = p_R[i, j]
        pz = p_Z[i, j]
        s = stv / mv
        Tv = exp(log_gm1 + log(V_q[i]) + gm1 * (s + log(mv)))
        much = iszero(Tv) ? zero(T) : (g_over_gm1 - s) * Tv
        kv = half * (r * r) * (pr * pr + pz * pz)
        F_pia[i, j] = r * (pr * a_Z[i, j] - pz * a_R[i, j])
        F_pib[i, j] = r * (pr * b_Z[i, j] - pz * b_R[i, j])
        F_m[i, j] = (much - kv) + r * (al_R[i, j] * pz - al_Z[i, j] * pr)
        F_st[i, j] = Tv + r * (la_R[i, j] * pz - la_Z[i, j] * pr)
    end
    return (; F_m, F_st, F_pia, F_pib)
end

function _clebsch_project_and_grad(
        model::MetriplecticMHDAugmentedClebsch{T}, q_vals::Matrix{T}
) where {T}
    fs_f = model.space.dynamical.m
    c = Matrix{T}(undef, size(fs_f)...)
    SimpleSplines.mass_solve!(
        c, model.M_free_mu, fs_f.X0 * (q_vals .* fs_f.W_weighted) * fs_f.Y0T,
        model.work.work_free)
    fR = fs_f.X1T * c * fs_f.Y0
    fZ = fs_f.X0T * c * fs_f.Y1
    return fR, fZ
end

function _clebsch_metric_bracket_newtonian(
        eta_v::T, zb_v::T, model::MetriplecticMHDAugmentedClebsch{T},
        T_q::Matrix{T}, vR_q::Matrix{T}, vZ_q::Matrix{T}, lift_F, lift_G
) where {T}
    vR_R, vR_Z = _clebsch_project_and_grad(model, vR_q)
    vZ_R, vZ_Z = _clebsch_project_and_grad(model, vZ_q)
    wFR_R, wFR_Z = _clebsch_project_and_grad(model, lift_F.w_R)
    wFZ_R, wFZ_Z = _clebsch_project_and_grad(model, lift_F.w_Z)
    wGR_R, wGR_Z = _clebsch_project_and_grad(model, lift_G.w_R)
    wGZ_R, wGZ_Z = _clebsch_project_and_grad(model, lift_G.w_Z)

    R_q = model.R_q
    RW_u = model.RW_u
    half = inv(convert(T, 2))
    third = inv(convert(T, 3))
    two = convert(T, 2)
    two_eta = two * eta_v
    c_iso_c = zb_v - two_eta * third
    Q_R, Q_Z = size(T_q)

    acc = zero(T)
    @inbounds for j in 1:Q_Z, i in 1:Q_R

        inv_r = inv(R_q[i])
        Tv = T_q[i, j]
        wV = RW_u[i, j]
        cF = lift_F.Fhat_st[i, j] / Tv
        cG = lift_G.Fhat_st[i, j] / Tv

        evRR = vR_R[i, j]
        evZZ = vZ_Z[i, j]
        evph = vR_q[i, j] * inv_r
        evRZ = half * (vR_Z[i, j] + vZ_R[i, j])

        eFRR = wFR_R[i, j] - cF * evRR
        eFZZ = wFZ_Z[i, j] - cF * evZZ
        eFph = lift_F.w_R[i, j] * inv_r - cF * evph
        eFRZ = half * (wFR_Z[i, j] + wFZ_R[i, j]) - cF * evRZ

        eGRR = wGR_R[i, j] - cG * evRR
        eGZZ = wGZ_Z[i, j] - cG * evZZ
        eGph = lift_G.w_R[i, j] * inv_r - cG * evph
        eGRZ = half * (wGR_Z[i, j] + wGZ_R[i, j]) - cG * evRZ

        trG = eGRR + eGZZ + eGph
        isoG = c_iso_c * trG
        tGRR = two_eta * eGRR + isoG
        tGZZ = two_eta * eGZZ + isoG
        tGph = two_eta * eGph + isoG
        tGRZ = two_eta * eGRZ
        acc += wV * Tv * (eFRR * tGRR + eFZZ * tGZZ + eFph * tGph + two * eFRZ * tGRZ)
    end
    return convert(T, acc)
end

function _clebsch_lift_streamfunction(
        model::MetriplecticMHDAugmentedClebsch{T}, w_R::Matrix{T}, w_Z::Matrix{T}
) where {T}
    fs_d = model.space.algebraic.phi
    qR_d, qZ_d = SimpleSplines.quadratures(fs_d.quadrature)
    M_R_1 = Matrix{Float64}(SimpleSplines.weighted_matrix(qR_d, identity, 0, 0))
    K_R_1 = Matrix{Float64}(SimpleSplines.weighted_matrix(qR_d, identity, 1, 1))
    M_Z_1 = Matrix{Float64}(SimpleSplines.mass_matrix(qZ_d))
    K_Z_1 = Matrix{Float64}(SimpleSplines.weighted_matrix(qZ_d, z -> one(T), 1, 1))
    egR = LinearAlgebra.eigen(
        LinearAlgebra.Symmetric(K_R_1), LinearAlgebra.Symmetric(M_R_1))
    egZ = LinearAlgebra.eigen(
        LinearAlgebra.Symmetric(K_Z_1), LinearAlgebra.Symmetric(M_Z_1))

    W_u = fs_d.W_unweighted
    rhs = Matrix{Float64}(
        fs_d.X0 * (w_R .* W_u) * fs_d.Y1T .- fs_d.X1 * (w_Z .* W_u) * fs_d.Y0T)
    hat = transpose(egR.vectors) * rhs * egZ.vectors
    @inbounds for j in axes(hat, 2), i in axes(hat, 1)

        hat[i, j] /= (egR.values[i] + egZ.values[j])
    end
    return Matrix{T}(egR.vectors * hat * transpose(egZ.vectors))
end

function _clebsch_metric_bracket_jorek(
        d::JorekViscosity{T}, dw::_JorekViscosityWorkspace{T},
        model::MetriplecticMHDAugmentedClebsch{T}, phi_c::AbstractMatrix,
        T_q::Matrix{T}, lift_F, lift_G
) where {T}
    fs_d = model.space.algebraic.phi
    nR_f, nZ_f = size(model.space.dynamical.m)
    nR_d, nZ_d = size(fs_d)
    Q_R, Q_Z = size(T_q)
    ds = _get_jorek_scratch(dw, T, nR_f, nZ_f, nR_d, nZ_d, Q_R, Q_Z)

    psi_F = _clebsch_lift_streamfunction(model, lift_F.w_R, lift_F.w_Z)
    psi_G = _clebsch_lift_streamfunction(model, lift_G.w_R, lift_G.w_Z)
    k = d.order
    u_phi = Matrix{T}(undef, nR_d, nZ_d)
    u_F = Matrix{T}(undef, nR_d, nZ_d)
    u_G = Matrix{T}(undef, nR_d, nZ_d)
    _mt_apply_A1_power!(u_phi, phi_c, k, dw, model.M_Z_dir_T, ds)
    _mt_apply_A1_power!(u_F, psi_F, k, dw, model.M_Z_dir_T, ds)
    _mt_apply_A1_power!(u_G, psi_G, k, dw, model.M_Z_dir_T, ds)

    u_phi_q = fs_d.X0T * u_phi * fs_d.Y0
    u_F_q = fs_d.X0T * u_F * fs_d.Y0
    u_G_q = fs_d.X0T * u_G * fs_d.Y0
    W_w = model.space.dynamical.m.W_weighted
    eta_v = d.eta

    acc = zero(T)
    @inbounds for j in 1:Q_Z, i in 1:Q_R

        Tv = T_q[i, j]
        up = u_phi_q[i, j]
        jF = u_F_q[i, j] - (lift_F.Fhat_st[i, j] / Tv) * up
        jG = u_G_q[i, j] - (lift_G.Fhat_st[i, j] / Tv) * up
        acc += (eta_v * W_w[i, j]) * Tv * (jF * jG)
    end
    return convert(T, acc)
end

function _clebsch_metric_bracket_onsager(
        D_v::T, kap_v::T, is_type_b::Bool, is_fick::Bool,
        model::MetriplecticMHDAugmentedClebsch{T},
        m_q::Matrix{T}, T_q::Matrix{T}, Hm_A_q::Matrix{T},
        vR_q::Matrix{T}, vZ_q::Matrix{T}, lift_F, lift_G
) where {T}
    if is_type_b
        v2_q = vR_q .* vR_q .+ vZ_q .* vZ_q
        Hm_use = Hm_A_q .+ v2_q
        Fm_use = lift_F.Fhat_m .+ (lift_F.w_R .* vR_q .+ lift_F.w_Z .* vZ_q)
        Gm_use = lift_G.Fhat_m .+ (lift_G.w_R .* vR_q .+ lift_G.w_Z .* vZ_q)
    else
        Hm_use = Hm_A_q
        Fm_use = lift_F.Fhat_m
        Gm_use = lift_G.Fhat_m
    end

    AF_q = Fm_use .- (Hm_use ./ T_q) .* lift_F.Fhat_st
    BF_q = lift_F.Fhat_st ./ T_q
    AG_q = Gm_use .- (Hm_use ./ T_q) .* lift_G.Fhat_st
    BG_q = lift_G.Fhat_st ./ T_q
    AF_R, AF_Z = _clebsch_project_and_grad(model, AF_q)
    BF_R, BF_Z = _clebsch_project_and_grad(model, BF_q)
    AG_R, AG_Z = _clebsch_project_and_grad(model, AG_q)
    BG_R, BG_Z = _clebsch_project_and_grad(model, BG_q)

    RW_u = model.RW_u
    inv_R2_q = model.inv_R2_q
    inv_gm1 = inv(model.gamma - one(T))
    Q_R, Q_Z = size(T_q)

    acc = zero(T)
    @inbounds for j in 1:Q_Z, i in 1:Q_R

        Tv = T_q[i, j]
        nv = m_q[i, j] * inv_R2_q[i]
        Lmm, Lmq_s, Lqq_s = _onsager_scaled_mobility_pt(D_v, kap_v, nv, inv_gm1, is_fick)
        Lmq = Lmq_s * Tv
        Lqq = Lqq_s * (Tv * Tv)
        ons_pt = Lmm * (AF_R[i, j] * AG_R[i, j] + AF_Z[i, j] * AG_Z[i, j]) +
                 Lmq * (AF_R[i, j] * BG_R[i, j] + AF_Z[i, j] * BG_Z[i, j] +
                  BF_R[i, j] * AG_R[i, j] + BF_Z[i, j] * AG_Z[i, j]) +
                 Lqq * (BF_R[i, j] * BG_R[i, j] + BF_Z[i, j] * BG_Z[i, j])
        acc += RW_u[i, j] * ons_pt
    end
    return convert(T, acc)
end

function _clebsch_metric_bracket_op(
        d::NewtonianViscosity{T}, dw, model::MetriplecticMHDAugmentedClebsch{T},
        m_q::Matrix{T}, phi_c::AbstractMatrix, T_q::Matrix{T}, Hm_A_q::Matrix{T},
        vR_q::Matrix{T}, vZ_q::Matrix{T}, lift_F, lift_G
) where {T}
    return _clebsch_metric_bracket_newtonian(
        d.eta, d.zeta_b, model, T_q, vR_q, vZ_q, lift_F, lift_G)
end
function _clebsch_metric_bracket_op(
        d::JorekViscosity{T}, dw, model::MetriplecticMHDAugmentedClebsch{T},
        m_q::Matrix{T}, phi_c::AbstractMatrix, T_q::Matrix{T}, Hm_A_q::Matrix{T},
        vR_q::Matrix{T}, vZ_q::Matrix{T}, lift_F, lift_G
) where {T}
    return _clebsch_metric_bracket_jorek(d, dw, model, phi_c, T_q, lift_F, lift_G)
end
function _clebsch_metric_bracket_op(
        d::OnsagerDiffusion{T}, dw, model::MetriplecticMHDAugmentedClebsch{T},
        m_q::Matrix{T}, phi_c::AbstractMatrix, T_q::Matrix{T}, Hm_A_q::Matrix{T},
        vR_q::Matrix{T}, vZ_q::Matrix{T}, lift_F, lift_G
) where {T}
    return _clebsch_metric_bracket_onsager(
        d.D, d.kappa, d.coupling === :type_b, d.cross_coupling === :fickian,
        model, m_q, T_q, Hm_A_q, vR_q, vZ_q, lift_F, lift_G)
end
function _clebsch_metric_bracket_tuple(
        ::Tuple{}, ::Tuple{}, model::MetriplecticMHDAugmentedClebsch{T},
        m_q::Matrix{T}, phi_c::AbstractMatrix, T_q::Matrix{T}, Hm_A_q::Matrix{T},
        vR_q::Matrix{T}, vZ_q::Matrix{T}, lift_F, lift_G
) where {T}
    return zero(T)
end
function _clebsch_metric_bracket_tuple(
        ops::Tuple, works::Tuple, model::MetriplecticMHDAugmentedClebsch{T},
        m_q::Matrix{T}, phi_c::AbstractMatrix, T_q::Matrix{T}, Hm_A_q::Matrix{T},
        vR_q::Matrix{T}, vZ_q::Matrix{T}, lift_F, lift_G
) where {T}
    first_val = _clebsch_metric_bracket_op(
        first(ops), first(works), model, m_q, phi_c, T_q, Hm_A_q,
        vR_q, vZ_q, lift_F, lift_G)
    rest_val = _clebsch_metric_bracket_tuple(
        Base.tail(ops), Base.tail(works), model, m_q, phi_c, T_q, Hm_A_q,
        vR_q, vZ_q, lift_F, lift_G)
    return convert(T, first_val + rest_val)
end
function _clebsch_metric_bracket_op(
        c::CompositeDissipation, works::Tuple, model::MetriplecticMHDAugmentedClebsch{T},
        m_q::Matrix{T}, phi_c::AbstractMatrix, T_q::Matrix{T}, Hm_A_q::Matrix{T},
        vR_q::Matrix{T}, vZ_q::Matrix{T}, lift_F, lift_G
) where {T}
    return _clebsch_metric_bracket_tuple(
        c.operators, works, model, m_q, phi_c, T_q, Hm_A_q, vR_q, vZ_q, lift_F, lift_G)
end

# Evaluate the lifted symmetric PSD metric bracket (F, G)_Clebsch
# from precomputed lifted tuples lift_F, lift_G = (; w_R, w_Z, Fhat_m, Fhat_st).
function _clebsch_metric_bracket_from_lifts(
        model::MetriplecticMHDAugmentedClebsch{T}, u::AbstractVector, lift_F, lift_G
) where {T}
    lay = model.layout
    fs_f = model.space.dynamical.m
    fs_d = model.space.algebraic.phi

    m_c = field_view(u, lay, :m)
    st_c = field_view(u, lay, :stilde)
    phi_c = field_view(u, lay, :phi)

    m_q = fs_f.X0T * m_c * fs_f.Y0
    st_q = fs_f.X0T * st_c * fs_f.Y0
    p_R = fs_d.X1T * phi_c * fs_d.Y0
    p_Z = fs_d.X0T * phi_c * fs_d.Y1
    R_q = model.R_q
    V_q = model.V_q
    gamma = model.gamma
    gm1 = gamma - one(T)
    log_gm1 = log(gm1)
    g_over_gm1 = gamma / gm1
    half = inv(convert(T, 2))
    Q_R, Q_Z = size(m_q)

    # Background thermodynamic fields T_q, H_m_A_q = mu_ch - k, and velocity v = (R*p_Z, -R*p_R)
    T_q = Matrix{T}(undef, Q_R, Q_Z)
    Hm_A_q = Matrix{T}(undef, Q_R, Q_Z)
    vR_q = Matrix{T}(undef, Q_R, Q_Z)
    vZ_q = Matrix{T}(undef, Q_R, Q_Z)
    @inbounds for j in 1:Q_Z, i in 1:Q_R

        r = R_q[i]
        mv = m_q[i, j]
        stv = st_q[i, j]
        pr = p_R[i, j]
        pz = p_Z[i, j]
        s = stv / mv
        Tv = exp(log_gm1 + log(V_q[i]) + gm1 * (s + log(mv)))
        much = iszero(Tv) ? zero(T) : (g_over_gm1 - s) * Tv
        T_q[i, j] = Tv
        Hm_A_q[i, j] = much - half * (r * r) * (pr * pr + pz * pz)
        vR_q[i, j] = r * pz
        vZ_q[i, j] = -r * pr
    end

    if model.dissipation === nothing
        c_def = convert(T, 0.01)
        visc_val = _clebsch_metric_bracket_newtonian(
            c_def, zero(T), model, T_q, vR_q, vZ_q, lift_F, lift_G)
        ons_val = _clebsch_metric_bracket_onsager(
            c_def, c_def, false, true, model, m_q, T_q, Hm_A_q,
            vR_q, vZ_q, lift_F, lift_G)
        return convert(T, visc_val + ons_val)
    end
    return _clebsch_metric_bracket_op(
        model.dissipation, model.diss_work, model, m_q, phi_c, T_q, Hm_A_q,
        vR_q, vZ_q, lift_F, lift_G)
end

function _clebsch_metric_bracket(
        model::MetriplecticMHDAugmentedClebsch{T}, u::AbstractVector, F_derivs, G_derivs
) where {T}
    lift_F = _clebsch_lift(model, u, F_derivs)
    lift_G = _clebsch_lift(model, u, G_derivs)
    return _clebsch_metric_bracket_from_lifts(model, u, lift_F, lift_G)
end

# ---------------------------------------------------------------------------
# MetriplecticMHDClebsch core: mass_apply!, residual!, jvp!, dg_residual!,
# dg_jvp!, time_reversal!, momentum_map, project_constraints!
# ---------------------------------------------------------------------------

function mass_apply!(
        out::AbstractVector, model::MetriplecticMHDClebsch{T}, u::AbstractVector
) where {T}
    n = state_length(model)
    _check_mt_vec("mass_apply!", "u", u, n)
    _check_mt_out("mass_apply!", "out", out, n, T, eltype(u))
    _arrays_alias(out, u) && _throw_mt_alias("mass_apply!", "u")

    R = _mt_work_eltype(T, eltype(out))
    w = _get_mt_scratch(model, R)
    u_w = _promote_mt_vec(u, R)
    lay = model.layout

    _apply_mass!(field_view(out, lay, :m), w.tmp_f,
        model.M_R_free_mu, model.M_Z_free_T, field_view(u_w, lay, :m))
    _apply_mass!(field_view(out, lay, :stilde), w.tmp_f,
        model.M_R_free_mu, model.M_Z_free_T, field_view(u_w, lay, :stilde))
    _apply_mass!(field_view(out, lay, :alpha), w.tmp_f,
        model.M_R_free_mu, model.M_Z_free_T, field_view(u_w, lay, :alpha))
    _apply_mass!(field_view(out, lay, :lambda), w.tmp_f,
        model.M_R_free_mu, model.M_Z_free_T, field_view(u_w, lay, :lambda))
    fill!(field_view(out, lay, :phi), zero(eltype(out)))
    return out
end

function residual!(
        r::AbstractVector, model::MetriplecticMHDClebsch{T}, u::AbstractVector
) where {T}
    n = state_length(model)
    _check_mt_vec("residual!", "u", u, n)
    _check_mt_out("residual!", "r", r, n, T, eltype(u))
    _arrays_alias(r, u) && _throw_mt_alias("residual!", "u")

    R = _mt_work_eltype(T, eltype(r))
    w = _get_mt_scratch(model, R)
    u_w = _promote_mt_vec(u, R)
    lay = model.layout
    br = model.bracket

    m = field_view(u_w, lay, :m)
    stilde = field_view(u_w, lay, :stilde)
    alpha = field_view(u_w, lay, :alpha)
    lambda = field_view(u_w, lay, :lambda)
    phi = field_view(u_w, lay, :phi)

    r_m = field_view(r, lay, :m)
    r_st = field_view(r, lay, :stilde)
    r_al = field_view(r, lay, :alpha)
    r_la = field_view(r, lay, :lambda)
    r_p = field_view(r, lay, :phi)

    _mt_pad_dirichlet!(w.phi_pad, phi)
    _mt_clebsch_compute_loads!(model, m, stilde, phi, w; project = false)

    bracket!(w.br_out, br, m, w.phi_pad)
    @inbounds for idx in eachindex(r_m, w.br_out)
        r_m[idx] = -w.br_out[idx]
    end

    bracket!(w.br_out, br, stilde, w.phi_pad)
    @inbounds for idx in eachindex(r_st, w.br_out)
        r_st[idx] = -w.br_out[idx]
    end

    # D_t alpha = k - mu_ch => r_alpha = -T_bar(alpha, phi_pad) - load_mu(mu_ch - k)
    bracket!(w.br_out, br, alpha, w.phi_pad)
    @inbounds for idx in eachindex(r_al, w.br_out, w.load_hm)
        r_al[idx] = -w.br_out[idx] - w.load_hm[idx]
    end

    # D_t lambda = -T => r_lambda = -T_bar(lambda, phi_pad) - load_mu(T)
    bracket!(w.br_out, br, lambda, w.phi_pad)
    @inbounds for idx in eachindex(r_la, w.br_out, w.load_T)
        r_la[idx] = -w.br_out[idx] - w.load_T[idx]
    end

    # r_phi = S_m * phi - R_dir' * (T_bar(m, alpha) + T_bar(stilde, lambda))
    _mt_clebsch_apply_S_m!(r_p, model, m, phi, w; add = false)
    bracket!(w.br_acc, br, m, alpha)
    bracket!(w.br_out, br, stilde, lambda)
    nR_d, nZ_d = size(r_p)
    @inbounds for j in 1:nZ_d, i in 1:nR_d

        r_p[i, j] -= (w.br_acc[i + 1, j + 1] + w.br_out[i + 1, j + 1])
    end

    return r
end

function jvp!(
        Jv::AbstractVector,
        model::MetriplecticMHDClebsch{T},
        u::AbstractVector,
        v::AbstractVector
) where {T}
    n = state_length(model)
    _check_mt_vec("jvp!", "u", u, n)
    _check_mt_vec("jvp!", "v", v, n)
    _check_mt_out("jvp!", "Jv", Jv, n, T, eltype(u), eltype(v))
    _arrays_alias(Jv, u) && _throw_mt_alias("jvp!", "u")
    _arrays_alias(Jv, v) && _throw_mt_alias("jvp!", "v")

    R = _mt_work_eltype(T, eltype(Jv))
    w = _get_mt_scratch(model, R)
    u_w = _promote_mt_vec(u, R)
    v_w = _promote_mt_vec(v, R)
    lay = model.layout
    br = model.bracket

    m = field_view(u_w, lay, :m)
    stilde = field_view(u_w, lay, :stilde)
    alpha = field_view(u_w, lay, :alpha)
    lambda = field_view(u_w, lay, :lambda)
    phi = field_view(u_w, lay, :phi)

    dm = field_view(v_w, lay, :m)
    dst = field_view(v_w, lay, :stilde)
    dal = field_view(v_w, lay, :alpha)
    dla = field_view(v_w, lay, :lambda)
    dp = field_view(v_w, lay, :phi)

    Jv_m = field_view(Jv, lay, :m)
    Jv_st = field_view(Jv, lay, :stilde)
    Jv_al = field_view(Jv, lay, :alpha)
    Jv_la = field_view(Jv, lay, :lambda)
    Jv_p = field_view(Jv, lay, :phi)

    _mt_pad_dirichlet!(w.phi_pad, phi)
    _mt_pad_dirichlet!(w.dphi_pad, dp)
    _mt_clebsch_compute_loads_and_jvp!(
        model, m, stilde, phi, dm, dst, dp, w; project = false)

    bracket_jvp!(w.br_out, br, m, w.phi_pad, dm, w.dphi_pad)
    @inbounds for idx in eachindex(Jv_m, w.br_out)
        Jv_m[idx] = -w.br_out[idx]
    end

    bracket_jvp!(w.br_out, br, stilde, w.phi_pad, dst, w.dphi_pad)
    @inbounds for idx in eachindex(Jv_st, w.br_out)
        Jv_st[idx] = -w.br_out[idx]
    end

    bracket_jvp!(w.br_out, br, alpha, w.phi_pad, dal, w.dphi_pad)
    @inbounds for idx in eachindex(Jv_al, w.br_out, w.load_dhm)
        Jv_al[idx] = -w.br_out[idx] - w.load_dhm[idx]
    end

    bracket_jvp!(w.br_out, br, lambda, w.phi_pad, dla, w.dphi_pad)
    @inbounds for idx in eachindex(Jv_la, w.br_out, w.load_dT)
        Jv_la[idx] = -w.br_out[idx] - w.load_dT[idx]
    end

    _mt_clebsch_apply_S_m!(Jv_p, model, dm, phi, w; add = false)
    _mt_clebsch_apply_S_m!(Jv_p, model, m, dp, w; add = true)
    bracket_jvp!(w.br_acc, br, m, alpha, dm, dal)
    bracket_jvp!(w.br_out, br, stilde, lambda, dst, dla)
    nR_d, nZ_d = size(Jv_p)
    @inbounds for j in 1:nZ_d, i in 1:nR_d

        Jv_p[i, j] -= (w.br_acc[i + 1, j + 1] + w.br_out[i + 1, j + 1])
    end

    return Jv
end

function dg_residual!(
        F::AbstractVector,
        model::MetriplecticMHDClebsch{T},
        u_prev::AbstractVector,
        u_next::AbstractVector,
        dt::Real
) where {T}
    n = state_length(model)
    _check_mt_vec("dg_residual!", "u_prev", u_prev, n)
    _check_mt_vec("dg_residual!", "u_next", u_next, n)
    _check_dg_dt("dg_residual!", dt)
    _check_mt_out("dg_residual!", "F", F, n, T, eltype(u_prev), eltype(u_next), typeof(dt))
    _arrays_alias(F, u_prev) && _throw_mt_alias("dg_residual!", "u_prev")
    _arrays_alias(F, u_next) && _throw_mt_alias("dg_residual!", "u_next")

    R = _mt_work_eltype(T, eltype(F))
    w = _get_mt_scratch(model, R)
    up_w = _promote_mt_vec(u_prev, R)
    un_w = _promote_mt_vec(u_next, R)
    lay = model.layout
    br = model.bracket
    half = inv(convert(R, 2))
    dt_R = convert(R, dt)
    c = half * dt_R

    m_prev = field_view(up_w, lay, :m)
    st_prev = field_view(up_w, lay, :stilde)
    al_prev = field_view(up_w, lay, :alpha)
    la_prev = field_view(up_w, lay, :lambda)
    p_prev = field_view(up_w, lay, :phi)

    m_next = field_view(un_w, lay, :m)
    st_next = field_view(un_w, lay, :stilde)
    al_next = field_view(un_w, lay, :alpha)
    la_next = field_view(un_w, lay, :lambda)
    p_next = field_view(un_w, lay, :phi)

    F_m = field_view(F, lay, :m)
    F_st = field_view(F, lay, :stilde)
    F_al = field_view(F, lay, :alpha)
    F_la = field_view(F, lay, :lambda)
    F_p = field_view(F, lay, :phi)

    _mt_pad_dirichlet_mid!(w.phi_pad, p_prev, p_next)
    _mt_clebsch_compute_dg_loads!(
        model, m_prev, st_prev, p_prev, m_next, st_next, p_next, w; project = false)

    # F_m = M*(m_next - m_prev) + dt * T_bar(m_mid, phi_mid_pad)
    @inbounds for idx in eachindex(w.m_mid, m_prev, m_next)
        w.m_mid[idx] = half * m_prev[idx] + half * m_next[idx]
        w.tmp_f[idx] = m_next[idx] - m_prev[idx]
    end
    _apply_mass!(F_m, w.tmp_f2, model.M_R_free_mu, model.M_Z_free_T, w.tmp_f)
    bracket!(w.br_out, br, w.m_mid, w.phi_pad)
    @inbounds for idx in eachindex(F_m, w.br_out)
        F_m[idx] += dt_R * w.br_out[idx]
    end

    # F_stilde = M*(st_next - st_prev) + dt * T_bar(st_mid, phi_mid_pad)
    @inbounds for idx in eachindex(w.st_mid, st_prev, st_next)
        w.st_mid[idx] = half * st_prev[idx] + half * st_next[idx]
        w.tmp_f[idx] = st_next[idx] - st_prev[idx]
    end
    _apply_mass!(F_st, w.tmp_f2, model.M_R_free_mu, model.M_Z_free_T, w.tmp_f)
    bracket!(w.br_out, br, w.st_mid, w.phi_pad)
    @inbounds for idx in eachindex(F_st, w.br_out)
        F_st[idx] += dt_R * w.br_out[idx]
    end

    # F_alpha = M*(al_next - al_prev) + dt * (T_bar(al_mid, phi_mid_pad) + load_mu(h_m_bar - k_DG))
    @inbounds for idx in eachindex(w.m_mid, al_prev, al_next)
        w.m_mid[idx] = half * al_prev[idx] + half * al_next[idx]
        w.tmp_f[idx] = al_next[idx] - al_prev[idx]
    end
    _apply_mass!(F_al, w.tmp_f2, model.M_R_free_mu, model.M_Z_free_T, w.tmp_f)
    bracket!(w.br_out, br, w.m_mid, w.phi_pad)
    @inbounds for idx in eachindex(F_al, w.br_out, w.load_hm)
        F_al[idx] += dt_R * (w.br_out[idx] + w.load_hm[idx])
    end

    # F_lambda = M*(la_next - la_prev) + dt * (T_bar(la_mid, phi_mid_pad) + load_mu(T_bar))
    @inbounds for idx in eachindex(w.st_mid, la_prev, la_next)
        w.st_mid[idx] = half * la_prev[idx] + half * la_next[idx]
        w.tmp_f[idx] = la_next[idx] - la_prev[idx]
    end
    _apply_mass!(F_la, w.tmp_f2, model.M_R_free_mu, model.M_Z_free_T, w.tmp_f)
    bracket!(w.br_out, br, w.st_mid, w.phi_pad)
    @inbounds for idx in eachindex(F_la, w.br_out, w.load_T)
        F_la[idx] += dt_R * (w.br_out[idx] + w.load_T[idx])
    end

    # F_phi = -c * (S_{m_next} * phi_next - R_dir' * (T_bar(m_next, al_next) + T_bar(st_next, la_next)))
    _mt_clebsch_apply_S_m!(F_p, model, m_next, p_next, w; add = false)
    bracket!(w.br_acc, br, m_next, al_next)
    bracket!(w.br_out, br, st_next, la_next)
    nR_d, nZ_d = size(F_p)
    @inbounds for j in 1:nZ_d, i in 1:nR_d

        F_p[i, j] = -c * (F_p[i, j] - (w.br_acc[i + 1, j + 1] + w.br_out[i + 1, j + 1]))
    end

    return F
end

function dg_jvp!(
        Jv::AbstractVector,
        model::MetriplecticMHDClebsch{T},
        u_prev::AbstractVector,
        u_next::AbstractVector,
        v::AbstractVector,
        dt::Real
) where {T}
    n = state_length(model)
    _check_mt_vec("dg_jvp!", "u_prev", u_prev, n)
    _check_mt_vec("dg_jvp!", "u_next", u_next, n)
    _check_mt_vec("dg_jvp!", "v", v, n)
    _check_dg_dt("dg_jvp!", dt)
    _check_mt_out(
        "dg_jvp!", "Jv", Jv, n, T, eltype(u_prev), eltype(u_next), eltype(v), typeof(dt))
    _arrays_alias(Jv, u_prev) && _throw_mt_alias("dg_jvp!", "u_prev")
    _arrays_alias(Jv, u_next) && _throw_mt_alias("dg_jvp!", "u_next")
    _arrays_alias(Jv, v) && _throw_mt_alias("dg_jvp!", "v")

    R = _mt_work_eltype(T, eltype(Jv))
    w = _get_mt_scratch(model, R)
    up_w = _promote_mt_vec(u_prev, R)
    un_w = _promote_mt_vec(u_next, R)
    v_w = _promote_mt_vec(v, R)
    lay = model.layout
    br = model.bracket
    half = inv(convert(R, 2))
    dt_R = convert(R, dt)
    c = half * dt_R

    m_prev = field_view(up_w, lay, :m)
    st_prev = field_view(up_w, lay, :stilde)
    al_prev = field_view(up_w, lay, :alpha)
    la_prev = field_view(up_w, lay, :lambda)
    p_prev = field_view(up_w, lay, :phi)

    m_next = field_view(un_w, lay, :m)
    st_next = field_view(un_w, lay, :stilde)
    al_next = field_view(un_w, lay, :alpha)
    la_next = field_view(un_w, lay, :lambda)
    p_next = field_view(un_w, lay, :phi)

    dm = field_view(v_w, lay, :m)
    dst = field_view(v_w, lay, :stilde)
    dal = field_view(v_w, lay, :alpha)
    dla = field_view(v_w, lay, :lambda)
    dp = field_view(v_w, lay, :phi)

    Jv_m = field_view(Jv, lay, :m)
    Jv_st = field_view(Jv, lay, :stilde)
    Jv_al = field_view(Jv, lay, :alpha)
    Jv_la = field_view(Jv, lay, :lambda)
    Jv_p = field_view(Jv, lay, :phi)

    _mt_pad_dirichlet_mid!(w.phi_pad, p_prev, p_next)
    _mt_pad_dirichlet!(w.dphi_pad, dp)
    _mt_clebsch_compute_dg_loads_and_jvp!(
        model, m_prev, st_prev, p_prev, m_next, st_next, p_next, dm, dst, dp, w;
        project = false)

    @inbounds for idx in eachindex(w.m_mid, m_prev, m_next)
        w.m_mid[idx] = half * m_prev[idx] + half * m_next[idx]
    end
    _apply_mass!(Jv_m, w.tmp_f, model.M_R_free_mu, model.M_Z_free_T, dm)
    bracket_jvp!(w.br_out, br, w.m_mid, w.phi_pad, dm, w.dphi_pad)
    @inbounds for idx in eachindex(Jv_m, w.br_out)
        Jv_m[idx] += c * w.br_out[idx]
    end

    @inbounds for idx in eachindex(w.st_mid, st_prev, st_next)
        w.st_mid[idx] = half * st_prev[idx] + half * st_next[idx]
    end
    _apply_mass!(Jv_st, w.tmp_f, model.M_R_free_mu, model.M_Z_free_T, dst)
    bracket_jvp!(w.br_out, br, w.st_mid, w.phi_pad, dst, w.dphi_pad)
    @inbounds for idx in eachindex(Jv_st, w.br_out)
        Jv_st[idx] += c * w.br_out[idx]
    end

    @inbounds for idx in eachindex(w.m_mid, al_prev, al_next)
        w.m_mid[idx] = half * al_prev[idx] + half * al_next[idx]
    end
    _apply_mass!(Jv_al, w.tmp_f, model.M_R_free_mu, model.M_Z_free_T, dal)
    bracket_jvp!(w.br_out, br, w.m_mid, w.phi_pad, dal, w.dphi_pad)
    @inbounds for idx in eachindex(Jv_al, w.br_out, w.load_dhm)
        Jv_al[idx] += c * w.br_out[idx] + dt_R * w.load_dhm[idx]
    end

    @inbounds for idx in eachindex(w.st_mid, la_prev, la_next)
        w.st_mid[idx] = half * la_prev[idx] + half * la_next[idx]
    end
    _apply_mass!(Jv_la, w.tmp_f, model.M_R_free_mu, model.M_Z_free_T, dla)
    bracket_jvp!(w.br_out, br, w.st_mid, w.phi_pad, dla, w.dphi_pad)
    @inbounds for idx in eachindex(Jv_la, w.br_out, w.load_dT)
        Jv_la[idx] += c * w.br_out[idx] + dt_R * w.load_dT[idx]
    end

    _mt_clebsch_apply_S_m!(Jv_p, model, dm, p_next, w; add = false)
    _mt_clebsch_apply_S_m!(Jv_p, model, m_next, dp, w; add = true)
    bracket_jvp!(w.br_acc, br, m_next, al_next, dm, dal)
    bracket_jvp!(w.br_out, br, st_next, la_next, dst, dla)
    nR_d, nZ_d = size(Jv_p)
    @inbounds for j in 1:nZ_d, i in 1:nR_d

        Jv_p[i, j] = -c * (Jv_p[i, j] - (w.br_acc[i + 1, j + 1] + w.br_out[i + 1, j + 1]))
    end

    return Jv
end

function time_reversal!(
        out::AbstractVector, model::MetriplecticMHDClebsch{T}, u::AbstractVector
) where {T}
    n = state_length(model)
    _check_mt_vec("time_reversal!", "u", u, n)
    _check_mt_out("time_reversal!", "out", out, n, T, eltype(u))
    _arrays_alias(out, u) && _throw_mt_alias("time_reversal!", "u")

    lay = model.layout
    O = eltype(out)
    for fname in (:m, :stilde)
        src = field_view(u, lay, fname)
        dst = field_view(out, lay, fname)
        @inbounds for idx in eachindex(dst, src)
            dst[idx] = convert(O, src[idx])
        end
    end
    for fname in (:alpha, :lambda, :phi)
        src = field_view(u, lay, fname)
        dst = field_view(out, lay, fname)
        @inbounds for idx in eachindex(dst, src)
            dst[idx] = -convert(O, src[idx])
        end
    end
    return out
end

function momentum_map(model::MetriplecticMHDClebsch{T}, u::AbstractVector) where {T}
    n = state_length(model)
    Base.has_offset_axes(u) && _throw_mt_offset("momentum_map", "u")
    length(u) == n || _throw_mt_length("momentum_map", "u", length(u), n)
    V = eltype(u)
    _mt_can_store_without_narrowing(T, V) || _throw_mt_precision("momentum_map", "u", V, T)

    lay = model.layout
    w = model.work
    br = model.bracket
    u_T = _promote_mt_vec(u, T)

    bracket!(w.br_acc, br, field_view(u_T, lay, :m), field_view(u_T, lay, :alpha))
    bracket!(w.br_out, br, field_view(u_T, lay, :stilde), field_view(u_T, lay, :lambda))
    nR_d, nZ_d = size(w.tmp_d)
    @inbounds for j in 1:nZ_d, i in 1:nR_d

        w.tmp_d[i, j] = w.br_acc[i + 1, j + 1] + w.br_out[i + 1, j + 1]
    end
    varpi = Matrix{T}(undef, nR_d, nZ_d)
    SimpleSplines.mass_solve!(varpi, model.M_dir_mu, w.tmp_d, w.work_dir)
    return varpi
end

# ---------------------------------------------------------------------------
# MetriplecticMHDAugmentedClebsch core: mass_apply!, residual!, jvp!,
# dg_residual!, dg_jvp!, time_reversal!, momentum_map, reinitialize_labels!
# ---------------------------------------------------------------------------

function mass_apply!(
        out::AbstractVector, model::MetriplecticMHDAugmentedClebsch{T}, u::AbstractVector
) where {T}
    n = state_length(model)
    _check_mt_vec("mass_apply!", "u", u, n)
    _check_mt_out("mass_apply!", "out", out, n, T, eltype(u))
    _arrays_alias(out, u) && _throw_mt_alias("mass_apply!", "u")

    R = _mt_work_eltype(T, eltype(out))
    w = _get_mt_scratch(model, R)
    u_w = _promote_mt_vec(u, R)
    lay = model.layout

    m_out = field_view(out, lay, :m)
    st_out = field_view(out, lay, :stilde)
    _apply_mass!(m_out, w.tmp_f, model.M_R_free_mu, model.M_Z_free_T,
        field_view(u_w, lay, :m))
    _apply_mass!(st_out, w.tmp_f, model.M_R_free_mu, model.M_Z_free_T,
        field_view(u_w, lay, :stilde))
    _metriplectic_pin_wall_m(model) && _mt_zero_boundary!(m_out)
    _metriplectic_pin_wall_stilde(model) && _mt_zero_boundary!(st_out)

    _apply_mass!(field_view(out, lay, :a), w.tmp_f, model.M_R_free_mu, model.M_Z_free_T,
        field_view(u_w, lay, :a))
    _apply_mass!(field_view(out, lay, :b), w.tmp_f, model.M_R_free_mu, model.M_Z_free_T,
        field_view(u_w, lay, :b))
    _apply_mass!(
        field_view(out, lay, :alpha), w.tmp_f, model.M_R_free_mu, model.M_Z_free_T,
        field_view(u_w, lay, :alpha))
    _apply_mass!(
        field_view(out, lay, :lambda), w.tmp_f, model.M_R_free_mu, model.M_Z_free_T,
        field_view(u_w, lay, :lambda))
    _apply_mass!(field_view(out, lay, :pi_a), w.tmp_f, model.M_R_free_mu, model.M_Z_free_T,
        field_view(u_w, lay, :pi_a))
    _apply_mass!(field_view(out, lay, :pi_b), w.tmp_f, model.M_R_free_mu, model.M_Z_free_T,
        field_view(u_w, lay, :pi_b))
    fill!(field_view(out, lay, :phi), zero(eltype(out)))
    return out
end

@noinline function _aug_rev_residual!(
        r::AbstractVector,
        g::_ClebschGeom{T},
        lay::FieldLayout,
        br::AbstractBracket{T},
        u_w::AbstractVector,
        w::_MetriplecticMHDWorkspace{R},
        has_diss::Bool,
        ::Type{R}
) where {T, R}
    m = field_view(u_w, lay, :m)
    stilde = field_view(u_w, lay, :stilde)
    a = field_view(u_w, lay, :a)
    b = field_view(u_w, lay, :b)
    alpha = field_view(u_w, lay, :alpha)
    lambda = field_view(u_w, lay, :lambda)
    pi_a = field_view(u_w, lay, :pi_a)
    pi_b = field_view(u_w, lay, :pi_b)
    phi = field_view(u_w, lay, :phi)

    r_m = field_view(r, lay, :m)
    r_st = field_view(r, lay, :stilde)
    r_a = field_view(r, lay, :a)
    r_b = field_view(r, lay, :b)
    r_al = field_view(r, lay, :alpha)
    r_la = field_view(r, lay, :lambda)
    r_pia = field_view(r, lay, :pi_a)
    r_pib = field_view(r, lay, :pi_b)
    r_p = field_view(r, lay, :phi)

    _mt_pad_dirichlet!(w.phi_pad, phi)
    _mt_clebsch_compute_loads!(g, m, stilde, phi, w; project = has_diss)

    bracket!(w.br_out, br, m, w.phi_pad)
    @inbounds for idx in eachindex(r_m, w.br_out)
        r_m[idx] = -w.br_out[idx]
    end

    bracket!(w.br_out, br, stilde, w.phi_pad)
    @inbounds for idx in eachindex(r_st, w.br_out)
        r_st[idx] = -w.br_out[idx]
    end

    # D_t a = 0 and D_t b = 0 identically (no dissipative terms enter a or b)
    bracket!(w.br_out, br, a, w.phi_pad)
    @inbounds for idx in eachindex(r_a, w.br_out)
        r_a[idx] = -w.br_out[idx]
    end

    bracket!(w.br_out, br, b, w.phi_pad)
    @inbounds for idx in eachindex(r_b, w.br_out)
        r_b[idx] = -w.br_out[idx]
    end

    bracket!(w.br_out, br, alpha, w.phi_pad)
    @inbounds for idx in eachindex(r_al, w.br_out, w.load_hm)
        r_al[idx] = -w.br_out[idx] - w.load_hm[idx]
    end

    bracket!(w.br_out, br, lambda, w.phi_pad)
    @inbounds for idx in eachindex(r_la, w.br_out, w.load_T)
        r_la[idx] = -w.br_out[idx] - w.load_T[idx]
    end

    bracket!(w.br_out, br, pi_a, w.phi_pad)
    @inbounds for idx in eachindex(r_pia, w.br_out)
        r_pia[idx] = -w.br_out[idx]
    end

    bracket!(w.br_out, br, pi_b, w.phi_pad)
    @inbounds for idx in eachindex(r_pib, w.br_out)
        r_pib[idx] = -w.br_out[idx]
    end

    # r_phi = S_m * phi - R_dir' * (T_bar(m, al) + T_bar(st, la) + T_bar(a, pi_a) + T_bar(b, pi_b))
    _mt_clebsch_apply_S_m!(r_p, g, m, phi, w; add = false)
    bracket!(w.br_acc, br, m, alpha)
    bracket!(w.br_out, br, stilde, lambda)
    @inbounds for idx in eachindex(w.br_acc, w.br_out)
        w.br_acc[idx] += w.br_out[idx]
    end
    bracket!(w.br_out, br, a, pi_a)
    @inbounds for idx in eachindex(w.br_acc, w.br_out)
        w.br_acc[idx] += w.br_out[idx]
    end
    bracket!(w.br_out, br, b, pi_b)
    @inbounds for idx in eachindex(w.br_acc, w.br_out)
        w.br_acc[idx] += w.br_out[idx]
    end
    nR_d, nZ_d = size(r_p)
    @inbounds for j in 1:nZ_d, i in 1:nR_d

        r_p[i, j] -= w.br_acc[i + 1, j + 1]
    end
    return nothing
end

function residual!(
        r::AbstractVector, model::MetriplecticMHDAugmentedClebsch{T}, u::AbstractVector
) where {T}
    n = state_length(model)
    _check_mt_vec("residual!", "u", u, n)
    _check_mt_out("residual!", "r", r, n, T, eltype(u))
    _arrays_alias(r, u) && _throw_mt_alias("residual!", "u")

    R = _mt_work_eltype(T, eltype(r))
    cw = _get_mt_cscratch(model, R)
    w = cw.base
    u_w = _promote_mt_vec(u, R)
    lay = model.layout
    has_diss = model.dissipation !== nothing

    _aug_rev_residual!(r, model.geom, lay, model.bracket, u_w, w, has_diss, R)

    m = field_view(u_w, lay, :m)
    stilde = field_view(u_w, lay, :stilde)
    r_m = field_view(r, lay, :m)
    r_st = field_view(r, lay, :stilde)

    if has_diss
        _add_aug_clebsch_dissipation_res!(
            r_m, r_st, field_view(r, lay, :pi_a), field_view(r, lay, :pi_b), model,
            m, field_view(u_w, lay, :phi), field_view(u_w, lay, :a),
            field_view(u_w, lay, :b), field_view(u_w, lay, :alpha),
            field_view(u_w, lay, :lambda), w.H_m_hat, w.T_hat, cw, one(R), R)
    end

    if _metriplectic_pin_wall_m(model)
        _mt_set_boundary_residual!(r_m, m, model.space.dynamical.m.lift)
    end
    if _metriplectic_pin_wall_stilde(model)
        _mt_set_boundary_residual!(r_st, stilde, model.space.dynamical.stilde.lift)
    end

    return r
end

@noinline function _aug_rev_jvp!(
        Jv::AbstractVector,
        g::_ClebschGeom{T},
        lay::FieldLayout,
        br::AbstractBracket{T},
        u_w::AbstractVector,
        v_w::AbstractVector,
        w::_MetriplecticMHDWorkspace{R},
        has_diss::Bool,
        ::Type{R}
) where {T, R}
    m = field_view(u_w, lay, :m)
    stilde = field_view(u_w, lay, :stilde)
    a = field_view(u_w, lay, :a)
    b = field_view(u_w, lay, :b)
    alpha = field_view(u_w, lay, :alpha)
    lambda = field_view(u_w, lay, :lambda)
    pi_a = field_view(u_w, lay, :pi_a)
    pi_b = field_view(u_w, lay, :pi_b)
    phi = field_view(u_w, lay, :phi)

    dm = field_view(v_w, lay, :m)
    dst = field_view(v_w, lay, :stilde)
    da = field_view(v_w, lay, :a)
    db = field_view(v_w, lay, :b)
    dal = field_view(v_w, lay, :alpha)
    dla = field_view(v_w, lay, :lambda)
    dpia = field_view(v_w, lay, :pi_a)
    dpib = field_view(v_w, lay, :pi_b)
    dp = field_view(v_w, lay, :phi)

    Jv_m = field_view(Jv, lay, :m)
    Jv_st = field_view(Jv, lay, :stilde)
    Jv_a = field_view(Jv, lay, :a)
    Jv_b = field_view(Jv, lay, :b)
    Jv_al = field_view(Jv, lay, :alpha)
    Jv_la = field_view(Jv, lay, :lambda)
    Jv_pia = field_view(Jv, lay, :pi_a)
    Jv_pib = field_view(Jv, lay, :pi_b)
    Jv_p = field_view(Jv, lay, :phi)

    _mt_pad_dirichlet!(w.phi_pad, phi)
    _mt_pad_dirichlet!(w.dphi_pad, dp)
    _mt_clebsch_compute_loads_and_jvp!(
        g, m, stilde, phi, dm, dst, dp, w; project = has_diss)

    bracket_jvp!(w.br_out, br, m, w.phi_pad, dm, w.dphi_pad)
    @inbounds for idx in eachindex(Jv_m, w.br_out)
        Jv_m[idx] = -w.br_out[idx]
    end

    bracket_jvp!(w.br_out, br, stilde, w.phi_pad, dst, w.dphi_pad)
    @inbounds for idx in eachindex(Jv_st, w.br_out)
        Jv_st[idx] = -w.br_out[idx]
    end

    bracket_jvp!(w.br_out, br, a, w.phi_pad, da, w.dphi_pad)
    @inbounds for idx in eachindex(Jv_a, w.br_out)
        Jv_a[idx] = -w.br_out[idx]
    end

    bracket_jvp!(w.br_out, br, b, w.phi_pad, db, w.dphi_pad)
    @inbounds for idx in eachindex(Jv_b, w.br_out)
        Jv_b[idx] = -w.br_out[idx]
    end

    bracket_jvp!(w.br_out, br, alpha, w.phi_pad, dal, w.dphi_pad)
    @inbounds for idx in eachindex(Jv_al, w.br_out, w.load_dhm)
        Jv_al[idx] = -w.br_out[idx] - w.load_dhm[idx]
    end

    bracket_jvp!(w.br_out, br, lambda, w.phi_pad, dla, w.dphi_pad)
    @inbounds for idx in eachindex(Jv_la, w.br_out, w.load_dT)
        Jv_la[idx] = -w.br_out[idx] - w.load_dT[idx]
    end

    bracket_jvp!(w.br_out, br, pi_a, w.phi_pad, dpia, w.dphi_pad)
    @inbounds for idx in eachindex(Jv_pia, w.br_out)
        Jv_pia[idx] = -w.br_out[idx]
    end

    bracket_jvp!(w.br_out, br, pi_b, w.phi_pad, dpib, w.dphi_pad)
    @inbounds for idx in eachindex(Jv_pib, w.br_out)
        Jv_pib[idx] = -w.br_out[idx]
    end

    _mt_clebsch_apply_S_m!(Jv_p, g, dm, phi, w; add = false)
    _mt_clebsch_apply_S_m!(Jv_p, g, m, dp, w; add = true)
    bracket_jvp!(w.br_acc, br, m, alpha, dm, dal)
    bracket_jvp!(w.br_out, br, stilde, lambda, dst, dla)
    @inbounds for idx in eachindex(w.br_acc, w.br_out)
        w.br_acc[idx] += w.br_out[idx]
    end
    bracket_jvp!(w.br_out, br, a, pi_a, da, dpia)
    @inbounds for idx in eachindex(w.br_acc, w.br_out)
        w.br_acc[idx] += w.br_out[idx]
    end
    bracket_jvp!(w.br_out, br, b, pi_b, db, dpib)
    @inbounds for idx in eachindex(w.br_acc, w.br_out)
        w.br_acc[idx] += w.br_out[idx]
    end
    nR_d, nZ_d = size(Jv_p)
    @inbounds for j in 1:nZ_d, i in 1:nR_d

        Jv_p[i, j] -= w.br_acc[i + 1, j + 1]
    end
    return nothing
end

function jvp!(
        Jv::AbstractVector,
        model::MetriplecticMHDAugmentedClebsch{T},
        u::AbstractVector,
        v::AbstractVector
) where {T}
    n = state_length(model)
    _check_mt_vec("jvp!", "u", u, n)
    _check_mt_vec("jvp!", "v", v, n)
    _check_mt_out("jvp!", "Jv", Jv, n, T, eltype(u), eltype(v))
    _arrays_alias(Jv, u) && _throw_mt_alias("jvp!", "u")
    _arrays_alias(Jv, v) && _throw_mt_alias("jvp!", "v")

    R = _mt_work_eltype(T, eltype(Jv))
    cw = _get_mt_cscratch(model, R)
    w = cw.base
    u_w = _promote_mt_vec(u, R)
    v_w = _promote_mt_vec(v, R)
    lay = model.layout
    has_diss = model.dissipation !== nothing

    _aug_rev_jvp!(Jv, model.geom, lay, model.bracket, u_w, v_w, w, has_diss, R)

    Jv_m = field_view(Jv, lay, :m)
    Jv_st = field_view(Jv, lay, :stilde)
    dm = field_view(v_w, lay, :m)
    dst = field_view(v_w, lay, :stilde)

    if has_diss
        _add_aug_clebsch_dissipation_jvp!(
            Jv_m, Jv_st, field_view(Jv, lay, :pi_a), field_view(Jv, lay, :pi_b), model,
            field_view(u_w, lay, :m), field_view(u_w, lay, :phi),
            field_view(u_w, lay, :a), field_view(u_w, lay, :b),
            field_view(u_w, lay, :alpha), field_view(u_w, lay, :lambda),
            w.H_m_hat, w.T_hat,
            dm, field_view(v_w, lay, :phi), field_view(v_w, lay, :a),
            field_view(v_w, lay, :b), field_view(v_w, lay, :alpha),
            field_view(v_w, lay, :lambda), w.dH_m_hat, w.dT_hat,
            cw, one(R), one(R), R)
    end

    _metriplectic_pin_wall_m(model) && _mt_set_boundary_jvp!(Jv_m, dm)
    _metriplectic_pin_wall_stilde(model) && _mt_set_boundary_jvp!(Jv_st, dst)

    return Jv
end

@noinline function _aug_rev_dg_residual!(
        F::AbstractVector,
        g::_ClebschGeom{T},
        lay::FieldLayout,
        br::AbstractBracket{T},
        M_R_free_mu::SparseArrays.SparseMatrixCSC{T, Int},
        M_Z_free_T::SparseArrays.SparseMatrixCSC{T, Int},
        up_w::AbstractVector,
        un_w::AbstractVector,
        cw::_MetriplecticClebschWorkspace{R},
        dt_R::R,
        has_diss::Bool,
        ::Type{R}
) where {T, R}
    w = cw.base
    half = inv(convert(R, 2))
    c = half * dt_R

    m_prev = field_view(up_w, lay, :m)
    st_prev = field_view(up_w, lay, :stilde)
    a_prev = field_view(up_w, lay, :a)
    b_prev = field_view(up_w, lay, :b)
    al_prev = field_view(up_w, lay, :alpha)
    la_prev = field_view(up_w, lay, :lambda)
    pia_prev = field_view(up_w, lay, :pi_a)
    pib_prev = field_view(up_w, lay, :pi_b)
    p_prev = field_view(up_w, lay, :phi)

    m_next = field_view(un_w, lay, :m)
    st_next = field_view(un_w, lay, :stilde)
    a_next = field_view(un_w, lay, :a)
    b_next = field_view(un_w, lay, :b)
    al_next = field_view(un_w, lay, :alpha)
    la_next = field_view(un_w, lay, :lambda)
    pia_next = field_view(un_w, lay, :pi_a)
    pib_next = field_view(un_w, lay, :pi_b)
    p_next = field_view(un_w, lay, :phi)

    F_m = field_view(F, lay, :m)
    F_st = field_view(F, lay, :stilde)
    F_a = field_view(F, lay, :a)
    F_b = field_view(F, lay, :b)
    F_al = field_view(F, lay, :alpha)
    F_la = field_view(F, lay, :lambda)
    F_pia = field_view(F, lay, :pi_a)
    F_pib = field_view(F, lay, :pi_b)
    F_p = field_view(F, lay, :phi)

    _mt_pad_dirichlet_mid!(w.phi_pad, p_prev, p_next)
    _mt_clebsch_compute_dg_loads!(
        g, m_prev, st_prev, p_prev, m_next, st_next, p_next, w; project = has_diss)

    @inbounds for idx in eachindex(w.m_mid, m_prev, m_next)
        w.m_mid[idx] = half * m_prev[idx] + half * m_next[idx]
        w.tmp_f[idx] = m_next[idx] - m_prev[idx]
    end
    _apply_mass!(F_m, w.tmp_f2, M_R_free_mu, M_Z_free_T, w.tmp_f)
    bracket!(w.br_out, br, w.m_mid, w.phi_pad)
    @inbounds for idx in eachindex(F_m, w.br_out)
        F_m[idx] += dt_R * w.br_out[idx]
    end

    @inbounds for idx in eachindex(w.st_mid, st_prev, st_next)
        w.st_mid[idx] = half * st_prev[idx] + half * st_next[idx]
        w.tmp_f[idx] = st_next[idx] - st_prev[idx]
    end
    _apply_mass!(F_st, w.tmp_f2, M_R_free_mu, M_Z_free_T, w.tmp_f)
    bracket!(w.br_out, br, w.st_mid, w.phi_pad)
    @inbounds for idx in eachindex(F_st, w.br_out)
        F_st[idx] += dt_R * w.br_out[idx]
    end

    @inbounds for idx in eachindex(cw.a_mid, a_prev, a_next)
        cw.a_mid[idx] = half * a_prev[idx] + half * a_next[idx]
        w.tmp_f[idx] = a_next[idx] - a_prev[idx]
    end
    _apply_mass!(F_a, w.tmp_f2, M_R_free_mu, M_Z_free_T, w.tmp_f)
    bracket!(w.br_out, br, cw.a_mid, w.phi_pad)
    @inbounds for idx in eachindex(F_a, w.br_out)
        F_a[idx] += dt_R * w.br_out[idx]
    end

    @inbounds for idx in eachindex(cw.b_mid, b_prev, b_next)
        cw.b_mid[idx] = half * b_prev[idx] + half * b_next[idx]
        w.tmp_f[idx] = b_next[idx] - b_prev[idx]
    end
    _apply_mass!(F_b, w.tmp_f2, M_R_free_mu, M_Z_free_T, w.tmp_f)
    bracket!(w.br_out, br, cw.b_mid, w.phi_pad)
    @inbounds for idx in eachindex(F_b, w.br_out)
        F_b[idx] += dt_R * w.br_out[idx]
    end

    @inbounds for idx in eachindex(cw.al_mid, al_prev, al_next)
        cw.al_mid[idx] = half * al_prev[idx] + half * al_next[idx]
        w.tmp_f[idx] = al_next[idx] - al_prev[idx]
    end
    _apply_mass!(F_al, w.tmp_f2, M_R_free_mu, M_Z_free_T, w.tmp_f)
    bracket!(w.br_out, br, cw.al_mid, w.phi_pad)
    @inbounds for idx in eachindex(F_al, w.br_out, w.load_hm)
        F_al[idx] += dt_R * (w.br_out[idx] + w.load_hm[idx])
    end

    @inbounds for idx in eachindex(cw.la_mid, la_prev, la_next)
        cw.la_mid[idx] = half * la_prev[idx] + half * la_next[idx]
        w.tmp_f[idx] = la_next[idx] - la_prev[idx]
    end
    _apply_mass!(F_la, w.tmp_f2, M_R_free_mu, M_Z_free_T, w.tmp_f)
    bracket!(w.br_out, br, cw.la_mid, w.phi_pad)
    @inbounds for idx in eachindex(F_la, w.br_out, w.load_T)
        F_la[idx] += dt_R * (w.br_out[idx] + w.load_T[idx])
    end

    @inbounds for idx in eachindex(cw.pia_mid, pia_prev, pia_next)
        cw.pia_mid[idx] = half * pia_prev[idx] + half * pia_next[idx]
        w.tmp_f[idx] = pia_next[idx] - pia_prev[idx]
    end
    _apply_mass!(F_pia, w.tmp_f2, M_R_free_mu, M_Z_free_T, w.tmp_f)
    bracket!(w.br_out, br, cw.pia_mid, w.phi_pad)
    @inbounds for idx in eachindex(F_pia, w.br_out)
        F_pia[idx] += dt_R * w.br_out[idx]
    end

    @inbounds for idx in eachindex(cw.pib_mid, pib_prev, pib_next)
        cw.pib_mid[idx] = half * pib_prev[idx] + half * pib_next[idx]
        w.tmp_f[idx] = pib_next[idx] - pib_prev[idx]
    end
    _apply_mass!(F_pib, w.tmp_f2, M_R_free_mu, M_Z_free_T, w.tmp_f)
    bracket!(w.br_out, br, cw.pib_mid, w.phi_pad)
    @inbounds for idx in eachindex(F_pib, w.br_out)
        F_pib[idx] += dt_R * w.br_out[idx]
    end

    # F_phi = -c * (S_{m_next} * phi_next - R_dir' * (sum of 4 pairs at next))
    _mt_clebsch_apply_S_m!(F_p, g, m_next, p_next, w; add = false)
    bracket!(w.br_acc, br, m_next, al_next)
    bracket!(w.br_out, br, st_next, la_next)
    @inbounds for idx in eachindex(w.br_acc, w.br_out)
        w.br_acc[idx] += w.br_out[idx]
    end
    bracket!(w.br_out, br, a_next, pia_next)
    @inbounds for idx in eachindex(w.br_acc, w.br_out)
        w.br_acc[idx] += w.br_out[idx]
    end
    bracket!(w.br_out, br, b_next, pib_next)
    @inbounds for idx in eachindex(w.br_acc, w.br_out)
        w.br_acc[idx] += w.br_out[idx]
    end
    nR_d, nZ_d = size(F_p)
    @inbounds for j in 1:nZ_d, i in 1:nR_d

        F_p[i, j] = -c * (F_p[i, j] - w.br_acc[i + 1, j + 1])
    end
    return nothing
end

function dg_residual!(
        F::AbstractVector,
        model::MetriplecticMHDAugmentedClebsch{T},
        u_prev::AbstractVector,
        u_next::AbstractVector,
        dt::Real
) where {T}
    n = state_length(model)
    _check_mt_vec("dg_residual!", "u_prev", u_prev, n)
    _check_mt_vec("dg_residual!", "u_next", u_next, n)
    _check_dg_dt("dg_residual!", dt)
    _check_mt_out("dg_residual!", "F", F, n, T, eltype(u_prev), eltype(u_next), typeof(dt))
    _arrays_alias(F, u_prev) && _throw_mt_alias("dg_residual!", "u_prev")
    _arrays_alias(F, u_next) && _throw_mt_alias("dg_residual!", "u_next")

    R = _mt_work_eltype(T, eltype(F))
    cw = _get_mt_cscratch(model, R)
    w = cw.base
    up_w = _promote_mt_vec(u_prev, R)
    un_w = _promote_mt_vec(u_next, R)
    lay = model.layout
    has_diss = model.dissipation !== nothing
    dt_R = convert(R, dt)
    c = inv(convert(R, 2)) * dt_R

    _aug_rev_dg_residual!(
        F, model.geom, lay, model.bracket, model.M_R_free_mu, model.M_Z_free_T,
        up_w, un_w, cw, dt_R, has_diss, R)

    F_m = field_view(F, lay, :m)
    F_st = field_view(F, lay, :stilde)
    F_pia = field_view(F, lay, :pi_a)
    F_pib = field_view(F, lay, :pi_b)

    if has_diss
        nR_f, nZ_f = size(w.phi_pad)
        phi_mid = @view w.phi_pad[2:(nR_f - 1), 2:(nZ_f - 1)]
        _add_aug_clebsch_dissipation_res!(
            F_m, F_st, F_pia, F_pib, model,
            w.m_mid, phi_mid, cw.a_mid, cw.b_mid, cw.al_mid, cw.la_mid,
            w.H_m_hat, w.T_hat, cw, -dt_R, R)
    end

    if _metriplectic_pin_wall_m(model)
        _mt_set_boundary_dg_residual!(
            F_m, field_view(un_w, lay, :m), model.space.dynamical.m.lift, c)
    end
    if _metriplectic_pin_wall_stilde(model)
        _mt_set_boundary_dg_residual!(
            F_st, field_view(un_w, lay, :stilde), model.space.dynamical.stilde.lift, c)
    end

    return F
end

@noinline function _aug_rev_dg_jvp!(
        Jv::AbstractVector,
        g::_ClebschGeom{T},
        lay::FieldLayout,
        br::AbstractBracket{T},
        M_R_free_mu::SparseArrays.SparseMatrixCSC{T, Int},
        M_Z_free_T::SparseArrays.SparseMatrixCSC{T, Int},
        up_w::AbstractVector,
        un_w::AbstractVector,
        v_w::AbstractVector,
        cw::_MetriplecticClebschWorkspace{R},
        dt_R::R,
        has_diss::Bool,
        ::Type{R}
) where {T, R}
    w = cw.base
    half = inv(convert(R, 2))
    c = half * dt_R

    m_prev = field_view(up_w, lay, :m)
    st_prev = field_view(up_w, lay, :stilde)
    a_prev = field_view(up_w, lay, :a)
    b_prev = field_view(up_w, lay, :b)
    al_prev = field_view(up_w, lay, :alpha)
    la_prev = field_view(up_w, lay, :lambda)
    pia_prev = field_view(up_w, lay, :pi_a)
    pib_prev = field_view(up_w, lay, :pi_b)
    p_prev = field_view(up_w, lay, :phi)

    m_next = field_view(un_w, lay, :m)
    st_next = field_view(un_w, lay, :stilde)
    a_next = field_view(un_w, lay, :a)
    b_next = field_view(un_w, lay, :b)
    al_next = field_view(un_w, lay, :alpha)
    la_next = field_view(un_w, lay, :lambda)
    pia_next = field_view(un_w, lay, :pi_a)
    pib_next = field_view(un_w, lay, :pi_b)
    p_next = field_view(un_w, lay, :phi)

    dm = field_view(v_w, lay, :m)
    dst = field_view(v_w, lay, :stilde)
    da = field_view(v_w, lay, :a)
    db = field_view(v_w, lay, :b)
    dal = field_view(v_w, lay, :alpha)
    dla = field_view(v_w, lay, :lambda)
    dpia = field_view(v_w, lay, :pi_a)
    dpib = field_view(v_w, lay, :pi_b)
    dp = field_view(v_w, lay, :phi)

    Jv_m = field_view(Jv, lay, :m)
    Jv_st = field_view(Jv, lay, :stilde)
    Jv_a = field_view(Jv, lay, :a)
    Jv_b = field_view(Jv, lay, :b)
    Jv_al = field_view(Jv, lay, :alpha)
    Jv_la = field_view(Jv, lay, :lambda)
    Jv_pia = field_view(Jv, lay, :pi_a)
    Jv_pib = field_view(Jv, lay, :pi_b)
    Jv_p = field_view(Jv, lay, :phi)

    _mt_pad_dirichlet_mid!(w.phi_pad, p_prev, p_next)
    _mt_pad_dirichlet!(w.dphi_pad, dp)
    _mt_clebsch_compute_dg_loads_and_jvp!(
        g, m_prev, st_prev, p_prev, m_next, st_next, p_next, dm, dst, dp, w;
        project = has_diss)

    @inbounds for idx in eachindex(w.m_mid, m_prev, m_next)
        w.m_mid[idx] = half * m_prev[idx] + half * m_next[idx]
    end
    _apply_mass!(Jv_m, w.tmp_f, M_R_free_mu, M_Z_free_T, dm)
    bracket_jvp!(w.br_out, br, w.m_mid, w.phi_pad, dm, w.dphi_pad)
    @inbounds for idx in eachindex(Jv_m, w.br_out)
        Jv_m[idx] += c * w.br_out[idx]
    end

    @inbounds for idx in eachindex(w.st_mid, st_prev, st_next)
        w.st_mid[idx] = half * st_prev[idx] + half * st_next[idx]
    end
    _apply_mass!(Jv_st, w.tmp_f, M_R_free_mu, M_Z_free_T, dst)
    bracket_jvp!(w.br_out, br, w.st_mid, w.phi_pad, dst, w.dphi_pad)
    @inbounds for idx in eachindex(Jv_st, w.br_out)
        Jv_st[idx] += c * w.br_out[idx]
    end

    @inbounds for idx in eachindex(cw.a_mid, a_prev, a_next)
        cw.a_mid[idx] = half * a_prev[idx] + half * a_next[idx]
    end
    _apply_mass!(Jv_a, w.tmp_f, M_R_free_mu, M_Z_free_T, da)
    bracket_jvp!(w.br_out, br, cw.a_mid, w.phi_pad, da, w.dphi_pad)
    @inbounds for idx in eachindex(Jv_a, w.br_out)
        Jv_a[idx] += c * w.br_out[idx]
    end

    @inbounds for idx in eachindex(cw.b_mid, b_prev, b_next)
        cw.b_mid[idx] = half * b_prev[idx] + half * b_next[idx]
    end
    _apply_mass!(Jv_b, w.tmp_f, M_R_free_mu, M_Z_free_T, db)
    bracket_jvp!(w.br_out, br, cw.b_mid, w.phi_pad, db, w.dphi_pad)
    @inbounds for idx in eachindex(Jv_b, w.br_out)
        Jv_b[idx] += c * w.br_out[idx]
    end

    @inbounds for idx in eachindex(cw.al_mid, al_prev, al_next)
        cw.al_mid[idx] = half * al_prev[idx] + half * al_next[idx]
    end
    _apply_mass!(Jv_al, w.tmp_f, M_R_free_mu, M_Z_free_T, dal)
    bracket_jvp!(w.br_out, br, cw.al_mid, w.phi_pad, dal, w.dphi_pad)
    @inbounds for idx in eachindex(Jv_al, w.br_out, w.load_dhm)
        Jv_al[idx] += c * w.br_out[idx] + dt_R * w.load_dhm[idx]
    end

    @inbounds for idx in eachindex(cw.la_mid, la_prev, la_next)
        cw.la_mid[idx] = half * la_prev[idx] + half * la_next[idx]
    end
    _apply_mass!(Jv_la, w.tmp_f, M_R_free_mu, M_Z_free_T, dla)
    bracket_jvp!(w.br_out, br, cw.la_mid, w.phi_pad, dla, w.dphi_pad)
    @inbounds for idx in eachindex(Jv_la, w.br_out, w.load_dT)
        Jv_la[idx] += c * w.br_out[idx] + dt_R * w.load_dT[idx]
    end

    @inbounds for idx in eachindex(cw.pia_mid, pia_prev, pia_next)
        cw.pia_mid[idx] = half * pia_prev[idx] + half * pia_next[idx]
    end
    _apply_mass!(Jv_pia, w.tmp_f, M_R_free_mu, M_Z_free_T, dpia)
    bracket_jvp!(w.br_out, br, cw.pia_mid, w.phi_pad, dpia, w.dphi_pad)
    @inbounds for idx in eachindex(Jv_pia, w.br_out)
        Jv_pia[idx] += c * w.br_out[idx]
    end

    @inbounds for idx in eachindex(cw.pib_mid, pib_prev, pib_next)
        cw.pib_mid[idx] = half * pib_prev[idx] + half * pib_next[idx]
    end
    _apply_mass!(Jv_pib, w.tmp_f, M_R_free_mu, M_Z_free_T, dpib)
    bracket_jvp!(w.br_out, br, cw.pib_mid, w.phi_pad, dpib, w.dphi_pad)
    @inbounds for idx in eachindex(Jv_pib, w.br_out)
        Jv_pib[idx] += c * w.br_out[idx]
    end

    _mt_clebsch_apply_S_m!(Jv_p, g, dm, p_next, w; add = false)
    _mt_clebsch_apply_S_m!(Jv_p, g, m_next, dp, w; add = true)
    bracket_jvp!(w.br_acc, br, m_next, al_next, dm, dal)
    bracket_jvp!(w.br_out, br, st_next, la_next, dst, dla)
    @inbounds for idx in eachindex(w.br_acc, w.br_out)
        w.br_acc[idx] += w.br_out[idx]
    end
    bracket_jvp!(w.br_out, br, a_next, pia_next, da, dpia)
    @inbounds for idx in eachindex(w.br_acc, w.br_out)
        w.br_acc[idx] += w.br_out[idx]
    end
    bracket_jvp!(w.br_out, br, b_next, pib_next, db, dpib)
    @inbounds for idx in eachindex(w.br_acc, w.br_out)
        w.br_acc[idx] += w.br_out[idx]
    end
    nR_d, nZ_d = size(Jv_p)
    @inbounds for j in 1:nZ_d, i in 1:nR_d

        Jv_p[i, j] = -c * (Jv_p[i, j] - w.br_acc[i + 1, j + 1])
    end
    return nothing
end

function dg_jvp!(
        Jv::AbstractVector,
        model::MetriplecticMHDAugmentedClebsch{T},
        u_prev::AbstractVector,
        u_next::AbstractVector,
        v::AbstractVector,
        dt::Real
) where {T}
    n = state_length(model)
    _check_mt_vec("dg_jvp!", "u_prev", u_prev, n)
    _check_mt_vec("dg_jvp!", "u_next", u_next, n)
    _check_mt_vec("dg_jvp!", "v", v, n)
    _check_dg_dt("dg_jvp!", dt)
    _check_mt_out(
        "dg_jvp!", "Jv", Jv, n, T, eltype(u_prev), eltype(u_next), eltype(v), typeof(dt))
    _arrays_alias(Jv, u_prev) && _throw_mt_alias("dg_jvp!", "u_prev")
    _arrays_alias(Jv, u_next) && _throw_mt_alias("dg_jvp!", "u_next")
    _arrays_alias(Jv, v) && _throw_mt_alias("dg_jvp!", "v")

    R = _mt_work_eltype(T, eltype(Jv))
    cw = _get_mt_cscratch(model, R)
    w = cw.base
    up_w = _promote_mt_vec(u_prev, R)
    un_w = _promote_mt_vec(u_next, R)
    v_w = _promote_mt_vec(v, R)
    lay = model.layout
    has_diss = model.dissipation !== nothing
    half = inv(convert(R, 2))
    dt_R = convert(R, dt)
    c = half * dt_R

    _aug_rev_dg_jvp!(
        Jv, model.geom, lay, model.bracket, model.M_R_free_mu, model.M_Z_free_T,
        up_w, un_w, v_w, cw, dt_R, has_diss, R)

    Jv_m = field_view(Jv, lay, :m)
    Jv_st = field_view(Jv, lay, :stilde)
    dm = field_view(v_w, lay, :m)
    dst = field_view(v_w, lay, :stilde)

    if has_diss
        nR_f, nZ_f = size(w.phi_pad)
        phi_mid = @view w.phi_pad[2:(nR_f - 1), 2:(nZ_f - 1)]
        _add_aug_clebsch_dissipation_jvp!(
            Jv_m, Jv_st, field_view(Jv, lay, :pi_a), field_view(Jv, lay, :pi_b), model,
            w.m_mid, phi_mid, cw.a_mid, cw.b_mid, cw.al_mid, cw.la_mid,
            w.H_m_hat, w.T_hat,
            dm, field_view(v_w, lay, :phi), field_view(v_w, lay, :a),
            field_view(v_w, lay, :b), field_view(v_w, lay, :alpha),
            field_view(v_w, lay, :lambda), w.dH_m_hat, w.dT_hat,
            cw, -dt_R, half, R)
    end

    _metriplectic_pin_wall_m(model) && _mt_set_boundary_dg_jvp!(Jv_m, dm, c)
    _metriplectic_pin_wall_stilde(model) && _mt_set_boundary_dg_jvp!(Jv_st, dst, c)

    return Jv
end

function time_reversal!(
        out::AbstractVector, model::MetriplecticMHDAugmentedClebsch{T}, u::AbstractVector
) where {T}
    n = state_length(model)
    _check_mt_vec("time_reversal!", "u", u, n)
    _check_mt_out("time_reversal!", "out", out, n, T, eltype(u))
    _arrays_alias(out, u) && _throw_mt_alias("time_reversal!", "u")

    lay = model.layout
    O = eltype(out)
    for fname in (:m, :stilde, :a, :b)
        src = field_view(u, lay, fname)
        dst = field_view(out, lay, fname)
        @inbounds for idx in eachindex(dst, src)
            dst[idx] = convert(O, src[idx])
        end
    end
    for fname in (:alpha, :lambda, :pi_a, :pi_b, :phi)
        src = field_view(u, lay, fname)
        dst = field_view(out, lay, fname)
        @inbounds for idx in eachindex(dst, src)
            dst[idx] = -convert(O, src[idx])
        end
    end
    return out
end

function momentum_map(model::MetriplecticMHDAugmentedClebsch{T}, u::AbstractVector) where {T}
    n = state_length(model)
    Base.has_offset_axes(u) && _throw_mt_offset("momentum_map", "u")
    length(u) == n || _throw_mt_length("momentum_map", "u", length(u), n)
    V = eltype(u)
    _mt_can_store_without_narrowing(T, V) || _throw_mt_precision("momentum_map", "u", V, T)

    lay = model.layout
    w = model.work
    br = model.bracket
    u_T = _promote_mt_vec(u, T)

    bracket!(w.br_acc, br, field_view(u_T, lay, :m), field_view(u_T, lay, :alpha))
    bracket!(w.br_out, br, field_view(u_T, lay, :stilde), field_view(u_T, lay, :lambda))
    @inbounds for idx in eachindex(w.br_acc, w.br_out)
        w.br_acc[idx] += w.br_out[idx]
    end
    bracket!(w.br_out, br, field_view(u_T, lay, :a), field_view(u_T, lay, :pi_a))
    @inbounds for idx in eachindex(w.br_acc, w.br_out)
        w.br_acc[idx] += w.br_out[idx]
    end
    bracket!(w.br_out, br, field_view(u_T, lay, :b), field_view(u_T, lay, :pi_b))
    @inbounds for idx in eachindex(w.br_acc, w.br_out)
        w.br_acc[idx] += w.br_out[idx]
    end
    nR_d, nZ_d = size(w.tmp_d)
    @inbounds for j in 1:nZ_d, i in 1:nR_d

        w.tmp_d[i, j] = w.br_acc[i + 1, j + 1]
    end
    varpi = Matrix{T}(undef, nR_d, nZ_d)
    SimpleSplines.mass_solve!(varpi, model.M_dir_mu, w.tmp_d, w.work_dir)
    return varpi
end

function project_constraints!(
        u::AbstractVector, model::_MetriplecticClebschModel{T}
) where {T}
    n = state_length(model)
    Base.has_offset_axes(u) && _throw_mt_offset("project_constraints!", "u")
    length(u) == n || _throw_mt_length("project_constraints!", "u", length(u), n)
    eltype(u) === T || _throw_mt_state_eltype("project_constraints!", eltype(u), T)
    return _metriplectic_project_constraints!(u, model)
end

# ---------------------------------------------------------------------------
# Exact gauge re-initialization: reinitialize_labels!
# ---------------------------------------------------------------------------

function _reconstruct_label_momenta_from_varpi_res!(
        pia_c::AbstractMatrix{T},
        pib_c::AbstractMatrix{T},
        vp_res::AbstractMatrix{T},
        model::MetriplecticMHDAugmentedClebsch{T},
        axis::Symbol
) where {T}
    fs_f = model.space.dynamical.m
    fs_d = model.space.algebraic.phi
    w = model.work
    Q_R, Q_Z = size(fs_f.W_weighted)

    LinearAlgebra.mul!(w.tmp_qR_d, fs_d.X0T, vp_res)
    LinearAlgebra.mul!(w.q_buf1, w.tmp_qR_d, fs_d.Y0)
    vp_q = w.q_buf1
    W_w = fs_f.W_weighted

    if axis === :Z
        # pi_b = 0, pi_a(R, Z) = int_{Z_min}^Z varpi_res(R, Z') dZ'
        fill!(pib_c, zero(T))
        pi_q = w.q_buf2
        _apply_cumint_Z!(pi_q, vp_q, model.Q_Z_int)
        @inbounds for idx in eachindex(pi_q, W_w)
            pi_q[idx] *= W_w[idx]
        end
        LinearAlgebra.mul!(w.tmp_qR_f, pi_q, fs_f.Y0T)
        LinearAlgebra.mul!(w.load_hm, fs_f.X0, w.tmp_qR_f)
        SimpleSplines.mass_solve!(pia_c, model.M_free_mu, w.load_hm, w.work_free)
    else
        # axis === :R: pi_a = 0, pi_b(R, Z) = -int_{R_min}^R (varpi_res(R', Z) / R') dR'
        fill!(pia_c, zero(T))
        invR_vp = w.q_buf3
        R_q = model.R_q
        @inbounds for j in 1:Q_Z, i in 1:Q_R

            invR_vp[i, j] = vp_q[i, j] / R_q[i]
        end
        pi_q = w.q_buf2
        _apply_cumint_R!(pi_q, model.Q_R_int, invR_vp)
        @inbounds for j in 1:Q_Z, i in 1:Q_R

            pi_q[i, j] = -pi_q[i, j] * W_w[i, j]
        end
        LinearAlgebra.mul!(w.tmp_qR_f, pi_q, fs_f.Y0T)
        LinearAlgebra.mul!(w.load_hm, fs_f.X0, w.tmp_qR_f)
        SimpleSplines.mass_solve!(pib_c, model.M_free_mu, w.load_hm, w.work_free)
    end
    return nothing
end

@inline _is_injective_index(::Integer) = true
@inline _is_injective_index(::AbstractUnitRange) = true
@inline _is_injective_index(r::StepRange) = !iszero(step(r))
function _is_injective_index(idx::AbstractArray)
    length(idx) <= 1 && return true
    seen = Set{eltype(idx)}()
    sizehint!(seen, length(idx))
    for k in idx
        k in seen && return false
        push!(seen, k)
    end
    return true
end

@inline _has_injective_dest(::DenseArray) = true
function _has_injective_dest(a::SubArray)
    _has_injective_dest(parent(a)) || return false
    for idx in parentindices(a)
        _is_injective_index(idx) || return false
    end
    return true
end
function _has_injective_dest(a::AbstractArray)
    p = parent(a)
    return p === a ? true : _has_injective_dest(p)
end

@doc raw"""
    reinitialize_labels!(u::AbstractVector,
                         model::MetriplecticMHDAugmentedClebsch{T};
                         axis = :Z) -> AbstractVector

Reset the advected Lin labels ``(a, b) \leftarrow (\ln(R / R_{\min}), Z)`` in place on `u`
while reconstructing the conjugate label momenta ``(\pi_a, \pi_b)`` from the residual vorticity
``\varpi_{\mathrm{res}} = \varpi - \{m, \alpha\} - \{\tilde{s}, \lambda\} = \{a, \pi_a\} + \{b, \pi_b\}``
and re-enforcing the elliptic streamfunction constraint via [`project_constraints!`](@ref).

- `axis = :Z` (default): sets ``\pi_b = 0`` and ``\pi_a(R, Z) = \int_{Z_{\min}}^Z \varpi_{\mathrm{res}}(R, Z')\,dZ'``
  using ``\{\ln(R / R_{\min}), \pi_a\} = \partial_Z \pi_a``.
- `axis = :R`: sets ``\pi_a = 0`` and ``\pi_b(R, Z) = -\int_{R_{\min}}^R \varpi_{\mathrm{res}}(R', Z)\,dR' / R'``
  using ``\{Z, \pi_b\} = -R\,\partial_R \pi_b``.

Preserves ``(\alpha, \lambda)`` identically. When `wall_bc === :isolated`, when wall pinning is
inactive, or when active boundary DOFs of ``(m, \tilde{s})`` already match their wall lifts,
preserves ``(m, \tilde{s})``, total mass ``M_h``, and aggregate entropy ``S_h`` identically and
preserves ``\varpi`` and total energy ``H_h`` to spline projection accuracy. Under
`wall_bc === :dirichlet` with active wall pinning (`D != 0` for ``m`` or ``\kappa \neq 0`` for
``\tilde{s}``), [`project_constraints!`](@ref) restores unpinned boundary DOFs to their wall
lifts, which correspondingly updates the aggregate mass ``M_h``, energy ``H_h``, and/or
aggregate entropy ``S_h`` integrated by [`invariants`](@ref). Endpoint pinning of
``a = \ln(R / R_{\min})`` resets the domain-averaged label Jacobian (`label_jacobian_mean == 1`)
to floating-point/spline-solve accuracy, while pointwise `label_jacobian_error` reflects the
B-spline approximation accuracy of ``\ln(R / R_{\min})`` (nonzero on degree-1 splines). Staged
updates commit atomically after [`project_constraints!`](@ref) succeeds, so any error leaves
`u` unchanged. Throws `ArgumentError` if `axis` is neither `:Z` nor `:R` or if `u` fails
indexing, aliasing (repeated destination indices), element-type, finiteness, or
positive-density guards.
"""
function reinitialize_labels!(
        u::AbstractVector,
        model::MetriplecticMHDAugmentedClebsch{T};
        axis = :Z
) where {T}
    if axis !== :Z && axis !== :R
        throw(ArgumentError(
            "reinitialize_labels!: axis must be :Z or :R, got $(repr(axis))"))
    end
    n = state_length(model)
    Base.has_offset_axes(u) && _throw_mt_offset("reinitialize_labels!", "u")
    length(u) == n || _throw_mt_length("reinitialize_labels!", "u", length(u), n)
    eltype(u) === T || _throw_mt_state_eltype("reinitialize_labels!", eltype(u), T)
    _has_injective_dest(u) || throw(ArgumentError(
        "reinitialize_labels!: destination u has aliased (repeated) indices"))

    lay = model.layout
    m = field_view(u, lay, :m)
    stilde = field_view(u, lay, :stilde)
    a = field_view(u, lay, :a)
    b = field_view(u, lay, :b)
    alpha = field_view(u, lay, :alpha)
    lambda = field_view(u, lay, :lambda)
    pi_a = field_view(u, lay, :pi_a)
    pi_b = field_view(u, lay, :pi_b)

    # Validate finiteness of all dynamical fields before staging.
    for (fname, fview) in ((:m, m), (:stilde, stilde), (:a, a), (:b, b),
        (:alpha, alpha), (:lambda, lambda), (:pi_a, pi_a), (:pi_b, pi_b))
        @inbounds for idx in eachindex(fview)
            isfinite(fview[idx]) || throw(ArgumentError(
                "reinitialize_labels!: $fname contains non-finite entries"))
        end
    end
    w = model.work
    # Residual vorticity varpi_res = M_dir_mu^{-1} R_dir' (T_bar(a, pi_a) + T_bar(b, pi_b))
    br = model.bracket
    bracket!(w.br_acc, br, a, pi_a)
    bracket!(w.br_out, br, b, pi_b)
    nR_d, nZ_d = size(w.tmp_d)
    @inbounds for j in 1:nZ_d, i in 1:nR_d

        w.tmp_d[i, j] = w.br_acc[i + 1, j + 1] + w.br_out[i + 1, j + 1]
    end
    vp_res = w.tmp_d2
    SimpleSplines.mass_solve!(vp_res, model.M_dir_mu, w.tmp_d, w.work_dir)

    # Stage reset labels (a, b) <- (ln(R / R_min), Z), reconstructed (pi_a, pi_b), and
    # constraint projection into a temporary copy; commit to u only after project_constraints!
    # succeeds.
    u_tmp = copy(u)
    copyto!(field_view(u_tmp, lay, :a), model.a_init)
    copyto!(field_view(u_tmp, lay, :b), model.b_init)
    _reconstruct_label_momenta_from_varpi_res!(
        field_view(u_tmp, lay, :pi_a), field_view(u_tmp, lay, :pi_b),
        vp_res, model, axis)
    project_constraints!(u_tmp, model)
    copyto!(u, u_tmp)
    return u
end

# ---------------------------------------------------------------------------
# Sparse Jacobian prototypes (positive m > 0 probes for direct linear solvers)
# ---------------------------------------------------------------------------

function _fill_positive_mt_probe!(
        u::Vector{T}, model::_MetriplecticClebschModel{T}, seed::UInt64
) where {T}
    _det_fill!(u, seed)
    m_v = field_view(u, model.layout, :m)
    two = convert(T, 2)
    half = convert(T, 0.5)
    @inbounds for idx in eachindex(m_v)
        m_v[idx] = two + half * m_v[idx]
    end
    return u
end

function _build_sparse_jacobian_prototype(
        model::_MetriplecticClebschModel{T}, s::Int
) where {T}
    n = state_length(model)
    u_p1 = _fill_positive_mt_probe!(Vector{T}(undef, n), model, UInt64(0x6d68645f73706172))
    u_p2 = _fill_positive_mt_probe!(Vector{T}(undef, n), model, UInt64(0x73655f6a61633032))

    e_k = zeros(T, n)
    col_m = Vector{T}(undef, n)
    col_j1 = Vector{T}(undef, n)
    col_j2 = Vector{T}(undef, n)

    col_rows = Vector{Vector{Int}}(undef, n)
    for k in 1:n
        e_k[k] = one(T)
        mass_apply!(col_m, model, e_k)
        jvp!(col_j1, model, u_p1, e_k)
        jvp!(col_j2, model, u_p2, e_k)
        e_k[k] = zero(T)
        rows = Int[]
        @inbounds for i in 1:n
            if !iszero(col_m[i]) || !iszero(col_j1[i]) || !iszero(col_j2[i])
                push!(rows, i)
            end
        end
        col_rows[k] = rows
    end

    N = s * n
    colptr = Vector{Int}(undef, N + 1)
    rowval = Int[]
    colptr[1] = 1
    for q in 1:s
        for k in 1:n
            gcol = (q - 1) * n + k
            rows = col_rows[k]
            for p_stage in 1:s
                row_offset = (p_stage - 1) * n
                for i in rows
                    push!(rowval, row_offset + i)
                end
            end
            colptr[gcol + 1] = length(rowval) + 1
        end
    end
    nzval = ones(T, length(rowval))
    return SparseArrays.SparseMatrixCSC{T, Int}(N, N, colptr, rowval, nzval)
end

function _build_dg_sparse_jacobian_prototype(model::_MetriplecticClebschModel{T}) where {T}
    n = state_length(model)
    u_p1 = _fill_positive_mt_probe!(Vector{T}(undef, n), model, UInt64(0x64675f7370617231))
    u_p2 = _fill_positive_mt_probe!(Vector{T}(undef, n), model, UInt64(0x64675f7370617232))
    u_p3 = _fill_positive_mt_probe!(Vector{T}(undef, n), model, UInt64(0x64675f7370617233))
    u_p4 = _fill_positive_mt_probe!(Vector{T}(undef, n), model, UInt64(0x64675f7370617234))

    e_k = zeros(T, n)
    col1 = Vector{T}(undef, n)
    col2 = Vector{T}(undef, n)
    dt_probe = one(T)

    colptr = Vector{Int}(undef, n + 1)
    rowval = Int[]
    colptr[1] = 1
    for k in 1:n
        e_k[k] = one(T)
        dg_jvp!(col1, model, u_p1, u_p2, e_k, dt_probe)
        dg_jvp!(col2, model, u_p3, u_p4, e_k, dt_probe)
        e_k[k] = zero(T)
        @inbounds for i in 1:n
            if !iszero(col1[i]) || !iszero(col2[i])
                push!(rowval, i)
            end
        end
        colptr[k + 1] = length(rowval) + 1
    end
    nzval = ones(T, length(rowval))
    return SparseArrays.SparseMatrixCSC{T, Int}(n, n, colptr, rowval, nzval)
end

# ---------------------------------------------------------------------------
# GeometricBase.invariants for Clebsch models
# ---------------------------------------------------------------------------

function _clebsch_common_invariants(
        model::_MetriplecticClebschModel{T}, u::AbstractVector
) where {T}
    n = state_length(model)
    Base.has_offset_axes(u) && _throw_mt_offset("invariants", "u")
    length(u) == n || _throw_mt_length("invariants", "u", length(u), n)
    V = eltype(u)
    _mt_can_store_without_narrowing(T, V) || _throw_mt_precision("invariants", "u", V, T)

    lay = model.layout
    w = model.work
    fs_f = model.space.dynamical.m
    m = field_view(u, lay, :m)
    stilde = field_view(u, lay, :stilde)
    phi = field_view(u, lay, :phi)

    _mt_clebsch_apply_S_m!(w.tmp_d, model, m, phi, w; add = false)
    if all(isfinite, phi) && all(isfinite, w.tmp_d)
        act_ke, ke_dot_s, _, _, k_ke = _clebsch_pair_dot_and_norms(phi, w.tmp_d)
        kinetic_energy = act_ke ? convert(T, ldexp(ke_dot_s, k_ke - 1)) : zero(T)
    else
        kinetic_energy = convert(T, inv(convert(T, 2)) * LinearAlgebra.dot(phi, w.tmp_d))
    end

    LinearAlgebra.mul!(w.tmp_qR_f, fs_f.X0T, stilde)
    LinearAlgebra.mul!(w.st_q, w.tmp_qR_f, fs_f.Y0)

    m_q = w.m_q
    st_q = w.st_q
    V_q = model.V_q
    inv_R2_q = model.inv_R2_q
    W_w = fs_f.W_weighted
    gamma = model.gamma
    gm1 = gamma - one(T)
    log_gm1 = log(gm1)
    nanT = convert(T, NaN)
    Q_R, Q_Z = size(m_q)

    internal_energy = zero(T)
    min_m = m_q[1, 1]
    min_stilde = st_q[1, 1]
    min_density = m_q[1, 1] * inv_R2_q[1]
    min_temperature = if m_q[1, 1] > zero(T)
        exp(log_gm1 + log(V_q[1]) + gm1 * (st_q[1, 1] / m_q[1, 1] + log(m_q[1, 1])))
    else
        nanT
    end

    @inbounds for j in 1:Q_Z, i in 1:Q_R

        mv = m_q[i, j]
        stv = st_q[i, j]
        nv = mv * inv_R2_q[i]
        if mv > zero(T)
            s = stv / mv
            log_mv = log(mv)
            log_v = log(V_q[i])
            log_efac = gm1 * (s + log_mv)
            Tv = exp(log_gm1 + log_v + log_efac)
            uv = exp(log_v + log_mv + log_efac)
            internal_energy += W_w[i, j] * uv
        else
            Tv = nanT
            internal_energy += nanT
        end
        min_m = min(min_m, mv)
        min_stilde = min(min_stilde, stv)
        min_density = min(min_density, nv)
        min_temperature = min(min_temperature, Tv)
    end

    energy = convert(T, kinetic_energy + internal_energy)
    mass = convert(T, LinearAlgebra.dot(model.iota_free_mu, m))
    entropy = convert(T, LinearAlgebra.dot(model.iota_free_mu, stilde))

    _apply_mass!(w.tmp_f, w.tmp_f2, model.M_R_free_mu, model.M_Z_free_T, m)
    m_l2 = convert(T, LinearAlgebra.dot(m, w.tmp_f))
    m_stilde_cross = convert(T, LinearAlgebra.dot(stilde, w.tmp_f))
    _apply_mass!(w.tmp_f, w.tmp_f2, model.M_R_free_mu, model.M_Z_free_T, stilde)
    stilde_l2 = convert(T, LinearAlgebra.dot(stilde, w.tmp_f))

    return (;
        energy = energy,
        kinetic_energy = kinetic_energy,
        internal_energy = convert(T, internal_energy),
        mass = mass,
        entropy = entropy,
        m_l2 = m_l2,
        stilde_l2 = stilde_l2,
        m_stilde_cross = m_stilde_cross,
        min_density = convert(T, min_density),
        min_temperature = convert(T, min_temperature),
        min_m = convert(T, min_m),
        min_stilde = convert(T, min_stilde)
    )
end

function invariants(model::MetriplecticMHDClebsch{T}, u::AbstractVector) where {T}
    return _clebsch_common_invariants(model, u)
end

function invariants(model::MetriplecticMHDAugmentedClebsch{T}, u::AbstractVector) where {T}
    base = _clebsch_common_invariants(model, u)
    lay = model.layout
    w = model.work
    fs_f = model.space.dynamical.m
    a_c = field_view(u, lay, :a)
    b_c = field_view(u, lay, :b)

    _eval_free_grad!(w.q_buf1, w.q_buf2, w.tmp_qR_f, fs_f, a_c)
    _eval_free_grad!(w.q_buf3, w.q_buf4, w.tmp_qR_f, fs_f, b_c)

    aR = w.q_buf1
    aZ = w.q_buf2
    bR = w.q_buf3
    bZ = w.q_buf4
    R_q = model.R_q
    W_w = fs_f.W_weighted
    Q_R, Q_Z = size(aR)
    int_ab = zero(T)
    max_err = zero(T)
    @inbounds for j in 1:Q_Z, i in 1:Q_R

        ab_ij = R_q[i] * (aR[i, j] * bZ[i, j] - aZ[i, j] * bR[i, j])
        int_ab += W_w[i, j] * ab_ij
        err_ij = abs(ab_ij - one(T))
        max_err = max(max_err, err_ij)
    end
    mu_exact = (model.Z_max - model.Z_min) * _log_ratio(model.R_max, model.R_min)
    jac_mean = convert(T, int_ab / mu_exact)
    return merge(base, (;
        label_jacobian_mean = jac_mean,
        label_jacobian_error = convert(T, max_err)
    ))
end

# ---------------------------------------------------------------------------
# verify_structure hooks for Clebsch models
# ---------------------------------------------------------------------------

function _verify_bracket(model::_MetriplecticClebschModel{T}, atol::T, rtol::T) where {T}
    br = model.bracket
    sz = size(model.space.dynamical.m)
    a = Matrix{T}(undef, sz...)
    b = Matrix{T}(undef, sz...)
    c = Matrix{T}(undef, sz...)
    _det_fill!(a, UInt64(0x6d745f6272303031))
    _det_fill!(b, UInt64(0x6d745f6272303032))
    _det_fill!(c, UInt64(0x6d745f6272303033))
    out = Matrix{T}(undef, sz...)

    bracket!(out, br, b, c)
    t_abc = convert(T, LinearAlgebra.dot(a, out))
    bracket!(out, br, c, b)
    t_acb = convert(T, LinearAlgebra.dot(a, out))
    bracket!(out, br, a, c)
    t_bac = convert(T, LinearAlgebra.dot(b, out))
    bracket!(out, br, c, a)
    t_bca = convert(T, LinearAlgebra.dot(b, out))

    scale = max(abs(t_abc), abs(t_acb), abs(t_bac), abs(t_bca), one(T))
    max_abs = max(abs(t_abc + t_acb), abs(t_abc + t_bac), abs(t_abc - t_bca))
    ok = _check_tol(max_abs, scale, atol, rtol)
    return ok, convert(T, max_abs / scale)
end

function _verify_elliptic(
        model::_MetriplecticClebschModel{T}, u::Vector{T}, atol::T, rtol::T
) where {T}
    lay = model.layout
    fs_d = model.space.algebraic.phi
    sz_d = size(fs_d)
    w = model.work
    m = field_view(u, lay, :m)
    phi = field_view(u, lay, :phi)

    a = Matrix{T}(undef, sz_d...)
    b = Matrix{T}(undef, sz_d...)
    _det_fill!(a, UInt64(0x6d745f656c303031))
    _det_fill!(b, UInt64(0x6d745f656c303032))
    Sa = Matrix{T}(undef, sz_d...)
    Sb = Matrix{T}(undef, sz_d...)
    _mt_clebsch_apply_S_m!(Sa, model, m, a, w; add = false)
    _mt_clebsch_apply_S_m!(Sb, model, m, b, w; add = false)
    sym_abs = abs(convert(T, LinearAlgebra.dot(a, Sb)) -
                  convert(T, LinearAlgebra.dot(b, Sa)))
    sym_scale = max(
        convert(T, LinearAlgebra.norm(a) * LinearAlgebra.norm(Sb)),
        convert(T, LinearAlgebra.norm(b) * LinearAlgebra.norm(Sa)),
        one(T)
    )
    sym_ok = _check_tol(sym_abs, sym_scale, atol, rtol)
    sym_rel = sym_abs / sym_scale

    # Elliptic constraint residual ||S_m * phi - M_dir_mu * momentum_map(model, u)||
    vp = momentum_map(model, u)
    Sphi = Matrix{T}(undef, sz_d...)
    Mvp = Matrix{T}(undef, sz_d...)
    _mt_clebsch_apply_S_m!(Sphi, model, m, phi, w; add = false)
    _apply_mass!(Mvp, w.tmp_d, model.M_R_dir_mu, model.M_Z_dir_T, vp)
    constr_abs = convert(T, LinearAlgebra.norm(Sphi .- Mvp))
    constr_scale = max(
        convert(T, LinearAlgebra.norm(Sphi)),
        convert(T, LinearAlgebra.norm(Mvp))
    )
    constr_ok = iszero(constr_scale) ? iszero(constr_abs) :
                _check_tol(constr_abs, constr_scale, atol, rtol)
    constr_rel = iszero(constr_scale) ? constr_abs : constr_abs / constr_scale

    return sym_ok && constr_ok, convert(T, max(sym_rel, constr_rel))
end

function _verify_jvp(
        model::_MetriplecticClebschModel{T}, u::Vector{T}, atol::T, rtol::T
) where {T}
    n = length(u)
    lay = model.layout
    fs_f = model.space.dynamical.m
    m_mat = field_view(u, lay, :m)
    st_mat = field_view(u, lay, :stilde)
    m_q = fs_f.X0T * m_mat * fs_f.Y0
    st_q = fs_f.X0T * st_mat * fs_f.Y0
    min_m_q = minimum(m_q)
    if !(isfinite(min_m_q) && min_m_q > zero(T))
        return false, convert(T, NaN)
    end

    v = Vector{T}(undef, n)
    u_plus = Vector{T}(undef, n)
    u_minus = Vector{T}(undef, n)
    r_plus = Vector{T}(undef, n)
    r_minus = Vector{T}(undef, n)
    r_plus_half = Vector{T}(undef, n)
    r_minus_half = Vector{T}(undef, n)
    jv = Vector{T}(undef, n)

    u_norm = convert(T, LinearAlgebra.norm(u))
    r_target = min(convert(T, 0.05), sqrt(sqrt(eps(T))))
    h_base = iszero(u_norm) ? r_target : r_target * min(one(T), u_norm)
    gm1 = model.gamma - one(T)

    max_rel = zero(T)
    all_ok = true
    for k in 1:2
        _det_fill!(v, UInt64(0x6d68645f6a767000) + UInt64(k))
        v_norm = convert(T, LinearAlgebra.norm(v))
        if !iszero(v_norm)
            v ./= v_norm
        end
        dm_mat = field_view(v, lay, :m)
        dst_mat = field_view(v, lay, :stilde)
        dm_q = fs_f.X0T * dm_mat * fs_f.Y0
        dst_q = fs_f.X0T * dst_mat * fs_f.Y0
        max_ratio = zero(T)
        for idx in eachindex(m_q, st_q, dm_q, dst_q)
            mv = m_q[idx]
            ratio_m = abs(dm_q[idx]) / mv
            ratio_exp = gm1 * abs(dst_q[idx] - (st_q[idx] / mv) * dm_q[idx]) / mv
            ratio = max(ratio_m, ratio_exp)
            if ratio > max_ratio
                max_ratio = ratio
            end
        end
        h = iszero(max_ratio) ? h_base : min(h_base, r_target / max_ratio)
        if !(isfinite(h) && h > zero(T))
            return false, convert(T, NaN)
        end

        @. u_plus = u + h * v
        @. u_minus = u - h * v
        residual!(r_plus, model, u_plus)
        residual!(r_minus, model, u_minus)
        if !(all(isfinite, r_plus) && all(isfinite, r_minus))
            return false, convert(T, NaN)
        end

        h_half = h / T(2)
        use_rich = !iszero(h_half)
        if use_rich
            @. u_plus = u + h_half * v
            @. u_minus = u - h_half * v
            residual!(r_plus_half, model, u_plus)
            residual!(r_minus_half, model, u_minus)
            if !(all(isfinite, r_plus_half) && all(isfinite, r_minus_half))
                return false, convert(T, NaN)
            end
        end

        jvp!(jv, model, u, v)
        if !all(isfinite, jv)
            return false, convert(T, NaN)
        end

        # Compare (mult_h * h) * jv against the un-divided central/Richardson difference in
        # ldexp-normalized Float64 so subnormal h_half never overflows fd_scale to Inf.
        c_h = Float64(h)
        kh = exponent(c_h)
        h_mant = ldexp(c_h, -kh)
        mult_h = use_rich ? 6.0 : 2.0
        rho = use_rich ? (c_h / Float64(h_half)) : 0.0

        m_jv = Float64(maximum(abs, jv))
        m_r = max(Float64(maximum(abs, r_plus)), Float64(maximum(abs, r_minus)))
        if use_rich
            m_r = max(
                m_r,
                Float64(maximum(abs, r_plus_half)),
                Float64(maximum(abs, r_minus_half)))
        end
        if iszero(m_jv) && iszero(m_r)
            continue
        end

        kj = iszero(m_jv) ? 0 : exponent(m_jv)
        k_jv_prod = iszero(m_jv) ? typemin(Int) : (kh + kj)
        k_r = iszero(m_r) ? typemin(Int) : exponent(m_r)
        k_ref = max(k_jv_prod, k_r)
        dk_jv = k_jv_prod - k_ref
        jv_fac = mult_h * h_mant

        err2 = zero(Float64)
        jv2 = zero(Float64)
        fd2 = zero(Float64)
        rp2 = zero(Float64)
        rm2 = zero(Float64)
        rph2 = zero(Float64)
        rmh2 = zero(Float64)
        @inbounds for i in 1:n
            rp_s = ldexp(Float64(r_plus[i]), -k_ref)
            rm_s = ldexp(Float64(r_minus[i]), -k_ref)
            rp2 += rp_s * rp_s
            rm2 += rm_s * rm_s
            diff_full = rp_s - rm_s
            if use_rich
                rph_s = ldexp(Float64(r_plus_half[i]), -k_ref)
                rmh_s = ldexp(Float64(r_minus_half[i]), -k_ref)
                rph2 += rph_s * rph_s
                rmh2 += rmh_s * rmh_s
                fd_s = (4.0 * rho) * (rph_s - rmh_s) - diff_full
            else
                fd_s = diff_full
            end
            jv_s = iszero(m_jv) ? 0.0 :
                   ldexp(ldexp(Float64(jv[i]), -kj) * jv_fac, dk_jv)
            d_s = jv_s - fd_s
            err2 += d_s * d_s
            jv2 += jv_s * jv_s
            fd2 += fd_s * fd_s
        end

        abs_hat = sqrt(err2)
        fd_scale_hat = if use_rich
            s1 = 3.0 * (sqrt(rp2) + sqrt(rm2))
            s2 = (3.0 * rho) * (sqrt(rph2) + sqrt(rmh2))
            s_rich = (4.0 * rho) * (sqrt(rph2) + sqrt(rmh2)) + (sqrt(rp2) + sqrt(rm2))
            max(s1, s2, s_rich)
        else
            sqrt(rp2) + sqrt(rm2)
        end
        scale_hat = max(sqrt(jv2), sqrt(fd2), fd_scale_hat)
        rel_err = iszero(scale_hat) ? convert(T, abs_hat) : convert(T, abs_hat / scale_hat)
        step_ok = if !(isfinite(abs_hat) && isfinite(scale_hat))
            false
        elseif iszero(abs_hat)
            true
        elseif atol > zero(T) && ldexp(abs_hat / jv_fac, k_ref - kh) <= Float64(atol)
            true
        elseif scale_hat > 0.0
            rel_f = abs_hat / scale_hat
            isfinite(rel_f) && rel_f <= Float64(rtol)
        else
            false
        end
        all_ok &= step_ok
        max_rel = max(max_rel, rel_err)
    end
    return all_ok, convert(T, max_rel)
end

@inline function _clebsch_pair_dot_and_norms(
        A::AbstractArray, B::AbstractArray
)
    T = float(promote_type(eltype(A), eltype(B)))
    max_A = convert(T, maximum(abs, A))
    max_B = convert(T, maximum(abs, B))
    if iszero(max_A) || iszero(max_B)
        return false, zero(Float64), zero(Float64), zero(Float64), 0
    end
    kA = max(exponent(max_A), -exponent(floatmax(T)))
    kB = max(exponent(max_B), -exponent(floatmax(T)))
    sA = ldexp(one(T), -kA)
    sB = ldexp(one(T), -kB)
    dot_s = zero(Float64)
    sum_a2 = zero(Float64)
    sum_b2 = zero(Float64)
    @inbounds for idx in eachindex(A, B)
        a = Float64(convert(T, A[idx]) * sA)
        b = Float64(convert(T, B[idx]) * sB)
        dot_s += a * b
        sum_a2 += a * a
        sum_b2 += b * b
    end
    return true, dot_s, sqrt(sum_a2), sqrt(sum_b2), kA + kB
end

@inline function _clebsch_ke_quad(
        m_q::Matrix{T}, RW_u::Matrix{T}, p_R::Matrix{T}, p_Z::Matrix{T}
) where {T}
    if !(all(isfinite, m_q) && all(isfinite, p_R) && all(isfinite, p_Z))
        return convert(
            T, inv(convert(T, 2)) * sum(m_q .* RW_u .* (p_R .* p_R .+ p_Z .* p_Z)))
    end
    max_p = max(maximum(abs, p_R), maximum(abs, p_Z))
    if iszero(max_p)
        return zero(T)
    end
    kp = max(exponent(max_p), -exponent(floatmax(T)))
    sp = ldexp(one(T), -kp)
    ke_acc = zero(Float64)
    @inbounds for idx in eachindex(m_q, RW_u, p_R, p_Z)
        pr_s = Float64(p_R[idx] * sp)
        pz_s = Float64(p_Z[idx] * sp)
        ke_acc += Float64(m_q[idx]) * Float64(RW_u[idx]) * (pr_s * pr_s + pz_s * pz_s)
    end
    return convert(T, ldexp(ke_acc, 2 * kp - 1))
end

@noinline function _clebsch_rev_energy_rate(
        model::_MetriplecticClebschModel{T},
        u::Vector{T},
        r_rev::Vector{T},
        m_q::Matrix{T},
        st_q::Matrix{T},
        p_R::Matrix{T},
        p_Z::Matrix{T},
        atol::T,
        rtol::T
) where {T}
    lay = model.layout
    fs_f = model.space.dynamical.m
    fs_d = model.space.algebraic.phi
    br = model.bracket
    w = model.work
    sz_f = size(fs_f)
    nR_d, nZ_d = size(fs_d)

    # Evaluate quadrature loads independently of the residual workspace
    Q_R, Q_Z = size(m_q)
    q_hm_ref = Matrix{T}(undef, Q_R, Q_Z)
    q_T_ref = Matrix{T}(undef, Q_R, Q_Z)
    W_w = fs_f.W_weighted
    V_q = model.V_q
    half_R2_W_w = model.half_R2_W_w
    gamma = model.gamma
    gm1 = gamma - one(T)
    log_gm1 = log(gm1)
    g_over_gm1 = gamma / gm1
    nanT = convert(T, NaN)
    @inbounds for j in 1:Q_Z, i in 1:Q_R

        mv = m_q[i, j]
        stv = st_q[i, j]
        pr = p_R[i, j]
        pz = p_Z[i, j]
        if mv > zero(T)
            s = stv / mv
            Tv = exp(log_gm1 + log(V_q[i]) + gm1 * (s + log(mv)))
            much = iszero(Tv) ? zero(T) : (g_over_gm1 - s) * Tv
            w_ij = W_w[i, j]
            q_hm_ref[i, j] = w_ij * much - half_R2_W_w[i, j] * (pr * pr + pz * pz)
            q_T_ref[i, j] = w_ij * Tv
        else
            q_hm_ref[i, j] = nanT
            q_T_ref[i, j] = nanT
        end
    end
    load_hm_ref = fs_f.X0 * q_hm_ref * fs_f.Y0T
    load_T_ref = fs_f.X0 * q_T_ref * fs_f.Y0T

    m_dot = Matrix{T}(undef, sz_f...)
    st_dot = Matrix{T}(undef, sz_f...)
    SimpleSplines.mass_solve!(
        m_dot, model.M_free_mu, field_view(r_rev, lay, :m), w.work_free)
    SimpleSplines.mass_solve!(
        st_dot, model.M_free_mu, field_view(r_rev, lay, :stilde), w.work_free)

    phi = field_view(u, lay, :phi)
    if !(all(isfinite, load_hm_ref) && all(isfinite, load_T_ref) && all(isfinite, phi) &&
         all(isfinite, m_dot) && all(isfinite, st_dot))
        return false, nanT
    end

    # Accumulate per-term scaled inner products and Cauchy-Schwarz bounds so cancelling
    # or opposite-scale canonical bracket terms neither lose precision nor underestimate scale.
    dot_terms = Float64[]
    cs_terms = Float64[]
    k_terms = Int[]
    sizehint!(dot_terms, 10)
    sizehint!(cs_terms, 10)
    sizehint!(k_terms, 10)

    act_m, dm_s, na_m, nb_m, k_m = _clebsch_pair_dot_and_norms(load_hm_ref, m_dot)
    if act_m
        push!(dot_terms, dm_s)
        push!(cs_terms, na_m * nb_m)
        push!(k_terms, k_m)
    end
    act_s, ds_s, na_s, nb_s, k_s = _clebsch_pair_dot_and_norms(load_T_ref, st_dot)
    if act_s
        push!(dot_terms, ds_s)
        push!(cs_terms, na_s * nb_s)
        push!(k_terms, k_s)
    end

    q_dot = Matrix{T}(undef, sz_f...)
    p_dot = Matrix{T}(undef, sz_f...)
    br_tmp = Matrix{T}(undef, sz_f...)
    br_dir = @view br_tmp[2:(nR_d + 1), 2:(nZ_d + 1)]
    pairs = model isa MetriplecticMHDAugmentedClebsch ?
            ((:m, :alpha), (:stilde, :lambda), (:a, :pi_a), (:b, :pi_b)) :
            ((:m, :alpha), (:stilde, :lambda))
    for (qn, pn) in pairs
        q_mat = field_view(u, lay, qn)
        p_mat = field_view(u, lay, pn)
        if qn === :m
            q_dot_cur = m_dot
        elseif qn === :stilde
            q_dot_cur = st_dot
        else
            SimpleSplines.mass_solve!(
                q_dot, model.M_free_mu, field_view(r_rev, lay, qn), w.work_free)
            q_dot_cur = q_dot
        end
        SimpleSplines.mass_solve!(
            p_dot, model.M_free_mu, field_view(r_rev, lay, pn), w.work_free)
        bracket!(br_tmp, br, q_dot_cur, p_mat)
        all(isfinite, br_dir) || return false, nanT
        act1, d1_s, na1, nb1, k1 = _clebsch_pair_dot_and_norms(phi, br_dir)
        if act1
            push!(dot_terms, d1_s)
            push!(cs_terms, na1 * nb1)
            push!(k_terms, k1)
        end
        bracket!(br_tmp, br, q_mat, p_dot)
        all(isfinite, br_dir) || return false, nanT
        act2, d2_s, na2, nb2, k2 = _clebsch_pair_dot_and_norms(phi, br_dir)
        if act2
            push!(dot_terms, d2_s)
            push!(cs_terms, na2 * nb2)
            push!(k_terms, k2)
        end
    end

    isempty(k_terms) && return true, zero(T)

    kmax = maximum(k_terms)
    sum_signed = zero(Float64)
    sum_abs = zero(Float64)
    sum_cs = zero(Float64)
    @inbounds for idx in eachindex(dot_terms, cs_terms, k_terms)
        dk = k_terms[idx] - kmax
        t_i = ldexp(dot_terms[idx], dk)
        sum_signed += t_i
        sum_abs += abs(t_i)
        sum_cs += ldexp(cs_terms[idx], dk)
    end

    e_rate_hat = convert(T, abs(sum_signed))
    e_scale_hat = convert(T, max(sum_abs, sum_cs))
    e_ok = _check_scaled_tol(e_rate_hat, e_scale_hat, ldexp(1.0, kmax), atol, rtol)
    e_rel = convert(T, e_rate_hat / e_scale_hat)
    return e_ok, e_rel
end

@inline function _clebsch_check_second_law(
        s_signed::T, s_scale::T, atol::T, rtol::T
) where {T}
    if !isfinite(s_signed)
        return false, convert(T, NaN)
    elseif s_signed < zero(T)
        s_neg = abs(s_signed)
        s_ok = _check_tol(s_neg, s_scale, atol, rtol)
        s_rel = iszero(s_scale) ? s_neg : convert(T, s_neg / s_scale)
        return s_ok, s_rel
    else
        return true, zero(T)
    end
end

function _verify_invariants(
        model::_MetriplecticClebschModel{T}, u::Vector{T}, atol::T, rtol::T
) where {T}
    lay = model.layout
    fs_f = model.space.dynamical.m
    fs_d = model.space.algebraic.phi
    n = state_length(model)
    w = model.work
    sz_f = size(fs_f)

    m = field_view(u, lay, :m)
    stilde = field_view(u, lay, :stilde)
    phi = field_view(u, lay, :phi)

    # 1. Quadrature consistency of invariants
    iu = invariants(model, u)
    m_q = fs_f.X0T * m * fs_f.Y0
    st_q = fs_f.X0T * stilde * fs_f.Y0
    p_R = fs_d.X1T * phi * fs_d.Y0
    p_Z = fs_d.X0T * phi * fs_d.Y1
    W_w = fs_f.W_weighted

    mass_quad = convert(T, sum(W_w .* m_q))
    ent_quad = convert(T, sum(W_w .* st_q))
    ml2_quad = convert(T, sum(W_w .* (m_q .* m_q)))
    sl2_quad = convert(T, sum(W_w .* (st_q .* st_q)))
    ms_quad = convert(T, sum(W_w .* (m_q .* st_q)))
    ke_quad = _clebsch_ke_quad(m_q, model.RW_u, p_R, p_Z)

    ke_abs = abs(iu.kinetic_energy - ke_quad)
    ke_scale = max(abs(iu.kinetic_energy), abs(ke_quad))
    ke_ok = iszero(ke_scale) ? iszero(ke_abs) : _check_tol(ke_abs, ke_scale, atol, rtol)
    ke_rel = iszero(ke_scale) ? ke_abs : ke_abs / ke_scale

    m_q_abs = abs(iu.mass - mass_quad)
    m_q_scale = max(abs(iu.mass), abs(mass_quad), one(T))
    s_q_abs = abs(iu.entropy - ent_quad)
    s_q_scale = max(abs(iu.entropy), abs(ent_quad), one(T))
    ml2_q_abs = abs(iu.m_l2 - ml2_quad)
    ml2_q_scale = max(abs(iu.m_l2), abs(ml2_quad), one(T))
    sl2_q_abs = abs(iu.stilde_l2 - sl2_quad)
    sl2_q_scale = max(abs(iu.stilde_l2), abs(sl2_quad), one(T))
    ms_q_abs = abs(iu.m_stilde_cross - ms_quad)
    ms_q_scale = max(abs(iu.m_stilde_cross), abs(ms_quad), one(T))

    ab_q_ok = true
    if model isa MetriplecticMHDAugmentedClebsch
        a_c = field_view(u, lay, :a)
        b_c = field_view(u, lay, :b)
        a_R = fs_f.X1T * a_c * fs_f.Y0
        a_Z = fs_f.X0T * a_c * fs_f.Y1
        b_R = fs_f.X1T * b_c * fs_f.Y0
        b_Z = fs_f.X0T * b_c * fs_f.Y1
        ab_quad = zero(T)
        Q_R, Q_Z = size(a_R)
        @inbounds for j in 1:Q_Z, i in 1:Q_R

            ab_quad += W_w[i, j] * model.R_q[i] *
                       (a_R[i, j] * b_Z[i, j] - a_Z[i, j] * b_R[i, j])
        end
        mu_exact = (model.Z_max - model.Z_min) * _log_ratio(model.R_max, model.R_min)
        jac_quad = convert(T, ab_quad / mu_exact)
        ab_abs = abs(iu.label_jacobian_mean - jac_quad)
        ab_scale = max(abs(iu.label_jacobian_mean), abs(jac_quad), one(T))
        ab_q_ok = _check_tol(ab_abs, ab_scale, atol, rtol)
    end

    quad_ok = ke_ok && ab_q_ok &&
              _check_tol(m_q_abs, m_q_scale, atol, rtol) &&
              _check_tol(s_q_abs, s_q_scale, atol, rtol) &&
              _check_tol(ml2_q_abs, ml2_q_scale, atol, rtol) &&
              _check_tol(sl2_q_abs, sl2_q_scale, atol, rtol) &&
              _check_tol(ms_q_abs, ms_q_scale, atol, rtol)

    # 2. Semi-discrete residuals (full and pure reversible) and T-parity
    is_ideal = !(model isa MetriplecticMHDAugmentedClebsch) || model.dissipation === nothing
    unpinned = !(model isa MetriplecticMHDAugmentedClebsch) ||
               !_metriplectic_pin_wall(model)

    r = Vector{T}(undef, n)
    residual!(r, model, u)
    r_rev = if is_ideal
        r
    else
        rv = Vector{T}(undef, n)
        _aug_rev_residual!(rv, model.geom, lay, model.bracket, u, w, false, T)
        rv
    end

    u_rev = time_reversal(model, u)
    r_rev_u = Vector{T}(undef, n)
    if is_ideal
        residual!(r_rev_u, model, u_rev)
    else
        _aug_rev_residual!(r_rev_u, model.geom, lay, model.bracket, u_rev, w, false, T)
    end
    Tr_rev = Vector{T}(undef, n)
    time_reversal!(Tr_rev, model, r_rev)
    n_dyn = n - length(phi)
    tp_abs = convert(T, LinearAlgebra.norm(view(Tr_rev, 1:n_dyn) .+ view(r_rev_u, 1:n_dyn)))
    tp_scale = max(
        convert(T, LinearAlgebra.norm(view(r_rev, 1:n_dyn))),
        convert(T, LinearAlgebra.norm(view(r_rev_u, 1:n_dyn))),
        one(T))
    tp_ok = _check_tol(tp_abs, tp_scale, atol, rtol)
    tp_rel = tp_abs / tp_scale

    if !is_ideal && unpinned
        r_full_u = Vector{T}(undef, n)
        residual!(r_full_u, model, u_rev)
        r_diss = r .- r_rev
        r_diss_u = r_full_u .- r_rev_u
        Tr_diss = Vector{T}(undef, n)
        time_reversal!(Tr_diss, model, r_diss)
        tpd_abs = convert(
            T, LinearAlgebra.norm(view(Tr_diss, 1:n_dyn) .- view(r_diss_u, 1:n_dyn)))
        tpd_scale = max(
            convert(T, LinearAlgebra.norm(view(r_diss, 1:n_dyn))),
            convert(T, LinearAlgebra.norm(view(r_diss_u, 1:n_dyn))),
            one(T))
        tp_ok &= _check_tol(tpd_abs, tpd_scale, atol, rtol)
        tp_rel = max(tp_rel, tpd_abs / tpd_scale)
    end

    # 3. Semi-discrete canonical energy rate dH_rev/dt = 0 (exact for all states; full dH/dt
    #    when ideal), plus mass conservation, entropy law, and ideal Casimir rates.
    e_ok, e_rel = _clebsch_rev_energy_rate(
        model, u, r_rev, m_q, st_q, p_R, p_Z, atol, rtol)

    r_m = field_view(r, lay, :m)
    r_st = field_view(r, lay, :stilde)

    m_ok = true
    m_rel = zero(T)
    s_ok = true
    s_rel = zero(T)
    ml2_ok = true
    ml2_rel = zero(T)
    sl2_ok = true
    sl2_rel = zero(T)
    ms_ok = true
    ms_rel = zero(T)

    if unpinned
        m_dot = Matrix{T}(undef, sz_f...)
        SimpleSplines.mass_solve!(m_dot, model.M_free_mu, r_m, w.work_free)
        m_rate = abs(convert(T, LinearAlgebra.dot(model.iota_free_mu, m_dot)))
        m_scale = max(
            convert(T, LinearAlgebra.norm(model.iota_free_mu) * LinearAlgebra.norm(m_dot)),
            convert(T, LinearAlgebra.norm(r_m)))
        m_ok = iszero(m_scale) ? iszero(m_rate) : _check_tol(m_rate, m_scale, atol, rtol)
        m_rel = iszero(m_scale) ? m_rate : m_rate / m_scale

        st_dot = Matrix{T}(undef, sz_f...)
        SimpleSplines.mass_solve!(st_dot, model.M_free_mu, r_st, w.work_free)
        s_signed = convert(T, LinearAlgebra.dot(model.iota_free_mu, st_dot))
        s_scale = max(
            convert(T, LinearAlgebra.norm(model.iota_free_mu) * LinearAlgebra.norm(st_dot)),
            convert(T, LinearAlgebra.norm(r_st)))
        if is_ideal
            s_rate = abs(s_signed)
            s_ok = iszero(s_scale) ? iszero(s_rate) :
                   _check_tol(s_rate, s_scale, atol, rtol)
            s_rel = iszero(s_scale) ? s_rate : s_rate / s_scale

            if !(all(isfinite, m) && all(isfinite, r_m))
                ml2_ok = false
                ml2_rel = convert(T, NaN)
            else
                act_ml2, dm_l2, na_ml2, nb_ml2, k_ml2 = _clebsch_pair_dot_and_norms(m, r_m)
                if act_ml2
                    ml2_rate_hat = convert(T, abs(dm_l2))
                    ml2_scale_hat = convert(T, max(abs(dm_l2), na_ml2 * nb_ml2))
                    ml2_ok = _check_scaled_tol(
                        ml2_rate_hat, ml2_scale_hat, ldexp(1.0, k_ml2 + 1), atol, rtol)
                    ml2_rel = convert(T, ml2_rate_hat / ml2_scale_hat)
                end
            end

            if !(all(isfinite, stilde) && all(isfinite, r_st))
                sl2_ok = false
                sl2_rel = convert(T, NaN)
            else
                act_sl2, ds_l2, na_sl2, nb_sl2, k_sl2 = _clebsch_pair_dot_and_norms(
                    stilde, r_st)
                if act_sl2
                    sl2_rate_hat = convert(T, abs(ds_l2))
                    sl2_scale_hat = convert(T, max(abs(ds_l2), na_sl2 * nb_sl2))
                    sl2_ok = _check_scaled_tol(
                        sl2_rate_hat, sl2_scale_hat, ldexp(1.0, k_sl2 + 1), atol, rtol)
                    sl2_rel = convert(T, sl2_rate_hat / sl2_scale_hat)
                end
            end

            if !(all(isfinite, m) && all(isfinite, stilde) &&
                 all(isfinite, r_m) && all(isfinite, r_st))
                ms_ok = false
                ms_rel = convert(T, NaN)
            else
                act_ms1, d_ms1, na_ms1, nb_ms1, k_ms1 = _clebsch_pair_dot_and_norms(
                    stilde, r_m)
                act_ms2, d_ms2, na_ms2, nb_ms2, k_ms2 = _clebsch_pair_dot_and_norms(
                    m, r_st)
                if act_ms1 || act_ms2
                    kmax_ms = (act_ms1 && act_ms2) ? max(k_ms1, k_ms2) :
                              (act_ms1 ? k_ms1 : k_ms2)
                    t_ms1 = act_ms1 ? ldexp(d_ms1, k_ms1 - kmax_ms) : zero(Float64)
                    t_ms2 = act_ms2 ? ldexp(d_ms2, k_ms2 - kmax_ms) : zero(Float64)
                    s_ms1 = act_ms1 ? ldexp(na_ms1 * nb_ms1, k_ms1 - kmax_ms) :
                            zero(Float64)
                    s_ms2 = act_ms2 ? ldexp(na_ms2 * nb_ms2, k_ms2 - kmax_ms) :
                            zero(Float64)
                    ms_rate_hat = convert(T, abs(t_ms1 + t_ms2))
                    ms_scale_hat = convert(
                        T, max(abs(t_ms1) + abs(t_ms2), s_ms1 + s_ms2))
                    ms_ok = _check_scaled_tol(
                        ms_rate_hat, ms_scale_hat, ldexp(1.0, kmax_ms), atol, rtol)
                    ms_rel = convert(T, ms_rate_hat / ms_scale_hat)
                end
            end
        else
            # Second Law: instantaneous entropy production dS/dt >= 0 (within tolerance)
            s_ok, s_rel = _clebsch_check_second_law(s_signed, s_scale, atol, rtol)
        end
    end

    all_ok = quad_ok && tp_ok && e_ok && m_ok && s_ok && ml2_ok && sl2_ok && ms_ok
    errs = (;
        energy = convert(T, max(ke_rel, e_rel)),
        mass = convert(T, max(m_q_abs / m_q_scale, m_rel)),
        entropy = convert(T, max(s_q_abs / s_q_scale, s_rel)),
        m_l2 = convert(T, max(ml2_q_abs / ml2_q_scale, ml2_rel)),
        stilde_l2 = convert(T, max(sl2_q_abs / sl2_q_scale, sl2_rel)),
        m_stilde_cross = convert(T, max(ms_q_abs / ms_q_scale, ms_rel)),
        t_parity = convert(T, tp_rel)
    )
    return all_ok, errs
end

# ---------------------------------------------------------------------------
# Blob initial condition constructors for Clebsch models
# ---------------------------------------------------------------------------

function _validate_mt_clebsch_amp(fn::String, name::String, val, ::Type{T}) where {T}
    if !(val isa Real) || val isa Bool || !isfinite(val)
        throw(ArgumentError(
            "$fn: $name must be a finite Real (not Bool), got $(repr(val))"))
    end
    v = convert(T, val)
    isfinite(v) || throw(ArgumentError(
        "$fn: $name must be a finite Real representable in $T, got $(repr(val))"))
    return v
end

function _project_mt_clebsch_blobs!(
        m_c::AbstractMatrix{T},
        st_c::AbstractMatrix{T},
        model::_MetriplecticClebschModel{T},
        parsed::Vector{NTuple{5, T}};
        fn::String = "blob_metriplectic_mhd",
        fallback_lumped::Bool = true
) where {T}
    fs_f = model.space.dynamical.m
    w = model.work
    R_q = model.R_q
    Z_q = model.Z_q
    W_w = fs_f.W_weighted
    Q_R, Q_Z = length(R_q), length(Z_q)
    n_bg = model.n_bg
    T_bg = model.T_bg
    gamma = model.gamma

    m_load_q = Matrix{T}(undef, Q_R, Q_Z)
    st_load_q = Matrix{T}(undef, Q_R, Q_Z)
    for j in 1:Q_Z, i in 1:Q_R

        r = R_q[i]
        z = Z_q[j]
        n_val = n_bg
        T_val = T_bg
        for (Rk, Zk, wk, Ank, ATk) in parsed
            g = _scaled_gaussian(r, z, Rk, Zk, wk)
            n_val += Ank * g
            T_val += ATk * g
        end
        if !(isfinite(n_val) && n_val > zero(T))
            throw(ArgumentError(
                "$fn: density n(R, Z) must be strictly positive everywhere on the domain, got $n_val"))
        end
        if !(isfinite(T_val) && T_val > zero(T))
            throw(ArgumentError(
                "$fn: temperature T(R, Z) must be strictly positive everywhere on the domain, got $T_val"))
        end
        m_val, st_val = _physical_to_entropy_vars(n_val, T_val, r, gamma)
        if !(isfinite(m_val) && m_val > zero(T) && isfinite(st_val))
            throw(ArgumentError("$fn: blob state overflows $T at (R, Z) = ($r, $z)"))
        end
        w_ij = W_w[i, j]
        m_load_q[i, j] = m_val * w_ij
        st_load_q[i, j] = st_val * w_ij
    end

    m_rhs = fs_f.X0 * m_load_q * fs_f.Y0T
    st_rhs = fs_f.X0 * st_load_q * fs_f.Y0T
    SimpleSplines.mass_solve!(m_c, model.M_free_mu, m_rhs, w.work_free)
    SimpleSplines.mass_solve!(st_c, model.M_free_mu, st_rhs, w.work_free)

    if fallback_lumped
        LinearAlgebra.mul!(w.tmp_qR_f, fs_f.X0T, m_c)
        LinearAlgebra.mul!(w.m_q, w.tmp_qR_f, fs_f.Y0)
        if minimum(m_c) <= zero(T) || minimum(w.m_q) <= zero(T)
            iota = model.iota_free_mu
            @inbounds for idx in eachindex(m_c, m_rhs, iota)
                m_c[idx] = m_rhs[idx] / iota[idx]
            end
        end
    end
    return nothing
end

function _project_smooth_clebsch_mode!(
        dst::AbstractMatrix{T},
        model::_MetriplecticClebschModel{T},
        amp::T,
        mode::Int
) where {T}
    iszero(amp) && return dst
    fs_f = model.space.dynamical.m
    w = model.work
    R_q = model.R_q
    Z_q = model.Z_q
    W_w = fs_f.W_weighted
    Q_R, Q_Z = length(R_q), length(Z_q)
    L_R = model.R_max - model.R_min
    L_Z = model.Z_max - model.Z_min
    pi_T = convert(T, π)
    two = convert(T, 2)

    q_buf = Matrix{T}(undef, Q_R, Q_Z)
    for j in 1:Q_Z, i in 1:Q_R

        xiR = (R_q[i] - model.R_min) / L_R
        xiZ = (Z_q[j] - model.Z_min) / L_Z
        val = if mode == 1
            sin(pi_T * xiR) * cos(pi_T * xiZ)
        elseif mode == 2
            cos(pi_T * xiR) * sin(pi_T * xiZ)
        elseif mode == 3
            sin(two * pi_T * xiR) * sin(pi_T * xiZ)^2
        else
            sin(pi_T * xiR)^2 * cos(two * pi_T * xiZ)
        end
        q_buf[i, j] = (amp * val) * W_w[i, j]
    end
    SimpleSplines.mass_solve!(dst, model.M_free_mu, fs_f.X0 * q_buf * fs_f.Y0T, w.work_free)
    return dst
end

@doc raw"""
    blob_metriplectic_mhd(model::MetriplecticMHDClebsch{T};
                          blobs = ((convert(T, 9.85), zero(T), convert(T, 0.08), one(T), convert(T, 20.0)),),
                          alpha0 = zero(T),
                          lambda0 = zero(T)) -> Vector{T}

Construct a flat initial state vector `(m, stilde, alpha, lambda, phi)` for
[`MetriplecticMHDClebsch`](@ref) with Gaussian density and temperature blobs above
`(n_bg, T_bg)`, smooth Clebsch momentum amplitudes `alpha0` and `lambda0`, and exact
streamfunction projection via [`project_constraints!`](@ref). Starting from rest
(`alpha0 = lambda0 = 0`) yields exact ``\Phi = 0``.
"""
function blob_metriplectic_mhd(
        model::MetriplecticMHDClebsch{T};
        blobs = ((
            convert(T, 9.85), zero(T), convert(T, 0.08), one(T), convert(T, 20.0)),),
        alpha0 = zero(T),
        lambda0 = zero(T)
) where {T}
    parsed = _parse_mt_blobs(blobs, T; fn = "blob_metriplectic_mhd")
    al0 = _validate_mt_clebsch_amp("blob_metriplectic_mhd", "alpha0", alpha0, T)
    la0 = _validate_mt_clebsch_amp("blob_metriplectic_mhd", "lambda0", lambda0, T)

    lay = model.layout
    u = zeros(T, state_length(model))
    _project_mt_clebsch_blobs!(
        field_view(u, lay, :m), field_view(u, lay, :stilde), model, parsed;
        fn = "blob_metriplectic_mhd", fallback_lumped = true)
    _project_smooth_clebsch_mode!(field_view(u, lay, :alpha), model, al0, 1)
    _project_smooth_clebsch_mode!(field_view(u, lay, :lambda), model, la0, 2)
    project_constraints!(u, model)
    return u
end

@doc raw"""
    blob_metriplectic_mhd(model::MetriplecticMHDAugmentedClebsch{T};
                          blobs = ((convert(T, 9.85), zero(T), convert(T, 0.08), one(T), convert(T, 20.0)),),
                          phi0 = zero(T),
                          alpha0 = zero(T),
                          lambda0 = zero(T),
                          pi_a0 = zero(T),
                          pi_b0 = zero(T),
                          axis = nothing) -> Vector{T}

Construct a flat initial state vector `(m, stilde, a, b, alpha, lambda, pi_a, pi_b, phi)` for
[`MetriplecticMHDAugmentedClebsch`](@ref) initialized with endpoint-pinned canonical Lin labels
``(a, b) = (\ln(R / R_{\min}), Z)`` (domain-averaged ``\{a, b\} = 1`` to
floating-point/spline-solve accuracy; pointwise `label_jacobian_error` reflects B-spline
approximation accuracy of ``\ln(R / R_{\min})``) and Gaussian
density and temperature blobs above `(n_bg, T_bg)`. Under `wall_bc === :dirichlet`, pins `m`
boundary DOFs to their wall lift when [`OnsagerDiffusion`](@ref) has `D != 0` and pins `stilde`
boundary DOFs when [`OnsagerDiffusion`](@ref) has `kappa != 0` (either standalone or inside
[`CompositeDissipation`](@ref); with `dissipation = nothing` or viscosity-only dissipation, both
remain unpinned), then projects ``\Phi`` via [`project_constraints!`](@ref).

Two mutually exclusive modes initialize the Lin-label momenta ``(\pi_a, \pi_b)``:

- `phi0 == 0` (default): projects smooth modes with amplitudes `pi_a0` and `pi_b0`; passing a
  non-`nothing` `axis` throws `ArgumentError`. Starting from rest (`phi0 = alpha0 = lambda0 =
  pi_a0 = pi_b0 = 0`) yields exact ``\Phi = 0``.
- `phi0 != 0`: reconstructs ``(\pi_a, \pi_b)`` along `axis` (`:Z` when `axis === nothing`,
  or `:R`) so that the total canonical vorticity matches the target streamfunction mode of
  amplitude `phi0`; passing nonzero `pi_a0` or `pi_b0` alongside nonzero `phi0` throws
  `ArgumentError`.
"""
function blob_metriplectic_mhd(
        model::MetriplecticMHDAugmentedClebsch{T};
        blobs = ((
            convert(T, 9.85), zero(T), convert(T, 0.08), one(T), convert(T, 20.0)),),
        phi0 = zero(T),
        alpha0 = zero(T),
        lambda0 = zero(T),
        pi_a0 = zero(T),
        pi_b0 = zero(T),
        axis = nothing
) where {T}
    if axis !== nothing && axis !== :Z && axis !== :R
        throw(ArgumentError(
            "blob_metriplectic_mhd: axis must be nothing, :Z, or :R, got $(repr(axis))"))
    end
    parsed = _parse_mt_blobs(blobs, T; fn = "blob_metriplectic_mhd")
    p0 = _validate_mt_clebsch_amp("blob_metriplectic_mhd", "phi0", phi0, T)
    al0 = _validate_mt_clebsch_amp("blob_metriplectic_mhd", "alpha0", alpha0, T)
    la0 = _validate_mt_clebsch_amp("blob_metriplectic_mhd", "lambda0", lambda0, T)
    pa0 = _validate_mt_clebsch_amp("blob_metriplectic_mhd", "pi_a0", pi_a0, T)
    pb0 = _validate_mt_clebsch_amp("blob_metriplectic_mhd", "pi_b0", pi_b0, T)

    if !iszero(p0) && (!iszero(pa0) || !iszero(pb0))
        throw(ArgumentError(
            "blob_metriplectic_mhd: phi0 cannot be combined with nonzero pi_a0 or pi_b0, " *
            "got phi0 = $p0, pi_a0 = $pa0, pi_b0 = $pb0"))
    end
    if iszero(p0) && axis !== nothing
        throw(ArgumentError(
            "blob_metriplectic_mhd: axis applies only when phi0 != 0, got phi0 = $p0 and axis = $(repr(axis))"))
    end

    lay = model.layout
    u = zeros(T, state_length(model))
    m_c = field_view(u, lay, :m)
    st_c = field_view(u, lay, :stilde)
    _project_mt_clebsch_blobs!(
        m_c, st_c, model, parsed; fn = "blob_metriplectic_mhd", fallback_lumped = true)
    if _metriplectic_pin_wall_m(model)
        _mt_pin_boundary!(m_c, model.space.dynamical.m.lift)
    end
    if _metriplectic_pin_wall_stilde(model)
        _mt_pin_boundary!(st_c, model.space.dynamical.stilde.lift)
    end

    copyto!(field_view(u, lay, :a), model.a_init)
    copyto!(field_view(u, lay, :b), model.b_init)

    al_c = field_view(u, lay, :alpha)
    la_c = field_view(u, lay, :lambda)
    pia_c = field_view(u, lay, :pi_a)
    pib_c = field_view(u, lay, :pi_b)
    _project_smooth_clebsch_mode!(al_c, model, al0, 1)
    _project_smooth_clebsch_mode!(la_c, model, la0, 2)

    if !iszero(p0)
        # Reconstruct (pi_a, pi_b) so that {m, alpha} + {stilde, lambda} + {a, pi_a} + {b, pi_b}
        # matches the canonical vorticity of phi_target = phi0 * sin(pi*xi_R) * sin(pi*xi_Z).
        fs_d = model.space.algebraic.phi
        w = model.work
        R_q = model.R_q
        Z_q = model.Z_q
        Q_R, Q_Z = length(R_q), length(Z_q)
        L_R = model.R_max - model.R_min
        L_Z = model.Z_max - model.Z_min
        pi_T = convert(T, π)
        phi_load_q = Matrix{T}(undef, Q_R, Q_Z)
        for j in 1:Q_Z, i in 1:Q_R

            sR = sin(pi_T * (R_q[i] - model.R_min) / L_R)
            sZ = sin(pi_T * (Z_q[j] - model.Z_min) / L_Z)
            phi_load_q[i, j] = (p0 * sR * sZ) * fs_d.W_weighted[i, j]
        end
        phi_t = Matrix{T}(undef, size(fs_d)...)
        SimpleSplines.mass_solve!(
            phi_t, model.M_dir_mu, fs_d.X0 * phi_load_q * fs_d.Y0T, w.work_dir)
        _mt_clebsch_apply_S_m!(w.tmp_d, model, m_c, phi_t, w; add = false)
        bracket!(w.br_acc, model.bracket, m_c, al_c)
        bracket!(w.br_out, model.bracket, st_c, la_c)
        nR_d, nZ_d = size(w.tmp_d)
        @inbounds for j in 1:nZ_d, i in 1:nR_d

            w.tmp_d[i, j] -= (w.br_acc[i + 1, j + 1] + w.br_out[i + 1, j + 1])
        end
        vp_res = w.tmp_d2
        SimpleSplines.mass_solve!(vp_res, model.M_dir_mu, w.tmp_d, w.work_dir)
        axis_eff = axis === nothing ? :Z : axis
        _reconstruct_label_momenta_from_varpi_res!(pia_c, pib_c, vp_res, model, axis_eff)
    else
        _project_smooth_clebsch_mode!(pia_c, model, pa0, 3)
        _project_smooth_clebsch_mode!(pib_c, model, pb0, 4)
    end

    project_constraints!(u, model)
    return u
end
