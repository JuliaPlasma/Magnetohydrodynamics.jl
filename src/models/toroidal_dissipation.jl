# Composable axisymmetric dissipation operator (ToroidalMHDDissipation) for ToroidalMHDPotential:
# weak 1st-derivative particle diffusion (D * Delta n), heat conduction (chi * Delta T),
# momentum correction (+L[v * D * Delta n]), symmetric PSD viscosity B_eta, and
# wall-Dirichlet boundary-DOF pinning helpers.

@doc raw"""
    ToroidalMHDDissipation(D, eta, chi)
    ToroidalMHDDissipation(; D = 0.0, eta = 0.0, chi = 0.0)
    ToroidalMHDDissipation{T}(D, eta, chi)

Composable axisymmetric dissipation operator for [`ToroidalMHDPotential`](@ref) parameterized by
non-negative particle diffusivity ``D \ge 0``, kinematic viscosity ``\eta \ge 0``, and
thermal diffusivity ``\chi \ge 0``.

When attached via `ToroidalMHDPotential(...; dissipation = ToroidalMHDDissipation(D, eta, chi))`:

- **Particle diffusion (``D > 0``):** adds weak 1st-derivative axisymmetric diffusion
  ``(r_m^{\mathrm{diff}})_I = -D \int_\Omega R(\nabla\psi_I \cdot \nabla n)\,dR\,dZ``
  (``n = m R^{-2}``) on interior DOFs of ``m``, pins boundary DOFs of ``m`` to
  `model.space.dynamical.m.lift`, and adds the momentum correction
  ``r_\zeta^{\mathrm{mom}} = -\mathbb{S}_{\hat{\dot{m}}_{\mathrm{diff}}}\hat{\Phi}``
  with ``\hat{\dot{m}}_{\mathrm{diff}} = \mathrm{pad}_{\mathrm{dir}}(\mathbb{M}_{\mu,\mathrm{dir}}^{-1}(r_m^{\mathrm{diff}})_{\mathrm{int}})``
  so pure particle diffusion leaves ``\dot{\Phi}_{\mathrm{diff}} = 0`` to machine precision.
- **Heat conduction (``\chi > 0``):** adds weak axisymmetric conduction
  ``(r_\sigma^{\mathrm{cond}})_I = -\chi \int_\Omega [R^{2\gamma-1}(\nabla\psi_I \cdot \nabla T) + (2\gamma-2) R^{2\gamma-2}\psi_I\partial_R T]\,dR\,dZ``
  (``T = (\sigma / m) R^{2-2\gamma}``) on interior DOFs of ``\sigma`` and pins boundary DOFs
  of ``\sigma`` to `model.space.dynamical.sigma.lift`. Non-positive density ``m \le 0`` is
  never clamped and propagates `NaN`/`Inf` into `NONFINITE` solver status.
- **Viscosity (``\eta > 0``):** adds the symmetric positive-semidefinite 4th-order operator
  ``r_\zeta^{\mathrm{visc}} = +\mathbb{B}_\eta \hat{\Phi}`` with
  ``\mathbb{B}_\eta = \eta\,\mathbb{S}_1\,\mathbb{M}_{R^3,\mathrm{dir}}^{-1}\,\mathbb{S}_1``
  on `Dirichlet()` DOFs of ``\zeta``, satisfying ``\dot{K}_{\mathrm{visc}} = -\hat{\Phi}^\top \mathbb{B}_\eta \hat{\Phi} \le 0``.

Setting ``D = \eta = \chi = 0`` short-circuits dissipation evaluation with zero dissipation
workspace allocated and matches ideal [`ToroidalMHDPotential`](@ref) bit-for-bit.
"""
struct ToroidalMHDDissipation{T <: AbstractFloat} <: AbstractDissipation
    D::T
    eta::T
    chi::T
    function ToroidalMHDDissipation{T}(D, eta, chi) where {T <: AbstractFloat}
        isconcretetype(T) || throw(ArgumentError(
            "ToroidalMHDDissipation: type parameter T must be a concrete AbstractFloat type, got $T"))
        D_T = _validate_toroidal_diss_coeff("ToroidalMHDDissipation", "D", D, T)
        eta_T = _validate_toroidal_diss_coeff("ToroidalMHDDissipation", "eta", eta, T)
        chi_T = _validate_toroidal_diss_coeff("ToroidalMHDDissipation", "chi", chi, T)
        return new{T}(D_T, eta_T, chi_T)
    end
end

function _validate_toroidal_diss_coeff(
        owner::String, name::String, @nospecialize(val), ::Type{T}
) where {T <: AbstractFloat}
    if !(val isa Real) || val isa Bool || !isfinite(val) || val < 0
        throw(ArgumentError(
            "$owner: $name must be a finite Real >= 0 (not Bool), got $(repr(val))"))
    end
    val_f = val isa AbstractFloat ? val : float(val)
    if !(val_f isa AbstractFloat)
        throw(ArgumentError(
            "$owner: float($name) must be an AbstractFloat, got $(typeof(val_f)) for $name = $(repr(val))"))
    end
    val_T = convert(T, val)
    isfinite(val_T) || throw(ArgumentError(
        "$owner: $name overflows in $T for $name = $(repr(val))"))
    if val > 0 && iszero(val_T)
        throw(ArgumentError(
            "$owner: positive $name underflows to zero in $T for $name = $(repr(val))"))
    end
    return iszero(val_T) ? zero(T) : val_T
end

function _promote_toroidal_diss_arg(name::String, @nospecialize(val))
    if !(val isa Real) || val isa Bool || !isfinite(val) || val < 0
        throw(ArgumentError(
            "ToroidalMHDDissipation: $name must be a finite Real >= 0 (not Bool), got $(repr(val))"))
    end
    val_f = val isa AbstractFloat ? val : float(val)
    if !(val_f isa AbstractFloat)
        throw(ArgumentError(
            "ToroidalMHDDissipation: float($name) must be an AbstractFloat, got $(typeof(val_f)) for $name = $(repr(val))"))
    end
    return val_f
end

function ToroidalMHDDissipation(D, eta, chi)
    D_f = _promote_toroidal_diss_arg("D", D)
    eta_f = _promote_toroidal_diss_arg("eta", eta)
    chi_f = _promote_toroidal_diss_arg("chi", chi)
    T = promote_type(typeof(D_f), typeof(eta_f), typeof(chi_f))
    return ToroidalMHDDissipation{T}(D, eta, chi)
end

function ToroidalMHDDissipation(; D = 0.0, eta = 0.0, chi = 0.0)
    ToroidalMHDDissipation(D, eta, chi)
end

function ToroidalMHDDissipation{T}(; D = zero(T), eta = zero(T), chi = zero(T)) where {
        T <: AbstractFloat}
    return ToroidalMHDDissipation{T}(D, eta, chi)
end

Base.eltype(::ToroidalMHDDissipation{T}) where {T} = T
Base.eltype(::Type{<:ToroidalMHDDissipation{T}}) where {T} = T

@inline _has_active_dissipation(d::ToroidalMHDDissipation) = !iszero(d.D) ||
                                                             !iszero(d.eta) ||
                                                             !iszero(d.chi)

function _validate_toroidal_dissipation(dissipation, ::Type{T}) where {T <: AbstractFloat}
    dissipation === nothing && return nothing
    if !(dissipation isa ToroidalMHDDissipation)
        throw(ArgumentError(
            "ToroidalMHDPotential: unsupported dissipation $(typeof(dissipation)), " *
            "expected nothing or ToroidalMHDDissipation"))
    end
    D_T = _validate_toroidal_diss_coeff("ToroidalMHDPotential", "dissipation D", dissipation.D, T)
    eta_T = _validate_toroidal_diss_coeff(
        "ToroidalMHDPotential", "dissipation eta", dissipation.eta, T)
    chi_T = _validate_toroidal_diss_coeff(
        "ToroidalMHDPotential", "dissipation chi", dissipation.chi, T)
    return ToroidalMHDDissipation{T}(D_T, eta_T, chi_T)
end

# ---------------------------------------------------------------------------
# Preallocated axisymmetric dissipation workspace and generic scratch
# ---------------------------------------------------------------------------

struct _ToroidalDissipationScratch{R, WR3}
    tmp_qR_f::Matrix{R}
    m_q::Matrix{R}
    mR_q::Matrix{R}
    mZ_q::Matrix{R}
    s_q::Matrix{R}
    sR_q::Matrix{R}
    sZ_q::Matrix{R}
    dm_q::Matrix{R}
    dmR_q::Matrix{R}
    dmZ_q::Matrix{R}
    ds_q::Matrix{R}
    dsR_q::Matrix{R}
    dsZ_q::Matrix{R}
    q_buf1::Matrix{R}
    q_buf2::Matrix{R}
    q_buf3::Matrix{R}
    r_f::Matrix{R}
    r_d_int::Matrix{R}
    mdot_int::Matrix{R}
    mdot_pad::Matrix{R}
    tmp_d1::Matrix{R}
    tmp_d2::Matrix{R}
    s1_buf::Matrix{R}
    b_out::Matrix{R}
    phi_mid::Matrix{R}
    work_r3::WR3
end

function _ToroidalDissipationScratch(
        ::Type{R},
        nR_f::Int, nZ_f::Int,
        nR_d::Int, nZ_d::Int,
        Q_R::Int, Q_Z::Int,
        M_r3_dir::SimpleSplines.KroneckerMass
) where {R}
    wr3 = SimpleSplines.mass_workspace(M_r3_dir, R)
    return _ToroidalDissipationScratch{R, typeof(wr3)}(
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
        Matrix{R}(undef, nR_f, nZ_f),
        Matrix{R}(undef, nR_d, nZ_d),
        Matrix{R}(undef, nR_d, nZ_d),
        Matrix{R}(undef, nR_f, nZ_f),
        Matrix{R}(undef, nR_d, nZ_d),
        Matrix{R}(undef, nR_d, nZ_d),
        Matrix{R}(undef, nR_d, nZ_d),
        Matrix{R}(undef, nR_d, nZ_d),
        Matrix{R}(undef, nR_d, nZ_d),
        wr3
    )
end

struct _ToroidalDissipationWorkspace{T, MR3 <: SimpleSplines.KroneckerMass{T, 2}, WR3}
    inv_R_q::Vector{T}
    inv_R3_q::Vector{T}
    two_gm2::T
    R_2gm1_Wu::Matrix{T}
    R_2gm2_Wu::Matrix{T}
    M_R_r3::SparseArrays.SparseMatrixCSC{T, Int}
    K_R_r3::SparseArrays.SparseMatrixCSC{T, Int}
    K_Z_dir_T::SparseArrays.SparseMatrixCSC{T, Int}
    M_r3_dir::MR3
    scratch::_ToroidalDissipationScratch{T, WR3}
end

function _build_toroidal_dissipation_workspace(
        fs_f::FieldSpace{T},
        fs_d::FieldSpace{T},
        R_q::Vector{T},
        inv_R2_q::Vector{T},
        gamma::T
) where {T <: AbstractFloat}
    Q_R, Q_Z = size(fs_f.W_unweighted)
    nR_f, nZ_f = size(fs_f)
    nR_d, nZ_d = size(fs_d)

    inv_R_q = T[inv(r) for r in R_q]
    inv_R3_q = T[inv_R2_q[i] * inv_R_q[i] for i in 1:Q_R]
    if !(all(x -> isfinite(x) && x > zero(T), inv_R_q) &&
         all(x -> isfinite(x) && x > zero(T), inv_R3_q))
        throw(ArgumentError(
            "ToroidalMHDPotential: dissipative R^3 operators overflow or underflow $T on the given domain"))
    end
    two_gm2 = convert(T, 2) * gamma - convert(T, 2)
    exp_2gm1 = convert(T, 2) * gamma - one(T)

    W_u = fs_f.W_unweighted
    R_2gm1_Wu = Matrix{T}(undef, Q_R, Q_Z)
    R_2gm2_Wu = Matrix{T}(undef, Q_R, Q_Z)
    for j in 1:Q_Z, i in 1:Q_R

        r = R_q[i]
        v1 = (r^exp_2gm1) * W_u[i, j]
        v2 = (r^two_gm2) * W_u[i, j]
        if !(isfinite(v1) && isfinite(v2))
            throw(ArgumentError(
                "ToroidalMHDPotential: dissipative quadrature weights overflow $T on the given domain"))
        end
        R_2gm1_Wu[i, j] = v1
        R_2gm2_Wu[i, j] = v2
    end

    qR_d, qZ_d = SimpleSplines.quadratures(fs_d.quadrature)
    M_R_r3 = SparseArrays.SparseMatrixCSC{T, Int}(
        SimpleSplines.weighted_matrix(qR_d, r -> r * r * r, 0, 0))
    K_R_r3 = SparseArrays.SparseMatrixCSC{T, Int}(
        SimpleSplines.weighted_matrix(qR_d, r -> r * r * r, 1, 1))
    K_Z_dir = SimpleSplines.weighted_matrix(qZ_d, z -> one(T), 1, 1)
    K_Z_dir_T = SparseArrays.SparseMatrixCSC{T, Int}(transpose(K_Z_dir))

    if !(all(isfinite, M_R_r3.nzval) && all(isfinite, K_R_r3.nzval) &&
         all(isfinite, K_Z_dir_T.nzval) &&
         all(i -> M_R_r3[i, i] > zero(T), 1:size(M_R_r3, 1)))
        throw(ArgumentError(
            "ToroidalMHDPotential: dissipative R^3 operators overflow or underflow $T on the given domain"))
    end

    M_r3_dir = SimpleSplines.KroneckerMass(
        SimpleSplines.BandedMass(M_R_r3),
        SimpleSplines.mass_operator(qZ_d)
    )

    scratch = _ToroidalDissipationScratch(
        T, nR_f, nZ_f, nR_d, nZ_d, Q_R, Q_Z, M_r3_dir)
    return _ToroidalDissipationWorkspace{T, typeof(M_r3_dir), typeof(scratch.work_r3)}(
        inv_R_q, inv_R3_q, two_gm2, R_2gm1_Wu, R_2gm2_Wu,
        M_R_r3, K_R_r3, K_Z_dir_T, M_r3_dir, scratch
    )
end

@inline function _get_toroidal_diss_scratch(
        dw::_ToroidalDissipationWorkspace{T}, ::Type{R},
        nR_f::Int, nZ_f::Int, nR_d::Int, nZ_d::Int, Q_R::Int, Q_Z::Int
) where {T, R}
    if R === T
        return dw.scratch
    else
        return _ToroidalDissipationScratch(
            R, nR_f, nZ_f, nR_d, nZ_d, Q_R, Q_Z, dw.M_r3_dir)
    end
end

# ---------------------------------------------------------------------------
# Wall-Dirichlet boundary pinning helpers (0-byte)
# ---------------------------------------------------------------------------

@inline function _zero_boundary!(A::AbstractMatrix)
    nR, nZ = size(A)
    z = zero(eltype(A))
    @inbounds for j in 1:nZ
        A[1, j] = z
        A[nR, j] = z
    end
    @inbounds for i in 2:(nR - 1)
        A[i, 1] = z
        A[i, nZ] = z
    end
    return A
end

@inline function _pin_boundary!(A::AbstractMatrix, lift::Matrix)
    nR, nZ = size(A)
    @inbounds for j in 1:nZ
        A[1, j] = lift[1, j]
        A[nR, j] = lift[nR, j]
    end
    @inbounds for i in 2:(nR - 1)
        A[i, 1] = lift[i, 1]
        A[i, nZ] = lift[i, nZ]
    end
    return A
end

@inline function _set_boundary_residual!(
        r::AbstractMatrix, u::AbstractMatrix, lift::Matrix
)
    nR, nZ = size(r)
    @inbounds for j in 1:nZ
        r[1, j] = -(u[1, j] - lift[1, j])
        r[nR, j] = -(u[nR, j] - lift[nR, j])
    end
    @inbounds for i in 2:(nR - 1)
        r[i, 1] = -(u[i, 1] - lift[i, 1])
        r[i, nZ] = -(u[i, nZ] - lift[i, nZ])
    end
    return r
end

@inline function _set_boundary_jvp!(Jv::AbstractMatrix, du::AbstractMatrix)
    nR, nZ = size(Jv)
    @inbounds for j in 1:nZ
        Jv[1, j] = -du[1, j]
        Jv[nR, j] = -du[nR, j]
    end
    @inbounds for i in 2:(nR - 1)
        Jv[i, 1] = -du[i, 1]
        Jv[i, nZ] = -du[i, nZ]
    end
    return Jv
end

@inline function _set_boundary_dg_residual!(
        F::AbstractMatrix, u_next::AbstractMatrix, lift::Matrix, c
)
    nR, nZ = size(F)
    @inbounds for j in 1:nZ
        F[1, j] = c * (u_next[1, j] - lift[1, j])
        F[nR, j] = c * (u_next[nR, j] - lift[nR, j])
    end
    @inbounds for i in 2:(nR - 1)
        F[i, 1] = c * (u_next[i, 1] - lift[i, 1])
        F[i, nZ] = c * (u_next[i, nZ] - lift[i, nZ])
    end
    return F
end

@inline function _set_boundary_dg_jvp!(Jv::AbstractMatrix, du::AbstractMatrix, c)
    nR, nZ = size(Jv)
    @inbounds for j in 1:nZ
        Jv[1, j] = c * du[1, j]
        Jv[nR, j] = c * du[nR, j]
    end
    @inbounds for i in 2:(nR - 1)
        Jv[i, 1] = c * du[i, 1]
        Jv[i, nZ] = c * du[i, nZ]
    end
    return Jv
end

# ---------------------------------------------------------------------------
# Axisymmetric dissipative weak-form kernels (0-byte for R === T, Dual-generic)
# ---------------------------------------------------------------------------

# Apply B_eta * phi = eta * S_1 * M_{R^3,dir}^{-1} * S_1 * phi on b_dir.
@noinline function _apply_B_eta!(
        out::AbstractMatrix,
        eta::T,
        M_R_r3::SparseArrays.SparseMatrixCSC{T, Int},
        K_R_r3::SparseArrays.SparseMatrixCSC{T, Int},
        M_Z_dir_T::SparseArrays.SparseMatrixCSC{T, Int},
        K_Z_dir_T::SparseArrays.SparseMatrixCSC{T, Int},
        M_r3_dir::SimpleSplines.KroneckerMass{T, 2},
        phi::AbstractMatrix,
        s1_buf::Matrix{R},
        tmp_d1::Matrix{R},
        tmp_d2::Matrix{R},
        work_r3
) where {T, R}
    _apply_stiffness!(s1_buf, tmp_d1, M_R_r3, K_R_r3, M_Z_dir_T, K_Z_dir_T, phi)
    SimpleSplines.mass_solve!(tmp_d2, M_r3_dir, s1_buf, work_r3)
    _apply_stiffness!(out, tmp_d1, M_R_r3, K_R_r3, M_Z_dir_T, K_Z_dir_T, tmp_d2)
    eta_R = convert(R, eta)
    @inbounds for idx in eachindex(out)
        out[idx] *= eta_R
    end
    return out
end

# Evaluate value and (R, Z) partial derivatives of a Free() field on shared quadrature.
@inline function _eval_free_val_grad!(
        val_q::Matrix{R},
        dR_q::Matrix{R},
        dZ_q::Matrix{R},
        tmp_qR::Matrix{R},
        fs_f::FieldSpace{T},
        mat::AbstractMatrix
) where {T, R}
    LinearAlgebra.mul!(tmp_qR, fs_f.X0T, mat)
    LinearAlgebra.mul!(val_q, tmp_qR, fs_f.Y0)
    LinearAlgebra.mul!(dZ_q, tmp_qR, fs_f.Y1)
    LinearAlgebra.mul!(tmp_qR, fs_f.X1T, mat)
    LinearAlgebra.mul!(dR_q, tmp_qR, fs_f.Y0)
    return nothing
end

@inline function _eval_free_val_grad!(
        val_q::Matrix{R},
        dR_q::Matrix{R},
        dZ_q::Matrix{R},
        tmp_qR::Matrix{R},
        fs_f::_ScalarOps{T},
        mat::AbstractMatrix
) where {T, R}
    LinearAlgebra.mul!(tmp_qR, fs_f.X0T, mat)
    LinearAlgebra.mul!(val_q, tmp_qR, fs_f.Y0)
    LinearAlgebra.mul!(dZ_q, tmp_qR, fs_f.Y1)
    LinearAlgebra.mul!(tmp_qR, fs_f.X1T, mat)
    LinearAlgebra.mul!(dR_q, tmp_qR, fs_f.Y0)
    return nothing
end

# Compute r_m_diff(m) = -D * \int R (grad psi_I . grad n) dR dZ into ds.r_f.
# Linear in m, so the exact same kernel evaluates the tangent on dm.
function _compute_particle_diffusion!(
        r_f::Matrix{R},
        D::T,
        fs_f::_ScalarOps{T},
        RW_u::Matrix{T},
        inv_R2_q::Vector{T},
        inv_R3_q::Vector{T},
        m_mat::AbstractMatrix,
        ds::_ToroidalDissipationScratch{R}
) where {T, R}
    _eval_free_val_grad!(ds.m_q, ds.mR_q, ds.mZ_q, ds.tmp_qR_f, fs_f, m_mat)

    m_q = ds.m_q
    mR_q = ds.mR_q
    mZ_q = ds.mZ_q
    q1 = ds.q_buf1
    q2 = ds.q_buf2
    neg_D = -convert(R, D)
    two = convert(R, 2)
    Q_R, Q_Z = size(m_q)
    @inbounds for j in 1:Q_Z, i in 1:Q_R

        inv_r2 = inv_R2_q[i]
        inv_r3 = inv_R3_q[i]
        nR = mR_q[i, j] * inv_r2 - two * m_q[i, j] * inv_r3
        nZ = mZ_q[i, j] * inv_r2
        w_ij = neg_D * RW_u[i, j]
        q1[i, j] = w_ij * nR
        q2[i, j] = w_ij * nZ
    end

    LinearAlgebra.mul!(ds.tmp_qR_f, q1, fs_f.Y0T)
    LinearAlgebra.mul!(r_f, fs_f.X1, ds.tmp_qR_f)
    LinearAlgebra.mul!(ds.tmp_qR_f, q2, fs_f.Y1T)
    LinearAlgebra.mul!(r_f, fs_f.X0, ds.tmp_qR_f, one(R), one(R))
    return r_f
end

# Compute r_sigma_cond(m, sigma) into ds.r_f.
# Never clamps m <= 0: non-positive m_q propagates NaN cleanly.
function _compute_heat_conduction_residual!(
        r_f::Matrix{R},
        chi::T,
        fs_f::_ScalarOps{T},
        R_pow_2m2g_q::Vector{T},
        inv_R_q::Vector{T},
        two_gm2::T,
        R_2gm1_Wu::Matrix{T},
        R_2gm2_Wu::Matrix{T},
        m_mat::AbstractMatrix,
        s_mat::AbstractMatrix,
        ds::_ToroidalDissipationScratch{R}
) where {T, R}
    _eval_free_val_grad!(ds.m_q, ds.mR_q, ds.mZ_q, ds.tmp_qR_f, fs_f, m_mat)
    _eval_free_val_grad!(ds.s_q, ds.sR_q, ds.sZ_q, ds.tmp_qR_f, fs_f, s_mat)

    m_q = ds.m_q
    mR_q = ds.mR_q
    mZ_q = ds.mZ_q
    s_q = ds.s_q
    sR_q = ds.sR_q
    sZ_q = ds.sZ_q
    qR = ds.q_buf1
    qZ = ds.q_buf2
    q0 = ds.q_buf3
    neg_chi = -convert(R, chi)
    neg_chi_2gm2 = neg_chi * two_gm2
    nan_R = convert(R, NaN)
    Q_R, Q_Z = size(m_q)
    @inbounds for j in 1:Q_Z, i in 1:Q_R

        mv = m_q[i, j]
        if !(mv > zero(R))
            qR[i, j] = nan_R
            qZ[i, j] = nan_R
            q0[i, j] = nan_R
            continue
        end
        inv_m = inv(mv)
        sv = s_q[i, j]
        q_val = sv * inv_m
        q_R = (sR_q[i, j] - q_val * mR_q[i, j]) * inv_m
        q_Z = (sZ_q[i, j] - q_val * mZ_q[i, j]) * inv_m
        fR = R_pow_2m2g_q[i]
        TR = fR * (q_R - (two_gm2 * inv_R_q[i]) * q_val)
        TZ = fR * q_Z
        w1 = neg_chi * R_2gm1_Wu[i, j]
        w0 = neg_chi_2gm2 * R_2gm2_Wu[i, j]
        qR[i, j] = w1 * TR
        qZ[i, j] = w1 * TZ
        q0[i, j] = w0 * TR
    end

    LinearAlgebra.mul!(ds.tmp_qR_f, qR, fs_f.Y0T)
    LinearAlgebra.mul!(r_f, fs_f.X1, ds.tmp_qR_f)
    LinearAlgebra.mul!(ds.tmp_qR_f, qZ, fs_f.Y1T)
    LinearAlgebra.mul!(r_f, fs_f.X0, ds.tmp_qR_f, one(R), one(R))
    LinearAlgebra.mul!(ds.tmp_qR_f, q0, fs_f.Y0T)
    LinearAlgebra.mul!(r_f, fs_f.X0, ds.tmp_qR_f, one(R), one(R))
    return r_f
end

# Exact analytic tangent of r_sigma_cond(m, sigma) in direction (dm, dsigma) into ds.r_f.
function _compute_heat_conduction_jvp!(
        r_f::Matrix{R},
        chi::T,
        fs_f::_ScalarOps{T},
        R_pow_2m2g_q::Vector{T},
        inv_R_q::Vector{T},
        two_gm2::T,
        R_2gm1_Wu::Matrix{T},
        R_2gm2_Wu::Matrix{T},
        m_mat::AbstractMatrix,
        s_mat::AbstractMatrix,
        dm_mat::AbstractMatrix,
        ds_mat::AbstractMatrix,
        ds::_ToroidalDissipationScratch{R}
) where {T, R}
    _eval_free_val_grad!(ds.m_q, ds.mR_q, ds.mZ_q, ds.tmp_qR_f, fs_f, m_mat)
    _eval_free_val_grad!(ds.s_q, ds.sR_q, ds.sZ_q, ds.tmp_qR_f, fs_f, s_mat)
    _eval_free_val_grad!(ds.dm_q, ds.dmR_q, ds.dmZ_q, ds.tmp_qR_f, fs_f, dm_mat)
    _eval_free_val_grad!(ds.ds_q, ds.dsR_q, ds.dsZ_q, ds.tmp_qR_f, fs_f, ds_mat)

    m_q = ds.m_q
    mR_q = ds.mR_q
    mZ_q = ds.mZ_q
    s_q = ds.s_q
    sR_q = ds.sR_q
    sZ_q = ds.sZ_q
    dm_q = ds.dm_q
    dmR_q = ds.dmR_q
    dmZ_q = ds.dmZ_q
    ds_q = ds.ds_q
    dsR_q = ds.dsR_q
    dsZ_q = ds.dsZ_q
    qR = ds.q_buf1
    qZ = ds.q_buf2
    q0 = ds.q_buf3
    neg_chi = -convert(R, chi)
    neg_chi_2gm2 = neg_chi * two_gm2
    nan_R = convert(R, NaN)
    Q_R, Q_Z = size(m_q)
    @inbounds for j in 1:Q_Z, i in 1:Q_R

        mv = m_q[i, j]
        if !(mv > zero(R))
            qR[i, j] = nan_R
            qZ[i, j] = nan_R
            q0[i, j] = nan_R
            continue
        end
        inv_m = inv(mv)
        sv = s_q[i, j]
        dmv = dm_q[i, j]
        dsv = ds_q[i, j]
        mRv = mR_q[i, j]
        mZv = mZ_q[i, j]

        q_val = sv * inv_m
        q_R = (sR_q[i, j] - q_val * mRv) * inv_m
        q_Z = (sZ_q[i, j] - q_val * mZv) * inv_m

        dq = (dsv - q_val * dmv) * inv_m
        dq_R = (dsR_q[i, j] - dq * mRv - q_val * dmR_q[i, j] - q_R * dmv) * inv_m
        dq_Z = (dsZ_q[i, j] - dq * mZv - q_val * dmZ_q[i, j] - q_Z * dmv) * inv_m

        fR = R_pow_2m2g_q[i]
        dTR = fR * (dq_R - (two_gm2 * inv_R_q[i]) * dq)
        dTZ = fR * dq_Z
        w1 = neg_chi * R_2gm1_Wu[i, j]
        w0 = neg_chi_2gm2 * R_2gm2_Wu[i, j]
        qR[i, j] = w1 * dTR
        qZ[i, j] = w1 * dTZ
        q0[i, j] = w0 * dTR
    end

    LinearAlgebra.mul!(ds.tmp_qR_f, qR, fs_f.Y0T)
    LinearAlgebra.mul!(r_f, fs_f.X1, ds.tmp_qR_f)
    LinearAlgebra.mul!(ds.tmp_qR_f, qZ, fs_f.Y1T)
    LinearAlgebra.mul!(r_f, fs_f.X0, ds.tmp_qR_f, one(R), one(R))
    LinearAlgebra.mul!(ds.tmp_qR_f, q0, fs_f.Y0T)
    LinearAlgebra.mul!(r_f, fs_f.X0, ds.tmp_qR_f, one(R), one(R))
    return r_f
end

# ---------------------------------------------------------------------------
# Combined ToroidalMHDPotential dissipation hooks (residual!, jvp!, dg_residual!, dg_jvp!)
# ---------------------------------------------------------------------------

@noinline function _add_toroidal_dissipation_residual!(
        r_m::AbstractMatrix,
        r_s::AbstractMatrix,
        r_z::AbstractMatrix,
        geom,
        lift_m::Matrix{T},
        lift_sigma::Matrix{T},
        diss::ToroidalMHDDissipation{T},
        dw::_ToroidalDissipationWorkspace{T},
        m::AbstractMatrix,
        sigma::AbstractMatrix,
        phi::AbstractMatrix,
        w,
        ::Type{R}
) where {T, R}
    fs_f = geom.fs_free
    nR_f, nZ_f = size(r_m)
    nR_d, nZ_d = size(r_z)
    Q_R, Q_Z = size(geom.RW_u)
    ds = _get_toroidal_diss_scratch(dw, R, nR_f, nZ_f, nR_d, nZ_d, Q_R, Q_Z)

    if !iszero(diss.D)
        _compute_particle_diffusion!(
            ds.r_f, diss.D, fs_f, geom.RW_u, geom.inv_R2_q, dw.inv_R3_q, m, ds)
        @inbounds for j in 1:nZ_d, i in 1:nR_d

            val = ds.r_f[i + 1, j + 1]
            r_m[i + 1, j + 1] += val
            ds.r_d_int[i, j] = val
        end
        _set_boundary_residual!(r_m, m, lift_m)

        # Momentum correction: r_zeta_mom = -S_{mdot_diff} * phi
        SimpleSplines.mass_solve!(ds.mdot_int, geom.M_dir_mu, ds.r_d_int, w.work_dir)
        _pad_dirichlet!(ds.mdot_pad, ds.mdot_int)
        _apply_S_m!(ds.b_out, geom, ds.mdot_pad, phi, w; add = false)
        @inbounds for idx in eachindex(r_z, ds.b_out)
            r_z[idx] -= ds.b_out[idx]
        end
    end

    if !iszero(diss.chi)
        _compute_heat_conduction_residual!(
            ds.r_f, diss.chi, fs_f, geom.R_pow_2m2g_q, dw.inv_R_q,
            dw.two_gm2, dw.R_2gm1_Wu, dw.R_2gm2_Wu, m, sigma, ds)
        @inbounds for j in 1:nZ_d, i in 1:nR_d

            r_s[i + 1, j + 1] += ds.r_f[i + 1, j + 1]
        end
        _set_boundary_residual!(r_s, sigma, lift_sigma)
    end

    if !iszero(diss.eta)
        _apply_B_eta!(
            ds.b_out, diss.eta, dw.M_R_r3, dw.K_R_r3, geom.M_Z_dir_T, dw.K_Z_dir_T,
            dw.M_r3_dir, phi, ds.s1_buf, ds.tmp_d1, ds.tmp_d2, ds.work_r3)
        @inbounds for idx in eachindex(r_z, ds.b_out)
            r_z[idx] += ds.b_out[idx]
        end
    end

    return nothing
end

@noinline function _add_toroidal_dissipation_jvp!(
        Jv_m::AbstractMatrix,
        Jv_s::AbstractMatrix,
        Jv_z::AbstractMatrix,
        geom,
        diss::ToroidalMHDDissipation{T},
        dw::_ToroidalDissipationWorkspace{T},
        m::AbstractMatrix,
        sigma::AbstractMatrix,
        phi::AbstractMatrix,
        dm::AbstractMatrix,
        dsigma::AbstractMatrix,
        dphi::AbstractMatrix,
        w,
        ::Type{R}
) where {T, R}
    fs_f = geom.fs_free
    nR_f, nZ_f = size(Jv_m)
    nR_d, nZ_d = size(Jv_z)
    Q_R, Q_Z = size(geom.RW_u)
    ds = _get_toroidal_diss_scratch(dw, R, nR_f, nZ_f, nR_d, nZ_d, Q_R, Q_Z)

    if !iszero(diss.D)
        # Linear tangent of r_m_diff on dm
        _compute_particle_diffusion!(
            ds.r_f, diss.D, fs_f, geom.RW_u, geom.inv_R2_q, dw.inv_R3_q, dm, ds)
        @inbounds for j in 1:nZ_d, i in 1:nR_d

            val = ds.r_f[i + 1, j + 1]
            Jv_m[i + 1, j + 1] += val
            ds.r_d_int[i, j] = val
        end
        _set_boundary_jvp!(Jv_m, dm)

        # Tangent of momentum correction: -S_{d(mdot_diff)} * phi - S_{mdot_diff} * dphi
        SimpleSplines.mass_solve!(ds.mdot_int, geom.M_dir_mu, ds.r_d_int, w.work_dir)
        _pad_dirichlet!(ds.mdot_pad, ds.mdot_int)
        _apply_S_m!(ds.b_out, geom, ds.mdot_pad, phi, w; add = false)

        _compute_particle_diffusion!(
            ds.r_f, diss.D, fs_f, geom.RW_u, geom.inv_R2_q, dw.inv_R3_q, m, ds)
        @inbounds for j in 1:nZ_d, i in 1:nR_d

            ds.r_d_int[i, j] = ds.r_f[i + 1, j + 1]
        end
        SimpleSplines.mass_solve!(ds.mdot_int, geom.M_dir_mu, ds.r_d_int, w.work_dir)
        _pad_dirichlet!(ds.mdot_pad, ds.mdot_int)
        _apply_S_m!(ds.b_out, geom, ds.mdot_pad, dphi, w; add = true)
        @inbounds for idx in eachindex(Jv_z, ds.b_out)
            Jv_z[idx] -= ds.b_out[idx]
        end
    end

    if !iszero(diss.chi)
        _compute_heat_conduction_jvp!(
            ds.r_f, diss.chi, fs_f, geom.R_pow_2m2g_q, dw.inv_R_q,
            dw.two_gm2, dw.R_2gm1_Wu, dw.R_2gm2_Wu, m, sigma, dm, dsigma, ds)
        @inbounds for j in 1:nZ_d, i in 1:nR_d

            Jv_s[i + 1, j + 1] += ds.r_f[i + 1, j + 1]
        end
        _set_boundary_jvp!(Jv_s, dsigma)
    end

    if !iszero(diss.eta)
        _apply_B_eta!(
            ds.b_out, diss.eta, dw.M_R_r3, dw.K_R_r3, geom.M_Z_dir_T, dw.K_Z_dir_T,
            dw.M_r3_dir, dphi, ds.s1_buf, ds.tmp_d1, ds.tmp_d2, ds.work_r3)
        @inbounds for idx in eachindex(Jv_z, ds.b_out)
            Jv_z[idx] += ds.b_out[idx]
        end
    end

    return nothing
end

@noinline function _add_toroidal_dissipation_dg_residual!(
        F_m::AbstractMatrix,
        F_s::AbstractMatrix,
        F_z::AbstractMatrix,
        geom,
        lift_m::Matrix{T},
        lift_sigma::Matrix{T},
        diss::ToroidalMHDDissipation{T},
        dw::_ToroidalDissipationWorkspace{T},
        m_mid::Matrix{R},
        s_mid::Matrix{R},
        m_next::AbstractMatrix,
        s_next::AbstractMatrix,
        p_prev::AbstractMatrix,
        p_next::AbstractMatrix,
        dt_R::R,
        c::R,
        w,
        ::Type{R}
) where {T, R}
    fs_f = geom.fs_free
    nR_f, nZ_f = size(F_m)
    nR_d, nZ_d = size(F_z)
    Q_R, Q_Z = size(geom.RW_u)
    ds = _get_toroidal_diss_scratch(dw, R, nR_f, nZ_f, nR_d, nZ_d, Q_R, Q_Z)

    half = inv(convert(R, 2))
    if !iszero(diss.D) || !iszero(diss.eta)
        @inbounds for idx in eachindex(ds.phi_mid, p_prev, p_next)
            ds.phi_mid[idx] = half * convert(R, p_prev[idx]) +
                              half * convert(R, p_next[idx])
        end
    end

    if !iszero(diss.D)
        _compute_particle_diffusion!(
            ds.r_f, diss.D, fs_f, geom.RW_u, geom.inv_R2_q, dw.inv_R3_q, m_mid, ds)
        @inbounds for j in 1:nZ_d, i in 1:nR_d

            val = ds.r_f[i + 1, j + 1]
            F_m[i + 1, j + 1] -= dt_R * val
            ds.r_d_int[i, j] = val
        end
        _set_boundary_dg_residual!(F_m, m_next, lift_m, c)

        # -dt * r_zeta_mom = +dt * S_{mdot_diff(m_mid)} * phi_mid
        SimpleSplines.mass_solve!(ds.mdot_int, geom.M_dir_mu, ds.r_d_int, w.work_dir)
        _pad_dirichlet!(ds.mdot_pad, ds.mdot_int)
        _apply_S_m!(ds.b_out, geom, ds.mdot_pad, ds.phi_mid, w; add = false)
        @inbounds for idx in eachindex(F_z, ds.b_out)
            F_z[idx] += dt_R * ds.b_out[idx]
        end
    end

    if !iszero(diss.chi)
        _compute_heat_conduction_residual!(
            ds.r_f, diss.chi, fs_f, geom.R_pow_2m2g_q, dw.inv_R_q,
            dw.two_gm2, dw.R_2gm1_Wu, dw.R_2gm2_Wu, m_mid, s_mid, ds)
        @inbounds for j in 1:nZ_d, i in 1:nR_d

            F_s[i + 1, j + 1] -= dt_R * ds.r_f[i + 1, j + 1]
        end
        _set_boundary_dg_residual!(F_s, s_next, lift_sigma, c)
    end

    if !iszero(diss.eta)
        # -dt * r_zeta_visc = -dt * B_eta * phi_mid
        _apply_B_eta!(
            ds.b_out, diss.eta, dw.M_R_r3, dw.K_R_r3, geom.M_Z_dir_T, dw.K_Z_dir_T,
            dw.M_r3_dir, ds.phi_mid, ds.s1_buf, ds.tmp_d1, ds.tmp_d2, ds.work_r3)
        @inbounds for idx in eachindex(F_z, ds.b_out)
            F_z[idx] -= dt_R * ds.b_out[idx]
        end
    end

    return nothing
end

@noinline function _add_toroidal_dissipation_dg_jvp!(
        Jv_m::AbstractMatrix,
        Jv_s::AbstractMatrix,
        Jv_z::AbstractMatrix,
        geom,
        diss::ToroidalMHDDissipation{T},
        dw::_ToroidalDissipationWorkspace{T},
        m_mid::Matrix{R},
        s_mid::Matrix{R},
        p_prev::AbstractMatrix,
        p_next::AbstractMatrix,
        dm::AbstractMatrix,
        dsigma::AbstractMatrix,
        dp::AbstractMatrix,
        c::R,
        w,
        ::Type{R}
) where {T, R}
    fs_f = geom.fs_free
    nR_f, nZ_f = size(Jv_m)
    nR_d, nZ_d = size(Jv_z)
    Q_R, Q_Z = size(geom.RW_u)
    ds = _get_toroidal_diss_scratch(dw, R, nR_f, nZ_f, nR_d, nZ_d, Q_R, Q_Z)

    if !iszero(diss.D)
        half = inv(convert(R, 2))
        @inbounds for idx in eachindex(ds.phi_mid, p_prev, p_next)
            ds.phi_mid[idx] = half * convert(R, p_prev[idx]) +
                              half * convert(R, p_next[idx])
        end

        _compute_particle_diffusion!(
            ds.r_f, diss.D, fs_f, geom.RW_u, geom.inv_R2_q, dw.inv_R3_q, dm, ds)
        @inbounds for j in 1:nZ_d, i in 1:nR_d

            val = ds.r_f[i + 1, j + 1]
            Jv_m[i + 1, j + 1] -= c * val
            ds.r_d_int[i, j] = val
        end
        _set_boundary_dg_jvp!(Jv_m, dm, c)

        # +c * (S_{mdot_diff(dm)} * phi_mid + S_{mdot_diff(m_mid)} * dp)
        SimpleSplines.mass_solve!(ds.mdot_int, geom.M_dir_mu, ds.r_d_int, w.work_dir)
        _pad_dirichlet!(ds.mdot_pad, ds.mdot_int)
        _apply_S_m!(ds.b_out, geom, ds.mdot_pad, ds.phi_mid, w; add = false)

        _compute_particle_diffusion!(
            ds.r_f, diss.D, fs_f, geom.RW_u, geom.inv_R2_q, dw.inv_R3_q, m_mid, ds)
        @inbounds for j in 1:nZ_d, i in 1:nR_d

            ds.r_d_int[i, j] = ds.r_f[i + 1, j + 1]
        end
        SimpleSplines.mass_solve!(ds.mdot_int, geom.M_dir_mu, ds.r_d_int, w.work_dir)
        _pad_dirichlet!(ds.mdot_pad, ds.mdot_int)
        _apply_S_m!(ds.b_out, geom, ds.mdot_pad, dp, w; add = true)
        @inbounds for idx in eachindex(Jv_z, ds.b_out)
            Jv_z[idx] += c * ds.b_out[idx]
        end
    end

    if !iszero(diss.chi)
        _compute_heat_conduction_jvp!(
            ds.r_f, diss.chi, fs_f, geom.R_pow_2m2g_q, dw.inv_R_q,
            dw.two_gm2, dw.R_2gm1_Wu, dw.R_2gm2_Wu, m_mid, s_mid, dm, dsigma, ds)
        @inbounds for j in 1:nZ_d, i in 1:nR_d

            Jv_s[i + 1, j + 1] -= c * ds.r_f[i + 1, j + 1]
        end
        _set_boundary_dg_jvp!(Jv_s, dsigma, c)
    end

    if !iszero(diss.eta)
        # -c * B_eta * dp
        _apply_B_eta!(
            ds.b_out, diss.eta, dw.M_R_r3, dw.K_R_r3, geom.M_Z_dir_T, dw.K_Z_dir_T,
            dw.M_r3_dir, dp, ds.s1_buf, ds.tmp_d1, ds.tmp_d2, ds.work_r3)
        @inbounds for idx in eachindex(Jv_z, ds.b_out)
            Jv_z[idx] -= c * ds.b_out[idx]
        end
    end

    return nothing
end
