# Axisymmetric toroidal velocity-form metriplectic reduced MHD model (Formulation I):
#   - MetriplecticMHDVelocity on SimpleSplines.DeRhamComplex(V0_dir; form = :div)
#   - State (n, S, wR, wZ, lambda) with v = R * w in X_omega(Omega) and scalar gauge
#     multiplier enforcing mean-zero lambda (has_gauge == true)
#   - L^2_n-orthogonal Leray projector leray_project!(w_out, model, n, w_in)
#   - Cylindrical Newtonian viscosity and Onsager Type A/B mass-heat diffusion brackets
#   - Polarized two-point discrete-gradient hooks (dg_residual!, dg_jvp!), T-parity,
#     structural verification, and blob initial conditions.

# ---------------------------------------------------------------------------
# Preallocated workspaces for 0-byte hot paths and generic Dual/wider scratch
# ---------------------------------------------------------------------------

struct _VelMHDWorkspace{R, WF, WD}
    tmp_f::Matrix{R}
    tmp_f2::Matrix{R}
    tmp_d::Matrix{R}
    tmp_d2::Matrix{R}
    tmp_1R::Matrix{R}
    tmp_1Z::Matrix{R}
    tmp_2::Matrix{R}
    tmp_2b::Matrix{R}
    tmp_2c::Matrix{R}
    tmp_qR_f::Matrix{R}
    tmp_qR_d::Matrix{R}
    tmp_qR_1R::Matrix{R}
    tmp_qR_1Z::Matrix{R}
    n1_q::Matrix{R}
    n2_q::Matrix{R}
    nm_q::Matrix{R}
    dn_q::Matrix{R}
    S1_q::Matrix{R}
    S2_q::Matrix{R}
    Sm_q::Matrix{R}
    dS_q::Matrix{R}
    wR1_q::Matrix{R}
    wZ1_q::Matrix{R}
    wR2_q::Matrix{R}
    wZ2_q::Matrix{R}
    wRm_q::Matrix{R}
    wZm_q::Matrix{R}
    dwR_q::Matrix{R}
    dwZ_q::Matrix{R}
    q_buf1::Matrix{R}
    q_buf2::Matrix{R}
    q_buf3::Matrix{R}
    q_buf4::Matrix{R}
    q_buf5::Matrix{R}
    q_buf6::Matrix{R}
    load_buf::Matrix{R}
    Hn_A_hat::Matrix{R}
    Hn_B_hat::Matrix{R}
    T_hat::Matrix{R}
    dHn_A_hat::Matrix{R}
    dHn_B_hat::Matrix{R}
    dT_hat::Matrix{R}
    Hn_q::Matrix{R}
    Hn_R::Matrix{R}
    Hn_Z::Matrix{R}
    dHn_q::Matrix{R}
    dHn_R::Matrix{R}
    dHn_Z::Matrix{R}
    Th_q::Matrix{R}
    Th_R::Matrix{R}
    Th_Z::Matrix{R}
    dTh_q::Matrix{R}
    dTh_R::Matrix{R}
    dTh_Z::Matrix{R}
    rn_ideal::Matrix{R}
    drn_ideal::Matrix{R}
    ndot::Matrix{R}
    dndot::Matrix{R}
    ndot_q::Matrix{R}
    dndot_q::Matrix{R}
    vp_hat::Matrix{R}
    dvp_hat::Matrix{R}
    vp_q::Matrix{R}
    dvp_q::Matrix{R}
    # Newtonian velocity-gradient scratch (allocated with size (Q_R, Q_Z))
    wR_R::Matrix{R}
    wR_Z::Matrix{R}
    wZ_R::Matrix{R}
    wZ_Z::Matrix{R}
    dwR_R::Matrix{R}
    dwR_Z::Matrix{R}
    dwZ_R::Matrix{R}
    dwZ_Z::Matrix{R}
    wR_mid::Matrix{R}
    wZ_mid::Matrix{R}
    # Onsager scratch
    rn_diff::Matrix{R}
    drn_diff::Matrix{R}
    rS_buf::Matrix{R}
    work_free::WF
    work_dir::WD
end

function _VelMHDWorkspace(
        ::Type{R},
        nR_f::Int, nZ_f::Int,
        nR_d::Int, nZ_d::Int,
        nR_1R::Int, nZ_1R::Int,
        nR_1Z::Int, nZ_1Z::Int,
        nR_2::Int, nZ_2::Int,
        Q_R::Int, Q_Z::Int,
        M_V_free::SimpleSplines.KroneckerMass,
        M_dir_mu::SimpleSplines.KroneckerMass
) where {R}
    wf = SimpleSplines.mass_workspace(M_V_free, R)
    wd = SimpleSplines.mass_workspace(M_dir_mu, R)
    return _VelMHDWorkspace{R, typeof(wf), typeof(wd)}(
        Matrix{R}(undef, nR_f, nZ_f),
        Matrix{R}(undef, nR_f, nZ_f),
        Matrix{R}(undef, nR_d, nZ_d),
        Matrix{R}(undef, nR_d, nZ_d),
        Matrix{R}(undef, nR_1R, nZ_1R),
        Matrix{R}(undef, nR_1Z, nZ_1Z),
        Matrix{R}(undef, nR_2, nZ_2),
        Matrix{R}(undef, nR_2, nZ_2),
        Matrix{R}(undef, nR_2, nZ_2),
        Matrix{R}(undef, Q_R, nZ_f),
        Matrix{R}(undef, Q_R, nZ_d),
        Matrix{R}(undef, Q_R, nZ_1R),
        Matrix{R}(undef, Q_R, nZ_1Z),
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
        Matrix{R}(undef, nR_f, nZ_f),
        Matrix{R}(undef, nR_f, nZ_f),
        Matrix{R}(undef, nR_f, nZ_f),
        Matrix{R}(undef, nR_f, nZ_f),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, Q_R, Q_Z),
        Matrix{R}(undef, nR_d, nZ_d),
        Matrix{R}(undef, nR_d, nZ_d),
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
        Matrix{R}(undef, nR_1R, nZ_1R),
        Matrix{R}(undef, nR_1Z, nZ_1Z),
        Matrix{R}(undef, nR_f, nZ_f),
        Matrix{R}(undef, nR_f, nZ_f),
        Matrix{R}(undef, nR_f, nZ_f),
        wf,
        wd
    )
end

struct _VelPCGWorkspace{T}
    poisson_solver::PoissonSolvers.SplineOperator2DEigen{T}
    E_R::SparseArrays.SparseMatrixCSC{T, Int}
    E_Z_T::SparseArrays.SparseMatrixCSC{T, Int}
    tmp_nodes::Matrix{T}
    n_nodes::Matrix{T}
    D::Matrix{T}
    coeff_q::Matrix{T}
    phi_R::Matrix{T}
    phi_Z::Matrix{T}
    q_buf::Matrix{T}
    tmp_qR_d::Matrix{T}
    rhs::Matrix{T}
    r::Matrix{T}
    z::Matrix{T}
    p::Matrix{T}
    Ap::Matrix{T}
    tmp_ps::Matrix{T}
    phi_sol::Matrix{T}
end

function _build_vel_pcg_workspace(
        b_free::SimpleSplines.TensorProductBasis{T, 2},
        b_dir::SimpleSplines.TensorProductBasis{T, 2},
        Q_R::Int, Q_Z::Int
) where {T}
    bR_f, bZ_f = SimpleSplines.bases(b_free)
    bR_d, bZ_d = SimpleSplines.bases(b_dir)
    nR_d, nZ_d = size(b_dir)
    _, nZ_f = size(b_free)

    R_nodes_d = collect(T, SimpleSplines.nodes(bR_d))
    Z_nodes_d = collect(T, SimpleSplines.nodes(bZ_d))
    E_R = _build_1d_collocation(bR_f, R_nodes_d)
    E_Z = _build_1d_collocation(bZ_f, Z_nodes_d)
    E_Z_T = SparseArrays.SparseMatrixCSC{T, Int}(transpose(E_Z))

    # LAPACK's real eigensolvers take only Float32 and Float64 (LinearAlgebra.BlasReal, which is
    # not public); any other T, such as BigFloat, decomposes in Float64.
    ps = PoissonSolvers.SplineOperator2DEigen(
        b_dir; eigtype = T <: Union{Float32, Float64} ? T : Float64)
    return _VelPCGWorkspace{T}(
        ps,
        E_R,
        E_Z_T,
        Matrix{T}(undef, nR_d, nZ_f),
        Matrix{T}(undef, nR_d, nZ_d),
        Matrix{T}(undef, nR_d, nZ_d),
        Matrix{T}(undef, Q_R, Q_Z),
        Matrix{T}(undef, Q_R, Q_Z),
        Matrix{T}(undef, Q_R, Q_Z),
        Matrix{T}(undef, Q_R, Q_Z),
        Matrix{T}(undef, Q_R, nZ_d),
        Matrix{T}(undef, nR_d, nZ_d),
        Matrix{T}(undef, nR_d, nZ_d),
        Matrix{T}(undef, nR_d, nZ_d),
        Matrix{T}(undef, nR_d, nZ_d),
        Matrix{T}(undef, nR_d, nZ_d),
        Matrix{T}(undef, nR_d, nZ_d),
        Matrix{T}(undef, nR_d, nZ_d)
    )
end

# ---------------------------------------------------------------------------
# Dissipation validation for MetriplecticMHDVelocity
# ---------------------------------------------------------------------------

function _validate_vel_single_diss(
        d::NewtonianViscosity, ::Type{T}, pR::Int, pZ::Int
) where {T}
    if pR < 2 || pZ < 2
        throw(ArgumentError(
            "NewtonianViscosity requires spline degree p >= 2 on both axes, got ($pR, $pZ)"))
    end
    eta_T = _validate_mt_diss_coeff("MetriplecticMHDVelocity", "dissipation eta", d.eta, T)
    zb_T = _validate_mt_diss_coeff(
        "MetriplecticMHDVelocity", "dissipation zeta_b", d.zeta_b, T)
    return NewtonianViscosity{T}(eta_T, zb_T)
end

function _validate_vel_single_diss(
        d::OnsagerDiffusion, ::Type{T}, pR::Int, pZ::Int
) where {T}
    D_T = _validate_mt_diss_coeff("MetriplecticMHDVelocity", "dissipation D", d.D, T)
    kap_T = _validate_mt_diss_coeff(
        "MetriplecticMHDVelocity", "dissipation kappa", d.kappa, T)
    return OnsagerDiffusion{T}(
        D_T, kap_T; coupling = d.coupling, cross_coupling = d.cross_coupling)
end

function _validate_vel_single_diss(
        d::AbstractMetriplecticDissipation, ::Type{T}, pR::Int, pZ::Int
) where {T}
    throw(ArgumentError(
        "MetriplecticMHDVelocity: unsupported dissipation operator $(typeof(d)); " *
        "expected NewtonianViscosity, OnsagerDiffusion, or CompositeDissipation thereof"))
end

function _validate_vel_dissipation(dissipation, ::Type{T}, pR::Int, pZ::Int) where {T}
    dissipation === nothing && return nothing
    if !(dissipation isa AbstractMetriplecticDissipation)
        throw(ArgumentError(
            "MetriplecticMHDVelocity: dissipation must be nothing or an " *
            "AbstractMetriplecticDissipation, got $(typeof(dissipation))"))
    end
    if dissipation isa CompositeDissipation
        adapted = map(op -> _validate_vel_single_diss(op, T, pR, pZ), dissipation.operators)
        comp = CompositeDissipation(adapted...)
        return _has_active_metriplectic_dissipation(comp) ? comp : nothing
    end
    adapted = _validate_vel_single_diss(dissipation, T, pR, pZ)
    return _has_active_metriplectic_dissipation(adapted) ? adapted : nothing
end

@inline _vel_needs_type_b(::Nothing) = false
@inline _vel_needs_type_b(::NewtonianViscosity) = false
@inline _vel_needs_type_b(d::OnsagerDiffusion) = d.coupling === :type_b
@inline _vel_needs_type_b(c::CompositeDissipation) = any(_vel_needs_type_b, c.operators)

# ---------------------------------------------------------------------------
# MetriplecticMHDVelocity struct and constructors
# ---------------------------------------------------------------------------

struct _VelGeom{
    T,
    MVF <: SimpleSplines.KroneckerMass{T, 2},
    MDM <: SimpleSplines.KroneckerMass{T, 2}
}
    fs_n::_ScalarOps{T}
    fs_S::_ScalarOps{T}
    fs_dir::_ScalarOps{T}
    n_lift::Matrix{T}
    S_lift::Matrix{T}
    sz_1R::Tuple{Int, Int}
    sz_1Z::Tuple{Int, Int}
    sz_2::Tuple{Int, Int}
    Dx::SparseArrays.SparseMatrixCSC{T, Int}
    DxT::SparseArrays.SparseMatrixCSC{T, Int}
    Dy::SparseArrays.SparseMatrixCSC{T, Int}
    DyT::SparseArrays.SparseMatrixCSC{T, Int}
    M_R_V::SparseArrays.SparseMatrixCSC{T, Int}
    M_Z_fT::SparseArrays.SparseMatrixCSC{T, Int}
    M_V_free::MVF
    M_dir_mu::MDM
    M_V_int::MDM
    M_1RR_R3::SparseArrays.SparseMatrixCSC{T, Int}
    M_1RZ_T::SparseArrays.SparseMatrixCSC{T, Int}
    M_1ZR_R3::SparseArrays.SparseMatrixCSC{T, Int}
    M_1ZZ_T::SparseArrays.SparseMatrixCSC{T, Int}
    M_2R::SparseArrays.SparseMatrixCSC{T, Int}
    M_2Z_T::SparseArrays.SparseMatrixCSC{T, Int}
    X0_1R::SparseArrays.SparseMatrixCSC{T, Int}
    X0T_1R::SparseArrays.SparseMatrixCSC{T, Int}
    X1_1R::SparseArrays.SparseMatrixCSC{T, Int}
    X1T_1R::SparseArrays.SparseMatrixCSC{T, Int}
    Y0_1R::SparseArrays.SparseMatrixCSC{T, Int}
    Y0T_1R::SparseArrays.SparseMatrixCSC{T, Int}
    Y1_1R::SparseArrays.SparseMatrixCSC{T, Int}
    Y1T_1R::SparseArrays.SparseMatrixCSC{T, Int}
    X0_1Z::SparseArrays.SparseMatrixCSC{T, Int}
    X0T_1Z::SparseArrays.SparseMatrixCSC{T, Int}
    X1_1Z::SparseArrays.SparseMatrixCSC{T, Int}
    X1T_1Z::SparseArrays.SparseMatrixCSC{T, Int}
    Y0_1Z::SparseArrays.SparseMatrixCSC{T, Int}
    Y0T_1Z::SparseArrays.SparseMatrixCSC{T, Int}
    Y1_1Z::SparseArrays.SparseMatrixCSC{T, Int}
    Y1T_1Z::SparseArrays.SparseMatrixCSC{T, Int}
    iota2::Matrix{T}
    e2_const::Matrix{T}
    area2::T
    R_q::Vector{T}
    Z_q::Vector{T}
    W_u::Matrix{T}
    W_V::Matrix{T}
    R2W_u::Matrix{T}
    R3W_u::Matrix{T}
    gamma::T
    n_bg::T
    R0::T
end

@doc raw"""
    MetriplecticMHDVelocity(dr::SimpleSplines.DeRhamComplex{T};
                            gamma = convert(T, 5) / convert(T, 3),
                            n_bg = convert(T, 0.1),
                            T_bg = one(T),
                            dissipation = nothing,
                            wall_bc = :isolated)
    MetriplecticMHDVelocity(V0_dir::SimpleSplines.TensorProductBasis{T, 2};
                            gamma = convert(T, 5) / convert(T, 3),
                            n_bg = convert(T, 0.1),
                            T_bg = one(T),
                            nq = nothing,
                            dissipation = nothing,
                            wall_bc = :isolated)
    MetriplecticMHDVelocity(mR::SimpleSplines.Mesh{T},
                            mZ::SimpleSplines.Mesh{T},
                            p::Union{Integer, Tuple{Integer, Integer}};
                            gamma = convert(T, 5) / convert(T, 3),
                            n_bg = convert(T, 0.1),
                            T_bg = one(T),
                            nq = nothing,
                            dissipation = nothing,
                            wall_bc = :isolated)

Thermodynamically consistent axisymmetric toroidal velocity-form metriplectic reduced MHD
model (Formulation I) on `SimpleSplines.DeRhamComplex(V0_dir; form = :div)` with flat state
``(n, \mathcal{S}, w_R, w_Z, \lambda)`` and trailing scalar gauge multiplier
(`has_gauge(model) == true`).

Physical velocity is ``\vec{v} = R\vec{w} \in \mathfrak{X}_\omega(\Omega)`` with
``(w_R, w_Z) \in V^1_{\mathrm{div}}`` satisfying impermeable wall conditions
``\vec{v}\cdot\hat{\vec{n}}|_{\partial\Omega} = 0`` strongly and the constraint
``\nabla\cdot(\vec{v}/R^2) = R^{-1}\mathrm{div}\,\vec{w} = 0`` strongly via `dr.C`, so
the constraint force ``-R^{-2}\nabla\lambda`` performs exact zero virtual work. The trailing
scalar gauge multiplier enforces ``\int_\Omega \lambda\,dR\,dZ = 0``, keeping coupled
Jacobians nonsingular for both `UMFPACKFactorization` and `GMRES`.

Supports ideal dynamics across spline degrees ``p \in 1:4``, full 3D axisymmetric
cylindrical [`NewtonianViscosity`](@ref) (requiring ``p \ge 2`` on both axes), and
[`OnsagerDiffusion`](@ref) in both momentum-conserving Type A (`:type_a`) and
velocity-conserving Type B (`:type_b`) variants (or their [`CompositeDissipation`](@ref)).
Under [`DiscreteGradient`](@ref) with `wall_bc = :isolated`, conserves total energy
``H_h = K_h + U_h`` and total mass ``M_h`` to solver tolerance with ``\Delta S_h \ge 0``
and exact Onsager–Casimir ``\mathcal{T}``-parity
``\mathcal{T}(n, \mathcal{S}, \vec{w}, \lambda) = (n, \mathcal{S}, -\vec{w}, \lambda)``.
The velocity mass ``\mathbb{M}_{nR^3}`` depends on the state, so [`init_integrator`](@ref)
accepts [`DiscreteGradient`](@ref) only and throws `ArgumentError` for
[`ImplicitMidpoint`](@ref) and [`GaussLegendreRK`](@ref).
One model instance belongs to one task.

```jldoctest
julia> mR = UniformMesh(4, 9.5 .. 10.5); mZ = UniformMesh(4, -0.5 .. 0.5);

julia> m = MetriplecticMHDVelocity(mR, mZ, 2);

julia> (dynamical_fields(m), algebraic_fields(m), has_gauge(m))
((:n, :S, :wR, :wZ), (:lambda,), true)
```
"""
struct MetriplecticMHDVelocity{
    T,
    DR <: SimpleSplines.DeRhamComplex{T},
    MFS <: MultiFieldSpace{T},
    FSD <: FieldSpace{T},
    MVF <: SimpleSplines.KroneckerMass{T, 2},
    MDM <: SimpleSplines.KroneckerMass{T, 2},
    WK <: _VelMHDWorkspace{T},
    DISS <: Union{Nothing, AbstractMetriplecticDissipation}
} <: AbstractFieldModel
    complex::DR
    space::MFS
    fs_dir::FSD
    layout::FieldLayout{5, 4, 1}
    wall_bc::Symbol
    gamma::T
    n_bg::T
    T_bg::T
    R_min::T
    R_max::T
    Z_min::T
    Z_max::T
    R0::T
    Dx::SparseArrays.SparseMatrixCSC{T, Int}
    DxT::SparseArrays.SparseMatrixCSC{T, Int}
    Dy::SparseArrays.SparseMatrixCSC{T, Int}
    DyT::SparseArrays.SparseMatrixCSC{T, Int}
    M_R_V::SparseArrays.SparseMatrixCSC{T, Int}
    M_Z_fT::SparseArrays.SparseMatrixCSC{T, Int}
    M_V_free::MVF
    M_dir_mu::MDM
    M_V_int::MDM
    M_1RR_R3::SparseArrays.SparseMatrixCSC{T, Int}
    M_1RZ_T::SparseArrays.SparseMatrixCSC{T, Int}
    M_1ZR_R3::SparseArrays.SparseMatrixCSC{T, Int}
    M_1ZZ_T::SparseArrays.SparseMatrixCSC{T, Int}
    M_2R::SparseArrays.SparseMatrixCSC{T, Int}
    M_2Z_T::SparseArrays.SparseMatrixCSC{T, Int}
    X0_1R::SparseArrays.SparseMatrixCSC{T, Int}
    X0T_1R::SparseArrays.SparseMatrixCSC{T, Int}
    X1_1R::SparseArrays.SparseMatrixCSC{T, Int}
    X1T_1R::SparseArrays.SparseMatrixCSC{T, Int}
    Y0_1R::SparseArrays.SparseMatrixCSC{T, Int}
    Y0T_1R::SparseArrays.SparseMatrixCSC{T, Int}
    Y1_1R::SparseArrays.SparseMatrixCSC{T, Int}
    Y1T_1R::SparseArrays.SparseMatrixCSC{T, Int}
    X0_1Z::SparseArrays.SparseMatrixCSC{T, Int}
    X0T_1Z::SparseArrays.SparseMatrixCSC{T, Int}
    X1_1Z::SparseArrays.SparseMatrixCSC{T, Int}
    X1T_1Z::SparseArrays.SparseMatrixCSC{T, Int}
    Y0_1Z::SparseArrays.SparseMatrixCSC{T, Int}
    Y0T_1Z::SparseArrays.SparseMatrixCSC{T, Int}
    Y1_1Z::SparseArrays.SparseMatrixCSC{T, Int}
    Y1T_1Z::SparseArrays.SparseMatrixCSC{T, Int}
    iota_V_free::Matrix{T}
    iota2::Matrix{T}
    e2_const::Matrix{T}
    area2::T
    R_q::Vector{T}
    Z_q::Vector{T}
    W_u::Matrix{T}
    W_V::Matrix{T}
    R2W_u::Matrix{T}
    R3W_u::Matrix{T}
    geom::_VelGeom{T, MVF, MDM}
    work::WK
    pcg_work::_VelPCGWorkspace{T}
    dissipation::DISS
end

function _check_vel_v0_dir(V0_dir::SimpleSplines.TensorProductBasis{T, 2}) where {T}
    bR, bZ = SimpleSplines.bases(V0_dir)
    dir_bc = (SimpleSplines.Dirichlet(), SimpleSplines.Dirichlet())
    if SimpleSplines.boundary(bR) != dir_bc || SimpleSplines.boundary(bZ) != dir_bc
        throw(ArgumentError(
            "MetriplecticMHDVelocity: V0_dir must have homogeneous Dirichlet() boundary " *
            "conditions on both axes for impermeable walls, got $(SimpleSplines.boundary(V0_dir))"))
    end
    mR = SimpleSplines.mesh(bR)
    mZ = SimpleSplines.mesh(bZ)
    bpR = SimpleSplines.breakpoints(mR)
    bpZ = SimpleSplines.breakpoints(mZ)
    if isempty(bpR) || !all(isfinite, bpR) || first(bpR) <= zero(T)
        throw(ArgumentError(
            "MetriplecticMHDVelocity: mR must satisfy R_min > 0 with finite breakpoints, " *
            "got R_min = $(isempty(bpR) ? nothing : first(bpR))"))
    end
    if isempty(bpZ) || !all(isfinite, bpZ)
        throw(ArgumentError("MetriplecticMHDVelocity: mZ must have finite breakpoints"))
    end
    if SimpleSplines.nbasis(bR) < 1 || SimpleSplines.nbasis(bZ) < 1
        throw(ArgumentError(
            "MetriplecticMHDVelocity: V0_dir must have at least one interior basis function per axis"))
    end
    return bR, bZ, mR, mZ
end

function MetriplecticMHDVelocity(
        dr::SimpleSplines.DeRhamComplex{T};
        gamma = convert(T, 5) / convert(T, 3),
        n_bg = convert(T, 0.1),
        T_bg = one(T),
        dissipation = nothing,
        wall_bc = :isolated
) where {T <: AbstractFloat}
    model_name = "MetriplecticMHDVelocity"
    dr.form === :div || throw(ArgumentError(
        "$model_name: DeRhamComplex must have form === :div, got $(repr(dr.form))"))
    _, _, mR, mZ = _check_vel_v0_dir(dr.V0)
    pR, pZ = SimpleSplines.degree(dr.V0)

    gamma_T = _validate_mt_gamma(model_name, gamma, T)
    n_bg_T = _validate_mt_pos_real(model_name, "n_bg", n_bg, T)
    T_bg_T = _validate_mt_pos_real(model_name, "T_bg", T_bg, T)
    if wall_bc !== :isolated && wall_bc !== :dirichlet
        throw(ArgumentError(
            "$model_name: wall_bc must be :isolated or :dirichlet, got $(repr(wall_bc))"))
    end
    diss = _validate_vel_dissipation(dissipation, T, pR, pZ)

    q0R, q0Z = SimpleSplines.quadratures(dr.Q0)
    ncR = SimpleSplines.ncells(mR)
    ncZ = SimpleSplines.ncells(mZ)
    nqR = length(SimpleSplines.quadrature_nodes(q0R)) ÷ ncR
    nqZ = length(SimpleSplines.quadrature_nodes(q0Z)) ÷ ncZ
    nq_tuple = (nqR, nqZ)

    bR_free = SimpleSplines.BSplineBasis(mR, pR, SimpleSplines.Free())
    bZ_free = SimpleSplines.BSplineBasis(mZ, pZ, SimpleSplines.Free())
    nR_free = SimpleSplines.nbasis(bR_free)::Int
    nZ_free = SimpleSplines.nbasis(bZ_free)::Int
    Q_R = length(SimpleSplines.quadrature_nodes(q0R))
    Q_Z = length(SimpleSplines.quadrature_nodes(q0Z))
    if Q_R < nR_free || Q_Z < nZ_free
        throw(ArgumentError(
            "$model_name: quadrature order nq = $nq_tuple yields fewer quadrature points " *
            "($Q_R, $Q_Z) than Free() basis functions ($nR_free, $nZ_free)"))
    end

    b_free = SimpleSplines.:⊗(bR_free, bZ_free)
    s_bg = _specific_entropy_from_nT(n_bg_T, T_bg_T, gamma_T)
    S_bg = n_bg_T * s_bg
    if !(isfinite(s_bg) && isfinite(S_bg))
        throw(ArgumentError(
            "$model_name: background specific entropy overflows $T for n_bg = $n_bg_T, T_bg = $T_bg_T"))
    end

    n_lift = fill(n_bg_T, nR_free, nZ_free)
    S_lift = fill(S_bg, nR_free, nZ_free)

    weight_V = (R, Z) -> R
    weight_mu = (R, Z) -> inv(R)
    fs_n = FieldSpace(b_free; nq = nq_tuple, dmax = 1, lift = n_lift, weight = weight_V)
    fs_S = FieldSpace(b_free; nq = nq_tuple, dmax = 1, lift = S_lift, weight = weight_V)
    fs_dir = FieldSpace(dr.V0; nq = nq_tuple, dmax = 1, weight = weight_mu)
    fs_wR = FieldSpace(dr.V1[1]; nq = nq_tuple, dmax = 1)
    fs_wZ = FieldSpace(dr.V1[2]; nq = nq_tuple, dmax = 1)
    fs_lam = FieldSpace(dr.V2; nq = nq_tuple, dmax = 1)

    qR_f, qZ_f = SimpleSplines.quadratures(fs_n.quadrature)
    qR_d, qZ_d = SimpleSplines.quadratures(fs_dir.quadrature)
    q1RR, q1RZ = SimpleSplines.quadratures(fs_wR.quadrature)
    q1ZR, q1ZZ = SimpleSplines.quadratures(fs_wZ.quadrature)
    q2R, q2Z = SimpleSplines.quadratures(dr.Q2)

    R_q = collect(T, SimpleSplines.quadrature_nodes(qR_f))
    Z_q = collect(T, SimpleSplines.quadrature_nodes(qZ_f))
    W_u = fs_n.W_unweighted
    W_V = fs_n.W_weighted
    R2W_u = Matrix{T}(undef, Q_R, Q_Z)
    R3W_u = Matrix{T}(undef, Q_R, Q_Z)
    for j in 1:Q_Z, i in 1:Q_R

        r = R_q[i]
        r2 = r * r
        r3 = r2 * r
        wu = W_u[i, j]
        r2w = r2 * wu
        r3w = r3 * wu
        if !(isfinite(r3w) && r3w > zero(T))
            throw(ArgumentError(
                "$model_name: R^3 quadrature weights overflow or underflow $T on the given domain"))
        end
        R2W_u[i, j] = r2w
        R3W_u[i, j] = r3w
    end

    M_R_V = SparseArrays.SparseMatrixCSC{T, Int}(
        SimpleSplines.weighted_matrix(qR_f, identity, 0, 0))
    M_Z_fT = SparseArrays.SparseMatrixCSC{T, Int}(
        transpose(SimpleSplines.mass_matrix(qZ_f)))
    M_V_free = SimpleSplines.KroneckerMass(
        SimpleSplines.BandedMass(M_R_V),
        SimpleSplines.mass_operator(qZ_f)
    )

    M_R_dmu = SparseArrays.SparseMatrixCSC{T, Int}(
        SimpleSplines.weighted_matrix(qR_d, inv, 0, 0))
    M_dir_mu = SimpleSplines.KroneckerMass(
        SimpleSplines.BandedMass(M_R_dmu),
        SimpleSplines.mass_operator(qZ_d)
    )
    M_R_dV = SparseArrays.SparseMatrixCSC{T, Int}(
        SimpleSplines.weighted_matrix(qR_d, identity, 0, 0))
    M_V_int = SimpleSplines.KroneckerMass(
        SimpleSplines.BandedMass(M_R_dV),
        SimpleSplines.mass_operator(qZ_d)
    )

    M_1RR_R3 = SparseArrays.SparseMatrixCSC{T, Int}(
        SimpleSplines.weighted_matrix(q1RR, r -> r * r * r, 0, 0))
    M_1RZ_T = SparseArrays.SparseMatrixCSC{T, Int}(
        transpose(SimpleSplines.mass_matrix(q1RZ)))
    M_1ZR_R3 = SparseArrays.SparseMatrixCSC{T, Int}(
        SimpleSplines.weighted_matrix(q1ZR, r -> r * r * r, 0, 0))
    M_1ZZ_T = SparseArrays.SparseMatrixCSC{T, Int}(
        transpose(SimpleSplines.mass_matrix(q1ZZ)))

    M_2R = SparseArrays.SparseMatrixCSC{T, Int}(SimpleSplines.mass_matrix(q2R))
    M_2Z_T = SparseArrays.SparseMatrixCSC{T, Int}(transpose(SimpleSplines.mass_matrix(q2Z)))

    Dx = SparseArrays.SparseMatrixCSC{T, Int}(dr.Dx)
    DxT = SparseArrays.SparseMatrixCSC{T, Int}(transpose(Dx))
    Dy = SparseArrays.SparseMatrixCSC{T, Int}(dr.Dy)
    DyT = SparseArrays.SparseMatrixCSC{T, Int}(transpose(Dy))

    X0_1R = fs_wR.X0
    X0T_1R = fs_wR.X0T
    X1_1R = fs_wR.X1
    X1T_1R = fs_wR.X1T
    Y0_1R = fs_wR.Y0
    Y0T_1R = fs_wR.Y0T
    Y1_1R = fs_wR.Y1
    Y1T_1R = fs_wR.Y1T

    X0_1Z = fs_wZ.X0
    X0T_1Z = fs_wZ.X0T
    X1_1Z = fs_wZ.X1
    X1T_1Z = fs_wZ.X1T
    Y0_1Z = fs_wZ.Y0
    Y0T_1Z = fs_wZ.Y0T
    Y1_1Z = fs_wZ.Y1
    Y1T_1Z = fs_wZ.Y1T

    iota_V_free = Matrix{T}(fs_n.X0 * W_V * fs_n.Y0T)
    ix2 = SimpleSplines.basis_integrals(q2R)
    iy2 = SimpleSplines.basis_integrals(q2Z)
    iota2 = Matrix{T}(ix2 * transpose(iy2))
    M2_op = SimpleSplines.mass_operator(dr.Q2)
    e2_const = Matrix{T}(M2_op \ iota2)
    area2 = convert(T, LinearAlgebra.dot(iota2, e2_const))

    bpR = SimpleSplines.breakpoints(mR)
    bpZ = SimpleSplines.breakpoints(mZ)
    R_min = first(bpR)
    R_max = last(bpR)
    Z_min = first(bpZ)
    Z_max = last(bpZ)
    R0 = inv(convert(T, 2)) * (R_min + R_max)

    mfs = MultiFieldSpace((; n = fs_n, S = fs_S, wR = fs_wR, wZ = fs_wZ), (;
        lambda = fs_lam))
    lay = FieldLayout(mfs)

    nR_d, nZ_d = size(dr.V0)
    nR_1R, nZ_1R = size(dr.V1[1])
    nR_1Z, nZ_1Z = size(dr.V1[2])
    nR_2, nZ_2 = size(dr.V2)
    work = _VelMHDWorkspace(
        T, nR_free, nZ_free, nR_d, nZ_d,
        nR_1R, nZ_1R, nR_1Z, nZ_1Z, nR_2, nZ_2,
        Q_R, Q_Z, M_V_free, M_dir_mu
    )
    pcg_work = _build_vel_pcg_workspace(b_free, dr.V0, Q_R, Q_Z)

    geom = _VelGeom{T, typeof(M_V_free), typeof(M_dir_mu)}(
        _ScalarOps(fs_n), _ScalarOps(fs_S), _ScalarOps(fs_dir),
        fs_n.lift, fs_S.lift,
        (nR_1R, nZ_1R), (nR_1Z, nZ_1Z), (nR_2, nZ_2),
        Dx, DxT, Dy, DyT,
        M_R_V, M_Z_fT, M_V_free, M_dir_mu, M_V_int,
        M_1RR_R3, M_1RZ_T, M_1ZR_R3, M_1ZZ_T, M_2R, M_2Z_T,
        X0_1R, X0T_1R, X1_1R, X1T_1R, Y0_1R, Y0T_1R, Y1_1R, Y1T_1R,
        X0_1Z, X0T_1Z, X1_1Z, X1T_1Z, Y0_1Z, Y0T_1Z, Y1_1Z, Y1T_1Z,
        iota2, e2_const, area2,
        R_q, Z_q, W_u, W_V, R2W_u, R3W_u,
        gamma_T, n_bg_T, R0
    )

    return MetriplecticMHDVelocity{
        T, typeof(dr), typeof(mfs), typeof(fs_dir),
        typeof(M_V_free), typeof(M_dir_mu), typeof(work), typeof(diss)
    }(
        dr, mfs, fs_dir, lay, wall_bc, gamma_T, n_bg_T, T_bg_T,
        R_min, R_max, Z_min, Z_max, R0,
        Dx, DxT, Dy, DyT,
        M_R_V, M_Z_fT, M_V_free, M_dir_mu, M_V_int,
        M_1RR_R3, M_1RZ_T, M_1ZR_R3, M_1ZZ_T, M_2R, M_2Z_T,
        X0_1R, X0T_1R, X1_1R, X1T_1R, Y0_1R, Y0T_1R, Y1_1R, Y1T_1R,
        X0_1Z, X0T_1Z, X1_1Z, X1T_1Z, Y0_1Z, Y0T_1Z, Y1_1Z, Y1T_1Z,
        iota_V_free, iota2, e2_const, area2,
        R_q, Z_q, W_u, W_V, R2W_u, R3W_u,
        geom, work, pcg_work, diss
    )
end

function MetriplecticMHDVelocity(
        V0_dir::SimpleSplines.TensorProductBasis{T, 2};
        gamma = convert(T, 5) / convert(T, 3),
        n_bg = convert(T, 0.1),
        T_bg = one(T),
        nq = nothing,
        dissipation = nothing,
        wall_bc = :isolated
) where {T <: AbstractFloat}
    _check_vel_v0_dir(V0_dir)
    pR, pZ = SimpleSplines.degree(V0_dir)
    nq_tuple = _validate_mt_nq("MetriplecticMHDVelocity", nq, pR, pZ)
    dr = SimpleSplines.DeRhamComplex(V0_dir; form = :div, nq = nq_tuple, dmax = 1)
    return MetriplecticMHDVelocity(
        dr; gamma = gamma, n_bg = n_bg, T_bg = T_bg,
        dissipation = dissipation, wall_bc = wall_bc)
end

function MetriplecticMHDVelocity(
        mR::SimpleSplines.Mesh{T},
        mZ::SimpleSplines.Mesh{T},
        p::Union{Integer, Tuple{Integer, Integer}};
        gamma = convert(T, 5) / convert(T, 3),
        n_bg = convert(T, 0.1),
        T_bg = one(T),
        nq = nothing,
        dissipation = nothing,
        wall_bc = :isolated
) where {T <: AbstractFloat}
    model_name = "MetriplecticMHDVelocity"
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
    bR_dir = SimpleSplines.BSplineBasis(mR, pR, SimpleSplines.Dirichlet())
    bZ_dir = SimpleSplines.BSplineBasis(mZ, pZ, SimpleSplines.Dirichlet())
    if SimpleSplines.nbasis(bR_dir) < 1 || SimpleSplines.nbasis(bZ_dir) < 1
        throw(ArgumentError(
            "$model_name: Dirichlet space must have at least one interior basis function per axis"))
    end
    V0_dir = SimpleSplines.:⊗(bR_dir, bZ_dir)
    return MetriplecticMHDVelocity(
        V0_dir; gamma = gamma, n_bg = n_bg, T_bg = T_bg,
        nq = nq, dissipation = dissipation, wall_bc = wall_bc)
end

Base.eltype(::MetriplecticMHDVelocity{T}) where {T} = T
Base.eltype(::Type{<:MetriplecticMHDVelocity{T}}) where {T} = T
field_space(model::MetriplecticMHDVelocity) = model.space
layout(model::MetriplecticMHDVelocity) = model.layout
has_gauge(::MetriplecticMHDVelocity) = true

@inline function _vel_pin_wall_n(model::MetriplecticMHDVelocity)
    return model.wall_bc === :dirichlet && _pins_wall_m(model.dissipation)
end
@inline function _vel_pin_wall_S(model::MetriplecticMHDVelocity)
    return model.wall_bc === :dirichlet && _pins_wall_stilde(model.dissipation)
end
@inline function _vel_pin_wall(model::MetriplecticMHDVelocity)
    return _vel_pin_wall_n(model) || _vel_pin_wall_S(model)
end

@inline function _get_vel_scratch(model::MetriplecticMHDVelocity{T}, ::Type{R}) where {T, R}
    if R === T
        return model.work
    else
        g = model.geom
        nR_f, nZ_f = g.fs_n.sz
        nR_d, nZ_d = g.fs_dir.sz
        nR_1R, nZ_1R = g.sz_1R
        nR_1Z, nZ_1Z = g.sz_1Z
        nR_2, nZ_2 = g.sz_2
        Q_R, Q_Z = size(g.W_u)
        return _VelMHDWorkspace(
            R, nR_f, nZ_f, nR_d, nZ_d,
            nR_1R, nZ_1R, nR_1Z, nZ_1Z, nR_2, nZ_2,
            Q_R, Q_Z, g.M_V_free, g.M_dir_mu
        )
    end
end

# ---------------------------------------------------------------------------
# Shared-quadrature weak operators and Leray projector leray_project!
# ---------------------------------------------------------------------------

@inline function _vel_project_load_V!(
        dst::Matrix{R}, load_buf::Matrix{R}, q_buf::Matrix{R},
        fs_f::Union{FieldSpace, _ScalarOps}, M_V_free::SimpleSplines.KroneckerMass,
        w::_VelMHDWorkspace{R}
) where {R}
    LinearAlgebra.mul!(w.tmp_qR_f, q_buf, fs_f.Y0T)
    LinearAlgebra.mul!(load_buf, fs_f.X0, w.tmp_qR_f)
    SimpleSplines.mass_solve!(dst, M_V_free, load_buf, w.work_free)
    return dst
end

# Solve for mass rate ndot: zero boundary DOFs and solve interior DOFs via M_V_int when
# wall_bc = :dirichlet pins boundary density DOFs; otherwise solve on full V0_free.
@inline function _vel_solve_ndot!(
        dst::Matrix{R},
        g::_VelGeom{T},
        pin_n::Bool,
        rhs::Matrix{R},
        w::_VelMHDWorkspace{R}
) where {T, R}
    if pin_n
        fill!(dst, zero(R))
        nR_f, nZ_f = size(rhs)
        tmp_in = w.tmp_d
        tmp_out = w.tmp_d2
        @inbounds for j in 2:(nZ_f - 1), i in 2:(nR_f - 1)

            tmp_in[i - 1, j - 1] = rhs[i, j]
        end
        SimpleSplines.mass_solve!(tmp_out, g.M_V_int, tmp_in, w.work_dir)
        @inbounds for j in 2:(nZ_f - 1), i in 2:(nR_f - 1)

            dst[i, j] = tmp_out[i - 1, j - 1]
        end
    else
        SimpleSplines.mass_solve!(dst, g.M_V_free, rhs, w.work_free)
    end
    return dst
end

# Apply A_n * phi = dr.G' * M_{n R^3} * dr.G * phi = S_{n R^2} * phi on shared quadrature.
function _vel_apply_An_precomputed!(
        out::Matrix{T},
        fs_d::_ScalarOps{T},
        phi_mat::Matrix{T},
        pw::_VelPCGWorkspace{T}
) where {T}
    LinearAlgebra.mul!(pw.tmp_qR_d, fs_d.X1T, phi_mat)
    LinearAlgebra.mul!(pw.phi_R, pw.tmp_qR_d, fs_d.Y0)
    LinearAlgebra.mul!(pw.tmp_qR_d, fs_d.X0T, phi_mat)
    LinearAlgebra.mul!(pw.phi_Z, pw.tmp_qR_d, fs_d.Y1)

    coeff_q = pw.coeff_q
    q_buf = pw.q_buf
    phi_R = pw.phi_R
    phi_Z = pw.phi_Z
    @inbounds for idx in eachindex(q_buf, coeff_q, phi_R)
        q_buf[idx] = coeff_q[idx] * phi_R[idx]
    end
    LinearAlgebra.mul!(pw.tmp_qR_d, q_buf, fs_d.Y0T)
    LinearAlgebra.mul!(out, fs_d.X1, pw.tmp_qR_d)

    @inbounds for idx in eachindex(q_buf, coeff_q, phi_Z)
        q_buf[idx] = coeff_q[idx] * phi_Z[idx]
    end
    LinearAlgebra.mul!(pw.tmp_qR_d, q_buf, fs_d.Y1T)
    LinearAlgebra.mul!(out, fs_d.X0, pw.tmp_qR_d, one(T), one(T))
    return out
end

@inline function _vel_apply_An_precomputed!(
        out::Matrix{T},
        model::MetriplecticMHDVelocity{T},
        phi_mat::Matrix{T},
        pw::_VelPCGWorkspace{T}
) where {T}
    return _vel_apply_An_precomputed!(out, model.geom.fs_dir, phi_mat, pw)
end

function _vel_eval_congruent_scaling!(
        pw::_VelPCGWorkspace{T},
        n_mat::AbstractMatrix,
        n_scale::T,
        fn::String
) where {T}
    LinearAlgebra.mul!(pw.tmp_nodes, pw.E_R, n_mat)
    LinearAlgebra.mul!(pw.n_nodes, pw.tmp_nodes, pw.E_Z_T)
    neg_exp = -inv(convert(T, 2))
    log_ns = log(n_scale)
    n_nodes = pw.n_nodes
    D_out = pw.D
    d_min = T(Inf)
    d_max = zero(T)
    @inbounds for idx in eachindex(n_nodes, D_out)
        nv = convert(T, n_nodes[idx])
        if !(isfinite(nv) && nv > zero(T))
            throw(ArgumentError(
                "$fn: density n must be finite and strictly positive at interior Greville nodes, got $nv"))
        end
        d_val = exp(neg_exp * (log(nv) - log_ns))
        if !(isfinite(d_val) && d_val > zero(T))
            throw(ArgumentError(
                "$fn: congruent density scaling overflowed or underflowed in $T for n = $nv"))
        end
        D_out[idx] = d_val
        if d_val < d_min
            d_min = d_val
        end
        if d_val > d_max
            d_max = d_val
        end
    end
    # Center D symmetrically around 1 via an exact power-of-2 shift so D^2 stays well-scaled
    # even under extreme density contrasts.
    shift = (exponent(d_min) + exponent(d_max)) ÷ 2
    if shift != 0
        inv_s = ldexp(one(T), -shift)
        @inbounds for idx in eachindex(D_out)
            D_out[idx] *= inv_s
        end
    end
    return D_out
end

function _vel_pcg_pass!(
        x_out::Matrix{T},
        b::Matrix{T},
        fs_d::_ScalarOps{T},
        pw::_VelPCGWorkspace{T},
        fn::String
) where {T}
    b_max = zero(T)
    @inbounds for idx in eachindex(b)
        ab = abs(b[idx])
        isfinite(ab) || throw(ArgumentError("$fn: Leray right-hand side is non-finite"))
        if ab > b_max
            b_max = ab
        end
    end
    if iszero(b_max)
        fill!(x_out, zero(T))
        return true
    end

    b_scale = ldexp(one(T), exponent(b_max))
    r = pw.r
    z = pw.z
    p = pw.p
    Ap = pw.Ap
    D = pw.D
    tmp_ps = pw.tmp_ps

    fill!(x_out, zero(T))
    s_sq = zero(T)
    @inbounds for idx in eachindex(r, b)
        rv = b[idx] / b_scale
        r[idx] = rv
        s_sq += rv * rv
    end
    b_scaled_norm = sqrt(s_sq)
    tol_strict = eps(T) * b_scaled_norm
    tol_soft = convert(T, 8) * eps(T) * b_scaled_norm

    _apply_congruent_poisson!(z, D, tmp_ps, pw.poisson_solver, r)
    rz = convert(T, LinearAlgebra.dot(r, z))
    if !(isfinite(rz) && rz > zero(T))
        throw(ArgumentError("$fn: Leray preconditioner failed SPD check"))
    end
    copyto!(p, z)

    maxiter = max(200, 4 * length(b))
    prev_norm = b_scaled_norm
    converged = false
    for k in 1:maxiter
        _vel_apply_An_precomputed!(Ap, fs_d, p, pw)
        pAp = convert(T, LinearAlgebra.dot(p, Ap))
        if !(isfinite(pAp) && pAp > zero(T))
            throw(ArgumentError("$fn: Leray elliptic operator is not symmetric positive definite"))
        end
        alpha = rz / pAp
        if !isfinite(alpha)
            throw(ArgumentError("$fn: Leray PCG encountered non-finite step size"))
        end
        @inbounds for idx in eachindex(x_out, p, r, Ap)
            x_out[idx] += alpha * p[idx]
            r[idx] -= alpha * Ap[idx]
        end
        r_norm = convert(T, LinearAlgebra.norm(r))
        if !isfinite(r_norm)
            throw(ArgumentError("$fn: Leray PCG residual became non-finite"))
        end
        if r_norm <= tol_strict || (r_norm <= tol_soft && r_norm >= prev_norm)
            converged = true
            break
        end
        if k == maxiter
            break
        end
        prev_norm = r_norm
        _apply_congruent_poisson!(z, D, tmp_ps, pw.poisson_solver, r)
        rz_new = convert(T, LinearAlgebra.dot(r, z))
        if !isfinite(rz_new)
            throw(ArgumentError("$fn: Leray PCG preconditioner dot product became non-finite"))
        end
        if rz_new <= zero(T)
            if r_norm <= tol_soft
                converged = true
                break
            end
            throw(ArgumentError("$fn: Leray preconditioner failed SPD check"))
        end
        beta = rz_new / rz
        @inbounds for idx in eachindex(p, z)
            p[idx] = z[idx] + beta * p[idx]
        end
        rz = rz_new
    end

    @inbounds for idx in eachindex(x_out)
        x_out[idx] *= b_scale
    end
    return converged
end

@noinline function _vel_pcg_solve!(
        phi::Matrix{T},
        fs_d::_ScalarOps{T},
        pw::_VelPCGWorkspace{T},
        fn::String
) where {T}
    b = pw.rhs

    b_max = zero(T)
    @inbounds for idx in eachindex(b)
        ab = abs(b[idx])
        isfinite(ab) || throw(ArgumentError("$fn: Leray right-hand side is non-finite"))
        if ab > b_max
            b_max = ab
        end
    end
    if iszero(b_max)
        fill!(phi, zero(T))
        return phi
    end

    rhs_norm = convert(T, LinearAlgebra.norm(b))
    _vel_pcg_pass!(phi, b, fs_d, pw, fn)

    # One residual-correction (iterative refinement) pass eliminates recursive PCG drift
    # on high-degree (p = 4) and high-contrast density fields.
    _vel_apply_An_precomputed!(pw.Ap, fs_d, phi, pw)
    @inbounds for idx in eachindex(b, pw.Ap)
        b[idx] -= pw.Ap[idx]
    end
    r_true_norm = convert(T, LinearAlgebra.norm(b))
    if !isfinite(r_true_norm)
        throw(ArgumentError("$fn: Leray PCG residual became non-finite"))
    end
    if r_true_norm > zero(T)
        _vel_pcg_pass!(pw.phi_sol, b, fs_d, pw, fn)
        @inbounds for idx in eachindex(phi, pw.phi_sol)
            phi[idx] += pw.phi_sol[idx]
        end
        _vel_apply_An_precomputed!(pw.Ap, fs_d, pw.phi_sol, pw)
        @inbounds for idx in eachindex(b, pw.Ap)
            b[idx] -= pw.Ap[idx]
        end
        r_true_norm = convert(T, LinearAlgebra.norm(b))
    end
    if !(isfinite(r_true_norm) && r_true_norm <= sqrt(eps(T)) * rhs_norm)
        throw(ArgumentError(
            "$fn: Leray PCG did not converge (relative residual = $(r_true_norm / rhs_norm))"))
    end
    return phi
end

@noinline function _leray_project_matrices!(
        wR_out::AbstractMatrix{T},
        wZ_out::AbstractMatrix{T},
        g::_VelGeom{T},
        w::_VelMHDWorkspace{T},
        pw::_VelPCGWorkspace{T},
        n_mat::AbstractMatrix,
        wR_in::AbstractMatrix,
        wZ_in::AbstractMatrix,
        fn::String
) where {T}
    fs_n = g.fs_n

    # Validate all inputs BEFORE writing wR_out / wZ_out.
    @inbounds for idx in eachindex(n_mat)
        isfinite(n_mat[idx]) || throw(ArgumentError(
            "$fn: density n must be finite and strictly positive, got $(n_mat[idx])"))
    end
    w_max = zero(T)
    @inbounds for idx in eachindex(wR_in)
        v = wR_in[idx]
        isfinite(v) || throw(ArgumentError(
            "$fn: w_in contains non-finite entries"))
        av = abs(v)
        if av > w_max
            w_max = av
        end
    end
    @inbounds for idx in eachindex(wZ_in)
        v = wZ_in[idx]
        isfinite(v) || throw(ArgumentError(
            "$fn: w_in contains non-finite entries"))
        av = abs(v)
        if av > w_max
            w_max = av
        end
    end

    LinearAlgebra.mul!(w.tmp_qR_f, fs_n.X0T, n_mat)
    LinearAlgebra.mul!(w.n1_q, w.tmp_qR_f, fs_n.Y0)
    n1_q = w.n1_q
    n_max = zero(T)
    @inbounds for idx in eachindex(n1_q)
        nv = n1_q[idx]
        if !(isfinite(nv) && nv > zero(T))
            throw(ArgumentError(
                "$fn: density n must be finite and strictly positive on the domain, got $nv"))
        end
        if nv > n_max
            n_max = nv
        end
    end

    # Power-of-2 normalization of n and coeff_q = (n / n_scale) * R3W_u keeps A_n * phi = rhs
    # exactly invariant while preventing overflow/underflow at extreme density or R scales.
    n_scale = ldexp(one(T), exponent(n_max))
    R3W_u = g.R3W_u
    coeff_q = pw.coeff_q
    c_max = zero(T)
    @inbounds for idx in eachindex(n1_q, R3W_u, coeff_q)
        cv = (n1_q[idx] / n_scale) * R3W_u[idx]
        coeff_q[idx] = cv
        if cv > c_max
            c_max = cv
        end
    end
    if !(isfinite(c_max) && c_max > zero(T))
        throw(ArgumentError(
            "$fn: Leray density weight overflowed or underflowed in $T"))
    end
    c_scale = ldexp(one(T), exponent(c_max))
    @inbounds for idx in eachindex(coeff_q)
        coeff_q[idx] /= c_scale
    end

    _vel_eval_congruent_scaling!(pw, n_mat, n_scale, fn)

    if iszero(w_max)
        fill!(wR_out, zero(T))
        fill!(wZ_out, zero(T))
        return nothing
    end

    # Scale w_in by exact power of 2 before forming coeff_q * w products (prevents overflow near floatmax).
    w_scale = ldexp(one(T), exponent(w_max))
    @inbounds for idx in eachindex(w.wR_mid, wR_in)
        w.wR_mid[idx] = wR_in[idx] / w_scale
    end
    @inbounds for idx in eachindex(w.wZ_mid, wZ_in)
        w.wZ_mid[idx] = wZ_in[idx] / w_scale
    end

    # rhs = dr.G' * M_{n R^3} * w_in_scaled = MwR * Dy - Dx' * MwZ
    LinearAlgebra.mul!(w.tmp_qR_1R, g.X0T_1R, w.wR_mid)
    LinearAlgebra.mul!(w.wR1_q, w.tmp_qR_1R, g.Y0_1R)
    LinearAlgebra.mul!(w.tmp_qR_1Z, g.X0T_1Z, w.wZ_mid)
    LinearAlgebra.mul!(w.wZ1_q, w.tmp_qR_1Z, g.Y0_1Z)

    @inbounds for idx in eachindex(w.q_buf1, coeff_q, w.wR1_q)
        w.q_buf1[idx] = coeff_q[idx] * w.wR1_q[idx]
    end
    LinearAlgebra.mul!(w.tmp_qR_1R, w.q_buf1, g.Y0T_1R)
    LinearAlgebra.mul!(w.tmp_1R, g.X0_1R, w.tmp_qR_1R)

    @inbounds for idx in eachindex(w.q_buf2, coeff_q, w.wZ1_q)
        w.q_buf2[idx] = coeff_q[idx] * w.wZ1_q[idx]
    end
    LinearAlgebra.mul!(w.tmp_qR_1Z, w.q_buf2, g.Y0T_1Z)
    LinearAlgebra.mul!(w.tmp_1Z, g.X0_1Z, w.tmp_qR_1Z)

    LinearAlgebra.mul!(pw.rhs, w.tmp_1R, g.Dy)
    LinearAlgebra.mul!(pw.rhs, g.DxT, w.tmp_1Z, -one(T), one(T))

    # Solve A_n * phi = rhs via preconditioned CG into w.tmp_d
    _vel_pcg_solve!(w.tmp_d, g.fs_dir, pw, fn)

    # w_out = w_scale * dr.G * phi = w_scale * (phi * Dy', -Dx * phi)
    LinearAlgebra.mul!(wR_out, w.tmp_d, g.DyT)
    LinearAlgebra.mul!(wZ_out, g.Dx, w.tmp_d, -one(T), zero(T))
    @inbounds for idx in eachindex(wR_out)
        wR_out[idx] *= w_scale
    end
    @inbounds for idx in eachindex(wZ_out)
        wZ_out[idx] *= w_scale
    end
    return nothing
end

@doc raw"""
    leray_project!(w_out::AbstractVector, model::MetriplecticMHDVelocity{T},
                   n::AbstractVecOrMat, w_in::AbstractVector) -> w_out

Compute the ``L^2_n``-orthogonal Leray projection
``\mathbb{P}_n : V^1_{\mathrm{div}} \to \mathrm{ran}(\mathrm{curl}) = \ker(\mathrm{div})``
for [`MetriplecticMHDVelocity`](@ref), writing the projected 1-form coefficients
``\hat{w}_{\mathrm{out}} = \mathrm{dr.G}\,\hat{\Phi}`` into `w_out` and returning `w_out`.

Solves ``\mathrm{dr.G}^\top \mathbb{M}_{n R^3} \mathrm{dr.G}\,\hat{\Phi} = \mathrm{dr.G}^\top \mathbb{M}_{n R^3} \hat{w}_{\mathrm{in}}``
via matrix-free preconditioned conjugate gradients using congruent density-scaled
tensor-product spectral Dirichlet Poisson solves on `dr.V0`, allocating zero bytes on matching
`Vector{T}` buffers. Supports in-place projection (`w_out === w_in`). Throws `ArgumentError`
if `n` is non-positive or non-finite on the domain or `w_in` contains non-finite entries.

```jldoctest
julia> mR = UniformMesh(4, 9.5 .. 10.5); mZ = UniformMesh(4, -0.5 .. 0.5);

julia> m = MetriplecticMHDVelocity(mR, mZ, 2);

julia> n = fill(1.0, size(field_space(m).dynamical.n)...);

julia> nw = prod(size(m.complex.V1[1])) + prod(size(m.complex.V1[2]));

julia> w_out = zeros(nw); leray_project!(w_out, m, n, ones(nw));

julia> maximum(abs, m.complex.C * w_out) < 1e-13
true
```
"""
@noinline function leray_project!(
        w_out::AbstractVector,
        model::MetriplecticMHDVelocity{T},
        n::AbstractVecOrMat,
        w_in::AbstractVector
) where {T}
    fn = "leray_project!"
    g = model.geom
    sz_f = g.fs_n.sz
    sz_1R = g.sz_1R
    sz_1Z = g.sz_1Z
    nf = prod(sz_f)
    n1R = prod(sz_1R)
    n1Z = prod(sz_1Z)
    nw = n1R + n1Z

    Base.has_offset_axes(w_out) && _throw_mt_offset(fn, "w_out")
    Base.has_offset_axes(w_in) && _throw_mt_offset(fn, "w_in")
    Base.has_offset_axes(n) && _throw_mt_offset(fn, "n")
    length(w_out) == nw || _throw_mt_length(fn, "w_out", length(w_out), nw)
    length(w_in) == nw || _throw_mt_length(fn, "w_in", length(w_in), nw)
    if n isa AbstractMatrix
        size(n) == sz_f || throw(DimensionMismatch(
            "$fn: n has size $(size(n)), expected $sz_f"))
    else
        length(n) == nf || _throw_mt_length(fn, "n", length(n), nf)
    end
    eltype(w_out) === T || throw(ArgumentError(
        "$fn: w_out element type $(eltype(w_out)) must match model element type $T"))
    eltype(w_in) === T || throw(ArgumentError(
        "$fn: w_in element type $(eltype(w_in)) must match model element type $T"))
    eltype(n) === T || throw(ArgumentError(
        "$fn: n element type $(eltype(n)) must match model element type $T"))

    n_mat = if n isa AbstractMatrix
        n
    else
        copyto!(model.work.tmp_f, n)
        model.work.tmp_f
    end
    wR_in = reshape(view(w_in, 1:n1R), sz_1R)
    wZ_in = reshape(view(w_in, (n1R + 1):nw), sz_1Z)
    wR_out = reshape(view(w_out, 1:n1R), sz_1R)
    wZ_out = reshape(view(w_out, (n1R + 1):nw), sz_1Z)

    _leray_project_matrices!(
        wR_out, wZ_out, g, model.work, model.pcg_work, n_mat, wR_in, wZ_in, fn)
    return w_out
end

# ---------------------------------------------------------------------------
# Internal thermodynamic and vorticity projection kernels
# ---------------------------------------------------------------------------

@noinline function _vel_compute_functional_derivs!(
        g::_VelGeom{T},
        n_mat::AbstractMatrix,
        S_mat::AbstractMatrix,
        wR_mat::AbstractMatrix,
        wZ_mat::AbstractMatrix,
        w::_VelMHDWorkspace{R};
        need_B::Bool = false
) where {T, R}
    fs_n = g.fs_n
    LinearAlgebra.mul!(w.tmp_qR_f, fs_n.X0T, n_mat)
    LinearAlgebra.mul!(w.n1_q, w.tmp_qR_f, fs_n.Y0)
    LinearAlgebra.mul!(w.tmp_qR_f, fs_n.X0T, S_mat)
    LinearAlgebra.mul!(w.S1_q, w.tmp_qR_f, fs_n.Y0)

    LinearAlgebra.mul!(w.tmp_qR_1R, g.X0T_1R, wR_mat)
    LinearAlgebra.mul!(w.wR1_q, w.tmp_qR_1R, g.Y0_1R)
    LinearAlgebra.mul!(w.tmp_qR_1Z, g.X0T_1Z, wZ_mat)
    LinearAlgebra.mul!(w.wZ1_q, w.tmp_qR_1Z, g.Y0_1Z)

    n_q = w.n1_q
    S_q = w.S1_q
    wR_q = w.wR1_q
    wZ_q = w.wZ1_q
    R_q = g.R_q
    W_V = g.W_V
    q_hA = w.q_buf1
    q_hB = w.q_buf2
    q_T = w.q_buf3

    gamma = convert(R, g.gamma)
    gm1 = gamma - one(R)
    g_over_gm1 = gamma / gm1
    half = inv(convert(R, 2))
    nanR = convert(R, NaN)
    Q_R, Q_Z = size(n_q)

    @inbounds for j in 1:Q_Z, i in 1:Q_R

        nv = n_q[i, j]
        Sv = S_q[i, j]
        wr = wR_q[i, j]
        wz = wZ_q[i, j]
        if nv > zero(R)
            s = Sv / nv
            Tv = (nv^gm1) * exp(gm1 * s)
            much = iszero(Tv) ? zero(R) : (g_over_gm1 - s) * Tv
            r = convert(R, R_q[i])
            k_kin = half * (r * r) * (wr * wr + wz * wz)
            wv = convert(R, W_V[i, j])
            q_hA[i, j] = wv * (much - k_kin)
            if need_B
                q_hB[i, j] = wv * (much + k_kin)
            end
            q_T[i, j] = wv * Tv
        else
            q_hA[i, j] = nanR
            if need_B
                q_hB[i, j] = nanR
            end
            q_T[i, j] = nanR
        end
    end

    _vel_project_load_V!(w.Hn_A_hat, w.load_buf, q_hA, fs_n, g.M_V_free, w)
    if need_B
        _vel_project_load_V!(w.Hn_B_hat, w.load_buf, q_hB, fs_n, g.M_V_free, w)
    end
    _vel_project_load_V!(w.T_hat, w.load_buf, q_T, fs_n, g.M_V_free, w)
    return nothing
end

@inline function _vel_compute_functional_derivs!(
        model::MetriplecticMHDVelocity{T},
        n_mat::AbstractMatrix,
        S_mat::AbstractMatrix,
        wR_mat::AbstractMatrix,
        wZ_mat::AbstractMatrix,
        w::_VelMHDWorkspace{R};
        need_B::Bool = _vel_needs_type_b(model.dissipation)
) where {T, R}
    return _vel_compute_functional_derivs!(
        model.geom, n_mat, S_mat, wR_mat, wZ_mat, w; need_B = need_B)
end

@noinline function _vel_compute_functional_derivs_and_jvp!(
        g::_VelGeom{T},
        n_mat::AbstractMatrix,
        S_mat::AbstractMatrix,
        wR_mat::AbstractMatrix,
        wZ_mat::AbstractMatrix,
        dn_mat::AbstractMatrix,
        dS_mat::AbstractMatrix,
        dwR_mat::AbstractMatrix,
        dwZ_mat::AbstractMatrix,
        w::_VelMHDWorkspace{R};
        need_B::Bool = false
) where {T, R}
    fs_n = g.fs_n
    LinearAlgebra.mul!(w.tmp_qR_f, fs_n.X0T, n_mat)
    LinearAlgebra.mul!(w.n1_q, w.tmp_qR_f, fs_n.Y0)
    LinearAlgebra.mul!(w.tmp_qR_f, fs_n.X0T, S_mat)
    LinearAlgebra.mul!(w.S1_q, w.tmp_qR_f, fs_n.Y0)
    LinearAlgebra.mul!(w.tmp_qR_f, fs_n.X0T, dn_mat)
    LinearAlgebra.mul!(w.dn_q, w.tmp_qR_f, fs_n.Y0)
    LinearAlgebra.mul!(w.tmp_qR_f, fs_n.X0T, dS_mat)
    LinearAlgebra.mul!(w.dS_q, w.tmp_qR_f, fs_n.Y0)

    LinearAlgebra.mul!(w.tmp_qR_1R, g.X0T_1R, wR_mat)
    LinearAlgebra.mul!(w.wR1_q, w.tmp_qR_1R, g.Y0_1R)
    LinearAlgebra.mul!(w.tmp_qR_1Z, g.X0T_1Z, wZ_mat)
    LinearAlgebra.mul!(w.wZ1_q, w.tmp_qR_1Z, g.Y0_1Z)
    LinearAlgebra.mul!(w.tmp_qR_1R, g.X0T_1R, dwR_mat)
    LinearAlgebra.mul!(w.dwR_q, w.tmp_qR_1R, g.Y0_1R)
    LinearAlgebra.mul!(w.tmp_qR_1Z, g.X0T_1Z, dwZ_mat)
    LinearAlgebra.mul!(w.dwZ_q, w.tmp_qR_1Z, g.Y0_1Z)

    n_q = w.n1_q
    S_q = w.S1_q
    dn_q = w.dn_q
    dS_q = w.dS_q
    wR_q = w.wR1_q
    wZ_q = w.wZ1_q
    dwR_q = w.dwR_q
    dwZ_q = w.dwZ_q
    R_q = g.R_q
    W_V = g.W_V
    q_hA = w.q_buf1
    q_hB = w.q_buf2
    q_T = w.q_buf3
    q_dhA = w.q_buf4
    q_dhB = w.q_buf5
    q_dT = w.q_buf6

    gamma = convert(R, g.gamma)
    gm1 = gamma - one(R)
    g_over_gm1 = gamma / gm1
    half = inv(convert(R, 2))
    nanR = convert(R, NaN)
    Q_R, Q_Z = size(n_q)

    @inbounds for j in 1:Q_Z, i in 1:Q_R

        nv = n_q[i, j]
        Sv = S_q[i, j]
        dnv = dn_q[i, j]
        dSv = dS_q[i, j]
        wr = wR_q[i, j]
        wz = wZ_q[i, j]
        dwr = dwR_q[i, j]
        dwz = dwZ_q[i, j]
        if nv > zero(R)
            s = Sv / nv
            Tv = (nv^gm1) * exp(gm1 * s)
            if iszero(Tv)
                much = zero(R)
                dTv = zero(R)
                dmuch = zero(R)
            else
                much = (g_over_gm1 - s) * Tv
                d_dn = _mt_mul_div(Tv, dnv, nv)
                d_dS = _mt_mul_div(Tv, dSv, nv)
                one_m_s = one(R) - s
                dTv = gm1 * (one_m_s * d_dn + d_dS)
                dmuch = d_dn + gm1 * one_m_s * (one_m_s * d_dn + d_dS)
            end
            r = convert(R, R_q[i])
            r2 = r * r
            k_kin = half * r2 * (wr * wr + wz * wz)
            dk_kin = r2 * (wr * dwr + wz * dwz)
            wv = convert(R, W_V[i, j])
            q_hA[i, j] = wv * (much - k_kin)
            q_dhA[i, j] = wv * (dmuch - dk_kin)
            if need_B
                q_hB[i, j] = wv * (much + k_kin)
                q_dhB[i, j] = wv * (dmuch + dk_kin)
            end
            q_T[i, j] = wv * Tv
            q_dT[i, j] = wv * dTv
        else
            q_hA[i, j] = nanR
            q_dhA[i, j] = nanR
            if need_B
                q_hB[i, j] = nanR
                q_dhB[i, j] = nanR
            end
            q_T[i, j] = nanR
            q_dT[i, j] = nanR
        end
    end

    _vel_project_load_V!(w.Hn_A_hat, w.load_buf, q_hA, fs_n, g.M_V_free, w)
    _vel_project_load_V!(w.dHn_A_hat, w.load_buf, q_dhA, fs_n, g.M_V_free, w)
    if need_B
        _vel_project_load_V!(w.Hn_B_hat, w.load_buf, q_hB, fs_n, g.M_V_free, w)
        _vel_project_load_V!(w.dHn_B_hat, w.load_buf, q_dhB, fs_n, g.M_V_free, w)
    end
    _vel_project_load_V!(w.T_hat, w.load_buf, q_T, fs_n, g.M_V_free, w)
    _vel_project_load_V!(w.dT_hat, w.load_buf, q_dT, fs_n, g.M_V_free, w)
    return nothing
end

@noinline function _vel_compute_dg_functional_derivs!(
        g::_VelGeom{T},
        n1_mat::AbstractMatrix, S1_mat::AbstractMatrix,
        wR1_mat::AbstractMatrix, wZ1_mat::AbstractMatrix,
        n2_mat::AbstractMatrix, S2_mat::AbstractMatrix,
        wR2_mat::AbstractMatrix, wZ2_mat::AbstractMatrix,
        w::_VelMHDWorkspace{R};
        need_B::Bool = false
) where {T, R}
    fs_n = g.fs_n
    LinearAlgebra.mul!(w.tmp_qR_f, fs_n.X0T, n1_mat)
    LinearAlgebra.mul!(w.n1_q, w.tmp_qR_f, fs_n.Y0)
    LinearAlgebra.mul!(w.tmp_qR_f, fs_n.X0T, S1_mat)
    LinearAlgebra.mul!(w.S1_q, w.tmp_qR_f, fs_n.Y0)
    LinearAlgebra.mul!(w.tmp_qR_f, fs_n.X0T, n2_mat)
    LinearAlgebra.mul!(w.n2_q, w.tmp_qR_f, fs_n.Y0)
    LinearAlgebra.mul!(w.tmp_qR_f, fs_n.X0T, S2_mat)
    LinearAlgebra.mul!(w.S2_q, w.tmp_qR_f, fs_n.Y0)

    LinearAlgebra.mul!(w.tmp_qR_1R, g.X0T_1R, wR1_mat)
    LinearAlgebra.mul!(w.wR1_q, w.tmp_qR_1R, g.Y0_1R)
    LinearAlgebra.mul!(w.tmp_qR_1Z, g.X0T_1Z, wZ1_mat)
    LinearAlgebra.mul!(w.wZ1_q, w.tmp_qR_1Z, g.Y0_1Z)
    LinearAlgebra.mul!(w.tmp_qR_1R, g.X0T_1R, wR2_mat)
    LinearAlgebra.mul!(w.wR2_q, w.tmp_qR_1R, g.Y0_1R)
    LinearAlgebra.mul!(w.tmp_qR_1Z, g.X0T_1Z, wZ2_mat)
    LinearAlgebra.mul!(w.wZ2_q, w.tmp_qR_1Z, g.Y0_1Z)

    n1_q = w.n1_q
    S1_q = w.S1_q
    n2_q = w.n2_q
    S2_q = w.S2_q
    nm_q = w.nm_q
    Sm_q = w.Sm_q
    wR1_q = w.wR1_q
    wZ1_q = w.wZ1_q
    wR2_q = w.wR2_q
    wZ2_q = w.wZ2_q
    wRm_q = w.wRm_q
    wZm_q = w.wZm_q
    R_q = g.R_q
    W_V = g.W_V
    q_hA = w.q_buf1
    q_hB = w.q_buf2
    q_T = w.q_buf3

    gamma = convert(R, g.gamma)
    inv_gm1 = inv(gamma - one(R))
    half = inv(convert(R, 2))
    quarter = inv(convert(R, 4))
    Q_R, Q_Z = size(n1_q)

    @inbounds for j in 1:Q_Z, i in 1:Q_R

        n1v = n1_q[i, j]
        n2v = n2_q[i, j]
        S1v = S1_q[i, j]
        S2v = S2_q[i, j]
        nm_q[i, j] = half * n1v + half * n2v
        Sm_q[i, j] = half * S1v + half * S2v
        wr1 = wR1_q[i, j]
        wz1 = wZ1_q[i, j]
        wr2 = wR2_q[i, j]
        wz2 = wZ2_q[i, j]
        wRm_q[i, j] = half * wr1 + half * wr2
        wZm_q[i, j] = half * wz1 + half * wz2

        mu_b, T_b = _dg_internal_energy_unchecked(n1v, S1v, n2v, S2v, inv_gm1, gamma)
        r = convert(R, R_q[i])
        r2 = r * r
        k_dg = half * r2 * (wr1 * wr2 + wz1 * wz2)
        wv = convert(R, W_V[i, j])
        q_hA[i, j] = wv * (mu_b - k_dg)
        if need_B
            k_avg = quarter * r2 * (wr1 * wr1 + wz1 * wz1 + wr2 * wr2 + wz2 * wz2)
            q_hB[i, j] = wv * (mu_b + k_avg)
        end
        q_T[i, j] = wv * T_b
    end

    _vel_project_load_V!(w.Hn_A_hat, w.load_buf, q_hA, fs_n, g.M_V_free, w)
    if need_B
        _vel_project_load_V!(w.Hn_B_hat, w.load_buf, q_hB, fs_n, g.M_V_free, w)
    end
    _vel_project_load_V!(w.T_hat, w.load_buf, q_T, fs_n, g.M_V_free, w)
    return nothing
end

@noinline function _vel_compute_dg_functional_derivs_and_jvp!(
        g::_VelGeom{T},
        n1_mat::AbstractMatrix, S1_mat::AbstractMatrix,
        wR1_mat::AbstractMatrix, wZ1_mat::AbstractMatrix,
        n2_mat::AbstractMatrix, S2_mat::AbstractMatrix,
        wR2_mat::AbstractMatrix, wZ2_mat::AbstractMatrix,
        dn_mat::AbstractMatrix, dS_mat::AbstractMatrix,
        dwR_mat::AbstractMatrix, dwZ_mat::AbstractMatrix,
        w::_VelMHDWorkspace{R};
        need_B::Bool = false
) where {T, R}
    fs_n = g.fs_n
    LinearAlgebra.mul!(w.tmp_qR_f, fs_n.X0T, n1_mat)
    LinearAlgebra.mul!(w.n1_q, w.tmp_qR_f, fs_n.Y0)
    LinearAlgebra.mul!(w.tmp_qR_f, fs_n.X0T, S1_mat)
    LinearAlgebra.mul!(w.S1_q, w.tmp_qR_f, fs_n.Y0)
    LinearAlgebra.mul!(w.tmp_qR_f, fs_n.X0T, n2_mat)
    LinearAlgebra.mul!(w.n2_q, w.tmp_qR_f, fs_n.Y0)
    LinearAlgebra.mul!(w.tmp_qR_f, fs_n.X0T, S2_mat)
    LinearAlgebra.mul!(w.S2_q, w.tmp_qR_f, fs_n.Y0)
    LinearAlgebra.mul!(w.tmp_qR_f, fs_n.X0T, dn_mat)
    LinearAlgebra.mul!(w.dn_q, w.tmp_qR_f, fs_n.Y0)
    LinearAlgebra.mul!(w.tmp_qR_f, fs_n.X0T, dS_mat)
    LinearAlgebra.mul!(w.dS_q, w.tmp_qR_f, fs_n.Y0)

    LinearAlgebra.mul!(w.tmp_qR_1R, g.X0T_1R, wR1_mat)
    LinearAlgebra.mul!(w.wR1_q, w.tmp_qR_1R, g.Y0_1R)
    LinearAlgebra.mul!(w.tmp_qR_1Z, g.X0T_1Z, wZ1_mat)
    LinearAlgebra.mul!(w.wZ1_q, w.tmp_qR_1Z, g.Y0_1Z)
    LinearAlgebra.mul!(w.tmp_qR_1R, g.X0T_1R, wR2_mat)
    LinearAlgebra.mul!(w.wR2_q, w.tmp_qR_1R, g.Y0_1R)
    LinearAlgebra.mul!(w.tmp_qR_1Z, g.X0T_1Z, wZ2_mat)
    LinearAlgebra.mul!(w.wZ2_q, w.tmp_qR_1Z, g.Y0_1Z)
    LinearAlgebra.mul!(w.tmp_qR_1R, g.X0T_1R, dwR_mat)
    LinearAlgebra.mul!(w.dwR_q, w.tmp_qR_1R, g.Y0_1R)
    LinearAlgebra.mul!(w.tmp_qR_1Z, g.X0T_1Z, dwZ_mat)
    LinearAlgebra.mul!(w.dwZ_q, w.tmp_qR_1Z, g.Y0_1Z)

    n1_q = w.n1_q
    S1_q = w.S1_q
    n2_q = w.n2_q
    S2_q = w.S2_q
    nm_q = w.nm_q
    Sm_q = w.Sm_q
    dn_q = w.dn_q
    dS_q = w.dS_q
    wR1_q = w.wR1_q
    wZ1_q = w.wZ1_q
    wR2_q = w.wR2_q
    wZ2_q = w.wZ2_q
    wRm_q = w.wRm_q
    wZm_q = w.wZm_q
    dwR_q = w.dwR_q
    dwZ_q = w.dwZ_q
    R_q = g.R_q
    W_V = g.W_V
    q_hA = w.q_buf1
    q_hB = w.q_buf2
    q_T = w.q_buf3
    q_dhA = w.q_buf4
    q_dhB = w.q_buf5
    q_dT = w.q_buf6

    gamma = convert(R, g.gamma)
    inv_gm1 = inv(gamma - one(R))
    half = inv(convert(R, 2))
    quarter = inv(convert(R, 4))
    Q_R, Q_Z = size(n1_q)

    @inbounds for j in 1:Q_Z, i in 1:Q_R

        n1v = n1_q[i, j]
        n2v = n2_q[i, j]
        S1v = S1_q[i, j]
        S2v = S2_q[i, j]
        nm_q[i, j] = half * n1v + half * n2v
        Sm_q[i, j] = half * S1v + half * S2v
        wr1 = wR1_q[i, j]
        wz1 = wZ1_q[i, j]
        wr2 = wR2_q[i, j]
        wz2 = wZ2_q[i, j]
        wRm_q[i, j] = half * wr1 + half * wr2
        wZm_q[i, j] = half * wz1 + half * wz2
        dwr = dwR_q[i, j]
        dwz = dwZ_q[i, j]

        mu_b, T_b, dmu_v, dT_v = _dg_internal_energy_jvp_unchecked(
            n1v, S1v, n2v, S2v, dn_q[i, j], dS_q[i, j], inv_gm1, gamma)
        r = convert(R, R_q[i])
        r2 = r * r
        k_dg = half * r2 * (wr1 * wr2 + wz1 * wz2)
        dk_dg = half * r2 * (wr1 * dwr + wz1 * dwz)
        wv = convert(R, W_V[i, j])
        q_hA[i, j] = wv * (mu_b - k_dg)
        q_dhA[i, j] = wv * (dmu_v - dk_dg)
        if need_B
            k_avg = quarter * r2 * (wr1 * wr1 + wz1 * wz1 + wr2 * wr2 + wz2 * wz2)
            dk_avg = half * r2 * (wr2 * dwr + wz2 * dwz)
            q_hB[i, j] = wv * (mu_b + k_avg)
            q_dhB[i, j] = wv * (dmu_v + dk_avg)
        end
        q_T[i, j] = wv * T_b
        q_dT[i, j] = wv * dT_v
    end

    _vel_project_load_V!(w.Hn_A_hat, w.load_buf, q_hA, fs_n, g.M_V_free, w)
    _vel_project_load_V!(w.dHn_A_hat, w.load_buf, q_dhA, fs_n, g.M_V_free, w)
    if need_B
        _vel_project_load_V!(w.Hn_B_hat, w.load_buf, q_hB, fs_n, g.M_V_free, w)
        _vel_project_load_V!(w.dHn_B_hat, w.load_buf, q_dhB, fs_n, g.M_V_free, w)
    end
    _vel_project_load_V!(w.T_hat, w.load_buf, q_T, fs_n, g.M_V_free, w)
    _vel_project_load_V!(w.dT_hat, w.load_buf, q_dT, fs_n, g.M_V_free, w)
    return nothing
end

@inline function _vel_finish_varpi!(
        vp_hat::Matrix{R},
        vp_q::Matrix{R},
        g::_VelGeom{T},
        w::_VelMHDWorkspace{R}
) where {T, R}
    LinearAlgebra.mul!(w.tmp_qR_1R, w.q_buf1, g.Y0T_1R)
    LinearAlgebra.mul!(w.tmp_1R, g.X0_1R, w.tmp_qR_1R)
    LinearAlgebra.mul!(w.tmp_qR_1Z, w.q_buf2, g.Y0T_1Z)
    LinearAlgebra.mul!(w.tmp_1Z, g.X0_1Z, w.tmp_qR_1Z)

    LinearAlgebra.mul!(w.tmp_d, w.tmp_1R, g.Dy)
    LinearAlgebra.mul!(w.tmp_d, g.DxT, w.tmp_1Z, -one(R), one(R))
    SimpleSplines.mass_solve!(vp_hat, g.M_dir_mu, w.tmp_d, w.work_dir)

    fs_d = g.fs_dir
    LinearAlgebra.mul!(w.tmp_qR_d, fs_d.X0T, vp_hat)
    LinearAlgebra.mul!(vp_q, w.tmp_qR_d, fs_d.Y0)
    return vp_q
end

# Assemble weak canonical vorticity varpi_hat = M_dir_mu^{-1} * dr.G' * M_{n R^3} * w
# and evaluate varpi_q on the quadrature grid.
function _vel_compute_varpi!(
        vp_hat::Matrix{R},
        vp_q::Matrix{R},
        g::_VelGeom{T},
        n_q::Matrix{R},
        wR_q::Matrix{R},
        wZ_q::Matrix{R},
        w::_VelMHDWorkspace{R}
) where {T, R}
    R3W_u = g.R3W_u
    @inbounds for idx in eachindex(w.q_buf1, w.q_buf2, n_q, R3W_u, wR_q, wZ_q)
        c = n_q[idx] * convert(R, R3W_u[idx])
        w.q_buf1[idx] = c * wR_q[idx]
        w.q_buf2[idx] = c * wZ_q[idx]
    end
    return _vel_finish_varpi!(vp_hat, vp_q, g, w)
end

# Compute midpoint canonical vorticity 0.5 * (varpi(n1, w1) + varpi(n2, w2)).
function _vel_compute_varpi_mid!(
        vp_hat::Matrix{R},
        vp_q::Matrix{R},
        g::_VelGeom{T},
        n1_q::Matrix{R}, wR1_q::Matrix{R}, wZ1_q::Matrix{R},
        n2_q::Matrix{R}, wR2_q::Matrix{R}, wZ2_q::Matrix{R},
        w::_VelMHDWorkspace{R}
) where {T, R}
    R3W_u = g.R3W_u
    half = inv(convert(R, 2))
    @inbounds for idx in eachindex(
        w.q_buf1, w.q_buf2, n1_q, wR1_q, wZ1_q, n2_q, wR2_q, wZ2_q, R3W_u)
        c = half * convert(R, R3W_u[idx])
        w.q_buf1[idx] = c * (n1_q[idx] * wR1_q[idx] + n2_q[idx] * wR2_q[idx])
        w.q_buf2[idx] = c * (n1_q[idx] * wZ1_q[idx] + n2_q[idx] * wZ2_q[idx])
    end
    return _vel_finish_varpi!(vp_hat, vp_q, g, w)
end

# Compute directional derivative of varpi: scale * M_dir_mu^{-1} * dr.G' * (M_{dn R^3} w + M_{n R^3} dw).
function _vel_compute_dvarpi!(
        dvp_hat::Matrix{R},
        dvp_q::Matrix{R},
        g::_VelGeom{T},
        n_q::Matrix{R}, wR_q::Matrix{R}, wZ_q::Matrix{R},
        dn_q::Matrix{R}, dwR_q::Matrix{R}, dwZ_q::Matrix{R},
        scale::R,
        w::_VelMHDWorkspace{R}
) where {T, R}
    R3W_u = g.R3W_u
    @inbounds for idx in eachindex(
        w.q_buf1, w.q_buf2, n_q, wR_q, wZ_q, dn_q, dwR_q, dwZ_q, R3W_u)
        c = scale * convert(R, R3W_u[idx])
        w.q_buf1[idx] = c * (dn_q[idx] * wR_q[idx] + n_q[idx] * dwR_q[idx])
        w.q_buf2[idx] = c * (dn_q[idx] * wZ_q[idx] + n_q[idx] * dwZ_q[idx])
    end
    return _vel_finish_varpi!(dvp_hat, dvp_q, g, w)
end

# ---------------------------------------------------------------------------
# Velocity-variable dissipation operators: NewtonianViscosity & OnsagerDiffusion
# ---------------------------------------------------------------------------

# Pointwise 3D axisymmetric cylindrical strain-rate tensor E(v) with v = R * w.
# Retaining E_phiphi = wR is mandatory for tr(E) = 2 * v_R / R and First Law conservation.
@inline function _vel_cylindrical_strain_pt(
        wR::R, wZ::R, wR_R::R, wR_Z::R, wZ_R::R, wZ_Z::R, r::R
) where {R}
    half = inv(convert(R, 2))
    eRR = wR + r * wR_R
    eZZ = r * wZ_Z
    ephi = wR
    eRZ = half * (r * wR_Z + wZ + r * wZ_R)
    return eRR, eZZ, ephi, eRZ
end

function _vel_eval_cylindrical_strain(
        wR_mat::AbstractMatrix{T},
        wZ_mat::AbstractMatrix{T},
        model::MetriplecticMHDVelocity{T}
) where {T}
    Q_R, Q_Z = size(model.W_u)
    wR_q = model.X0T_1R * wR_mat * model.Y0_1R
    wZ_q = model.X0T_1Z * wZ_mat * model.Y0_1Z
    wR_R = model.X1T_1R * wR_mat * model.Y0_1R
    wR_Z = model.X0T_1R * wR_mat * model.Y1_1R
    wZ_R = model.X1T_1Z * wZ_mat * model.Y0_1Z
    wZ_Z = model.X0T_1Z * wZ_mat * model.Y1_1Z
    ERR = Matrix{T}(undef, Q_R, Q_Z)
    EZZ = Matrix{T}(undef, Q_R, Q_Z)
    Ephi = Matrix{T}(undef, Q_R, Q_Z)
    ERZ = Matrix{T}(undef, Q_R, Q_Z)
    @inbounds for j in 1:Q_Z, i in 1:Q_R

        eRR, eZZ, ephi, eRZ = _vel_cylindrical_strain_pt(
            wR_q[i, j], wZ_q[i, j], wR_R[i, j], wR_Z[i, j],
            wZ_R[i, j], wZ_Z[i, j], model.R_q[i])
        ERR[i, j] = eRR
        EZZ[i, j] = eZZ
        Ephi[i, j] = ephi
        ERZ[i, j] = eRZ
    end
    return ERR, EZZ, Ephi, ERZ
end

@inline function _vel_eval_w_grads!(
        wR_R::Matrix{R}, wR_Z::Matrix{R}, wZ_R::Matrix{R}, wZ_Z::Matrix{R},
        g::_VelGeom{T},
        wR_mat::AbstractMatrix, wZ_mat::AbstractMatrix,
        w::_VelMHDWorkspace{R}
) where {T, R}
    LinearAlgebra.mul!(w.tmp_qR_1R, g.X1T_1R, wR_mat)
    LinearAlgebra.mul!(wR_R, w.tmp_qR_1R, g.Y0_1R)
    LinearAlgebra.mul!(w.tmp_qR_1R, g.X0T_1R, wR_mat)
    LinearAlgebra.mul!(wR_Z, w.tmp_qR_1R, g.Y1_1R)
    LinearAlgebra.mul!(w.tmp_qR_1Z, g.X1T_1Z, wZ_mat)
    LinearAlgebra.mul!(wZ_R, w.tmp_qR_1Z, g.Y0_1Z)
    LinearAlgebra.mul!(w.tmp_qR_1Z, g.X0T_1Z, wZ_mat)
    LinearAlgebra.mul!(wZ_Z, w.tmp_qR_1Z, g.Y1_1Z)
    return nothing
end

@inline function _vel_assemble_newtonian_w!(
        rwR::AbstractMatrix, rwZ::AbstractMatrix,
        q_wR0::Matrix{R}, q_wRR::Matrix{R}, q_wRZ::Matrix{R},
        q_wZ0::Matrix{R}, q_wZR::Matrix{R}, q_wZZ::Matrix{R},
        g::_VelGeom{T}, w::_VelMHDWorkspace{R}
) where {T, R}
    LinearAlgebra.mul!(w.tmp_qR_1R, q_wR0, g.Y0T_1R)
    LinearAlgebra.mul!(w.tmp_qR_1R, q_wRZ, g.Y1T_1R, one(R), one(R))
    LinearAlgebra.mul!(w.tmp_1R, g.X0_1R, w.tmp_qR_1R)
    LinearAlgebra.mul!(w.tmp_qR_1R, q_wRR, g.Y0T_1R)
    LinearAlgebra.mul!(w.tmp_1R, g.X1_1R, w.tmp_qR_1R, one(R), one(R))
    @inbounds for idx in eachindex(rwR, w.tmp_1R)
        rwR[idx] += w.tmp_1R[idx]
    end

    LinearAlgebra.mul!(w.tmp_qR_1Z, q_wZ0, g.Y0T_1Z)
    LinearAlgebra.mul!(w.tmp_qR_1Z, q_wZZ, g.Y1T_1Z, one(R), one(R))
    LinearAlgebra.mul!(w.tmp_1Z, g.X0_1Z, w.tmp_qR_1Z)
    LinearAlgebra.mul!(w.tmp_qR_1Z, q_wZR, g.Y0T_1Z)
    LinearAlgebra.mul!(w.tmp_1Z, g.X1_1Z, w.tmp_qR_1Z, one(R), one(R))
    @inbounds for idx in eachindex(rwZ, w.tmp_1Z)
        rwZ[idx] += w.tmp_1Z[idx]
    end
    return nothing
end

@inline function _add_vel_diss_residual!(
        rn, rS, rwR, rwZ, g::_VelGeom{T}, ::Nothing, pin_n::Bool,
        n_q, wR_q, wZ_q, wR_mat, wZ_mat, scale::R,
        w::_VelMHDWorkspace{R}, ::Type{R}
) where {T, R}
    return nothing
end

@noinline function _add_vel_diss_residual!(
        rn, rS, rwR, rwZ, g::_VelGeom{T}, diss::NewtonianViscosity{T}, pin_n::Bool,
        n_q, wR_q, wZ_q, wR_mat, wZ_mat, scale::R,
        w::_VelMHDWorkspace{R}, ::Type{R}
) where {T, R}
    fs_S = g.fs_S
    _vel_eval_w_grads!(w.wR_R, w.wR_Z, w.wZ_R, w.wZ_Z, g, wR_mat, wZ_mat, w)
    LinearAlgebra.mul!(w.tmp_qR_f, fs_S.X0T, w.T_hat)
    LinearAlgebra.mul!(w.Th_q, w.tmp_qR_f, fs_S.Y0)

    q_wR0 = w.q_buf1
    q_wRR = w.q_buf2
    q_wRZ = w.q_buf3
    q_wZ0 = w.q_buf4
    q_wZR = w.q_buf5
    q_wZZ = w.q_buf6
    # Use w.Hn_q temporarily for viscous heating integrand (not needed after ideal assembly)
    q_heat = w.Hn_q

    R_q = g.R_q
    W_V = g.W_V
    eta_R = convert(R, diss.eta)
    zb_R = convert(R, diss.zeta_b)
    two = convert(R, 2)
    two_eta = two * eta_R
    third = inv(convert(R, 3))
    c_iso_coeff = zb_R - two_eta * third
    nanR = convert(R, NaN)
    Q_R, Q_Z = size(wR_q)

    @inbounds for j in 1:Q_Z, i in 1:Q_R

        r = convert(R, R_q[i])
        wV = scale * convert(R, W_V[i, j])
        eRR, eZZ, ephi, eRZ = _vel_cylindrical_strain_pt(
            wR_q[i, j], wZ_q[i, j], w.wR_R[i, j], w.wR_Z[i, j],
            w.wZ_R[i, j], w.wZ_Z[i, j], r)
        trE = eRR + eZZ + ephi
        c_iso = c_iso_coeff * trE
        tRR = two_eta * eRR + c_iso
        tZZ = two_eta * eZZ + c_iso
        tphi = two_eta * ephi + c_iso
        tRZ = two_eta * eRZ

        # Weak pairing -int tau : E(v_test) dV (exact discrete adjoint of strain;
        # tphi in q_wR0 corresponds to the cylindrical hoop force -tau_phiphi / R).
        q_wR0[i, j] = -wV * (tRR + tphi)
        q_wRR[i, j] = -(wV * r) * tRR
        q_wRZ[i, j] = -(wV * r) * tRZ
        q_wZ0[i, j] = -wV * tRZ
        q_wZR[i, j] = -(wV * r) * tRZ
        q_wZZ[i, j] = -(wV * r) * tZZ

        Tv = w.Th_q[i, j]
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

    _vel_assemble_newtonian_w!(
        rwR, rwZ, q_wR0, q_wRR, q_wRZ, q_wZ0, q_wZR, q_wZZ, g, w)
    _add_free_load_mu!(rS, q_heat, w.tmp_qR_f, w.rS_buf, fs_S)
    return nothing
end

@noinline function _add_vel_diss_residual!(
        rn, rS, rwR, rwZ, g::_VelGeom{T}, diss::OnsagerDiffusion{T}, pin_n::Bool,
        n_q, wR_q, wZ_q, wR_mat, wZ_mat, scale::R,
        w::_VelMHDWorkspace{R}, ::Type{R}
) where {T, R}
    fs_n = g.fs_n
    is_type_a = diss.coupling === :type_a
    is_fickian = diss.cross_coupling === :fickian
    Hn_use = is_type_a ? w.Hn_A_hat : w.Hn_B_hat

    _eval_free_val_grad!(w.Hn_q, w.Hn_R, w.Hn_Z, w.tmp_qR_f, fs_n, Hn_use)
    _eval_free_val_grad!(w.Th_q, w.Th_R, w.Th_Z, w.tmp_qR_f, fs_n, w.T_hat)

    qm_R = w.q_buf1
    qm_Z = w.q_buf2
    qm_0 = w.q_buf3
    qs_R = w.q_buf4
    qs_Z = w.q_buf5
    qs_0 = w.q_buf6

    W_V = g.W_V
    D_R = convert(R, diss.D)
    kap_R = convert(R, diss.kappa)
    inv_gm1 = inv(convert(R, g.gamma) - one(R))
    nanR = convert(R, NaN)
    Q_R, Q_Z = size(n_q)

    @inbounds for j in 1:Q_Z, i in 1:Q_R

        nv = n_q[i, j]
        Tv = w.Th_q[i, j]
        if !(nv > zero(R) && Tv > zero(R))
            qm_R[i, j] = nanR
            qm_Z[i, j] = nanR
            qm_0[i, j] = nanR
            qs_R[i, j] = nanR
            qs_Z[i, j] = nanR
            qs_0[i, j] = nanR
            continue
        end
        Hv = w.Hn_q[i, j]
        HR = w.Hn_R[i, j]
        HZ = w.Hn_Z[i, j]
        TR = w.Th_R[i, j]
        TZ = w.Th_Z[i, j]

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

        wV = convert(R, W_V[i, j])
        qm_R[i, j] = wV * JmR
        qm_Z[i, j] = wV * JmZ
        qm_0[i, j] = zero(R)
        qs_R[i, j] = wV * (-alpha * JmR + JqR_s)
        qs_Z[i, j] = wV * (-alpha * JmZ + JqZ_s)
        qs_0[i, j] = wV * (XmR * JmR + XmZ * JmZ + XqR_s * JqR_s + XqZ_s * JqZ_s)
    end

    _onsager_assemble_free!(w.rn_diff, qm_R, qm_Z, qm_0, w.tmp_qR_f, fs_n)
    _onsager_assemble_free!(w.rS_buf, qs_R, qs_Z, qs_0, w.tmp_qR_f, fs_n)
    @inbounds for idx in eachindex(rn, w.rn_diff)
        rn[idx] += scale * w.rn_diff[idx]
    end
    @inbounds for idx in eachindex(rS, w.rS_buf)
        rS[idx] += scale * w.rS_buf[idx]
    end

    # Type A velocity-momentum coupling: +v * div(J_m) = -v * ndot_diff -> -M_{ndot_diff R^3} * w
    if is_type_a
        _vel_solve_ndot!(w.ndot, g, pin_n, w.rn_diff, w)
        LinearAlgebra.mul!(w.tmp_qR_f, fs_n.X0T, w.ndot)
        LinearAlgebra.mul!(w.ndot_q, w.tmp_qR_f, fs_n.Y0)
        R3W_u = g.R3W_u
        neg_scale = -scale
        @inbounds for idx in eachindex(w.q_buf1, w.ndot_q, R3W_u, wR_q)
            w.q_buf1[idx] = (neg_scale * convert(R, R3W_u[idx])) * w.ndot_q[idx] * wR_q[idx]
        end
        LinearAlgebra.mul!(w.tmp_qR_1R, w.q_buf1, g.Y0T_1R)
        LinearAlgebra.mul!(w.tmp_1R, g.X0_1R, w.tmp_qR_1R)
        @inbounds for idx in eachindex(rwR, w.tmp_1R)
            rwR[idx] += w.tmp_1R[idx]
        end

        @inbounds for idx in eachindex(w.q_buf2, w.ndot_q, R3W_u, wZ_q)
            w.q_buf2[idx] = (neg_scale * convert(R, R3W_u[idx])) * w.ndot_q[idx] * wZ_q[idx]
        end
        LinearAlgebra.mul!(w.tmp_qR_1Z, w.q_buf2, g.Y0T_1Z)
        LinearAlgebra.mul!(w.tmp_1Z, g.X0_1Z, w.tmp_qR_1Z)
        @inbounds for idx in eachindex(rwZ, w.tmp_1Z)
            rwZ[idx] += w.tmp_1Z[idx]
        end
    end
    return nothing
end

@inline function _apply_vel_comp_residual!(
        ::Tuple{}, rn, rS, rwR, rwZ, g, pin_n::Bool, n_q, wR_q, wZ_q, wR_mat, wZ_mat,
        scale::R, w::_VelMHDWorkspace{R}, ::Type{R}
) where {R}
    return nothing
end

@inline function _apply_vel_comp_residual!(
        ops::Tuple, rn, rS, rwR, rwZ, g, pin_n::Bool, n_q, wR_q, wZ_q, wR_mat, wZ_mat,
        scale::R, w::_VelMHDWorkspace{R}, ::Type{R}
) where {R}
    _add_vel_diss_residual!(
        rn, rS, rwR, rwZ, g, first(ops), pin_n,
        n_q, wR_q, wZ_q, wR_mat, wZ_mat, scale, w, R)
    return _apply_vel_comp_residual!(
        Base.tail(ops), rn, rS, rwR, rwZ, g, pin_n,
        n_q, wR_q, wZ_q, wR_mat, wZ_mat, scale, w, R)
end

@inline function _add_vel_diss_residual!(
        rn, rS, rwR, rwZ, g::_VelGeom{T}, diss::CompositeDissipation, pin_n::Bool,
        n_q, wR_q, wZ_q, wR_mat, wZ_mat, scale::R,
        w::_VelMHDWorkspace{R}, ::Type{R}
) where {T, R}
    return _apply_vel_comp_residual!(
        diss.operators, rn, rS, rwR, rwZ, g, pin_n,
        n_q, wR_q, wZ_q, wR_mat, wZ_mat, scale, w, R)
end

@inline function _add_vel_diss_jvp!(
        Jvn, JvS, JvwR, JvwZ, g::_VelGeom{T}, ::Nothing, pin_n::Bool,
        n_q, wR_q, wZ_q, wR_mat, wZ_mat,
        dn_q, dwR_q, dwZ_q, dwR_mat, dwZ_mat,
        scale::R, n_scale::R, w_scale::R, w::_VelMHDWorkspace{R}, ::Type{R}
) where {T, R}
    return nothing
end

@noinline function _add_vel_diss_jvp!(
        Jvn, JvS, JvwR, JvwZ, g::_VelGeom{T}, diss::NewtonianViscosity{T}, pin_n::Bool,
        n_q, wR_q, wZ_q, wR_mat, wZ_mat,
        dn_q, dwR_q, dwZ_q, dwR_mat, dwZ_mat,
        scale::R, n_scale::R, w_scale::R, w::_VelMHDWorkspace{R}, ::Type{R}
) where {T, R}
    fs_S = g.fs_S
    _vel_eval_w_grads!(w.wR_R, w.wR_Z, w.wZ_R, w.wZ_Z, g, wR_mat, wZ_mat, w)
    _vel_eval_w_grads!(w.dwR_R, w.dwR_Z, w.dwZ_R, w.dwZ_Z, g, dwR_mat, dwZ_mat, w)
    LinearAlgebra.mul!(w.tmp_qR_f, fs_S.X0T, w.T_hat)
    LinearAlgebra.mul!(w.Th_q, w.tmp_qR_f, fs_S.Y0)
    LinearAlgebra.mul!(w.tmp_qR_f, fs_S.X0T, w.dT_hat)
    LinearAlgebra.mul!(w.dTh_q, w.tmp_qR_f, fs_S.Y0)

    q_wR0 = w.q_buf1
    q_wRR = w.q_buf2
    q_wRZ = w.q_buf3
    q_wZ0 = w.q_buf4
    q_wZR = w.q_buf5
    q_wZZ = w.q_buf6
    q_heat = w.Hn_q

    R_q = g.R_q
    W_V = g.W_V
    eta_R = convert(R, diss.eta)
    zb_R = convert(R, diss.zeta_b)
    two = convert(R, 2)
    two_eta = two * eta_R
    third = inv(convert(R, 3))
    c_iso_coeff = zb_R - two_eta * third
    nanR = convert(R, NaN)
    Q_R, Q_Z = size(wR_q)

    @inbounds for j in 1:Q_Z, i in 1:Q_R

        r = convert(R, R_q[i])
        wV = scale * convert(R, W_V[i, j])
        eRR, eZZ, ephi, eRZ = _vel_cylindrical_strain_pt(
            wR_q[i, j], wZ_q[i, j], w.wR_R[i, j], w.wR_Z[i, j],
            w.wZ_R[i, j], w.wZ_Z[i, j], r)
        deRR_raw, deZZ_raw, dephi_raw, deRZ_raw = _vel_cylindrical_strain_pt(
            dwR_q[i, j], dwZ_q[i, j], w.dwR_R[i, j], w.dwR_Z[i, j],
            w.dwZ_R[i, j], w.dwZ_Z[i, j], r)
        deRR = w_scale * deRR_raw
        deZZ = w_scale * deZZ_raw
        dephi = w_scale * dephi_raw
        deRZ = w_scale * deRZ_raw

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

        q_wR0[i, j] = -wV * (dtRR + dtphi)
        q_wRR[i, j] = -(wV * r) * dtRR
        q_wRZ[i, j] = -(wV * r) * dtRZ
        q_wZ0[i, j] = -wV * dtRZ
        q_wZR[i, j] = -(wV * r) * dtRZ
        q_wZZ[i, j] = -(wV * r) * dtZZ

        Tv = w.Th_q[i, j]
        if Tv > zero(R)
            dTv = w.dTh_q[i, j]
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

    _vel_assemble_newtonian_w!(
        JvwR, JvwZ, q_wR0, q_wRR, q_wRZ, q_wZ0, q_wZR, q_wZZ, g, w)
    _add_free_load_mu!(JvS, q_heat, w.tmp_qR_f, w.rS_buf, fs_S)
    return nothing
end

@noinline function _add_vel_diss_jvp!(
        Jvn, JvS, JvwR, JvwZ, g::_VelGeom{T}, diss::OnsagerDiffusion{T}, pin_n::Bool,
        n_q, wR_q, wZ_q, wR_mat, wZ_mat,
        dn_q, dwR_q, dwZ_q, dwR_mat, dwZ_mat,
        scale::R, n_scale::R, w_scale::R, w::_VelMHDWorkspace{R}, ::Type{R}
) where {T, R}
    fs_n = g.fs_n
    is_type_a = diss.coupling === :type_a
    is_fickian = diss.cross_coupling === :fickian
    Hn_use = is_type_a ? w.Hn_A_hat : w.Hn_B_hat
    dHn_use = is_type_a ? w.dHn_A_hat : w.dHn_B_hat

    _eval_free_val_grad!(w.Hn_q, w.Hn_R, w.Hn_Z, w.tmp_qR_f, fs_n, Hn_use)
    _eval_free_val_grad!(w.dHn_q, w.dHn_R, w.dHn_Z, w.tmp_qR_f, fs_n, dHn_use)
    _eval_free_val_grad!(w.Th_q, w.Th_R, w.Th_Z, w.tmp_qR_f, fs_n, w.T_hat)
    _eval_free_val_grad!(w.dTh_q, w.dTh_R, w.dTh_Z, w.tmp_qR_f, fs_n, w.dT_hat)

    dqm_R = w.q_buf1
    dqm_Z = w.q_buf2
    dqm_0 = w.q_buf3
    qs_R = w.q_buf4
    qs_Z = w.q_buf5
    qs_0 = w.q_buf6
    # Use w.wR_R, w.wR_Z, w.wZ_R temporarily for primal qm when is_type_a
    qm_R = w.wR_R
    qm_Z = w.wR_Z
    qm_0 = w.wZ_R

    W_V = g.W_V
    D_R = convert(R, diss.D)
    kap_R = convert(R, diss.kappa)
    inv_gm1 = inv(convert(R, g.gamma) - one(R))
    nanR = convert(R, NaN)
    Q_R, Q_Z = size(n_q)

    @inbounds for j in 1:Q_Z, i in 1:Q_R

        nv = n_q[i, j]
        Tv = w.Th_q[i, j]
        if !(nv > zero(R) && Tv > zero(R))
            dqm_R[i, j] = nanR
            dqm_Z[i, j] = nanR
            dqm_0[i, j] = nanR
            qs_R[i, j] = nanR
            qs_Z[i, j] = nanR
            qs_0[i, j] = nanR
            if is_type_a
                qm_R[i, j] = nanR
                qm_Z[i, j] = nanR
                qm_0[i, j] = nanR
            end
            continue
        end
        dnv = n_scale * dn_q[i, j]
        dTv = w.dTh_q[i, j]
        TR = w.Th_R[i, j]
        TZ = w.Th_Z[i, j]
        dTR = w.dTh_R[i, j]
        dTZ = w.dTh_Z[i, j]
        Hv = w.Hn_q[i, j]
        HR = w.Hn_R[i, j]
        HZ = w.Hn_Z[i, j]
        dHv = w.dHn_q[i, j]
        dHR = w.dHn_R[i, j]
        dHZ = w.dHn_Z[i, j]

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

        wV = convert(R, W_V[i, j])
        if is_type_a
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

    _onsager_assemble_free!(w.drn_diff, dqm_R, dqm_Z, dqm_0, w.tmp_qR_f, fs_n)
    _onsager_assemble_free!(w.rS_buf, qs_R, qs_Z, qs_0, w.tmp_qR_f, fs_n)
    @inbounds for idx in eachindex(Jvn, w.drn_diff)
        Jvn[idx] += scale * w.drn_diff[idx]
    end
    @inbounds for idx in eachindex(JvS, w.rS_buf)
        JvS[idx] += scale * w.rS_buf[idx]
    end

    # Tangent of Type A velocity-momentum coupling:
    # -scale * (M_{d(ndot_diff) R^3} * w + w_scale * M_{ndot_diff R^3} * dw)
    if is_type_a
        _onsager_assemble_free!(w.rn_diff, qm_R, qm_Z, qm_0, w.tmp_qR_f, fs_n)
        _vel_solve_ndot!(w.ndot, g, pin_n, w.rn_diff, w)
        _vel_solve_ndot!(w.dndot, g, pin_n, w.drn_diff, w)
        LinearAlgebra.mul!(w.tmp_qR_f, fs_n.X0T, w.ndot)
        LinearAlgebra.mul!(w.ndot_q, w.tmp_qR_f, fs_n.Y0)
        LinearAlgebra.mul!(w.tmp_qR_f, fs_n.X0T, w.dndot)
        LinearAlgebra.mul!(w.dndot_q, w.tmp_qR_f, fs_n.Y0)

        R3W_u = g.R3W_u
        neg_scale = -scale
        @inbounds for idx in eachindex(w.q_buf1, w.dndot_q, w.ndot_q, wR_q, dwR_q, R3W_u)
            w.q_buf1[idx] = (neg_scale * convert(R, R3W_u[idx])) *
                            (w.dndot_q[idx] * wR_q[idx] +
                             w_scale * w.ndot_q[idx] * dwR_q[idx])
        end
        LinearAlgebra.mul!(w.tmp_qR_1R, w.q_buf1, g.Y0T_1R)
        LinearAlgebra.mul!(w.tmp_1R, g.X0_1R, w.tmp_qR_1R)
        @inbounds for idx in eachindex(JvwR, w.tmp_1R)
            JvwR[idx] += w.tmp_1R[idx]
        end

        @inbounds for idx in eachindex(w.q_buf2, w.dndot_q, w.ndot_q, wZ_q, dwZ_q, R3W_u)
            w.q_buf2[idx] = (neg_scale * convert(R, R3W_u[idx])) *
                            (w.dndot_q[idx] * wZ_q[idx] +
                             w_scale * w.ndot_q[idx] * dwZ_q[idx])
        end
        LinearAlgebra.mul!(w.tmp_qR_1Z, w.q_buf2, g.Y0T_1Z)
        LinearAlgebra.mul!(w.tmp_1Z, g.X0_1Z, w.tmp_qR_1Z)
        @inbounds for idx in eachindex(JvwZ, w.tmp_1Z)
            JvwZ[idx] += w.tmp_1Z[idx]
        end
    end
    return nothing
end

@inline function _apply_vel_comp_jvp!(
        ::Tuple{}, Jvn, JvS, JvwR, JvwZ, g, pin_n::Bool,
        n_q, wR_q, wZ_q, wR_mat, wZ_mat,
        dn_q, dwR_q, dwZ_q, dwR_mat, dwZ_mat,
        scale::R, n_scale::R, w_scale::R, w::_VelMHDWorkspace{R}, ::Type{R}
) where {R}
    return nothing
end

@inline function _apply_vel_comp_jvp!(
        ops::Tuple, Jvn, JvS, JvwR, JvwZ, g, pin_n::Bool,
        n_q, wR_q, wZ_q, wR_mat, wZ_mat,
        dn_q, dwR_q, dwZ_q, dwR_mat, dwZ_mat,
        scale::R, n_scale::R, w_scale::R, w::_VelMHDWorkspace{R}, ::Type{R}
) where {R}
    _add_vel_diss_jvp!(
        Jvn, JvS, JvwR, JvwZ, g, first(ops), pin_n,
        n_q, wR_q, wZ_q, wR_mat, wZ_mat,
        dn_q, dwR_q, dwZ_q, dwR_mat, dwZ_mat,
        scale, n_scale, w_scale, w, R)
    return _apply_vel_comp_jvp!(
        Base.tail(ops), Jvn, JvS, JvwR, JvwZ, g, pin_n,
        n_q, wR_q, wZ_q, wR_mat, wZ_mat,
        dn_q, dwR_q, dwZ_q, dwR_mat, dwZ_mat,
        scale, n_scale, w_scale, w, R)
end

@inline function _add_vel_diss_jvp!(
        Jvn, JvS, JvwR, JvwZ, g::_VelGeom{T}, diss::CompositeDissipation, pin_n::Bool,
        n_q, wR_q, wZ_q, wR_mat, wZ_mat,
        dn_q, dwR_q, dwZ_q, dwR_mat, dwZ_mat,
        scale::R, n_scale::R, w_scale::R, w::_VelMHDWorkspace{R}, ::Type{R}
) where {T, R}
    return _apply_vel_comp_jvp!(
        diss.operators, Jvn, JvS, JvwR, JvwZ, g, pin_n,
        n_q, wR_q, wZ_q, wR_mat, wZ_mat,
        dn_q, dwR_q, dwZ_q, dwR_mat, dwZ_mat,
        scale, n_scale, w_scale, w, R)
end

# ---------------------------------------------------------------------------
# AbstractFieldModel core: mass_apply!, residual!, jvp!, dg_residual!, dg_jvp!,
# time_reversal!, project_constraints!, invariants
# ---------------------------------------------------------------------------

@noinline function _vel_mass_apply!(
        out::AbstractVector,
        g::_VelGeom{T},
        lay::FieldLayout{5, 4, 1},
        u_w::AbstractVector,
        w::_VelMHDWorkspace{R},
        pin_n::Bool,
        pin_S::Bool
) where {T, R}
    nf = length(lay)
    uf = view(u_w, 1:nf)
    of = view(out, 1:nf)

    n_in = field_view(uf, lay, :n)
    S_in = field_view(uf, lay, :S)
    wR_in = field_view(uf, lay, :wR)
    wZ_in = field_view(uf, lay, :wZ)

    n_out = field_view(of, lay, :n)
    S_out = field_view(of, lay, :S)
    wR_out = field_view(of, lay, :wR)
    wZ_out = field_view(of, lay, :wZ)
    lam_out = field_view(of, lay, :lambda)

    _apply_mass!(n_out, w.tmp_f, g.M_R_V, g.M_Z_fT, n_in)
    _apply_mass!(S_out, w.tmp_f, g.M_R_V, g.M_Z_fT, S_in)
    pin_n && _mt_zero_boundary!(n_out)
    pin_S && _mt_zero_boundary!(S_out)
    _apply_mass!(wR_out, w.tmp_1R, g.M_1RR_R3, g.M_1RZ_T, wR_in)
    _apply_mass!(wZ_out, w.tmp_1Z, g.M_1ZR_R3, g.M_1ZZ_T, wZ_in)
    fill!(lam_out, zero(eltype(out)))
    @inbounds out[nf + 1] = zero(eltype(out))
    return out
end

@noinline function mass_apply!(
        out::AbstractVector, model::MetriplecticMHDVelocity{T}, u::AbstractVector
) where {T}
    n = state_length(model)
    _check_mt_vec("mass_apply!", "u", u, n)
    _check_mt_out("mass_apply!", "out", out, n, T, eltype(u))
    _arrays_alias(out, u) && _throw_mt_alias("mass_apply!", "u")

    R = _mt_work_eltype(T, eltype(out))
    w = _get_vel_scratch(model, R)
    u_w = _promote_mt_vec(u, R)
    return _vel_mass_apply!(
        out, model.geom, model.layout, u_w, w,
        _vel_pin_wall_n(model), _vel_pin_wall_S(model))
end

@noinline function _vel_rev_residual!(
        r::AbstractVector,
        g::_VelGeom{T},
        lay::FieldLayout{5, 4, 1},
        u_w::AbstractVector,
        w::_VelMHDWorkspace{R},
        need_B::Bool,
        pin_n::Bool
) where {T, R}
    nf = length(lay)
    n_tot = nf + 1
    uf = view(u_w, 1:nf)
    rf = view(r, 1:nf)

    n_in = field_view(uf, lay, :n)
    S_in = field_view(uf, lay, :S)
    wR_in = field_view(uf, lay, :wR)
    wZ_in = field_view(uf, lay, :wZ)
    lam_in = field_view(uf, lay, :lambda)
    mug = @inbounds u_w[n_tot]

    rn = field_view(rf, lay, :n)
    rS = field_view(rf, lay, :S)
    rwR = field_view(rf, lay, :wR)
    rwZ = field_view(rf, lay, :wZ)
    rlam = field_view(rf, lay, :lambda)

    fs_n = g.fs_n
    _vel_compute_functional_derivs!(g, n_in, S_in, wR_in, wZ_in, w; need_B = need_B)
    n_q = w.n1_q
    S_q = w.S1_q
    wR_q = w.wR1_q
    wZ_q = w.wZ1_q
    R2W_u = g.R2W_u
    R3W_u = g.R3W_u
    W_u = g.W_u

    # Ideal scalar advection: r_n[psi] = +int n R^2 (wR psi_R + wZ psi_Z) dR dZ
    @inbounds for idx in eachindex(w.q_buf1, R2W_u, n_q, wR_q, wZ_q)
        c = convert(R, R2W_u[idx]) * n_q[idx]
        w.q_buf1[idx] = c * wR_q[idx]
        w.q_buf2[idx] = c * wZ_q[idx]
    end
    LinearAlgebra.mul!(w.tmp_qR_f, w.q_buf1, fs_n.Y0T)
    LinearAlgebra.mul!(w.rn_ideal, fs_n.X1, w.tmp_qR_f)
    LinearAlgebra.mul!(w.tmp_qR_f, w.q_buf2, fs_n.Y1T)
    LinearAlgebra.mul!(w.rn_ideal, fs_n.X0, w.tmp_qR_f, one(R), one(R))
    copyto!(rn, w.rn_ideal)

    @inbounds for idx in eachindex(w.q_buf1, R2W_u, S_q, wR_q, wZ_q)
        c = convert(R, R2W_u[idx]) * S_q[idx]
        w.q_buf1[idx] = c * wR_q[idx]
        w.q_buf2[idx] = c * wZ_q[idx]
    end
    LinearAlgebra.mul!(w.tmp_qR_f, w.q_buf1, fs_n.Y0T)
    LinearAlgebra.mul!(w.rS_buf, fs_n.X1, w.tmp_qR_f)
    LinearAlgebra.mul!(w.tmp_qR_f, w.q_buf2, fs_n.Y1T)
    LinearAlgebra.mul!(w.rS_buf, fs_n.X0, w.tmp_qR_f, one(R), one(R))
    copyto!(rS, w.rS_buf)

    # Ideal mass-rate projection ndot_ideal (interior-pinned when wall_bc = :dirichlet pins n)
    _vel_solve_ndot!(w.ndot, g, pin_n, w.rn_ideal, w)
    LinearAlgebra.mul!(w.tmp_qR_f, fs_n.X0T, w.ndot)
    LinearAlgebra.mul!(w.ndot_q, w.tmp_qR_f, fs_n.Y0)

    # Weak canonical vorticity varpi = M_dir_mu^{-1} * dr.G' * M_{n R^3} * w
    _vel_compute_varpi!(w.vp_hat, w.vp_q, g, n_q, wR_q, wZ_q, w)

    # Gradients of Hn_A_hat and T_hat
    LinearAlgebra.mul!(w.tmp_qR_f, fs_n.X1T, w.Hn_A_hat)
    LinearAlgebra.mul!(w.Hn_R, w.tmp_qR_f, fs_n.Y0)
    LinearAlgebra.mul!(w.tmp_qR_f, fs_n.X0T, w.Hn_A_hat)
    LinearAlgebra.mul!(w.Hn_Z, w.tmp_qR_f, fs_n.Y1)
    LinearAlgebra.mul!(w.tmp_qR_f, fs_n.X1T, w.T_hat)
    LinearAlgebra.mul!(w.Th_R, w.tmp_qR_f, fs_n.Y0)
    LinearAlgebra.mul!(w.tmp_qR_f, fs_n.X0T, w.T_hat)
    LinearAlgebra.mul!(w.Th_Z, w.tmp_qR_f, fs_n.Y1)

    # Ideal velocity tendency + constraint force C' * M2 * lambda
    @inbounds for idx in eachindex(w.q_buf1, W_u, R2W_u, R3W_u)
        w.q_buf1[idx] = convert(R, W_u[idx]) * w.vp_q[idx] * wZ_q[idx] -
                        convert(R, R3W_u[idx]) * w.ndot_q[idx] * wR_q[idx] -
                        convert(R, R2W_u[idx]) *
                        (n_q[idx] * w.Hn_R[idx] + S_q[idx] * w.Th_R[idx])
        w.q_buf2[idx] = -convert(R, W_u[idx]) * w.vp_q[idx] * wR_q[idx] -
                        convert(R, R3W_u[idx]) * w.ndot_q[idx] * wZ_q[idx] -
                        convert(R, R2W_u[idx]) *
                        (n_q[idx] * w.Hn_Z[idx] + S_q[idx] * w.Th_Z[idx])
    end
    LinearAlgebra.mul!(w.tmp_qR_1R, w.q_buf1, g.Y0T_1R)
    LinearAlgebra.mul!(w.tmp_1R, g.X0_1R, w.tmp_qR_1R)
    LinearAlgebra.mul!(w.tmp_qR_1Z, w.q_buf2, g.Y0T_1Z)
    LinearAlgebra.mul!(w.tmp_1Z, g.X0_1Z, w.tmp_qR_1Z)

    _apply_mass!(w.tmp_2, w.tmp_2b, g.M_2R, g.M_2Z_T, lam_in)
    LinearAlgebra.mul!(w.tmp_1R, g.DxT, w.tmp_2, one(R), one(R))
    LinearAlgebra.mul!(w.tmp_1Z, w.tmp_2, g.Dy, one(R), one(R))
    copyto!(rwR, w.tmp_1R)
    copyto!(rwZ, w.tmp_1Z)

    # Strong divergence constraint + constant-mode lambda gauge
    LinearAlgebra.mul!(w.tmp_2, g.Dx, wR_in)
    LinearAlgebra.mul!(w.tmp_2, wZ_in, g.DyT, one(R), one(R))
    _apply_mass!(w.tmp_2b, w.tmp_2c, g.M_2R, g.M_2Z_T, w.tmp_2)
    iota2 = g.iota2
    @inbounds for idx in eachindex(rlam, w.tmp_2b, iota2)
        rlam[idx] = w.tmp_2b[idx] + mug * convert(R, iota2[idx])
    end
    lam_mean = zero(R)
    @inbounds for idx in eachindex(lam_in, iota2)
        lam_mean += convert(R, iota2[idx]) * lam_in[idx]
    end
    @inbounds r[n_tot] = lam_mean
    return nothing
end

@noinline function residual!(
        r::AbstractVector, model::MetriplecticMHDVelocity{T}, u::AbstractVector
) where {T}
    n_tot = state_length(model)
    _check_mt_vec("residual!", "u", u, n_tot)
    _check_mt_out("residual!", "r", r, n_tot, T, eltype(u))
    _arrays_alias(r, u) && _throw_mt_alias("residual!", "u")

    R = _mt_work_eltype(T, eltype(r))
    w = _get_vel_scratch(model, R)
    u_w = _promote_mt_vec(u, R)
    lay = model.layout
    g = model.geom
    pin_n = _vel_pin_wall_n(model)
    pin_S = _vel_pin_wall_S(model)

    _vel_rev_residual!(r, g, lay, u_w, w, _vel_needs_type_b(model.dissipation), pin_n)

    if model.dissipation !== nothing
        nf = length(lay)
        uf = view(u_w, 1:nf)
        rf = view(r, 1:nf)
        _add_vel_diss_residual!(
            field_view(rf, lay, :n), field_view(rf, lay, :S),
            field_view(rf, lay, :wR), field_view(rf, lay, :wZ),
            g, model.dissipation, pin_n,
            w.n1_q, w.wR1_q, w.wZ1_q,
            field_view(uf, lay, :wR), field_view(uf, lay, :wZ), one(R), w, R)
    end

    if pin_n
        nf = length(lay)
        _mt_set_boundary_residual!(
            field_view(view(r, 1:nf), lay, :n),
            field_view(view(u_w, 1:nf), lay, :n), g.n_lift)
    end
    if pin_S
        nf = length(lay)
        _mt_set_boundary_residual!(
            field_view(view(r, 1:nf), lay, :S),
            field_view(view(u_w, 1:nf), lay, :S), g.S_lift)
    end
    return r
end

@noinline function _vel_rev_jvp!(
        Jv::AbstractVector,
        g::_VelGeom{T},
        lay::FieldLayout{5, 4, 1},
        u_w::AbstractVector,
        v_w::AbstractVector,
        w::_VelMHDWorkspace{R},
        need_B::Bool,
        pin_n::Bool
) where {T, R}
    nf = length(lay)
    n_tot = nf + 1
    uf = view(u_w, 1:nf)
    vf = view(v_w, 1:nf)
    jf = view(Jv, 1:nf)

    n_in = field_view(uf, lay, :n)
    S_in = field_view(uf, lay, :S)
    wR_in = field_view(uf, lay, :wR)
    wZ_in = field_view(uf, lay, :wZ)

    dn_in = field_view(vf, lay, :n)
    dS_in = field_view(vf, lay, :S)
    dwR_in = field_view(vf, lay, :wR)
    dwZ_in = field_view(vf, lay, :wZ)
    dlam_in = field_view(vf, lay, :lambda)
    dmug = @inbounds v_w[n_tot]

    Jvn = field_view(jf, lay, :n)
    JvS = field_view(jf, lay, :S)
    JvwR = field_view(jf, lay, :wR)
    JvwZ = field_view(jf, lay, :wZ)
    Jvlam = field_view(jf, lay, :lambda)

    fs_n = g.fs_n
    _vel_compute_functional_derivs_and_jvp!(
        g, n_in, S_in, wR_in, wZ_in, dn_in, dS_in, dwR_in, dwZ_in, w; need_B = need_B)
    n_q = w.n1_q
    S_q = w.S1_q
    dn_q = w.dn_q
    dS_q = w.dS_q
    wR_q = w.wR1_q
    wZ_q = w.wZ1_q
    dwR_q = w.dwR_q
    dwZ_q = w.dwZ_q
    R2W_u = g.R2W_u
    R3W_u = g.R3W_u
    W_u = g.W_u

    # Primal and tangent ideal scalar advection
    @inbounds for idx in eachindex(w.q_buf1, R2W_u, n_q, dn_q, wR_q, wZ_q, dwR_q, dwZ_q)
        r2w = convert(R, R2W_u[idx])
        w.q_buf1[idx] = r2w * n_q[idx] * wR_q[idx]
        w.q_buf2[idx] = r2w * n_q[idx] * wZ_q[idx]
        w.q_buf3[idx] = r2w * (dn_q[idx] * wR_q[idx] + n_q[idx] * dwR_q[idx])
        w.q_buf4[idx] = r2w * (dn_q[idx] * wZ_q[idx] + n_q[idx] * dwZ_q[idx])
    end
    LinearAlgebra.mul!(w.tmp_qR_f, w.q_buf1, fs_n.Y0T)
    LinearAlgebra.mul!(w.rn_ideal, fs_n.X1, w.tmp_qR_f)
    LinearAlgebra.mul!(w.tmp_qR_f, w.q_buf2, fs_n.Y1T)
    LinearAlgebra.mul!(w.rn_ideal, fs_n.X0, w.tmp_qR_f, one(R), one(R))

    LinearAlgebra.mul!(w.tmp_qR_f, w.q_buf3, fs_n.Y0T)
    LinearAlgebra.mul!(w.drn_ideal, fs_n.X1, w.tmp_qR_f)
    LinearAlgebra.mul!(w.tmp_qR_f, w.q_buf4, fs_n.Y1T)
    LinearAlgebra.mul!(w.drn_ideal, fs_n.X0, w.tmp_qR_f, one(R), one(R))
    copyto!(Jvn, w.drn_ideal)

    @inbounds for idx in eachindex(w.q_buf1, R2W_u, S_q, dS_q, wR_q, wZ_q, dwR_q, dwZ_q)
        r2w = convert(R, R2W_u[idx])
        w.q_buf1[idx] = r2w * (dS_q[idx] * wR_q[idx] + S_q[idx] * dwR_q[idx])
        w.q_buf2[idx] = r2w * (dS_q[idx] * wZ_q[idx] + S_q[idx] * dwZ_q[idx])
    end
    LinearAlgebra.mul!(w.tmp_qR_f, w.q_buf1, fs_n.Y0T)
    LinearAlgebra.mul!(w.rS_buf, fs_n.X1, w.tmp_qR_f)
    LinearAlgebra.mul!(w.tmp_qR_f, w.q_buf2, fs_n.Y1T)
    LinearAlgebra.mul!(w.rS_buf, fs_n.X0, w.tmp_qR_f, one(R), one(R))
    copyto!(JvS, w.rS_buf)

    _vel_solve_ndot!(w.ndot, g, pin_n, w.rn_ideal, w)
    _vel_solve_ndot!(w.dndot, g, pin_n, w.drn_ideal, w)
    LinearAlgebra.mul!(w.tmp_qR_f, fs_n.X0T, w.ndot)
    LinearAlgebra.mul!(w.ndot_q, w.tmp_qR_f, fs_n.Y0)
    LinearAlgebra.mul!(w.tmp_qR_f, fs_n.X0T, w.dndot)
    LinearAlgebra.mul!(w.dndot_q, w.tmp_qR_f, fs_n.Y0)

    _vel_compute_varpi!(w.vp_hat, w.vp_q, g, n_q, wR_q, wZ_q, w)
    _vel_compute_dvarpi!(
        w.dvp_hat, w.dvp_q, g, n_q, wR_q, wZ_q, dn_q, dwR_q, dwZ_q, one(R), w)

    # Gradients of primal & tangent Hn_A_hat and T_hat
    LinearAlgebra.mul!(w.tmp_qR_f, fs_n.X1T, w.Hn_A_hat)
    LinearAlgebra.mul!(w.Hn_R, w.tmp_qR_f, fs_n.Y0)
    LinearAlgebra.mul!(w.tmp_qR_f, fs_n.X0T, w.Hn_A_hat)
    LinearAlgebra.mul!(w.Hn_Z, w.tmp_qR_f, fs_n.Y1)
    LinearAlgebra.mul!(w.tmp_qR_f, fs_n.X1T, w.dHn_A_hat)
    LinearAlgebra.mul!(w.dHn_R, w.tmp_qR_f, fs_n.Y0)
    LinearAlgebra.mul!(w.tmp_qR_f, fs_n.X0T, w.dHn_A_hat)
    LinearAlgebra.mul!(w.dHn_Z, w.tmp_qR_f, fs_n.Y1)

    LinearAlgebra.mul!(w.tmp_qR_f, fs_n.X1T, w.T_hat)
    LinearAlgebra.mul!(w.Th_R, w.tmp_qR_f, fs_n.Y0)
    LinearAlgebra.mul!(w.tmp_qR_f, fs_n.X0T, w.T_hat)
    LinearAlgebra.mul!(w.Th_Z, w.tmp_qR_f, fs_n.Y1)
    LinearAlgebra.mul!(w.tmp_qR_f, fs_n.X1T, w.dT_hat)
    LinearAlgebra.mul!(w.dTh_R, w.tmp_qR_f, fs_n.Y0)
    LinearAlgebra.mul!(w.tmp_qR_f, fs_n.X0T, w.dT_hat)
    LinearAlgebra.mul!(w.dTh_Z, w.tmp_qR_f, fs_n.Y1)

    @inbounds for idx in eachindex(w.q_buf1, W_u, R2W_u, R3W_u)
        wu = convert(R, W_u[idx])
        r2w = convert(R, R2W_u[idx])
        r3w = convert(R, R3W_u[idx])
        w.q_buf1[idx] = wu * (w.dvp_q[idx] * wZ_q[idx] + w.vp_q[idx] * dwZ_q[idx]) -
                        r3w * (w.dndot_q[idx] * wR_q[idx] + w.ndot_q[idx] * dwR_q[idx]) -
                        r2w * (dn_q[idx] * w.Hn_R[idx] + n_q[idx] * w.dHn_R[idx] +
                         dS_q[idx] * w.Th_R[idx] + S_q[idx] * w.dTh_R[idx])
        w.q_buf2[idx] = -wu * (w.dvp_q[idx] * wR_q[idx] + w.vp_q[idx] * dwR_q[idx]) -
                        r3w * (w.dndot_q[idx] * wZ_q[idx] + w.ndot_q[idx] * dwZ_q[idx]) -
                        r2w * (dn_q[idx] * w.Hn_Z[idx] + n_q[idx] * w.dHn_Z[idx] +
                         dS_q[idx] * w.Th_Z[idx] + S_q[idx] * w.dTh_Z[idx])
    end
    LinearAlgebra.mul!(w.tmp_qR_1R, w.q_buf1, g.Y0T_1R)
    LinearAlgebra.mul!(w.tmp_1R, g.X0_1R, w.tmp_qR_1R)
    LinearAlgebra.mul!(w.tmp_qR_1Z, w.q_buf2, g.Y0T_1Z)
    LinearAlgebra.mul!(w.tmp_1Z, g.X0_1Z, w.tmp_qR_1Z)

    _apply_mass!(w.tmp_2, w.tmp_2b, g.M_2R, g.M_2Z_T, dlam_in)
    LinearAlgebra.mul!(w.tmp_1R, g.DxT, w.tmp_2, one(R), one(R))
    LinearAlgebra.mul!(w.tmp_1Z, w.tmp_2, g.Dy, one(R), one(R))
    copyto!(JvwR, w.tmp_1R)
    copyto!(JvwZ, w.tmp_1Z)

    LinearAlgebra.mul!(w.tmp_2, g.Dx, dwR_in)
    LinearAlgebra.mul!(w.tmp_2, dwZ_in, g.DyT, one(R), one(R))
    _apply_mass!(w.tmp_2b, w.tmp_2c, g.M_2R, g.M_2Z_T, w.tmp_2)
    iota2 = g.iota2
    @inbounds for idx in eachindex(Jvlam, w.tmp_2b, iota2)
        Jvlam[idx] = w.tmp_2b[idx] + dmug * convert(R, iota2[idx])
    end
    dlam_mean = zero(R)
    @inbounds for idx in eachindex(dlam_in, iota2)
        dlam_mean += convert(R, iota2[idx]) * dlam_in[idx]
    end
    @inbounds Jv[n_tot] = dlam_mean
    return nothing
end

@noinline function jvp!(
        Jv::AbstractVector,
        model::MetriplecticMHDVelocity{T},
        u::AbstractVector,
        v::AbstractVector
) where {T}
    n_tot = state_length(model)
    _check_mt_vec("jvp!", "u", u, n_tot)
    _check_mt_vec("jvp!", "v", v, n_tot)
    _check_mt_out("jvp!", "Jv", Jv, n_tot, T, eltype(u), eltype(v))
    _arrays_alias(Jv, u) && _throw_mt_alias("jvp!", "u")
    _arrays_alias(Jv, v) && _throw_mt_alias("jvp!", "v")

    R = _mt_work_eltype(T, eltype(Jv))
    w = _get_vel_scratch(model, R)
    u_w = _promote_mt_vec(u, R)
    v_w = _promote_mt_vec(v, R)
    lay = model.layout
    g = model.geom
    pin_n = _vel_pin_wall_n(model)
    pin_S = _vel_pin_wall_S(model)

    _vel_rev_jvp!(Jv, g, lay, u_w, v_w, w, _vel_needs_type_b(model.dissipation), pin_n)

    if model.dissipation !== nothing
        nf = length(lay)
        uf = view(u_w, 1:nf)
        vf = view(v_w, 1:nf)
        jf = view(Jv, 1:nf)
        _add_vel_diss_jvp!(
            field_view(jf, lay, :n), field_view(jf, lay, :S),
            field_view(jf, lay, :wR), field_view(jf, lay, :wZ),
            g, model.dissipation, pin_n,
            w.n1_q, w.wR1_q, w.wZ1_q,
            field_view(uf, lay, :wR), field_view(uf, lay, :wZ),
            w.dn_q, w.dwR_q, w.dwZ_q,
            field_view(vf, lay, :wR), field_view(vf, lay, :wZ),
            one(R), one(R), one(R), w, R)
    end

    if pin_n
        nf = length(lay)
        _mt_set_boundary_jvp!(
            field_view(view(Jv, 1:nf), lay, :n),
            field_view(view(v_w, 1:nf), lay, :n))
    end
    if pin_S
        nf = length(lay)
        _mt_set_boundary_jvp!(
            field_view(view(Jv, 1:nf), lay, :S),
            field_view(view(v_w, 1:nf), lay, :S))
    end
    return Jv
end

@noinline function _vel_rev_dg_residual!(
        F::AbstractVector,
        g::_VelGeom{T},
        lay::FieldLayout{5, 4, 1},
        up_w::AbstractVector,
        un_w::AbstractVector,
        w::_VelMHDWorkspace{R},
        dt_R::R,
        need_B::Bool,
        pin_n::Bool
) where {T, R}
    nf = length(lay)
    n_tot = nf + 1
    upf = view(up_w, 1:nf)
    unf = view(un_w, 1:nf)
    Ff = view(F, 1:nf)

    n1 = field_view(upf, lay, :n)
    S1 = field_view(upf, lay, :S)
    wR1 = field_view(upf, lay, :wR)
    wZ1 = field_view(upf, lay, :wZ)

    n2 = field_view(unf, lay, :n)
    S2 = field_view(unf, lay, :S)
    wR2 = field_view(unf, lay, :wR)
    wZ2 = field_view(unf, lay, :wZ)
    lam2 = field_view(unf, lay, :lambda)
    mug2 = @inbounds un_w[n_tot]

    Fn = field_view(Ff, lay, :n)
    FS = field_view(Ff, lay, :S)
    FwR = field_view(Ff, lay, :wR)
    FwZ = field_view(Ff, lay, :wZ)
    Flam = field_view(Ff, lay, :lambda)

    fs_n = g.fs_n
    _vel_compute_dg_functional_derivs!(
        g, n1, S1, wR1, wZ1, n2, S2, wR2, wZ2, w; need_B = need_B)
    nm_q = w.nm_q
    Sm_q = w.Sm_q
    wRm_q = w.wRm_q
    wZm_q = w.wZm_q
    R2W_u = g.R2W_u
    R3W_u = g.R3W_u
    W_u = g.W_u

    # Ideal scalar advection at midpoint
    @inbounds for idx in eachindex(w.q_buf1, R2W_u, nm_q, wRm_q, wZm_q)
        c = convert(R, R2W_u[idx]) * nm_q[idx]
        w.q_buf1[idx] = c * wRm_q[idx]
        w.q_buf2[idx] = c * wZm_q[idx]
    end
    LinearAlgebra.mul!(w.tmp_qR_f, w.q_buf1, fs_n.Y0T)
    LinearAlgebra.mul!(w.rn_ideal, fs_n.X1, w.tmp_qR_f)
    LinearAlgebra.mul!(w.tmp_qR_f, w.q_buf2, fs_n.Y1T)
    LinearAlgebra.mul!(w.rn_ideal, fs_n.X0, w.tmp_qR_f, one(R), one(R))

    @inbounds for idx in eachindex(w.tmp_f, n1, n2)
        w.tmp_f[idx] = n2[idx] - n1[idx]
    end
    _apply_mass!(Fn, w.tmp_f2, g.M_R_V, g.M_Z_fT, w.tmp_f)
    @inbounds for idx in eachindex(Fn, w.rn_ideal)
        Fn[idx] -= dt_R * w.rn_ideal[idx]
    end

    @inbounds for idx in eachindex(w.q_buf1, R2W_u, Sm_q, wRm_q, wZm_q)
        c = convert(R, R2W_u[idx]) * Sm_q[idx]
        w.q_buf1[idx] = c * wRm_q[idx]
        w.q_buf2[idx] = c * wZm_q[idx]
    end
    LinearAlgebra.mul!(w.tmp_qR_f, w.q_buf1, fs_n.Y0T)
    LinearAlgebra.mul!(w.rS_buf, fs_n.X1, w.tmp_qR_f)
    LinearAlgebra.mul!(w.tmp_qR_f, w.q_buf2, fs_n.Y1T)
    LinearAlgebra.mul!(w.rS_buf, fs_n.X0, w.tmp_qR_f, one(R), one(R))

    @inbounds for idx in eachindex(w.tmp_f, S1, S2)
        w.tmp_f[idx] = S2[idx] - S1[idx]
    end
    _apply_mass!(FS, w.tmp_f2, g.M_R_V, g.M_Z_fT, w.tmp_f)
    @inbounds for idx in eachindex(FS, w.rS_buf)
        FS[idx] -= dt_R * w.rS_buf[idx]
    end

    _vel_solve_ndot!(w.ndot, g, pin_n, w.rn_ideal, w)
    LinearAlgebra.mul!(w.tmp_qR_f, fs_n.X0T, w.ndot)
    LinearAlgebra.mul!(w.ndot_q, w.tmp_qR_f, fs_n.Y0)

    _vel_compute_varpi_mid!(
        w.vp_hat, w.vp_q, g,
        w.n1_q, w.wR1_q, w.wZ1_q, w.n2_q, w.wR2_q, w.wZ2_q, w)

    LinearAlgebra.mul!(w.tmp_qR_f, fs_n.X1T, w.Hn_A_hat)
    LinearAlgebra.mul!(w.Hn_R, w.tmp_qR_f, fs_n.Y0)
    LinearAlgebra.mul!(w.tmp_qR_f, fs_n.X0T, w.Hn_A_hat)
    LinearAlgebra.mul!(w.Hn_Z, w.tmp_qR_f, fs_n.Y1)
    LinearAlgebra.mul!(w.tmp_qR_f, fs_n.X1T, w.T_hat)
    LinearAlgebra.mul!(w.Th_R, w.tmp_qR_f, fs_n.Y0)
    LinearAlgebra.mul!(w.tmp_qR_f, fs_n.X0T, w.T_hat)
    LinearAlgebra.mul!(w.Th_Z, w.tmp_qR_f, fs_n.Y1)

    # F_w = M_{n_mid R^3} * (w2 - w1) - dt * (r_w_ideal + C' * M2 * lam2)
    @inbounds for idx in eachindex(w.q_buf1, W_u, R2W_u, R3W_u)
        r3w = convert(R, R3W_u[idx])
        rwR_q = convert(R, W_u[idx]) * w.vp_q[idx] * wZm_q[idx] -
                r3w * w.ndot_q[idx] * wRm_q[idx] -
                convert(R, R2W_u[idx]) *
                (nm_q[idx] * w.Hn_R[idx] + Sm_q[idx] * w.Th_R[idx])
        rwZ_q = -convert(R, W_u[idx]) * w.vp_q[idx] * wRm_q[idx] -
                r3w * w.ndot_q[idx] * wZm_q[idx] -
                convert(R, R2W_u[idx]) *
                (nm_q[idx] * w.Hn_Z[idx] + Sm_q[idx] * w.Th_Z[idx])
        w.q_buf1[idx] = nm_q[idx] * r3w * (w.wR2_q[idx] - w.wR1_q[idx]) - dt_R * rwR_q
        w.q_buf2[idx] = nm_q[idx] * r3w * (w.wZ2_q[idx] - w.wZ1_q[idx]) - dt_R * rwZ_q
    end
    LinearAlgebra.mul!(w.tmp_qR_1R, w.q_buf1, g.Y0T_1R)
    LinearAlgebra.mul!(w.tmp_1R, g.X0_1R, w.tmp_qR_1R)
    LinearAlgebra.mul!(w.tmp_qR_1Z, w.q_buf2, g.Y0T_1Z)
    LinearAlgebra.mul!(w.tmp_1Z, g.X0_1Z, w.tmp_qR_1Z)

    _apply_mass!(w.tmp_2, w.tmp_2b, g.M_2R, g.M_2Z_T, lam2)
    LinearAlgebra.mul!(w.tmp_1R, g.DxT, w.tmp_2, -dt_R, one(R))
    LinearAlgebra.mul!(w.tmp_1Z, w.tmp_2, g.Dy, -dt_R, one(R))
    copyto!(FwR, w.tmp_1R)
    copyto!(FwZ, w.tmp_1Z)

    # Algebraic constraint and constant-mode lambda gauge at u_next
    LinearAlgebra.mul!(w.tmp_2, g.Dx, wR2)
    LinearAlgebra.mul!(w.tmp_2, wZ2, g.DyT, one(R), one(R))
    _apply_mass!(w.tmp_2b, w.tmp_2c, g.M_2R, g.M_2Z_T, w.tmp_2)
    iota2 = g.iota2
    @inbounds for idx in eachindex(Flam, w.tmp_2b, iota2)
        Flam[idx] = -dt_R * (w.tmp_2b[idx] + mug2 * convert(R, iota2[idx]))
    end
    lam_mean = zero(R)
    @inbounds for idx in eachindex(lam2, iota2)
        lam_mean += convert(R, iota2[idx]) * lam2[idx]
    end
    @inbounds F[n_tot] = -dt_R * lam_mean
    return nothing
end

@noinline function dg_residual!(
        F::AbstractVector,
        model::MetriplecticMHDVelocity{T},
        u_prev::AbstractVector,
        u_next::AbstractVector,
        dt::Real
) where {T}
    n_tot = state_length(model)
    _check_mt_vec("dg_residual!", "u_prev", u_prev, n_tot)
    _check_mt_vec("dg_residual!", "u_next", u_next, n_tot)
    _check_dg_dt("dg_residual!", dt)
    _check_mt_out(
        "dg_residual!", "F", F, n_tot, T, eltype(u_prev), eltype(u_next), typeof(dt))
    _arrays_alias(F, u_prev) && _throw_mt_alias("dg_residual!", "u_prev")
    _arrays_alias(F, u_next) && _throw_mt_alias("dg_residual!", "u_next")

    R = _mt_work_eltype(T, eltype(F))
    w = _get_vel_scratch(model, R)
    up_w = _promote_mt_vec(u_prev, R)
    un_w = _promote_mt_vec(u_next, R)
    lay = model.layout
    g = model.geom
    dt_R = convert(R, dt)
    half = inv(convert(R, 2))
    c_bc = half * dt_R
    pin_n = _vel_pin_wall_n(model)
    pin_S = _vel_pin_wall_S(model)

    _vel_rev_dg_residual!(
        F, g, lay, up_w, un_w, w, dt_R, _vel_needs_type_b(model.dissipation), pin_n)

    if model.dissipation !== nothing
        nf = length(lay)
        upf = view(up_w, 1:nf)
        unf = view(un_w, 1:nf)
        Ff = view(F, 1:nf)
        wR1 = field_view(upf, lay, :wR)
        wZ1 = field_view(upf, lay, :wZ)
        wR2 = field_view(unf, lay, :wR)
        wZ2 = field_view(unf, lay, :wZ)
        @inbounds for idx in eachindex(w.wR_mid, wR1, wR2)
            w.wR_mid[idx] = half * wR1[idx] + half * wR2[idx]
        end
        @inbounds for idx in eachindex(w.wZ_mid, wZ1, wZ2)
            w.wZ_mid[idx] = half * wZ1[idx] + half * wZ2[idx]
        end
        _add_vel_diss_residual!(
            field_view(Ff, lay, :n), field_view(Ff, lay, :S),
            field_view(Ff, lay, :wR), field_view(Ff, lay, :wZ),
            g, model.dissipation, pin_n,
            w.nm_q, w.wRm_q, w.wZm_q, w.wR_mid, w.wZ_mid, -dt_R, w, R)
    end

    if pin_n
        nf = length(lay)
        _mt_set_boundary_dg_residual!(
            field_view(view(F, 1:nf), lay, :n),
            field_view(view(un_w, 1:nf), lay, :n), g.n_lift, c_bc)
    end
    if pin_S
        nf = length(lay)
        _mt_set_boundary_dg_residual!(
            field_view(view(F, 1:nf), lay, :S),
            field_view(view(un_w, 1:nf), lay, :S), g.S_lift, c_bc)
    end
    return F
end

@noinline function _vel_rev_dg_jvp!(
        Jv::AbstractVector,
        g::_VelGeom{T},
        lay::FieldLayout{5, 4, 1},
        up_w::AbstractVector,
        un_w::AbstractVector,
        v_w::AbstractVector,
        w::_VelMHDWorkspace{R},
        dt_R::R,
        need_B::Bool,
        pin_n::Bool
) where {T, R}
    nf = length(lay)
    n_tot = nf + 1
    half = inv(convert(R, 2))
    upf = view(up_w, 1:nf)
    unf = view(un_w, 1:nf)
    vf = view(v_w, 1:nf)
    jf = view(Jv, 1:nf)

    n1 = field_view(upf, lay, :n)
    S1 = field_view(upf, lay, :S)
    wR1 = field_view(upf, lay, :wR)
    wZ1 = field_view(upf, lay, :wZ)

    n2 = field_view(unf, lay, :n)
    S2 = field_view(unf, lay, :S)
    wR2 = field_view(unf, lay, :wR)
    wZ2 = field_view(unf, lay, :wZ)

    dn = field_view(vf, lay, :n)
    dS = field_view(vf, lay, :S)
    dwR = field_view(vf, lay, :wR)
    dwZ = field_view(vf, lay, :wZ)
    dlam = field_view(vf, lay, :lambda)
    dmug = @inbounds v_w[n_tot]

    Jvn = field_view(jf, lay, :n)
    JvS = field_view(jf, lay, :S)
    JvwR = field_view(jf, lay, :wR)
    JvwZ = field_view(jf, lay, :wZ)
    Jvlam = field_view(jf, lay, :lambda)

    fs_n = g.fs_n
    _vel_compute_dg_functional_derivs_and_jvp!(
        g, n1, S1, wR1, wZ1, n2, S2, wR2, wZ2, dn, dS, dwR, dwZ, w; need_B = need_B)
    nm_q = w.nm_q
    Sm_q = w.Sm_q
    dn_q = w.dn_q
    dS_q = w.dS_q
    wRm_q = w.wRm_q
    wZm_q = w.wZm_q
    dwR_q = w.dwR_q
    dwZ_q = w.dwZ_q
    R2W_u = g.R2W_u
    R3W_u = g.R3W_u
    W_u = g.W_u

    # Primal and tangent ideal scalar advection at midpoint (d(n_mid) = 0.5*dn, d(w_mid) = 0.5*dw)
    @inbounds for idx in eachindex(w.q_buf1, R2W_u, nm_q, dn_q, wRm_q, wZm_q, dwR_q, dwZ_q)
        r2w = convert(R, R2W_u[idx])
        w.q_buf1[idx] = r2w * nm_q[idx] * wRm_q[idx]
        w.q_buf2[idx] = r2w * nm_q[idx] * wZm_q[idx]
        w.q_buf3[idx] = (half * r2w) * (dn_q[idx] * wRm_q[idx] + nm_q[idx] * dwR_q[idx])
        w.q_buf4[idx] = (half * r2w) * (dn_q[idx] * wZm_q[idx] + nm_q[idx] * dwZ_q[idx])
    end
    LinearAlgebra.mul!(w.tmp_qR_f, w.q_buf1, fs_n.Y0T)
    LinearAlgebra.mul!(w.rn_ideal, fs_n.X1, w.tmp_qR_f)
    LinearAlgebra.mul!(w.tmp_qR_f, w.q_buf2, fs_n.Y1T)
    LinearAlgebra.mul!(w.rn_ideal, fs_n.X0, w.tmp_qR_f, one(R), one(R))

    LinearAlgebra.mul!(w.tmp_qR_f, w.q_buf3, fs_n.Y0T)
    LinearAlgebra.mul!(w.drn_ideal, fs_n.X1, w.tmp_qR_f)
    LinearAlgebra.mul!(w.tmp_qR_f, w.q_buf4, fs_n.Y1T)
    LinearAlgebra.mul!(w.drn_ideal, fs_n.X0, w.tmp_qR_f, one(R), one(R))

    _apply_mass!(Jvn, w.tmp_f, g.M_R_V, g.M_Z_fT, dn)
    @inbounds for idx in eachindex(Jvn, w.drn_ideal)
        Jvn[idx] -= dt_R * w.drn_ideal[idx]
    end

    @inbounds for idx in eachindex(w.q_buf1, R2W_u, Sm_q, dS_q, wRm_q, wZm_q, dwR_q, dwZ_q)
        half_r2w = half * convert(R, R2W_u[idx])
        w.q_buf1[idx] = half_r2w * (dS_q[idx] * wRm_q[idx] + Sm_q[idx] * dwR_q[idx])
        w.q_buf2[idx] = half_r2w * (dS_q[idx] * wZm_q[idx] + Sm_q[idx] * dwZ_q[idx])
    end
    LinearAlgebra.mul!(w.tmp_qR_f, w.q_buf1, fs_n.Y0T)
    LinearAlgebra.mul!(w.rS_buf, fs_n.X1, w.tmp_qR_f)
    LinearAlgebra.mul!(w.tmp_qR_f, w.q_buf2, fs_n.Y1T)
    LinearAlgebra.mul!(w.rS_buf, fs_n.X0, w.tmp_qR_f, one(R), one(R))

    _apply_mass!(JvS, w.tmp_f, g.M_R_V, g.M_Z_fT, dS)
    @inbounds for idx in eachindex(JvS, w.rS_buf)
        JvS[idx] -= dt_R * w.rS_buf[idx]
    end

    _vel_solve_ndot!(w.ndot, g, pin_n, w.rn_ideal, w)
    _vel_solve_ndot!(w.dndot, g, pin_n, w.drn_ideal, w)
    LinearAlgebra.mul!(w.tmp_qR_f, fs_n.X0T, w.ndot)
    LinearAlgebra.mul!(w.ndot_q, w.tmp_qR_f, fs_n.Y0)
    LinearAlgebra.mul!(w.tmp_qR_f, fs_n.X0T, w.dndot)
    LinearAlgebra.mul!(w.dndot_q, w.tmp_qR_f, fs_n.Y0)

    _vel_compute_varpi_mid!(
        w.vp_hat, w.vp_q, g,
        w.n1_q, w.wR1_q, w.wZ1_q, w.n2_q, w.wR2_q, w.wZ2_q, w)
    _vel_compute_dvarpi!(
        w.dvp_hat, w.dvp_q, g,
        w.n2_q, w.wR2_q, w.wZ2_q, dn_q, dwR_q, dwZ_q, half, w)

    LinearAlgebra.mul!(w.tmp_qR_f, fs_n.X1T, w.Hn_A_hat)
    LinearAlgebra.mul!(w.Hn_R, w.tmp_qR_f, fs_n.Y0)
    LinearAlgebra.mul!(w.tmp_qR_f, fs_n.X0T, w.Hn_A_hat)
    LinearAlgebra.mul!(w.Hn_Z, w.tmp_qR_f, fs_n.Y1)
    LinearAlgebra.mul!(w.tmp_qR_f, fs_n.X1T, w.dHn_A_hat)
    LinearAlgebra.mul!(w.dHn_R, w.tmp_qR_f, fs_n.Y0)
    LinearAlgebra.mul!(w.tmp_qR_f, fs_n.X0T, w.dHn_A_hat)
    LinearAlgebra.mul!(w.dHn_Z, w.tmp_qR_f, fs_n.Y1)

    LinearAlgebra.mul!(w.tmp_qR_f, fs_n.X1T, w.T_hat)
    LinearAlgebra.mul!(w.Th_R, w.tmp_qR_f, fs_n.Y0)
    LinearAlgebra.mul!(w.tmp_qR_f, fs_n.X0T, w.T_hat)
    LinearAlgebra.mul!(w.Th_Z, w.tmp_qR_f, fs_n.Y1)
    LinearAlgebra.mul!(w.tmp_qR_f, fs_n.X1T, w.dT_hat)
    LinearAlgebra.mul!(w.dTh_R, w.tmp_qR_f, fs_n.Y0)
    LinearAlgebra.mul!(w.tmp_qR_f, fs_n.X0T, w.dT_hat)
    LinearAlgebra.mul!(w.dTh_Z, w.tmp_qR_f, fs_n.Y1)

    @inbounds for idx in eachindex(w.q_buf1, W_u, R2W_u, R3W_u)
        wu = convert(R, W_u[idx])
        r2w = convert(R, R2W_u[idx])
        r3w = convert(R, R3W_u[idx])
        drwR_q = wu * (w.dvp_q[idx] * wZm_q[idx] + half * w.vp_q[idx] * dwZ_q[idx]) -
                 r3w * (w.dndot_q[idx] * wRm_q[idx] + half * w.ndot_q[idx] * dwR_q[idx]) -
                 r2w * (half * dn_q[idx] * w.Hn_R[idx] + nm_q[idx] * w.dHn_R[idx] +
                  half * dS_q[idx] * w.Th_R[idx] + Sm_q[idx] * w.dTh_R[idx])
        drwZ_q = -wu * (w.dvp_q[idx] * wRm_q[idx] + half * w.vp_q[idx] * dwR_q[idx]) -
                 r3w * (w.dndot_q[idx] * wZm_q[idx] + half * w.ndot_q[idx] * dwZ_q[idx]) -
                 r2w * (half * dn_q[idx] * w.Hn_Z[idx] + nm_q[idx] * w.dHn_Z[idx] +
                  half * dS_q[idx] * w.Th_Z[idx] + Sm_q[idx] * w.dTh_Z[idx])
        w.q_buf1[idx] = r3w * (half * dn_q[idx] * (w.wR2_q[idx] - w.wR1_q[idx]) +
                         nm_q[idx] * dwR_q[idx]) - dt_R * drwR_q
        w.q_buf2[idx] = r3w * (half * dn_q[idx] * (w.wZ2_q[idx] - w.wZ1_q[idx]) +
                         nm_q[idx] * dwZ_q[idx]) - dt_R * drwZ_q
    end
    LinearAlgebra.mul!(w.tmp_qR_1R, w.q_buf1, g.Y0T_1R)
    LinearAlgebra.mul!(w.tmp_1R, g.X0_1R, w.tmp_qR_1R)
    LinearAlgebra.mul!(w.tmp_qR_1Z, w.q_buf2, g.Y0T_1Z)
    LinearAlgebra.mul!(w.tmp_1Z, g.X0_1Z, w.tmp_qR_1Z)

    _apply_mass!(w.tmp_2, w.tmp_2b, g.M_2R, g.M_2Z_T, dlam)
    LinearAlgebra.mul!(w.tmp_1R, g.DxT, w.tmp_2, -dt_R, one(R))
    LinearAlgebra.mul!(w.tmp_1Z, w.tmp_2, g.Dy, -dt_R, one(R))
    copyto!(JvwR, w.tmp_1R)
    copyto!(JvwZ, w.tmp_1Z)

    LinearAlgebra.mul!(w.tmp_2, g.Dx, dwR)
    LinearAlgebra.mul!(w.tmp_2, dwZ, g.DyT, one(R), one(R))
    _apply_mass!(w.tmp_2b, w.tmp_2c, g.M_2R, g.M_2Z_T, w.tmp_2)
    iota2 = g.iota2
    @inbounds for idx in eachindex(Jvlam, w.tmp_2b, iota2)
        Jvlam[idx] = -dt_R * (w.tmp_2b[idx] + dmug * convert(R, iota2[idx]))
    end
    dlam_mean = zero(R)
    @inbounds for idx in eachindex(dlam, iota2)
        dlam_mean += convert(R, iota2[idx]) * dlam[idx]
    end
    @inbounds Jv[n_tot] = -dt_R * dlam_mean
    return nothing
end

@noinline function dg_jvp!(
        Jv::AbstractVector,
        model::MetriplecticMHDVelocity{T},
        u_prev::AbstractVector,
        u_next::AbstractVector,
        v::AbstractVector,
        dt::Real
) where {T}
    n_tot = state_length(model)
    _check_mt_vec("dg_jvp!", "u_prev", u_prev, n_tot)
    _check_mt_vec("dg_jvp!", "u_next", u_next, n_tot)
    _check_mt_vec("dg_jvp!", "v", v, n_tot)
    _check_dg_dt("dg_jvp!", dt)
    _check_mt_out(
        "dg_jvp!", "Jv", Jv, n_tot, T, eltype(u_prev), eltype(u_next), eltype(v), typeof(dt))
    _arrays_alias(Jv, u_prev) && _throw_mt_alias("dg_jvp!", "u_prev")
    _arrays_alias(Jv, u_next) && _throw_mt_alias("dg_jvp!", "u_next")
    _arrays_alias(Jv, v) && _throw_mt_alias("dg_jvp!", "v")

    R = _mt_work_eltype(T, eltype(Jv))
    w = _get_vel_scratch(model, R)
    up_w = _promote_mt_vec(u_prev, R)
    un_w = _promote_mt_vec(u_next, R)
    v_w = _promote_mt_vec(v, R)
    lay = model.layout
    g = model.geom
    dt_R = convert(R, dt)
    half = inv(convert(R, 2))
    c_bc = half * dt_R
    pin_n = _vel_pin_wall_n(model)
    pin_S = _vel_pin_wall_S(model)

    _vel_rev_dg_jvp!(
        Jv, g, lay, up_w, un_w, v_w, w, dt_R, _vel_needs_type_b(model.dissipation), pin_n)

    if model.dissipation !== nothing
        nf = length(lay)
        upf = view(up_w, 1:nf)
        unf = view(un_w, 1:nf)
        vf = view(v_w, 1:nf)
        jf = view(Jv, 1:nf)
        wR1 = field_view(upf, lay, :wR)
        wZ1 = field_view(upf, lay, :wZ)
        wR2 = field_view(unf, lay, :wR)
        wZ2 = field_view(unf, lay, :wZ)
        @inbounds for idx in eachindex(w.wR_mid, wR1, wR2)
            w.wR_mid[idx] = half * wR1[idx] + half * wR2[idx]
        end
        @inbounds for idx in eachindex(w.wZ_mid, wZ1, wZ2)
            w.wZ_mid[idx] = half * wZ1[idx] + half * wZ2[idx]
        end
        _add_vel_diss_jvp!(
            field_view(jf, lay, :n), field_view(jf, lay, :S),
            field_view(jf, lay, :wR), field_view(jf, lay, :wZ),
            g, model.dissipation, pin_n,
            w.nm_q, w.wRm_q, w.wZm_q, w.wR_mid, w.wZ_mid,
            w.dn_q, w.dwR_q, w.dwZ_q,
            field_view(vf, lay, :wR), field_view(vf, lay, :wZ),
            -dt_R, half, half, w, R)
    end

    if pin_n
        nf = length(lay)
        _mt_set_boundary_dg_jvp!(
            field_view(view(Jv, 1:nf), lay, :n),
            field_view(view(v_w, 1:nf), lay, :n), c_bc)
    end
    if pin_S
        nf = length(lay)
        _mt_set_boundary_dg_jvp!(
            field_view(view(Jv, 1:nf), lay, :S),
            field_view(view(v_w, 1:nf), lay, :S), c_bc)
    end
    return Jv
end

function time_reversal!(
        out::AbstractVector, model::MetriplecticMHDVelocity{T}, u::AbstractVector
) where {T}
    n_tot = state_length(model)
    _check_mt_vec("time_reversal!", "u", u, n_tot)
    _check_mt_out("time_reversal!", "out", out, n_tot, T, eltype(u))
    _arrays_alias(out, u) && _throw_mt_alias("time_reversal!", "u")

    lay = model.layout
    nf = length(lay)
    uf = view(u, 1:nf)
    of = view(out, 1:nf)

    n_in = field_view(uf, lay, :n)
    S_in = field_view(uf, lay, :S)
    wR_in = field_view(uf, lay, :wR)
    wZ_in = field_view(uf, lay, :wZ)
    lam_in = field_view(uf, lay, :lambda)

    n_out = field_view(of, lay, :n)
    S_out = field_view(of, lay, :S)
    wR_out = field_view(of, lay, :wR)
    wZ_out = field_view(of, lay, :wZ)
    lam_out = field_view(of, lay, :lambda)

    O = eltype(out)
    @inbounds for idx in eachindex(n_out, n_in)
        n_out[idx] = convert(O, n_in[idx])
    end
    @inbounds for idx in eachindex(S_out, S_in)
        S_out[idx] = convert(O, S_in[idx])
    end
    @inbounds for idx in eachindex(wR_out, wR_in)
        wR_out[idx] = -convert(O, wR_in[idx])
    end
    @inbounds for idx in eachindex(wZ_out, wZ_in)
        wZ_out[idx] = -convert(O, wZ_in[idx])
    end
    @inbounds for idx in eachindex(lam_out, lam_in)
        lam_out[idx] = convert(O, lam_in[idx])
    end
    @inbounds out[n_tot] = convert(O, u[n_tot])
    return out
end

@noinline function project_constraints!(
        u::AbstractVector, model::MetriplecticMHDVelocity{T}
) where {T}
    n_tot = state_length(model)
    Base.has_offset_axes(u) && _throw_mt_offset("project_constraints!", "u")
    length(u) == n_tot || _throw_mt_length("project_constraints!", "u", length(u), n_tot)
    eltype(u) === T || _throw_mt_state_eltype("project_constraints!", eltype(u), T)

    lay = model.layout
    g = model.geom
    nf = length(lay)
    uf = view(u, 1:nf)
    n_c = field_view(uf, lay, :n)
    S_c = field_view(uf, lay, :S)
    wR_c = field_view(uf, lay, :wR)
    wZ_c = field_view(uf, lay, :wZ)
    lam_c = field_view(uf, lay, :lambda)

    # Validate remaining fields before any mutation
    @inbounds for idx in eachindex(S_c)
        isfinite(S_c[idx]) || throw(ArgumentError(
            "project_constraints!: S contains non-finite entries"))
    end
    @inbounds for idx in eachindex(lam_c)
        isfinite(lam_c[idx]) || throw(ArgumentError(
            "project_constraints!: lambda contains non-finite entries"))
    end

    pin_n = _vel_pin_wall_n(model)
    if pin_n
        @inbounds for idx in eachindex(n_c)
            isfinite(n_c[idx]) || throw(ArgumentError(
                "project_constraints!: density n must be finite and strictly positive, got $(n_c[idx])"))
        end
        w = model.work
        copyto!(w.tmp_f, n_c)
        _mt_pin_boundary!(w.tmp_f, g.n_lift)
        _leray_project_matrices!(
            wR_c, wZ_c, g, model.work, model.pcg_work, w.tmp_f, wR_c, wZ_c,
            "project_constraints!")
    else
        _leray_project_matrices!(
            wR_c, wZ_c, g, model.work, model.pcg_work, n_c, wR_c, wZ_c,
            "project_constraints!")
    end

    # Enforce mean-zero lambda and zero gauge multiplier
    mean_lam = convert(T, LinearAlgebra.dot(g.iota2, lam_c)) / g.area2
    e2 = g.e2_const
    @inbounds for idx in eachindex(lam_c, e2)
        lam_c[idx] -= mean_lam * e2[idx]
    end
    @inbounds u[n_tot] = zero(T)

    if pin_n
        _mt_pin_boundary!(n_c, g.n_lift)
    end
    if _vel_pin_wall_S(model)
        _mt_pin_boundary!(S_c, g.S_lift)
    end
    return u
end

# ---------------------------------------------------------------------------
# Sparse Jacobian prototype specializations (strictly positive n > 0 probes)
# ---------------------------------------------------------------------------

function _fill_positive_vel_probe!(
        u::Vector{T}, model::MetriplecticMHDVelocity{T}, seed::UInt64
) where {T}
    _det_fill!(u, seed)
    nf = length(model.layout)
    n_v = field_view(view(u, 1:nf), model.layout, :n)
    two = convert(T, 2)
    half = convert(T, 0.5)
    @inbounds for idx in eachindex(n_v)
        n_v[idx] = two + half * n_v[idx]
    end
    return u
end

function _build_dg_sparse_jacobian_prototype(model::MetriplecticMHDVelocity{T}) where {T}
    n = state_length(model)
    u_p1 = _fill_positive_vel_probe!(Vector{T}(undef, n), model, UInt64(0x7664675f73703031))
    u_p2 = _fill_positive_vel_probe!(Vector{T}(undef, n), model, UInt64(0x7664675f73703032))
    u_p3 = _fill_positive_vel_probe!(Vector{T}(undef, n), model, UInt64(0x7664675f73703033))
    u_p4 = _fill_positive_vel_probe!(Vector{T}(undef, n), model, UInt64(0x7664675f73703034))

    e_k = zeros(T, n)::Vector{T}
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
    nzval = ones(T, length(rowval))::Vector{T}
    return SparseArrays.SparseMatrixCSC{T, Int}(n, n, colptr, rowval, nzval)
end

# ---------------------------------------------------------------------------
# Constant-mass integrators are rejected
# ---------------------------------------------------------------------------

# `residual!` returns the force for the density-weighted velocity mass M_{nR^3}, which depends on
# the state, while `mass_apply!` applies the constant M_{R^3}. The constant-mass integrators
# would therefore integrate a wrong velocity equation; only DiscreteGradient is supported.
@noinline function _throw_vel_constant_mass_integrator(method::String)
    throw(ArgumentError(
        "MetriplecticMHDVelocity: $method assumes a state-independent mass operator; use DiscreteGradient()"))
end

function _build_solver(
        ::MetriplecticMHDVelocity,
        ::ImplicitMidpoint,
        dt_T::T,
        linsolve,
        f_abstol_T::T,
        f_reltol_T::T,
        x_abstol_T::T,
        x_reltol_T::T,
        rate_test::Bool,
        max_iterations::Int
) where {T}
    return _throw_vel_constant_mass_integrator("ImplicitMidpoint()")
end

function _build_solver(
        ::MetriplecticMHDVelocity,
        ::GaussLegendreRK{S},
        dt_T::T,
        linsolve,
        f_abstol_T::T,
        f_reltol_T::T,
        x_abstol_T::T,
        x_reltol_T::T,
        rate_test::Bool,
        max_iterations::Int
) where {S, T}
    return _throw_vel_constant_mass_integrator("GaussLegendreRK($S)")
end

# ---------------------------------------------------------------------------
# GeometricBase.invariants
# ---------------------------------------------------------------------------

function invariants(model::MetriplecticMHDVelocity{T}, u::AbstractVector) where {T}
    n_tot = state_length(model)
    Base.has_offset_axes(u) && _throw_mt_offset("invariants", "u")
    length(u) == n_tot || _throw_mt_length("invariants", "u", length(u), n_tot)
    V = eltype(u)
    _mt_can_store_without_narrowing(T, V) || _throw_mt_precision("invariants", "u", V, T)

    lay = model.layout
    nf = length(lay)
    uf = view(u, 1:nf)
    w = model.work
    fs_n = model.space.dynamical.n

    n_c = field_view(uf, lay, :n)
    S_c = field_view(uf, lay, :S)
    wR_c = field_view(uf, lay, :wR)
    wZ_c = field_view(uf, lay, :wZ)
    lam_c = field_view(uf, lay, :lambda)

    LinearAlgebra.mul!(w.tmp_qR_f, fs_n.X0T, n_c)
    LinearAlgebra.mul!(w.n1_q, w.tmp_qR_f, fs_n.Y0)
    LinearAlgebra.mul!(w.tmp_qR_f, fs_n.X0T, S_c)
    LinearAlgebra.mul!(w.S1_q, w.tmp_qR_f, fs_n.Y0)
    LinearAlgebra.mul!(w.tmp_qR_1R, model.X0T_1R, wR_c)
    LinearAlgebra.mul!(w.wR1_q, w.tmp_qR_1R, model.Y0_1R)
    LinearAlgebra.mul!(w.tmp_qR_1Z, model.X0T_1Z, wZ_c)
    LinearAlgebra.mul!(w.wZ1_q, w.tmp_qR_1Z, model.Y0_1Z)

    n_q = w.n1_q
    S_q = w.S1_q
    wR_q = w.wR1_q
    wZ_q = w.wZ1_q
    W_V = model.W_V
    R3W_u = model.R3W_u
    gamma = model.gamma
    gm1 = gamma - one(T)
    inv_gm1 = inv(gm1)
    half = inv(convert(T, 2))
    nanT = convert(T, NaN)
    Q_R, Q_Z = size(n_q)

    kinetic_energy = zero(T)
    internal_energy = zero(T)
    min_density = n_q[1, 1]
    min_S = S_q[1, 1]
    min_temperature = if n_q[1, 1] > zero(T)
        (n_q[1, 1]^gm1) * exp(gm1 * (S_q[1, 1] / n_q[1, 1]))
    else
        nanT
    end

    @inbounds for j in 1:Q_Z, i in 1:Q_R

        nv = n_q[i, j]
        Sv = S_q[i, j]
        wr = wR_q[i, j]
        wz = wZ_q[i, j]
        kinetic_energy += half * R3W_u[i, j] * nv * (wr * wr + wz * wz)
        if nv > zero(T)
            s = Sv / nv
            efac = exp(gm1 * s)
            Tv = (nv^gm1) * efac
            uv = inv_gm1 * (nv^gamma) * efac
            internal_energy += W_V[i, j] * uv
        else
            Tv = nanT
            internal_energy += nanT
        end
        min_density = min(min_density, nv)
        min_S = min(min_S, Sv)
        min_temperature = min(min_temperature, Tv)
    end

    # Strong divergence C * w and virtual work (C * w)' * M2 * lambda
    LinearAlgebra.mul!(w.tmp_2, model.Dx, wR_c)
    LinearAlgebra.mul!(w.tmp_2, wZ_c, model.DyT, one(T), one(T))
    div_w_norm = convert(T, LinearAlgebra.norm(w.tmp_2))
    _apply_mass!(w.tmp_2b, w.tmp_2c, model.M_2R, model.M_2Z_T, w.tmp_2)
    constraint_work = convert(T, LinearAlgebra.dot(w.tmp_2b, lam_c))
    lambda_mean = convert(T, LinearAlgebra.dot(model.iota2, lam_c))

    mass = convert(T, LinearAlgebra.dot(model.iota_V_free, n_c))
    entropy = convert(T, LinearAlgebra.dot(model.iota_V_free, S_c))

    return (;
        energy = convert(T, kinetic_energy + internal_energy),
        kinetic_energy = convert(T, kinetic_energy),
        internal_energy = convert(T, internal_energy),
        mass = mass,
        entropy = entropy,
        div_w_norm = div_w_norm,
        constraint_work = constraint_work,
        lambda_mean = lambda_mean,
        min_density = convert(T, min_density),
        min_temperature = convert(T, min_temperature),
        min_S = convert(T, min_S)
    )
end

# ---------------------------------------------------------------------------
# verify_structure hooks for MetriplecticMHDVelocity
# ---------------------------------------------------------------------------

function _verify_elliptic(
        model::MetriplecticMHDVelocity{T}, u::Vector{T}, atol::T, rtol::T
) where {T}
    lay = model.layout
    nf = length(lay)
    uf = view(u, 1:nf)
    n_c = field_view(uf, lay, :n)
    wR_c = field_view(uf, lay, :wR)
    wZ_c = field_view(uf, lay, :wZ)
    lam_c = field_view(uf, lay, :lambda)
    w = model.work
    pw = model.pcg_work

    # 1. Exact de Rham complex identity C * G == 0
    cg_err = convert(T, LinearAlgebra.norm(model.complex.C * model.complex.G))
    cg_ok = _check_tol(cg_err, one(T), atol, rtol)

    # 2. Symmetry of Leray elliptic operator A_n = dr.G' * M_{n R^3} * dr.G
    fs_n = model.space.dynamical.n
    LinearAlgebra.mul!(w.tmp_qR_f, fs_n.X0T, n_c)
    LinearAlgebra.mul!(w.n1_q, w.tmp_qR_f, fs_n.Y0)
    @inbounds for idx in eachindex(pw.coeff_q, w.n1_q, model.R3W_u)
        pw.coeff_q[idx] = w.n1_q[idx] * model.R3W_u[idx]
    end
    sz_d = size(model.fs_dir)
    a = Matrix{T}(undef, sz_d...)
    b = Matrix{T}(undef, sz_d...)
    _det_fill!(a, UInt64(0x76656c5f656c3031))
    _det_fill!(b, UInt64(0x76656c5f656c3032))
    Aa = Matrix{T}(undef, sz_d...)
    Ab = Matrix{T}(undef, sz_d...)
    _vel_apply_An_precomputed!(Aa, model, a, pw)
    _vel_apply_An_precomputed!(Ab, model, b, pw)
    sym_abs = abs(convert(T, LinearAlgebra.dot(a, Ab)) -
                  convert(T, LinearAlgebra.dot(b, Aa)))
    sym_scale = max(
        convert(T, LinearAlgebra.norm(a) * LinearAlgebra.norm(Ab)),
        convert(T, LinearAlgebra.norm(b) * LinearAlgebra.norm(Aa)),
        one(T))
    sym_ok = _check_tol(sym_abs, sym_scale, atol, rtol)
    sym_rel = sym_abs / sym_scale

    # 3. Strong divergence constraint and zero virtual work
    iu = invariants(model, u)
    w_scale = max(convert(T, hypot(LinearAlgebra.norm(wR_c), LinearAlgebra.norm(wZ_c))), one(T))
    div_ok = _check_tol(iu.div_w_norm, w_scale, atol, rtol)
    div_rel = iu.div_w_norm / w_scale

    vw_scale = max(w_scale * convert(T, LinearAlgebra.norm(lam_c)), one(T))
    vw_abs = abs(iu.constraint_work)
    vw_ok = _check_tol(vw_abs, vw_scale, atol, rtol)
    vw_rel = vw_abs / vw_scale

    lm_scale = max(convert(T, LinearAlgebra.norm(lam_c)), one(T))
    lm_abs = abs(iu.lambda_mean)
    lm_ok = _check_tol(lm_abs, lm_scale, atol, rtol)
    lm_rel = lm_abs / lm_scale

    return cg_ok && sym_ok && div_ok && vw_ok && lm_ok,
    convert(T, max(cg_err, sym_rel, div_rel, vw_rel, lm_rel))
end

function _verify_jvp(
        model::MetriplecticMHDVelocity{T}, u::Vector{T}, atol::T, rtol::T
) where {T}
    n_tot = length(u)
    lay = model.layout
    nf = length(lay)
    fs_n = model.space.dynamical.n
    n_mat = field_view(view(u, 1:nf), lay, :n)
    S_mat = field_view(view(u, 1:nf), lay, :S)
    n_q = fs_n.X0T * n_mat * fs_n.Y0
    S_q = fs_n.X0T * S_mat * fs_n.Y0
    min_n_q = minimum(n_q)
    if !(isfinite(min_n_q) && min_n_q > zero(T))
        return false, convert(T, NaN)
    end

    v = Vector{T}(undef, n_tot)
    u_plus = Vector{T}(undef, n_tot)
    u_minus = Vector{T}(undef, n_tot)
    r_plus = Vector{T}(undef, n_tot)
    r_minus = Vector{T}(undef, n_tot)
    jv = Vector{T}(undef, n_tot)
    jv_fd = Vector{T}(undef, n_tot)
    d_half = Vector{T}(undef, n_tot)

    u_norm = convert(T, LinearAlgebra.norm(u))
    r_target = min(convert(T, 0.05), sqrt(sqrt(eps(T))))
    h_base = r_target * (iszero(u_norm) ? one(T) : u_norm)
    gm1 = model.gamma - one(T)

    max_rel = zero(T)
    all_ok = true
    for k in 1:2
        _det_fill!(v, UInt64(0x76656c5f6a767000) + UInt64(k))
        v_norm = convert(T, LinearAlgebra.norm(v))
        if !iszero(v_norm)
            v ./= v_norm
        end
        dn_mat = field_view(view(v, 1:nf), lay, :n)
        dS_mat = field_view(view(v, 1:nf), lay, :S)
        dn_q = fs_n.X0T * dn_mat * fs_n.Y0
        dS_q = fs_n.X0T * dS_mat * fs_n.Y0
        max_ratio = zero(T)
        for idx in eachindex(n_q, S_q, dn_q, dS_q)
            nv = n_q[idx]
            ratio_n = abs(dn_q[idx]) / nv
            ratio_exp = gm1 * abs(dS_q[idx] - (S_q[idx] / nv) * dn_q[idx]) / nv
            ratio = max(ratio_n, ratio_exp)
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
        @. jv_fd = (r_plus - r_minus) / (T(2) * h)
        fd_scale = convert(T,
            (LinearAlgebra.norm(r_plus) + LinearAlgebra.norm(r_minus)) / (T(2) * h))

        h_half = h / T(2)
        if !iszero(h_half)
            @. u_plus = u + h_half * v
            @. u_minus = u - h_half * v
            residual!(r_plus, model, u_plus)
            residual!(r_minus, model, u_minus)
            @. d_half = (r_plus - r_minus) / (T(2) * h_half)
            @. jv_fd = d_half + (d_half / T(3) - jv_fd / T(3))
            fd_scale_half = convert(T,
                (LinearAlgebra.norm(r_plus) + LinearAlgebra.norm(r_minus)) /
                (T(2) * h_half))
            fd_scale = max(
                fd_scale,
                fd_scale_half,
                convert(T, fd_scale_half + fd_scale_half / T(3) + fd_scale / T(3))
            )
        end

        jvp!(jv, model, u, v)
        abs_err = convert(T, LinearAlgebra.norm(jv .- jv_fd))
        scale = max(
            convert(T, LinearAlgebra.norm(jv)),
            convert(T, LinearAlgebra.norm(jv_fd)),
            fd_scale)
        rel_err = iszero(scale) ? abs_err : abs_err / scale
        all_ok &= _check_tol(abs_err, scale, atol, rtol)
        max_rel = max(max_rel, rel_err)
    end
    return all_ok, convert(T, max_rel)
end

function _verify_invariants(
        model::MetriplecticMHDVelocity{T}, u::Vector{T}, atol::T, rtol::T
) where {T}
    lay = model.layout
    nf = length(lay)
    n_tot = state_length(model)
    uf = view(u, 1:nf)
    w = model.work

    n_c = field_view(uf, lay, :n)
    S_c = field_view(uf, lay, :S)
    wR_c = field_view(uf, lay, :wR)
    wZ_c = field_view(uf, lay, :wZ)

    r = Vector{T}(undef, n_tot)
    residual!(r, model, u)
    rf = view(r, 1:nf)
    rn = field_view(rf, lay, :n)
    rS = field_view(rf, lay, :S)
    rwR = field_view(rf, lay, :wR)
    rwZ = field_view(rf, lay, :wZ)

    # T-parity check on dynamical components when ideal
    tp_ok = true
    tp_rel = zero(T)
    if model.dissipation === nothing
        u_rev = time_reversal(model, u)
        r_rev = Vector{T}(undef, n_tot)
        Tr = Vector{T}(undef, n_tot)
        residual!(r_rev, model, u_rev)
        time_reversal!(Tr, model, r)
        n_dyn = length(rn) + length(rS) + length(rwR) + length(rwZ)
        tp_abs = convert(T, LinearAlgebra.norm(view(Tr, 1:n_dyn) .+ view(r_rev, 1:n_dyn)))
        tp_scale = max(
            convert(T, LinearAlgebra.norm(view(r, 1:n_dyn))),
            convert(T, LinearAlgebra.norm(view(r_rev, 1:n_dyn))),
            one(T))
        tp_ok = _check_tol(tp_abs, tp_scale, atol, rtol)
        tp_rel = tp_abs / tp_scale
    end

    # Semi-discrete First Law, mass conservation, and Second Law (unpinned walls)
    e_ok = true
    e_rel = zero(T)
    m_ok = true
    m_rel = zero(T)
    s_ok = true
    s_rel = zero(T)

    if !_vel_pin_wall(model)
        _vel_compute_functional_derivs!(model, n_c, S_c, wR_c, wZ_c, w; need_B = true)
        term_w = convert(T, LinearAlgebra.dot(wR_c, rwR) + LinearAlgebra.dot(wZ_c, rwZ))
        term_n = convert(T, LinearAlgebra.dot(w.Hn_B_hat, rn))
        term_S = convert(T, LinearAlgebra.dot(w.T_hat, rS))
        e_rate = abs(term_w + term_n + term_S)
        e_scale = max(
            abs(term_w) + abs(term_n) + abs(term_S),
            convert(T, LinearAlgebra.norm(w.Hn_B_hat) * LinearAlgebra.norm(rn)),
            convert(T, LinearAlgebra.norm(w.T_hat) * LinearAlgebra.norm(rS)),
            one(T))
        e_ok = _check_tol(e_rate, e_scale, atol, rtol)
        e_rel = e_rate / e_scale

        m_rate = abs(convert(T, sum(rn)))
        m_scale = max(convert(T, LinearAlgebra.norm(rn)), one(T))
        m_ok = _check_tol(m_rate, m_scale, atol, rtol)
        m_rel = m_rate / m_scale

        s_val = convert(T, sum(rS))
        s_scale = max(convert(T, LinearAlgebra.norm(rS)), one(T))
        if model.dissipation === nothing
            s_ok = _check_tol(abs(s_val), s_scale, atol, rtol)
            s_rel = abs(s_val) / s_scale
        else
            s_viol = max(zero(T), -s_val)
            s_ok = _check_tol(s_viol, s_scale, atol, rtol)
            s_rel = s_viol / s_scale
        end
    end

    return tp_ok && e_ok && m_ok && s_ok,
    (; energy = e_rel, mass = m_rel, entropy = s_rel, t_parity = tp_rel)
end

# ---------------------------------------------------------------------------
# Single- and multi-blob initial condition constructors
# ---------------------------------------------------------------------------

function _project_vel_blobs!(
        n_c::AbstractMatrix{T},
        S_c::AbstractMatrix{T},
        model::MetriplecticMHDVelocity{T},
        parsed::Vector{NTuple{5, T}};
        fn::String = "blob_metriplectic_mhd",
        fallback_lumped::Bool = false
) where {T}
    fs_n = model.space.dynamical.n
    w = model.work
    R_q = model.R_q
    Z_q = model.Z_q
    W_V = model.W_V
    Q_R, Q_Z = length(R_q), length(Z_q)

    n_bg = model.n_bg
    T_bg = model.T_bg
    gamma = model.gamma

    n_load_q = Matrix{T}(undef, Q_R, Q_Z)
    S_load_q = Matrix{T}(undef, Q_R, Q_Z)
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
        s_val = _specific_entropy_from_nT(n_val, T_val, gamma)
        S_val = n_val * s_val
        if !(isfinite(S_val))
            throw(ArgumentError(
                "$fn: blob state overflows $T at (R, Z) = ($r, $z)"))
        end
        wv = W_V[i, j]
        n_load_q[i, j] = n_val * wv
        S_load_q[i, j] = S_val * wv
    end

    n_rhs = fs_n.X0 * n_load_q * fs_n.Y0T
    S_rhs = fs_n.X0 * S_load_q * fs_n.Y0T
    SimpleSplines.mass_solve!(n_c, model.M_V_free, n_rhs, w.work_free)
    SimpleSplines.mass_solve!(S_c, model.M_V_free, S_rhs, w.work_free)

    if fallback_lumped
        LinearAlgebra.mul!(w.tmp_qR_f, fs_n.X0T, n_c)
        LinearAlgebra.mul!(w.n1_q, w.tmp_qR_f, fs_n.Y0)
        if minimum(n_c) <= zero(T) || minimum(w.n1_q) <= zero(T)
            iota = model.iota_V_free
            @inbounds for idx in eachindex(n_c, S_c, n_rhs, S_rhs, iota)
                n_c[idx] = n_rhs[idx] / iota[idx]
                S_c[idx] = S_rhs[idx] / iota[idx]
            end
        end
    end
    return nothing
end

function _init_vel_w_from_phi0!(
        wR_c::AbstractMatrix{T},
        wZ_c::AbstractMatrix{T},
        model::MetriplecticMHDVelocity{T},
        phi0_T::T
) where {T}
    iszero(phi0_T) && return nothing
    fs_d = model.fs_dir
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
        phi_load_q[i, j] = (phi0_T * sR * sZ) * fs_d.W_weighted[i, j]
    end
    SimpleSplines.mass_solve!(
        w.tmp_d, model.M_dir_mu, fs_d.X0 * phi_load_q * fs_d.Y0T, w.work_dir)
    # w = curl(Phi) = dr.G * Phi = (Phi * Dy', -Dx * Phi)
    LinearAlgebra.mul!(wR_c, w.tmp_d, model.DyT)
    LinearAlgebra.mul!(wZ_c, model.Dx, w.tmp_d, -one(T), zero(T))
    return nothing
end

function blob_metriplectic_mhd(
        model::MetriplecticMHDVelocity{T};
        blobs = ((
            convert(T, 9.85), zero(T), convert(T, 0.08), one(T), convert(T, 20.0)),),
        phi0 = zero(T)
) where {T}
    parsed = _parse_mt_blobs(blobs, T; fn = "blob_metriplectic_mhd")
    if !(phi0 isa Real) || phi0 isa Bool || !isfinite(phi0)
        throw(ArgumentError(
            "blob_metriplectic_mhd: phi0 must be a finite Real (not Bool), got $(repr(phi0))"))
    end
    phi0_T = convert(T, phi0)
    isfinite(phi0_T) || throw(ArgumentError(
        "blob_metriplectic_mhd: phi0 must be a finite Real representable in $T, got $(repr(phi0))"))

    lay = model.layout
    nf = length(lay)
    u = zeros(T, state_length(model))::Vector{T}
    uf = view(u, 1:nf)
    n_c = field_view(uf, lay, :n)
    S_c = field_view(uf, lay, :S)
    wR_c = field_view(uf, lay, :wR)
    wZ_c = field_view(uf, lay, :wZ)

    _project_vel_blobs!(
        n_c, S_c, model, parsed; fn = "blob_metriplectic_mhd", fallback_lumped = true)
    if _vel_pin_wall_n(model)
        _mt_pin_boundary!(n_c, model.space.dynamical.n.lift)
    end
    if _vel_pin_wall_S(model)
        _mt_pin_boundary!(S_c, model.space.dynamical.S.lift)
    end
    _init_vel_w_from_phi0!(wR_c, wZ_c, model, phi0_T)
    project_constraints!(u, model)
    return u
end

function _sample_vel_multi_blobs(
        model::MetriplecticMHDVelocity{T}, n_blobs::Int, seed::Int
) where {T}
    rng = Random.MersenneTwister(seed)
    L_R = Float64(model.R_max - model.R_min)
    L_Z = Float64(model.Z_max - model.Z_min)
    L_scale = max(L_R, L_Z)
    w_lo = 0.05 * L_scale
    w_hi = 0.12 * L_scale
    R_min_f = Float64(model.R_min)
    Z_min_f = Float64(model.Z_min)
    sampled = Vector{NTuple{5, T}}(undef, n_blobs)
    for k in 1:n_blobs
        Rk = convert(T, R_min_f + (0.15 + 0.7 * rand(rng)) * L_R)
        Zk = convert(T, Z_min_f + (0.15 + 0.7 * rand(rng)) * L_Z)
        wk = convert(T, w_lo + (w_hi - w_lo) * rand(rng))
        Ank = convert(T, 0.8 + 2.5 * rand(rng))
        ATk = convert(T, 10.0 + 40.0 * rand(rng))
        sampled[k] = (Rk, Zk, wk, Ank, ATk)
    end
    return sampled
end

function multi_blob_metriplectic_mhd(
        model::MetriplecticMHDVelocity{T};
        n_blobs = 4,
        seed = 42,
        phi0 = zero(T),
        blobs = nothing
) where {T}
    if !(n_blobs isa Integer) || n_blobs isa Bool || n_blobs < 1 || n_blobs > 10
        throw(ArgumentError(
            "multi_blob_metriplectic_mhd: n_blobs must be an Integer in 1:10 (not Bool), got $(repr(n_blobs))"))
    end
    if !(seed isa Integer) || seed isa Bool || seed < 0 || seed > typemax(Int)
        throw(ArgumentError(
            "multi_blob_metriplectic_mhd: seed must be a non-negative Integer (not Bool), got $(repr(seed))"))
    end
    if !(phi0 isa Real) || phi0 isa Bool || !isfinite(phi0)
        throw(ArgumentError(
            "multi_blob_metriplectic_mhd: phi0 must be a finite Real (not Bool), got $(repr(phi0))"))
    end
    phi0_T = convert(T, phi0)
    isfinite(phi0_T) || throw(ArgumentError(
        "multi_blob_metriplectic_mhd: phi0 must be a finite Real representable in $T, got $(repr(phi0))"))

    parsed = if blobs === nothing
        _sample_vel_multi_blobs(model, Int(n_blobs), Int(seed))
    else
        p = _parse_mt_blobs(blobs, T; fn = "multi_blob_metriplectic_mhd")
        isempty(p) && throw(ArgumentError(
            "multi_blob_metriplectic_mhd: blobs must contain at least one blob"))
        p
    end

    lay = model.layout
    nf = length(lay)
    u = zeros(T, state_length(model))::Vector{T}
    uf = view(u, 1:nf)
    n_c = field_view(uf, lay, :n)
    S_c = field_view(uf, lay, :S)
    wR_c = field_view(uf, lay, :wR)
    wZ_c = field_view(uf, lay, :wZ)

    _project_vel_blobs!(
        n_c, S_c, model, parsed; fn = "multi_blob_metriplectic_mhd", fallback_lumped = true)
    if _vel_pin_wall_n(model)
        _mt_pin_boundary!(n_c, model.space.dynamical.n.lift)
    end
    if _vel_pin_wall_S(model)
        _mt_pin_boundary!(S_c, model.space.dynamical.S.lift)
    end
    _init_vel_w_from_phi0!(wR_c, wZ_c, model, phi0_T)
    project_constraints!(u, model)
    return u
end
