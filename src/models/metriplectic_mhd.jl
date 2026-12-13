# Ideal axisymmetric toroidal potential-form metriplectic reduced MHD model
# (MetriplecticMHDPotential) in entropy variables (m, stilde, varpi, phi), composable
# dissipation interfaces (AbstractMetriplecticDissipation, CompositeDissipation),
# Onsager-Casimir time-reversal parity, structural verification, and blob initial conditions.

# ---------------------------------------------------------------------------
# Composable metriplectic dissipation interface and dispatch hooks
# ---------------------------------------------------------------------------

"""
    AbstractMetriplecticDissipation <: AbstractDissipation

Abstract supertype for composable metriplectic dissipation operators attached to
[`MetriplecticMHDPotential`](@ref) and related metriplectic reduced MHD models.
"""
abstract type AbstractMetriplecticDissipation <: AbstractDissipation end

@inline _has_active_metriplectic_dissipation(::Nothing) = false
@inline _has_active_metriplectic_dissipation(::AbstractMetriplecticDissipation) = true
@inline _pins_wall_m(::Nothing) = false
@inline _pins_wall_m(::AbstractMetriplecticDissipation) = false
@inline _pins_wall_stilde(::Nothing) = false
@inline _pins_wall_stilde(::AbstractMetriplecticDissipation) = false

struct _RawCompositeOps end

"""
    CompositeDissipation(ops...)

Composable container combining zero or more [`AbstractMetriplecticDissipation`](@ref)
operators into a concretely typed tuple.

Flattens nested `CompositeDissipation` instances, drops `nothing` and inactive operators,
and rejects any element that is neither `nothing` nor an `AbstractMetriplecticDissipation`
with an `ArgumentError`.
"""
struct CompositeDissipation{OPS <: Tuple{Vararg{AbstractMetriplecticDissipation}}} <:
       AbstractMetriplecticDissipation
    operators::OPS
    function CompositeDissipation(
            ::_RawCompositeOps, ops::Tuple{Vararg{AbstractMetriplecticDissipation}})
        return new{typeof(ops)}(ops)
    end
end

function _collect_composite_ops!(acc::Vector{AbstractMetriplecticDissipation}, item)
    if item === nothing
        return acc
    elseif item isa CompositeDissipation
        for sub in item.operators
            _collect_composite_ops!(acc, sub)
        end
        return acc
    elseif item isa AbstractMetriplecticDissipation
        if _has_active_metriplectic_dissipation(item)
            push!(acc, item)
        end
        return acc
    else
        throw(ArgumentError(
            "CompositeDissipation: all elements must be nothing or AbstractMetriplecticDissipation, " *
            "got $(typeof(item))"))
    end
end

function CompositeDissipation(ops...)
    acc = AbstractMetriplecticDissipation[]
    for op in ops
        _collect_composite_ops!(acc, op)
    end
    return CompositeDissipation(_RawCompositeOps(), Tuple(acc))
end

@inline _has_active_metriplectic_dissipation(c::CompositeDissipation) = !isempty(c.operators)
@inline _pins_wall_m(c::CompositeDissipation) = any(_pins_wall_m, c.operators)
@inline _pins_wall_stilde(c::CompositeDissipation) = any(_pins_wall_stilde, c.operators)
Base.length(c::CompositeDissipation) = length(c.operators)
Base.isempty(c::CompositeDissipation) = isempty(c.operators)
Base.iterate(c::CompositeDissipation, state...) = iterate(c.operators, state...)
Base.getindex(c::CompositeDissipation, i::Integer) = c.operators[i]
Base.:(==)(a::CompositeDissipation, b::CompositeDissipation) = a.operators == b.operators
function Base.hash(c::CompositeDissipation, h::UInt)
    hash(c.operators, hash(:CompositeDissipation, h))
end

# Generic dissipation validation, workspace, and tendency hooks extended by concrete
# metriplectic dissipation operators.
function _adapt_metriplectic_dissipation(
        d::AbstractMetriplecticDissipation, ::Type{T}, pR::Int, pZ::Int
) where {T}
    return d
end

function _adapt_metriplectic_dissipation(
        c::CompositeDissipation, ::Type{T}, pR::Int, pZ::Int
) where {T}
    adapted = map(op -> _adapt_metriplectic_dissipation(op, T, pR, pZ), c.operators)
    return CompositeDissipation(adapted...)
end

function _validate_metriplectic_dissipation(
        dissipation, ::Type{T}, pR::Int, pZ::Int
) where {T}
    dissipation === nothing && return nothing
    if !(dissipation isa AbstractMetriplecticDissipation)
        throw(ArgumentError(
            "MetriplecticMHDPotential: dissipation must be nothing or an " *
            "AbstractMetriplecticDissipation, got $(typeof(dissipation))"))
    end
    adapted = _adapt_metriplectic_dissipation(dissipation, T, pR, pZ)
    return _has_active_metriplectic_dissipation(adapted) ? adapted : nothing
end

_build_metriplectic_workspace(::Nothing, model_data) = nothing
_build_metriplectic_workspace(::AbstractMetriplecticDissipation, model_data) = nothing
function _build_metriplectic_workspace(c::CompositeDissipation, model_data)
    return map(op -> _build_metriplectic_workspace(op, model_data), c.operators)
end

@inline function _add_metriplectic_residual!(
        r_m, r_stilde, r_varpi, model, ::Nothing, ::Nothing,
        m, stilde, varpi, phi, H_m_hat, T_hat, w, ::Type{R}
) where {R}
    return nothing
end

# The four tendency hooks below have no default for an active operator: an operator that
# lacks one of them for this model and workspace throws, rather than adding nothing.
@noinline function _throw_missing_metriplectic_hook(hook::Symbol, diss)
    throw(ArgumentError(
        "MetriplecticMHDPotential: the active dissipation $(typeof(diss)) defines no method " *
        "of $hook for this model and workspace"))
end

@inline function _add_metriplectic_residual!(
        r_m, r_stilde, r_varpi, model, diss::AbstractMetriplecticDissipation, diss_work,
        m, stilde, varpi, phi, H_m_hat, T_hat, w, ::Type{R}
) where {R}
    return _throw_missing_metriplectic_hook(:_add_metriplectic_residual!, diss)
end

@inline function _apply_composite_residual!(
        ::Tuple{}, ::Tuple{}, r_m, r_stilde, r_varpi, model,
        m, stilde, varpi, phi, H_m_hat, T_hat, w, ::Type{R}
) where {R}
    return nothing
end

@inline function _apply_composite_residual!(
        ops::Tuple, works::Tuple, r_m, r_stilde, r_varpi, model,
        m, stilde, varpi, phi, H_m_hat, T_hat, w, ::Type{R}
) where {R}
    _add_metriplectic_residual!(
        r_m, r_stilde, r_varpi, model, first(ops), first(works),
        m, stilde, varpi, phi, H_m_hat, T_hat, w, R)
    return _apply_composite_residual!(
        Base.tail(ops), Base.tail(works), r_m, r_stilde, r_varpi, model,
        m, stilde, varpi, phi, H_m_hat, T_hat, w, R)
end

@inline function _add_metriplectic_residual!(
        r_m, r_stilde, r_varpi, model, diss::CompositeDissipation, diss_work::Tuple,
        m, stilde, varpi, phi, H_m_hat, T_hat, w, ::Type{R}
) where {R}
    return _apply_composite_residual!(
        diss.operators, diss_work, r_m, r_stilde, r_varpi, model,
        m, stilde, varpi, phi, H_m_hat, T_hat, w, R)
end

@inline function _add_metriplectic_jvp!(
        Jv_m, Jv_stilde, Jv_varpi, model, ::Nothing, ::Nothing,
        m, stilde, varpi, phi, H_m_hat, T_hat,
        dm, dstilde, dvarpi, dphi, dH_m_hat, dT_hat, w, ::Type{R}
) where {R}
    return nothing
end

@inline function _add_metriplectic_jvp!(
        Jv_m, Jv_stilde, Jv_varpi, model, diss::AbstractMetriplecticDissipation, diss_work,
        m, stilde, varpi, phi, H_m_hat, T_hat,
        dm, dstilde, dvarpi, dphi, dH_m_hat, dT_hat, w, ::Type{R}
) where {R}
    return _throw_missing_metriplectic_hook(:_add_metriplectic_jvp!, diss)
end

@inline function _apply_composite_jvp!(
        ::Tuple{}, ::Tuple{}, Jv_m, Jv_stilde, Jv_varpi, model,
        m, stilde, varpi, phi, H_m_hat, T_hat,
        dm, dstilde, dvarpi, dphi, dH_m_hat, dT_hat, w, ::Type{R}
) where {R}
    return nothing
end

@inline function _apply_composite_jvp!(
        ops::Tuple, works::Tuple, Jv_m, Jv_stilde, Jv_varpi, model,
        m, stilde, varpi, phi, H_m_hat, T_hat,
        dm, dstilde, dvarpi, dphi, dH_m_hat, dT_hat, w, ::Type{R}
) where {R}
    _add_metriplectic_jvp!(
        Jv_m, Jv_stilde, Jv_varpi, model, first(ops), first(works),
        m, stilde, varpi, phi, H_m_hat, T_hat,
        dm, dstilde, dvarpi, dphi, dH_m_hat, dT_hat, w, R)
    return _apply_composite_jvp!(
        Base.tail(ops), Base.tail(works), Jv_m, Jv_stilde, Jv_varpi, model,
        m, stilde, varpi, phi, H_m_hat, T_hat,
        dm, dstilde, dvarpi, dphi, dH_m_hat, dT_hat, w, R)
end

@inline function _add_metriplectic_jvp!(
        Jv_m, Jv_stilde, Jv_varpi, model, diss::CompositeDissipation, diss_work::Tuple,
        m, stilde, varpi, phi, H_m_hat, T_hat,
        dm, dstilde, dvarpi, dphi, dH_m_hat, dT_hat, w, ::Type{R}
) where {R}
    return _apply_composite_jvp!(
        diss.operators, diss_work, Jv_m, Jv_stilde, Jv_varpi, model,
        m, stilde, varpi, phi, H_m_hat, T_hat,
        dm, dstilde, dvarpi, dphi, dH_m_hat, dT_hat, w, R)
end

@inline function _add_metriplectic_dg_residual!(
        F_m, F_stilde, F_varpi, model, ::Nothing, ::Nothing,
        m_prev, st_prev, vp_prev, p_prev, m_next, st_next, vp_next, p_next,
        phi_mid_pad, H_m_bar_hat, T_bar_hat, dt_R, w, ::Type{R}
) where {R}
    return nothing
end

@inline function _add_metriplectic_dg_residual!(
        F_m, F_stilde, F_varpi, model, diss::AbstractMetriplecticDissipation, diss_work,
        m_prev, st_prev, vp_prev, p_prev, m_next, st_next, vp_next, p_next,
        phi_mid_pad, H_m_bar_hat, T_bar_hat, dt_R, w, ::Type{R}
) where {R}
    return _throw_missing_metriplectic_hook(:_add_metriplectic_dg_residual!, diss)
end

@inline function _apply_composite_dg_residual!(
        ::Tuple{}, ::Tuple{}, F_m, F_stilde, F_varpi, model,
        m_prev, st_prev, vp_prev, p_prev, m_next, st_next, vp_next, p_next,
        phi_mid_pad, H_m_bar_hat, T_bar_hat, dt_R, w, ::Type{R}
) where {R}
    return nothing
end

@inline function _apply_composite_dg_residual!(
        ops::Tuple, works::Tuple, F_m, F_stilde, F_varpi, model,
        m_prev, st_prev, vp_prev, p_prev, m_next, st_next, vp_next, p_next,
        phi_mid_pad, H_m_bar_hat, T_bar_hat, dt_R, w, ::Type{R}
) where {R}
    _add_metriplectic_dg_residual!(
        F_m, F_stilde, F_varpi, model, first(ops), first(works),
        m_prev, st_prev, vp_prev, p_prev, m_next, st_next, vp_next, p_next,
        phi_mid_pad, H_m_bar_hat, T_bar_hat, dt_R, w, R)
    return _apply_composite_dg_residual!(
        Base.tail(ops), Base.tail(works), F_m, F_stilde, F_varpi, model,
        m_prev, st_prev, vp_prev, p_prev, m_next, st_next, vp_next, p_next,
        phi_mid_pad, H_m_bar_hat, T_bar_hat, dt_R, w, R)
end

@inline function _add_metriplectic_dg_residual!(
        F_m, F_stilde, F_varpi, model, diss::CompositeDissipation, diss_work::Tuple,
        m_prev, st_prev, vp_prev, p_prev, m_next, st_next, vp_next, p_next,
        phi_mid_pad, H_m_bar_hat, T_bar_hat, dt_R, w, ::Type{R}
) where {R}
    return _apply_composite_dg_residual!(
        diss.operators, diss_work, F_m, F_stilde, F_varpi, model,
        m_prev, st_prev, vp_prev, p_prev, m_next, st_next, vp_next, p_next,
        phi_mid_pad, H_m_bar_hat, T_bar_hat, dt_R, w, R)
end

@inline function _add_metriplectic_dg_jvp!(
        Jv_m, Jv_stilde, Jv_varpi, model, ::Nothing, ::Nothing,
        m_prev, st_prev, vp_prev, p_prev, m_next, st_next, vp_next, p_next,
        phi_mid_pad, H_m_bar_hat, T_bar_hat,
        dm, dstilde, dvarpi, dphi, dH_m_bar_hat, dT_bar_hat, dt_R, w, ::Type{R}
) where {R}
    return nothing
end

@inline function _add_metriplectic_dg_jvp!(
        Jv_m, Jv_stilde, Jv_varpi, model, diss::AbstractMetriplecticDissipation, diss_work,
        m_prev, st_prev, vp_prev, p_prev, m_next, st_next, vp_next, p_next,
        phi_mid_pad, H_m_bar_hat, T_bar_hat,
        dm, dstilde, dvarpi, dphi, dH_m_bar_hat, dT_bar_hat, dt_R, w, ::Type{R}
) where {R}
    return _throw_missing_metriplectic_hook(:_add_metriplectic_dg_jvp!, diss)
end

@inline function _apply_composite_dg_jvp!(
        ::Tuple{}, ::Tuple{}, Jv_m, Jv_stilde, Jv_varpi, model,
        m_prev, st_prev, vp_prev, p_prev, m_next, st_next, vp_next, p_next,
        phi_mid_pad, H_m_bar_hat, T_bar_hat,
        dm, dstilde, dvarpi, dphi, dH_m_bar_hat, dT_bar_hat, dt_R, w, ::Type{R}
) where {R}
    return nothing
end

@inline function _apply_composite_dg_jvp!(
        ops::Tuple, works::Tuple, Jv_m, Jv_stilde, Jv_varpi, model,
        m_prev, st_prev, vp_prev, p_prev, m_next, st_next, vp_next, p_next,
        phi_mid_pad, H_m_bar_hat, T_bar_hat,
        dm, dstilde, dvarpi, dphi, dH_m_bar_hat, dT_bar_hat, dt_R, w, ::Type{R}
) where {R}
    _add_metriplectic_dg_jvp!(
        Jv_m, Jv_stilde, Jv_varpi, model, first(ops), first(works),
        m_prev, st_prev, vp_prev, p_prev, m_next, st_next, vp_next, p_next,
        phi_mid_pad, H_m_bar_hat, T_bar_hat,
        dm, dstilde, dvarpi, dphi, dH_m_bar_hat, dT_bar_hat, dt_R, w, R)
    return _apply_composite_dg_jvp!(
        Base.tail(ops), Base.tail(works), Jv_m, Jv_stilde, Jv_varpi, model,
        m_prev, st_prev, vp_prev, p_prev, m_next, st_next, vp_next, p_next,
        phi_mid_pad, H_m_bar_hat, T_bar_hat,
        dm, dstilde, dvarpi, dphi, dH_m_bar_hat, dT_bar_hat, dt_R, w, R)
end

@inline function _add_metriplectic_dg_jvp!(
        Jv_m, Jv_stilde, Jv_varpi, model, diss::CompositeDissipation, diss_work::Tuple,
        m_prev, st_prev, vp_prev, p_prev, m_next, st_next, vp_next, p_next,
        phi_mid_pad, H_m_bar_hat, T_bar_hat,
        dm, dstilde, dvarpi, dphi, dH_m_bar_hat, dT_bar_hat, dt_R, w, ::Type{R}
) where {R}
    return _apply_composite_dg_jvp!(
        diss.operators, diss_work, Jv_m, Jv_stilde, Jv_varpi, model,
        m_prev, st_prev, vp_prev, p_prev, m_next, st_next, vp_next, p_next,
        phi_mid_pad, H_m_bar_hat, T_bar_hat,
        dm, dstilde, dvarpi, dphi, dH_m_bar_hat, dT_bar_hat, dt_R, w, R)
end

# ---------------------------------------------------------------------------
# Preallocated workspaces for 0-byte hot paths and generic Dual/wider scratch
# ---------------------------------------------------------------------------

struct _MetriplecticMHDWorkspace{R, WF, WD}
    tmp_f::Matrix{R}
    tmp_f2::Matrix{R}
    tmp_d::Matrix{R}
    tmp_d2::Matrix{R}
    tmp_qR_f::Matrix{R}
    tmp_qR_d::Matrix{R}
    m_q::Matrix{R}
    m2_q::Matrix{R}
    dm_q::Matrix{R}
    st_q::Matrix{R}
    st2_q::Matrix{R}
    dst_q::Matrix{R}
    phi_R::Matrix{R}
    phi_Z::Matrix{R}
    phi2_R::Matrix{R}
    phi2_Z::Matrix{R}
    coeff_q::Matrix{R}
    q_buf1::Matrix{R}
    q_buf2::Matrix{R}
    q_buf3::Matrix{R}
    q_buf4::Matrix{R}
    load_hm::Matrix{R}
    load_T::Matrix{R}
    load_dhm::Matrix{R}
    load_dT::Matrix{R}
    H_m_hat::Matrix{R}
    T_hat::Matrix{R}
    dH_m_hat::Matrix{R}
    dT_hat::Matrix{R}
    phi_pad::Matrix{R}
    dphi_pad::Matrix{R}
    varpi_pad::Matrix{R}
    dvarpi_pad::Matrix{R}
    m_mid::Matrix{R}
    st_mid::Matrix{R}
    br_out::Matrix{R}
    br_acc::Matrix{R}
    work_free::WF
    work_dir::WD
end

function _MetriplecticMHDWorkspace(
        ::Type{R},
        nR_f::Int, nZ_f::Int,
        nR_d::Int, nZ_d::Int,
        Q_R::Int, Q_Z::Int,
        M_free_mu::SimpleSplines.KroneckerMass,
        M_dir_mu::SimpleSplines.KroneckerMass
) where {R}
    wf = SimpleSplines.mass_workspace(M_free_mu, R)
    wd = SimpleSplines.mass_workspace(M_dir_mu, R)
    return _MetriplecticMHDWorkspace{R, typeof(wf), typeof(wd)}(
        Matrix{R}(undef, nR_f, nZ_f),
        Matrix{R}(undef, nR_f, nZ_f),
        Matrix{R}(undef, nR_d, nZ_d),
        Matrix{R}(undef, nR_d, nZ_d),
        Matrix{R}(undef, Q_R, nZ_f),
        Matrix{R}(undef, Q_R, nZ_d),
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
        Matrix{R}(undef, nR_f, nZ_f),
        Matrix{R}(undef, nR_f, nZ_f),
        Matrix{R}(undef, nR_f, nZ_f),
        Matrix{R}(undef, nR_f, nZ_f),
        Matrix{R}(undef, nR_f, nZ_f),
        Matrix{R}(undef, nR_f, nZ_f),
        Matrix{R}(undef, nR_f, nZ_f),
        Matrix{R}(undef, nR_f, nZ_f),
        Matrix{R}(undef, nR_f, nZ_f),
        wf,
        wd
    )
end

struct _MetriplecticPCGWorkspace{T}
    poisson_solver::_DirichletPoisson2D{T}
    E_R::SparseArrays.SparseMatrixCSC{T, Int}
    E_Z_T::SparseArrays.SparseMatrixCSC{T, Int}
    inv_R2_nodes::Vector{T}
    tmp_nodes::Matrix{T}
    m_nodes::Matrix{T}
    D::Matrix{T}
    rhs::Matrix{T}
    r::Matrix{T}
    z::Matrix{T}
    p::Matrix{T}
    Ap::Matrix{T}
    tmp_ps::Matrix{T}
    phi_sol::Matrix{T}
end

function _build_mt_1d_collocation(
        b::SimpleSplines.AbstractBSplineBasis{T},
        pts::AbstractVector{T}
) where {T}
    n_pts = length(pts)
    n_bas = SimpleSplines.nbasis(b)
    I_idx = Int[]
    J_idx = Int[]
    V_val = T[]
    for (row, x) in enumerate(pts)
        first_i, vals = SimpleSplines.evaluate_all(b, x)
        for (k, v) in enumerate(vals)
            if !iszero(v)
                push!(I_idx, row)
                push!(J_idx, first_i + k - 1)
                push!(V_val, convert(T, v))
            end
        end
    end
    return SparseArrays.sparse(I_idx, J_idx, V_val, n_pts, n_bas)
end

function _build_metriplectic_pcg_workspace(
        b_free::SimpleSplines.TensorProductBasis{T, 2},
        b_dir::SimpleSplines.TensorProductBasis{T, 2}
) where {T}
    bR_f, bZ_f = SimpleSplines.bases(b_free)
    bR_d, bZ_d = SimpleSplines.bases(b_dir)
    nR_d, nZ_d = size(b_dir)
    _, nZ_f = size(b_free)

    R_nodes_d = collect(T, SimpleSplines.nodes(bR_d))
    Z_nodes_d = collect(T, SimpleSplines.nodes(bZ_d))
    E_R = _build_mt_1d_collocation(bR_f, R_nodes_d)
    E_Z = _build_mt_1d_collocation(bZ_f, Z_nodes_d)
    E_Z_T = SparseArrays.SparseMatrixCSC{T, Int}(transpose(E_Z))
    inv_R2_nodes = T[inv(r * r) for r in R_nodes_d]

    ps = _build_dirichlet_poisson_2d(b_dir)
    return _MetriplecticPCGWorkspace{T}(
        ps,
        E_R,
        E_Z_T,
        inv_R2_nodes,
        Matrix{T}(undef, nR_d, nZ_f),
        Matrix{T}(undef, nR_d, nZ_d),
        Matrix{T}(undef, nR_d, nZ_d),
        Matrix{T}(undef, nR_d, nZ_d),
        Matrix{T}(undef, nR_d, nZ_d),
        Matrix{T}(undef, nR_d, nZ_d),
        Matrix{T}(undef, nR_d, nZ_d),
        Matrix{T}(undef, nR_d, nZ_d),
        Matrix{T}(undef, nR_d, nZ_d),
        Matrix{T}(undef, nR_d, nZ_d)
    )
end

# Concrete, mesh-free, bracket-free, dissipation-free geometry bundle shared across
# UniformMesh/GradedMesh, :cyclic/:raw brackets, and all dissipation types.
struct _MetriplecticPotentialGeom{
    T,
    MF <: SimpleSplines.KroneckerMass{T, 2},
    MD <: SimpleSplines.KroneckerMass{T, 2}
}
    fs_m::_ScalarOps{T}
    fs_stilde::_ScalarOps{T}
    fs_dir::_ScalarOps{T}
    m_lift::Matrix{T}
    st_lift::Matrix{T}
    br_ops::_BracketOps{T}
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
    gamma::T
    n_bg::T
    T_bg::T
    R0::T
end

# ---------------------------------------------------------------------------
# MetriplecticMHDPotential struct and constructors
# ---------------------------------------------------------------------------

@doc raw"""
    MetriplecticMHDPotential(mR::SimpleSplines.Mesh{T},
                             mZ::SimpleSplines.Mesh{T},
                             p::Union{Integer, Tuple{Integer, Integer}};
                             gamma = convert(T, 5) / convert(T, 3),
                             n_bg = convert(T, 0.1),
                             T_bg = one(T),
                             nq = nothing,
                             bracket = :cyclic,
                             dissipation = nothing,
                             wall_bc = :isolated)
    MetriplecticMHDPotential(b_free::SimpleSplines.TensorProductBasis{T, 2};
                             gamma = convert(T, 5) / convert(T, 3),
                             n_bg = convert(T, 0.1),
                             T_bg = one(T),
                             nq = nothing,
                             bracket = :cyclic,
                             dissipation = nothing,
                             wall_bc = :isolated)

Thermodynamically consistent axisymmetric toroidal potential-form metriplectic reduced MHD
model in coupled flat state ``(m, \tilde{s}, \varpi, \Phi)`` on `Free()`/`Dirichlet()`
scalar B-spline spaces with geometric measure ``d\mu = dR\,dZ / R``.

Dynamical fields ``(m, \tilde{s})`` live on `Free()` ``V^0_{\mathrm{Free}}`` (storing
``L^2(\Omega, \mu)`` background projections ``m_{\mathrm{bg}}(R) = n_{\mathrm{bg}} R^2``
and ``\tilde{s}_{\mathrm{bg}}(R) = m_{\mathrm{bg}}(R)\,s(n_{\mathrm{bg}}, n_{\mathrm{bg}} T_{\mathrm{bg}})``
in `FieldSpace.lift`), vorticity ``\varpi = -R^2 A_n \Phi`` and algebraic streamfunction
``\Phi`` live on homogeneous `Dirichlet()` ``V^0_0`` with canonical elliptic constraint
``\mathbb{S}_m \hat{\Phi} = \mathbb{M}_{\mu,\mathrm{dir}} \hat{\varpi}``, and all weak
operators share one Gauss–Legendre quadrature grid so that both total mass
``M_h = \int m\,d\mu`` and physical entropy ``S_h = \int \tilde{s}\,d\mu`` are exact linear
functionals.

Defaults to isolated closed-system boundary conditions (`wall_bc = :isolated`, natural
no-flux on `Free()` ``V^0_{\mathrm{Free}}``); setting `wall_bc = :dirichlet` pins boundary
DOFs of ``m`` and/or ``\tilde{s}`` to their `FieldSpace.lift` background values whenever
the attached dissipation operator activates the corresponding diffusive or conductive
channel (`_pins_wall_m` / `_pins_wall_stilde`), while ideal dynamics keep active `Free()`
boundary DOFs and conserve energy, mass, entropy, and quadratic Casimirs in both modes.
Supports [`DiscreteGradient`](@ref) via exact two-point discrete-gradient hooks
(`dg_residual!`, `dg_jvp!`), [`ImplicitMidpoint`](@ref), Onsager–Casimir time-reversal
parity via [`time_reversal!`](@ref) and [`time_reversal`](@ref), and composable
[`AbstractMetriplecticDissipation`](@ref) / [`CompositeDissipation`](@ref) operators.
One model instance belongs to one task.
"""
struct MetriplecticMHDPotential{
    T,
    MFS <: MultiFieldSpace{T},
    BR <: AbstractBracket{T},
    MF <: SimpleSplines.KroneckerMass{T, 2},
    MD <: SimpleSplines.KroneckerMass{T, 2},
    WK <: _MetriplecticMHDWorkspace{T},
    DISS <: Union{Nothing, AbstractMetriplecticDissipation},
    DW
} <: AbstractFieldModel
    space::MFS
    layout::FieldLayout{4, 3, 1}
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
    geom::_MetriplecticPotentialGeom{T, MF, MD}
    work::WK
    pcg_work::_MetriplecticPCGWorkspace{T}
    dissipation::DISS
    diss_work::DW
end

function _validate_mt_degree(name::String, p)
    if p isa Integer
        if p isa Bool || p < 1 || p > typemax(Int)
            throw(ArgumentError(
                "$name: p must be a positive Integer or 2-tuple of positive Integers (not Bool), got $(repr(p))"))
        end
        pi = Int(p)
        return (pi, pi)
    elseif p isa Tuple && length(p) == 2
        pR, pZ = p
        if !(pR isa Integer) || pR isa Bool || pR < 1 || pR > typemax(Int) ||
           !(pZ isa Integer) || pZ isa Bool || pZ < 1 || pZ > typemax(Int)
            throw(ArgumentError(
                "$name: p must be a positive Integer or 2-tuple of positive Integers (not Bool), got $(repr(p))"))
        end
        return (Int(pR), Int(pZ))
    else
        throw(ArgumentError(
            "$name: p must be a positive Integer or 2-tuple of positive Integers (not Bool), got $(repr(p))"))
    end
end

function _validate_mt_nq(name::String, nq, pR::Int, pZ::Int)
    if nq === nothing
        return (
            max(pR, SimpleSplines.quadrature_order(pR)),
            max(pZ, SimpleSplines.quadrature_order(pZ))
        )
    elseif nq isa Integer
        if nq isa Bool || nq < 1 || nq > typemax(Int)
            throw(ArgumentError(
                "$name: nq must be nothing, a positive Integer, or a 2-tuple of positive Integers (not Bool), got $(repr(nq))"))
        end
        ni = Int(nq)
        return (ni, ni)
    elseif nq isa Tuple && length(nq) == 2
        nR, nZ = nq
        if !(nR isa Integer) || nR isa Bool || nR < 1 || nR > typemax(Int) ||
           !(nZ isa Integer) || nZ isa Bool || nZ < 1 || nZ > typemax(Int)
            throw(ArgumentError(
                "$name: nq must be nothing, a positive Integer, or a 2-tuple of positive Integers (not Bool), got $(repr(nq))"))
        end
        return (Int(nR), Int(nZ))
    else
        throw(ArgumentError(
            "$name: nq must be nothing, a positive Integer, or a 2-tuple of positive Integers (not Bool), got $(repr(nq))"))
    end
end

function _validate_mt_pos_real(
        model_name::String, arg_name::String, val, ::Type{T}
) where {T}
    if !(val isa Real) || val isa Bool || !isfinite(val) || val <= 0
        throw(ArgumentError(
            "$model_name: $arg_name must be a finite positive Real representable in $T (not Bool), got $(repr(val))"))
    end
    v = convert(T, val)
    if !isfinite(v) || v <= zero(T)
        throw(ArgumentError(
            "$model_name: $arg_name must be a finite positive Real representable in $T (not Bool), got $(repr(val))"))
    end
    return v
end

function _validate_mt_gamma(model_name::String, val, ::Type{T}) where {T}
    if !(val isa Real) || val isa Bool || !isfinite(val) || val <= 1
        throw(ArgumentError(
            "$model_name: gamma must be a finite Real > 1 representable in $T (not Bool), got $(repr(val))"))
    end
    g = convert(T, val)
    if !isfinite(g) || g <= one(T) || !isfinite(inv(g - one(T)))
        throw(ArgumentError(
            "$model_name: gamma must be a finite Real > 1 representable in $T (not Bool), got $(repr(val))"))
    end
    return g
end

function MetriplecticMHDPotential(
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
    model_name = "MetriplecticMHDPotential"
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
    if wall_bc !== :isolated && wall_bc !== :dirichlet
        throw(ArgumentError(
            "$model_name: wall_bc must be :isolated or :dirichlet, got $(repr(wall_bc))"))
    end
    diss = _validate_metriplectic_dissipation(dissipation, T, pR, pZ)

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
    fs_free_base = FieldSpace(b_free; nq = nq_tuple, dmax = 1, weight = weight_fn)
    dmax_dir = (min(pR, 2), min(pZ, 2))
    fs_dir = FieldSpace(b_dir; nq = nq_tuple, dmax = dmax_dir, weight = weight_fn)

    qR_f, qZ_f = SimpleSplines.quadratures(fs_free_base.quadrature)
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
    W_u = fs_free_base.W_unweighted
    W_w = fs_free_base.W_weighted

    inv_R2_q = T[inv(r * r) for r in R_q]
    exp_2m2g = convert(T, 2) - convert(T, 2) * gamma_T
    inv_gm1 = inv(gamma_T - one(T))
    V_q = T[(r^exp_2m2g) * inv_gm1 for r in R_q]

    # Background L2(Omega, mu) projections of m_bg(R) = n_bg * R^2 and stilde_bg(R) = m_bg * s_bg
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
        m_bg_mat, M_free_mu, fs_free_base.X0 * m_bg_q * fs_free_base.Y0T, wf_init)
    SimpleSplines.mass_solve!(
        st_bg_mat, M_free_mu, fs_free_base.X0 * st_bg_q * fs_free_base.Y0T, wf_init)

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

    mfs = MultiFieldSpace(
        (; m = fs_m, stilde = fs_stilde, varpi = fs_dir), (; phi = fs_dir))
    lay = FieldLayout(mfs)

    geom = _MetriplecticPotentialGeom{T, typeof(M_free_mu), typeof(M_dir_mu)}(
        _ScalarOps(fs_m), _ScalarOps(fs_stilde), _ScalarOps(fs_dir),
        fs_m.lift::Matrix{T}, fs_stilde.lift::Matrix{T}, br.ops,
        M_R_free_mu, M_Z_free_T, M_R_dir_mu, M_Z_dir_T,
        M_free_mu, M_dir_mu, iota_free_mu,
        R_q, Z_q, inv_R2_q, V_q, RW_u, half_R2_W_w, R2_W_w,
        gamma_T, n_bg_T, T_bg_T, R0
    )

    work = _MetriplecticMHDWorkspace(
        T, nR_f, nZ_f, nR_d, nZ_d, Q_R, Q_Z, M_free_mu, M_dir_mu)
    pcg_work = _build_metriplectic_pcg_workspace(b_free, b_dir)

    model_data = (;
        fs_m, fs_stilde, fs_dir, gamma = gamma_T, n_bg = n_bg_T, T_bg = T_bg_T,
        R_q, Z_q, inv_R2_q, V_q, RW_u, half_R2_W_w, R2_W_w,
        M_R_free_mu, M_Z_free_T, M_R_dir_mu, M_Z_dir_T, M_free_mu, M_dir_mu,
        wall_bc, R_min, R_max, Z_min, Z_max, R0
    )
    diss_work = _build_metriplectic_workspace(diss, model_data)

    return MetriplecticMHDPotential{
        T, typeof(mfs), typeof(br),
        typeof(M_free_mu), typeof(M_dir_mu),
        typeof(work),
        typeof(diss), typeof(diss_work)
    }(
        mfs, lay, br, wall_bc, gamma_T, n_bg_T, T_bg_T,
        R_min, R_max, Z_min, Z_max, R0,
        M_R_free_mu, M_Z_free_T, M_R_dir_mu, M_Z_dir_T,
        M_free_mu, M_dir_mu, iota_free_mu,
        R_q, Z_q, inv_R2_q, V_q, RW_u, half_R2_W_w, R2_W_w,
        geom, work, pcg_work, diss, diss_work
    )
end

function MetriplecticMHDPotential(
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
            "MetriplecticMHDPotential: b_free must have Free() boundary conditions on both axes, " *
            "got $(SimpleSplines.boundary(b_free))"))
    end
    mR = SimpleSplines.mesh(bR)
    mZ = SimpleSplines.mesh(bZ)
    p = SimpleSplines.degree(b_free)
    return MetriplecticMHDPotential(
        mR, mZ, p; gamma = gamma, n_bg = n_bg, T_bg = T_bg, nq = nq,
        bracket = bracket, dissipation = dissipation, wall_bc = wall_bc)
end

Base.eltype(::MetriplecticMHDPotential{T}) where {T} = T
Base.eltype(::Type{<:MetriplecticMHDPotential{T}}) where {T} = T
field_space(model::MetriplecticMHDPotential) = model.space
layout(model::MetriplecticMHDPotential) = model.layout
has_gauge(::MetriplecticMHDPotential) = false
@inline function _metriplectic_pin_wall_m(model::MetriplecticMHDPotential)
    return model.wall_bc === :dirichlet && _pins_wall_m(model.dissipation)
end
@inline function _metriplectic_pin_wall_stilde(model::MetriplecticMHDPotential)
    return model.wall_bc === :dirichlet && _pins_wall_stilde(model.dissipation)
end
@inline function _metriplectic_pin_wall(model::MetriplecticMHDPotential)
    return _metriplectic_pin_wall_m(model) || _metriplectic_pin_wall_stilde(model)
end

# ---------------------------------------------------------------------------
# Vector, aliasing, and lossless precision guards
# ---------------------------------------------------------------------------

@noinline function _throw_mt_offset(fn::String, arg::String)
    throw(ArgumentError("$fn: $arg must use 1-based indexing"))
end

@noinline function _throw_mt_length(fn::String, arg::String, got::Int, expected::Int)
    throw(DimensionMismatch("$fn: $arg has length $got, expected $expected"))
end

@noinline function _throw_mt_alias(fn::String, arg::String)
    throw(ArgumentError("$fn: output aliases input $arg"))
end

@noinline function _throw_mt_input_eltype(fn::String, arg::String, gotT::Type)
    throw(ArgumentError("$fn: $arg element type $gotT must be a concrete non-Bool Real"))
end

@noinline function _throw_mt_narrow(fn::String, outT::Type, reqT::Type)
    throw(ArgumentError(
        "$fn: output element type $outT cannot hold element type $reqT without narrowing"))
end

@noinline function _throw_mt_precision(fn::String, arg::String, gotT::Type, modelT::Type)
    throw(ArgumentError(
        "$fn: $arg element type $gotT cannot be represented at model precision $modelT without narrowing"))
end

@noinline function _throw_mt_state_eltype(fn::String, gotT::Type, modelT::Type)
    throw(ArgumentError(
        "$fn: state element type $gotT must match model element type $modelT"))
end

@inline function _mt_can_store_without_narrowing(::Type{O}, ::Type{V}) where {O, V}
    if !isconcretetype(O) || !(O <: Real) || O === Bool
        return false
    end
    if !isconcretetype(V) || !(V <: Real) || V === Bool
        return false
    end
    O === V && return true
    if O <: AbstractFloat && V <: Integer
        return _int_fits_float_type(V, O)
    end
    return promote_type(O, V) === O
end

@inline function _check_mt_vec(fn::String, arg::String, v::AbstractVector, n::Int)
    Base.has_offset_axes(v) && _throw_mt_offset(fn, arg)
    length(v) == n || _throw_mt_length(fn, arg, length(v), n)
    V = eltype(v)
    (!isconcretetype(V) || !(V <: Real) || V === Bool) &&
        _throw_mt_input_eltype(fn, arg, V)
    return nothing
end

@inline function _check_mt_out(
        fn::String, out_name::String, out::AbstractVector, n::Int, ::Type{T},
        ::Type{V1}, ::Type{V2} = V1, ::Type{V3} = V1, ::Type{V4} = V1
) where {T, V1, V2, V3, V4}
    Base.has_offset_axes(out) && _throw_mt_offset(fn, out_name)
    length(out) == n || _throw_mt_length(fn, out_name, length(out), n)
    O = eltype(out)
    _mt_can_store_without_narrowing(O, T) || _throw_mt_narrow(fn, O, T)
    _mt_can_store_without_narrowing(O, V1) || _throw_mt_narrow(fn, O, V1)
    _mt_can_store_without_narrowing(O, V2) || _throw_mt_narrow(fn, O, V2)
    _mt_can_store_without_narrowing(O, V3) || _throw_mt_narrow(fn, O, V3)
    _mt_can_store_without_narrowing(O, V4) || _throw_mt_narrow(fn, O, V4)
    return nothing
end

@inline function _mt_work_eltype(::Type{T}, ::Type{O}) where {T, O}
    return O === T ? T : float(promote_type(T, O))
end

@inline function _promote_mt_vec(v::AbstractVector, ::Type{R}) where {R}
    return eltype(v) === R ? v : collect(R, v)
end

@inline function _get_mt_scratch(model::MetriplecticMHDPotential{T}, ::Type{R}) where {T, R}
    if R === T
        return model.work
    else
        g = model.geom
        nR_f, nZ_f = g.fs_m.sz
        nR_d, nZ_d = g.fs_dir.sz
        Q_R, Q_Z = size(g.RW_u)
        return _MetriplecticMHDWorkspace(
            R, nR_f, nZ_f, nR_d, nZ_d, Q_R, Q_Z, g.M_free_mu, g.M_dir_mu)
    end
end

# ---------------------------------------------------------------------------
# Internal padding, boundary pinning, and shared-quadrature weak operators
# ---------------------------------------------------------------------------

@inline function _mt_zero_boundary!(A::AbstractMatrix)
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

@inline function _mt_pin_boundary!(A::AbstractMatrix, lift::Matrix)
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

@inline function _mt_set_boundary_residual!(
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

@inline function _mt_set_boundary_jvp!(Jv::AbstractMatrix, du::AbstractMatrix)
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

@inline function _mt_set_boundary_dg_residual!(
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

@inline function _mt_set_boundary_dg_jvp!(Jv::AbstractMatrix, du::AbstractMatrix, c)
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

@inline function _mt_pad_dirichlet!(out_free::Matrix{R}, in_dir::AbstractMatrix) where {R}
    nR_f, nZ_f = size(out_free)
    nR_d = nR_f - 2
    nZ_d = nZ_f - 2
    @inbounds for j in 1:nZ_f
        out_free[1, j] = zero(R)
        out_free[nR_f, j] = zero(R)
    end
    @inbounds for i in 2:(nR_f - 1)
        out_free[i, 1] = zero(R)
        out_free[i, nZ_f] = zero(R)
    end
    @inbounds for j in 1:nZ_d, i in 1:nR_d

        out_free[i + 1, j + 1] = convert(R, in_dir[i, j])
    end
    return out_free
end

@inline function _mt_pad_dirichlet_mid!(
        out_free::Matrix{R}, a_dir::AbstractMatrix, b_dir::AbstractMatrix
) where {R}
    nR_f, nZ_f = size(out_free)
    nR_d = nR_f - 2
    nZ_d = nZ_f - 2
    half = inv(convert(R, 2))
    @inbounds for j in 1:nZ_f
        out_free[1, j] = zero(R)
        out_free[nR_f, j] = zero(R)
    end
    @inbounds for i in 2:(nR_f - 1)
        out_free[i, 1] = zero(R)
        out_free[i, nZ_f] = zero(R)
    end
    @inbounds for j in 1:nZ_d, i in 1:nR_d

        out_free[i + 1, j + 1] = half * convert(R, a_dir[i, j]) +
                                 half * convert(R, b_dir[i, j])
    end
    return out_free
end

# Apply S_m * phi on shared quadrature: (S_m phi)_I = \int m R (\nabla psi_I . \nabla phi) dR dZ.
@inline function _mt_apply_S_m_precomputed_ops!(
        out::AbstractMatrix,
        fs_d::_ScalarOps{T},
        phi_mat::AbstractMatrix,
        w::_MetriplecticMHDWorkspace{R};
        add::Bool = false
) where {T, R}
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

@inline function _mt_apply_S_m_precomputed!(
        out::AbstractMatrix,
        g::_MetriplecticPotentialGeom{T},
        phi_mat::AbstractMatrix,
        w::_MetriplecticMHDWorkspace{R};
        add::Bool = false
) where {T, R}
    return _mt_apply_S_m_precomputed_ops!(out, g.fs_dir, phi_mat, w; add = add)
end

@inline function _mt_apply_S_m_precomputed!(
        out::AbstractMatrix,
        model::MetriplecticMHDPotential{T},
        phi_mat::AbstractMatrix,
        w::_MetriplecticMHDWorkspace{R};
        add::Bool = false
) where {T, R}
    return _mt_apply_S_m_precomputed_ops!(out, model.geom.fs_dir, phi_mat, w; add = add)
end

function _mt_apply_S_m!(
        out::AbstractMatrix,
        g::_MetriplecticPotentialGeom{T},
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
    return _mt_apply_S_m_precomputed_ops!(out, g.fs_dir, phi_mat, w; add = add)
end

@inline function _mt_apply_S_m!(
        out::AbstractMatrix,
        model::MetriplecticMHDPotential{T},
        m_mat::AbstractMatrix,
        phi_mat::AbstractMatrix,
        w::_MetriplecticMHDWorkspace{R};
        add::Bool = false
) where {T, R}
    return _mt_apply_S_m!(out, model.geom, m_mat, phi_mat, w; add = add)
end

@inline function _mt_mul_div(a::R, b::R, c::R) where {R <: Real}
    # Divide the smaller-magnitude factor first to compute (a * b) / c without
    # spurious intermediate overflow.
    return abs(a) <= abs(b) ? (a / c) * b : a * (b / c)
end

@inline function _mt_project_load_free!(
        dst::Matrix{R}, load_buf::Matrix{R}, q_buf::Matrix{R},
        fs_f::Union{FieldSpace, _ScalarOps}, M_free_mu::SimpleSplines.KroneckerMass,
        w::_MetriplecticMHDWorkspace{R}
) where {R}
    LinearAlgebra.mul!(w.tmp_qR_f, q_buf, fs_f.Y0T)
    LinearAlgebra.mul!(load_buf, fs_f.X0, w.tmp_qR_f)
    SimpleSplines.mass_solve!(dst, M_free_mu, load_buf, w.work_free)
    return dst
end

# Compute L2(Omega, mu)-projected H_m_hat = M_free_mu \ (load_mu(mu_ch) - load_mu(k))
# and T_hat = M_free_mu \ load_mu(T) in place. Returns NaN entries (never DomainError)
# if m_q <= 0 anywhere.
@noinline function _mt_compute_functional_derivs!(
        g::_MetriplecticPotentialGeom{T},
        m_mat::AbstractMatrix,
        st_mat::AbstractMatrix,
        phi_mat::AbstractMatrix,
        w::_MetriplecticMHDWorkspace{R}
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
            Tv = gm1 * convert(R, V_q[i]) * (mv^gm1) * exp(gm1 * s)
            much = iszero(Tv) ? zero(R) : (g_over_gm1 - s) * Tv
            w_ij = convert(R, W_w[i, j])
            q_hm[i, j] = w_ij * much - convert(R, half_R2_W_w[i, j]) * (pr * pr + pz * pz)
            q_T[i, j] = w_ij * Tv
        else
            q_hm[i, j] = nanR
            q_T[i, j] = nanR
        end
    end

    _mt_project_load_free!(w.H_m_hat, w.load_hm, q_hm, fs_f, g.M_free_mu, w)
    _mt_project_load_free!(w.T_hat, w.load_T, q_T, fs_f, g.M_free_mu, w)
    return nothing
end

@inline function _mt_compute_functional_derivs!(
        model::MetriplecticMHDPotential{T},
        m_mat::AbstractMatrix,
        st_mat::AbstractMatrix,
        phi_mat::AbstractMatrix,
        w::_MetriplecticMHDWorkspace{R}
) where {T, R}
    return _mt_compute_functional_derivs!(model.geom, m_mat, st_mat, phi_mat, w)
end

# Compute (H_m_hat, T_hat) and their directional variations (dH_m_hat, dT_hat) in place.
@noinline function _mt_compute_functional_derivs_and_jvp!(
        g::_MetriplecticPotentialGeom{T},
        m_mat::AbstractMatrix,
        st_mat::AbstractMatrix,
        phi_mat::AbstractMatrix,
        dm_mat::AbstractMatrix,
        dst_mat::AbstractMatrix,
        dphi_mat::AbstractMatrix,
        w::_MetriplecticMHDWorkspace{R}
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
            Tv = gm1 * convert(R, V_q[i]) * (mv^gm1) * exp(gm1 * s)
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

    _mt_project_load_free!(w.H_m_hat, w.load_hm, q_hm, fs_f, g.M_free_mu, w)
    _mt_project_load_free!(w.T_hat, w.load_T, q_T, fs_f, g.M_free_mu, w)
    _mt_project_load_free!(w.dH_m_hat, w.load_dhm, q_dhm, fs_f, g.M_free_mu, w)
    _mt_project_load_free!(w.dT_hat, w.load_dT, q_dT, fs_f, g.M_free_mu, w)
    return nothing
end

@inline function _mt_compute_functional_derivs_and_jvp!(
        model::MetriplecticMHDPotential{T},
        m_mat::AbstractMatrix,
        st_mat::AbstractMatrix,
        phi_mat::AbstractMatrix,
        dm_mat::AbstractMatrix,
        dst_mat::AbstractMatrix,
        dphi_mat::AbstractMatrix,
        w::_MetriplecticMHDWorkspace{R}
) where {T, R}
    return _mt_compute_functional_derivs_and_jvp!(
        model.geom, m_mat, st_mat, phi_mat, dm_mat, dst_mat, dphi_mat, w)
end

# Compute discrete-gradient projected (H_m_bar_hat, T_bar_hat) with polarized k_DG.
@noinline function _mt_compute_dg_functional_derivs!(
        g::_MetriplecticPotentialGeom{T},
        m_prev::AbstractMatrix, st_prev::AbstractMatrix, phi_prev::AbstractMatrix,
        m_next::AbstractMatrix, st_next::AbstractMatrix, phi_next::AbstractMatrix,
        w::_MetriplecticMHDWorkspace{R}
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

    _mt_project_load_free!(w.H_m_hat, w.load_hm, q_hm, fs_f, g.M_free_mu, w)
    _mt_project_load_free!(w.T_hat, w.load_T, q_T, fs_f, g.M_free_mu, w)
    return nothing
end

@inline function _mt_compute_dg_functional_derivs!(
        model::MetriplecticMHDPotential{T},
        m_prev::AbstractMatrix, st_prev::AbstractMatrix, phi_prev::AbstractMatrix,
        m_next::AbstractMatrix, st_next::AbstractMatrix, phi_next::AbstractMatrix,
        w::_MetriplecticMHDWorkspace{R}
) where {T, R}
    return _mt_compute_dg_functional_derivs!(
        model.geom, m_prev, st_prev, phi_prev, m_next, st_next, phi_next, w)
end

# Compute discrete-gradient projected (H_m_bar_hat, T_bar_hat) and their directional
# variations wrt (m_next, st_next, phi_next) along (dm, dst, dphi).
@noinline function _mt_compute_dg_functional_derivs_and_jvp!(
        g::_MetriplecticPotentialGeom{T},
        m_prev::AbstractMatrix, st_prev::AbstractMatrix, phi_prev::AbstractMatrix,
        m_next::AbstractMatrix, st_next::AbstractMatrix, phi_next::AbstractMatrix,
        dm_mat::AbstractMatrix, dst_mat::AbstractMatrix, dphi_mat::AbstractMatrix,
        w::_MetriplecticMHDWorkspace{R}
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

    # First evaluate grad(phi_prev) and grad(phi_next) to form k_DG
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

    # Reuse phi2_R / phi2_Z for grad(dphi) to subtract delta k_DG = 0.5 * R^2 * (grad phi_prev . grad dphi)
    LinearAlgebra.mul!(w.tmp_qR_d, fs_d.X1T, dphi_mat)
    LinearAlgebra.mul!(w.phi2_R, w.tmp_qR_d, fs_d.Y0)
    LinearAlgebra.mul!(w.tmp_qR_d, fs_d.X0T, dphi_mat)
    LinearAlgebra.mul!(w.phi2_Z, w.tmp_qR_d, fs_d.Y1)
    @inbounds for j in 1:Q_Z, i in 1:Q_R

        q_dhm[i, j] -= convert(R, half_R2_W_w[i, j]) *
                       (p1_R[i, j] * p2_R[i, j] + p1_Z[i, j] * p2_Z[i, j])
    end

    _mt_project_load_free!(w.H_m_hat, w.load_hm, q_hm, fs_f, g.M_free_mu, w)
    _mt_project_load_free!(w.T_hat, w.load_T, q_T, fs_f, g.M_free_mu, w)
    _mt_project_load_free!(w.dH_m_hat, w.load_dhm, q_dhm, fs_f, g.M_free_mu, w)
    _mt_project_load_free!(w.dT_hat, w.load_dT, q_dT, fs_f, g.M_free_mu, w)
    return nothing
end

@inline function _mt_compute_dg_functional_derivs_and_jvp!(
        model::MetriplecticMHDPotential{T},
        m_prev::AbstractMatrix, st_prev::AbstractMatrix, phi_prev::AbstractMatrix,
        m_next::AbstractMatrix, st_next::AbstractMatrix, phi_next::AbstractMatrix,
        dm_mat::AbstractMatrix, dst_mat::AbstractMatrix, dphi_mat::AbstractMatrix,
        w::_MetriplecticMHDWorkspace{R}
) where {T, R}
    return _mt_compute_dg_functional_derivs_and_jvp!(
        model.geom, m_prev, st_prev, phi_prev, m_next, st_next, phi_next,
        dm_mat, dst_mat, dphi_mat, w)
end

# ---------------------------------------------------------------------------
# AbstractFieldModel core: mass_apply!, residual!, jvp!, dg_residual!, dg_jvp!,
# time_reversal!, project_constraints!, invariants
# ---------------------------------------------------------------------------

@noinline function _mt_pot_mass_apply!(
        out::AbstractVector,
        g::_MetriplecticPotentialGeom{T},
        lay::FieldLayout{4, 3, 1},
        u_w::AbstractVector,
        w::_MetriplecticMHDWorkspace{R},
        pin_m::Bool,
        pin_st::Bool
) where {T, R}
    m_in = field_view(u_w, lay, :m)
    st_in = field_view(u_w, lay, :stilde)
    vp_in = field_view(u_w, lay, :varpi)

    m_out = field_view(out, lay, :m)
    st_out = field_view(out, lay, :stilde)
    vp_out = field_view(out, lay, :varpi)
    p_out = field_view(out, lay, :phi)

    _apply_mass!(m_out, w.tmp_f, g.M_R_free_mu, g.M_Z_free_T, m_in)
    _apply_mass!(st_out, w.tmp_f, g.M_R_free_mu, g.M_Z_free_T, st_in)
    pin_m && _mt_zero_boundary!(m_out)
    pin_st && _mt_zero_boundary!(st_out)
    _apply_mass!(vp_out, w.tmp_d, g.M_R_dir_mu, g.M_Z_dir_T, vp_in)
    fill!(p_out, zero(eltype(out)))
    return out
end

@noinline function mass_apply!(
        out::AbstractVector, model::MetriplecticMHDPotential{T}, u::AbstractVector
) where {T}
    n = state_length(model)
    _check_mt_vec("mass_apply!", "u", u, n)
    _check_mt_out("mass_apply!", "out", out, n, T, eltype(u))
    _arrays_alias(out, u) && _throw_mt_alias("mass_apply!", "u")

    R = _mt_work_eltype(T, eltype(out))
    w = _get_mt_scratch(model, R)
    u_w = _promote_mt_vec(u, R)
    return _mt_pot_mass_apply!(
        out, model.geom, model.layout, u_w, w,
        _metriplectic_pin_wall_m(model), _metriplectic_pin_wall_stilde(model))
end

@noinline function _mt_pot_rev_residual!(
        r::AbstractVector,
        g::_MetriplecticPotentialGeom{T},
        lay::FieldLayout{4, 3, 1},
        u_w::AbstractVector,
        w::_MetriplecticMHDWorkspace{R}
) where {T, R}
    bo = g.br_ops

    m = field_view(u_w, lay, :m)
    stilde = field_view(u_w, lay, :stilde)
    varpi = field_view(u_w, lay, :varpi)
    phi = field_view(u_w, lay, :phi)

    r_m = field_view(r, lay, :m)
    r_stilde = field_view(r, lay, :stilde)
    r_varpi = field_view(r, lay, :varpi)
    r_phi = field_view(r, lay, :phi)

    _mt_pad_dirichlet!(w.phi_pad, phi)
    _mt_pad_dirichlet!(w.varpi_pad, varpi)
    _mt_compute_functional_derivs!(g, m, stilde, phi, w)

    # r_m = -T_bar(m, phi_pad)
    _bracket_ops!(w.br_out, bo, m, w.phi_pad)
    @inbounds for idx in eachindex(r_m, w.br_out)
        r_m[idx] = -w.br_out[idx]
    end

    # r_stilde = -T_bar(stilde, phi_pad)
    _bracket_ops!(w.br_out, bo, stilde, w.phi_pad)
    @inbounds for idx in eachindex(r_stilde, w.br_out)
        r_stilde[idx] = -w.br_out[idx]
    end

    # r_varpi = -R_dir' * (T_bar(varpi_pad, phi_pad) + T_bar(m, H_m_hat) + T_bar(stilde, T_hat))
    _bracket_ops!(w.br_acc, bo, w.varpi_pad, w.phi_pad)
    _bracket_ops!(w.br_out, bo, m, w.H_m_hat)
    @inbounds for idx in eachindex(w.br_acc, w.br_out)
        w.br_acc[idx] += w.br_out[idx]
    end
    _bracket_ops!(w.br_out, bo, stilde, w.T_hat)
    @inbounds for idx in eachindex(w.br_acc, w.br_out)
        w.br_acc[idx] += w.br_out[idx]
    end
    nR_d, nZ_d = size(r_varpi)
    @inbounds for j in 1:nZ_d, i in 1:nR_d

        r_varpi[i, j] = -w.br_acc[i + 1, j + 1]
    end

    # r_phi = S_m * phi - M_dir_mu * varpi
    _mt_apply_S_m!(r_phi, g, m, phi, w; add = false)
    _apply_mass!(w.tmp_d, w.tmp_d2, g.M_R_dir_mu, g.M_Z_dir_T, varpi)
    @inbounds for idx in eachindex(r_phi, w.tmp_d)
        r_phi[idx] -= w.tmp_d[idx]
    end
    return nothing
end

@noinline function residual!(
        r::AbstractVector, model::MetriplecticMHDPotential{T}, u::AbstractVector
) where {T}
    n = state_length(model)
    _check_mt_vec("residual!", "u", u, n)
    _check_mt_out("residual!", "r", r, n, T, eltype(u))
    _arrays_alias(r, u) && _throw_mt_alias("residual!", "u")

    R = _mt_work_eltype(T, eltype(r))
    w = _get_mt_scratch(model, R)
    u_w = _promote_mt_vec(u, R)
    lay = model.layout
    g = model.geom

    _mt_pot_rev_residual!(r, g, lay, u_w, w)

    if model.dissipation !== nothing
        m = field_view(u_w, lay, :m)
        stilde = field_view(u_w, lay, :stilde)
        varpi = field_view(u_w, lay, :varpi)
        phi = field_view(u_w, lay, :phi)
        r_m = field_view(r, lay, :m)
        r_stilde = field_view(r, lay, :stilde)
        r_varpi = field_view(r, lay, :varpi)
        _add_metriplectic_residual!(
            r_m, r_stilde, r_varpi, model, model.dissipation, model.diss_work,
            m, stilde, varpi, phi, w.H_m_hat, w.T_hat, w, R)
    end

    if _metriplectic_pin_wall_m(model)
        _mt_set_boundary_residual!(
            field_view(r, lay, :m), field_view(u_w, lay, :m), g.m_lift)
    end
    if _metriplectic_pin_wall_stilde(model)
        _mt_set_boundary_residual!(
            field_view(r, lay, :stilde), field_view(u_w, lay, :stilde), g.st_lift)
    end

    return r
end

@noinline function _mt_pot_rev_jvp!(
        Jv::AbstractVector,
        g::_MetriplecticPotentialGeom{T},
        lay::FieldLayout{4, 3, 1},
        u_w::AbstractVector,
        v_w::AbstractVector,
        w::_MetriplecticMHDWorkspace{R}
) where {T, R}
    bo = g.br_ops

    m = field_view(u_w, lay, :m)
    stilde = field_view(u_w, lay, :stilde)
    varpi = field_view(u_w, lay, :varpi)
    phi = field_view(u_w, lay, :phi)

    dm = field_view(v_w, lay, :m)
    dstilde = field_view(v_w, lay, :stilde)
    dvarpi = field_view(v_w, lay, :varpi)
    dphi = field_view(v_w, lay, :phi)

    Jv_m = field_view(Jv, lay, :m)
    Jv_stilde = field_view(Jv, lay, :stilde)
    Jv_varpi = field_view(Jv, lay, :varpi)
    Jv_phi = field_view(Jv, lay, :phi)

    _mt_pad_dirichlet!(w.phi_pad, phi)
    _mt_pad_dirichlet!(w.dphi_pad, dphi)
    _mt_pad_dirichlet!(w.varpi_pad, varpi)
    _mt_pad_dirichlet!(w.dvarpi_pad, dvarpi)
    _mt_compute_functional_derivs_and_jvp!(g, m, stilde, phi, dm, dstilde, dphi, w)

    # Jv_m = -bracket_jvp(m, phi_pad, dm, dphi_pad)
    _bracket_jvp_ops!(w.br_out, bo, m, w.phi_pad, dm, w.dphi_pad)
    @inbounds for idx in eachindex(Jv_m, w.br_out)
        Jv_m[idx] = -w.br_out[idx]
    end

    # Jv_stilde = -bracket_jvp(stilde, phi_pad, dstilde, dphi_pad)
    _bracket_jvp_ops!(w.br_out, bo, stilde, w.phi_pad, dstilde, w.dphi_pad)
    @inbounds for idx in eachindex(Jv_stilde, w.br_out)
        Jv_stilde[idx] = -w.br_out[idx]
    end

    # Jv_varpi = -R_dir' * (bracket_jvp(vp, phi) + bracket_jvp(m, H_m_hat) + bracket_jvp(stilde, T_hat))
    _bracket_jvp_ops!(w.br_acc, bo, w.varpi_pad, w.phi_pad, w.dvarpi_pad, w.dphi_pad)
    _bracket_jvp_ops!(w.br_out, bo, m, w.H_m_hat, dm, w.dH_m_hat)
    @inbounds for idx in eachindex(w.br_acc, w.br_out)
        w.br_acc[idx] += w.br_out[idx]
    end
    _bracket_jvp_ops!(w.br_out, bo, stilde, w.T_hat, dstilde, w.dT_hat)
    @inbounds for idx in eachindex(w.br_acc, w.br_out)
        w.br_acc[idx] += w.br_out[idx]
    end
    nR_d, nZ_d = size(Jv_varpi)
    @inbounds for j in 1:nZ_d, i in 1:nR_d

        Jv_varpi[i, j] = -w.br_acc[i + 1, j + 1]
    end

    # Jv_phi = S_dm * phi + S_m * dphi - M_dir_mu * dvarpi
    _mt_apply_S_m!(Jv_phi, g, dm, phi, w; add = false)
    _mt_apply_S_m!(Jv_phi, g, m, dphi, w; add = true)
    _apply_mass!(w.tmp_d, w.tmp_d2, g.M_R_dir_mu, g.M_Z_dir_T, dvarpi)
    @inbounds for idx in eachindex(Jv_phi, w.tmp_d)
        Jv_phi[idx] -= w.tmp_d[idx]
    end
    return nothing
end

@noinline function jvp!(
        Jv::AbstractVector,
        model::MetriplecticMHDPotential{T},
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
    g = model.geom

    _mt_pot_rev_jvp!(Jv, g, lay, u_w, v_w, w)

    if model.dissipation !== nothing
        m = field_view(u_w, lay, :m)
        stilde = field_view(u_w, lay, :stilde)
        varpi = field_view(u_w, lay, :varpi)
        phi = field_view(u_w, lay, :phi)
        dm = field_view(v_w, lay, :m)
        dstilde = field_view(v_w, lay, :stilde)
        dvarpi = field_view(v_w, lay, :varpi)
        dphi = field_view(v_w, lay, :phi)
        Jv_m = field_view(Jv, lay, :m)
        Jv_stilde = field_view(Jv, lay, :stilde)
        Jv_varpi = field_view(Jv, lay, :varpi)
        _add_metriplectic_jvp!(
            Jv_m, Jv_stilde, Jv_varpi, model, model.dissipation, model.diss_work,
            m, stilde, varpi, phi, w.H_m_hat, w.T_hat,
            dm, dstilde, dvarpi, dphi, w.dH_m_hat, w.dT_hat, w, R)
    end

    if _metriplectic_pin_wall_m(model)
        _mt_set_boundary_jvp!(field_view(Jv, lay, :m), field_view(v_w, lay, :m))
    end
    if _metriplectic_pin_wall_stilde(model)
        _mt_set_boundary_jvp!(field_view(Jv, lay, :stilde), field_view(v_w, lay, :stilde))
    end

    return Jv
end

@noinline function _mt_pot_rev_dg_residual!(
        F::AbstractVector,
        g::_MetriplecticPotentialGeom{T},
        lay::FieldLayout{4, 3, 1},
        up_w::AbstractVector,
        un_w::AbstractVector,
        w::_MetriplecticMHDWorkspace{R},
        dt_R::R
) where {T, R}
    bo = g.br_ops
    half = inv(convert(R, 2))
    c = half * dt_R

    m_prev = field_view(up_w, lay, :m)
    st_prev = field_view(up_w, lay, :stilde)
    vp_prev = field_view(up_w, lay, :varpi)
    p_prev = field_view(up_w, lay, :phi)

    m_next = field_view(un_w, lay, :m)
    st_next = field_view(un_w, lay, :stilde)
    vp_next = field_view(un_w, lay, :varpi)
    p_next = field_view(un_w, lay, :phi)

    F_m = field_view(F, lay, :m)
    F_st = field_view(F, lay, :stilde)
    F_vp = field_view(F, lay, :varpi)
    F_p = field_view(F, lay, :phi)

    @inbounds for idx in eachindex(w.m_mid, m_prev, m_next)
        w.m_mid[idx] = half * m_prev[idx] + half * m_next[idx]
        w.tmp_f[idx] = m_next[idx] - m_prev[idx]
    end
    _mt_pad_dirichlet_mid!(w.phi_pad, p_prev, p_next)
    _mt_pad_dirichlet_mid!(w.varpi_pad, vp_prev, vp_next)

    # F_m = M_free_mu * (m_next - m_prev) + dt * T_bar(m_mid, phi_mid_pad)
    _apply_mass!(F_m, w.tmp_f2, g.M_R_free_mu, g.M_Z_free_T, w.tmp_f)
    _bracket_ops!(w.br_out, bo, w.m_mid, w.phi_pad)
    @inbounds for idx in eachindex(F_m, w.br_out)
        F_m[idx] += dt_R * w.br_out[idx]
    end

    # F_stilde = M_free_mu * (st_next - st_prev) + dt * T_bar(st_mid, phi_mid_pad)
    @inbounds for idx in eachindex(w.st_mid, st_prev, st_next)
        w.st_mid[idx] = half * st_prev[idx] + half * st_next[idx]
        w.tmp_f[idx] = st_next[idx] - st_prev[idx]
    end
    _apply_mass!(F_st, w.tmp_f2, g.M_R_free_mu, g.M_Z_free_T, w.tmp_f)
    _bracket_ops!(w.br_out, bo, w.st_mid, w.phi_pad)
    @inbounds for idx in eachindex(F_st, w.br_out)
        F_st[idx] += dt_R * w.br_out[idx]
    end

    # F_varpi = M_dir_mu * (vp_next - vp_prev)
    #           + dt * R_dir' * (T_bar(vp_mid_pad, phi_mid_pad) + T_bar(m_mid, H_m_bar_hat) + T_bar(st_mid, T_bar_hat))
    _mt_compute_dg_functional_derivs!(
        g, m_prev, st_prev, p_prev, m_next, st_next, p_next, w)
    _bracket_ops!(w.br_acc, bo, w.varpi_pad, w.phi_pad)
    _bracket_ops!(w.br_out, bo, w.m_mid, w.H_m_hat)
    @inbounds for idx in eachindex(w.br_acc, w.br_out)
        w.br_acc[idx] += w.br_out[idx]
    end
    _bracket_ops!(w.br_out, bo, w.st_mid, w.T_hat)
    @inbounds for idx in eachindex(w.br_acc, w.br_out)
        w.br_acc[idx] += w.br_out[idx]
    end

    @inbounds for idx in eachindex(w.tmp_d, vp_prev, vp_next)
        w.tmp_d[idx] = vp_next[idx] - vp_prev[idx]
    end
    _apply_mass!(F_vp, w.tmp_d2, g.M_R_dir_mu, g.M_Z_dir_T, w.tmp_d)
    nR_d, nZ_d = size(F_vp)
    @inbounds for j in 1:nZ_d, i in 1:nR_d

        F_vp[i, j] += dt_R * w.br_acc[i + 1, j + 1]
    end

    # F_phi = -(dt / 2) * (S_{m_next} * phi_next - M_dir_mu * varpi_next)
    _mt_apply_S_m!(F_p, g, m_next, p_next, w; add = false)
    _apply_mass!(w.tmp_d, w.tmp_d2, g.M_R_dir_mu, g.M_Z_dir_T, vp_next)
    @inbounds for idx in eachindex(F_p, w.tmp_d)
        F_p[idx] = -c * (F_p[idx] - w.tmp_d[idx])
    end
    return nothing
end

@noinline function dg_residual!(
        F::AbstractVector,
        model::MetriplecticMHDPotential{T},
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
    g = model.geom
    dt_R = convert(R, dt)
    c = inv(convert(R, 2)) * dt_R

    _mt_pot_rev_dg_residual!(F, g, lay, up_w, un_w, w, dt_R)

    if model.dissipation !== nothing
        m_prev = field_view(up_w, lay, :m)
        st_prev = field_view(up_w, lay, :stilde)
        vp_prev = field_view(up_w, lay, :varpi)
        p_prev = field_view(up_w, lay, :phi)
        m_next = field_view(un_w, lay, :m)
        st_next = field_view(un_w, lay, :stilde)
        vp_next = field_view(un_w, lay, :varpi)
        p_next = field_view(un_w, lay, :phi)
        F_m = field_view(F, lay, :m)
        F_st = field_view(F, lay, :stilde)
        F_vp = field_view(F, lay, :varpi)
        _add_metriplectic_dg_residual!(
            F_m, F_st, F_vp, model, model.dissipation, model.diss_work,
            m_prev, st_prev, vp_prev, p_prev, m_next, st_next, vp_next, p_next,
            w.phi_pad, w.H_m_hat, w.T_hat, dt_R, w, R)
    end

    if _metriplectic_pin_wall_m(model)
        _mt_set_boundary_dg_residual!(
            field_view(F, lay, :m), field_view(un_w, lay, :m), g.m_lift, c)
    end
    if _metriplectic_pin_wall_stilde(model)
        _mt_set_boundary_dg_residual!(
            field_view(F, lay, :stilde), field_view(un_w, lay, :stilde), g.st_lift, c)
    end

    return F
end

@noinline function _mt_pot_rev_dg_jvp!(
        Jv::AbstractVector,
        g::_MetriplecticPotentialGeom{T},
        lay::FieldLayout{4, 3, 1},
        up_w::AbstractVector,
        un_w::AbstractVector,
        v_w::AbstractVector,
        w::_MetriplecticMHDWorkspace{R},
        dt_R::R
) where {T, R}
    bo = g.br_ops
    half = inv(convert(R, 2))
    two = convert(R, 2)
    c = half * dt_R

    m_prev = field_view(up_w, lay, :m)
    st_prev = field_view(up_w, lay, :stilde)
    vp_prev = field_view(up_w, lay, :varpi)
    p_prev = field_view(up_w, lay, :phi)

    m_next = field_view(un_w, lay, :m)
    st_next = field_view(un_w, lay, :stilde)
    vp_next = field_view(un_w, lay, :varpi)
    p_next = field_view(un_w, lay, :phi)

    dm = field_view(v_w, lay, :m)
    dst = field_view(v_w, lay, :stilde)
    dvp = field_view(v_w, lay, :varpi)
    dp = field_view(v_w, lay, :phi)

    Jv_m = field_view(Jv, lay, :m)
    Jv_st = field_view(Jv, lay, :stilde)
    Jv_vp = field_view(Jv, lay, :varpi)
    Jv_p = field_view(Jv, lay, :phi)

    @inbounds for idx in eachindex(w.m_mid, m_prev, m_next)
        w.m_mid[idx] = half * m_prev[idx] + half * m_next[idx]
    end
    @inbounds for idx in eachindex(w.st_mid, st_prev, st_next)
        w.st_mid[idx] = half * st_prev[idx] + half * st_next[idx]
    end
    _mt_pad_dirichlet_mid!(w.phi_pad, p_prev, p_next)
    _mt_pad_dirichlet_mid!(w.varpi_pad, vp_prev, vp_next)
    _mt_pad_dirichlet!(w.dphi_pad, dp)
    _mt_pad_dirichlet!(w.dvarpi_pad, dvp)

    # Jv_m = M_free_mu * dm + (dt / 2) * bracket_jvp(m_mid, phi_mid_pad, dm, dphi_pad)
    _apply_mass!(Jv_m, w.tmp_f, g.M_R_free_mu, g.M_Z_free_T, dm)
    _bracket_jvp_ops!(w.br_out, bo, w.m_mid, w.phi_pad, dm, w.dphi_pad)
    @inbounds for idx in eachindex(Jv_m, w.br_out)
        Jv_m[idx] += c * w.br_out[idx]
    end

    # Jv_stilde = M_free_mu * dst + (dt / 2) * bracket_jvp(st_mid, phi_mid_pad, dst, dphi_pad)
    _apply_mass!(Jv_st, w.tmp_f, g.M_R_free_mu, g.M_Z_free_T, dst)
    _bracket_jvp_ops!(w.br_out, bo, w.st_mid, w.phi_pad, dst, w.dphi_pad)
    @inbounds for idx in eachindex(Jv_st, w.br_out)
        Jv_st[idx] += c * w.br_out[idx]
    end

    # Jv_varpi = M_dir_mu * dvp + R_dir' * (c * b_jvp(vp_mid, phi_mid)
    #            + c * T_bar(dm, H_m_bar) + dt * T_bar(m_mid, dH_m_bar)
    #            + c * T_bar(dst, T_bar) + dt * T_bar(st_mid, dT_bar))
    _mt_compute_dg_functional_derivs_and_jvp!(
        g, m_prev, st_prev, p_prev, m_next, st_next, p_next, dm, dst, dp, w)
    # Scale dH_m_hat and dT_hat by 2 temporarily into load_dhm / load_dT so bracket_jvp! adds dt * T_bar(..., d...)
    @inbounds for idx in eachindex(w.load_dhm, w.dH_m_hat)
        w.load_dhm[idx] = two * w.dH_m_hat[idx]
    end
    @inbounds for idx in eachindex(w.load_dT, w.dT_hat)
        w.load_dT[idx] = two * w.dT_hat[idx]
    end
    _bracket_jvp_ops!(w.br_acc, bo, w.varpi_pad, w.phi_pad, w.dvarpi_pad, w.dphi_pad)
    _bracket_jvp_ops!(w.br_out, bo, w.m_mid, w.H_m_hat, dm, w.load_dhm)
    @inbounds for idx in eachindex(w.br_acc, w.br_out)
        w.br_acc[idx] += w.br_out[idx]
    end
    _bracket_jvp_ops!(w.br_out, bo, w.st_mid, w.T_hat, dst, w.load_dT)
    @inbounds for idx in eachindex(w.br_acc, w.br_out)
        w.br_acc[idx] += w.br_out[idx]
    end

    _apply_mass!(Jv_vp, w.tmp_d, g.M_R_dir_mu, g.M_Z_dir_T, dvp)
    nR_d, nZ_d = size(Jv_vp)
    @inbounds for j in 1:nZ_d, i in 1:nR_d

        Jv_vp[i, j] += c * w.br_acc[i + 1, j + 1]
    end

    # Jv_phi = -c * (S_dm * phi_next + S_{m_next} * dphi - M_dir_mu * dvp)
    _mt_apply_S_m!(Jv_p, g, dm, p_next, w; add = false)
    _mt_apply_S_m!(Jv_p, g, m_next, dp, w; add = true)
    _apply_mass!(w.tmp_d, w.tmp_d2, g.M_R_dir_mu, g.M_Z_dir_T, dvp)
    @inbounds for idx in eachindex(Jv_p, w.tmp_d)
        Jv_p[idx] = -c * (Jv_p[idx] - w.tmp_d[idx])
    end
    return nothing
end

@noinline function dg_jvp!(
        Jv::AbstractVector,
        model::MetriplecticMHDPotential{T},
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
    g = model.geom
    dt_R = convert(R, dt)
    c = inv(convert(R, 2)) * dt_R

    _mt_pot_rev_dg_jvp!(Jv, g, lay, up_w, un_w, v_w, w, dt_R)

    if model.dissipation !== nothing
        m_prev = field_view(up_w, lay, :m)
        st_prev = field_view(up_w, lay, :stilde)
        vp_prev = field_view(up_w, lay, :varpi)
        p_prev = field_view(up_w, lay, :phi)
        m_next = field_view(un_w, lay, :m)
        st_next = field_view(un_w, lay, :stilde)
        vp_next = field_view(un_w, lay, :varpi)
        p_next = field_view(un_w, lay, :phi)
        dm = field_view(v_w, lay, :m)
        dst = field_view(v_w, lay, :stilde)
        dvp = field_view(v_w, lay, :varpi)
        dp = field_view(v_w, lay, :phi)
        Jv_m = field_view(Jv, lay, :m)
        Jv_st = field_view(Jv, lay, :stilde)
        Jv_vp = field_view(Jv, lay, :varpi)
        _add_metriplectic_dg_jvp!(
            Jv_m, Jv_st, Jv_vp, model, model.dissipation, model.diss_work,
            m_prev, st_prev, vp_prev, p_prev, m_next, st_next, vp_next, p_next,
            w.phi_pad, w.H_m_hat, w.T_hat,
            dm, dst, dvp, dp, w.dH_m_hat, w.dT_hat, dt_R, w, R)
    end

    if _metriplectic_pin_wall_m(model)
        _mt_set_boundary_dg_jvp!(field_view(Jv, lay, :m), field_view(v_w, lay, :m), c)
    end
    if _metriplectic_pin_wall_stilde(model)
        _mt_set_boundary_dg_jvp!(
            field_view(Jv, lay, :stilde), field_view(v_w, lay, :stilde), c)
    end

    return Jv
end

function time_reversal!(
        out::AbstractVector, model::MetriplecticMHDPotential{T}, u::AbstractVector
) where {T}
    n = state_length(model)
    _check_mt_vec("time_reversal!", "u", u, n)
    _check_mt_out("time_reversal!", "out", out, n, T, eltype(u))
    _arrays_alias(out, u) && _throw_mt_alias("time_reversal!", "u")

    lay = model.layout
    m_in = field_view(u, lay, :m)
    st_in = field_view(u, lay, :stilde)
    vp_in = field_view(u, lay, :varpi)
    p_in = field_view(u, lay, :phi)

    m_out = field_view(out, lay, :m)
    st_out = field_view(out, lay, :stilde)
    vp_out = field_view(out, lay, :varpi)
    p_out = field_view(out, lay, :phi)

    O = eltype(out)
    @inbounds for idx in eachindex(m_out, m_in)
        m_out[idx] = convert(O, m_in[idx])
    end
    @inbounds for idx in eachindex(st_out, st_in)
        st_out[idx] = convert(O, st_in[idx])
    end
    @inbounds for idx in eachindex(vp_out, vp_in)
        vp_out[idx] = -convert(O, vp_in[idx])
    end
    @inbounds for idx in eachindex(p_out, p_in)
        p_out[idx] = -convert(O, p_in[idx])
    end
    return out
end

@noinline function project_constraints!(
        u::AbstractVector, model::MetriplecticMHDPotential{T}
) where {T}
    n = state_length(model)
    Base.has_offset_axes(u) && _throw_mt_offset("project_constraints!", "u")
    length(u) == n || _throw_mt_length("project_constraints!", "u", length(u), n)
    eltype(u) === T || _throw_mt_state_eltype("project_constraints!", eltype(u), T)
    return _metriplectic_project_constraints!(u, model)
end

# ---------------------------------------------------------------------------
# Sparse Jacobian prototype specializations (strictly positive m > 0 probes)
# ---------------------------------------------------------------------------

function _fill_positive_mt_probe!(
        u::Vector{T}, model::MetriplecticMHDPotential{T}, seed::UInt64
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

function _build_sparse_jacobian_prototype(model::MetriplecticMHDPotential{T}, s::Int) where {T}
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

function _build_dg_sparse_jacobian_prototype(model::MetriplecticMHDPotential{T}) where {T}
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
# GeometricBase.invariants
# ---------------------------------------------------------------------------

function invariants(model::MetriplecticMHDPotential{T}, u::AbstractVector) where {T}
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

    # Kinetic energy: 1/2 * dot(phi, S_m * phi) on shared quadrature (also populates w.m_q)
    _mt_apply_S_m!(w.tmp_d, model, m, phi, w; add = false)
    kinetic_energy = convert(T, inv(convert(T, 2)) * LinearAlgebra.dot(phi, w.tmp_d))

    # Evaluate stilde on shared quadrature and accumulate U_h and un-clamped minima
    LinearAlgebra.mul!(w.tmp_qR_f, fs_f.X0T, stilde)
    LinearAlgebra.mul!(w.st_q, w.tmp_qR_f, fs_f.Y0)

    m_q = w.m_q
    st_q = w.st_q
    V_q = model.V_q
    inv_R2_q = model.inv_R2_q
    W_w = fs_f.W_weighted
    gamma = model.gamma
    gm1 = gamma - one(T)
    nanT = convert(T, NaN)
    Q_R, Q_Z = size(m_q)

    internal_energy = zero(T)
    min_m = m_q[1, 1]
    min_stilde = st_q[1, 1]
    min_density = m_q[1, 1] * inv_R2_q[1]
    min_temperature = if m_q[1, 1] > zero(T)
        gm1 * V_q[1] * (m_q[1, 1]^gm1) * exp(gm1 * (st_q[1, 1] / m_q[1, 1]))
    else
        nanT
    end

    @inbounds for j in 1:Q_Z, i in 1:Q_R

        mv = m_q[i, j]
        stv = st_q[i, j]
        nv = mv * inv_R2_q[i]
        if mv > zero(T)
            s = stv / mv
            efac = exp(gm1 * s)
            Tv = gm1 * V_q[i] * (mv^gm1) * efac
            uv = V_q[i] * (mv^gamma) * efac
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

# ---------------------------------------------------------------------------
# verify_structure hooks for MetriplecticMHDPotential
# ---------------------------------------------------------------------------

function _verify_bracket(model::MetriplecticMHDPotential{T}, atol::T, rtol::T) where {T}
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
    err1 = abs(t_abc + t_acb)
    err2 = abs(t_abc + t_bac)
    err3 = abs(t_abc - t_bca)
    max_abs = max(err1, err2, err3)
    ok = _check_tol(max_abs, scale, atol, rtol)
    return ok, convert(T, max_abs / scale)
end

function _verify_elliptic(
        model::MetriplecticMHDPotential{T}, u::Vector{T}, atol::T, rtol::T
) where {T}
    lay = model.layout
    fs_d = model.space.algebraic.phi
    sz_d = size(fs_d)
    w = model.work

    m = field_view(u, lay, :m)
    varpi = field_view(u, lay, :varpi)
    phi = field_view(u, lay, :phi)

    # 1. Symmetry of S_m on deterministic Dirichlet fields
    a = Matrix{T}(undef, sz_d...)
    b = Matrix{T}(undef, sz_d...)
    _det_fill!(a, UInt64(0x6d745f656c303031))
    _det_fill!(b, UInt64(0x6d745f656c303032))
    Sa = Matrix{T}(undef, sz_d...)
    Sb = Matrix{T}(undef, sz_d...)
    _mt_apply_S_m!(Sa, model, m, a, w; add = false)
    _mt_apply_S_m!(Sb, model, m, b, w; add = false)
    ab = convert(T, LinearAlgebra.dot(a, Sb))
    ba = convert(T, LinearAlgebra.dot(b, Sa))
    sym_abs = abs(ab - ba)
    sym_scale = max(
        convert(T, LinearAlgebra.norm(a) * LinearAlgebra.norm(Sb)),
        convert(T, LinearAlgebra.norm(b) * LinearAlgebra.norm(Sa)),
        one(T)
    )
    sym_ok = _check_tol(sym_abs, sym_scale, atol, rtol)
    sym_rel = sym_abs / sym_scale

    # 2. Consistency of M_dir_mu with fs_dir.W_weighted
    Ma = Matrix{T}(undef, sz_d...)
    _apply_mass!(Ma, w.tmp_d, model.M_R_dir_mu, model.M_Z_dir_T, a)
    ma_op = convert(T, LinearAlgebra.dot(a, Ma))
    a_q = fs_d.X0T * a * fs_d.Y0
    ma_quad = convert(T, sum(fs_d.W_weighted .* (a_q .* a_q)))
    md_abs = abs(ma_op - ma_quad)
    md_scale = max(abs(ma_op), abs(ma_quad), one(T))
    md_ok = _check_tol(md_abs, md_scale, atol, rtol)
    md_rel = md_abs / md_scale

    # 3. Elliptic constraint residual ||S_m * phi - M_dir_mu * varpi||
    Sphi = Matrix{T}(undef, sz_d...)
    Mvp = Matrix{T}(undef, sz_d...)
    _mt_apply_S_m!(Sphi, model, m, phi, w; add = false)
    _apply_mass!(Mvp, w.tmp_d, model.M_R_dir_mu, model.M_Z_dir_T, varpi)
    constr_abs = convert(T, LinearAlgebra.norm(Sphi .- Mvp))
    constr_scale = max(
        convert(T, LinearAlgebra.norm(Sphi)),
        convert(T, LinearAlgebra.norm(Mvp))
    )
    constr_ok = iszero(constr_scale) ? iszero(constr_abs) :
                _check_tol(constr_abs, constr_scale, atol, rtol)
    constr_rel = iszero(constr_scale) ? constr_abs : constr_abs / constr_scale

    return sym_ok && md_ok && constr_ok, convert(T, max(sym_rel, md_rel, constr_rel))
end

# Positive-density-safe 2-step Richardson JVP check so m +/- h * dm > 0 everywhere.
function _verify_metriplectic_jvp(
        check_model::AbstractFieldModel,
        inner::MetriplecticMHDPotential{T},
        u::Vector{T},
        atol::T,
        rtol::T
) where {T}
    n = length(u)
    lay = inner.layout
    fs_f = inner.space.dynamical.m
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
    jv = Vector{T}(undef, n)
    jv_fd = Vector{T}(undef, n)
    d_half = Vector{T}(undef, n)

    u_norm = convert(T, LinearAlgebra.norm(u))
    r_target = min(convert(T, 0.05), sqrt(sqrt(eps(T))))
    h_base = r_target * (iszero(u_norm) ? one(T) : u_norm)
    gm1 = inner.gamma - one(T)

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
        residual!(r_plus, check_model, u_plus)
        residual!(r_minus, check_model, u_minus)
        @. jv_fd = (r_plus - r_minus) / (T(2) * h)
        fd_scale = convert(T,
            (LinearAlgebra.norm(r_plus) + LinearAlgebra.norm(r_minus)) / (T(2) * h))

        h_half = h / T(2)
        if !iszero(h_half)
            @. u_plus = u + h_half * v
            @. u_minus = u - h_half * v
            residual!(r_plus, check_model, u_plus)
            residual!(r_minus, check_model, u_minus)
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

        jvp!(jv, check_model, u, v)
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

function _verify_jvp(
        model::MetriplecticMHDPotential{T}, u::Vector{T}, atol::T, rtol::T
) where {T}
    return _verify_metriplectic_jvp(model, model, u, atol, rtol)
end

function _verify_invariants(
        model::MetriplecticMHDPotential{T}, u::Vector{T}, atol::T, rtol::T
) where {T}
    lay = model.layout
    fs_f = model.space.dynamical.m
    fs_d = model.space.algebraic.phi
    sz_f = size(fs_f)
    n = state_length(model)
    w = model.work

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
    ke_quad = convert(
        T, inv(convert(T, 2)) * sum(m_q .* model.RW_u .* (p_R .* p_R .+ p_Z .* p_Z)))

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

    quad_ok = ke_ok &&
              _check_tol(m_q_abs, m_q_scale, atol, rtol) &&
              _check_tol(s_q_abs, s_q_scale, atol, rtol) &&
              _check_tol(ml2_q_abs, ml2_q_scale, atol, rtol) &&
              _check_tol(sl2_q_abs, sl2_q_scale, atol, rtol) &&
              _check_tol(ms_q_abs, ms_q_scale, atol, rtol)

    # 2. Semi-discrete residual and T-odd reversible parity check (when ideal)
    r = Vector{T}(undef, n)
    residual!(r, model, u)
    r_m = field_view(r, lay, :m)
    r_st = field_view(r, lay, :stilde)
    r_vp = field_view(r, lay, :varpi)

    tp_ok = true
    tp_rel = zero(T)
    if model.dissipation === nothing
        u_rev = time_reversal(model, u)
        r_rev = Vector{T}(undef, n)
        Tr = Vector{T}(undef, n)
        residual!(r_rev, model, u_rev)
        time_reversal!(Tr, model, r)
        n_dyn = length(r_m) + length(r_st) + length(r_vp)
        tp_abs = convert(T, LinearAlgebra.norm(view(Tr, 1:n_dyn) .+ view(r_rev, 1:n_dyn)))
        tp_scale = max(
            convert(T, LinearAlgebra.norm(view(r, 1:n_dyn))),
            convert(T, LinearAlgebra.norm(view(r_rev, 1:n_dyn))),
            one(T))
        tp_ok = _check_tol(tp_abs, tp_scale, atol, rtol)
        tp_rel = tp_abs / tp_scale
    end

    # 3. Semi-discrete conservation rates (ideal dynamics with unpinned walls)
    e_ok = true
    e_rel = zero(T)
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

    if model.dissipation === nothing && !_metriplectic_pin_wall(model)
        m_dot = Matrix{T}(undef, sz_f...)
        st_dot = Matrix{T}(undef, sz_f...)
        SimpleSplines.mass_solve!(m_dot, model.M_free_mu, r_m, w.work_free)
        SimpleSplines.mass_solve!(st_dot, model.M_free_mu, r_st, w.work_free)

        # Recompute projected functional derivatives H_m_hat and T_hat at u
        _mt_compute_functional_derivs!(model, m, stilde, phi, w)
        # dH/dt = phi' * r_varpi + H_m_hat' * r_m + T_hat' * r_stilde
        term_vp = convert(T, LinearAlgebra.dot(phi, r_vp))
        term_m = convert(T, LinearAlgebra.dot(w.H_m_hat, r_m))
        term_st = convert(T, LinearAlgebra.dot(w.T_hat, r_st))
        e_rate = abs(term_vp + term_m + term_st)
        e_scale = max(
            abs(term_vp) + abs(term_m) + abs(term_st),
            convert(T, LinearAlgebra.norm(phi) * LinearAlgebra.norm(r_vp)),
            convert(T, LinearAlgebra.norm(w.H_m_hat) * LinearAlgebra.norm(r_m)),
            convert(T, LinearAlgebra.norm(w.T_hat) * LinearAlgebra.norm(r_st))
        )
        e_ok = iszero(e_scale) ? iszero(e_rate) : _check_tol(e_rate, e_scale, atol, rtol)
        e_rel = iszero(e_scale) ? e_rate : e_rate / e_scale

        m_rate = abs(convert(T, LinearAlgebra.dot(model.iota_free_mu, m_dot)))
        m_scale = max(
            convert(T, LinearAlgebra.norm(model.iota_free_mu) * LinearAlgebra.norm(m_dot)),
            convert(T, LinearAlgebra.norm(r_m)))
        m_ok = iszero(m_scale) ? iszero(m_rate) : _check_tol(m_rate, m_scale, atol, rtol)
        m_rel = iszero(m_scale) ? m_rate : m_rate / m_scale

        s_rate = abs(convert(T, LinearAlgebra.dot(model.iota_free_mu, st_dot)))
        s_scale = max(
            convert(T, LinearAlgebra.norm(model.iota_free_mu) * LinearAlgebra.norm(st_dot)),
            convert(T, LinearAlgebra.norm(r_st)))
        s_ok = iszero(s_scale) ? iszero(s_rate) : _check_tol(s_rate, s_scale, atol, rtol)
        s_rel = iszero(s_scale) ? s_rate : s_rate / s_scale

        two = convert(T, 2)
        ml2_rate = two * abs(convert(T, LinearAlgebra.dot(m, r_m)))
        ml2_scale = two * convert(T, LinearAlgebra.norm(m) * LinearAlgebra.norm(r_m))
        ml2_ok = iszero(ml2_scale) ? iszero(ml2_rate) :
                 _check_tol(ml2_rate, ml2_scale, atol, rtol)
        ml2_rel = iszero(ml2_scale) ? ml2_rate : ml2_rate / ml2_scale

        sl2_rate = two * abs(convert(T, LinearAlgebra.dot(stilde, r_st)))
        sl2_scale = two * convert(T, LinearAlgebra.norm(stilde) * LinearAlgebra.norm(r_st))
        sl2_ok = iszero(sl2_scale) ? iszero(sl2_rate) :
                 _check_tol(sl2_rate, sl2_scale, atol, rtol)
        sl2_rel = iszero(sl2_scale) ? sl2_rate : sl2_rate / sl2_scale

        ms_rate = abs(convert(
            T, LinearAlgebra.dot(stilde, r_m) + LinearAlgebra.dot(m, r_st)))
        ms_scale = convert(T,
            LinearAlgebra.norm(stilde) * LinearAlgebra.norm(r_m) +
            LinearAlgebra.norm(m) * LinearAlgebra.norm(r_st))
        ms_ok = iszero(ms_scale) ? iszero(ms_rate) :
                _check_tol(ms_rate, ms_scale, atol, rtol)
        ms_rel = iszero(ms_scale) ? ms_rate : ms_rate / ms_scale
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
# Single- and multi-blob initial condition constructors
# ---------------------------------------------------------------------------

function _parse_mt_blobs(blobs, ::Type{T}; fn::String = "blob_metriplectic_mhd") where {T}
    if !(blobs isa Tuple || blobs isa AbstractVector)
        throw(ArgumentError(
            "$fn: blobs must be a Tuple or AbstractVector of 5-tuples, got $(typeof(blobs))"))
    end
    parsed = Vector{NTuple{5, T}}(undef, length(blobs))
    for (idx, b) in enumerate(blobs)
        if !(b isa Tuple) || length(b) != 5
            throw(ArgumentError(
                "$fn: each blob must be a 5-tuple (R_k, Z_k, w_k, A_n_k, A_T_k), got $(repr(b))"))
        end
        Rk, Zk, wk, Ank, ATk = b
        for x in (Rk, Zk, wk, Ank, ATk)
            if !(x isa Real) || x isa Bool || !isfinite(x)
                throw(ArgumentError(
                    "$fn: blob parameters must be finite Reals (not Bool), got $(repr(b))"))
            end
        end
        R_T = convert(T, Rk)
        Z_T = convert(T, Zk)
        w_T = convert(T, wk)
        An_T = convert(T, Ank)
        AT_T = convert(T, ATk)
        if !(isfinite(R_T) && isfinite(Z_T) && isfinite(w_T) &&
             isfinite(An_T) && isfinite(AT_T))
            throw(ArgumentError(
                "$fn: blob parameters must be finite Reals representable in $T, got $(repr(b))"))
        end
        if w_T <= zero(T)
            throw(ArgumentError(
                "$fn: blob width w must be a finite positive Real in $T, got $(repr(wk))"))
        end
        parsed[idx] = (R_T, Z_T, w_T, An_T, AT_T)
    end
    return parsed
end

@inline function _scaled_gaussian(r::T, z::T, Rk::T, Zk::T, wk::T) where {T}
    half = inv(convert(T, 2))
    dr = (r - Rk) / wk
    dz = (z - Zk) / wk
    return exp(-half * (dr * dr + dz * dz))
end

function _project_mt_blobs!(
        m_c::AbstractMatrix{T},
        st_c::AbstractMatrix{T},
        model::MetriplecticMHDPotential{T},
        parsed::Vector{NTuple{5, T}};
        fn::String = "blob_metriplectic_mhd",
        fallback_lumped::Bool = false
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
            throw(ArgumentError(
                "$fn: blob state overflows $T at (R, Z) = ($r, $z)"))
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
            # Lump stilde with m, so each nodal stilde / m is an m-weighted mean of the requested s.
            iota = model.iota_free_mu
            @inbounds for idx in eachindex(m_c, st_c, m_rhs, st_rhs, iota)
                m_c[idx] = m_rhs[idx] / iota[idx]
                st_c[idx] = st_rhs[idx] / iota[idx]
            end
        end
    end
    return nothing
end

function _init_mt_phi_varpi!(
        p_c::AbstractMatrix{T},
        vp_c::AbstractMatrix{T},
        m_c::AbstractMatrix{T},
        model::MetriplecticMHDPotential{T},
        phi0_T::T
) where {T}
    iszero(phi0_T) && return nothing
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
        phi_load_q[i, j] = (phi0_T * sR * sZ) * fs_d.W_weighted[i, j]
    end
    SimpleSplines.mass_solve!(
        p_c, model.M_dir_mu, fs_d.X0 * phi_load_q * fs_d.Y0T, w.work_dir)
    # Consistent canonical vorticity: M_dir_mu * varpi = +S_m * phi
    _mt_apply_S_m!(w.tmp_d, model, m_c, p_c, w; add = false)
    SimpleSplines.mass_solve!(vp_c, model.M_dir_mu, w.tmp_d, w.work_dir)
    return nothing
end

@doc raw"""
    blob_metriplectic_mhd(model::MetriplecticMHDPotential{T};
                          blobs = ((convert(T, 9.85), zero(T), convert(T, 0.08), one(T), convert(T, 20.0)),),
                          phi0 = zero(T)) -> Vector{T}

Construct a flat initial state vector for [`MetriplecticMHDPotential`](@ref) representing
one or more Gaussian density and temperature blobs above the background `(n_bg, T_bg)`:

```math
n(R, Z) = n_{\mathrm{bg}} + \sum_k A_{n,k} \exp\!\Bigl(-\frac{1}{2}\Bigl[\Bigl(\frac{R - R_k}{w_k}\Bigr)^2 + \Bigl(\frac{Z - Z_k}{w_k}\Bigr)^2\Bigr]\Bigr),
```

and analogously for ``T(R, Z)``, projected via ``L^2(\Omega, \mu)`` onto ``(m, \tilde{s})``
in `Free()` ``V^0_{\mathrm{Free}}`` (falling back to positivity-preserving lumped-mass
``L^2(\Omega, \mu)`` projection for ``m`` and ``\tilde{s}`` if sharp blobs on a coarse grid
undershoot positivity), with canonical vorticity
``\hat{\varpi} = \mathbb{M}_{\mu,\mathrm{dir}}^{-1}\mathbb{S}_m\hat{\Phi}`` and final
constraint enforcement via [`project_constraints!`](@ref).
"""
function blob_metriplectic_mhd(
        model::MetriplecticMHDPotential{T};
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
    u = zeros(T, state_length(model))
    m_c = field_view(u, lay, :m)
    st_c = field_view(u, lay, :stilde)
    vp_c = field_view(u, lay, :varpi)
    p_c = field_view(u, lay, :phi)

    _project_mt_blobs!(
        m_c, st_c, model, parsed; fn = "blob_metriplectic_mhd", fallback_lumped = true)
    if _metriplectic_pin_wall_m(model)
        _mt_pin_boundary!(m_c, model.space.dynamical.m.lift)
    end
    if _metriplectic_pin_wall_stilde(model)
        _mt_pin_boundary!(st_c, model.space.dynamical.stilde.lift)
    end
    _init_mt_phi_varpi!(p_c, vp_c, m_c, model, phi0_T)
    project_constraints!(u, model)
    return u
end

function _sample_mt_multi_blobs(
        model::MetriplecticMHDPotential{T}, n_blobs::Int, seed::Int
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

@doc raw"""
    multi_blob_metriplectic_mhd(model::MetriplecticMHDPotential{T};
                                n_blobs = 4,
                                seed = 42,
                                phi0 = zero(T),
                                blobs = nothing) -> Vector{T}

Construct a deterministic multi-blob initial state vector for
[`MetriplecticMHDPotential`](@ref).

When `blobs === nothing`, samples `n_blobs` (an `Integer` in `1:10`) positive Gaussian
density and temperature blobs with `Random.MersenneTwister(seed)` scaled to the model
domain. Projects ``(m, \tilde{s})`` via ``L^2(\Omega, \mu)`` projection (falling back to
positivity-preserving lumped-mass ``L^2(\Omega, \mu)`` projection for ``m`` and ``\tilde{s}`` if
sharp blobs on a coarse grid undershoot positivity), initializes optional streamfunction perturbation
`phi0`, and enforces the elliptic constraint via [`project_constraints!`](@ref).
"""
function multi_blob_metriplectic_mhd(
        model::MetriplecticMHDPotential{T};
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
        _sample_mt_multi_blobs(model, Int(n_blobs), Int(seed))
    else
        p = _parse_mt_blobs(blobs, T; fn = "multi_blob_metriplectic_mhd")
        isempty(p) && throw(ArgumentError(
            "multi_blob_metriplectic_mhd: blobs must contain at least one blob"))
        p
    end

    lay = model.layout
    u = zeros(T, state_length(model))
    m_c = field_view(u, lay, :m)
    st_c = field_view(u, lay, :stilde)
    vp_c = field_view(u, lay, :varpi)
    p_c = field_view(u, lay, :phi)

    _project_mt_blobs!(
        m_c, st_c, model, parsed;
        fn = "multi_blob_metriplectic_mhd", fallback_lumped = true)
    if _metriplectic_pin_wall_m(model)
        _mt_pin_boundary!(m_c, model.space.dynamical.m.lift)
    end
    if _metriplectic_pin_wall_stilde(model)
        _mt_pin_boundary!(st_c, model.space.dynamical.stilde.lift)
    end
    _init_mt_phi_varpi!(p_c, vp_c, m_c, model, phi0_T)
    project_constraints!(u, model)
    return u
end
