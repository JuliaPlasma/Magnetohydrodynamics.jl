# Ideal axisymmetric toroidal potential-form SNO-MHD model (SNOMHDPotential) and
# single/multi-blob benchmark initial condition constructor (blob_sno_mhd).

# ---------------------------------------------------------------------------
# Preallocated workspaces for 0-byte hot paths and generic Dual/wider scratch
# ---------------------------------------------------------------------------

struct _SNOMHDPotentialWorkspace{T, WF, WD}
    tmp_f::Matrix{T}
    tmp_f2::Matrix{T}
    tmp_d::Matrix{T}
    tmp_d2::Matrix{T}
    tmp_qR_f::Matrix{T}
    tmp_qR_d::Matrix{T}
    m_q::Matrix{T}
    dm_q::Matrix{T}
    phi_R::Matrix{T}
    phi_Z::Matrix{T}
    phi2_R::Matrix{T}
    phi2_Z::Matrix{T}
    coeff_q::Matrix{T}
    k_q::Matrix{T}
    load_k::Matrix{T}
    k_hat::Matrix{T}
    dk_hat::Matrix{T}
    phi_pad::Matrix{T}
    dphi_pad::Matrix{T}
    zeta_pad::Matrix{T}
    dzeta_pad::Matrix{T}
    m_mid::Matrix{T}
    sigma_mid::Matrix{T}
    br_out::Matrix{T}
    br_acc::Matrix{T}
    work_free::WF
    work_dir::WD
end

function _SNOMHDPotentialWorkspace(
        ::Type{R},
        nR_f::Int, nZ_f::Int,
        nR_d::Int, nZ_d::Int,
        Q_R::Int, Q_Z::Int,
        M_free_mu::SimpleSplines.KroneckerMass,
        M_dir_mu::SimpleSplines.KroneckerMass
) where {R}
    wf = SimpleSplines.mass_workspace(M_free_mu, R)
    wd = SimpleSplines.mass_workspace(M_dir_mu, R)
    return _SNOMHDPotentialWorkspace{R, typeof(wf), typeof(wd)}(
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

struct _SNOPCGWorkspace{T, PS}
    poisson_solver::PS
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

function _build_1d_collocation(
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

function _build_sno_pcg_workspace(
        b_free::SimpleSplines.TensorProductBasis{T, 2},
        b_dir::SimpleSplines.TensorProductBasis{T, 2}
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
    inv_R2_nodes = T[inv(r * r) for r in R_nodes_d]

    ps = PoissonSolvers.PoissonSolverSpline(b_dir)
    return _SNOPCGWorkspace{T, typeof(ps)}(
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

# ---------------------------------------------------------------------------
# SNOMHDPotential struct and constructors
# ---------------------------------------------------------------------------

@doc raw"""
    SNOMHDPotential(mR::SimpleSplines.Mesh{T},
                    mZ::SimpleSplines.Mesh{T},
                    p::Union{Integer, Tuple{Integer, Integer}};
                    gamma = convert(T, 5) / convert(T, 3),
                    n_bg = convert(T, 0.1),
                    T_bg = one(T),
                    nq = nothing,
                    bracket = :cyclic)
    SNOMHDPotential(b_free::SimpleSplines.TensorProductBasis{T, 2};
                    gamma = convert(T, 5) / convert(T, 3),
                    n_bg = convert(T, 0.1),
                    T_bg = one(T),
                    nq = nothing,
                    bracket = :cyclic)

Ideal axisymmetric toroidal potential-form SNO-MHD model in coupled flat state
``(m, \sigma, \zeta, \Phi)`` on `Free()`/`Dirichlet()` scalar B-spline spaces with geometric
measure ``d\mu = dR\,dZ / R``.

Dynamical fields ``(m, \sigma)`` live on `Free()` ``V^0_{\mathrm{Free}}`` (with background
``L^2(\Omega, \mu)`` lifts ``m_{\mathrm{bg}}(R) = n_{\mathrm{bg}} R^2`` and
``\sigma_{\mathrm{bg}}(R) = n_{\mathrm{bg}} T_{\mathrm{bg}} R^{2\gamma}`` stored in
`FieldSpace.lift`), vorticity ``\zeta`` and algebraic streamfunction ``\Phi`` live on
homogeneous `Dirichlet()` ``V^0_0``, and all weak operators
(``\mathbb{M}_{\mu,\mathrm{free}}``, ``\mathbb{M}_{\mu,\mathrm{dir}}``, ``\mathbb{S}_m``,
and ``\mathrm{load}_\mu(k)``) share one Gauss–Legendre quadrature grid.

Supports both [`ImplicitMidpoint`](@ref) and the polarized [`DiscreteGradient`](@ref)
integrator (which conserves total energy ``H = K + U``, mass, and quadratic Casimirs to
solver tolerance), with zero nested linear solves inside [`residual!`](@ref) and
[`jvp!`](@ref) and allocation-free hot paths on matching `Vector{T}` buffers. One model
instance belongs to one task.
"""
struct SNOMHDPotential{
    T,
    MFS <: MultiFieldSpace{T},
    LAY <: FieldLayout,
    BR <: AbstractBracket{T},
    MF <: SimpleSplines.KroneckerMass{T, 2},
    MD <: SimpleSplines.KroneckerMass{T, 2},
    WK <: _SNOMHDPotentialWorkspace{T},
    PCW <: _SNOPCGWorkspace{T}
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
    V_hat::Matrix{T}
    V_load_mu::Matrix{T}
    iota_free_mu::Matrix{T}
    R_q::Vector{T}
    Z_q::Vector{T}
    inv_R2_q::Vector{T}
    R_pow_2m2g_q::Vector{T}
    RW_u::Matrix{T}
    half_R2_W_w::Matrix{T}
    R2_W_w::Matrix{T}
    work::WK
    pcg_work::PCW
end

function _validate_sno_degree(p)
    if p isa Integer
        if p isa Bool || p < 1 || p > typemax(Int)
            throw(ArgumentError(
                "SNOMHDPotential: p must be a positive Integer or 2-tuple of positive Integers (not Bool), got $(repr(p))"))
        end
        pi = Int(p)
        return (pi, pi)
    elseif p isa Tuple && length(p) == 2
        pR, pZ = p
        if !(pR isa Integer) || pR isa Bool || pR < 1 || pR > typemax(Int) ||
           !(pZ isa Integer) || pZ isa Bool || pZ < 1 || pZ > typemax(Int)
            throw(ArgumentError(
                "SNOMHDPotential: p must be a positive Integer or 2-tuple of positive Integers (not Bool), got $(repr(p))"))
        end
        return (Int(pR), Int(pZ))
    else
        throw(ArgumentError(
            "SNOMHDPotential: p must be a positive Integer or 2-tuple of positive Integers (not Bool), got $(repr(p))"))
    end
end

function _validate_sno_nq(nq, pR::Int, pZ::Int)
    if nq === nothing
        return (
            max(pR, SimpleSplines.quadrature_order(pR)),
            max(pZ, SimpleSplines.quadrature_order(pZ))
        )
    elseif nq isa Integer
        if nq isa Bool || nq < 1 || nq > typemax(Int)
            throw(ArgumentError(
                "SNOMHDPotential: nq must be nothing, a positive Integer, or a 2-tuple of positive Integers (not Bool), got $(repr(nq))"))
        end
        ni = Int(nq)
        return (ni, ni)
    elseif nq isa Tuple && length(nq) == 2
        nR, nZ = nq
        if !(nR isa Integer) || nR isa Bool || nR < 1 || nR > typemax(Int) ||
           !(nZ isa Integer) || nZ isa Bool || nZ < 1 || nZ > typemax(Int)
            throw(ArgumentError(
                "SNOMHDPotential: nq must be nothing, a positive Integer, or a 2-tuple of positive Integers (not Bool), got $(repr(nq))"))
        end
        return (Int(nR), Int(nZ))
    else
        throw(ArgumentError(
            "SNOMHDPotential: nq must be nothing, a positive Integer, or a 2-tuple of positive Integers (not Bool), got $(repr(nq))"))
    end
end

function _validate_sno_pos_real(name::String, @nospecialize(val), ::Type{T}) where {T}
    if !(val isa Real) || val isa Bool || !isfinite(val) || val <= 0
        throw(ArgumentError(
            "SNOMHDPotential: $name must be a finite positive Real representable in $T (not Bool), got $(repr(val))"))
    end
    v = convert(T, val)
    if !isfinite(v) || v <= zero(T)
        throw(ArgumentError(
            "SNOMHDPotential: $name must be a finite positive Real representable in $T (not Bool), got $(repr(val))"))
    end
    return v
end

function _validate_sno_gamma(@nospecialize(val), ::Type{T}) where {T}
    if !(val isa Real) || val isa Bool || !isfinite(val) || val <= 1
        throw(ArgumentError(
            "SNOMHDPotential: gamma must be a finite Real > 1 representable in $T (not Bool), got $(repr(val))"))
    end
    g = convert(T, val)
    if !isfinite(g) || g <= one(T) || !isfinite(inv(g - one(T)))
        throw(ArgumentError(
            "SNOMHDPotential: gamma must be a finite Real > 1 representable in $T (not Bool), got $(repr(val))"))
    end
    return g
end

function SNOMHDPotential(
        mR::SimpleSplines.Mesh{T},
        mZ::SimpleSplines.Mesh{T},
        p::Union{Integer, Tuple{Integer, Integer}};
        gamma = convert(T, 5) / convert(T, 3),
        n_bg = convert(T, 0.1),
        T_bg = one(T),
        nq = nothing,
        bracket = :cyclic
) where {T <: AbstractFloat}
    bpR = SimpleSplines.breakpoints(mR)
    bpZ = SimpleSplines.breakpoints(mZ)
    if isempty(bpR) || !all(isfinite, bpR) || first(bpR) <= zero(T)
        throw(ArgumentError(
            "SNOMHDPotential: mR must satisfy R_min > 0 with finite breakpoints, got R_min = $(isempty(bpR) ? nothing : first(bpR))"))
    end
    if isempty(bpZ) || !all(isfinite, bpZ)
        throw(ArgumentError(
            "SNOMHDPotential: mZ must have finite breakpoints"))
    end

    pR, pZ = _validate_sno_degree(p)
    gamma_T = _validate_sno_gamma(gamma, T)
    n_bg_T = _validate_sno_pos_real("n_bg", n_bg, T)
    T_bg_T = _validate_sno_pos_real("T_bg", T_bg, T)
    nq_tuple = _validate_sno_nq(nq, pR, pZ)

    if bracket !== :cyclic && bracket !== :raw
        throw(ArgumentError(
            "SNOMHDPotential: bracket must be :cyclic or :raw, got $(repr(bracket))"))
    end

    bR_free = SimpleSplines.BSplineBasis(mR, pR, SimpleSplines.Free())
    bZ_free = SimpleSplines.BSplineBasis(mZ, pZ, SimpleSplines.Free())
    bR_dir = SimpleSplines.BSplineBasis(mR, pR, SimpleSplines.Dirichlet())
    bZ_dir = SimpleSplines.BSplineBasis(mZ, pZ, SimpleSplines.Dirichlet())
    if SimpleSplines.nbasis(bR_dir) < 1 || SimpleSplines.nbasis(bZ_dir) < 1
        throw(ArgumentError(
            "SNOMHDPotential: Dirichlet space must have at least one interior basis function per axis"))
    end
    nR_free = SimpleSplines.nbasis(bR_free)
    nZ_free = SimpleSplines.nbasis(bZ_free)
    Q_R_chk = nq_tuple[1] * (length(bpR) - 1)
    Q_Z_chk = nq_tuple[2] * (length(bpZ) - 1)
    if Q_R_chk < nR_free || Q_Z_chk < nZ_free
        throw(ArgumentError(
            "SNOMHDPotential: quadrature order nq = $nq_tuple yields fewer quadrature points " *
            "($Q_R_chk, $Q_Z_chk) than Free() basis functions ($nR_free, $nZ_free)"))
    end

    b_free = SimpleSplines.:⊗(bR_free, bZ_free)
    b_dir = SimpleSplines.:⊗(bR_dir, bZ_dir)

    weight_fn = (R, Z) -> inv(R)
    fs_free_base = FieldSpace(b_free; nq = nq_tuple, dmax = 1, weight = weight_fn)
    fs_dir = FieldSpace(b_dir; nq = nq_tuple, dmax = 1, weight = weight_fn)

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
    exp_2g = convert(T, 2) * gamma_T
    R_pow_2m2g_q = T[r^exp_2m2g for r in R_q]
    inv_gm1 = inv(gamma_T - one(T))

    # Project background m_bg(R), sigma_bg(R), and internal-energy potential V(R) in L2(Omega, mu).
    m_bg_q = Matrix{T}(undef, Q_R, Q_Z)
    sigma_bg_q = Matrix{T}(undef, Q_R, Q_Z)
    V_q = Matrix{T}(undef, Q_R, Q_Z)
    p_bg = n_bg_T * T_bg_T
    if !(isfinite(p_bg) && p_bg > zero(T))
        throw(ArgumentError(
            "SNOMHDPotential: background pressure n_bg * T_bg overflows or underflows $T"))
    end
    for j in 1:Q_Z, i in 1:Q_R

        r = R_q[i]
        m_val = n_bg_T * (r * r)
        s_val = p_bg * (r^exp_2g)
        v_val = R_pow_2m2g_q[i] * inv_gm1
        if !(isfinite(m_val) && m_val > zero(T) &&
             isfinite(s_val) && s_val > zero(T) && isfinite(v_val))
            throw(ArgumentError(
                "SNOMHDPotential: background or potential overflows or underflows $T on the given domain"))
        end
        m_bg_q[i, j] = m_val * W_w[i, j]
        sigma_bg_q[i, j] = s_val * W_w[i, j]
        V_q[i, j] = v_val * W_w[i, j]
    end

    wf_init = SimpleSplines.mass_workspace(M_free_mu, T)
    nR_f, nZ_f = size(b_free)
    nR_d, nZ_d = size(b_dir)

    m_bg_mat = Matrix{T}(undef, nR_f, nZ_f)
    sigma_bg_mat = Matrix{T}(undef, nR_f, nZ_f)
    V_hat = Matrix{T}(undef, nR_f, nZ_f)
    SimpleSplines.mass_solve!(
        m_bg_mat, M_free_mu, fs_free_base.X0 * m_bg_q * fs_free_base.Y0T, wf_init)
    SimpleSplines.mass_solve!(
        sigma_bg_mat, M_free_mu, fs_free_base.X0 * sigma_bg_q * fs_free_base.Y0T, wf_init)
    SimpleSplines.mass_solve!(
        V_hat, M_free_mu, fs_free_base.X0 * V_q * fs_free_base.Y0T, wf_init)

    fs_m = FieldSpace(b_free; nq = nq_tuple, dmax = 1, lift = m_bg_mat, weight = weight_fn)
    fs_sigma = FieldSpace(
        b_free; nq = nq_tuple, dmax = 1, lift = sigma_bg_mat, weight = weight_fn)

    mfs = MultiFieldSpace((; m = fs_m, sigma = fs_sigma, zeta = fs_dir), (; phi = fs_dir))
    lay = FieldLayout(mfs)
    br = bracket === :cyclic ? CyclicBracket(fs_m; weighted = false) :
         RawBracket(fs_m; weighted = false)

    V_load_mu = Matrix{T}(undef, nR_f, nZ_f)
    _apply_mass!(V_load_mu, Matrix{T}(undef, nR_f, nZ_f), M_R_free_mu, M_Z_free_T, V_hat)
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

    work = _SNOMHDPotentialWorkspace(
        T, nR_f, nZ_f, nR_d, nZ_d, Q_R, Q_Z, M_free_mu, M_dir_mu)
    pcg_work = _build_sno_pcg_workspace(b_free, b_dir)

    return SNOMHDPotential{
        T, typeof(mfs), typeof(lay), typeof(br),
        typeof(M_free_mu), typeof(M_dir_mu), typeof(work), typeof(pcg_work)
    }(
        mfs, lay, br, gamma_T, n_bg_T, T_bg_T,
        R_min, R_max, Z_min, Z_max, R0,
        M_R_free_mu, M_Z_free_T, M_R_dir_mu, M_Z_dir_T,
        M_free_mu, M_dir_mu,
        V_hat, V_load_mu, iota_free_mu,
        R_q, Z_q, inv_R2_q, R_pow_2m2g_q,
        RW_u, half_R2_W_w, R2_W_w,
        work, pcg_work
    )
end

function SNOMHDPotential(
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
            "SNOMHDPotential: b_free must have Free() boundary conditions on both axes, " *
            "got $(SimpleSplines.boundary(b_free))"))
    end
    mR = SimpleSplines.mesh(bR)
    mZ = SimpleSplines.mesh(bZ)
    p = SimpleSplines.degree(b_free)
    return SNOMHDPotential(
        mR, mZ, p; gamma = gamma, n_bg = n_bg, T_bg = T_bg, nq = nq, bracket = bracket)
end

Base.eltype(::SNOMHDPotential{T}) where {T} = T
Base.eltype(::Type{<:SNOMHDPotential{T}}) where {T} = T
field_space(model::SNOMHDPotential) = model.space
layout(model::SNOMHDPotential) = model.layout
has_gauge(::SNOMHDPotential) = false
_is_cubic_residual(::SNOMHDPotential) = true

# ---------------------------------------------------------------------------
# Vector and precision guards
# ---------------------------------------------------------------------------

@noinline function _throw_sno_offset(fn::String, arg::String)
    throw(ArgumentError("$fn: $arg must use 1-based indexing"))
end

@noinline function _throw_sno_length(fn::String, arg::String, got::Int, expected::Int)
    throw(DimensionMismatch("$fn: $arg has length $got, expected $expected"))
end

@noinline function _throw_sno_alias(fn::String, arg::String)
    throw(ArgumentError("$fn: output aliases input $arg"))
end

@noinline function _throw_sno_input_eltype(fn::String, arg::String, gotT::Type)
    throw(ArgumentError("$fn: $arg element type $gotT must be a non-Bool Real"))
end

@noinline function _throw_sno_narrow(fn::String, outT::Type, reqT::Type)
    throw(ArgumentError(
        "$fn: output element type $outT cannot hold element type $reqT without narrowing"))
end

@noinline function _throw_sno_precision(fn::String, arg::String, gotT::Type, modelT::Type)
    throw(ArgumentError(
        "$fn: $arg element type $gotT cannot be represented at model precision $modelT without narrowing"))
end

@noinline function _throw_sno_state_eltype(fn::String, gotT::Type, modelT::Type)
    throw(ArgumentError(
        "$fn: state element type $gotT must match model element type $modelT"))
end

@inline function _int_fits_float(::Type{I}, ::Type{F}) where {
        I <: Integer, F <: AbstractFloat}
    I === Bool && return false
    bits = sizeof(I) * 8 - (I <: Signed ? 1 : 0)
    return bits <= precision(F)
end

@inline function _sno_calc_eltype(::Type{T}, ::Type{V}) where {T, V}
    if V <: Integer && T <: AbstractFloat && !_int_fits_float(V, T)
        return float(V)
    end
    return promote_type(T, V)
end

@inline function _can_store_without_narrowing(::Type{O}, ::Type{V}) where {O, V}
    O === V && return true
    if !(O <: Real) || O === Bool
        return false
    end
    if !(V <: Real) || V === Bool
        return false
    end
    if O <: AbstractFloat && V <: Integer
        return _int_fits_float(V, O)
    end
    return promote_type(O, V) === O
end

@inline function _check_sno_vec(fn::String, arg::String, v::AbstractVector, n::Int)
    Base.has_offset_axes(v) && _throw_sno_offset(fn, arg)
    length(v) == n || _throw_sno_length(fn, arg, length(v), n)
    V = eltype(v)
    (!(V <: Real) || V === Bool) && _throw_sno_input_eltype(fn, arg, V)
    return nothing
end

@inline function _check_sno_out(
        fn::String, out_name::String, out::AbstractVector, n::Int, ::Type{R},
        ::Type{V1}, ::Type{V2} = V1, ::Type{V3} = V1
) where {R, V1, V2, V3}
    Base.has_offset_axes(out) && _throw_sno_offset(fn, out_name)
    length(out) == n || _throw_sno_length(fn, out_name, length(out), n)
    O = eltype(out)
    _can_store_without_narrowing(O, R) || _throw_sno_narrow(fn, O, R)
    _can_store_without_narrowing(O, V1) || _throw_sno_narrow(fn, O, V1)
    _can_store_without_narrowing(O, V2) || _throw_sno_narrow(fn, O, V2)
    _can_store_without_narrowing(O, V3) || _throw_sno_narrow(fn, O, V3)
    return nothing
end

@inline function _get_sno_scratch(model::SNOMHDPotential{T}, ::Type{R}) where {T, R}
    if R === T
        return model.work
    else
        nR_f, nZ_f = size(model.space.dynamical.m)
        nR_d, nZ_d = size(model.space.algebraic.phi)
        Q_R, Q_Z = size(model.RW_u)
        return _SNOMHDPotentialWorkspace(
            R, nR_f, nZ_f, nR_d, nZ_d, Q_R, Q_Z, model.M_free_mu, model.M_dir_mu)
    end
end

# ---------------------------------------------------------------------------
# Internal Dirichlet padding / restriction and shared-quadrature weak operators
# ---------------------------------------------------------------------------

@inline function _pad_dirichlet!(out_free::Matrix{R}, in_dir::AbstractMatrix) where {R}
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

@inline function _pad_dirichlet_mid!(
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

# Evaluate S_m * phi on the shared quadrature grid:
# (S_m phi)_I = \int m R (\nabla psi_I . \nabla phi) dR dZ.
function _apply_S_m!(
        out::AbstractMatrix,
        model::SNOMHDPotential{T},
        m_mat::AbstractMatrix,
        phi_mat::AbstractMatrix,
        w::_SNOMHDPotentialWorkspace{R};
        add::Bool = false
) where {T, R}
    fs_f = model.space.dynamical.m

    LinearAlgebra.mul!(w.tmp_qR_f, fs_f.X0T, m_mat)
    LinearAlgebra.mul!(w.m_q, w.tmp_qR_f, fs_f.Y0)

    RW_u = model.RW_u
    m_q = w.m_q
    coeff_q = w.coeff_q
    @inbounds for idx in eachindex(coeff_q, m_q, RW_u)
        coeff_q[idx] = m_q[idx] * RW_u[idx]
    end
    return _apply_S_m_precomputed!(out, model, phi_mat, w; add = add)
end

# Evaluate S_m * phi when coeff_q = m_q * R * W_u is already precomputed in w.coeff_q.
function _apply_S_m_precomputed!(
        out::AbstractMatrix,
        model::SNOMHDPotential{T},
        phi_mat::AbstractMatrix,
        w::_SNOMHDPotentialWorkspace{R};
        add::Bool = false
) where {T, R}
    fs_d = model.space.algebraic.phi
    LinearAlgebra.mul!(w.tmp_qR_d, fs_d.X1T, phi_mat)
    LinearAlgebra.mul!(w.phi_R, w.tmp_qR_d, fs_d.Y0)
    LinearAlgebra.mul!(w.tmp_qR_d, fs_d.X0T, phi_mat)
    LinearAlgebra.mul!(w.phi_Z, w.tmp_qR_d, fs_d.Y1)

    coeff_q = w.coeff_q
    k_q = w.k_q
    phi_R = w.phi_R
    phi_Z = w.phi_Z
    @inbounds for idx in eachindex(k_q, coeff_q, phi_R)
        k_q[idx] = coeff_q[idx] * phi_R[idx]
    end
    LinearAlgebra.mul!(w.tmp_qR_d, k_q, fs_d.Y0T)
    if add
        LinearAlgebra.mul!(out, fs_d.X1, w.tmp_qR_d, one(R), one(R))
    else
        LinearAlgebra.mul!(out, fs_d.X1, w.tmp_qR_d)
    end
    @inbounds for idx in eachindex(k_q, coeff_q, phi_Z)
        k_q[idx] = coeff_q[idx] * phi_Z[idx]
    end
    LinearAlgebra.mul!(w.tmp_qR_d, k_q, fs_d.Y1T)
    LinearAlgebra.mul!(out, fs_d.X0, w.tmp_qR_d, one(R), one(R))
    return out
end

# Compute k_hat = M_free_mu \ load_mu(scale * R^2 * (grad phi1 . grad phi2))
# where scale = 1/2 (!doubled) or scale = 1 (doubled).
function _compute_k_hat!(
        k_hat::Matrix{R},
        model::SNOMHDPotential{T},
        phi1_mat::AbstractMatrix,
        phi2_mat::AbstractMatrix,
        w::_SNOMHDPotentialWorkspace{R},
        doubled::Bool
) where {T, R}
    fs_f = model.space.dynamical.m
    fs_d = model.space.algebraic.phi
    W_k = doubled ? model.R2_W_w : model.half_R2_W_w

    LinearAlgebra.mul!(w.tmp_qR_d, fs_d.X1T, phi1_mat)
    LinearAlgebra.mul!(w.phi_R, w.tmp_qR_d, fs_d.Y0)
    LinearAlgebra.mul!(w.tmp_qR_d, fs_d.X0T, phi1_mat)
    LinearAlgebra.mul!(w.phi_Z, w.tmp_qR_d, fs_d.Y1)

    k_q = w.k_q
    phi_R = w.phi_R
    phi_Z = w.phi_Z
    if phi2_mat === phi1_mat
        @inbounds for idx in eachindex(k_q, W_k, phi_R, phi_Z)
            pr = phi_R[idx]
            pz = phi_Z[idx]
            k_q[idx] = W_k[idx] * (pr * pr + pz * pz)
        end
    else
        LinearAlgebra.mul!(w.tmp_qR_d, fs_d.X1T, phi2_mat)
        LinearAlgebra.mul!(w.phi2_R, w.tmp_qR_d, fs_d.Y0)
        LinearAlgebra.mul!(w.tmp_qR_d, fs_d.X0T, phi2_mat)
        LinearAlgebra.mul!(w.phi2_Z, w.tmp_qR_d, fs_d.Y1)
        phi2_R = w.phi2_R
        phi2_Z = w.phi2_Z
        @inbounds for idx in eachindex(k_q, W_k, phi_R, phi_Z, phi2_R, phi2_Z)
            k_q[idx] = W_k[idx] * (phi_R[idx] * phi2_R[idx] + phi_Z[idx] * phi2_Z[idx])
        end
    end

    LinearAlgebra.mul!(w.tmp_qR_f, k_q, fs_f.Y0T)
    LinearAlgebra.mul!(w.load_k, fs_f.X0, w.tmp_qR_f)
    SimpleSplines.mass_solve!(k_hat, model.M_free_mu, w.load_k, w.work_free)
    return k_hat
end

# ---------------------------------------------------------------------------
# AbstractFieldModel core: mass_apply!, residual!, jvp!, dg_residual!, dg_jvp!
# ---------------------------------------------------------------------------

function mass_apply!(
        out::AbstractVector, model::SNOMHDPotential{T}, u::AbstractVector
) where {T}
    n = state_length(model)
    _check_sno_vec("mass_apply!", "u", u, n)
    R = _sno_calc_eltype(T, eltype(u))
    _check_sno_out("mass_apply!", "out", out, n, R, eltype(u))
    _arrays_alias(out, u) && _throw_sno_alias("mass_apply!", "u")

    lay = model.layout
    w = _get_sno_scratch(model, R)

    m_in = field_view(u, lay, :m)
    s_in = field_view(u, lay, :sigma)
    z_in = field_view(u, lay, :zeta)

    m_out = field_view(out, lay, :m)
    s_out = field_view(out, lay, :sigma)
    z_out = field_view(out, lay, :zeta)
    p_out = field_view(out, lay, :phi)

    _apply_mass!(m_out, w.tmp_f, model.M_R_free_mu, model.M_Z_free_T, m_in)
    _apply_mass!(s_out, w.tmp_f, model.M_R_free_mu, model.M_Z_free_T, s_in)
    _apply_mass!(z_out, w.tmp_d, model.M_R_dir_mu, model.M_Z_dir_T, z_in)
    fill!(p_out, zero(eltype(out)))
    return out
end

function residual!(
        r::AbstractVector, model::SNOMHDPotential{T}, u::AbstractVector
) where {T}
    n = state_length(model)
    _check_sno_vec("residual!", "u", u, n)
    R = _sno_calc_eltype(T, eltype(u))
    _check_sno_out("residual!", "r", r, n, R, eltype(u))
    _arrays_alias(r, u) && _throw_sno_alias("residual!", "u")

    lay = model.layout
    w = _get_sno_scratch(model, R)
    br = model.bracket

    m = field_view(u, lay, :m)
    sigma = field_view(u, lay, :sigma)
    zeta = field_view(u, lay, :zeta)
    phi = field_view(u, lay, :phi)

    r_m = field_view(r, lay, :m)
    r_sigma = field_view(r, lay, :sigma)
    r_zeta = field_view(r, lay, :zeta)
    r_phi = field_view(r, lay, :phi)

    _pad_dirichlet!(w.phi_pad, phi)
    _pad_dirichlet!(w.zeta_pad, zeta)

    # r_m = -T_bar(m, phi_pad)
    bracket!(w.br_out, br, m, w.phi_pad)
    @inbounds for idx in eachindex(r_m, w.br_out)
        r_m[idx] = -w.br_out[idx]
    end

    # r_sigma = -T_bar(sigma, phi_pad)
    bracket!(w.br_out, br, sigma, w.phi_pad)
    @inbounds for idx in eachindex(r_sigma, w.br_out)
        r_sigma[idx] = -w.br_out[idx]
    end

    # r_zeta = R_dir' * (-T_bar(zeta_pad, phi_pad) + T_bar(sigma, V_hat) - T_bar(m, k_hat))
    _compute_k_hat!(w.k_hat, model, phi, phi, w, false)
    bracket!(w.br_acc, br, w.zeta_pad, w.phi_pad)
    @inbounds for idx in eachindex(w.br_acc)
        w.br_acc[idx] = -w.br_acc[idx]
    end
    bracket!(w.br_out, br, sigma, model.V_hat)
    @inbounds for idx in eachindex(w.br_acc, w.br_out)
        w.br_acc[idx] += w.br_out[idx]
    end
    bracket!(w.br_out, br, m, w.k_hat)
    @inbounds for idx in eachindex(w.br_acc, w.br_out)
        w.br_acc[idx] -= w.br_out[idx]
    end
    nR_d, nZ_d = size(r_zeta)
    @inbounds for j in 1:nZ_d, i in 1:nR_d

        r_zeta[i, j] = w.br_acc[i + 1, j + 1]
    end

    # r_phi = S_m * phi + M_dir_mu * zeta
    _apply_S_m!(r_phi, model, m, phi, w; add = false)
    _apply_mass!(w.tmp_d, w.tmp_d2, model.M_R_dir_mu, model.M_Z_dir_T, zeta)
    @inbounds for idx in eachindex(r_phi, w.tmp_d)
        r_phi[idx] += w.tmp_d[idx]
    end

    return r
end

function jvp!(
        Jv::AbstractVector,
        model::SNOMHDPotential{T},
        u::AbstractVector,
        v::AbstractVector
) where {T}
    n = state_length(model)
    _check_sno_vec("jvp!", "u", u, n)
    _check_sno_vec("jvp!", "v", v, n)
    R = promote_type(_sno_calc_eltype(T, eltype(u)), _sno_calc_eltype(T, eltype(v)))
    _check_sno_out("jvp!", "Jv", Jv, n, R, eltype(u), eltype(v))
    _arrays_alias(Jv, u) && _throw_sno_alias("jvp!", "u")
    _arrays_alias(Jv, v) && _throw_sno_alias("jvp!", "v")

    lay = model.layout
    w = _get_sno_scratch(model, R)
    br = model.bracket

    m = field_view(u, lay, :m)
    sigma = field_view(u, lay, :sigma)
    zeta = field_view(u, lay, :zeta)
    phi = field_view(u, lay, :phi)

    dm = field_view(v, lay, :m)
    dsigma = field_view(v, lay, :sigma)
    dzeta = field_view(v, lay, :zeta)
    dphi = field_view(v, lay, :phi)

    Jv_m = field_view(Jv, lay, :m)
    Jv_sigma = field_view(Jv, lay, :sigma)
    Jv_zeta = field_view(Jv, lay, :zeta)
    Jv_phi = field_view(Jv, lay, :phi)

    _pad_dirichlet!(w.phi_pad, phi)
    _pad_dirichlet!(w.dphi_pad, dphi)
    _pad_dirichlet!(w.zeta_pad, zeta)
    _pad_dirichlet!(w.dzeta_pad, dzeta)

    # Jv_m = -bracket_jvp(m, phi_pad, dm, dphi_pad)
    bracket_jvp!(w.br_out, br, m, w.phi_pad, dm, w.dphi_pad)
    @inbounds for idx in eachindex(Jv_m, w.br_out)
        Jv_m[idx] = -w.br_out[idx]
    end

    # Jv_sigma = -bracket_jvp(sigma, phi_pad, dsigma, dphi_pad)
    bracket_jvp!(w.br_out, br, sigma, w.phi_pad, dsigma, w.dphi_pad)
    @inbounds for idx in eachindex(Jv_sigma, w.br_out)
        Jv_sigma[idx] = -w.br_out[idx]
    end

    # Jv_zeta = R_dir' * (-bracket_jvp(zeta, phi, dzeta, dphi) + T_bar(dsigma, V_hat) - bracket_jvp(m, k_hat, dm, dk_hat))
    _compute_k_hat!(w.k_hat, model, phi, phi, w, false)
    _compute_k_hat!(w.dk_hat, model, phi, dphi, w, true)

    bracket_jvp!(w.br_acc, br, w.zeta_pad, w.phi_pad, w.dzeta_pad, w.dphi_pad)
    @inbounds for idx in eachindex(w.br_acc)
        w.br_acc[idx] = -w.br_acc[idx]
    end
    bracket!(w.br_out, br, dsigma, model.V_hat)
    @inbounds for idx in eachindex(w.br_acc, w.br_out)
        w.br_acc[idx] += w.br_out[idx]
    end
    bracket_jvp!(w.br_out, br, m, w.k_hat, dm, w.dk_hat)
    @inbounds for idx in eachindex(w.br_acc, w.br_out)
        w.br_acc[idx] -= w.br_out[idx]
    end
    nR_d, nZ_d = size(Jv_zeta)
    @inbounds for j in 1:nZ_d, i in 1:nR_d

        Jv_zeta[i, j] = w.br_acc[i + 1, j + 1]
    end

    # Jv_phi = S_dm * phi + S_m * dphi + M_dir_mu * dzeta
    _apply_S_m!(Jv_phi, model, dm, phi, w; add = false)
    _apply_S_m!(Jv_phi, model, m, dphi, w; add = true)
    _apply_mass!(w.tmp_d, w.tmp_d2, model.M_R_dir_mu, model.M_Z_dir_T, dzeta)
    @inbounds for idx in eachindex(Jv_phi, w.tmp_d)
        Jv_phi[idx] += w.tmp_d[idx]
    end

    return Jv
end

function dg_residual!(
        F::AbstractVector,
        model::SNOMHDPotential{T},
        u_prev::AbstractVector,
        u_next::AbstractVector,
        dt::Real
) where {T}
    n = state_length(model)
    _check_sno_vec("dg_residual!", "u_prev", u_prev, n)
    _check_sno_vec("dg_residual!", "u_next", u_next, n)
    _check_dg_dt("dg_residual!", dt)
    R = promote_type(
        _sno_calc_eltype(T, eltype(u_prev)),
        _sno_calc_eltype(T, eltype(u_next)),
        _sno_calc_eltype(T, typeof(dt)))
    _check_sno_out("dg_residual!", "F", F, n, R, eltype(u_prev), eltype(u_next))
    _arrays_alias(F, u_prev) && _throw_sno_alias("dg_residual!", "u_prev")
    _arrays_alias(F, u_next) && _throw_sno_alias("dg_residual!", "u_next")

    lay = model.layout
    w = _get_sno_scratch(model, R)
    br = model.bracket
    half = inv(convert(R, 2))
    dt_R = convert(R, dt)
    c = half * dt_R

    m_prev = field_view(u_prev, lay, :m)
    s_prev = field_view(u_prev, lay, :sigma)
    z_prev = field_view(u_prev, lay, :zeta)
    p_prev = field_view(u_prev, lay, :phi)

    m_next = field_view(u_next, lay, :m)
    s_next = field_view(u_next, lay, :sigma)
    z_next = field_view(u_next, lay, :zeta)
    p_next = field_view(u_next, lay, :phi)

    F_m = field_view(F, lay, :m)
    F_s = field_view(F, lay, :sigma)
    F_z = field_view(F, lay, :zeta)
    F_p = field_view(F, lay, :phi)

    @inbounds for idx in eachindex(w.m_mid, m_prev, m_next)
        w.m_mid[idx] = half * convert(R, m_prev[idx]) + half * convert(R, m_next[idx])
        w.tmp_f[idx] = convert(R, m_next[idx]) - convert(R, m_prev[idx])
    end
    _pad_dirichlet_mid!(w.phi_pad, p_prev, p_next)
    _pad_dirichlet_mid!(w.zeta_pad, z_prev, z_next)

    # F_m = M_free_mu * (m_next - m_prev) + dt * T_bar(m_mid, phi_mid_pad)
    _apply_mass!(F_m, w.tmp_f2, model.M_R_free_mu, model.M_Z_free_T, w.tmp_f)
    bracket!(w.br_out, br, w.m_mid, w.phi_pad)
    @inbounds for idx in eachindex(F_m, w.br_out)
        F_m[idx] += dt_R * w.br_out[idx]
    end

    # F_sigma = M_free_mu * (sigma_next - sigma_prev) + dt * T_bar(sigma_mid, phi_mid_pad)
    @inbounds for idx in eachindex(w.sigma_mid, s_prev, s_next)
        w.sigma_mid[idx] = half * convert(R, s_prev[idx]) + half * convert(R, s_next[idx])
        w.tmp_f[idx] = convert(R, s_next[idx]) - convert(R, s_prev[idx])
    end
    _apply_mass!(F_s, w.tmp_f2, model.M_R_free_mu, model.M_Z_free_T, w.tmp_f)
    bracket!(w.br_out, br, w.sigma_mid, w.phi_pad)
    @inbounds for idx in eachindex(F_s, w.br_out)
        F_s[idx] += dt_R * w.br_out[idx]
    end

    # F_zeta = M_dir_mu * (zeta_next - zeta_prev)
    #          - dt * R_dir' * (-T_bar(zeta_mid_pad, phi_mid_pad) + T_bar(sigma_mid, V_hat) - T_bar(m_mid, k_DG))
    _compute_k_hat!(w.k_hat, model, p_prev, p_next, w, false)
    bracket!(w.br_acc, br, w.zeta_pad, w.phi_pad)
    @inbounds for idx in eachindex(w.br_acc)
        w.br_acc[idx] = -w.br_acc[idx]
    end
    bracket!(w.br_out, br, w.sigma_mid, model.V_hat)
    @inbounds for idx in eachindex(w.br_acc, w.br_out)
        w.br_acc[idx] += w.br_out[idx]
    end
    bracket!(w.br_out, br, w.m_mid, w.k_hat)
    @inbounds for idx in eachindex(w.br_acc, w.br_out)
        w.br_acc[idx] -= w.br_out[idx]
    end

    @inbounds for idx in eachindex(w.tmp_d, z_prev, z_next)
        w.tmp_d[idx] = convert(R, z_next[idx]) - convert(R, z_prev[idx])
    end
    _apply_mass!(F_z, w.tmp_d2, model.M_R_dir_mu, model.M_Z_dir_T, w.tmp_d)
    nR_d, nZ_d = size(F_z)
    @inbounds for j in 1:nZ_d, i in 1:nR_d

        F_z[i, j] -= dt_R * w.br_acc[i + 1, j + 1]
    end

    # F_phi = -(dt / 2) * (S_{m_next} * phi_next + M_dir_mu * zeta_next)
    _apply_S_m!(F_p, model, m_next, p_next, w; add = false)
    _apply_mass!(w.tmp_d, w.tmp_d2, model.M_R_dir_mu, model.M_Z_dir_T, z_next)
    @inbounds for idx in eachindex(F_p, w.tmp_d)
        F_p[idx] = -c * (F_p[idx] + w.tmp_d[idx])
    end

    return F
end

function dg_jvp!(
        Jv::AbstractVector,
        model::SNOMHDPotential{T},
        u_prev::AbstractVector,
        u_next::AbstractVector,
        v::AbstractVector,
        dt::Real
) where {T}
    n = state_length(model)
    _check_sno_vec("dg_jvp!", "u_prev", u_prev, n)
    _check_sno_vec("dg_jvp!", "u_next", u_next, n)
    _check_sno_vec("dg_jvp!", "v", v, n)
    _check_dg_dt("dg_jvp!", dt)
    R = promote_type(
        _sno_calc_eltype(T, eltype(u_prev)),
        _sno_calc_eltype(T, eltype(u_next)),
        _sno_calc_eltype(T, eltype(v)),
        _sno_calc_eltype(T, typeof(dt)))
    _check_sno_out("dg_jvp!", "Jv", Jv, n, R, eltype(u_prev), eltype(u_next), eltype(v))
    _arrays_alias(Jv, u_prev) && _throw_sno_alias("dg_jvp!", "u_prev")
    _arrays_alias(Jv, u_next) && _throw_sno_alias("dg_jvp!", "u_next")
    _arrays_alias(Jv, v) && _throw_sno_alias("dg_jvp!", "v")

    lay = model.layout
    w = _get_sno_scratch(model, R)
    br = model.bracket
    half = inv(convert(R, 2))
    c = half * convert(R, dt)

    m_prev = field_view(u_prev, lay, :m)
    s_prev = field_view(u_prev, lay, :sigma)
    z_prev = field_view(u_prev, lay, :zeta)
    p_prev = field_view(u_prev, lay, :phi)

    m_next = field_view(u_next, lay, :m)
    s_next = field_view(u_next, lay, :sigma)
    z_next = field_view(u_next, lay, :zeta)
    p_next = field_view(u_next, lay, :phi)

    dm = field_view(v, lay, :m)
    ds = field_view(v, lay, :sigma)
    dz = field_view(v, lay, :zeta)
    dp = field_view(v, lay, :phi)

    Jv_m = field_view(Jv, lay, :m)
    Jv_s = field_view(Jv, lay, :sigma)
    Jv_z = field_view(Jv, lay, :zeta)
    Jv_p = field_view(Jv, lay, :phi)

    @inbounds for idx in eachindex(w.m_mid, m_prev, m_next)
        w.m_mid[idx] = half * convert(R, m_prev[idx]) + half * convert(R, m_next[idx])
    end
    @inbounds for idx in eachindex(w.sigma_mid, s_prev, s_next)
        w.sigma_mid[idx] = half * convert(R, s_prev[idx]) + half * convert(R, s_next[idx])
    end
    _pad_dirichlet_mid!(w.phi_pad, p_prev, p_next)
    _pad_dirichlet_mid!(w.zeta_pad, z_prev, z_next)
    _pad_dirichlet!(w.dphi_pad, dp)
    _pad_dirichlet!(w.dzeta_pad, dz)

    # Jv_m = M_free_mu * dm + (dt / 2) * bracket_jvp(m_mid, phi_mid_pad, dm, dphi_pad)
    _apply_mass!(Jv_m, w.tmp_f, model.M_R_free_mu, model.M_Z_free_T, dm)
    bracket_jvp!(w.br_out, br, w.m_mid, w.phi_pad, dm, w.dphi_pad)
    @inbounds for idx in eachindex(Jv_m, w.br_out)
        Jv_m[idx] += c * w.br_out[idx]
    end

    # Jv_sigma = M_free_mu * dsigma + (dt / 2) * bracket_jvp(sigma_mid, phi_mid_pad, dsigma, dphi_pad)
    _apply_mass!(Jv_s, w.tmp_f, model.M_R_free_mu, model.M_Z_free_T, ds)
    bracket_jvp!(w.br_out, br, w.sigma_mid, w.phi_pad, ds, w.dphi_pad)
    @inbounds for idx in eachindex(Jv_s, w.br_out)
        Jv_s[idx] += c * w.br_out[idx]
    end

    # Jv_zeta = M_dir_mu * dzeta
    #           - (dt / 2) * R_dir' * (-bracket_jvp(zeta_mid, phi_mid, dzeta, dphi)
    #                                  + T_bar(dsigma, V_hat)
    #                                  - bracket_jvp(m_mid, k_DG, dm, 2 * dk_DG))
    _compute_k_hat!(w.k_hat, model, p_prev, p_next, w, false)
    _compute_k_hat!(w.dk_hat, model, p_prev, dp, w, true)

    bracket_jvp!(w.br_acc, br, w.zeta_pad, w.phi_pad, w.dzeta_pad, w.dphi_pad)
    @inbounds for idx in eachindex(w.br_acc)
        w.br_acc[idx] = -w.br_acc[idx]
    end
    bracket!(w.br_out, br, ds, model.V_hat)
    @inbounds for idx in eachindex(w.br_acc, w.br_out)
        w.br_acc[idx] += w.br_out[idx]
    end
    bracket_jvp!(w.br_out, br, w.m_mid, w.k_hat, dm, w.dk_hat)
    @inbounds for idx in eachindex(w.br_acc, w.br_out)
        w.br_acc[idx] -= w.br_out[idx]
    end

    _apply_mass!(Jv_z, w.tmp_d, model.M_R_dir_mu, model.M_Z_dir_T, dz)
    nR_d, nZ_d = size(Jv_z)
    @inbounds for j in 1:nZ_d, i in 1:nR_d

        Jv_z[i, j] -= c * w.br_acc[i + 1, j + 1]
    end

    # Jv_phi = -(dt / 2) * (S_dm * phi_next + S_{m_next} * dphi + M_dir_mu * dzeta)
    _apply_S_m!(Jv_p, model, dm, p_next, w; add = false)
    _apply_S_m!(Jv_p, model, m_next, dp, w; add = true)
    _apply_mass!(w.tmp_d, w.tmp_d2, model.M_R_dir_mu, model.M_Z_dir_T, dz)
    @inbounds for idx in eachindex(Jv_p, w.tmp_d)
        Jv_p[idx] = -c * (Jv_p[idx] + w.tmp_d[idx])
    end

    return Jv
end

# ---------------------------------------------------------------------------
# project_constraints! (delegates to allocation-free PCG helper in sno_preconditioner.jl)
# ---------------------------------------------------------------------------

function project_constraints!(u::AbstractVector, model::SNOMHDPotential{T}) where {T}
    n = state_length(model)
    Base.has_offset_axes(u) && _throw_sno_offset("project_constraints!", "u")
    length(u) == n || _throw_sno_length("project_constraints!", "u", length(u), n)
    eltype(u) === T || _throw_sno_state_eltype("project_constraints!", eltype(u), T)
    return _sno_project_constraints!(u, model)
end

# ---------------------------------------------------------------------------
# GeometricBase.invariants
# ---------------------------------------------------------------------------

function invariants(model::SNOMHDPotential{T}, u::AbstractVector) where {T}
    n = state_length(model)
    Base.has_offset_axes(u) && _throw_sno_offset("invariants", "u")
    length(u) == n || _throw_sno_length("invariants", "u", length(u), n)
    V = eltype(u)
    if !_can_store_without_narrowing(T, V)
        _throw_sno_precision("invariants", "u", V, T)
    end

    lay = model.layout
    w = model.work
    fs_f = model.space.dynamical.m
    m = field_view(u, lay, :m)
    sigma = field_view(u, lay, :sigma)
    phi = field_view(u, lay, :phi)

    # Kinetic energy: 1/2 * dot(phi, S_m * phi) on shared quadrature
    _apply_S_m!(w.tmp_d, model, m, phi, w; add = false)
    kinetic_energy = convert(T, inv(convert(T, 2)) * LinearAlgebra.dot(phi, w.tmp_d))

    # Internal energy: dot(sigma, M_free_mu * V_hat)
    internal_energy = convert(T, LinearAlgebra.dot(sigma, model.V_load_mu))
    energy = convert(T, kinetic_energy + internal_energy)

    # Linear invariants and excess quantities (avoiding cancellation against background lift)
    mass = convert(T, LinearAlgebra.dot(model.iota_free_mu, m))
    sigma_integral = convert(T, LinearAlgebra.dot(model.iota_free_mu, sigma))

    m_bg = fs_f.lift
    sigma_bg = model.space.dynamical.sigma.lift
    @inbounds for idx in eachindex(w.tmp_f, m, m_bg)
        w.tmp_f[idx] = convert(T, m[idx]) - m_bg[idx]
    end
    excess_mass = convert(T, LinearAlgebra.dot(model.iota_free_mu, w.tmp_f))

    @inbounds for idx in eachindex(w.tmp_f, sigma, sigma_bg)
        w.tmp_f[idx] = convert(T, sigma[idx]) - sigma_bg[idx]
    end
    excess_energy = convert(
        T, kinetic_energy + LinearAlgebra.dot(w.tmp_f, model.V_load_mu))

    # Quadratic Casimirs with M_free_mu
    _apply_mass!(w.tmp_f, w.tmp_f2, model.M_R_free_mu, model.M_Z_free_T, m)
    m_l2 = convert(T, LinearAlgebra.dot(m, w.tmp_f))
    m_sigma_cross = convert(T, LinearAlgebra.dot(sigma, w.tmp_f))

    _apply_mass!(w.tmp_f, w.tmp_f2, model.M_R_free_mu, model.M_Z_free_T, sigma)
    sigma_l2 = convert(T, LinearAlgebra.dot(sigma, w.tmp_f))

    # Quadrature-grid minima without clamping (m_q is already populated from _apply_S_m!)
    LinearAlgebra.mul!(w.tmp_qR_f, fs_f.X0T, sigma)
    LinearAlgebra.mul!(w.dm_q, w.tmp_qR_f, fs_f.Y0)

    m_q = w.m_q
    s_q = w.dm_q
    inv_R2_q = model.inv_R2_q
    R_pow_2m2g_q = model.R_pow_2m2g_q
    Q_R, Q_Z = size(m_q)

    min_m = m_q[1, 1]
    min_sigma = s_q[1, 1]
    min_density = m_q[1, 1] * inv_R2_q[1]
    min_temperature = (s_q[1, 1] / m_q[1, 1]) * R_pow_2m2g_q[1]
    @inbounds for j in 1:Q_Z, i in 1:Q_R

        mv = m_q[i, j]
        sv = s_q[i, j]
        nv = mv * inv_R2_q[i]
        tv = (sv / mv) * R_pow_2m2g_q[i]
        min_m = min(min_m, mv)
        min_sigma = min(min_sigma, sv)
        min_density = min(min_density, nv)
        min_temperature = min(min_temperature, tv)
    end

    return (;
        energy = energy,
        kinetic_energy = kinetic_energy,
        internal_energy = internal_energy,
        mass = mass,
        sigma_integral = sigma_integral,
        excess_mass = excess_mass,
        excess_energy = excess_energy,
        m_l2 = m_l2,
        sigma_l2 = sigma_l2,
        m_sigma_cross = m_sigma_cross,
        min_density = convert(T, min_density),
        min_temperature = convert(T, min_temperature),
        min_m = convert(T, min_m),
        min_sigma = convert(T, min_sigma)
    )
end

# ---------------------------------------------------------------------------
# verify_structure hooks for SNOMHDPotential
# ---------------------------------------------------------------------------

function _verify_jvp_scale_floor(
        model::SNOMHDPotential{T}, ::AbstractVector, v::AbstractVector
) where {T}
    dsigma = field_view(v, model.layout, :sigma)
    return convert(T, _bracket_abs_bound(model.bracket, dsigma, model.V_hat))
end

function _verify_bracket(model::SNOMHDPotential{T}, atol::T, rtol::T) where {T}
    br = model.bracket
    sz_f = size(model.space.dynamical.m)
    sz_d = size(model.space.algebraic.phi)
    a = Matrix{T}(undef, sz_f...)
    b = Matrix{T}(undef, sz_f...)
    c = Matrix{T}(undef, sz_f...)
    d_dir = Matrix{T}(undef, sz_d...)
    _det_fill!(a, UInt64(0x736e6f5f62723031))
    _det_fill!(b, UInt64(0x736e6f5f62723032))
    _det_fill!(c, UInt64(0x736e6f5f62723033))
    _det_fill!(d_dir, UInt64(0x736e6f5f62723034))
    phi_pad = _pad_dirichlet!(Matrix{T}(undef, sz_f...), d_dir)

    t_abc = convert(T, trilinear_form(br, a, b, c))
    t_bca = convert(T, trilinear_form(br, b, c, a))
    t_cab = convert(T, trilinear_form(br, c, a, b))
    t_acb = convert(T, trilinear_form(br, a, c, b))
    t_aac = convert(T, trilinear_form(br, a, a, c))

    scale = max(abs(t_abc), abs(t_bca), abs(t_cab), abs(t_acb), one(T))
    cyc_err = max(abs(t_abc - t_bca), abs(t_abc - t_cab), abs(t_abc + t_acb), abs(t_aac))

    ones_f = ones(T, sz_f...)
    mass_cancel = abs(convert(T, trilinear_form(br, ones_f, a, phi_pad)))
    br_a_phi = bracket(br, a, phi_pad)
    mass_scale = max(convert(T, LinearAlgebra.norm(ones_f) * LinearAlgebra.norm(br_a_phi)),
        one(T))

    rel = max(cyc_err / scale, mass_cancel / mass_scale)
    ok = _check_tol(cyc_err, scale, atol, rtol) &&
         _check_tol(mass_cancel, mass_scale, atol, rtol)
    return ok, convert(T, rel)
end

function _verify_elliptic(
        model::SNOMHDPotential{T}, u::Vector{T}, atol::T, rtol::T
) where {T}
    lay = model.layout
    fs_d = model.space.algebraic.phi
    sz_d = size(fs_d)
    w = model.work

    m = field_view(u, lay, :m)
    zeta = field_view(u, lay, :zeta)
    phi = field_view(u, lay, :phi)

    # 1. Symmetry of S_m on deterministic Dirichlet fields
    a = Matrix{T}(undef, sz_d...)
    b = Matrix{T}(undef, sz_d...)
    _det_fill!(a, UInt64(0x736e6f5f656c3031))
    _det_fill!(b, UInt64(0x736e6f5f656c3032))
    Sa = Matrix{T}(undef, sz_d...)
    Sb = Matrix{T}(undef, sz_d...)
    _apply_S_m!(Sa, model, m, a, w; add = false)
    _apply_S_m!(Sb, model, m, b, w; add = false)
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

    # 2. Operator consistency of M_dir_mu with fs_dir.W_weighted (dR dZ / R)
    Ma = Matrix{T}(undef, sz_d...)
    _apply_mass!(Ma, w.tmp_d, model.M_R_dir_mu, model.M_Z_dir_T, a)
    ma_op = convert(T, LinearAlgebra.dot(a, Ma))
    a_q = fs_d.X0T * a * fs_d.Y0
    ma_quad = convert(T, sum(fs_d.W_weighted .* (a_q .* a_q)))
    md_abs = abs(ma_op - ma_quad)
    md_scale = max(abs(ma_op), abs(ma_quad), one(T))
    md_ok = _check_tol(md_abs, md_scale, atol, rtol)
    md_rel = md_abs / md_scale

    # 3. Elliptic constraint residual ||S_m * phi + M_dir_mu * zeta||
    Sphi = Matrix{T}(undef, sz_d...)
    Mzeta = Matrix{T}(undef, sz_d...)
    _apply_S_m!(Sphi, model, m, phi, w; add = false)
    _apply_mass!(Mzeta, w.tmp_d, model.M_R_dir_mu, model.M_Z_dir_T, zeta)
    constr_abs = convert(T, LinearAlgebra.norm(Sphi .+ Mzeta))
    constr_scale = max(
        convert(T, LinearAlgebra.norm(Sphi)),
        convert(T, LinearAlgebra.norm(Mzeta))
    )
    constr_ok = iszero(constr_scale) ? iszero(constr_abs) :
                _check_tol(constr_abs, constr_scale, atol, rtol)
    constr_rel = iszero(constr_scale) ? constr_abs : constr_abs / constr_scale

    ok = sym_ok && md_ok && constr_ok
    return ok, convert(T, max(sym_rel, md_rel, constr_rel))
end

function _verify_invariants(
        model::SNOMHDPotential{T}, u::Vector{T}, atol::T, rtol::T
) where {T}
    lay = model.layout
    fs_f = model.space.dynamical.m
    fs_d = model.space.algebraic.phi
    sz_f = size(fs_f)
    sz_d = size(fs_d)
    n = state_length(model)
    w = model.work

    m = field_view(u, lay, :m)
    sigma = field_view(u, lay, :sigma)
    phi = field_view(u, lay, :phi)

    # 1. Operator consistency against shared quadrature with 1/R measure and R-weighted S_m
    iu = invariants(model, u)
    m_q = fs_f.X0T * m * fs_f.Y0
    s_q = fs_f.X0T * sigma * fs_f.Y0
    p_R = fs_d.X1T * phi * fs_d.Y0
    p_Z = fs_d.X0T * phi * fs_d.Y1
    W_w = fs_f.W_weighted

    mass_quad = convert(T, sum(W_w .* m_q))
    sig_quad = convert(T, sum(W_w .* s_q))
    ml2_quad = convert(T, sum(W_w .* (m_q .* m_q)))
    sl2_quad = convert(T, sum(W_w .* (s_q .* s_q)))
    ms_quad = convert(T, sum(W_w .* (m_q .* s_q)))
    ke_quad = convert(
        T, inv(convert(T, 2)) * sum(m_q .* model.RW_u .* (p_R .* p_R .+ p_Z .* p_Z)))
    # Check kinetic energy against both quadrature R*m*|grad phi|^2 and M_free_mu mass consistency
    ke_cons_abs = abs(iu.kinetic_energy - ke_quad)
    ke_cons_scale = max(abs(iu.kinetic_energy), abs(ke_quad))
    ke_cons_ok = iszero(ke_cons_scale) ? iszero(ke_cons_abs) :
                 _check_tol(ke_cons_abs, ke_cons_scale, atol, rtol)
    ke_cons_rel = iszero(ke_cons_scale) ? ke_cons_abs : ke_cons_abs / ke_cons_scale

    m_cons_abs = abs(iu.mass - mass_quad)
    m_cons_scale = max(abs(iu.mass), abs(mass_quad), one(T))
    s_cons_abs = abs(iu.sigma_integral - sig_quad)
    s_cons_scale = max(abs(iu.sigma_integral), abs(sig_quad), one(T))
    ml2_cons_abs = abs(iu.m_l2 - ml2_quad)
    ml2_cons_scale = max(abs(iu.m_l2), abs(ml2_quad), one(T))
    sl2_cons_abs = abs(iu.sigma_l2 - sl2_quad)
    sl2_cons_scale = max(abs(iu.sigma_l2), abs(sl2_quad), one(T))
    ms_cons_abs = abs(iu.m_sigma_cross - ms_quad)
    ms_cons_scale = max(abs(iu.m_sigma_cross), abs(ms_quad), one(T))

    # 2. Semi-discrete rates from residual!(r, model, u)
    r = Vector{T}(undef, n)
    residual!(r, model, u)
    r_m = field_view(r, lay, :m)
    r_s = field_view(r, lay, :sigma)
    r_z = field_view(r, lay, :zeta)

    m_dot = Matrix{T}(undef, sz_f...)
    s_dot = Matrix{T}(undef, sz_f...)
    SimpleSplines.mass_solve!(m_dot, model.M_free_mu, r_m, w.work_free)
    SimpleSplines.mass_solve!(s_dot, model.M_free_mu, r_s, w.work_free)

    # Energy rate: dH/dt = dK/dt + dU/dt = (-phi' * r_z - 1/2 * phi' * S_{m_dot} * phi) + V_hat' * r_s
    S_mdot_phi = Matrix{T}(undef, sz_d...)
    _apply_S_m!(S_mdot_phi, model, m_dot, phi, w; add = false)
    term_z = convert(T, -LinearAlgebra.dot(phi, r_z))
    term_k = convert(T, -inv(convert(T, 2)) * LinearAlgebra.dot(phi, S_mdot_phi))
    term_u = convert(T, LinearAlgebra.dot(s_dot, model.V_load_mu))
    e_rate = abs(term_z + term_k + term_u)
    e_scale = max(
        abs(term_z) + abs(term_k) + abs(term_u),
        convert(T, LinearAlgebra.norm(phi) * LinearAlgebra.norm(r_z)),
        convert(T, LinearAlgebra.norm(model.V_hat) * LinearAlgebra.norm(r_s))
    )
    e_rate_ok = iszero(e_scale) ? iszero(e_rate) : _check_tol(e_rate, e_scale, atol, rtol)
    e_rate_rel = iszero(e_scale) ? e_rate : e_rate / e_scale

    # Mass and sigma_integral rates using iota_free_mu (catches 1/R drop in M_free_mu)
    m_rate = abs(convert(T, LinearAlgebra.dot(model.iota_free_mu, m_dot)))
    m_scale = max(
        convert(T, LinearAlgebra.norm(model.iota_free_mu) * LinearAlgebra.norm(m_dot)),
        convert(T, LinearAlgebra.norm(r_m))
    )
    m_rate_ok = iszero(m_scale) ? iszero(m_rate) : _check_tol(m_rate, m_scale, atol, rtol)
    m_rate_rel = iszero(m_scale) ? m_rate : m_rate / m_scale

    s_rate = abs(convert(T, LinearAlgebra.dot(model.iota_free_mu, s_dot)))
    s_scale = max(
        convert(T, LinearAlgebra.norm(model.iota_free_mu) * LinearAlgebra.norm(s_dot)),
        convert(T, LinearAlgebra.norm(r_s))
    )
    s_rate_ok = iszero(s_scale) ? iszero(s_rate) : _check_tol(s_rate, s_scale, atol, rtol)
    s_rate_rel = iszero(s_scale) ? s_rate : s_rate / s_scale

    # Quadratic Casimir rates
    two = convert(T, 2)
    ml2_rate = two * abs(convert(T, LinearAlgebra.dot(m, r_m)))
    ml2_scale = two * convert(T, LinearAlgebra.norm(m) * LinearAlgebra.norm(r_m))
    ml2_rate_ok = iszero(ml2_scale) ? iszero(ml2_rate) :
                  _check_tol(ml2_rate, ml2_scale, atol, rtol)
    ml2_rate_rel = iszero(ml2_scale) ? ml2_rate : ml2_rate / ml2_scale

    sl2_rate = two * abs(convert(T, LinearAlgebra.dot(sigma, r_s)))
    sl2_scale = two * convert(T, LinearAlgebra.norm(sigma) * LinearAlgebra.norm(r_s))
    sl2_rate_ok = iszero(sl2_scale) ? iszero(sl2_rate) :
                  _check_tol(sl2_rate, sl2_scale, atol, rtol)
    sl2_rate_rel = iszero(sl2_scale) ? sl2_rate : sl2_rate / sl2_scale

    ms_rate = abs(convert(T, LinearAlgebra.dot(sigma, r_m) + LinearAlgebra.dot(m, r_s)))
    ms_scale = convert(T,
        LinearAlgebra.norm(sigma) * LinearAlgebra.norm(r_m) +
        LinearAlgebra.norm(m) * LinearAlgebra.norm(r_s))
    ms_rate_ok = iszero(ms_scale) ? iszero(ms_rate) :
                 _check_tol(ms_rate, ms_scale, atol, rtol)
    ms_rate_rel = iszero(ms_scale) ? ms_rate : ms_rate / ms_scale

    all_ok = ke_cons_ok &&
             _check_tol(m_cons_abs, m_cons_scale, atol, rtol) &&
             _check_tol(s_cons_abs, s_cons_scale, atol, rtol) &&
             _check_tol(ml2_cons_abs, ml2_cons_scale, atol, rtol) &&
             _check_tol(sl2_cons_abs, sl2_cons_scale, atol, rtol) &&
             _check_tol(ms_cons_abs, ms_cons_scale, atol, rtol) &&
             e_rate_ok && m_rate_ok && s_rate_ok &&
             ml2_rate_ok && sl2_rate_ok && ms_rate_ok

    errs = (;
        energy = convert(T, max(ke_cons_rel, e_rate_rel)),
        mass = convert(T, max(m_cons_abs / m_cons_scale, m_rate_rel)),
        sigma_integral = convert(T, max(s_cons_abs / s_cons_scale, s_rate_rel)),
        m_l2 = convert(T, max(ml2_cons_abs / ml2_cons_scale, ml2_rate_rel)),
        sigma_l2 = convert(T, max(sl2_cons_abs / sl2_cons_scale, sl2_rate_rel)),
        m_sigma_cross = convert(T, max(ms_cons_abs / ms_cons_scale, ms_rate_rel))
    )
    return all_ok, errs
end

# ---------------------------------------------------------------------------
# Ideal single/multi-blob benchmark constructor (blob_sno_mhd)
# ---------------------------------------------------------------------------

function _parse_sno_blobs(blobs, ::Type{T}) where {T}
    if !(blobs isa Tuple || blobs isa AbstractVector)
        throw(ArgumentError(
            "blob_sno_mhd: blobs must be a Tuple or AbstractVector of 5-tuples, got $(typeof(blobs))"))
    end
    parsed = Vector{NTuple{5, T}}(undef, length(blobs))
    for (idx, b) in enumerate(blobs)
        if !(b isa Tuple) || length(b) != 5
            throw(ArgumentError(
                "blob_sno_mhd: each blob must be a 5-tuple (R_k, Z_k, w_k, A_n_k, A_T_k), got $(repr(b))"))
        end
        Rk, Zk, wk, Ank, ATk = b
        for x in (Rk, Zk, wk, Ank, ATk)
            if !(x isa Real) || x isa Bool || !isfinite(x)
                throw(ArgumentError(
                    "blob_sno_mhd: blob parameters must be finite Reals (not Bool), got $(repr(b))"))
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
                "blob_sno_mhd: blob parameters must be finite Reals representable in $T, got $(repr(b))"))
        end
        if w_T <= zero(T)
            throw(ArgumentError(
                "blob_sno_mhd: blob width w must be a finite positive Real in $T, got $(repr(wk))"))
        end
        parsed[idx] = (R_T, Z_T, w_T, An_T, AT_T)
    end
    return parsed
end

@doc raw"""
    blob_sno_mhd(model::SNOMHDPotential{T};
                 blobs = ((convert(T, 9.85), zero(T), convert(T, 0.08), one(T), convert(T, 20.0)),),
                 phi0 = zero(T)) -> Vector{T}

Construct a flat initial state vector for [`SNOMHDPotential`](@ref) representing one or more
Gaussian density and temperature blobs above the background `(n_bg, T_bg)`:

```math
n(R, Z) = n_{\mathrm{bg}} + \sum_k A_{n,k} \exp\!\Bigl(-\frac{(R - R_k)^2 + (Z - Z_k)^2}{2 w_k^2}\Bigr),
\quad
T(R, Z) = T_{\mathrm{bg}} + \sum_k A_{T,k} \exp\!\Bigl(-\frac{(R - R_k)^2 + (Z - Z_k)^2}{2 w_k^2}\Bigr),
```

with ``p = n T``, ``m = n R^2``, and ``\sigma = p R^{2\gamma}`` projected in
``L^2(\Omega, \mu)`` onto the `Free()` spline space, optional smooth interior streamfunction
perturbation `phi0` vanishing on ``\partial\Omega``, consistent vorticity
``\zeta = -\mathbb{M}_{\mu,\mathrm{dir}}^{-1}\mathbb{S}_m\hat{\Phi}``, and final elliptic
constraint enforcement via [`project_constraints!`](@ref).
"""
function blob_sno_mhd(
        model::SNOMHDPotential{T};
        blobs = ((
            convert(T, 9.85), zero(T), convert(T, 0.08), one(T), convert(T, 20.0)),),
        phi0 = zero(T)
) where {T}
    parsed = _parse_sno_blobs(blobs, T)
    if !(phi0 isa Real) || phi0 isa Bool || !isfinite(phi0)
        throw(ArgumentError(
            "blob_sno_mhd: phi0 must be a finite Real (not Bool), got $(repr(phi0))"))
    end
    phi0_T = convert(T, phi0)
    isfinite(phi0_T) || throw(ArgumentError(
        "blob_sno_mhd: phi0 must be a finite Real representable in $T, got $(repr(phi0))"))

    fs_f = model.space.dynamical.m
    fs_d = model.space.algebraic.phi
    lay = model.layout
    w = model.work
    R_q = model.R_q
    Z_q = model.Z_q
    W_w = fs_f.W_weighted
    Q_R, Q_Z = length(R_q), length(Z_q)

    n_bg = model.n_bg
    T_bg = model.T_bg
    exp_2g = convert(T, 2) * model.gamma
    two = convert(T, 2)

    m_load_q = Matrix{T}(undef, Q_R, Q_Z)
    s_load_q = Matrix{T}(undef, Q_R, Q_Z)
    for j in 1:Q_Z, i in 1:Q_R

        r = R_q[i]
        z = Z_q[j]
        n_val = n_bg
        T_val = T_bg
        for (Rk, Zk, wk, Ank, ATk) in parsed
            d2 = (r - Rk)^2 + (z - Zk)^2
            g = exp(-d2 / (two * wk * wk))
            n_val += Ank * g
            T_val += ATk * g
        end
        if !(isfinite(n_val) && n_val > zero(T))
            throw(ArgumentError(
                "blob_sno_mhd: density n(R, Z) must be strictly positive everywhere on the domain, got $n_val"))
        end
        if !(isfinite(T_val) && T_val > zero(T))
            throw(ArgumentError(
                "blob_sno_mhd: temperature T(R, Z) must be strictly positive everywhere on the domain, got $T_val"))
        end
        m_val = n_val * (r * r)
        s_val = (n_val * T_val) * (r^exp_2g)
        if !(isfinite(m_val) && isfinite(s_val))
            throw(ArgumentError(
                "blob_sno_mhd: blob state overflows $T at (R, Z) = ($r, $z)"))
        end
        m_load_q[i, j] = m_val * W_w[i, j]
        s_load_q[i, j] = s_val * W_w[i, j]
    end

    u = zeros(T, state_length(model))
    m_c = field_view(u, lay, :m)
    s_c = field_view(u, lay, :sigma)
    z_c = field_view(u, lay, :zeta)
    p_c = field_view(u, lay, :phi)

    SimpleSplines.mass_solve!(
        m_c, model.M_free_mu, fs_f.X0 * m_load_q * fs_f.Y0T, w.work_free)
    SimpleSplines.mass_solve!(
        s_c, model.M_free_mu, fs_f.X0 * s_load_q * fs_f.Y0T, w.work_free)

    if !iszero(phi0_T)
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
        # Consistent vorticity: M_dir_mu * zeta = -S_m * phi
        _apply_S_m!(w.tmp_d, model, m_c, p_c, w; add = false)
        @. w.tmp_d = -w.tmp_d
        SimpleSplines.mass_solve!(z_c, model.M_dir_mu, w.tmp_d, w.work_dir)
    end

    project_constraints!(u, model)
    return u
end
