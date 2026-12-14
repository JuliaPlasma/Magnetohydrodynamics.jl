# Coupled physics-based right preconditioner (MetriplecticMHDPreconditioner) backed by
# a tensor-product spectral Dirichlet Poisson solver with overflow-safe congruent diagonal density scaling
# and 1D R^3-weighted generalized-eigenpair viscous Schur preconditioning for JorekViscosity,
# plus allocation-free matrix-free PCG helper for MetriplecticMHDPotential,
# MetriplecticMHDClebsch, and MetriplecticMHDAugmentedClebsch project_constraints!.

# ---------------------------------------------------------------------------
# Overflow-safe congruent diagonal density scaling at interior Greville nodes
# ---------------------------------------------------------------------------

@inline function _mt_inv_sqrt_nR3(n_bg::T, R0::T) where {T}
    return (inv(sqrt(n_bg)) * inv(R0)) * inv(sqrt(R0))
end

@inline function _mt_apply_congruent_poisson!(
        out::Matrix{T},
        D::Matrix{T},
        tmp_ps::Matrix{T},
        ps,
        rhs::Matrix{T}
) where {T}
    @inbounds for idx in eachindex(tmp_ps, D, rhs)
        tmp_ps[idx] = D[idx] * rhs[idx]
    end
    if ps isa _DirichletPoisson2D
        _solve_dirichlet_poisson!(out, ps, tmp_ps)
    else
        PoissonSolvers.solve!(out, ps, tmp_ps)
    end
    @inbounds for idx in eachindex(out, D)
        out[idx] *= D[idx]
    end
    return out
end

function _mt_eval_congruent_scaling!(
        D_out::Matrix{T},
        tmp_nodes::Matrix{T},
        m_nodes::Matrix{T},
        E_R::SparseArrays.SparseMatrixCSC{T, Int},
        E_Z_T::SparseArrays.SparseMatrixCSC{T, Int},
        inv_R2_nodes::Vector{T},
        m_mat::AbstractMatrix,
        n_bg::T,
        density_exponent::T,
        inv_sqrt_nR3::T,
        fn::String
) where {T}
    LinearAlgebra.mul!(tmp_nodes, E_R, m_mat)
    LinearAlgebra.mul!(m_nodes, tmp_nodes, E_Z_T)
    neg_exp = -density_exponent
    nR_d, nZ_d = size(m_nodes)
    @inbounds for j in 1:nZ_d, i in 1:nR_d

        mv = m_nodes[i, j]
        nv = mv * inv_R2_nodes[i]
        if !(isfinite(nv) && nv > zero(T))
            throw(ArgumentError(
                "$fn: evaluated density n must be finite and strictly positive at interior Greville nodes, got $nv"))
        end
        # Divide nv / n_bg directly (avoiding inv(n_bg) overflow on Float32 subnormals).
        d_val = ((nv / n_bg)^neg_exp) * inv_sqrt_nR3
        if !(isfinite(d_val) && d_val > zero(T))
            throw(ArgumentError(
                "$fn: congruent density scaling overflowed or underflowed in $T for n = $nv"))
        end
        D_out[i, j] = d_val
    end
    return D_out
end

# ---------------------------------------------------------------------------
# Allocation-free matrix-free PCG core for metriplectic project_constraints!
# ---------------------------------------------------------------------------

@noinline function _prepare_mt_elliptic_core!(
        fs_f::_ScalarOps{T},
        RW_u::Matrix{T},
        n_bg::T,
        R0::T,
        w::_MetriplecticMHDWorkspace{T},
        pw::_MetriplecticPCGWorkspace{T},
        m::AbstractMatrix{T}
) where {T}
    LinearAlgebra.mul!(w.tmp_qR_f, fs_f.X0T, m)
    LinearAlgebra.mul!(w.m_q, w.tmp_qR_f, fs_f.Y0)
    m_q = w.m_q
    coeff_q = w.coeff_q
    @inbounds for idx in eachindex(m_q, RW_u, coeff_q)
        mv = m_q[idx]
        if !(isfinite(mv) && mv > zero(T))
            throw(ArgumentError(
                "project_constraints!: density m must be finite and strictly positive on the domain, got $mv"))
        end
        coeff_q[idx] = mv * RW_u[idx]
    end

    inv_sqrt_nR3 = _mt_inv_sqrt_nR3(n_bg, R0)
    density_exp = convert(T, 0.15)
    _mt_eval_congruent_scaling!(
        pw.D, pw.tmp_nodes, pw.m_nodes, pw.E_R, pw.E_Z_T, pw.inv_R2_nodes,
        m, n_bg, density_exp, inv_sqrt_nR3, "project_constraints!"
    )
    return nothing
end

@inline function _prepare_mt_elliptic!(
        g::_MetriplecticPotentialGeom{T},
        w::_MetriplecticMHDWorkspace{T},
        pw::_MetriplecticPCGWorkspace{T},
        m::AbstractMatrix{T}
) where {T}
    return _prepare_mt_elliptic_core!(g.fs_m, g.RW_u, g.n_bg, g.R0, w, pw, m)
end

@inline function _prepare_mt_elliptic!(
        g::_ClebschGeom{T},
        n_bg::T,
        R0::T,
        w::_MetriplecticMHDWorkspace{T},
        pw::_MetriplecticPCGWorkspace{T},
        m::AbstractMatrix{T}
) where {T}
    return _prepare_mt_elliptic_core!(g.fs_m, g.RW_u, n_bg, R0, w, pw, m)
end

@inline function _prepare_mt_elliptic!(
        model::_MetriplecticMHDModel{T}, m::AbstractMatrix{T}
) where {T}
    return _prepare_mt_elliptic_core!(
        model.geom.fs_m, model.geom.RW_u, model.n_bg, model.R0,
        model.work, model.pcg_work, m)
end

# One PCG pass on S_m phi = b, warm-started from phi. Returns whether the recursive residual
# reached the tolerance; false after maxiter iterations or at a preconditioner breakdown.
@noinline function _mt_pcg_pass!(
        phi::AbstractMatrix{T},
        fs_d::_ScalarOps{T},
        w::_MetriplecticMHDWorkspace{T},
        pw::_MetriplecticPCGWorkspace{T},
        maxiter::Int
) where {T}
    b = pw.rhs

    b_max = zero(T)
    @inbounds for idx in eachindex(b)
        ab = abs(b[idx])
        isfinite(ab) || throw(ArgumentError(
            "project_constraints!: elliptic right-hand side is non-finite"))
        if ab > b_max
            b_max = ab
        end
    end
    if iszero(b_max)
        fill!(phi, zero(T))
        return true
    end
    b_scale = _pcg_rhs_scale(b_max)

    phi_finite = true
    @inbounds for idx in eachindex(phi)
        if !isfinite(phi[idx])
            phi_finite = false
            break
        end
    end

    x = pw.phi_sol
    r = pw.r
    z = pw.z
    p = pw.p
    Ap = pw.Ap
    D = pw.D
    tmp_ps = pw.tmp_ps

    s_sq = zero(T)
    @inbounds for idx in eachindex(b)
        vb = b[idx] / b_scale
        s_sq += vb * vb
    end
    b_scaled_norm = sqrt(s_sq)
    tol_scaled = convert(T, 16) * eps(T) * b_scaled_norm

    use_phi = false
    if phi_finite
        # Scale the guess before applying S_m, so the residual is formed in the scaled system
        # also where phi and b are subnormal. The scale is a power of two, so an exact guess
        # stays exact.
        scaled_ok = true
        @inbounds for idx in eachindex(x, phi)
            xv = phi[idx] / b_scale
            if !isfinite(xv)
                scaled_ok = false
                break
            end
            x[idx] = xv
        end
        if scaled_ok
            _mt_apply_S_m_precomputed_ops!(Ap, fs_d, x, w)
            @inbounds for idx in eachindex(r, b, Ap)
                rv = b[idx] / b_scale - Ap[idx]
                if !isfinite(rv)
                    scaled_ok = false
                    break
                end
                r[idx] = rv
            end
        end
        if scaled_ok
            r0_scaled = convert(T, LinearAlgebra.norm(r))
            if isfinite(r0_scaled) && r0_scaled <= b_scaled_norm
                if r0_scaled <= tol_scaled
                    return true
                end
                use_phi = true
            end
        end
    end
    if !use_phi
        fill!(x, zero(T))
        @inbounds for idx in eachindex(r, b)
            rv = b[idx] / b_scale
            isfinite(rv) || throw(ArgumentError(
                "project_constraints!: elliptic right-hand side is non-finite"))
            r[idx] = rv
        end
    end

    _mt_apply_congruent_poisson!(z, D, tmp_ps, pw.poisson_solver, r)
    rz = convert(T, LinearAlgebra.dot(r, z))
    if !(isfinite(rz) && rz > zero(T))
        throw(ArgumentError(
            "project_constraints!: elliptic preconditioner failed SPD check"))
    end
    copyto!(p, z)

    converged = false
    for k in 1:maxiter
        _mt_apply_S_m_precomputed_ops!(Ap, fs_d, p, w)
        pAp = convert(T, LinearAlgebra.dot(p, Ap))
        if !(isfinite(pAp) && pAp > zero(T))
            throw(ArgumentError(
                "project_constraints!: elliptic operator S_m is not symmetric positive definite"))
        end
        α = rz / pAp
        if !isfinite(α)
            throw(ArgumentError(
                "project_constraints!: PCG encountered non-finite step size"))
        end
        @inbounds for idx in eachindex(x, p, r, Ap)
            x[idx] += α * p[idx]
            r[idx] -= α * Ap[idx]
        end
        r_norm = convert(T, LinearAlgebra.norm(r))
        if !isfinite(r_norm)
            throw(ArgumentError(
                "project_constraints!: PCG residual became non-finite"))
        end
        if r_norm <= tol_scaled
            converged = true
            break
        end
        k == maxiter && break
        _mt_apply_congruent_poisson!(z, D, tmp_ps, pw.poisson_solver, r)
        rz_new = convert(T, LinearAlgebra.dot(r, z))
        if !(isfinite(rz_new) && rz_new > zero(T))
            break
        end
        β = rz_new / rz
        @inbounds for idx in eachindex(p, z)
            p[idx] = z[idx] + β * p[idx]
        end
        rz = rz_new
    end

    @inbounds for idx in eachindex(phi, x)
        phi[idx] = x[idx] * b_scale
    end
    return converged
end

# Two PCG passes: the second restarts from the true residual of the first. It continues a first
# pass that stopped at maxiter or at a breakdown, and it removes the drift between the recursive
# and the true residual of a first pass that converged. Throws when the second pass does not
# reach its tolerance.
@noinline function _mt_pcg_solve_core!(
        phi::AbstractMatrix{T},
        fs_d::_ScalarOps{T},
        w::_MetriplecticMHDWorkspace{T},
        pw::_MetriplecticPCGWorkspace{T};
        maxiter::Int = max(200, 2 * length(pw.rhs))
) where {T}
    _mt_pcg_pass!(phi, fs_d, w, pw, maxiter)
    _mt_pcg_pass!(phi, fs_d, w, pw, maxiter) || _throw_pcg_not_converged(maxiter)
    return nothing
end

@inline function _mt_pcg_solve!(
        phi::AbstractMatrix{T},
        g::Union{_MetriplecticPotentialGeom{T}, _ClebschGeom{T}},
        w::_MetriplecticMHDWorkspace{T},
        pw::_MetriplecticPCGWorkspace{T}
) where {T}
    return _mt_pcg_solve_core!(phi, g.fs_dir, w, pw)
end

@inline function _mt_pcg_solve!(
        phi::AbstractMatrix{T}, model::_MetriplecticMHDModel{T}
) where {T}
    return _mt_pcg_solve_core!(phi, model.geom.fs_dir, model.work, model.pcg_work)
end

@noinline function _mt_pot_project_constraints!(
        u::AbstractVector{T},
        lay::FieldLayout{4, 3, 1},
        g::_MetriplecticPotentialGeom{T},
        w::_MetriplecticMHDWorkspace{T},
        pw::_MetriplecticPCGWorkspace{T},
        pin_m::Bool,
        pin_st::Bool
) where {T}
    m = field_view(u, lay, :m)
    stilde = field_view(u, lay, :stilde)
    varpi = field_view(u, lay, :varpi)
    phi = field_view(u, lay, :phi)

    # Validate inputs BEFORE mutating u.
    @inbounds for idx in eachindex(varpi)
        isfinite(varpi[idx]) || throw(ArgumentError(
            "project_constraints!: varpi contains non-finite entries"))
    end
    @inbounds for idx in eachindex(stilde)
        isfinite(stilde[idx]) || throw(ArgumentError(
            "project_constraints!: stilde contains non-finite entries"))
    end
    if pin_m
        @inbounds for idx in eachindex(m)
            isfinite(m[idx]) || throw(ArgumentError(
                "project_constraints!: density m contains non-finite entries"))
        end
        copyto!(w.tmp_f, m)
        _mt_pin_boundary!(w.tmp_f, g.m_lift)
        _prepare_mt_elliptic!(g, w, pw, w.tmp_f)
    else
        _prepare_mt_elliptic!(g, w, pw, m)
    end

    # Canonical vorticity RHS: S_m * phi = +M_dir_mu * varpi
    _apply_mass!(pw.rhs, w.tmp_d, g.M_R_dir_mu, g.M_Z_dir_T, varpi)
    _mt_pcg_solve!(phi, g, w, pw)
    pin_m && _mt_pin_boundary!(m, g.m_lift)
    pin_st && _mt_pin_boundary!(stilde, g.st_lift)
    return u
end

function _metriplectic_project_constraints!(
        u::AbstractVector{T}, model::MetriplecticMHDPotential{T}
) where {T}
    return _mt_pot_project_constraints!(
        u, model.layout, model.geom, model.work, model.pcg_work,
        _metriplectic_pin_wall_m(model), _metriplectic_pin_wall_stilde(model))
end

@noinline function _mt_clebsch_project_constraints!(
        u::AbstractVector{T},
        lay::FieldLayout{5, 4, 1},
        g::_ClebschGeom{T},
        n_bg::T,
        R0::T,
        w::_MetriplecticMHDWorkspace{T},
        pw::_MetriplecticPCGWorkspace{T}
) where {T}
    m = field_view(u, lay, :m)
    stilde = field_view(u, lay, :stilde)
    alpha = field_view(u, lay, :alpha)
    lambda = field_view(u, lay, :lambda)
    phi = field_view(u, lay, :phi)

    # Validate inputs BEFORE mutating u.
    for (fname, fview) in ((:stilde, stilde), (:alpha, alpha), (:lambda, lambda))
        @inbounds for idx in eachindex(fview)
            isfinite(fview[idx]) || throw(ArgumentError(
                "project_constraints!: $fname contains non-finite entries"))
        end
    end
    _prepare_mt_elliptic!(g, n_bg, R0, w, pw, m)

    _bracket_ops!(w.br_acc, g.br_ops, m, alpha)
    _bracket_ops!(w.br_out, g.br_ops, stilde, lambda)
    nR_d, nZ_d = size(pw.rhs)
    @inbounds for j in 1:nZ_d, i in 1:nR_d

        pw.rhs[i, j] = w.br_acc[i + 1, j + 1] + w.br_out[i + 1, j + 1]
    end
    _mt_pcg_solve!(phi, g, w, pw)
    return u
end

function _metriplectic_project_constraints!(
        u::AbstractVector{T}, model::MetriplecticMHDClebsch{T}
) where {T}
    return _mt_clebsch_project_constraints!(
        u, model.layout, model.geom, model.n_bg, model.R0, model.work, model.pcg_work)
end

@noinline function _mt_aug_project_constraints!(
        u::AbstractVector{T},
        lay::FieldLayout{9, 8, 1},
        g::_ClebschGeom{T},
        n_bg::T,
        R0::T,
        w::_MetriplecticMHDWorkspace{T},
        pw::_MetriplecticPCGWorkspace{T},
        pin_m::Bool,
        pin_st::Bool
) where {T}
    m = field_view(u, lay, :m)
    stilde = field_view(u, lay, :stilde)
    a = field_view(u, lay, :a)
    b = field_view(u, lay, :b)
    alpha = field_view(u, lay, :alpha)
    lambda = field_view(u, lay, :lambda)
    pi_a = field_view(u, lay, :pi_a)
    pi_b = field_view(u, lay, :pi_b)
    phi = field_view(u, lay, :phi)

    # Validate inputs BEFORE mutating u.
    for (fname, fview) in ((:stilde, stilde), (:a, a), (:b, b),
        (:alpha, alpha), (:lambda, lambda), (:pi_a, pi_a), (:pi_b, pi_b))
        @inbounds for idx in eachindex(fview)
            isfinite(fview[idx]) || throw(ArgumentError(
                "project_constraints!: $fname contains non-finite entries"))
        end
    end
    if pin_m
        @inbounds for idx in eachindex(m)
            isfinite(m[idx]) || throw(ArgumentError(
                "project_constraints!: density m contains non-finite entries"))
        end
        copyto!(w.tmp_f, m)
        _mt_pin_boundary!(w.tmp_f, g.m_lift)
        _prepare_mt_elliptic!(g, n_bg, R0, w, pw, w.tmp_f)
        _bracket_ops!(w.br_acc, g.br_ops, w.tmp_f, alpha)
    else
        _prepare_mt_elliptic!(g, n_bg, R0, w, pw, m)
        _bracket_ops!(w.br_acc, g.br_ops, m, alpha)
    end
    if pin_st
        copyto!(w.tmp_f2, stilde)
        _mt_pin_boundary!(w.tmp_f2, g.st_lift)
        _bracket_ops!(w.br_out, g.br_ops, w.tmp_f2, lambda)
    else
        _bracket_ops!(w.br_out, g.br_ops, stilde, lambda)
    end
    @inbounds for idx in eachindex(w.br_acc, w.br_out)
        w.br_acc[idx] += w.br_out[idx]
    end
    _bracket_ops!(w.br_out, g.br_ops, a, pi_a)
    @inbounds for idx in eachindex(w.br_acc, w.br_out)
        w.br_acc[idx] += w.br_out[idx]
    end
    _bracket_ops!(w.br_out, g.br_ops, b, pi_b)
    @inbounds for idx in eachindex(w.br_acc, w.br_out)
        w.br_acc[idx] += w.br_out[idx]
    end
    nR_d, nZ_d = size(pw.rhs)
    @inbounds for j in 1:nZ_d, i in 1:nR_d

        pw.rhs[i, j] = w.br_acc[i + 1, j + 1]
    end
    _mt_pcg_solve!(phi, g, w, pw)
    pin_m && _mt_pin_boundary!(m, g.m_lift)
    pin_st && _mt_pin_boundary!(stilde, g.st_lift)
    return u
end

function _metriplectic_project_constraints!(
        u::AbstractVector{T}, model::MetriplecticMHDAugmentedClebsch{T}
) where {T}
    return _mt_aug_project_constraints!(
        u, model.layout, model.geom, model.n_bg, model.R0, model.work, model.pcg_work,
        _metriplectic_pin_wall_m(model), _metriplectic_pin_wall_stilde(model))
end

# ---------------------------------------------------------------------------
# MetriplecticMHDPreconditioner struct, constructor, refresh!, and apply!
# ---------------------------------------------------------------------------

struct _MetriplecticPrecondWorkspace{T, WF, WD}
    work_free::WF
    work_dir::WD
    tmp_nodes::Matrix{T}
    m_nodes::Matrix{T}
    m_mid::Matrix{T}
    D_trial::Matrix{T}
    tmp_d::Matrix{T}
    tmp_d2::Matrix{T}
    phi_sol::Matrix{T}
    tmp_f::Matrix{T}
    tmp_f2::Matrix{T}
    tmp_f3::Matrix{T}
end

@inline function _mt_solve_pinned_mass_block!(
        z_f::AbstractMatrix{T},
        r_f::AbstractMatrix{T},
        inv_c::T,
        M_R_free_mu::SparseArrays.SparseMatrixCSC{T, Int},
        M_Z_free_T::SparseArrays.SparseMatrixCSC{T, Int},
        M_dir_mu::SimpleSplines.KroneckerMass{T, 2},
        w::_MetriplecticPrecondWorkspace{T}
) where {T}
    nR_f, nZ_f = size(r_f)
    nR_d = nR_f - 2
    nZ_d = nZ_f - 2

    tmp_f = w.tmp_f
    fill!(tmp_f, zero(T))
    @inbounds for j in 1:nZ_f
        tmp_f[1, j] = r_f[1, j] * inv_c
        tmp_f[nR_f, j] = r_f[nR_f, j] * inv_c
    end
    @inbounds for i in 2:(nR_f - 1)
        tmp_f[i, 1] = r_f[i, 1] * inv_c
        tmp_f[i, nZ_f] = r_f[i, nZ_f] * inv_c
    end

    _apply_mass!(w.tmp_f2, w.tmp_f3, M_R_free_mu, M_Z_free_T, tmp_f)
    tmp_d = w.tmp_d
    @inbounds for j in 1:nZ_d, i in 1:nR_d

        tmp_d[i, j] = r_f[i + 1, j + 1] - w.tmp_f2[i + 1, j + 1]
    end
    SimpleSplines.mass_solve!(w.tmp_d2, M_dir_mu, tmp_d, w.work_dir)

    @inbounds for j in 1:nZ_f
        z_f[1, j] = tmp_f[1, j]
        z_f[nR_f, j] = tmp_f[nR_f, j]
    end
    @inbounds for i in 2:(nR_f - 1)
        z_f[i, 1] = tmp_f[i, 1]
        z_f[i, nZ_f] = tmp_f[i, nZ_f]
    end
    @inbounds for j in 1:nZ_d, i in 1:nR_d

        z_f[i + 1, j + 1] = w.tmp_d2[i, j]
    end
    return z_f
end

struct _MetriplecticViscousSchurData{T, MV <: SimpleSplines.KroneckerMass{T, 2}, WV}
    lamR::Vector{T}
    lamZ::Vector{T}
    VR::Matrix{T}
    VRT::Matrix{T}
    VZ::Matrix{T}
    VZT::Matrix{T}
    M_R_r3::SparseArrays.SparseMatrixCSC{T, Int}
    K_R_r3::SparseArrays.SparseMatrixCSC{T, Int}
    K_Z_dir_T::SparseArrays.SparseMatrixCSC{T, Int}
    M_V_dir::MV
    jorek_terms::Vector{Tuple{T, Int}}
    R0::T
    tmp_spec::Matrix{T}
    hat::Matrix{T}
    B_phi::Matrix{T}
    u_cur::Matrix{T}
    u_next::Matrix{T}
    tmp_d1::Matrix{T}
    tmp_d2::Matrix{T}
    tmp_d3::Matrix{T}
    work_V::WV
end

function _collect_mt_jorek_terms!(terms::Vector{Tuple{T, Int}}, d::JorekViscosity{T}) where {T}
    iszero(d.eta) || push!(terms, (d.eta, d.order))
    return terms
end

function _collect_mt_jorek_terms!(
        terms::Vector{Tuple{T, Int}}, c::CompositeDissipation
) where {T}
    for op in c.operators
        _collect_mt_jorek_terms!(terms, op)
    end
    return terms
end

_collect_mt_jorek_terms!(terms::Vector{Tuple{T, Int}}, ::Any) where {T} = terms

function _build_mt_viscous_schur_data(
        model::MetriplecticMHDPotential{T}, jorek_terms::Vector{Tuple{T, Int}}
) where {T}
    fs_d = model.space.algebraic.phi
    _, qZ_d = SimpleSplines.quadratures(fs_d.quadrature)
    M_R_r3, K_R_r3, K_Z_dir, K_Z_dir_T, M_V_dir = _build_mt_r3_dir_operators(fs_d)

    M_R_r3_d = Matrix{Float64}(M_R_r3)
    K_R_r3_d = Matrix{Float64}(K_R_r3)
    M_Z_d = Matrix{Float64}(SimpleSplines.mass_matrix(qZ_d))
    K_Z_d = Matrix{Float64}(K_Z_dir)

    egR = LinearAlgebra.eigen(
        LinearAlgebra.Symmetric(K_R_r3_d), LinearAlgebra.Symmetric(M_R_r3_d))
    egZ = LinearAlgebra.eigen(
        LinearAlgebra.Symmetric(K_Z_d), LinearAlgebra.Symmetric(M_Z_d))
    lamR = T[convert(T, v) for v in egR.values]
    lamZ = T[convert(T, v) for v in egZ.values]
    if !(all(v -> isfinite(v) && v > zero(T), lamR) &&
         all(v -> isfinite(v) && v > zero(T), lamZ))
        throw(ArgumentError(
            "MetriplecticMHDPreconditioner: 1D R^3-weighted viscous Schur eigenpairs are not strictly positive"))
    end

    VR = Matrix{T}(egR.vectors)
    VRT = Matrix{T}(transpose(VR))
    VZ = Matrix{T}(egZ.vectors)
    VZT = Matrix{T}(transpose(VZ))

    nR_d, nZ_d = size(fs_d)
    wv = SimpleSplines.mass_workspace(M_V_dir, T)
    return _MetriplecticViscousSchurData{T, typeof(M_V_dir), typeof(wv)}(
        lamR, lamZ, VR, VRT, VZ, VZT,
        M_R_r3, K_R_r3, K_Z_dir_T, M_V_dir, jorek_terms, model.R0,
        Matrix{T}(undef, nR_d, nZ_d),
        Matrix{T}(undef, nR_d, nZ_d),
        Matrix{T}(undef, nR_d, nZ_d),
        Matrix{T}(undef, nR_d, nZ_d),
        Matrix{T}(undef, nR_d, nZ_d),
        Matrix{T}(undef, nR_d, nZ_d),
        Matrix{T}(undef, nR_d, nZ_d),
        Matrix{T}(undef, nR_d, nZ_d),
        wv
    )
end

function _mt_apply_viscous_schur_B!(
        out::Matrix{T},
        vd::_MetriplecticViscousSchurData{T},
        M_R_dir_mu::SparseArrays.SparseMatrixCSC{T, Int},
        M_Z_dir_T::SparseArrays.SparseMatrixCSC{T, Int},
        phi::AbstractMatrix{T},
        c::T
) where {T}
    fill!(out, zero(T))
    for (eta_m, k_m) in vd.jorek_terms
        _mt_apply_A1_power!(
            vd.u_cur, phi, k_m, vd.M_R_r3, vd.K_R_r3, M_Z_dir_T, vd.K_Z_dir_T,
            vd.M_V_dir, vd.tmp_d1, vd.tmp_d2, vd.work_V)
        _apply_mass!(vd.u_next, vd.tmp_d1, M_R_dir_mu, M_Z_dir_T, vd.u_cur)
        _mt_apply_A1T_power!(
            vd.tmp_d2, vd.u_next, k_m, vd.M_R_r3, vd.K_R_r3, M_Z_dir_T, vd.K_Z_dir_T,
            vd.M_V_dir, vd.tmp_d1, vd.tmp_d3, vd.work_V)
        c_eta = c * eta_m
        @inbounds for idx in eachindex(out, vd.tmp_d2)
            out[idx] += c_eta * vd.tmp_d2[idx]
        end
    end
    return out
end

@doc raw"""
    MetriplecticMHDPreconditioner(model::Union{MetriplecticMHDPotential{T},
                                               MetriplecticMHDClebsch{T},
                                               MetriplecticMHDAugmentedClebsch{T}};
                                  density_exponent = convert(T, 0.15))

Coupled physics-based right preconditioner for [`MetriplecticMHDPotential`](@ref),
[`MetriplecticMHDClebsch`](@ref), and [`MetriplecticMHDAugmentedClebsch`](@ref) under
[`DiscreteGradient`](@ref), [`ImplicitMidpoint`](@ref), single-stage
[`GaussLegendreRK`](@ref)`(1)` and both substeps of [`MetriplecticStrangSplitting`](@ref)
(Jacobian scaling ``c = \Delta t / 2`` of the step or substep being solved); `refresh!` throws
`ArgumentError` for `GaussLegendreRK(s)` with ``s \ge 2``. The five-argument `refresh!`
evaluates the density scaling ``D`` at the iterate ``x`` for [`DiscreteGradient`](@ref),
`GaussLegendreRK(1)` and both substeps of [`MetriplecticStrangSplitting`](@ref), and at the
midpoint ``(u_{\mathrm{prev}} + x)/2`` for [`ImplicitMidpoint`](@ref).

Applies exact `SimpleSplines.KroneckerMass` inverses ``\mathbb{M}_{\mu,\mathrm{free}}^{-1}``
to the `Free()` dynamical fields (or upper-triangular pinned-boundary mass+BC inverses on
any field whose diffusive or conductive channel activates boundary pinning under
`wall_bc === :dirichlet`) and ``\mathbb{M}_{\mu,\mathrm{dir}}^{-1}`` to ``\varpi`` (when
present). In the inviscid or non-JOREK potential regime, inverts the coupled ``(\varpi, \Phi)``
elliptic block ``\mathbb{S}_m \hat{\Phi} - \mathbb{M}_{\mu,\mathrm{dir}} \hat{\varpi} = 0``
via the symmetric positive definite congruent density-scaled operator

```math
P_\Phi = D\,\mathbb{K}_0^{-1}\,D, \qquad
D_{ij} = \Bigl(\frac{n_{ij}}{n_{\mathrm{bg}}}\Bigr)^{-\gamma_p} (n_{\mathrm{bg}} R_0^3)^{-1/2},
```

backed by a tensor-product spectral Dirichlet Poisson solver on `b_dir`, yielding
``z_\Phi = P_\Phi (r_\varpi - r_\Phi / c)`` for [`MetriplecticMHDPotential`](@ref) and
diagonal elliptic solve ``z_\Phi = -P_\Phi (r_\Phi / c)`` for [`MetriplecticMHDClebsch`](@ref)
and [`MetriplecticMHDAugmentedClebsch`](@ref). When [`JorekViscosity`](@ref) is active on
[`MetriplecticMHDPotential`](@ref) (standalone or inside [`CompositeDissipation`](@ref)),
precomputes 1D ``R^3``-weighted generalized eigenpairs ``(K_{R,R^3}, M_{R,R^3})`` and
``(K_Z, M_Z)`` on `b_dir` and inverts the viscous Schur complement
``(\mathbb{S}_m + c\,\mathbb{B}_\eta)`` via ``\tilde{D}_{ij} = (n_{ij} / n_{\mathrm{bg}})^{-\gamma_p}``
wrapping the spectral inverse, followed by exact back-substitution
``z_\varpi = \mathbb{M}_{\mu,\mathrm{dir}}^{-1}(r_\varpi - c\,\mathbb{B}_\eta z_\Phi)``.
On [`MetriplecticMHDClebsch`](@ref) and [`MetriplecticMHDAugmentedClebsch`](@ref), no viscous
Schur complement is built (`visc_data === nothing`), so the elliptic block uses the diagonal
congruent operator ``-P_\Phi (r_\Phi / c)``; stiff higher-order [`JorekViscosity`](@ref)
(`order >= 2`) on [`MetriplecticMHDAugmentedClebsch`](@ref) may therefore require direct
`LUFactorization()` or smaller ``\Delta t``.

Implements three-argument `GeometricSolvers.refresh!(P, u, c)`, five-argument
`GeometricSolvers.refresh!(P, prob, x, Fx, p)`, and zero-allocation
`GeometricSolvers.apply_preconditioner!(z, P, r)` on `Vector{T}` and `SubArray` column
views. One instance belongs to one task.
"""
mutable struct MetriplecticMHDPreconditioner{
    T,
    M <: _MetriplecticMHDModel{T},
    MF <: SimpleSplines.KroneckerMass{T, 2},
    MD <: SimpleSplines.KroneckerMass{T, 2},
    WK <: _MetriplecticPrecondWorkspace{T},
    VD <: Union{Nothing, _MetriplecticViscousSchurData{T}}
}
    model::M
    density_exponent::T
    inv_sqrt_nR3::T
    M_free_mu::MF
    M_dir_mu::MD
    poisson_solver::_DirichletPoisson2D{T}
    E_R::SparseArrays.SparseMatrixCSC{T, Int}
    E_Z_T::SparseArrays.SparseMatrixCSC{T, Int}
    inv_R2_nodes::Vector{T}
    D::Matrix{T}
    c::T
    ready::Bool
    pin_wall_m::Bool
    pin_wall_stilde::Bool
    work::WK
    visc_data::VD
end

function MetriplecticMHDPreconditioner(
        model::_MetriplecticMHDModel{T};
        density_exponent = convert(T, 0.15)
) where {T}
    if !(density_exponent isa Real) || density_exponent isa Bool ||
       !isfinite(density_exponent)
        throw(ArgumentError(
            "MetriplecticMHDPreconditioner: density_exponent must be a finite Real (not Bool), got $(repr(density_exponent))"))
    end
    gamma_p = convert(T, density_exponent)
    isfinite(gamma_p) || throw(ArgumentError(
        "MetriplecticMHDPreconditioner: density_exponent must be a finite Real representable in $T, got $(repr(density_exponent))"))

    fs_f = model.space.dynamical.m
    fs_d = model.space.algebraic.phi
    b_free = SimpleSplines.basis(fs_f)
    b_dir = SimpleSplines.basis(fs_d)

    M_free_mu = model.M_free_mu
    M_dir_mu = model.M_dir_mu
    ps = _build_dirichlet_poisson_2d(b_dir)
    E_R = model.pcg_work.E_R
    E_Z_T = model.pcg_work.E_Z_T
    inv_R2_nodes = model.pcg_work.inv_R2_nodes

    nR_f, nZ_f = size(b_free)
    nR_d, nZ_d = size(b_dir)
    wf = SimpleSplines.mass_workspace(M_free_mu, T)
    wd = SimpleSplines.mass_workspace(M_dir_mu, T)
    work = _MetriplecticPrecondWorkspace{T, typeof(wf), typeof(wd)}(
        wf,
        wd,
        Matrix{T}(undef, nR_d, nZ_f),
        Matrix{T}(undef, nR_d, nZ_d),
        Matrix{T}(undef, nR_f, nZ_f),
        Matrix{T}(undef, nR_d, nZ_d),
        Matrix{T}(undef, nR_d, nZ_d),
        Matrix{T}(undef, nR_d, nZ_d),
        Matrix{T}(undef, nR_d, nZ_d),
        Matrix{T}(undef, nR_f, nZ_f),
        Matrix{T}(undef, nR_f, nZ_f),
        Matrix{T}(undef, nR_f, nZ_f)
    )
    inv_sqrt_nR3 = _mt_inv_sqrt_nR3(model.n_bg, model.R0)
    if !(isfinite(inv_sqrt_nR3) && inv_sqrt_nR3 > zero(T))
        throw(ArgumentError(
            "MetriplecticMHDPreconditioner: congruent density scale (n_bg * R0^3)^(-1/2) overflows or underflows $T"))
    end
    D = ones(T, nR_d, nZ_d)
    pin_wall_m = _metriplectic_pin_wall_m(model)
    pin_wall_stilde = _metriplectic_pin_wall_stilde(model)
    visc_data = if model isa MetriplecticMHDPotential
        jorek_terms = _collect_mt_jorek_terms!(Tuple{T, Int}[], model.dissipation)
        isempty(jorek_terms) ? nothing :
        _build_mt_viscous_schur_data(model, jorek_terms)
    else
        nothing
    end

    return MetriplecticMHDPreconditioner{
        T, typeof(model), typeof(M_free_mu), typeof(M_dir_mu),
        typeof(work), typeof(visc_data)
    }(
        model, gamma_p, inv_sqrt_nR3, M_free_mu, M_dir_mu, ps,
        E_R, E_Z_T, inv_R2_nodes, D, zero(T), false, pin_wall_m, pin_wall_stilde,
        work, visc_data
    )
end

Base.eltype(::MetriplecticMHDPreconditioner{T}) where {T} = T
Base.eltype(::Type{<:MetriplecticMHDPreconditioner{T}}) where {T} = T

@noinline function _throw_mt_pc_c(c, ::Type{T}) where {T}
    throw(ArgumentError(
        "refresh!: c must be a finite positive Real representable in $T (not Bool), got $(repr(c))"))
end

@noinline function _throw_mt_pc_alias()
    throw(ArgumentError("apply_preconditioner!: z must not alias r"))
end

@noinline function GeometricSolvers.refresh!(
        pc::MetriplecticMHDPreconditioner{T}, u::AbstractVector, c
) where {T}
    n = state_length(pc.model)
    _check_pc_vec("refresh!", "u", u, n, T)
    if !(c isa Real) || c isa Bool || !isfinite(c) || c <= 0
        _throw_mt_pc_c(c, T)
    end
    c_T = convert(T, c)
    if !isfinite(c_T) || c_T <= zero(T) || !isfinite(inv(c_T))
        _throw_mt_pc_c(c, T)
    end

    m_mat = field_view(u, pc.model.layout, :m)
    w = pc.work
    scale_D = pc.visc_data === nothing ? pc.inv_sqrt_nR3 : one(T)
    _mt_eval_congruent_scaling!(
        w.D_trial, w.tmp_nodes, w.m_nodes, pc.E_R, pc.E_Z_T, pc.inv_R2_nodes,
        m_mat, pc.model.n_bg, pc.density_exponent, scale_D, "refresh!"
    )
    copyto!(pc.D, w.D_trial)
    pc.c = c_T
    pc.ready = true
    return nothing
end

@noinline function GeometricSolvers.refresh!(
        pc::MetriplecticMHDPreconditioner{T}, prob, x::AbstractVector, Fx, p
) where {T}
    if !(hasproperty(p, :model) && hasproperty(p, :u_prev) && hasproperty(p, :dt))
        _throw_pc_params()
    end
    p.model === pc.model || _throw_pc_model_mismatch()
    _check_one_stage_pc("MetriplecticMHDPreconditioner", p)

    dt = p.dt
    if !(dt isa Real) || dt isa Bool || !isfinite(dt) || dt <= 0
        _throw_pc_dt(dt, T)
    end
    dt_T = convert(T, dt)
    half = inv(convert(T, 2))
    c = dt_T * half
    if !isfinite(c) || c <= zero(T) || !isfinite(inv(c))
        _throw_pc_dt(dt, T)
    end

    u_prev = p.u_prev
    u_prev isa AbstractVector || _throw_pc_params()
    n = state_length(pc.model)
    _check_pc_vec("refresh!", "x", x, n, T)
    _check_pc_vec("refresh!", "u_prev", u_prev, n, T)

    lay = pc.model.layout
    w = pc.work
    m_x = field_view(x, lay, :m)
    scale_D = pc.visc_data === nothing ? pc.inv_sqrt_nR3 : one(T)
    # Each residual named here applies S_m at m_next = x; the ImplicitMidpoint one at m_mid.
    if p isa _DiscreteGradientParams || p isa _GaussRKParams{1} ||
       p isa _StrangSubstepParams
        _mt_eval_congruent_scaling!(
            w.D_trial, w.tmp_nodes, w.m_nodes, pc.E_R, pc.E_Z_T, pc.inv_R2_nodes,
            m_x, pc.model.n_bg, pc.density_exponent, scale_D, "refresh!"
        )
    else
        m_prev = field_view(u_prev, lay, :m)
        m_mid = w.m_mid
        @inbounds for idx in eachindex(m_mid, m_prev, m_x)
            m_mid[idx] = half * m_prev[idx] + half * m_x[idx]
        end
        _mt_eval_congruent_scaling!(
            w.D_trial, w.tmp_nodes, w.m_nodes, pc.E_R, pc.E_Z_T, pc.inv_R2_nodes,
            m_mid, pc.model.n_bg, pc.density_exponent, scale_D, "refresh!"
        )
    end

    copyto!(pc.D, w.D_trial)
    pc.c = c
    pc.ready = true
    return nothing
end

@noinline function _apply_mt_pot_precond_inviscid!(
        z::AbstractVector{T},
        r::AbstractVector{T},
        lay::FieldLayout{4, 3, 1},
        g::_MetriplecticPotentialGeom{T},
        ps::_DirichletPoisson2D{T},
        D::Matrix{T},
        c::T,
        pin_wall_m::Bool,
        pin_wall_stilde::Bool,
        w::_MetriplecticPrecondWorkspace{T}
) where {T}
    inv_c = inv(c)

    r_m = field_view(r, lay, :m)
    r_st = field_view(r, lay, :stilde)
    r_vp = field_view(r, lay, :varpi)
    r_p = field_view(r, lay, :phi)

    z_m = field_view(z, lay, :m)
    z_st = field_view(z, lay, :stilde)
    z_vp = field_view(z, lay, :varpi)
    z_p = field_view(z, lay, :phi)

    if pin_wall_m
        _mt_solve_pinned_mass_block!(
            z_m, r_m, inv_c, g.M_R_free_mu, g.M_Z_free_T, g.M_dir_mu, w)
    else
        SimpleSplines.mass_solve!(z_m, g.M_free_mu, r_m, w.work_free)
    end
    if pin_wall_stilde
        _mt_solve_pinned_mass_block!(
            z_st, r_st, inv_c, g.M_R_free_mu, g.M_Z_free_T, g.M_dir_mu, w)
    else
        SimpleSplines.mass_solve!(z_st, g.M_free_mu, r_st, w.work_free)
    end

    tmp_d = w.tmp_d
    phi_sol = w.phi_sol
    SimpleSplines.mass_solve!(z_vp, g.M_dir_mu, r_vp, w.work_dir)

    # Coupled (varpi, phi) block elimination with canonical sign:
    # M_dir_mu * z_vp = r_vp,  -c * (S_m * z_phi - M_dir_mu * z_vp) = r_phi
    # => S_m * z_phi = r_vp - r_phi / c => z_phi = D * K0^(-1) * D * (r_vp - r_phi / c).
    @inbounds for idx in eachindex(tmp_d, D, r_vp, r_p)
        tmp_d[idx] = D[idx] * (r_vp[idx] - inv_c * r_p[idx])
    end
    _solve_dirichlet_poisson!(phi_sol, ps, tmp_d)
    @inbounds for idx in eachindex(z_p, D, phi_sol)
        z_p[idx] = D[idx] * phi_sol[idx]
    end
    return z
end

@noinline function _apply_mt_pot_precond_viscous!(
        z::AbstractVector{T},
        r::AbstractVector{T},
        lay::FieldLayout{4, 3, 1},
        g::_MetriplecticPotentialGeom{T},
        D::Matrix{T},
        c::T,
        pin_wall_m::Bool,
        pin_wall_stilde::Bool,
        w::_MetriplecticPrecondWorkspace{T},
        vd::_MetriplecticViscousSchurData{T}
) where {T}
    inv_c = inv(c)

    r_m = field_view(r, lay, :m)
    r_st = field_view(r, lay, :stilde)
    r_vp = field_view(r, lay, :varpi)
    r_p = field_view(r, lay, :phi)

    z_m = field_view(z, lay, :m)
    z_st = field_view(z, lay, :stilde)
    z_vp = field_view(z, lay, :varpi)
    z_p = field_view(z, lay, :phi)

    if pin_wall_m
        _mt_solve_pinned_mass_block!(
            z_m, r_m, inv_c, g.M_R_free_mu, g.M_Z_free_T, g.M_dir_mu, w)
    else
        SimpleSplines.mass_solve!(z_m, g.M_free_mu, r_m, w.work_free)
    end
    if pin_wall_stilde
        _mt_solve_pinned_mass_block!(
            z_st, r_st, inv_c, g.M_R_free_mu, g.M_Z_free_T, g.M_dir_mu, w)
    else
        SimpleSplines.mass_solve!(z_st, g.M_free_mu, r_st, w.work_free)
    end

    tmp_d = w.tmp_d
    phi_sol = w.phi_sol
    # Viscous Schur block elimination for active JorekViscosity:
    # (S_m + c * B_eta) * z_phi = r_vp - r_phi / c,
    # z_vp = M_dir_mu^{-1} * (r_vp - c * B_eta * z_phi).
    @inbounds for idx in eachindex(tmp_d, D, r_vp, r_p)
        tmp_d[idx] = D[idx] * (r_vp[idx] - inv_c * r_p[idx])
    end
    LinearAlgebra.mul!(vd.tmp_spec, vd.VRT, tmp_d)
    LinearAlgebra.mul!(vd.hat, vd.tmp_spec, vd.VZ)

    n_bg_64 = Float64(g.n_bg)
    c_64 = Float64(c)
    R0_2 = Float64(vd.R0) * Float64(vd.R0)
    lamR = vd.lamR
    lamZ = vd.lamZ
    hat = vd.hat
    terms = vd.jorek_terms
    nR_d, nZ_d = size(hat)
    @inbounds for j in 1:nZ_d
        lz = Float64(lamZ[j])
        for i in 1:nR_d
            mu = Float64(lamR[i]) + lz
            denom = n_bg_64 * mu
            mu2 = mu * mu
            r2_mu = R0_2 * mu
            r4_mu2 = r2_mu * r2_mu
            for (eta_m, k_m) in terms
                term = (c_64 * Float64(eta_m)) * mu2
                for _ in 2:k_m
                    term *= r4_mu2
                end
                denom += term
            end
            hat[i, j] = convert(T, Float64(hat[i, j]) / denom)
        end
    end
    LinearAlgebra.mul!(vd.tmp_spec, vd.VR, hat)
    LinearAlgebra.mul!(phi_sol, vd.tmp_spec, vd.VZT)
    @inbounds for idx in eachindex(z_p, D, phi_sol)
        z_p[idx] = D[idx] * phi_sol[idx]
    end

    _mt_apply_viscous_schur_B!(
        vd.B_phi, vd, g.M_R_dir_mu, g.M_Z_dir_T, z_p, c)
    @inbounds for idx in eachindex(tmp_d, r_vp, vd.B_phi)
        tmp_d[idx] = r_vp[idx] - vd.B_phi[idx]
    end
    SimpleSplines.mass_solve!(z_vp, g.M_dir_mu, tmp_d, w.work_dir)
    return z
end

function _apply_metriplectic_precond!(
        z::AbstractVector{T},
        pc::MetriplecticMHDPreconditioner{T, <:MetriplecticMHDPotential{T}},
        r::AbstractVector{T}
) where {T}
    model = pc.model
    vd = pc.visc_data
    if vd === nothing
        return _apply_mt_pot_precond_inviscid!(
            z, r, model.layout, model.geom, pc.poisson_solver,
            pc.D, pc.c, pc.pin_wall_m, pc.pin_wall_stilde, pc.work)
    else
        return _apply_mt_pot_precond_viscous!(
            z, r, model.layout, model.geom,
            pc.D, pc.c, pc.pin_wall_m, pc.pin_wall_stilde, pc.work, vd)
    end
end

# Diagonal congruent elliptic block for Clebsch models:
# -c * S_m * z_phi = r_phi => z_phi = -D * K0^(-1) * D * (r_phi / c).
@inline function _mt_apply_clebsch_elliptic_block!(
        z_p::AbstractMatrix{T},
        r_p::AbstractMatrix{T},
        D::Matrix{T},
        inv_c::T,
        tmp_d::Matrix{T},
        phi_sol::Matrix{T},
        ps::_DirichletPoisson2D{T}
) where {T}
    @inbounds for idx in eachindex(tmp_d, D, r_p)
        tmp_d[idx] = -D[idx] * (inv_c * r_p[idx])
    end
    _solve_dirichlet_poisson!(phi_sol, ps, tmp_d)
    @inbounds for idx in eachindex(z_p, D, phi_sol)
        z_p[idx] = D[idx] * phi_sol[idx]
    end
    return z_p
end

@noinline function _apply_mt_clebsch_precond_core!(
        z::AbstractVector{T},
        r::AbstractVector{T},
        lay::FieldLayout{5, 4, 1},
        M_free_mu::SimpleSplines.KroneckerMass{T, 2},
        ps::_DirichletPoisson2D{T},
        D::Matrix{T},
        c::T,
        w::_MetriplecticPrecondWorkspace{T}
) where {T}
    inv_c = inv(c)

    SimpleSplines.mass_solve!(
        field_view(z, lay, :m), M_free_mu, field_view(r, lay, :m), w.work_free)
    SimpleSplines.mass_solve!(
        field_view(z, lay, :stilde), M_free_mu, field_view(r, lay, :stilde), w.work_free)
    SimpleSplines.mass_solve!(
        field_view(z, lay, :alpha), M_free_mu, field_view(r, lay, :alpha), w.work_free)
    SimpleSplines.mass_solve!(
        field_view(z, lay, :lambda), M_free_mu, field_view(r, lay, :lambda), w.work_free)

    _mt_apply_clebsch_elliptic_block!(
        field_view(z, lay, :phi), field_view(r, lay, :phi),
        D, inv_c, w.tmp_d, w.phi_sol, ps)
    return z
end

function _apply_metriplectic_precond!(
        z::AbstractVector{T},
        pc::MetriplecticMHDPreconditioner{T, <:MetriplecticMHDClebsch{T}},
        r::AbstractVector{T}
) where {T}
    return _apply_mt_clebsch_precond_core!(
        z, r, pc.model.layout, pc.M_free_mu, pc.poisson_solver, pc.D, pc.c, pc.work)
end

@noinline function _apply_mt_aug_precond_core!(
        z::AbstractVector{T},
        r::AbstractVector{T},
        lay::FieldLayout{9, 8, 1},
        M_R_free_mu::SparseArrays.SparseMatrixCSC{T, Int},
        M_Z_free_T::SparseArrays.SparseMatrixCSC{T, Int},
        M_free_mu::SimpleSplines.KroneckerMass{T, 2},
        M_dir_mu::SimpleSplines.KroneckerMass{T, 2},
        ps::_DirichletPoisson2D{T},
        D::Matrix{T},
        c::T,
        pin_wall_m::Bool,
        pin_wall_stilde::Bool,
        w::_MetriplecticPrecondWorkspace{T}
) where {T}
    inv_c = inv(c)

    r_m = field_view(r, lay, :m)
    r_st = field_view(r, lay, :stilde)
    z_m = field_view(z, lay, :m)
    z_st = field_view(z, lay, :stilde)

    if pin_wall_m
        _mt_solve_pinned_mass_block!(
            z_m, r_m, inv_c, M_R_free_mu, M_Z_free_T, M_dir_mu, w)
    else
        SimpleSplines.mass_solve!(z_m, M_free_mu, r_m, w.work_free)
    end
    if pin_wall_stilde
        _mt_solve_pinned_mass_block!(
            z_st, r_st, inv_c, M_R_free_mu, M_Z_free_T, M_dir_mu, w)
    else
        SimpleSplines.mass_solve!(z_st, M_free_mu, r_st, w.work_free)
    end
    SimpleSplines.mass_solve!(
        field_view(z, lay, :a), M_free_mu, field_view(r, lay, :a), w.work_free)
    SimpleSplines.mass_solve!(
        field_view(z, lay, :b), M_free_mu, field_view(r, lay, :b), w.work_free)
    SimpleSplines.mass_solve!(
        field_view(z, lay, :alpha), M_free_mu, field_view(r, lay, :alpha), w.work_free)
    SimpleSplines.mass_solve!(
        field_view(z, lay, :lambda), M_free_mu, field_view(r, lay, :lambda), w.work_free)
    SimpleSplines.mass_solve!(
        field_view(z, lay, :pi_a), M_free_mu, field_view(r, lay, :pi_a), w.work_free)
    SimpleSplines.mass_solve!(
        field_view(z, lay, :pi_b), M_free_mu, field_view(r, lay, :pi_b), w.work_free)

    _mt_apply_clebsch_elliptic_block!(
        field_view(z, lay, :phi), field_view(r, lay, :phi),
        D, inv_c, w.tmp_d, w.phi_sol, ps)
    return z
end

function _apply_metriplectic_precond!(
        z::AbstractVector{T},
        pc::MetriplecticMHDPreconditioner{T, <:MetriplecticMHDAugmentedClebsch{T}},
        r::AbstractVector{T}
) where {T}
    model = pc.model
    return _apply_mt_aug_precond_core!(
        z, r, model.layout, model.M_R_free_mu, model.M_Z_free_T,
        pc.M_free_mu, pc.M_dir_mu, pc.poisson_solver, pc.D, pc.c,
        pc.pin_wall_m, pc.pin_wall_stilde, pc.work)
end

@noinline function GeometricSolvers.apply_preconditioner!(
        z::AbstractVector, pc::MetriplecticMHDPreconditioner{T}, r::AbstractVector
) where {T}
    pc.ready || _throw_pc_not_refreshed()
    n = state_length(pc.model)
    _check_pc_vec("apply_preconditioner!", "z", z, n, T)
    _check_pc_vec("apply_preconditioner!", "r", r, n, T)
    _arrays_alias(z, r) && _throw_mt_pc_alias()
    return _apply_metriplectic_precond!(z, pc, r)
end
