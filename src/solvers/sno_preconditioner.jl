# Coupled SNO-MHD right preconditioner (SNOMHDPreconditioner) backed by
# PoissonSolvers.PoissonSolverSpline with congruent diagonal density scaling,
# plus allocation-free matrix-free PCG helper for SNOMHDPotential project_constraints!.

# ---------------------------------------------------------------------------
# Congruent diagonal density scaling at interior Greville nodes
# ---------------------------------------------------------------------------

function _eval_congruent_scaling!(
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
    inv_nbg = inv(n_bg)
    neg_exp = -density_exponent
    nR_d, nZ_d = size(m_nodes)
    @inbounds for j in 1:nZ_d, i in 1:nR_d

        mv = m_nodes[i, j]
        nv = mv * inv_R2_nodes[i]
        if !(isfinite(nv) && nv > zero(T))
            throw(ArgumentError(
                "$fn: evaluated density n must be finite and strictly positive at interior Greville nodes, got $nv"))
        end
        d_val = ((nv * inv_nbg)^neg_exp) * inv_sqrt_nR3
        if !(isfinite(d_val) && d_val > zero(T))
            throw(ArgumentError(
                "$fn: congruent density scaling overflowed or underflowed in $T for n = $nv"))
        end
        D_out[i, j] = d_val
    end
    return D_out
end

# ---------------------------------------------------------------------------
# Allocation-free matrix-free PCG helper for SNOMHDPotential project_constraints!
# ---------------------------------------------------------------------------

function _sno_project_constraints!(u::AbstractVector{T}, model::SNOMHDPotential{T}) where {T}
    lay = model.layout
    w = model.work
    pw = model.pcg_work
    fs_f = model.space.dynamical.m

    m = field_view(u, lay, :m)
    zeta = field_view(u, lay, :zeta)
    phi = field_view(u, lay, :phi)

    # Validate zeta finiteness and m strict positivity on shared quadrature BEFORE mutating u.
    @inbounds for idx in eachindex(zeta)
        isfinite(zeta[idx]) || throw(ArgumentError(
            "project_constraints!: zeta contains non-finite entries"))
    end

    LinearAlgebra.mul!(w.tmp_qR_f, fs_f.X0T, m)
    LinearAlgebra.mul!(w.m_q, w.tmp_qR_f, fs_f.Y0)
    m_q = w.m_q
    RW_u = model.RW_u
    coeff_q = w.coeff_q
    @inbounds for idx in eachindex(m_q, RW_u, coeff_q)
        mv = m_q[idx]
        if !(isfinite(mv) && mv > zero(T))
            throw(ArgumentError(
                "project_constraints!: density m must be finite and strictly positive on the domain, got $mv"))
        end
        coeff_q[idx] = mv * RW_u[idx]
    end

    # Also validate Greville-node density positivity and compute congruent scaling D.
    inv_sqrt_nR3 = inv(sqrt(model.n_bg * (model.R0 * model.R0 * model.R0)))
    density_exp = convert(T, 0.15)
    LinearAlgebra.mul!(pw.tmp_nodes, pw.E_R, m)
    LinearAlgebra.mul!(pw.m_nodes, pw.tmp_nodes, pw.E_Z_T)
    inv_nbg = inv(model.n_bg)
    neg_exp = -density_exp
    nR_d, nZ_d = size(pw.m_nodes)
    @inbounds for j in 1:nZ_d, i in 1:nR_d

        mv = pw.m_nodes[i, j]
        if !(isfinite(mv) && mv > zero(T))
            throw(ArgumentError(
                "project_constraints!: density m must be finite and strictly positive on the domain, got $mv"))
        end
        nv = mv * pw.inv_R2_nodes[i]
        d_val = ((nv * inv_nbg)^neg_exp) * inv_sqrt_nR3
        if !(isfinite(d_val) && d_val > zero(T))
            throw(ArgumentError(
                "project_constraints!: congruent density scaling overflowed or underflowed in $T"))
        end
        pw.D[i, j] = d_val
    end

    # RHS: b = -M_dir_mu * zeta
    _apply_mass!(pw.rhs, w.tmp_d, model.M_R_dir_mu, model.M_Z_dir_T, zeta)
    @inbounds for idx in eachindex(pw.rhs)
        pw.rhs[idx] = -pw.rhs[idx]
    end

    b = pw.rhs
    b_max = zero(T)
    @inbounds for idx in eachindex(b)
        ab = abs(b[idx])
        isnan(ab) && throw(ArgumentError(
            "project_constraints!: elliptic right-hand side is non-finite"))
        if ab > b_max
            b_max = ab
        end
    end
    if iszero(b_max)
        fill!(phi, zero(T))
        return u
    end

    # Choose initial guess: reuse phi if finite and improves residual over zero, else start at 0.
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

    b_norm = convert(T, LinearAlgebra.norm(b))
    tol_abs = convert(T, 16) * eps(T) * b_norm

    if phi_finite
        copyto!(x, phi)
        _apply_S_m_precomputed!(Ap, model, x, w)
        @inbounds for idx in eachindex(r, b, Ap)
            r[idx] = b[idx] - Ap[idx]
        end
        r0_norm = convert(T, LinearAlgebra.norm(r))
        if !isfinite(r0_norm) || r0_norm > b_norm
            fill!(x, zero(T))
            copyto!(r, b)
            r0_norm = b_norm
        end
    else
        fill!(x, zero(T))
        copyto!(r, b)
        r0_norm = b_norm
    end

    if r0_norm <= tol_abs
        copyto!(phi, x)
        return u
    end

    # Scale residual by b_max during PCG to prevent overflow/underflow in dot products.
    inv_s = inv(b_max)
    @inbounds for idx in eachindex(r, x)
        r[idx] *= inv_s
        x[idx] *= inv_s
    end
    tol_scaled = tol_abs * inv_s

    # z = D * K0^(-1) * D * r
    @inbounds for idx in eachindex(tmp_ps, D, r)
        tmp_ps[idx] = D[idx] * r[idx]
    end
    PoissonSolvers.solve!(z, pw.poisson_solver, tmp_ps)
    @inbounds for idx in eachindex(z, D)
        z[idx] *= D[idx]
    end
    rz = convert(T, LinearAlgebra.dot(r, z))
    if !(isfinite(rz) && rz > zero(T))
        throw(ArgumentError(
            "project_constraints!: elliptic preconditioner failed SPD check"))
    end
    copyto!(p, z)

    maxiter = max(200, 2 * length(b))
    for k in 1:maxiter
        _apply_S_m_precomputed!(Ap, model, p, w)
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
        if r_norm <= tol_scaled || k == maxiter
            break
        end
        @inbounds for idx in eachindex(tmp_ps, D, r)
            tmp_ps[idx] = D[idx] * r[idx]
        end
        PoissonSolvers.solve!(z, pw.poisson_solver, tmp_ps)
        @inbounds for idx in eachindex(z, D)
            z[idx] *= D[idx]
        end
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
        phi[idx] = x[idx] * b_max
    end
    return u
end

# ---------------------------------------------------------------------------
# SNOMHDPreconditioner struct, constructor, refresh!, and apply_preconditioner!
# ---------------------------------------------------------------------------

struct _SNOMHDPrecondWorkspace{T, WF, WD}
    work_free::WF
    work_dir::WD
    tmp_nodes::Matrix{T}
    m_nodes::Matrix{T}
    m_mid::Matrix{T}
    D_trial::Matrix{T}
    rhs_phi::Matrix{T}
    tmp_d::Matrix{T}
    phi_sol::Matrix{T}
end

@doc raw"""
    SNOMHDPreconditioner(model::SNOMHDPotential{T};
                         density_exponent = convert(T, 0.15))

Coupled physics-based right preconditioner for [`SNOMHDPotential`](@ref) under both
[`ImplicitMidpoint`](@ref) and [`DiscreteGradient`](@ref) (with Jacobian scaling
``c = \Delta t / 2``).

Applies exact `SimpleSplines.KroneckerMass` inverses ``\mathbb{M}_{\mu,\mathrm{free}}^{-1}``
to ``(m, \sigma)`` and ``\mathbb{M}_{\mu,\mathrm{dir}}^{-1}`` to ``\zeta``, and inverts the
coupled elliptic ``\Phi`` block using the symmetric positive definite congruent density-scaled
preconditioner

```math
P_\Phi = D\,\mathbb{K}_0^{-1}\,D, \qquad
D_{ij} = \Bigl(\frac{n_{ij}}{n_{\mathrm{bg}}}\Bigr)^{-\gamma_p} (n_{\mathrm{bg}} R_0^3)^{-1/2},
```

where ``\mathbb{K}_0^{-1}`` is applied via `PoissonSolvers.PoissonSolverSpline` on `b_dir`
and ``n_{ij} = m(R_i, Z_j) / R_i^2`` is evaluated at the interior Greville nodes
`SimpleSplines.nodes(b_dir)` during `GeometricSolvers.refresh!`.

Implements both three-argument `GeometricSolvers.refresh!(P, u, c)` and five-argument
`GeometricSolvers.refresh!(P, prob, x, Fx, p)`, plus zero-allocation
`GeometricSolvers.apply_preconditioner!(z, P, r)` on `Vector{T}` and `SubArray` column views.
One instance belongs to one task.
"""
mutable struct SNOMHDPreconditioner{
    T,
    M <: SNOMHDPotential{T},
    MF <: SimpleSplines.KroneckerMass{T, 2},
    MD <: SimpleSplines.KroneckerMass{T, 2},
    PS,
    WK <: _SNOMHDPrecondWorkspace{T}
}
    model::M
    density_exponent::T
    inv_sqrt_nR3::T
    M_free_mu::MF
    M_dir_mu::MD
    poisson_solver::PS
    E_R::SparseArrays.SparseMatrixCSC{T, Int}
    E_Z_T::SparseArrays.SparseMatrixCSC{T, Int}
    inv_R2_nodes::Vector{T}
    D::Matrix{T}
    c::T
    ready::Bool
    work::WK
end

function SNOMHDPreconditioner(
        model::SNOMHDPotential{T};
        @nospecialize(density_exponent = convert(T, 0.15))
) where {T}
    if !(density_exponent isa Real) || density_exponent isa Bool ||
       !isfinite(density_exponent)
        throw(ArgumentError(
            "SNOMHDPreconditioner: density_exponent must be a finite Real (not Bool), got $(repr(density_exponent))"))
    end
    gamma_p = convert(T, density_exponent)
    isfinite(gamma_p) || throw(ArgumentError(
        "SNOMHDPreconditioner: density_exponent must be a finite Real representable in $T, got $(repr(density_exponent))"))

    fs_f = model.space.dynamical.m
    fs_d = model.space.algebraic.phi
    b_free = SimpleSplines.basis(fs_f)
    b_dir = SimpleSplines.basis(fs_d)
    qR_f, qZ_f = SimpleSplines.quadratures(fs_f.quadrature)
    qR_d, qZ_d = SimpleSplines.quadratures(fs_d.quadrature)

    M_free_mu = SimpleSplines.KroneckerMass(
        SimpleSplines.BandedMass(
            SparseArrays.SparseMatrixCSC{T, Int}(
            SimpleSplines.weighted_matrix(qR_f, inv, 0, 0))),
        SimpleSplines.mass_operator(qZ_f)
    )
    M_dir_mu = SimpleSplines.KroneckerMass(
        SimpleSplines.BandedMass(
            SparseArrays.SparseMatrixCSC{T, Int}(
            SimpleSplines.weighted_matrix(qR_d, inv, 0, 0))),
        SimpleSplines.mass_operator(qZ_d)
    )

    ps = PoissonSolvers.PoissonSolverSpline(b_dir)
    bR_f, bZ_f = SimpleSplines.bases(b_free)
    bR_d, bZ_d = SimpleSplines.bases(b_dir)
    R_nodes_d = collect(T, SimpleSplines.nodes(bR_d))
    Z_nodes_d = collect(T, SimpleSplines.nodes(bZ_d))
    E_R = _build_1d_collocation(bR_f, R_nodes_d)
    E_Z_T = SparseArrays.SparseMatrixCSC{T, Int}(
        transpose(_build_1d_collocation(bZ_f, Z_nodes_d)))
    inv_R2_nodes = T[inv(r * r) for r in R_nodes_d]

    nR_f, nZ_f = size(b_free)
    nR_d, nZ_d = size(b_dir)
    wf = SimpleSplines.mass_workspace(M_free_mu, T)
    wd = SimpleSplines.mass_workspace(M_dir_mu, T)
    work = _SNOMHDPrecondWorkspace{T, typeof(wf), typeof(wd)}(
        wf,
        wd,
        Matrix{T}(undef, nR_d, nZ_f),
        Matrix{T}(undef, nR_d, nZ_d),
        Matrix{T}(undef, nR_f, nZ_f),
        Matrix{T}(undef, nR_d, nZ_d),
        Matrix{T}(undef, nR_d, nZ_d),
        Matrix{T}(undef, nR_d, nZ_d),
        Matrix{T}(undef, nR_d, nZ_d)
    )
    inv_sqrt_nR3 = inv(sqrt(model.n_bg * (model.R0 * model.R0 * model.R0)))
    D = ones(T, nR_d, nZ_d)

    return SNOMHDPreconditioner{
        T, typeof(model), typeof(M_free_mu), typeof(M_dir_mu), typeof(ps), typeof(work)
    }(
        model, gamma_p, inv_sqrt_nR3, M_free_mu, M_dir_mu, ps,
        E_R, E_Z_T, inv_R2_nodes, D, zero(T), false, work
    )
end

Base.eltype(::SNOMHDPreconditioner{T}) where {T} = T
Base.eltype(::Type{<:SNOMHDPreconditioner{T}}) where {T} = T

@noinline function _throw_sno_pc_c(@nospecialize(c), ::Type{T}) where {T}
    throw(ArgumentError(
        "refresh!: c must be a finite positive Real representable in $T (not Bool), got $(repr(c))"))
end

@noinline function _throw_sno_pc_alias()
    throw(ArgumentError("apply_preconditioner!: z must not alias r"))
end

function GeometricSolvers.refresh!(
        pc::SNOMHDPreconditioner{T}, u::AbstractVector, c
) where {T}
    n = state_length(pc.model)
    _check_pc_vec("refresh!", "u", u, n, T)
    if !(c isa Real) || c isa Bool || !isfinite(c) || c <= 0
        _throw_sno_pc_c(c, T)
    end
    c_T = convert(T, c)
    if !isfinite(c_T) || c_T <= zero(T)
        _throw_sno_pc_c(c, T)
    end

    m_mat = field_view(u, pc.model.layout, :m)
    w = pc.work
    _eval_congruent_scaling!(
        w.D_trial, w.tmp_nodes, w.m_nodes, pc.E_R, pc.E_Z_T, pc.inv_R2_nodes,
        m_mat, pc.model.n_bg, pc.density_exponent, pc.inv_sqrt_nR3, "refresh!"
    )
    copyto!(pc.D, w.D_trial)
    pc.c = c_T
    pc.ready = true
    return nothing
end

function GeometricSolvers.refresh!(
        pc::SNOMHDPreconditioner{T}, prob, x::AbstractVector, Fx, p
) where {T}
    if !(hasproperty(p, :model) && hasproperty(p, :u_prev) && hasproperty(p, :dt))
        _throw_pc_params()
    end
    p.model === pc.model || _throw_pc_model_mismatch()

    dt = p.dt
    if !(dt isa Real) || dt isa Bool || !isfinite(dt) || dt <= 0
        _throw_pc_dt(dt, T)
    end
    dt_T = convert(T, dt)
    half = inv(convert(T, 2))
    c = dt_T * half
    if !isfinite(c) || c <= zero(T)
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
    if p isa _DiscreteGradientParams
        # DiscreteGradient evaluates F_phi at endpoint m_next = m(x).
        _eval_congruent_scaling!(
            w.D_trial, w.tmp_nodes, w.m_nodes, pc.E_R, pc.E_Z_T, pc.inv_R2_nodes,
            m_x, pc.model.n_bg, pc.density_exponent, pc.inv_sqrt_nR3, "refresh!"
        )
    else
        m_prev = field_view(u_prev, lay, :m)
        m_mid = w.m_mid
        @inbounds for idx in eachindex(m_mid, m_prev, m_x)
            m_mid[idx] = half * m_prev[idx] + half * m_x[idx]
        end
        _eval_congruent_scaling!(
            w.D_trial, w.tmp_nodes, w.m_nodes, pc.E_R, pc.E_Z_T, pc.inv_R2_nodes,
            m_mid, pc.model.n_bg, pc.density_exponent, pc.inv_sqrt_nR3, "refresh!"
        )
    end

    copyto!(pc.D, w.D_trial)
    pc.c = c
    pc.ready = true
    return nothing
end

function _apply_sno_precond!(
        z::AbstractVector{T},
        pc::SNOMHDPreconditioner{T},
        r::AbstractVector{T}
) where {T}
    lay = pc.model.layout
    w = pc.work
    inv_c = inv(pc.c)

    r_m = field_view(r, lay, :m)
    r_s = field_view(r, lay, :sigma)
    r_z = field_view(r, lay, :zeta)
    r_p = field_view(r, lay, :phi)

    z_m = field_view(z, lay, :m)
    z_s = field_view(z, lay, :sigma)
    z_z = field_view(z, lay, :zeta)
    z_p = field_view(z, lay, :phi)

    SimpleSplines.mass_solve!(z_m, pc.M_free_mu, r_m, w.work_free)
    SimpleSplines.mass_solve!(z_s, pc.M_free_mu, r_s, w.work_free)
    SimpleSplines.mass_solve!(z_z, pc.M_dir_mu, r_z, w.work_dir)

    # Coupled (zeta, phi) block elimination:
    # M_dir_mu * z_zeta = r_zeta, -c * M_dir_mu * z_zeta - c * S_m * z_phi = r_phi
    # => S_m * z_phi = -(r_zeta + r_phi / c) => z_phi = -D * K0^(-1) * D * (r_zeta + r_phi / c).
    D = pc.D
    tmp_d = w.tmp_d
    phi_sol = w.phi_sol
    @inbounds for idx in eachindex(tmp_d, D, r_z, r_p)
        tmp_d[idx] = -D[idx] * (r_z[idx] + inv_c * r_p[idx])
    end
    PoissonSolvers.solve!(phi_sol, pc.poisson_solver, tmp_d)
    @inbounds for idx in eachindex(z_p, D, phi_sol)
        z_p[idx] = D[idx] * phi_sol[idx]
    end
    return z
end

function GeometricSolvers.apply_preconditioner!(
        z::AbstractVector, pc::SNOMHDPreconditioner{T}, r::AbstractVector
) where {T}
    pc.ready || _throw_pc_not_refreshed()
    n = state_length(pc.model)
    _check_pc_vec("apply_preconditioner!", "z", z, n, T)
    _check_pc_vec("apply_preconditioner!", "r", r, n, T)
    _arrays_alias(z, r) && _throw_sno_pc_alias()

    all_zero = true
    @inbounds for i in eachindex(r)
        ri = r[i]
        if !isfinite(ri)
            fill!(z, T(NaN))
            return z
        end
        if !iszero(ri)
            all_zero = false
        end
    end
    if all_zero
        fill!(z, zero(T))
        return z
    end
    return _apply_sno_precond!(z, pc, r)
end
