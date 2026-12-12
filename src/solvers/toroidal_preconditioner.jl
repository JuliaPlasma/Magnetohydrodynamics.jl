# Coupled axisymmetric toroidal MHD right preconditioner (ToroidalMHDPreconditioner) backed by
# a tensor-product spectral Dirichlet Poisson solver with congruent diagonal density scaling,
# pinned-boundary mass+BC inversion, and 1D R^3-weighted viscous Schur preconditioning,
# plus allocation-free matrix-free PCG helper for toroidal MHD project_constraints!.

# ---------------------------------------------------------------------------
# Congruent diagonal density scaling at interior Greville nodes
# ---------------------------------------------------------------------------

@inline function _inv_sqrt_nR3(n_bg::T, R0::T) where {T}
    return (inv(sqrt(n_bg)) * inv(R0)) * inv(sqrt(R0))
end

@inline function _apply_congruent_poisson!(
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
# Allocation-free matrix-free PCG core for toroidal MHD project_constraints!
# ---------------------------------------------------------------------------

@noinline function _prepare_toroidal_elliptic!(
        g::_ToroidalGeom{T},
        w::_ToroidalMHDWorkspace{T},
        pw::_ToroidalPCGWorkspace{T},
        m::AbstractMatrix{T}
) where {T}
    fs_f = g.fs_free

    LinearAlgebra.mul!(w.tmp_qR_f, fs_f.X0T, m)
    LinearAlgebra.mul!(w.m_q, w.tmp_qR_f, fs_f.Y0)
    m_q = w.m_q
    RW_u = g.RW_u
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
    inv_sqrt_nR3 = _inv_sqrt_nR3(g.n_bg, g.R0)
    density_exp = convert(T, 0.15)
    _eval_congruent_scaling!(
        pw.D, pw.tmp_nodes, pw.m_nodes, pw.E_R, pw.E_Z_T, pw.inv_R2_nodes,
        m, g.n_bg, density_exp, inv_sqrt_nR3, "project_constraints!"
    )
    return nothing
end

@noinline function _toroidal_pcg_pass!(
        phi::AbstractMatrix{T},
        g::_ToroidalGeom{T},
        w::_ToroidalMHDWorkspace{T},
        pw::_ToroidalPCGWorkspace{T},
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
        return nothing
    end
    b_scale = _pcg_rhs_scale(b_max)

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

    # Overflow/underflow-safe norm of b / b_scale (always in [1, 2 * sqrt(length(b)))).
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
            _apply_S_m_precomputed!(Ap, g, x, w)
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
                    return nothing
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

    # z = D * K0^(-1) * D * r
    _apply_congruent_poisson!(z, D, tmp_ps, pw.poisson_solver, r)
    rz = convert(T, LinearAlgebra.dot(r, z))
    if !(isfinite(rz) && rz > zero(T))
        throw(ArgumentError(
            "project_constraints!: elliptic preconditioner failed SPD check"))
    end
    copyto!(p, z)

    for k in 1:maxiter
        _apply_S_m_precomputed!(Ap, g, p, w)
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
        _apply_congruent_poisson!(z, D, tmp_ps, pw.poisson_solver, r)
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
    return nothing
end

# Two PCG passes: the second restarts from the true residual of the first, which removes the
# drift between the recursive and the true residual on high-degree, high-contrast density
# fields. Throws when the true relative residual still exceeds sqrt(eps(T)).
@noinline function _toroidal_pcg_solve!(
        phi::AbstractMatrix{T},
        g::_ToroidalGeom{T},
        w::_ToroidalMHDWorkspace{T},
        pw::_ToroidalPCGWorkspace{T};
        maxiter::Int = max(200, 2 * length(pw.rhs))
) where {T}
    _toroidal_pcg_pass!(phi, g, w, pw, maxiter)
    _toroidal_pcg_pass!(phi, g, w, pw, maxiter)
    b_max = maximum(abs, pw.rhs)
    # A zero right-hand side gives phi = 0, and pw.phi_sol is not written.
    iszero(b_max) && return nothing
    # pw.phi_sol holds the solution x of the scaled system S_m x = b / _pcg_rhs_scale(b_max).
    _apply_S_m_precomputed!(pw.Ap, g, pw.phi_sol, w)
    _check_constraint_residual(pw.rhs, pw.Ap, b_max)
    return nothing
end

# Scale of the elliptic right-hand side in the PCG passes and the residual check: the power of
# two at or below b_max = max|b| > 0. Dividing b and the initial guess by it, and multiplying
# the solution by it, are then exact unless a value leaves the normal range.
_pcg_rhs_scale(b_max::T) where {T} = ldexp(one(T), exponent(b_max))

# True relative residual norm(b / s - A x) / norm(b / s) of the scaled elliptic system that the
# PCG passes solve, with s = _pcg_rhs_scale(b_max), b_max = max|b| > 0 and Ax = A x. The scaling
# keeps the check meaningful for a right-hand side near floatmin(T), where the unscaled product
# is subnormal.
function _check_constraint_residual(
        b::AbstractMatrix{T}, Ax::AbstractMatrix{T}, b_max::T) where {T}
    b_scale = _pcg_rhs_scale(b_max)
    s_b = zero(T)
    s_r = zero(T)
    @inbounds for idx in eachindex(b, Ax)
        vb = b[idx] / b_scale
        vr = vb - Ax[idx]
        s_b += vb * vb
        s_r += vr * vr
    end
    rel = sqrt(s_r / s_b)
    rel <= sqrt(eps(T)) || throw(ArgumentError(
        "project_constraints!: elliptic PCG did not converge (relative residual = $rel)"))
    return nothing
end

function _toroidal_project_constraints!(u::AbstractVector{T}, model::ToroidalMHDPotential{T}) where {T}
    lay = model.layout
    g = model.geom
    w = model.work
    pw = model.pcg_work

    m = field_view(u, lay, :m)
    sigma = field_view(u, lay, :sigma)
    zeta = field_view(u, lay, :zeta)
    phi = field_view(u, lay, :phi)

    # Validate zeta finiteness, m strict positivity, and pinned inputs BEFORE mutating u.
    @inbounds for idx in eachindex(zeta)
        isfinite(zeta[idx]) || throw(ArgumentError(
            "project_constraints!: zeta contains non-finite entries"))
    end
    pin_m = _pin_m(model)
    pin_s = _pin_sigma(model)
    if pin_m || pin_s
        if pin_m
            @inbounds for idx in eachindex(m)
                isfinite(m[idx]) || throw(ArgumentError(
                    "project_constraints!: density m contains non-finite entries"))
            end
        end
        if pin_s
            @inbounds for idx in eachindex(sigma)
                isfinite(sigma[idx]) || throw(ArgumentError(
                    "project_constraints!: sigma contains non-finite entries"))
            end
        end
        if pin_m
            copyto!(w.tmp_f, m)
            _pin_boundary!(w.tmp_f, model.space.dynamical.m.lift)
            _prepare_toroidal_elliptic!(g, w, pw, w.tmp_f)
        else
            _prepare_toroidal_elliptic!(g, w, pw, m)
        end
    else
        _prepare_toroidal_elliptic!(g, w, pw, m)
    end

    # RHS: b = -M_dir_mu * zeta
    _apply_mass!(pw.rhs, w.tmp_d, g.M_R_dir_mu, g.M_Z_dir_T, zeta)
    @inbounds for idx in eachindex(pw.rhs)
        pw.rhs[idx] = -pw.rhs[idx]
    end
    _toroidal_pcg_solve!(phi, g, w, pw)
    pin_m && _pin_boundary!(m, model.space.dynamical.m.lift)
    pin_s && _pin_boundary!(sigma, model.space.dynamical.sigma.lift)
    return u
end

function _toroidal_project_constraints!(u::AbstractVector{T}, model::ToroidalMHDClebsch{T}) where {T}
    lay = model.layout
    g = model.geom
    w = model.work
    pw = model.pcg_work

    m = field_view(u, lay, :m)
    sigma = field_view(u, lay, :sigma)
    alpha = field_view(u, lay, :alpha)
    beta = field_view(u, lay, :beta)
    phi = field_view(u, lay, :phi)

    # Validate sigma, alpha, beta finiteness and m strict positivity BEFORE mutating u.
    @inbounds for idx in eachindex(sigma)
        isfinite(sigma[idx]) || throw(ArgumentError(
            "project_constraints!: sigma contains non-finite entries"))
    end
    @inbounds for idx in eachindex(alpha)
        isfinite(alpha[idx]) || throw(ArgumentError(
            "project_constraints!: alpha contains non-finite entries"))
    end
    @inbounds for idx in eachindex(beta)
        isfinite(beta[idx]) || throw(ArgumentError(
            "project_constraints!: beta contains non-finite entries"))
    end
    _prepare_toroidal_elliptic!(g, w, pw, m)

    # RHS: b = R_dir' * (T_bar(m, alpha) + T_bar(sigma, beta))
    _bracket_ops!(w.br_acc, g.br_ops, m, alpha)
    _bracket_ops!(w.br_out, g.br_ops, sigma, beta)
    nR_d, nZ_d = size(pw.rhs)
    @inbounds for j in 1:nZ_d, i in 1:nR_d

        pw.rhs[i, j] = w.br_acc[i + 1, j + 1] + w.br_out[i + 1, j + 1]
    end
    _toroidal_pcg_solve!(phi, g, w, pw)
    return u
end

# ---------------------------------------------------------------------------
# ToroidalMHDPreconditioner struct, constructor, refresh!, and apply_preconditioner!
# ---------------------------------------------------------------------------

struct _ToroidalMHDPrecondWorkspace{T, WF, WD}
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

struct _ToroidalViscousSchurData{T, WR3}
    lamR::Vector{T}
    lamZ::Vector{T}
    VR::Matrix{T}
    VRT::Matrix{T}
    VZ::Matrix{T}
    VZT::Matrix{T}
    tmp_spec::Matrix{T}
    hat::Matrix{T}
    B_phi::Matrix{T}
    s1_buf::Matrix{T}
    tmp_d1::Matrix{T}
    tmp_d2::Matrix{T}
    work_r3::WR3
end

function _build_viscous_schur_data(model::ToroidalMHDPotential{T}) where {T}
    dw = model.diss_work
    fs_d = model.space.algebraic.phi
    _, qZ_d = SimpleSplines.quadratures(fs_d.quadrature)
    M_R_r3 = Matrix{Float64}(dw.M_R_r3)
    K_R_r3 = Matrix{Float64}(dw.K_R_r3)
    M_Z = Matrix{Float64}(SimpleSplines.mass_matrix(qZ_d))
    K_Z = Matrix{Float64}(SimpleSplines.weighted_matrix(qZ_d, z -> one(T), 1, 1))

    egR = LinearAlgebra.eigen(LinearAlgebra.Symmetric(K_R_r3), LinearAlgebra.Symmetric(M_R_r3))
    egZ = LinearAlgebra.eigen(LinearAlgebra.Symmetric(K_Z), LinearAlgebra.Symmetric(M_Z))
    lamR = T[convert(T, v) for v in egR.values]
    lamZ = T[convert(T, v) for v in egZ.values]
    if !(all(v -> isfinite(v) && v > zero(T), lamR) &&
         all(v -> isfinite(v) && v > zero(T), lamZ))
        throw(ArgumentError(
            "ToroidalMHDPreconditioner: 1D R^3-weighted viscous Schur eigenpairs are not strictly positive"))
    end
    VR = Matrix{T}(egR.vectors)
    VRT = Matrix{T}(transpose(VR))
    VZ = Matrix{T}(egZ.vectors)
    VZT = Matrix{T}(transpose(VZ))
    nR_d, nZ_d = size(fs_d)
    wr3 = SimpleSplines.mass_workspace(dw.M_r3_dir, T)
    return _ToroidalViscousSchurData{T, typeof(wr3)}(
        lamR, lamZ, VR, VRT, VZ, VZT,
        Matrix{T}(undef, nR_d, nZ_d),
        Matrix{T}(undef, nR_d, nZ_d),
        Matrix{T}(undef, nR_d, nZ_d),
        Matrix{T}(undef, nR_d, nZ_d),
        Matrix{T}(undef, nR_d, nZ_d),
        Matrix{T}(undef, nR_d, nZ_d),
        wr3
    )
end

@inline function _solve_pinned_mass_block!(
        z_f::AbstractMatrix{T},
        r_f::AbstractMatrix{T},
        inv_c::T,
        M_R_free_mu::SparseArrays.SparseMatrixCSC{T, Int},
        M_Z_free_T::SparseArrays.SparseMatrixCSC{T, Int},
        M_dir_mu::SimpleSplines.KroneckerMass{T, 2},
        w::_ToroidalMHDPrecondWorkspace{T}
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

@doc raw"""
    ToroidalMHDPreconditioner(model::Union{ToroidalMHDPotential{T}, ToroidalMHDClebsch{T}};
                         density_exponent = convert(T, 0.15))

Coupled physics-based right preconditioner for [`ToroidalMHDPotential`](@ref) and
[`ToroidalMHDClebsch`](@ref) under [`ImplicitMidpoint`](@ref), [`DiscreteGradient`](@ref), and
single-stage [`GaussLegendreRK`](@ref)`(1)` (with Jacobian scaling ``c = \Delta t / 2``);
`refresh!` throws `ArgumentError` for `GaussLegendreRK(s)` with ``s \ge 2``.

Applies exact `SimpleSplines.KroneckerMass` inverses ``\mathbb{M}_{\mu,\mathrm{free}}^{-1}``
to active `Free()` dynamical fields (and exact upper-triangular pinned-boundary mass+BC
inverses when wall pinning is active under [`ToroidalMHDDissipation`](@ref) with ``D > 0`` or
``\chi > 0``) and ``\mathbb{M}_{\mu,\mathrm{dir}}^{-1}`` to ``\zeta`` on
[`ToroidalMHDPotential`](@ref). In the inviscid limit (``\eta = 0``), inverts the elliptic
``\Phi`` block via the symmetric positive definite congruent density-scaled preconditioner

```math
P_\Phi = D\,\mathbb{K}_0^{-1}\,D, \qquad
D_{ij} = \Bigl(\frac{n_{ij}}{n_{\mathrm{bg}}}\Bigr)^{-\gamma_p} (n_{\mathrm{bg}} R_0^3)^{-1/2},
```

backed by a tensor-product spectral Dirichlet Poisson solver on `b_dir`. When viscosity ``\eta > 0`` is
active on [`ToroidalMHDPotential`](@ref), precomputes the 1D ``R^3``-weighted generalized
eigenpairs ``(K_{R,R^3}, M_{R,R^3})`` and ``(K_Z, M_Z)`` on `b_dir` and inverts the viscous
Schur block ``(\mathbb{S}_m + c\,\mathbb{B}_\eta)`` via
``\tilde{D}_{ij} = (n_{ij} / n_{\mathrm{bg}})^{-\gamma_p}`` wrapping
``V\,\mathrm{diag}((n_{\mathrm{bg}}\mu_{ij} + c\,\eta\mu_{ij}^2)^{-1})\,V^\top`` with exact
back-substitution ``z_\zeta = \mathbb{M}_{\mu,\mathrm{dir}}^{-1}(r_\zeta + c\,\mathbb{B}_\eta z_\Phi)``.

Implements both three-argument `GeometricSolvers.refresh!(P, u, c)` and five-argument
`GeometricSolvers.refresh!(P, prob, x, Fx, p)`, plus zero-allocation
`GeometricSolvers.apply_preconditioner!(z, P, r)` on `Vector{T}` and `SubArray` column views.
One instance belongs to one task.
"""
mutable struct ToroidalMHDPreconditioner{
    T,
    M <: _AbstractToroidalMHDModel{T},
    MF <: SimpleSplines.KroneckerMass{T, 2},
    MD <: SimpleSplines.KroneckerMass{T, 2},
    WK <: _ToroidalMHDPrecondWorkspace{T},
    VD <: Union{Nothing, _ToroidalViscousSchurData{T}}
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
    pin_m::Bool
    pin_sigma::Bool
    work::WK
    visc_data::VD
end

function ToroidalMHDPreconditioner(
        model::_AbstractToroidalMHDModel{T};
        @nospecialize(density_exponent = convert(T, 0.15))
) where {T}
    if !(density_exponent isa Real) || density_exponent isa Bool ||
       !isfinite(density_exponent)
        throw(ArgumentError(
            "ToroidalMHDPreconditioner: density_exponent must be a finite Real (not Bool), got $(repr(density_exponent))"))
    end
    gamma_p = convert(T, density_exponent)
    isfinite(gamma_p) || throw(ArgumentError(
        "ToroidalMHDPreconditioner: density_exponent must be a finite Real representable in $T, got $(repr(density_exponent))"))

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
    work = _ToroidalMHDPrecondWorkspace{T, typeof(wf), typeof(wd)}(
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
    inv_sqrt_nR3 = _inv_sqrt_nR3(model.n_bg, model.R0)
    if !(isfinite(inv_sqrt_nR3) && inv_sqrt_nR3 > zero(T))
        throw(ArgumentError(
            "ToroidalMHDPreconditioner: congruent density scale (n_bg * R0^3)^(-1/2) overflows or underflows $T"))
    end
    D = ones(T, nR_d, nZ_d)

    pin_m = _pin_m(model)
    pin_sigma = _pin_sigma(model)
    visc_data = if model isa ToroidalMHDPotential && model.diss_work !== nothing &&
                   !iszero(model.dissipation.eta)
        _build_viscous_schur_data(model)
    else
        nothing
    end

    return ToroidalMHDPreconditioner{
        T, typeof(model), typeof(M_free_mu), typeof(M_dir_mu),
        typeof(work), typeof(visc_data)
    }(
        model, gamma_p, inv_sqrt_nR3, M_free_mu, M_dir_mu, ps,
        E_R, E_Z_T, inv_R2_nodes, D, zero(T), false, pin_m, pin_sigma,
        work, visc_data
    )
end

Base.eltype(::ToroidalMHDPreconditioner{T}) where {T} = T
Base.eltype(::Type{<:ToroidalMHDPreconditioner{T}}) where {T} = T

@noinline function _throw_toroidal_pc_c(@nospecialize(c), ::Type{T}) where {T}
    throw(ArgumentError(
        "refresh!: c must be a finite positive Real representable in $T (not Bool), got $(repr(c))"))
end

@noinline function _throw_toroidal_pc_alias()
    throw(ArgumentError("apply_preconditioner!: z must not alias r"))
end

@noinline function GeometricSolvers.refresh!(
        pc::ToroidalMHDPreconditioner{T}, u::AbstractVector, c
) where {T}
    n = state_length(pc.model)
    _check_pc_vec("refresh!", "u", u, n, T)
    if !(c isa Real) || c isa Bool || !isfinite(c) || c <= 0
        _throw_toroidal_pc_c(c, T)
    end
    c_T = convert(T, c)
    if !isfinite(c_T) || c_T <= zero(T) || !isfinite(inv(c_T))
        _throw_toroidal_pc_c(c, T)
    end

    m_mat = field_view(u, pc.model.layout, :m)
    w = pc.work
    scale_D = pc.visc_data === nothing ? pc.inv_sqrt_nR3 : one(T)
    _eval_congruent_scaling!(
        w.D_trial, w.tmp_nodes, w.m_nodes, pc.E_R, pc.E_Z_T, pc.inv_R2_nodes,
        m_mat, pc.model.n_bg, pc.density_exponent, scale_D, "refresh!"
    )
    copyto!(pc.D, w.D_trial)
    pc.c = c_T
    pc.ready = true
    return nothing
end

@noinline function GeometricSolvers.refresh!(
        pc::ToroidalMHDPreconditioner{T}, prob, x::AbstractVector, Fx, p
) where {T}
    if !(hasproperty(p, :model) && hasproperty(p, :u_prev) && hasproperty(p, :dt))
        _throw_pc_params()
    end
    p.model === pc.model || _throw_pc_model_mismatch()
    _check_one_stage_pc("ToroidalMHDPreconditioner", p)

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
    if p isa _DiscreteGradientParams || p isa _GaussRKParams{1}
        # DiscreteGradient evaluates F_phi at endpoint m_next = m(x);
        # single-stage GaussLegendreRK(1) solves directly for the midpoint stage U_1 = x.
        _eval_congruent_scaling!(
            w.D_trial, w.tmp_nodes, w.m_nodes, pc.E_R, pc.E_Z_T, pc.inv_R2_nodes,
            m_x, pc.model.n_bg, pc.density_exponent, scale_D, "refresh!"
        )
    else
        m_prev = field_view(u_prev, lay, :m)
        m_mid = w.m_mid
        @inbounds for idx in eachindex(m_mid, m_prev, m_x)
            m_mid[idx] = half * m_prev[idx] + half * m_x[idx]
        end
        _eval_congruent_scaling!(
            w.D_trial, w.tmp_nodes, w.m_nodes, pc.E_R, pc.E_Z_T, pc.inv_R2_nodes,
            m_mid, pc.model.n_bg, pc.density_exponent, scale_D, "refresh!"
        )
    end

    copyto!(pc.D, w.D_trial)
    pc.c = c
    pc.ready = true
    return nothing
end

@noinline function _apply_toroidal_pot_precond_inviscid!(
        z::AbstractVector{T},
        r::AbstractVector{T},
        lay::FieldLayout{4, 3, 1},
        g::_ToroidalGeom{T},
        ps::_DirichletPoisson2D{T},
        D::Matrix{T},
        c::T,
        pin_m::Bool,
        pin_sigma::Bool,
        w::_ToroidalMHDPrecondWorkspace{T}
) where {T}
    inv_c = inv(c)

    r_m = field_view(r, lay, :m)
    r_s = field_view(r, lay, :sigma)
    r_z = field_view(r, lay, :zeta)
    r_p = field_view(r, lay, :phi)

    z_m = field_view(z, lay, :m)
    z_s = field_view(z, lay, :sigma)
    z_z = field_view(z, lay, :zeta)
    z_p = field_view(z, lay, :phi)

    if pin_m
        _solve_pinned_mass_block!(
            z_m, r_m, inv_c, g.M_R_free_mu, g.M_Z_free_T, g.M_dir_mu, w)
    else
        SimpleSplines.mass_solve!(z_m, g.M_free_mu, r_m, w.work_free)
    end
    if pin_sigma
        _solve_pinned_mass_block!(
            z_s, r_s, inv_c, g.M_R_free_mu, g.M_Z_free_T, g.M_dir_mu, w)
    else
        SimpleSplines.mass_solve!(z_s, g.M_free_mu, r_s, w.work_free)
    end

    tmp_d = w.tmp_d
    phi_sol = w.phi_sol
    SimpleSplines.mass_solve!(z_z, g.M_dir_mu, r_z, w.work_dir)
    # Coupled (zeta, phi) block elimination:
    # M_dir_mu * z_zeta = r_zeta, -c * M_dir_mu * z_zeta - c * S_m * z_phi = r_phi
    # => S_m * z_phi = -(r_zeta + r_phi / c) => z_phi = -D * K0^(-1) * D * (r_zeta + r_phi / c).
    @inbounds for idx in eachindex(tmp_d, D, r_z, r_p)
        tmp_d[idx] = -D[idx] * (r_z[idx] + inv_c * r_p[idx])
    end
    _solve_dirichlet_poisson!(phi_sol, ps, tmp_d)
    @inbounds for idx in eachindex(z_p, D, phi_sol)
        z_p[idx] = D[idx] * phi_sol[idx]
    end
    return z
end

@noinline function _apply_toroidal_pot_precond_viscous!(
        z::AbstractVector{T},
        r::AbstractVector{T},
        lay::FieldLayout{4, 3, 1},
        g::_ToroidalGeom{T},
        D::Matrix{T},
        c::T,
        pin_m::Bool,
        pin_sigma::Bool,
        w::_ToroidalMHDPrecondWorkspace{T},
        vd::_ToroidalViscousSchurData{T},
        eta::T,
        dw::_ToroidalDissipationWorkspace{T}
) where {T}
    inv_c = inv(c)

    r_m = field_view(r, lay, :m)
    r_s = field_view(r, lay, :sigma)
    r_z = field_view(r, lay, :zeta)
    r_p = field_view(r, lay, :phi)

    z_m = field_view(z, lay, :m)
    z_s = field_view(z, lay, :sigma)
    z_z = field_view(z, lay, :zeta)
    z_p = field_view(z, lay, :phi)

    if pin_m
        _solve_pinned_mass_block!(
            z_m, r_m, inv_c, g.M_R_free_mu, g.M_Z_free_T, g.M_dir_mu, w)
    else
        SimpleSplines.mass_solve!(z_m, g.M_free_mu, r_m, w.work_free)
    end
    if pin_sigma
        _solve_pinned_mass_block!(
            z_s, r_s, inv_c, g.M_R_free_mu, g.M_Z_free_T, g.M_dir_mu, w)
    else
        SimpleSplines.mass_solve!(z_s, g.M_free_mu, r_s, w.work_free)
    end

    tmp_d = w.tmp_d
    phi_sol = w.phi_sol
    # Viscous Schur block elimination:
    # (S_m + c * B_eta) * z_phi = -(r_zeta + r_phi / c),
    # z_zeta = M_dir_mu^{-1} * (r_zeta + c * B_eta * z_phi).
    @inbounds for idx in eachindex(tmp_d, D, r_z, r_p)
        tmp_d[idx] = -D[idx] * (r_z[idx] + inv_c * r_p[idx])
    end
    LinearAlgebra.mul!(vd.tmp_spec, vd.VRT, tmp_d)
    LinearAlgebra.mul!(vd.hat, vd.tmp_spec, vd.VZ)
    n_bg = g.n_bg
    c_eta = c * eta
    lamR = vd.lamR
    lamZ = vd.lamZ
    hat = vd.hat
    nR_d, nZ_d = size(hat)
    @inbounds for j in 1:nZ_d
        lz = lamZ[j]
        for i in 1:nR_d
            mu = lamR[i] + lz
            hat[i, j] /= (n_bg * mu + c_eta * (mu * mu))
        end
    end
    LinearAlgebra.mul!(vd.tmp_spec, vd.VR, hat)
    LinearAlgebra.mul!(phi_sol, vd.tmp_spec, vd.VZT)
    @inbounds for idx in eachindex(phi_sol, D, z_p, tmp_d)
        val = D[idx] * phi_sol[idx]
        z_p[idx] = val
        tmp_d[idx] = c * val
    end

    _apply_B_eta!(
        vd.B_phi, eta, dw.M_R_r3, dw.K_R_r3,
        g.M_Z_dir_T, dw.K_Z_dir_T, dw.M_r3_dir, tmp_d,
        vd.s1_buf, vd.tmp_d1, vd.tmp_d2, vd.work_r3)
    @inbounds for idx in eachindex(tmp_d, r_z, vd.B_phi)
        tmp_d[idx] = r_z[idx] + vd.B_phi[idx]
    end
    SimpleSplines.mass_solve!(z_z, g.M_dir_mu, tmp_d, w.work_dir)
    return z
end

function _apply_toroidal_precond!(
        z::AbstractVector{T},
        pc::ToroidalMHDPreconditioner{T, <:ToroidalMHDPotential{T}},
        r::AbstractVector{T}
) where {T}
    model = pc.model
    vd = pc.visc_data
    if vd === nothing
        return _apply_toroidal_pot_precond_inviscid!(
            z, r, model.layout, model.geom, pc.poisson_solver,
            pc.D, pc.c, pc.pin_m, pc.pin_sigma, pc.work)
    else
        return _apply_toroidal_pot_precond_viscous!(
            z, r, model.layout, model.geom,
            pc.D, pc.c, pc.pin_m, pc.pin_sigma, pc.work,
            vd, model.dissipation.eta, model.diss_work)
    end
end

@noinline function _apply_toroidal_clebsch_precond_core!(
        z::AbstractVector{T},
        r::AbstractVector{T},
        lay::FieldLayout{5, 4, 1},
        M_free_mu::SimpleSplines.KroneckerMass{T, 2},
        ps::_DirichletPoisson2D{T},
        D::Matrix{T},
        c::T,
        w::_ToroidalMHDPrecondWorkspace{T}
) where {T}
    inv_c = inv(c)

    r_m = field_view(r, lay, :m)
    r_s = field_view(r, lay, :sigma)
    r_a = field_view(r, lay, :alpha)
    r_b = field_view(r, lay, :beta)
    r_p = field_view(r, lay, :phi)

    z_m = field_view(z, lay, :m)
    z_s = field_view(z, lay, :sigma)
    z_a = field_view(z, lay, :alpha)
    z_b = field_view(z, lay, :beta)
    z_p = field_view(z, lay, :phi)

    SimpleSplines.mass_solve!(z_m, M_free_mu, r_m, w.work_free)
    SimpleSplines.mass_solve!(z_s, M_free_mu, r_s, w.work_free)
    SimpleSplines.mass_solve!(z_a, M_free_mu, r_a, w.work_free)
    SimpleSplines.mass_solve!(z_b, M_free_mu, r_b, w.work_free)

    # Diagonal elliptic block: -c * S_m * z_phi = r_phi => z_phi = -D * K0^(-1) * D * (r_phi / c).
    tmp_d = w.tmp_d
    phi_sol = w.phi_sol
    @inbounds for idx in eachindex(tmp_d, D, r_p)
        tmp_d[idx] = -D[idx] * (inv_c * r_p[idx])
    end
    _solve_dirichlet_poisson!(phi_sol, ps, tmp_d)
    @inbounds for idx in eachindex(z_p, D, phi_sol)
        z_p[idx] = D[idx] * phi_sol[idx]
    end
    return z
end

function _apply_toroidal_precond!(
        z::AbstractVector{T},
        pc::ToroidalMHDPreconditioner{T, <:ToroidalMHDClebsch{T}},
        r::AbstractVector{T}
) where {T}
    return _apply_toroidal_clebsch_precond_core!(
        z, r, pc.model.layout, pc.M_free_mu, pc.poisson_solver, pc.D, pc.c, pc.work)
end

@noinline function GeometricSolvers.apply_preconditioner!(
        z::AbstractVector, pc::ToroidalMHDPreconditioner{T}, r::AbstractVector
) where {T}
    pc.ready || _throw_pc_not_refreshed()
    n = state_length(pc.model)
    _check_pc_vec("apply_preconditioner!", "z", z, n, T)
    _check_pc_vec("apply_preconditioner!", "r", r, n, T)
    _arrays_alias(z, r) && _throw_toroidal_pc_alias()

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
    return _apply_toroidal_precond!(z, pc, r)
end
