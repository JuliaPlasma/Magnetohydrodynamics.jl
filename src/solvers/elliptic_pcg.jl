# Elliptic constraint solve and congruent preconditioner pieces shared by the toroidal
# (ToroidalMHDPotential, ToroidalMHDClebsch) and the metriplectic (MetriplecticMHDPotential,
# MetriplecticMHDClebsch, MetriplecticMHDAugmentedClebsch) models: the PCG workspace, the
# S_m operator, the allocation-free two-pass PCG of project_constraints!, the
# congruent density scaling with its spectral Dirichlet Poisson apply, and the refresh! and
# apply_preconditioner! entries of ToroidalMHDPreconditioner and MetriplecticMHDPreconditioner.

# ---------------------------------------------------------------------------
# PCG workspace and Greville collocation
# ---------------------------------------------------------------------------

struct _EllipticPCGWorkspace{T}
    poisson_solver::PoissonSolvers.SplineOperator2DEigen{T}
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

function _build_elliptic_pcg_workspace(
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

    # LAPACK's real eigensolvers take only Float32 and Float64 (LinearAlgebra.BlasReal, which is
    # not public); any other T, such as BigFloat, decomposes in Float64.
    ps = PoissonSolvers.SplineOperator2DEigen(
        b_dir; eigtype = T <: Union{Float32, Float64} ? T : Float64)
    return _EllipticPCGWorkspace{T}(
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
# S_m operator
# ---------------------------------------------------------------------------

# Evaluate (S_m phi)_I = \int m R (\nabla psi_I . \nabla phi) dR dZ on the shared quadrature
# grid, with coeff_q = m_q * R * W_u already in w.coeff_q. The model workspace w supplies the
# quadrature scratch buffer through _S_m_quad_buffer.
@inline function _apply_S_m_precomputed!(
        out::AbstractMatrix,
        fs_d::_ScalarOps{T},
        phi_mat::AbstractMatrix,
        w;
        add::Bool = false
) where {T}
    LinearAlgebra.mul!(w.tmp_qR_d, fs_d.X1T, phi_mat)
    LinearAlgebra.mul!(w.phi_R, w.tmp_qR_d, fs_d.Y0)
    LinearAlgebra.mul!(w.tmp_qR_d, fs_d.X0T, phi_mat)
    LinearAlgebra.mul!(w.phi_Z, w.tmp_qR_d, fs_d.Y1)

    coeff_q = w.coeff_q
    R = eltype(coeff_q)
    q_buf = _S_m_quad_buffer(w)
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

# Evaluate S_m phi for the density m: evaluate m on the quadrature grid with the operators fs_f
# of its space, store coeff_q = m_q * R * W_u in w.coeff_q, and apply _apply_S_m_precomputed!.
function _apply_S_m!(
        out::AbstractMatrix,
        fs_f::_ScalarOps,
        RW_u::AbstractMatrix,
        fs_d::_ScalarOps,
        m_mat::AbstractMatrix,
        phi_mat::AbstractMatrix,
        w;
        add::Bool = false
)
    LinearAlgebra.mul!(w.tmp_qR_f, fs_f.X0T, m_mat)
    LinearAlgebra.mul!(w.m_q, w.tmp_qR_f, fs_f.Y0)

    m_q = w.m_q
    coeff_q = w.coeff_q
    @inbounds for idx in eachindex(coeff_q, m_q, RW_u)
        coeff_q[idx] = m_q[idx] * RW_u[idx]
    end
    return _apply_S_m_precomputed!(out, fs_d, phi_mat, w; add = add)
end

# ---------------------------------------------------------------------------
# Overflow-safe congruent diagonal density scaling at interior Greville nodes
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
    PoissonSolvers.solve!(out, ps, tmp_ps)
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
    neg_exp = -density_exponent
    nR_d, nZ_d = size(m_nodes)
    @inbounds for j in 1:nZ_d, i in 1:nR_d

        mv = m_nodes[i, j]
        nv = mv * inv_R2_nodes[i]
        if !(isfinite(nv) && nv > zero(T))
            throw(ArgumentError(
                "$fn: evaluated density n must be finite and strictly positive at interior Greville nodes, got $nv"))
        end
        # Divide nv / n_bg directly: inv(n_bg) overflows for a subnormal Float32 n_bg.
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
# Allocation-free matrix-free PCG core for project_constraints!
# ---------------------------------------------------------------------------

# Validate the density on the quadrature grid, store coeff_q = m_q * R * W_u in w.coeff_q for
# S_m, and compute the congruent scaling D of the PCG preconditioner at the Greville nodes.
@noinline function _prepare_elliptic!(
        fs_f::_ScalarOps{T},
        RW_u::Matrix{T},
        n_bg::T,
        R0::T,
        w,
        pw::_EllipticPCGWorkspace{T},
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

    inv_sqrt_nR3 = _inv_sqrt_nR3(n_bg, R0)
    density_exp = convert(T, 0.15)
    _eval_congruent_scaling!(
        pw.D, pw.tmp_nodes, pw.m_nodes, pw.E_R, pw.E_Z_T, pw.inv_R2_nodes,
        m, n_bg, density_exp, inv_sqrt_nR3, "project_constraints!"
    )
    return nothing
end

# One PCG pass on S_m phi = b, warm-started from phi. Returns whether the recursive residual
# reached the tolerance; false after maxiter iterations or at a preconditioner breakdown.
@noinline function _elliptic_pcg_pass!(
        phi::AbstractMatrix{T},
        fs_d::_ScalarOps{T},
        w,
        pw::_EllipticPCGWorkspace{T},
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
            _apply_S_m_precomputed!(Ap, fs_d, x, w)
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

    # z = D * K0^(-1) * D * r
    _apply_congruent_poisson!(z, D, tmp_ps, pw.poisson_solver, r)
    rz = convert(T, LinearAlgebra.dot(r, z))
    if !(isfinite(rz) && rz > zero(T))
        throw(ArgumentError(
            "project_constraints!: elliptic preconditioner failed SPD check"))
    end
    copyto!(p, z)

    converged = false
    for k in 1:maxiter
        _apply_S_m_precomputed!(Ap, fs_d, p, w)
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
    return converged
end

# Two PCG passes: the second restarts from the true residual of the first. It continues a first
# pass that stopped at maxiter or at a breakdown, and it removes the drift between the recursive
# and the true residual of a first pass that converged. Throws when the second pass does not
# reach its tolerance.
@noinline function _elliptic_pcg_solve!(
        phi::AbstractMatrix{T},
        fs_d::_ScalarOps{T},
        w,
        pw::_EllipticPCGWorkspace{T};
        maxiter::Int = max(200, 2 * length(pw.rhs))
) where {T}
    _elliptic_pcg_pass!(phi, fs_d, w, pw, maxiter)
    _elliptic_pcg_pass!(phi, fs_d, w, pw, maxiter) || _throw_pcg_not_converged(maxiter)
    return nothing
end

# Scale of the elliptic right-hand side in the PCG passes: the power of two at or below
# b_max = max|b| > 0. Dividing b and the initial guess by it, and multiplying the solution by
# it, are then exact unless a value leaves the normal range.
_pcg_rhs_scale(b_max::T) where {T} = ldexp(one(T), exponent(b_max))

@noinline _throw_pcg_not_converged(maxiter::Int) = throw(ArgumentError(
    "project_constraints!: elliptic PCG did not converge in two passes (maxiter = $maxiter)"))

# ---------------------------------------------------------------------------
# Congruent preconditioner: workspace, pinned mass block, constructor parts,
# refresh!, and the apply_preconditioner! entry
# ---------------------------------------------------------------------------

# Supertype of ToroidalMHDPreconditioner and MetriplecticMHDPreconditioner. A subtype has the
# fields model, density_exponent, inv_sqrt_nR3, E_R, E_Z_T, inv_R2_nodes, D, c, ready, work
# and visc_data, and methods of _congruent_pc_name and _apply_congruent_precond!.
abstract type _AbstractCongruentPreconditioner{T} end

Base.eltype(::_AbstractCongruentPreconditioner{T}) where {T} = T
Base.eltype(::Type{<:_AbstractCongruentPreconditioner{T}}) where {T} = T

struct _CongruentPrecondWorkspace{T, WF, WD}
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

@inline function _solve_pinned_mass_block!(
        z_f::AbstractMatrix{T},
        r_f::AbstractMatrix{T},
        inv_c::T,
        M_R_free_mu::SparseArrays.SparseMatrixCSC{T, Int},
        M_Z_free_T::SparseArrays.SparseMatrixCSC{T, Int},
        M_dir_mu::SimpleSplines.KroneckerMass{T, 2},
        w::_CongruentPrecondWorkspace{T}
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

# The part of the ToroidalMHDPreconditioner and MetriplecticMHDPreconditioner constructors that
# does not depend on the model family: validates density_exponent and builds the Poisson solver
# and the workspace. `name` is the type name for the messages. In refresh!,
# _eval_congruent_scaling! rejects a scaling that inv_sqrt_nR3 makes non-finite or zero.
# Returns (gamma_p, poisson_solver, work, inv_sqrt_nR3, D).
function _congruent_pc_parts(
        model, ::Type{T}, @nospecialize(density_exponent), name::String
) where {T}
    if !(density_exponent isa Real) || density_exponent isa Bool ||
       !isfinite(density_exponent)
        throw(ArgumentError(
            "$name: density_exponent must be a finite Real (not Bool), got $(repr(density_exponent))"))
    end
    gamma_p = convert(T, density_exponent)::T
    isfinite(gamma_p) || throw(ArgumentError(
        "$name: density_exponent must be a finite Real representable in $T, got $(repr(density_exponent))"))

    b_free = SimpleSplines.basis(model.space.dynamical.m)
    b_dir = SimpleSplines.basis(model.space.algebraic.phi)
    # LAPACK's real eigensolvers take only Float32 and Float64 (LinearAlgebra.BlasReal, which is
    # not public); any other T, such as BigFloat, decomposes in Float64.
    ps = PoissonSolvers.SplineOperator2DEigen(
        b_dir; eigtype = T <: Union{Float32, Float64} ? T : Float64)

    nR_f, nZ_f = size(b_free)
    nR_d, nZ_d = size(b_dir)
    wf = SimpleSplines.mass_workspace(model.M_free_mu, T)
    wd = SimpleSplines.mass_workspace(model.M_dir_mu, T)
    work = _CongruentPrecondWorkspace{T, typeof(wf), typeof(wd)}(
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
    return gamma_p, ps, work, inv_sqrt_nR3, ones(T, nR_d, nZ_d)
end

@noinline function _throw_congruent_pc_c(@nospecialize(c), ::Type{T}) where {T}
    throw(ArgumentError(
        "refresh!: c must be a finite positive Real representable in $T (not Bool), got $(repr(c))"))
end

@noinline function _throw_congruent_pc_alias()
    throw(ArgumentError("apply_preconditioner!: z must not alias r"))
end

@noinline function GeometricSolvers.refresh!(
        pc::_AbstractCongruentPreconditioner{T}, u::AbstractVector, c
) where {T}
    n = state_length(pc.model)
    _check_pc_vec("refresh!", "u", u, n, T)
    if !(c isa Real) || c isa Bool || !isfinite(c) || c <= 0
        _throw_congruent_pc_c(c, T)
    end
    c_T = convert(T, c)
    if !isfinite(c_T) || c_T <= zero(T) || !isfinite(inv(c_T))
        _throw_congruent_pc_c(c, T)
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

# Whether the five-argument refresh! scales at the iterate x rather than at the midpoint: each
# residual named here applies S_m at m_next = x (DiscreteGradient evaluates F_phi at the endpoint,
# single-stage GaussLegendreRK(1) solves for the midpoint stage U_1 = x); the ImplicitMidpoint
# residual applies it at m_mid.
@inline _congruent_scale_at_iterate(p) = p isa _DiscreteGradientParams ||
                                         p isa _GaussRKParams{1} ||
                                         p isa _StrangSubstepParams

@noinline function GeometricSolvers.refresh!(
        pc::_AbstractCongruentPreconditioner{T}, prob, x::AbstractVector, Fx, p
) where {T}
    if !(hasproperty(p, :model) && hasproperty(p, :u_prev) && hasproperty(p, :dt))
        _throw_pc_params()
    end
    p.model === pc.model || _throw_pc_model_mismatch()
    _check_one_stage_pc(_congruent_pc_name(pc), p)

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
    if _congruent_scale_at_iterate(p)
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

# Checks the arguments, returns z = NaN for a non-finite entry of r and z = 0 for an all-zero r,
# and otherwise applies the model's preconditioner.
@noinline function GeometricSolvers.apply_preconditioner!(
        z::AbstractVector, pc::_AbstractCongruentPreconditioner{T}, r::AbstractVector
) where {T}
    pc.ready || _throw_pc_not_refreshed()
    n = state_length(pc.model)
    _check_pc_vec("apply_preconditioner!", "z", z, n, T)
    _check_pc_vec("apply_preconditioner!", "r", r, n, T)
    _arrays_alias(z, r) && _throw_congruent_pc_alias()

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
    return _apply_congruent_precond!(z, pc, r)
end
