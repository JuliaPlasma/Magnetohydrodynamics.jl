# Coupled axisymmetric toroidal MHD right preconditioner (ToroidalMHDPreconditioner) backed by
# a tensor-product spectral Dirichlet Poisson solver with congruent diagonal density scaling,
# pinned-boundary mass+BC inversion, and 1D R^3-weighted viscous Schur preconditioning,
# plus toroidal MHD project_constraints! on the elliptic PCG of solvers/elliptic_pcg.jl.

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
            _prepare_elliptic!(g.fs_free, g.RW_u, g.n_bg, g.R0, w, pw, w.tmp_f)
        else
            _prepare_elliptic!(g.fs_free, g.RW_u, g.n_bg, g.R0, w, pw, m)
        end
    else
        _prepare_elliptic!(g.fs_free, g.RW_u, g.n_bg, g.R0, w, pw, m)
    end

    # RHS: b = -M_dir_mu * zeta
    _apply_mass!(pw.rhs, w.tmp_d, g.M_R_dir_mu, g.M_Z_dir_T, zeta)
    @inbounds for idx in eachindex(pw.rhs)
        pw.rhs[idx] = -pw.rhs[idx]
    end
    _elliptic_pcg_solve!(phi, g.fs_dir, w, pw)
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
    _prepare_elliptic!(g.fs_free, g.RW_u, g.n_bg, g.R0, w, pw, m)

    # RHS: b = R_dir' * (T_bar(m, alpha) + T_bar(sigma, beta))
    _bracket_ops!(w.br_acc, g.br_ops, m, alpha)
    _bracket_ops!(w.br_out, g.br_ops, sigma, beta)
    nR_d, nZ_d = size(pw.rhs)
    @inbounds for j in 1:nZ_d, i in 1:nR_d

        pw.rhs[i, j] = w.br_acc[i + 1, j + 1] + w.br_out[i + 1, j + 1]
    end
    _elliptic_pcg_solve!(phi, g.fs_dir, w, pw)
    return u
end

# ---------------------------------------------------------------------------
# ToroidalMHDPreconditioner struct, constructor, and model applies
# ---------------------------------------------------------------------------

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
    WK <: _CongruentPrecondWorkspace{T},
    VD <: Union{Nothing, _ToroidalViscousSchurData{T}}
} <: _AbstractCongruentPreconditioner{T}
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
    gamma_p, ps, work, inv_sqrt_nR3, D = _congruent_pc_parts(
        model, T, density_exponent, "ToroidalMHDPreconditioner")
    M_free_mu = model.M_free_mu
    M_dir_mu = model.M_dir_mu
    pw = model.pcg_work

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
        pw.E_R, pw.E_Z_T, pw.inv_R2_nodes, D, zero(T), false, pin_m, pin_sigma,
        work, visc_data
    )
end

_congruent_pc_name(::ToroidalMHDPreconditioner) = "ToroidalMHDPreconditioner"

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
        w::_CongruentPrecondWorkspace{T}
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
        w::_CongruentPrecondWorkspace{T},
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
        w::_CongruentPrecondWorkspace{T}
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

function _apply_congruent_precond!(z, pc::ToroidalMHDPreconditioner, r)
    _apply_toroidal_precond!(z, pc, r)
end
