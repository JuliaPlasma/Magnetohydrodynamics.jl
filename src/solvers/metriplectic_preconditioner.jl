# Coupled physics-based right preconditioner (MetriplecticMHDPreconditioner) backed by
# a tensor-product spectral Dirichlet Poisson solver with overflow-safe congruent diagonal density scaling
# and 1D R^3-weighted generalized-eigenpair viscous Schur preconditioning for JorekViscosity,
# plus MetriplecticMHDPotential, MetriplecticMHDClebsch, and MetriplecticMHDAugmentedClebsch
# project_constraints! on the elliptic PCG of solvers/elliptic_pcg.jl.

@noinline function _mt_pot_project_constraints!(
        u::AbstractVector{T},
        lay::FieldLayout{4, 3, 1},
        g::_MetriplecticPotentialGeom{T},
        w::_MetriplecticMHDWorkspace{T},
        pw::_EllipticPCGWorkspace{T},
        pin_m::Bool,
        pin_st::Bool
) where {T}
    m = field_view(u, lay, :m)
    stilde = field_view(u, lay, :stilde)
    varpi = field_view(u, lay, :varpi)
    phi = field_view(u, lay, :phi)

    # Validate inputs BEFORE mutating u.
    _check_field_finite(varpi, "project_constraints!", "varpi")
    _check_field_finite(stilde, "project_constraints!", "stilde")
    if pin_m
        _check_field_finite(m, "project_constraints!", "density m")
        copyto!(w.tmp_f, m)
        _mt_pin_boundary!(w.tmp_f, g.m_lift)
        _prepare_elliptic!(g.fs_m, g.RW_u, g.n_bg, g.R0, w, pw, w.tmp_f)
    else
        _prepare_elliptic!(g.fs_m, g.RW_u, g.n_bg, g.R0, w, pw, m)
    end

    # Canonical vorticity RHS: S_m * phi = +M_dir_mu * varpi
    _apply_mass!(pw.rhs, w.tmp_d, g.M_R_dir_mu, g.M_Z_dir_T, varpi)
    _elliptic_pcg_solve!(phi, g.fs_dir, w, pw)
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
        pw::_EllipticPCGWorkspace{T}
) where {T}
    m = field_view(u, lay, :m)
    stilde = field_view(u, lay, :stilde)
    alpha = field_view(u, lay, :alpha)
    lambda = field_view(u, lay, :lambda)
    phi = field_view(u, lay, :phi)

    # Validate inputs BEFORE mutating u.
    _check_field_finite(stilde, "project_constraints!", "stilde")
    _check_field_finite(alpha, "project_constraints!", "alpha")
    _check_field_finite(lambda, "project_constraints!", "lambda")
    _prepare_elliptic!(g.fs_m, g.RW_u, n_bg, R0, w, pw, m)

    _bracket_ops!(w.br_acc, g.br_ops, m, alpha)
    _bracket_ops!(w.br_out, g.br_ops, stilde, lambda)
    nR_d, nZ_d = size(pw.rhs)
    @inbounds for j in 1:nZ_d, i in 1:nR_d

        pw.rhs[i, j] = w.br_acc[i + 1, j + 1] + w.br_out[i + 1, j + 1]
    end
    _elliptic_pcg_solve!(phi, g.fs_dir, w, pw)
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
        pw::_EllipticPCGWorkspace{T},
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
    _check_field_finite(stilde, "project_constraints!", "stilde")
    _check_field_finite(a, "project_constraints!", "a")
    _check_field_finite(b, "project_constraints!", "b")
    _check_field_finite(alpha, "project_constraints!", "alpha")
    _check_field_finite(lambda, "project_constraints!", "lambda")
    _check_field_finite(pi_a, "project_constraints!", "pi_a")
    _check_field_finite(pi_b, "project_constraints!", "pi_b")
    if pin_m
        _check_field_finite(m, "project_constraints!", "density m")
        copyto!(w.tmp_f, m)
        _mt_pin_boundary!(w.tmp_f, g.m_lift)
        _prepare_elliptic!(g.fs_m, g.RW_u, n_bg, R0, w, pw, w.tmp_f)
        _bracket_ops!(w.br_acc, g.br_ops, w.tmp_f, alpha)
    else
        _prepare_elliptic!(g.fs_m, g.RW_u, n_bg, R0, w, pw, m)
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
    _elliptic_pcg_solve!(phi, g.fs_dir, w, pw)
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
# MetriplecticMHDPreconditioner struct, constructor, and model applies
# ---------------------------------------------------------------------------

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

@inline _val_or(::Val{false}, ::Val{false}) = Val(false)
@inline _val_or(::Val{true}, ::Val{false}) = Val(true)
@inline _val_or(::Val{false}, ::Val{true}) = Val(true)
@inline _val_or(::Val{true}, ::Val{true}) = Val(true)

@inline _has_mt_jorek_val(::Any) = Val(false)
@inline _has_mt_jorek_val(::JorekViscosity) = Val(true)
@inline _has_mt_jorek_val(c::CompositeDissipation) = _ops_has_mt_jorek_val(c.operators...)

@inline _ops_has_mt_jorek_val() = Val(false)
@inline _ops_has_mt_jorek_val(::JorekViscosity, rest...) = Val(true)
@inline function _ops_has_mt_jorek_val(c::CompositeDissipation, rest...)
    return _val_or(_has_mt_jorek_val(c), _ops_has_mt_jorek_val(rest...))
end
@inline _ops_has_mt_jorek_val(::Any, rest...) = _ops_has_mt_jorek_val(rest...)

@inline _mt_precond_visc_data(::_MetriplecticMHDModel) = nothing
@inline function _mt_precond_visc_data(model::MetriplecticMHDPotential)
    return _build_mt_precond_visc_data(model, _has_mt_jorek_val(model.dissipation))
end

@inline _build_mt_precond_visc_data(::MetriplecticMHDPotential, ::Val{false}) = nothing
function _build_mt_precond_visc_data(
        model::MetriplecticMHDPotential{T}, ::Val{true}
) where {T}
    jorek_terms = _collect_mt_jorek_terms!(Tuple{T, Int}[], model.dissipation)
    return _build_mt_viscous_schur_data(model, jorek_terms)
end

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
    WK <: _CongruentPrecondWorkspace{T},
    VD <: Union{Nothing, _MetriplecticViscousSchurData{T}}
} <: _AbstractCongruentPreconditioner{T}
    model::M
    density_exponent::T
    inv_sqrt_nR3::T
    M_free_mu::MF
    M_dir_mu::MD
    poisson_solver::PoissonSolvers.SplineOperator2DEigen{T}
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
    gamma_p, ps, work, inv_sqrt_nR3, D = _congruent_pc_parts(
        model, T, density_exponent, "MetriplecticMHDPreconditioner")
    M_free_mu = model.M_free_mu
    M_dir_mu = model.M_dir_mu
    pw = model.pcg_work

    pin_wall_m = _metriplectic_pin_wall_m(model)
    pin_wall_stilde = _metriplectic_pin_wall_stilde(model)
    visc_data = _mt_precond_visc_data(model)

    return MetriplecticMHDPreconditioner{
        T, typeof(model), typeof(M_free_mu), typeof(M_dir_mu),
        typeof(work), typeof(visc_data)
    }(
        model, gamma_p, inv_sqrt_nR3, M_free_mu, M_dir_mu, ps,
        pw.E_R, pw.E_Z_T, pw.inv_R2_nodes, D, zero(T), false, pin_wall_m, pin_wall_stilde,
        work, visc_data
    )
end

_congruent_pc_name(::MetriplecticMHDPreconditioner) = "MetriplecticMHDPreconditioner"

@noinline function _apply_mt_pot_precond_inviscid!(
        z::AbstractVector{T},
        r::AbstractVector{T},
        lay::FieldLayout{4, 3, 1},
        g::_MetriplecticPotentialGeom{T},
        ps::PoissonSolvers.SplineOperator2DEigen{T},
        D::Matrix{T},
        c::T,
        pin_wall_m::Bool,
        pin_wall_stilde::Bool,
        w::_CongruentPrecondWorkspace{T}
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
        _solve_pinned_mass_block!(
            z_m, r_m, inv_c, g.M_R_free_mu, g.M_Z_free_T, g.M_dir_mu, w)
    else
        SimpleSplines.mass_solve!(z_m, g.M_free_mu, r_m, w.work_free)
    end
    if pin_wall_stilde
        _solve_pinned_mass_block!(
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
    PoissonSolvers.solve!(phi_sol, ps, tmp_d)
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
        w::_CongruentPrecondWorkspace{T},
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
        _solve_pinned_mass_block!(
            z_m, r_m, inv_c, g.M_R_free_mu, g.M_Z_free_T, g.M_dir_mu, w)
    else
        SimpleSplines.mass_solve!(z_m, g.M_free_mu, r_m, w.work_free)
    end
    if pin_wall_stilde
        _solve_pinned_mass_block!(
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

function _apply_congruent_precond!(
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
        ps::PoissonSolvers.SplineOperator2DEigen{T}
) where {T}
    @inbounds for idx in eachindex(tmp_d, D, r_p)
        tmp_d[idx] = -D[idx] * (inv_c * r_p[idx])
    end
    PoissonSolvers.solve!(phi_sol, ps, tmp_d)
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
        ps::PoissonSolvers.SplineOperator2DEigen{T},
        D::Matrix{T},
        c::T,
        w::_CongruentPrecondWorkspace{T}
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

function _apply_congruent_precond!(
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
        ps::PoissonSolvers.SplineOperator2DEigen{T},
        D::Matrix{T},
        c::T,
        pin_wall_m::Bool,
        pin_wall_stilde::Bool,
        w::_CongruentPrecondWorkspace{T}
) where {T}
    inv_c = inv(c)

    r_m = field_view(r, lay, :m)
    r_st = field_view(r, lay, :stilde)
    z_m = field_view(z, lay, :m)
    z_st = field_view(z, lay, :stilde)

    if pin_wall_m
        _solve_pinned_mass_block!(
            z_m, r_m, inv_c, M_R_free_mu, M_Z_free_T, M_dir_mu, w)
    else
        SimpleSplines.mass_solve!(z_m, M_free_mu, r_m, w.work_free)
    end
    if pin_wall_stilde
        _solve_pinned_mass_block!(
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

function _apply_congruent_precond!(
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
