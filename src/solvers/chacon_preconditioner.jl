struct _ChaconWorkspace{T}
    u_mid::Vector{T}
    phi_mid::Matrix{T}
    psi_mid::Matrix{T}
    psi_bar_mid::Matrix{T}
    L::Matrix{T}
    w_cur::Matrix{T}
    b_psi::Matrix{T}
    rhs::Matrix{T}
    dphi::Matrix{T}
    dpsi::Matrix{T}
    dpsi_bar::Matrix{T}
    vphi_tilde::Matrix{T}
    vj_tilde::Matrix{T}
    tmp1::Matrix{T}
    tmp2::Matrix{T}
    tmp3::Matrix{T}
    cg_r::Matrix{T}
    cg_z::Matrix{T}
    cg_p::Matrix{T}
    cg_Ap::Matrix{T}
end

function _ChaconWorkspace(::Type{T}, n::Int, nx::Int, ny::Int) where {T}
    return _ChaconWorkspace{T}(
        Vector{T}(undef, n),
        Matrix{T}(undef, nx, ny),
        Matrix{T}(undef, nx, ny),
        Matrix{T}(undef, nx, ny),
        Matrix{T}(undef, nx, ny),
        Matrix{T}(undef, nx, ny),
        Matrix{T}(undef, nx, ny),
        Matrix{T}(undef, nx, ny),
        Matrix{T}(undef, nx, ny),
        Matrix{T}(undef, nx, ny),
        Matrix{T}(undef, nx, ny),
        Matrix{T}(undef, nx, ny),
        Matrix{T}(undef, nx, ny),
        Matrix{T}(undef, nx, ny),
        Matrix{T}(undef, nx, ny),
        Matrix{T}(undef, nx, ny),
        Matrix{T}(undef, nx, ny),
        Matrix{T}(undef, nx, ny),
        Matrix{T}(undef, nx, ny),
        Matrix{T}(undef, nx, ny)
    )
end

@doc raw"""
    ChaconPreconditioner(model::ReducedMHD{T};
                         jacobi_iters = 3,
                         cg_maxiter = 5,
                         cg_rtol = T(1e-5))

Physics-based right preconditioner for 2D Ideal (``d_e = 0``) and Inertial (``d_e > 0``)
[`ReducedMHD`](@ref) models in weak Galerkin spline form, supporting both `:reduced` 2-field
and `:coupled` 4-field formulations on periodic and homogeneous Dirichlet spline spaces.

Plugs into the one-stage step systems of [`ImplicitMidpoint`](@ref),
[`DiscreteGradient`](@ref), and [`GaussLegendreRK`](@ref)`(1)` through
`GeometricSolvers.GMRES(; flexible = true, forcing = GeometricSolvers.EisenstatWalkerChoice2(),
preconditioner = pc)` by extending `GeometricSolvers.refresh!` and
`GeometricSolvers.apply_preconditioner!`; `refresh!` throws `ArgumentError` for
`GaussLegendreRK(s)` with ``s \ge 2``. Each outer Jacobi
iteration (`jacobi_iters`) solves the weak-form SPD Alfvén Schur complement

```math
Q = \mathbb{M} - c^2 B(\psi_{1/2}) \mathbb{M}^{-1} B(\psi_{1/2}) \quad (d_e = 0), \qquad
\bar{Q} = \mathbb{M} + d_e^2 \mathbb{K}_{\mathrm{defl}} - c^2 B(\psi_{1/2}) \mathbb{M}^{-1} B(\psi_{1/2}) \quad (d_e > 0),
```

with ``c = \Delta t / 2`` and ``B(f) g = R(f, g)``, using matrix-free preconditioned conjugate
gradients (`cg_maxiter`, relative tolerance `cg_rtol`) preconditioned by `model.mass_solver`
(``d_e = 0``) or `model.helmholtz_solver` (``d_e > 0``).

All 2D field scratch buffers and PCG work arrays are owned by the preconditioner so
`refresh!` and `apply_preconditioner!` never touch `model.work` and `apply_preconditioner!`
allocates zero bytes after `refresh!` on `Vector{T}` and `SubArray` column views. One
instance belongs to one task.
"""
mutable struct ChaconPreconditioner{T, M <: AbstractFieldModel}
    model::M
    jacobi_iters::Int
    cg_maxiter::Int
    cg_rtol::T
    c::T
    ready::Bool
    last_cg_iters::Int
    work::_ChaconWorkspace{T}
end

function _validate_positive_int(name::String, @nospecialize(val))
    if !(val isa Integer) || val isa Bool || val < 1 || val > typemax(Int)
        throw(ArgumentError(
            "ChaconPreconditioner: $name must be an Integer in 1:$(typemax(Int)) (not Bool), got $(repr(val))"))
    end
    return Int(val)
end

function _validate_cg_rtol(@nospecialize(val), ::Type{T}) where {T}
    if !(val isa Real) || val isa Bool || !isfinite(val)
        throw(ArgumentError(
            "ChaconPreconditioner: cg_rtol must be a finite positive Real representable in $T (not Bool), got $(repr(val))"))
    end
    v = convert(T, val)
    if !isfinite(v) || v <= zero(T)
        throw(ArgumentError(
            "ChaconPreconditioner: cg_rtol must be a finite positive Real representable in $T (not Bool), got $(repr(val))"))
    end
    return v
end

function ChaconPreconditioner(
        model::ReducedMHD{T};
        @nospecialize(jacobi_iters = 3),
        @nospecialize(cg_maxiter = 5),
        @nospecialize(cg_rtol = convert(T, 1e-5))
) where {T}
    j_iters = _validate_positive_int("jacobi_iters", jacobi_iters)
    c_maxiter = _validate_positive_int("cg_maxiter", cg_maxiter)
    c_rtol = _validate_cg_rtol(cg_rtol, T)

    n = state_length(model)
    nx, ny = size(_scalar_space(model))
    work = _ChaconWorkspace(T, n, nx, ny)
    return ChaconPreconditioner{T, typeof(model)}(
        model, j_iters, c_maxiter, c_rtol, zero(T), false, 0, work
    )
end

Base.eltype(::ChaconPreconditioner{T}) where {T} = T
Base.eltype(::Type{<:ChaconPreconditioner{T}}) where {T} = T

# ---------------------------------------------------------------------------
# Guard helpers
# ---------------------------------------------------------------------------

@noinline function _throw_pc_not_refreshed()
    throw(ArgumentError(
        "apply_preconditioner!: preconditioner has not been refreshed"))
end

@noinline function _throw_pc_params()
    throw(ArgumentError(
        "refresh!: p must expose model, u_prev, and dt properties"))
end

@noinline function _throw_pc_model_mismatch()
    throw(ArgumentError(
        "refresh!: p.model does not match preconditioner model"))
end

# The preconditioned pencil M - (dt / 2) J is the Newton Jacobian of one-stage step systems only.
_check_one_stage_pc(name::String, p) = nothing
function _check_one_stage_pc(name::String, ::_GaussRKParams{S}) where {S}
    S == 1 || throw(ArgumentError(
        "refresh!: $name supports ImplicitMidpoint, DiscreteGradient and GaussLegendreRK(1), got GaussLegendreRK($S)"))
    return nothing
end

@noinline function _throw_pc_dt(@nospecialize(dt), ::Type{T}) where {T}
    throw(ArgumentError(
        "refresh!: dt must yield a finite positive c = dt / 2 in $T (not Bool), got $(repr(dt))"))
end

@noinline function _throw_pc_offset(fn::String, arg::String)
    throw(ArgumentError("$fn: $arg must use 1-based indexing"))
end

@noinline function _throw_pc_length(fn::String, arg::String, got::Int, expected::Int)
    throw(DimensionMismatch("$fn: $arg has length $got, expected $expected"))
end

@noinline function _throw_pc_eltype(fn::String, arg::String, gotT::Type, expectedT::Type)
    throw(ArgumentError(
        "$fn: $arg element type $gotT must match preconditioner element type $expectedT"))
end

@noinline function _throw_pc_alias()
    throw(ArgumentError("apply_preconditioner!: z must not alias v"))
end

@noinline function _throw_pc_refresh_alias(arg::String)
    throw(ArgumentError(
        "refresh!: $arg must not alias preconditioner workspace"))
end

@inline function _check_pc_vec(
        fn::String, arg::String, v::AbstractVector, n::Int, ::Type{T}
) where {T}
    Base.has_offset_axes(v) && _throw_pc_offset(fn, arg)
    length(v) == n || _throw_pc_length(fn, arg, length(v), n)
    eltype(v) === T || _throw_pc_eltype(fn, arg, eltype(v), T)
    return nothing
end

# ---------------------------------------------------------------------------
# Operator and inner matrix-free PCG helpers
# ---------------------------------------------------------------------------

@inline function _apply_stiffness_defl!(
        out::Matrix{T},
        tmp::Matrix{T},
        defl::Matrix{T},
        model::ReducedMHD{T},
        u::AbstractMatrix{T}
) where {T}
    if model.periodic
        u_mean = convert(T, LinearAlgebra.dot(model.iota, u)) / model.area
        @. defl = u - u_mean
        _apply_stiffness!(out, tmp, model.M1, model.K1, model.M2T, model.K2T, defl)
    else
        _apply_stiffness!(out, tmp, model.M1, model.K1, model.M2T, model.K2T, u)
    end
    return out
end

@inline function _apply_pcg_precond!(
        z::Matrix{T}, model::ReducedMHD{T}, r::Matrix{T}
) where {T}
    hs = model.helmholtz_solver
    if hs === nothing
        PoissonSolvers.solve!(z, model.mass_solver, r)
    else
        PoissonSolvers.solve!(z, hs, r)
    end
    return z
end

function _apply_schur!(
        Ap::Matrix{T},
        model::ReducedMHD{T},
        w::_ChaconWorkspace{T},
        c::T,
        p::Matrix{T}
) where {T}
    _apply_mass!(Ap, w.tmp1, model.M1, model.M2T, p)
    if !iszero(model.de)
        de2 = model.de * model.de
        _apply_stiffness_defl!(w.tmp2, w.tmp1, w.tmp3, model, p)
        @. Ap = Ap + de2 * w.tmp2
    end
    bracket!(w.tmp1, model.bracket, w.psi_mid, p)
    w.tmp1 .*= c
    PoissonSolvers.solve!(w.tmp2, model.mass_solver, w.tmp1)
    bracket!(w.tmp1, model.bracket, w.psi_mid, w.tmp2)
    @. Ap = Ap - c * w.tmp1
    return Ap
end

@inline function _maxabs(A::Matrix{T}) where {T}
    m = zero(T)
    @inbounds for i in eachindex(A)
        ai = abs(A[i])
        isnan(ai) && return T(NaN)
        if ai > m
            m = ai
        end
    end
    return m
end

function _solve_schur_pcg!(
        x::Matrix{T},
        model::ReducedMHD{T},
        w::_ChaconWorkspace{T},
        c::T,
        cg_maxiter::Int,
        cg_rtol::T,
        b::Matrix{T}
) where {T}
    r = w.cg_r
    z = w.cg_z
    p = w.cg_p
    Ap = w.cg_Ap

    fill!(x, zero(T))
    s = _maxabs(b)
    if iszero(s)
        return 0
    end
    if !isfinite(s)
        fill!(x, T(NaN))
        return 0
    end

    @. r = b / s
    r0_norm = LinearAlgebra.norm(r)
    tol_abs = cg_rtol * r0_norm

    _apply_pcg_precond!(z, model, r)
    rz = convert(T, LinearAlgebra.dot(r, z))
    if !isfinite(rz)
        fill!(x, T(NaN))
        return 0
    end
    if rz <= zero(T)
        return 0
    end
    copyto!(p, z)

    iters = 0
    for k in 1:cg_maxiter
        iters = k
        _apply_schur!(Ap, model, w, c, p)
        pAp = convert(T, LinearAlgebra.dot(p, Ap))
        if !isfinite(pAp)
            fill!(x, T(NaN))
            break
        end
        if pAp <= zero(T)
            break
        end
        α = rz / pAp
        if !isfinite(α)
            fill!(x, T(NaN))
            break
        end
        @. x = x + α * p
        @. r = r - α * Ap
        r_norm = LinearAlgebra.norm(r)
        if !isfinite(r_norm)
            fill!(x, T(NaN))
            break
        end
        if r_norm <= tol_abs || k == cg_maxiter
            break
        end
        _apply_pcg_precond!(z, model, r)
        rz_new = convert(T, LinearAlgebra.dot(r, z))
        if !isfinite(rz_new)
            fill!(x, T(NaN))
            break
        end
        if rz_new <= zero(T)
            break
        end
        β = rz_new / rz
        @. p = z + β * p
        rz = rz_new
    end

    x .*= s
    return iters
end

function _jacobi_solve!(
        model::ReducedMHD{T},
        w::_ChaconWorkspace{T},
        c::T,
        jacobi_iters::Int,
        cg_maxiter::Int,
        cg_rtol::T,
        has_vj::Bool
) where {T}
    de = model.de
    has_de = !iszero(de)
    de2 = de * de
    max_cg = 0

    for l in 0:(jacobi_iters - 1)
        if l == 0
            copyto!(w.w_cur, w.L)
            bracket!(w.tmp1, model.bracket, w.psi_bar_mid, w.L)
            @. w.rhs = w.b_psi + c * w.tmp1
        else
            bracket!(w.tmp1, model.bracket, w.phi_mid, w.dphi)
            PoissonSolvers.solve!(w.tmp2, model.mass_solver, w.tmp1)
            @. w.w_cur = w.L - c * w.tmp2
            bracket!(w.tmp1, model.bracket, w.psi_bar_mid, w.w_cur)
            dpsi_bar_prev = has_de ? w.dpsi_bar : w.dpsi
            bracket!(w.tmp2, model.bracket, w.phi_mid, dpsi_bar_prev)
            @. w.rhs = w.b_psi + c * w.tmp1 - c * w.tmp2
        end

        iters = _solve_schur_pcg!(w.dpsi, model, w, c, cg_maxiter, cg_rtol, w.rhs)
        if iters > max_cg
            max_cg = iters
        end

        bracket!(w.tmp1, model.bracket, w.psi_mid, w.dpsi)
        PoissonSolvers.solve!(w.tmp2, model.mass_solver, w.tmp1)
        @. w.dphi = w.w_cur + c * w.tmp2

        if has_de && l < jacobi_iters - 1
            _apply_stiffness_defl!(w.tmp2, w.tmp1, w.tmp3, model, w.dpsi)
            if has_vj
                @. w.tmp2 = w.tmp2 + w.vj_tilde
            end
            PoissonSolvers.solve!(w.tmp1, model.mass_solver, w.tmp2)
            @. w.dpsi_bar = w.dpsi + de2 * w.tmp1
        end
    end

    return max_cg
end

# ---------------------------------------------------------------------------
# GeometricSolvers.refresh! and GeometricSolvers.apply_preconditioner!
# ---------------------------------------------------------------------------

function _refresh_fields!(
        w::_ChaconWorkspace{T}, model::ReducedMHD{T, :reduced}
) where {T}
    lay = model.layout
    ω_mid = field_view(w.u_mid, lay, :omega)
    ψ̄_mid = field_view(w.u_mid, lay, :psi_bar)

    copyto!(w.psi_bar_mid, ψ̄_mid)
    _apply_mass!(w.tmp1, w.tmp2, model.M1, model.M2T, ω_mid)
    PoissonSolvers.solve!(w.phi_mid, model.poisson_solver, w.tmp1)

    hs = model.helmholtz_solver
    if hs === nothing
        copyto!(w.psi_mid, ψ̄_mid)
    elseif model.periodic
        ψ_mean = convert(T, LinearAlgebra.dot(model.iota, ψ̄_mid)) / model.area
        @. w.tmp3 = ψ̄_mid - ψ_mean
        _apply_mass!(w.tmp1, w.tmp2, model.M1, model.M2T, w.tmp3)
        PoissonSolvers.solve!(w.psi_mid, hs, w.tmp1)
        @. w.psi_mid = w.psi_mid + ψ_mean
    else
        _apply_mass!(w.tmp1, w.tmp2, model.M1, model.M2T, ψ̄_mid)
        PoissonSolvers.solve!(w.psi_mid, hs, w.tmp1)
    end
    return nothing
end

function _refresh_fields!(
        w::_ChaconWorkspace{T}, model::ReducedMHD{T, :coupled}
) where {T}
    lay = model.layout
    uf = view(w.u_mid, 1:length(lay))
    φ_mid = field_view(uf, lay, :phi)
    ψ_mid = field_view(uf, lay, :psi)
    j_mid = field_view(uf, lay, :j)

    copyto!(w.phi_mid, φ_mid)
    copyto!(w.psi_mid, ψ_mid)
    if iszero(model.de)
        copyto!(w.psi_bar_mid, ψ_mid)
    else
        de2 = model.de * model.de
        @. w.psi_bar_mid = ψ_mid + de2 * j_mid
    end
    return nothing
end

function _refresh_core!(
        pc::ChaconPreconditioner{T},
        x::AbstractVector{T},
        u_prev::AbstractVector{T},
        c::T
) where {T}
    half = inv(convert(T, 2))
    u_mid = pc.work.u_mid
    @inbounds for i in eachindex(u_mid, u_prev, x)
        u_mid[i] = half * u_prev[i] + half * x[i]
    end
    _refresh_fields!(pc.work, pc.model)
    pc.c = c
    pc.ready = true
    return nothing
end

function GeometricSolvers.refresh!(
        pc::ChaconPreconditioner{T}, prob, x::AbstractVector, Fx, p
) where {T}
    if !(hasproperty(p, :model) && hasproperty(p, :u_prev) && hasproperty(p, :dt))
        _throw_pc_params()
    end
    p.model === pc.model || _throw_pc_model_mismatch()
    _check_one_stage_pc("ChaconPreconditioner", p)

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
    _arrays_alias(x, pc.work.u_mid) && _throw_pc_refresh_alias("x")
    _arrays_alias(u_prev, pc.work.u_mid) && _throw_pc_refresh_alias("u_prev")

    # GaussLegendreRK(1) solves for the stage U_1 = x, which is the midpoint itself.
    u_lin = p isa _GaussRKParams{1} ? x : u_prev
    _refresh_core!(pc, x, u_lin, c)
    return nothing
end

function _apply_chacon!(
        z::AbstractVector{T},
        pc::ChaconPreconditioner{T},
        model::ReducedMHD{T, :reduced},
        v::AbstractVector{T}
) where {T}
    w = pc.work
    lay = model.layout
    v_ω = field_view(v, lay, :omega)
    v_ψ̄ = field_view(v, lay, :psi_bar)
    z_ω = field_view(z, lay, :omega)
    z_ψ̄ = field_view(z, lay, :psi_bar)

    ω_bar = model.periodic ? convert(T, sum(v_ω)) / model.area : zero(T)
    copyto!(w.tmp1, v_ω)
    PoissonSolvers.solve!(w.L, model.poisson_solver, w.tmp1)
    copyto!(w.b_psi, v_ψ̄)

    pc.last_cg_iters = _jacobi_solve!(
        model, w, pc.c, pc.jacobi_iters, pc.cg_maxiter, pc.cg_rtol, false
    )

    _apply_stiffness!(w.tmp2, w.tmp1, model.M1, model.K1, model.M2T, model.K2T, w.dphi)
    PoissonSolvers.solve!(w.tmp1, model.mass_solver, w.tmp2)
    if model.periodic
        @. z_ω = w.tmp1 + ω_bar
    else
        copyto!(z_ω, w.tmp1)
    end

    if iszero(model.de)
        copyto!(z_ψ̄, w.dpsi)
    else
        de2 = model.de * model.de
        _apply_stiffness_defl!(w.tmp2, w.tmp1, w.tmp3, model, w.dpsi)
        PoissonSolvers.solve!(w.tmp1, model.mass_solver, w.tmp2)
        @. z_ψ̄ = w.dpsi + de2 * w.tmp1
    end
    return z
end

function _apply_chacon!(
        z::AbstractVector{T},
        pc::ChaconPreconditioner{T},
        model::ReducedMHD{T, :coupled},
        v::AbstractVector{T}
) where {T}
    w = pc.work
    c = pc.c
    lay = model.layout
    n_fields = length(lay)
    n = state_length(model)

    vf = view(v, 1:n_fields)
    zf = view(z, 1:n_fields)
    v_ω = field_view(vf, lay, :omega)
    v_ψ = field_view(vf, lay, :psi)
    v_φ = field_view(vf, lay, :phi)
    v_j = field_view(vf, lay, :j)
    z_ω = field_view(zf, lay, :omega)
    z_ψ = field_view(zf, lay, :psi)
    z_φ = field_view(zf, lay, :phi)
    z_j = field_view(zf, lay, :j)

    @. w.vphi_tilde = -v_φ / c
    @. w.vj_tilde = -v_j / c

    if model.gauge
        δλ = (convert(T, sum(v_ω)) + convert(T, sum(w.vphi_tilde))) / model.area
        v_λ_tilde = -(@inbounds v[n]) / c
        φ_bar = v_λ_tilde / model.area
    else
        δλ = zero(T)
        φ_bar = zero(T)
    end

    PoissonSolvers.solve!(w.tmp1, model.mass_solver, w.vphi_tilde)
    bracket!(w.tmp2, model.bracket, w.phi_mid, w.tmp1)
    @. w.tmp3 = v_ω + w.vphi_tilde + c * w.tmp2

    PoissonSolvers.solve!(w.tmp1, model.mass_solver, w.vj_tilde)
    bracket!(w.tmp2, model.bracket, w.psi_mid, w.tmp1)
    @. w.tmp3 = w.tmp3 + c * w.tmp2

    PoissonSolvers.solve!(w.L, model.poisson_solver, w.tmp3)

    if iszero(model.de)
        copyto!(w.b_psi, v_ψ)
    else
        de2 = model.de * model.de
        @. w.b_psi = v_ψ - de2 * w.vj_tilde
    end

    pc.last_cg_iters = _jacobi_solve!(
        model, w, c, pc.jacobi_iters, pc.cg_maxiter, pc.cg_rtol, true
    )

    copyto!(z_ψ, w.dpsi)
    if model.gauge
        @. z_φ = w.dphi + φ_bar
    else
        copyto!(z_φ, w.dphi)
    end

    _apply_stiffness!(w.tmp2, w.tmp1, model.M1, model.K1, model.M2T, model.K2T, w.dphi)
    @. w.tmp2 = w.tmp2 - w.vphi_tilde
    PoissonSolvers.solve!(w.tmp1, model.mass_solver, w.tmp2)
    if model.gauge
        @. z_ω = w.tmp1 + δλ
    else
        copyto!(z_ω, w.tmp1)
    end

    _apply_stiffness_defl!(w.tmp2, w.tmp1, w.tmp3, model, w.dpsi)
    @. w.tmp2 = w.tmp2 + w.vj_tilde
    PoissonSolvers.solve!(w.tmp1, model.mass_solver, w.tmp2)
    copyto!(z_j, w.tmp1)

    if model.gauge
        @inbounds z[n] = δλ
    end
    return z
end

function GeometricSolvers.apply_preconditioner!(
        z::AbstractVector, pc::ChaconPreconditioner{T}, v::AbstractVector
) where {T}
    pc.ready || _throw_pc_not_refreshed()
    n = state_length(pc.model)
    _check_pc_vec("apply_preconditioner!", "z", z, n, T)
    _check_pc_vec("apply_preconditioner!", "v", v, n, T)
    _arrays_alias(z, v) && _throw_pc_alias()

    all_zero = true
    @inbounds for i in eachindex(v)
        vi = v[i]
        if !isfinite(vi)
            fill!(z, T(NaN))
            pc.last_cg_iters = 0
            return z
        end
        if !iszero(vi)
            all_zero = false
        end
    end
    if all_zero
        fill!(z, zero(T))
        pc.last_cg_iters = 0
        return z
    end
    return _apply_chacon!(z, pc, pc.model, v)
end
