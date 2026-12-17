"""
    DiscreteGradient()

One-stage, second-order, symmetric discrete-gradient time integrator solving the two-point
nonlinear step equation `dg_residual!(F, model, u_prev, u_next, dt) = 0` followed by
[`project_constraints!`](@ref).

For quadratic-energy models that use the default `dg_residual!` and `dg_jvp!` hooks on
[`AbstractFieldModel`](@ref) (such as [`ReducedMHD`](@ref), [`IdealMHD`](@ref), and
[`InertialMHD`](@ref)), `DiscreteGradient()` reduces to [`ImplicitMidpoint`](@ref). For
models with non-quadratic energy (such as [`ToroidalMHDPotential`](@ref)), the polarized two-point
discrete gradient conserves total energy, mass, and quadratic Casimirs to solver tolerance.
"""
struct DiscreteGradient <: AbstractTimeIntegrator end

stages(::DiscreteGradient) = 1

# Step-parameter container passed to GeometricSolvers callbacks. Exposes (model, u_prev, dt)
# for physics-based preconditioner refresh! hooks.
mutable struct _DiscreteGradientParams{T, M <: AbstractFieldModel}
    model::M
    u_prev::Vector{T}
    dt::T
    use_midpoint::Bool
    u_mid::Vector{T}
    diff::Vector{T}
    res_buf::Vector{T}
    e_k::Vector{T}
    col_buf::Vector{T}
end

# The alias check of both one-stage methods; an empty buffer aliases no state vector.
@inline function _check_params_no_alias(
        fn::String, u::AbstractVector, p::Union{_MidpointParams, _DiscreteGradientParams}
)
    _arrays_alias(u, p.u_prev) && _throw_int_alias(fn, "params.u_prev")
    _arrays_alias(u, p.u_mid) && _throw_int_alias(fn, "params.u_mid")
    _arrays_alias(u, p.diff) && _throw_int_alias(fn, "params.diff")
    _arrays_alias(u, p.res_buf) && _throw_int_alias(fn, "params.res_buf")
    _arrays_alias(u, p.e_k) && _throw_int_alias(fn, "params.e_k")
    _arrays_alias(u, p.col_buf) && _throw_int_alias(fn, "params.col_buf")
    return nothing
end

# ---------------------------------------------------------------------------
# Two-point sparse Jacobian prototype (probes nonzero pairs so state-dependent
# terms such as polarized k_DG stay in the sparsity pattern even from rest)
# ---------------------------------------------------------------------------

function _build_dg_sparse_jacobian_prototype(model::AbstractFieldModel)
    T = eltype(model)
    n = state_length(model)

    u_p1 = Vector{T}(undef, n)
    u_p2 = Vector{T}(undef, n)
    u_p3 = Vector{T}(undef, n)
    u_p4 = Vector{T}(undef, n)
    _det_fill!(u_p1, UInt64(0x64675f7370617231))
    _det_fill!(u_p2, UInt64(0x64675f7370617232))
    _det_fill!(u_p3, UInt64(0x64675f7370617233))
    _det_fill!(u_p4, UInt64(0x64675f7370617234))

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
# DiscreteGradient residual, JVP, and dense/sparse Jacobian callbacks
# ---------------------------------------------------------------------------

function _dg_step_residual!(
        F::AbstractVector{T}, x::AbstractVector{T}, p::_DiscreteGradientParams{T}
) where {T}
    if p.use_midpoint
        return _dg_midpoint_residual!(
            F, p.model, p.u_prev, x, p.dt, p.u_mid, p.diff, p.res_buf)
    else
        return dg_residual!(F, p.model, p.u_prev, x, p.dt)
    end
end

function _dg_step_jvp!(
        Jv::AbstractVector{T},
        x::AbstractVector{T},
        v::AbstractVector{T},
        p::_DiscreteGradientParams{T}
) where {T}
    if p.use_midpoint
        return _dg_midpoint_jvp!(
            Jv, p.model, p.u_prev, x, v, p.dt, p.u_mid, p.res_buf)
    else
        return dg_jvp!(Jv, p.model, p.u_prev, x, v, p.dt)
    end
end

function _dg_sparse_jac!(
        J::SparseArrays.SparseMatrixCSC{T, Int},
        x::AbstractVector{T},
        p::_DiscreteGradientParams{T}
) where {T}
    n = length(p.u_prev)
    e_k = p.e_k
    col_buf = p.col_buf
    colptr = J.colptr
    rowval = J.rowval
    nzval = J.nzval
    fill!(e_k, zero(T))
    for k in 1:n
        @inbounds e_k[k] = one(T)
        _dg_step_jvp!(col_buf, x, e_k, p)
        @inbounds e_k[k] = zero(T)
        range = colptr[k]:(colptr[k + 1] - 1)
        @inbounds for idx in range
            nzval[idx] = col_buf[rowval[idx]]
        end
        _check_sparse_column(col_buf, nzval, range, k)
    end
    return J
end

function _dg_dense_jac!(
        J::AbstractMatrix{T}, x::AbstractVector{T}, p::_DiscreteGradientParams{T}
) where {T}
    n = length(p.u_prev)
    e_k = p.e_k
    col_buf = p.col_buf
    fill!(e_k, zero(T))
    for k in 1:n
        @inbounds e_k[k] = one(T)
        _dg_step_jvp!(col_buf, x, e_k, p)
        @inbounds e_k[k] = zero(T)
        @inbounds for i in 1:n
            J[i, k] = col_buf[i]
        end
    end
    return J
end

# ---------------------------------------------------------------------------
# Solver construction for DiscreteGradient
# ---------------------------------------------------------------------------

function _init_dg_step_solver(
        model::AbstractFieldModel,
        params::_DiscreteGradientParams{T},
        x_init::Vector{T},
        linsolve,
        f_abstol_T::T,
        f_reltol_T::T,
        x_abstol_T::T,
        x_reltol_T::T,
        rate_test::Bool,
        max_iterations::Int
) where {T}
    if GeometricSolvers.matrix_free(linsolve)
        prob = GeometricSolvers.NonlinearProblem(_dg_step_residual!)
        nl_method = GeometricSolvers.Newton(;
            linsolve = linsolve,
            jacobian = GeometricSolvers.JVPFunction(_dg_step_jvp!)
        )
    elseif linsolve isa GeometricSolvers.UMFPACKFactorization
        if !(T === Float64 || T === ComplexF64)
            throw(ArgumentError(
                "init_integrator: UMFPACKFactorization requires Float64 model precision, got $T"))
        end
        J_proto = _build_dg_sparse_jacobian_prototype(model)
        prob = GeometricSolvers.NonlinearProblem(
            _dg_step_residual!, _dg_sparse_jac!; jacobian_prototype = J_proto)
        nl_method = GeometricSolvers.Newton(; linsolve = linsolve)
    else
        prob = GeometricSolvers.NonlinearProblem(_dg_step_residual!, _dg_dense_jac!)
        nl_method = GeometricSolvers.Newton(; linsolve = linsolve)
    end
    return GeometricSolvers.init(
        prob,
        x_init,
        nl_method,
        params;
        f_abstol = f_abstol_T,
        f_reltol = f_reltol_T,
        x_abstol = x_abstol_T,
        x_reltol = x_reltol_T,
        rate_test = rate_test,
        max_iterations = max_iterations
    )
end

function _uses_default_dg_hooks(model::AbstractFieldModel, ::Type{T}) where {T}
    M = typeof(model)
    default_res = which(
        dg_residual!,
        Tuple{AbstractVector, AbstractFieldModel, AbstractVector, AbstractVector, Real}
    )
    default_jvp = which(
        dg_jvp!,
        Tuple{
            AbstractVector, AbstractFieldModel, AbstractVector,
            AbstractVector, AbstractVector, Real
        }
    )
    model_res = which(dg_residual!, Tuple{Vector{T}, M, Vector{T}, Vector{T}, T})
    model_jvp = which(dg_jvp!, Tuple{Vector{T}, M, Vector{T}, Vector{T}, Vector{T}, T})
    return (model_res === default_res) && (model_jvp === default_jvp)
end

function _build_solver(
        model::AbstractFieldModel,
        ::DiscreteGradient,
        dt_T::T,
        linsolve,
        f_abstol_T::T,
        f_reltol_T::T,
        x_abstol_T::T,
        x_reltol_T::T,
        rate_test::Bool,
        max_iterations::Int
) where {T}
    n = state_length(model)
    is_mf = GeometricSolvers.matrix_free(linsolve)
    use_midpoint = _uses_default_dg_hooks(model, T)
    u_mid = use_midpoint ? Vector{T}(undef, n) : Vector{T}()
    diff = use_midpoint ? Vector{T}(undef, n) : Vector{T}()
    res_buf = use_midpoint ? Vector{T}(undef, n) : Vector{T}()
    e_k = is_mf ? Vector{T}() : zeros(T, n)
    col_buf = is_mf ? Vector{T}() : Vector{T}(undef, n)

    params = _DiscreteGradientParams{T, typeof(model)}(
        model,
        zeros(T, n),
        dt_T,
        use_midpoint,
        u_mid,
        diff,
        res_buf,
        e_k,
        col_buf
    )
    x_init = zeros(T, n)
    solver = _init_dg_step_solver(
        model,
        params,
        x_init,
        linsolve,
        f_abstol_T,
        f_reltol_T,
        x_abstol_T,
        x_reltol_T,
        rate_test,
        max_iterations
    )
    return params, solver, n
end

# ---------------------------------------------------------------------------
# Trial prediction and state reconstruction hooks of both one-stage methods, whose trial is the
# next state
# ---------------------------------------------------------------------------

@inline function _predict_trial!(
        cache::IntegratorCache{T, <:Union{ImplicitMidpoint, DiscreteGradient}},
        u::AbstractVector{T},
        dt_T::T
) where {T}
    _predict_at!(cache.trial, u, cache.history, dt_T, one(T))
    return cache.trial
end

@inline function _fill_previous_trial!(
        cache::IntegratorCache{T, <:Union{ImplicitMidpoint, DiscreteGradient}},
        u::AbstractVector{T}
) where {T}
    copyto!(cache.trial, u)
    return cache.trial
end

@inline function _reconstruct_next!(
        cache::IntegratorCache{T, <:Union{ImplicitMidpoint, DiscreteGradient}}
) where {T}
    copyto!(cache.next_buf, cache.trial)
    return cache.next_buf
end
