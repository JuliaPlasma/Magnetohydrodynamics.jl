"""
    GaussLegendreRK(s::Integer)

Symplectic, A-stable, ``s``-stage Gauss–Legendre Runge–Kutta time integrator of classical
order ``2s`` for ``s \\in \\{1, 2, 3\\}``.

Solves the stage equations
``\\mathbb{M}(U_i - u^n) - \\Delta t \\sum_{j=1}^s a_{ij}\\,r(U_j) = 0``
directly for the stacked internal stages ``U = (U_1, \\dots, U_s) \\in \\mathbb{R}^{s n}``
without inverting ``\\mathbb{M}``, reconstructs
``u^{n+1} = u^n + \\sum_{i=1}^s d_i\\,(U_i - u^n)`` with ``d^\\top = b^\\top A^{-1}``,
and applies [`project_constraints!`](@ref).
"""
struct GaussLegendreRK{S} <: AbstractTimeIntegrator
    function GaussLegendreRK{S}() where {S}
        if !(S isa Int) || S < 1 || S > 3
            throw(ArgumentError(
                "GaussLegendreRK: number of stages must be 1, 2, or 3, got $(repr(S))"))
        end
        return new{S}()
    end
end

function GaussLegendreRK(s::Integer)
    if s isa Bool || s < 1 || s > 3
        throw(ArgumentError(
            "GaussLegendreRK: number of stages must be 1, 2, or 3 (not Bool), got $(repr(s))"))
    end
    return GaussLegendreRK{Int(s)}()
end

stages(::GaussLegendreRK{S}) where {S} = S

# Exact Gauss-Legendre Butcher tableaux (A, b, c) and reconstruction weights d = (b' * inv(A))'
# computed in BigFloat and rounded once to target precision T.
function _gauss_legendre_tableau(::Val{1}, ::Type{T}) where {T}
    A = ((convert(T, 1 // 2),),)
    b = (convert(T, 1),)
    c = (convert(T, 1 // 2),)
    d = (convert(T, 2),)
    return A, b, c, d
end

function _gauss_legendre_tableau(::Val{2}, ::Type{T}) where {T}
    r3 = sqrt(BigFloat(3))
    alpha = r3 / 6
    A = (
        (convert(T, BigFloat(1) / 4), convert(T, BigFloat(1) / 4 - alpha)),
        (convert(T, BigFloat(1) / 4 + alpha), convert(T, BigFloat(1) / 4))
    )
    b = (convert(T, 1 // 2), convert(T, 1 // 2))
    c = (convert(T, BigFloat(1) / 2 - alpha), convert(T, BigFloat(1) / 2 + alpha))
    d = (convert(T, -r3), convert(T, r3))
    return A, b, c, d
end

function _gauss_legendre_tableau(::Val{3}, ::Type{T}) where {T}
    r15 = sqrt(BigFloat(15))
    A = (
        (
            convert(T, BigFloat(5) / 36),
            convert(T, BigFloat(2) / 9 - r15 / 15),
            convert(T, BigFloat(5) / 36 - r15 / 30)
        ),
        (
            convert(T, BigFloat(5) / 36 + r15 / 24),
            convert(T, BigFloat(2) / 9),
            convert(T, BigFloat(5) / 36 - r15 / 24)
        ),
        (
            convert(T, BigFloat(5) / 36 + r15 / 30),
            convert(T, BigFloat(2) / 9 + r15 / 15),
            convert(T, BigFloat(5) / 36)
        )
    )
    b = (
        convert(T, BigFloat(5) / 18),
        convert(T, BigFloat(4) / 9),
        convert(T, BigFloat(5) / 18)
    )
    c = (
        convert(T, BigFloat(1) / 2 - r15 / 10),
        convert(T, BigFloat(1) / 2),
        convert(T, BigFloat(1) / 2 + r15 / 10)
    )
    d = (
        convert(T, BigFloat(5) / 3),
        convert(T, BigFloat(-4) / 3),
        convert(T, BigFloat(5) / 3)
    )
    return A, b, c, d
end

mutable struct _GaussRKParams{S, T, M <: AbstractFieldModel}
    model::M
    u_prev::Vector{T}
    dt::T
    A::NTuple{S, NTuple{S, T}}
    b::NTuple{S, T}
    c::NTuple{S, T}
    d::NTuple{S, T}
    diff::Vector{T}
    stage_res::NTuple{S, Vector{T}}
    e_k::Vector{T}
    col_m::Vector{T}
    col_jr::Vector{T}
    jac_coloring::_SparseColumnColoring{T}
end

@inline function _check_params_no_alias(
        fn::String, u::AbstractVector, p::_GaussRKParams{S}
) where {S}
    _arrays_alias(u, p.u_prev) && _throw_int_alias(fn, "params.u_prev")
    _arrays_alias(u, p.diff) && _throw_int_alias(fn, "params.diff")
    for i in 1:S
        _arrays_alias(u, p.stage_res[i]) && _throw_int_alias(fn, "params.stage_res")
    end
    _arrays_alias(u, p.e_k) && _throw_int_alias(fn, "params.e_k")
    _arrays_alias(u, p.col_m) && _throw_int_alias(fn, "params.col_m")
    _arrays_alias(u, p.col_jr) && _throw_int_alias(fn, "params.col_jr")
    _check_coloring_no_alias(fn, u, p.jac_coloring)
    return nothing
end

# ---------------------------------------------------------------------------
# GaussLegendreRK residual, JVP, and sparse/dense Jacobian callbacks
# ---------------------------------------------------------------------------

function _gauss_rk_residual!(
        F::AbstractVector{T}, U::AbstractVector{T}, p::_GaussRKParams{S, T}
) where {S, T}
    n = length(p.u_prev)
    u_prev = p.u_prev
    diff = p.diff
    stage_res = p.stage_res
    A = p.A
    dt = p.dt

    for j in 1:S
        off_j = (j - 1) * n
        Uj = view(U, (off_j + 1):(off_j + n))
        residual!(stage_res[j], p.model, Uj)
    end

    for i in 1:S
        off_i = (i - 1) * n
        Ui = view(U, (off_i + 1):(off_i + n))
        Fi = view(F, (off_i + 1):(off_i + n))
        @inbounds for k in 1:n
            diff[k] = Ui[k] - u_prev[k]
        end
        mass_apply!(Fi, p.model, diff)
        Ai = A[i]
        for j in 1:S
            coeff = dt * Ai[j]
            rj = stage_res[j]
            @inbounds for k in 1:n
                Fi[k] -= coeff * rj[k]
            end
        end
    end
    return F
end

function _gauss_rk_jvp!(
        Jv::AbstractVector{T},
        U::AbstractVector{T},
        V::AbstractVector{T},
        p::_GaussRKParams{S, T}
) where {S, T}
    n = length(p.u_prev)
    stage_res = p.stage_res
    A = p.A
    dt = p.dt

    for j in 1:S
        off_j = (j - 1) * n
        Uj = view(U, (off_j + 1):(off_j + n))
        Vj = view(V, (off_j + 1):(off_j + n))
        jvp!(stage_res[j], p.model, Uj, Vj)
    end

    for i in 1:S
        off_i = (i - 1) * n
        Vi = view(V, (off_i + 1):(off_i + n))
        Jvi = view(Jv, (off_i + 1):(off_i + n))
        mass_apply!(Jvi, p.model, Vi)
        Ai = A[i]
        for j in 1:S
            coeff = dt * Ai[j]
            jrj = stage_res[j]
            @inbounds for k in 1:n
                Jvi[k] -= coeff * jrj[k]
            end
        end
    end
    return Jv
end

# Entry (p_stage, r) of the stage-q block column: -dt A[p][q] J_r + [p == q] M_r
@inline function _gauss_rk_entry(A, dt, col_m, col_jr, p_stage::Int, q::Int, r::Int)
    val = -dt * A[p_stage][q] * col_jr[r]
    if p_stage == q
        val += col_m[r]
    end
    return val
end

@inline function _fill_gauss_rk_color_stage!(
        nzval::Vector{T},
        colptr::Vector{Int},
        rowval::Vector{Int},
        A::NTuple{S, NTuple{S, T}},
        dt::T,
        col_m::Vector{T},
        col_jr::Vector{T},
        cols::Vector{Int},
        off_q::Int,
        q::Int,
        n::Int
) where {S, T}
    @inbounds for k in cols
        gcol = off_q + k
        for idx in colptr[gcol]:(colptr[gcol + 1] - 1)
            grow = rowval[idx]
            p_stage = (grow - 1) ÷ n + 1
            r = grow - (p_stage - 1) * n
            nzval[idx] = _gauss_rk_entry(A, dt, col_m, col_jr, p_stage, q, r)
        end
    end
    return nothing
end

@inline function _gauss_rk_freivalds_mismatch(
        jw::Vector{T},
        abs_jw::Vector{T},
        A::NTuple{S, NTuple{S, T}},
        dt::T,
        col_m::Vector{T},
        col_jr::Vector{T},
        q::Int,
        n::Int
) where {S, T}
    N = S * n
    @inbounds for p_stage in 1:S
        row_off = (p_stage - 1) * n
        for r in 1:n
            grow = row_off + r
            y_r = _gauss_rk_entry(A, dt, col_m, col_jr, p_stage, q, r)
            tol = _sparse_miss_tol(N, real(abs_jw[grow]))
            if !isfinite(tol) || !isfinite(y_r) || !isfinite(jw[grow]) ||
               abs(y_r - jw[grow]) > tol
                return true
            end
        end
    end
    return false
end

@noinline function _probe_gauss_rk_pattern_miss!(
        J::SparseArrays.SparseMatrixCSC{T, Int},
        Uq::AbstractVector{T},
        p::_GaussRKParams{S, T},
        off_q::Int,
        q::Int
) where {S, T}
    n = length(p.u_prev)
    N = S * n
    e_k = p.e_k
    col_m = p.col_m
    col_jr = p.col_jr
    A = p.A
    dt = p.dt
    colptr = J.colptr
    rowval = J.rowval
    nzval = J.nzval
    fill!(e_k, zero(T))
    for k in 1:n
        @inbounds e_k[k] = one(T)
        mass_apply!(col_m, p.model, e_k)
        jvp!(col_jr, p.model, Uq, e_k)
        @inbounds e_k[k] = zero(T)
        gcol = off_q + k
        range = colptr[gcol]:(colptr[gcol + 1] - 1)
        cmax = zero(real(T))
        @inbounds for p_stage in 1:S
            for r in 1:n
                v = abs(_gauss_rk_entry(A, dt, col_m, col_jr, p_stage, q, r))
                cmax = max(cmax, v)
            end
        end
        tol = _sparse_miss_tol(N, cmax)
        n_all = 0
        @inbounds for p_stage in 1:S
            for r in 1:n
                n_all += abs(_gauss_rk_entry(A, dt, col_m, col_jr, p_stage, q, r)) > tol
            end
        end
        n_pat = 0
        @inbounds for idx in range
            grow = rowval[idx]
            p_stage = (grow - 1) ÷ n + 1
            r = grow - (p_stage - 1) * n
            val = _gauss_rk_entry(A, dt, col_m, col_jr, p_stage, q, r)
            nzval[idx] = val
            n_pat += abs(val) > tol
        end
        n_pat == n_all || _throw_sparse_pattern_miss(gcol)
    end
    return J
end

function _gauss_rk_sparse_jac!(
        J::SparseArrays.SparseMatrixCSC{T, Int},
        U::AbstractVector{T},
        p::_GaussRKParams{S, T}
) where {S, T}
    n = length(p.u_prev)
    N = S * n
    e_k = p.e_k
    col_m = p.col_m
    col_jr = p.col_jr
    A = p.A
    dt = p.dt
    colptr = J.colptr
    rowval = J.rowval
    nzval = J.nzval

    # Fast path: all S stages share the cached single-stage column coloring, so each color evaluates
    # `mass_apply!` once and `jvp!` once per stage, followed by one Freivalds check per stage.
    all_shared = true
    for q in 1:S
        if !_coloring_matches(p.jac_coloring, J, N, n, (q - 1) * n)
            all_shared = false
            break
        end
    end

    fill!(e_k, zero(T))
    if all_shared
        coloring = p.jac_coloring
        color_cols = coloring.color_cols
        for cols in color_cols
            @inbounds for k in cols
                e_k[k] = one(T)
            end
            mass_apply!(col_m, p.model, e_k)
            for q in 1:S
                off_q = (q - 1) * n
                Uq = view(U, (off_q + 1):(off_q + n))
                jvp!(col_jr, p.model, Uq, e_k)
                _fill_gauss_rk_color_stage!(
                    nzval, colptr, rowval, A, dt, col_m, col_jr, cols, off_q, q, n)
            end
            @inbounds for k in cols
                e_k[k] = zero(T)
            end
        end
        w = coloring.freivalds_w
        jw = coloring.freivalds_jw
        abs_jw = coloring.freivalds_abs_jw
        mass_apply!(col_m, p.model, w)
        for q in 1:S
            off_q = (q - 1) * n
            Uq = view(U, (off_q + 1):(off_q + n))
            jvp!(col_jr, p.model, Uq, w)
            _sparse_freivalds_products!(jw, abs_jw, J, w, off_q)
            if _gauss_rk_freivalds_mismatch(jw, abs_jw, A, dt, col_m, col_jr, q, n)
                _probe_gauss_rk_pattern_miss!(J, Uq, p, off_q, q)
                q < S && mass_apply!(col_m, p.model, w)
            end
        end
    else
        for q in 1:S
            off_q = (q - 1) * n
            Uq = view(U, (off_q + 1):(off_q + n))
            coloring = _resolve_coloring(p.jac_coloring, J, N, n, off_q)
            color_cols = coloring.color_cols
            for cols in color_cols
                @inbounds for k in cols
                    e_k[k] = one(T)
                end
                mass_apply!(col_m, p.model, e_k)
                jvp!(col_jr, p.model, Uq, e_k)
                @inbounds for k in cols
                    e_k[k] = zero(T)
                end
                _fill_gauss_rk_color_stage!(
                    nzval, colptr, rowval, A, dt, col_m, col_jr, cols, off_q, q, n)
            end
            w = coloring.freivalds_w
            jw = coloring.freivalds_jw
            abs_jw = coloring.freivalds_abs_jw
            mass_apply!(col_m, p.model, w)
            jvp!(col_jr, p.model, Uq, w)
            _sparse_freivalds_products!(jw, abs_jw, J, w, off_q)
            if _gauss_rk_freivalds_mismatch(jw, abs_jw, A, dt, col_m, col_jr, q, n)
                _probe_gauss_rk_pattern_miss!(J, Uq, p, off_q, q)
            end
        end
    end
    return J
end

function _gauss_rk_dense_jac!(
        J::AbstractMatrix{T}, U::AbstractVector{T}, p::_GaussRKParams{S, T}
) where {S, T}
    n = length(p.u_prev)
    e_k = p.e_k
    col_m = p.col_m
    col_jr = p.col_jr
    A = p.A
    dt = p.dt

    fill!(e_k, zero(T))
    for k in 1:n
        @inbounds e_k[k] = one(T)
        mass_apply!(col_m, p.model, e_k)
        for q in 1:S
            off_q = (q - 1) * n
            Uq = view(U, (off_q + 1):(off_q + n))
            jvp!(col_jr, p.model, Uq, e_k)
            gcol = off_q + k
            for p_stage in 1:S
                row_off = (p_stage - 1) * n
                coeff = -dt * A[p_stage][q]
                if p_stage == q
                    @inbounds for r in 1:n
                        J[row_off + r, gcol] = col_m[r] + coeff * col_jr[r]
                    end
                else
                    @inbounds for r in 1:n
                        J[row_off + r, gcol] = coeff * col_jr[r]
                    end
                end
            end
        end
        @inbounds e_k[k] = zero(T)
    end
    return J
end

# ---------------------------------------------------------------------------
# Solver construction, prediction, and reconstruction hooks for GaussLegendreRK
# ---------------------------------------------------------------------------

function _build_solver(
        model::AbstractFieldModel,
        ::GaussLegendreRK{S},
        dt_T::T,
        linsolve,
        f_abstol_T::T,
        f_reltol_T::T,
        x_abstol_T::T,
        x_reltol_T::T,
        rate_test::Bool,
        max_iterations::Int
) where {S, T}
    n = state_length(model)
    N = S * n
    A, b, c, d = _gauss_legendre_tableau(Val(S), T)
    is_mf = GeometricSolvers.matrix_free(linsolve)
    e_k = is_mf ? Vector{T}() : zeros(T, n)
    col_m = is_mf ? Vector{T}() : Vector{T}(undef, n)
    col_jr = is_mf ? Vector{T}() : Vector{T}(undef, n)
    stage_res = ntuple(_ -> Vector{T}(undef, n), Val(S))

    params = _GaussRKParams{S, T, typeof(model)}(
        model,
        zeros(T, n),
        dt_T,
        A,
        b,
        c,
        d,
        Vector{T}(undef, n),
        stage_res,
        e_k,
        col_m,
        col_jr,
        _empty_coloring(T)
    )
    x_init = zeros(T, N)
    solver = _init_step_solver(
        model,
        S,
        params,
        x_init,
        _gauss_rk_residual!,
        _gauss_rk_jvp!,
        _gauss_rk_sparse_jac!,
        _gauss_rk_dense_jac!,
        linsolve,
        f_abstol_T,
        f_reltol_T,
        x_abstol_T,
        x_reltol_T,
        rate_test,
        max_iterations
    )
    return params, solver, N
end

@inline function _predict_trial!(
        cache::IntegratorCache{T, GaussLegendreRK{S}}, u::AbstractVector{T}, dt_T::T
) where {S, T}
    n = cache.n
    c = cache.params.c
    trial = cache.trial
    hist = cache.history
    for i in 1:S
        off = (i - 1) * n
        _predict_at!(view(trial, (off + 1):(off + n)), u, hist, dt_T, c[i])
    end
    return trial
end

@inline function _fill_previous_trial!(
        cache::IntegratorCache{T, GaussLegendreRK{S}}, u::AbstractVector{T}
) where {S, T}
    n = cache.n
    trial = cache.trial
    for i in 1:S
        off = (i - 1) * n
        copyto!(view(trial, (off + 1):(off + n)), u)
    end
    return trial
end

@inline function _reconstruct_next!(
        cache::IntegratorCache{T, GaussLegendreRK{S}}
) where {S, T}
    n = cache.n
    u_prev = cache.params.u_prev
    trial = cache.trial
    next_buf = cache.next_buf
    d = cache.params.d
    copyto!(next_buf, u_prev)
    for i in 1:S
        di = d[i]
        off = (i - 1) * n
        @inbounds for k in 1:n
            next_buf[k] += di * (trial[off + k] - u_prev[k])
        end
    end
    return next_buf
end
