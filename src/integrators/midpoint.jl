"""
    AbstractTimeIntegrator

Abstract supertype for implicit structure-preserving time integrators advancing any
[`AbstractFieldModel`](@ref) representing ``\\mathbb{M}\\,\\dot{u} = r(u)``.

Concrete subtypes are [`ImplicitMidpoint`](@ref), [`GaussLegendreRK`](@ref),
[`DiscreteGradient`](@ref), and [`MetriplecticStrangSplitting`](@ref).
"""
abstract type AbstractTimeIntegrator end

"""
    ImplicitMidpoint()

One-stage, second-order, symplectic implicit midpoint time integrator solving
``\\mathbb{M}(u^{n+1} - u^n) - \\Delta t\\,r\\bigl(\\tfrac{1}{2}(u^n + u^{n+1})\\bigr) = 0``
followed by [`project_constraints!`](@ref).
"""
struct ImplicitMidpoint <: AbstractTimeIntegrator end

"""
    stages(method::AbstractTimeIntegrator) -> Int

Return the number of implicit nonlinear stages of `method`.
"""
stages(::ImplicitMidpoint) = 1

# Distance-2 column coloring of a sparse Jacobian pattern: two columns share a color only when
# their pattern row sets are disjoint. Evaluating one JVP along the indicator vector of each color
# recovers every pattern entry in that color without interference, and a Freivalds check against
# one extra JVP along a fixed stratified weight vector detects off-pattern nonzeros.
struct _SparseColumnColoring{T}
    nrows::Int
    ncols::Int
    colptr::Vector{Int}
    rowval::Vector{Int}
    color_cols::Vector{Vector{Int}}
    freivalds_w::Vector{T}
    freivalds_jw::Vector{T}
    freivalds_abs_jw::Vector{T}
end

function _empty_coloring(::Type{T}) where {T}
    return _SparseColumnColoring{T}(
        0, 0, Int[], Int[], Vector{Int}[], T[], T[], T[])
end

# Deterministic stratified weights in [-1.5, -0.5] ∪ [0.5, 1.5]: every entry satisfies
# 0.5 <= |w[k]| <= 1.5, and any two columns in the same color of size m satisfy
# |w[k1] - w[k2]| >= 1 / m so covered-row off-pattern entries cannot cancel cleanly.
function _fill_freivalds_weights!(
        w::Vector{T}, color_cols::Vector{Vector{Int}}
) where {T}
    s = UInt64(0x6672656976616c64)
    @inbounds for cols in color_cols
        m = length(cols)
        inv_m = 2.0 / m
        for j in 1:m
            s += 0x9e3779b97f4a7c15
            z = s
            z = (z ⊻ (z >> 30)) * 0xbf58476d1ce4e5b9
            z = (z ⊻ (z >> 27)) * 0x94d049bb133111eb
            z = z ⊻ (z >> 31)
            u = Float64(z >> 11) * 0x1.0p-53
            pos = ((j - 1) + (0.25 + 0.5 * u)) * inv_m
            w[cols[j]] = convert(T, pos < 1.0 ? pos - 1.5 : pos - 0.5)
        end
    end
    return w
end

# Greedy distance-2 column coloring of columns `(col_offset + 1):(col_offset + ncols)` of a sparse
# matrix with `nrows` rows. Stores normalized 1-based `colptr` and `rowval` for cache matching.
function _color_sparse_columns(
        ::Type{T}, colptr::Vector{Int}, rowval::Vector{Int}, nrows::Int, ncols::Int,
        col_offset::Int = 0
) where {T}
    p0 = colptr[col_offset + 1]
    p1 = colptr[col_offset + ncols + 1]
    nnz_sub = p1 - p0
    sub_colptr = Vector{Int}(undef, ncols + 1)
    @inbounds for k in 1:(ncols + 1)
        sub_colptr[k] = colptr[col_offset + k] - p0 + 1
    end
    sub_rowval = Vector{Int}(undef, nnz_sub)
    @inbounds for idx in 1:nnz_sub
        sub_rowval[idx] = rowval[p0 + idx - 1]
    end

    # Build CSR row-to-column adjacency in O(nnz_sub).
    row_counts = zeros(Int, nrows)
    @inbounds for idx in 1:nnz_sub
        row_counts[sub_rowval[idx]] += 1
    end
    row_ptrs = Vector{Int}(undef, nrows + 1)
    row_ptrs[1] = 1
    @inbounds for r in 1:nrows
        row_ptrs[r + 1] = row_ptrs[r] + row_counts[r]
    end
    row_cols = Vector{Int}(undef, nnz_sub)
    fill!(row_counts, 0)
    @inbounds for k in 1:ncols
        for idx in sub_colptr[k]:(sub_colptr[k + 1] - 1)
            r = sub_rowval[idx]
            pos = row_ptrs[r] + row_counts[r]
            row_cols[pos] = k
            row_counts[r] += 1
        end
    end

    # Greedy distance-2 coloring: column k cannot share a color with any already-colored column
    # that has a nonzero in any row of column k.
    color = zeros(Int, ncols)
    used = zeros(Int, ncols)
    n_colors = 0
    @inbounds for k in 1:ncols
        for idx in sub_colptr[k]:(sub_colptr[k + 1] - 1)
            r = sub_rowval[idx]
            for p in row_ptrs[r]:(row_ptrs[r + 1] - 1)
                cj = color[row_cols[p]]
                if cj != 0
                    used[cj] = k
                end
            end
        end
        c = 1
        while c <= n_colors && used[c] == k
            c += 1
        end
        if c > n_colors
            n_colors = c
        end
        color[k] = c
    end

    color_cols = [Int[] for _ in 1:n_colors]
    @inbounds for k in 1:ncols
        push!(color_cols[color[k]], k)
    end
    freivalds_w = Vector{T}(undef, ncols)
    _fill_freivalds_weights!(freivalds_w, color_cols)
    return _SparseColumnColoring{T}(
        nrows, ncols, sub_colptr, sub_rowval, color_cols,
        freivalds_w, Vector{T}(undef, nrows), Vector{T}(undef, nrows))
end

# Returns true when `coloring` matches columns `(col_offset + 1):(col_offset + ncols)` of `J`.
function _coloring_matches(
        coloring::_SparseColumnColoring, J::SparseArrays.SparseMatrixCSC,
        nrows::Int, ncols::Int, col_offset::Int = 0
)
    coloring.nrows == nrows && coloring.ncols == ncols || return false
    c_colptr = coloring.colptr
    length(c_colptr) == ncols + 1 || return false
    colptr = J.colptr
    rowval = J.rowval
    p0 = colptr[col_offset + 1]
    nnz_sub = colptr[col_offset + ncols + 1] - p0
    c_rowval = coloring.rowval
    length(c_rowval) == nnz_sub || return false
    @inbounds for k in 1:(ncols + 1)
        colptr[col_offset + k] - p0 + 1 == c_colptr[k] || return false
    end
    @inbounds for idx in 1:nnz_sub
        rowval[p0 + idx - 1] == c_rowval[idx] || return false
    end
    return true
end

function _resolve_coloring(
        cached::_SparseColumnColoring{T}, J::SparseArrays.SparseMatrixCSC{T, Int},
        nrows::Int, ncols::Int, col_offset::Int = 0
) where {T}
    if _coloring_matches(cached, J, nrows, ncols, col_offset)
        return cached
    end
    return _color_sparse_columns(T, J.colptr, J.rowval, nrows, ncols, col_offset)
end

@inline function _check_coloring_no_alias(
        fn::String, u::AbstractVector, coloring::_SparseColumnColoring
)
    _arrays_alias(u, coloring.freivalds_w) &&
        _throw_int_alias(fn, "jac_coloring.freivalds_w")
    _arrays_alias(u, coloring.freivalds_jw) &&
        _throw_int_alias(fn, "jac_coloring.freivalds_jw")
    _arrays_alias(u, coloring.freivalds_abs_jw) &&
        _throw_int_alias(fn, "jac_coloring.freivalds_abs_jw")
    return nothing
end

# Step-parameter container passed to GeometricSolvers callbacks. Exposes (model, u_prev, dt)
# for physics-based preconditioner refresh! hooks.
mutable struct _MidpointParams{T, M <: AbstractFieldModel}
    model::M
    u_prev::Vector{T}
    dt::T
    u_mid::Vector{T}
    diff::Vector{T}
    res_buf::Vector{T}
    e_k::Vector{T}
    col_buf::Vector{T}
    jac_coloring::_SparseColumnColoring{T}
end

"""
    IntegratorCache

Persistent workspace and nonlinear solver cache returned by [`init_integrator`](@ref) for
allocation-free stepping via [`step!`](@ref), multi-step integration via [`integrate!`](@ref),
and deterministic state reset via [`reset!`](@ref).
"""
mutable struct IntegratorCache{
    T,
    MT <: AbstractTimeIntegrator,
    M <: AbstractFieldModel,
    P <: AbstractPredictor,
    PR,
    SLV
}
    model::M
    method::MT
    dt::T
    n::Int
    u::Vector{T}
    trial::Vector{T}
    next_buf::Vector{T}
    params::PR
    solver::SLV
    history::_PredictorHistory{T, P}
    steps::Int
    # Jacobian–vector products of every solve of the last `step!`, a discarded one included;
    # 0 for a direct solver
    last_jvp_calls::Int
end

Base.eltype(::IntegratorCache{T}) where {T} = T
Base.eltype(::Type{<:IntegratorCache{T}}) where {T} = T

# ---------------------------------------------------------------------------
# Argument validation helpers
# ---------------------------------------------------------------------------

@noinline function _throw_int_offset(fn::String, arg::String)
    throw(ArgumentError("$fn: $arg must use 1-based indexing"))
end

@noinline function _throw_int_length(fn::String, arg::String, got::Int, expected::Int)
    throw(DimensionMismatch("$fn: $arg has length $got, expected $expected"))
end

@noinline function _throw_int_eltype(fn::String, arg::String, gotT::Type, expectedT::Type)
    throw(ArgumentError(
        "$fn: $arg element type $gotT must match integrator element type $expectedT"))
end

@noinline function _throw_int_dt(fn::String, dt, ::Type{T}) where {T}
    throw(ArgumentError(
        "$fn: dt must be a finite positive Real representable in $T (not Bool), got $(repr(dt))"))
end

@noinline function _throw_int_tol(fn::String, name::String, val, ::Type{T}) where {T}
    throw(ArgumentError(
        "$fn: $name must be a finite non-negative Real representable in $T (not Bool), got $(repr(val))"))
end

@noinline function _throw_int_alias(fn::String, buf::String)
    throw(ArgumentError("$fn: u must not alias internal cache buffer $buf"))
end

@inline function _check_cache_no_alias(
        fn::String, u::AbstractVector, cache::IntegratorCache
)
    _arrays_alias(u, cache.trial) && _throw_int_alias(fn, "trial")
    _arrays_alias(u, cache.next_buf) && _throw_int_alias(fn, "next_buf")
    hist = cache.history
    _arrays_alias(u, hist.u1) && _throw_int_alias(fn, "history.u1")
    _arrays_alias(u, hist.u2) && _throw_int_alias(fn, "history.u2")
    _arrays_alias(u, hist.u3) && _throw_int_alias(fn, "history.u3")
    _check_params_no_alias(fn, u, cache.params)
    return nothing
end

@inline function _check_state_vec(
        fn::String, arg::String, v::AbstractVector, n::Int, ::Type{T}
) where {T}
    Base.has_offset_axes(v) && _throw_int_offset(fn, arg)
    length(v) == n || _throw_int_length(fn, arg, length(v), n)
    eltype(v) === T || _throw_int_eltype(fn, arg, eltype(v), T)
    return nothing
end

@inline function _validate_dt(fn::String, dt, ::Type{T}) where {T}
    if !(dt isa Real) || dt isa Bool || !isfinite(dt) || dt <= 0
        _throw_int_dt(fn, dt, T)
    end
    dt_T = convert(T, dt)
    if !isfinite(dt_T) || dt_T <= zero(T)
        _throw_int_dt(fn, dt, T)
    end
    return dt_T
end

@inline function _validate_nonneg_tol(fn::String, name::String, val, ::Type{T}) where {T}
    if !(val isa Real) || val isa Bool || !isfinite(val) || val < 0
        _throw_int_tol(fn, name, val, T)
    end
    v = convert(T, val)
    isfinite(v) || _throw_int_tol(fn, name, val, T)
    return v
end

function _default_linsolve()
    return GeometricSolvers.GMRES(;
        maxiter = 100,
        restart = 50,
        flexible = true,
        forcing = GeometricSolvers.EisenstatWalkerChoice2()
    )
end

# ---------------------------------------------------------------------------
# Model-agnostic sparse Jacobian pattern probe (UMFPACKFactorization path)
# ---------------------------------------------------------------------------

# The probe patterns keep the entries that are nonzero at fixed probe states, and the sparse
# Jacobian fills write only those entries. A state can make an entry nonzero that is zero at every
# probe, for example a coefficient that vanishes below a threshold, and the pattern then drops it.
# Each colored fill verifies `J * w` against one extra JVP along a fixed stratified weight vector
# `w` with per-row tolerance `n * eps(real(T)) * (|J| * |w|)_r` (zero on empty rows, and immune to
# scale disparities across columns). On any row mismatch, the slow error path probes columns
# individually to throw on the exact offending column: GeometricSolvers fixes the pattern of an
# UMFPACK factor when the integrator is initialised.
@inline _sparse_miss_tol(n::Int, scale::RT) where {RT <: Real} = n * eps(RT) * scale

@inline function _count_above(col::AbstractVector, tol)
    nz = 0
    @inbounds for v in col
        nz += abs(v) > tol
    end
    return nz
end

@inline function _count_above_pattern(
        col::AbstractVector, rowval::Vector{Int}, range::UnitRange{Int}, tol)
    nz = 0
    @inbounds for idx in range
        nz += abs(col[rowval[idx]]) > tol
    end
    return nz
end

# Throws when the single-column JVP `col` of column `k` has an entry above `_sparse_miss_tol`
# outside its pattern rows `rowval[range]`.
@inline function _check_sparse_column(
        col::AbstractVector, rowval::Vector{Int}, range::UnitRange{Int}, k::Int)
    tol = _sparse_miss_tol(length(col), maximum(abs, col))
    _count_above_pattern(col, rowval, range, tol) == _count_above(col, tol) ||
        _throw_sparse_pattern_miss(k)
    return nothing
end

# Accumulate `jw = J[:, col_offset+1:col_offset+ncols] * w` and
# `abs_jw = |J[:, col_offset+1:col_offset+ncols]| * |w|` in one CSC pass with zero allocations.
@inline function _sparse_freivalds_products!(
        jw::Vector{T},
        abs_jw::Vector{T},
        J::SparseArrays.SparseMatrixCSC{T, Int},
        w::Vector{T},
        col_offset::Int = 0
) where {T}
    fill!(jw, zero(T))
    fill!(abs_jw, zero(T))
    colptr = J.colptr
    rowval = J.rowval
    nzval = J.nzval
    ncols = length(w)
    @inbounds for k in 1:ncols
        wk = w[k]
        abs_wk = abs(wk)
        gcol = col_offset + k
        for idx in colptr[gcol]:(colptr[gcol + 1] - 1)
            r = rowval[idx]
            v = nzval[idx]
            jw[r] += v * wk
            abs_jw[r] += abs(v) * abs_wk
        end
    end
    return nothing
end

@inline function _freivalds_has_mismatch(
        y::AbstractVector{T},
        jw::Vector{T},
        abs_jw::Vector{T},
        n_terms::Int
) where {T}
    @inbounds for r in eachindex(y, jw, abs_jw)
        tol = _sparse_miss_tol(n_terms, real(abs_jw[r]))
        if !isfinite(tol) || !isfinite(y[r]) || !isfinite(jw[r]) || abs(y[r] - jw[r]) > tol
            return true
        end
    end
    return false
end

# Slow path entered only when the Freivalds check detects a row mismatch. Probes each column
# individually to attribute the exact offending column `k` and throw `_throw_sparse_pattern_miss(k)`.
# If every single-column probe is clean (e.g. a cancellation residue in `jvp!(w)`), refreshes `J`
# with the exact single-column entries and returns without a false error.
@noinline function _probe_sparse_pattern_miss!(
        J::SparseArrays.SparseMatrixCSC{T, Int},
        x_copy::AbstractVector{T},
        p,
        jvp_cb!::F,
        e_k::Vector{T},
        col_buf::Vector{T}
) where {T, F}
    n = size(J, 2)
    colptr = J.colptr
    rowval = J.rowval
    nzval = J.nzval
    fill!(e_k, zero(T))
    for k in 1:n
        @inbounds e_k[k] = one(T)
        jvp_cb!(col_buf, x_copy, e_k, p)
        @inbounds e_k[k] = zero(T)
        range = colptr[k]:(colptr[k + 1] - 1)
        _check_sparse_column(col_buf, rowval, range, k)
        @inbounds for idx in range
            nzval[idx] = col_buf[rowval[idx]]
        end
    end
    return J
end

@noinline function _throw_sparse_pattern_miss(k::Int)
    throw(ArgumentError(
        "sparse Jacobian: column $k has a nonzero entry outside jacobian_prototype. The " *
        "pattern holds the entries that are nonzero at fixed probe states, and this state makes " *
        "an entry nonzero that is zero at every probe (for example a coefficient that vanishes " *
        "below a threshold). Use LUFactorization() or the default matrix-free GMRES."))
end

function _build_sparse_jacobian_prototype(model::AbstractFieldModel, s::Int)
    T = eltype(model)
    n = state_length(model)

    u_p1 = Vector{T}(undef, n)
    u_p2 = Vector{T}(undef, n)
    _det_fill!(u_p1, UInt64(0x6d68645f73706172))
    _det_fill!(u_p2, UInt64(0x73655f6a61633032))

    e_k = zeros(T, n)
    col_m = Vector{T}(undef, n)
    col_j1 = Vector{T}(undef, n)
    col_j2 = Vector{T}(undef, n)

    col_rows = Vector{Vector{Int}}(undef, n)
    for k in 1:n
        e_k[k] = one(T)
        mass_apply!(col_m, model, e_k)
        jvp!(col_j1, model, u_p1, e_k)
        jvp!(col_j2, model, u_p2, e_k)
        e_k[k] = zero(T)
        rows = Int[]
        @inbounds for i in 1:n
            if !iszero(col_m[i]) || !iszero(col_j1[i]) || !iszero(col_j2[i])
                push!(rows, i)
            end
        end
        col_rows[k] = rows
    end

    N = s * n
    colptr = Vector{Int}(undef, N + 1)
    rowval = Int[]
    colptr[1] = 1
    for q in 1:s
        for k in 1:n
            gcol = (q - 1) * n + k
            rows = col_rows[k]
            for p_stage in 1:s
                row_offset = (p_stage - 1) * n
                for i in rows
                    push!(rowval, row_offset + i)
                end
            end
            colptr[gcol + 1] = length(rowval) + 1
        end
    end
    nzval = ones(T, length(rowval))::Vector{T}
    return SparseArrays.SparseMatrixCSC{T, Int}(N, N, colptr, rowval, nzval)
end

# The sparse Jacobian prototype that `_init_step_solver` hands to UMFPACK, chosen by the step
# parameters of the method; `s` is the number of stages.
function _sparse_jacobian_prototype(model::AbstractFieldModel, params, s::Int)
    return _build_sparse_jacobian_prototype(model, s)
end

# ---------------------------------------------------------------------------
# ImplicitMidpoint residual, JVP, and dense/sparse Jacobian callbacks
# ---------------------------------------------------------------------------

function _midpoint_residual!(
        F::AbstractVector{T}, x::AbstractVector{T}, p::_MidpointParams{T}
) where {T}
    half = inv(convert(T, 2))
    u_prev = p.u_prev
    u_mid = p.u_mid
    diff = p.diff
    @inbounds for i in eachindex(u_mid, diff, u_prev, x)
        ui = u_prev[i]
        xi = x[i]
        u_mid[i] = half * ui + half * xi
        diff[i] = xi - ui
    end
    mass_apply!(F, p.model, diff)
    residual!(p.res_buf, p.model, u_mid)
    dt = p.dt
    res_buf = p.res_buf
    @inbounds for i in eachindex(F, res_buf)
        F[i] -= dt * res_buf[i]
    end
    return F
end

function _midpoint_jvp!(
        Jv::AbstractVector{T},
        x::AbstractVector{T},
        v::AbstractVector{T},
        p::_MidpointParams{T}
) where {T}
    half = inv(convert(T, 2))
    u_prev = p.u_prev
    u_mid = p.u_mid
    @inbounds for i in eachindex(u_mid, u_prev, x)
        u_mid[i] = half * u_prev[i] + half * x[i]
    end
    mass_apply!(Jv, p.model, v)
    jvp!(p.res_buf, p.model, u_mid, v)
    c = half * p.dt
    res_buf = p.res_buf
    @inbounds for i in eachindex(Jv, res_buf)
        Jv[i] -= c * res_buf[i]
    end
    return Jv
end

# Colored sparse Jacobian assembly for a one-stage step at `x_copy` (must not alias `p.e_k`,
# `p.col_buf`, or `p.jac_coloring` scratch). Evaluates one JVP per color plus one Freivalds check
# JVP along `coloring.freivalds_w`; probes columns individually on any row mismatch.
function _fill_colored_sparse_jac!(
        J::SparseArrays.SparseMatrixCSC{T, Int}, x_copy::AbstractVector{T}, p, jvp_cb!::F
) where {T, F}
    n = length(p.u_prev)
    e_k = p.e_k
    col_buf = p.col_buf
    colptr = J.colptr
    rowval = J.rowval
    nzval = J.nzval
    coloring = _resolve_coloring(p.jac_coloring, J, n, n)
    color_cols = coloring.color_cols
    fill!(e_k, zero(T))
    for cols in color_cols
        @inbounds for k in cols
            e_k[k] = one(T)
        end
        jvp_cb!(col_buf, x_copy, e_k, p)
        @inbounds for k in cols
            e_k[k] = zero(T)
        end
        @inbounds for k in cols
            for idx in colptr[k]:(colptr[k + 1] - 1)
                nzval[idx] = col_buf[rowval[idx]]
            end
        end
    end
    w = coloring.freivalds_w
    jw = coloring.freivalds_jw
    abs_jw = coloring.freivalds_abs_jw
    jvp_cb!(col_buf, x_copy, w, p)
    _sparse_freivalds_products!(jw, abs_jw, J, w)
    if _freivalds_has_mismatch(col_buf, jw, abs_jw, n)
        _probe_sparse_pattern_miss!(J, x_copy, p, jvp_cb!, e_k, col_buf)
    end
    return J
end

# The Jacobian of a one-stage step at `x`, computed via distance-2 column coloring with `p.diff`
# holding a copy of `x` so `x` may alias any buffer of `p`.
function _jac_from_jvp!(
        J::SparseArrays.SparseMatrixCSC{T, Int}, x::AbstractVector{T}, p, jvp_cb!::F
) where {T, F}
    x_copy = copyto!(p.diff, x)
    return _fill_colored_sparse_jac!(J, x_copy, p, jvp_cb!)
end

function _jac_from_jvp!(
        J::AbstractMatrix{T}, x::AbstractVector{T}, p, jvp_cb!::F
) where {T, F}
    n = length(p.u_prev)
    x_copy = copyto!(p.diff, x)
    e_k = p.e_k
    col_buf = p.col_buf
    fill!(e_k, zero(T))
    for k in 1:n
        @inbounds e_k[k] = one(T)
        jvp_cb!(col_buf, x_copy, e_k, p)
        @inbounds e_k[k] = zero(T)
        @inbounds for i in 1:n
            J[i, k] = col_buf[i]
        end
    end
    return J
end

function _midpoint_sparse_jac!(
        J::SparseArrays.SparseMatrixCSC{T, Int}, x::AbstractVector{T}, p::_MidpointParams{T}
) where {T}
    return _jac_from_jvp!(J, x, p, _midpoint_jvp!)
end

function _midpoint_dense_jac!(
        J::AbstractMatrix{T}, x::AbstractVector{T}, p::_MidpointParams{T}) where {T}
    return _jac_from_jvp!(J, x, p, _midpoint_jvp!)
end

# ---------------------------------------------------------------------------
# init_integrator
# ---------------------------------------------------------------------------

function _init_step_solver(
        model::AbstractFieldModel,
        s::Int,
        params,
        x_init::Vector{T},
        res_cb!::FR,
        jvp_cb!::FJ,
        sparse_jac_cb!::FS,
        dense_jac_cb!::FD,
        linsolve,
        f_abstol_T::T,
        f_reltol_T::T,
        x_abstol_T::T,
        x_reltol_T::T,
        rate_test::Bool,
        max_iterations::Int
) where {T, FR, FJ, FS, FD}
    if GeometricSolvers.matrix_free(linsolve)
        prob = GeometricSolvers.NonlinearProblem(res_cb!)
        nl_method = GeometricSolvers.Newton(;
            linsolve = linsolve,
            jacobian = GeometricSolvers.JVPFunction(jvp_cb!)
        )
    elseif linsolve isa GeometricSolvers.UMFPACKFactorization
        if !(T === Float64 || T === ComplexF64)
            throw(ArgumentError(
                "init_integrator: UMFPACKFactorization requires Float64 model precision, got $T"))
        end
        J_proto = _sparse_jacobian_prototype(model, params, s)
        n = state_length(model)
        params.jac_coloring = _color_sparse_columns(
            T, J_proto.colptr, J_proto.rowval, size(J_proto, 1), n)
        prob = GeometricSolvers.NonlinearProblem(
            res_cb!, sparse_jac_cb!; jacobian_prototype = J_proto)
        nl_method = GeometricSolvers.Newton(; linsolve = linsolve)
    else
        prob = GeometricSolvers.NonlinearProblem(res_cb!, dense_jac_cb!)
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

function _build_solver(
        model::AbstractFieldModel,
        ::ImplicitMidpoint,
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
    e_k = is_mf ? Vector{T}() : zeros(T, n)
    col_buf = is_mf ? Vector{T}() : Vector{T}(undef, n)
    params = _MidpointParams{T, typeof(model)}(
        model,
        zeros(T, n),
        dt_T,
        Vector{T}(undef, n),
        Vector{T}(undef, n),
        Vector{T}(undef, n),
        e_k,
        col_buf,
        _empty_coloring(T)
    )
    x_init = zeros(T, n)
    solver = _init_step_solver(
        model,
        1,
        params,
        x_init,
        _midpoint_residual!,
        _midpoint_jvp!,
        _midpoint_sparse_jac!,
        _midpoint_dense_jac!,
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

"""
    init_integrator(model::AbstractFieldModel,
                    method::AbstractTimeIntegrator,
                    u0::AbstractVector,
                    dt::Real;
                    linsolve = GeometricSolvers.GMRES(; maxiter = 100, restart = 50,
                                                      flexible = true,
                                                      forcing = GeometricSolvers.EisenstatWalkerChoice2()),
                    predictor::AbstractPredictor = PreviousState(),
                    f_abstol = eltype(model) === Float64 ? 1e-13 : 2f-6,
                    f_reltol = zero(eltype(model)),
                    x_abstol = zero(eltype(model)),
                    x_reltol = zero(eltype(model)),
                    rate_test::Bool = false,
                    max_iterations::Integer = 50) -> IntegratorCache

Initialize a persistent [`IntegratorCache`](@ref) for advancing `model` with `method` from
initial state `u0` and default time step `dt`.

Creates one persistent `GeometricSolvers.NonlinearSolver` via `GeometricSolvers.init` and
preallocates all trial, stage, residual, Jacobian, and predictor buffers. Supports matrix-free
Krylov solvers (using the model's analytic [`jvp!`](@ref)), sparse
`GeometricSolvers.UMFPACKFactorization` (`Float64` models), and dense direct solvers such as
`GeometricSolvers.LUFactorization` (`Float64` and `Float32`).
"""
function init_integrator(
        model::AbstractFieldModel,
        method::AbstractTimeIntegrator,
        u0::AbstractVector,
        dt::Real;
        linsolve = _default_linsolve(),
        predictor::AbstractPredictor = PreviousState(),
        f_abstol = eltype(model) === Float64 ? convert(eltype(model), 1e-13) :
                   convert(eltype(model), 2.0f-6),
        f_reltol = zero(eltype(model)),
        x_abstol = zero(eltype(model)),
        x_reltol = zero(eltype(model)),
        rate_test::Bool = false,
        max_iterations::Integer = 50
)
    T = eltype(model)
    n = state_length(model)
    _check_state_vec("init_integrator", "u0", u0, n, T)
    dt_T = _validate_dt("init_integrator", dt, T)
    f_abstol_T = _validate_nonneg_tol("init_integrator", "f_abstol", f_abstol, T)
    f_reltol_T = _validate_nonneg_tol("init_integrator", "f_reltol", f_reltol, T)
    x_abstol_T = _validate_nonneg_tol("init_integrator", "x_abstol", x_abstol, T)
    x_reltol_T = _validate_nonneg_tol("init_integrator", "x_reltol", x_reltol, T)
    if max_iterations isa Bool || max_iterations < 1 || max_iterations > typemax(Int32)
        throw(ArgumentError(
            "init_integrator: max_iterations must be an Integer in 1:$(typemax(Int32)) (not Bool), got $(repr(max_iterations))"))
    end

    params, solver, n_trial = _build_solver(
        model,
        method,
        dt_T,
        linsolve,
        f_abstol_T,
        f_reltol_T,
        x_abstol_T,
        x_reltol_T,
        rate_test,
        Int(max_iterations)
    )
    u_copy = Vector{T}(u0)
    trial = zeros(T, n_trial)
    next_buf = zeros(T, n)
    history = _PredictorHistory(predictor, T, n)

    return IntegratorCache{
        T,
        typeof(method),
        typeof(model),
        typeof(predictor),
        typeof(params),
        typeof(solver)
    }(
        model,
        method,
        dt_T,
        n,
        u_copy,
        trial,
        next_buf,
        params,
        solver,
        history,
        0,
        0
    )
end

# ---------------------------------------------------------------------------
# step!, reset!, integrate!
# ---------------------------------------------------------------------------

# The `ImplicitMidpoint` methods of `_check_params_no_alias`, `_predict_trial!`,
# `_fill_previous_trial!` and `_reconstruct_next!` are in `discrete_gradient.jl`, which is
# included after this file and shares them with `DiscreteGradient`.

# The status of a retried solve, with the iterations, step failures and calls of the discarded
# first solve added. The call counts saturate at `typemax(Int16)`, as in every `SolverStatus`.
@inline function _add_discarded_solve(
        retry::GeometricSolvers.SolverStatus{T}, first::GeometricSolvers.SolverStatus{T}
) where {T}
    f_calls = Int16(min(Int(first.f_calls) + Int(retry.f_calls), Int(typemax(Int16))))
    jvp_calls = Int16(min(Int(first.jvp_calls) + Int(retry.jvp_calls), Int(typemax(Int16))))
    return GeometricSolvers.SolverStatus{T}(
        retry.code, f_calls, first.iterations + retry.iterations, retry.fnorm,
        retry.stepnorm, first.step_failures + retry.step_failures, retry.promoted,
        retry.stationary, jvp_calls, retry.rank, retry.nullnorm, retry.gradratio, retry.rate,
        retry.contracted, retry.reused)
end

"""
    step!(u::AbstractVector, cache::IntegratorCache;
          dt = cache.dt, throw_on_failure::Bool = false) -> GeometricSolvers.SolverStatus
    step!(cache::IntegratorCache;
          dt = cache.dt, throw_on_failure::Bool = false) -> GeometricSolvers.SolverStatus

Advance flat state vector `u` (or `cache.u` in the one-argument form) by one implicit time
step of size `dt` using the persistent nonlinear solver and predictor in `cache`.

Computes the initial guess into `cache.trial`, solves into `cache.trial` without mutating `u`
during nonlinear iterations, and updates `u` (applying [`project_constraints!`](@ref)) and
predictor history only when `status.code == GeometricSolvers.SUCCESS`. If `u` contains a
non-finite entry, returns `SolverStatus{T}(NONFINITE, ...)` without mutating `u` (or throws
`ErrorException` when `throw_on_failure = true`). When a solve from an extrapolated guess stops
`NONFINITE`, the step solves again from `u`; the returned status then counts the iterations,
step failures and calls of both solves.
"""
function step!(
        u::AbstractVector,
        cache::IntegratorCache{T};
        dt = cache.dt,
        throw_on_failure::Bool = false
) where {T}
    dt_T = _validate_dt("step!", dt, T)
    _check_state_vec("step!", "u", u, cache.n, T)
    _check_cache_no_alias("step!", u, cache)
    cache.last_jvp_calls = 0

    if !all(isfinite, u)
        st = GeometricSolvers.SolverStatus{T}(
            GeometricSolvers.NONFINITE, Int32(0), T(NaN), zero(T), Int32(0), false)
        if throw_on_failure
            throw(ErrorException(
                "step!: input state u contains non-finite entries (status = NONFINITE)"))
        end
        return st
    end

    copyto!(cache.params.u_prev, u)
    cache.params.dt = dt_T
    _predict_trial!(cache, u, dt_T)

    is_mf = GeometricSolvers.matrix_free(cache.solver.method.linsolve)
    _, status = GeometricSolvers.solve!(cache.solver, cache.trial, cache.params)
    if status.code == GeometricSolvers.NONFINITE &&
       !(cache.history.predictor isa PreviousState) && cache.history.count > 0
        if is_mf
            cache.last_jvp_calls = Int(GeometricSolvers.jvp_calls(cache.solver))
        end
        _fill_previous_trial!(cache, u)
        _, retry = GeometricSolvers.solve!(cache.solver, cache.trial, cache.params)
        status = _add_discarded_solve(retry, status)
    end
    if is_mf
        cache.last_jvp_calls += Int(GeometricSolvers.jvp_calls(cache.solver))
    end

    if status.code == GeometricSolvers.SUCCESS
        _reconstruct_next!(cache)
        project_constraints!(cache.next_buf, cache.model)
        if !all(isfinite, cache.next_buf)
            st = GeometricSolvers.SolverStatus{T}(
                GeometricSolvers.NONFINITE,
                status.f_calls,
                status.iterations,
                T(NaN),
                status.stepnorm,
                status.step_failures,
                status.promoted,
                false,
                status.jvp_calls,
                Int32(-1),
                T(NaN),
                T(NaN)
            )
            if throw_on_failure
                throw(ErrorException(
                    "step!: reconstructed state contains non-finite entries (status = NONFINITE)"))
            end
            return st
        end
        copyto!(u, cache.next_buf)
        _push_history!(cache.history, cache.params.u_prev, dt_T)
        cache.steps += 1
        return status
    end

    if throw_on_failure
        throw(ErrorException(
            "step!: nonlinear solver failed to converge " *
            "(code = $(status.code), iterations = $(status.iterations), fnorm = $(status.fnorm))"))
    end
    return status
end

function step!(
        cache::IntegratorCache; dt = cache.dt, throw_on_failure::Bool = false
)
    return step!(cache.u, cache; dt = dt, throw_on_failure = throw_on_failure)
end

"""
    reset!(cache::IntegratorCache, u0::AbstractVector) -> IntegratorCache

Extends `GeometricBase.reset!` for [`IntegratorCache`](@ref). Validates `u0`, clears all
predictor history, internal scratch buffers, and step counters, and sets `cache.u .= u0` so
repeated runs on `cache` produce bit-for-bit identical trajectories.
"""
function reset!(cache::IntegratorCache{T}, u0::AbstractVector) where {T}
    _check_state_vec("reset!", "u0", u0, cache.n, T)
    copyto!(cache.u, u0)
    fill!(cache.trial, zero(T))
    fill!(cache.next_buf, zero(T))
    fill!(cache.params.u_prev, zero(T))
    cache.params.dt = cache.dt
    _reset_history!(cache.history)
    cache.steps = 0
    cache.last_jvp_calls = 0
    return cache
end

"""
    integrate!(u::AbstractVector, cache::IntegratorCache, nsteps::Integer;
               dt = cache.dt, throw_on_failure::Bool = false)
    integrate!(cache::IntegratorCache, nsteps::Integer;
               dt = cache.dt, throw_on_failure::Bool = false)

Extends `GeometricBase.integrate!` for [`IntegratorCache`](@ref). Advances `u` (or `cache.u`)
by `nsteps` implicit time steps of size `dt`, stopping early on solver failure when
`throw_on_failure == false`.

Returns a `NamedTuple` `(; status, steps, total_iterations, total_jvp_calls, converged)` where
`total_jvp_calls` accumulates `GeometricSolvers.jvp_calls(cache.solver)` of every solve for
matrix-free solvers, a solve that a step discarded for its retry included, and is `0` for
direct solvers.
"""
function integrate!(
        u::AbstractVector,
        cache::IntegratorCache{T},
        nsteps::Integer;
        dt = cache.dt,
        throw_on_failure::Bool = false
) where {T}
    if nsteps isa Bool || nsteps < 0 || nsteps > typemax(Int)
        throw(ArgumentError(
            "integrate!: nsteps must be an Integer in 0:$(typemax(Int)) (not Bool), got $(repr(nsteps))"))
    end
    dt_T = _validate_dt("integrate!", dt, T)
    _check_state_vec("integrate!", "u", u, cache.n, T)
    _check_cache_no_alias("integrate!", u, cache)

    n_int = Int(nsteps)
    status = GeometricSolvers.SolverStatus{T}(
        GeometricSolvers.SUCCESS, Int32(0), zero(T), zero(T), Int32(0), false)
    if n_int == 0
        return (;
            status = status,
            steps = 0,
            total_iterations = 0,
            total_jvp_calls = 0,
            converged = true
        )
    end

    steps = 0
    total_iterations = 0
    total_jvp_calls = 0

    for _ in 1:n_int
        status = step!(u, cache; dt = dt_T, throw_on_failure = throw_on_failure)
        total_iterations += Int(status.iterations)
        total_jvp_calls += cache.last_jvp_calls
        if status.code == GeometricSolvers.SUCCESS
            steps += 1
        else
            return (;
                status = status,
                steps = steps,
                total_iterations = total_iterations,
                total_jvp_calls = total_jvp_calls,
                converged = false
            )
        end
    end

    return (;
        status = status,
        steps = steps,
        total_iterations = total_iterations,
        total_jvp_calls = total_jvp_calls,
        converged = true
    )
end

function integrate!(
        cache::IntegratorCache,
        nsteps::Integer;
        dt = cache.dt,
        throw_on_failure::Bool = false
)
    return integrate!(
        cache.u, cache, nsteps; dt = dt, throw_on_failure = throw_on_failure)
end
