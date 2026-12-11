# Positivity-preserving thermodynamic substeps for metriplectic reduced MHD:
#   - logmean_heat_step!: logarithmic-mean discrete-gradient heat conduction in
#     log-temperature variables xi = ln(T) with exact analytic Jacobian and backtracking.
#   - dual_mass_heat_step!: coupled 2x2 PSD Onsager mass-heat diffusion in unconstrained
#     dual entropy variables (xi_m, ln(T)) with logarithmic-mean density mobility, exact
#     analytic Jacobian, and backtracking.

# ---------------------------------------------------------------------------
# Dense linear solve helper (0-byte in-place partial-pivoting Gaussian elimination)
# ---------------------------------------------------------------------------

function _pos_solve_lu_n!(
        A::Matrix{T}, b::Vector{T}, n::Int
) where {T <: AbstractFloat}
    @inbounds for k in 1:n
        piv_row = k
        piv_val = abs(A[k, k])
        for i in (k + 1):n
            v = abs(A[i, k])
            if v > piv_val
                piv_val = v
                piv_row = i
            end
        end
        if !(isfinite(piv_val) && piv_val > zero(T))
            return false
        end
        if piv_row != k
            for j in k:n
                A[k, j], A[piv_row, j] = A[piv_row, j], A[k, j]
            end
            b[k], b[piv_row] = b[piv_row], b[k]
        end
        akk = A[k, k]
        for i in (k + 1):n
            lik = A[i, k] / akk
            A[i, k] = zero(T)
            for j in (k + 1):n
                A[i, j] -= lik * A[k, j]
            end
            b[i] -= lik * b[k]
        end
    end
    @inbounds for k in n:-1:1
        s = b[k]
        for j in (k + 1):n
            s -= A[k, j] * b[j]
        end
        akk = A[k, k]
        (isfinite(akk) && !iszero(akk)) || return false
        b[k] = s / akk
    end
    return true
end

@inline function _pos_solve_lu!(
        A::Matrix{T}, b::Vector{T}
) where {T <: AbstractFloat}
    return _pos_solve_lu_n!(A, b, length(b))
end

# Overflow/underflow-safe Euclidean norm of v[1:n] without allocations (widens Float16 reduction).
@inline function _pos_norm_n(v::Vector{T}, n::Int) where {T <: AbstractFloat}
    vmax = zero(T)
    @inbounds for i in 1:n
        av = abs(v[i])
        isfinite(av) || return av
        if av > vmax
            vmax = av
        end
    end
    iszero(vmax) && return zero(T)
    k = exponent(vmax)
    S = T === Float16 ? Float32 : T
    s = zero(S)
    @inbounds for i in 1:n
        x = convert(S, ldexp(v[i], -k))
        s += x * x
    end
    return convert(T, ldexp(sqrt(s), k))
end

@inline function _pos_all_finite_n(v::Vector{T}, n::Int) where {T <: AbstractFloat}
    @inbounds for i in 1:n
        isfinite(v[i]) || return false
    end
    return true
end

# Partition vertices 1:n into connected components of graph Laplacian L into preallocated CSR buffers.
function _pos_find_components!(
        comp_nodes::Vector{Int},
        comp_ptr::Vector{Int},
        comp_vis::Vector{Int},
        L::AbstractMatrix{T},
        n::Int
) where {T <: AbstractFloat}
    @inbounds for i in 1:n
        comp_vis[i] = 0
    end
    n_comp = 0
    pos = 0
    comp_ptr[1] = 1
    @inbounds for start in 1:n
        comp_vis[start] == 0 || continue
        n_comp += 1
        q_head = pos + 1
        pos += 1
        comp_nodes[pos] = start
        comp_vis[start] = n_comp
        while q_head <= pos
            u = comp_nodes[q_head]
            q_head += 1
            for v in 1:n
                v == u && continue
                comp_vis[v] == 0 || continue
                if !iszero(L[u, v]) || !iszero(L[v, u])
                    pos += 1
                    comp_nodes[pos] = v
                    comp_vis[v] = n_comp
                end
            end
        end
        comp_ptr[n_comp + 1] = pos + 1
    end
    if n_comp == 1
        @inbounds for i in 1:n
            comp_nodes[i] = i
        end
    end
    return n_comp
end

@noinline function _throw_pos_ws_alias(fn::String, arr_name::String, field_name::String)
    throw(ArgumentError(
        "$fn: $arr_name must not alias workspace.$field_name"))
end

# ---------------------------------------------------------------------------
# Validation helpers (allocation-free on matching inputs)
# ---------------------------------------------------------------------------

@inline function _pos_check_vec(
        fn::String, name::String, v::AbstractVector, n::Int, ::Type{T}
) where {T}
    Base.has_offset_axes(v) &&
        throw(ArgumentError("$fn: $name must use 1-based indexing"))
    length(v) == n ||
        throw(DimensionMismatch("$fn: $name has length $(length(v)), expected $n"))
    eltype(v) === T ||
        throw(ArgumentError("$fn: $name element type $(eltype(v)) must match $T"))
    return nothing
end

@inline function _pos_check_positive_vec(
        fn::String, name::String, v::AbstractVector{T}
) where {T}
    @inbounds for idx in eachindex(v)
        val = v[idx]
        if !(isfinite(val) && val > zero(T))
            throw(ArgumentError(
                "$fn: $name must be finite and strictly positive at every cell, got $val at index $idx"))
        end
    end
    return nothing
end

@inline function _pos_validate_pos_real(
        fn::String, name::String, val, ::Type{T}
) where {T <: AbstractFloat}
    if !(val isa Real) || val isa Bool || !isfinite(val) || val <= 0
        throw(ArgumentError(
            "$fn: $name must be a finite positive Real representable in $T (not Bool), got $(repr(val))"))
    end
    v = convert(T, val)
    if !isfinite(v) || v <= zero(T)
        throw(ArgumentError(
            "$fn: $name must be a finite positive Real representable in $T (not Bool), got $(repr(val))"))
    end
    return v
end

@inline function _pos_validate_nonneg_real(
        fn::String, name::String, val, ::Type{T}
) where {T <: AbstractFloat}
    if !(val isa Real) || val isa Bool || !isfinite(val) || val < 0
        throw(ArgumentError(
            "$fn: $name must be a finite non-negative Real representable in $T (not Bool), got $(repr(val))"))
    end
    v = convert(T, val)
    if !isfinite(v) || v < zero(T) || (val > 0 && iszero(v))
        throw(ArgumentError(
            "$fn: $name must be a finite non-negative Real representable in $T (not Bool), got $(repr(val))"))
    end
    return iszero(v) ? zero(T) : v
end

@inline function _pos_validate_gamma(fn::String, val, ::Type{T}) where {T <: AbstractFloat}
    if !(val isa Real) || val isa Bool || !isfinite(val) || val <= 1
        throw(ArgumentError(
            "$fn: gamma must be a finite Real > 1 representable in $T (not Bool), got $(repr(val))"))
    end
    g = convert(T, val)
    if !isfinite(g) || g <= one(T) || !isfinite(inv(g - one(T)))
        throw(ArgumentError(
            "$fn: gamma must be a finite Real > 1 representable in $T (not Bool), got $(repr(val))"))
    end
    return g
end

@inline function _pos_validate_maxiter(fn::String, maxiter)
    if !(maxiter isa Integer) || maxiter isa Bool || maxiter < 1 || maxiter > typemax(Int)
        throw(ArgumentError(
            "$fn: maxiter must be a positive Integer (not Bool), got $(repr(maxiter))"))
    end
    return Int(maxiter)
end

function _pos_validate_laplacian(
        fn::String, L::AbstractMatrix, n::Int, ::Type{T}
) where {T <: AbstractFloat}
    Base.has_offset_axes(L) &&
        throw(ArgumentError("$fn: L must use 1-based indexing"))
    size(L) == (n, n) ||
        throw(DimensionMismatch("$fn: L has size $(size(L)), expected ($n, $n)"))
    eltype(L) === T ||
        throw(ArgumentError("$fn: L element type $(eltype(L)) must match $T"))

    L_max = zero(T)
    @inbounds for j in 1:n, i in 1:n

        v = L[i, j]
        isfinite(v) || throw(ArgumentError(
            "$fn: L contains non-finite entry $v at ($i, $j)"))
        av = abs(v)
        if av > L_max
            L_max = av
        end
    end
    iszero(L_max) && return zero(T)
    sym_eps = convert(T, 64) * eps(T)
    S = T === Float16 ? Float32 : T
    @inbounds for i in 1:n
        row_max = zero(T)
        for j in 1:n
            v = L[i, j]
            if i != j && v > zero(T)
                throw(ArgumentError(
                    "$fn: L must have non-positive off-diagonal entries, got L[$i,$j] = $v"))
            end
            av = abs(v)
            if av > row_max
                row_max = av
            end
        end
        row_sym_tol = sym_eps * row_max
        for j in 1:n
            j == i && continue
            v = L[i, j]
            vt = L[j, i]
            if iszero(v) != iszero(vt) || !(abs(v - vt) <= row_sym_tol)
                throw(ArgumentError(
                    "$fn: L must be symmetric, got L[$i,$j] = $v and L[$j,$i] = $vt"))
            end
        end
        iszero(row_max) && continue
        k_row = exponent(row_max)
        row_diag = convert(S, ldexp(L[i, i], -k_row))
        off_sum = zero(S)
        off_abs = zero(S)
        off_nnz = 0
        for j in 1:n
            j == i && continue
            v = L[i, j]
            if !iszero(v)
                vs = convert(S, ldexp(v, -k_row))
                off_sum += vs
                off_abs += abs(vs)
                off_nnz += 1
            end
        end
        row_sum = row_diag + off_sum
        cancel_scale = min(abs(row_diag), off_abs)
        row_tol = min(convert(S, 8) * convert(S, off_nnz) * convert(S, eps(T)),
            inv(convert(S, 4))) * cancel_scale
        if !(abs(row_sum) <= row_tol)
            raw_sum = convert(T, ldexp(row_sum, k_row))
            throw(ArgumentError(
                "$fn: L must have zero row sums (conservative graph Laplacian), got row $i sum $raw_sum"))
        end
    end
    return L_max
end

# Choose an exact power-of-two scaling exponent k so ldexp(x, -k) stays finite and
# strictly positive across [2^e_min, 2^e_max] without pushing x_max past floatmax(T)
# when x_min is subnormal.
@inline function _pos_scale_exp(
        e_min::Int, e_max::Int, ::Type{T}
) where {T <: AbstractFloat}
    emax_fp = exponent(floatmax(T))
    esub_fp = exponent(nextfloat(zero(T)))
    half_exp = emax_fp ÷ 2
    k_raw = (e_max - e_min <= half_exp) ? e_max : ((e_min + e_max) ÷ 2)
    k_hi = e_min - esub_fp
    k_lo = min(e_max - emax_fp + 2, k_hi)
    return clamp(k_raw, k_lo, k_hi)
end

# Symmetric undirected edge weight for off-diagonal (i, j) entries of a validated graph
# Laplacian L: exact on symmetric L (including subnormals), overflow-safe near floatmax(T),
# and identically symmetric w(i, j) === w(j, i).
@inline function _pos_edge_weight(
        L::AbstractMatrix{T}, i::Int, j::Int
) where {T <: AbstractFloat}
    v = -L[i, j]
    vt = -L[j, i]
    if v == vt
        return v
    end
    half = inv(convert(T, 2))
    return half * v + half * vt
end

# Compute exact power-of-two exponent k_La and mantissa m_La in [1, 2) of the implied
# symmetric diagonal sum_{b != a} _pos_edge_weight(L, i_g, j_g) without overflow.
@inline function _pos_implied_row_scale(
        L::AbstractMatrix{T},
        comp_nodes::Vector{Int},
        comp_offset::Int,
        nc::Int,
        a::Int
) where {T <: AbstractFloat}
    i_g = @inbounds comp_nodes[comp_offset + a]
    w_max = zero(T)
    @inbounds for b in 1:nc
        b == a && continue
        w_ab = _pos_edge_weight(L, i_g, comp_nodes[comp_offset + b])
        if w_ab > w_max
            w_max = w_ab
        end
    end
    iszero(w_max) && return 0, zero(T)
    k_w = exponent(w_max)
    S = T === Float16 ? Float32 : T
    diag_s = zero(S)
    @inbounds for b in 1:nc
        b == a && continue
        w_ab = _pos_edge_weight(L, i_g, comp_nodes[comp_offset + b])
        if w_ab > zero(T)
            diag_s += convert(S, ldexp(w_ab, -k_w))
        end
    end
    e_ds = exponent(diag_s)
    k_La = k_w + e_ds
    m_La = convert(T, ldexp(diag_s, -e_ds))
    if m_La >= convert(T, 2)
        k_La += 1
        m_La = one(T)
    end
    return k_La, m_La
end

# Overflow/underflow-safe (mantissa in [1, 2), exponent) of cell heat capacity mu_i * m_i / (gamma - 1).
@inline function _pos_cap_mant_exp(
        m_i::T, mu_i::T, e_ig::Int, m_ig::Float64
) where {T <: AbstractFloat}
    e_m = exponent(m_i)
    e_mu = exponent(mu_i)
    p = Float64(ldexp(mu_i, -e_mu)) * Float64(ldexp(m_i, -e_m)) * m_ig
    e_p = exponent(p)
    return ldexp(p, -e_p), e_mu + e_m + e_ig + e_p
end

# ---------------------------------------------------------------------------
# 1. LogMeanHeatWorkspace and logmean_heat_step!
# ---------------------------------------------------------------------------

"""
    LogMeanHeatWorkspace(n::Integer, ::Type{T} = Float64)
    LogMeanHeatWorkspace(T_prev::AbstractVector{T})

Preallocated workspace of length `n` and precision `T <: AbstractFloat` for zero-allocation
warm calls to [`logmean_heat_step!`](@ref).
"""
struct LogMeanHeatWorkspace{T <: AbstractFloat}
    n::Int
    c::Vector{T}
    xi::Vector{T}
    xi_trial::Vector{T}
    T_cur::Vector{T}
    T_bar::Vector{T}
    dTbar_dxi::Vector{T}
    res::Vector{T}
    res_trial::Vector{T}
    step::Vector{T}
    J::Matrix{T}
    T_out::Vector{T}
    alpha_L_row::Vector{T}
    k_L_row::Vector{Int}
    comp_nodes::Vector{Int}
    comp_ptr::Vector{Int}
    comp_vis::Vector{Int}
    cid::Vector{Int}
    e_cut_c::Vector{Int}
    cut_res_c::Vector{Float64}
    cut_scale_c::Vector{Float64}
    function LogMeanHeatWorkspace{T}(n::Integer) where {T <: AbstractFloat}
        isconcretetype(T) || throw(ArgumentError(
            "LogMeanHeatWorkspace: T must be a concrete AbstractFloat type, got $T"))
        if n isa Bool || n < 1 || n > typemax(Int)
            throw(ArgumentError(
                "LogMeanHeatWorkspace: n must be a positive Integer (not Bool), got $(repr(n))"))
        end
        ni = Int(n)
        return new{T}(
            ni,
            Vector{T}(undef, ni),
            Vector{T}(undef, ni),
            Vector{T}(undef, ni),
            Vector{T}(undef, ni),
            Vector{T}(undef, ni),
            Vector{T}(undef, ni),
            Vector{T}(undef, ni),
            Vector{T}(undef, ni),
            Vector{T}(undef, ni),
            Matrix{T}(undef, ni, ni),
            Vector{T}(undef, ni),
            Vector{T}(undef, ni),
            Vector{Int}(undef, ni),
            Vector{Int}(undef, ni),
            Vector{Int}(undef, ni + 1),
            Vector{Int}(undef, ni),
            Vector{Int}(undef, ni),
            Vector{Int}(undef, ni),
            Vector{Float64}(undef, ni),
            Vector{Float64}(undef, ni)
        )
    end
end

function LogMeanHeatWorkspace(n::Integer, ::Type{T} = Float64) where {T <: AbstractFloat}
    LogMeanHeatWorkspace{T}(n)
end
function LogMeanHeatWorkspace(T_prev::AbstractVector{T}) where {T <: AbstractFloat}
    LogMeanHeatWorkspace{T}(length(T_prev))
end

Base.eltype(::LogMeanHeatWorkspace{T}) where {T} = T
Base.eltype(::Type{<:LogMeanHeatWorkspace{T}}) where {T} = T

@inline function _check_logmean_ws_no_alias(
        fn::String, arr_name::String, arr::AbstractArray, ws::LogMeanHeatWorkspace
)
    _arrays_alias(arr, ws.c) && _throw_pos_ws_alias(fn, arr_name, "c")
    _arrays_alias(arr, ws.xi) && _throw_pos_ws_alias(fn, arr_name, "xi")
    _arrays_alias(arr, ws.xi_trial) && _throw_pos_ws_alias(fn, arr_name, "xi_trial")
    _arrays_alias(arr, ws.T_cur) && _throw_pos_ws_alias(fn, arr_name, "T_cur")
    _arrays_alias(arr, ws.T_bar) && _throw_pos_ws_alias(fn, arr_name, "T_bar")
    _arrays_alias(arr, ws.dTbar_dxi) && _throw_pos_ws_alias(fn, arr_name, "dTbar_dxi")
    _arrays_alias(arr, ws.res) && _throw_pos_ws_alias(fn, arr_name, "res")
    _arrays_alias(arr, ws.res_trial) && _throw_pos_ws_alias(fn, arr_name, "res_trial")
    _arrays_alias(arr, ws.step) && _throw_pos_ws_alias(fn, arr_name, "step")
    _arrays_alias(arr, ws.J) && _throw_pos_ws_alias(fn, arr_name, "J")
    _arrays_alias(arr, ws.T_out) && _throw_pos_ws_alias(fn, arr_name, "T_out")
    _arrays_alias(arr, ws.alpha_L_row) && _throw_pos_ws_alias(fn, arr_name, "alpha_L_row")
    _arrays_alias(arr, ws.k_L_row) && _throw_pos_ws_alias(fn, arr_name, "k_L_row")
    _arrays_alias(arr, ws.comp_nodes) && _throw_pos_ws_alias(fn, arr_name, "comp_nodes")
    _arrays_alias(arr, ws.comp_ptr) && _throw_pos_ws_alias(fn, arr_name, "comp_ptr")
    _arrays_alias(arr, ws.comp_vis) && _throw_pos_ws_alias(fn, arr_name, "comp_vis")
    _arrays_alias(arr, ws.cid) && _throw_pos_ws_alias(fn, arr_name, "cid")
    _arrays_alias(arr, ws.e_cut_c) && _throw_pos_ws_alias(fn, arr_name, "e_cut_c")
    _arrays_alias(arr, ws.cut_res_c) && _throw_pos_ws_alias(fn, arr_name, "cut_res_c")
    _arrays_alias(arr, ws.cut_scale_c) && _throw_pos_ws_alias(fn, arr_name, "cut_scale_c")
    return nothing
end

function _eval_logmean_heat_residual!(
        res::Vector{T},
        T_cur::Vector{T},
        T_bar::Vector{T},
        dTbar_dT::Vector{T},
        xi::Vector{T},
        T_prev::AbstractVector{T},
        c_hat::Vector{T},
        L::AbstractMatrix{T},
        alpha_L_row::Vector{T},
        k_T::Int,
        k_L_row::Vector{Int},
        comp_nodes::Vector{Int},
        comp_offset::Int,
        nc::Int,
        log_min::T,
        log_max::T;
        need_deriv::Bool = false
) where {T <: AbstractFloat}
    @inbounds for a in 1:nc
        i_g = comp_nodes[comp_offset + a]
        x = xi[a]
        if !(isfinite(x) && log_min <= x <= log_max)
            return convert(T, NaN)
        end
        Ti = exp(x)
        Ti_phys = ldexp(Ti, k_T)
        if !(isfinite(Ti) && Ti > zero(T) && isfinite(Ti_phys) && Ti_phys > zero(T))
            return convert(T, NaN)
        end
        Tpi = ldexp(T_prev[i_g], -k_T)
        T_cur[a] = Ti
        if need_deriv
            tb, _, db = _logmean_with_partials_unchecked(Tpi, Ti)
            T_bar[a] = tb
            dTbar_dT[a] = db
        else
            T_bar[a] = _logmean_unchecked(Tpi, Ti)
        end
    end
    @inbounds for a in 1:nc
        i_g = comp_nodes[comp_offset + a]
        k_La = k_L_row[a]
        lt = zero(T)
        tba = T_bar[a]
        for b in 1:nc
            b == a && continue
            j_g = comp_nodes[comp_offset + b]
            w_ab = _pos_edge_weight(L, i_g, j_g)
            w_ab > zero(T) || continue
            lt += ldexp(w_ab, -k_La) * (tba - T_bar[b])
        end
        Tpi = ldexp(T_prev[i_g], -k_T)
        ri = c_hat[a] * (T_cur[a] - Tpi) + alpha_L_row[a] * lt
        isfinite(ri) || return convert(T, NaN)
        res[a] = ri
    end
    return _pos_norm_n(res, nc)
end

# Assemble scaled T-space Jacobian J_T[a, b] differentiating the exact symmetric edge-difference
# residual evaluated by _eval_logmean_heat_residual!.
function _assemble_logmean_heat_jacobian!(
        J::Matrix{T},
        c::Vector{T},
        dTbar_dT::Vector{T},
        L::AbstractMatrix{T},
        alpha_L_row::Vector{T},
        k_L_row::Vector{Int},
        comp_nodes::Vector{Int},
        comp_offset::Int,
        nc::Int
) where {T <: AbstractFloat}
    @inbounds for a in 1:nc
        i_g = comp_nodes[comp_offset + a]
        k_La = k_L_row[a]
        alpha_a = alpha_L_row[a]
        diag_w = zero(T)
        for b in 1:nc
            b == a && continue
            j_g = comp_nodes[comp_offset + b]
            w_ab = _pos_edge_weight(L, i_g, j_g)
            if w_ab > zero(T)
                w_s = ldexp(w_ab, -k_La)
                J[a, b] = -alpha_a * w_s * dTbar_dT[b]
                diag_w += w_s
            else
                J[a, b] = zero(T)
            end
        end
        J[a, a] = c[a] + alpha_a * diag_w * dTbar_dT[a]
    end
    return J
end

# Build a maximum spanning tree of a connected component in comp_vis[1:nc] (1-based local
# parent index, root 1 -> 1) using Prim's algorithm with best_w[1:nc] as scratch, and return
# whether any tree edge is at least 2^4 times weaker than its incident row max.
function _logmean_build_mst!(
        comp_vis::Vector{Int},
        best_w::Vector{T},
        L::AbstractMatrix{T},
        k_L_row::Vector{Int},
        comp_nodes::Vector{Int},
        comp_offset::Int,
        nc::Int
) where {T <: AbstractFloat}
    @inbounds for a in 1:nc
        comp_vis[a] = 0
        best_w[a] = zero(T)
    end
    @inbounds comp_vis[1] = 1
    i1 = @inbounds comp_nodes[comp_offset + 1]
    @inbounds for b in 2:nc
        jb = comp_nodes[comp_offset + b]
        w = _pos_edge_weight(L, i1, jb)
        if w > zero(T)
            best_w[b] = w
            comp_vis[b] = -1
        end
    end
    @inbounds for _ in 2:nc
        u = 0
        w_best = zero(T)
        for a in 2:nc
            if comp_vis[a] < 0 && best_w[a] > w_best
                w_best = best_w[a]
                u = a
            end
        end
        u == 0 && break
        comp_vis[u] = -comp_vis[u]
        iu = comp_nodes[comp_offset + u]
        for b in 2:nc
            if comp_vis[b] <= 0
                jb = comp_nodes[comp_offset + b]
                w = _pos_edge_weight(L, iu, jb)
                if w > best_w[b]
                    best_w[b] = w
                    comp_vis[b] = -u
                end
            end
        end
    end
    @inbounds for a in 2:nc
        p = comp_vis[a]
        p <= 0 && continue
        ia = comp_nodes[comp_offset + a]
        ip = comp_nodes[comp_offset + p]
        w_ap = _pos_edge_weight(L, ia, ip)
        if w_ap > zero(T) && max(k_L_row[a], k_L_row[p]) - exponent(w_ap) >= 4
            return true
        end
    end
    return false
end

# Check component-wide weighted internal energy conservation and (when stiff clusters meet
# weaker bridges) physical balance on every forest cluster induced by each weak MST edge
# exponent threshold in O(nc^2) per threshold, without allocating or mutating caller state.
function _logmean_balance_ok(
        T_cur::Vector{T},
        T_bar::Vector{T},
        T_prev::AbstractVector{T},
        m::AbstractVector,
        mu::MU,
        inv_gm1::T,
        L::AbstractMatrix{T},
        k_T::Int,
        e_u_max::Int,
        k_dt::Int,
        k_kap::Int,
        m_dt::T,
        m_kap::T,
        k_L_row::Vector{Int},
        comp_nodes::Vector{Int},
        comp_offset::Int,
        comp_vis::Vector{Int},
        cid::Vector{Int},
        e_cut_c::Vector{Int},
        cut_res_c::Vector{Float64},
        cut_scale_c::Vector{Float64},
        nc::Int,
        has_weak_cut::Bool,
        u_tol::S,
        cut_tol::S
) where {T <: AbstractFloat, S <: AbstractFloat, MU}
    e_ig = exponent(inv_gm1)
    m_ig = Float64(ldexp(inv_gm1, -e_ig))

    # 1. Weighted component internal energy balance in storage units (accumulated in Float64)
    dU = 0.0
    U0 = 0.0
    @inbounds for a in 1:nc
        i_g = comp_nodes[comp_offset + a]
        mu_i = mu === nothing ? one(T) : mu[i_g]
        m_ca, e_ca = _pos_cap_mant_exp(m[i_g], mu_i, e_ig, m_ig)
        Tpi = ldexp(T_prev[i_g], -k_T)
        dT_a = T_cur[a] - Tpi
        if !iszero(dT_a)
            e_dT = exponent(dT_a)
            dU += ldexp(m_ca * Float64(ldexp(dT_a, -e_dT)), e_ca + k_T + e_dT - e_u_max)
        end
        e_Tp = exponent(Tpi)
        U0 += ldexp(m_ca * Float64(ldexp(Tpi, -e_Tp)), e_ca + k_T + e_Tp - e_u_max)
    end
    if !(isfinite(dU) && isfinite(U0) && U0 > 0.0 && abs(dU) <= Float64(u_tol) * U0)
        return false
    end

    has_weak_cut || return true

    # 2. Per-cluster balance across each distinct weak MST edge exponent threshold:
    #    deleting every MST edge with exponent <= e_thresh splits the component into clusters
    #    whose internal stiff edges cancel identically and whose boundary edges in L all have
    #    exponent <= e_thresh (by the MST cycle property). Label all clusters once in O(nc)
    #    and scan undirected cross-cluster edges once in O(nc^2) per threshold.
    m_dtk_f64 = Float64(m_dt) * Float64(m_kap)
    cut_tol_f64 = Float64(cut_tol)
    @inbounds for e0 in 2:nc
        p0 = comp_vis[e0]
        p0 <= 0 && continue
        ie0 = comp_nodes[comp_offset + e0]
        ip0 = comp_nodes[comp_offset + p0]
        w0 = _pos_edge_weight(L, ie0, ip0)
        (w0 > zero(T) && max(k_L_row[e0], k_L_row[p0]) - exponent(w0) >= 4) || continue
        e_thresh = exponent(w0)
        seen = false
        for e_prev in 2:(e0 - 1)
            pp = comp_vis[e_prev]
            pp <= 0 && continue
            wp = _pos_edge_weight(
                L, comp_nodes[comp_offset + e_prev], comp_nodes[comp_offset + pp])
            if wp > zero(T) &&
               max(k_L_row[e_prev], k_L_row[pp]) - exponent(wp) >= 4 &&
               exponent(wp) == e_thresh
                seen = true
                break
            end
        end
        seen && continue

        # Pass 1 (O(nc)): label forest cluster roots in cid[1:nc] with path compression
        cid[1] = 1
        e_cut_c[1] = typemin(Int)
        cut_res_c[1] = 0.0
        cut_scale_c[1] = 0.0
        for a in 2:nc
            pa = comp_vis[a]
            if pa > 0
                wa = _pos_edge_weight(
                    L, comp_nodes[comp_offset + a], comp_nodes[comp_offset + pa])
                if wa > zero(T) && exponent(wa) > e_thresh
                    cid[a] = 0
                else
                    cid[a] = a
                    e_cut_c[a] = typemin(Int)
                    cut_res_c[a] = 0.0
                    cut_scale_c[a] = 0.0
                end
            else
                cid[a] = a
                e_cut_c[a] = typemin(Int)
                cut_res_c[a] = 0.0
                cut_scale_c[a] = 0.0
            end
        end
        for a in 2:nc
            cid[a] != 0 && continue
            cur = a
            while cid[cur] == 0
                cur = comp_vis[cur]
            end
            root = cid[cur]
            cur = a
            while cid[cur] == 0
                cid[cur] = root
                cur = comp_vis[cur]
            end
        end

        # Pass 2 (O(nc) + O(nc^2)): per-cluster max scale exponent e_cut_c[c]
        for a in 1:nc
            ca = cid[a]
            i_g = comp_nodes[comp_offset + a]
            mu_i = mu === nothing ? one(T) : mu[i_g]
            _, e_ca = _pos_cap_mant_exp(m[i_g], mu_i, e_ig, m_ig)
            Tpi = ldexp(T_prev[i_g], -k_T)
            Tm_a = max(T_cur[a], Tpi)
            e_st = e_ca + exponent(Tm_a) + k_T
            if e_st > e_cut_c[ca]
                e_cut_c[ca] = e_st
            end
        end
        for a in 1:(nc - 1)
            ca = cid[a]
            i_g = comp_nodes[comp_offset + a]
            tba = T_bar[a]
            for b in (a + 1):nc
                cb = cid[b]
                cb == ca && continue
                j_g = comp_nodes[comp_offset + b]
                v = _pos_edge_weight(L, i_g, j_g)
                v > zero(T) || continue
                e_fl = k_dt + k_kap + exponent(v) + exponent(max(tba, T_bar[b])) + k_T
                if e_fl > e_cut_c[ca]
                    e_cut_c[ca] = e_fl
                end
                if e_fl > e_cut_c[cb]
                    e_cut_c[cb] = e_fl
                end
            end
        end

        # Pass 3 (O(nc) + O(nc^2)): per-cluster residual and scale accumulation in Float64
        for a in 1:nc
            ca = cid[a]
            e_cut = e_cut_c[ca]
            i_g = comp_nodes[comp_offset + a]
            mu_i = mu === nothing ? one(T) : mu[i_g]
            m_ca, e_ca = _pos_cap_mant_exp(m[i_g], mu_i, e_ig, m_ig)
            Tpi = ldexp(T_prev[i_g], -k_T)
            dT_a = T_cur[a] - Tpi
            if !iszero(dT_a)
                e_dT = exponent(dT_a)
                cut_res_c[ca] += ldexp(
                    m_ca * Float64(ldexp(dT_a, -e_dT)), e_ca + k_T + e_dT - e_cut)
            end
            Tm_a = max(T_cur[a], Tpi)
            e_Tm = exponent(Tm_a)
            cut_scale_c[ca] += ldexp(
                m_ca * Float64(ldexp(Tm_a, -e_Tm)), e_ca + k_T + e_Tm - e_cut)
        end
        for a in 1:(nc - 1)
            ca = cid[a]
            i_g = comp_nodes[comp_offset + a]
            tba = T_bar[a]
            e_cut_a = e_cut_c[ca]
            for b in (a + 1):nc
                cb = cid[b]
                cb == ca && continue
                j_g = comp_nodes[comp_offset + b]
                v = _pos_edge_weight(L, i_g, j_g)
                v > zero(T) || continue
                e_v = exponent(v)
                m_v = Float64(ldexp(v, -e_v))
                e_cut_b = e_cut_c[cb]
                dt_tb = tba - T_bar[b]
                if !iszero(dt_tb)
                    e_dt_tb = exponent(dt_tb)
                    mf = m_dtk_f64 * (m_v * Float64(ldexp(dt_tb, -e_dt_tb)))
                    e_f = k_dt + k_kap + e_v + k_T + e_dt_tb
                    cut_res_c[ca] += ldexp(mf, e_f - e_cut_a)
                    cut_res_c[cb] -= ldexp(mf, e_f - e_cut_b)
                end
                Tbm = max(tba, T_bar[b])
                e_Tbm = exponent(Tbm)
                ms = m_dtk_f64 * (m_v * Float64(ldexp(Tbm, -e_Tbm)))
                e_s = k_dt + k_kap + e_v + k_T + e_Tbm
                cut_scale_c[ca] += ldexp(ms, e_s - e_cut_a)
                cut_scale_c[cb] += ldexp(ms, e_s - e_cut_b)
            end
        end

        # Pass 4 (O(nc)): verify every cluster root
        for c in 1:nc
            cid[c] == c || continue
            cr = cut_res_c[c]
            cs = cut_scale_c[c]
            if !(isfinite(cr) && isfinite(cs) && cs > 0.0 &&
                 abs(cr) <= cut_tol_f64 * cs)
                return false
            end
        end
    end
    return true
end

@doc raw"""
    logmean_heat_step!(T_next, T_prev, m, L, dt;
                       mu = nothing, gamma = 5/3, kappa = 1,
                       abstol = ..., reltol = 0, maxiter = 200,
                       backtrack = true, workspace = nothing)

Solve the logarithmic-mean discrete-gradient heat-conduction step in
unconstrained log-temperature variables ``\xi_I = \ln T_I^{n+1}``:

```math
\frac{\mu_I m_I}{\gamma - 1}\frac{T_I^{n+1} - T_I^n}{\Delta t}
+ \kappa (L\,\bar{T})_I = 0, \qquad
\bar{T}_I = \Lambda(T_I^n, T_I^{n+1}),
```

using Newton's method with exact analytic Jacobian and residual-norm backtracking.

Preserves internal energy ``U_h = \sum_I \frac{\mu_I m_I}{\gamma - 1} T_I`` to solver
tolerance, guarantees ``\Delta S_h \ge 0``, and satisfies the ``\Delta t``-independent bounds
``T_{\min}^n \le \bar{T}_I \le T_{\max}^n`` and
``T_I^{n+1} \ge T_I^n \exp(-T_I^n / T_{\min}^n) > 0`` for every ``\Delta t > 0``.

Throws `ArgumentError` for non-positive or non-finite initial ``T^n`` or ``m`` (never
clamped), invalid `dt`, `gamma`, `kappa`, `mu`, `L`, or `maxiter`. On non-convergence,
returns `(; converged = false, status, iterations, residual_norm)` without mutating `T_prev`
or `T_next`. Pass a preallocated [`LogMeanHeatWorkspace`](@ref) for 0-byte warm calls.
"""
function logmean_heat_step!(
        T_next::AbstractVector,
        T_prev::AbstractVector{T},
        m::AbstractVector,
        L::AbstractMatrix,
        dt::Real;
        mu::Union{Nothing, AbstractVector} = nothing,
        gamma::Real = convert(T, 5) / convert(T, 3),
        kappa::Real = one(T),
        abstol::Real = T === Float64 ? convert(T, 1e-13) : convert(T, 2.0f-5),
        reltol::Real = zero(T),
        maxiter::Integer = 200,
        backtrack::Bool = true,
        workspace::Union{Nothing, LogMeanHeatWorkspace} = nothing
) where {T <: AbstractFloat}
    fn = "logmean_heat_step!"
    isconcretetype(T) || throw(ArgumentError(
        "$fn: T_prev element type $T must be a concrete AbstractFloat"))
    Base.has_offset_axes(T_prev) &&
        throw(ArgumentError("$fn: T_prev must use 1-based indexing"))
    n = length(T_prev)
    n >= 1 || throw(ArgumentError("$fn: T_prev must be non-empty"))
    _pos_check_vec(fn, "T_next", T_next, n, T)
    _pos_check_vec(fn, "m", m, n, T)
    if mu !== nothing
        _pos_check_vec(fn, "mu", mu, n, T)
        _pos_check_positive_vec(fn, "mu", mu)
    end
    _pos_check_positive_vec(fn, "T_prev", T_prev)
    _pos_check_positive_vec(fn, "m", m)
    L_max = _pos_validate_laplacian(fn, L, n, T)
    dt_T = _pos_validate_pos_real(fn, "dt", dt, T)
    gamma_T = _pos_validate_gamma(fn, gamma, T)
    kappa_T = _pos_validate_nonneg_real(fn, "kappa", kappa, T)
    abstol_T = _pos_validate_nonneg_real(fn, "abstol", abstol, T)
    reltol_T = _pos_validate_nonneg_real(fn, "reltol", reltol, T)
    maxit = _pos_validate_maxiter(fn, maxiter)

    ws = if workspace === nothing
        LogMeanHeatWorkspace{T}(n)
    else
        eltype(workspace) === T || throw(ArgumentError(
            "$fn: workspace element type $(eltype(workspace)) must match $T"))
        workspace.n == n || throw(DimensionMismatch(
            "$fn: workspace has length $(workspace.n), expected $n"))
        ws_typed = workspace::LogMeanHeatWorkspace{T}
        _check_logmean_ws_no_alias(fn, "T_next", T_next, ws_typed)
        _check_logmean_ws_no_alias(fn, "T_prev", T_prev, ws_typed)
        _check_logmean_ws_no_alias(fn, "m", m, ws_typed)
        _check_logmean_ws_no_alias(fn, "L", L, ws_typed)
        if mu !== nothing
            _check_logmean_ws_no_alias(fn, "mu", mu, ws_typed)
        end
        ws_typed
    end

    if iszero(kappa_T) || iszero(L_max)
        copyto!(ws.T_cur, T_prev)
        copyto!(T_next, ws.T_cur)
        return (;
            converged = true,
            status = GeometricSolvers.SUCCESS,
            iterations = 0,
            residual_norm = zero(T)
        )
    end

    inv_gm1 = inv(gamma_T - one(T))
    @inbounds for i in 1:n
        mu_i = mu === nothing ? one(T) : mu[i]
        ci = mu_i * m[i] * inv_gm1
        if !(isfinite(ci) && ci > zero(T))
            throw(ArgumentError("$fn: cell heat capacity overflows or underflows $T"))
        end
    end

    c = ws.c
    xi = ws.xi
    res = ws.res
    res_trial = ws.res_trial
    xi_trial = ws.xi_trial
    T_cur = ws.T_cur
    T_bar = ws.T_bar
    dTbar_dT = ws.dTbar_dxi
    step = ws.step
    J = ws.J
    T_out = ws.T_out
    alpha_L_row = ws.alpha_L_row
    k_L_row = ws.k_L_row
    comp_nodes = ws.comp_nodes
    comp_ptr = ws.comp_ptr
    comp_vis = ws.comp_vis
    cid = ws.cid
    e_cut_c = ws.e_cut_c
    cut_res_c = ws.cut_res_c
    cut_scale_c = ws.cut_scale_c

    k_dt = exponent(dt_T)
    k_kap = exponent(kappa_T)
    m_dt = ldexp(dt_T, -k_dt)
    m_kap = ldexp(kappa_T, -k_kap)
    lmin = log(nextfloat(zero(T)))
    lmax = log(floatmax(T))
    ln2 = log(convert(T, 2))
    lpad = convert(T, 64) * eps(T) * abs(lmin)
    half = inv(convert(T, 2))
    cap_log = convert(T, 16)

    n_comp = _pos_find_components!(comp_nodes, comp_ptr, comp_vis, L, n)
    max_iters = 0
    max_rn = zero(T)

    # Solve each connected component independently with component-local temperature scaling
    # and row-equilibrated storage/flux scales so strong edges never hide weak components or rows.
    for comp in 1:n_comp
        p0 = comp_ptr[comp]
        nc = comp_ptr[comp + 1] - p0
        comp_offset = p0 - 1
        if nc == 1
            idx = comp_nodes[p0]
            T_out[idx] = T_prev[idx]
            continue
        end

        T_min = T_prev[comp_nodes[p0]]
        T_max = T_min
        @inbounds for a in 1:nc
            Ti = T_prev[comp_nodes[comp_offset + a]]
            if Ti < T_min
                T_min = Ti
            end
            if Ti > T_max
                T_max = Ti
            end
        end

        e_min = exponent(T_min)
        e_max = exponent(T_max)
        k_T = _pos_scale_exp(e_min, e_max, T)
        @inbounds for a in 1:nc
            i_g = comp_nodes[comp_offset + a]
            Tpi = ldexp(T_prev[i_g], -k_T)
            if !(isfinite(Tpi) && Tpi > zero(T))
                return (;
                    converged = false,
                    status = GeometricSolvers.NONFINITE,
                    iterations = max_iters,
                    residual_norm = convert(T, NaN)
                )
            end
            xi_i = log(Tpi)
            Ti_rt = exp(xi_i)
            if !(isfinite(Ti_rt) && isfinite(ldexp(Ti_rt, k_T)))
                xi_i = prevfloat(xi_i)
            end
            xi[a] = xi_i
        end

        c_hat_max = zero(T)
        e_u_max = typemin(Int)
        @inbounds for a in 1:nc
            i_g = comp_nodes[comp_offset + a]
            mu_i = mu === nothing ? one(T) : mu[i_g]
            ci_raw = mu_i * m[i_g] * inv_gm1
            e_ca = exponent(ci_raw)
            e_ua = e_ca + exponent(T_prev[i_g])
            if e_ua > e_u_max
                e_u_max = e_ua
            end
            k_La, m_La = _pos_implied_row_scale(L, comp_nodes, comp_offset, nc, a)
            k_L_row[a] = k_La
            m_dtkL_a = m_dt * m_kap * m_La
            e_dtkL_a = k_dt + k_kap + k_La + exponent(m_dtkL_a)
            k_sa = max(e_ca, e_dtkL_a)
            ca = ldexp(ci_raw, -k_sa)
            c[a] = ca
            if ca > c_hat_max
                c_hat_max = ca
            end
            alpha_L_row[a] = m_dt * m_kap * ldexp(one(T), k_dt + k_kap + k_La - k_sa)
        end

        has_weak_cut = nc > 2 ?
                       _logmean_build_mst!(
            comp_vis, res_trial, L, k_L_row, comp_nodes, comp_offset, nc) :
                       false

        log_scale = convert(T, k_T) * ln2
        log_max = min(lmax, lmax - log_scale) + lpad
        log_min = max(lmin, lmin - log_scale) - lpad

        rn = _eval_logmean_heat_residual!(
            res, T_cur, T_bar, dTbar_dT, xi, T_prev, c, L, alpha_L_row,
            k_T, k_L_row, comp_nodes, comp_offset, nc, log_min, log_max; need_deriv = true)
        if !isfinite(rn)
            return (;
                converged = false,
                status = GeometricSolvers.NONFINITE,
                iterations = max_iters,
                residual_norm = convert(T, NaN)
            )
        end

        T_hat_max = ldexp(T_max, -k_T)
        th_span = max(one(T), abs(log(T_hat_max)))
        c_frac = min(one(T), c_hat_max)
        roundoff_floor = convert(T, 64) * eps(T) * sqrt(convert(T, nc)) * th_span *
                         T_hat_max
        tol = max(abstol_T * c_frac * T_hat_max + reltol_T * rn, roundoff_floor)
        S = T === Float16 ? Float32 : T
        u_tol = max(convert(S, abstol_T), convert(S, reltol_T),
            convert(S, 4) * convert(S, eps(T)))
        cut_tol = max(convert(S, abstol_T), convert(S, reltol_T),
            T === Float16 ? convert(S, 4) * convert(S, eps(T)) :
            convert(S, 64) * convert(S, eps(T)) * sqrt(convert(S, nc)))

        comp_converged = rn <= tol && _logmean_balance_ok(
            T_cur, T_bar, T_prev, m, mu, inv_gm1, L, k_T, e_u_max,
            k_dt, k_kap, m_dt, m_kap, k_L_row, comp_nodes, comp_offset,
            comp_vis, cid, e_cut_c, cut_res_c, cut_scale_c,
            nc, has_weak_cut, u_tol, cut_tol)
        comp_iters = 0

        if !comp_converged
            for it in 1:maxit
                _assemble_logmean_heat_jacobian!(
                    J, c, dTbar_dT, L, alpha_L_row, k_L_row, comp_nodes, comp_offset, nc)
                @inbounds for a in 1:nc
                    step[a] = res[a]
                end
                ok_lu = _pos_solve_lu_n!(J, step, nc)
                if !ok_lu || !_pos_all_finite_n(step, nc)
                    return (;
                        converged = false,
                        status = GeometricSolvers.SINGULAR,
                        iterations = max(max_iters, it),
                        residual_norm = rn
                    )
                end

                if backtrack
                    # Cap initial lam so cooling log-steps never exceed 16 (preventing exp(-1e24) underflow)
                    lam = one(T)
                    @inbounds for a in 1:nc
                        dTi = step[a]
                        if dTi > zero(T)
                            Ti = T_cur[a]
                            e_diff = exponent(dTi) - exponent(Ti)
                            if e_diff > 4
                                m_ratio = ldexp(dTi, -exponent(dTi)) /
                                          ldexp(Ti, -exponent(Ti))
                                lam_i = ldexp(cap_log / m_ratio, -e_diff)
                                if lam_i < lam
                                    lam = lam_i
                                end
                            else
                                dxi_i = dTi / Ti
                                if dxi_i > cap_log
                                    lam = min(lam, cap_log / dxi_i)
                                end
                            end
                        end
                    end
                    accepted = false
                    rn_trial = convert(T, NaN)
                    for _ in 1:31
                        ok_trial = true
                        @inbounds for a in 1:nc
                            dTi = step[a]
                            if dTi < zero(T)
                                # Heating step: T_cur - lam * dT > T_cur > 0 stays strictly positive
                                Tt = T_cur[a] - lam * dTi
                                if !(isfinite(Tt) && Tt > zero(T))
                                    ok_trial = false
                                    break
                                end
                                xi_trial[a] = log(Tt)
                            elseif iszero(dTi)
                                xi_trial[a] = xi[a]
                            else
                                # Cooling step: positivity-preserving exponential map T * exp(-lam * dT / T)
                                Ti = T_cur[a]
                                e_d = exponent(dTi) - exponent(Ti)
                                step_log = if e_d > 4
                                    m_r = ldexp(dTi, -exponent(dTi)) /
                                          ldexp(Ti, -exponent(Ti))
                                    ldexp(lam * m_r, e_d)
                                else
                                    lam * (dTi / Ti)
                                end
                                xi_trial[a] = xi[a] - step_log
                            end
                        end
                        if ok_trial
                            # Reuse dead derivative buffer dTbar_dT as trial-temperature scratch
                            # (untouched when need_deriv = false) so T_cur stays intact across halvings.
                            rn_trial = _eval_logmean_heat_residual!(
                                res_trial, dTbar_dT, T_bar, dTbar_dT, xi_trial, T_prev, c, L,
                                alpha_L_row, k_T, k_L_row, comp_nodes, comp_offset, nc,
                                log_min, log_max; need_deriv = false)
                            if isfinite(rn_trial) && (rn_trial < rn || rn_trial <= tol)
                                accepted = true
                                break
                            end
                        end
                        lam *= half
                        lam > zero(T) || break
                    end
                    if !accepted
                        return (;
                            converged = false,
                            status = GeometricSolvers.LINESEARCH_FAILED,
                            iterations = max(max_iters, it),
                            residual_norm = rn
                        )
                    end
                    @inbounds for a in 1:nc
                        xi[a] = xi_trial[a]
                    end
                else
                    @inbounds for a in 1:nc
                        xi[a] -= step[a] / T_cur[a]
                    end
                end

                rn = _eval_logmean_heat_residual!(
                    res, T_cur, T_bar, dTbar_dT, xi, T_prev, c, L, alpha_L_row,
                    k_T, k_L_row, comp_nodes, comp_offset, nc, log_min, log_max;
                    need_deriv = true)
                if !isfinite(rn)
                    return (;
                        converged = false,
                        status = GeometricSolvers.NONFINITE,
                        iterations = max(max_iters, it),
                        residual_norm = convert(T, NaN)
                    )
                end
                if rn <= tol && _logmean_balance_ok(
                    T_cur, T_bar, T_prev, m, mu, inv_gm1, L, k_T, e_u_max,
                    k_dt, k_kap, m_dt, m_kap, k_L_row, comp_nodes, comp_offset,
                    comp_vis, cid, e_cut_c, cut_res_c, cut_scale_c,
                    nc, has_weak_cut, u_tol, cut_tol)
                    comp_converged = true
                    comp_iters = it
                    break
                end
            end
        end

        if !comp_converged
            return (;
                converged = false,
                status = GeometricSolvers.MAXITERS,
                iterations = maxit,
                residual_norm = rn
            )
        end

        @inbounds for a in 1:nc
            Ti_out = ldexp(T_cur[a], k_T)
            if !(isfinite(Ti_out) && Ti_out > zero(T))
                return (;
                    converged = false,
                    status = GeometricSolvers.NONFINITE,
                    iterations = max(max_iters, comp_iters),
                    residual_norm = convert(T, NaN)
                )
            end
            T_out[comp_nodes[comp_offset + a]] = Ti_out
        end
        if comp_iters > max_iters
            max_iters = comp_iters
        end
        if rn > max_rn
            max_rn = rn
        end
    end

    copyto!(T_next, T_out)
    return (;
        converged = true,
        status = GeometricSolvers.SUCCESS,
        iterations = max_iters,
        residual_norm = max_rn
    )
end

# ---------------------------------------------------------------------------
# 2. DualMassHeatWorkspace and dual_mass_heat_step!
# ---------------------------------------------------------------------------

"""
    DualMassHeatWorkspace(n::Integer, ::Type{T} = Float64)
    DualMassHeatWorkspace(m_prev::AbstractVector{T})

Preallocated workspace of length `n` and precision `T <: AbstractFloat` for zero-allocation
warm calls to [`dual_mass_heat_step!`](@ref).
"""
struct DualMassHeatWorkspace{T <: AbstractFloat}
    n::Int
    mu_buf::Vector{T}
    R_buf::Vector{T}
    V_buf::Vector{T}
    st_prev::Vector{T}
    y::Vector{T}
    y_trial::Vector{T}
    m_cur::Vector{T}
    T_cur::Vector{T}
    st_cur::Vector{T}
    n_cur::Vector{T}
    n_bar::Vector{T}
    dnbar_dxi::Vector{T}
    dnbar_dth::Vector{T}
    hm::Vector{T}
    Tb::Vector{T}
    dTb_dxi::Vector{T}
    dTb_dth::Vector{T}
    a::Vector{T}
    da_dxi::Vector{T}
    da_dth::Vector{T}
    div_Jm::Vector{T}
    div_Jq::Vector{T}
    res::Vector{T}
    res_trial::Vector{T}
    step::Vector{T}
    J::Matrix{T}
    m_out::Vector{T}
    T_out::Vector{T}
    e_sm_row::Vector{Int}
    e_su_row::Vector{Int}
    comp_nodes::Vector{Int}
    comp_ptr::Vector{Int}
    comp_vis::Vector{Int}
    k_L_row::Vector{Int}
    cid::Vector{Int}
    e_cut_c::Vector{Int}
    cut_res_c::Vector{Float64}
    cut_scale_c::Vector{Float64}
    function DualMassHeatWorkspace{T}(n::Integer) where {T <: AbstractFloat}
        isconcretetype(T) || throw(ArgumentError(
            "DualMassHeatWorkspace: T must be a concrete AbstractFloat type, got $T"))
        if n isa Bool || n < 1 || n > typemax(Int)
            throw(ArgumentError(
                "DualMassHeatWorkspace: n must be a positive Integer (not Bool), got $(repr(n))"))
        end
        ni = Int(n)
        n2 = 2 * ni
        return new{T}(
            ni,
            Vector{T}(undef, ni),
            Vector{T}(undef, ni),
            Vector{T}(undef, ni),
            Vector{T}(undef, ni),
            Vector{T}(undef, n2),
            Vector{T}(undef, n2),
            Vector{T}(undef, ni),
            Vector{T}(undef, ni),
            Vector{T}(undef, ni),
            Vector{T}(undef, ni),
            Vector{T}(undef, ni),
            Vector{T}(undef, ni),
            Vector{T}(undef, ni),
            Vector{T}(undef, ni),
            Vector{T}(undef, ni),
            Vector{T}(undef, ni),
            Vector{T}(undef, ni),
            Vector{T}(undef, ni),
            Vector{T}(undef, ni),
            Vector{T}(undef, ni),
            Vector{T}(undef, ni),
            Vector{T}(undef, ni),
            Vector{T}(undef, n2),
            Vector{T}(undef, n2),
            Vector{T}(undef, n2),
            Matrix{T}(undef, n2, n2),
            Vector{T}(undef, ni),
            Vector{T}(undef, ni),
            Vector{Int}(undef, ni),
            Vector{Int}(undef, ni),
            Vector{Int}(undef, ni),
            Vector{Int}(undef, ni + 1),
            Vector{Int}(undef, ni),
            Vector{Int}(undef, ni),
            Vector{Int}(undef, ni),
            Vector{Int}(undef, ni),
            Vector{Float64}(undef, ni),
            Vector{Float64}(undef, ni)
        )
    end
end

function DualMassHeatWorkspace(n::Integer, ::Type{T} = Float64) where {T <: AbstractFloat}
    DualMassHeatWorkspace{T}(n)
end
function DualMassHeatWorkspace(m_prev::AbstractVector{T}) where {T <: AbstractFloat}
    DualMassHeatWorkspace{T}(length(m_prev))
end

Base.eltype(::DualMassHeatWorkspace{T}) where {T} = T
Base.eltype(::Type{<:DualMassHeatWorkspace{T}}) where {T} = T

@inline function _check_dual_ws_no_alias(
        fn::String, arr_name::String, arr::AbstractArray, ws::DualMassHeatWorkspace
)
    _arrays_alias(arr, ws.mu_buf) && _throw_pos_ws_alias(fn, arr_name, "mu_buf")
    _arrays_alias(arr, ws.R_buf) && _throw_pos_ws_alias(fn, arr_name, "R_buf")
    _arrays_alias(arr, ws.V_buf) && _throw_pos_ws_alias(fn, arr_name, "V_buf")
    _arrays_alias(arr, ws.st_prev) && _throw_pos_ws_alias(fn, arr_name, "st_prev")
    _arrays_alias(arr, ws.y) && _throw_pos_ws_alias(fn, arr_name, "y")
    _arrays_alias(arr, ws.y_trial) && _throw_pos_ws_alias(fn, arr_name, "y_trial")
    _arrays_alias(arr, ws.m_cur) && _throw_pos_ws_alias(fn, arr_name, "m_cur")
    _arrays_alias(arr, ws.T_cur) && _throw_pos_ws_alias(fn, arr_name, "T_cur")
    _arrays_alias(arr, ws.st_cur) && _throw_pos_ws_alias(fn, arr_name, "st_cur")
    _arrays_alias(arr, ws.n_cur) && _throw_pos_ws_alias(fn, arr_name, "n_cur")
    _arrays_alias(arr, ws.n_bar) && _throw_pos_ws_alias(fn, arr_name, "n_bar")
    _arrays_alias(arr, ws.dnbar_dxi) && _throw_pos_ws_alias(fn, arr_name, "dnbar_dxi")
    _arrays_alias(arr, ws.dnbar_dth) && _throw_pos_ws_alias(fn, arr_name, "dnbar_dth")
    _arrays_alias(arr, ws.hm) && _throw_pos_ws_alias(fn, arr_name, "hm")
    _arrays_alias(arr, ws.Tb) && _throw_pos_ws_alias(fn, arr_name, "Tb")
    _arrays_alias(arr, ws.dTb_dxi) && _throw_pos_ws_alias(fn, arr_name, "dTb_dxi")
    _arrays_alias(arr, ws.dTb_dth) && _throw_pos_ws_alias(fn, arr_name, "dTb_dth")
    _arrays_alias(arr, ws.a) && _throw_pos_ws_alias(fn, arr_name, "a")
    _arrays_alias(arr, ws.da_dxi) && _throw_pos_ws_alias(fn, arr_name, "da_dxi")
    _arrays_alias(arr, ws.da_dth) && _throw_pos_ws_alias(fn, arr_name, "da_dth")
    _arrays_alias(arr, ws.div_Jm) && _throw_pos_ws_alias(fn, arr_name, "div_Jm")
    _arrays_alias(arr, ws.div_Jq) && _throw_pos_ws_alias(fn, arr_name, "div_Jq")
    _arrays_alias(arr, ws.res) && _throw_pos_ws_alias(fn, arr_name, "res")
    _arrays_alias(arr, ws.res_trial) && _throw_pos_ws_alias(fn, arr_name, "res_trial")
    _arrays_alias(arr, ws.step) && _throw_pos_ws_alias(fn, arr_name, "step")
    _arrays_alias(arr, ws.J) && _throw_pos_ws_alias(fn, arr_name, "J")
    _arrays_alias(arr, ws.m_out) && _throw_pos_ws_alias(fn, arr_name, "m_out")
    _arrays_alias(arr, ws.T_out) && _throw_pos_ws_alias(fn, arr_name, "T_out")
    _arrays_alias(arr, ws.e_sm_row) && _throw_pos_ws_alias(fn, arr_name, "e_sm_row")
    _arrays_alias(arr, ws.e_su_row) && _throw_pos_ws_alias(fn, arr_name, "e_su_row")
    _arrays_alias(arr, ws.comp_nodes) && _throw_pos_ws_alias(fn, arr_name, "comp_nodes")
    _arrays_alias(arr, ws.comp_ptr) && _throw_pos_ws_alias(fn, arr_name, "comp_ptr")
    _arrays_alias(arr, ws.comp_vis) && _throw_pos_ws_alias(fn, arr_name, "comp_vis")
    _arrays_alias(arr, ws.k_L_row) && _throw_pos_ws_alias(fn, arr_name, "k_L_row")
    _arrays_alias(arr, ws.cid) && _throw_pos_ws_alias(fn, arr_name, "cid")
    _arrays_alias(arr, ws.e_cut_c) && _throw_pos_ws_alias(fn, arr_name, "e_cut_c")
    _arrays_alias(arr, ws.cut_res_c) && _throw_pos_ws_alias(fn, arr_name, "cut_res_c")
    _arrays_alias(arr, ws.cut_scale_c) && _throw_pos_ws_alias(fn, arr_name, "cut_scale_c")
    return nothing
end

@inline function _dual_mh_local_converged(
        m_cur::Vector{T},
        T_cur::Vector{T},
        m_prev::AbstractVector{T},
        T_prev::AbstractVector{T},
        mu_buf::Vector{T},
        comp_nodes::Vector{Int},
        comp_offset::Int,
        k_m::Int,
        k_T::Int,
        inv_gm1::T,
        e_store_m::Int, e_store_u::Int,
        nc::Int, tol_cons::T
) where {T <: AbstractFloat}
    sum_dm_s = zero(T)
    sum_du_s = zero(T)
    @inbounds for a in 1:nc
        i_g = comp_nodes[comp_offset + a]
        mui = mu_buf[a]
        mi = m_cur[a]
        Ti = T_cur[a]
        mp_i = ldexp(m_prev[i_g], -k_m)
        Tp_i = ldexp(T_prev[i_g], -k_T)
        sum_dm_s += ldexp(mui * (mi - mp_i), -e_store_m)
        k1_u = (e_store_u + exponent(mi) - exponent(Ti)) ÷ 2
        ui_s = (ldexp(mi, -k1_u) * ldexp(Ti, -(e_store_u - k1_u))) * inv_gm1
        k1_up = (e_store_u + exponent(mp_i) - exponent(Tp_i)) ÷ 2
        up_s = (ldexp(mp_i, -k1_up) * ldexp(Tp_i, -(e_store_u - k1_up))) * inv_gm1
        sum_du_s += mui * (ui_s - up_s)
    end
    return isfinite(sum_dm_s) && abs(sum_dm_s) <= tol_cons &&
           isfinite(sum_du_s) && abs(sum_du_s) <= tol_cons
end

# Map scaled primal (mi_h, Ti_h, ri_h) -> (xim, th, si) with +1 ULP floatmax round-trip guard
@inline function _dual_init_y_cell(
        mi_h::T, Ti_h::T, ri_h::T, k_m::Int, k_T::Int,
        gamma_T::T, inv_gm1::T, g_ratio::T
) where {T <: AbstractFloat}
    two = convert(T, 2)
    th = log(Ti_h)
    Ti_rt = exp(th)
    if !(isfinite(Ti_rt) && isfinite(ldexp(Ti_rt, k_T)))
        th = prevfloat(th)
    end
    log_r2 = two * log(ri_h)
    si = th * inv_gm1 - log(mi_h) + log_r2
    xim = si - g_ratio
    for _ in 1:4
        mi_rt = exp((th - gamma_T) * inv_gm1 + log_r2 - xim)
        isfinite(mi_rt) && isfinite(ldexp(mi_rt, k_m)) && break
        xim = nextfloat(xim)
    end
    return xim, th, si
end

# Map primal (m, T) -> unconstrained dual entropy variables y = (xi_m, ln(T))
function _dual_primal_to_vars!(
        y::AbstractVector{T},
        m::AbstractVector{T},
        T_vec::AbstractVector{T},
        R_vec::AbstractVector{T},
        gamma::T
) where {T <: AbstractFloat}
    n = length(m)
    inv_gm1 = inv(gamma - one(T))
    g_ratio = gamma * inv_gm1
    two = convert(T, 2)
    @inbounds for i in 1:n
        th = log(T_vec[i])
        s = th * inv_gm1 - log(m[i]) + two * log(R_vec[i])
        y[i] = s - g_ratio
        y[n + i] = th
    end
    return y
end

# Evaluate dimensionless coupled mass-energy residual (and optionally exact analytic 2n x 2n Jacobian)
# in unconstrained dual entropy variables y = (xi_m, ln(T_hat)) with 0 allocations.
# Because F_u = T_bar * F_s + h_m * F_m = mu * (u - u^n) - div(J_q) satisfies sum(div J_q) == 0 identically,
# it has the exact same root as (F_m, F_s) = 0 while avoiding O(dt * kappa) entropy-production blow-up
# in the first Newton step under stiff heat conduction.
function _dual_mh_eval!(
        F::Vector{T},
        J::Union{Nothing, Matrix{T}},
        y::Vector{T},
        m_prev::AbstractVector{T},
        T_prev::AbstractVector{T},
        st_prev::Vector{T},
        R_buf::Vector{T},
        V_buf::Vector{T},
        mu_buf::Vector{T},
        L::AbstractMatrix{T},
        alpha_D::T,
        alpha_kappa::T,
        gamma::T,
        cross_coupling::Symbol,
        ws::DualMassHeatWorkspace{T},
        log_min_T::T,
        log_max_T::T,
        log_min_m::T,
        log_max_m::T,
        comp_nodes::Vector{Int},
        comp_offset::Int,
        nc::Int;
        k_m::Int = 0,
        k_T::Int = 0,
        k_L::Int = 0,
        scale_m::T = one(T),
        scale_u::T = one(T),
        e_sm::Int = 0,
        e_su::Int = 0,
        rep_m::Int = 0,
        rep_u::Int = 0,
        e_store_m::Int = 0,
        e_store_u::Int = 0,
        equilibrate_rows::Bool = false
) where {T <: AbstractFloat}
    n = nc
    inv_gm1 = inv(gamma - one(T))
    g_ratio = gamma * inv_gm1
    two = convert(T, 2)
    half = inv(two)
    fickian = cross_coupling === :fickian
    need_jac = J !== nothing

    m_cur = ws.m_cur
    T_cur = ws.T_cur
    st_cur = ws.st_cur
    n_cur = ws.n_cur
    n_bar = ws.n_bar
    dnbar_dxi = ws.dnbar_dxi
    dnbar_dth = ws.dnbar_dth
    hm = ws.hm
    Tb = ws.Tb
    dTb_dxi = ws.dTb_dxi
    dTb_dth = ws.dTb_dth
    a = ws.a
    da_dxi = ws.da_dxi
    da_dth = ws.da_dth
    div_Jm = ws.div_Jm
    div_Jq = ws.div_Jq

    min_m = convert(T, Inf)
    min_T = convert(T, Inf)
    ln2 = log(two)
    e_dg_thr = (exponent(floatmax(T)) * 5) ÷ 8
    k_dg_band = (exponent(floatmax(T)) * 3) ÷ 4

    @inbounds for i in 1:n
        i_g = comp_nodes[comp_offset + i]
        xim = y[i]
        th = y[n + i]
        if !(isfinite(xim) && isfinite(th) && log_min_T <= th <= log_max_T)
            return convert(T, NaN), zero(T), zero(T)
        end
        ri = R_buf[i]
        log_m = (th - gamma) * inv_gm1 + two * log(ri) - xim
        if !(isfinite(log_m) && log_min_m <= log_m <= log_max_m)
            return convert(T, NaN), zero(T), zero(T)
        end
        Ti = exp(th)
        mi = exp(log_m)
        Ti_phys = ldexp(Ti, k_T)
        mi_phys = ldexp(mi, k_m)
        if !(isfinite(Ti) && Ti > zero(T) && isfinite(mi) && mi > zero(T) &&
             isfinite(Ti_phys) && Ti_phys > zero(T) && isfinite(mi_phys) &&
             mi_phys > zero(T))
            return convert(T, NaN), zero(T), zero(T)
        end
        if mi < min_m
            min_m = mi
        end
        if Ti < min_T
            min_T = Ti
        end
        si = xim + g_ratio
        sti = mi * si
        isfinite(sti) || return convert(T, NaN), zero(T), zero(T)

        mp_i = ldexp(m_prev[i_g], -k_m)
        Tp_i = ldexp(T_prev[i_g], -k_T)
        n0_i = (mp_i / ri) / ri
        ni = (mi / ri) / ri

        m_cur[i] = mi
        T_cur[i] = Ti
        st_cur[i] = sti
        n_cur[i] = ni

        # Cell-local specific-entropy shift by -k_ci * ln(2) / (gamma - 1) keeps shifted
        # temperatures away from overflow/underflow inside _dg_internal_energy_* without
        # altering ordinary-range cells (k_ci == 0) or forming overflowing hm = -a * Tb.
        e_T_ref = exponent(Ti > Tp_i ? Ti : Tp_i)
        k_ci = e_T_ref > e_dg_thr ? k_dg_band : (e_T_ref < -e_dg_thr ? -k_dg_band : 0)
        c_s = iszero(k_ci) ? zero(T) : (convert(T, k_ci) * ln2) * inv_gm1
        stp_s = iszero(k_ci) ? st_prev[i] : (st_prev[i] - c_s * mp_i)
        si_s = iszero(k_ci) ? si : (si - c_s)
        sti_s = iszero(k_ci) ? sti : (mi * si_s)

        if need_jac
            nb_i, _, dnb_dni = _logmean_with_partials_unchecked(n0_i, ni)
            n_bar[i] = nb_i
            dnbar_dxi[i] = dnb_dni * (-ni)
            dnbar_dth[i] = dnb_dni * (ni * inv_gm1)

            dm_dxi = -mi
            dm_dth = mi * inv_gm1
            dst_dxi = mi * (one(T) - si_s)
            dst_dth = sti_s * inv_gm1

            hm_s, Tb_s, dhm_dxi_s, dTb_xi_s = _dg_internal_energy_jvp_unchecked(
                mp_i, stp_s, mi, sti_s, dm_dxi, dst_dxi, V_buf[i], gamma)
            _, _, dhm_dth_s, dTb_th_s = _dg_internal_energy_jvp_unchecked(
                mp_i, stp_s, mi, sti_s, dm_dth, dst_dth, V_buf[i], gamma)
            if !(isfinite(hm_s) && isfinite(Tb_s) && Tb_s > zero(T) &&
                 isfinite(dhm_dxi_s) && isfinite(dhm_dth_s) && isfinite(dTb_xi_s) &&
                 isfinite(dTb_th_s))
                return convert(T, NaN), zero(T), zero(T)
            end
            Tbi = iszero(k_ci) ? Tb_s : ldexp(Tb_s, k_ci)
            if !(isfinite(Tbi) && Tbi > zero(T))
                return convert(T, NaN), zero(T), zero(T)
            end
            hm[i] = hm_s
            Tb[i] = Tbi
            dTb_xi_rel = dTb_xi_s / Tb_s
            dTb_th_rel = dTb_th_s / Tb_s
            dTb_dxi[i] = dTb_xi_rel
            dTb_dth[i] = dTb_th_rel

            ai_s = -hm_s / Tb_s
            ai = ai_s + c_s
            da_xi = (-dhm_dxi_s / Tb_s) - ai_s * dTb_xi_rel
            da_th = (-dhm_dth_s / Tb_s) - ai_s * dTb_th_rel
            if !(isfinite(ai) && isfinite(da_xi) && isfinite(da_th) &&
                 isfinite(dTb_xi_rel) && isfinite(dTb_th_rel))
                return convert(T, NaN), zero(T), zero(T)
            end
            a[i] = ai
            da_dxi[i] = da_xi
            da_dth[i] = da_th
        else
            n_bar[i] = _logmean_unchecked(n0_i, ni)
            hm_s, Tb_s = _dg_internal_energy_unchecked(
                mp_i, stp_s, mi, sti_s, V_buf[i], gamma)
            if !(isfinite(hm_s) && isfinite(Tb_s) && Tb_s > zero(T))
                return convert(T, NaN), zero(T), zero(T)
            end
            Tbi = iszero(k_ci) ? Tb_s : ldexp(Tb_s, k_ci)
            if !(isfinite(Tbi) && Tbi > zero(T))
                return convert(T, NaN), zero(T), zero(T)
            end
            hm[i] = hm_s
            Tb[i] = Tbi
            ai = (-hm_s / Tb_s) + c_s
            if !isfinite(ai)
                return convert(T, NaN), zero(T), zero(T)
            end
            a[i] = ai
        end
    end

    @inbounds for i in 1:n
        div_Jm[i] = zero(T)
        div_Jq[i] = zero(T)
    end
    if need_jac
        n2 = 2 * n
        @inbounds for col in 1:n2, row in 1:n2

            J[row, col] = zero(T)
        end
    end

    # Cancel T_e^2 * Xq = Tb_i - Tb_j and T_e * Xq = sqrt(Tb_i/Tb_j) - sqrt(Tb_j/Tb_i) algebraically
    # so wide-range temperatures never square T_e > sqrt(floatmax(T)) or invert subnormal Tb.
    # Use division by power-of-two scale_u/scale_m rather than multiplying by inv(scale_u)
    # so even scale_u = 2^1023 (whose reciprocal is subnormal) stays exact and overflow-free.
    @inbounds for i in 1:(n - 1), j in (i + 1):n

        i_g = comp_nodes[comp_offset + i]
        j_g = comp_nodes[comp_offset + j]
        w_e = ldexp(_pos_edge_weight(L, i_g, j_g), -k_L)
        w_e > zero(T) || continue

        nb_i = n_bar[i]
        nb_j = n_bar[j]
        Tb_i = Tb[i]
        Tb_j = Tb[j]
        Tb_i_su = Tb_i / scale_u
        Tb_j_su = Tb_j / scale_u
        Xm = a[j] - a[i]
        dT_ij_su = Tb_i_su - Tb_j_su

        if fickian
            sq_i = sqrt(Tb_i)
            sq_j = sqrt(Tb_j)
            T_e = sq_i * sq_j
            r_ij = sq_i / sq_j
            inv_rij = inv(r_ij)
            if !(isfinite(T_e) && isfinite(r_ij) && isfinite(inv_rij))
                return convert(T, NaN), zero(T), zero(T)
            end
            T_e_su = T_e / scale_u
            Te_Xq = r_ij - inv_rij
            s_ij = r_ij + inv_rij
        else
            T_e_su = zero(T)
            Te_Xq = zero(T)
            s_ij = zero(T)
        end

        if need_jac
            n_e, dn_e_i, dn_e_j = _logmean_with_partials_unchecked(nb_i, nb_j)
            wD = w_e * alpha_D
            wK = w_e * alpha_kappa
            Lmm = wD * n_e
            if fickian
                c_mq = Lmm * inv_gm1
                Lmq_su = c_mq * T_e_su
                L_eff = wK + c_mq * inv_gm1
                Jm_sm = (Lmm * Xm + c_mq * Te_Xq) / scale_m
                Jq_su = Lmq_su * Xm + L_eff * dT_ij_su
            else
                c_mq = zero(T)
                Lmq_su = zero(T)
                L_eff = wK
                Jm_sm = (Lmm * Xm) / scale_m
                Jq_su = L_eff * dT_ij_su
            end
            (isfinite(Jm_sm) && isfinite(Jq_su)) || return convert(T, NaN), zero(T), zero(T)

            div_Jm[i] -= Jm_sm
            div_Jm[j] += Jm_sm
            div_Jq[i] -= Jq_su
            div_Jq[j] += Jq_su

            # Exact derivatives of (Jm / scale_m, Jq / scale_u) wrt (xi_i, th_i, xi_j, th_j)
            # without forming T_e^2, 1/Tb, or unscaled Tb * dTb_rel near floatmax(T).
            for mode in 1:4
                if mode == 1
                    col = i
                    dne = dn_e_i * dnbar_dxi[i]
                    dTb_rel = dTb_dxi[i]
                    dXm = -da_dxi[i]
                elseif mode == 2
                    col = n + i
                    dne = dn_e_i * dnbar_dth[i]
                    dTb_rel = dTb_dth[i]
                    dXm = -da_dth[i]
                elseif mode == 3
                    col = j
                    dne = dn_e_j * dnbar_dxi[j]
                    dTb_rel = dTb_dxi[j]
                    dXm = da_dxi[j]
                else
                    col = n + j
                    dne = dn_e_j * dnbar_dth[j]
                    dTb_rel = dTb_dth[j]
                    dXm = da_dth[j]
                end

                dLmm = wD * dne
                d_dT_su = mode <= 2 ? (Tb_i_su * dTb_rel) : -(Tb_j_su * dTb_rel)
                if fickian
                    dc_mq = dLmm * inv_gm1
                    dTe_su = half * T_e_su * dTb_rel
                    dTe_Xq = (mode <= 2 ? half : -half) * s_ij * dTb_rel
                    dJm_sm = (dLmm * Xm + Lmm * dXm + dc_mq * Te_Xq + c_mq * dTe_Xq) /
                             scale_m
                    dLmq_su = dc_mq * T_e_su + c_mq * dTe_su
                    dL_eff = dc_mq * inv_gm1
                    dJq_su = dLmq_su * Xm + Lmq_su * dXm + dL_eff * dT_ij_su +
                             L_eff * d_dT_su
                else
                    dJm_sm = (dLmm * Xm + Lmm * dXm) / scale_m
                    dJq_su = L_eff * d_dT_su
                end

                # F_m[i] has -(-Jm) = +Jm; F_m[j] has -(+Jm) = -Jm; same for F_u with Jq
                J[i, col] += dJm_sm
                J[j, col] -= dJm_sm
                J[n + i, col] += dJq_su
                J[n + j, col] -= dJq_su
            end
        else
            n_e = _logmean_unchecked(nb_i, nb_j)
            wK = w_e * alpha_kappa
            Lmm = w_e * alpha_D * n_e
            if fickian
                c_mq = Lmm * inv_gm1
                L_eff = wK + c_mq * inv_gm1
                Jm_sm = (Lmm * Xm + c_mq * Te_Xq) / scale_m
                Jq_su = (c_mq * T_e_su) * Xm + L_eff * dT_ij_su
            else
                Jm_sm = (Lmm * Xm) / scale_m
                Jq_su = wK * dT_ij_su
            end
            (isfinite(Jm_sm) && isfinite(Jq_su)) || return convert(T, NaN), zero(T), zero(T)
            div_Jm[i] -= Jm_sm
            div_Jm[j] += Jm_sm
            div_Jq[i] -= Jq_su
            div_Jq[j] += Jq_su
        end
    end

    e_su_sc = exponent(scale_u)
    inv_gm1_msu = inv_gm1 / ldexp(scale_u, -e_su_sc)
    e_sm_row = ws.e_sm_row
    e_su_row = ws.e_su_row
    n2_eq = 2 * n
    @inbounds for i in 1:n
        i_g = comp_nodes[comp_offset + i]
        mui = mu_buf[i]
        mi = m_cur[i]
        Ti = T_cur[i]
        mp_i = ldexp(m_prev[i_g], -k_m)
        Tp_i = ldexp(T_prev[i_g], -k_T)
        k1_u = (e_su_sc + exponent(mi) - exponent(Ti)) ÷ 2
        ui_su = (ldexp(mi, -k1_u) * ldexp(Ti, -(e_su_sc - k1_u))) * inv_gm1_msu
        k1_up = (e_su_sc + exponent(mp_i) - exponent(Tp_i)) ÷ 2
        up_su = (ldexp(mp_i, -k1_up) * ldexp(Tp_i, -(e_su_sc - k1_up))) * inv_gm1_msu
        Fm = (mui * (mi - mp_i)) / scale_m - div_Jm[i]
        Fu = mui * (ui_su - up_su) - div_Jq[i]
        (isfinite(Fm) && isfinite(Fu)) || return convert(T, NaN), zero(T), zero(T)
        F[i] = Fm
        F[n + i] = Fu

        if need_jac
            mi_sm = mi / scale_m
            J[i, i] += mui * (-mi_sm)
            J[i, n + i] += mui * (mi_sm * inv_gm1)
            J[n + i, i] += mui * (-ui_su)
            J[n + i, n + i] += mui * (g_ratio * ui_su)
        end

        if equilibrate_rows
            if i != rep_m
                dm = e_sm - e_sm_row[i]
                if dm >= 4
                    Fm_eq = ldexp(F[i], dm)
                    isfinite(Fm_eq) || return convert(T, NaN), zero(T), zero(T)
                    F[i] = Fm_eq
                    if need_jac
                        for col in 1:n2_eq
                            J[i, col] = ldexp(J[i, col], dm)
                        end
                    end
                end
            end
            if i != rep_u
                du = e_su - e_su_row[i]
                if du >= 4
                    Fu_eq = ldexp(F[n + i], du)
                    isfinite(Fu_eq) || return convert(T, NaN), zero(T), zero(T)
                    F[n + i] = Fu_eq
                    if need_jac
                        for col in 1:n2_eq
                            J[n + i, col] = ldexp(J[n + i, col], du)
                        end
                    end
                end
            end
        end
    end

    # When flux scale overwhelms storage scale (m_frac or u_frac << sqrt(eps)), stiff flux rows
    # sum to zero to machine precision, making J numerically singular on the constant mode.
    # Replace the most flux-dominated component row rep_m (or nc + rep_u) with the component's
    # exact conservation law so J stays full-rank while non-stiff rows remain intact.
    if rep_m > 0
        sum_dm_s = zero(T)
        @inbounds for i in 1:n
            i_g = comp_nodes[comp_offset + i]
            mui = mu_buf[i]
            mp_i = ldexp(m_prev[i_g], -k_m)
            sum_dm_s += ldexp(mui * (m_cur[i] - mp_i), -e_store_m)
        end
        F[rep_m] = sum_dm_s
        isfinite(F[rep_m]) || return convert(T, NaN), zero(T), zero(T)
        if need_jac
            @inbounds for i in 1:n
                mui = mu_buf[i]
                mi = m_cur[i]
                J[rep_m, i] = ldexp(mui * (-mi), -e_store_m)
                J[rep_m, n + i] = ldexp(mui * (mi * inv_gm1), -e_store_m)
            end
        end
    end
    if rep_u > 0
        sum_du_s = zero(T)
        @inbounds for i in 1:n
            i_g = comp_nodes[comp_offset + i]
            mui = mu_buf[i]
            mi = m_cur[i]
            Ti = T_cur[i]
            mp_i = ldexp(m_prev[i_g], -k_m)
            Tp_i = ldexp(T_prev[i_g], -k_T)
            k1_u = (e_store_u + exponent(mi) - exponent(Ti)) ÷ 2
            ui_s = (ldexp(mi, -k1_u) * ldexp(Ti, -(e_store_u - k1_u))) * inv_gm1
            k1_up = (e_store_u + exponent(mp_i) - exponent(Tp_i)) ÷ 2
            up_s = (ldexp(mp_i, -k1_up) * ldexp(Tp_i, -(e_store_u - k1_up))) * inv_gm1
            sum_du_s += mui * (ui_s - up_s)
        end
        F[n + rep_u] = sum_du_s
        isfinite(F[n + rep_u]) || return convert(T, NaN), zero(T), zero(T)
        if need_jac
            @inbounds for i in 1:n
                mui = mu_buf[i]
                mi = m_cur[i]
                Ti = T_cur[i]
                k1_u = (e_store_u + exponent(mi) - exponent(Ti)) ÷ 2
                ui_s = (ldexp(mi, -k1_u) * ldexp(Ti, -(e_store_u - k1_u))) * inv_gm1
                J[n + rep_u, i] = mui * (-ui_s)
                J[n + rep_u, n + i] = mui * (g_ratio * ui_s)
            end
        end
    end

    return _pos_norm_n(F, 2 * n), min_m, min_T
end

# Helper for ForwardDiff Jacobian testing (exposes unscaled residual and exact Jacobian directly)
function _dual_mh_residual_and_jacobian!(
        F::Vector{T},
        J::Matrix{T},
        y::Vector{T},
        m_prev::AbstractVector{T},
        T_prev::AbstractVector{T},
        st_prev::Vector{T},
        R_vec::Vector{T},
        V_vec::Vector{T},
        mu_vec::Vector{T},
        L::AbstractMatrix{T},
        dt::T,
        D::T,
        kappa::T,
        gamma::T,
        cross_coupling::Symbol,
        ws::DualMassHeatWorkspace{T}
) where {T <: AbstractFloat}
    lmin = log(nextfloat(zero(T)))
    lmax = log(floatmax(T))
    lpad = convert(T, 64) * eps(T) * abs(lmin)
    @inbounds for i in 1:(ws.n)
        ws.comp_nodes[i] = i
    end
    return _dual_mh_eval!(
        F, J, y, m_prev, T_prev, st_prev, R_vec, V_vec, mu_vec, L,
        dt * D, dt * kappa, gamma, cross_coupling, ws,
        lmin - lpad, lmax + lpad, lmin - lpad, lmax + lpad,
        ws.comp_nodes, 0, ws.n)
end

@doc raw"""
    dual_mass_heat_step!(m_next, T_next, m_prev, T_prev, L, dt;
                         D = 1, kappa = 1, mu = nothing, R = nothing,
                         gamma = 5/3, cross_coupling = :fickian,
                         abstol = ..., reltol = 0, maxiter = 200,
                         backtrack = true, workspace = nothing)

Solve the coupled ``2 \times 2`` positive-semidefinite Onsager mass–heat four-bracket
discrete-gradient step directly in unconstrained dual entropy variables
``(\xi_{m,I}, \ln T_I)`` with logarithmic-mean face density mobility
``\bar{n}_{IJ} = \Lambda(\bar{n}_I, \bar{n}_J)`` and geometric-mean face temperature
``\bar{T}_{IJ} = \sqrt{\bar{T}_I \bar{T}_J}``.

Because the inverse Legendre map
``T_I = e^{\theta_I}``,
``m_I = \exp\bigl((\theta_I - \gamma)/(\gamma - 1) + 2\ln R_I - \xi_{m,I}\bigr)``
maps ``\mathbb{R}^2`` bijectively onto ``(0, \infty)^2``, every Newton iterate satisfies
``m_I > 0`` and ``T_I > 0`` globally. Conserves total mass ``M_h = \sum_I \mu_I m_I`` and
internal energy ``U_h = \sum_I \frac{\mu_I m_I}{\gamma - 1} T_I`` to solver tolerance and
satisfies ``\Delta S_h \ge 0`` for both `cross_coupling = :fickian` (guaranteed PSD even
when ``\kappa < D n / (\gamma - 1)^2``) and `:diagonal`.

Throws `ArgumentError` for non-positive or non-finite initial `m_prev` or `T_prev` (never
clamped), aliased output arrays `m_next` and `T_next`, or invalid parameters. On
non-convergence, returns
`(; converged = false, status, iterations, residual_norm, min_m_iterate, min_T_iterate)`
without mutating caller arrays. Pass a preallocated [`DualMassHeatWorkspace`](@ref) for
0-byte warm calls.
"""
function dual_mass_heat_step!(
        m_next::AbstractVector,
        T_next::AbstractVector,
        m_prev::AbstractVector{T},
        T_prev::AbstractVector,
        L::AbstractMatrix,
        dt::Real;
        D::Real = one(T),
        kappa::Real = one(T),
        mu::Union{Nothing, AbstractVector} = nothing,
        R::Union{Nothing, AbstractVector} = nothing,
        gamma::Real = convert(T, 5) / convert(T, 3),
        cross_coupling::Symbol = :fickian,
        abstol::Real = T === Float64 ? convert(T, 1e-12) : convert(T, 1.0f-5),
        reltol::Real = zero(T),
        maxiter::Integer = 200,
        backtrack::Bool = true,
        workspace::Union{Nothing, DualMassHeatWorkspace} = nothing
) where {T <: AbstractFloat}
    fn = "dual_mass_heat_step!"
    isconcretetype(T) || throw(ArgumentError(
        "$fn: m_prev element type $T must be a concrete AbstractFloat"))
    Base.has_offset_axes(m_prev) &&
        throw(ArgumentError("$fn: m_prev must use 1-based indexing"))
    n = length(m_prev)
    n >= 1 || throw(ArgumentError("$fn: m_prev must be non-empty"))
    _pos_check_vec(fn, "m_next", m_next, n, T)
    _pos_check_vec(fn, "T_prev", T_prev, n, T)
    _pos_check_vec(fn, "T_next", T_next, n, T)
    _arrays_alias(m_next, T_next) &&
        throw(ArgumentError("$fn: m_next and T_next must not alias"))
    if mu !== nothing
        _pos_check_vec(fn, "mu", mu, n, T)
        _pos_check_positive_vec(fn, "mu", mu)
    end
    if R !== nothing
        _pos_check_vec(fn, "R", R, n, T)
        _pos_check_positive_vec(fn, "R", R)
    end
    _pos_check_positive_vec(fn, "m_prev", m_prev)
    _pos_check_positive_vec(fn, "T_prev", T_prev)
    L_max = _pos_validate_laplacian(fn, L, n, T)
    dt_T = _pos_validate_pos_real(fn, "dt", dt, T)
    D_T = _pos_validate_nonneg_real(fn, "D", D, T)
    kappa_T = _pos_validate_nonneg_real(fn, "kappa", kappa, T)
    gamma_T = _pos_validate_gamma(fn, gamma, T)
    if cross_coupling !== :fickian && cross_coupling !== :diagonal
        throw(ArgumentError(
            "$fn: cross_coupling must be :fickian or :diagonal, got $(repr(cross_coupling))"))
    end
    abstol_T = _pos_validate_nonneg_real(fn, "abstol", abstol, T)
    reltol_T = _pos_validate_nonneg_real(fn, "reltol", reltol, T)
    maxit = _pos_validate_maxiter(fn, maxiter)

    ws = if workspace === nothing
        DualMassHeatWorkspace{T}(n)
    else
        eltype(workspace) === T || throw(ArgumentError(
            "$fn: workspace element type $(eltype(workspace)) must match $T"))
        workspace.n == n || throw(DimensionMismatch(
            "$fn: workspace has length $(workspace.n), expected $n"))
        ws_typed = workspace::DualMassHeatWorkspace{T}
        _check_dual_ws_no_alias(fn, "m_next", m_next, ws_typed)
        _check_dual_ws_no_alias(fn, "T_next", T_next, ws_typed)
        _check_dual_ws_no_alias(fn, "m_prev", m_prev, ws_typed)
        _check_dual_ws_no_alias(fn, "T_prev", T_prev, ws_typed)
        _check_dual_ws_no_alias(fn, "L", L, ws_typed)
        if mu !== nothing
            _check_dual_ws_no_alias(fn, "mu", mu, ws_typed)
        end
        if R !== nothing
            _check_dual_ws_no_alias(fn, "R", R, ws_typed)
        end
        ws_typed
    end

    min_m_all = minimum(m_prev)
    min_T_all = minimum(T_prev)
    if (iszero(D_T) && iszero(kappa_T)) || iszero(L_max)
        # Buffer through workspace so swapped or partially overlapping (m_next, T_prev) aliases are safe
        copyto!(ws.m_cur, m_prev)
        copyto!(ws.T_cur, T_prev)
        copyto!(m_next, ws.m_cur)
        copyto!(T_next, ws.T_cur)
        return (;
            converged = true,
            status = GeometricSolvers.SUCCESS,
            iterations = 0,
            residual_norm = zero(T),
            min_m_iterate = min_m_all,
            min_T_iterate = min_T_all
        )
    end

    gm1 = gamma_T - one(T)
    inv_gm1 = inv(gm1)
    g_ratio = gamma_T * inv_gm1
    exp_2m2g = convert(T, 2) - convert(T, 2) * gamma_T
    mu_buf = ws.mu_buf
    R_buf = ws.R_buf
    V_buf = ws.V_buf
    st_prev = ws.st_prev
    y = ws.y
    y_trial = ws.y_trial
    res = ws.res
    res_trial = ws.res_trial
    step = ws.step
    J = ws.J
    m_out = ws.m_out
    T_out = ws.T_out
    e_sm_row = ws.e_sm_row
    e_su_row = ws.e_su_row
    comp_nodes = ws.comp_nodes
    comp_ptr = ws.comp_ptr
    comp_vis = ws.comp_vis
    k_L_row = ws.k_L_row
    cid = ws.cid
    e_cut_c = ws.e_cut_c
    cut_res_c = ws.cut_res_c
    cut_scale_c = ws.cut_scale_c
    two = convert(T, 2)
    half = inv(two)
    cap_log = convert(T, 16)
    lmin = log(nextfloat(zero(T)))
    lmax = log(floatmax(T))
    ln2 = log(two)
    lpad = convert(T, 64) * eps(T) * abs(lmin)
    k_dt = exponent(dt_T)
    m_dt = ldexp(dt_T, -k_dt)
    check_heat_balance = iszero(D_T) && !iszero(kappa_T)
    k_kap_hb = iszero(kappa_T) ? 0 : exponent(kappa_T)
    m_kap_hb = iszero(kappa_T) ? zero(T) : ldexp(kappa_T, -k_kap_hb)
    e_ig_hb = exponent(inv_gm1)
    m_ig_hb = Float64(ldexp(inv_gm1, -e_ig_hb))
    half_prec = exponent(eps(T)) ÷ 2

    n_comp = _pos_find_components!(comp_nodes, comp_ptr, comp_vis, L, n)
    max_iters = 0
    max_rn = zero(T)

    # Solve each connected component independently with component-local state/flux scales,
    # component-local conservation rows, and component-local equilibrium trials so disconnected
    # components never transfer mass/energy or hide weak-component residuals.
    for comp in 1:n_comp
        p0 = comp_ptr[comp]
        nc = comp_ptr[comp + 1] - p0
        comp_offset = p0 - 1
        if nc == 1
            idx = comp_nodes[p0]
            m_out[idx] = m_prev[idx]
            T_out[idx] = T_prev[idx]
            continue
        end

        i0 = comp_nodes[p0]
        m_min = m_prev[i0]
        m_max = m_min
        T_min = T_prev[i0]
        T_max = T_min
        mu_max = mu === nothing ? one(T) : mu[i0]
        R_min = R === nothing ? one(T) : R[i0]
        R_max = R_min
        k_L = typemin(Int)
        e_u_max_phys = typemin(Int)
        @inbounds for a in 1:nc
            i_g = comp_nodes[comp_offset + a]
            mi = m_prev[i_g]
            Ti = T_prev[i_g]
            mui = mu === nothing ? one(T) : mu[i_g]
            ri = R === nothing ? one(T) : R[i_g]
            if mi < m_min
                m_min = mi
            end
            if mi > m_max
                m_max = mi
            end
            if Ti < T_min
                T_min = Ti
            end
            if Ti > T_max
                T_max = Ti
            end
            if mui > mu_max
                mu_max = mui
            end
            if ri < R_min
                R_min = ri
            end
            if ri > R_max
                R_max = ri
            end
            if check_heat_balance
                _, e_ca_p = _pos_cap_mant_exp(mi, mui, e_ig_hb, m_ig_hb)
                e_ua_p = e_ca_p + exponent(Ti)
                if e_ua_p > e_u_max_phys
                    e_u_max_phys = e_ua_p
                end
            end
            k_La, m_La = _pos_implied_row_scale(L, comp_nodes, comp_offset, nc, a)
            k_L_row[a] = k_La
            ws.div_Jm[a] = m_La
            if k_La > k_L
                k_L = k_La
            end
        end

        has_weak_cut = (check_heat_balance && nc > 2) ?
                       _logmean_build_mst!(
            comp_vis, res_trial, L, k_L_row, comp_nodes, comp_offset, nc) :
                       false
        S_hb = T === Float16 ? Float32 : T
        u_tol_hb = max(convert(S_hb, abstol_T), convert(S_hb, reltol_T),
            T === Float16 ? convert(S_hb, 4) * convert(S_hb, eps(T)) :
            convert(S_hb, 32) * convert(S_hb, eps(T)) * sqrt(convert(S_hb, nc)))
        cut_tol_hb = max(convert(S_hb, abstol_T), convert(S_hb, reltol_T),
            T === Float16 ? convert(S_hb, 4) * convert(S_hb, eps(T)) :
            convert(S_hb, 64) * convert(S_hb, eps(T)) * sqrt(convert(S_hb, nc)))

        # Exact power-of-two unit normalization (m, T, R, mu, L) per component
        em_min = exponent(m_min)
        em_max = exponent(m_max)
        k_m = _pos_scale_exp(em_min, em_max, T)
        eT_min = exponent(T_min)
        eT_max = exponent(T_max)
        k_T = _pos_scale_exp(eT_min, eT_max, T)
        if !iszero(D_T) && em_max > k_m
            emax_fp = exponent(floatmax(T))
            esub_fp = exponent(nextfloat(zero(T)))
            dm_hi = em_max - k_m
            kT_hi = eT_min - esub_fp
            kT_lo = max(min(eT_max - emax_fp + 2, kT_hi),
                eT_max - max(0, emax_fp - 4 - dm_hi))
            k_T = clamp(min(k_T, eT_max - dm_hi), min(kT_lo, kT_hi), kT_hi)
        end
        eR_min = exponent(R_min)
        eR_max = exponent(R_max)
        k_R = _pos_scale_exp(eR_min, eR_max, T)
        k_mu = exponent(mu_max)

        mu_m_max = zero(T)
        m_hat_max = zero(T)
        T_hat_max = zero(T)
        u_hat_max = zero(T)
        e_u_store_max = typemin(Int)
        n_hat_max = zero(T)
        e_ig = exponent(inv_gm1)

        @inbounds for a in 1:nc
            i_g = comp_nodes[comp_offset + a]
            mui_h = ldexp(mu === nothing ? one(T) : mu[i_g], -k_mu)
            ri_h = ldexp(R === nothing ? one(T) : R[i_g], -k_R)
            mi_h = ldexp(m_prev[i_g], -k_m)
            Ti_h = ldexp(T_prev[i_g], -k_T)
            if !(isfinite(mui_h) && mui_h > zero(T) && isfinite(ri_h) && ri_h > zero(T) &&
                 isfinite(mi_h) && mi_h > zero(T) && isfinite(Ti_h) && Ti_h > zero(T))
                return (;
                    converged = false,
                    status = GeometricSolvers.NONFINITE,
                    iterations = max_iters,
                    residual_norm = convert(T, NaN),
                    min_m_iterate = min_m_all,
                    min_T_iterate = min_T_all
                )
            end
            mu_buf[a] = mui_h
            R_buf[a] = ri_h
            vi = (ri_h^exp_2m2g) * inv_gm1
            if !(isfinite(vi) && vi > zero(T))
                throw(ArgumentError("$fn: geometric potential V_i overflows or underflows $T"))
            end
            V_buf[a] = vi
            xim, th, si = _dual_init_y_cell(
                mi_h, Ti_h, ri_h, k_m, k_T, gamma_T, inv_gm1, g_ratio)
            st_prev[a] = mi_h * si
            y[a] = xim
            y[nc + a] = th

            mu_m_i = mui_h * mi_h
            if mu_m_i > mu_m_max
                mu_m_max = mu_m_i
            end
            if mi_h > m_hat_max
                m_hat_max = mi_h
            end
            if Ti_h > T_hat_max
                T_hat_max = Ti_h
            end
            ui_h = mui_h * (mi_h * Ti_h) * inv_gm1
            if ui_h > u_hat_max
                u_hat_max = ui_h
            end
            e_ui = exponent(mui_h) + exponent(mi_h) + exponent(Ti_h) + e_ig
            if e_ui > e_u_store_max
                e_u_store_max = e_ui
            end
            ni_h = (mi_h / ri_h) / ri_h
            if ni_h > n_hat_max
                n_hat_max = ni_h
            end
        end

        # Component-local dimensionless transport numbers
        alpha_D = if iszero(D_T)
            zero(T)
        else
            k_D = exponent(D_T)
            m_dt * ldexp(D_T, -k_D) * ldexp(one(T), k_dt + k_D + k_L - k_mu - 2 * k_R)
        end
        alpha_kappa = if iszero(kappa_T)
            zero(T)
        else
            k_kap = exponent(kappa_T)
            m_dt * ldexp(kappa_T, -k_kap) * ldexp(one(T), k_dt + k_kap + k_L - k_mu - k_m)
        end
        if !(isfinite(alpha_D) && isfinite(alpha_kappa))
            return (;
                converged = false,
                status = GeometricSolvers.NONFINITE,
                iterations = max_iters,
                residual_norm = convert(T, NaN),
                min_m_iterate = min_m_all,
                min_T_iterate = min_T_all
            )
        end

        # Component-local Backward-Euler heat predictor (M-matrix, unconditionally positive)
        if eT_max - eT_min >= -exponent(eps(T)) && alpha_kappa > zero(T)
            c_loc_max = zero(T)
            @inbounds for a in 1:nc
                i_g = comp_nodes[comp_offset + a]
                ci = mu_buf[a] * ldexp(m_prev[i_g], -k_m) * inv_gm1
                ws.m_cur[a] = ci
                if ci > c_loc_max
                    c_loc_max = ci
                end
            end
            if isfinite(c_loc_max) && c_loc_max > zero(T)
                k_eq = max(exponent(c_loc_max), exponent(alpha_kappa))
                ak_s = ldexp(alpha_kappa, -k_eq)
                @inbounds for a in 1:nc
                    i_g = comp_nodes[comp_offset + a]
                    ci_s = ldexp(ws.m_cur[a], -k_eq)
                    ws.T_cur[a] = ci_s * ldexp(T_prev[i_g], -k_T)
                    diag_s = zero(T)
                    for b in 1:nc
                        b == a && continue
                        j_g = comp_nodes[comp_offset + b]
                        w_ab_s = ldexp(_pos_edge_weight(L, i_g, j_g), -k_L)
                        J[a, b] = -ak_s * w_ab_s
                        diag_s += w_ab_s
                    end
                    J[a, a] = ci_s + ak_s * diag_s
                end
                if _pos_solve_lu_n!(J, ws.T_cur, nc)
                    all_pos = true
                    @inbounds for a in 1:nc
                        ti = ws.T_cur[a]
                        ti_p = ldexp(ti, k_T)
                        if !(isfinite(ti) && ti > zero(T) && isfinite(ti_p) &&
                             ti_p > zero(T))
                            all_pos = false
                            break
                        end
                    end
                    if all_pos
                        @inbounds for a in 1:nc
                            i_g = comp_nodes[comp_offset + a]
                            mi_h = ldexp(m_prev[i_g], -k_m)
                            ri_h = R_buf[a]
                            xim, th, _ = _dual_init_y_cell(
                                mi_h, ws.T_cur[a], ri_h, k_m, k_T, gamma_T, inv_gm1, g_ratio)
                            y[a] = xim
                            y[nc + a] = th
                        end
                    end
                end
            end
        end

        m_term = mu_m_max
        Jm_term = alpha_D * n_hat_max
        sm_raw = max(m_term, isfinite(Jm_term) ? Jm_term : m_term)
        e_sm = (isfinite(sm_raw) && sm_raw > zero(T)) ? exponent(sm_raw) : 0
        scale_m = ldexp(one(T), e_sm)

        Ju_coeff = alpha_kappa +
                   ((cross_coupling === :fickian && isfinite(Jm_term)) ?
                    Jm_term * (inv_gm1 * inv_gm1) : zero(T))
        e_u_store = (isfinite(u_hat_max) && u_hat_max > zero(T)) ? exponent(u_hat_max) :
                    e_u_store_max
        e_Ju = (isfinite(Ju_coeff) && Ju_coeff > zero(T) && isfinite(T_hat_max) &&
                T_hat_max > zero(T)) ? (exponent(Ju_coeff) + exponent(T_hat_max)) :
               typemin(Int)
        k_su_raw = max(e_u_store, e_Ju)
        e_su = k_su_raw == typemin(Int) ? 0 :
               clamp(k_su_raw, exponent(floatmin(T)), exponent(floatmax(T)))
        scale_u = ldexp(one(T), e_su)

        # Compute cell-local storage/flux scale exponents so extreme edge-weight contrast within
        # a single connected component cannot hide weak-row residuals, and pick the most
        # flux-dominated row (never a non-stiff row) for conservation-law replacement.
        min_diff_m = typemax(Int)
        rep_m_cand = 0
        min_diff_u = typemax(Int)
        rep_u_cand = 0
        e_m_hat = (isfinite(m_hat_max) && m_hat_max > zero(T)) ? exponent(m_hat_max) : 0
        e_T_hat = (isfinite(T_hat_max) && T_hat_max > zero(T)) ? exponent(T_hat_max) : 0
        @inbounds for a in 1:nc
            L_aa_h = ldexp(ws.div_Jm[a], k_L_row[a] - k_L)
            m_term_a = mu_buf[a] * m_hat_max
            Jm_term_a = alpha_D * L_aa_h * n_hat_max
            sm_a = max(m_term_a, isfinite(Jm_term_a) ? Jm_term_a : m_term_a)
            e_sm_a = (isfinite(sm_a) && sm_a > zero(T)) ? exponent(sm_a) : 0
            e_sm_row[a] = e_sm_a
            diff_m_a = (isfinite(m_term_a) && m_term_a > zero(T)) ?
                       (exponent(m_term_a) - e_sm_a) : 0
            if diff_m_a <= min_diff_m
                min_diff_m = diff_m_a
                rep_m_cand = a
            end

            e_u_a = exponent(mu_buf[a]) + e_m_hat + e_T_hat + e_ig
            e_Ju_a = (isfinite(Ju_coeff) && Ju_coeff > zero(T) && L_aa_h > zero(T)) ?
                     (exponent(L_aa_h) + exponent(Ju_coeff) + e_T_hat) : typemin(Int)
            e_su_a_raw = max(e_u_a, e_Ju_a)
            e_su_a = clamp(e_su_a_raw, exponent(floatmin(T)), exponent(floatmax(T)))
            e_su_row[a] = e_su_a
            diff_u_a = e_u_a - e_su_a
            if diff_u_a <= min_diff_u
                min_diff_u = diff_u_a
                rep_u_cand = a
            end
        end

        log_max_T = min(lmax, lmax - convert(T, k_T) * ln2) + lpad
        log_min_T = max(lmin, lmin - convert(T, k_T) * ln2) - lpad
        log_max_m = min(lmax, lmax - convert(T, k_m) * ln2) + lpad
        log_min_m = max(lmin, lmin - convert(T, k_m) * ln2) - lpad

        m_frac = isfinite(m_term) ? min(one(T), m_term / scale_m) : one(T)
        u_frac = isfinite(u_hat_max) ? min(one(T), u_hat_max / scale_u) :
                 ldexp(one(T), min(0, e_u_store - e_su))
        rep_m = (nc >= 2 && m_frac < sqrt(eps(T)) && min_diff_m < half_prec &&
                 isfinite(m_term) && m_term > zero(T)) ? rep_m_cand : 0
        rep_u = (nc >= 2 && u_frac < sqrt(eps(T)) && min_diff_u < half_prec &&
                 e_u_store != typemin(Int)) ? rep_u_cand : 0
        e_store_m = (isfinite(m_term) && m_term > zero(T)) ? exponent(m_term) : 0
        e_store_u = e_u_store == typemin(Int) ? 0 :
                    clamp(e_u_store, exponent(floatmin(T)), exponent(floatmax(T)))

        rn, mm0, mT0 = _dual_mh_eval!(
            res, J, y, m_prev, T_prev, st_prev, R_buf, V_buf, mu_buf, L,
            alpha_D, alpha_kappa, gamma_T, cross_coupling, ws,
            log_min_T, log_max_T, log_min_m, log_max_m,
            comp_nodes, comp_offset, nc;
            k_m = k_m, k_T = k_T, k_L = k_L, scale_m = scale_m, scale_u = scale_u,
            e_sm = e_sm, e_su = e_su, rep_m = rep_m, rep_u = rep_u,
            e_store_m = e_store_m, e_store_u = e_store_u, equilibrate_rows = true)
        if !isfinite(rn)
            return (;
                converged = false,
                status = GeometricSolvers.NONFINITE,
                iterations = max_iters,
                residual_norm = convert(T, NaN),
                min_m_iterate = min_m_all,
                min_T_iterate = min_T_all
            )
        end

        # In the stiff diffusion limit (m_frac or u_frac << sqrt(eps) on this component),
        # check the component's own conserved equilibrium (n_eq, T_eq) as an initial guess.
        if (rep_m > 0 || rep_u > 0) && rn > zero(T)
            sum_mu_r2 = zero(T)
            sum_m = zero(T)
            sum_mT = zero(T)
            @inbounds for a in 1:nc
                i_g = comp_nodes[comp_offset + a]
                mui = mu_buf[a]
                ri = R_buf[a]
                mi_h = ldexp(m_prev[i_g], -k_m)
                Ti_h = ldexp(T_prev[i_g], -k_T)
                sum_mu_r2 += mui * (ri * ri)
                sum_m += mui * mi_h
                sum_mT += mui * mi_h * Ti_h
            end
            if isfinite(sum_mu_r2) && sum_mu_r2 > zero(T) && isfinite(sum_m) &&
               sum_m > zero(T) && isfinite(sum_mT) && sum_mT > zero(T)
                n_eq = sum_m / sum_mu_r2
                T_eq = sum_mT / sum_m
                if isfinite(n_eq) && n_eq > zero(T) && isfinite(T_eq) && T_eq > zero(T)
                    th_eq = log(T_eq)
                    ok_eq = isfinite(th_eq)
                    if ok_eq
                        @inbounds for a in 1:nc
                            i_g = comp_nodes[comp_offset + a]
                            ri = R_buf[a]
                            mi_eq = rep_m > 0 ? (n_eq * ri * ri) :
                                    ldexp(m_prev[i_g], -k_m)
                            th_a = th_eq
                            if !(isfinite(mi_eq) && mi_eq > zero(T) && isfinite(th_a))
                                ok_eq = false
                                break
                            end
                            si_eq = th_a * inv_gm1 - log(mi_eq) + two * log(ri)
                            y_trial[a] = si_eq - g_ratio
                            y_trial[nc + a] = th_a
                        end
                    end
                    if ok_eq
                        if check_heat_balance
                            @inbounds for a in 1:nc
                                step[a] = ws.Tb[a]
                            end
                        end
                        rn_eq, _, _ = _dual_mh_eval!(
                            res_trial, nothing, y_trial, m_prev, T_prev, st_prev,
                            R_buf, V_buf, mu_buf, L,
                            alpha_D, alpha_kappa, gamma_T, cross_coupling, ws,
                            log_min_T, log_max_T, log_min_m, log_max_m,
                            comp_nodes, comp_offset, nc;
                            k_m = k_m, k_T = k_T, k_L = k_L, scale_m = scale_m,
                            scale_u = scale_u, e_sm = e_sm, e_su = e_su,
                            rep_m = rep_m, rep_u = rep_u,
                            e_store_m = e_store_m, e_store_u = e_store_u,
                            equilibrate_rows = true)
                        eq_ok = isfinite(rn_eq) && rn_eq < rn
                        if eq_ok && check_heat_balance && has_weak_cut
                            eq_ok = _logmean_balance_ok(
                                ws.T_cur, ws.Tb, T_prev, m_prev, mu, inv_gm1, L, k_T,
                                e_u_max_phys, k_dt, k_kap_hb, m_dt, m_kap_hb, k_L_row,
                                comp_nodes, comp_offset, comp_vis, cid, e_cut_c,
                                cut_res_c, cut_scale_c, nc, has_weak_cut, u_tol_hb,
                                cut_tol_hb)
                        end
                        if eq_ok
                            n2_c = 2 * nc
                            @inbounds for k in 1:n2_c
                                y[k] = y_trial[k]
                            end
                            rn, mm0, mT0 = _dual_mh_eval!(
                                res, J, y, m_prev, T_prev, st_prev, R_buf, V_buf, mu_buf, L,
                                alpha_D, alpha_kappa, gamma_T, cross_coupling, ws,
                                log_min_T, log_max_T, log_min_m, log_max_m,
                                comp_nodes, comp_offset, nc;
                                k_m = k_m, k_T = k_T, k_L = k_L, scale_m = scale_m,
                                scale_u = scale_u, e_sm = e_sm, e_su = e_su,
                                rep_m = rep_m, rep_u = rep_u,
                                e_store_m = e_store_m, e_store_u = e_store_u,
                                equilibrate_rows = true)
                            if !isfinite(rn)
                                return (;
                                    converged = false,
                                    status = GeometricSolvers.NONFINITE,
                                    iterations = max_iters,
                                    residual_norm = convert(T, NaN),
                                    min_m_iterate = min_m_all,
                                    min_T_iterate = min_T_all
                                )
                            end
                        else
                            # Restore ws.m_cur / ws.T_cur for y after rejected y_trial evaluation
                            @inbounds for a in 1:nc
                                th_a = y[nc + a]
                                ri = R_buf[a]
                                log_m_a = (th_a - gamma_T) * inv_gm1 + two * log(ri) - y[a]
                                ws.m_cur[a] = exp(log_m_a)
                                ws.T_cur[a] = exp(th_a)
                            end
                            if check_heat_balance
                                @inbounds for a in 1:nc
                                    ws.Tb[a] = step[a]
                                end
                            end
                        end
                    end
                end
            end
        end
        mm0_phys = ldexp(mm0, k_m)
        mT0_phys = ldexp(mT0, k_T)
        if isfinite(mm0_phys) && mm0_phys > zero(T)
            min_m_all = min(min_m_all, mm0_phys)
        end
        if isfinite(mT0_phys) && mT0_phys > zero(T)
            min_T_all = min(min_T_all, mT0_phys)
        end

        c_frac = min(m_frac, u_frac)
        flux_factor = one(T) + convert(T, 3) * (one(T) - u_frac)
        th_span = max(one(T), abs(log(T_hat_max)), abs(log(m_hat_max)))
        roundoff_floor = convert(T, 32) * eps(T) * sqrt(convert(T, nc)) * flux_factor *
                         th_span
        tol = max(abstol_T * c_frac + reltol_T * rn, roundoff_floor)
        tol_cons = max(abstol_T, tol)

        comp_converged = rn <= tol &&
                         _dual_mh_local_converged(
                             ws.m_cur, ws.T_cur, m_prev, T_prev, mu_buf, comp_nodes, comp_offset,
                             k_m, k_T, inv_gm1, e_store_m, e_store_u, nc, tol_cons) &&
                         (!check_heat_balance || _logmean_balance_ok(
                             ws.T_cur, ws.Tb, T_prev, m_prev, mu, inv_gm1, L, k_T, e_u_max_phys,
                             k_dt, k_kap_hb, m_dt, m_kap_hb, k_L_row, comp_nodes, comp_offset,
                             comp_vis, cid, e_cut_c, cut_res_c, cut_scale_c,
                             nc, has_weak_cut, u_tol_hb, cut_tol_hb))
        comp_iters = 0
        n2 = 2 * nc

        if !comp_converged
            for it in 1:maxit
                @inbounds for k in 1:n2
                    step[k] = res[k]
                end
                ok_lu = _pos_solve_lu_n!(J, step, n2)
                if !ok_lu || !_pos_all_finite_n(step, n2)
                    return (;
                        converged = false,
                        status = GeometricSolvers.SINGULAR,
                        iterations = max(max_iters, it),
                        residual_norm = rn,
                        min_m_iterate = min_m_all,
                        min_T_iterate = min_T_all
                    )
                end

                if backtrack
                    max_dy = zero(T)
                    @inbounds for a in 1:nc
                        dxi = step[a]
                        dth = step[nc + a]
                        dlogm = dth * inv_gm1 - dxi
                        mi_s = max(abs(dxi), abs(dth), abs(dlogm))
                        if mi_s > max_dy
                            max_dy = mi_s
                        end
                    end
                    lam = max_dy > cap_log ? (cap_log / max_dy) : one(T)
                    accepted = false
                    rn_trial = convert(T, NaN)
                    for _ in 1:31
                        @inbounds for k in 1:n2
                            y_trial[k] = y[k] - lam * step[k]
                        end
                        rn_trial, _, _ = _dual_mh_eval!(
                            res_trial, nothing, y_trial, m_prev, T_prev, st_prev, R_buf,
                            V_buf, mu_buf, L, alpha_D, alpha_kappa, gamma_T,
                            cross_coupling, ws, log_min_T, log_max_T, log_min_m, log_max_m,
                            comp_nodes, comp_offset, nc;
                            k_m = k_m, k_T = k_T, k_L = k_L, scale_m = scale_m,
                            scale_u = scale_u, e_sm = e_sm, e_su = e_su,
                            rep_m = rep_m, rep_u = rep_u,
                            e_store_m = e_store_m, e_store_u = e_store_u,
                            equilibrate_rows = true)
                        if isfinite(rn_trial) && (rn_trial < rn ||
                            (rn_trial <= tol &&
                             _dual_mh_local_converged(
                                 ws.m_cur, ws.T_cur, m_prev, T_prev, mu_buf,
                                 comp_nodes, comp_offset, k_m, k_T, inv_gm1,
                                 e_store_m, e_store_u, nc, tol_cons) &&
                             (!check_heat_balance || _logmean_balance_ok(
                                 ws.T_cur, ws.Tb, T_prev, m_prev, mu, inv_gm1, L, k_T,
                                 e_u_max_phys, k_dt, k_kap_hb, m_dt, m_kap_hb, k_L_row,
                                 comp_nodes, comp_offset, comp_vis, cid, e_cut_c,
                                 cut_res_c, cut_scale_c, nc, has_weak_cut, u_tol_hb,
                                 cut_tol_hb))))
                            accepted = true
                            break
                        end
                        lam *= half
                        lam > zero(T) || break
                    end
                    if !accepted
                        return (;
                            converged = false,
                            status = GeometricSolvers.LINESEARCH_FAILED,
                            iterations = max(max_iters, it),
                            residual_norm = rn,
                            min_m_iterate = min_m_all,
                            min_T_iterate = min_T_all
                        )
                    end
                    @inbounds for k in 1:n2
                        y[k] = y_trial[k]
                    end
                else
                    @inbounds for k in 1:n2
                        y[k] -= step[k]
                    end
                end

                rn, mm_it, mT_it = _dual_mh_eval!(
                    res, J, y, m_prev, T_prev, st_prev, R_buf, V_buf, mu_buf, L,
                    alpha_D, alpha_kappa, gamma_T, cross_coupling, ws,
                    log_min_T, log_max_T, log_min_m, log_max_m,
                    comp_nodes, comp_offset, nc;
                    k_m = k_m, k_T = k_T, k_L = k_L, scale_m = scale_m, scale_u = scale_u,
                    e_sm = e_sm, e_su = e_su, rep_m = rep_m, rep_u = rep_u,
                    e_store_m = e_store_m, e_store_u = e_store_u,
                    equilibrate_rows = true)
                if !isfinite(rn)
                    return (;
                        converged = false,
                        status = GeometricSolvers.NONFINITE,
                        iterations = max(max_iters, it),
                        residual_norm = convert(T, NaN),
                        min_m_iterate = min_m_all,
                        min_T_iterate = min_T_all
                    )
                end
                mm_phys = ldexp(mm_it, k_m)
                mT_phys = ldexp(mT_it, k_T)
                if !(isfinite(mm_phys) && mm_phys > zero(T) && isfinite(mT_phys) &&
                     mT_phys > zero(T))
                    return (;
                        converged = false,
                        status = GeometricSolvers.NONFINITE,
                        iterations = max(max_iters, it),
                        residual_norm = convert(T, NaN),
                        min_m_iterate = min_m_all,
                        min_T_iterate = min_T_all
                    )
                end
                min_m_all = min(min_m_all, mm_phys)
                min_T_all = min(min_T_all, mT_phys)

                if rn <= tol &&
                   _dual_mh_local_converged(
                       ws.m_cur, ws.T_cur, m_prev, T_prev, mu_buf, comp_nodes,
                       comp_offset, k_m, k_T, inv_gm1, e_store_m, e_store_u, nc, tol_cons) &&
                   (!check_heat_balance || _logmean_balance_ok(
                       ws.T_cur, ws.Tb, T_prev, m_prev, mu, inv_gm1, L, k_T, e_u_max_phys,
                       k_dt, k_kap_hb, m_dt, m_kap_hb, k_L_row, comp_nodes, comp_offset,
                       comp_vis, cid, e_cut_c, cut_res_c, cut_scale_c,
                       nc, has_weak_cut, u_tol_hb, cut_tol_hb))
                    comp_converged = true
                    comp_iters = it
                    break
                end
            end
        end

        if !comp_converged
            return (;
                converged = false,
                status = GeometricSolvers.MAXITERS,
                iterations = maxit,
                residual_norm = rn,
                min_m_iterate = min_m_all,
                min_T_iterate = min_T_all
            )
        end

        @inbounds for a in 1:nc
            mi_out = ldexp(ws.m_cur[a], k_m)
            Ti_out = ldexp(ws.T_cur[a], k_T)
            if !(isfinite(mi_out) && mi_out > zero(T) && isfinite(Ti_out) &&
                 Ti_out > zero(T))
                return (;
                    converged = false,
                    status = GeometricSolvers.NONFINITE,
                    iterations = max(max_iters, comp_iters),
                    residual_norm = convert(T, NaN),
                    min_m_iterate = min_m_all,
                    min_T_iterate = min_T_all
                )
            end
            i_g = comp_nodes[comp_offset + a]
            m_out[i_g] = mi_out
            T_out[i_g] = Ti_out
        end
        if comp_iters > max_iters
            max_iters = comp_iters
        end
        if rn > max_rn
            max_rn = rn
        end
    end

    copyto!(m_next, m_out)
    copyto!(T_next, T_out)
    return (;
        converged = true,
        status = GeometricSolvers.SUCCESS,
        iterations = max_iters,
        residual_norm = max_rn,
        min_m_iterate = min_m_all,
        min_T_iterate = min_T_all
    )
end
