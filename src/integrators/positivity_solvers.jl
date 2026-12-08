# Positivity-preserving thermodynamic substeps for metriplectic reduced MHD:
#   - logmean_heat_step! (Theorem 7.3): logarithmic-mean discrete-gradient heat conduction
#     in log-temperature variables xi = ln(T) with exact analytic Jacobian and backtracking.
#   - dual_mass_heat_step! (Proposition 7.4 item 3): coupled 2x2 PSD Onsager mass-heat
#     diffusion in unconstrained dual entropy variables (xi_m, ln(T)) with logarithmic-mean
#     density mobility, exact analytic Jacobian, and backtracking.

# ---------------------------------------------------------------------------
# Dense linear solve helper (0-byte in-place partial-pivoting Gaussian elimination)
# ---------------------------------------------------------------------------

function _pos_solve_lu!(
        A::Matrix{T}, b::Vector{T}
) where {T <: AbstractFloat}
    n = length(b)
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
        inv_akk = inv(A[k, k])
        for i in (k + 1):n
            lik = A[i, k] * inv_akk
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
    if !isfinite(v) || v < zero(T)
        throw(ArgumentError(
            "$fn: $name must be a finite non-negative Real representable in $T (not Bool), got $(repr(val))"))
    end
    return v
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
    tol = convert(T, 64) * eps(T) * max(one(T), L_max)
    @inbounds for i in 1:n
        row_sum = zero(T)
        for j in 1:n
            v = L[i, j]
            row_sum += v
            if j > i && abs(v - L[j, i]) > tol
                throw(ArgumentError(
                    "$fn: L must be symmetric, got L[$i,$j] = $v and L[$j,$i] = $(L[j, i])"))
            end
            if i != j && v > tol
                throw(ArgumentError(
                    "$fn: L must have non-positive off-diagonal entries, got L[$i,$j] = $v"))
            end
        end
        if abs(row_sum) > tol * convert(T, n)
            throw(ArgumentError(
                "$fn: L must have zero row sums (conservative graph Laplacian), got row $i sum $row_sum"))
        end
    end
    return L_max
end

# ---------------------------------------------------------------------------
# 1. LogMeanHeatWorkspace and logmean_heat_step! (Theorem 7.3)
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
            Matrix{T}(undef, ni, ni)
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

function _eval_logmean_heat_residual!(
        res::Vector{T},
        T_cur::Vector{T},
        T_bar::Vector{T},
        dTbar_dxi::Vector{T},
        xi::Vector{T},
        T_prev::AbstractVector{T},
        c::Vector{T},
        L::AbstractMatrix{T},
        dt_kappa::T,
        log_min::T,
        log_max::T;
        need_deriv::Bool = false
) where {T <: AbstractFloat}
    n = length(xi)
    @inbounds for i in 1:n
        x = xi[i]
        if !(isfinite(x) && log_min <= x <= log_max)
            return convert(T, NaN)
        end
        Ti = exp(x)
        if !(isfinite(Ti) && Ti > zero(T))
            return convert(T, NaN)
        end
        T_cur[i] = Ti
        if need_deriv
            tb, _, db = _logmean_with_partials_unchecked(T_prev[i], Ti)
            T_bar[i] = tb
            dTbar_dxi[i] = db * Ti
        else
            T_bar[i] = _logmean_unchecked(T_prev[i], Ti)
        end
    end
    sum_sq = zero(T)
    @inbounds for i in 1:n
        lt = zero(T)
        for j in 1:n
            lt += L[i, j] * T_bar[j]
        end
        ri = c[i] * (T_cur[i] - T_prev[i]) + dt_kappa * lt
        isfinite(ri) || return convert(T, NaN)
        res[i] = ri
        sum_sq += ri * ri
    end
    return sqrt(sum_sq)
end

@doc raw"""
    logmean_heat_step!(T_next, T_prev, m, L, dt;
                       mu = nothing, gamma = 5/3, kappa = 1,
                       abstol = ..., reltol = 0, maxiter = 200,
                       backtrack = true, workspace = nothing)

Solve the logarithmic-mean discrete-gradient heat-conduction step (Theorem 7.3) in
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
        T_next::AbstractVector{T},
        T_prev::AbstractVector{T},
        m::AbstractVector{T},
        L::AbstractMatrix{T},
        dt::Real;
        mu::Union{Nothing, AbstractVector{T}} = nothing,
        gamma::Real = convert(T, 5) / convert(T, 3),
        kappa::Real = one(T),
        abstol::Real = T === Float64 ? convert(T, 1e-13) : convert(T, 2.0f-5),
        reltol::Real = zero(T),
        maxiter::Integer = 200,
        backtrack::Bool = true,
        workspace::Union{Nothing, LogMeanHeatWorkspace{T}} = nothing
) where {T <: AbstractFloat}
    fn = "logmean_heat_step!"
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
        workspace.n == n || throw(DimensionMismatch(
            "$fn: workspace has length $(workspace.n), expected $n"))
        workspace
    end

    if iszero(kappa_T) || iszero(L_max)
        copyto!(T_next, T_prev)
        return (;
            converged = true,
            status = GeometricSolvers.SUCCESS,
            iterations = 0,
            residual_norm = zero(T)
        )
    end

    inv_gm1 = inv(gamma_T - one(T))
    c = ws.c
    xi = ws.xi
    T_max = zero(T)
    @inbounds for i in 1:n
        mu_i = mu === nothing ? one(T) : mu[i]
        ci = mu_i * m[i] * inv_gm1
        if !(isfinite(ci) && ci > zero(T))
            throw(ArgumentError("$fn: cell heat capacity overflows or underflows $T"))
        end
        c[i] = ci
        Ti = T_prev[i]
        xi[i] = log(Ti)
        if Ti > T_max
            T_max = Ti
        end
    end

    dt_kappa = dt_T * kappa_T
    isfinite(dt_kappa) || throw(ArgumentError("$fn: dt * kappa overflows $T"))

    log_max = log(floatmax(T)) * convert(T, 0.45)
    log_min = log(floatmin(T)) * convert(T, 0.9)
    half = inv(convert(T, 2))
    lam_min = ldexp(one(T), -30)

    res = ws.res
    res_trial = ws.res_trial
    xi_trial = ws.xi_trial
    T_cur = ws.T_cur
    T_bar = ws.T_bar
    dTbar_dxi = ws.dTbar_dxi
    step = ws.step
    J = ws.J

    rn = _eval_logmean_heat_residual!(
        res, T_cur, T_bar, dTbar_dxi, xi, T_prev, c, L, dt_kappa,
        log_min, log_max; need_deriv = true)
    if !isfinite(rn)
        return (;
            converged = false,
            status = GeometricSolvers.NONFINITE,
            iterations = 0,
            residual_norm = convert(T, NaN)
        )
    end

    # Scale tolerance by (1 + dt * kappa * max(1, L_max)) and roundoff floor of L * T_bar
    dt_scale = one(T) + dt_kappa * max(one(T), L_max)
    roundoff_floor = convert(T, 64) * eps(T) * dt_kappa * max(one(T), L_max) * T_max
    tol = max(abstol_T * dt_scale + reltol_T * rn, roundoff_floor)

    if rn <= tol
        copyto!(T_next, T_cur)
        return (;
            converged = true,
            status = GeometricSolvers.SUCCESS,
            iterations = 0,
            residual_norm = rn
        )
    end

    for it in 1:maxit
        # Assemble analytic Jacobian J_ij = delta_ij * c_i * T_i + dt * kappa * L_ij * dTbar_dxi_j
        @inbounds for j in 1:n
            dj = dTbar_dxi[j]
            for i in 1:n
                J[i, j] = dt_kappa * L[i, j] * dj
            end
            J[j, j] += c[j] * T_cur[j]
        end
        copyto!(step, res)
        ok_lu = _pos_solve_lu!(J, step)
        if !ok_lu || !all(isfinite, step)
            return (;
                converged = false,
                status = GeometricSolvers.SINGULAR,
                iterations = it,
                residual_norm = rn
            )
        end

        if backtrack
            lam = one(T)
            accepted = false
            rn_trial = convert(T, NaN)
            while lam >= lam_min
                @inbounds for i in 1:n
                    xi_trial[i] = xi[i] - lam * step[i]
                end
                rn_trial = _eval_logmean_heat_residual!(
                    res_trial, T_cur, T_bar, dTbar_dxi, xi_trial, T_prev, c, L,
                    dt_kappa, log_min, log_max; need_deriv = false)
                if isfinite(rn_trial) && (rn_trial < rn || rn_trial <= tol)
                    accepted = true
                    break
                end
                lam *= half
            end
            if !accepted
                return (;
                    converged = false,
                    status = GeometricSolvers.LINESEARCH_FAILED,
                    iterations = it,
                    residual_norm = rn
                )
            end
            copyto!(xi, xi_trial)
        else
            @inbounds for i in 1:n
                xi[i] -= step[i]
            end
        end

        rn = _eval_logmean_heat_residual!(
            res, T_cur, T_bar, dTbar_dxi, xi, T_prev, c, L, dt_kappa,
            log_min, log_max; need_deriv = true)
        if !isfinite(rn)
            return (;
                converged = false,
                status = GeometricSolvers.NONFINITE,
                iterations = it,
                residual_norm = convert(T, NaN)
            )
        end
        if rn <= tol
            copyto!(T_next, T_cur)
            return (;
                converged = true,
                status = GeometricSolvers.SUCCESS,
                iterations = it,
                residual_norm = rn
            )
        end
    end

    return (;
        converged = false,
        status = GeometricSolvers.MAXITERS,
        iterations = maxit,
        residual_norm = rn
    )
end

# ---------------------------------------------------------------------------
# 2. DualMassHeatWorkspace and dual_mass_heat_step! (Proposition 7.4 item 3)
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
    b::Vector{T}
    db_dxi::Vector{T}
    db_dth::Vector{T}
    div_Jm::Vector{T}
    div_Jq::Vector{T}
    res::Vector{T}
    res_trial::Vector{T}
    step::Vector{T}
    J::Matrix{T}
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
            Vector{T}(undef, ni),
            Vector{T}(undef, ni),
            Vector{T}(undef, ni),
            Vector{T}(undef, n2),
            Vector{T}(undef, n2),
            Vector{T}(undef, n2),
            Matrix{T}(undef, n2, n2)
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

# Generic dual residual (supports ForwardDiff.Dual for analytic Jacobian verification)
function _dual_mh_residual_generic(
        y::AbstractVector{R},
        m_prev::AbstractVector{T},
        st_prev::AbstractVector{T},
        R_vec::AbstractVector{T},
        V_vec::AbstractVector{T},
        mu_vec::AbstractVector{T},
        L::AbstractMatrix{T},
        dt::T,
        D::T,
        kappa::T,
        gamma::T,
        cross_coupling::Symbol
) where {T <: AbstractFloat, R <: Real}
    n = length(m_prev)
    gR = convert(R, gamma)
    inv_gm1 = inv(gR - one(R))
    g_ratio = gR * inv_gm1
    two = convert(R, 2)
    dt_R = convert(R, dt)
    D_R = convert(R, D)
    kap_R = convert(R, kappa)
    fickian = cross_coupling === :fickian

    m_c = Vector{R}(undef, n)
    st_c = Vector{R}(undef, n)
    n_bar = Vector{R}(undef, n)
    hm = Vector{R}(undef, n)
    Tb = Vector{R}(undef, n)
    a = Vector{R}(undef, n)
    b = Vector{R}(undef, n)
    for i in 1:n
        xim = y[i]
        th = y[n + i]
        r_i = convert(R, R_vec[i])
        inv_r2 = inv(r_i * r_i)
        log_m = (th - gR) * inv_gm1 + two * log(r_i) - xim
        mi = exp(log_m)
        si = xim + g_ratio
        sti = mi * si
        m_c[i] = mi
        st_c[i] = sti
        n0_i = convert(R, m_prev[i]) * inv_r2
        ni = mi * inv_r2
        n_bar[i] = _logmean_unchecked(n0_i, ni)
        hmi, Tbi = _dg_internal_energy_unchecked(
            convert(R, m_prev[i]), convert(R, st_prev[i]), mi, sti,
            convert(R, V_vec[i]), gR)
        hm[i] = hmi
        Tb[i] = Tbi
        a[i] = -hmi / Tbi
        b[i] = inv(Tbi)
    end

    div_Jm = zeros(R, n)
    div_Jq = zeros(R, n)
    for i in 1:(n - 1), j in (i + 1):n

        w_e = -convert(R, L[i, j])
        w_e > zero(R) || continue
        n_e = _logmean_unchecked(n_bar[i], n_bar[j])
        T_e = sqrt(Tb[i] * Tb[j])
        Xm = a[j] - a[i]
        Xq = b[j] - b[i]
        Lmm = w_e * D_R * n_e
        if fickian
            Lmq = (Lmm * T_e) * inv_gm1
            Lqq = w_e * kap_R * (T_e * T_e) + (Lmq * T_e) * inv_gm1
        else
            Lmq = zero(R)
            Lqq = w_e * kap_R * (T_e * T_e)
        end
        Jm = Lmm * Xm + Lmq * Xq
        Jq = Lmq * Xm + Lqq * Xq
        div_Jm[i] -= Jm
        div_Jm[j] += Jm
        div_Jq[i] -= Jq
        div_Jq[j] += Jq
    end

    F = Vector{R}(undef, 2 * n)
    for i in 1:n
        mui = convert(R, mu_vec[i])
        F[i] = mui * (m_c[i] - convert(R, m_prev[i])) - dt_R * div_Jm[i]
        F[n + i] = mui * (st_c[i] - convert(R, st_prev[i])) -
                   dt_R * (a[i] * div_Jm[i] + b[i] * div_Jq[i])
    end
    return F
end

# Evaluate dual residual (and optionally exact analytic 2n x 2n Jacobian) into workspace with 0 allocations.
function _dual_mh_eval!(
        F::Vector{T},
        J::Union{Nothing, Matrix{T}},
        y::Vector{T},
        m_prev::AbstractVector{T},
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
        ws::DualMassHeatWorkspace{T},
        log_min::T,
        log_max::T
) where {T <: AbstractFloat}
    n = ws.n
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
    b = ws.b
    db_dxi = ws.db_dxi
    db_dth = ws.db_dth
    div_Jm = ws.div_Jm
    div_Jq = ws.div_Jq

    min_m = convert(T, Inf)
    min_T = convert(T, Inf)

    @inbounds for i in 1:n
        xim = y[i]
        th = y[n + i]
        if !(isfinite(xim) && isfinite(th) && log_min <= th <= log_max)
            return convert(T, NaN), zero(T), zero(T)
        end
        ri = R_vec[i]
        log_m = (th - gamma) * inv_gm1 + two * log(ri) - xim
        if !(isfinite(log_m) && log_min <= log_m <= log_max)
            return convert(T, NaN), zero(T), zero(T)
        end
        Ti = exp(th)
        mi = exp(log_m)
        if !(isfinite(Ti) && Ti > zero(T) && isfinite(mi) && mi > zero(T))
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

        inv_r2 = inv(ri * ri)
        n0_i = m_prev[i] * inv_r2
        ni = mi * inv_r2

        m_cur[i] = mi
        T_cur[i] = Ti
        st_cur[i] = sti
        n_cur[i] = ni

        if need_jac
            nb_i, _, dnb_dni = _logmean_with_partials_unchecked(n0_i, ni)
            n_bar[i] = nb_i
            dnbar_dxi[i] = dnb_dni * (-ni)
            dnbar_dth[i] = dnb_dni * (ni * inv_gm1)

            dm_dxi = -mi
            dm_dth = mi * inv_gm1
            dst_dxi = mi * (one(T) - si)
            dst_dth = sti * inv_gm1

            hmi, Tbi, dhm_dxi, dTb_xi = _dg_internal_energy_jvp_unchecked(
                m_prev[i], st_prev[i], mi, sti, dm_dxi, dst_dxi, V_vec[i], gamma)
            _, _, dhm_dth, dTb_th = _dg_internal_energy_jvp_unchecked(
                m_prev[i], st_prev[i], mi, sti, dm_dth, dst_dth, V_vec[i], gamma)
            if !(isfinite(hmi) && isfinite(Tbi) && Tbi > zero(T))
                return convert(T, NaN), zero(T), zero(T)
            end
            hm[i] = hmi
            Tb[i] = Tbi
            dTb_dxi[i] = dTb_xi
            dTb_dth[i] = dTb_th

            inv_Tb = inv(Tbi)
            inv_Tb2 = inv_Tb * inv_Tb
            a[i] = -hmi * inv_Tb
            b[i] = inv_Tb
            da_dxi[i] = -(dhm_dxi * Tbi - hmi * dTb_xi) * inv_Tb2
            da_dth[i] = -(dhm_dth * Tbi - hmi * dTb_th) * inv_Tb2
            db_dxi[i] = -dTb_xi * inv_Tb2
            db_dth[i] = -dTb_th * inv_Tb2
        else
            n_bar[i] = _logmean_unchecked(n0_i, ni)
            hmi, Tbi = _dg_internal_energy_unchecked(
                m_prev[i], st_prev[i], mi, sti, V_vec[i], gamma)
            if !(isfinite(hmi) && isfinite(Tbi) && Tbi > zero(T))
                return convert(T, NaN), zero(T), zero(T)
            end
            hm[i] = hmi
            Tb[i] = Tbi
            inv_Tb = inv(Tbi)
            a[i] = -hmi * inv_Tb
            b[i] = inv_Tb
        end
    end

    fill!(div_Jm, zero(T))
    fill!(div_Jq, zero(T))
    if need_jac
        fill!(J, zero(T))
    end

    @inbounds for i in 1:(n - 1), j in (i + 1):n

        w_e = -L[i, j]
        w_e > zero(T) || continue

        nb_i = n_bar[i]
        nb_j = n_bar[j]
        Tb_i = Tb[i]
        Tb_j = Tb[j]
        Xm = a[j] - a[i]
        Xq = b[j] - b[i]
        T_e = sqrt(Tb_i * Tb_j)
        T_e2 = Tb_i * Tb_j

        if need_jac
            n_e, dn_e_i, dn_e_j = _logmean_with_partials_unchecked(nb_i, nb_j)
            wD = w_e * D
            wK = w_e * kappa
            Lmm = wD * n_e
            if fickian
                Lmq = (Lmm * T_e) * inv_gm1
                Lqq = wK * T_e2 + (Lmq * T_e) * inv_gm1
            else
                Lmq = zero(T)
                Lqq = wK * T_e2
            end
            Jm = Lmm * Xm + Lmq * Xq
            Jq = Lmq * Xm + Lqq * Xq

            div_Jm[i] -= Jm
            div_Jm[j] += Jm
            div_Jq[i] -= Jq
            div_Jq[j] += Jq

            # Derivatives of (Jm, Jq) wrt the 4 variables (xi_i, th_i, xi_j, th_j)
            inv_2Tb_i = half / Tb_i
            inv_2Tb_j = half / Tb_j
            dTe_dTbi = T_e * inv_2Tb_i
            dTe_dTbj = T_e * inv_2Tb_j

            # Column indices: c1 = i, c2 = n + i, c3 = j, c4 = n + j
            for mode in 1:4
                if mode == 1
                    col = i
                    dne = dn_e_i * dnbar_dxi[i]
                    dTe = dTe_dTbi * dTb_dxi[i]
                    dTe2 = Tb_j * dTb_dxi[i]
                    dXm = -da_dxi[i]
                    dXq = -db_dxi[i]
                elseif mode == 2
                    col = n + i
                    dne = dn_e_i * dnbar_dth[i]
                    dTe = dTe_dTbi * dTb_dth[i]
                    dTe2 = Tb_j * dTb_dth[i]
                    dXm = -da_dth[i]
                    dXq = -db_dth[i]
                elseif mode == 3
                    col = j
                    dne = dn_e_j * dnbar_dxi[j]
                    dTe = dTe_dTbj * dTb_dxi[j]
                    dTe2 = Tb_i * dTb_dxi[j]
                    dXm = da_dxi[j]
                    dXq = db_dxi[j]
                else
                    col = n + j
                    dne = dn_e_j * dnbar_dth[j]
                    dTe = dTe_dTbj * dTb_dth[j]
                    dTe2 = Tb_i * dTb_dth[j]
                    dXm = da_dth[j]
                    dXq = db_dth[j]
                end

                dLmm = wD * dne
                if fickian
                    dLmq = (dLmm * T_e + Lmm * dTe) * inv_gm1
                    dLqq = wK * dTe2 + (dLmm * T_e2 + Lmm * dTe2) * (inv_gm1 * inv_gm1)
                else
                    dLmq = zero(T)
                    dLqq = wK * dTe2
                end
                dJm = dLmm * Xm + Lmm * dXm + dLmq * Xq + Lmq * dXq
                dJq = dLmq * Xm + Lmq * dXm + dLqq * Xq + Lqq * dXq

                dt_dJm = dt * dJm
                dt_dJq = dt * dJq
                # F_m[i] has -dt * (-Jm) = +dt * Jm; F_m[j] has -dt * (+Jm) = -dt * Jm
                J[i, col] += dt_dJm
                J[j, col] -= dt_dJm
                # F_s[i] has -dt * (a_i * (-Jm) + b_i * (-Jq)) = +dt * (a_i * Jm + b_i * Jq)
                J[n + i, col] += a[i] * dt_dJm + b[i] * dt_dJq
                J[n + j, col] -= a[j] * dt_dJm + b[j] * dt_dJq
            end
        else
            n_e = _logmean_unchecked(nb_i, nb_j)
            Lmm = w_e * D * n_e
            if fickian
                Lmq = (Lmm * T_e) * inv_gm1
                Lqq = w_e * kappa * T_e2 + (Lmq * T_e) * inv_gm1
            else
                Lmq = zero(T)
                Lqq = w_e * kappa * T_e2
            end
            Jm = Lmm * Xm + Lmq * Xq
            Jq = Lmq * Xm + Lqq * Xq
            div_Jm[i] -= Jm
            div_Jm[j] += Jm
            div_Jq[i] -= Jq
            div_Jq[j] += Jq
        end
    end

    sum_sq = zero(T)
    @inbounds for i in 1:n
        mui = mu_vec[i]
        mi = m_cur[i]
        sti = st_cur[i]
        Fm = mui * (mi - m_prev[i]) - dt * div_Jm[i]
        Fs = mui * (sti - st_prev[i]) - dt * (a[i] * div_Jm[i] + b[i] * div_Jq[i])
        (isfinite(Fm) && isfinite(Fs)) || return convert(T, NaN), zero(T), zero(T)
        F[i] = Fm
        F[n + i] = Fs
        sum_sq += Fm * Fm + Fs * Fs

        if need_jac
            si = y[i] + g_ratio
            # Time-derivative diagonal 2x2 block + chain rule through a_i, b_i multiplying div_Jm, div_Jq
            J[i, i] += mui * (-mi)
            J[i, n + i] += mui * (mi * inv_gm1)
            J[n + i, i] += mui * (mi * (one(T) - si)) -
                           dt * (da_dxi[i] * div_Jm[i] + db_dxi[i] * div_Jq[i])
            J[n + i, n + i] += mui * (sti * inv_gm1) -
                               dt * (da_dth[i] * div_Jm[i] + db_dth[i] * div_Jq[i])
        end
    end
    return sqrt(sum_sq), min_m, min_T
end

# Helper for ForwardDiff Jacobian testing (exposes residual and exact Jacobian directly)
function _dual_mh_residual_and_jacobian!(
        F::Vector{T},
        J::Matrix{T},
        y::Vector{T},
        m_prev::AbstractVector{T},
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
    log_max = log(floatmax(T)) * convert(T, 0.45)
    log_min = log(floatmin(T)) * convert(T, 0.9)
    return _dual_mh_eval!(
        F, J, y, m_prev, st_prev, R_vec, V_vec, mu_vec, L,
        dt, D, kappa, gamma, cross_coupling, ws, log_min, log_max)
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
``\bar{T}_{IJ} = \sqrt{\bar{T}_I \bar{T}_J}`` (Proposition 7.4 item 3).

Because the inverse Legendre map
``T_I = e^{\theta_I}``,
``m_I = \exp\bigl((\theta_I - \gamma)/(\gamma - 1) + 2\ln R_I - \xi_{m,I}\bigr)``
maps ``\mathbb{R}^2`` bijectively onto ``(0, \infty)^2``, every Newton iterate satisfies
``m_I > 0`` and ``T_I > 0`` globally. Conserves total mass ``M_h = \sum_I \mu_I m_I`` and
internal energy ``U_h = \sum_I \frac{\mu_I m_I}{\gamma - 1} T_I`` to solver tolerance and
satisfies ``\Delta S_h \ge 0`` for both `cross_coupling = :fickian` (guaranteed PSD even
when ``\kappa < D n / (\gamma - 1)^2``) and `:diagonal`.

Throws `ArgumentError` for non-positive or non-finite initial `m_prev` or `T_prev` (never
clamped) or invalid parameters. On non-convergence, returns
`(; converged = false, status, iterations, residual_norm, min_m_iterate, min_T_iterate)`
without mutating caller arrays. Pass a preallocated [`DualMassHeatWorkspace`](@ref) for
0-byte warm calls.
"""
function dual_mass_heat_step!(
        m_next::AbstractVector{T},
        T_next::AbstractVector{T},
        m_prev::AbstractVector{T},
        T_prev::AbstractVector{T},
        L::AbstractMatrix{T},
        dt::Real;
        D::Real = one(T),
        kappa::Real = one(T),
        mu::Union{Nothing, AbstractVector{T}} = nothing,
        R::Union{Nothing, AbstractVector{T}} = nothing,
        gamma::Real = convert(T, 5) / convert(T, 3),
        cross_coupling::Symbol = :fickian,
        abstol::Real = T === Float64 ? convert(T, 1e-12) : convert(T, 1.0f-5),
        reltol::Real = zero(T),
        maxiter::Integer = 200,
        backtrack::Bool = true,
        workspace::Union{Nothing, DualMassHeatWorkspace{T}} = nothing
) where {T <: AbstractFloat}
    fn = "dual_mass_heat_step!"
    Base.has_offset_axes(m_prev) &&
        throw(ArgumentError("$fn: m_prev must use 1-based indexing"))
    n = length(m_prev)
    n >= 1 || throw(ArgumentError("$fn: m_prev must be non-empty"))
    _pos_check_vec(fn, "m_next", m_next, n, T)
    _pos_check_vec(fn, "T_prev", T_prev, n, T)
    _pos_check_vec(fn, "T_next", T_next, n, T)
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
        workspace.n == n || throw(DimensionMismatch(
            "$fn: workspace has length $(workspace.n), expected $n"))
        workspace
    end

    min_m_all = minimum(m_prev)
    min_T_all = minimum(T_prev)
    if (iszero(D_T) && iszero(kappa_T)) || iszero(L_max)
        copyto!(m_next, m_prev)
        copyto!(T_next, T_prev)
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
    exp_2m2g = convert(T, 2) - convert(T, 2) * gamma_T
    mu_buf = ws.mu_buf
    R_buf = ws.R_buf
    V_buf = ws.V_buf
    st_prev = ws.st_prev
    two = convert(T, 2)

    @inbounds for i in 1:n
        mu_buf[i] = mu === nothing ? one(T) : mu[i]
        ri = R === nothing ? one(T) : R[i]
        R_buf[i] = ri
        vi = (ri^exp_2m2g) * inv_gm1
        if !(isfinite(vi) && vi > zero(T))
            throw(ArgumentError("$fn: geometric potential V_i overflows or underflows $T"))
        end
        V_buf[i] = vi
        si = log(T_prev[i]) * inv_gm1 - log(m_prev[i]) + two * log(ri)
        st_prev[i] = m_prev[i] * si
    end

    y = ws.y
    y_trial = ws.y_trial
    res = ws.res
    res_trial = ws.res_trial
    step = ws.step
    J = ws.J
    _dual_primal_to_vars!(y, m_prev, T_prev, R_buf, gamma_T)

    log_max = log(floatmax(T)) * convert(T, 0.45)
    log_min = log(floatmin(T)) * convert(T, 0.9)
    half = inv(two)
    lam_min = ldexp(one(T), -30)

    rn, mm0, mT0 = _dual_mh_eval!(
        res, J, y, m_prev, st_prev, R_buf, V_buf, mu_buf, L,
        dt_T, D_T, kappa_T, gamma_T, cross_coupling, ws, log_min, log_max)
    if !isfinite(rn)
        return (;
            converged = false,
            status = GeometricSolvers.NONFINITE,
            iterations = 0,
            residual_norm = convert(T, NaN),
            min_m_iterate = min_m_all,
            min_T_iterate = min_T_all
        )
    end
    min_m_all = min(min_m_all, mm0)
    min_T_all = min(min_T_all, mT0)

    scale = one(T) + dt_T * (D_T + kappa_T) * max(one(T), L_max)
    tol = abstol_T * scale + reltol_T * rn
    if rn <= tol
        copyto!(m_next, ws.m_cur)
        copyto!(T_next, ws.T_cur)
        return (;
            converged = true,
            status = GeometricSolvers.SUCCESS,
            iterations = 0,
            residual_norm = rn,
            min_m_iterate = min_m_all,
            min_T_iterate = min_T_all
        )
    end

    n2 = 2 * n
    for it in 1:maxit
        copyto!(step, res)
        ok_lu = _pos_solve_lu!(J, step)
        if !ok_lu || !all(isfinite, step)
            return (;
                converged = false,
                status = GeometricSolvers.SINGULAR,
                iterations = it,
                residual_norm = rn,
                min_m_iterate = min_m_all,
                min_T_iterate = min_T_all
            )
        end

        if backtrack
            lam = one(T)
            accepted = false
            rn_trial = convert(T, NaN)
            while lam >= lam_min
                @inbounds for k in 1:n2
                    y_trial[k] = y[k] - lam * step[k]
                end
                rn_trial, _, _ = _dual_mh_eval!(
                    res_trial, nothing, y_trial, m_prev, st_prev, R_buf, V_buf, mu_buf, L,
                    dt_T, D_T, kappa_T, gamma_T, cross_coupling, ws, log_min, log_max)
                if isfinite(rn_trial) && (rn_trial < rn || rn_trial <= tol)
                    accepted = true
                    break
                end
                lam *= half
            end
            if !accepted
                return (;
                    converged = false,
                    status = GeometricSolvers.LINESEARCH_FAILED,
                    iterations = it,
                    residual_norm = rn,
                    min_m_iterate = min_m_all,
                    min_T_iterate = min_T_all
                )
            end
            copyto!(y, y_trial)
        else
            @inbounds for k in 1:n2
                y[k] -= step[k]
            end
        end

        rn, mm_it, mT_it = _dual_mh_eval!(
            res, J, y, m_prev, st_prev, R_buf, V_buf, mu_buf, L,
            dt_T, D_T, kappa_T, gamma_T, cross_coupling, ws, log_min, log_max)
        if !isfinite(rn)
            return (;
                converged = false,
                status = GeometricSolvers.NONFINITE,
                iterations = it,
                residual_norm = convert(T, NaN),
                min_m_iterate = min_m_all,
                min_T_iterate = min_T_all
            )
        end
        min_m_all = min(min_m_all, mm_it)
        min_T_all = min(min_T_all, mT_it)

        if rn <= tol
            copyto!(m_next, ws.m_cur)
            copyto!(T_next, ws.T_cur)
            return (;
                converged = true,
                status = GeometricSolvers.SUCCESS,
                iterations = it,
                residual_norm = rn,
                min_m_iterate = min_m_all,
                min_T_iterate = min_T_all
            )
        end
    end

    return (;
        converged = false,
        status = GeometricSolvers.MAXITERS,
        iterations = maxit,
        residual_norm = rn,
        min_m_iterate = min_m_all,
        min_T_iterate = min_T_all
    )
end
