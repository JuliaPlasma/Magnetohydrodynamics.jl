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
    iszero(L_max) && return zero(T)
    tol = (convert(T, 64) * eps(T)) * L_max
    row_tol = (convert(T, 64) * eps(T) * convert(T, n)) * L_max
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
        if abs(row_sum) > row_tol
            throw(ArgumentError(
                "$fn: L must have zero row sums (conservative graph Laplacian), got row $i sum $row_sum"))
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
        dTbar_dT::Vector{T},
        xi::Vector{T},
        T_prev::AbstractVector{T},
        c_hat::Vector{T},
        L::AbstractMatrix{T},
        alpha_L::T,
        k_T::Int,
        k_L::Int,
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
        Ti_phys = ldexp(Ti, k_T)
        if !(isfinite(Ti) && Ti > zero(T) && isfinite(Ti_phys) && Ti_phys > zero(T))
            return convert(T, NaN)
        end
        Tpi = ldexp(T_prev[i], -k_T)
        T_cur[i] = Ti
        if need_deriv
            tb, _, db = _logmean_with_partials_unchecked(Tpi, Ti)
            T_bar[i] = tb
            dTbar_dT[i] = db
        else
            T_bar[i] = _logmean_unchecked(Tpi, Ti)
        end
    end
    @inbounds for i in 1:n
        lt = zero(T)
        for j in 1:n
            lt += ldexp(L[i, j], -k_L) * T_bar[j]
        end
        Tpi = ldexp(T_prev[i], -k_T)
        ri = c_hat[i] * (T_cur[i] - Tpi) + alpha_L * lt
        isfinite(ri) || return convert(T, NaN)
        res[i] = ri
    end
    return convert(T, LinearAlgebra.norm(res))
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
        workspace::LogMeanHeatWorkspace{T}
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
    c = ws.c
    xi = ws.xi
    T_min = T_prev[1]
    T_max = T_prev[1]
    c_max = zero(T)
    @inbounds for i in 1:n
        mu_i = mu === nothing ? one(T) : mu[i]
        ci = mu_i * m[i] * inv_gm1
        if !(isfinite(ci) && ci > zero(T))
            throw(ArgumentError("$fn: cell heat capacity overflows or underflows $T"))
        end
        c[i] = ci
        if ci > c_max
            c_max = ci
        end
        Ti = T_prev[i]
        if Ti < T_min
            T_min = Ti
        end
        if Ti > T_max
            T_max = Ti
        end
    end

    # Exact power-of-two scaling of T_prev, L, and the equation prevents overflow/underflow
    # and ensures scale-invariant Newton convergence across extreme T, m, and kappa ranges.
    e_min = exponent(T_min)
    e_max = exponent(T_max)
    k_T = _pos_scale_exp(e_min, e_max, T)
    @inbounds for i in 1:n
        Tpi = ldexp(T_prev[i], -k_T)
        if !(isfinite(Tpi) && Tpi > zero(T))
            return (;
                converged = false,
                status = GeometricSolvers.NONFINITE,
                iterations = 0,
                residual_norm = convert(T, NaN)
            )
        end
        xi_i = log(Tpi)
        Ti_rt = exp(xi_i)
        if !(isfinite(Ti_rt) && isfinite(ldexp(Ti_rt, k_T)))
            xi_i = prevfloat(xi_i)
        end
        xi[i] = xi_i
    end

    k_L = exponent(L_max)
    k_dt = exponent(dt_T)
    k_kap = exponent(kappa_T)
    m_dtkL = ldexp(dt_T, -k_dt) * ldexp(kappa_T, -k_kap) * ldexp(L_max, -k_L)
    e_dtkL = k_dt + k_kap + k_L + exponent(m_dtkL)
    k_s = max(exponent(c_max), e_dtkL)
    @inbounds for i in 1:n
        c[i] = ldexp(c[i], -k_s)
    end
    alpha_L = ldexp(dt_T, -k_dt) * ldexp(kappa_T, -k_kap) *
              ldexp(one(T), k_dt + k_kap + k_L - k_s)

    lmin = log(nextfloat(zero(T)))
    lmax = log(floatmax(T))
    ln2 = log(convert(T, 2))
    lpad = convert(T, 64) * eps(T) * abs(lmin)
    log_scale = convert(T, k_T) * ln2
    log_max = min(lmax, lmax - log_scale) + lpad
    log_min = max(lmin, lmin - log_scale) - lpad
    half = inv(convert(T, 2))
    cap_log = convert(T, 16)

    res = ws.res
    res_trial = ws.res_trial
    xi_trial = ws.xi_trial
    T_cur = ws.T_cur
    T_bar = ws.T_bar
    dTbar_dT = ws.dTbar_dxi
    step = ws.step
    J = ws.J

    rn = _eval_logmean_heat_residual!(
        res, T_cur, T_bar, dTbar_dT, xi, T_prev, c, L, alpha_L,
        k_T, k_L, log_min, log_max; need_deriv = true)
    if !isfinite(rn)
        return (;
            converged = false,
            status = GeometricSolvers.NONFINITE,
            iterations = 0,
            residual_norm = convert(T, NaN)
        )
    end

    T_hat_max = ldexp(T_max, -k_T)
    th_span = max(one(T), abs(log(T_hat_max)))
    c_frac = min(one(T), ldexp(c_max, -k_s))
    roundoff_floor = convert(T, 64) * eps(T) * sqrt(convert(T, n)) * th_span * T_hat_max
    tol = max(abstol_T * c_frac * T_hat_max + reltol_T * rn, roundoff_floor)

    if rn <= tol
        @inbounds for i in 1:n
            Ti_out = ldexp(T_cur[i], k_T)
            if !(isfinite(Ti_out) && Ti_out > zero(T))
                return (;
                    converged = false,
                    status = GeometricSolvers.NONFINITE,
                    iterations = 0,
                    residual_norm = convert(T, NaN)
                )
            end
            T_cur[i] = Ti_out
        end
        copyto!(T_next, T_cur)
        return (;
            converged = true,
            status = GeometricSolvers.SUCCESS,
            iterations = 0,
            residual_norm = rn
        )
    end

    for it in 1:maxit
        # Assemble scaled T-space Jacobian J_T[i, j] = delta_ij * c_hat_i + alpha_L * L_hat_ij * dTbar_dT_j
        # so wide dynamic-range T profiles never create a 2^1074 column-scaling spread in LU.
        @inbounds for j in 1:n
            dj = dTbar_dT[j]
            for i in 1:n
                J[i, j] = alpha_L * ldexp(L[i, j], -k_L) * dj
            end
            J[j, j] += c[j]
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
            # Cap initial lam so cooling log-steps never exceed 16 (preventing exp(-1e24) underflow)
            lam = one(T)
            @inbounds for i in 1:n
                dTi = step[i]
                if dTi > zero(T)
                    Ti = T_cur[i]
                    e_diff = exponent(dTi) - exponent(Ti)
                    if e_diff > 4
                        m_ratio = ldexp(dTi, -exponent(dTi)) / ldexp(Ti, -exponent(Ti))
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
                @inbounds for i in 1:n
                    dTi = step[i]
                    if dTi < zero(T)
                        # Heating step: T_cur - lam * dT > T_cur > 0 stays strictly positive
                        Tt = T_cur[i] - lam * dTi
                        if !(isfinite(Tt) && Tt > zero(T))
                            ok_trial = false
                            break
                        end
                        xi_trial[i] = log(Tt)
                    elseif iszero(dTi)
                        xi_trial[i] = xi[i]
                    else
                        # Cooling step: positivity-preserving exponential map T * exp(-lam * dT / T)
                        Ti = T_cur[i]
                        e_d = exponent(dTi) - exponent(Ti)
                        step_log = if e_d > 4
                            m_r = ldexp(dTi, -exponent(dTi)) / ldexp(Ti, -exponent(Ti))
                            ldexp(lam * m_r, e_d)
                        else
                            lam * (dTi / Ti)
                        end
                        xi_trial[i] = xi[i] - step_log
                    end
                end
                if ok_trial
                    rn_trial = _eval_logmean_heat_residual!(
                        res_trial, T_cur, T_bar, dTbar_dT, xi_trial, T_prev, c, L,
                        alpha_L, k_T, k_L, log_min, log_max; need_deriv = false)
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
                    iterations = it,
                    residual_norm = rn
                )
            end
            copyto!(xi, xi_trial)
        else
            @inbounds for i in 1:n
                xi[i] -= step[i] / T_cur[i]
            end
        end

        rn = _eval_logmean_heat_residual!(
            res, T_cur, T_bar, dTbar_dT, xi, T_prev, c, L, alpha_L,
            k_T, k_L, log_min, log_max; need_deriv = true)
        if !isfinite(rn)
            return (;
                converged = false,
                status = GeometricSolvers.NONFINITE,
                iterations = it,
                residual_norm = convert(T, NaN)
            )
        end
        if rn <= tol
            @inbounds for i in 1:n
                Ti_out = ldexp(T_cur[i], k_T)
                if !(isfinite(Ti_out) && Ti_out > zero(T))
                    return (;
                        converged = false,
                        status = GeometricSolvers.NONFINITE,
                        iterations = it,
                        residual_norm = convert(T, NaN)
                    )
                end
                T_cur[i] = Ti_out
            end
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
        log_max_m::T;
        k_m::Int = 0,
        k_T::Int = 0,
        k_L::Int = 0,
        scale_m::T = one(T),
        scale_u::T = one(T),
        replace_last_m::Bool = false,
        replace_last_u::Bool = false,
        store_scale_m::T = one(T),
        store_scale_u::T = one(T)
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
    div_Jm = ws.div_Jm
    div_Jq = ws.div_Jq

    min_m = convert(T, Inf)
    min_T = convert(T, Inf)
    ln2 = log(two)
    e_dg_thr = (exponent(floatmax(T)) * 5) ÷ 8
    k_dg_band = (exponent(floatmax(T)) * 3) ÷ 4

    @inbounds for i in 1:n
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

        mp_i = ldexp(m_prev[i], -k_m)
        Tp_i = ldexp(T_prev[i], -k_T)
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

    fill!(div_Jm, zero(T))
    fill!(div_Jq, zero(T))
    if need_jac
        fill!(J, zero(T))
    end

    # Cancel T_e^2 * Xq = Tb_i - Tb_j and T_e * Xq = sqrt(Tb_i/Tb_j) - sqrt(Tb_j/Tb_i) algebraically
    # so wide-range temperatures never square T_e > sqrt(floatmax(T)) or invert subnormal Tb.
    # Use division by power-of-two scale_u/scale_m rather than multiplying by inv(scale_u)
    # so even scale_u = 2^1023 (whose reciprocal is subnormal) stays exact and overflow-free.
    @inbounds for i in 1:(n - 1), j in (i + 1):n

        w_e = -ldexp(L[i, j], -k_L)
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

    e_su = exponent(scale_u)
    inv_gm1_msu = inv_gm1 / ldexp(scale_u, -e_su)
    @inbounds for i in 1:n
        mui = mu_buf[i]
        mi = m_cur[i]
        Ti = T_cur[i]
        mp_i = ldexp(m_prev[i], -k_m)
        Tp_i = ldexp(T_prev[i], -k_T)
        k1_u = (e_su + exponent(mi) - exponent(Ti)) ÷ 2
        ui_su = (ldexp(mi, -k1_u) * ldexp(Ti, -(e_su - k1_u))) * inv_gm1_msu
        k1_up = (e_su + exponent(mp_i) - exponent(Tp_i)) ÷ 2
        up_su = (ldexp(mp_i, -k1_up) * ldexp(Tp_i, -(e_su - k1_up))) * inv_gm1_msu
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
    end

    # When flux scale overwhelms storage scale (m_frac or u_frac << sqrt(eps)), the flux rows
    # sum to zero to machine precision, making J numerically singular on the constant mode.
    # Replace row n (or 2n) with the exact invertible row-sum conservation law so J stays O(1).
    if replace_last_m
        sum_dm = zero(T)
        @inbounds for i in 1:n
            mui = mu_buf[i]
            mp_i = ldexp(m_prev[i], -k_m)
            sum_dm += mui * (m_cur[i] - mp_i)
        end
        F[n] = sum_dm / store_scale_m
        isfinite(F[n]) || return convert(T, NaN), zero(T), zero(T)
        if need_jac
            @inbounds for i in 1:n
                mui = mu_buf[i]
                mi = m_cur[i]
                J[n, i] = (mui * (-mi)) / store_scale_m
                J[n, n + i] = (mui * (mi * inv_gm1)) / store_scale_m
            end
        end
    end
    if replace_last_u
        sum_du = zero(T)
        @inbounds for i in 1:n
            mui = mu_buf[i]
            mp_i = ldexp(m_prev[i], -k_m)
            Tp_i = ldexp(T_prev[i], -k_T)
            ui = (m_cur[i] * T_cur[i]) * inv_gm1
            up_i = (mp_i * Tp_i) * inv_gm1
            sum_du += mui * (ui - up_i)
        end
        F[2 * n] = sum_du / store_scale_u
        isfinite(F[2 * n]) || return convert(T, NaN), zero(T), zero(T)
        if need_jac
            @inbounds for i in 1:n
                mui = mu_buf[i]
                ui = (m_cur[i] * T_cur[i]) * inv_gm1
                J[2 * n, i] = (mui * (-ui)) / store_scale_u
                J[2 * n, n + i] = (mui * (g_ratio * ui)) / store_scale_u
            end
        end
    end

    return convert(T, LinearAlgebra.norm(F)), min_m, min_T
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
    return _dual_mh_eval!(
        F, J, y, m_prev, T_prev, st_prev, R_vec, V_vec, mu_vec, L,
        dt * D, dt * kappa, gamma, cross_coupling, ws,
        lmin - lpad, lmax + lpad, lmin - lpad, lmax + lpad)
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
        workspace::DualMassHeatWorkspace{T}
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
    two = convert(T, 2)

    m_min = m_prev[1]
    m_max = m_prev[1]
    T_min = T_prev[1]
    T_max = T_prev[1]
    mu_max = mu === nothing ? one(T) : mu[1]
    R_min = R === nothing ? one(T) : R[1]
    R_max = R_min
    @inbounds for i in 1:n
        mi = m_prev[i]
        Ti = T_prev[i]
        mui = mu === nothing ? one(T) : mu[i]
        ri = R === nothing ? one(T) : R[i]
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
    end

    # Exact power-of-two unit normalization (m, T, R, mu, L) keeps dimensionless variables O(1)
    # and eliminates the arbitrary entropy constant shift from coordinate-increment corners.
    em_min = exponent(m_min)
    em_max = exponent(m_max)
    k_m = _pos_scale_exp(em_min, em_max, T)
    eT_min = exponent(T_min)
    eT_max = exponent(T_max)
    k_T = _pos_scale_exp(eT_min, eT_max, T)
    eR_min = exponent(R_min)
    eR_max = exponent(R_max)
    k_R = _pos_scale_exp(eR_min, eR_max, T)
    k_mu = exponent(mu_max)
    k_L = exponent(L_max)

    y = ws.y
    y_trial = ws.y_trial
    res = ws.res
    res_trial = ws.res_trial
    step = ws.step
    J = ws.J

    mu_hat_max = zero(T)
    m_hat_max = zero(T)
    T_hat_max = zero(T)
    u_hat_max = zero(T)
    n_hat_max = zero(T)

    @inbounds for i in 1:n
        mui_h = ldexp(mu === nothing ? one(T) : mu[i], -k_mu)
        ri_h = ldexp(R === nothing ? one(T) : R[i], -k_R)
        mi_h = ldexp(m_prev[i], -k_m)
        Ti_h = ldexp(T_prev[i], -k_T)
        if !(isfinite(mui_h) && mui_h > zero(T) && isfinite(ri_h) && ri_h > zero(T) &&
             isfinite(mi_h) && mi_h > zero(T) && isfinite(Ti_h) && Ti_h > zero(T))
            return (;
                converged = false,
                status = GeometricSolvers.NONFINITE,
                iterations = 0,
                residual_norm = convert(T, NaN),
                min_m_iterate = min_m_all,
                min_T_iterate = min_T_all
            )
        end
        mu_buf[i] = mui_h
        R_buf[i] = ri_h
        vi = (ri_h^exp_2m2g) * inv_gm1
        if !(isfinite(vi) && vi > zero(T))
            throw(ArgumentError("$fn: geometric potential V_i overflows or underflows $T"))
        end
        V_buf[i] = vi
        xim, th, si = _dual_init_y_cell(
            mi_h, Ti_h, ri_h, k_m, k_T, gamma_T, inv_gm1, g_ratio)
        st_prev[i] = mi_h * si
        y[i] = xim
        y[n + i] = th

        if mui_h > mu_hat_max
            mu_hat_max = mui_h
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
        ni_h = (mi_h / ri_h) / ri_h
        if ni_h > n_hat_max
            n_hat_max = ni_h
        end
    end

    # Dimensionless transport numbers: alpha_D = dt*D*2^(k_L - k_mu - 2*k_R),
    # alpha_kappa = dt*kappa*2^(k_L - k_mu - k_m)
    k_dt = exponent(dt_T)
    m_dt = ldexp(dt_T, -k_dt)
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
            iterations = 0,
            residual_norm = convert(T, NaN),
            min_m_iterate = min_m_all,
            min_T_iterate = min_T_all
        )
    end

    # Wide-range Backward-Euler heat predictor (M-matrix, unconditionally positive) into ws.J[1:n, 1:n]
    # so Newton starts inside the quadratic basin whenever T_min < eps(T) * T_max.
    if eT_max - eT_min >= -exponent(eps(T)) && alpha_kappa > zero(T)
        c_loc_max = zero(T)
        @inbounds for i in 1:n
            ci = mu_buf[i] * ldexp(m_prev[i], -k_m) * inv_gm1
            ws.m_cur[i] = ci
            if ci > c_loc_max
                c_loc_max = ci
            end
        end
        if isfinite(c_loc_max) && c_loc_max > zero(T)
            k_eq = max(exponent(c_loc_max), exponent(alpha_kappa))
            ak_s = ldexp(alpha_kappa, -k_eq)
            @inbounds for i in 1:n
                ci_s = ldexp(ws.m_cur[i], -k_eq)
                ws.T_cur[i] = ci_s * ldexp(T_prev[i], -k_T)
                for j in 1:n
                    J[i, j] = ak_s * ldexp(L[i, j], -k_L)
                end
                J[i, i] += ci_s
            end
            if _pos_solve_lu_n!(J, ws.T_cur, n)
                all_pos = true
                @inbounds for i in 1:n
                    ti = ws.T_cur[i]
                    ti_p = ldexp(ti, k_T)
                    if !(isfinite(ti) && ti > zero(T) && isfinite(ti_p) && ti_p > zero(T))
                        all_pos = false
                        break
                    end
                end
                if all_pos
                    @inbounds for i in 1:n
                        mi_h = ldexp(m_prev[i], -k_m)
                        ri_h = R_buf[i]
                        xim, th, _ = _dual_init_y_cell(
                            mi_h, ws.T_cur[i], ri_h, k_m, k_T, gamma_T, inv_gm1, g_ratio)
                        y[i] = xim
                        y[n + i] = th
                    end
                end
            end
        end
    end

    m_term = mu_hat_max * m_hat_max
    Jm_term = alpha_D * n_hat_max
    sm_raw = max(m_term, isfinite(Jm_term) ? Jm_term : m_term)
    scale_m = (isfinite(sm_raw) && sm_raw > zero(T)) ? ldexp(one(T), exponent(sm_raw)) :
              one(T)

    # Include T_hat_max in Ju_term for scale_u via exponent arithmetic so L_eff * (Tb_i - Tb_j) stays O(1)
    Ju_coeff = alpha_kappa + (isfinite(Jm_term) ? Jm_term * (inv_gm1 * inv_gm1) : zero(T))
    e_u_store = (isfinite(u_hat_max) && u_hat_max > zero(T)) ? exponent(u_hat_max) :
                typemin(Int)
    e_Ju = (isfinite(Ju_coeff) && Ju_coeff > zero(T) && isfinite(T_hat_max) &&
            T_hat_max > zero(T)) ? (exponent(Ju_coeff) + exponent(T_hat_max)) : typemin(Int)
    k_su_raw = max(e_u_store, e_Ju)
    scale_u = if k_su_raw == typemin(Int)
        one(T)
    else
        ldexp(one(T), clamp(k_su_raw, exponent(floatmin(T)), exponent(floatmax(T))))
    end

    lmin = log(nextfloat(zero(T)))
    lmax = log(floatmax(T))
    ln2 = log(two)
    lpad = convert(T, 64) * eps(T) * abs(lmin)
    log_max_T = min(lmax, lmax - convert(T, k_T) * ln2) + lpad
    log_min_T = max(lmin, lmin - convert(T, k_T) * ln2) - lpad
    log_max_m = min(lmax, lmax - convert(T, k_m) * ln2) + lpad
    log_min_m = max(lmin, lmin - convert(T, k_m) * ln2) - lpad
    half = inv(two)
    cap_log = convert(T, 16)

    m_frac = isfinite(m_term) ? min(one(T), m_term / scale_m) : one(T)
    u_frac = isfinite(u_hat_max) ? min(one(T), u_hat_max / scale_u) : one(T)
    replace_last_m = n >= 2 && m_frac < sqrt(eps(T)) && isfinite(m_term) && m_term > zero(T)
    replace_last_u = n >= 2 && u_frac < sqrt(eps(T)) && isfinite(u_hat_max) &&
                     u_hat_max > zero(T)
    store_scale_m = replace_last_m ? ldexp(one(T), exponent(m_term)) : one(T)
    store_scale_u = replace_last_u ? ldexp(one(T), exponent(u_hat_max)) : one(T)

    rn, mm0, mT0 = _dual_mh_eval!(
        res, J, y, m_prev, T_prev, st_prev, R_buf, V_buf, mu_buf, L,
        alpha_D, alpha_kappa, gamma_T, cross_coupling, ws,
        log_min_T, log_max_T, log_min_m, log_max_m;
        k_m = k_m, k_T = k_T, k_L = k_L, scale_m = scale_m, scale_u = scale_u,
        replace_last_m = replace_last_m, replace_last_u = replace_last_u,
        store_scale_m = store_scale_m, store_scale_u = store_scale_u)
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

    # In the stiff diffusion limit (m_frac or u_frac << sqrt(eps)), also check the exact
    # conserved uniform equilibrium (n_eq, T_eq) as an initial guess and take it if strictly better.
    if replace_last_m || replace_last_u
        sum_mu_r2 = zero(T)
        sum_m = zero(T)
        sum_mT = zero(T)
        @inbounds for i in 1:n
            mui = mu_buf[i]
            ri = R_buf[i]
            mi_h = ldexp(m_prev[i], -k_m)
            Ti_h = ldexp(T_prev[i], -k_T)
            sum_mu_r2 += mui * (ri * ri)
            sum_m += mui * mi_h
            sum_mT += mui * mi_h * Ti_h
        end
        if isfinite(sum_mu_r2) && sum_mu_r2 > zero(T) && isfinite(sum_m) &&
           sum_m > zero(T) &&
           isfinite(sum_mT) && sum_mT > zero(T)
            n_eq = sum_m / sum_mu_r2
            T_eq = sum_mT / sum_m
            if isfinite(n_eq) && n_eq > zero(T) && isfinite(T_eq) && T_eq > zero(T)
                th_eq = log(T_eq)
                ok_eq = isfinite(th_eq)
                if ok_eq
                    @inbounds for i in 1:n
                        ri = R_buf[i]
                        mi_eq = replace_last_m ? (n_eq * ri * ri) : ldexp(m_prev[i], -k_m)
                        if !(isfinite(mi_eq) && mi_eq > zero(T))
                            ok_eq = false
                            break
                        end
                        si_eq = th_eq * inv_gm1 - log(mi_eq) + two * log(ri)
                        y_trial[i] = si_eq - g_ratio
                        y_trial[n + i] = th_eq
                    end
                end
                if ok_eq
                    rn_eq, _, _ = _dual_mh_eval!(
                        res_trial, nothing, y_trial, m_prev, T_prev, st_prev,
                        R_buf, V_buf, mu_buf, L,
                        alpha_D, alpha_kappa, gamma_T, cross_coupling, ws,
                        log_min_T, log_max_T, log_min_m, log_max_m;
                        k_m = k_m, k_T = k_T, k_L = k_L, scale_m = scale_m, scale_u = scale_u,
                        replace_last_m = replace_last_m, replace_last_u = replace_last_u,
                        store_scale_m = store_scale_m, store_scale_u = store_scale_u)
                    if isfinite(rn_eq) && rn_eq < rn
                        copyto!(y, y_trial)
                        rn, mm0, mT0 = _dual_mh_eval!(
                            res, J, y, m_prev, T_prev, st_prev, R_buf, V_buf, mu_buf, L,
                            alpha_D, alpha_kappa, gamma_T, cross_coupling, ws,
                            log_min_T, log_max_T, log_min_m, log_max_m;
                            k_m = k_m, k_T = k_T, k_L = k_L, scale_m = scale_m, scale_u = scale_u,
                            replace_last_m = replace_last_m, replace_last_u = replace_last_u,
                            store_scale_m = store_scale_m, store_scale_u = store_scale_u)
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
    # Flux-dominated stiff regimes (u_frac << 1) accumulate edge products with ~4x larger
    # rounding amplitude; wide-range log(T_hat_max) adds an O(|log(T_hat_max)| * eps) ULP floor.
    flux_factor = one(T) + convert(T, 3) * (one(T) - u_frac)
    th_span = max(one(T), abs(log(T_hat_max)))
    roundoff_floor = convert(T, 32) * eps(T) * sqrt(convert(T, n)) * flux_factor * th_span
    tol = max(abstol_T * c_frac + reltol_T * rn, roundoff_floor)
    if rn <= tol
        @inbounds for i in 1:n
            mi_out = ldexp(ws.m_cur[i], k_m)
            Ti_out = ldexp(ws.T_cur[i], k_T)
            if !(isfinite(mi_out) && mi_out > zero(T) && isfinite(Ti_out) &&
                 Ti_out > zero(T))
                return (;
                    converged = false,
                    status = GeometricSolvers.NONFINITE,
                    iterations = 0,
                    residual_norm = convert(T, NaN),
                    min_m_iterate = min_m_all,
                    min_T_iterate = min_T_all
                )
            end
            ws.m_cur[i] = mi_out
            ws.T_cur[i] = Ti_out
        end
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
            max_dy = zero(T)
            @inbounds for i in 1:n
                dxi = step[i]
                dth = step[n + i]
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
                    res_trial, nothing, y_trial, m_prev, T_prev, st_prev, R_buf, V_buf, mu_buf, L,
                    alpha_D, alpha_kappa, gamma_T, cross_coupling, ws,
                    log_min_T, log_max_T, log_min_m, log_max_m;
                    k_m = k_m, k_T = k_T, k_L = k_L, scale_m = scale_m, scale_u = scale_u,
                    replace_last_m = replace_last_m, replace_last_u = replace_last_u,
                    store_scale_m = store_scale_m, store_scale_u = store_scale_u)
                if isfinite(rn_trial) && (rn_trial < rn || rn_trial <= tol)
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
            res, J, y, m_prev, T_prev, st_prev, R_buf, V_buf, mu_buf, L,
            alpha_D, alpha_kappa, gamma_T, cross_coupling, ws,
            log_min_T, log_max_T, log_min_m, log_max_m;
            k_m = k_m, k_T = k_T, k_L = k_L, scale_m = scale_m, scale_u = scale_u,
            replace_last_m = replace_last_m, replace_last_u = replace_last_u,
            store_scale_m = store_scale_m, store_scale_u = store_scale_u)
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
        mm_phys = ldexp(mm_it, k_m)
        mT_phys = ldexp(mT_it, k_T)
        if !(isfinite(mm_phys) && mm_phys > zero(T) && isfinite(mT_phys) &&
             mT_phys > zero(T))
            return (;
                converged = false,
                status = GeometricSolvers.NONFINITE,
                iterations = it,
                residual_norm = convert(T, NaN),
                min_m_iterate = min_m_all,
                min_T_iterate = min_T_all
            )
        end
        min_m_all = min(min_m_all, mm_phys)
        min_T_all = min(min_T_all, mT_phys)

        if rn <= tol
            @inbounds for i in 1:n
                mi_out = ldexp(ws.m_cur[i], k_m)
                Ti_out = ldexp(ws.T_cur[i], k_T)
                if !(isfinite(mi_out) && mi_out > zero(T) && isfinite(Ti_out) &&
                     Ti_out > zero(T))
                    return (;
                        converged = false,
                        status = GeometricSolvers.NONFINITE,
                        iterations = it,
                        residual_norm = convert(T, NaN),
                        min_m_iterate = min_m_all,
                        min_T_iterate = min_T_all
                    )
                end
                ws.m_cur[i] = mi_out
                ws.T_cur[i] = Ti_out
            end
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
