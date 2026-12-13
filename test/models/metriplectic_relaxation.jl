using ForwardDiff
using GeometricBase
using GeometricSolvers
using LinearAlgebra
using Magnetohydrodynamics
using Random
using SimpleSplines
using Test

# Dynamic-dispatch barrier preventing callers from union-splitting dead branches
# (e.g., RawBracket or unused dissipation variants) returned by cold constructors.
@noinline function _barrier(@nospecialize(x))
    return Ref{Any}(x)[]
end

@noinline function _make_model(args...; kwargs...)
    return _barrier(MetriplecticMHDPotential(args...; kwargs...))
end

# Route assertions through a @noinline Bool leaf so functions holding parameterized
# MetriplecticMHDPotential locals avoid try/catch CFG compile-time blowup while
# recording identical Test.Pass / Test.Fail results.
@noinline function _check_true(ok::Bool, expr_str::String, line::Int)
    if !ok
        @error "Assertion failed at line $line: $expr_str"
    end
    @test ok
    return nothing
end

macro _check(ex)
    s = string(ex)
    line = __source__.line
    return :(_check_true(Bool($(esc(ex))), $s, $line))
end

_sdc_get_T(z) = z.T

@noinline function _alloc1(f::F, a::A) where {F, A}
    f(a)
    return @allocated f(a)
end

@noinline function _alloc2(f::F, a::A, b::B) where {F, A, B}
    f(a, b)
    return @allocated f(a, b)
end

@noinline function _alloc3(f::F, a::A, b::B, c::C) where {F, A, B, C}
    f(a, b, c)
    return @allocated f(a, b, c)
end

@noinline function _alloc4(f::F, a::A, b::B, c::C, d::D) where {F, A, B, C, D}
    f(a, b, c, d)
    return @allocated f(a, b, c, d)
end

@noinline function _alloc5(f::F, a::A, b::B, c::C, d::D, e::E) where {F, A, B, C, D, E}
    f(a, b, c, d, e)
    return @allocated f(a, b, c, d, e)
end

@noinline function _alloc6(
        f::F, a::A, b::B, c::C, d::D, e::E, g::G
) where {F, A, B, C, D, E, G}
    f(a, b, c, d, e, g)
    return @allocated f(a, b, c, d, e, g)
end

function _make_mt_meshes(::Type{T}, nR::Int = 5, nZ::Int = 5) where {T}
    domR = convert(T, 9.5) .. convert(T, 10.5)
    domZ = convert(T, -0.5) .. convert(T, 0.5)
    return UniformMesh(nR, domR), UniformMesh(nZ, domZ)
end

function _make_mt_graded_meshes(::Type{T}, nR::Int = 5, nZ::Int = 5) where {T}
    domR = convert(T, 9.5) .. convert(T, 10.5)
    domZ = convert(T, -0.5) .. convert(T, 0.5)
    return GradedMesh(nR, domR), GradedMesh(nZ, domZ)
end

function _smooth_relax_blobs(::Type{T}) where {T}
    return (
        (convert(T, 9.85), convert(T, 0.08), convert(T, 0.19),
            convert(T, 0.6), convert(T, 3.0)),
        (convert(T, 10.18), convert(T, -0.11), convert(T, 0.16),
            convert(T, 0.35), convert(T, 1.5))
    )
end

# Non-trivial state with nonzero {varpi, phi} (asymmetric multi-mode streamfunction + blobs)
@noinline function _nontrivial_mt_state(@nospecialize(model); phi_amp = nothing)
    T = eltype(model)
    phi_amp_T = phi_amp === nothing ? convert(T, 0.015) : convert(T, phi_amp)
    u = blob_metriplectic_mhd(model; blobs = _smooth_relax_blobs(T), phi0 = zero(T))
    lay = model.layout
    fs_d = model.space.algebraic.phi
    R_q = model.R_q
    Z_q = model.Z_q
    L_R = model.R_max - model.R_min
    L_Z = model.Z_max - model.Z_min
    pi_T = convert(T, pi)
    Q_R, Q_Z = length(R_q), length(Z_q)

    phi_q = Matrix{T}(undef, Q_R, Q_Z)
    for j in 1:Q_Z, i in 1:Q_R

        ξ = (R_q[i] - model.R_min) / L_R
        η = (Z_q[j] - model.Z_min) / L_Z
        s1 = sin(pi_T * ξ) * sin(pi_T * η)
        s2 = sin(convert(T, 2) * pi_T * ξ) * sin(pi_T * η)
        s3 = sin(pi_T * ξ) * sin(convert(T, 2) * pi_T * η)
        val = phi_amp_T * (s1 + convert(T, 0.45) * s2 - convert(T, 0.35) * s3)
        phi_q[i, j] = val * fs_d.W_weighted[i, j]
    end
    p_c = field_view(u, lay, :phi)
    vp_c = field_view(u, lay, :varpi)
    m_c = field_view(u, lay, :m)
    SimpleSplines.mass_solve!(
        p_c, model.M_dir_mu, fs_d.X0 * phi_q * fs_d.Y0T, model.work.work_dir)
    Magnetohydrodynamics._mt_apply_S_m!(
        model.work.tmp_d, model, m_c, p_c, model.work; add = false)
    SimpleSplines.mass_solve!(
        vp_c, model.M_dir_mu, model.work.tmp_d, model.work.work_dir)
    project_constraints!(u, model)
    return u
end

# Reusable single-type functors (one specialization per precision across all testsets)
struct _TestAlphaFn{T <: AbstractFloat}
    mode::Symbol
    a0::T
end
function (f::_TestAlphaFn{T})(R, Z) where {T}
    if f.mode === :wall
        u = R - convert(T, 9.5)
        v = Z + convert(T, 0.5)
        pi_T = convert(T, pi)
        sR = sin(pi_T * u)
        sZ = sin(pi_T * v)
        return f.a0 * (sR * sR) * (sZ * sZ) * (one(T) + convert(T, 0.3) * cos(pi_T * u))
    elseif f.mode === :zero
        return zero(T)
    elseif f.mode === :neg_z
        return Z
    elseif f.mode === :neg_interior
        return (R > convert(T, 10.2) && Z > convert(T, 0.2)) ? -one(T) : one(T)
    elseif f.mode === :nan
        return convert(T, NaN)
    elseif f.mode === :inf
        return convert(T, Inf)
    else
        return true
    end
end

struct _TestSDCFn{T <: AbstractFloat}
    mode::Symbol
    c0::T
    beta::T
end
function (f::_TestSDCFn{T})(z) where {T}
    if f.mode === :eta
        return f.c0 * (one(T) + f.beta * z.phi + convert(T, 0.1) * z.T)
    elseif f.mode === :zb
        b = iszero(f.beta) ? convert(T, 1.5) : f.beta
        return f.c0 * (one(T) + b * z.phi + convert(T, 0.2) * z.n)
    elseif f.mode === :alpha
        return f.c0 *
               (one(T) + convert(T, 0.3) * tanh(convert(T, 0.01) * z.varpi) +
                convert(T, 0.5) * z.phi * z.phi)
    elseif f.mode === :zero
        return zero(z.T)
    elseif f.mode === :neg
        return -f.c0
    elseif f.mode === :nan
        return convert(T, NaN)
    elseif f.mode === :const_val
        return f.c0
    elseif f.mode === :concrete_T
        return _test_concrete_scalar(z.T)
    else
        return true
    end
end

_test_concrete_scalar(t::Float64) = t * t
_test_concrete_scalar(t::Float32) = t * t

struct _TestConcretePot{T <: AbstractFloat} end
function (::_TestConcretePot{T})(X::NTuple{2, T}, z) where {T}
    return convert(T, 0.01) * (X[1] * X[1] + X[2] * X[2])
end

struct _TestDualOnlyPot{T <: AbstractFloat} end
function (::_TestDualOnlyPot{T})(
        X::NTuple{2, Union{T, Magnetohydrodynamics._ScalarDual{T}}}, z) where {T}
    return convert(T, 0.01) * (X[1] * X[1] + X[2] * X[2])
end

struct _TestConcreteGrad{T <: AbstractFloat} end
function (::_TestConcreteGrad{T})(X::NTuple{2, T}, z) where {T}
    c = convert(T, 0.02)
    return (c * X[1], c * X[2])
end

struct _TestConstPot{T <: AbstractFloat}
    val::T
end
(p::_TestConstPot{T})(X, z) where {T} = p.val

struct _TestConstGrad{T <: AbstractFloat}
    vR::T
    vZ::T
end
(g::_TestConstGrad{T})(X, z) where {T} = (g.vR, g.vZ)

struct _TestCustomPot{T <: AbstractFloat}
    mode::Symbol
    c1::T
    c2::T
end
function (p::_TestCustomPot{T})(X, z) where {T}
    if p.mode === :quartic
        x2 = X[1] * X[1] + X[2] * X[2]
        t2 = z.T * z.T
        return convert(T, 0.5) * p.c1 * t2 * x2 + convert(T, 0.25) * p.c2 * t2 * x2 * x2
    elseif p.mode === :abs_varpi
        return p.c1 * (one(T) + abs(z.varpi)) * (X[1] * X[1] + X[2] * X[2])
    elseif p.mode === :hypot
        return p.c1 * z.T * (hypot(X[1], hypot(X[2], p.c2)) - p.c2)
    elseif p.mode === :pow1
        return p.c1 * z.T * (X[1]^one(T) + X[2]^2)
    elseif p.mode === :pow1_shifted
        return (one(T) + X[1]^one(T))^2 + X[1]^2 + X[2]^2
    elseif p.mode === :fma_cancel
        fmax = floatmax(T)
        coeff = fma(fmax, convert(T, 2) + zero(X[1]), -fmax) / fmax
        return coeff * (X[1] * X[1] + X[2] * X[2])
    elseif p.mode === :fma_abs2
        fmax = floatmax(T)
        x2 = abs2(X[1])
        return fma(fmax, x2, -(fmax / convert(T, 2)) * x2) / fmax
    elseif p.mode === :fma_cancel_e
        e = eps(T)
        return fma((one(T) + e) * X[1], (one(T) - e) * X[2], -X[1] * X[2])
    else
        return -(p.c1 * X[1] + p.c2 * X[2])
    end
end

struct _TestCustomGrad{T <: AbstractFloat}
    mode::Symbol
    c1::T
    c2::T
end
function _TestCustomGrad(c1::T, c2::T) where {T <: AbstractFloat}
    _TestCustomGrad{T}(:quartic, c1, c2)
end
function (g::_TestCustomGrad{T})(X, z) where {T}
    if g.mode === :quartic
        x2 = X[1] * X[1] + X[2] * X[2]
        factor = (z.T * z.T) * (g.c1 + g.c2 * x2)
        return (factor * X[1], factor * X[2])
    elseif g.mode === :abs_varpi
        factor = convert(T, 2) * g.c1 * (one(T) + abs(z.varpi))
        return (factor * X[1], factor * X[2])
    elseif g.mode === :bool_ret
        return (true, zero(T))
    elseif g.mode === :nan_ret
        return (convert(T, NaN), zero(T))
    else
        return (convert(T, Inf), zero(T))
    end
end

@noinline function _diss_tendency(
        @nospecialize(model_diss), @nospecialize(model_ideal), u::Vector{T}
) where {T}
    n = state_length(model_diss)
    lay = model_diss.layout
    m = field_view(u, lay, :m)
    st = field_view(u, lay, :stilde)
    vp = field_view(u, lay, :varpi)
    phi = field_view(u, lay, :phi)
    Magnetohydrodynamics._mt_compute_functional_derivs!(
        model_diss, m, st, phi, model_diss.work)
    rd = zeros(T, n)
    Magnetohydrodynamics._add_metriplectic_residual!(
        field_view(rd, lay, :m), field_view(rd, lay, :stilde), field_view(rd, lay, :varpi),
        model_diss, model_diss.dissipation, model_diss.diss_work,
        m, st, vp, phi, model_diss.work.H_m_hat, model_diss.work.T_hat, model_diss.work, T)
    # Cross-check against full residual! difference r(model_diss) - r(model_ideal)
    r_d = Vector{T}(undef, n)
    r_i = Vector{T}(undef, n)
    residual!(r_d, model_diss, u)
    residual!(r_i, model_ideal, u)
    sc = max(convert(T, norm(r_d)), convert(T, norm(r_i)), one(T))
    @_check norm((r_d .- r_i) .- rd) <= convert(T, 32) * eps(T) * sc
    return rd
end

@noinline function _tendency_rates(
        @nospecialize(model), u::Vector{T}, r_d::Vector{T}
) where {T}
    lay = model.layout
    m = field_view(u, lay, :m)
    st = field_view(u, lay, :stilde)
    phi = field_view(u, lay, :phi)
    Magnetohydrodynamics._mt_compute_functional_derivs!(model, m, st, phi, model.work)
    H_m_hat = copy(model.work.H_m_hat)
    T_hat = copy(model.work.T_hat)

    rm = field_view(r_d, lay, :m)
    rst = field_view(r_d, lay, :stilde)
    rvp = field_view(r_d, lay, :varpi)

    dH = convert(T, dot(phi, rvp) + dot(H_m_hat, rm) + dot(T_hat, rst))
    dH_scale = convert(T,
        sum(abs, phi .* rvp) + sum(abs, H_m_hat .* rm) + sum(abs, T_hat .* rst))
    dM = convert(T, sum(rm))
    dM_scale = convert(T, sum(abs, rm))
    dS = convert(T, sum(rst))
    dS_scale = convert(T, sum(abs, rst))
    return (; dH, dH_scale, dM, dM_scale, dS, dS_scale)
end

@noinline function _t_parity_error(
        @nospecialize(model_diss), @nospecialize(model_ideal), u::Vector{T}
) where {T}
    rd_u = _diss_tendency(model_diss, model_ideal, u)
    u_rev = time_reversal(model_diss, u)
    rd_Tu = _diss_tendency(model_diss, model_ideal, u_rev)
    Trd_u = time_reversal(model_diss, rd_u)
    lay = model_diss.layout
    n_dyn = length(field_view(rd_u, lay, :m)) +
            length(field_view(rd_u, lay, :stilde)) +
            length(field_view(rd_u, lay, :varpi))
    err = convert(T, norm(view(Trd_u, 1:n_dyn) .- view(rd_Tu, 1:n_dyn)))
    sc = max(convert(T, norm(view(rd_u, 1:n_dyn))), convert(T, norm(view(rd_Tu, 1:n_dyn))),
        one(T))
    return err, sc
end

@noinline function _check_forwarddiff_res_jvp(
        @nospecialize(model), u::Vector{T}, v::Vector{T}
) where {T}
    n = state_length(model)
    tol = convert(T, 8) * eps(T)
    Jv_an = Vector{T}(undef, n)
    jvp!(Jv_an, model, u, v)
    @_check eltype(Jv_an) === T
    Jv_ad = ForwardDiff.derivative(zero(T)) do eps_val
        r_eps = Vector{typeof(eps_val)}(undef, n)
        residual!(r_eps, model, u .+ eps_val .* v)
        return r_eps
    end
    @_check eltype(Jv_ad) === T
    jvp_scale = max(convert(T, norm(Jv_an)), convert(T, norm(Jv_ad)), one(T))
    @_check norm(Jv_an .- Jv_ad) <= tol * jvp_scale
    return nothing
end

@noinline function _check_forwarddiff_dg_jvp(
        @nospecialize(model), u::Vector{T}, u_next::Vector{T}, v::Vector{T}, dt::T
) where {T}
    n = state_length(model)
    tol = convert(T, 8) * eps(T)
    dgJv_an = Vector{T}(undef, n)
    Magnetohydrodynamics.dg_jvp!(dgJv_an, model, u, u_next, v, dt)
    @_check eltype(dgJv_an) === T
    dgJv_ad = ForwardDiff.derivative(zero(T)) do eps_val
        F_eps = Vector{typeof(eps_val)}(undef, n)
        Magnetohydrodynamics.dg_residual!(F_eps, model, u, u_next .+ eps_val .* v, dt)
        return F_eps
    end
    @_check eltype(dgJv_ad) === T
    dg_scale = max(convert(T, norm(dgJv_an)), convert(T, norm(dgJv_ad)), one(T))
    @_check norm(dgJv_an .- dgJv_ad) <= tol * dg_scale
    return nothing
end

@noinline function _check_forwarddiff_jvp(
        @nospecialize(model), u::Vector{T}, u_next::Vector{T}, v::Vector{T}, dt::T
) where {T}
    _check_forwarddiff_res_jvp(model, u, v)
    _check_forwarddiff_dg_jvp(model, u, u_next, v, dt)
    return nothing
end

function _det_perturbation(@nospecialize(model), seed::Int)
    T = eltype(model)
    rng = MersenneTwister(seed)
    n = state_length(model)
    v = T[convert(T, randn(rng)) for _ in 1:n]
    v ./= convert(T, norm(v))
    return v
end

@noinline function _make_dg_cache(
        @nospecialize(model), u::Vector{T}, dt::T
) where {T}
    pc = _barrier(MetriplecticMHDPreconditioner(model))
    f_tol = T === Float64 ? 1e-12 : 2.0f-5
    ls = GeometricSolvers.GMRES(;
        maxiter = 100, restart = 50, flexible = true,
        preconditioner = pc, forcing = GeometricSolvers.EisenstatWalkerChoice2())
    return _barrier(init_integrator(
        model, DiscreteGradient(), u, dt; linsolve = ls, f_abstol = f_tol))
end

@noinline function _check_throws(re::Regex, @nospecialize(f))
    @test_throws re f()
    return nothing
end

@noinline function _check_zero_residual_match(
        @nospecialize(model_z),
        @nospecialize(model_ideal),
        u::Vector{T}, v::Vector{T}; check_jvp::Bool = false
) where {T <: AbstractFloat}
    r_id = Vector{T}(undef, state_length(model_ideal))
    r_z = Vector{T}(undef, state_length(model_z))
    residual!(r_id, model_ideal, u)
    residual!(r_z, model_z, u)
    @_check r_z == r_id
    if check_jvp
        Jv_id = Vector{T}(undef, state_length(model_ideal))
        Jv_z = Vector{T}(undef, state_length(model_z))
        jvp!(Jv_id, model_ideal, u, v)
        jvp!(Jv_z, model_z, u, v)
        @_check Jv_z == Jv_id
    end
    return nothing
end

# ---------------------------------------------------------------------------
# 1. MetriplecticDoubleBracket (MDB)
# ---------------------------------------------------------------------------
function _test_mdb_validation(::Type{T}) where {T <: AbstractFloat}
    mR, mZ = _make_mt_meshes(T, 5, 5)
    model_ideal = _make_model(mR, mZ, 2)

    d_int = MetriplecticDoubleBracket(0)
    @_check eltype(d_int) === Float64 && iszero(d_int.alpha)
    d_neg0 = MetriplecticDoubleBracket(-zero(T))
    @_check eltype(d_neg0) === T && iszero(d_neg0.alpha) && !signbit(d_neg0.alpha)
    d_rat = MetriplecticDoubleBracket(1 // 20)
    @_check eltype(d_rat) === Float64 && d_rat.alpha ≈ 0.05
    d_typed = MetriplecticDoubleBracket{T}(1 // 10)
    @_check eltype(d_typed) === T && d_typed.alpha == convert(T, 1 // 10)
    for a_ok in (nextfloat(zero(T)), floatmin(T), eps(T), one(T),
        floatmax(T) / convert(T, 2), floatmax(T))
        da = MetriplecticDoubleBracket(a_ok)
        @_check eltype(da) === T && da.alpha == a_ok
    end
    @_check MetriplecticDoubleBracket(convert(T, 0.1)) ==
            MetriplecticDoubleBracket(convert(T, 0.1))
    @_check hash(MetriplecticDoubleBracket(convert(T, 0.1))) ==
            hash(MetriplecticDoubleBracket(convert(T, 0.1)))

    re_a = r"^ArgumentError: MetriplecticDoubleBracket: alpha must be"
    _check_throws(re_a, () -> MetriplecticDoubleBracket(-convert(T, 0.01)))
    _check_throws(re_a, () -> MetriplecticDoubleBracket(T(NaN)))
    _check_throws(re_a, () -> MetriplecticDoubleBracket(T(Inf)))
    _check_throws(re_a, () -> MetriplecticDoubleBracket(-T(Inf)))
    _check_throws(re_a, () -> MetriplecticDoubleBracket(true))
    _check_throws(re_a, () -> MetriplecticDoubleBracket(false))
    _check_throws(re_a, () -> MetriplecticDoubleBracket("bad"))
    _check_throws(re_a, () -> MetriplecticDoubleBracket(nothing))
    _check_throws(
        r"^ArgumentError: MetriplecticDoubleBracket: callable alpha must accept",
        () -> MetriplecticDoubleBracket(x -> x))
    _check_throws(
        r"^ArgumentError: MetriplecticDoubleBracket: type parameter T must be a concrete",
        () -> MetriplecticDoubleBracket{AbstractFloat}(0.1))

    if T === Float32
        _check_throws(
            r"^ArgumentError: MetriplecticDoubleBracket: alpha overflows in Float32",
            () -> _make_model(mR, mZ, 2; dissipation = MetriplecticDoubleBracket(1e300)))
        _check_throws(
            r"^ArgumentError: MetriplecticDoubleBracket: positive alpha underflows to zero in Float32",
            () -> _make_model(mR, mZ, 2; dissipation = MetriplecticDoubleBracket(1e-300)))
        m_mix = _make_model(
            mR, mZ, 2; dissipation = MetriplecticDoubleBracket(2e-6))
        @_check eltype(m_mix.dissipation) === Float32
    end

    # Spatially varying alpha(R, Z) < 0 or non-finite or Bool on any quadrature node throws ArgumentError
    re_az = r"^ArgumentError: MetriplecticDoubleBracket: alpha\(R, Z\) must return a finite Real >= 0"
    for bad_mode in (:neg_z, :neg_interior, :nan, :inf, :bool)
        _check_throws(
            re_az,
            () -> _make_model(
                mR, mZ, 2;
                dissipation = MetriplecticDoubleBracket(_TestAlphaFn(bad_mode, one(T)))))
    end

    # alpha == 0 short-circuits bit-for-bit to ideal dynamics
    model_zero = _make_model(
        mR, mZ, 2; dissipation = MetriplecticDoubleBracket(zero(T)))
    @_check model_zero.dissipation === nothing
    @_check model_zero.diss_work === nothing
    u = _nontrivial_mt_state(model_ideal)
    v = _det_perturbation(model_ideal, 101)
    _check_zero_residual_match(model_zero, model_ideal, u, v; check_jvp = true)

    # Spatially varying identically-zero alpha(R, Z) = 0 also matches ideal bit-for-bit
    model_zfn = _make_model(
        mR, mZ, 2;
        dissipation = MetriplecticDoubleBracket(_TestAlphaFn(:zero, zero(T))))
    _check_zero_residual_match(model_zfn, model_ideal, u, v; check_jvp = true)
end

@noinline function _test_mdb_case_concrete(
        @nospecialize(model),
        @nospecialize(model_ideal),
        u::Vector{T}, v::Vector{T}
) where {T <: AbstractFloat}
    tol = convert(T, 32) * eps(T)
    rd = _diss_tendency(model, model_ideal, u)
    @_check eltype(rd) === T
    rates = _tendency_rates(model, u, rd)

    @_check rates.dH_scale > zero(T)
    @_check abs(rates.dH) <= tol * rates.dH_scale
    @_check iszero(rates.dM_scale)
    @_check rates.dS > zero(T)

    tp_err, tp_sc = _t_parity_error(model, model_ideal, u)
    @_check tp_err <= tol * tp_sc

    u_eq = blob_metriplectic_mhd(model; blobs = _smooth_relax_blobs(T), phi0 = zero(T))
    rd_eq = _diss_tendency(model, model_ideal, u_eq)
    @_check all(isfinite, rd_eq)
    @_check iszero(norm(rd_eq))

    u_nan = copy(u)
    u_nan[1] = T(NaN)
    r_nan = Vector{T}(undef, state_length(model))
    residual!(r_nan, model, u_nan)
    @_check any(isnan, r_nan)

    dt = convert(T, 0.01)
    cache = _make_dg_cache(model, u, dt)
    inv0 = invariants(model, u)
    u_step = copy(u)
    for _ in 1:2
        @_check step!(u_step, cache).code == GeometricSolvers.SUCCESS
    end
    inv1 = invariants(model, u_step)
    @_check eltype(u_step) === T
    @_check u_step != u
    dg_tol = T === Float64 ? 1e-11 : 2.0f-4
    @_check abs(inv1.energy - inv0.energy) <= dg_tol * abs(inv0.energy)
    @_check abs(inv1.mass - inv0.mass) <= dg_tol * abs(inv0.mass)
    @_check abs(inv1.m_l2 - inv0.m_l2) <= dg_tol * abs(inv0.m_l2)
    @_check inv1.entropy > inv0.entropy

    _check_forwarddiff_jvp(model, u, u_step, v, dt)
    return nothing
end

function _test_mdb_case(
        @nospecialize(model_ideal), @nospecialize(diss),
        @nospecialize(mR), @nospecialize(mZ),
        u::Vector{T}, v::Vector{T}
) where {T <: AbstractFloat}
    model = _make_model(mR, mZ, 2; dissipation = diss)
    return _test_mdb_case_concrete(model, model_ideal, u, v)
end

function _test_degree_conservation(
        @nospecialize(mp), @nospecialize(mp_id), check_dM::Bool
)
    T = eltype(mp)
    up = _nontrivial_mt_state(mp_id)
    rdp = _diss_tendency(mp, mp_id, up)
    ratesp = _tendency_rates(mp, up, rdp)
    @_check abs(ratesp.dH) <= convert(T, 64) * eps(T) * ratesp.dH_scale
    if check_dM
        @_check abs(ratesp.dM) <= convert(T, 64) * eps(T) * ratesp.dM_scale
    end
    @_check ratesp.dS > zero(T)
    return nothing
end

function _test_mdb_laws(::Type{T}) where {T <: AbstractFloat}
    mR, mZ = _make_mt_meshes(T, 5, 5)
    model_ideal = _make_model(mR, mZ, 2)
    u = _nontrivial_mt_state(model_ideal)
    v = _det_perturbation(model_ideal, 202)
    _test_mdb_case(model_ideal, MetriplecticDoubleBracket(convert(T, 2e-6)), mR, mZ, u, v)
    _test_mdb_case(
        model_ideal, MetriplecticDoubleBracket(_TestAlphaFn(:wall, convert(T, 1e-5))),
        mR, mZ, u, v)

    for p_deg in 1:4
        mRp, mZp = _make_mt_meshes(T, 4, 4)
        mp = _make_model(
            mRp, mZp, p_deg;
            dissipation = MetriplecticDoubleBracket(convert(T, 2e-6)))
        mp_id = _make_model(mRp, mZp, p_deg)
        _test_degree_conservation(mp, mp_id, false)
    end
end

function _test_mdb_vorticity(::Type{T}) where {T <: AbstractFloat}
    mR, mZ = _make_mt_meshes(T, 10, 10)
    model_id = _make_model(mR, mZ, 3)
    fs_f = model_id.space.dynamical.m
    fs_d = model_id.space.algebraic.phi
    R_q = model_id.R_q
    Z_q = model_id.Z_q
    L_R = model_id.R_max - model_id.R_min
    L_Z = model_id.Z_max - model_id.Z_min
    pi_T = convert(T, pi)
    Q_R, Q_Z = length(R_q), length(Z_q)

    vp_load = Matrix{T}(undef, Q_R, Q_Z)
    phi_load = Matrix{T}(undef, Q_R, Q_Z)
    for j in 1:Q_Z, i in 1:Q_R

        ξ = (R_q[i] - model_id.R_min) / L_R
        η = (Z_q[j] - model_id.Z_min) / L_Z
        wval = convert(T, 0.5) +
               convert(T, 0.4) * cos(convert(T, 2) * pi_T * ξ) * cos(pi_T * η) +
               convert(T, 0.1) * cos(pi_T * ξ) * cos(convert(T, 2) * pi_T * η)
        pval = sin(pi_T * ξ) * sin(pi_T * η) * (one(T) + convert(T, 0.3) * ξ)
        vp_load[i, j] = wval * fs_f.W_weighted[i, j]
        phi_load[i, j] = pval * fs_d.W_weighted[i, j]
    end
    vp_free = Matrix{T}(undef, size(fs_f)...)
    phi_dir = Matrix{T}(undef, size(fs_d)...)
    SimpleSplines.mass_solve!(
        vp_free, model_id.M_free_mu, fs_f.X0 * vp_load * fs_f.Y0T, model_id.work.work_free)
    SimpleSplines.mass_solve!(
        phi_dir, model_id.M_dir_mu, fs_d.X0 * phi_load * fs_d.Y0T, model_id.work.work_dir)

    vp_q = fs_f.X0T * vp_free * fs_f.Y0
    vp_R = fs_f.X1T * vp_free * fs_f.Y0
    vp_Z = fs_f.X0T * vp_free * fs_f.Y1
    p_R = fs_d.X1T * phi_dir * fs_d.Y0
    p_Z = fs_d.X0T * phi_dir * fs_d.Y1
    Q_q = [R_q[i] * (vp_R[i, j] * p_Z[i, j] - vp_Z[i, j] * p_R[i, j])
           for i in 1:Q_R, j in 1:Q_Z]
    gprime = @. vp_q + vp_q * vp_q

    function strong_vorticity_functional_rate(mdb::MetriplecticDoubleBracket)
        h_load = Matrix{T}(undef, Q_R, Q_Z)
        for j in 1:Q_Z, i in 1:Q_R

            aval = mdb.alpha isa Real ? convert(T, mdb.alpha) :
                   convert(T, mdb.alpha(R_q[i], Z_q[j]))
            h_load[i, j] = (aval * Q_q[i, j]) * fs_f.W_weighted[i, j]
        end
        h_c = Matrix{T}(undef, size(fs_f)...)
        SimpleSplines.mass_solve!(
            h_c, model_id.M_free_mu, fs_f.X0 * h_load * fs_f.Y0T, model_id.work.work_free)
        h_R = fs_f.X1T * h_c * fs_f.Y0
        h_Z = fs_f.X0T * h_c * fs_f.Y1
        rate = zero(T)
        scale = zero(T)
        for j in 1:Q_Z, i in 1:Q_R

            br_val = R_q[i] * (vp_R[i, j] * h_Z[i, j] - vp_Z[i, j] * h_R[i, j])
            term = fs_f.W_weighted[i, j] * gprime[i, j] * br_val
            rate += term
            scale += abs(term)
        end
        return rate, scale
    end

    mdb_wall = MetriplecticDoubleBracket(_TestAlphaFn(:wall, convert(T, 0.05)))
    rate0, scale0 = strong_vorticity_functional_rate(mdb_wall)
    @_check scale0 > zero(T)
    @_check abs(rate0) < convert(T, 5e-3) * scale0

    # FAILING CONTROL: constant alpha > 0 breaks conservation of int g(varpi) dmu
    mdb_const = MetriplecticDoubleBracket(convert(T, 0.05))
    rate1, scale1 = strong_vorticity_functional_rate(mdb_const)
    @_check abs(rate1) > convert(T, 0.5) * scale1
    @_check abs(rate1) / scale1 > convert(T, 100) * (abs(rate0) / scale0)

    model_mdb = _make_model(mR, mZ, 3; dissipation = mdb_wall)
    model_mdb_const = _make_model(mR, mZ, 3; dissipation = mdb_const)
    model_mdb_corner = _make_model(
        mR, mZ, 3; dissipation = MetriplecticDoubleBracket(mdb_wall.alpha(R_q[1], Z_q[1])))
    _check_mdb_enstrophy_and_mu1(model_mdb, model_mdb_const, model_mdb_corner, model_id)
end

function _check_mdb_enstrophy_and_mu1(
        @nospecialize(model_mdb),
        @nospecialize(model_mdb_const),
        @nospecialize(model_mdb_corner),
        @nospecialize(model_id)
)
    T = eltype(model_id)
    u = _nontrivial_mt_state(model_id)
    rd = _diss_tendency(model_mdb, model_id, u)
    rd_const = _diss_tendency(model_mdb_const, model_id, u)
    rd_corner = _diss_tendency(model_mdb_corner, model_id, u)
    lay = model_mdb.layout
    vp = field_view(u, lay, :varpi)
    rvp = field_view(rd, lay, :varpi)
    rvp_const = field_view(rd_const, lay, :varpi)
    rvp_corner = field_view(rd_corner, lay, :varpi)
    enstrophy_rate = abs(convert(T, dot(vp, rvp)))
    enstrophy_scale = max(convert(T, norm(vp) * norm(rvp)), one(T))
    @_check enstrophy_rate <= convert(T, 32) * eps(T) * enstrophy_scale

    # Spatially varying alpha(R, Z) differs from constant corner value via residual!
    @_check norm(rvp .- rvp_corner) > convert(T, 0.5) * norm(rvp)

    # Discrete vorticity integral rate d/dt int varpi dmu = iota_d' * (M_dir_mu \ r_varpi)
    fs_d = model_id.space.algebraic.phi
    iota_d = fs_d.X0 * fs_d.W_weighted * fs_d.Y0T
    vpdot_wall = similar(rvp)
    vpdot_const = similar(rvp_const)
    SimpleSplines.mass_solve!(vpdot_wall, model_id.M_dir_mu, rvp, model_id.work.work_dir)
    SimpleSplines.mass_solve!(
        vpdot_const, model_id.M_dir_mu, rvp_const, model_id.work.work_dir)
    g1_wall = abs(convert(T, dot(iota_d, vpdot_wall))) /
              max(convert(T, norm(iota_d) * norm(vpdot_wall)), one(T))
    g1_const = abs(convert(T, dot(iota_d, vpdot_const))) /
               max(convert(T, norm(iota_d) * norm(vpdot_const)), one(T))
    @_check g1_wall < convert(T, 5e-3)
    @_check g1_const > convert(T, 1.5) * g1_wall

    # Failing control: pure energy-losing double-bracket loses energy
    phi = field_view(u, lay, :phi)
    dH_pure_db = convert(T, dot(phi, rvp))
    @_check dH_pure_db < -convert(T, 1e-10) * max(convert(T, norm(phi) * norm(rvp)), one(T))
    return nothing
end

@testset "MetriplecticDoubleBracket" begin
    @testset "Constructor validation, edge guards, and alpha = 0 short-circuit" begin
        _test_mdb_validation(Float64)
        _test_mdb_validation(Float32)
    end
    @testset "Thermodynamic laws, T-parity, equilibrium, non-finite propagation, and DiscreteGradient" begin
        _test_mdb_laws(Float64)
        _test_mdb_laws(Float32)
    end
    @testset "Vorticity functionals int g(varpi) dmu: wall-vanishing vs constant alpha & pure DB control" begin
        _test_mdb_vorticity(Float64)
        _test_mdb_vorticity(Float32)
    end
end

# ---------------------------------------------------------------------------
# 2. GlobalRelaxation (Global Cauchy-Schwarz bracket)
# ---------------------------------------------------------------------------
function _test_global_validation(::Type{T}) where {T <: AbstractFloat}
    mR, mZ = _make_mt_meshes(T, 5, 5)
    model_ideal = _make_model(mR, mZ, 2)

    g_mu = GlobalRelaxation(convert(T, 0.1))
    @_check eltype(g_mu) === T && g_mu.weight === :mu
    g_V = GlobalRelaxation(convert(T, 0.1); weight = :V)
    @_check eltype(g_V) === T && g_V.weight === :V
    g_neg0 = GlobalRelaxation(-zero(T))
    @_check eltype(g_neg0) === T && iszero(g_neg0.gamma0) && !signbit(g_neg0.gamma0)
    g_typed = GlobalRelaxation{T}(1 // 10; weight = :V)
    @_check eltype(g_typed) === T && g_typed.weight === :V
    @_check g_mu == GlobalRelaxation(convert(T, 0.1); weight = :mu)
    @_check hash(g_mu) == hash(GlobalRelaxation(convert(T, 0.1); weight = :mu))
    @_check g_mu != g_V

    re_g = r"^ArgumentError: GlobalRelaxation: gamma0 must be"
    _check_throws(re_g, () -> GlobalRelaxation(-convert(T, 0.01)))
    _check_throws(re_g, () -> GlobalRelaxation(T(NaN)))
    _check_throws(re_g, () -> GlobalRelaxation(T(Inf)))
    _check_throws(re_g, () -> GlobalRelaxation(-T(Inf)))
    _check_throws(re_g, () -> GlobalRelaxation(true))
    _check_throws(re_g, () -> GlobalRelaxation(false))
    re_w = r"^ArgumentError: GlobalRelaxation: weight must be :mu or :V"
    _check_throws(re_w, () -> GlobalRelaxation(convert(T, 0.1); weight = :bad))
    _check_throws(re_w, () -> GlobalRelaxation(zero(T); weight = :bad))
    _check_throws(re_w, () -> GlobalRelaxation(convert(T, 0.1); weight = "mu"))
    _check_throws(re_w, () -> GlobalRelaxation{T}(convert(T, 0.1); weight = 1))
    _check_throws(
        r"^ArgumentError: GlobalRelaxation: type parameter T must be a concrete",
        () -> GlobalRelaxation{AbstractFloat}(0.1))

    if T === Float32
        _check_throws(
            r"^ArgumentError: GlobalRelaxation: gamma0 overflows in Float32",
            () -> _make_model(mR, mZ, 2; dissipation = GlobalRelaxation(1e300)))
        _check_throws(
            r"^ArgumentError: GlobalRelaxation: positive gamma0 underflows to zero in Float32",
            () -> _make_model(mR, mZ, 2; dissipation = GlobalRelaxation(1e-300)))
    end

    model_zero = _make_model(
        mR, mZ, 2; dissipation = GlobalRelaxation(zero(T)))
    @_check model_zero.dissipation === nothing
    @_check model_zero.diss_work === nothing
    u = _nontrivial_mt_state(model_ideal)
    v = _det_perturbation(model_ideal, 102)
    _check_zero_residual_match(model_zero, model_ideal, u, v; check_jvp = true)
end

@noinline function _test_global_case_concrete(
        @nospecialize(model),
        @nospecialize(model_ideal),
        u::Vector{T}, v::Vector{T}
) where {T <: AbstractFloat}
    tol = convert(T, 64) * eps(T)
    rd = _diss_tendency(model, model_ideal, u)
    @_check eltype(rd) === T
    rates = _tendency_rates(model, u, rd)

    @_check rates.dH_scale > zero(T)
    @_check rates.dM_scale > zero(T)
    @_check abs(rates.dH) <= tol * rates.dH_scale
    @_check abs(rates.dM) <= tol * rates.dM_scale
    @_check rates.dS > zero(T)

    tp_err, tp_sc = _t_parity_error(model, model_ideal, u)
    @_check tp_err <= tol * tp_sc

    u_eq = blob_metriplectic_mhd(model; blobs = (), phi0 = zero(T))
    rd_eq = _diss_tendency(model, model_ideal, u_eq)
    @_check all(isfinite, rd_eq)
    @_check norm(rd_eq) <= convert(T, 128) * eps(T) * max(norm(u_eq), one(T))

    u_nan = copy(u)
    u_nan[end] = T(NaN)
    r_nan = Vector{T}(undef, state_length(model))
    residual!(r_nan, model, u_nan)
    @_check any(isnan, r_nan)

    dt = convert(T, 0.02)
    cache = _make_dg_cache(model, u, dt)
    inv_prev = invariants(model, u)
    u_cur = copy(u)
    for _ in 1:3
        @_check step!(u_cur, cache).code == GeometricSolvers.SUCCESS
        inv_cur = invariants(model, u_cur)
        dg_tol = T === Float64 ? 1e-11 : 2.0f-4
        @_check abs(inv_cur.energy - inv_prev.energy) <= dg_tol * abs(inv_prev.energy)
        @_check abs(inv_cur.mass - inv_prev.mass) <= dg_tol * abs(inv_prev.mass)
        @_check inv_cur.entropy > inv_prev.entropy
        inv_prev = inv_cur
    end
    _check_forwarddiff_jvp(model, u, u_cur, v, dt)
    return nothing
end

function _test_global_laws(::Type{T}) where {T <: AbstractFloat}
    mR, mZ = _make_mt_meshes(T, 5, 5)
    model_ideal = _make_model(mR, mZ, 2)
    u = _nontrivial_mt_state(model_ideal)
    v = _det_perturbation(model_ideal, 303)

    for wt in (:mu, :V)
        gamma0 = wt === :mu ? convert(T, 0.5) : convert(T, 5e-5)
        model = _make_model(
            mR, mZ, 2; dissipation = GlobalRelaxation(gamma0; weight = wt))
        _test_global_case_concrete(model, model_ideal, u, v)
    end

    # :mu and :V inner-product weights produce distinct relaxation tendencies
    m_mu_cmp = _make_model(
        mR, mZ, 2; dissipation = GlobalRelaxation(convert(T, 0.5); weight = :mu))
    m_V_cmp = _make_model(
        mR, mZ, 2; dissipation = GlobalRelaxation(convert(T, 0.5); weight = :V))
    rd_mu_cmp = _diss_tendency(m_mu_cmp, model_ideal, u)
    rd_V_cmp = _diss_tendency(m_V_cmp, model_ideal, u)
    @_check norm(rd_V_cmp .- rd_mu_cmp) > convert(T, 1e-3) * norm(rd_mu_cmp)

    # Failing control: unprojected mass slot breaks mass conservation
    lay = model_ideal.layout
    Magnetohydrodynamics._mt_compute_functional_derivs!(
        model_ideal, field_view(u, lay, :m), field_view(u, lay, :stilde),
        field_view(u, lay, :phi), model_ideal.work)
    b_val = convert(T, dot(model_ideal.iota_free_mu, model_ideal.work.T_hat))
    unproj_m_rate = abs(convert(T,
        convert(T, 0.5) * b_val *
        dot(model_ideal.iota_free_mu, model_ideal.work.H_m_hat)))
    @_check unproj_m_rate > convert(T, 1e-3)

    for p_deg in 1:4
        mRp, mZp = _make_mt_meshes(T, 4, 4)
        mp = _make_model(
            mRp, mZp, p_deg;
            dissipation = GlobalRelaxation(convert(T, 0.5); weight = :mu))
        mp_id = _make_model(mRp, mZp, p_deg)
        _test_degree_conservation(mp, mp_id, true)
    end
end

@testset "GlobalRelaxation" begin
    @testset "Constructor validation, weight options, and gamma0 = 0 short-circuit" begin
        _test_global_validation(Float64)
        _test_global_validation(Float32)
    end
    @testset "Conservation, monotonic entropy increase, equilibrium, mass-projection control, and JVP" begin
        _test_global_laws(Float64)
        _test_global_laws(Float32)
    end
end

# ---------------------------------------------------------------------------
# 3. StateDependentClosure with algebraic T-even symmetrization
# ---------------------------------------------------------------------------
function _check_residual_finite(@nospecialize(model), u::Vector{T}) where {
        T <: AbstractFloat}
    r = Vector{T}(undef, state_length(model))
    residual!(r, model, u)
    @_check all(isfinite, r)
    return nothing
end

function _check_residual_throws(re::Regex, @nospecialize(model),
        u::Vector{T}) where {T <: AbstractFloat}
    r = Vector{T}(undef, state_length(model))
    _check_throws(re, () -> residual!(r, model, u))
    return nothing
end

function _test_sdc_validation(::Type{T}) where {T <: AbstractFloat}
    mR, mZ = _make_mt_meshes(T, 5, 5)
    model_ideal = _make_model(mR, mZ, 2)

    c_empty = StateDependentClosure()
    m_empty = _make_model(mR, mZ, 2; dissipation = c_empty)
    @_check m_empty.dissipation === nothing
    @_check m_empty.diss_work === nothing

    _check_throws(
        r"^ArgumentError: StateDependentClosure: eta must be nothing or a callable",
        () -> StateDependentClosure(eta = convert(T, 0.01)))
    _check_throws(
        r"^ArgumentError: StateDependentClosure: zeta_b must be nothing or a callable",
        () -> StateDependentClosure(zeta_b = true))
    _check_throws(
        r"^ArgumentError: StateDependentClosure: alpha must be nothing or a callable",
        () -> StateDependentClosure(alpha = "bad"))
    re_sym = r"^ArgumentError: StateDependentClosure: symmetrize must be a Bool"
    _check_throws(re_sym, () -> StateDependentClosure(; symmetrize = 1))
    _check_throws(re_sym, () -> StateDependentClosure(nothing, nothing, nothing; symmetrize = "true"))

    # Shear viscosity eta requires p >= 2 (throws ArgumentError at p = 1)
    zero_sdc = _TestSDCFn(:zero, zero(T), zero(T))
    _check_throws(
        r"^ArgumentError: StateDependentClosure: shear viscosity eta requires spline degree p >= 2",
        () -> _make_model(
            mR, mZ, 1;
            dissipation = StateDependentClosure(
                eta = _TestSDCFn(:eta, convert(T, 1e-4), convert(T, 2.0)),
                zeta_b = zero_sdc, alpha = zero_sdc)))

    # zeta_b-only and alpha-only work at p = 1
    m_p1 = _make_model(
        mR, mZ, 1;
        dissipation = StateDependentClosure(
            zeta_b = _TestSDCFn(:zb, convert(T, 1e-4), zero(T)),
            alpha = _TestSDCFn(:alpha, convert(T, 2e-6), zero(T))))
    u_p1 = _nontrivial_mt_state(_make_model(mR, mZ, 1))
    _check_residual_finite(m_p1, u_p1)

    # Negative / non-finite / Bool return at background throws ArgumentError
    _check_throws(
        r"^ArgumentError: StateDependentClosure: eta\(z\) must return a finite Real >= 0",
        () -> _make_model(
            mR, mZ, 2;
            dissipation = StateDependentClosure(
                eta = _TestSDCFn(:neg, convert(T, 0.01), zero(T)),
                zeta_b = zero_sdc, alpha = zero_sdc)))
    _check_throws(
        r"^ArgumentError: StateDependentClosure: zeta_b\(z\) must return a finite Real >= 0",
        () -> _make_model(
            mR, mZ, 2;
            dissipation = StateDependentClosure(
                eta = zero_sdc,
                zeta_b = _TestSDCFn(:nan, zero(T), zero(T)),
                alpha = zero_sdc)))
    _check_throws(
        r"^ArgumentError: StateDependentClosure: alpha\(z\) must return a finite Real >= 0",
        () -> _make_model(
            mR, mZ, 2;
            dissipation = StateDependentClosure(
                eta = zero_sdc, zeta_b = zero_sdc,
                alpha = _TestSDCFn(:bool, zero(T), zero(T)))))

    # Runtime negative value on finite state throws ArgumentError
    m_neg_rt = _make_model(
        mR, mZ, 2;
        dissipation = StateDependentClosure(
            eta = _TestSDCFn(:eta, convert(T, 1e-4), -convert(T, 1e4)),
            zeta_b = zero_sdc, alpha = zero_sdc, symmetrize = true))
    u = _nontrivial_mt_state(model_ideal)
    _check_residual_throws(
        r"^ArgumentError: StateDependentClosure: eta\(z\) returned negative",
        m_neg_rt, u)

    # Concrete-float-only callbacks rejected at setup; constant scalar callbacks remain valid
    re_dual_eta = r"^ArgumentError: StateDependentClosure: eta\(z\) must accept generic Number \(dual\)"
    re_dual_zb = r"^ArgumentError: StateDependentClosure: zeta_b\(z\) must accept generic Number \(dual\)"
    re_dual_al = r"^ArgumentError: StateDependentClosure: alpha\(z\) must accept generic Number \(dual\)"
    conc_fn = _TestSDCFn(:concrete_T, one(T), zero(T))
    _check_throws(
        re_dual_eta,
        () -> _make_model(
            mR, mZ, 2; dissipation = StateDependentClosure(eta = conc_fn)))
    _check_throws(
        re_dual_zb,
        () -> _make_model(
            mR, mZ, 2; dissipation = StateDependentClosure(zeta_b = conc_fn)))
    _check_throws(
        re_dual_al,
        () -> _make_model(
            mR, mZ, 2; dissipation = StateDependentClosure(alpha = conc_fn)))

    m_const_sdc = _make_model(
        mR, mZ, 2;
        dissipation = StateDependentClosure(
            eta = _TestSDCFn(:const_val, convert(T, 1e-4), zero(T)),
            zeta_b = _TestSDCFn(:const_val, convert(T, 2e-4), zero(T)),
            alpha = _TestSDCFn(:const_val, convert(T, 1e-5), zero(T))))
    v_const = _det_perturbation(model_ideal, 409)
    jv_const = similar(u)
    _check_residual_finite(m_const_sdc, u)
    jvp!(jv_const, m_const_sdc, u, v_const)
    @_check all(isfinite, jv_const)

    # Overflow-safe and subnormal-preserving T-symmetrization mean
    MHD = Magnetohydrodynamics
    SD = MHD._ScalarDual{T}
    z_sym = MHD._sdc_state_tuple(
        convert(T, 10), zero(T), convert(T, 100), zero(T), zero(T), zero(T),
        one(T), one(T), zero(T), zero(T), zero(T), zero(T), zero(T), zero(T))
    z_sym_d = MHD._sdc_state_tuple(
        SD(convert(T, 10), zero(T)), SD(zero(T), zero(T)),
        SD(convert(T, 100), zero(T)), SD(zero(T), zero(T)),
        SD(zero(T), zero(T)), SD(zero(T), zero(T)),
        SD(one(T), zero(T)), SD(floatmax(T), floatmax(T)),
        SD(zero(T), zero(T)), SD(zero(T), zero(T)),
        SD(zero(T), zero(T)), SD(zero(T), zero(T)),
        SD(zero(T), zero(T)), SD(zero(T), zero(T)))
    fmax = floatmax(T)
    subn = nextfloat(zero(T))
    @_check MHD._eval_sdc_coeff(
        _TestSDCFn(:const_val, fmax, zero(T)), "eta", z_sym, true, T) == fmax
    @_check MHD._eval_sdc_coeff(
        _TestSDCFn(:const_val, subn, zero(T)), "eta", z_sym, true, T) == subn
    val_fm, der_fm = MHD._eval_sdc_coeff_dual(_sdc_get_T, "eta", z_sym_d, true, T)
    @_check val_fm == fmax && der_fm == fmax
    z_sub_d = MHD._sdc_state_tuple(
        SD(convert(T, 10), zero(T)), SD(zero(T), zero(T)),
        SD(convert(T, 100), zero(T)), SD(zero(T), zero(T)),
        SD(zero(T), zero(T)), SD(zero(T), zero(T)),
        SD(one(T), zero(T)), SD(subn, subn),
        SD(zero(T), zero(T)), SD(zero(T), zero(T)),
        SD(zero(T), zero(T)), SD(zero(T), zero(T)),
        SD(zero(T), zero(T)), SD(zero(T), zero(T)))
    val_sub, der_sub = MHD._eval_sdc_coeff_dual(_sdc_get_T, "eta", z_sub_d, true, T)
    @_check val_sub == subn && der_sub == subn
end

@noinline function _test_sdc_concrete(
        @nospecialize(model_sym),
        @nospecialize(model_unsym),
        @nospecialize(model_ideal),
        u::Vector{T}, v::Vector{T}
) where {T <: AbstractFloat}
    tol = convert(T, 64) * eps(T)
    rd_sym = _diss_tendency(model_sym, model_ideal, u)
    @_check eltype(rd_sym) === T
    rates_sym = _tendency_rates(model_sym, u, rd_sym)
    @_check rates_sym.dH_scale > zero(T)
    @_check abs(rates_sym.dH) <= tol * rates_sym.dH_scale
    @_check iszero(rates_sym.dM_scale)
    @_check rates_sym.dS > zero(T)

    # T-parity holds to machine precision under algebraic symmetrization
    tp_err_sym, tp_sc_sym = _t_parity_error(model_sym, model_ideal, u)
    @_check tp_err_sym <= tol * tp_sc_sym

    # FAILING CONTROL: unsymmetrized linear-in-Phi viscosity breaks T-parity!
    tp_err_unsym, tp_sc_unsym = _t_parity_error(model_unsym, model_ideal, u)
    @_check tp_err_unsym > convert(T, 1e-3) * tp_sc_unsym

    u_nan = copy(u)
    u_nan[1] = T(NaN)
    r_nan = Vector{T}(undef, state_length(model_sym))
    residual!(r_nan, model_sym, u_nan)
    @_check any(isnan, r_nan)

    dt = convert(T, 0.01)
    cache = _make_dg_cache(model_sym, u, dt)
    inv0 = invariants(model_sym, u)
    u_step = copy(u)
    for _ in 1:2
        @_check step!(u_step, cache).code == GeometricSolvers.SUCCESS
    end
    inv1 = invariants(model_sym, u_step)
    dg_tol = T === Float64 ? 1e-11 : 2.0f-4
    @_check abs(inv1.energy - inv0.energy) <= dg_tol * abs(inv0.energy)
    @_check abs(inv1.mass - inv0.mass) <= dg_tol * abs(inv0.mass)
    @_check abs(inv1.m_l2 - inv0.m_l2) <= dg_tol * abs(inv0.m_l2)
    @_check inv1.entropy > inv0.entropy

    _check_forwarddiff_jvp(model_sym, u, u_step, v, dt)
    return nothing
end

function _test_sdc_laws(::Type{T}) where {T <: AbstractFloat}
    mR, mZ = _make_mt_meshes(T, 5, 5)
    model_ideal = _make_model(mR, mZ, 2)
    u = _nontrivial_mt_state(model_ideal; phi_amp = convert(T, 0.02))
    v = _det_perturbation(model_ideal, 404)

    eta_fn = _TestSDCFn(:eta, convert(T, 1e-4), convert(T, 10.0))
    zetab_fn = _TestSDCFn(:zb, convert(T, 1e-4), zero(T))
    alpha_fn = _TestSDCFn(:alpha, convert(T, 2e-6), zero(T))
    zero_sdc = _TestSDCFn(:zero, zero(T), zero(T))

    closure_sym = StateDependentClosure(
        eta = eta_fn, zeta_b = zetab_fn, alpha = alpha_fn)
    @_check closure_sym.symmetrize === true
    @_check closure_sym == StateDependentClosure(eta_fn, zetab_fn, alpha_fn)
    @_check hash(closure_sym) == hash(StateDependentClosure(eta_fn, zetab_fn, alpha_fn))
    model_sym = _make_model(mR, mZ, 2; dissipation = closure_sym)

    closure_unsym = StateDependentClosure(
        eta = eta_fn, zeta_b = zero_sdc, alpha = zero_sdc; symmetrize = false)
    model_unsym = _make_model(mR, mZ, 2; dissipation = closure_unsym)
    _test_sdc_concrete(model_sym, model_unsym, model_ideal, u, v)

    # zeta_b-only branch (eta === nothing, alpha === nothing) at p = 2 and p = 1
    zb_only_fn = _TestSDCFn(:zb, convert(T, 5e-3), convert(T, 10.0))
    zb_sym = StateDependentClosure(zeta_b = zb_only_fn)
    zb_unsym = StateDependentClosure(zeta_b = zb_only_fn; symmetrize = false)
    for p_deg in (2, 1)
        m_id_p = p_deg == 2 ? model_ideal : _make_model(mR, mZ, p_deg)
        u_p = p_deg == 2 ? u : _nontrivial_mt_state(m_id_p; phi_amp = convert(T, 0.02))
        v_p = p_deg == 2 ? v : _det_perturbation(m_id_p, 405)
        m_zb_sym = _make_model(mR, mZ, p_deg; dissipation = zb_sym)
        m_zb_unsym = _make_model(mR, mZ, p_deg; dissipation = zb_unsym)
        _test_sdc_concrete(m_zb_sym, m_zb_unsym, m_id_p, u_p, v_p)
    end
    return nothing
end

@testset "StateDependentClosure" begin
    @testset "Validation, degree guard, all-nothing short-circuit, and negative coefficient guards" begin
        _test_sdc_validation(Float64)
        _test_sdc_validation(Float32)
    end
    @testset "T-even symmetrization, linear-in-Phi failing control, laws, DiscreteGradient, and JVP" begin
        _test_sdc_laws(Float64)
        _test_sdc_laws(Float32)
    end
end

# ---------------------------------------------------------------------------
# 4. ConvexDissipationPotential (SOL heat-flux limiter & custom potentials)
# ---------------------------------------------------------------------------
function _test_cdp_validation(::Type{T}) where {T <: AbstractFloat}
    mR, mZ = _make_mt_meshes(T, 5, 5)

    sol_kw = ConvexDissipationPotential(;
        kappa = convert(T, 0.02), alpha_fs = convert(T, 0.5))
    sol_pos = ConvexDissipationPotential(convert(T, 0.02), convert(T, 0.5))
    @_check eltype(sol_kw) === T && eltype(sol_pos) === T
    @_check sol_kw == sol_pos && hash(sol_kw) == hash(sol_pos)
    # The type parameters are the potential's and the gradient's types, not the precision, so
    # no ConvexDissipationPotential{T}(kappa, alpha_fs) form exists.
    _check_throws(
        r"^MethodError: no method matching \(?(Magnetohydrodynamics\.)?ConvexDissipationPotential\{",
        () -> ConvexDissipationPotential{T}(convert(T, 0.02), convert(T, 0.5)))

    re_k = r"^ArgumentError: ConvexDissipationPotential: kappa must be"
    _check_throws(re_k, () -> ConvexDissipationPotential(-convert(T, 0.01), convert(T, 0.5)))
    _check_throws(re_k, () -> ConvexDissipationPotential(T(NaN), convert(T, 0.5)))
    _check_throws(re_k, () -> ConvexDissipationPotential(true, convert(T, 0.5)))
    re_af = r"^ArgumentError: ConvexDissipationPotential: alpha_fs must be"
    _check_throws(re_af, () -> ConvexDissipationPotential(convert(T, 0.02), zero(T)))
    _check_throws(re_af, () -> ConvexDissipationPotential(convert(T, 0.02), -convert(T, 0.1)))
    _check_throws(re_af, () -> ConvexDissipationPotential(convert(T, 0.02), T(Inf)))
    _check_throws(re_af, () -> ConvexDissipationPotential(convert(T, 0.02), false))
    _check_throws(
        r"^ArgumentError: ConvexDissipationPotential: potential must be a callable",
        () -> ConvexDissipationPotential(1.0))
    _check_throws(
        r"^ArgumentError: ConvexDissipationPotential: gradient must be nothing or a callable",
        () -> ConvexDissipationPotential(
            _TestCustomPot(:quartic, convert(T, 0.01), convert(T, 0.02)); gradient = 1.0))

    re_g0 = r"^ArgumentError: ConvexDissipationPotential: gradient\(\(0, 0\), z\) must return a 2-tuple of finite Reals"
    for gmode in (:bool_ret, :nan_ret, :inf_ret)
        _check_throws(
            re_g0,
            () -> _make_model(
                mR, mZ, 2;
                dissipation = ConvexDissipationPotential(
                    _TestCustomPot(:quartic, convert(T, 0.01), convert(T, 0.02));
                    gradient = _TestCustomGrad{T}(gmode, one(T), one(T)))))
    end

    if T === Float32
        _check_throws(
            r"^ArgumentError: ConvexDissipationPotential: kappa overflows in Float32",
            () -> _make_model(
                mR, mZ, 2; dissipation = ConvexDissipationPotential(1e300, 0.5)))
        _check_throws(
            r"^ArgumentError: ConvexDissipationPotential: positive kappa underflows to zero in Float32",
            () -> _make_model(
                mR, mZ, 2; dissipation = ConvexDissipationPotential(1e-300, 0.5)))
        _check_throws(
            r"^ArgumentError: ConvexDissipationPotential: alpha_fs overflows in Float32",
            () -> _make_model(
                mR, mZ, 2; dissipation = ConvexDissipationPotential(0.02, 1e300)))
        _check_throws(
            r"^ArgumentError: ConvexDissipationPotential: alpha_fs underflows to zero in Float32",
            () -> _make_model(
                mR, mZ, 2; dissipation = ConvexDissipationPotential(0.02, 1e-300)))
    end

    m_zero = _make_model(
        mR, mZ, 2;
        dissipation = ConvexDissipationPotential(zero(T), convert(T, 0.5)))
    @_check m_zero.dissipation === nothing
    @_check m_zero.diss_work === nothing
    model_ideal = _make_model(mR, mZ, 2)
    u_z = _nontrivial_mt_state(model_ideal)
    v_z = _det_perturbation(model_ideal, 501)
    _check_zero_residual_match(m_zero, model_ideal, u_z, v_z; check_jvp = true)

    z_pt = (;
        R = convert(T, 10.0), Z = zero(T), m = convert(T, 150.0),
        stilde = convert(T, 50.0), varpi = zero(T), phi = zero(T),
        n = convert(T, 1.5), T = convert(T, 4.0))
    @_check iszero(sol_kw((zero(T), zero(T)), z_pt))
    q_fs = convert(T, 0.5) * z_pt.n * (z_pt.T * sqrt(z_pt.T))

    X_small = (convert(T, 1e-4), convert(T, -2e-4))
    JR_s, JZ_s = Magnetohydrodynamics._eval_potential_flux(sol_kw, X_small, z_pt)
    q0 = convert(T, 0.02) * z_pt.T * z_pt.T
    @_check isapprox(JR_s, q0 * X_small[1]; rtol = convert(T, 1e-4))
    @_check isapprox(JZ_s, q0 * X_small[2]; rtol = convert(T, 1e-4))

    X_big = (convert(T, 3e5), convert(T, 4e5))
    JR_b, JZ_b = Magnetohydrodynamics._eval_potential_flux(sol_kw, X_big, z_pt)
    J_mag = hypot(JR_b, JZ_b)
    @_check J_mag <= q_fs * (one(T) + convert(T, 8) * eps(T))
    @_check isapprox(J_mag, q_fs; rtol = convert(T, 1e-4))
    @_check sol_kw(X_big, z_pt) > zero(T)

    # Overflow-safe large-gradient rescaling (s > 1 branch avoids bx^2 overflow to Inf)
    X_huge = (sqrt(floatmax(T)) * convert(T, 100), zero(T))
    JR_h, JZ_h = Magnetohydrodynamics._eval_potential_flux(sol_kw, X_huge, z_pt)
    @_check isfinite(JR_h) && isfinite(JZ_h)
    @_check isapprox(JR_h, q_fs; rtol = convert(T, 1e-4))
    pot_h = sol_kw(X_huge, z_pt)
    @_check isfinite(pot_h) && isapprox(pot_h, q_fs * X_huge[1]; rtol = convert(T, 1e-4))
    dn_h = convert(T, 0.1)
    dT_h = convert(T, 0.2)
    JR_hj, JZ_hj, dJR_h, dJZ_h = Magnetohydrodynamics._sol_flux_jvp(
        sol_kw.potential, X_huge[1], X_huge[2], one(T), zero(T),
        z_pt.n, dn_h, z_pt.T, dT_h)
    dq_fs_h = q_fs * (dn_h / z_pt.n + convert(T, 1.5) * dT_h / z_pt.T)
    @_check isfinite(JR_hj) && isfinite(JZ_hj) && isfinite(dJR_h) && isfinite(dJZ_h)
    @_check isapprox(dJR_h, dq_fs_h; rtol = convert(T, 1e-4))
    @_check iszero(dJZ_h)

    # Overflow/underflow-safe SOL flux limiter at extreme X, small (n, T), and large T
    sol_bigb = ConvexDissipationPotential(;
        kappa = convert(T, 10.0), alpha_fs = convert(T, 0.01))
    z_bigb = (;
        R = convert(T, 10.0), Z = zero(T), m = convert(T, 100.0), stilde = convert(T, 10.0),
        varpi = zero(T), phi = zero(T), n = one(T), T = convert(T, 4.0))
    q_fs_bb = convert(T, 0.01) * z_bigb.n * (z_bigb.T * sqrt(z_bigb.T))
    X_fm2 = (floatmax(T) / convert(T, 2), zero(T))
    JR_bb, JZ_bb = Magnetohydrodynamics._eval_potential_flux(sol_bigb, X_fm2, z_bigb)
    @_check isfinite(JR_bb) && isfinite(JZ_bb) &&
            isapprox(JR_bb, q_fs_bb; rtol = convert(T, 1e-4))
    @_check isfinite(sol_bigb((floatmax(T) / convert(T, 4), zero(T)), z_bigb))
    _, _, dJR_bb, dJZ_bb = Magnetohydrodynamics._sol_flux_jvp(
        sol_bigb.potential, X_fm2[1], X_fm2[2], one(T), zero(T),
        z_bigb.n, convert(T, 0.1), z_bigb.T, convert(T, 0.2))
    @_check isfinite(dJR_bb) && isfinite(dJZ_bb)

    z_small = (;
        R = convert(T, 10.0), Z = zero(T), m = convert(T, 1e-8), stilde = zero(T),
        varpi = zero(T), phi = zero(T), n = convert(T, 1e-10), T = convert(T, 1e-5))
    q_fs_sm = convert(T, 0.5) * z_small.n * (z_small.T * sqrt(z_small.T))
    X_ext_sm = T === Float32 ? (1.0f35, 0.0f0) : (1.0e290, 0.0)
    JR_sm, JZ_sm = Magnetohydrodynamics._eval_potential_flux(sol_kw, X_ext_sm, z_small)
    @_check isfinite(JR_sm) && isfinite(JZ_sm) &&
            isapprox(JR_sm, q_fs_sm; rtol = convert(T, 1e-4))

    sol_c0 = ConvexDissipationPotential(;
        kappa = convert(T, 1e-12), alpha_fs = convert(T, 1e-12))
    z_c0 = (;
        R = convert(T, 10.0), Z = zero(T), m = convert(T, 1e-8), stilde = zero(T),
        varpi = zero(T), phi = zero(T), n = convert(T, 1e-12), T = convert(T, 1e-8))
    q_fs_c0 = convert(T, 1e-12) * z_c0.n * (z_c0.T * sqrt(z_c0.T))
    X_c0 = T === Float32 ? (1.0f30, 0.0f0) : (1.0e250, 0.0)
    JR_c0, JZ_c0 = Magnetohydrodynamics._eval_potential_flux(sol_c0, X_c0, z_c0)
    @_check isfinite(JR_c0) && isapprox(JR_c0, q_fs_c0; rtol = convert(T, 1e-4)) &&
            iszero(JZ_c0)

    T_big = T === Float32 ? 1.0f20 : 1.0e160
    z_bigT = (;
        R = convert(T, 10.0), Z = zero(T), m = convert(T, 100.0), stilde = zero(T),
        varpi = zero(T), phi = zero(T), n = one(T), T = T_big)
    JR_bT, JZ_bT = Magnetohydrodynamics._eval_potential_flux(sol_kw, (one(T), zero(T)), z_bigT)
    @_check isfinite(JR_bT) && iszero(JZ_bT)

    # Cold finite T_bg does not overflow inv(T)^2 to NaN on uniform equilibrium or positive blob
    T_cold = T === Float32 ? 1.0f-20 : 1.0e-160
    m_cold = _make_model(mR, mZ, 2; T_bg = T_cold, dissipation = sol_kw)
    u_cold = blob_metriplectic_mhd(m_cold; blobs = (), phi0 = zero(T))
    r_cold = Vector{T}(undef, state_length(m_cold))
    jv_cold = Vector{T}(undef, state_length(m_cold))
    residual!(r_cold, m_cold, u_cold)
    jvp!(jv_cold, m_cold, u_cold, ones(T, state_length(m_cold)))
    @_check all(isfinite, r_cold) && all(isfinite, jv_cold)

    u_cold_blob = blob_metriplectic_mhd(
        m_cold;
        blobs = ((convert(T, 10.0), zero(T), convert(T, 0.25), convert(T, 0.1),
            convert(T, 0.2) * T_cold),),
        phi0 = zero(T))
    r_cb = Vector{T}(undef, state_length(m_cold))
    jv_cb = Vector{T}(undef, state_length(m_cold))
    residual!(r_cb, m_cold, u_cold_blob)
    jvp!(jv_cb, m_cold, u_cold_blob, ones(T, state_length(m_cold)))
    @_check !any(isnan, r_cb) && all(isfinite, r_cb)
    @_check !any(isnan, jv_cb) && all(isfinite, jv_cb)

    # _SOLFluxLimiter hostile, non-power-of-2, subnormal, floatmax, Inf/NaN, and Dual checks
    _test_sol_limiter_extremes(T)

    # Scalar dual/hyperdual NaN propagation, IEEE hypot, scaled inv/div/sqrt/cbrt/log/pow/abs2
    SD = Magnetohydrodynamics._ScalarDual
    SD2 = Magnetohydrodynamics._ScalarDual2
    d1 = SD{T}(one(T), convert(T, 2))
    @_check max(d1, convert(T, 0.5)) === d1
    @_check min(d1, convert(T, 0.5)) === SD{T}(convert(T, 0.5), zero(T))
    @_check max(convert(T, 0.5), d1) === d1
    @_check min(convert(T, 0.5), d1) === SD{T}(convert(T, 0.5), zero(T))
    @_check sqrt(SD{T}(zero(T), zero(T))) === SD{T}(zero(T), zero(T))
    @_check SD{T}(zero(T), zero(T))^convert(T, 0.5) === SD{T}(zero(T), zero(T))
    @_check isnan(abs(SD{T}(T(NaN), one(T))).val)
    @_check isnan(min(SD{T}(T(NaN), one(T)), one(T)).val)
    @_check isnan(max(SD{T}(T(NaN), one(T)), one(T)).val)
    @_check isnan(min(one(T), SD{T}(T(NaN), one(T))).val)
    @_check isnan(max(one(T), SD{T}(T(NaN), one(T))).val)
    @_check isfinite(inv(SD{T}(floatmin(T), zero(T))).deriv)
    p0_sd = SD{T}(zero(T), zero(T))^SD{T}(one(T), one(T))
    @_check iszero(p0_sd.val) && iszero(p0_sd.deriv)
    h_sd = hypot(SD{T}(convert(T, 3), one(T)), convert(T, 4))
    @_check isapprox(h_sd.val, convert(T, 5); rtol = convert(T, 8) * eps(T))
    @_check isapprox(h_sd.deriv, convert(T, 0.6); rtol = convert(T, 8) * eps(T))
    h_in_sd = hypot(SD{T}(T(Inf), zero(T)), SD{T}(T(NaN), one(T)))
    @_check h_in_sd.val == T(Inf) && iszero(h_in_sd.deriv)
    @_check hypot(SD{T}(T(NaN), one(T)), SD{T}(-T(Inf), convert(T, 2))).val == T(Inf)
    @_check isnan(hypot(SD{T}(one(T), zero(T)), SD{T}(T(NaN), one(T))).val)
    @_check isnan(hypot(SD{T}(T(NaN), one(T)), SD{T}(one(T), zero(T))).val)

    d2 = SD2{T}(one(T), convert(T, 2), convert(T, 3), convert(T, 4))
    @_check max(d2, convert(T, 0.5)) === d2
    @_check min(d2, convert(T, 0.5)) === SD2{T}(convert(T, 0.5), zero(T), zero(T), zero(T))
    @_check sqrt(SD2{T}(zero(T), zero(T), zero(T), zero(T))) ===
            SD2{T}(zero(T), zero(T), zero(T), zero(T))
    @_check isnan(abs(SD2{T}(T(NaN), one(T), one(T), zero(T))).val)
    @_check isnan(min(SD2{T}(T(NaN), one(T), one(T), zero(T)), one(T)).val)
    @_check isnan(max(SD2{T}(T(NaN), one(T), one(T), zero(T)), one(T)).val)
    @_check isfinite(inv(SD2{T}(floatmin(T), zero(T), zero(T), zero(T))).d12)
    @_check isfinite(log(SD2{T}(floatmin(T), zero(T), zero(T), zero(T))).d12)
    x_sm = T === Float32 ? 1.0f-15 : 1.0e-110
    q_sm = SD2{T}(x_sm, one(T), zero(T), zero(T)) / SD2{T}(x_sm, zero(T), zero(T), zero(T))
    @_check isfinite(q_sm.d12) && iszero(q_sm.d12)
    h0_sd2 = hypot(
        SD2{T}(zero(T), one(T), one(T), zero(T)), SD2{T}(zero(T), zero(T), zero(T), zero(T)))
    @_check isfinite(h0_sd2.d1) && isfinite(h0_sd2.d2) && isfinite(h0_sd2.d12)
    x_hi = T === Float32 ? 1.0f20 : 1.0e160
    h_hi = hypot(
        SD2{T}(x_hi, one(T), one(T), zero(T)), SD2{T}(zero(T), zero(T), zero(T), zero(T)))
    @_check isfinite(h_hi.val) && h_hi.val == x_hi && h_hi.d1 == one(T) &&
            h_hi.d2 == one(T) && iszero(h_hi.d12)
    h_in_sd2 = hypot(
        SD2{T}(T(Inf), zero(T), zero(T), zero(T)),
        SD2{T}(T(NaN), one(T), one(T), zero(T)))
    @_check h_in_sd2.val == T(Inf) && iszero(h_in_sd2.d1) && iszero(h_in_sd2.d2) &&
            iszero(h_in_sd2.d12)
    @_check isnan(hypot(
        SD2{T}(one(T), zero(T), zero(T), zero(T)),
        SD2{T}(T(NaN), one(T), one(T), zero(T))).val)

    _test_scalardual_extremes(T, mR, mZ)

    # End-to-end NaN propagation in custom ConvexDissipationPotential using abs(z.varpi)
    mod_abs_ad = _make_model(
        mR, mZ, 2;
        dissipation = ConvexDissipationPotential(_TestCustomPot(:abs_varpi, convert(T, 0.01), zero(T))))
    mod_abs_gr = _make_model(
        mR, mZ, 2;
        dissipation = ConvexDissipationPotential(
            _TestCustomPot(:abs_varpi, convert(T, 0.01), zero(T));
            gradient = _TestCustomGrad{T}(:abs_varpi, convert(T, 0.01), zero(T))))
    u_abs = blob_metriplectic_mhd(mod_abs_ad; phi0 = zero(T))
    field_view(u_abs, mod_abs_ad.layout, :varpi)[1] = T(NaN)
    r_abs_ad = similar(u_abs)
    r_abs_gr = similar(u_abs)
    jv_abs_gr = similar(u_abs)
    residual!(r_abs_ad, mod_abs_ad, u_abs)
    residual!(r_abs_gr, mod_abs_gr, u_abs)
    jvp!(jv_abs_gr, mod_abs_gr, u_abs, ones(T, state_length(mod_abs_gr)))
    @_check any(isnan, field_view(r_abs_ad, mod_abs_ad.layout, :stilde))
    @_check any(isnan, field_view(r_abs_gr, mod_abs_gr.layout, :stilde))
    @_check any(isnan, field_view(jv_abs_gr, mod_abs_gr.layout, :stilde))

    # End-to-end ConvexDissipationPotential hypot JVP vs ForwardDiff
    m_hyp = _make_model(
        mR, mZ, 2;
        dissipation = ConvexDissipationPotential(
            _TestCustomPot(:hypot, convert(T, 0.015), convert(T, 1.5))))
    u_hyp = _nontrivial_mt_state(m_hyp)
    v_hyp = _det_perturbation(m_hyp, 511)
    _check_forwarddiff_jvp(m_hyp, u_hyp, u_hyp, v_hyp, convert(T, 0.02))

    # 1x1 minimal-mesh ConvexDissipationPotential residual!/jvp!/dg_residual!/dg_jvp! + ForwardDiff
    mR1, mZ1 = _make_mt_meshes(T, 1, 1)
    m_1x1 = _make_model(mR1, mZ1, 2; dissipation = sol_kw)
    u_1x1 = _nontrivial_mt_state(m_1x1)
    v_1x1 = _det_perturbation(m_1x1, 513)
    r_1x1 = Vector{T}(undef, state_length(m_1x1))
    jv_1x1 = Vector{T}(undef, state_length(m_1x1))
    residual!(r_1x1, m_1x1, u_1x1)
    jvp!(jv_1x1, m_1x1, u_1x1, v_1x1)
    @_check all(isfinite, r_1x1) && all(isfinite, jv_1x1)
    _check_forwarddiff_jvp(m_1x1, u_1x1, u_1x1, v_1x1, convert(T, 0.02))
end

function _sol_bf_ref(kappa, alpha_fs, XR, XZ, dXR, dXZ, nv, dnv, Tv, dTv)
    k = big(kappa)
    a = big(alpha_fs)
    n = big(nv)
    Tp = big(Tv)
    xr = big(XR)
    xz = big(XZ)
    dxr = big(dXR)
    dxz = big(dXZ)
    dn = big(dnv)
    dTp = big(dTv)
    beta = (k * sqrt(Tp)) / (a * n)
    u = hypot(beta * xr, beta * xz)
    D = hypot(big(1), u)
    pot = (k * Tp^2 * (xr^2 + xz^2)) / (D + big(1))
    invD = inv(D)
    jr = (k * Tp^2 * invD) * xr
    jz = (k * Tp^2 * invD) * xz
    eta2 = invD^2
    hat_uR = (beta * xr) * invD
    hat_uZ = (beta * xz) * invD
    hat_u2 = hat_uR^2 + hat_uZ^2
    dlog_J = hat_u2 * (dn / n) + (big(3) / 2 + eta2 / 2) * (dTp / Tp)
    dX_eff_R = dxr * (eta2 + hat_uZ^2) - (hat_uR * hat_uZ) * dxz
    dX_eff_Z = dxz * (eta2 + hat_uR^2) - (hat_uR * hat_uZ) * dxr
    djr = dlog_J * jr + (k * Tp^2 * invD) * dX_eff_R
    djz = dlog_J * jz + (k * Tp^2 * invD) * dX_eff_Z
    return pot, jr, jz, djr, djz
end

function _test_sol_limiter_extremes(::Type{T}) where {T <: AbstractFloat}
    MHD = Magnetohydrodynamics
    sol = ConvexDissipationPotential(; kappa = convert(T, 0.02), alpha_fs = convert(T, 0.5))
    z_mk(nv, Tv) = (;
        R = convert(T, 10), Z = zero(T), m = convert(T, 100), stilde = zero(T),
        varpi = zero(T), phi = zero(T), n = nv, T = Tv)
    z_std = z_mk(one(T), convert(T, 4.0))
    q_fs_std = convert(T, 0.5) * z_std.n * (z_std.T * sqrt(z_std.T))

    # 1. X = (+Inf, 0), (-Inf, 0), (Inf, Inf) with potential, flux, and JVP (zero and nonzero dn, dT)
    for (XR, XZ, uR0, uZ0) in (
        (T(Inf), zero(T), one(T), zero(T)),
        (-T(Inf), zero(T), -one(T), zero(T)),
        (T(Inf), T(Inf), inv(sqrt(convert(T, 2))), inv(sqrt(convert(T, 2))))
    )
        @_check sol((XR, XZ), z_std) == T(Inf)
        JR, JZ = MHD._eval_potential_flux(sol, (XR, XZ), z_std)
        @_check isfinite(JR) && isapprox(JR, q_fs_std * uR0; rtol = convert(T, 8) * eps(T))
        @_check isfinite(JZ) && isapprox(JZ, q_fs_std * uZ0; rtol = convert(T, 8) * eps(T))
        JR0, JZ0, dJR0, dJZ0 = MHD._sol_flux_jvp(
            sol.potential, XR, XZ, one(T), -one(T), z_std.n, zero(T), z_std.T, zero(T))
        @_check isapprox(JR0, q_fs_std * uR0; rtol = convert(T, 8) * eps(T))
        @_check isapprox(JZ0, q_fs_std * uZ0; rtol = convert(T, 8) * eps(T))
        @_check isfinite(dJR0) && iszero(dJR0) && isfinite(dJZ0) && iszero(dJZ0)
        dn_v, dT_v = convert(T, 0.3), convert(T, 0.7)
        _, _, dJR1, dJZ1 = MHD._sol_flux_jvp(
            sol.potential, XR, XZ, one(T), -one(T), z_std.n, dn_v, z_std.T, dT_v)
        dlog = dn_v / z_std.n + convert(T, 1.5) * dT_v / z_std.T
        @_check isapprox(dJR1, dlog * q_fs_std * uR0; rtol = convert(T, 16) * eps(T))
        @_check isapprox(dJZ1, dlog * q_fs_std * uZ0; rtol = convert(T, 16) * eps(T))
    end

    # 2. Tv = Inf, nv = Inf (D = 1), kappa = 0, NaN / non-positive guards
    z_Tinf = z_mk(one(T), T(Inf))
    @_check sol((one(T), zero(T)), z_Tinf) == T(Inf)
    JR_ti, JZ_ti = MHD._eval_potential_flux(sol, (one(T), zero(T)), z_Tinf)
    @_check JR_ti == T(Inf) && iszero(JZ_ti)
    JR_tni, JZ_tni = MHD._eval_potential_flux(sol, (-one(T), zero(T)), z_Tinf)
    @_check JR_tni == -T(Inf) && iszero(JZ_tni)
    @_check iszero(sol((zero(T), zero(T)), z_Tinf))

    z_ninf = z_mk(T(Inf), convert(T, 4.0))
    @_check isapprox(
        sol((convert(T, 3.0), convert(T, -4.0)), z_ninf),
        convert(T, 0.5) * convert(T, 0.02) * convert(T, 16.0) * convert(T, 25.0);
        rtol = convert(T, 8) * eps(T))
    JR_ni, JZ_ni, dJR_ni, dJZ_ni = MHD._sol_flux_jvp(
        sol.potential, convert(T, 3.0), convert(T, -4.0), convert(T, 0.5), convert(T, -0.2),
        T(Inf), one(T), convert(T, 4.0), convert(T, 0.4))
    kT2_ni = convert(T, 0.02) * convert(T, 16.0)
    @_check isapprox(JR_ni, kT2_ni * convert(T, 3.0); rtol = convert(T, 8) * eps(T))
    @_check isapprox(JZ_ni, kT2_ni * convert(T, -4.0); rtol = convert(T, 8) * eps(T))
    @_check isapprox(
        dJR_ni, kT2_ni *
                (convert(T, 0.5) + convert(T, 2.0) * convert(T, 0.1) * convert(T, 3.0));
        rtol = convert(T, 16) * eps(T))
    @_check isapprox(
        dJZ_ni, kT2_ni *
                (convert(T, -0.2) + convert(T, 2.0) * convert(T, 0.1) * convert(T, -4.0));
        rtol = convert(T, 16) * eps(T))

    # nv = Inf with sX = Inf
    @_check sol((T(Inf), zero(T)), z_ninf) == T(Inf)
    JR_nis, JZ_nis, dJR_nis, dJZ_nis = MHD._sol_flux_jvp(
        sol.potential, T(Inf), zero(T), one(T), zero(T),
        T(Inf), zero(T), convert(T, 4.0), zero(T))
    @_check JR_nis == T(Inf) && iszero(JZ_nis) && isnan(dJR_nis) && iszero(dJZ_nis)
    JR_nis2, JZ_nis2, dJR_nis2, dJZ_nis2 = MHD._sol_flux_jvp(
        sol.potential, -T(Inf), T(Inf), one(T), one(T),
        T(Inf), zero(T), convert(T, 4.0), zero(T))
    @_check JR_nis2 == -T(Inf) && JZ_nis2 == T(Inf) && isnan(dJR_nis2) && isnan(dJZ_nis2)

    sol_k0 = ConvexDissipationPotential(zero(T), convert(T, 0.5))
    @_check iszero(sol_k0((T(Inf), zero(T)), z_std))
    @_check MHD._eval_potential_flux(sol_k0, (T(Inf), zero(T)), z_std) == (zero(T), zero(T))
    @_check MHD._sol_flux_jvp(
        sol_k0.potential, T(Inf), zero(T), one(T), zero(T), one(T), one(T), convert(T, 4.0), one(T)) ==
            (zero(T), zero(T), zero(T), zero(T))

    for z_bad in (z_mk(one(T), T(NaN)), z_mk(one(T), -one(T)), z_mk(-one(T), one(T)))
        @_check isnan(sol((one(T), zero(T)), z_bad))
        @_check all(isnan, MHD._eval_potential_flux(sol, (one(T), zero(T)), z_bad))
        @_check all(isnan,
            MHD._sol_flux_jvp(
                sol.potential, one(T), zero(T), one(T), zero(T), z_bad.n, zero(T), z_bad.T, zero(T)))
    end
    @_check isnan(sol((T(NaN), zero(T)), z_std))
    @_check all(isnan, MHD._eval_potential_flux(sol, (zero(T), T(NaN)), z_std))

    # 3. Non-power-of-2 1e+-8 factors, subnormal/floatmin, and near-floatmax against BigFloat
    sol_np2 = ConvexDissipationPotential(; kappa = convert(T, 0.03), alpha_fs = convert(T, 0.7))
    np2_cases = (
        (convert(T, 3.1e-8), convert(T, -4.7e-8), convert(T, 1.3), convert(T, 2.7)),
        (convert(T, 3.1e8), convert(T, -4.7e8), convert(T, 1.3), convert(T, 2.7)),
        (convert(T, 3.1e-8), convert(T, -4.7e-8), convert(T, 1.3e-8), convert(T, 2.7e-8)),
        (convert(T, 3.1e8), convert(T, -4.7e8), convert(T, 1.3e8), convert(T, 2.7e8)),
        (nextfloat(zero(T)), zero(T), one(T), convert(T, 2.7)),
        (floatmin(T), -floatmin(T), convert(T, 1.3), convert(T, 2.7)),
        (convert(T, 0.8) * floatmax(T), zero(T), convert(T, 1.3), convert(T, 2.7))
    )
    for (XR, XZ, nv, Tv) in np2_cases
        dXR, dXZ, dnv, dTv = convert(T, 0.37), convert(T, -0.61),
        convert(T, 0.13) * nv, convert(T, 0.29) * Tv
        pot = sol_np2((XR, XZ), z_mk(nv, Tv))
        JR, JZ = MHD._eval_potential_flux(sol_np2, (XR, XZ), z_mk(nv, Tv))
        JRj, JZj, dJR, dJZ = MHD._sol_flux_jvp(
            sol_np2.potential, XR, XZ, dXR, dXZ, nv, dnv, Tv, dTv)
        pot_r, jr_r, jz_r, djr_r, djz_r = _sol_bf_ref(
            sol_np2.potential.kappa, sol_np2.potential.alpha_fs, XR, XZ, dXR, dXZ, nv, dnv, Tv, dTv)
        if isfinite(T(pot_r))
            @_check isapprox(pot, T(pot_r); rtol = convert(T, 32) * eps(T), atol = floatmin(T))
        end
        @_check isapprox(JR, T(jr_r); rtol = convert(T, 32) * eps(T), atol = floatmin(T))
        @_check isapprox(JZ, T(jz_r); rtol = convert(T, 32) * eps(T), atol = floatmin(T))
        @_check JRj == JR && JZj == JZ
        if isfinite(T(djr_r)) && isfinite(T(djz_r))
            @_check isapprox(dJR, T(djr_r); rtol = convert(T, 64) * eps(T), atol = floatmin(T))
            @_check isapprox(dJZ, T(djz_r); rtol = convert(T, 64) * eps(T), atol = floatmin(T))
        end
    end

    # 4. Extreme opposite-exponent scaling (eta^2, dX/sX, Tv*dX, q_fs overflow/underflow)
    # 4a. eta2 underflow when true dJR = q_fs * eta^2 / |X| is normal
    kap_e2, alp_e2, xr_e2, nv_e2, tv_e2 = T === Float32 ?
                                          (1.0f25, 1.0f10, 1.0f-7, 1.0f-5, 1.0f20) :
                                          (1.0e180, 1.0e80, 1.0e-50, 1.0e-40, 1.0e140)
    lim_e2 = ConvexDissipationPotential(kap_e2, alp_e2)
    _, _, dJR_e2, _ = MHD._sol_flux_jvp(
        lim_e2.potential, xr_e2, zero(T), one(T), zero(T), nv_e2, zero(T), tv_e2, zero(T))
    _, _, _, dJR_e2_ref, _ = _sol_bf_ref(
        kap_e2, alp_e2, xr_e2, zero(T), one(T), zero(T), nv_e2, zero(T), tv_e2, zero(T))
    @_check isfinite(dJR_e2) &&
            isapprox(dJR_e2, T(dJR_e2_ref); rtol = convert(T, 32) * eps(T))

    # 4b. dX_eff_Z / sX underflow before multiplying q_fs / D_scaled
    kap_dx, alp_dx, xr_dx, dxz_dx, tv_dx = T === Float32 ?
                                           (1.0f0, 1.0f0, 1.0f35, 1.0f-12, 1.0f20) :
                                           (1.0, 1.0, 1.0e260, 1.0e-100, 1.0e160)
    lim_dx = ConvexDissipationPotential(kap_dx, alp_dx)
    _, _, _, dJZ_dx = MHD._sol_flux_jvp(
        lim_dx.potential, xr_dx, zero(T), zero(T), dxz_dx, one(T), zero(T), tv_dx, zero(T))
    _, _, _, _, dJZ_dx_ref = _sol_bf_ref(
        kap_dx, alp_dx, xr_dx, zero(T), zero(T), dxz_dx, one(T), zero(T), tv_dx, zero(T))
    @_check isfinite(dJZ_dx) &&
            isapprox(dJZ_dx, T(dJZ_dx_ref); rtol = convert(T, 32) * eps(T))

    # 4c. tau <= 1 and sX == 0 where Tv * dXR overflows while kappa * Tv^2 * dXR is finite
    kap_a, alp_a, nv_a, tv_a, xr_a, dxr_a = T === Float32 ?
                                            (
        1.0f-30, 1.0f-5, 1.0f10, 1.0f20, 1.0f10, 1.0f20) :
                                            (
        1.0e-200, 1.0e-50, 1.0e50, 1.0e160, 1.0e50, 1.0e160)
    lim_a = ConvexDissipationPotential(kap_a, alp_a)
    _, _, djr_a, djz_a = MHD._sol_flux_jvp(
        lim_a.potential, xr_a, zero(T), dxr_a, zero(T), nv_a, zero(T), tv_a, zero(T))
    _, _, _, djr_a_ref, _ = _sol_bf_ref(
        kap_a, alp_a, xr_a, zero(T), dxr_a, zero(T), nv_a, zero(T), tv_a, zero(T))
    @_check isfinite(djr_a) &&
            isapprox(djr_a, T(djr_a_ref); rtol = convert(T, 32) * eps(T)) &&
            iszero(djz_a)
    _, _, djr_0, djz_0 = MHD._sol_flux_jvp(
        lim_a.potential, zero(T), zero(T), dxr_a, zero(T), nv_a, zero(T), tv_a, zero(T))
    _, _, _, djr_0_ref, _ = _sol_bf_ref(
        kap_a, alp_a, zero(T), zero(T), dxr_a, zero(T), nv_a, zero(T), tv_a, zero(T))
    @_check isfinite(djr_0) &&
            isapprox(djr_0, T(djr_0_ref); rtol = convert(T, 32) * eps(T)) &&
            iszero(djz_0)

    # 4d. tau <= 1 with underflowing beta, overflowing q_fs and Tv * sX
    kap_c, alp_c, tv_c, xr_c = T === Float32 ?
                               (1.0f-35, 1.0f20, 1.0f25, 1.0f20) :
                               (1.0e-250, 1.0e200, 1.0e200, 1.0e150)
    lim_c = ConvexDissipationPotential(kap_c, alp_c)
    jr_c, jz_c, djr_c, djz_c = MHD._sol_flux_jvp(
        lim_c.potential, xr_c, zero(T), one(T), zero(T), one(T), zero(T), tv_c, zero(T))
    _, jr_c_ref, _, djr_c_ref, _ = _sol_bf_ref(
        kap_c, alp_c, xr_c, zero(T), one(T), zero(T), one(T), zero(T), tv_c, zero(T))
    @_check isfinite(jr_c) && isapprox(jr_c, T(jr_c_ref); rtol = convert(T, 32) * eps(T)) &&
            iszero(jz_c)
    @_check isfinite(djr_c) &&
            isapprox(djr_c, T(djr_c_ref); rtol = convert(T, 32) * eps(T)) &&
            iszero(djz_c)

    # 4e. q_fs double-overflow and double-underflow
    kap_d, alp_d, nv_d, tv_d = T === Float32 ?
                               (1.0f20, 1.0f13, 1.0f-30, 1.0f26) :
                               (1.0e100, 1.0e100, 1.0e-200, 1.0e220)
    lim_d = ConvexDissipationPotential(kap_d, alp_d)
    pot_d = lim_d((one(T), zero(T)), z_mk(nv_d, tv_d))
    jr_d, jz_d = MHD._eval_potential_flux(lim_d, (one(T), zero(T)), z_mk(nv_d, tv_d))
    pot_d_ref, jr_d_ref, _, _, _ = _sol_bf_ref(
        kap_d, alp_d, one(T), zero(T), zero(T), zero(T), nv_d, zero(T), tv_d, zero(T))
    @_check isfinite(pot_d) && isapprox(pot_d, T(pot_d_ref); rtol = convert(T, 32) * eps(T))
    @_check isfinite(jr_d) && isapprox(jr_d, T(jr_d_ref); rtol = convert(T, 32) * eps(T)) &&
            iszero(jz_d)

    kap_qu, alp_qu, nv_qu, tv_qu, xr_qu = T === Float32 ?
                                          (1.0f0, 1.0f-15, 1.0f35, 1.0f-30, 1.0f30) :
                                          (1.0, 1.0e-120, 1.0e260, 1.0e-200, 1.0e200)
    lim_qu = ConvexDissipationPotential(kap_qu, alp_qu)
    jr_qu, _ = MHD._eval_potential_flux(lim_qu, (xr_qu, zero(T)), z_mk(nv_qu, tv_qu))
    _, jr_qu_ref, _, _, _ = _sol_bf_ref(
        kap_qu, alp_qu, xr_qu, zero(T), zero(T), zero(T), nv_qu, zero(T), tv_qu, zero(T))
    @_check isfinite(jr_qu) && isapprox(jr_qu, T(jr_qu_ref); rtol = convert(T, 32) * eps(T))
    # Saturated twin where q_fs itself avoids double-underflow in (m, e) (tau >> 1 -> JR ≈ q_fs)
    kap_qus = T === Float32 ? 1.0f10 : 1.0e80
    lim_qus = ConvexDissipationPotential(kap_qus, alp_qu)
    jr_qus, _ = MHD._eval_potential_flux(lim_qus, (xr_qu, zero(T)), z_mk(nv_qu, tv_qu))
    _, jr_qus_ref, _, _, _ = _sol_bf_ref(
        kap_qus, alp_qu, xr_qu, zero(T), zero(T), zero(T), nv_qu, zero(T), tv_qu, zero(T))
    @_check isfinite(jr_qus) &&
            isapprox(jr_qus, T(jr_qus_ref); rtol = convert(T, 32) * eps(T))

    # 4f. XR = XZ = 0.8 * floatmax(T) (hypot(XR, XZ) overflows while potential is finite)
    kap_e, alp_e, nv_e, tv_e = T === Float32 ?
                               (3.0f-29, 1.0f-10, 1.0f10, 1.0f-20) :
                               (5.0e-299, 1.0e-10, 1.0e10, 1.0e-20)
    xr_e = convert(T, 0.8) * floatmax(T)
    lim_e = ConvexDissipationPotential(kap_e, alp_e)
    pot_e = lim_e((xr_e, xr_e), z_mk(nv_e, tv_e))
    pot_e_ref, _, _, _, _ = _sol_bf_ref(
        kap_e, alp_e, xr_e, xr_e, zero(T), zero(T), nv_e, zero(T), tv_e, zero(T))
    @_check isfinite(pot_e) && isapprox(pot_e, T(pot_e_ref); rtol = convert(T, 32) * eps(T))

    # 4g. tau > 1 with small dXZ / large XR
    kap_f, alp_f, xr_f, dxz_f = T === Float32 ?
                                (1.0f20, 1.0f30, 1.0f30, 1.0f-20) :
                                (1.0e200, 1.0e200, 1.0e200, 1.0e-150)
    lim_f = ConvexDissipationPotential(kap_f, alp_f)
    _, _, _, djz_f = MHD._sol_flux_jvp(
        lim_f.potential, xr_f, zero(T), zero(T), dxz_f, one(T), zero(T), one(T), zero(T))
    _, _, _, _, djz_f_ref = _sol_bf_ref(
        kap_f, alp_f, xr_f, zero(T), zero(T), dxz_f, one(T), zero(T), one(T), zero(T))
    @_check isfinite(djz_f) && isapprox(djz_f, T(djz_f_ref); rtol = convert(T, 32) * eps(T))

    # 4h. Extreme |XR| / |XZ| ratio (Fourier, saturated, JVP cross terms, Tv = Inf)
    kap_rf, alp_rf, x_big, x_sm = T === Float32 ?
                                  (1.0f-10, 1.0f30, 1.0f30, 1.0f-20) :
                                  (1.0e-50, 1.0e200, 1.0e200, 1.0e-150)
    lim_rf = ConvexDissipationPotential(kap_rf, alp_rf)
    for (xr_r, xz_r) in ((x_big, x_sm), (x_sm, x_big), (-x_big, -x_sm))
        jr_rf, jz_rf = MHD._eval_potential_flux(lim_rf, (xr_r, xz_r), z_mk(one(T), one(T)))
        _, jr_rf_ref, jz_rf_ref, _, _ = _sol_bf_ref(
            kap_rf, alp_rf, xr_r, xz_r, zero(T), zero(T), one(T), zero(T), one(T), zero(T))
        @_check isapprox(jr_rf, T(jr_rf_ref); rtol = convert(T, 32) * eps(T))
        @_check isapprox(jz_rf, T(jz_rf_ref); rtol = convert(T, 32) * eps(T))
    end
    kap_rs, alp_rs = T === Float32 ? (1.0f0, 1.0f25) : (1.0, 1.0e180)
    lim_rs = ConvexDissipationPotential(kap_rs, alp_rs)
    for (xr_r, xz_r) in ((x_big, x_sm), (x_sm, x_big), (-x_big, -x_sm))
        for (dxr_r, dxz_r) in ((x_big, zero(T)), (zero(T), x_big))
            jr_rs, jz_rs, djr_rs, djz_rs = MHD._sol_flux_jvp(
                lim_rs.potential, xr_r, xz_r, dxr_r, dxz_r, one(T), zero(T), one(T), zero(T))
            _, jr_rs_ref, jz_rs_ref, djr_rs_ref, djz_rs_ref = _sol_bf_ref(
                kap_rs, alp_rs, xr_r, xz_r, dxr_r, dxz_r, one(T), zero(T), one(T), zero(T))
            @_check isapprox(jr_rs, T(jr_rs_ref); rtol = convert(T, 32) * eps(T))
            @_check isapprox(jz_rs, T(jz_rs_ref); rtol = convert(T, 32) * eps(T))
            @_check isapprox(djr_rs, T(djr_rs_ref); rtol = convert(T, 32) * eps(T))
            @_check isapprox(djz_rs, T(djz_rs_ref); rtol = convert(T, 32) * eps(T))
        end
    end
    jr_ti_r, jz_ti_r = MHD._eval_potential_flux(lim_rs, (x_big, x_sm), z_mk(one(T), T(Inf)))
    @_check jr_ti_r == T(Inf) && jz_ti_r == T(Inf)
    jr_ti_s, jz_ti_s = MHD._eval_potential_flux(lim_rs, (x_sm, x_big), z_mk(one(T), T(Inf)))
    @_check jr_ti_s == T(Inf) && jz_ti_s == T(Inf)
    jr_ti_n, jz_ti_n = MHD._eval_potential_flux(lim_rs, (-x_big, -x_sm), z_mk(one(T), T(Inf)))
    @_check jr_ti_n == -T(Inf) && jz_ti_n == -T(Inf)
    jr_ti_j, jz_ti_j, djr_ti_j, djz_ti_j = MHD._sol_flux_jvp(
        lim_rs.potential, x_big, zero(T), one(T), zero(T), one(T), zero(T), T(Inf), zero(T))
    @_check jr_ti_j == T(Inf) && iszero(jz_ti_j) && isnan(djr_ti_j) && iszero(djz_ti_j)
    jr_ti_j2, jz_ti_j2, djr_ti_j2, djz_ti_j2 = MHD._sol_flux_jvp(
        lim_rs.potential, x_big, x_sm, zero(T), zero(T), one(T), zero(T), T(Inf), zero(T))
    @_check jr_ti_j2 == T(Inf) && jz_ti_j2 == T(Inf) && iszero(djr_ti_j2) &&
            iszero(djz_ti_j2)
    jr_ti_inf, jz_ti_inf = MHD._eval_potential_flux(lim_rs, (T(Inf), one(T)), z_mk(one(T), T(Inf)))
    @_check jr_ti_inf == T(Inf) && iszero(jz_ti_inf)

    # 5. ForwardDiff.Dual fallback path (tau == 0, tau < 1, tau > 1)
    for (xr0, xz0) in (
        (zero(T), zero(T)),
        (convert(T, 1e-3), convert(T, -2e-3)),
        (convert(T, 3e5), convert(T, -4e5))
    )
        dxr0, dxz0, dn0, dT0 = convert(T, 0.3), convert(T, -0.7), convert(T, 0.1),
        convert(T, 0.2)
        jr_j, jz_j, djr_j, djz_j = MHD._sol_flux_jvp(
            sol.potential, xr0, xz0, dxr0, dxz0, z_std.n, dn0, z_std.T, dT0)
        djr_fd = ForwardDiff.derivative(
            t -> MHD._eval_potential_flux(
                sol, (xr0 + t * dxr0, xz0 + t * dxz0),
                z_mk(z_std.n + t * dn0, z_std.T + t * dT0))[1],
            zero(T))
        djz_fd = ForwardDiff.derivative(
            t -> MHD._eval_potential_flux(
                sol, (xr0 + t * dxr0, xz0 + t * dxz0),
                z_mk(z_std.n + t * dn0, z_std.T + t * dT0))[2],
            zero(T))
        @_check isapprox(djr_j, djr_fd; rtol = convert(T, 8) * eps(T), atol = convert(T, 8) *
                                                                              eps(T))
        @_check isapprox(djz_j, djz_fd; rtol = convert(T, 8) * eps(T), atol = convert(T, 8) *
                                                                              eps(T))
        dpot_fd = ForwardDiff.derivative(
            t -> sol((xr0 + t * dxr0, xz0 + t * dxz0), z_std), zero(T))
        @_check isapprox(
            dpot_fd, jr_j * dxr0 + jz_j * dxz0;
            rtol = convert(T, 8) * eps(T), atol = convert(T, 8) * eps(T))
    end
    return nothing
end

function _test_scalardual_extremes(::Type{T}, mR, mZ) where {T <: AbstractFloat}
    MHD = Magnetohydrodynamics
    SD = MHD._ScalarDual
    SD2 = MHD._ScalarDual2

    # 1. Base.:^ zero-base, constant b in {0, 1, 2}, variable b, n < 0, and extreme a^b
    p0_sd_0 = SD{T}(zero(T), one(T))^zero(T)
    @_check p0_sd_0.val == one(T) && iszero(p0_sd_0.deriv)
    pnan_sd_0 = SD{T}(T(NaN), one(T))^zero(T)
    @_check pnan_sd_0.val == one(T) && iszero(pnan_sd_0.deriv)
    p0_sd_1 = SD{T}(zero(T), convert(T, 2))^one(T)
    @_check iszero(p0_sd_1.val) && p0_sd_1.deriv == convert(T, 2)
    p0_sd_2 = SD{T}(zero(T), convert(T, 3))^convert(T, 2)
    @_check iszero(p0_sd_2.val) && iszero(p0_sd_2.deriv)
    p_0_11 = SD{T}(zero(T), one(T))^SD{T}(one(T), one(T))
    @_check iszero(p_0_11.val) && p_0_11.deriv == one(T)
    p_0_01 = SD{T}(zero(T), zero(T))^SD{T}(zero(T), one(T))
    @_check p_0_01.val == one(T) && p_0_01.deriv == -T(Inf)
    p_0_m1 = SD{T}(zero(T), one(T))^SD{T}(-one(T), zero(T))
    @_check p_0_m1.val == T(Inf) && p_0_m1.deriv == -T(Inf)

    a0 = SD2{T}(zero(T), one(T), one(T), zero(T))
    p2_0 = a0^zero(T)
    @_check p2_0.val == one(T) && iszero(p2_0.d1) && iszero(p2_0.d2) && iszero(p2_0.d12)
    p2_nan0 = SD2{T}(T(NaN), one(T), one(T), zero(T))^zero(T)
    @_check p2_nan0.val == one(T) && iszero(p2_nan0.d1) && iszero(p2_nan0.d2) &&
            iszero(p2_nan0.d12)
    p2_1 = a0^SD2{T}(one(T), zero(T), zero(T), zero(T))
    @_check iszero(p2_1.val) && p2_1.d1 == one(T) && p2_1.d2 == one(T) && iszero(p2_1.d12)
    p2_inf1 = SD2{T}(one(T), T(Inf), one(T), zero(T))^one(T)
    @_check p2_inf1.val == one(T) && p2_inf1.d1 == T(Inf) && p2_inf1.d2 == one(T) &&
            iszero(p2_inf1.d12)
    p2_2 = a0^convert(T, 2)
    @_check iszero(p2_2.val) && iszero(p2_2.d1) && iszero(p2_2.d2) &&
            p2_2.d12 == convert(T, 2)
    p2_v2 = SD2{T}(zero(T), one(T), zero(T), zero(T))^SD2{T}(convert(T, 2), zero(T), one(T), zero(T))
    @_check iszero(p2_v2.val) && iszero(p2_v2.d1) && iszero(p2_v2.d2) && iszero(p2_v2.d12)
    p2_v2b = SD2{T}(zero(T), one(T), one(T), zero(T))^SD2{T}(convert(T, 2), zero(T), one(T), zero(T))
    @_check iszero(p2_v2b.val) && iszero(p2_v2b.d1) && iszero(p2_v2b.d2) &&
            p2_v2b.d12 == convert(T, 2)
    p2_v3 = SD2{T}(zero(T), one(T), one(T), zero(T))^SD2{T}(convert(T, 3), one(T), one(T), zero(T))
    @_check iszero(p2_v3.val) && iszero(p2_v3.d1) && iszero(p2_v3.d2) && iszero(p2_v3.d12)
    p2_v05 = SD2{T}(zero(T), zero(T), zero(T), zero(T)) ^
             SD2{T}(convert(T, 0.5), one(T), one(T), zero(T))
    @_check iszero(p2_v05.val) && iszero(p2_v05.d1) && iszero(p2_v05.d2) &&
            iszero(p2_v05.d12)

    # Integer n < 0 at runtime (avoids negative power overflow in a^(n-1))
    x_neg = T === Float32 ? 1.0f-15 : 1.0e-110
    for n_neg in (-1, -2)
        pn_sd0 = SD{T}(x_neg, zero(T))^n_neg
        @_check isfinite(pn_sd0.val) && iszero(pn_sd0.deriv)
        pn_sd = SD{T}(x_neg, x_neg)^n_neg
        @_check isfinite(pn_sd.val) && isfinite(pn_sd.deriv)
        @_check isapprox(
            pn_sd.deriv, convert(T, n_neg) * pn_sd.val; rtol = convert(T, 16) * eps(T))
        pn_sd2 = SD2{T}(x_neg, x_neg, x_neg, zero(T))^n_neg
        @_check isfinite(pn_sd2.val) && isfinite(pn_sd2.d1) && isfinite(pn_sd2.d2) &&
                isfinite(pn_sd2.d12)
        @_check isapprox(
            pn_sd2.d1, convert(T, n_neg) * pn_sd2.val; rtol = convert(T, 16) * eps(T))
        @_check isapprox(
            pn_sd2.d12, convert(T, n_neg * (n_neg - 1)) * pn_sd2.val;
            rtol = convert(T, 16) * eps(T))
    end
    x_n3 = T === Float32 ? 1.0f-10 : 1.0e-80
    n3 = -3
    pn3 = SD2{T}(x_n3, x_n3, x_n3, zero(T))^n3
    @_check isapprox(pn3.val, x_n3^(-3); rtol = convert(T, 16) * eps(T))
    @_check isapprox(pn3.d12, convert(T, 12) * x_n3^(-3); rtol = convert(T, 32) * eps(T))

    # Extreme positive-base power: SD2(1f-27, 1f-27, 1f-27, 0)^0.5 (and Float64 twin)
    x_p05 = T === Float32 ? 1.0f-27 : 1.0e-220
    p_p05 = SD2{T}(x_p05, x_p05, x_p05, zero(T))^convert(T, 0.5)
    s_p05 = sqrt(SD2{T}(x_p05, x_p05, x_p05, zero(T)))
    @_check isfinite(p_p05.d12) &&
            isapprox(p_p05.d12, s_p05.d12; rtol = convert(T, 16) * eps(T))
    @_check isfinite(s_p05.d12) &&
            isapprox(s_p05.d12, convert(T, -0.25) * sqrt(x_p05); rtol = convert(T, 16) *
                                                                        eps(T))

    # General bivariate a^b vs exact BigFloat analytic partials (non-power-of-2)
    av, a1, a2, a12 = convert(T, 2.3), convert(T, 0.7), convert(T, -1.1), convert(T, 0.4)
    bv, b1, b2, b12 = convert(T, 1.7), convert(T, -0.5), convert(T, 0.9), convert(T, 0.2)
    p_ab = SD2{T}(av, a1, a2, a12)^SD2{T}(bv, b1, b2, b12)
    Ab, A1b, A2b, A12b = big(av), big(a1), big(a2), big(a12)
    Bb, B1b, B2b, B12b = big(bv), big(b1), big(b2), big(b12)
    pb_ref = Ab^Bb
    lAb = log(Ab)
    fab_a = Bb * Ab^(Bb - big(1))
    fab_b = pb_ref * lAb
    fab_aa = Bb * (Bb - big(1)) * Ab^(Bb - big(2))
    fab_ab = Ab^(Bb - big(1)) * (big(1) + Bb * lAb)
    fab_bb = pb_ref * lAb^2
    d1_ref = T(fab_a * A1b + fab_b * B1b)
    d2_ref = T(fab_a * A2b + fab_b * B2b)
    d12_ref = T(
        fab_a * A12b + fab_b * B12b + fab_aa * A1b * A2b +
        fab_ab * (A1b * B2b + A2b * B1b) + fab_bb * B1b * B2b)
    @_check isapprox(p_ab.val, T(pb_ref); rtol = convert(T, 8) * eps(T))
    @_check isapprox(p_ab.d1, d1_ref; rtol = convert(T, 16) * eps(T))
    @_check isapprox(p_ab.d2, d2_ref; rtol = convert(T, 16) * eps(T))
    @_check isapprox(p_ab.d12, d12_ref; rtol = convert(T, 16) * eps(T))

    # 2. Scaled / and inv without intermediate q * b.deriv or iv^3 overflow
    hi1, lo1, d_b = T === Float32 ? (1.0f30, 1.0f10, 1.0f20) : (1.0e200, 1.0e100, 1.0e150)
    q_sd = SD{T}(hi1, lo1) / SD{T}(lo1, d_b)
    @_check isfinite(q_sd.val) && isfinite(q_sd.deriv)
    @_check isapprox(q_sd.deriv, -(hi1 / lo1) * (d_b / lo1); rtol = convert(T, 16) * eps(T))
    q_sd2 = SD2{T}(hi1, zero(T), zero(T), zero(T)) / SD2{T}(lo1, d_b, zero(T), zero(T))
    @_check isfinite(q_sd2.val) && isfinite(q_sd2.d1) && iszero(q_sd2.d2) &&
            iszero(q_sd2.d12)
    @_check isapprox(q_sd2.d1, -(hi1 / lo1) * (d_b / lo1); rtol = convert(T, 16) * eps(T))

    x_inv = T === Float32 ? 1.0f-20 : 1.0e-160
    x_inv_d = T === Float32 ? 1.0f-30 : 1.0e-240
    iv2 = inv(SD2{T}(x_inv, x_inv_d, x_inv_d, zero(T)))
    @_check isfinite(iv2.d12) &&
            isapprox(iv2.d12, convert(T, 2); rtol = convert(T, 16) * eps(T))
    a0_i, ad_i = T === Float32 ? (1.0f15, 1.0f37) : (1.0e100, 1.0e270)
    iv2_hi = inv(SD2{T}(a0_i, ad_i, ad_i, zero(T)))
    @_check isfinite(iv2_hi.d12) &&
            isapprox(iv2_hi.d12, T(big(2) * big(ad_i)^2 / big(a0_i)^3); rtol = convert(T, 16) *
                                                                               eps(T))
    iv1 = inv(SD{T}(x_inv, x_inv_d))
    @_check isfinite(iv1.deriv) &&
            isapprox(iv1.deriv, -T(big(x_inv_d) / big(x_inv)^2); rtol = convert(T, 16) *
                                                                        eps(T))

    # 3. Scaled sqrt, cbrt, log, log1p, hypot, abs2 at extreme scales
    x_fm = convert(T, 0.7) * floatmax(T)
    s_hi = sqrt(SD2{T}(x_fm, x_fm, x_fm, zero(T)))
    @_check isfinite(s_hi.d12) &&
            isapprox(s_hi.d12, convert(T, -0.25) * sqrt(x_fm); rtol = convert(T, 16) *
                                                                      eps(T))
    x_cb = T === Float32 ? 1.0f-25 : 1.0e-190
    c_sm = cbrt(SD2{T}(x_cb, x_cb, x_cb, zero(T)))
    @_check isfinite(c_sm.d12) &&
            isapprox(c_sm.d12, convert(T, -2) / convert(T, 9) * cbrt(x_cb); rtol = convert(T, 16) *
                                                                                   eps(T))
    x_lg, d1_lg, d2_lg = T === Float32 ? (1.0f-25, 1.0f20, 1.0f-35) :
                         (1.0e-200, 1.0e150, 1.0e-250)
    lg_ex = log(SD2{T}(x_lg, d1_lg, d2_lg, zero(T)))
    @_check isfinite(lg_ex.d12) &&
            isapprox(lg_ex.d12, -T(big(d1_lg) * big(d2_lg) / big(x_lg)^2); rtol = convert(T, 16) *
                                                                                  eps(T))
    lp_ex = log1p(SD2{T}(convert(T, 3.1e-8), convert(T, 0.7), convert(T, -0.3), zero(T)))
    @_check isfinite(lp_ex.d12)

    h_sm, hd1, hd2 = T === Float32 ? (1.0f-30, 1.0f10, 1.0f-30) :
                     (1.0e-200, 1.0e150, 1.0e-200)
    h_asym = hypot(SD2{T}(h_sm, zero(T), zero(T), zero(T)), SD2{T}(h_sm, hd1, hd2, zero(T)))
    @_check isfinite(h_asym.val) && isfinite(h_asym.d1) && isfinite(h_asym.d2) &&
            isfinite(h_asym.d12)
    @_check isapprox(
        h_asym.d12, convert(T, 0.5) * hd1 / sqrt(convert(T, 2)); rtol = convert(T, 16) *
                                                                        eps(T))

    ab_sd = abs2(SD{T}(x_fm, convert(T, 1e-10)))
    @_check isfinite(ab_sd.deriv) &&
            isapprox(ab_sd.deriv, convert(T, 2e-10) * x_fm; rtol = convert(T, 16) * eps(T))
    @_check iszero(abs2(SD{T}(T(Inf), zero(T))).deriv)
    ab_sd2 = abs2(SD2{T}(x_fm, convert(T, 1e-10), convert(T, 1e-10), zero(T)))
    @_check isfinite(ab_sd2.d1) && isfinite(ab_sd2.d2) && isfinite(ab_sd2.d12)
    ab_inf2 = abs2(SD2{T}(T(Inf), zero(T), zero(T), zero(T)))
    @_check iszero(ab_inf2.d1) && iszero(ab_inf2.d2) && iszero(ab_inf2.d12)

    # 3b. Hostile-scale sweep (subnormal, floatmin, 1e+-8 non-power-of-2, 0.8*floatmax)
    for xv in (
        nextfloat(zero(T)), floatmin(T),
        convert(T, 3.1e-8), convert(T, 3.1e8), convert(T, 0.8) * floatmax(T)
    )
        yv = convert(T, 4.7e-8)
        sd_x = SD{T}(xv, xv)
        sd2_x = SD2{T}(xv, xv, xv, zero(T))
        @_check isfinite(sqrt(sd_x).val) && isfinite(sqrt(sd_x).deriv)
        @_check isfinite(sqrt(sd2_x).val) && isfinite(sqrt(sd2_x).d12)
        @_check isfinite(cbrt(sd_x).val) && isfinite(cbrt(sd_x).deriv)
        @_check isfinite(cbrt(sd2_x).val) && isfinite(cbrt(sd2_x).d12)
        @_check isfinite(log(sd_x).val) &&
                isapprox(log(sd_x).deriv, one(T); rtol = convert(T, 16) * eps(T))
        @_check isfinite(log(sd2_x).val) &&
                isapprox(log(sd2_x).d12, -one(T); rtol = convert(T, 16) * eps(T))
        q_xx = sd2_x / SD2{T}(xv, zero(T), zero(T), zero(T))
        @_check isapprox(q_xx.val, one(T); rtol = convert(T, 8) * eps(T)) &&
                isapprox(q_xx.d1, one(T); rtol = convert(T, 8) * eps(T)) && iszero(q_xx.d12)
        h_xy = hypot(sd2_x, SD2{T}(yv, zero(T), yv, zero(T)))
        @_check isfinite(h_xy.val) && isfinite(h_xy.d1) && isfinite(h_xy.d2) &&
                isfinite(h_xy.d12)
    end

    # 3c. Extreme |a|/|b| ratio in _ScalarDual/_ScalarDual2 hypot and single-Inf tangents
    hr_sm, hr_hi, hr_da, hr_exp = T === Float32 ?
                                  (1.0f-30, 1.0f30, 1.0f35, 1.0f-25) :
                                  (1.0e-200, 1.0e200, 1.0e250, 1.0e-150)
    for sgn in (one(T), -one(T))
        hs1 = hypot(SD{T}(sgn * hr_sm, hr_da), SD{T}(hr_hi, zero(T)))
        @_check hs1.val == hr_hi &&
                isapprox(hs1.deriv, sgn * hr_exp; rtol = convert(T, 8) * eps(T))
        hs1_sw = hypot(SD{T}(hr_hi, zero(T)), SD{T}(sgn * hr_sm, hr_da))
        @_check hs1_sw.val == hr_hi &&
                isapprox(hs1_sw.deriv, sgn * hr_exp; rtol = convert(T, 8) * eps(T))
        hs2 = hypot(
            SD2{T}(sgn * hr_sm, hr_da, zero(T), hr_da),
            SD2{T}(hr_hi, zero(T), zero(T), zero(T)))
        @_check hs2.val == hr_hi &&
                isapprox(hs2.d1, sgn * hr_exp; rtol = convert(T, 8) * eps(T)) &&
                iszero(hs2.d2) &&
                isapprox(hs2.d12, sgn * hr_exp; rtol = convert(T, 8) * eps(T))
        hs2_sw = hypot(
            SD2{T}(hr_hi, zero(T), zero(T), zero(T)),
            SD2{T}(sgn * hr_sm, hr_da, zero(T), hr_da))
        @_check hs2_sw.val == hr_hi &&
                isapprox(hs2_sw.d1, sgn * hr_exp; rtol = convert(T, 8) * eps(T)) &&
                iszero(hs2_sw.d2) &&
                isapprox(hs2_sw.d12, sgn * hr_exp; rtol = convert(T, 8) * eps(T))
    end
    h_inf_nan1 = hypot(
        SD2{T}(T(Inf), one(T), zero(T), zero(T)),
        SD2{T}(T(NaN), T(NaN), T(Inf), zero(T)))
    @_check h_inf_nan1.val == T(Inf) && h_inf_nan1.d1 == one(T) &&
            iszero(h_inf_nan1.d2) && iszero(h_inf_nan1.d12)
    h_inf_nan2 = hypot(
        SD2{T}(T(NaN), T(NaN), T(Inf), zero(T)),
        SD2{T}(-T(Inf), one(T), convert(T, 2), convert(T, 3)))
    @_check h_inf_nan2.val == T(Inf) && h_inf_nan2.d1 == -one(T) &&
            h_inf_nan2.d2 == -convert(T, 2) && h_inf_nan2.d12 == -convert(T, 3)
    h_both_inf = hypot(
        SD2{T}(T(Inf), one(T), zero(T), zero(T)),
        SD2{T}(-T(Inf), zero(T), one(T), zero(T)))
    @_check h_both_inf.val == T(Inf) &&
            isapprox(h_both_inf.d1, inv(sqrt(convert(T, 2))); rtol = convert(T, 8) *
                                                                     eps(T)) &&
            isapprox(h_both_inf.d2, -inv(sqrt(convert(T, 2))); rtol = convert(T, 8) *
                                                                      eps(T)) &&
            iszero(h_both_inf.d12)
    h_0inf = hypot(SD{T}(zero(T), T(Inf)), SD{T}(one(T), zero(T)))
    @_check h_0inf.val == one(T) && iszero(h_0inf.deriv)
    @_check isnan(hypot(SD{T}(zero(T), T(NaN)), SD{T}(one(T), zero(T))).deriv)

    # 3d. 0 * Inf zero-tangent guards and NaN propagation in /, inv, ^
    q1_inf = SD{T}(one(T), zero(T)) / SD{T}(T(Inf), one(T))
    @_check iszero(q1_inf.val) && iszero(q1_inf.deriv)
    q2_inf = SD2{T}(one(T), zero(T), zero(T), zero(T)) /
             SD2{T}(T(Inf), one(T), one(T), zero(T))
    @_check iszero(q2_inf.val) && iszero(q2_inf.d1) && iszero(q2_inf.d2) &&
            iszero(q2_inf.d12)
    iv2_inf = inv(SD2{T}(T(Inf), zero(T), one(T), zero(T)))
    @_check iszero(iv2_inf.val) && iszero(iv2_inf.d1) && iszero(iv2_inf.d2) &&
            iszero(iv2_inf.d12)
    @_check isnan((SD{T}(T(NaN), zero(T)) / SD{T}(one(T), one(T))).deriv)
    @_check isnan((SD2{T}(T(NaN), zero(T), zero(T), zero(T)) /
                   SD2{T}(one(T), one(T), zero(T), zero(T))).d1)
    @_check isnan(inv(SD2{T}(one(T), T(NaN), zero(T), zero(T))).d12)
    @_check isnan((SD2{T}(one(T), T(NaN), zero(T), zero(T))^convert(T, 3)).d12)

    # 3e. Base.:^ p1 halving fallback (underflow & overflow), 0^b scaled products,
    #     clamped Int128 exponents, and direct n < 0 (including typemin(Int))
    px_sm, pd_sd, p_sd_exp, pd_sd2, p_sd2_exp = T === Float32 ?
                                                (1.0f-30, 1.0f35, 3.0f-25, 1.0f20, 6.0f10) :
                                                (
        1.0e-200, 1.0e250, 3.0e-150, 1.0e150, 6.0e100)
    p_uf_sd = SD{T}(px_sm, pd_sd)^convert(T, 3)
    @_check isapprox(p_uf_sd.deriv, p_sd_exp; rtol = convert(T, 16) * eps(T))
    p_uf_sd_neg = SD{T}(-px_sm, pd_sd)^convert(T, 3)
    @_check isapprox(p_uf_sd_neg.deriv, p_sd_exp; rtol = convert(T, 16) * eps(T))
    px_neg4, pd_neg4, p_neg4_exp = T === Float32 ?
                                   (-1.0f-20, 1.0f30, -4.0f-30) :
                                   (-1.0e-120, 1.0e200, -4.0e-160)
    p_uf_neg4 = SD{T}(px_neg4, pd_neg4)^convert(T, 4)
    @_check isapprox(p_uf_neg4.deriv, p_neg4_exp; rtol = convert(T, 16) * eps(T))
    p_uf_sd2 = SD2{T}(px_sm, pd_sd2, pd_sd2, zero(T))^convert(T, 3)
    @_check isapprox(p_uf_sd2.d12, p_sd2_exp; rtol = convert(T, 16) * eps(T))
    p_uf_sd2_var = SD2{T}(px_sm, pd_sd2, pd_sd2, zero(T))^SD2{T}(
        convert(T, 3), zero(T), one(T), zero(T))
    @_check isapprox(p_uf_sd2_var.d12, p_sd2_exp; rtol = convert(T, 16) * eps(T))

    px_ov, pd_tiny, p_ov_d1 = T === Float32 ?
                              (1.0f30, 1.0f-25, 2.5f20) :
                              (1.0e220, 1.0e-180, 2.5e150)
    p_ov_zero = SD2{T}(px_ov, one(T), zero(T), zero(T))^convert(T, 2.5)
    @_check p_ov_zero.val == T(Inf) && p_ov_zero.d1 == T(Inf) &&
            iszero(p_ov_zero.d2) && iszero(p_ov_zero.d12)
    p_ov_fin = SD2{T}(px_ov, pd_tiny, zero(T), zero(T))^convert(T, 2.5)
    @_check p_ov_fin.val == T(Inf) &&
            isapprox(p_ov_fin.d1, p_ov_d1; rtol = convert(T, 16) * eps(T)) &&
            iszero(p_ov_fin.d2) && iszero(p_ov_fin.d12)
    p_inf_i = SD2{T}(T(Inf), one(T), zero(T), zero(T))^3
    @_check p_inf_i.val == T(Inf) && p_inf_i.d1 == T(Inf) &&
            iszero(p_inf_i.d2) && iszero(p_inf_i.d12)
    p_inf_f = SD2{T}(T(Inf), one(T), zero(T), zero(T))^convert(T, 3)
    @_check p_inf_f.val == T(Inf) && p_inf_f.d1 == T(Inf) &&
            iszero(p_inf_f.d2) && iszero(p_inf_f.d12)
    p_inf_both = SD2{T}(T(Inf), one(T), one(T), zero(T))^convert(T, 3)
    @_check p_inf_both.val == T(Inf) && p_inf_both.d1 == T(Inf) &&
            p_inf_both.d2 == T(Inf) && p_inf_both.d12 == T(Inf)

    sm_0b = T === Float32 ? 1.0f-25 : 1.0e-180
    p_z_c = SD2{T}(zero(T), sm_0b, sm_0b, zero(T))^convert(T, 1.5)
    @_check p_z_c.d12 == T(Inf)
    p_z_v = SD2{T}(zero(T), sm_0b, sm_0b, zero(T))^SD2{T}(
        convert(T, 1.5), zero(T), one(T), zero(T))
    @_check p_z_v.d12 == T(Inf)
    p_z_ab = SD2{T}(zero(T), sm_0b, zero(T), zero(T))^SD2{T}(
        convert(T, 0.5), zero(T), sm_0b, zero(T))
    @_check p_z_ab.d12 == -T(Inf)
    p_z_bb = SD2{T}(zero(T), zero(T), zero(T), zero(T))^SD2{T}(
        -one(T), sm_0b, sm_0b, zero(T))
    @_check p_z_bb.d12 == T(Inf)

    p_tm1 = SD{T}(convert(T, 2), one(T))^typemax(Int)
    @_check p_tm1.val == T(Inf) && p_tm1.deriv == T(Inf)
    p_tm0 = SD{T}(convert(T, 0.5), one(T))^typemax(Int)
    @_check iszero(p_tm0.val) && iszero(p_tm0.deriv)
    p_tm2 = SD2{T}(convert(T, 2), one(T), one(T), zero(T))^typemax(Int)
    @_check p_tm2.val == T(Inf) && p_tm2.d1 == T(Inf) &&
            p_tm2.d2 == T(Inf) && p_tm2.d12 == T(Inf)
    p_tm2_z = SD2{T}(convert(T, 2), one(T), zero(T), zero(T))^typemax(Int)
    @_check p_tm2_z.val == T(Inf) && p_tm2_z.d1 == T(Inf) &&
            iszero(p_tm2_z.d2) && iszero(p_tm2_z.d12)

    p_tmin1 = SD{T}(convert(T, 2), one(T))^typemin(Int)
    @_check iszero(p_tmin1.val) && iszero(p_tmin1.deriv)
    p_tmin1h = SD{T}(convert(T, 0.5), one(T))^typemin(Int)
    @_check p_tmin1h.val == T(Inf) && p_tmin1h.deriv == -T(Inf)
    p_tmin2 = SD2{T}(convert(T, 2), one(T), one(T), zero(T))^typemin(Int)
    @_check iszero(p_tmin2.val) && iszero(p_tmin2.d1) &&
            iszero(p_tmin2.d2) && iszero(p_tmin2.d12)
    p_tmin2h = SD2{T}(convert(T, 0.5), one(T), one(T), zero(T))^typemin(Int)
    @_check p_tmin2h.val == T(Inf) && p_tmin2h.d1 == -T(Inf) &&
            p_tmin2h.d2 == -T(Inf) && p_tmin2h.d12 == T(Inf)

    a_neg, da_neg, exp_m2, exp_m3 = T === Float32 ?
                                    (1.0f10, 1.0f35, 6.0f30, 1.2f21) :
                                    (1.0e50, 1.0e250, 6.0e300, 1.2e251)
    sd2_neg = SD2{T}(a_neg, da_neg, da_neg, zero(T))
    for (n_neg, exp_d12) in ((-2, exp_m2), (-3, exp_m3))
        pn_neg = sd2_neg^n_neg
        @_check isfinite(pn_neg.d12) &&
                isapprox(pn_neg.d12, exp_d12; rtol = convert(T, 16) * eps(T))
    end

    # 4. End-to-end ConvexDissipationPotential with X[1]^one(T) at equilibrium (X = 0)
    mod_x1 = _make_model(
        mR, mZ, 2;
        dissipation = ConvexDissipationPotential(_TestCustomPot(:pow1, convert(T, 0.01), zero(T))))
    u_eq = blob_metriplectic_mhd(mod_x1; blobs = (), phi0 = zero(T))
    jv_x1 = similar(u_eq)
    jvp!(jv_x1, mod_x1, u_eq, ones(T, state_length(mod_x1)))
    @_check all(isfinite, jv_x1)

    cdp_p1s = ConvexDissipationPotential(_TestCustomPot(:pow1_shifted, one(T), one(T)))
    _, _, djr_p1s, djz_p1s = MHD._eval_potential_flux_jvp(
        cdp_p1s, zero(T), zero(T), one(T), zero(T),
        convert(T, 10), zero(T), convert(T, 100), zero(T),
        zero(T), zero(T), zero(T), zero(T), zero(T), zero(T),
        one(T), zero(T), one(T), zero(T))
    @_check isfinite(djr_p1s) && isfinite(djz_p1s)

    # 5. _ScalarDual2 fma fused primal + end-to-end custom potential fused cancellation
    fmax = floatmax(T)
    fma_sd2 = fma(
        SD2{T}(fmax, zero(T), zero(T), zero(T)),
        SD2{T}(convert(T, 2), one(T), zero(T), zero(T)),
        SD2{T}(-fmax, zero(T), zero(T), zero(T)))
    @_check fma_sd2.val == fmax && fma_sd2.d1 == fmax &&
            iszero(fma_sd2.d2) && iszero(fma_sd2.d12)
    fma_all = fma(
        SD2{T}(convert(T, 3), convert(T, 2), convert(T, 5), convert(T, 7)),
        SD2{T}(convert(T, 4), convert(T, 11), convert(T, 13), convert(T, 17)),
        SD2{T}(convert(T, 19), convert(T, 23), convert(T, 29), convert(T, 31)))
    @_check fma_all.val == convert(T, 31) && fma_all.d1 == convert(T, 64) &&
            fma_all.d2 == convert(T, 88) && fma_all.d12 == convert(T, 191)
    cdp_fma = ConvexDissipationPotential(_TestCustomPot(:fma_cancel, zero(T), zero(T)))
    z_pt_fma = (;
        R = convert(T, 10.0), Z = zero(T), m = convert(T, 100.0),
        stilde = zero(T), varpi = zero(T), phi = zero(T),
        n = one(T), T = one(T))
    JR_fm, JZ_fm = MHD._eval_potential_flux(
        cdp_fma, (convert(T, 1.5), -convert(T, 2.5)), z_pt_fma)
    @_check isapprox(JR_fm, convert(T, 3.0); rtol = convert(T, 8) * eps(T)) &&
            isapprox(JZ_fm, -convert(T, 5.0); rtol = convert(T, 8) * eps(T))
    JR_fj, JZ_fj, dJR_fj, dJZ_fj = MHD._eval_potential_flux_jvp(
        cdp_fma, convert(T, 1.5), -convert(T, 2.5), convert(T, 0.7), -convert(T, 0.3),
        convert(T, 10), zero(T), convert(T, 100), zero(T),
        zero(T), zero(T), zero(T), zero(T), zero(T), zero(T),
        one(T), zero(T), one(T), zero(T))
    @_check isfinite(JR_fj) && isfinite(JZ_fj) && isfinite(dJR_fj) && isfinite(dJZ_fj)
    @_check isapprox(JR_fj, convert(T, 3.0); rtol = convert(T, 8) * eps(T)) &&
            isapprox(JZ_fj, -convert(T, 5.0); rtol = convert(T, 8) * eps(T)) &&
            isapprox(dJR_fj, convert(T, 1.4); rtol = convert(T, 8) * eps(T)) &&
            isapprox(dJZ_fj, -convert(T, 0.6); rtol = convert(T, 8) * eps(T))

    # Scaled _ScalarDual / _ScalarDual2 fma derivative accumulation avoids premature overflow
    fma_sd1_a = fma(
        SD{T}(fmax, zero(T)),
        SD{T}(convert(T, 0.5625), convert(T, 1.5)),
        SD{T}(-convert(T, 0.28125) * fmax, -convert(T, 0.75) * fmax))
    @_check isfinite(fma_sd1_a.val) && isfinite(fma_sd1_a.deriv) &&
            isapprox(fma_sd1_a.deriv, convert(T, 0.75) * fmax; rtol = convert(T, 8) *
                                                                      eps(T))
    fma_sd1_b = fma(
        SD{T}(convert(T, 0.5625), convert(T, 1.5)),
        SD{T}(fmax, zero(T)),
        SD{T}(-convert(T, 0.28125) * fmax, -convert(T, 0.75) * fmax))
    @_check isfinite(fma_sd1_b.val) && isfinite(fma_sd1_b.deriv) &&
            isapprox(fma_sd1_b.deriv, convert(T, 0.75) * fmax; rtol = convert(T, 8) *
                                                                      eps(T))
    fma_sd2_d12 = fma(
        SD2{T}(fmax, zero(T), zero(T), zero(T)),
        SD2{T}(convert(T, 0.0625), convert(T, 0.5), convert(T, 0.5), convert(T, 2)),
        SD2{T}(-convert(T, 0.03125) * fmax, -convert(T, 0.25) * fmax,
            -convert(T, 0.25) * fmax, -fmax))
    @_check isfinite(fma_sd2_d12.val) && isfinite(fma_sd2_d12.d1) &&
            isfinite(fma_sd2_d12.d2) && isfinite(fma_sd2_d12.d12) &&
            isapprox(fma_sd2_d12.d12, fmax; rtol = convert(T, 8) * eps(T))
    fma_sd2_sw = fma(
        SD2{T}(convert(T, 0.0625), convert(T, 0.5), convert(T, 0.5), convert(T, 2)),
        SD2{T}(fmax, zero(T), zero(T), zero(T)),
        SD2{T}(-convert(T, 0.03125) * fmax, -convert(T, 0.25) * fmax,
            -convert(T, 0.25) * fmax, -fmax))
    @_check isfinite(fma_sd2_sw.d12) &&
            isapprox(fma_sd2_sw.d12, fmax; rtol = convert(T, 8) * eps(T))
    fma_sd2_cross = fma(
        SD2{T}(zero(T), fmax, fmax, zero(T)),
        SD2{T}(zero(T), one(T), one(T), zero(T)),
        SD2{T}(zero(T), zero(T), zero(T), -fmax))
    @_check isfinite(fma_sd2_cross.d12) &&
            isapprox(fma_sd2_cross.d12, fmax; rtol = convert(T, 8) * eps(T))
    cdp_fma2 = ConvexDissipationPotential(_TestCustomPot(:fma_abs2, zero(T), zero(T)))
    JR_fa75, JZ_fa75 = MHD._eval_potential_flux(
        cdp_fma2, (convert(T, 0.75), zero(T)), z_pt_fma)
    @_check isfinite(JR_fa75) &&
            isapprox(JR_fa75, convert(T, 0.75); rtol = convert(T, 8) * eps(T)) &&
            iszero(JZ_fa75)
    JR_fa25, JZ_fa25, dJR_fa25, dJZ_fa25 = MHD._eval_potential_flux_jvp(
        cdp_fma2, convert(T, 0.25), zero(T), one(T), zero(T),
        convert(T, 10), zero(T), convert(T, 100), zero(T),
        zero(T), zero(T), zero(T), zero(T), zero(T), zero(T),
        one(T), zero(T), one(T), zero(T))
    @_check isfinite(JR_fa25) && isfinite(dJR_fa25) && iszero(JZ_fa25) &&
            iszero(dJZ_fa25) &&
            isapprox(JR_fa25, convert(T, 0.25); rtol = convert(T, 8) * eps(T)) &&
            isapprox(dJR_fa25, one(T); rtol = convert(T, 8) * eps(T))
    # Exact FMA cancellation of (1 + eps) * (1 - eps) - 1 == -eps^2 in both argument orders
    eps_fm = eps(T)
    e2_fm = -(eps_fm * eps_fm)
    f1_a = fma(
        SD{T}(one(T) + eps_fm, zero(T)),
        SD{T}(one(T) - eps_fm, one(T) - eps_fm),
        SD{T}(-one(T), -one(T)))
    f1_b = fma(
        SD{T}(one(T) - eps_fm, one(T) - eps_fm),
        SD{T}(one(T) + eps_fm, zero(T)),
        SD{T}(-one(T), -one(T)))
    @_check f1_a.deriv == e2_fm && f1_b.deriv == e2_fm
    f2_a = fma(
        SD2{T}(one(T) + eps_fm, zero(T), zero(T), zero(T)),
        SD2{T}(one(T) - eps_fm, one(T) - eps_fm, one(T) - eps_fm, one(T) - eps_fm),
        SD2{T}(-one(T), -one(T), -one(T), -one(T)))
    f2_b = fma(
        SD2{T}(one(T) - eps_fm, one(T) - eps_fm, one(T) - eps_fm, one(T) - eps_fm),
        SD2{T}(one(T) + eps_fm, zero(T), zero(T), zero(T)),
        SD2{T}(-one(T), -one(T), -one(T), -one(T)))
    @_check f2_a.d1 == e2_fm && f2_a.d2 == e2_fm && f2_a.d12 == e2_fm &&
            f2_b.d1 == e2_fm && f2_b.d2 == e2_fm && f2_b.d12 == e2_fm
    # Symmetric cancellation with large cancelling products + small c, tiny b2, and two-varying multiplicands
    scale_fm = T === Float64 ? convert(T, 1.0e20) : convert(T, 1.0e10)
    r_cancel1 = fma(
        SD{T}(convert(T, 2), scale_fm),
        SD{T}(convert(T, 2), -scale_fm),
        SD{T}(zero(T), one(T)))
    @_check r_cancel1.deriv == one(T)
    r_cancel2 = fma(
        SD2{T}(zero(T), one(T), zero(T), scale_fm),
        SD2{T}(convert(T, 2), zero(T), -convert(T, 2) * scale_fm, zero(T)),
        SD2{T}(zero(T), zero(T), zero(T), one(T)))
    @_check r_cancel2.d12 == one(T)
    r_cancel3 = fma(
        SD2{T}(convert(T, 2), zero(T), zero(T), scale_fm),
        SD2{T}(convert(T, 2), zero(T), zero(T), -scale_fm),
        SD2{T}(zero(T), zero(T), zero(T), one(T)))
    @_check r_cancel3.d12 == one(T)
    cdp_fma_e = ConvexDissipationPotential(_TestCustomPot(:fma_cancel_e, zero(T), zero(T)))
    _, _, dJR_fe, dJZ_fe = MHD._eval_potential_flux_jvp(
        cdp_fma_e, zero(T), zero(T), zero(T), one(T),
        convert(T, 10), zero(T), convert(T, 100), zero(T),
        zero(T), zero(T), zero(T), zero(T), zero(T), zero(T),
        one(T), zero(T), one(T), zero(T))
    @_check isapprox(dJR_fe, e2_fm; rtol = convert(T, 8) * eps_fm) && iszero(dJZ_fe)
    # Exact scaled TwoProd + Shewchuk expansion edge cases (tiny b2, fmax cancellation, diff == prec+1, top-down compress, signed zero, Inf/NaN)
    tiny_b2 = ldexp(one(T), -110)
    r_tiny_b2 = MHD._sd_fma_3_sc(
        one(T) - eps_fm, one(T) + eps_fm, one(T) - eps_fm, tiny_b2, -one(T))
    ref_tiny_b2 = T(big(one(T) - eps_fm) * big(one(T) + eps_fm) +
                    big(one(T) - eps_fm) * big(tiny_b2) - big(one(T)))
    @_check isapprox(r_tiny_b2, ref_tiny_b2; rtol = convert(T, 8) * eps_fm, atol = zero(T))
    @_check MHD._sd_fma_3_sc(fmax, one(T), convert(T, 0.5), one(T), -fmax) ==
            convert(T, 0.5)
    @_check MHD._sd_fma_3_sc(convert(T, 0.5), one(T), fmax, one(T), -fmax) ==
            convert(T, 0.5)
    @_check MHD._sd_fma_3_sc(fmax, one(T), floatmin(T), one(T), -fmax) == floatmin(T)
    @_check MHD._sd_fma_3_sc(fmax, fmax, -fmax, fmax, one(T)) == one(T)
    @_check MHD._sd_fma_3_sc(
        one(T), one(T), -convert(T, 0.75), ldexp(one(T), -precision(T)), zero(T)) ==
            prevfloat(one(T))
    @_check MHD._sd_fma_3_sc(
        one(T), one(T), eps_fm / convert(T, 2), one(T), -one(T)) ==
            eps_fm / convert(T, 2)
    p2_td = ldexp(one(T), precision(T)) + convert(T, 2)
    @_check MHD._sd_fma_3_sc(
        one(T) - eps_fm, -(one(T) - eps_fm / convert(T, 2)),
        one(T) - eps_fm, -p2_td, p2_td) == one(T) + convert(T, 3) * eps_fm
    @_check MHD._sd_fma_3_sc(
        eps_fm / convert(T, 4), one(T), -(one(T) - eps_fm / convert(T, 2)), one(T),
        one(T)) == convert(T, 0.75) * eps_fm
    ref_fmax_e2 = T(big(one(T) + eps_fm) * big(fmax * (one(T) - eps_fm)) - big(fmax))
    @_check isapprox(
        MHD._sd_fma_5_sc(zero(T), zero(T), one(T) + eps_fm, fmax * (one(T) - eps_fm),
            zero(T), zero(T), zero(T), zero(T), -fmax),
        ref_fmax_e2; rtol = convert(T, 8) * eps_fm, atol = zero(T))
    m_zneg, _ = MHD._sd_fma_sc(
        MHD._sd_sc(-zero(T))..., MHD._sd_sc(one(T))..., MHD._sd_sc(-zero(T))...)
    m_zpos, _ = MHD._sd_fma_sc(
        MHD._sd_sc(-zero(T))..., MHD._sd_sc(one(T))..., MHD._sd_sc(zero(T))...)
    @_check iszero(m_zneg) && signbit(m_zneg) && iszero(m_zpos) && !signbit(m_zpos)
    @_check isnan(MHD._sd_fma_3_sc(T(Inf), zero(T), one(T), one(T), zero(T))) &&
            MHD._sd_fma_3_sc(T(Inf), one(T), one(T), one(T), zero(T)) == T(Inf) &&
            isnan(MHD._sd_fma_3_sc(T(Inf), one(T), -T(Inf), one(T), zero(T)))

    # 6. _ScalarDual2 sqrt/cbrt/log/log1p inactive direction guard (Inf*0 -> 0, NaN propagates)
    for x_inf in (
        SD2{T}(one(T), T(Inf), zero(T), zero(T)),
        SD2{T}(one(T), zero(T), T(Inf), zero(T))
    )
        for fn in (sqrt, cbrt, log, log1p)
            r_inf = fn(x_inf)
            @_check iszero(r_inf.d12)
        end
    end
    for x_nan in (
        SD2{T}(one(T), T(NaN), zero(T), zero(T)),
        SD2{T}(one(T), zero(T), T(NaN), zero(T))
    )
        for fn in (sqrt, cbrt, log, log1p)
            r_nan = fn(x_nan)
            @_check isnan(r_nan.d12)
        end
    end

    # 7. SOL flux limiter cross-term cancellation before unit-vector normalization
    kappa_rad = T === Float64 ? 1.0e20 : 1.0f12
    lim_rad = MHD._SOLFluxLimiter{T}(kappa_rad, one(T))
    XR_r, XZ_r = one(T), convert(T, 14)
    _, _, dJR_rad, dJZ_rad = MHD._sol_flux_jvp(
        lim_rad, XR_r, XZ_r, XR_r, XZ_r, one(T), zero(T), one(T), zero(T))
    @_check isfinite(dJR_rad) && isfinite(dJZ_rad)
    # Exact radial perturbation has zero transverse cross term (dJ parallel to X)
    perp_leak = abs(XZ_r * dJR_rad - XR_r * dJZ_rad) / hypot(XR_r, XZ_r)
    @_check perp_leak <= convert(T, 8) * eps(T) * hypot(dJR_rad, dJZ_rad)
    @_check hypot(dJR_rad, dJZ_rad) < (T === Float64 ? 1.0e-20 : 1.0f-12)
    # Nonparallel (orthogonal) perturbation retains full transverse response q_fs / |X|
    _, _, dJR_orth, dJZ_orth = MHD._sol_flux_jvp(
        lim_rad, XR_r, XZ_r, XZ_r, -XR_r, one(T), zero(T), one(T), zero(T))
    @_check isfinite(dJR_orth) && isfinite(dJZ_orth)
    sX_r = hypot(XR_r, XZ_r)
    @_check isapprox(dJR_orth, XZ_r / sX_r; rtol = convert(T, 16) * eps(T)) &&
            isapprox(dJZ_orth, -XR_r / sX_r; rtol = convert(T, 16) * eps(T))
    # Extreme-scale radial perturbation stays finite without overflow
    XR_ex, XZ_ex = fmax / convert(T, 32), fmax / convert(T, 4)
    _, _, dJR_ex, dJZ_ex = MHD._sol_flux_jvp(
        lim_rad, XR_ex, XZ_ex, XR_ex, XZ_ex, one(T), zero(T), one(T), zero(T))
    @_check isfinite(dJR_ex) && isfinite(dJZ_ex) && iszero(dJR_ex) && iszero(dJZ_ex)
    # Nearly parallel perturbation retains compensated determinant accuracy (no product roundoff loss)
    eps_np = eps(T)
    for (XR_np, XZ_np, dXR_np, dXZ_np) in (
        (one(T) + eps_np, one(T), one(T), one(T) - eps_np),
        (one(T), one(T) + eps_np, one(T) - eps_np, one(T))
    )
        _, _, dJR_np, dJZ_np = MHD._sol_flux_jvp(
            lim_rad, XR_np, XZ_np, dXR_np, dXZ_np, one(T), zero(T), one(T), zero(T))
        XR_b, XZ_b = big(XR_np), big(XZ_np)
        dXR_b, dXZ_b = big(dXR_np), big(dXZ_np)
        sX_b = hypot(XR_b, XZ_b)
        uR_b, uZ_b = XR_b / sX_b, XZ_b / sX_b
        tau_b = big(kappa_rad) * sX_b
        w_b = inv(tau_b)
        Ds_b = hypot(w_b, big(1))
        invDs_b = inv(Ds_b)
        hu2_b = invDs_b * invDs_b
        eta2_b = (w_b * invDs_b)^2
        pp_b = (XZ_b * dXR_b - XR_b * dXZ_b) / sX_b
        cX_b = invDs_b / sX_b
        dJR_ref = T(cX_b * (eta2_b * dXR_b + hu2_b * pp_b * uZ_b))
        dJZ_ref = T(cX_b * (eta2_b * dXZ_b - hu2_b * pp_b * uR_b))
        @_check isfinite(dJR_np) && isfinite(dJZ_np) &&
                isapprox(dJR_np, dJR_ref; rtol = convert(T, 16) * eps(T)) &&
                isapprox(dJZ_np, dJZ_ref; rtol = convert(T, 16) * eps(T))
    end
    # Exact parallel perturbation with non-unit mantissa stays parallel (zero transverse leak)
    XR_ep, XZ_ep = one(T) + eps_np, one(T)
    _, _, dJR_ep, dJZ_ep = MHD._sol_flux_jvp(
        lim_rad, XR_ep, XZ_ep, XR_ep, XZ_ep, one(T), zero(T), one(T), zero(T))
    perp_leak_ep = abs(XZ_ep * dJR_ep - XR_ep * dJZ_ep) / hypot(XR_ep, XZ_ep)
    @_check perp_leak_ep <= convert(T, 8) * eps(T) * hypot(dJR_ep, dJZ_ep)
    # Generic Dual-typed SOL JVP at extreme Tv avoids XZ*dXR overflow and q_Ds/sX underflow
    Tv_du = T === Float64 ? ldexp(one(T), -300) : ldexp(one(T), -40)
    XR_du = (one(T) / Tv_du) / Tv_du
    XZ_du = XR_du
    nv_q1 = T === Float64 ? ldexp(one(T), 450) : ldexp(one(T), 60)
    for (lim_du, nv_du, dXR_du, dXZ_du) in (
        (MHD._SOLFluxLimiter{T}(one(T), one(T)), one(T), XR_du, zero(T)),
        (MHD._SOLFluxLimiter{T}(kappa_rad, one(T)), nv_q1, XR_du, convert(T, 0.5) * XR_du)
    )
        _, _, dJR_sc, dJZ_sc = MHD._sol_flux_jvp(
            lim_du, XR_du, XZ_du, dXR_du, dXZ_du, nv_du, zero(T), Tv_du, zero(T))
        _, _, dJR_du, dJZ_du = MHD._sol_flux_jvp(
            lim_du, ForwardDiff.Dual(XR_du, zero(T)), ForwardDiff.Dual(XZ_du, zero(T)),
            ForwardDiff.Dual(dXR_du, one(T)), ForwardDiff.Dual(dXZ_du, zero(T)),
            ForwardDiff.Dual(nv_du, zero(T)), ForwardDiff.Dual(zero(T), zero(T)),
            ForwardDiff.Dual(Tv_du, zero(T)), ForwardDiff.Dual(zero(T), zero(T)))
        @_check isfinite(ForwardDiff.value(dJR_du)) &&
                isfinite(ForwardDiff.value(dJZ_du)) &&
                isfinite(ForwardDiff.partials(dJR_du, 1)) &&
                isfinite(ForwardDiff.partials(dJZ_du, 1)) &&
                isapprox(ForwardDiff.value(dJR_du), dJR_sc; rtol = convert(T, 16) *
                                                                   eps(T)) &&
                isapprox(ForwardDiff.value(dJZ_du), dJZ_sc; rtol = convert(T, 16) * eps(T))
    end

    # 8. Custom potential / gradient dual-signature setup guards and constant callbacks
    _check_throws(
        r"^ArgumentError: ConvexDissipationPotential: potential\(X, z\) must accept generic Number \(dual\)",
        () -> _make_model(
            mR, mZ, 2; dissipation = ConvexDissipationPotential(_TestConcretePot{T}())))
    _check_throws(
        r"^ArgumentError: ConvexDissipationPotential: potential\(X, z\) must accept generic Number \(hyperdual\)",
        () -> _make_model(
            mR, mZ, 2; dissipation = ConvexDissipationPotential(_TestDualOnlyPot{T}())))
    _check_throws(
        r"^ArgumentError: ConvexDissipationPotential: gradient\(X, z\) must accept generic Number \(dual\)",
        () -> _make_model(
            mR, mZ, 2;
            dissipation = ConvexDissipationPotential(
                _TestCustomPot(:quartic, convert(T, 0.01), convert(T, 0.02));
                gradient = _TestConcreteGrad{T}())))
    # Concrete potential paired with generic analytic gradient is valid (dual inputs only reach gradient)
    m_cg = _make_model(
        mR, mZ, 2;
        dissipation = ConvexDissipationPotential(
            _TestConcretePot{T}();
            gradient = _TestCustomGrad(convert(T, 0.01), convert(T, 0.02))))
    u_cg = _nontrivial_mt_state(m_cg)
    v_cg = _det_perturbation(m_cg, 513)
    _check_residual_finite(m_cg, u_cg)
    jv_cg = similar(u_cg)
    jvp!(jv_cg, m_cg, u_cg, v_cg)
    @_check all(isfinite, jv_cg)
    # Constant potential and constant gradient remain valid
    m_const_p = _make_model(
        mR, mZ, 2; dissipation = ConvexDissipationPotential(_TestConstPot(zero(T))))
    _check_residual_finite(m_const_p, u_cg)
    jvp!(jv_cg, m_const_p, u_cg, v_cg)
    @_check all(isfinite, jv_cg)
    m_const_g = _make_model(
        mR, mZ, 2;
        dissipation = ConvexDissipationPotential(
            _TestConstPot(zero(T)); gradient = _TestConstGrad(zero(T), zero(T))))
    _check_residual_finite(m_const_g, u_cg)
    jvp!(jv_cg, m_const_g, u_cg, v_cg)
    @_check all(isfinite, jv_cg)
    return nothing
end

@noinline function _test_cdp_sol_concrete(
        @nospecialize(model_sol),
        @nospecialize(model_ideal),
        u::Vector{T}, v::Vector{T}, dt::T
) where {T <: AbstractFloat}
    tol = convert(T, 64) * eps(T)
    rd_sol = _diss_tendency(model_sol, model_ideal, u)
    @_check eltype(rd_sol) === T
    rates_sol = _tendency_rates(model_sol, u, rd_sol)
    @_check rates_sol.dH_scale > zero(T)
    @_check abs(rates_sol.dH) <= tol * rates_sol.dH_scale
    @_check iszero(rates_sol.dM_scale)
    @_check rates_sol.dS > zero(T)

    tp_err, tp_sc = _t_parity_error(model_sol, model_ideal, u)
    @_check tp_err <= tol * tp_sc

    u_eq = blob_metriplectic_mhd(model_sol; blobs = (), phi0 = zero(T))
    rd_eq = _diss_tendency(model_sol, model_ideal, u_eq)
    @_check all(isfinite, rd_eq)
    @_check norm(rd_eq) <= convert(T, 128) * eps(T) * max(norm(u_eq), one(T))

    u_nan = copy(u)
    u_nan[1] = T(NaN)
    r_nan = Vector{T}(undef, state_length(model_sol))
    residual!(r_nan, model_sol, u_nan)
    @_check any(isnan, r_nan)

    cache = _make_dg_cache(model_sol, u, dt)
    inv0 = invariants(model_sol, u)
    u_step = copy(u)
    for _ in 1:2
        @_check step!(u_step, cache).code == GeometricSolvers.SUCCESS
    end
    inv1 = invariants(model_sol, u_step)
    dg_tol = T === Float64 ? 1e-11 : 2.0f-4
    @_check abs(inv1.energy - inv0.energy) <= dg_tol * abs(inv0.energy)
    @_check abs(inv1.mass - inv0.mass) <= dg_tol * abs(inv0.mass)
    @_check abs(inv1.m_l2 - inv0.m_l2) <= dg_tol * abs(inv0.m_l2)
    @_check inv1.entropy > inv0.entropy

    _check_forwarddiff_jvp(model_sol, u, u_step, v, dt)
    return u_step
end

@noinline function _test_cdp_custom_concrete(
        @nospecialize(model_cust),
        @nospecialize(model_cust_g),
        @nospecialize(model_ideal),
        u::Vector{T}, u_step::Vector{T}, v::Vector{T}, dt::T
) where {T <: AbstractFloat}
    tol = convert(T, 64) * eps(T)
    rd_cust = _diss_tendency(model_cust, model_ideal, u)
    rates_cust = _tendency_rates(model_cust, u, rd_cust)
    @_check abs(rates_cust.dH) <= tol * rates_cust.dH_scale
    @_check iszero(rates_cust.dM_scale)
    @_check rates_cust.dS > zero(T)

    _check_forwarddiff_jvp(model_cust_g, u, u_step, v, dt)
    jvp_tol = convert(T, 8) * eps(T)
    r_ad = Vector{T}(undef, state_length(model_cust))
    r_ag = Vector{T}(undef, state_length(model_cust_g))
    residual!(r_ad, model_cust, u)
    residual!(r_ag, model_cust_g, u)
    @_check norm(r_ag .- r_ad) <= jvp_tol * max(convert(T, norm(r_ad)), one(T))
    Jv_ad_c = Vector{T}(undef, state_length(model_cust))
    Jv_ag_c = Vector{T}(undef, state_length(model_cust_g))
    jvp!(Jv_ad_c, model_cust, u, v)
    jvp!(Jv_ag_c, model_cust_g, u, v)
    @_check norm(Jv_ag_c .- Jv_ad_c) <= jvp_tol * max(convert(T, norm(Jv_ad_c)), one(T))
    dgr_ad_c = Vector{T}(undef, state_length(model_cust))
    dgr_ag_c = Vector{T}(undef, state_length(model_cust_g))
    Magnetohydrodynamics.dg_residual!(dgr_ad_c, model_cust, u, u_step, dt)
    Magnetohydrodynamics.dg_residual!(dgr_ag_c, model_cust_g, u, u_step, dt)
    @_check norm(dgr_ag_c .- dgr_ad_c) <= jvp_tol * max(convert(T, norm(dgr_ad_c)), one(T))
    dgJv_ad_c = Vector{T}(undef, state_length(model_cust))
    dgJv_ag_c = Vector{T}(undef, state_length(model_cust_g))
    Magnetohydrodynamics.dg_jvp!(dgJv_ad_c, model_cust, u, u_step, v, dt)
    Magnetohydrodynamics.dg_jvp!(dgJv_ag_c, model_cust_g, u, u_step, v, dt)
    @_check norm(dgJv_ag_c .- dgJv_ad_c) <=
            jvp_tol * max(convert(T, norm(dgJv_ad_c)), one(T))
    return nothing
end

function _test_cdp_laws(::Type{T}) where {T <: AbstractFloat}
    tol = convert(T, 64) * eps(T)
    mR, mZ = _make_mt_meshes(T, 5, 5)
    model_ideal = _make_model(mR, mZ, 2)
    u = _nontrivial_mt_state(model_ideal)
    v = _det_perturbation(model_ideal, 505)
    dt = convert(T, 0.02)

    sol = ConvexDissipationPotential(;
        kappa = convert(T, 0.02), alpha_fs = convert(T, 0.25))
    model_sol = _make_model(mR, mZ, 2; dissipation = sol)
    u_step = _test_cdp_sol_concrete(model_sol, model_ideal, u, v, dt)

    # Custom non-quadratic convex potential without explicit gradient
    custom_pot = ConvexDissipationPotential(
        _TestCustomPot(:quartic, convert(T, 0.015), convert(T, 0.04)))
    z_check = (; R = convert(T, 10.0), Z = zero(T), m = convert(T, 100.0),
        stilde = zero(T), varpi = zero(T), phi = zero(T), n = one(T), T = convert(T, 2.0))
    @_check iszero(custom_pot((zero(T), zero(T)), z_check))

    model_cust = _make_model(mR, mZ, 2; dissipation = custom_pot)
    custom_pot_g = ConvexDissipationPotential(
        _TestCustomPot(:quartic, convert(T, 0.015), convert(T, 0.04));
        gradient = _TestCustomGrad(convert(T, 0.015), convert(T, 0.04)))
    model_cust_g = _make_model(mR, mZ, 2; dissipation = custom_pot_g)
    _test_cdp_custom_concrete(model_cust, model_cust_g, model_ideal, u, u_step, v, dt)

    # MUST-FAIL CONTROL: linear functional Xi*(X) = -c . X violates dS/dt >= 0
    lay = model_ideal.layout
    Magnetohydrodynamics._mt_compute_functional_derivs!(
        model_ideal, field_view(u, lay, :m), field_view(u, lay, :stilde),
        field_view(u, lay, :phi), model_ideal.work)
    fs_f = model_ideal.space.dynamical.m
    T_q = fs_f.X0T * model_ideal.work.T_hat * fs_f.Y0
    TR_q = fs_f.X1T * model_ideal.work.T_hat * fs_f.Y0
    TZ_q = fs_f.X0T * model_ideal.work.T_hat * fs_f.Y1
    avg_XR = convert(T, sum(model_ideal.RW_u .* (-TR_q ./ (T_q .* T_q))))
    avg_XZ = convert(T, sum(model_ideal.RW_u .* (-TZ_q ./ (T_q .* T_q))))
    cR = avg_XR >= zero(T) ? convert(T, 0.5) : -convert(T, 0.5)
    cZ = avg_XZ >= zero(T) ? convert(T, 0.5) : -convert(T, 0.5)
    lin_pot = ConvexDissipationPotential(_TestCustomPot(:linear, cR, cZ))
    @_check iszero(lin_pot((zero(T), zero(T)), z_check))
    model_lin = _make_model(mR, mZ, 2; dissipation = lin_pot)
    rd_lin = _diss_tendency(model_lin, model_ideal, u)
    rates_lin = _tendency_rates(model_lin, u, rd_lin)
    @_check abs(rates_lin.dH) <= tol * max(rates_lin.dH_scale, one(T))
    @_check rates_lin.dS < -convert(T, 1e-4)

    # Dirichlet wall boundary condition pins stilde (leaving m active) for active conductive potentials
    _test_cdp_dirichlet_wall(T, mR, mZ, dt)
end

function _test_cdp_dirichlet_wall(::Type{T}, mR, mZ, dt::T) where {T <: AbstractFloat}
    MHD = Magnetohydrodynamics
    sol_active = ConvexDissipationPotential(;
        kappa = convert(T, 0.02), alpha_fs = convert(T, 0.25))
    sol_zero = ConvexDissipationPotential(;
        kappa = zero(T), alpha_fs = convert(T, 0.25))
    cust_active = ConvexDissipationPotential(
        _TestCustomPot(:quartic, convert(T, 0.015), convert(T, 0.04)))

    m_sol_iso = _make_model(
        mR, mZ, 2; dissipation = sol_active, wall_bc = :isolated)
    m_sol_dir = _make_model(
        mR, mZ, 2; dissipation = sol_active, wall_bc = :dirichlet)
    m_zero_dir = _make_model(
        mR, mZ, 2; dissipation = sol_zero, wall_bc = :dirichlet)
    m_cust_dir = _make_model(
        mR, mZ, 2; dissipation = cust_active, wall_bc = :dirichlet)
    m_comp_dir = _make_model(
        mR, mZ, 2;
        dissipation = CompositeDissipation(
            MetriplecticDoubleBracket(convert(T, 1e-5)), sol_active),
        wall_bc = :dirichlet)

    @_check MHD._pins_wall_stilde(sol_active)
    @_check !MHD._pins_wall_stilde(sol_zero)
    @_check MHD._pins_wall_stilde(cust_active)
    @_check !MHD._metriplectic_pin_wall_stilde(m_sol_iso)
    @_check !MHD._metriplectic_pin_wall_m(m_sol_iso)
    @_check MHD._metriplectic_pin_wall_stilde(m_sol_dir)
    @_check !MHD._metriplectic_pin_wall_m(m_sol_dir)
    @_check !MHD._metriplectic_pin_wall_stilde(m_zero_dir)
    @_check MHD._metriplectic_pin_wall_stilde(m_cust_dir)
    @_check !MHD._metriplectic_pin_wall_m(m_cust_dir)
    @_check MHD._metriplectic_pin_wall_stilde(m_comp_dir)

    for m_dir in (m_sol_dir, m_cust_dir)
        u_dir = _nontrivial_mt_state(m_dir)
        v_dir = _det_perturbation(m_dir, 519)
        Mu = Vector{T}(undef, state_length(m_dir))
        r_dir = Vector{T}(undef, state_length(m_dir))
        mass_apply!(Mu, m_dir, u_dir)
        residual!(r_dir, m_dir, u_dir)

        lay = m_dir.layout
        Mu_st = field_view(Mu, lay, :stilde)
        Mu_m = field_view(Mu, lay, :m)
        r_st = field_view(r_dir, lay, :stilde)
        st_u = field_view(u_dir, lay, :stilde)
        lift_st = m_dir.space.dynamical.stilde.lift
        nR_f, nZ_f = size(Mu_st)
        for j in 1:nZ_f, i in 1:nR_f

            if i == 1 || i == nR_f || j == 1 || j == nZ_f
                @_check iszero(Mu_st[i, j])
                @_check r_st[i, j] == -(st_u[i, j] - lift_st[i, j])
            end
        end
        # Nonzero off-lift boundary perturbation verifies exact boundary residual sign -(u - lift)
        u_off = copy(u_dir)
        st_off = field_view(u_off, lay, :stilde)
        st_off[1, 1] += convert(T, 0.25)
        st_off[2, 1] -= convert(T, 0.125)
        r_off = Vector{T}(undef, state_length(m_dir))
        residual!(r_off, m_dir, u_off)
        r_st_off = field_view(r_off, lay, :stilde)
        @_check !iszero(st_off[1, 1] - lift_st[1, 1]) &&
                r_st_off[1, 1] == -(st_off[1, 1] - lift_st[1, 1])
        @_check !iszero(st_off[2, 1] - lift_st[2, 1]) &&
                r_st_off[2, 1] == -(st_off[2, 1] - lift_st[2, 1])
        # Mass boundary DOFs remain unpinned (nonzero mass row)
        @_check abs(Mu_m[1, 1]) > zero(T)

        u_step_dir = copy(u_dir)
        cache_dir = _make_dg_cache(m_dir, u_dir, dt)
        @_check step!(u_step_dir, cache_dir).code == GeometricSolvers.SUCCESS
        st_next = field_view(u_step_dir, lay, :stilde)
        bnd_tol = T === Float64 ? 1e-11 : 1.0f-4
        for j in 1:nZ_f, i in 1:nR_f

            if i == 1 || i == nR_f || j == 1 || j == nZ_f
                @_check isapprox(st_next[i, j], lift_st[i, j]; atol = bnd_tol, rtol = bnd_tol)
            end
        end
        _check_forwarddiff_jvp(m_dir, u_dir, u_step_dir, v_dir, dt)
    end
    return nothing
end

@testset "ConvexDissipationPotential" begin
    @testset "Validation, SOL flux saturation, Xi*(0) = 0, and kappa = 0 short-circuit" begin
        _test_cdp_validation(Float64)
        _test_cdp_validation(Float32)
    end
    @testset "SOL limiter, custom convex potential, linear must-fail control, DiscreteGradient, and JVP" begin
        _test_cdp_laws(Float64)
        _test_cdp_laws(Float32)
    end
end

# ---------------------------------------------------------------------------
# 5. CompositeDissipation composition, ForwardDiff JVPs, and 0-byte hot paths
# ---------------------------------------------------------------------------
@noinline function _test_composite_concrete(
        @nospecialize(model),
        @nospecialize(model_ideal),
        u::Vector{T}, v::Vector{T}
) where {T <: AbstractFloat}
    tol = convert(T, 64) * eps(T)
    rd = _diss_tendency(model, model_ideal, u)
    rates = _tendency_rates(model, u, rd)
    @_check abs(rates.dH) <= tol * rates.dH_scale
    @_check abs(rates.dM) <= tol * max(rates.dM_scale, one(T))
    @_check rates.dS > zero(T)

    tp_err, tp_sc = _t_parity_error(model, model_ideal, u)
    @_check tp_err <= tol * tp_sc

    dt = convert(T, 0.01)
    cache = _make_dg_cache(model, u, dt)
    inv0 = invariants(model, u)
    u_next = copy(u)
    @_check step!(u_next, cache).code == GeometricSolvers.SUCCESS
    inv1 = invariants(model, u_next)
    dg_tol = T === Float64 ? 1e-11 : 2.0f-4
    @_check abs(inv1.energy - inv0.energy) <= dg_tol * abs(inv0.energy)
    @_check abs(inv1.mass - inv0.mass) <= dg_tol * abs(inv0.mass)
    @_check inv1.entropy > inv0.entropy

    _check_forwarddiff_jvp(model, u, u_next, v, dt)
    return nothing
end

function _test_composite_laws(::Type{T}) where {T <: AbstractFloat}
    mR, mZ = _make_mt_meshes(T, 5, 5)
    model_ideal = _make_model(mR, mZ, 2)
    u = _nontrivial_mt_state(model_ideal)
    v = _det_perturbation(model_ideal, 606)

    comp = CompositeDissipation(
        MetriplecticDoubleBracket(convert(T, 2e-6)),
        GlobalRelaxation(convert(T, 0.2); weight = :mu),
        StateDependentClosure(
            eta = _TestSDCFn(:eta, convert(T, 1e-4), convert(T, 5.0)),
            zeta_b = _TestSDCFn(:zb, convert(T, 1e-4), zero(T)),
            alpha = _TestSDCFn(:alpha, convert(T, 2e-6), zero(T))
        ),
        ConvexDissipationPotential(;
            kappa = convert(T, 0.015), alpha_fs = convert(T, 0.3)),
        MetriplecticDoubleBracket(zero(T)),
        GlobalRelaxation(zero(T)),
        nothing
    )
    @_check length(comp) == 4
    model = _make_model(mR, mZ, 2; dissipation = comp)
    return _test_composite_concrete(model, model_ideal, u, v)
end

function _test_composite_graded_concrete(
        @nospecialize(model),
        @nospecialize(model_ideal),
        u::Vector{T}
) where {T <: AbstractFloat}
    tol = convert(T, 64) * eps(T)
    rd = _diss_tendency(model, model_ideal, u)
    rates = _tendency_rates(model, u, rd)
    @_check abs(rates.dH) <= tol * rates.dH_scale
    @_check abs(rates.dM) <= tol * max(rates.dM_scale, one(T))
    @_check rates.dS > zero(T)

    tp_err, tp_sc = _t_parity_error(model, model_ideal, u)
    @_check tp_err <= tol * tp_sc
    return nothing
end

function _test_composite_graded(::Type{T}) where {T <: AbstractFloat}
    mR, mZ = _make_mt_graded_meshes(T, 5, 5)
    model_ideal = _make_model(mR, mZ, 2)
    u = _nontrivial_mt_state(model_ideal)
    comp = CompositeDissipation(
        MetriplecticDoubleBracket(convert(T, 2e-6)),
        GlobalRelaxation(convert(T, 0.2); weight = :mu),
        StateDependentClosure(
            eta = _TestSDCFn(:eta, convert(T, 1e-4), convert(T, 5.0)),
            zeta_b = _TestSDCFn(:zb, convert(T, 1e-4), zero(T)),
            alpha = _TestSDCFn(:alpha, convert(T, 2e-6), zero(T))
        ),
        ConvexDissipationPotential(;
            kappa = convert(T, 0.015), alpha_fs = convert(T, 0.3))
    )
    model = _make_model(mR, mZ, 2; dissipation = comp)
    return _test_composite_graded_concrete(model, model_ideal, u)
end

function _test_alloc_concrete(@nospecialize(model))
    T = eltype(model)
    dt = convert(T, 0.01)
    u = _nontrivial_mt_state(model)
    u2 = copy(u)
    v = _det_perturbation(model, 707)
    out = Vector{T}(undef, state_length(model))

    @_check _alloc3(residual!, out, model, u) == 0
    @_check _alloc4(jvp!, out, model, u, v) == 0
    @_check _alloc5(Magnetohydrodynamics.dg_residual!, out, model, u, u2, dt) == 0
    @_check _alloc6(Magnetohydrodynamics.dg_jvp!, out, model, u, u2, v, dt) == 0
    return nothing
end

function _test_alloc_single(
        ::Type{T}, @nospecialize(mR), @nospecialize(mZ), @nospecialize(op)
) where {T <: AbstractFloat}
    model = _make_model(mR, mZ, 2; dissipation = op)
    return _test_alloc_concrete(model)
end

@noinline function _check_alloc_step(
        u_s::Vector{T}, @nospecialize(cache_s)
) where {T <: AbstractFloat}
    @_check _alloc2(step!, u_s, cache_s) == 0
    return nothing
end

function _test_alloc_step_concrete(@nospecialize(model))
    T = eltype(model)
    dt = convert(T, 0.01)
    u_s = _nontrivial_mt_state(model)
    cache_s = _make_dg_cache(model, u_s, dt)
    _check_alloc_step(u_s, cache_s)
    return nothing
end

function _test_alloc_precision(::Type{T}) where {T <: AbstractFloat}
    mR, mZ = _make_mt_meshes(T, 5, 5)

    _test_alloc_single(T, mR, mZ, MetriplecticDoubleBracket(convert(T, 2e-6)))
    _test_alloc_single(T, mR, mZ, MetriplecticDoubleBracket(_TestAlphaFn(:wall, convert(T, 1e-5))))
    _test_alloc_single(T, mR, mZ, GlobalRelaxation(convert(T, 0.2); weight = :mu))
    _test_alloc_single(T, mR, mZ, GlobalRelaxation(convert(T, 5e-5); weight = :V))
    _test_alloc_single(
        T, mR, mZ,
        StateDependentClosure(
            eta = _TestSDCFn(:eta, convert(T, 1e-4), convert(T, 5.0)),
            zeta_b = _TestSDCFn(:zb, convert(T, 1e-4), zero(T)),
            alpha = _TestSDCFn(:alpha, convert(T, 2e-6), zero(T))
        ))
    _test_alloc_single(
        T, mR, mZ,
        StateDependentClosure(zeta_b = _TestSDCFn(:zb, convert(T, 1e-4), zero(T))))
    _test_alloc_single(
        T, mR, mZ,
        ConvexDissipationPotential(; kappa = convert(T, 0.015), alpha_fs = convert(T, 0.3)))
    _test_alloc_single(
        T, mR, mZ,
        ConvexDissipationPotential(
            _TestCustomPot(:quartic, convert(T, 0.015), convert(T, 0.04))))
    _test_alloc_concrete(_make_model(
        mR, mZ, 2;
        dissipation = ConvexDissipationPotential(;
            kappa = convert(T, 0.015), alpha_fs = convert(T, 0.3)),
        wall_bc = :dirichlet))
    _test_alloc_concrete(_make_model(
        mR, mZ, 2;
        dissipation = ConvexDissipationPotential(
            _TestCustomPot(:quartic, convert(T, 0.015), convert(T, 0.04))),
        wall_bc = :dirichlet))

    comp_step = CompositeDissipation(
        MetriplecticDoubleBracket(convert(T, 2e-6)),
        GlobalRelaxation(convert(T, 0.2); weight = :mu),
        StateDependentClosure(
            eta = _TestSDCFn(:eta, convert(T, 1e-4), convert(T, 5.0)),
            zeta_b = _TestSDCFn(:zb, convert(T, 1e-4), zero(T)),
            alpha = _TestSDCFn(:alpha, convert(T, 2e-6), zero(T))
        ),
        ConvexDissipationPotential(; kappa = convert(T, 0.015), alpha_fs = convert(T, 0.3))
    )
    _test_alloc_single(T, mR, mZ, comp_step)

    m_step = _make_model(mR, mZ, 2; dissipation = comp_step)
    _test_alloc_step_concrete(m_step)
end

@testset "CompositeDissipation composition and zero-allocation hot paths" begin
    @testset "All four operators composed together" begin
        _test_composite_laws(Float64)
        _test_composite_laws(Float32)
        _test_composite_graded(Float64)
        _test_composite_graded(Float32)
    end
    @testset "Zero-allocation warm hot paths (Float64 & Float32)" begin
        @_check _alloc1(collect, 1:8) > 0
        if Base.JLOptions().check_bounds != 1
            _test_alloc_precision(Float64)
            _test_alloc_precision(Float32)
        end
    end
end
