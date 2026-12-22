# Shared helpers for `test/models/metriplectic_relaxation.jl` and
# `test/models/metriplectic_convex_dissipation.jl`.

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
    elseif f.mode === :real_typed
        return f.c0 * (_test_real_scalar(z.T) + f.beta * z.phi)
    elseif f.mode === :atan_asin
        return f.c0 *
               (convert(T, 3) + atan(z.T) +
                asin(convert(T, 0.5) * tanh(z.phi + convert(T, 0.1) * z.varpi)))
    elseif f.mode === :nested_fd
        return f.c0 * (one(T) + ForwardDiff.derivative(t -> t * t * z.T, z.T))
    elseif f.mode === :bool_dual
        return z.T isa ForwardDiff.Dual ? true : f.c0
    else
        return true
    end
end

_test_concrete_scalar(t::Float64) = t * t
_test_concrete_scalar(t::Float32) = t * t
_test_real_scalar(t::Real) = one(t) + oftype(t, 0.1) * t

struct _TestConcretePot{T <: AbstractFloat} end
function (::_TestConcretePot{T})(X::NTuple{2, T}, z) where {T}
    return convert(T, 0.01) * (X[1] * X[1] + X[2] * X[2])
end

struct _TestDualOnlyPot{T <: AbstractFloat} end
function (::_TestDualOnlyPot{T})(
        X::NTuple{2, Union{T, ForwardDiff.Dual{<:Any, T, 1}}}, z) where {T}
    return convert(T, 0.01) * (X[1] * X[1] + X[2] * X[2])
end

struct _TestRealPot{T <: AbstractFloat}
    c1::T
    c2::T
end
function (p::_TestRealPot{T})(X::NTuple{2, Real}, z) where {T}
    x2 = X[1] * X[1] + X[2] * X[2]
    t2 = z.T * z.T
    return convert(T, 0.5) * p.c1 * t2 * x2 + convert(T, 0.25) * p.c2 * t2 * x2 * x2
end

struct _TestRealGrad{T <: AbstractFloat}
    c1::T
    c2::T
end
function (g::_TestRealGrad{T})(X::NTuple{2, Real}, z) where {T}
    x2 = X[1] * X[1] + X[2] * X[2]
    factor = (z.T * z.T) * (g.c1 + g.c2 * x2)
    return (factor * X[1], factor * X[2])
end

struct _TestBoolDualPot{T <: AbstractFloat} end
function (::_TestBoolDualPot{T})(X, z) where {T}
    return X[1] isa ForwardDiff.Dual ? true : zero(T)
end

struct _TestBoolHDualPot{T <: AbstractFloat} end
function (::_TestBoolHDualPot{T})(X, z) where {T}
    return X[1] isa ForwardDiff.Dual && ForwardDiff.value(X[1]) isa ForwardDiff.Dual ?
           true :
           zero(T)
end

struct _TestBoolDualGrad{T <: AbstractFloat}
    second::Bool
end
_TestBoolDualGrad{T}() where {T <: AbstractFloat} = _TestBoolDualGrad{T}(false)
function (g::_TestBoolDualGrad{T})(X, z) where {T}
    if X[1] isa ForwardDiff.Dual
        return g.second ? (zero(T), true) : (true, zero(T))
    end
    return (zero(T), zero(T))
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
    elseif p.mode === :atan_asin
        hR = X[1] * atan(X[1]) - convert(T, 0.5) * log1p(X[1] * X[1])
        hZ = X[2] * asin(convert(T, 0.5) * tanh(X[2]))
        return p.c1 * (one(T) + atan(z.T)) * (hR + hZ) +
               p.c2 * convert(T, 0.5) * (X[1] * X[1] + X[2] * X[2])
    elseif p.mode === :nested_fd
        return convert(T, 0.5) * p.c1 * ForwardDiff.derivative(t -> t * t * X[1], X[1]) +
               convert(T, 0.5) * p.c2 * (X[2] * X[2])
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

function _check_residual_finite(@nospecialize(model), u::Vector{T}) where {
        T <: AbstractFloat}
    r = Vector{T}(undef, state_length(model))
    residual!(r, model, u)
    @_check all(isfinite, r)
    return nothing
end
