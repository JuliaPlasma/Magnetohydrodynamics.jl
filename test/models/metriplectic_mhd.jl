using ForwardDiff
using GeometricBase
using GeometricSolvers
using LinearAlgebra
using Magnetohydrodynamics
using PoissonSolvers
using Random
using SimpleSplines
using SparseArrays
using Test

struct _OffsetVec{T} <: AbstractVector{T}
    data::Vector{T}
end
Base.size(v::_OffsetVec) = size(v.data)
Base.axes(v::_OffsetVec) = (0:(length(v.data) - 1),)
Base.getindex(v::_OffsetVec, i::Int) = v.data[i + 1]
Base.setindex!(v::_OffsetVec, val, i::Int) = (v.data[i + 1] = val)

struct _DummyMetriplecticDiss <: AbstractMetriplecticDissipation
    active::Bool
end
function Magnetohydrodynamics._has_active_metriplectic_dissipation(d::_DummyMetriplecticDiss)
    d.active
end

struct _RecordingMetriplecticDiss{W} <: AbstractMetriplecticDissipation
    tag::Int
    scale::W
    events::Vector{Symbol}
end
function Magnetohydrodynamics._build_metriplectic_workspace(
        d::_RecordingMetriplecticDiss, model_data)
    push!(d.events, :workspace)
    return (; tag = d.tag, scale = d.scale)
end
function Magnetohydrodynamics._add_metriplectic_residual!(
        r_m, r_stilde, r_varpi, model, d::_RecordingMetriplecticDiss, diss_work,
        m, stilde, varpi, phi, H_m_hat, T_hat, w, ::Type{R}
) where {R}
    push!(d.events, :residual)
    s = convert(R, diss_work.scale)
    r_m[1, 1] += s * m[1, 1]
    r_stilde[1, 1] += convert(R, 2) * s * stilde[1, 1]
    r_varpi[1, 1] += convert(R, 3) * s * varpi[1, 1]
    return nothing
end
function Magnetohydrodynamics._add_metriplectic_jvp!(
        Jv_m, Jv_stilde, Jv_varpi, model, d::_RecordingMetriplecticDiss, diss_work,
        m, stilde, varpi, phi, H_m_hat, T_hat,
        dm, dstilde, dvarpi, dphi, dH_m_hat, dT_hat, w, ::Type{R}
) where {R}
    push!(d.events, :jvp)
    s = convert(R, diss_work.scale)
    Jv_m[1, 1] += s * dm[1, 1]
    Jv_stilde[1, 1] += convert(R, 2) * s * dstilde[1, 1]
    Jv_varpi[1, 1] += convert(R, 3) * s * dvarpi[1, 1]
    return nothing
end
function Magnetohydrodynamics._add_metriplectic_dg_residual!(
        F_m, F_stilde, F_varpi, model, d::_RecordingMetriplecticDiss, diss_work,
        m_prev, st_prev, vp_prev, p_prev, m_next, st_next, vp_next, p_next,
        phi_mid_pad, H_m_bar_hat, T_bar_hat, dt_R, w, ::Type{R}
) where {R}
    push!(d.events, :dg_residual)
    s = dt_R * convert(R, diss_work.scale)
    F_m[1, 1] -= s * m_next[1, 1]
    F_stilde[1, 1] -= convert(R, 2) * s * st_next[1, 1]
    F_varpi[1, 1] -= convert(R, 3) * s * vp_next[1, 1]
    return nothing
end
function Magnetohydrodynamics._add_metriplectic_dg_jvp!(
        Jv_m, Jv_stilde, Jv_varpi, model, d::_RecordingMetriplecticDiss, diss_work,
        m_prev, st_prev, vp_prev, p_prev, m_next, st_next, vp_next, p_next,
        phi_mid_pad, H_m_bar_hat, T_bar_hat,
        dm, dstilde, dvarpi, dphi, dH_m_bar_hat, dT_bar_hat, dt_R, w, ::Type{R}
) where {R}
    push!(d.events, :dg_jvp)
    s = dt_R * convert(R, diss_work.scale)
    Jv_m[1, 1] -= s * dm[1, 1]
    Jv_stilde[1, 1] -= convert(R, 2) * s * dstilde[1, 1]
    Jv_varpi[1, 1] -= convert(R, 3) * s * dvarpi[1, 1]
    return nothing
end

struct _WallPinningMetriplecticDiss <: AbstractMetriplecticDissipation
    pin_m::Bool
    pin_stilde::Bool
end
Magnetohydrodynamics._pins_wall_m(d::_WallPinningMetriplecticDiss) = d.pin_m
Magnetohydrodynamics._pins_wall_stilde(d::_WallPinningMetriplecticDiss) = d.pin_stilde
# The stub only pins walls; it states that it adds no tendency, since an active operator
# without these four hooks throws.
function Magnetohydrodynamics._add_metriplectic_residual!(
        r_m, r_stilde, r_varpi, model, ::_WallPinningMetriplecticDiss, diss_work,
        m, stilde, varpi, phi, H_m_hat, T_hat, w, ::Type{R}
) where {R}
    return nothing
end
function Magnetohydrodynamics._add_metriplectic_jvp!(
        Jv_m, Jv_stilde, Jv_varpi, model, ::_WallPinningMetriplecticDiss, diss_work,
        m, stilde, varpi, phi, H_m_hat, T_hat,
        dm, dstilde, dvarpi, dphi, dH_m_hat, dT_hat, w, ::Type{R}
) where {R}
    return nothing
end
function Magnetohydrodynamics._add_metriplectic_dg_residual!(
        F_m, F_stilde, F_varpi, model, ::_WallPinningMetriplecticDiss, diss_work,
        m_prev, st_prev, vp_prev, p_prev, m_next, st_next, vp_next, p_next,
        phi_mid_pad, H_m_bar_hat, T_bar_hat, dt_R, w, ::Type{R}
) where {R}
    return nothing
end
function Magnetohydrodynamics._add_metriplectic_dg_jvp!(
        Jv_m, Jv_stilde, Jv_varpi, model, ::_WallPinningMetriplecticDiss, diss_work,
        m_prev, st_prev, vp_prev, p_prev, m_next, st_next, vp_next, p_next,
        phi_mid_pad, H_m_bar_hat, T_bar_hat,
        dm, dstilde, dvarpi, dphi, dH_m_bar_hat, dT_bar_hat, dt_R, w, ::Type{R}
) where {R}
    return nothing
end

struct _WrongDiss <: AbstractDissipation end

struct _CorruptedJVPModel{M <: AbstractFieldModel} <: AbstractFieldModel
    inner::M
end
Magnetohydrodynamics.field_space(m::_CorruptedJVPModel) = field_space(m.inner)
Magnetohydrodynamics.layout(m::_CorruptedJVPModel) = layout(m.inner)
Magnetohydrodynamics.has_gauge(m::_CorruptedJVPModel) = has_gauge(m.inner)
function Magnetohydrodynamics.mass_apply!(out, m::_CorruptedJVPModel, u)
    mass_apply!(out, m.inner, u)
end
Magnetohydrodynamics.residual!(r, m::_CorruptedJVPModel, u) = residual!(r, m.inner, u)
function Magnetohydrodynamics.jvp!(Jv, m::_CorruptedJVPModel, u, v)
    jvp!(Jv, m.inner, u, v)
    Jv .*= convert(eltype(Jv), 0.7)
    return Jv
end
function Magnetohydrodynamics.project_constraints!(u, m::_CorruptedJVPModel)
    project_constraints!(u, m.inner)
end
GeometricBase.invariants(m::_CorruptedJVPModel, u) = invariants(m.inner, u)
function Magnetohydrodynamics._verify_bracket(m::_CorruptedJVPModel, atol::T, rtol::T) where {T}
    Magnetohydrodynamics._verify_bracket(m.inner, atol, rtol)
end
function Magnetohydrodynamics._verify_elliptic(m::_CorruptedJVPModel, u::Vector{T}, atol::T, rtol::T) where {T}
    Magnetohydrodynamics._verify_elliptic(m.inner, u, atol, rtol)
end
function Magnetohydrodynamics._verify_invariants(
        m::_CorruptedJVPModel, u::Vector{T}, atol::T, rtol::T) where {T}
    Magnetohydrodynamics._verify_invariants(m.inner, u, atol, rtol)
end
function Magnetohydrodynamics._verify_jvp(m::_CorruptedJVPModel, u::Vector{T}, atol::T, rtol::T) where {T}
    Magnetohydrodynamics._verify_metriplectic_jvp(m, m.inner, u, atol, rtol)
end

include("../helpers/allocations.jl")

@noinline function _mt1_step_alloc_failed(code)
    error("step! failed during allocation check: $code")
end

@inline function _mt1_checked_step!(u, cache)
    res = step!(u, cache)
    res.code === GeometricSolvers.SUCCESS || _mt1_step_alloc_failed(res.code)
    return nothing
end

function _make_meshes(::Type{T}, nR::Int, nZ::Int; graded::Bool = false) where {T}
    domR = convert(T, 9.5) .. convert(T, 10.5)
    domZ = convert(T, -0.5) .. convert(T, 0.5)
    if graded
        return GradedMesh(nR, domR), GradedMesh(nZ, domZ)
    else
        return UniformMesh(nR, domR), UniformMesh(nZ, domZ)
    end
end

function _smooth_blobs(::Type{T}) where {T}
    return ((convert(T, 9.85), convert(T, 0.05), convert(T, 0.18),
        convert(T, 0.5), convert(T, 2.0)),)
end

@noinline function _mt1_check_jvp_parity_structure(
        @nospecialize(model), ::Type{T}, p::Int, graded::Bool, wall_bc::Symbol,
        dt::T, tol_jvp::T, tol_tp::T
) where {T}
    n = state_length(model)
    rng = MersenneTwister(100 * p + (graded ? 10 : 0) + (T === Float64 ? 1 : 2))

    u1 = blob_metriplectic_mhd(
        model; blobs = _smooth_blobs(T), phi0 = convert(T, 0.03))
    u2 = copy(u1)
    du = convert(T, 0.01) .* convert.(T, randn(rng, n))
    # Perturb u1 while keeping m positive and enforcing constraints
    u2 .+= du
    project_constraints!(u2, model)
    v = convert.(T, randn(rng, n))

    # ForwardDiff jvp! check
    Jv_an = similar(u1)
    @test jvp!(Jv_an, model, u1, v) === Jv_an
    Jv_ad = ForwardDiff.derivative(
        t -> begin
            r_tmp = similar(u1, typeof(t))
            residual!(r_tmp, model, u1 .+ t .* v)
            r_tmp
        end, zero(T))
    @test norm(Jv_an .- Jv_ad) <= tol_jvp * max(norm(Jv_ad), one(T))

    # ForwardDiff dg_jvp! check (distinct u1, u2 AND coincidence u1 == u2)
    for u_next_case in (u2, u1)
        dgJv_an = similar(u1)
        @test Magnetohydrodynamics.dg_jvp!(
            dgJv_an, model, u1, u_next_case, v, dt) === dgJv_an
        dgJv_ad = ForwardDiff.derivative(
            t -> begin
                F_tmp = similar(u1, typeof(t))
                Magnetohydrodynamics.dg_residual!(
                    F_tmp, model, u1, u_next_case .+ t .* v, dt)
                F_tmp
            end,
            zero(T))
        @test norm(dgJv_an .- dgJv_ad) <=
              tol_jvp * max(norm(dgJv_ad), one(T))
    end

    # T-parity: T_* X_rev(z) = -X_rev(T z) to <= 16 * eps(T)
    u_rev = time_reversal(model, u1)
    @test eltype(u_rev) === T
    @test field_view(u_rev, layout(model), :m) ==
          field_view(u1, layout(model), :m)
    @test field_view(u_rev, layout(model), :stilde) ==
          field_view(u1, layout(model), :stilde)
    @test field_view(u_rev, layout(model), :varpi) ==
          -field_view(u1, layout(model), :varpi)
    @test field_view(u_rev, layout(model), :phi) ==
          -field_view(u1, layout(model), :phi)
    @test time_reversal(model, u_rev) == u1

    r_z = similar(u1)
    r_Tz = similar(u1)
    Tr_z = similar(u1)
    residual!(r_z, model, u1)
    residual!(r_Tz, model, u_rev)
    @test time_reversal!(Tr_z, model, r_z) === Tr_z
    # Compare dynamical blocks (m, stilde, varpi)
    n_dyn = sum(length(field_view(u1, layout(model), nm))
    for nm in dynamical_fields(model))
    tp_err = norm(view(Tr_z, 1:n_dyn) .+ view(r_Tz, 1:n_dyn))
    tp_scale = max(norm(view(r_z, 1:n_dyn)), norm(view(r_Tz, 1:n_dyn)), one(T))
    @test tp_err <= tol_tp * tp_scale

    # verify_structure passes on projected state
    vs = verify_structure(model, u1)
    @test keys(vs) ==
          (:passed, :bracket_error, :elliptic_error,
        :jvp_error, :invariant_errors)
    @test hasproperty(vs.invariant_errors, :t_parity)
    @test vs.passed === true

    # verify_structure negative controls (at p == 2, uniform, both wall_bc modes)
    if p == 2 && !graded
        # Broken elliptic constraint fails verify_structure
        u_bad_ell = copy(u1)
        field_view(u_bad_ell, layout(model), :phi) .+= convert(T, 0.1)
        vs_bad_ell = verify_structure(model, u_bad_ell)
        @test vs_bad_ell.passed === false
        @test vs_bad_ell.elliptic_error > convert(T, 1e-3)

        # Corrupted JVP fails verify_structure
        vs_bad_jvp = verify_structure(_CorruptedJVPModel(model), u1)
        @test vs_bad_jvp.passed === false
        @test vs_bad_jvp.jvp_error > convert(T, 1e-3)

        # Under ideal wall_bc = :dirichlet, RawBracket breaks semi-discrete
        # conservation in _verify_invariants while CyclicBracket passes
        if wall_bc === :dirichlet
            mR6, mZ6 = _make_meshes(T, 6, 6)
            blob_asym = ((
                convert(T, 9.85), convert(T, 0.08),
                convert(T, 0.14), one(T), convert(T, 10.0)),)
            mod_dir_cyc = MetriplecticMHDPotential(
                mR6, mZ6, 3; nq = 2, n_bg = convert(T, 0.5),
                bracket = :cyclic, wall_bc = :dirichlet)
            u_dir_cyc = blob_metriplectic_mhd(
                mod_dir_cyc; blobs = blob_asym, phi0 = convert(T, 0.2))
            vs_cyc = verify_structure(mod_dir_cyc, u_dir_cyc)
            @test vs_cyc.invariant_errors.energy <=
                  convert(T, 128) * eps(T)
            @test vs_cyc.invariant_errors.m_l2 <=
                  convert(T, 128) * eps(T)

            mod_dir_raw = MetriplecticMHDPotential(
                mR6, mZ6, 3; nq = 2, n_bg = convert(T, 0.5),
                bracket = :raw, wall_bc = :dirichlet)
            u_dir_raw = blob_metriplectic_mhd(
                mod_dir_raw; blobs = blob_asym, phi0 = convert(T, 0.2))
            vs_raw = verify_structure(mod_dir_raw, u_dir_raw)
            @test vs_raw.passed === false
            @test vs_raw.invariant_errors.energy >
                  convert(T, 128) * eps(T)
            @test vs_raw.invariant_errors.m_l2 >
                  convert(T, 128) * eps(T)
        end
    end

    # 0-byte hot-path allocations (skipped where a run forces --check-bounds=yes)
    if p == 2 && wall_bc === :isolated &&
       Base.JLOptions().check_bounds != 1
        out = similar(u1)
        @test min_allocated(collect, u1) > 0
        @test min_allocated(mass_apply!, out, model, u1) == 0
        @test min_allocated(residual!, out, model, u1) == 0
        @test min_allocated(jvp!, out, model, u1, v) == 0
        @test min_allocated(Magnetohydrodynamics.dg_residual!,
            out, model, u1, u2, dt) == 0
        @test min_allocated(
            Magnetohydrodynamics.dg_jvp!, out, model, u1, u2, v, dt) ==
              0
        @test min_allocated(time_reversal!, out, model, u1) == 0
        if !graded
            pc_a = MetriplecticMHDPreconditioner(model)
            ls_a = GeometricSolvers.GMRES(;
                maxiter = 100, restart = 50, flexible = true,
                preconditioner = pc_a,
                forcing = GeometricSolvers.EisenstatWalkerChoice2())
            c_a = init_integrator(
                model, DiscreteGradient(), u1, convert(T, 0.01);
                linsolve = ls_a,
                f_abstol = T === Float64 ? 1e-13 : 2.0f-6)
            u_a = copy(u1)
            @test min_allocated(_mt1_checked_step!, u_a, c_a) == 0
        end
    end
    return nothing
end

@testset "Thermodynamics, logmean, and dg_internal_energy" begin
    @testset "logmean accuracy, symmetry, bounds, derivatives, and hostile inputs" begin
        for T in (Float64, Float32)
            tol = convert(T, 8) * eps(T)
            # Coincidence a == b across scales including subnormal and floatmax
            for a in (
                nextfloat(zero(T)), floatmin(T), eps(T), convert(T, 0.125),
                one(T), convert(T, 7.3), convert(T, 1e6), floatmax(T) / convert(T, 2),
                floatmax(T)
            )
                lm = logmean(a, a)
                @test lm isa T
                @test isfinite(lm)
                @test abs(lm - a) <= tol * max(a, floatmin(T))
            end

            # Near-coincidence, moderate, and large ratios (100x)
            ratios = T === Float64 ?
                     (1e-12, 1e-8, 1e-5, 1e-3, 1e-2, 0.1, 0.5, 2.0, 10.0, 100.0) :
                     (1.0f-6, 1.0f-5, 1.0f-4, 1.0f-3, 1.0f-2,
                0.1f0, 0.5f0, 2.0f0, 10.0f0, 100.0f0)
            for a in (convert(T, 0.3), convert(T, 2.7), convert(T, 1.5e4))
                for dr in ratios
                    b = a * (one(T) + dr)
                    lm_ab = logmean(a, b)
                    lm_ba = logmean(b, a)
                    @test lm_ab isa T
                    @test min(a, b) <= lm_ab <= max(a, b)
                    @test abs(lm_ab - lm_ba) <= tol * lm_ab

                    # Reference in BigFloat
                    ab_big = big(a)
                    bb_big = big(b)
                    ref = (bb_big - ab_big) / (log(bb_big) - log(ab_big))
                    @test abs(big(lm_ab) - ref) <= big(tol) * ref

                    # ForwardDiff derivatives vs analytic partials
                    lm_p, da_an, db_an = Magnetohydrodynamics._logmean_with_partials(a, b)
                    @test abs(lm_p - lm_ab) <= tol * lm_ab
                    da_ad = ForwardDiff.derivative(x -> logmean(x, b), a)
                    db_ad = ForwardDiff.derivative(y -> logmean(a, y), b)
                    @test abs(da_an - da_ad) <= tol * max(abs(da_ad), one(T))
                    @test abs(db_an - db_ad) <= tol * max(abs(db_ad), one(T))
                    # ForwardDiff derivatives match BigFloat reference
                    da_ref = (ref / ab_big - one(BigFloat)) / (log(bb_big) - log(ab_big))
                    db_ref = (one(BigFloat) - ref / bb_big) / (log(bb_big) - log(ab_big))
                    @test abs(big(da_ad) - da_ref) <=
                          big(tol) * max(abs(da_ref), one(BigFloat))
                    @test abs(big(db_ad) - db_ref) <=
                          big(tol) * max(abs(db_ref), one(BigFloat))
                end
            end

            # Coincidence derivative == 1/2 (normal and subnormal scales)
            for a in (
                nextfloat(zero(T)), floatmin(T) / convert(T, 4), floatmin(T),
                convert(T, 0.5), convert(T, 3.2), convert(T, 100.0)
            )
                _, da_an, db_an = Magnetohydrodynamics._logmean_with_partials(a, a)
                da_ad = ForwardDiff.derivative(x -> logmean(x, a), a)
                db_ad = ForwardDiff.derivative(y -> logmean(a, y), a)
                half = convert(T, 0.5)
                @test isfinite(da_ad) && isfinite(db_ad)
                @test abs(da_an - half) <= tol
                @test abs(db_an - half) <= tol
                @test abs(da_ad - half) <= tol
                @test abs(db_ad - half) <= tol
            end

            # Subnormal distinct-argument ForwardDiff derivatives remain finite and accurate
            for (a_sub, b_sub) in (
                (nextfloat(zero(T)), convert(T, 3) * nextfloat(zero(T))),
                (floatmin(T) / convert(T, 4),
                (floatmin(T) / convert(T, 4)) * convert(T, 1.501)),
                (floatmin(T) / convert(T, 4),
                (floatmin(T) / convert(T, 4)) * convert(T, 10.0))
            )
                da_ad = ForwardDiff.derivative(x -> logmean(x, b_sub), a_sub)
                db_ad = ForwardDiff.derivative(y -> logmean(a_sub, y), b_sub)
                _, da_ref, db_ref = setprecision(BigFloat, 256) do
                    Magnetohydrodynamics._logmean_with_partials(big(a_sub), big(b_sub))
                end
                @test isfinite(da_ad) && isfinite(db_ad)
                @test abs(big(da_ad) - da_ref) <=
                      big(tol) * max(abs(da_ref), one(BigFloat))
                @test abs(big(db_ad) - db_ref) <=
                      big(tol) * max(abs(db_ref), one(BigFloat))
            end

            # Scale family s * x for k = -8:4:8
            for k in -8:4:8
                s = convert(T, 10.0^k)
                a = s * convert(T, 1.3)
                b = s * convert(T, 3.7)
                @test abs(logmean(a, b) - s * logmean(convert(T, 1.3), convert(T, 3.7))) <=
                      tol * logmean(a, b)
            end

            # Invalid inputs throw anchored ArgumentError
            @test_throws r"^ArgumentError: logmean: arguments must be positive" logmean(zero(T), one(T))
            @test_throws r"^ArgumentError: logmean: arguments must be positive" logmean(-zero(T), one(T))
            @test_throws r"^ArgumentError: logmean: arguments must be positive" logmean(one(T), -one(T))
            @test_throws r"^ArgumentError: logmean: arguments must be non-Bool" logmean(true, one(T))
            @test_throws r"^ArgumentError: logmean: arguments must be non-Bool" logmean(one(T), false)
            @test isnan(logmean(T(NaN), one(T)))
            @test isnan(logmean(one(T), T(NaN)))
            @test_throws r"^ArgumentError: logmean: arguments must be finite" logmean(T(Inf), one(T))
            @test_throws r"^ArgumentError: logmean: arguments must be finite" logmean(one(T), -T(Inf))
        end

        # Mixed precision promotes cleanly
        @test logmean(1.0f0, 2.0) isa Float64
        @test logmean(big"1.0", big"2.0") isa BigFloat
    end

    @testset "dg_internal_energy chain rule, symmetry, coincidence, and analytic partials" begin
        for T in (Float64, Float32)
            tol8 = convert(T, 8) * eps(T)
            tol32 = convert(T, 32) * eps(T)
            gamma = convert(T, 5) / convert(T, 3)
            V = convert(T, 0.042)

            u_fn(m, st) = Magnetohydrodynamics._internal_energy_density(m, st, V, gamma)

            # Test coincidence, dm == 0, ds == 0, near-coincidence, extremum (mu_ch ~ 0), and large jumps
            s_ext = gamma / (gamma - one(T))
            cases = [
                (convert(T, 12.0), convert(T, 5.0), convert(T, 12.0), convert(T, 5.0)),
                (convert(T, 12.0), convert(T, 5.0), convert(T, 12.0), convert(T, 7.5)),
                (convert(T, 12.0), convert(T, 5.0), convert(T, 15.0), convert(T, 5.0)),
                (convert(T, 10.0), convert(T, 10.0) * s_ext,
                    convert(T, 10.5), convert(T, 10.0) * s_ext),
                (convert(T, 1.0), convert(T, 0.2), convert(T, 100.0), convert(T, 15.0)),
                (convert(T, 50.0), convert(T, -10.0), convert(T, 0.5), convert(T, 1.2))
            ]
            steps = T === Float64 ? (1e-12, 1e-8, 1e-5, 1e-3, 1e-2, 0.2) :
                    (1.0f-6, 1.0f-5, 1.0f-4, 1.0f-3, 1.0f-2, 0.2f0)
            for h in steps
                push!(cases,
                    (convert(T, 8.0), convert(T, 3.0),
                        convert(T, 8.0) * (one(T) + h), convert(T, 3.0) + h))
                push!(cases,
                    (convert(T, 8.0), convert(T, 3.0),
                        convert(T, 8.0) * (one(T) + h), convert(T, 3.0)))
                push!(cases, (
                    convert(T, 8.0), convert(T, 3.0), convert(T, 8.0), convert(T, 3.0) + h))
            end

            for (m1, st1, m2, st2) in cases
                hm, Tb = dg_internal_energy(m1, st1, m2, st2, V, gamma)
                @test hm isa T && Tb isa T
                @test isfinite(hm) && isfinite(Tb) && Tb > zero(T)

                # 1. Exact discrete chain rule
                lhs = hm * (m2 - m1) + Tb * (st2 - st1)
                u1 = u_fn(m1, st1)
                u2 = u_fn(m2, st2)
                rhs = u2 - u1
                scale = max(
                    abs(u1), abs(u2), abs(hm * (m2 - m1)), abs(Tb * (st2 - st1)), one(T))
                @test abs(lhs - rhs) <= tol32 * scale

                # 2. Exact symmetry
                hm_rev, Tb_rev = dg_internal_energy(m2, st2, m1, st1, V, gamma)
                @test abs(hm - hm_rev) <= tol8 * max(abs(hm), one(T))
                @test abs(Tb - Tb_rev) <= tol8 * max(abs(Tb), one(T))

                # 3. Coincidence equals (mu_ch, T)
                if m1 == m2 && st1 == st2
                    T_ex = Magnetohydrodynamics._temperature_from_entropy(m1, st1, V, gamma)
                    mu_ex = Magnetohydrodynamics._chemical_potential(m1, st1, V, gamma)
                    @test abs(hm - mu_ex) <= tol8 * max(abs(mu_ex), one(T))
                    @test abs(Tb - T_ex) <= tol8 * max(abs(T_ex), one(T))
                end

                # 4. Analytic partials match ForwardDiff to <= 8 * eps(T)
                hm_p, Tb_p, dhm_dm2, dhm_ds2,
                dT_dm2, dT_ds2 = Magnetohydrodynamics._dg_internal_energy_with_partials(
                    m1, st1, m2, st2, V, gamma)
                @test abs(hm_p - hm) <= tol8 * max(abs(hm), one(T))
                @test abs(Tb_p - Tb) <= tol8 * max(abs(Tb), one(T))

                ad_m2_hm = ForwardDiff.derivative(
                    x -> dg_internal_energy(
                        m1, st1, x, st2, V, gamma)[1], m2)
                ad_s2_hm = ForwardDiff.derivative(
                    y -> dg_internal_energy(
                        m1, st1, m2, y, V, gamma)[1], st2)
                ad_m2_T = ForwardDiff.derivative(
                    x -> dg_internal_energy(
                        m1, st1, x, st2, V, gamma)[2], m2)
                ad_s2_T = ForwardDiff.derivative(
                    y -> dg_internal_energy(
                        m1, st1, m2, y, V, gamma)[2], st2)

                @test abs(dhm_dm2 - ad_m2_hm) <=
                      tol8 * max(abs(ad_m2_hm), abs(hm / m2), one(T))
                @test abs(dhm_ds2 - ad_s2_hm) <=
                      tol8 * max(abs(ad_s2_hm), abs(Tb / m2), one(T))
                @test abs(dT_dm2 - ad_m2_T) <=
                      tol8 * max(abs(ad_m2_T), abs(Tb / m2), one(T))
                @test abs(dT_ds2 - ad_s2_T) <=
                      tol8 * max(abs(ad_s2_T), abs(Tb / m2), one(T))
            end

            # Extreme-scale density inputs (1e±8 non-power-of-2, gamma=3 under/overflow pairs,
            # floatmax, floatmin, and subnormal nextfloat(0)) stay finite and accurate vs BigFloat
            extreme_quads = if T === Float64
                (
                    (1.3e-8, 0.4e-8, 1.7e-8, 0.6e-8, 0.042, gamma),
                    (1.3e8, 0.4e8, 1.7e8, 0.6e8, 0.042, gamma),
                    (1e-105, 0.0, 1e-105, 0.0, 1.0, gamma),
                    (1e-160, 1e-160, 1.1e-160, 1.2e-160, 1.0, gamma),
                    (1e-165, 0.0, 1e-165, 0.0, 1.0, gamma),
                    (1e-165, 1e-165, 1e-165, 1e-165, 1.0, gamma),
                    (1e-170, 0.0, 1e-170, 0.0, 1.0, gamma),
                    (1.3e-165, 0.0, 1.3e-165, 0.0, 1.7e200, 3.0),
                    (1.3e165, 0.0, 1.3e165, 0.0, 1.7e-200, 3.0),
                    (0.7 * floatmax(Float64), 0.0, 0.7 * floatmax(Float64),
                        0.0, 1.3e-150, gamma),
                    (1.3 * floatmin(Float64), 0.0,
                        1.3 * floatmin(Float64), 0.0, 1.0, gamma),
                    (floatmin(Float64), 0.0, floatmin(Float64), 0.0, 1.0, gamma),
                    (nextfloat(0.0), 0.0, nextfloat(0.0), 0.0, 1.0, gamma),
                    (nextfloat(0.0), 3.0 * nextfloat(0.0), 2.0 * nextfloat(0.0),
                        5.0 * nextfloat(0.0), 1.0, gamma),
                    (nextfloat(0.0), 0.0, nextfloat(0.0), 0.0,
                        0.3 * floatmax(Float64), gamma),
                    (nextfloat(0.0), 3.0 * nextfloat(0.0), 2.0 * nextfloat(0.0),
                        5.0 * nextfloat(0.0), 0.3 * floatmax(Float64), gamma),
                    (1e155, 1e155, 2e155, 3e155, 1.0, gamma)
                )
            else
                (
                    (1.3f-8, 0.4f-8, 1.7f-8, 0.6f-8, 0.042f0, gamma),
                    (1.3f8, 0.4f8, 1.7f8, 0.6f8, 0.042f0, gamma),
                    (1.0f-14, 0.0f0, 1.0f-14, 0.0f0, 1.0f0, gamma),
                    (1.0f-20, 0.0f0, 1.0f-20, 0.0f0, 1.0f0, gamma),
                    (1.0f-23, 0.0f0, 1.0f-23, 0.0f0, 1.0f0, gamma),
                    (1.0f-23, 1.0f-23, 1.0f-23, 1.0f-23, 1.0f0, gamma),
                    (1.0f-30, 0.0f0, 1.0f-30, 0.0f0, 1.0f0, gamma),
                    (1.3f-24, 0.0f0, 1.3f-24, 0.0f0, 1.7f28, 3.0f0),
                    (1.3f24, 0.0f0, 1.3f24, 0.0f0, 1.7f-28, 3.0f0),
                    (0.7f0 * floatmax(Float32), 0.0f0, 0.7f0 * floatmax(Float32),
                        0.0f0, 1.3f-20, gamma),
                    (1.3f0 * floatmin(Float32), 0.0f0, 1.3f0 * floatmin(Float32),
                        0.0f0, 1.0f0, gamma),
                    (floatmin(Float32), 0.0f0, floatmin(Float32), 0.0f0, 1.0f0, gamma),
                    (nextfloat(0.0f0), 0.0f0, nextfloat(0.0f0), 0.0f0, 1.0f0, gamma),
                    (nextfloat(0.0f0), 3.0f0 * nextfloat(0.0f0),
                        2.0f0 * nextfloat(0.0f0),
                        5.0f0 * nextfloat(0.0f0), 1.0f0, gamma),
                    (nextfloat(0.0f0), 0.0f0, nextfloat(0.0f0), 0.0f0,
                        0.3f0 * floatmax(Float32), gamma),
                    (nextfloat(0.0f0), 3.0f0 * nextfloat(0.0f0),
                        2.0f0 * nextfloat(0.0f0),
                        5.0f0 * nextfloat(0.0f0), 0.3f0 * floatmax(Float32), gamma),
                    (1.0f20, 1.0f20, 2.0f20, 3.0f20, 1.0f0, gamma)
                )
            end
            for (m1e, st1e, m2e, st2e, Ve, ge) in extreme_quads
                hm_e, Tb_e = dg_internal_energy(m1e, st1e, m2e, st2e, Ve, ge)
                hm_ep, Tb_ep,
                dhm_dm2_e,
                dhm_ds2_e,
                dT_dm2_e, dT_ds2_e = Magnetohydrodynamics._dg_internal_energy_with_partials(
                    m1e, st1e, m2e, st2e, Ve, ge)
                hm_b, Tb_b, dhm_dm2_b, dhm_ds2_b, dT_dm2_b, dT_ds2_b = setprecision(BigFloat, 256) do
                    Magnetohydrodynamics._dg_internal_energy_with_partials(
                        big(m1e), big(st1e), big(m2e), big(st2e), big(Ve), big(ge))
                end
                @test isfinite(hm_e) && isfinite(Tb_e) && Tb_e > zero(T)
                @test isfinite(hm_ep) && isfinite(Tb_ep)
                @test abs(big(hm_e) - hm_b) <= big(tol32) * abs(hm_b)
                @test abs(big(Tb_e) - Tb_b) <= big(tol32) * abs(Tb_b)
                for (got_d, ref_d, scl_d) in (
                    (dhm_dm2_e, dhm_dm2_b, abs(hm_b / big(m2e))),
                    (dhm_ds2_e, dhm_ds2_b, abs(Tb_b / big(m2e))),
                    (dT_dm2_e, dT_dm2_b, abs(Tb_b / big(m2e))),
                    (dT_ds2_e, dT_ds2_b, abs(Tb_b / big(m2e)))
                )
                    if abs(ref_d) < big(floatmax(T)) && abs(ref_d) > big(floatmin(T))
                        @test isfinite(got_d)
                        @test abs(big(got_d) - ref_d) <= big(tol32) * max(abs(ref_d), scl_d)
                    elseif abs(ref_d) > big(floatmax(T))
                        @test isinf(got_d)
                    end
                end
            end

            # Extreme shift clamp (|k * ex| > 8192) returns signed 0 / Inf without InexactError
            huge_g = T === Float64 ? 1.0e20 : 1.0f20
            hm_huge_g, Tb_huge_g = dg_internal_energy(
                nextfloat(zero(T)), zero(T), nextfloat(zero(T)), zero(T),
                one(T), huge_g)
            @test hm_huge_g === zero(T) && Tb_huge_g === zero(T)
            hm_huge_m, Tb_huge_m = dg_internal_energy(
                convert(T, 0.7) * floatmax(T), zero(T),
                convert(T, 0.7) * floatmax(T), zero(T), one(T), huge_g)
            @test isinf(hm_huge_m) && hm_huge_m > zero(T)
            @test isinf(Tb_huge_m) && Tb_huge_m > zero(T)

            # Direct unit tests for _dg_apply_pow2_scale NaN/0/Inf early-return guards at |shift| > 8192
            ex_big = convert(T, 100.0)
            for k_big in (100, -100)
                @test isnan(Magnetohydrodynamics._dg_apply_pow2_scale(
                    T(NaN), one(T), k_big, ex_big))
                @test isnan(Magnetohydrodynamics._dg_apply_pow2_scale(
                    one(T), T(NaN), k_big, ex_big))
            end
            @test Magnetohydrodynamics._dg_apply_pow2_scale(
                zero(T), one(T), -100, ex_big) === zero(T)
            @test Magnetohydrodynamics._dg_apply_pow2_scale(
                -zero(T), one(T), -100, ex_big) === -zero(T)
            @test Magnetohydrodynamics._dg_apply_pow2_scale(
                T(Inf), one(T), 100, ex_big) === T(Inf)
            @test Magnetohydrodynamics._dg_apply_pow2_scale(
                T(-Inf), one(T), 100, ex_big) === T(-Inf)

            # _dg_scale_shift returns 0 for non-finite or zero inputs (including Duals with zero primal)
            @test Magnetohydrodynamics._dg_scale_shift(T(Inf)) == 0
            @test Magnetohydrodynamics._dg_scale_shift(T(-Inf)) == 0
            @test Magnetohydrodynamics._dg_scale_shift(T(NaN)) == 0
            @test Magnetohydrodynamics._dg_scale_shift(zero(T)) == 0
            @test Magnetohydrodynamics._dg_scale_shift(ForwardDiff.Dual(zero(T), one(T))) ==
                  0
            @test Magnetohydrodynamics._dg_scale_shift(ForwardDiff.Dual(-zero(T), one(T))) ==
                  0
            @test Magnetohydrodynamics._dg_scale_shift(ForwardDiff.Dual(T(Inf), one(T))) ==
                  0
            @test Magnetohydrodynamics._dg_scale_shift(
                ForwardDiff.Dual(nextfloat(zero(T)), one(T))) ==
                  -exponent(nextfloat(zero(T)))

            # dg_residual! and dg_jvp! with all-Inf m return non-finite output instead of DomainError
            mR_inf = UniformMesh(4, convert(T, 9.5) .. convert(T, 10.5))
            mZ_inf = UniformMesh(4, convert(T, -0.5) .. convert(T, 0.5))
            for mod_inf in (
                MetriplecticMHDPotential(mR_inf, mZ_inf, 2),
                MetriplecticMHDClebsch(mR_inf, mZ_inf, 2),
                MetriplecticMHDAugmentedClebsch(mR_inf, mZ_inf, 2)
            )
                u_inf = blob_metriplectic_mhd(mod_inf)
                fill!(field_view(u_inf, layout(mod_inf), :m), T(Inf))
                out_inf = zeros(T, state_length(mod_inf))
                v_inf = ones(T, state_length(mod_inf))
                @test Magnetohydrodynamics.dg_residual!(
                    out_inf, mod_inf, u_inf, u_inf, convert(T, 0.01)) === out_inf
                @test !all(isfinite, out_inf)
                @test Magnetohydrodynamics.dg_jvp!(
                    out_inf, mod_inf, u_inf, u_inf, v_inf, convert(T, 0.01)) === out_inf
                @test !all(isfinite, out_inf)
            end

            # Subnormal m with large V in _dg_internal_energy_jvp_unchecked stays finite and accurate
            nf = nextfloat(zero(T))
            Vbig = convert(T, 0.3) * floatmax(T)
            hm_j, Tb_j, dhm_j,
            dT_j = Magnetohydrodynamics._dg_internal_energy_jvp_unchecked(
                nf, zero(T), nf, zero(T), nf, zero(T), Vbig, gamma)
            @test all(isfinite, (hm_j, Tb_j, dhm_j, dT_j))
            _, _, dhm_dm2_nf_b, _, dT_dm2_nf_b, _ = setprecision(BigFloat, 256) do
                Magnetohydrodynamics._dg_internal_energy_with_partials(
                    big(nf), big(zero(T)), big(nf), big(zero(T)), big(Vbig), big(gamma))
            end
            @test abs(big(dhm_j) - dhm_dm2_nf_b * big(nf)) <=
                  big(tol32) * abs(dhm_dm2_nf_b * big(nf))
            @test abs(big(dT_j) - dT_dm2_nf_b * big(nf)) <=
                  big(tol32) * abs(dT_dm2_nf_b * big(nf))

            # ForwardDiff.derivative at near-floatmin and subnormal densities wrt m1, st1, m2, st2, V
            ad_extreme_pts = if T === Float64
                (
                    (3.0e-308, 1.0e-306),
                    (1.0e-308, 0.0),
                    (1.0e-315, 0.0),
                    (nextfloat(0.0), 0.0)
                )
            else
                (
                    (2.0f-38, 1.0f-36),
                    (1.0f-42, 0.0f0),
                    (floatmin(Float32) / 100.0f0, 0.0f0),
                    (nextfloat(0.0f0), 0.0f0)
                )
            end
            for (m1a, st1a) in ad_extreme_pts
                for factor in (one(T), convert(T, 1.3))
                    m2a = factor * m1a
                    if factor != one(T) && m2a == m1a
                        m2a = convert(T, 2) * m1a
                    end
                    st2a = factor * st1a
                    Va = one(T)
                    _, _, dhm_dm2_a, dhm_ds2_a,
                    dT_dm2_a,
                    dT_ds2_a = Magnetohydrodynamics._dg_internal_energy_with_partials(
                        m1a, st1a, m2a, st2a, Va, gamma)
                    _, _, dhm_dm1_a, dhm_ds1_a,
                    dT_dm1_a,
                    dT_ds1_a = Magnetohydrodynamics._dg_internal_energy_with_partials(
                        m2a, st2a, m1a, st1a, Va, gamma)
                    hm_V1_a, Tb_V1_a = dg_internal_energy(
                        m1a, st1a, m2a, st2a, one(T), gamma)
                    for (fd_val, an_val) in (
                        (
                        ForwardDiff.derivative(
                            x -> dg_internal_energy(x, st1a, m2a, st2a, Va, gamma)[1], m1a),
                        dhm_dm1_a),
                        (
                        ForwardDiff.derivative(
                            x -> dg_internal_energy(x, st1a, m2a, st2a, Va, gamma)[2], m1a),
                        dT_dm1_a),
                        (
                        ForwardDiff.derivative(
                            y -> dg_internal_energy(m1a, y, m2a, st2a, Va, gamma)[1], st1a),
                        dhm_ds1_a),
                        (
                        ForwardDiff.derivative(
                            y -> dg_internal_energy(m1a, y, m2a, st2a, Va, gamma)[2], st1a),
                        dT_ds1_a),
                        (
                        ForwardDiff.derivative(
                            x -> dg_internal_energy(m1a, st1a, x, st2a, Va, gamma)[1], m2a),
                        dhm_dm2_a),
                        (
                        ForwardDiff.derivative(
                            x -> dg_internal_energy(m1a, st1a, x, st2a, Va, gamma)[2], m2a),
                        dT_dm2_a),
                        (
                        ForwardDiff.derivative(
                            y -> dg_internal_energy(m1a, st1a, m2a, y, Va, gamma)[1], st2a),
                        dhm_ds2_a),
                        (
                        ForwardDiff.derivative(
                            y -> dg_internal_energy(m1a, st1a, m2a, y, Va, gamma)[2], st2a),
                        dT_ds2_a),
                        (
                        ForwardDiff.derivative(
                            v -> dg_internal_energy(m1a, st1a, m2a, st2a, v, gamma)[1], Va),
                        hm_V1_a),
                        (
                        ForwardDiff.derivative(
                            v -> dg_internal_energy(m1a, st1a, m2a, st2a, v, gamma)[2], Va),
                        Tb_V1_a)
                    )
                        @test isfinite(fd_val)
                        @test abs(fd_val - an_val) <=
                              tol8 * max(abs(an_val), floatmin(T))
                    end
                end
            end

            # Multi-partial gradient at (nextfloat(0), V = 0.3 * floatmax): no NaN from Inf * 0, finite d/dV
            grad_hm = ForwardDiff.gradient(
                z -> dg_internal_energy(z[1], z[2], z[3], z[4], z[5], gamma)[1],
                T[nf, zero(T), nf, zero(T), Vbig])
            grad_Tb = ForwardDiff.gradient(
                z -> dg_internal_energy(z[1], z[2], z[3], z[4], z[5], gamma)[2],
                T[nf, zero(T), nf, zero(T), Vbig])
            @test !any(isnan, grad_hm) && isfinite(grad_hm[5])
            @test !any(isnan, grad_Tb) && isfinite(grad_Tb[5])

            # Higher-order AD at normal scales (k == 0) remains finite and nonzero
            hess_hm = ForwardDiff.hessian(
                z -> dg_internal_energy(z[1], z[2], z[3], z[4], V, gamma)[1],
                T[convert(T, 10.0), convert(T, 3.0), convert(T, 12.0), convert(T, 4.0)])
            @test all(isfinite, hess_hm) && !all(iszero, hess_hm)

            # Invalid inputs throw anchored ArgumentError
            @test_throws r"^ArgumentError: dg_internal_energy: m1 must be positive" dg_internal_energy(
                zero(T), zero(T), one(T), zero(T), V, gamma)
            @test_throws r"^ArgumentError: dg_internal_energy: m2 must be positive" dg_internal_energy(
                one(T), zero(T), -one(T), zero(T), V, gamma)
            @test_throws r"^ArgumentError: dg_internal_energy: V must be positive" dg_internal_energy(
                one(T), zero(T), one(T), zero(T), zero(T), gamma)
            @test_throws r"^ArgumentError: dg_internal_energy: gamma must be > 1" dg_internal_energy(
                one(T), zero(T), one(T), zero(T), V, one(T))
            @test_throws r"^ArgumentError: dg_internal_energy: arguments must be non-Bool" dg_internal_energy(
                true, zero(T), one(T), zero(T), V, gamma)
            @test all(isnan, dg_internal_energy(T(NaN), zero(T), one(T), zero(T), V, gamma))
            @test all(isnan,
                dg_internal_energy(
                    ForwardDiff.Dual(T(NaN), one(T)), zero(T), one(T), zero(T), V, gamma))
            @test all(isnan,
                dg_internal_energy(
                    ForwardDiff.Dual(nf, one(T)), T(NaN), nf, zero(T), V, gamma))
        end
    end

    @testset "Variable conversions and Gibbs-Duhem bracket identity with wrong-scaling control" begin
        for T in (Float64, Float32)
            tol = T === Float64 ? 1e-12 : 1.0f-4
            gamma = convert(T, 5) / convert(T, 3)

            # Lossless conversions between (m, stilde), (m, sigma), and (n, p, T, s)
            for (Rval, nval, Tval) in (
                (convert(T, 9.7), convert(T, 1.4), convert(T, 2.3)),
                (convert(T, 10.3), convert(T, 0.25), convert(T, 18.0))
            )
                pval = nval * Tval
                mval, stval = Magnetohydrodynamics._physical_to_entropy_vars(nval, Tval, Rval, gamma)
                sigval = Magnetohydrodynamics._entropy_to_sigma(mval, stval, gamma)
                s_from_msig = Magnetohydrodynamics._specific_entropy_from_sigma(mval, sigval, gamma)
                s_from_phys = Magnetohydrodynamics._specific_entropy(nval, pval, gamma)
                @test abs(s_from_msig - s_from_phys) <=
                      convert(T, 16) * eps(T) * max(abs(s_from_phys), one(T))

                n_rec, p_rec, T_rec, s_rec = Magnetohydrodynamics._entropy_vars_to_physical(
                    mval, stval, Rval, gamma)
                @test abs(n_rec - nval) <= convert(T, 16) * eps(T) * nval
                @test abs(p_rec - pval) <= convert(T, 32) * eps(T) * pval
                @test abs(T_rec - Tval) <= convert(T, 32) * eps(T) * Tval
                @test abs(s_rec - s_from_phys) <=
                      convert(T, 16) * eps(T) * max(abs(s_from_phys), one(T))
            end

            # Large-R conversion helpers avoid intermediate R^2 overflow
            R_big, m_big, n_tiny = T === Float64 ?
                                   (1e160, 1e200, 1e-200) : (1.0f20, 1.0f25, 1.0f-25)
            n_p, p_p, T_p, s_p = Magnetohydrodynamics._entropy_vars_to_physical(
                m_big, zero(T), R_big, gamma)
            @test isfinite(n_p) && n_p > zero(T)
            @test isapprox(n_p, (m_big / R_big) / R_big; rtol = convert(T, 8) * eps(T))
            @test isfinite(p_p) && p_p > zero(T)
            @test isfinite(T_p) && T_p > zero(T)
            @test iszero(s_p)
            m_b, st_b = Magnetohydrodynamics._physical_to_entropy_vars(
                n_tiny, one(T), R_big, gamma)
            @test isfinite(m_b) &&
                  isapprox(m_b, (n_tiny * R_big) * R_big; rtol = convert(T, 8) * eps(T))
            @test isfinite(st_b)

            # Gibbs-Duhem bracket identity: {m, mu_ch} + {stilde, T} = {sigma, V(R)} = 2 R^2 d_Z p
            R0 = convert(T, 9.85)
            Z0 = convert(T, 0.17)
            nf(r, z) = convert(T, 1.5) +
                       convert(T, 0.4) * cos(convert(T, π) * (r - convert(T, 9.5))) *
                       cos(convert(T, π) * (z + convert(T, 0.5)))
            Tf(r, z) = convert(T, 2.0) +
                       convert(T, 0.6) * sin(convert(T, 2π) * (r - convert(T, 9.5))) *
                       cos(convert(T, π) * (z + convert(T, 0.5)))
            pf(r, z) = nf(r, z) * Tf(r, z)
            sf(r, z) = Magnetohydrodynamics._specific_entropy(nf(r, z), pf(r, z), gamma)
            mf(r, z) = nf(r, z) * r^2
            stf(r, z) = mf(r, z) * sf(r, z)
            sigf(r, z) = pf(r, z) * r^(convert(T, 2) * gamma)
            Vf(r, z) = (r^(convert(T, 2) - convert(T, 2) * gamma)) / (gamma - one(T))
            muchf(r, z) = Magnetohydrodynamics._chemical_potential(mf(r, z), stf(r, z), Vf(r, z), gamma)

            grad2(f) = ForwardDiff.gradient(x -> f(x[1], x[2]), [R0, Z0])
            pb(f, g) = begin
                gf = grad2(f)
                gg = grad2(g)
                R0 * (gf[1] * gg[2] - gf[2] * gg[1])
            end

            lhs = pb(mf, muchf) + pb(stf, Tf)
            rhs_sig = pb(sigf, Vf)
            rhs_p = convert(T, 2) * R0^2 * grad2(pf)[2]
            @test abs(lhs - rhs_sig) <= tol * max(abs(rhs_sig), one(T))
            @test abs(lhs - rhs_p) <= tol * max(abs(rhs_p), one(T))

            # Negative control: wrong scaling m_bad = n * R violates identity by > 1
            mbadf(r, z) = nf(r, z) * r
            stbadf(r, z) = mbadf(r, z) * sf(r, z)
            lhs_bad = pb(mbadf, muchf) + pb(stbadf, Tf)
            @test abs(lhs_bad - rhs_p) > one(T)
        end
    end
end

@testset "MetriplecticMHDPotential guards, JVPs, allocations, T-parity, and verify_structure" begin
    @testset "Constructor validation and CompositeDissipation" begin
        for T in (Float64, Float32)
            mR, mZ = _make_meshes(T, 6, 5)
            m_bad_R = UniformMesh(6, zero(T) .. one(T))
            m_neg_R = UniformMesh(6, -one(T) .. one(T))

            @test_throws r"^ArgumentError: MetriplecticMHDPotential: mR must satisfy R_min > 0" MetriplecticMHDPotential(
                m_bad_R, mZ, 2)
            @test_throws r"^ArgumentError: MetriplecticMHDPotential: mR must satisfy R_min > 0" MetriplecticMHDPotential(
                m_neg_R, mZ, 2)
            @test_throws r"^ArgumentError: MetriplecticMHDPotential: p must be a positive Integer" MetriplecticMHDPotential(
                mR, mZ, 0)
            @test_throws r"^ArgumentError: MetriplecticMHDPotential: p must be a positive Integer" MetriplecticMHDPotential(
                mR, mZ, true)
            @test_throws r"^ArgumentError: MetriplecticMHDPotential: p must be a positive Integer" MetriplecticMHDPotential(
                mR, mZ, (2, false))
            @test_throws r"^ArgumentError: MetriplecticMHDPotential: gamma must be a finite Real > 1" MetriplecticMHDPotential(
                mR, mZ, 2; gamma = one(T))
            @test_throws r"^ArgumentError: MetriplecticMHDPotential: gamma must be a finite Real > 1" MetriplecticMHDPotential(
                mR, mZ, 2; gamma = true)
            @test_throws r"^ArgumentError: MetriplecticMHDPotential: gamma must be a finite Real > 1" MetriplecticMHDPotential(
                mR, mZ, 2; gamma = T(Inf))
            @test_throws r"^ArgumentError: MetriplecticMHDPotential: n_bg must be a finite positive Real" MetriplecticMHDPotential(
                mR, mZ, 2; n_bg = zero(T))
            @test_throws r"^ArgumentError: MetriplecticMHDPotential: n_bg must be a finite positive Real" MetriplecticMHDPotential(
                mR, mZ, 2; n_bg = true)
            @test_throws r"^ArgumentError: MetriplecticMHDPotential: T_bg must be a finite positive Real" MetriplecticMHDPotential(
                mR, mZ, 2; T_bg = -one(T))
            @test_throws r"^ArgumentError: MetriplecticMHDPotential: T_bg must be a finite positive Real" MetriplecticMHDPotential(
                mR, mZ, 2; T_bg = false)
            @test_throws r"^ArgumentError: MetriplecticMHDPotential: nq must be nothing, a positive Integer" MetriplecticMHDPotential(
                mR, mZ, 2; nq = 0)
            @test_throws r"^ArgumentError: MetriplecticMHDPotential: nq must be nothing, a positive Integer" MetriplecticMHDPotential(
                mR, mZ, 2; nq = true)
            @test_throws r"^ArgumentError: MetriplecticMHDPotential: bracket must be :cyclic or :raw" MetriplecticMHDPotential(
                mR, mZ, 2; bracket = :bogus)
            @test_throws r"^ArgumentError: MetriplecticMHDPotential: wall_bc must be :isolated or :dirichlet" MetriplecticMHDPotential(
                mR, mZ, 2; wall_bc = :periodic)
            @test_throws r"^ArgumentError: MetriplecticMHDPotential: dissipation must be nothing or an AbstractMetriplecticDissipation" MetriplecticMHDPotential(
                mR, mZ, 2; dissipation = _WrongDiss())

            # Basis constructor rejects non-Free() basis
            b_dir = BSplineBasis(mR, 2, Dirichlet()) ⊗ BSplineBasis(mZ, 2, Dirichlet())
            @test_throws r"^ArgumentError: MetriplecticMHDPotential: b_free must have Free\(\) boundary conditions" MetriplecticMHDPotential(b_dir)

            # Valid basis constructor and dmax >= 2 for p >= 2
            b_free = BSplineBasis(mR, 2, Free()) ⊗ BSplineBasis(mZ, 2, Free())
            mod_b = MetriplecticMHDPotential(b_free)
            @test eltype(mod_b) === T
            @test has_gauge(mod_b) === false
            @test state_length(mod_b) == length(layout(mod_b))
            @test dynamical_fields(mod_b) == (:m, :stilde, :varpi)
            @test algebraic_fields(mod_b) == (:phi,)
            qR_d,
            qZ_d = SimpleSplines.quadratures(field_space(mod_b).algebraic.phi.quadrature)
            @test any(!iszero, SimpleSplines.basis_values(qR_d, 2))
            @test any(!iszero, SimpleSplines.basis_values(qZ_d, 2))
            @test field_space(mod_b).dynamical.m.lift isa Matrix{T}
            @test field_space(mod_b).dynamical.stilde.lift isa Matrix{T}

            # CompositeDissipation flattening, inactive skipping, equality/hash, and invalid rejection
            d1 = _DummyMetriplecticDiss(true)
            d0 = _DummyMetriplecticDiss(false)
            c1 = CompositeDissipation(d1, nothing, d0, CompositeDissipation(d1))
            @test c1 isa AbstractMetriplecticDissipation
            @test length(c1) == 2
            @test c1.operators === (d1, d1)
            @test c1 == CompositeDissipation(d1, d1)
            @test hash(c1) == hash(CompositeDissipation(d1, d1))
            c_empty = CompositeDissipation(nothing, d0)
            @test isempty(c_empty)
            @test_throws r"^ArgumentError: CompositeDissipation: all elements must be nothing or AbstractMetriplecticDissipation" CompositeDissipation(
                d1, _WrongDiss())
            @test_throws r"^ArgumentError: CompositeDissipation: all elements must be nothing or AbstractMetriplecticDissipation" CompositeDissipation(
                42)
            @test_throws r"^ArgumentError: CompositeDissipation: all elements must be nothing or AbstractMetriplecticDissipation" CompositeDissipation((
                d1, d0))

            # Empty CompositeDissipation attaches cleanly
            mod_c = MetriplecticMHDPotential(mR, mZ, 2; dissipation = c_empty)
            @test mod_c.dissipation === nothing

            # An active operator without the tendency hooks throws at each entry point, alone and
            # inside a CompositeDissipation, instead of running the ideal dynamics
            for diss_nohook in (d1, CompositeDissipation(d1))
                mod_nh = MetriplecticMHDPotential(mR, mZ, 2; dissipation = diss_nohook)
                @test mod_nh.dissipation !== nothing
                u_nh = blob_metriplectic_mhd(mod_nh; phi0 = convert(T, 0.02))
                u_nh2 = u_nh .* convert(T, 1.001)
                v_nh = fill(convert(T, 0.25), state_length(mod_nh))
                out_nh = similar(u_nh)
                dt_nh = convert(T, 1e-3)
                # The type prints with the test module's prefix
                nohook(h) = Regex(
                    "^ArgumentError: MetriplecticMHDPotential: the active dissipation " *
                    "(?:\\S+\\.)?_DummyMetriplecticDiss defines no method of $h for this model " *
                    "and workspace")
                @test_throws nohook("_add_metriplectic_residual!") residual!(
                    out_nh, mod_nh, u_nh)
                @test_throws nohook("_add_metriplectic_jvp!") jvp!(out_nh, mod_nh, u_nh, v_nh)
                @test_throws nohook("_add_metriplectic_dg_residual!") Magnetohydrodynamics.dg_residual!(
                    out_nh, mod_nh, u_nh, u_nh2, dt_nh)
                @test_throws nohook("_add_metriplectic_dg_jvp!") Magnetohydrodynamics.dg_jvp!(
                    out_nh, mod_nh, u_nh, u_nh2, v_nh, dt_nh)
                c_nh = init_integrator(mod_nh, DiscreteGradient(), copy(u_nh), dt_nh)
                @test_throws nohook("_add_metriplectic_dg_residual!") step!(copy(u_nh), c_nh)
                @test_throws nohook("_add_metriplectic_residual!") verify_structure(
                    mod_nh, u_nh)
            end

            # Active CompositeDissipation forwards workspace and all four tendency/JVP hooks
            ev1 = Symbol[]
            ev2 = Symbol[]
            rec1 = _RecordingMetriplecticDiss(1, convert(T, 0.25), ev1)
            rec2 = _RecordingMetriplecticDiss(2, convert(T, 0.5), ev2)
            c_rec = CompositeDissipation(rec1, nothing, CompositeDissipation(rec2))
            mod_ideal_cmp = MetriplecticMHDPotential(mR, mZ, 2)
            mod_rec = MetriplecticMHDPotential(mR, mZ, 2; dissipation = c_rec)
            @test mod_rec.diss_work isa Tuple{NamedTuple, NamedTuple}
            @test ev1 == [:workspace]
            @test ev2 == [:workspace]
            u_rec = blob_metriplectic_mhd(mod_rec; phi0 = convert(T, 0.02))
            v_rec = fill(convert(T, 0.1), state_length(mod_rec))
            dt_rec = convert(T, 0.04)
            r_id = similar(u_rec)
            r_dc = similar(u_rec)
            residual!(r_id, mod_ideal_cmp, u_rec)
            residual!(r_dc, mod_rec, u_rec)
            @test ev1[end] === :residual && ev2[end] === :residual
            s_tot = convert(T, 0.75)
            lay_r = layout(mod_rec)
            @test isapprox(
                field_view(r_dc, lay_r, :m)[1, 1] - field_view(r_id, lay_r, :m)[1, 1],
                s_tot * field_view(u_rec, lay_r, :m)[1, 1]; rtol = convert(T, 16) * eps(T))
            @test isapprox(
                field_view(r_dc, lay_r, :stilde)[1, 1] -
                field_view(r_id, lay_r, :stilde)[1, 1],
                convert(T, 2) * s_tot * field_view(u_rec, lay_r, :stilde)[1, 1];
                rtol = convert(T, 16) * eps(T))
            @test isapprox(
                field_view(r_dc, lay_r, :varpi)[1, 1] -
                field_view(r_id, lay_r, :varpi)[1, 1],
                convert(T, 3) * s_tot * field_view(u_rec, lay_r, :varpi)[1, 1];
                rtol = convert(T, 16) * eps(T))

            jv_id = similar(u_rec)
            jv_dc = similar(u_rec)
            jvp!(jv_id, mod_ideal_cmp, u_rec, v_rec)
            jvp!(jv_dc, mod_rec, u_rec, v_rec)
            @test ev1[end] === :jvp && ev2[end] === :jvp
            @test isapprox(
                field_view(jv_dc, lay_r, :m)[1, 1] - field_view(jv_id, lay_r, :m)[1, 1],
                s_tot * field_view(v_rec, lay_r, :m)[1, 1]; rtol = convert(T, 16) * eps(T))

            F_id = similar(u_rec)
            F_dc = similar(u_rec)
            Magnetohydrodynamics.dg_residual!(F_id, mod_ideal_cmp, u_rec, u_rec, dt_rec)
            Magnetohydrodynamics.dg_residual!(F_dc, mod_rec, u_rec, u_rec, dt_rec)
            @test ev1[end] === :dg_residual && ev2[end] === :dg_residual
            @test isapprox(
                field_view(F_dc, lay_r, :m)[1, 1] - field_view(F_id, lay_r, :m)[1, 1],
                -dt_rec * s_tot * field_view(u_rec, lay_r, :m)[1, 1];
                rtol = convert(T, 16) * eps(T))

            dgj_id = similar(u_rec)
            dgj_dc = similar(u_rec)
            Magnetohydrodynamics.dg_jvp!(dgj_id, mod_ideal_cmp, u_rec, u_rec, v_rec, dt_rec)
            Magnetohydrodynamics.dg_jvp!(dgj_dc, mod_rec, u_rec, u_rec, v_rec, dt_rec)
            @test ev1[end] === :dg_jvp && ev2[end] === :dg_jvp
            @test isapprox(
                field_view(dgj_dc, lay_r, :m)[1, 1] - field_view(dgj_id, lay_r, :m)[1, 1],
                -dt_rec * s_tot * field_view(v_rec, lay_r, :m)[1, 1];
                rtol = convert(T, 16) * eps(T))
        end
    end

    @testset "Vector, aliasing, precision, and out-of-domain guards" begin
        for T in (Float64, Float32)
            mR, mZ = _make_meshes(T, 5, 5)
            model = MetriplecticMHDPotential(mR, mZ, 2)
            n = state_length(model)
            u = blob_metriplectic_mhd(model; phi0 = convert(T, 0.02))
            v = similar(u)
            fill!(v, convert(T, 0.01))
            out = similar(u)
            fill!(out, convert(T, 3.5))
            dt = convert(T, 0.05)

            # Length mismatch
            @test_throws r"^DimensionMismatch: mass_apply!: u has length" mass_apply!(
                out, model, zeros(T, n - 1))
            @test_throws r"^DimensionMismatch: residual!: r has length" residual!(
                zeros(T, n +
                         1), model, u)
            @test_throws r"^DimensionMismatch: jvp!: v has length" jvp!(out, model, u, zeros(T, n -
                                                                                                1))
            @test_throws r"^DimensionMismatch: dg_residual!: u_next has length" Magnetohydrodynamics.dg_residual!(
                out, model, u, zeros(T, n - 1), dt)
            @test_throws r"^DimensionMismatch: dg_jvp!: v has length" Magnetohydrodynamics.dg_jvp!(
                out, model, u, u, zeros(T, n - 1), dt)
            @test_throws r"^DimensionMismatch: time_reversal!: u has length" time_reversal!(
                out, model, zeros(T, n - 1))
            @test_throws r"^DimensionMismatch: time_reversal: u has length" time_reversal(
                model, zeros(T, n - 1))

            # Offset arrays
            u_off = _OffsetVec(copy(u))
            out_off = _OffsetVec(copy(out))
            @test_throws r"^ArgumentError: mass_apply!: u must use 1-based indexing" mass_apply!(
                out, model, u_off)
            @test_throws r"^ArgumentError: residual!: r must use 1-based indexing" residual!(out_off, model, u)
            @test_throws r"^ArgumentError: jvp!: v must use 1-based indexing" jvp!(out, model, u, u_off)
            @test_throws r"^ArgumentError: dg_residual!: u_prev must use 1-based indexing" Magnetohydrodynamics.dg_residual!(
                out, model, u_off, u, dt)
            @test_throws r"^ArgumentError: dg_jvp!: u_next must use 1-based indexing" Magnetohydrodynamics.dg_jvp!(
                out, model, u, u_off, v, dt)
            @test_throws r"^ArgumentError: time_reversal!: out must use 1-based indexing" time_reversal!(
                out_off, model, u)
            @test_throws r"^ArgumentError: time_reversal: u must use 1-based indexing" time_reversal(
                model, u_off)

            # Aliasing
            @test_throws r"^ArgumentError: mass_apply!: output aliases input u" mass_apply!(u, model, u)
            @test_throws r"^ArgumentError: residual!: output aliases input u" residual!(u, model, u)
            @test_throws r"^ArgumentError: jvp!: output aliases input u" jvp!(u, model, u, v)
            @test_throws r"^ArgumentError: jvp!: output aliases input v" jvp!(v, model, u, v)
            @test_throws r"^ArgumentError: dg_residual!: output aliases input u_prev" Magnetohydrodynamics.dg_residual!(
                u, model, u, v, dt)
            @test_throws r"^ArgumentError: dg_residual!: output aliases input u_next" Magnetohydrodynamics.dg_residual!(
                v, model, u, v, dt)
            @test_throws r"^ArgumentError: dg_jvp!: output aliases input v" Magnetohydrodynamics.dg_jvp!(
                v, model, u, u, v, dt)
            @test_throws r"^ArgumentError: time_reversal!: output aliases input u" time_reversal!(u, model, u)

            # Bool, non-Real, and abstract Real vector eltypes
            u_bool = fill(true, n)
            u_cplx = complex.(u)
            out_real = Vector{Real}(undef, n)
            u_real_bool = Real[i == 1 ? true : u[i] for i in 1:n]
            u_real_i64 = Real[i == 1 ? Int64(10^16 + 3) : u[i] for i in 1:n]
            @test_throws r"^ArgumentError: mass_apply!: u element type Bool" mass_apply!(out, model, u_bool)
            @test_throws r"^ArgumentError: residual!: u element type Complex" residual!(out, model, u_cplx)
            @test_throws r"^ArgumentError: time_reversal!: u element type Bool" time_reversal!(
                out, model, u_bool)
            @test_throws r"^ArgumentError: mass_apply!: output element type Real cannot hold" mass_apply!(
                out_real, model, u)
            @test_throws r"^ArgumentError: residual!: output element type Real cannot hold" residual!(
                out_real, model, u)
            @test_throws r"^ArgumentError: time_reversal!: output element type Real cannot hold" time_reversal!(
                out_real, model, u)
            @test_throws r"^ArgumentError: mass_apply!: u element type Real must be a concrete non-Bool Real" mass_apply!(
                out, model, u_real_bool)
            @test_throws r"^ArgumentError: time_reversal: u element type Real must be a concrete non-Bool Real" time_reversal(
                model, u_real_bool)
            @test_throws r"^ArgumentError: time_reversal: u element type Real must be a concrete non-Bool Real" time_reversal(
                model, u_real_i64)
            @test_throws r"^ArgumentError: invariants: u element type Real cannot be represented" invariants(
                model, u_real_i64)
            u_union_f = Union{Float64, Float32}[i == 1 ? 1.0 : Float32(u[i]) for i in 1:n]
            @test_throws r"^ArgumentError: invariants: u element type Union" invariants(
                model, u_union_f)

            # Invalid dt guards on dg_residual! and dg_jvp! (without mutating output)
            fill!(out, convert(T, 3.5))
            out_snap = copy(out)
            for bad_dt in (zero(T), -one(T), T(NaN), T(Inf), true)
                @test_throws r"^ArgumentError: dg_residual!: dt must be a finite positive Real" Magnetohydrodynamics.dg_residual!(
                    out, model, u, u, bad_dt)
                @test out == out_snap
                @test_throws r"^ArgumentError: dg_jvp!: dt must be a finite positive Real" Magnetohydrodynamics.dg_jvp!(
                    out, model, u, u, v, bad_dt)
                @test out == out_snap
            end

            # Narrowing Int64 (and Int32 into Float32) rejected; BigFloat output preserves BigFloat precision
            u_i64 = fill(Int64(10^9 + 7), n)
            @test_throws r"^ArgumentError: residual!: output element type .* cannot hold" residual!(
                out, model, u_i64)
            @test_throws r"^ArgumentError: mass_apply!: output element type .* cannot hold" mass_apply!(
                out, model, u_i64)
            @test_throws r"^ArgumentError: time_reversal!: output element type .* cannot hold" time_reversal!(
                out, model, u_i64)
            @test_throws r"^ArgumentError: time_reversal: u element type .* cannot be represented" time_reversal(
                model, u_i64)

            if T === Float32
                @test_throws r"^ArgumentError: residual!: output element type Float32 cannot hold" residual!(
                    out, model, Float64.(u))
                u_i32 = fill(Int32(10^8 + 7), n)
                @test_throws r"^ArgumentError: mass_apply!: output element type Float32 cannot hold" mass_apply!(
                    out, model, u_i32)
                @test_throws r"^ArgumentError: residual!: output element type Float32 cannot hold" residual!(
                    out, model, u_i32)
                @test_throws r"^ArgumentError: jvp!: output element type Float32 cannot hold" jvp!(
                    out, model, u_i32, v)
                @test_throws r"^ArgumentError: dg_residual!: output element type Float32 cannot hold" Magnetohydrodynamics.dg_residual!(
                    out, model, u_i32, u, dt)
                @test_throws r"^ArgumentError: dg_jvp!: output element type Float32 cannot hold" Magnetohydrodynamics.dg_jvp!(
                    out, model, u_i32, u, v, dt)
                @test_throws r"^ArgumentError: time_reversal!: output element type Float32 cannot hold" time_reversal!(
                    out, model, u_i32)
                @test_throws r"^ArgumentError: time_reversal: u element type Int32 cannot be represented" time_reversal(
                    model, u_i32)
                @test_throws r"^ArgumentError: invariants: u element type Int32 cannot be represented" invariants(
                    model, u_i32)
                # Lossless Int16 into Float32 succeeds
                u_i16 = fill(Int16(7), n)
                @test time_reversal!(out, model, u_i16) === out
                @test eltype(time_reversal(model, u_i16)) === Float32
            end

            # Wider BigFloat output with Int64 input computes in BigFloat without Float64 downgrade
            out_big_from_i64 = Vector{BigFloat}(undef, n)
            out_big_from_big = Vector{BigFloat}(undef, n)
            u_i64_pos = Vector{Int64}(undef, n)
            fill!(u_i64_pos, Int64(10^16 + 3))
            # Shift stilde/varpi/phi to small values so exp((gamma-1)*s/m) stays O(1)
            field_view(u_i64_pos, layout(model), :stilde) .= Int64(10^15 + 5)
            field_view(u_i64_pos, layout(model), :varpi) .= Int64(10^12 + 7)
            field_view(u_i64_pos, layout(model), :phi) .= Int64(10^10 + 11)
            mass_apply!(out_big_from_i64, model, u_i64_pos)
            mass_apply!(out_big_from_big, model, BigFloat.(u_i64_pos))
            @test norm(out_big_from_i64 .- out_big_from_big) <=
                  BigFloat(1e-60) * norm(out_big_from_big)

            # Non-positive m inside hot kernels returns NaN (never throws DomainError)
            u_neg = copy(u)
            field_view(u_neg, layout(model), :m) .= -one(T)
            res_neg = similar(u)
            @test residual!(res_neg, model, u_neg) === res_neg
            @test any(isnan, res_neg)
            jv_neg = similar(u)
            @test jvp!(jv_neg, model, u_neg, v) === jv_neg
            @test any(isnan, jv_neg)
            dgr_neg = similar(u)
            @test Magnetohydrodynamics.dg_residual!(dgr_neg, model, u, u_neg, dt) ===
                  dgr_neg
            @test any(isnan, dgr_neg)
            dgj_neg = similar(u)
            @test Magnetohydrodynamics.dg_jvp!(dgj_neg, model, u, u_neg, v, dt) === dgj_neg
            @test any(isnan, dgj_neg)

            # invariants evaluates minima without clamping and reports NaN internal_energy / min_temperature on m <= 0
            inv_neg = invariants(model, u_neg)
            @test inv_neg.min_m < zero(T)
            @test inv_neg.min_density < zero(T)
            @test isnan(inv_neg.internal_energy)
            @test isnan(inv_neg.min_temperature)

            # project_constraints! rejects non-positive m and non-finite varpi/stilde without mutating u
            u_neg_snap = copy(u_neg)
            @test_throws r"^ArgumentError: project_constraints!: density m must be finite and strictly positive" project_constraints!(
                u_neg, model)
            @test u_neg == u_neg_snap
            for bad_val in (T(NaN), T(Inf))
                u_bad_vp = copy(u)
                field_view(u_bad_vp, layout(model), :varpi)[1, 1] = bad_val
                u_bad_vp_snap = copy(u_bad_vp)
                @test_throws r"^ArgumentError: project_constraints!: varpi contains non-finite entries" project_constraints!(
                    u_bad_vp, model)
                @test isequal(u_bad_vp, u_bad_vp_snap)

                u_bad_st = copy(u)
                field_view(u_bad_st, layout(model), :stilde)[1, 1] = bad_val
                u_bad_st_snap = copy(u_bad_st)
                @test_throws r"^ArgumentError: project_constraints!: stilde contains non-finite entries" project_constraints!(
                    u_bad_st, model)
                @test isequal(u_bad_st, u_bad_st_snap)
            end

            # Subnormal positive density m with zero stilde stays finite across residual!, jvp!,
            # dg_residual!, dg_jvp!, and ForwardDiff.derivative of dg_residual!
            u_sub_m = zeros(T, n)
            field_view(u_sub_m, layout(model), :m) .= floatmin(T) / convert(T, 100)
            v_sub_m = ones(T, n)
            out_r_sub = similar(u_sub_m)
            out_j_sub = similar(u_sub_m)
            out_dr_sub = similar(u_sub_m)
            out_dj_sub = similar(u_sub_m)
            residual!(out_r_sub, model, u_sub_m)
            jvp!(out_j_sub, model, u_sub_m, v_sub_m)
            Magnetohydrodynamics.dg_residual!(out_dr_sub, model, u_sub_m, u_sub_m, dt)
            Magnetohydrodynamics.dg_jvp!(out_dj_sub, model, u_sub_m, u_sub_m, v_sub_m, dt)
            @test all(isfinite, out_r_sub)
            @test all(isfinite, out_j_sub)
            @test all(isfinite, out_dr_sub)
            @test all(isfinite, out_dj_sub)
            out_dj_sub_ad = ForwardDiff.derivative(
                t -> begin
                    Ft = similar(u_sub_m, typeof(t))
                    Magnetohydrodynamics.dg_residual!(
                        Ft, model, u_sub_m, u_sub_m .+ t .* v_sub_m, dt)
                    Ft
                end,
                zero(T))
            @test all(isfinite, out_dj_sub_ad)
            @test norm(out_dj_sub .- out_dj_sub_ad) <=
                  convert(T, 8) * eps(T) * max(norm(out_dj_sub_ad), one(T))

            # Large negative stilde where Tv underflows to zero keeps residual! and jvp! finite
            for (m_neg, st_neg) in (
                (one(T), T === Float64 ? -1.0e160 : -1.0f20),
                (T === Float64 ? 1.0e-200 : 1.0f-25, T === Float64 ? -1.0e200 : -1.0f25)
            )
                u_neg_st = zeros(T, n)
                field_view(u_neg_st, layout(model), :m) .= m_neg
                field_view(u_neg_st, layout(model), :stilde) .= st_neg
                r_neg_st = similar(u_neg_st)
                jv_neg_st = similar(u_neg_st)
                residual!(r_neg_st, model, u_neg_st)
                jvp!(jv_neg_st, model, u_neg_st, v_sub_m)
                @test all(isfinite, r_neg_st)
                @test all(isfinite, jv_neg_st)
            end

            # Minimal 1x1 p = 2 mesh dg_residual! and dg_jvp! match ForwardDiff
            mR1, mZ1 = _make_meshes(T, 1, 1)
            mod1 = MetriplecticMHDPotential(mR1, mZ1, 2)
            u1_m = blob_metriplectic_mhd(mod1; phi0 = convert(T, 0.01))
            v1_m = fill(convert(T, 0.02), state_length(mod1))
            F1_m = similar(u1_m)
            dgj1_m = similar(u1_m)
            Magnetohydrodynamics.dg_residual!(F1_m, mod1, u1_m, u1_m, dt)
            Magnetohydrodynamics.dg_jvp!(dgj1_m, mod1, u1_m, u1_m, v1_m, dt)
            dgj1_ad = ForwardDiff.derivative(
                t -> begin
                    Ft = similar(u1_m, typeof(t))
                    Magnetohydrodynamics.dg_residual!(
                        Ft, mod1, u1_m, u1_m .+ t .* v1_m, dt)
                    Ft
                end,
                zero(T))
            @test all(isfinite, F1_m) && all(isfinite, dgj1_m)
            @test norm(dgj1_m .- dgj1_ad) <=
                  convert(T, 8) * eps(T) * max(norm(dgj1_ad), one(T))

            # Overflow-safe product-quotient helper _mt_mul_div
            big_a = T === Float64 ? 1.0e200 : 1.0f25
            @test isfinite(Magnetohydrodynamics._mt_mul_div(big_a, big_a, big_a))
            @test abs(Magnetohydrodynamics._mt_mul_div(big_a, big_a, big_a) - big_a) <=
                  convert(T, 8) * eps(T) * big_a

            if T === Float32
                mod16 = MetriplecticMHDPotential(
                    UniformMesh(5, 0.9f0 .. 1.1f0), UniformMesh(5, -0.1f0 .. 0.1f0), 2;
                    n_bg = 1.0f-16, T_bg = 1.0f0)
                u16 = blob_metriplectic_mhd(
                    mod16; blobs = ((1.0f0, 0.0f0, 0.05f0, 1.0f-16, 0.5f0),), phi0 = 1.0f-8)
                v16 = fill(1.0f-16, state_length(mod16))
                out_dgj16 = similar(u16)
                Magnetohydrodynamics.dg_jvp!(out_dgj16, mod16, u16, u16, v16, 0.05f0)
                @test all(isfinite, out_dgj16)
            end
        end
    end

    @testset "Analytic jvp! and dg_jvp! vs ForwardDiff, 0-byte hot paths, T-parity, and verify_structure" begin
        for T in (Float64, Float32)
            tol_jvp = convert(T, 8) * eps(T)
            tol_tp = convert(T, 16) * eps(T)
            dt = convert(T, 0.05)

            for graded in (false, true)
                for p in (1, 2, 3, 4)
                    mR, mZ = _make_meshes(T, 5, 5; graded = graded)
                    for wall_bc in (:isolated, :dirichlet)
                        # Test full p=1:4 for :isolated and p=2 for :dirichlet
                        (wall_bc === :dirichlet && (p != 2 || graded)) && continue
                        model = MetriplecticMHDPotential(mR, mZ, p; wall_bc = wall_bc)
                        _mt1_check_jvp_parity_structure(
                            model, T, p, graded, wall_bc, dt, tol_jvp, tol_tp)
                    end
                end
            end
        end
    end
end

@testset "MetriplecticMHDPotential constraint PCG reaches the true residual and reports non-convergence" begin
    # A cold solve on 16x16, p = 3 with density contrast 1e6 leaves a true residual of
    # S_m phi = b near 8e-12 after one PCG pass; the refinement pass brings it to a few tens of
    # eps.
    model = MetriplecticMHDPotential(
        UniformMesh(16, 9.5 .. 10.5), UniformMesh(16, -0.5 .. 0.5), 3)
    u = blob_metriplectic_mhd(model; blobs = ((9.85, 0.02, 0.15, 1e6, 2.0),), phi0 = 0.05)
    phi = field_view(u, layout(model), :phi)
    fill!(phi, 0.0)
    project_constraints!(u, model)
    pw = model.pcg_work
    Ap = similar(pw.rhs)
    Magnetohydrodynamics._apply_S_m_precomputed!(
        Ap, model.geom.fs_dir, phi, model.work)
    @test norm(Ap .- pw.rhs) / norm(pw.rhs) <= 100 * eps(Float64)

    # An exact warm start stays exact: the solve scales by a power of two, so the scaled guess
    # carries no rounding error that S_m could amplify above the PCG tolerance.
    m32 = MetriplecticMHDPotential(
        UniformMesh(64, 9.5f0 .. 10.5f0), UniformMesh(64, -0.5f0 .. 0.5f0), 2)
    u32 = blob_metriplectic_mhd(m32; phi0 = 0.05f0)
    phi32 = copy(field_view(u32, layout(m32), :phi))
    Magnetohydrodynamics._apply_S_m_precomputed!(
        m32.pcg_work.rhs, m32.geom.fs_dir, phi32, m32.work)
    phi32_in = copy(phi32)
    Magnetohydrodynamics._elliptic_pcg_solve!(phi32, m32.geom.fs_dir, m32.work, m32.pcg_work)
    @test phi32 == phi32_in

    # A PCG capped at one iteration per pass cannot converge, and the solve says so.
    for T in (Float64, Float32)
        m = MetriplecticMHDPotential(
            UniformMesh(8, T(9.5) .. T(10.5)), UniformMesh(8, T(-0.5) .. T(0.5)), 2)
        u_T = blob_metriplectic_mhd(m; phi0 = T(0.05))
        project_constraints!(u_T, m)
        phi_T = zeros(T, size(field_view(u_T, layout(m), :phi)))
        @test_throws r"^ArgumentError: project_constraints!: elliptic PCG did not converge" Magnetohydrodynamics._elliptic_pcg_solve!(
            phi_T, m.geom.fs_dir, m.work, m.pcg_work; maxiter = 1)
    end
end

@testset "MetriplecticMHDPreconditioner non-finite or zero residual" begin
    # A non-finite residual entry gives an all-NaN z; an all-zero residual gives z = 0.
    for T in (Float64, Float32)
        mR, mZ = _make_meshes(T, 6, 5)
        for model in (MetriplecticMHDPotential(mR, mZ, 2), MetriplecticMHDClebsch(mR, mZ, 2))
            u = blob_metriplectic_mhd(model)
            pc = MetriplecticMHDPreconditioner(model)
            GeometricSolvers.refresh!(pc, u, convert(T, 0.025))
            n = state_length(model)
            z = zeros(T, n)
            for bad in (T(NaN), T(Inf), -T(Inf))
                r = ones(T, n)
                r[1] = bad
                fill!(z, zero(T))
                GeometricSolvers.apply_preconditioner!(z, pc, r)
                @test all(isnan, z)
            end
            fill!(z, T(NaN))
            GeometricSolvers.apply_preconditioner!(z, pc, zeros(T, n))
            @test all(iszero, z)
        end
    end
end

@testset "DiscreteGradient conservation, temporal order, and controls" begin
    @testset "10-step exact conservation across p in 1:4, uniform/graded, Float64/Float32" begin
        for T in (Float64, Float32)
            drift_bound = T === Float64 ? 1e-11 : 5.0f-4
            f_abstol = T === Float64 ? 1e-13 : 2.0f-6
            dt = convert(T, 0.01)

            for graded in (false, true)
                for p in 1:4
                    N = p <= 2 ? 5 : 4
                    mR, mZ = _make_meshes(T, N, N; graded = graded)
                    model = MetriplecticMHDPotential(mR, mZ, p)
                    u0 = blob_metriplectic_mhd(
                        model; blobs = _smooth_blobs(T), phi0 = convert(T, 0.03))
                    inv0 = invariants(model, u0)
                    @test inv0.energy isa T
                    @test inv0.min_density > zero(T)
                    @test inv0.min_temperature > zero(T)

                    pc = MetriplecticMHDPreconditioner(model)
                    ls = GeometricSolvers.GMRES(;
                        maxiter = 100, restart = 50, flexible = true,
                        preconditioner = pc, forcing = GeometricSolvers.EisenstatWalkerChoice2())
                    cache = init_integrator(
                        model, DiscreteGradient(), u0, dt; linsolve = ls, f_abstol = f_abstol)
                    u = copy(u0)

                    max_e = zero(T)
                    max_m = zero(T)
                    max_s = zero(T)
                    max_ml2 = zero(T)
                    max_sl2 = zero(T)
                    max_ms = zero(T)
                    for _ in 1:10
                        res_s = step!(u, cache)
                        @test res_s.code == GeometricSolvers.SUCCESS
                        invk = invariants(model, u)
                        max_e = max(max_e, abs(invk.energy - inv0.energy) /
                                           max(abs(inv0.energy), one(T)))
                        max_m = max(max_m, abs(invk.mass - inv0.mass) /
                                           max(abs(inv0.mass), one(T)))
                        max_s = max(max_s, abs(invk.entropy - inv0.entropy) /
                                           max(abs(inv0.entropy), one(T)))
                        max_ml2 = max(max_ml2, abs(invk.m_l2 - inv0.m_l2) /
                                               max(abs(inv0.m_l2), one(T)))
                        max_sl2 = max(max_sl2,
                            abs(invk.stilde_l2 - inv0.stilde_l2) /
                            max(abs(inv0.stilde_l2), one(T)))
                        max_ms = max(max_ms,
                            abs(invk.m_stilde_cross - inv0.m_stilde_cross) /
                            max(abs(inv0.m_stilde_cross), one(T)))
                    end

                    @test norm(u .- u0) > zero(T)
                    @test max_e <= drift_bound
                    @test max_m <= drift_bound
                    @test max_s <= drift_bound
                    @test max_ml2 <= drift_bound
                    @test max_sl2 <= drift_bound
                    @test max_ms <= drift_bound
                end
            end
        end
    end

    @testset "Ideal wall_bc = :dirichlet DiscreteGradient conservation (12x12 from rest and p in 1:4)" begin
        # 12x12 from rest (phi0 = 0, UMFPACKFactorization)
        mR12, mZ12 = _make_meshes(Float64, 12, 12)
        mod12 = MetriplecticMHDPotential(mR12, mZ12, 2; wall_bc = :dirichlet)
        u12 = blob_metriplectic_mhd(
            mod12; blobs = ((9.85, 0.0, 0.04, 0.2, 0.5),), phi0 = 0.0)
        @test verify_structure(mod12, u12).passed === true
        inv0_12 = invariants(mod12, u12)
        c12 = init_integrator(mod12, DiscreteGradient(), u12, 0.02;
            linsolve = GeometricSolvers.UMFPACKFactorization(), f_abstol = 1e-13)
        max_e12 = 0.0
        max_m12 = 0.0
        max_s12 = 0.0
        max_ml2_12 = 0.0
        max_sl2_12 = 0.0
        max_ms_12 = 0.0
        for _ in 1:4
            @test step!(u12, c12).code == GeometricSolvers.SUCCESS
            ir = invariants(mod12, u12)
            max_e12 = max(max_e12, abs(ir.energy - inv0_12.energy) /
                                   max(abs(inv0_12.energy), 1.0))
            max_m12 = max(max_m12, abs(ir.mass - inv0_12.mass) /
                                   max(abs(inv0_12.mass), 1.0))
            max_s12 = max(max_s12, abs(ir.entropy - inv0_12.entropy) /
                                   max(abs(inv0_12.entropy), 1.0))
            max_ml2_12 = max(max_ml2_12, abs(ir.m_l2 - inv0_12.m_l2) /
                                         max(abs(inv0_12.m_l2), 1.0))
            max_sl2_12 = max(max_sl2_12,
                abs(ir.stilde_l2 - inv0_12.stilde_l2) /
                max(abs(inv0_12.stilde_l2), 1.0))
            max_ms_12 = max(max_ms_12,
                abs(ir.m_stilde_cross - inv0_12.m_stilde_cross) /
                max(abs(inv0_12.m_stilde_cross), 1.0))
        end
        @test max_e12 <= 1e-11
        @test max_m12 <= 1e-11
        @test max_s12 <= 1e-11
        @test max_ml2_12 <= 1e-11
        @test max_sl2_12 <= 1e-11
        @test max_ms_12 <= 1e-11

        # Smooth blob across p in 1:4 in Float64 and Float32
        for T in (Float64, Float32)
            drift_bound = T === Float64 ? 1e-11 : 5.0f-4
            f_abstol = T === Float64 ? 1e-13 : 2.0f-6
            for p in 1:4
                N = p <= 2 ? 5 : 4
                mR, mZ = _make_meshes(T, N, N)
                mod_d = MetriplecticMHDPotential(mR, mZ, p; wall_bc = :dirichlet)
                u_d = blob_metriplectic_mhd(
                    mod_d; blobs = _smooth_blobs(T), phi0 = convert(T, 0.03))
                @test verify_structure(mod_d, u_d).passed === true
                inv0 = invariants(mod_d, u_d)
                pc_d = MetriplecticMHDPreconditioner(mod_d)
                ls_d = GeometricSolvers.GMRES(;
                    maxiter = 100, restart = 50, flexible = true,
                    preconditioner = pc_d, forcing = GeometricSolvers.EisenstatWalkerChoice2())
                c_d = init_integrator(
                    mod_d, DiscreteGradient(), u_d, convert(T, 0.01);
                    linsolve = ls_d, f_abstol = f_abstol)
                max_e = zero(T)
                max_m = zero(T)
                max_s = zero(T)
                max_ml2 = zero(T)
                max_sl2 = zero(T)
                max_ms = zero(T)
                for _ in 1:5
                    @test step!(u_d, c_d).code == GeometricSolvers.SUCCESS
                    ir = invariants(mod_d, u_d)
                    max_e = max(max_e, abs(ir.energy - inv0.energy) /
                                       max(abs(inv0.energy), one(T)))
                    max_m = max(max_m, abs(ir.mass - inv0.mass) /
                                       max(abs(inv0.mass), one(T)))
                    max_s = max(max_s, abs(ir.entropy - inv0.entropy) /
                                       max(abs(inv0.entropy), one(T)))
                    max_ml2 = max(max_ml2, abs(ir.m_l2 - inv0.m_l2) /
                                           max(abs(inv0.m_l2), one(T)))
                    max_sl2 = max(max_sl2,
                        abs(ir.stilde_l2 - inv0.stilde_l2) /
                        max(abs(inv0.stilde_l2), one(T)))
                    max_ms = max(max_ms,
                        abs(ir.m_stilde_cross - inv0.m_stilde_cross) /
                        max(abs(inv0.m_stilde_cross), one(T)))
                end
                @test max_e <= drift_bound
                @test max_m <= drift_bound
                @test max_s <= drift_bound
                @test max_ml2 <= drift_bound
                @test max_sl2 <= drift_bound
                @test max_ms <= drift_bound
            end
        end
    end

    @testset "Temporal convergence order 2, ImplicitMidpoint comparison, and RawBracket control" begin
        for T in (Float64, Float32)
            mR, mZ = _make_meshes(T, 5, 5)
            model = MetriplecticMHDPotential(mR, mZ, 2)
            u0 = blob_metriplectic_mhd(
                model; blobs = _smooth_blobs(T), phi0 = convert(T, 0.05))
            pc = MetriplecticMHDPreconditioner(model)
            f_abstol = T === Float64 ? 1e-13 : 2.0f-6
            ls = GeometricSolvers.GMRES(; maxiter = 100, restart = 50, flexible = true,
                preconditioner = pc, forcing = GeometricSolvers.EisenstatWalkerChoice2())

            # Temporal convergence order 2.0 ± 0.15
            T_end = convert(T, 0.08)
            dts = T === Float64 ? (0.04, 0.02, 0.01) : (0.04f0, 0.02f0, 0.01f0)
            dt_ref = last(dts) / convert(T, 4)
            u_ref = copy(u0)
            cache_ref = init_integrator(
                model, DiscreteGradient(), u0, dt_ref; linsolve = ls, f_abstol = f_abstol)
            r_ref = integrate!(u_ref, cache_ref, round(Int, T_end / dt_ref))
            @test r_ref.converged

            errs = T[]
            for dt_c in dts
                uc = copy(u0)
                cc = init_integrator(
                    model, DiscreteGradient(), u0, dt_c; linsolve = ls, f_abstol = f_abstol)
                rc = integrate!(uc, cc, round(Int, T_end / dt_c))
                @test rc.converged
                push!(errs, convert(T, norm(uc .- u_ref) / norm(u_ref)))
            end
            order1 = log2(Float64(errs[1]) / Float64(errs[2]))
            order2 = log2(Float64(errs[2]) / Float64(errs[3]))
            @test 1.85 <= order1 <= 2.15
            @test 1.85 <= order2 <= 2.15

            # ImplicitMidpoint conserves mass and entropy while showing strictly larger O(dt^2) energy oscillation
            dt_cmp = convert(T, 0.04)
            inv0 = invariants(model, u0)
            u_dg = copy(u0)
            u_im = copy(u0)
            c_dg = init_integrator(
                model, DiscreteGradient(), u0, dt_cmp; linsolve = ls, f_abstol = f_abstol)
            c_im = init_integrator(
                model, ImplicitMidpoint(), u0, dt_cmp; linsolve = ls, f_abstol = f_abstol)
            drift_dg_e = zero(T)
            drift_im_e = zero(T)
            drift_im_m = zero(T)
            drift_im_s = zero(T)
            for _ in 1:8
                @test step!(u_dg, c_dg).code == GeometricSolvers.SUCCESS
                @test step!(u_im, c_im).code == GeometricSolvers.SUCCESS
                idg = invariants(model, u_dg)
                iim = invariants(model, u_im)
                drift_dg_e = max(drift_dg_e, abs(idg.energy - inv0.energy) /
                                             abs(inv0.energy))
                drift_im_e = max(drift_im_e, abs(iim.energy - inv0.energy) /
                                             abs(inv0.energy))
                drift_im_m = max(drift_im_m, abs(iim.mass - inv0.mass) / abs(inv0.mass))
                drift_im_s = max(drift_im_s, abs(iim.entropy - inv0.entropy) /
                                             abs(inv0.entropy))
            end
            @test drift_im_e > convert(T, 10) * max(drift_dg_e, eps(T))
            @test drift_im_m <= (T === Float64 ? 1e-11 : 5.0f-4)
            @test drift_im_s <= (T === Float64 ? 1e-11 : 5.0f-4)

            # RawBracket negative control (under-integrated nq = 2 at p = 2) breaks conservation
            # while CyclicBracket retains exact conservation on the identical quadrature grid
            mR_r, mZ_r = _make_meshes(T, 6, 6)
            mod_cyc_r = MetriplecticMHDPotential(
                mR_r, mZ_r, 2; nq = 2, n_bg = convert(T, 0.5), bracket = :cyclic)
            mod_raw_r = MetriplecticMHDPotential(
                mR_r, mZ_r, 2; nq = 2, n_bg = convert(T, 0.5), bracket = :raw)
            blob_r = ((
                convert(T, 9.85), zero(T), convert(T, 0.14), one(T), convert(T, 10.0)),)
            phi0_r = convert(T, 0.2)
            dt_r = convert(T, 0.02)
            f_re_r = T === Float64 ? 0.0 : 5.0f-5

            u_cyc_r = blob_metriplectic_mhd(mod_cyc_r; blobs = blob_r, phi0 = phi0_r)
            inv0_cyc_r = invariants(mod_cyc_r, u_cyc_r)
            pc_cyc_r = MetriplecticMHDPreconditioner(mod_cyc_r)
            ls_cyc_r = GeometricSolvers.GMRES(;
                maxiter = 100, restart = 50, flexible = true,
                preconditioner = pc_cyc_r, forcing = GeometricSolvers.EisenstatWalkerChoice2())
            c_cyc_r = init_integrator(
                mod_cyc_r, DiscreteGradient(), u_cyc_r, dt_r;
                linsolve = ls_cyc_r, f_abstol = f_abstol, f_reltol = f_re_r)
            max_cyc_drift = zero(T)
            for _ in 1:20
                @test step!(u_cyc_r, c_cyc_r).code == GeometricSolvers.SUCCESS
                ic = invariants(mod_cyc_r, u_cyc_r)
                max_cyc_drift = max(max_cyc_drift, abs(ic.energy - inv0_cyc_r.energy) /
                                                   abs(inv0_cyc_r.energy))
            end

            u_raw_r = blob_metriplectic_mhd(mod_raw_r; blobs = blob_r, phi0 = phi0_r)
            inv0_raw_r = invariants(mod_raw_r, u_raw_r)
            pc_raw_r = MetriplecticMHDPreconditioner(mod_raw_r)
            ls_raw_r = GeometricSolvers.GMRES(;
                maxiter = 100, restart = 50, flexible = true,
                preconditioner = pc_raw_r, forcing = GeometricSolvers.EisenstatWalkerChoice2())
            c_raw_r = init_integrator(
                mod_raw_r, DiscreteGradient(), u_raw_r, dt_r;
                linsolve = ls_raw_r, f_abstol = f_abstol, f_reltol = f_re_r)
            max_raw_drift = zero(T)
            for _ in 1:20
                rs = step!(u_raw_r, c_raw_r)
                rs.code == GeometricSolvers.SUCCESS || break
                iraw = invariants(mod_raw_r, u_raw_r)
                max_raw_drift = max(
                    max_raw_drift,
                    abs(iraw.energy - inv0_raw_r.energy) / abs(inv0_raw_r.energy),
                    abs(iraw.stilde_l2 - inv0_raw_r.stilde_l2) / abs(inv0_raw_r.stilde_l2)
                )
            end
            if T === Float64
                @test max_cyc_drift <= 1e-11
                @test max_raw_drift > 1e-8
            else
                @test max_cyc_drift <= 5.0f-4
                @test max_raw_drift > 1.0f-2
                @test max_raw_drift > 1.0f3 * max(max_cyc_drift, eps(Float32))
            end
        end
    end
end

@testset "MetriplecticMHDPreconditioner and blob initial conditions" begin
    @testset "Preconditioner SPD, guards, 0-byte apply, and subnormal n_bg safety" begin
        for T in (Float64, Float32)
            mR, mZ = _make_meshes(T, 6, 5)
            model = MetriplecticMHDPotential(mR, mZ, 2)
            pc = MetriplecticMHDPreconditioner(model)
            @test eltype(pc) === T
            n = state_length(model)
            u = blob_metriplectic_mhd(model; phi0 = convert(T, 0.02))
            dt = convert(T, 0.05)

            # Constructor and refresh! guards
            @test_throws r"^ArgumentError: MetriplecticMHDPreconditioner: density_exponent must be a finite Real" MetriplecticMHDPreconditioner(
                model; density_exponent = true)
            @test_throws r"^ArgumentError: MetriplecticMHDPreconditioner: density_exponent must be a finite Real" MetriplecticMHDPreconditioner(
                model; density_exponent = T(NaN))

            z = zeros(T, n)
            r = ones(T, n)
            @test_throws r"^ArgumentError: apply_preconditioner!: preconditioner has not been refreshed" GeometricSolvers.apply_preconditioner!(
                z, pc, r)
            @test_throws r"^ArgumentError: refresh!: c must be a finite positive Real" GeometricSolvers.refresh!(
                pc, u, zero(T))
            @test_throws r"^ArgumentError: refresh!: c must be a finite positive Real" GeometricSolvers.refresh!(
                pc, u, true)

            for s in (2, 3)
                c_multi = init_integrator(model, GaussLegendreRK(s), u, dt;
                    linsolve = GMRES(; flexible = true, preconditioner = MetriplecticMHDPreconditioner(model)))
                @test_throws Regex("^ArgumentError: refresh!: MetriplecticMHDPreconditioner supports ImplicitMidpoint, DiscreteGradient and GaussLegendreRK\\(1\\), got GaussLegendreRK\\($s\\)") step!(
                    copy(u), c_multi)
            end

            # 3-arg refresh! and SPD check on P_phi block
            GeometricSolvers.refresh!(pc, u, dt / convert(T, 2))
            @test_throws r"^ArgumentError: apply_preconditioner!: z must not alias r" GeometricSolvers.apply_preconditioner!(
                r, pc, r)

            rng = MersenneTwister(314)
            r1 = zeros(T, n)
            r2 = zeros(T, n)
            field_view(r1, layout(model), :phi) .= convert.(
                T, randn(rng, size(field_view(r1, layout(model), :phi))...))
            field_view(r2, layout(model), :phi) .= convert.(
                T, randn(rng, size(field_view(r2, layout(model), :phi))...))
            z1 = similar(r1)
            z2 = similar(r2)
            GeometricSolvers.apply_preconditioner!(z1, pc, r1)
            GeometricSolvers.apply_preconditioner!(z2, pc, r2)
            # For r_varpi = 0, z_phi = -P_phi * (r_phi / c) => -dot(r_phi, z_phi) > 0 and symmetric
            p1 = field_view(r1, layout(model), :phi)
            p2 = field_view(r2, layout(model), :phi)
            zp1 = field_view(z1, layout(model), :phi)
            zp2 = field_view(z2, layout(model), :phi)
            @test -dot(p1, zp1) > zero(T)
            @test -dot(p2, zp2) > zero(T)
            sym_err = abs(dot(p1, zp2) - dot(p2, zp1))
            sym_scale = max(norm(p1) * norm(zp2), norm(p2) * norm(zp1), one(T))
            @test sym_err <= convert(T, 64) * eps(T) * sym_scale

            # 0-byte apply_preconditioner! on Vector and SubArray (skipped where --check-bounds=yes)
            V = convert.(T, randn(rng, n, 2))
            r_sub = @view V[:, 2]
            z_sub = @view V[:, 1]
            if Base.JLOptions().check_bounds != 1
                @test min_allocated(GeometricSolvers.apply_preconditioner!, z1, pc, r1) == 0
                @test min_allocated(GeometricSolvers.apply_preconditioner!, z_sub, pc, r_sub) ==
                      0
            end

            # 5-arg refresh! distinguishes DiscreteGradient (m_x) from ImplicitMidpoint (m_mid) when u_prev != x
            u_prev_5 = copy(u)
            x_5 = copy(u)
            field_view(x_5, layout(model), :m) .*= convert(T, 3.0)
            u_mid_5 = convert(T, 0.5) .* (u_prev_5 .+ x_5)
            c_half = dt / convert(T, 2)

            pc_x_ref = MetriplecticMHDPreconditioner(model)
            GeometricSolvers.refresh!(pc_x_ref, x_5, c_half)
            pc_mid_ref = MetriplecticMHDPreconditioner(model)
            GeometricSolvers.refresh!(pc_mid_ref, u_mid_5, c_half)

            cache_dg = init_integrator(model, DiscreteGradient(), u_prev_5, dt)
            copyto!(cache_dg.params.u_prev, u_prev_5)
            pc_dg5 = MetriplecticMHDPreconditioner(model)
            GeometricSolvers.refresh!(pc_dg5, nothing, x_5, r1, cache_dg.params)
            @test pc_dg5.ready === true
            z_x_ref = similar(r1)
            z_mid_ref = similar(r1)
            z_dg5 = similar(r1)
            GeometricSolvers.apply_preconditioner!(z_x_ref, pc_x_ref, r1)
            GeometricSolvers.apply_preconditioner!(z_mid_ref, pc_mid_ref, r1)
            GeometricSolvers.apply_preconditioner!(z_dg5, pc_dg5, r1)
            @test z_dg5 == z_x_ref
            @test norm(z_dg5 .- z_mid_ref) > convert(T, 1e-2) * norm(z_x_ref)

            cache_im = init_integrator(model, ImplicitMidpoint(), u_prev_5, dt)
            copyto!(cache_im.params.u_prev, u_prev_5)
            pc_im5 = MetriplecticMHDPreconditioner(model)
            GeometricSolvers.refresh!(pc_im5, nothing, x_5, r1, cache_im.params)
            @test pc_im5.ready === true
            z_im5 = similar(r1)
            GeometricSolvers.apply_preconditioner!(z_im5, pc_im5, r1)
            @test isapprox(z_im5, z_mid_ref; rtol = convert(T, 16) * eps(T))
            @test norm(z_im5 .- z_x_ref) > convert(T, 1e-2) * norm(z_mid_ref)

            # Both MetriplecticStrangSplitting substeps apply S_m at m_next = x, so the
            # 5-arg refresh! scales at m_x; the dissipative substep carries dt / 2.
            cache_st = init_integrator(model, MetriplecticStrangSplitting(), u_prev_5, dt)
            for (sp, c_sp) in ((cache_st.params.rev_params, c_half),
                (cache_st.params.diss_params, c_half / convert(T, 2)))
                copyto!(sp.u_prev, u_prev_5)
                pc_st_x = MetriplecticMHDPreconditioner(model)
                GeometricSolvers.refresh!(pc_st_x, x_5, c_sp)
                pc_st_mid = MetriplecticMHDPreconditioner(model)
                GeometricSolvers.refresh!(pc_st_mid, u_mid_5, c_sp)
                pc_st5 = MetriplecticMHDPreconditioner(model)
                GeometricSolvers.refresh!(pc_st5, nothing, x_5, r1, sp)
                z_st_x = similar(r1)
                z_st_mid = similar(r1)
                z_st5 = similar(r1)
                GeometricSolvers.apply_preconditioner!(z_st_x, pc_st_x, r1)
                GeometricSolvers.apply_preconditioner!(z_st_mid, pc_st_mid, r1)
                GeometricSolvers.apply_preconditioner!(z_st5, pc_st5, r1)
                @test isapprox(z_st5, z_st_x; rtol = convert(T, 16) * eps(T))
                @test norm(z_st5 .- z_st_mid) > convert(T, 1e-2) * norm(z_st_x)
            end

            # Congruent density scaling D matches analytic ((n / n_bg)^(-gamma_p)) * (n_bg * R0^3)^(-1/2)
            # across density_exponent values and changes apply_preconditioner!
            m_nodes_ref = (pc.E_R * field_view(u, layout(model), :m)) * pc.E_Z_T
            n_nodes_ref = m_nodes_ref .* pc.inv_R2_nodes
            inv_sqrt_nR3_ref = inv(sqrt(model.n_bg)) * inv(model.R0) * inv(sqrt(model.R0))
            pc_exp0 = MetriplecticMHDPreconditioner(model; density_exponent = zero(T))
            pc_exp15 = MetriplecticMHDPreconditioner(model; density_exponent = convert(T, 0.15))
            pc_exp50 = MetriplecticMHDPreconditioner(model; density_exponent = convert(T, 0.5))
            for (pc_e, gp) in (
                (pc_exp0, zero(T)), (pc_exp15, convert(T, 0.15)), (
                pc_exp50, convert(T, 0.5))
            )
                GeometricSolvers.refresh!(pc_e, u, c_half)
                D_ref = ((n_nodes_ref ./ model.n_bg) .^ (-gp)) .* inv_sqrt_nR3_ref
                @test norm(pc_e.D .- D_ref) <= convert(T, 16) * eps(T) * norm(D_ref)
            end
            z_exp0 = similar(r1)
            z_exp15 = similar(r1)
            GeometricSolvers.apply_preconditioner!(z_exp0, pc_exp0, r1)
            GeometricSolvers.apply_preconditioner!(z_exp15, pc_exp15, r1)
            @test norm(z_exp0 .- z_exp15) > convert(T, 1e-2) * norm(z_exp15)

            # High-R0^3 (large domain radius) FGMRES scaling test where unscaled D = 1 breaks
            mR_hi = UniformMesh(8, convert(T, 99.5) .. convert(T, 100.5))
            mZ_hi = UniformMesh(8, convert(T, -0.5) .. convert(T, 0.5))
            mod_hi = MetriplecticMHDPotential(mR_hi, mZ_hi, 2)
            u_hi = blob_metriplectic_mhd(
                mod_hi;
                blobs = ((convert(T, 99.85), zero(T), convert(T, 0.14),
                    convert(T, 2.0), convert(T, 10.0)),),
                phi0 = convert(T, 1e-4))
            pc_hi = MetriplecticMHDPreconditioner(mod_hi)
            ls_hi = GeometricSolvers.GMRES(;
                maxiter = 40, restart = 40, flexible = true,
                preconditioner = pc_hi, forcing = GeometricSolvers.EisenstatWalkerChoice2())
            c_hi = init_integrator(
                mod_hi, DiscreteGradient(), u_hi, convert(T, 0.01);
                linsolve = ls_hi, f_abstol = T === Float64 ? 1e-11 : 1.0f-5,
                f_reltol = T === Float64 ? 0.0 : 5.0f-5)
            u_hi_step = copy(u_hi)
            r_hi = integrate!(u_hi_step, c_hi, 1)
            @test r_hi.converged

            # Ideal wall_bc = :dirichlet keeps active unpinned Free() boundary DOFs and passes verify_structure
            mod_dir_ideal = MetriplecticMHDPotential(mR, mZ, 2; wall_bc = :dirichlet)
            @test Magnetohydrodynamics._metriplectic_pin_wall_m(mod_dir_ideal) === false
            @test Magnetohydrodynamics._metriplectic_pin_wall_stilde(mod_dir_ideal) ===
                  false
            pc_dir_ideal = MetriplecticMHDPreconditioner(mod_dir_ideal)
            @test pc_dir_ideal.pin_wall_m === false
            @test pc_dir_ideal.pin_wall_stilde === false

            # Active wall-pinning dissipation stub pins boundary DOFs to FieldSpace.lift ONLY under wall_bc = :dirichlet
            for (pin_m_flag, pin_st_flag) in ((true, true), (true, false), (false, true))
                diss_pin = pin_m_flag && pin_st_flag ?
                           CompositeDissipation(
                    _WallPinningMetriplecticDiss(true, false),
                    _WallPinningMetriplecticDiss(false, true)) :
                           _WallPinningMetriplecticDiss(pin_m_flag, pin_st_flag)
                mod_dir = MetriplecticMHDPotential(
                    mR, mZ, 2; wall_bc = :dirichlet, dissipation = diss_pin)
                mod_iso = MetriplecticMHDPotential(
                    mR, mZ, 2; wall_bc = :isolated, dissipation = diss_pin)
                @test Magnetohydrodynamics._metriplectic_pin_wall_m(mod_dir) === pin_m_flag
                @test Magnetohydrodynamics._metriplectic_pin_wall_stilde(mod_dir) ===
                      pin_st_flag
                @test Magnetohydrodynamics._metriplectic_pin_wall_m(mod_iso) === false
                @test Magnetohydrodynamics._metriplectic_pin_wall_stilde(mod_iso) === false

                # Blob constructors pin boundary to FieldSpace.lift under :dirichlet, keep unpinned under :isolated
                wide_blob = ((convert(T, 9.85), zero(T), convert(T, 0.45),
                    convert(T, 1.5), convert(T, 5.0)),)
                u_dir = blob_metriplectic_mhd(
                    mod_dir; blobs = wide_blob, phi0 = convert(T, 0.02))
                u_iso = blob_metriplectic_mhd(
                    mod_iso; blobs = wide_blob, phi0 = convert(T, 0.02))
                u_mb_dir = multi_blob_metriplectic_mhd(
                    mod_dir; blobs = wide_blob, phi0 = convert(T, 0.02))
                lay_d = layout(mod_dir)
                lift_m = field_space(mod_dir).dynamical.m.lift
                lift_st = field_space(mod_dir).dynamical.stilde.lift
                if pin_m_flag
                    @test field_view(u_dir, lay_d, :m)[1, :] == lift_m[1, :]
                    @test field_view(u_mb_dir, lay_d, :m)[end, :] == lift_m[end, :]
                else
                    @test norm(field_view(u_dir, lay_d, :m)[1, :] .- lift_m[1, :]) >
                          convert(T, 1e-2)
                end
                if pin_st_flag
                    @test field_view(u_dir, lay_d, :stilde)[1, :] == lift_st[1, :]
                    @test field_view(u_mb_dir, lay_d, :stilde)[end, :] == lift_st[end, :]
                else
                    @test norm(field_view(u_dir, lay_d, :stilde)[1, :] .- lift_st[1, :]) >
                          convert(T, 1e-2)
                end
                # Under :isolated, boundary stays active/unpinned even with pinning dissipation
                @test norm(field_view(u_iso, lay_d, :m)[1, :] .- lift_m[1, :]) >
                      convert(T, 1e-2)
                @test norm(field_view(u_iso, lay_d, :stilde)[1, :] .- lift_st[1, :]) >
                      convert(T, 1e-2)

                # project_constraints! re-pins perturbed boundary under :dirichlet, leaves unpinned under :isolated
                u_pert_d = copy(u_dir)
                u_pert_i = copy(u_iso)
                field_view(u_pert_d, lay_d, :m)[1, 1] += convert(T, 0.5)
                field_view(u_pert_d, lay_d, :stilde)[1, 1] += convert(T, 0.5)
                field_view(u_pert_i, lay_d, :m)[1, 1] += convert(T, 0.5)
                field_view(u_pert_i, lay_d, :stilde)[1, 1] += convert(T, 0.5)
                project_constraints!(u_pert_d, mod_dir)
                project_constraints!(u_pert_i, mod_iso)
                @test (field_view(u_pert_d, lay_d, :m)[1, 1] == lift_m[1, 1]) ===
                      pin_m_flag
                @test (field_view(u_pert_d, lay_d, :stilde)[1, 1] == lift_st[1, 1]) ===
                      pin_st_flag
                @test field_view(u_pert_i, lay_d, :m)[1, 1] != lift_m[1, 1]
                @test field_view(u_pert_i, lay_d, :stilde)[1, 1] != lift_st[1, 1]

                # mass_apply!, residual!, jvp!, dg_residual!, dg_jvp!, and preconditioner pinning checks
                u_off_b = copy(u_dir)
                dm_off = convert(T, 0.5)
                dst_off = convert(T, 0.25)
                field_view(u_off_b, lay_d, :m)[1, 1] = lift_m[1, 1] + dm_off
                field_view(u_off_b, lay_d, :stilde)[1, 1] = lift_st[1, 1] + dst_off
                dm_actual = field_view(u_off_b, lay_d, :m)[1, 1] - lift_m[1, 1]
                dst_actual = field_view(u_off_b, lay_d, :stilde)[1, 1] - lift_st[1, 1]
                v_p = fill(convert(T, 0.25), state_length(mod_dir))
                c_val = dt / convert(T, 2)

                ma_d = similar(u_off_b)
                ma_i = similar(u_off_b)
                mass_apply!(ma_d, mod_dir, u_off_b)
                mass_apply!(ma_i, mod_iso, u_off_b)
                @test iszero(field_view(ma_d, lay_d, :m)[1, 1]) === pin_m_flag
                @test iszero(field_view(ma_d, lay_d, :stilde)[1, 1]) === pin_st_flag
                @test !iszero(field_view(ma_i, lay_d, :m)[1, 1])
                @test !iszero(field_view(ma_i, lay_d, :stilde)[1, 1])

                res_d = similar(u_off_b)
                jv_d = similar(u_off_b)
                dgr_d = similar(u_off_b)
                dgj_d = similar(u_off_b)
                residual!(res_d, mod_dir, u_off_b)
                jvp!(jv_d, mod_dir, u_off_b, v_p)
                Magnetohydrodynamics.dg_residual!(dgr_d, mod_dir, u_dir, u_off_b, dt)
                Magnetohydrodynamics.dg_jvp!(dgj_d, mod_dir, u_dir, u_off_b, v_p, dt)
                if pin_m_flag
                    @test isapprox(field_view(res_d, lay_d, :m)[1, 1],
                        -dm_actual; rtol = convert(T, 16) * eps(T))
                    @test field_view(jv_d, lay_d, :m)[1, 1] == -convert(T, 0.25)
                    @test isapprox(field_view(dgr_d, lay_d, :m)[1, 1],
                        c_val * dm_actual; rtol = convert(T, 16) * eps(T))
                    @test isapprox(field_view(dgj_d, lay_d, :m)[1, 1],
                        c_val * convert(T, 0.25); rtol = convert(T, 16) * eps(T))
                end
                if pin_st_flag
                    @test isapprox(field_view(res_d, lay_d, :stilde)[1, 1],
                        -dst_actual; rtol = convert(T, 16) * eps(T))
                    @test field_view(jv_d, lay_d, :stilde)[1, 1] == -convert(T, 0.25)
                    @test isapprox(field_view(dgr_d, lay_d, :stilde)[1, 1],
                        c_val * dst_actual; rtol = convert(T, 16) * eps(T))
                    @test isapprox(field_view(dgj_d, lay_d, :stilde)[1, 1],
                        c_val * convert(T, 0.25); rtol = convert(T, 16) * eps(T))
                end

                pc_dir = MetriplecticMHDPreconditioner(mod_dir)
                pc_iso = MetriplecticMHDPreconditioner(mod_iso)
                @test pc_dir.pin_wall_m === pin_m_flag
                @test pc_dir.pin_wall_stilde === pin_st_flag
                @test pc_iso.pin_wall_m === false
                @test pc_iso.pin_wall_stilde === false
                GeometricSolvers.refresh!(pc_dir, u_dir, c_val)
                GeometricSolvers.refresh!(pc_iso, u_iso, c_val)
                r_dir = zeros(T, state_length(mod_dir))
                field_view(r_dir, lay_d, :m) .= one(T)
                field_view(r_dir, lay_d, :stilde) .= one(T)
                z_dir = similar(r_dir)
                z_iso = similar(r_dir)
                GeometricSolvers.apply_preconditioner!(z_dir, pc_dir, r_dir)
                GeometricSolvers.apply_preconditioner!(z_iso, pc_iso, r_dir)
                zm_dir = field_view(z_dir, lay_d, :m)
                zst_dir = field_view(z_dir, lay_d, :stilde)
                if pin_m_flag
                    @test abs(zm_dir[1, 1] - inv(c_val)) <=
                          convert(T, 16) * eps(T) * inv(c_val)
                else
                    @test abs(zm_dir[1, 1] - field_view(z_iso, lay_d, :m)[1, 1]) <=
                          convert(T, 16) * eps(T) * abs(zm_dir[1, 1])
                end
                if pin_st_flag
                    @test abs(zst_dir[1, 1] - inv(c_val)) <=
                          convert(T, 16) * eps(T) * inv(c_val)
                else
                    @test abs(zst_dir[1, 1] - field_view(z_iso, lay_d, :stilde)[1, 1]) <=
                          convert(T, 16) * eps(T) * abs(zst_dir[1, 1])
                end
            end
        end

        # Subnormal n_bg = 1.0f-39 with O(1) density ratio does not overflow in Float32
        mR32, mZ32 = _make_meshes(Float32, 5, 5)
        mod_sub = MetriplecticMHDPotential(mR32, mZ32, 2; n_bg = 1.0f-39, T_bg = 1.0f12)
        u_sub = blob_metriplectic_mhd(
            mod_sub; blobs = ((9.85f0, 0.0f0, 0.08f0, 1.5f-39, 1.0f12),), phi0 = 1.0f-4)
        pc_sub = MetriplecticMHDPreconditioner(mod_sub)
        GeometricSolvers.refresh!(pc_sub, u_sub, 0.025f0)
        @test all(isfinite, pc_sub.D)
        z_sub = zeros(Float32, state_length(mod_sub))
        r_sub = ones(Float32, state_length(mod_sub))
        GeometricSolvers.apply_preconditioner!(z_sub, pc_sub, r_sub)
        @test all(isfinite, z_sub)
    end

    @testset "16x16 FGMRES >= 3x iteration reduction and direct-solver equivalence" begin
        for T in (Float64, Float32)
            mR, mZ = _make_meshes(T, 16, 16)
            model = MetriplecticMHDPotential(mR, mZ, 1)
            u0 = blob_metriplectic_mhd(model; phi0 = convert(T, 0.01))
            dt = T === Float64 ? 0.01 : 0.005f0
            f_abstol = T === Float64 ? 1e-11 : 1.0f-5

            # Unpreconditioned GMRES
            ls_raw = GeometricSolvers.GMRES(;
                maxiter = 400, restart = 100, flexible = true,
                forcing = GeometricSolvers.EisenstatWalkerChoice2())
            c_raw = init_integrator(
                model, DiscreteGradient(), u0, dt;
                linsolve = ls_raw, f_abstol = f_abstol)
            u_raw = copy(u0)
            r_raw = integrate!(u_raw, c_raw, 1)
            @test r_raw.converged
            iters_raw = r_raw.total_jvp_calls

            # Preconditioned flexible GMRES
            pc = MetriplecticMHDPreconditioner(model)
            ls_pc = GeometricSolvers.GMRES(;
                maxiter = 100, restart = 50, flexible = true,
                preconditioner = pc, forcing = GeometricSolvers.EisenstatWalkerChoice2())
            c_pc = init_integrator(
                model, DiscreteGradient(), u0, dt;
                linsolve = ls_pc, f_abstol = f_abstol)
            u_pc = copy(u0)
            r_pc = integrate!(u_pc, c_pc, 1)
            @test r_pc.converged
            iters_pc = r_pc.total_jvp_calls

            @test iters_pc > 0
            @test iters_raw >= 3 * iters_pc

            if T === Float64
                # Match UMFPACKFactorization directly on 16x16
                c_dir = init_integrator(
                    model, DiscreteGradient(), u0, dt;
                    linsolve = GeometricSolvers.UMFPACKFactorization(), f_abstol = f_abstol)
                u_dir = copy(u0)
                r_dir = integrate!(u_dir, c_dir, 1)
                @test r_dir.converged
                @test norm(u_pc .- u_dir) <= 1e-9 * norm(u_dir)
            else
                # Match unpreconditioned GMRES on 16x16 and native Float32 LUFactorization()
                @test norm(u_pc .- u_raw) <= 1.0f-3 * norm(u_raw)
                mR_s, mZ_s = _make_meshes(Float32, 5, 5)
                mod_s = MetriplecticMHDPotential(mR_s, mZ_s, 2)
                u0_s = blob_metriplectic_mhd(mod_s; phi0 = 0.01f0)
                pc_s = MetriplecticMHDPreconditioner(mod_s)
                c_pc_s = init_integrator(
                    mod_s, DiscreteGradient(), u0_s, dt;
                    linsolve = GeometricSolvers.GMRES(;
                        maxiter = 100, restart = 50, flexible = true,
                        preconditioner = pc_s, forcing = GeometricSolvers.EisenstatWalkerChoice2()),
                    f_abstol = 2.0f-6, f_reltol = 2.0f-5)
                c_lu_s = init_integrator(
                    mod_s, DiscreteGradient(), u0_s, dt;
                    linsolve = GeometricSolvers.LUFactorization(),
                    f_abstol = 2.0f-6, f_reltol = 2.0f-5)
                u_pc_s = copy(u0_s)
                u_lu_s = copy(u0_s)
                @test integrate!(u_pc_s, c_pc_s, 1).converged
                @test integrate!(u_lu_s, c_lu_s, 1).converged
                @test norm(u_pc_s .- u_lu_s) <= 1.0f-4 * norm(u_lu_s)
            end
        end
    end

    @testset "blob_metriplectic_mhd and multi_blob_metriplectic_mhd" begin
        for T in (Float64, Float32)
            for graded in (false, true)
                mR, mZ = _make_meshes(T, 8, 8; graded = graded)
                model = MetriplecticMHDPotential(mR, mZ, 2)

                # Single blob from rest produces interchange-driven kinetic_energy > 0
                u_b = blob_metriplectic_mhd(model)
                @test eltype(u_b) === T
                inv_b0 = invariants(model, u_b)
                @test inv_b0.min_density > zero(T)
                @test inv_b0.min_temperature > zero(T)
                @test inv_b0.kinetic_energy == zero(T)
                @test verify_structure(model, u_b).passed === true

                pc = MetriplecticMHDPreconditioner(model)
                ls = GeometricSolvers.GMRES(;
                    maxiter = 100, restart = 50, flexible = true,
                    preconditioner = pc, forcing = GeometricSolvers.EisenstatWalkerChoice2())
                dt_b = T === Float64 ? 0.02 : 0.005f0
                c = init_integrator(
                    model, DiscreteGradient(), u_b, dt_b;
                    linsolve = ls, f_abstol = T === Float64 ? 1e-13 : 2.0f-6,
                    f_reltol = T === Float64 ? 0.0 : 2.0f-5)
                u_step = copy(u_b)
                r_b = integrate!(u_step, c, 3)
                @test r_b.converged
                inv_b1 = invariants(model, u_step)
                @test inv_b1.kinetic_energy > zero(T)
                tol_c = T === Float64 ? 1e-11 : 5.0f-4
                @test abs(inv_b1.energy - inv_b0.energy) / abs(inv_b0.energy) <= tol_c
                @test abs(inv_b1.mass - inv_b0.mass) / abs(inv_b0.mass) <= tol_c
                @test abs(inv_b1.entropy - inv_b0.entropy) / abs(inv_b0.entropy) <= tol_c

                # Multi-blob deterministic constructor (default n_blobs = 4, seed = 42)
                u_mb = multi_blob_metriplectic_mhd(model)
                u_mb2 = multi_blob_metriplectic_mhd(model; n_blobs = 4, seed = 42)
                @test u_mb == u_mb2
                @test eltype(u_mb) === T
                inv_mb = invariants(model, u_mb)
                @test inv_mb.min_density > zero(T)
                @test inv_mb.min_temperature > zero(T)
                # jvp_error here is the Richardson finite-difference floor of
                # _verify_metriplectic_jvp (issue #85), about 130 eps on
                # the graded Float64 mesh; the analytic jvp! itself agrees with
                # ForwardDiff to well under one eps on this state. Only the jvp check
                # takes the wider bound: the other checks keep the default 128 eps.
                @test verify_structure(model, u_mb; rtol = 256 * eps(T)).passed === true
                vs_mb = verify_structure(model, u_mb)
                @test vs_mb.bracket_error <= 128 * eps(T)
                @test vs_mb.elliptic_error <= 128 * eps(T)
                @test all(<=(128 * eps(T)), values(vs_mb.invariant_errors))
            end

            # Extreme width scaling does not produce 0/0 NaN
            mR, mZ = _make_meshes(T, 5, 5)
            model = MetriplecticMHDPotential(mR, mZ, 2)
            u_ext = blob_metriplectic_mhd(
                model; blobs = ((convert(T, 9.85), zero(T), floatmin(T), one(T), one(T)),))
            @test all(isfinite, u_ext)
            huge_w = T === Float64 ? 1e200 : 1.0f20
            u_huge = blob_metriplectic_mhd(
                model; blobs = ((huge_w, zero(T), huge_w, one(T), one(T)),))
            @test all(isfinite, u_huge)

            # Guards on blob_metriplectic_mhd and multi_blob_metriplectic_mhd
            @test_throws r"^ArgumentError: blob_metriplectic_mhd: blob width w must be" blob_metriplectic_mhd(
                model; blobs = ((convert(T, 9.85), zero(T), zero(T), one(T), one(T)),))
            @test_throws r"^ArgumentError: blob_metriplectic_mhd: phi0 must be a finite Real" blob_metriplectic_mhd(
                model; phi0 = true)
            @test_throws r"^ArgumentError: blob_metriplectic_mhd: density n\(R, Z\) must be strictly positive" blob_metriplectic_mhd(
                model; blobs = ((
                    convert(T, 9.85), zero(T), convert(T, 0.2), convert(T, -10.0), one(T)),))
            @test_throws r"^ArgumentError: multi_blob_metriplectic_mhd: n_blobs must be an Integer" multi_blob_metriplectic_mhd(
                model; n_blobs = 0)
            @test_throws r"^ArgumentError: multi_blob_metriplectic_mhd: seed must be a non-negative Integer" multi_blob_metriplectic_mhd(
                model; seed = -1)
        end
    end

    @testset "Lumped blob fallback keeps stilde / m in the requested specific-entropy range" begin
        for T in (Float64, Float32)
            mR, mZ = _make_meshes(T, 8, 8)
            model = MetriplecticMHDPotential(mR, mZ, 2)
            blob = (convert(T, 9.85), zero(T), convert(T, 0.08), one(T), convert(T, 20))
            # The consistent projection of m undershoots on this mesh, so the fallback fires.
            m_l2 = zeros(T, size(model.space.dynamical.m))
            Magnetohydrodynamics._project_mt_blobs!(
                m_l2, similar(m_l2), model, [blob]; fallback_lumped = false)
            @test minimum(m_l2) < zero(T)
            u = blob_metriplectic_mhd(model; blobs = (blob,))
            lay = layout(model)
            s_nodal = field_view(u, lay, :stilde) ./ field_view(u, lay, :m)
            g(r, z) = exp(-((r - blob[1])^2 + (z - blob[2])^2) / (2 * blob[3]^2))
            s_req = [log(model.T_bg + blob[5] * g(r, z)) / (model.gamma - 1) -
                     log(model.n_bg + blob[4] * g(r, z)) for r in model.R_q, z in model.Z_q]
            tol = 8 * eps(T) * maximum(abs, s_req)
            @test minimum(s_nodal) >= minimum(s_req) - tol
            @test maximum(s_nodal) <= maximum(s_req) + tol
        end
    end
end

@testset "MetriplecticMHDPreconditioner Poisson block matches a dense Galerkin solve" begin
    # The inviscid apply eliminates the (varpi, phi) block as
    # z_phi = D * K0^(-1) * D * (r_varpi - r_phi / c); with r_phi = 0 the reference is
    # D .* (K0^(-1) (D .* r_varpi)), with K0 = M_Z ⊗ K_R + K_Z ⊗ M_R assembled densely and
    # solved by LU in Float64, independent of the eigendecomposition under test.
    for T in (Float64, Float32)
        m = MetriplecticMHDPotential(
            UniformMesh(6, T(9.5) .. T(10.5)), UniformMesh(5, T(-0.5) .. T(0.5)), 2)
        lay = layout(m)
        u = blob_metriplectic_mhd(m; phi0 = T(0.02))
        pc = @inferred MetriplecticMHDPreconditioner(m)
        @test fieldtype(typeof(pc), :poisson_solver) ===
              PoissonSolvers.SplineOperator2DEigen{T}
        GeometricSolvers.refresh!(pc, u, T(0.05))

        n = state_length(m)
        r = zeros(T, n)
        r_varpi = field_view(r, lay, :varpi)
        r_varpi .= convert.(T, randn(MersenneTwister(2718), size(r_varpi)...))
        z = zeros(T, n)
        GeometricSolvers.apply_preconditioner!(z, pc, r)
        z_phi = Matrix(field_view(z, lay, :phi))

        q_R, q_Z = SimpleSplines.quadratures(SimpleSplines.TensorProductQuadrature(
            SimpleSplines.basis(field_space(m)[:phi])))
        K_R = Matrix{Float64}(SimpleSplines.stiffness_matrix(q_R))
        M_R = Matrix{Float64}(SimpleSplines.mass_matrix(q_R))
        K_Z = Matrix{Float64}(SimpleSplines.stiffness_matrix(q_Z))
        M_Z = Matrix{Float64}(SimpleSplines.mass_matrix(q_Z))
        K0 = kron(M_Z, K_R) + kron(K_Z, M_R)
        D = Matrix{Float64}(pc.D)
        ref = D .* reshape(K0 \ vec(D .* Matrix{Float64}(r_varpi)), size(z_phi))
        @test norm(z_phi) > zero(T)
        @test norm(z_phi .- ref) <= 64 * eps(T) * norm(ref)
    end
end

@testset "Poisson operators of the PCG and the preconditioner decompose in T, BigFloat in Float64" begin
    # Float32 and Float64 decompose in T: the operators equal the default construction, which
    # runs the same code, so the comparison is exact; a Float32 basis decomposed in Float64
    # differs by 2-27 eps(Float32) in the factors.
    for T in (Float64, Float32)
        m = MetriplecticMHDPotential(
            UniformMesh(6, T(9.5) .. T(10.5)), UniformMesh(5, T(-0.5) .. T(0.5)), 2)
        pc = MetriplecticMHDPreconditioner(m)
        ref = PoissonSolvers.SplineOperator2DEigen(SimpleSplines.basis(field_space(m)[:phi]))
        for op in (m.pcg_work.poisson_solver, pc.poisson_solver)
            @test op.V1 == ref.V1
            @test op.V2 == ref.V2
            @test op.inv_eig == ref.inv_eig
        end
    end
    # BigFloat has no LAPACK eigen, so it decomposes in Float64: one solve agrees with a dense
    # Galerkin solve in BigFloat to a few eps(Float64) (measured 3.9-4.5 eps(Float64) here, at
    # both precisions and all three domain scales; a Float32 eigenbasis gives 2-5 eps(Float32)).
    for prec in (128, 256), s in (3e-8, 1.0, 3e8)

        setprecision(BigFloat, prec) do
            T = BigFloat
            S = T(s)
            m = MetriplecticMHDPotential(UniformMesh(4, S * T(9.5) .. S * T(10.5)),
                UniformMesh(4, S * T(-0.5) .. S * T(0.5)), 2)
            pc = MetriplecticMHDPreconditioner(m)
            q_R, q_Z = SimpleSplines.quadratures(SimpleSplines.TensorProductQuadrature(
                SimpleSplines.basis(field_space(m)[:phi])))
            K0 = kron(Matrix(SimpleSplines.mass_matrix(q_Z)),
                Matrix(SimpleSplines.stiffness_matrix(q_R))) +
                 kron(Matrix(SimpleSplines.stiffness_matrix(q_Z)),
                Matrix(SimpleSplines.mass_matrix(q_R)))
            for op in (m.pcg_work.poisson_solver, pc.poisson_solver)
                @test op isa PoissonSolvers.SplineOperator2DEigen{BigFloat}
                r = convert.(T, randn(MersenneTwister(31), size(op)...))
                x = similar(r)
                PoissonSolvers.solve!(x, op, r)
                x_ref = reshape(K0 \ vec(r), size(r))
                @test norm(x - x_ref) <= 64 * eps(Float64) * norm(x_ref)
            end
        end
    end
end
