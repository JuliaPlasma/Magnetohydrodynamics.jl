# Quantitative verification suite for metriplectic reduced MHD in Magnetohydrodynamics.jl:
# 1. Exact First Law (Delta H_h = 0), mass conservation (Delta M_h = 0), and Second Law
#    (Delta S_h >= 0) across Formulations I-III (MetriplecticMHDVelocity,
#    MetriplecticMHDPotential, MetriplecticMHDClebsch, MetriplecticMHDAugmentedClebsch)
#    and all six metriplectic dissipation classes (JorekViscosity, NewtonianViscosity,
#    OnsagerDiffusion Type A/B, MetriplecticDoubleBracket, GlobalRelaxation,
#    StateDependentClosure, and ConvexDissipationPotential).
# 2. Spatial L2 convergence order >= p + 1 across spline degrees p in 1:4 and
#    2nd-order temporal accuracy for DiscreteGradient() and MetriplecticStrangSplitting().
# 3. 2x2 Rayleigh-Ritz CG restoration (4 CG iterations) vs raw CG failure in viscous_substep!.
# 4. Logarithmic-mean heat positivity across dt in [1e-2, 1e4] vs Crank-Nicolson negativity,
#    plus dual entropy-variable coupled mass-heat diffusion (dual_mass_heat_step!).
# 5. Onsager-Casimir T-parity across Formulations I-III (with non-T-even closure control)
#    and augmented Clebsch Lin-label gauge re-initialization (reinitialize_labels!).

using CairoMakie
using GeometricSolvers
using HDF5
using LinearAlgebra
using Magnetohydrodynamics
using Printf
using SimpleSplines
using Statistics

function parse_metriplectic_verify_args(args::AbstractVector{<:AbstractString})
    runs_dir = joinpath(pwd(), "runs")
    results_dir = joinpath(pwd(), "results")
    nr = 6
    nz = 6
    nt = 4
    dt = 0.01

    known_flags = ("--runs-dir", "--results-dir", "--nr", "--nz", "--nt", "--dt")

    i = 1
    while i <= length(args)
        raw = String(args[i])
        if occursin('=', raw)
            flag_sub, val_sub = split(raw, '='; limit = 2)
            flag = String(flag_sub)
            val = String(val_sub)
            flag in known_flags ||
                throw(ArgumentError("verify_metriplectic_mhd: unknown argument $(repr(raw))"))
            isempty(val) &&
                throw(ArgumentError("verify_metriplectic_mhd: empty value for $flag"))
            i += 1
        elseif raw in known_flags
            flag = raw
            i < length(args) ||
                throw(ArgumentError("verify_metriplectic_mhd: missing value for $flag"))
            val = String(args[i + 1])
            isempty(val) &&
                throw(ArgumentError("verify_metriplectic_mhd: empty value for $flag"))
            i += 2
        else
            throw(ArgumentError("verify_metriplectic_mhd: unknown argument $(repr(raw))"))
        end

        if flag == "--runs-dir"
            runs_dir = val
        elseif flag == "--results-dir"
            results_dir = val
        elseif flag == "--nr"
            nr = parse(Int, val)
        elseif flag == "--nz"
            nz = parse(Int, val)
        elseif flag == "--nt"
            nt = parse(Int, val)
        elseif flag == "--dt"
            dt = parse(Float64, val)
        end
    end

    nr >= 4 || throw(ArgumentError("verify_metriplectic_mhd: --nr must be >= 4, got $nr"))
    nz >= 4 || throw(ArgumentError("verify_metriplectic_mhd: --nz must be >= 4, got $nz"))
    nt >= 1 || throw(ArgumentError("verify_metriplectic_mhd: --nt must be >= 1, got $nt"))
    (isfinite(dt) && dt > 0.0) ||
        throw(ArgumentError("verify_metriplectic_mhd: --dt must be finite and > 0, got $dt"))

    return (;
        runs_dir = runs_dir,
        results_dir = results_dir,
        nr = nr,
        nz = nz,
        nt = nt,
        dt = dt
    )
end

const _SMOOTH_BLOBS = ((9.95, 0.02, 0.22, 0.5, 2.5),)

function _make_chain_laplacian(n::Int; weights = nothing)
    L = zeros(Float64, n, n)
    for i in 1:(n - 1)
        w = weights === nothing ? 1.0 : Float64(weights[i])
        L[i, i] += w
        L[i + 1, i + 1] += w
        L[i, i + 1] -= w
        L[i + 1, i] -= w
    end
    return L
end

function _ols_log_slope(xs::AbstractVector{Float64}, ys::AbstractVector{Float64})
    lx = log.(xs)
    ly = log.(ys)
    xm = mean(lx)
    ym = mean(ly)
    return sum((lx .- xm) .* (ly .- ym)) / sum((lx .- xm) .^ 2)
end

function _quad_temperatures(model::MetriplecticMHDPotential{Float64}, u::Vector{Float64})
    lay = layout(model)
    fs = model.space.dynamical.m
    m_c = field_view(u, lay, :m)
    st_c = field_view(u, lay, :stilde)
    m_q = fs.X0T * m_c * fs.Y0
    st_q = fs.X0T * st_c * fs.Y0
    gm1 = model.gamma - 1.0
    Tq = similar(m_q)
    for j in axes(m_q, 2), i in axes(m_q, 1)

        mv = m_q[i, j]
        sv = st_q[i, j]
        Tq[i, j] = gm1 * model.V_q[i] * (mv^gm1) * exp(gm1 * sv / mv)
    end
    return Tq
end

function _metriplectic_l2_error(
        m_h::MetriplecticMHDPotential{Float64},
        u_h::Vector{Float64},
        m_ref::MetriplecticMHDPotential{Float64},
        u_ref::Vector{Float64}
)
    fs_fh = m_h.space.dynamical.m
    fs_fr = m_ref.space.dynamical.m
    fs_dh = m_h.space.algebraic.phi
    fs_dr = m_ref.space.algebraic.phi

    lay_h = layout(m_h)
    lay_r = layout(m_ref)

    qR, qZ = SimpleSplines.quadratures(fs_fr.quadrature)
    Rs = vec(SimpleSplines.quadrature_nodes(qR))
    Zs = vec(SimpleSplines.quadrature_nodes(qZ))
    wR = vec(SimpleSplines.quadrature_weights(qR))
    wZ = vec(SimpleSplines.quadrature_weights(qZ))

    bR_fh, bZ_fh = SimpleSplines.bases(SimpleSplines.basis(fs_fh))
    bR_fr, bZ_fr = SimpleSplines.bases(SimpleSplines.basis(fs_fr))
    bR_dh, bZ_dh = SimpleSplines.bases(SimpleSplines.basis(fs_dh))
    bR_dr, bZ_dr = SimpleSplines.bases(SimpleSplines.basis(fs_dr))

    ER_fh = [Float64(SimpleSplines.evaluate(bR_fh, j, r))
             for r in Rs, j in 1:SimpleSplines.nbasis(bR_fh)]
    EZ_fh = [Float64(SimpleSplines.evaluate(bZ_fh, j, z))
             for z in Zs, j in 1:SimpleSplines.nbasis(bZ_fh)]
    ER_fr = [Float64(SimpleSplines.evaluate(bR_fr, j, r))
             for r in Rs, j in 1:SimpleSplines.nbasis(bR_fr)]
    EZ_fr = [Float64(SimpleSplines.evaluate(bZ_fr, j, z))
             for z in Zs, j in 1:SimpleSplines.nbasis(bZ_fr)]

    ER_dh = [Float64(SimpleSplines.evaluate(bR_dh, j, r))
             for r in Rs, j in 1:SimpleSplines.nbasis(bR_dh)]
    EZ_dh = [Float64(SimpleSplines.evaluate(bZ_dh, j, z))
             for z in Zs, j in 1:SimpleSplines.nbasis(bZ_dh)]
    ER_dr = [Float64(SimpleSplines.evaluate(bR_dr, j, r))
             for r in Rs, j in 1:SimpleSplines.nbasis(bR_dr)]
    EZ_dr = [Float64(SimpleSplines.evaluate(bZ_dr, j, z))
             for z in Zs, j in 1:SimpleSplines.nbasis(bZ_dr)]

    dm = ER_fh * field_view(u_h, lay_h, :m) * transpose(EZ_fh) .-
         ER_fr * field_view(u_ref, lay_r, :m) * transpose(EZ_fr)
    dst = ER_fh * field_view(u_h, lay_h, :stilde) * transpose(EZ_fh) .-
          ER_fr * field_view(u_ref, lay_r, :stilde) * transpose(EZ_fr)
    dphi = ER_dh * field_view(u_h, lay_h, :phi) * transpose(EZ_dh) .-
           ER_dr * field_view(u_ref, lay_r, :phi) * transpose(EZ_dr)

    acc = 0.0
    for j in eachindex(Zs), i in eachindex(Rs)

        wmu = wR[i] * wZ[j] / Rs[i]
        acc += wmu * (dm[i, j]^2 + dst[i, j]^2 + dphi[i, j]^2)
    end
    return sqrt(acc)
end

function _run_laws_case(
        label::String,
        formulation::String,
        model::AbstractFieldModel,
        u0::Vector{Float64},
        dt::Float64,
        nt::Int;
        dissipative::Bool,
        linsolve = nothing
)
    ls = if linsolve !== nothing
        linsolve
    elseif model isa MetriplecticMHDVelocity
        UMFPACKFactorization()
    else
        GMRES(;
            maxiter = 120,
            restart = 60,
            flexible = true,
            forcing = EisenstatWalkerChoice2(),
            preconditioner = MetriplecticMHDPreconditioner(model)
        )
    end
    cache = init_integrator(
        model, DiscreteGradient(), u0, dt;
        linsolve = ls,
        predictor = LinearExtrapolation(),
        f_abstol = 1e-12,
        max_iterations = 25
    )
    iv0 = invariants(model, u0)
    u = copy(u0)
    max_dH = 0.0
    max_dM = 0.0
    min_dS_step = Inf
    S_prev = iv0.entropy
    for k in 1:nt
        st = step!(u, cache)
        st.code == GeometricSolvers.SUCCESS ||
            error("verify_metriplectic_mhd ($label): step $k failed with $(st.code)")
        iv = invariants(model, u)
        max_dH = max(max_dH, abs(iv.energy - iv0.energy) / max(abs(iv0.energy), 1e-15))
        max_dM = max(max_dM, abs(iv.mass - iv0.mass) / max(abs(iv0.mass), 1e-15))
        min_dS_step = min(min_dS_step, iv.entropy - S_prev)
        S_prev = iv.entropy
    end
    iv_end = invariants(model, u)
    dS_total = iv_end.entropy - iv0.entropy
    S_scale = max(abs(iv0.entropy), 1.0)

    # On dissipative MetriplecticMHDAugmentedClebsch, H_h is conserved to discrete
    # B-spline {a, b} = 1 approximation accuracy (~1e-7 at 6x6 p=2); all other models
    # conserve H_h to solver tolerance (< 1e-10).
    H_tol = (model isa MetriplecticMHDAugmentedClebsch && dissipative) ? 5e-5 : 1e-10
    first_law_ok = max_dH < H_tol
    mass_ok = max_dM < 1e-11
    second_law_ok = if dissipative
        dS_total > 0.0 && min_dS_step >= -1e-12 * S_scale
    else
        abs(dS_total) / S_scale < 1e-11
    end
    pos_ok = iv_end.min_density > 0.0 && iv_end.min_temperature > 0.0
    passed = first_law_ok && mass_ok && second_law_ok && pos_ok
    passed || error(
        "verify_metriplectic_mhd ($label): thermodynamic law failed " *
        "(dH=$max_dH, dM=$max_dM, dS=$dS_total, min_dS_step=$min_dS_step, " *
        "min_n=$(iv_end.min_density), min_T=$(iv_end.min_temperature))"
    )
    return (;
        label,
        formulation,
        dissipative,
        max_dH,
        max_dM,
        dS_total,
        min_dS_step,
        min_density = iv_end.min_density,
        min_temperature = iv_end.min_temperature,
        passed
    )
end

function _verify_thermodynamic_laws(opts)
    mR = UniformMesh(opts.nr, 9.5 .. 10.5)
    mZ = UniformMesh(opts.nz, -0.5 .. 0.5)
    p = 2
    rows = NamedTuple[]

    # 1. Formulation I: MetriplecticMHDVelocity (ideal, Newtonian, Onsager Type A & B)
    for (lbl, diss, is_diss) in (
        ("F1_vel_ideal", nothing, false),
        ("F1_vel_newtonian", NewtonianViscosity(0.02, 0.01), true),
        ("F1_vel_onsager_typeA", OnsagerDiffusion(0.02, 0.01; coupling = :type_a), true),
        ("F1_vel_onsager_typeB", OnsagerDiffusion(0.02, 0.01; coupling = :type_b), true)
    )
        mod = MetriplecticMHDVelocity(mR, mZ, p; dissipation = diss)
        u0 = blob_metriplectic_mhd(mod; blobs = _SMOOTH_BLOBS, phi0 = 0.04)
        push!(rows,
            _run_laws_case(
                lbl, "Formulation I", mod, u0, opts.dt, opts.nt;
                dissipative = is_diss, linsolve = UMFPACKFactorization()
            ))
    end

    # Verify Leray projector idempotency and strong div(w) = 0 on Formulation I
    mod_v = MetriplecticMHDVelocity(mR, mZ, p)
    u0_v = blob_metriplectic_mhd(mod_v; blobs = _SMOOTH_BLOBS, phi0 = 0.04)
    lay_v = layout(mod_v)
    n_c = field_view(view(u0_v, 1:length(lay_v)), lay_v, :n)
    nw1 = prod(size(mod_v.complex.V1[1]))
    nw2 = prod(size(mod_v.complex.V1[2]))
    w_in = [sin(0.3 * i) + 0.5 * cos(0.7 * i) for i in 1:(nw1 + nw2)]
    w_proj = zeros(Float64, nw1 + nw2)
    w_proj2 = zeros(Float64, nw1 + nw2)
    leray_project!(w_proj, mod_v, n_c, w_in)
    leray_project!(w_proj2, mod_v, n_c, w_proj)
    leray_div_err = maximum(abs, mod_v.complex.C * w_proj)
    leray_idemp_err = norm(w_proj2 .- w_proj) / max(norm(w_proj), 1e-15)
    (leray_div_err < 1e-13 && leray_idemp_err < 1e-12) ||
        error("verify_metriplectic_mhd: Leray projection failed (div=$leray_div_err, idemp=$leray_idemp_err)")

    # 2. Formulation II: MetriplecticMHDPotential across ideal + all 6 dissipation classes
    wall_alpha(R, Z) = 1e-5 * sin(pi * (R - 9.5))^2 * sin(pi * (Z + 0.5))^2
    eta_closure(z) = 2e-3 * (1.0 + 0.1 * z.n)
    alpha_closure(z) = 2e-6 * (1.0 + 0.05 * z.T)

    f2_cases = (
        ("F2_pot_ideal", nothing, false, nothing),
        ("F2_pot_jorek_k1", JorekViscosity(0.02; order = 1), true, nothing),
        ("F2_pot_jorek_k2", JorekViscosity(1e-9; order = 2), true, LUFactorization()),
        ("F2_pot_newtonian", NewtonianViscosity(0.01, 0.005), true, nothing),
        ("F2_pot_onsager_typeA",
            OnsagerDiffusion(0.02, 0.005; coupling = :type_a, cross_coupling = :fickian),
            true, nothing),
        ("F2_pot_onsager_typeB",
            OnsagerDiffusion(0.02, 0.01; coupling = :type_b, cross_coupling = :fickian),
            true, nothing),
        ("F2_pot_mdb", MetriplecticDoubleBracket(wall_alpha), true, nothing),
        ("F2_pot_global_relax", GlobalRelaxation(1e-5; weight = :mu), true, nothing),
        ("F2_pot_state_closure",
            StateDependentClosure(;
                eta = eta_closure, alpha = alpha_closure, symmetrize = true),
            true, nothing),
        ("F2_pot_convex_sol", ConvexDissipationPotential(; kappa = 0.02, alpha_fs = 0.5),
            true, nothing),
        ("F2_pot_composite",
            CompositeDissipation(
                JorekViscosity(0.01; order = 1),
                OnsagerDiffusion(0.01, 0.01; coupling = :type_b, cross_coupling = :fickian)
            ), true, nothing)
    )
    for (lbl, diss, is_diss, ls) in f2_cases
        mod = MetriplecticMHDPotential(mR, mZ, p; dissipation = diss)
        u0 = blob_metriplectic_mhd(mod; blobs = _SMOOTH_BLOBS, phi0 = 0.04)
        push!(rows,
            _run_laws_case(
                lbl, "Formulation II", mod, u0, opts.dt, opts.nt;
                dissipative = is_diss, linsolve = ls
            ))
    end

    # Must-fail control: NewtonianViscosity requires p >= 2 (throws ArgumentError at p = 1)
    newtonian_p1_rejected = false
    try
        MetriplecticMHDPotential(mR, mZ, 1; dissipation = NewtonianViscosity(0.02, 0.01))
    catch e
        newtonian_p1_rejected = e isa ArgumentError
    end
    newtonian_p1_rejected ||
        error("verify_metriplectic_mhd: NewtonianViscosity at p = 1 did not throw ArgumentError")

    # 3. Formulation III: MetriplecticMHDClebsch (ideal) & MetriplecticMHDAugmentedClebsch
    mod_cl = MetriplecticMHDClebsch(mR, mZ, p)
    u0_cl = blob_metriplectic_mhd(
        mod_cl; blobs = _SMOOTH_BLOBS, alpha0 = 0.01, lambda0 = 0.01)
    push!(rows,
        _run_laws_case(
            "F3a_clebsch_ideal", "Formulation IIIa", mod_cl, u0_cl, opts.dt, opts.nt;
            dissipative = false
        ))

    for (lbl, diss, is_diss, ls) in (
        ("F3b_aug_ideal", nothing, false, nothing),
        ("F3b_aug_jorek", JorekViscosity(0.02; order = 1), true, nothing),
        ("F3b_aug_newtonian", NewtonianViscosity(0.01, 0.005), true, nothing),
        ("F3b_aug_onsager_typeB",
        OnsagerDiffusion(0.02, 0.01; coupling = :type_b, cross_coupling = :fickian),
        true, nothing),
        ("F3b_aug_composite",
        CompositeDissipation(
            JorekViscosity(0.01; order = 1),
            OnsagerDiffusion(0.01, 0.01; coupling = :type_a, cross_coupling = :fickian)
        ), true, nothing)
    )
        mod_aug = MetriplecticMHDAugmentedClebsch(mR, mZ, p; dissipation = diss)
        u0_aug = blob_metriplectic_mhd(mod_aug; blobs = _SMOOTH_BLOBS, phi0 = 0.04)
        push!(rows,
            _run_laws_case(
                lbl, "Formulation IIIb", mod_aug, u0_aug, opts.dt, opts.nt;
                dissipative = is_diss, linsolve = ls
            ))
    end

    return (; rows, leray_div_err, leray_idemp_err, newtonian_p1_rejected)
end

function _verify_convergence()
    # 1. Spatial L2 convergence order >= p + 1 across spline degrees p in 1:4
    ns_grid = (6, 8, 12, 16)
    n_ref = 32
    hs = [1.0 / N for N in ns_grid]
    dt_sp = 0.01
    nsteps_sp = 3
    blobs_sp = ((10.0, 0.0, 0.24, 0.4, 2.0),)

    spatial_results = NamedTuple[]
    for p in 1:4
        mR_ref = UniformMesh(n_ref, 9.5 .. 10.5)
        mZ_ref = UniformMesh(n_ref, -0.5 .. 0.5)
        mod_ref = MetriplecticMHDPotential(mR_ref, mZ_ref, p)
        u0_ref = blob_metriplectic_mhd(mod_ref; blobs = blobs_sp, phi0 = 0.03)
        ls_ref = GMRES(;
            maxiter = 120,
            restart = 60,
            flexible = true,
            forcing = EisenstatWalkerChoice2(),
            preconditioner = MetriplecticMHDPreconditioner(mod_ref)
        )
        c_ref = init_integrator(
            mod_ref, DiscreteGradient(), u0_ref, dt_sp;
            linsolve = ls_ref, predictor = LinearExtrapolation(), f_abstol = 1e-13
        )
        res_ref = integrate!(c_ref, nsteps_sp)
        res_ref.converged ||
            error("verify_metriplectic_mhd: spatial reference failed for p=$p")
        u_ref = copy(c_ref.u)

        errs = Float64[]
        for N in ns_grid
            mR_h = UniformMesh(N, 9.5 .. 10.5)
            mZ_h = UniformMesh(N, -0.5 .. 0.5)
            mod_h = MetriplecticMHDPotential(mR_h, mZ_h, p)
            u0_h = blob_metriplectic_mhd(mod_h; blobs = blobs_sp, phi0 = 0.03)
            ls_h = GMRES(;
                maxiter = 120,
                restart = 60,
                flexible = true,
                forcing = EisenstatWalkerChoice2(),
                preconditioner = MetriplecticMHDPreconditioner(mod_h)
            )
            c_h = init_integrator(
                mod_h, DiscreteGradient(), u0_h, dt_sp;
                linsolve = ls_h, predictor = LinearExtrapolation(), f_abstol = 1e-13
            )
            res_h = integrate!(c_h, nsteps_sp)
            res_h.converged ||
                error("verify_metriplectic_mhd: spatial run failed for p=$p, N=$N")
            push!(errs, _metriplectic_l2_error(mod_h, c_h.u, mod_ref, u_ref))
        end

        slope = _ols_log_slope(hs, errs)
        target = Float64(p + 1)
        slope >= target ||
            error("verify_metriplectic_mhd: spatial slope for p=$p was $slope (target >= $target)")
        push!(spatial_results, (; p, target, observed = slope, hs = copy(hs), errs))
    end

    # 2. 2nd-order temporal accuracy for DiscreteGradient() and MetriplecticStrangSplitting()
    mR_t = UniformMesh(5, 9.5 .. 10.5)
    mZ_t = UniformMesh(5, -0.5 .. 0.5)
    mod_t = MetriplecticMHDPotential(
        mR_t, mZ_t, 2;
        dissipation = JorekViscosity(0.03; order = 1)
    )
    u0_t = blob_metriplectic_mhd(mod_t; blobs = blobs_sp, phi0 = 0.04)
    T_final = 0.08
    dts = [0.04, 0.02, 0.01]
    dt_ref = 0.0025
    n_ref_t = round(Int, T_final / dt_ref)

    ls_t = GMRES(;
        maxiter = 120,
        restart = 60,
        flexible = true,
        forcing = EisenstatWalkerChoice2(),
        preconditioner = MetriplecticMHDPreconditioner(mod_t)
    )
    c_tref = init_integrator(
        mod_t, DiscreteGradient(), u0_t, dt_ref;
        linsolve = ls_t, predictor = LinearExtrapolation(), f_abstol = 1e-13
    )
    r_tref = integrate!(c_tref, n_ref_t)
    r_tref.converged || error("verify_metriplectic_mhd: temporal reference failed")
    u_tref = copy(c_tref.u)

    # Separate fine-dt reference for viscous_substep = true (lumped-mass heating ODE)
    ls_tvs = GMRES(;
        maxiter = 120,
        restart = 60,
        flexible = true,
        forcing = EisenstatWalkerChoice2(),
        preconditioner = MetriplecticMHDPreconditioner(mod_t)
    )
    c_tref_vs = init_integrator(
        mod_t, MetriplecticStrangSplitting(; viscous_substep = true), u0_t, dt_ref;
        linsolve = ls_tvs, predictor = LinearExtrapolation(), f_abstol = 1e-13
    )
    r_tref_vs = integrate!(c_tref_vs, n_ref_t)
    r_tref_vs.converged ||
        error("verify_metriplectic_mhd: viscous_substep reference failed")
    u_tref_vs = copy(c_tref_vs.u)

    temporal_results = NamedTuple[]
    for (name, integ, u_ref_cur) in (
        ("DiscreteGradient", DiscreteGradient(), u_tref),
        ("MetriplecticStrangSplitting", MetriplecticStrangSplitting(), u_tref),
        ("MetriplecticStrangSplitting(viscous_substep)",
        MetriplecticStrangSplitting(; viscous_substep = true), u_tref_vs)
    )
        errs = Float64[]
        for dt_c in dts
            nc = round(Int, T_final / dt_c)
            ls_c = GMRES(;
                maxiter = 120,
                restart = 60,
                flexible = true,
                forcing = EisenstatWalkerChoice2(),
                preconditioner = MetriplecticMHDPreconditioner(mod_t)
            )
            c = init_integrator(
                mod_t, integ, u0_t, dt_c;
                linsolve = ls_c, predictor = LinearExtrapolation(), f_abstol = 1e-13
            )
            r = integrate!(c, nc)
            r.converged ||
                error("verify_metriplectic_mhd: temporal run ($name, dt=$dt_c) failed")
            push!(errs, norm(c.u .- u_ref_cur) / max(norm(u_ref_cur), 1e-15))
        end
        slope = _ols_log_slope(dts, errs)
        slope >= 1.9 ||
            error("verify_metriplectic_mhd: temporal order for $name was $slope (< 1.9)")
        push!(temporal_results, (; name, dts = copy(dts), errs, slope))
    end

    return (; spatial_results, temporal_results)
end

function _verify_rayleigh_ritz_cg()
    mR = UniformMesh(6, 9.5 .. 10.5)
    mZ = UniformMesh(6, -0.5 .. 0.5)
    mod = MetriplecticMHDPotential(mR, mZ, 2; dissipation = JorekViscosity(0.08; order = 1))
    u0 = blob_metriplectic_mhd(mod; blobs = _SMOOTH_BLOBS, phi0 = 0.08)
    # Add multi-mode vorticity perturbation so 4 CG iterations are genuinely inexact
    lay = layout(mod)
    u_seed = copy(u0)
    vp_v = field_view(u_seed, lay, :varpi)
    for j in axes(vp_v, 2), i in axes(vp_v, 1)

        vp_v[i, j] += 0.06 * sin(2 * i + 0.5) * cos(3 * j - 0.3)
    end
    project_constraints!(u_seed, mod)

    inv0 = invariants(mod, u_seed)
    T0_q = _quad_temperatures(mod, u_seed)
    dt_big = 10.0

    # Must-fail control: raw 4-iteration CG without Rayleigh-Ritz breaks First Law
    u_raw = similar(u_seed)
    res_raw = viscous_substep!(
        u_raw, mod, u_seed, dt_big; cg_maxiter = 4, rayleigh_ritz = false)
    inv_raw = invariants(mod, u_raw)
    raw_dH = abs(inv_raw.energy - inv0.energy) / abs(inv0.energy)
    (res_raw.cg_iterations == 4 && res_raw.rayleigh_ritz_dim == 0 &&
     res_raw.cg_residual_norm > 1e-3 && raw_dH > 1e-4) ||
        error("verify_metriplectic_mhd: raw CG4 control failed (res=$(res_raw.cg_residual_norm), dH=$raw_dH)")

    # 2x2 Rayleigh-Ritz Galerkin restoration under 4-iteration CG
    u_rr = similar(u_seed)
    res_rr = viscous_substep!(
        u_rr, mod, u_seed, dt_big; cg_maxiter = 4, rayleigh_ritz = true)
    inv_rr = invariants(mod, u_rr)
    T_rr_q = _quad_temperatures(mod, u_rr)
    rr_dH = abs(inv_rr.energy - inv0.energy) / abs(inv0.energy)
    rr_dM = abs(inv_rr.mass - inv0.mass) / abs(inv0.mass)
    rr_dK = inv_rr.kinetic_energy - inv0.kinetic_energy
    rr_dS = inv_rr.entropy - inv0.entropy
    rr_T_monotone = all(T_rr_q .>= T0_q) && all(T_rr_q .> 0.0)
    (res_rr.converged && res_rr.rayleigh_ritz_dim == 2 &&
     rr_dH < 1e-13 && rr_dM < 1e-14 && rr_dK < 0.0 && rr_dS > 0.0 && rr_T_monotone) ||
        error("verify_metriplectic_mhd: 2x2 Rayleigh-Ritz restoration failed " *
              "(dH=$rr_dH, dM=$rr_dM, dK=$rr_dK, dS=$rr_dS, T_mono=$rr_T_monotone)")

    return (;
        dt = dt_big,
        cg_maxiter = 4,
        cg_residual_norm = res_raw.cg_residual_norm,
        raw_dH,
        rr_dH,
        rr_dM,
        rr_dK,
        rr_dS,
        rr_dim = res_rr.rayleigh_ritz_dim,
        rr_T_monotone
    )
end

function _verify_positivity_solvers()
    n = 8
    gamma = 5.0 / 3.0
    m_unit = ones(Float64, n)
    L_unit = _make_chain_laplacian(n)
    T_init = [1.0, 1.0, 1.0, 100.0, 100.0, 1.0, 1.0, 1.0]
    T_min0 = minimum(T_init)
    T_max0 = maximum(T_init)
    c_unit = m_unit ./ (gamma - 1.0)
    U0 = dot(c_unit, T_init)
    S0 = sum(c_unit .* log.(T_init))

    ws_lm = LogMeanHeatWorkspace(n, Float64)
    T_next = similar(T_init)
    dts_lm = [1e-2, 1.0, 100.0, 1e4]
    lm_rows = NamedTuple[]
    for dt_val in dts_lm
        res = logmean_heat_step!(
            T_next, T_init, m_unit, L_unit, dt_val;
            gamma = gamma, kappa = 1.0, workspace = ws_lm)
        U1 = dot(c_unit, T_next)
        S1 = sum(c_unit .* log.(T_next))
        dU_rel = abs(U1 - U0) / U0
        dS = S1 - S0
        T_bar = logmean.(T_init, T_next)
        lower_bd = T_init .* exp.(-T_init ./ T_min0)
        bounds_ok = (minimum(T_bar) >= T_min0 - 1e-12 &&
                     maximum(T_bar) <= T_max0 + 1e-12 &&
                     all(T_next .>= lower_bd) &&
                     all(T_next .> 0.0))
        (res.converged && dU_rel < 1e-12 && dS > 0.0 && bounds_ok) ||
            error("verify_metriplectic_mhd: logmean_heat_step! failed at dt=$dt_val")
        push!(lm_rows,
            (;
                dt = dt_val,
                iterations = res.iterations,
                dU_rel,
                dS,
                min_T = minimum(T_next),
                min_Tbar = minimum(T_bar),
                max_Tbar = maximum(T_bar),
                bounds_ok
            ))
    end

    # Must-fail control: arithmetic-midpoint Crank-Nicolson at dt = 100 yields negative T < -1
    dt_cn = 100.0
    C_diag = Diagonal(c_unit)
    T_cn = (C_diag + 0.5 * dt_cn * L_unit) \ ((C_diag - 0.5 * dt_cn * L_unit) * T_init)
    cn_min_T = minimum(T_cn)
    cn_min_T < -1.0 ||
        error("verify_metriplectic_mhd: CN negativity control failed (min T = $cn_min_T)")

    # Dual entropy-variable coupled mass-heat diffusion (both :fickian dense-blob & :diagonal)
    n6 = 6
    gm1 = gamma - 1.0
    m_prev = [0.4, 1.8, 3.5, 2.2, 0.9, 0.5]
    T_prev = [1.2, 4.5, 18.0, 9.0, 2.5, 1.0]
    mu6 = [0.8, 1.1, 1.3, 0.9, 1.2, 0.7]
    R6 = [9.6, 9.8, 10.0, 10.2, 10.4, 10.6]
    L6 = _make_chain_laplacian(n6; weights = [0.7, 1.2, 1.5, 0.9, 1.1])
    V6 = [(R6[i]^(2.0 - 2.0 * gamma)) / gm1 for i in 1:n6]
    u_prev = (m_prev .* T_prev) ./ gm1
    st_prev = [(m_prev[i] / gm1) * log(u_prev[i] / (V6[i] * m_prev[i]^gamma)) for i in 1:n6]
    M0_d = dot(mu6, m_prev)
    U0_d = dot(mu6, u_prev)
    S0_d = dot(mu6, st_prev)

    ws_d = DualMassHeatWorkspace(n6, Float64)
    m_next = similar(m_prev)
    T_next6 = similar(T_prev)
    dual_rows = NamedTuple[]
    for (cc, D_val, kap_val, dt_val) in (
        (:fickian, 0.4, 0.05, 0.3),
        (:diagonal, 0.3, 0.6, 0.5)
    )
        res_d = dual_mass_heat_step!(
            m_next, T_next6, m_prev, T_prev, L6, dt_val;
            D = D_val, kappa = kap_val, mu = mu6, R = R6, gamma = gamma,
            cross_coupling = cc, workspace = ws_d)
        u_next = (m_next .* T_next6) ./ gm1
        st_next = [(m_next[i] / gm1) * log(u_next[i] / (V6[i] * m_next[i]^gamma))
                   for i in 1:n6]
        dM_rel = abs(dot(mu6, m_next) - M0_d) / M0_d
        dU_rel = abs(dot(mu6, u_next) - U0_d) / U0_d
        dS_d = dot(mu6, st_next) - S0_d
        (res_d.converged && res_d.min_m_iterate > 0.0 && res_d.min_T_iterate > 0.0 &&
         dM_rel < 1e-12 && dU_rel < 1e-12 && dS_d > 0.0) ||
            error("verify_metriplectic_mhd: dual_mass_heat_step! ($cc) failed")
        push!(dual_rows,
            (;
                cross_coupling = String(cc),
                dt = dt_val,
                dM_rel,
                dU_rel,
                dS = dS_d,
                min_m_iterate = res_d.min_m_iterate,
                min_T_iterate = res_d.min_T_iterate
            ))
    end

    return (; lm_rows, cn_min_T, T_cn, T_init, dual_rows)
end

function _verify_parity_and_reinit()
    mR = UniformMesh(6, 9.5 .. 10.5)
    mZ = UniformMesh(6, -0.5 .. 0.5)
    p = 2

    function _parity_errors(mod_ideal, mod_diss, u0)
        uT = time_reversal(mod_ideal, u0)
        r_id_u = zeros(Float64, state_length(mod_ideal))
        r_id_Tu = zeros(Float64, state_length(mod_ideal))
        residual!(r_id_u, mod_ideal, u0)
        residual!(r_id_Tu, mod_ideal, uT)
        # Dynamical slots are T-odd: r_rev(T u) = -T_dyn(r_rev(u)); algebraic slot is T-even under T
        Tr_id = time_reversal(mod_ideal, r_id_u)
        # Restrict comparison to dynamical fields where T-odd / T-even residual parity holds
        lay = layout(mod_ideal)
        nf = length(lay)
        rev_num = 0.0
        rev_den = 0.0
        for fname in dynamical_fields(lay)
            a = field_view(view(r_id_Tu, 1:nf), lay, fname)
            b = field_view(view(Tr_id, 1:nf), lay, fname)
            rev_num += sum(abs2, a .+ b)
            rev_den += sum(abs2, a)
        end
        rev_err = sqrt(rev_num) / max(sqrt(rev_den), 1e-15)

        diss_err = 0.0
        if mod_diss !== nothing
            r_tot_u = zeros(Float64, state_length(mod_diss))
            r_tot_Tu = zeros(Float64, state_length(mod_diss))
            residual!(r_tot_u, mod_diss, u0)
            residual!(r_tot_Tu, mod_diss, uT)
            r_d_u = r_tot_u .- r_id_u
            r_d_Tu = r_tot_Tu .- r_id_Tu
            Tr_d = time_reversal(mod_diss, r_d_u)
            d_num = 0.0
            d_den = 0.0
            for fname in dynamical_fields(lay)
                a = field_view(view(r_d_Tu, 1:nf), lay, fname)
                b = field_view(view(Tr_d, 1:nf), lay, fname)
                d_num += sum(abs2, a .- b)
                d_den += sum(abs2, a)
            end
            diss_err = sqrt(d_num) / max(sqrt(d_den), 1e-15)
        end
        return rev_err, diss_err
    end

    parity_rows = NamedTuple[]

    # Formulation I
    mv_id = MetriplecticMHDVelocity(mR, mZ, p)
    mv_d = MetriplecticMHDVelocity(
        mR, mZ, p;
        dissipation = CompositeDissipation(
            NewtonianViscosity(0.02, 0.01),
            OnsagerDiffusion(0.02, 0.01; coupling = :type_a)
        ))
    uv0 = blob_metriplectic_mhd(mv_id; blobs = _SMOOTH_BLOBS, phi0 = 0.04)
    rv1, rd1 = _parity_errors(mv_id, mv_d, uv0)
    (rv1 < 1e-13 && rd1 < 1e-13) ||
        error("verify_metriplectic_mhd: F1 T-parity failed (rev=$rv1, diss=$rd1)")
    push!(parity_rows, (; label = "F1_velocity", rev_err = rv1, diss_err = rd1))

    # Formulation II (composite physical + symmetrized StateDependentClosure)
    mp_id = MetriplecticMHDPotential(mR, mZ, p)
    eta_asym(z) = 0.02 * (1.0 + 0.4 * tanh(10.0 * z.phi))
    mp_sym = MetriplecticMHDPotential(
        mR, mZ, p;
        dissipation = CompositeDissipation(
            JorekViscosity(0.02; order = 1),
            OnsagerDiffusion(0.02, 0.01; coupling = :type_b),
            MetriplecticDoubleBracket(0.02),
            StateDependentClosure(; eta = eta_asym, symmetrize = true)
        ))
    up0 = blob_metriplectic_mhd(mp_id; blobs = _SMOOTH_BLOBS, phi0 = 0.04)
    rv2, rd2 = _parity_errors(mp_id, mp_sym, up0)
    (rv2 < 1e-13 && rd2 < 1e-13) ||
        error("verify_metriplectic_mhd: F2 T-parity failed (rev=$rv2, diss=$rd2)")
    push!(parity_rows, (;
        label = "F2_potential_symmetrized", rev_err = rv2, diss_err = rd2))

    # Must-fail control: unsymmetrized phi-dependent closure breaks T-even parity
    mp_bad = MetriplecticMHDPotential(
        mR, mZ, p;
        dissipation = StateDependentClosure(; eta = eta_asym, symmetrize = false))
    _, rd_bad = _parity_errors(mp_id, mp_bad, up0)
    rd_bad > 1e-3 ||
        error("verify_metriplectic_mhd: unsymmetrized closure T-parity control failed (err=$rd_bad)")

    # Formulation III (Augmented Clebsch)
    ma_id = MetriplecticMHDAugmentedClebsch(mR, mZ, p)
    ma_d = MetriplecticMHDAugmentedClebsch(
        mR, mZ, p;
        dissipation = CompositeDissipation(
            JorekViscosity(0.02; order = 1),
            OnsagerDiffusion(0.02, 0.01; coupling = :type_b)
        ))
    ua0 = blob_metriplectic_mhd(ma_id; blobs = _SMOOTH_BLOBS, phi0 = 0.04)
    rv3, rd3 = _parity_errors(ma_id, ma_d, ua0)
    (rv3 < 1e-13 && rd3 < 1e-13) ||
        error("verify_metriplectic_mhd: F3b T-parity failed (rev=$rv3, diss=$rd3)")
    push!(parity_rows, (; label = "F3b_augmented_clebsch", rev_err = rv3, diss_err = rd3))

    # Ideal time-reversibility of MetriplecticStrangSplitting()
    dt_rev = 0.02
    ls_rev = GMRES(;
        maxiter = 100, restart = 50, flexible = true,
        preconditioner = MetriplecticMHDPreconditioner(mp_id),
        forcing = EisenstatWalkerChoice2()
    )
    c_rev = init_integrator(
        mp_id, MetriplecticStrangSplitting(), up0, dt_rev;
        linsolve = ls_rev, f_abstol = 1e-13
    )
    u_tr = copy(up0)
    r_fwd = integrate!(u_tr, c_rev, 3; dt = dt_rev)
    r_fwd.converged || error("verify_metriplectic_mhd: ideal Strang forward failed")
    u_rev = time_reversal(mp_id, u_tr)
    reset!(c_rev, u_rev)
    r_bwd = integrate!(u_rev, c_rev, 3; dt = dt_rev)
    r_bwd.converged || error("verify_metriplectic_mhd: ideal Strang backward failed")
    u_back = time_reversal(mp_id, u_rev)
    strang_rev_err = norm(u_back .- up0) / norm(up0)
    strang_rev_err < 1e-11 ||
        error("verify_metriplectic_mhd: ideal Strang time-reversibility failed ($strang_rev_err)")

    # Augmented Clebsch gauge re-initialization (axis = :Z and axis = :R) after dissipative steps
    ls_aug = GMRES(;
        maxiter = 120, restart = 60, flexible = true,
        preconditioner = MetriplecticMHDPreconditioner(ma_d),
        forcing = EisenstatWalkerChoice2()
    )
    c_aug = init_integrator(
        ma_d, DiscreteGradient(), ua0, 0.01;
        linsolve = ls_aug, f_abstol = 1e-12
    )
    r_aug = integrate!(c_aug, 4)
    r_aug.converged || error("verify_metriplectic_mhd: augmented Clebsch stepping failed")
    u_evolved = copy(c_aug.u)
    iv_before = invariants(ma_d, u_evolved)
    vp_before = momentum_map(ma_d, u_evolved)

    reinit_rows = NamedTuple[]
    for ax in (:Z, :R)
        u_re = copy(u_evolved)
        reinitialize_labels!(u_re, ma_d; axis = ax)
        iv_after = invariants(ma_d, u_re)
        vp_after = momentum_map(ma_d, u_re)
        dM_re = abs(iv_after.mass - iv_before.mass) / abs(iv_before.mass)
        dS_re = abs(iv_after.entropy - iv_before.entropy) / max(abs(iv_before.entropy), 1.0)
        dH_re = abs(iv_after.energy - iv_before.energy) / abs(iv_before.energy)
        dvp_re = norm(vp_after .- vp_before) / max(norm(vp_before), 1e-15)
        jac_mean_err = abs(iv_after.label_jacobian_mean - 1.0)
        (dM_re < 1e-14 && dS_re < 1e-14 && dH_re < 1e-4 && dvp_re < 0.05 &&
         jac_mean_err < 1e-12) ||
            error("verify_metriplectic_mhd: reinitialize_labels!(axis=$ax) failed " *
                  "(dM=$dM_re, dS=$dS_re, dH=$dH_re, dvp=$dvp_re, jac=$jac_mean_err)")
        push!(reinit_rows,
            (; axis = String(ax), dM_re, dS_re, dH_re, dvp_re, jac_mean_err))
    end

    return (; parity_rows, unsym_closure_err = rd_bad, strang_rev_err, reinit_rows)
end

function run_metriplectic_verification(opts)
    mkpath(opts.runs_dir)
    mkpath(opts.results_dir)

    laws = _verify_thermodynamic_laws(opts)
    conv = _verify_convergence()
    rr = _verify_rayleigh_ritz_cg()
    pos = _verify_positivity_solvers()
    par = _verify_parity_and_reinit()

    # Save CSV tables under --runs-dir
    laws_csv = joinpath(opts.runs_dir, "metriplectic_laws.csv")
    open(laws_csv, "w") do io
        println(io,
            "case,formulation,dissipative,max_dH_rel,max_dM_rel,dS_total,min_dS_step,min_density,min_temperature")
        for r in laws.rows
            @printf(io, "%s,%s,%s,%.15e,%.15e,%.15e,%.15e,%.15e,%.15e\n",
                r.label, r.formulation, string(r.dissipative),
                r.max_dH, r.max_dM, r.dS_total, r.min_dS_step,
                r.min_density, r.min_temperature)
        end
    end

    conv_csv = joinpath(opts.runs_dir, "metriplectic_convergence.csv")
    open(conv_csv, "w") do io
        println(io, "kind,name_or_p,h_or_dt,l2_error,observed_slope")
        for s in conv.spatial_results
            for (h, err) in zip(s.hs, s.errs)
                @printf(io, "spatial,p=%d,%.10e,%.15e,%.6f\n", s.p, h, err, s.observed)
            end
        end
        for tr in conv.temporal_results
            for (dt_c, err) in zip(tr.dts, tr.errs)
                @printf(io, "temporal,%s,%.10e,%.15e,%.6f\n", tr.name, dt_c, err, tr.slope)
            end
        end
    end

    # Save consolidated HDF5 archive under --runs-dir
    h5_path = joinpath(opts.runs_dir, "metriplectic_mhd_verification.h5")
    HDF5.h5open(h5_path, "w") do f
        f["laws/max_dH_rel"] = [r.max_dH for r in laws.rows]
        f["laws/max_dM_rel"] = [r.max_dM for r in laws.rows]
        f["laws/dS_total"] = [r.dS_total for r in laws.rows]
        f["laws/leray_div_err"] = laws.leray_div_err
        f["laws/leray_idemp_err"] = laws.leray_idemp_err
        f["convergence/spatial_degrees"] = [s.p for s in conv.spatial_results]
        f["convergence/spatial_slopes"] = [s.observed for s in conv.spatial_results]
        f["convergence/temporal_slopes"] = [tr.slope for tr in conv.temporal_results]
        f["rayleigh_ritz/raw_dH"] = rr.raw_dH
        f["rayleigh_ritz/rr_dH"] = rr.rr_dH
        f["rayleigh_ritz/rr_dK"] = rr.rr_dK
        f["rayleigh_ritz/rr_dS"] = rr.rr_dS
        f["positivity/logmean_dts"] = [r.dt for r in pos.lm_rows]
        f["positivity/logmean_min_T"] = [r.min_T for r in pos.lm_rows]
        f["positivity/cn_min_T"] = pos.cn_min_T
        f["parity/unsym_closure_err"] = par.unsym_closure_err
        f["parity/strang_rev_err"] = par.strang_rev_err
    end

    # Render 2x2 CairoMakie verification summary figure under --results-dir
    fig = Figure(; size = (1120, 820))
    Label(
        fig[0, 1:2],
        "Metriplectic Reduced MHD — Quantitative B-Spline Verification";
        fontsize = 16, font = :bold
    )

    ax1 = Axis(
        fig[1, 1];
        title = "Spatial L² Convergence (p = 1..4)",
        xlabel = "Grid spacing h = 1 / N",
        ylabel = "L²(Ω, μ) error",
        xscale = log10,
        yscale = log10
    )
    for s in conv.spatial_results
        lbl = @sprintf("p=%d (slope %.2f)", s.p, s.observed)
        scatterlines!(ax1, s.hs, s.errs; label = lbl, linewidth = 2)
    end
    axislegend(ax1; position = :lt)

    ax2 = Axis(
        fig[1, 2];
        title = "2nd-Order Temporal Convergence",
        xlabel = "Time step Δt",
        ylabel = "Relative final state error",
        xscale = log10,
        yscale = log10
    )
    for tr in conv.temporal_results
        lbl = @sprintf("%s (%.2f)", tr.name, tr.slope)
        scatterlines!(ax2, tr.dts, tr.errs; label = lbl, linewidth = 2)
    end
    axislegend(ax2; position = :lt)

    ax3 = Axis(
        fig[2, 1];
        title = "Log-Mean Heat Positivity vs CN (Δt = 100)",
        xlabel = "Cell index I",
        ylabel = "Temperature T_I"
    )
    cells = collect(1:length(pos.T_init))
    ws_plot = LogMeanHeatWorkspace(length(pos.T_init), Float64)
    T_lm100 = similar(pos.T_init)
    logmean_heat_step!(
        T_lm100, pos.T_init, ones(length(pos.T_init)),
        _make_chain_laplacian(length(pos.T_init)), 100.0;
        gamma = 5.0 / 3.0, kappa = 1.0, workspace = ws_plot
    )
    lines!(ax3, cells, pos.T_init; label = "Initial T⁰", linestyle = :dash, linewidth = 1.8)
    scatterlines!(ax3, cells, T_lm100; label = "Log-mean (min > 0)", linewidth = 2.2)
    scatterlines!(ax3, cells, pos.T_cn; label = "Crank-Nicolson (min < 0)", linewidth = 2.0)
    hlines!(ax3, [0.0]; color = (:black, 0.5), linestyle = :dot)
    axislegend(ax3; position = :rt)

    ax4 = Axis(
        fig[2, 2];
        title = "First Law Drift Across Formulations & CG4 Restoration",
        xlabel = "Case index",
        ylabel = "|ΔH_h| / |H_0|",
        yscale = log10
    )
    dH_vals = vcat([max(r.max_dH, 1e-16) for r in laws.rows], [
        rr.raw_dH, max(rr.rr_dH, 1e-16)])
    xs_bar = collect(1:length(dH_vals))
    colors = vcat(
        fill(:steelblue, length(laws.rows)),
        [:crimson, :forestgreen]
    )
    scatter!(ax4, xs_bar, dH_vals; color = colors, markersize = 10)
    hlines!(ax4, [1e-10]; color = (:gray, 0.7), linestyle = :dash)
    text!(ax4, length(laws.rows) + 1, rr.raw_dH;
        text = "Raw CG4", align = (:right, :bottom), color = :crimson, fontsize = 11)
    text!(ax4, length(laws.rows) + 2, max(rr.rr_dH, 1e-16);
        text = "RR 2x2", align = (:right, :bottom), color = :forestgreen, fontsize = 11)

    fig_path = joinpath(opts.results_dir, "metriplectic_mhd_verification.png")
    save(fig_path, fig)

    # Write markdown verification report under --results-dir
    report_path = joinpath(opts.results_dir, "metriplectic_mhd_report.md")
    open(report_path, "w") do io
        println(io, "# Metriplectic Reduced MHD Verification Report\n")
        println(io, "## 1. Thermodynamic Laws Across Formulations I–III and Six Dissipation Classes\n")
        println(io, "| Case | Formulation | max \\|ΔH\\|/H₀ | max \\|ΔM\\|/M₀ | ΔS_total | min n | min T |")
        println(io, "|:--|:--|:--|:--|:--|:--|:--|")
        for r in laws.rows
            @printf(io, "| `%s` | %s | %.2e | %.2e | %+.3e | %.4f | %.4f |\n",
                r.label, r.formulation, r.max_dH, r.max_dM, r.dS_total,
                r.min_density, r.min_temperature)
        end
        println(io)
        @printf(io,
            "- Leray projector: `max|C * w_proj| = %.2e`, idempotency error `= %.2e`\n",
            laws.leray_div_err, laws.leray_idemp_err)
        println(io,
            "- `NewtonianViscosity` at `p = 1` throws `ArgumentError`: `$(laws.newtonian_p1_rejected)`\n")

        println(io, "## 2. Spatial and Temporal Convergence\n")
        println(io, "| Spline degree p | Target order | Observed L² slope |")
        println(io, "|:--|:--|:--|")
        for s in conv.spatial_results
            @printf(io, "| %d | >= %d | %.3f |\n", s.p, Int(s.target), s.observed)
        end
        println(io)
        println(io, "| Integrator | Observed temporal order |")
        println(io, "|:--|:--|")
        for tr in conv.temporal_results
            @printf(io, "| `%s` | %.3f |\n", tr.name, tr.slope)
        end
        println(io)

        println(io, "## 3. 2×2 Rayleigh–Ritz CG Restoration vs Raw CG4 Control\n")
        @printf(io,
            "- Raw 4-iter CG (`rayleigh_ritz = false`, `dt = %.1f`): `cg_res = %.2e`, `|ΔH|/H₀ = %.2e` (control fails First Law)\n",
            rr.dt, rr.cg_residual_norm, rr.raw_dH)
        @printf(io,
            "- 2×2 Rayleigh–Ritz (`rayleigh_ritz = true`, `dim = %d`): `|ΔH|/H₀ = %.2e`, `ΔK = %.3e < 0`, `ΔS = %+.3e > 0`, `T^{n+1} >= T^n > 0`: `%s`\n\n",
            rr.rr_dim, rr.rr_dH, rr.rr_dK, rr.rr_dS, string(rr.rr_T_monotone))

        println(io, "## 4. Logarithmic-Mean Heat Positivity and Dual Entropy Solver\n")
        println(io, "| Δt | Newton iters | \\|ΔU\\|/U₀ | ΔS | min T^{n+1} | bounds ok |")
        println(io, "|:--|:--|:--|:--|:--|:--|")
        for r in pos.lm_rows
            @printf(io, "| %.2e | %d | %.2e | %+.3e | %.4f | %s |\n",
                r.dt, r.iterations, r.dU_rel, r.dS, r.min_T, string(r.bounds_ok))
        end
        @printf(io, "\n- Crank–Nicolson control at `dt = 100`: `min T = %.4f < 0`\n",
            pos.cn_min_T)
        for r in pos.dual_rows
            @printf(io,
                "- `dual_mass_heat_step!` (`%s`, `dt = %.2f`): `|ΔM|/M₀ = %.2e`, `|ΔU|/U₀ = %.2e`, `ΔS = %+.3e`, `min_m = %.4f`, `min_T = %.4f`\n",
                r.cross_coupling, r.dt, r.dM_rel, r.dU_rel, r.dS,
                r.min_m_iterate, r.min_T_iterate)
        end
        println(io)

        println(io, "## 5. Onsager–Casimir T-Parity and Augmented Clebsch Re-Initialization\n")
        for r in par.parity_rows
            @printf(io,
                "- `%s`: T-odd reversible error `= %.2e`, T-even dissipative error `= %.2e`\n",
                r.label, r.rev_err, r.diss_err)
        end
        @printf(io,
            "- Unsymmetrized `StateDependentClosure` control parity error: `%.2e` (> 1e-3)\n",
            par.unsym_closure_err)
        @printf(io,
            "- Ideal `MetriplecticStrangSplitting` time-reversibility error: `%.2e`\n",
            par.strang_rev_err)
        for r in par.reinit_rows
            @printf(io,
                "- `reinitialize_labels!(axis = :%s)`: `|ΔM|/M = %.2e`, `|ΔS|/S = %.2e`, `|ΔH|/H = %.2e`, `rel Δϖ = %.2e`, `|⟨{a,b}⟩ - 1| = %.2e`\n",
                r.axis, r.dM_re, r.dS_re, r.dH_re, r.dvp_re, r.jac_mean_err)
        end
    end

    return (;
        laws,
        conv,
        rr,
        pos,
        par,
        laws_csv,
        conv_csv,
        h5_path,
        fig_path,
        report_path
    )
end

function main(args::AbstractVector{<:AbstractString} = ARGS)
    opts = parse_metriplectic_verify_args(args)
    out = run_metriplectic_verification(opts)
    println("Metriplectic Reduced MHD verification PASSED ($(length(out.laws.rows)) thermodynamic law cases).")
    println("  laws CSV: ", out.laws_csv)
    println("  conv CSV: ", out.conv_csv)
    println("  HDF5:     ", out.h5_path)
    println("  figure:   ", out.fig_path)
    println("  report:   ", out.report_path)
    return out
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
