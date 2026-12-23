using Test
using Magnetohydrodynamics

include("../helpers/metriplectic_clebsch.jl")

# ---------------------------------------------------------------------------
# 1. ForwardDiff JVP checks (<= 8 * eps(T)) in Float64 and Float32
# ---------------------------------------------------------------------------

@noinline function _mt6_run_fd_case(@nospecialize(model), dt, rng)
    T = eltype(model)
    u = model isa MetriplecticMHDAugmentedClebsch ?
        _mt6_make_nontrivial_state(model; deform = true) :
        _mt6_make_nontrivial_state(model)
    v = convert.(T, randn(rng, state_length(model)))
    v ./= norm(v)
    u2 = u .+ convert(T, 0.005) .* v
    _mt6_check_forwarddiff_jvp(model, u, v)
    _mt6_check_forwarddiff_dg_jvp(model, u, u2, v, dt)
    return nothing
end

@testset "ForwardDiff JVP verification (jvp! and dg_jvp! <= 8 * eps(T))" begin
    for T in Any[Float64, Float32]
        mR, mZ = _mt6_mesh(T, 4, 4)
        mR_g, mZ_g = _mt6_mesh(T, 4, 4; graded = true)
        dt = convert(T, 0.02)
        rng = MersenneTwister(1234)

        _mt6_run_fd_case(MetriplecticMHDClebsch(mR, mZ, 2), dt, rng)
        if T === Float64
            _mt6_run_fd_case(MetriplecticMHDClebsch(mR_g, mZ_g, 2), dt, rng)
        end

        full_diss_fd = CompositeDissipation(
            JorekViscosity(convert(T, 0.008)),
            NewtonianViscosity(convert(T, 0.007), convert(T, 0.004)),
            OnsagerDiffusion(
                convert(T, 0.015), convert(T, 0.01);
                coupling = :type_b, cross_coupling = :fickian)
        )
        for diss in Any[
            nothing,
            JorekViscosity(convert(T, 0.01); order = 1),
            JorekViscosity(convert(T, 0.005); order = 2),
            NewtonianViscosity(convert(T, 0.01), convert(T, 0.006)),
            OnsagerDiffusion(
                convert(T, 0.02), convert(T, 0.01);
                coupling = :type_a, cross_coupling = :fickian),
            OnsagerDiffusion(
                convert(T, 0.02), convert(T, 0.01);
                coupling = :type_b, cross_coupling = :fickian),
            full_diss_fd
        ]
            aug = MetriplecticMHDAugmentedClebsch(mR, mZ, 2; dissipation = diss)
            _mt6_run_fd_case(aug, dt, rng)
        end

        # Also verify wall_bc = :dirichlet (pinned mdot/sdot JVP), GradedMesh, and p = 3
        _mt6_run_fd_case(
            MetriplecticMHDAugmentedClebsch(
                mR, mZ, 2; dissipation = full_diss_fd, wall_bc = :dirichlet),
            dt, rng)
        _mt6_run_fd_case(
            MetriplecticMHDAugmentedClebsch(
                mR, mZ, 3;
                dissipation = OnsagerDiffusion(
                    convert(T, 0.015), convert(T, 0.01);
                    coupling = :type_a, cross_coupling = :fickian),
                wall_bc = :dirichlet),
            dt, rng)
        if T === Float64
            _mt6_run_fd_case(
                MetriplecticMHDAugmentedClebsch(
                    mR_g, mZ_g, 2;
                    dissipation = OnsagerDiffusion(
                        convert(T, 0.015), convert(T, 0.01);
                        coupling = :type_b, cross_coupling = :fickian),
                    wall_bc = :dirichlet),
                dt, rng)
        end
    end
end

# ---------------------------------------------------------------------------
# 2. MetriplecticMHDPreconditioner Clebsch dispatch and 0-byte hot paths
# ---------------------------------------------------------------------------

@noinline function _mt6_test_pc_model(
        @nospecialize(model), ::Type{T}, dt::T, f_tol::T
) where {T}
    pc = MetriplecticMHDPreconditioner(model)
    @test eltype(pc) === T
    @test eltype(typeof(pc)) === T

    u = _mt6_make_nontrivial_state(model)
    u2 = copy(u)
    n = state_length(model)
    out = zeros(T, n)
    v = copy(u) .* convert(T, 0.05)
    z = zeros(T, n)
    V = zeros(T, n, 2)
    V[:, 2] .= v
    v_sub = @view V[:, 2]

    # Unrefreshed preconditioner throws
    @test_throws r"^ArgumentError: apply_preconditioner!: preconditioner has not been refreshed" GeometricSolvers.apply_preconditioner!(
        z, pc, v)

    # 3-arg refresh! and apply_preconditioner!
    c_val = dt / convert(T, 2)
    GeometricSolvers.refresh!(pc, u, c_val)
    GeometricSolvers.apply_preconditioner!(z, pc, v)
    @test all(isfinite, z)
    @test norm(z) > zero(T)
    # Elliptic block solves -c * S_m * z_phi = r_phi => z_phi = -D K0^{-1} D (r_phi / c)
    @test dot(
        field_view(v, layout(model), :phi), field_view(z, layout(model), :phi)) <
          zero(T)

    # Aliasing guard
    @test_throws r"^ArgumentError: apply_preconditioner!: z must not alias r" GeometricSolvers.apply_preconditioner!(
        z, pc, z)

    # Verify preconditioned GMRES step solves the discrete-gradient nonlinear system
    # (and agrees with LUFactorization on MetriplecticMHDClebsch)
    u_prev_chk = copy(u)
    u_pc = copy(u)
    cache_pc = init_integrator(
        model, DiscreteGradient(), u_pc, dt;
        linsolve = _mt6_gmres(pc), f_abstol = f_tol, f_reltol = f_tol)
    st_pc = step!(u_pc, cache_pc)
    @test st_pc.code == GeometricSolvers.SUCCESS
    F_chk = Vector{T}(undef, n)
    Magnetohydrodynamics.dg_residual!(F_chk, model, u_prev_chk, u_pc, dt)
    @test norm(F_chk) <= convert(T, 10) * f_tol * max(norm(u_pc), one(T))

    # 5-arg refresh! distinguishes DiscreteGradient (uses m_x) from ImplicitMidpoint (uses m_mid)
    u_shifted = copy(u)
    field_view(u_shifted, layout(model), :m) .*= convert(T, 1.4)
    GeometricSolvers.refresh!(pc, nothing, u_shifted, v, cache_pc.params)
    D_dg5 = copy(pc.D)
    im_params = (; model = model, u_prev = u, dt = dt)
    GeometricSolvers.refresh!(pc, nothing, u_shifted, v, im_params)
    D_im5 = copy(pc.D)
    @test pc.c == dt / convert(T, 2)
    @test norm(D_dg5 .- D_im5) > convert(T, 1e-3) * norm(D_dg5)
    GeometricSolvers.refresh!(pc, u, c_val)

    if model isa MetriplecticMHDClebsch
        u_lu = copy(u)
        cache_lu = init_integrator(
            model, DiscreteGradient(), u_lu, dt;
            linsolve = LUFactorization(), f_abstol = f_tol, f_reltol = f_tol)
        @test step!(u_lu, cache_lu).code == GeometricSolvers.SUCCESS
        @test norm(u_pc .- u_lu) <= (T === Float64 ? 1e-9 : 2.0f-4) * norm(u_lu)
    end

    # Verify preconditioned GMRES converges where budget-capped unpreconditioned GMRES fails
    if T === Float64 &&
       (model isa MetriplecticMHDClebsch || model.dissipation === nothing)
        u_un = copy(u)
        c_un = init_integrator(
            model, DiscreteGradient(), u_un, dt;
            linsolve = GeometricSolvers.GMRES(; maxiter = 10, restart = 10),
            f_abstol = f_tol, f_reltol = f_tol, max_iterations = 5)
        @test step!(u_un, c_un).code != GeometricSolvers.SUCCESS
    end

    # 0-byte hot-path allocation checks (skipped where a run forces --check-bounds=yes)
    if Base.JLOptions().check_bounds != 1
        @test _mt6_alloc3(mass_apply!, out, model, u) == 0
        @test _mt6_alloc3(residual!, out, model, u) == 0
        @test _mt6_alloc4(jvp!, out, model, u, v) == 0
        @test _mt6_alloc5(
            Magnetohydrodynamics.dg_residual!, out, model, u, u2, dt) == 0
        @test _mt6_alloc6(
            Magnetohydrodynamics.dg_jvp!, out, model, u, u2, v, dt) == 0
        @test _mt6_alloc3(time_reversal!, out, model, u) == 0
        @test _mt6_alloc3(
            GeometricSolvers.apply_preconditioner!, z, pc, v) == 0
        @test _mt6_alloc3(
            GeometricSolvers.apply_preconditioner!, z, pc, v_sub) == 0
        step_bytes, warm_code, meas_code = _mt6_alloc_step(u_pc, cache_pc)
        @test warm_code === GeometricSolvers.SUCCESS
        @test meas_code === GeometricSolvers.SUCCESS
        @test step_bytes == 0
        if T === Float64 && model isa MetriplecticMHDClebsch
            u_nf = copy(u_pc)
            u_nf[1] = NaN
            _, nf_warm, nf_meas = _mt6_alloc_step(u_nf, cache_pc)
            @test nf_warm === GeometricSolvers.NONFINITE
            @test nf_meas === GeometricSolvers.NONFINITE
        end
        @test _mt6_alloc2(invariants, model, u) == 0
    end
    return nothing
end

@testset "MetriplecticMHDPreconditioner Clebsch dispatch and 0-byte hot paths" begin
    # Control proving the allocation helper detects allocations
    @test _mt6_alloc1(collect, [1.0, 2.0, 3.0]) > 0

    for T in Any[Float64, Float32]
        mR, mZ = _mt6_mesh(T, 5, 4)
        dt = convert(T, 0.01)
        f_tol = T === Float64 ? 1e-12 : 5.0f-6
        diss_pc = CompositeDissipation(
            JorekViscosity(convert(T, 0.01)),
            NewtonianViscosity(convert(T, 0.008), convert(T, 0.004)),
            OnsagerDiffusion(
                convert(T, 0.015), convert(T, 0.01);
                coupling = :type_b, cross_coupling = :fickian)
        )

        models = Any[
            MetriplecticMHDClebsch(mR, mZ, 2),
            MetriplecticMHDAugmentedClebsch(mR, mZ, 2),
            MetriplecticMHDAugmentedClebsch(mR, mZ, 2; dissipation = diss_pc),
            MetriplecticMHDAugmentedClebsch(
                mR, mZ, 2; dissipation = diss_pc, wall_bc = :dirichlet)
        ]

        for model in models
            _mt6_test_pc_model(model, T, dt, f_tol)
        end

        # Verify MetriplecticMHDAugmentedClebsch preconditioned GMRES agrees with LUFactorization
        # on a compact 3x3 mesh (both ideal and dissipative)
        mR_c, mZ_c = _mt6_mesh(T, 3, 3)
        gentle_blobs_pc = ((convert(T, 9.95), convert(T, 0.04), convert(T, 0.25),
            convert(T, 0.4), convert(T, 1.5)),)
        for d_lu in Any[nothing, diss_pc]
            aug_lu = MetriplecticMHDAugmentedClebsch(mR_c, mZ_c, 2; dissipation = d_lu)
            u_s = blob_metriplectic_mhd(
                aug_lu; blobs = gentle_blobs_pc,
                alpha0 = convert(T, 0.07), lambda0 = convert(T, -0.05),
                pi_a0 = convert(T, 0.05), pi_b0 = convert(T, -0.04))
            u_pc_s = copy(u_s)
            u_lu_s = copy(u_s)
            c_pc_s = init_integrator(
                aug_lu, DiscreteGradient(), u_pc_s, dt;
                linsolve = _mt6_gmres(MetriplecticMHDPreconditioner(aug_lu)),
                f_abstol = f_tol, f_reltol = f_tol)
            c_lu_s = init_integrator(
                aug_lu, DiscreteGradient(), u_lu_s, dt;
                linsolve = LUFactorization(), f_abstol = f_tol, f_reltol = f_tol)
            @test step!(u_pc_s, c_pc_s).code == GeometricSolvers.SUCCESS
            @test step!(u_lu_s, c_lu_s).code == GeometricSolvers.SUCCESS
            @test norm(u_pc_s .- u_lu_s) <= (T === Float64 ? 1e-9 : 2.0f-4) * norm(u_lu_s)
        end
    end
end

@testset "Lumped Clebsch blob fallback keeps stilde / m in the requested specific-entropy range" begin
    models = (MetriplecticMHDClebsch, MetriplecticMHDAugmentedClebsch)
    for Model in models, T in (Float64, Float32)

        mR, mZ = _mt6_mesh(T, 8, 8)
        model = Model(mR, mZ, 2)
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

# Without dissipation the Clebsch hot paths read only the weak loads, so the shared load
# kernels must skip every mass solve and leave the projected derivatives as they were.
@testset "Clebsch hot paths without dissipation leave the projected derivatives untouched" begin
    for T in (Float64, Float32)
        mR, mZ = _mt6_mesh(T, 4, 4)
        dt = convert(T, 0.02)
        for model in Any[
            MetriplecticMHDClebsch(mR, mZ, 2),
            MetriplecticMHDAugmentedClebsch(mR, mZ, 2)
        ]
            w = model.work
            projected = (w.H_m_hat, w.T_hat, w.dH_m_hat, w.dT_hat)
            u = _mt6_make_nontrivial_state(model)
            @test minimum(field_view(u, layout(model), :m)) > zero(T)
            v = convert.(T, randn(MersenneTwister(77), state_length(model)))
            u2 = u .+ convert(T, 0.005) .* v
            out = similar(u)
            calls = (
                () -> residual!(out, model, u),
                () -> jvp!(out, model, u, v),
                () -> Magnetohydrodynamics.dg_residual!(out, model, u, u2, dt),
                () -> Magnetohydrodynamics.dg_jvp!(out, model, u, u2, v, dt)
            )
            for call in calls
                foreach(A -> fill!(A, convert(T, NaN)), projected)
                call()
                @test all(isfinite, out)
                @test all(A -> all(isnan, A), projected)
            end
        end

        # Control: with dissipation the residual projects, so the sentinel is overwritten.
        diss = OnsagerDiffusion(
            convert(T, 0.02), convert(T, 0.01); coupling = :type_b, cross_coupling = :fickian)
        aug = MetriplecticMHDAugmentedClebsch(mR, mZ, 2; dissipation = diss)
        w = aug.work
        fill!(w.H_m_hat, convert(T, NaN))
        fill!(w.T_hat, convert(T, NaN))
        u = _mt6_make_nontrivial_state(aug)
        residual!(similar(u), aug, u)
        @test all(isfinite, w.H_m_hat)
        @test all(isfinite, w.T_hat)
    end
end

# The model-level load-kernel wrappers project unless told otherwise, and the pin-wall
# predicate holds when either field is pinned, for each model family.
@testset "Shared load-kernel wrappers project by default and pin-wall predicates" begin
    MH = Magnetohydrodynamics
    for T in (Float64, Float32)
        mR, mZ = _mt6_mesh(T, 4, 4)
        for model in Any[
            MetriplecticMHDPotential(mR, mZ, 2),
            MetriplecticMHDClebsch(mR, mZ, 2),
            MetriplecticMHDAugmentedClebsch(mR, mZ, 2)
        ]
            w = model.work
            lay = layout(model)
            u = blob_metriplectic_mhd(model; blobs = _mt6_asymmetric_blobs(T))
            v = convert.(T, randn(MersenneTwister(78), state_length(model)))
            u2 = u .+ convert(T, 0.005) .* v
            m, st, p = (field_view(u, lay, s) for s in (:m, :stilde, :phi))
            m2, st2, p2 = (field_view(u2, lay, s) for s in (:m, :stilde, :phi))
            dm, dst, dp = (field_view(v, lay, s) for s in (:m, :stilde, :phi))
            values = (w.H_m_hat, w.T_hat)
            projected = (w.H_m_hat, w.T_hat, w.dH_m_hat, w.dT_hat)
            calls = (
                (() -> MH._mt_compute_functional_derivs!(model, m, st, p, w), values),
                (
                    () -> MH._mt_compute_functional_derivs_and_jvp!(
                        model, m, st, p, dm, dst, dp, w),
                    projected),
                (
                    () -> MH._mt_compute_dg_functional_derivs!(
                        model, m, st, p, m2, st2, p2, w),
                    values),
                (
                    () -> MH._mt_compute_dg_functional_derivs_and_jvp!(
                        model, m, st, p, m2, st2, p2, dm, dst, dp, w),
                    projected)
            )
            for (call, written) in calls
                foreach(A -> fill!(A, convert(T, NaN)), projected)
                call()
                @test all(A -> all(isfinite, A), written)
            end
        end

        @test !MH._metriplectic_pin_wall(MetriplecticMHDClebsch(mR, mZ, 2))
        for M in (MetriplecticMHDPotential, MetriplecticMHDAugmentedClebsch),
            (D, kappa, wall_bc) in Iterators.product(
                (zero(T), convert(T, 0.02)), (zero(T), convert(T, 0.01)),
                (:isolated, :dirichlet))

            model = M(
                mR, mZ, 2; dissipation = OnsagerDiffusion(D, kappa), wall_bc = wall_bc)
            pin_m = wall_bc === :dirichlet && !iszero(D)
            pin_st = wall_bc === :dirichlet && !iszero(kappa)
            @test MH._metriplectic_pin_wall_m(model) == pin_m
            @test MH._metriplectic_pin_wall_stilde(model) == pin_st
            @test MH._metriplectic_pin_wall(model) == (pin_m || pin_st)
        end
    end
end

@testset "Shared invariants keep the kinetic energy at a precision above Float64" begin
    setprecision(BigFloat, 128) do
        T = BigFloat
        mR = UniformMesh(4, T(9.5) .. T(10.5))
        mZ = UniformMesh(4, T(-0.5) .. T(0.5))
        model = MetriplecticMHDPotential(mR, mZ, 2)
        lay = model.layout
        w = model.work
        u = blob_metriplectic_mhd(model; phi0 = T(1) / 100)
        ke = invariants(model, u).kinetic_energy
        phi = field_view(u, lay, :phi)
        Magnetohydrodynamics._mt_apply_S_m!(
            w.tmp_d, model, field_view(u, lay, :m), phi, w; add = false)
        ke_ref = dot(phi, w.tmp_d) / 2
        @test ke isa BigFloat
        @test abs(ke - ke_ref) <= 64 * eps(T) * abs(ke_ref)
    end
end

# ---------------------------------------------------------------------------
# 3. Guards, decided edges, and hostile inputs
# ---------------------------------------------------------------------------

@testset "Metriplectic Clebsch guards, decided edges, and hostile inputs" begin
    for T in Any[Float64, Float32]
        mR, mZ = _mt6_mesh(T, 4, 4)

        # Constructor guards
        @test_throws r"^ArgumentError: MetriplecticMHDClebsch: mR must satisfy R_min > 0" MetriplecticMHDClebsch(
            UniformMesh(4, zero(T) .. one(T)), mZ, 2)
        @test_throws r"^ArgumentError: MetriplecticMHDClebsch: p must be a positive Integer" MetriplecticMHDClebsch(
            mR, mZ, 0)
        @test_throws r"^ArgumentError: MetriplecticMHDClebsch: p must be a positive Integer" MetriplecticMHDClebsch(
            mR, mZ, true)
        @test_throws r"^ArgumentError: MetriplecticMHDClebsch: gamma must be a finite Real > 1" MetriplecticMHDClebsch(
            mR, mZ, 2; gamma = one(T))
        @test_throws r"^ArgumentError: MetriplecticMHDClebsch: n_bg must be a finite positive Real" MetriplecticMHDClebsch(
            mR, mZ, 2; n_bg = zero(T))
        @test_throws r"^ArgumentError: MetriplecticMHDClebsch: T_bg must be a finite positive Real" MetriplecticMHDClebsch(
            mR, mZ, 2; T_bg = -one(T))
        @test_throws r"^ArgumentError: MetriplecticMHDClebsch: bracket must be :cyclic or :raw" MetriplecticMHDClebsch(
            mR, mZ, 2; bracket = :bogus)
        @test_throws r"^ArgumentError: MetriplecticMHDClebsch: b_free must have Free\(\) boundary conditions" MetriplecticMHDClebsch(
            BSplineBasis(mR, 2, Dirichlet()) ⊗ BSplineBasis(mZ, 2, Dirichlet()))

        @test_throws r"^ArgumentError: MetriplecticMHDAugmentedClebsch: wall_bc must be :isolated or :dirichlet" MetriplecticMHDAugmentedClebsch(
            mR, mZ, 2; wall_bc = :periodic)
        @test_throws r"^ArgumentError: NewtonianViscosity requires spline degree p >= 2" MetriplecticMHDAugmentedClebsch(
            mR, mZ, 1; dissipation = NewtonianViscosity(convert(T, 0.01), zero(T)))
        @test_throws r"^ArgumentError: MetriplecticMHDAugmentedClebsch: unsupported dissipation operator" MetriplecticMHDAugmentedClebsch(
            mR, mZ, 2; dissipation = _MT6DummyDissipation())
        @test_throws r"^ArgumentError: MetriplecticMHDAugmentedClebsch: dissipation must be nothing or an AbstractMetriplecticDissipation" MetriplecticMHDAugmentedClebsch(
            mR, mZ, 2; dissipation = DoubleBracketDissipation(convert(T, 0.01)))

        cl = MetriplecticMHDClebsch(mR, mZ, 2)
        aug = MetriplecticMHDAugmentedClebsch(mR, mZ, 2)

        for model in Any[cl, aug]
            n = state_length(model)
            u = blob_metriplectic_mhd(model; blobs = _mt6_smooth_blobs(T))
            out = zeros(T, n)
            v = zeros(T, n)

            # Dimension mismatch
            @test_throws r"^DimensionMismatch: mass_apply!: out has length" mass_apply!(
                zeros(T, n - 1), model, u)
            @test_throws r"^DimensionMismatch: residual!: u has length" residual!(
                out, model, zeros(T, n + 1))
            @test_throws r"^DimensionMismatch: jvp!: v has length" jvp!(
                out, model, u, zeros(T, n - 1))
            @test_throws r"^DimensionMismatch: project_constraints!: u has length" project_constraints!(
                zeros(T, n - 1), model)
            @test_throws r"^DimensionMismatch: momentum_map: u has length" momentum_map(
                model, zeros(T, n - 1))
            @test_throws r"^DimensionMismatch: invariants: u has length" invariants(
                model, zeros(T, n - 1))

            # Aliasing
            @test_throws r"^ArgumentError: mass_apply!: output aliases input" mass_apply!(
                u, model, u)
            @test_throws r"^ArgumentError: residual!: output aliases input" residual!(
                u, model, u)
            @test_throws r"^ArgumentError: jvp!: output aliases input" jvp!(u, model, u, v)
            @test_throws r"^ArgumentError: jvp!: output aliases input" jvp!(v, model, u, v)
            @test_throws r"^ArgumentError: time_reversal!: output aliases input" time_reversal!(
                u, model, u)

            # Offset axes
            u_off = _MT6OffsetVector(copy(u))
            @test_throws r"^ArgumentError: mass_apply!: u must use 1-based indexing" mass_apply!(
                out, model, u_off)
            @test_throws r"^ArgumentError: residual!: u must use 1-based indexing" residual!(
                out, model, u_off)
            @test_throws r"^ArgumentError: project_constraints!: u must use 1-based indexing" project_constraints!(
                u_off, model)
            @test_throws r"^ArgumentError: momentum_map: u must use 1-based indexing" momentum_map(
                model, u_off)

            # Bool and non-concrete eltypes
            u_bool = fill(true, n)
            u_any = Vector{Any}(u)
            @test_throws r"^ArgumentError: mass_apply!: u element type Bool must be a concrete non-Bool Real" mass_apply!(
                out, model, u_bool)
            @test_throws r"^ArgumentError: residual!: u element type Any must be a concrete non-Bool Real" residual!(
                out, model, u_any)
            @test_throws r"^ArgumentError: momentum_map: u element type Bool cannot be represented at model precision" momentum_map(
                model, u_bool)
            @test_throws r"^ArgumentError: invariants: u element type Any cannot be represented at model precision" invariants(
                model, u_any)

            # Precision narrowing guard
            if T === Float64
                @test_throws r"^ArgumentError: residual!: output element type Float32 cannot hold element type Float64 without narrowing" residual!(
                    zeros(Float32, n), model, u)
                @test_throws r"^ArgumentError: project_constraints!: state element type Float32 must match model element type Float64" project_constraints!(
                    zeros(Float32, n), model)
            else
                @test_throws r"^ArgumentError: residual!: output element type Float32 cannot hold element type Float64 without narrowing" residual!(
                    out, model, Float64.(u))
                @test_throws r"^ArgumentError: momentum_map: u element type Float64 cannot be represented at model precision Float32 without narrowing" momentum_map(
                    model, Float64.(u))
                @test_throws r"^ArgumentError: invariants: u element type Float64 cannot be represented at model precision Float32 without narrowing" invariants(
                    model, Float64.(u))
            end

            # Non-finite input guards on project_constraints! leave u unchanged
            for bad_val in (T(NaN), T(Inf), -T(Inf))
                u_nf = copy(u)
                u_nf[end] = bad_val
                # Non-finite phi alone is overwritten from the RHS without error
                project_constraints!(u_nf, model)
                @test all(isfinite, u_nf)
                # Non-finite dynamical field (m, alpha, etc.) MUST throw without mutating u
                u_nf2 = copy(u)
                u_nf2[1] = bad_val
                u_snap = copy(u_nf2)
                @test_throws r"^ArgumentError: project_constraints!: density m must be finite and strictly positive" project_constraints!(
                    u_nf2, model)
                @test isequal(u_nf2, u_snap)
            end

            # Hostile non-positive density m <= 0 propagates NaN in residual! (no DomainError)
            for bad_m in (zero(T), -zero(T), -one(T))
                u_zm = copy(u)
                field_view(u_zm, layout(model), :m) .= bad_m
                residual!(out, model, u_zm)
                @test any(isnan, field_view(out, layout(model), :alpha))
                @test any(isnan, field_view(out, layout(model), :lambda))
            end
            # Zero density with negative stilde also propagates NaN (no 0 * exp(-Inf) = 0 leak)
            u_zm_neg = copy(u)
            field_view(u_zm_neg, layout(model), :m) .= zero(T)
            field_view(u_zm_neg, layout(model), :stilde) .= -one(T)
            residual!(out, model, u_zm_neg)
            @test any(isnan, field_view(out, layout(model), :alpha))
            @test any(isnan, field_view(out, layout(model), :lambda))
        end

        # reinitialize_labels! guards: dimension mismatch, offset, eltype, non-finite
        u_a = blob_metriplectic_mhd(aug; blobs = _mt6_smooth_blobs(T))
        @test_throws r"^DimensionMismatch: reinitialize_labels!: u has length" reinitialize_labels!(
            zeros(T, state_length(aug) - 1), aug)
        @test_throws r"^ArgumentError: reinitialize_labels!: u must use 1-based indexing" reinitialize_labels!(
            _MT6OffsetVector(copy(u_a)), aug)
        if T === Float64
            @test_throws r"^ArgumentError: reinitialize_labels!: state element type Float32 must match model element type Float64" reinitialize_labels!(
                zeros(Float32, state_length(aug)), aug)
        else
            @test_throws r"^ArgumentError: reinitialize_labels!: state element type Float64 must match model element type Float32" reinitialize_labels!(
                Float64.(u_a), aug)
        end
        u_nf = copy(u_a)
        field_view(u_nf, layout(aug), :pi_a)[1] = T(NaN)
        u_nf_snap = copy(u_nf)
        @test_throws r"^ArgumentError: reinitialize_labels!: pi_a contains non-finite entries" reinitialize_labels!(
            u_nf, aug)
        @test isequal(u_nf, u_nf_snap)

        # Non-injective (aliased) destination views throw ArgumentError without mutating backing storage;
        # injective views (index vector, strided range, BitVector mask) succeed and match Vector output.
        n_aug = state_length(aug)
        u_ref_view = copy(u_a)
        reinitialize_labels!(u_ref_view, aug; axis = :Z)

        buf_rep = copy(u_a)
        idx_rep = collect(1:n_aug)
        idx_rep[end] = 1
        u_rep = view(buf_rep, idx_rep)
        buf_rep_snap = copy(buf_rep)
        @test_throws r"^ArgumentError: reinitialize_labels!: destination u has aliased \(repeated\) indices" reinitialize_labels!(
            u_rep, aug; axis = :Z)
        @test buf_rep == buf_rep_snap

        mat_rep = reshape(copy(u_a), 1, n_aug)
        u_mat_rep = vec(view(mat_rep, 1:1, idx_rep))
        mat_rep_snap = copy(mat_rep)
        @test_throws r"^ArgumentError: reinitialize_labels!: destination u has aliased \(repeated\) indices" reinitialize_labels!(
            u_mat_rep, aug; axis = :Z)
        @test mat_rep == mat_rep_snap

        buf_inj = copy(u_a)
        u_inj = view(buf_inj, collect(1:n_aug))
        @test reinitialize_labels!(u_inj, aug; axis = :Z) === u_inj
        @test buf_inj == u_ref_view

        buf_str = zeros(T, 2 * n_aug)
        buf_str[1:2:(2 * n_aug)] .= u_a
        u_str = view(buf_str, 1:2:(2 * n_aug))
        @test reinitialize_labels!(u_str, aug; axis = :Z) === u_str
        @test collect(u_str) == u_ref_view

        mask_inj = BitVector(isodd.(1:(2 * n_aug)))
        buf_mask = zeros(T, 2 * n_aug)
        buf_mask[mask_inj] .= u_a
        u_mask = view(buf_mask, mask_inj)
        @test reinitialize_labels!(u_mask, aug; axis = :Z) === u_mask
        @test collect(u_mask) == u_ref_view

        # blob_metriplectic_mhd(aug; ...) mutually exclusive keyword guards and axis modes
        u_phi_def = blob_metriplectic_mhd(
            aug; blobs = _mt6_smooth_blobs(T), phi0 = convert(T, 0.05))
        u_phi_Z = blob_metriplectic_mhd(
            aug; blobs = _mt6_smooth_blobs(T), phi0 = convert(T, 0.05), axis = :Z)
        u_phi_R = blob_metriplectic_mhd(
            aug; blobs = _mt6_smooth_blobs(T), phi0 = convert(T, 0.05), axis = :R)
        @test u_phi_def == u_phi_Z
        @test all(iszero, field_view(u_phi_Z, layout(aug), :pi_b))
        @test norm(field_view(u_phi_Z, layout(aug), :pi_a)) > zero(T)
        @test all(iszero, field_view(u_phi_R, layout(aug), :pi_a))
        @test norm(field_view(u_phi_R, layout(aug), :pi_b)) > zero(T)

        u_pi_only = blob_metriplectic_mhd(
            aug; blobs = _mt6_smooth_blobs(T),
            pi_a0 = convert(T, 0.05), pi_b0 = convert(T, -0.04))
        @test norm(field_view(u_pi_only, layout(aug), :pi_a)) > zero(T)
        @test norm(field_view(u_pi_only, layout(aug), :pi_b)) > zero(T)
        @test norm(u_pi_only .- u_a) > convert(T, 1e-2)

        @test_throws r"^ArgumentError: blob_metriplectic_mhd: phi0 cannot be combined with nonzero pi_a0 or pi_b0" blob_metriplectic_mhd(
            aug; blobs = _mt6_smooth_blobs(T),
            phi0 = convert(T, 0.05), pi_a0 = convert(T, 0.1))
        @test_throws r"^ArgumentError: blob_metriplectic_mhd: phi0 cannot be combined with nonzero pi_a0 or pi_b0" blob_metriplectic_mhd(
            aug; blobs = _mt6_smooth_blobs(T),
            phi0 = convert(T, 0.05), pi_b0 = convert(T, -0.1))
        @test_throws r"^ArgumentError: blob_metriplectic_mhd: axis applies only when phi0 != 0" blob_metriplectic_mhd(
            aug; blobs = _mt6_smooth_blobs(T), phi0 = zero(T), axis = :R)
        @test_throws r"^ArgumentError: blob_metriplectic_mhd: axis applies only when phi0 != 0" blob_metriplectic_mhd(
            aug; blobs = _mt6_smooth_blobs(T), phi0 = zero(T), axis = :Z)
        for bad_ax in Any[:X, "Z", 1]
            @test_throws r"^ArgumentError: blob_metriplectic_mhd: axis must be nothing, :Z, or :R" blob_metriplectic_mhd(
                aug; blobs = _mt6_smooth_blobs(T), phi0 = convert(T, 0.05), axis = bad_ax)
        end
    end
end

@testset "Core.Box IR hygiene in metriplectic Clebsch and preconditioner methods" begin
    clebsch_methods = Method[]
    candidates = Any[GeometricSolvers.refresh!, GeometricSolvers.apply_preconditioner!]
    for nm in names(Magnetohydrodynamics; all = true)
        isdefined(Magnetohydrodynamics, nm) || continue
        val = getglobal(Magnetohydrodynamics, nm)
        val isa Base.Callable || continue
        push!(candidates, val)
    end
    for val in candidates
        for m in methods(val)
            parentmodule(m) === Magnetohydrodynamics || continue
            f = String(m.file)
            if occursin("metriplectic_clebsch_mhd.jl", f) ||
               occursin("metriplectic_preconditioner.jl", f) ||
               occursin("elliptic_pcg.jl", f)
                m in clebsch_methods || push!(clebsch_methods, m)
            end
        end
    end
    @test length(clebsch_methods) >= 20
    scanned_names = Set(m.name for m in clebsch_methods)
    @test :_clebsch_mass_apply! in scanned_names
    @test :_lift_aug_clebsch_dissipation_res! in scanned_names
    @test :_apply_congruent_precond! in scanned_names
    @test :refresh! in scanned_names
    @test :apply_preconditioner! in scanned_names

    boxed = String[]
    for m in clebsch_methods
        ci = try
            Base.uncompressed_ir(m)
        catch
            nothing
        end
        ci === nothing && continue
        if any(stmt -> occursin("Core.Box", string(stmt)), ci.code)
            push!(boxed, "$(m.name) @ $(basename(String(m.file))):$(m.line)")
        end
    end
    @test isempty(boxed)
end

mutable struct _MT6MockStepCache
    calls::Int
    fail_call::Int
    fail_code::GeometricSolvers.ReturnCode
    alloc_mode::Symbol
    alloc_call::Int
    sink::Base.RefValue{Vector{Float64}}
end

function _make_mt6_mock_cache(;
        fail_call::Int = 0,
        fail_code::GeometricSolvers.ReturnCode = GeometricSolvers.SUCCESS,
        alloc_mode::Symbol = :never,
        alloc_call::Int = 0
)
    return _MT6MockStepCache(
        0, fail_call, fail_code, alloc_mode, alloc_call, Ref(Float64[]))
end

function Magnetohydrodynamics.step!(u::Vector{Float64}, c::_MT6MockStepCache)
    c.calls += 1
    do_alloc = if c.alloc_mode === :only_at
        c.calls == c.alloc_call
    elseif c.alloc_mode === :except_at
        c.calls != c.alloc_call
    else
        false
    end
    if do_alloc
        c.sink[] = Vector{Float64}(undef, 64)
    end
    code = c.calls == c.fail_call ? c.fail_code : GeometricSolvers.SUCCESS
    return (; code, iterations = 1)
end

@testset "_mt6_alloc_step helper guards and status capture" begin
    u_mock = Float64[1.0, 2.0]

    for bad_n in (0, -1)
        c_bad = _make_mt6_mock_cache()
        @test_throws Regex("^ArgumentError: _mt6_alloc_step requires n >= 1, got $bad_n\$") _mt6_alloc_step(
            u_mock, c_bad, bad_n)
        @test c_bad.calls == 0
    end

    # Warm-up exclusion in both directions:
    # (1) allocation on warm-up call 1 only is excluded from the minimum.
    c_warm = _make_mt6_mock_cache(; alloc_mode = :only_at, alloc_call = 1)
    b_warm, wc_warm, mc_warm = _mt6_alloc_step(u_mock, c_warm)
    @test b_warm == 0
    @test wc_warm === GeometricSolvers.SUCCESS
    @test mc_warm === GeometricSolvers.SUCCESS
    @test c_warm.calls == 6

    # (2) 0-byte warm-up call 1 cannot mask allocations on measured calls 2..6.
    c_alloc = _make_mt6_mock_cache(; alloc_mode = :except_at, alloc_call = 1)
    b_alloc, wc_alloc, mc_alloc = _mt6_alloc_step(u_mock, c_alloc)
    @test b_alloc > 0
    @test wc_alloc === GeometricSolvers.SUCCESS
    @test mc_alloc === GeometricSolvers.SUCCESS
    @test c_alloc.calls == 6

    # Single allocation spike on first, middle, or final measured call is filtered out.
    for spike_call in (2, 4, 6)
        c_spike = _make_mt6_mock_cache(; alloc_mode = :only_at, alloc_call = spike_call)
        b_sp, wc_sp, mc_sp = _mt6_alloc_step(u_mock, c_spike)
        @test b_sp == 0
        @test wc_sp === GeometricSolvers.SUCCESS
        @test mc_sp === GeometricSolvers.SUCCESS
        @test c_spike.calls == 6
    end

    # Final measured reading (call n + 1) is included, and call n + 2 is not reached.
    c_def_last = _make_mt6_mock_cache(; alloc_mode = :except_at, alloc_call = 6)
    b_dl, wc_dl, mc_dl = _mt6_alloc_step(u_mock, c_def_last)
    @test b_dl == 0
    @test wc_dl === GeometricSolvers.SUCCESS
    @test mc_dl === GeometricSolvers.SUCCESS
    @test c_def_last.calls == 6

    c_def_past = _make_mt6_mock_cache(; alloc_mode = :except_at, alloc_call = 7)
    b_dp, wc_dp, mc_dp = _mt6_alloc_step(u_mock, c_def_past)
    @test b_dp > 0
    @test wc_dp === GeometricSolvers.SUCCESS
    @test mc_dp === GeometricSolvers.SUCCESS
    @test c_def_past.calls == 6

    c_n3_last = _make_mt6_mock_cache(; alloc_mode = :except_at, alloc_call = 4)
    b_3l, wc_3l, mc_3l = _mt6_alloc_step(u_mock, c_n3_last, 3)
    @test b_3l == 0
    @test wc_3l === GeometricSolvers.SUCCESS
    @test mc_3l === GeometricSolvers.SUCCESS
    @test c_n3_last.calls == 4

    c_n3_past = _make_mt6_mock_cache(; alloc_mode = :except_at, alloc_call = 5)
    b_3p, wc_3p, mc_3p = _mt6_alloc_step(u_mock, c_n3_past, 3)
    @test b_3p > 0
    @test wc_3p === GeometricSolvers.SUCCESS
    @test mc_3p === GeometricSolvers.SUCCESS
    @test c_n3_past.calls == 4

    # Captures a non-SUCCESS code on a later measured step even when warm-up and trailing steps succeed.
    c_mid_fail = _make_mt6_mock_cache(;
        fail_call = 4, fail_code = GeometricSolvers.MAXITERS,
        alloc_mode = :only_at, alloc_call = 1)
    b_mid, wc_mid, mc_mid = _mt6_alloc_step(u_mock, c_mid_fail)
    @test b_mid == 0
    @test wc_mid === GeometricSolvers.SUCCESS
    @test mc_mid === GeometricSolvers.MAXITERS
    @test c_mid_fail.calls == 6

    # Captures a non-SUCCESS code on the final measured step (call n + 1).
    c_last_fail = _make_mt6_mock_cache(;
        fail_call = 6, fail_code = GeometricSolvers.NONFINITE,
        alloc_mode = :only_at, alloc_call = 1)
    b_last, wc_last, mc_last = _mt6_alloc_step(u_mock, c_last_fail)
    @test b_last == 0
    @test wc_last === GeometricSolvers.SUCCESS
    @test mc_last === GeometricSolvers.NONFINITE
    @test c_last_fail.calls == 6

    # Explicit n = 1 runs one warm-up step plus one measured step.
    c_n1_warm = _make_mt6_mock_cache(; alloc_mode = :only_at, alloc_call = 1)
    b_n1w, wc_n1w, mc_n1w = _mt6_alloc_step(u_mock, c_n1_warm, 1)
    @test b_n1w == 0
    @test wc_n1w === GeometricSolvers.SUCCESS
    @test mc_n1w === GeometricSolvers.SUCCESS
    @test c_n1_warm.calls == 2

    c_n1_meas = _make_mt6_mock_cache(; alloc_mode = :only_at, alloc_call = 2)
    b_n1m, wc_n1m, mc_n1m = _mt6_alloc_step(u_mock, c_n1_meas, 1)
    @test b_n1m > 0
    @test wc_n1m === GeometricSolvers.SUCCESS
    @test mc_n1m === GeometricSolvers.SUCCESS
    @test c_n1_meas.calls == 2
end
