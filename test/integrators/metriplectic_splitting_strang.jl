using Test
using Magnetohydrodynamics

include("../helpers/metriplectic_splitting.jl")

# ---------------------------------------------------------------------------
# 4. MetriplecticStrangSplitting: 2nd-order accuracy, laws, T-parity, Lie-Trotter control
# ---------------------------------------------------------------------------

@testset "MetriplecticStrangSplitting: 2nd-order accuracy, laws, T-parity, Lie-Trotter control" begin
    @test MetriplecticStrangSplitting() isa AbstractTimeIntegrator
    @test stages(MetriplecticStrangSplitting()) == 3
    @test_throws r"^ArgumentError: MetriplecticStrangSplitting: cg_maxiter" MetriplecticStrangSplitting(;
        cg_maxiter = 0)
    @test_throws r"^ArgumentError: MetriplecticStrangSplitting: cg_maxiter" MetriplecticStrangSplitting(;
        cg_maxiter = true)

    # Rejects non-MetriplecticMHDPotential model and viscous_substep=true on non-JOREK dissipation
    B_rmhd = BSplineBasis(UniformMesh(4, 0.0 .. 2π), 2, Periodic()) ⊗
             BSplineBasis(UniformMesh(4, 0.0 .. 2π), 2, Periodic())
    m_rmhd = ReducedMHD(FieldSpace(B_rmhd); formulation = :coupled)
    @test_throws r"^ArgumentError: MetriplecticStrangSplitting: requires a MetriplecticMHDPotential" init_integrator(
        m_rmhd, MetriplecticStrangSplitting(), zeros(Float64, state_length(m_rmhd)), 0.05)

    mR_chk, mZ_chk = _mt4_meshes(Float64, 4, 4)
    mod_ons = MetriplecticMHDPotential(
        mR_chk, mZ_chk, 2; dissipation = OnsagerDiffusion(0.01, 0.01))
    @test_throws r"^ArgumentError: MetriplecticStrangSplitting: viscous_substep = true" init_integrator(
        mod_ons, MetriplecticStrangSplitting(; viscous_substep = true),
        _mt4_blob_state(mod_ons), 0.05)

    for T in (Float64, Float32)
        mR, mZ = _mt4_meshes(T, 4, 4)
        abstol = T === Float64 ? 1e-13 : 2.0f-6

        # 4a. Analytic JVP verification of reversible & dissipative split hooks vs ForwardDiff
        diss_all = CompositeDissipation(
            JorekViscosity(convert(T, 0.02); order = 1),
            NewtonianViscosity(convert(T, 0.01), convert(T, 0.005)),
            OnsagerDiffusion(
                convert(T, 0.02), convert(T, 0.01);
                coupling = :type_b, cross_coupling = :fickian))
        mod_all = MetriplecticMHDPotential(mR, mZ, 2; dissipation = diss_all)
        n = state_length(mod_all)
        u_p = _mt4_blob_state(mod_all; phi0 = convert(T, 0.05), vp_amp = convert(T, 0.04))
        rng = MersenneTwister(T === Float64 ? 301 : 302)
        u_n = copy(u_p)
        u_n .+= convert(T, 0.01) .* T[convert(T, randn(rng)) for _ in 1:n]
        v_dir = T[convert(T, randn(rng)) for _ in 1:n]
        dt_j = convert(T, 0.08)

        for (res_fn!, jvp_fn!) in (
            (Magnetohydrodynamics._mt_rev_dg_residual!,
            Magnetohydrodynamics._mt_rev_dg_jvp!),
            (Magnetohydrodynamics._mt_diss_dg_residual!,
            Magnetohydrodynamics._mt_diss_dg_jvp!)
        )
            Jv = zeros(T, n)
            jvp_fn!(Jv, mod_all, u_p, u_n, v_dir, dt_j)
            u_dual = [ForwardDiff.Dual{_MT4DualTag}(u_n[i], v_dir[i]) for i in 1:n]
            F_dual = similar(u_dual)
            res_fn!(F_dual, mod_all, u_p, u_dual, dt_j)
            Jv_ad = T[ForwardDiff.partials(F_dual[i], 1) for i in 1:n]
            @test norm(Jv .- Jv_ad) <= 8 * eps(T) * max(norm(Jv_ad), one(T))
        end

        # 4b. Ideal limit time-reversibility: T ∘ Phi_rev(dt) ∘ T == Phi_rev(dt)^{-1}
        mod_id = MetriplecticMHDPotential(mR, mZ, 2)
        u0_id = _mt4_blob_state(mod_id; phi0 = convert(T, 0.05), vp_amp = convert(T, 0.04))
        dt_id = convert(T, 0.04)
        pc_id = MetriplecticMHDPreconditioner(mod_id)
        ls_id = GMRES(; maxiter = 100, restart = 50, flexible = true,
            preconditioner = pc_id, forcing = EisenstatWalkerChoice2())
        c_id = init_integrator(
            mod_id, MetriplecticStrangSplitting(), u0_id, dt_id;
            linsolve = ls_id, f_abstol = abstol)
        u_tr = copy(u0_id)
        r_fwd = integrate!(u_tr, c_id, 3; dt = dt_id)
        @test r_fwd.converged
        @test norm(u_tr .- u0_id) > convert(T, 1e-4)
        u_rev = time_reversal(mod_id, u_tr)
        reset!(c_id, u_rev)
        r_bwd = integrate!(u_rev, c_id, 3; dt = dt_id)
        @test r_bwd.converged
        u_back = time_reversal(mod_id, u_rev)
        rev_tol = T === Float64 ? 1e-11 : convert(T, 5e-4)
        @test norm(u_back .- u0_id) / norm(u0_id) < rev_tol
        # Must-fail control: omitting T does NOT return to u0
        u_noT = copy(u_tr)
        reset!(c_id, u_noT)
        r_noT = integrate!(u_noT, c_id, 3; dt = dt_id)
        @test r_noT.converged
        @test r_noT.steps == 3
        @test norm(u_noT .- u_tr) / norm(u_tr) > convert(T, 1e-4)
        @test norm(u_noT .- u0_id) / norm(u0_id) > convert(T, 1e-4)

        # 4c. Thermodynamic laws & T-equivariance of dissipative half-steps across dissipation types
        diss_cases = (
            JorekViscosity(convert(T, 0.04)),
            CompositeDissipation(
                JorekViscosity(convert(T, 0.03)),
                NewtonianViscosity(convert(T, 0.01), convert(T, 0.005)),
                OnsagerDiffusion(
                    convert(T, 0.02), convert(T, 0.01);
                    coupling = :type_a, cross_coupling = :diagonal)),
            CompositeDissipation(
                JorekViscosity(convert(T, 0.03)),
                NewtonianViscosity(convert(T, 0.01), convert(T, 0.005)),
                OnsagerDiffusion(
                    convert(T, 0.02), convert(T, 0.01);
                    coupling = :type_b, cross_coupling = :fickian))
        )
        for diss in diss_cases
            mod_d = MetriplecticMHDPotential(mR, mZ, 2; dissipation = diss)
            u0_d = _mt4_blob_state(mod_d; phi0 = convert(T, 0.05), vp_amp = convert(T, 0.04))
            inv0_d = invariants(mod_d, u0_d)
            dt_d = convert(T, 0.05)
            pc_d = MetriplecticMHDPreconditioner(mod_d)
            ls_d = GMRES(; maxiter = 100, restart = 50, flexible = true,
                preconditioner = pc_d, forcing = EisenstatWalkerChoice2())
            c_d = init_integrator(
                mod_d, MetriplecticStrangSplitting(), u0_d, dt_d;
                linsolve = ls_d, f_abstol = abstol)

            # Single Strang step: exact First Law, exact mass, Second Law dS > 0
            u_s = copy(u0_d)
            st_s = step!(u_s, c_d)
            @test st_s.code == GeometricSolvers.SUCCESS
            @test eltype(u_s) === T
            inv1_d = invariants(mod_d, u_s)
            H_tol = T === Float64 ? 1e-12 : convert(T, 5e-5)
            M_tol = T === Float64 ? 1e-13 : convert(T, 5e-5)
            @test abs(inv1_d.energy - inv0_d.energy) / abs(inv0_d.energy) < H_tol
            @test abs(inv1_d.mass - inv0_d.mass) / abs(inv0_d.mass) < M_tol
            @test inv1_d.entropy > inv0_d.entropy
            @test norm(u_s .- u0_d) > convert(T, 1e-4)

            # T-equivariance of dissipative half-step: T ∘ Phi_diss(dt/2) ∘ T == Phi_diss(dt/2)
            u_dh1 = similar(u0_d)
            st_dh1 = Magnetohydrodynamics._strang_diss_halfstep!(
                u_dh1, c_d, u0_d, dt_d * convert(T, 0.5))
            @test st_dh1.code == GeometricSolvers.SUCCESS
            Tu0_d = time_reversal(mod_d, u0_d)
            u_dh2 = similar(u0_d)
            st_dh2 = Magnetohydrodynamics._strang_diss_halfstep!(
                u_dh2, c_d, Tu0_d, dt_d * convert(T, 0.5))
            @test st_dh2.code == GeometricSolvers.SUCCESS
            Tu_dh2 = time_reversal(mod_d, u_dh2)
            eq_tol = T === Float64 ? 1e-11 : convert(T, 5e-4)
            @test norm(Tu_dh2 .- u_dh1) / max(norm(u_dh1), one(T)) < eq_tol
        end

        # 4d. 2nd-order temporal accuracy vs fine-dt DiscreteGradient() reference + Lie-Trotter control
        diss_conv = CompositeDissipation(
            JorekViscosity(convert(T, 0.04)),
            NewtonianViscosity(convert(T, 0.01), convert(T, 0.005)),
            OnsagerDiffusion(
                convert(T, 0.02), convert(T, 0.01);
                coupling = :type_a, cross_coupling = :fickian))
        mod_conv = MetriplecticMHDPotential(mR, mZ, 2; dissipation = diss_conv)
        u0_c = _mt4_blob_state(mod_conv; phi0 = convert(T, 0.06), vp_amp = convert(T, 0.04))
        T_end = convert(T, 0.08)
        pc_conv = MetriplecticMHDPreconditioner(mod_conv)
        ls_conv = GMRES(; maxiter = 100, restart = 50, flexible = true,
            preconditioner = pc_conv, forcing = EisenstatWalkerChoice2())
        tol_conv = T === Float64 ? 1e-13 : 5.0f-6

        # Fine reference via DiscreteGradient() (same semi-discrete ODE!)
        n_ref = 16
        dt_ref = T_end / convert(T, n_ref)
        c_ref = init_integrator(
            mod_conv, DiscreteGradient(), u0_c, dt_ref;
            linsolve = ls_conv, f_abstol = tol_conv)
        u_ref = copy(u0_c)
        r_ref = integrate!(u_ref, c_ref, n_ref; dt = dt_ref)
        @test r_ref.converged

        # Strang splitting convergence: nsteps = 1, 2, 4
        errs_strang = Float64[]
        for ns in (1, 2, 4)
            dt_s = T_end / convert(T, ns)
            c_s = init_integrator(
                mod_conv, MetriplecticStrangSplitting(), u0_c, dt_s;
                linsolve = ls_conv, f_abstol = tol_conv)
            u_s = copy(u0_c)
            r_s = integrate!(u_s, c_s, ns; dt = dt_s)
            @test r_s.converged
            push!(errs_strang, Float64(norm(u_s .- u_ref) / norm(u_ref)))
        end
        ord1 = log2(errs_strang[1] / errs_strang[2])
        ord2 = log2(errs_strang[2] / errs_strang[3])
        @test ord1 > 1.85
        @test ord2 > 1.85

        # Must-fail control: Lie-Trotter (Phi_diss(dt) ∘ Phi_rev(dt)) drops order from 2 to 1!
        errs_lt = Float64[]
        for ns in (1, 2, 4)
            dt_s = T_end / convert(T, ns)
            c_s = init_integrator(
                mod_conv, MetriplecticStrangSplitting(), u0_c, dt_s;
                linsolve = ls_conv, f_abstol = tol_conv)
            u_lt = copy(u0_c)
            u_tmp = similar(u0_c)
            for _ in 1:ns
                st1 = Magnetohydrodynamics._strang_rev_step!(u_tmp, c_s, u_lt, dt_s)
                @test st1.code == GeometricSolvers.SUCCESS
                st2 = Magnetohydrodynamics._strang_diss_halfstep!(u_lt, c_s, u_tmp, dt_s)
                @test st2.code == GeometricSolvers.SUCCESS
            end
            push!(errs_lt, Float64(norm(u_lt .- u_ref) / norm(u_ref)))
        end
        ord_lt = log2(errs_lt[2] / errs_lt[3])
        @test 0.85 < ord_lt < 1.25

        # Also test viscous_substep = true mode inside MetriplecticStrangSplitting against
        # independent fine-dt DiscreteGradient() reference and rayleigh_ritz = false forwarding
        mod_vj = MetriplecticMHDPotential(
            mR, mZ, 2; dissipation = JorekViscosity(convert(T, 0.04)))
        u0_vj = _mt4_blob_state(mod_vj; phi0 = convert(T, 0.06), vp_amp = convert(T, 0.04))
        inv0_vj = invariants(mod_vj, u0_vj)
        pc_vj = MetriplecticMHDPreconditioner(mod_vj)
        ls_vj = GMRES(; maxiter = 100, restart = 50, flexible = true,
            preconditioner = pc_vj, forcing = EisenstatWalkerChoice2())
        c_vj_ref = init_integrator(
            mod_vj, DiscreteGradient(),
            u0_vj, T_end / convert(T, 16); linsolve = ls_vj, f_abstol = tol_conv)
        u_vj_ref = copy(u0_vj)
        @test integrate!(u_vj_ref, c_vj_ref, 16; dt = T_end / convert(T, 16)).converged

        errs_vj = Float64[]
        for ns in (1, 2, 4)
            dt_s = T_end / convert(T, ns)
            c_vj = init_integrator(
                mod_vj, MetriplecticStrangSplitting(;
                    viscous_substep = true, cg_maxiter = 4, rayleigh_ritz = true),
                u0_vj, dt_s; linsolve = ls_vj, f_abstol = tol_conv)
            u_vj = copy(u0_vj)
            r_vj = integrate!(u_vj, c_vj, ns; dt = dt_s)
            @test r_vj.converged
            inv_vj = invariants(mod_vj, u_vj)
            @test abs(inv_vj.energy - inv0_vj.energy) / abs(inv0_vj.energy) <
                  (T === Float64 ? 1e-12 : convert(T, 5e-5))
            @test abs(inv_vj.mass - inv0_vj.mass) / abs(inv0_vj.mass) <
                  (T === Float64 ? 1e-13 : convert(T, 5e-5))
            @test inv_vj.entropy > inv0_vj.entropy
            push!(errs_vj, Float64(norm(u_vj .- u_vj_ref) / norm(u_vj_ref)))
        end
        @test log2(errs_vj[1] / errs_vj[2]) > 1.85
        @test errs_vj[2] < 0.03

        # Verify rayleigh_ritz = false is forwarded through MetriplecticStrangSplitting
        mR6, mZ6 = _mt4_meshes(T, 6, 6)
        mod_dm1 = MetriplecticMHDPotential(
            mR6, mZ6, 2; dissipation = JorekViscosity(convert(T, 0.08)))
        u0_dm1 = _mt4_blob_state(mod_dm1; phi0 = convert(T, 0.08), vp_amp = convert(T, 0.05))
        pc_dm1 = MetriplecticMHDPreconditioner(mod_dm1)
        ls_dm1 = GMRES(; maxiter = 100, restart = 50, flexible = true,
            preconditioner = pc_dm1, forcing = EisenstatWalkerChoice2())
        c_dm1_off = init_integrator(
            mod_dm1,
            MetriplecticStrangSplitting(;
                viscous_substep = true, cg_maxiter = 4, rayleigh_ritz = false),
            u0_dm1, convert(T, 20.0); linsolve = ls_dm1, f_abstol = tol_conv)
        u_dm1_off = similar(u0_dm1)
        st_dm1_off = Magnetohydrodynamics._strang_diss_halfstep!(
            u_dm1_off, c_dm1_off, u0_dm1, convert(T, 10.0))
        @test st_dm1_off.code == GeometricSolvers.SUCCESS
        inv_dm1_0 = invariants(mod_dm1, u0_dm1)
        inv_dm1_off = invariants(mod_dm1, u_dm1_off)
        @test abs(inv_dm1_off.energy - inv_dm1_0.energy) / abs(inv_dm1_0.energy) >
              convert(T, 1e-4)

        # Verify step! and integrate! honor dt != cache.dt
        c_dt_ov = init_integrator(
            mod_conv, MetriplecticStrangSplitting(), u0_c, convert(T, 0.04);
            linsolve = ls_conv, f_abstol = tol_conv)
        c_dt_ref = init_integrator(
            mod_conv, MetriplecticStrangSplitting(), u0_c, convert(T, 0.01);
            linsolve = ls_conv, f_abstol = tol_conv)
        u_dt_ov = copy(u0_c)
        u_dt_ref = copy(u0_c)
        u_dt_def = copy(u0_c)
        @test step!(u_dt_ov, c_dt_ov; dt = convert(T, 0.01)).code ==
              GeometricSolvers.SUCCESS
        @test step!(u_dt_ref, c_dt_ref).code == GeometricSolvers.SUCCESS
        reset!(c_dt_ov, u0_c)
        @test step!(u_dt_def, c_dt_ov).code == GeometricSolvers.SUCCESS
        @test norm(u_dt_ov .- u_dt_ref) <= 64 * eps(T) * max(norm(u_dt_ref), one(T))
        @test norm(u_dt_ov .- u_dt_def) > convert(T, 1e-4)

        # Verify init_integrator rejects dt = nextfloat(zero(T)) whose half-step underflows to 0
        @test_throws r"^ArgumentError: init_integrator: dt" init_integrator(
            mod_conv, MetriplecticStrangSplitting(), u0_c, nextfloat(zero(T)))

        # Verify predictor = LinearExtrapolation() reduces JVP calls vs PreviousState().
        # Use fixed linear forcing so the comparison isolates the initial-guess quality
        # without adaptive Eisenstat-Walker forcing-ratio feedback.
        ls_pred = GMRES(; maxiter = 100, restart = 50, flexible = true,
            preconditioner = pc_id, forcing = FixedForcing(convert(T, 1e-3)))
        c_p_prev = init_integrator(
            mod_id, MetriplecticStrangSplitting(), u0_id, convert(T, 0.05);
            linsolve = ls_pred, predictor = PreviousState(), f_abstol = tol_conv)
        c_p_lin = init_integrator(
            mod_id, MetriplecticStrangSplitting(), u0_id, convert(T, 0.05);
            linsolve = ls_pred, predictor = LinearExtrapolation(), f_abstol = tol_conv)
        u_p_prev = copy(u0_id)
        u_p_lin = copy(u0_id)
        r_p_prev = integrate!(u_p_prev, c_p_prev, 4)
        r_p_lin = integrate!(u_p_lin, c_p_lin, 4)
        @test r_p_prev.converged && r_p_lin.converged
        @test r_p_lin.total_jvp_calls < r_p_prev.total_jvp_calls
        @test r_p_lin.total_iterations < r_p_prev.total_iterations
        @test norm(u_p_lin .- u_p_prev) / norm(u_p_prev) <
              (T === Float64 ? 1e-11 : convert(T, 5e-4))

        # 4d-dir. wall_bc = :dirichlet JVP and 2nd-order convergence vs DiscreteGradient()
        mod_dir = MetriplecticMHDPotential(
            mR, mZ, 2; dissipation = diss_conv, wall_bc = :dirichlet)
        u0_dir = _mt4_blob_state(mod_dir; phi0 = convert(T, 0.05), vp_amp = convert(T, 0.03))
        u_dir_n = copy(u0_dir)
        u_dir_n .+= convert(T, 0.005) .* T[convert(T, randn(rng)) for _ in 1:n]
        for (res_fn!, jvp_fn!) in (
            (Magnetohydrodynamics._mt_rev_dg_residual!,
            Magnetohydrodynamics._mt_rev_dg_jvp!),
            (Magnetohydrodynamics._mt_diss_dg_residual!,
            Magnetohydrodynamics._mt_diss_dg_jvp!)
        )
            Jv_d = zeros(T, n)
            jvp_fn!(Jv_d, mod_dir, u0_dir, u_dir_n, v_dir, dt_j)
            u_dual_d = [ForwardDiff.Dual{_MT4DualTag}(u_dir_n[i], v_dir[i]) for i in 1:n]
            F_dual_d = similar(u_dual_d)
            res_fn!(F_dual_d, mod_dir, u0_dir, u_dual_d, dt_j)
            Jv_ad_d = T[ForwardDiff.partials(F_dual_d[i], 1) for i in 1:n]
            @test norm(Jv_d .- Jv_ad_d) <= 8 * eps(T) * max(norm(Jv_ad_d), one(T))
        end
        pc_dir = MetriplecticMHDPreconditioner(mod_dir)
        ls_dir = GMRES(; maxiter = 100, restart = 50, flexible = true,
            preconditioner = pc_dir, forcing = EisenstatWalkerChoice2())
        c_dir_ref = init_integrator(
            mod_dir, DiscreteGradient(), u0_dir, T_end / convert(T, 16);
            linsolve = ls_dir, f_abstol = tol_conv)
        u_dir_ref = copy(u0_dir)
        @test integrate!(u_dir_ref, c_dir_ref, 16; dt = T_end / convert(T, 16)).converged
        errs_dir = Float64[]
        for ns in (1, 2, 4)
            dt_s = T_end / convert(T, ns)
            c_ds = init_integrator(
                mod_dir, MetriplecticStrangSplitting(), u0_dir, dt_s;
                linsolve = ls_dir, f_abstol = tol_conv)
            u_ds = copy(u0_dir)
            r_ds = integrate!(u_ds, c_ds, ns; dt = dt_s)
            @test r_ds.converged
            push!(errs_dir, Float64(norm(u_ds .- u_dir_ref) / norm(u_dir_ref)))
        end
        @test log2(errs_dir[1] / errs_dir[2]) > 1.85
        @test log2(errs_dir[2] / errs_dir[3]) > 1.85

        # 4e. reset! bit-for-bit reproducibility, JVP accounting, LUFactorization, UMFPACKFactorization & failure leaves u unmutated
        c_rep = init_integrator(
            mod_conv, MetriplecticStrangSplitting(), u0_c, convert(T, 0.04);
            linsolve = ls_conv, f_abstol = tol_conv)
        u_a = copy(u0_c)
        r_a = integrate!(u_a, c_rep, 2)
        @test r_a.converged && r_a.steps == 2 && r_a.total_iterations > 0 &&
              r_a.total_jvp_calls > 0
        reset!(c_rep, u0_c)
        u_b = copy(u0_c)
        r_b = integrate!(u_b, c_rep, 2)
        @test r_b.converged && u_a == u_b

        # Verify total_jvp_calls sums both dissipative half-steps and the reversible step
        reset!(c_rep, u0_c)
        sp_rep = c_rep.params
        @test Magnetohydrodynamics._strang_diss_halfstep!(
            sp_rep.stage_buf, c_rep, u0_c, convert(T, 0.02)).code ==
              GeometricSolvers.SUCCESS
        jvp1 = Int(GeometricSolvers.jvp_calls(sp_rep.diss_solver))
        @test Magnetohydrodynamics._strang_rev_step!(
            sp_rep.mid_buf, c_rep, sp_rep.stage_buf, convert(T, 0.04)).code ==
              GeometricSolvers.SUCCESS
        jvp2 = Int(GeometricSolvers.jvp_calls(c_rep.solver))
        @test Magnetohydrodynamics._strang_diss_halfstep!(
            c_rep.next_buf, c_rep, sp_rep.mid_buf, convert(T, 0.02)).code ==
              GeometricSolvers.SUCCESS
        jvp3 = Int(GeometricSolvers.jvp_calls(sp_rep.diss_solver))
        reset!(c_rep, u0_c)
        u_jvp = copy(u0_c)
        r_jvp = integrate!(u_jvp, c_rep, 1)
        @test r_jvp.converged && r_jvp.total_jvp_calls == jvp1 + jvp2 + jvp3
        # Immediate NONFINITE input must report 0 JVP calls (not stale counts from previous step)
        u_nan_jvp = copy(u0_c)
        u_nan_jvp[1] = convert(T, NaN)
        r_nan_jvp = integrate!(u_nan_jvp, c_rep, 1)
        @test !r_nan_jvp.converged && r_nan_jvp.total_jvp_calls == 0

        # Direct solver agreement (LUFactorization in Float64 & Float32, UMFPACKFactorization in Float64)
        c_lu = init_integrator(
            mod_conv, MetriplecticStrangSplitting(), u0_c, convert(T, 0.04);
            linsolve = LUFactorization(), f_abstol = tol_conv)
        u_lu = copy(u0_c)
        st_lu = step!(u_lu, c_lu)
        @test st_lu.code == GeometricSolvers.SUCCESS
        u_gm = copy(u0_c)
        reset!(c_rep, u0_c)
        step!(u_gm, c_rep)
        @test norm(u_lu .- u_gm) / norm(u_gm) < (T === Float64 ? 1e-11 : convert(T, 5e-4))

        if T === Float64
            c_umf = init_integrator(
                mod_conv, MetriplecticStrangSplitting(), u0_c, convert(T, 0.04);
                linsolve = UMFPACKFactorization(), f_abstol = 1e-13)
            u_umf = copy(u0_c)
            st_umf = step!(u_umf, c_umf)
            @test st_umf.code == GeometricSolvers.SUCCESS
            @test norm(u_umf .- u_lu) / norm(u_lu) < 1e-11
        end

        # Non-convergent Newton (max_iterations = 1 at large dt) leaves u unmutated
        c_nc = init_integrator(
            mod_conv, MetriplecticStrangSplitting(), u0_c, convert(T, 2.0);
            linsolve = ls_conv, f_abstol = T === Float64 ? 1e-15 : 1.0f-7, max_iterations = 1)
        u_nc = copy(u0_c)
        st_nc = step!(u_nc, c_nc)
        @test st_nc.code != GeometricSolvers.SUCCESS
        @test u_nc == u0_c
        @test_throws r"^step!: .* failed" step!(
            u_nc, c_nc; throw_on_failure = true)
        @test u_nc == u0_c

        # Non-finite input state (NaN, +Inf, -Inf) returns NONFINITE immediately (0 iterations) without mutating u
        for bad_val in (convert(T, NaN), convert(T, Inf), -convert(T, Inf))
            u_nf = copy(u0_c)
            u_nf[1] = bad_val
            u_nf_snap = copy(u_nf)
            st_nf = step!(u_nf, c_rep)
            @test st_nf.code == GeometricSolvers.NONFINITE
            @test st_nf.iterations == 0
            @test u_nf[2:end] == u_nf_snap[2:end]
            @test (isnan(bad_val) ? isnan(u_nf[1]) : u_nf[1] == bad_val)
        end
        for bad_dt in (convert(T, NaN), convert(T, Inf), -convert(T, Inf))
            @test_throws r"^ArgumentError: .*dt must be" init_integrator(
                mod_conv, MetriplecticStrangSplitting(), u0_c, bad_dt;
                linsolve = ls_conv, f_abstol = tol_conv)
        end
        # Also on viscous_substep = true mode: returns NONFINITE rather than throwing
        c_vj_nf = init_integrator(
            mod_vj,
            MetriplecticStrangSplitting(;
                viscous_substep = true, cg_maxiter = 4, rayleigh_ritz = true),
            u0_vj, convert(T, 0.04); linsolve = ls_vj, f_abstol = tol_conv)
        for bad_val in (convert(T, NaN), convert(T, Inf), -convert(T, Inf))
            u_vj_nf = copy(u0_vj)
            u_vj_nf[1] = bad_val
            u_vj_snap = copy(u_vj_nf)
            st_vj_nf = step!(u_vj_nf, c_vj_nf)
            @test st_vj_nf.code == GeometricSolvers.NONFINITE
            @test st_vj_nf.iterations == 0
            @test u_vj_nf[2:end] == u_vj_snap[2:end]
        end
    end
end

# ---------------------------------------------------------------------------
# 4b. Extreme scales, subnormals, wide range, non-power-of-2, empty/1-elem/NaN/Inf
# ---------------------------------------------------------------------------

@testset "Extreme scales, subnormals, wide range, non-power-of-2, and edge guards (Float64 & Float32)" begin
    for T in (Float64, Float32)
        mR, mZ = _mt4_meshes(T, 4, 4)
        mod_v = MetriplecticMHDPotential(
            mR, mZ, 2; dissipation = JorekViscosity(convert(T, 0.08)))
        lay_v = layout(mod_v)
        gamma = convert(T, 5) / convert(T, 3)

        # --- viscous_substep!: subnormal phi0 scaling and Rayleigh-Ritz normalization ---
        u_unit_base = _mt4_blob_state(mod_v; phi0 = one(T))
        phi_unit_normed = field_view(u_unit_base, lay_v, :phi) ./
                          maximum(abs, field_view(u_unit_base, lay_v, :phi))
        phi_sub_list = T === Float64 ? (1e-310, nextfloat(zero(T))) :
                       (1.0f-40, nextfloat(zero(T)))
        for p_sub in phi_sub_list
            u_sub = copy(u_unit_base)
            field_view(u_sub, lay_v, :phi) .= p_sub .* phi_unit_normed
            u_sub1 = similar(u_sub)
            r_sub = viscous_substep!(
                u_sub1, mod_v, u_sub, convert(T, 0.05);
                cg_maxiter = 4, rayleigh_ritz = true)
            @test r_sub.converged
            @test r_sub.status == GeometricSolvers.SUCCESS
            @test r_sub.cg_iterations == 4
            @test r_sub.rayleigh_ritz_dim == 2
            @test all(isfinite, u_sub1)
            @test norm(field_view(u_sub1, lay_v, :phi)) > zero(T)
        end

        # Low-density m = 1e-4 at phi0 = nextfloat(zero(T)) vs exact power-of-2 rescaled unit copy
        u_low = copy(u_unit_base)
        field_view(u_low, lay_v, :m) .= convert(T, 1e-4)
        field_view(u_low, lay_v, :stilde) .= convert(T, 1e-4) * convert(T, 20.0)
        field_view(u_low, lay_v, :phi) .= nextfloat(zero(T)) .* phi_unit_normed
        u_low_unit = copy(u_low)
        k_up = -exponent(norm(field_view(u_low, lay_v, :phi)))
        field_view(u_low_unit, lay_v, :phi) .= ldexp.(field_view(u_low, lay_v, :phi), k_up)
        u_low1 = similar(u_low)
        u_low_unit1 = similar(u_low_unit)
        r_low = viscous_substep!(
            u_low1, mod_v, u_low, convert(T, 0.05);
            cg_maxiter = 4, rayleigh_ritz = true)
        r_low_u = viscous_substep!(
            u_low_unit1, mod_v, u_low_unit, convert(T, 0.05);
            cg_maxiter = 4, rayleigh_ritz = true)
        @test r_low.converged && r_low_u.converged
        @test r_low.cg_iterations == 4 && r_low.rayleigh_ritz_dim == 2
        @test norm(field_view(u_low1, lay_v, :phi)) > zero(T)
        @test abs(r_low.cg_residual_norm - r_low_u.cg_residual_norm) <= 64 * eps(T)

        # Subnormal m and eta in CG normalization and Rayleigh-Ritz Gram scaling (inv(rn0) == Inf)
        sub_me = T === Float64 ? 1e-312 : 1.0f-43
        mod_sub = MetriplecticMHDPotential(
            mR, mZ, 2; dissipation = JorekViscosity(sub_me))
        u_sme = _mt4_blob_state(mod_sub; phi0 = one(T))
        field_view(u_sme, layout(mod_sub), :m) .= sub_me
        # Set stilde so T0 ~ 1 at subnormal m
        s_target = -log(sub_me)
        field_view(u_sme, layout(mod_sub), :stilde) .= sub_me * s_target
        u_sme1 = similar(u_sme)
        r_sme = viscous_substep!(
            u_sme1, mod_sub, u_sme, convert(T, 0.05);
            cg_maxiter = 4, rayleigh_ritz = true)
        @test r_sme.converged && all(isfinite, u_sme1)
        @test r_sme.cg_iterations == 4 && r_sme.rayleigh_ritz_dim == 2
        @test norm(field_view(u_sme1, layout(mod_sub), :phi)) > zero(T)

        # Near-floatmax Rayleigh-Ritz a12 = half * dot(q1, w2) + half * dot(q2, w1) (dot1 + dot2 == Inf)
        mod_rr_hi = MetriplecticMHDPotential(mR, mZ, 2; dissipation = JorekViscosity(zero(T)))
        u_rr_hi = _mt4_blob_state(mod_rr_hi; phi0 = one(T))
        lay_rr = layout(mod_rr_hi)
        w_rr = mod_rr_hi.work
        fs_rr = mod_rr_hi.space.dynamical.m
        mul!(w_rr.tmp_qR_f, fs_rr.X0T, field_view(u_rr_hi, lay_rr, :m))
        mul!(w_rr.m_q, w_rr.tmp_qR_f, fs_rr.Y0)
        @. w_rr.coeff_q = w_rr.m_q * mod_rr_hi.RW_u
        sz_rr = size(field_view(u_rr_hi, lay_rr, :phi))
        n_rr = prod(sz_rr)
        A_rr = zeros(Float64, n_rr, n_rr)
        e_rr = zeros(T, sz_rr)
        o_rr = zeros(T, sz_rr)
        for j_rr in 1:n_rr
            fill!(e_rr, zero(T))
            e_rr[j_rr] = one(T)
            Magnetohydrodynamics._viscous_apply_lhs!(o_rr, mod_rr_hi, e_rr, one(T))
            A_rr[:, j_rr] .= Float64.(vec(o_rr))
        end
        F_rr = eigen(Symmetric(A_rr))
        q1_rr = reshape(
            convert.(T, (F_rr.vectors[:, end] .+ F_rr.vectors[:, 1]) ./ sqrt(2.0)), sz_rr)
        q2_rr = reshape(
            convert.(T, (F_rr.vectors[:, end] .- F_rr.vectors[:, 1]) ./ sqrt(2.0)), sz_rr)
        scale_rr = (convert(T, 0.65) * floatmax(T)) /
                   (convert(T, 0.5) * convert(T, F_rr.values[end]))
        @. w_rr.coeff_q *= scale_rr
        w1_rr = similar(q1_rr)
        w2_rr = similar(q2_rr)
        Magnetohydrodynamics._viscous_apply_lhs!(w1_rr, mod_rr_hi, q1_rr, one(T))
        Magnetohydrodynamics._viscous_apply_lhs!(w2_rr, mod_rr_hi, q2_rr, one(T))
        d1_rr = convert(T, dot(q1_rr, w2_rr))
        d2_rr = convert(T, dot(q2_rr, w1_rr))
        @test isinf(d1_rr + d2_rr)
        @test isfinite(convert(T, 0.5) * d1_rr + convert(T, 0.5) * d2_rr)
        phi_rr_hi = similar(q1_rr)
        rr_dim_hi = Magnetohydrodynamics._viscous_rayleigh_ritz_project!(
            phi_rr_hi, mod_rr_hi, q1_rr, q2_rr, copy(w1_rr), one(T))
        @test rr_dim_hi == 2 && all(isfinite, phi_rr_hi)

        # Subnormal 2x2 Gram matrix in _viscous_rayleigh_ritz_project! requires k_g rescaling
        fill!(w_rr.coeff_q, zero(T))
        w_rr.coeff_q[1:4, 1:4] .= convert(T, 2) * nextfloat(zero(T))
        phi0_rr = copy(field_view(u_unit_base, lay_v, :phi))
        phi_t_rr = copy(phi0_rr)
        phi_t_rr[1, 2] += convert(T, 0.02) * norm(phi0_rr)
        b_rr_sub = similar(phi0_rr)
        Magnetohydrodynamics._viscous_apply_lhs!(
            b_rr_sub, mod_rr_hi, phi_t_rr, convert(T, 0.05))
        phi_rr_sub = similar(phi0_rr)
        rr_dim_sub = Magnetohydrodynamics._viscous_rayleigh_ritz_project!(
            phi_rr_sub, mod_rr_hi, phi0_rr, phi_t_rr, b_rr_sub, convert(T, 0.05))
        @test rr_dim_sub == 2 && all(isfinite, phi_rr_sub)
        q1_sub = phi0_rr ./ norm(phi0_rr)
        q2_sub = phi_t_rr .- dot(q1_sub, phi_t_rr) .* q1_sub
        q2_sub ./= norm(q2_sub)
        w1_sub = similar(q1_sub)
        w2_sub = similar(q2_sub)
        Magnetohydrodynamics._viscous_apply_lhs!(w1_sub, mod_rr_hi, q1_sub, convert(T, 0.05))
        Magnetohydrodynamics._viscous_apply_lhs!(w2_sub, mod_rr_hi, q2_sub, convert(T, 0.05))
        a11_bf = BigFloat(dot(q1_sub, w1_sub))
        a12_bf = BigFloat(convert(T, 0.5) * dot(q1_sub, w2_sub) +
                          convert(T, 0.5) * dot(q2_sub, w1_sub))
        a22_bf = BigFloat(dot(q2_sub, w2_sub))
        b1_bf = BigFloat(dot(q1_sub, b_rr_sub))
        b2_bf = BigFloat(dot(q2_sub, b_rr_sub))
        det_bf = a11_bf * a22_bf - a12_bf * a12_bf
        c1_bf = Float64((a22_bf * b1_bf - a12_bf * b2_bf) / det_bf)
        c2_bf = Float64((a11_bf * b2_bf - a12_bf * b1_bf) / det_bf)
        phi_rr_ex = convert.(T, c1_bf .* q1_sub .+ c2_bf .* q2_sub)
        @test norm(phi_rr_sub .- phi_rr_ex) / norm(phi_rr_ex) <
              (T === Float64 ? 1e-12 : convert(T, 1e-5))

        # Extreme viscous heating (uniform and non-uniform T0 profiles)
        p_ext = T === Float64 ? 1e140 : 1.0f16
        u_ext = _mt4_blob_state(mod_v; phi0 = p_ext)
        u_ext1 = similar(u_ext)
        r_ext = viscous_substep!(
            u_ext1, mod_v, u_ext, convert(T, 0.05);
            cg_maxiter = 4, rayleigh_ritz = true)
        @test r_ext.converged && r_ext.status == GeometricSolvers.SUCCESS
        @test all(isfinite, u_ext1)
        H_ext0 = invariants(mod_v, u_ext).energy
        H_ext1 = invariants(mod_v, u_ext1).energy
        @test abs(H_ext1 - H_ext0) / abs(H_ext0) < (T === Float64 ? 1e-13 : 2.0f-5)

        u_grad = _mt4_blob_state(mod_v; phi0 = T === Float64 ? 1e145 : 1.0f16)
        st_g = field_view(u_grad, lay_v, :stilde)
        m_g = field_view(u_grad, lay_v, :m)
        s_hi_g = T === Float64 ? 150.0 : 65.0f0
        for j in axes(st_g, 2), i in axes(st_g, 1)

            st_g[i, j] = m_g[i, j] * (i <= div(size(st_g, 1), 2) ? zero(T) : s_hi_g)
        end
        u_grad1 = similar(u_grad)
        r_grad = viscous_substep!(
            u_grad1, mod_v, u_grad, convert(T, 0.05);
            cg_maxiter = 4, rayleigh_ritz = true)
        @test r_grad.converged && r_grad.status == GeometricSolvers.SUCCESS
        @test all(isfinite, u_grad1)
        H_g0 = invariants(mod_v, u_grad).energy
        H_g1 = invariants(mod_v, u_grad1).energy
        @test abs(H_g1 - H_g0) / abs(H_g0) < (T === Float64 ? 1e-13 : 2.0f-5)

        if T === Float32
            # Float32 low-m, extreme-T0 heating (m = 1f-8, T0 ~ 1.7f31) and log-T0 fallback (m = 1f-39, s = 135f0)
            u_f32_hi = _mt4_blob_state(mod_v; phi0 = 1.0f0)
            field_view(u_f32_hi, lay_v, :m) .= 1.0f-8
            field_view(u_f32_hi, lay_v, :stilde) .= 1.0f-8 * 130.5f0
            u_f32_hi1 = similar(u_f32_hi)
            r_f32_hi = viscous_substep!(
                u_f32_hi1, mod_v, u_f32_hi, 0.05f0;
                cg_maxiter = 4, rayleigh_ritz = true)
            @test r_f32_hi.converged && all(isfinite, u_f32_hi1)
            H_f0 = invariants(mod_v, u_f32_hi).energy
            H_f1 = invariants(mod_v, u_f32_hi1).energy
            @test abs(H_f1 - H_f0) / abs(H_f0) < 2.0f-5

            u_logT0 = _mt4_blob_state(mod_v; phi0 = 1.0f0)
            field_view(u_logT0, lay_v, :m) .= 1.0f-39
            field_view(u_logT0, lay_v, :stilde) .= 1.0f-39 * 135.0f0
            u_logT0_1 = similar(u_logT0)
            r_logT0 = viscous_substep!(
                u_logT0_1, mod_v, u_logT0, 0.05f0;
                cg_maxiter = 4, rayleigh_ritz = true)
            @test r_logT0.converged && all(isfinite, u_logT0_1)
        end

        # Negative B-spline control coefficient with m_q > 0 everywhere, wide T0, and huge T0 + tiny phi0
        mR6, mZ6 = _mt4_meshes(T, 6, 6)
        mod_v6 = MetriplecticMHDPotential(
            mR6, mZ6, 2; dissipation = JorekViscosity(convert(T, 0.08)))
        lay_v6 = layout(mod_v6)
        u_v6_base = _mt4_blob_state(mod_v6; phi0 = one(T))

        u_nc = copy(u_v6_base)
        m_nc = field_view(u_nc, lay_v6, :m)
        m_nc .= one(T)
        m_nc[1, 1] = convert(T, -0.05)
        fill!(field_view(u_nc, lay_v6, :stilde), zero(T))
        ps_nc = T === Float32 ? 1.0f16 : 1.0e140
        field_view(u_nc, lay_v6, :phi) .*= ps_nc
        field_view(u_nc, lay_v6, :varpi) .*= ps_nc
        u_nc1 = similar(u_nc)
        r_nc = viscous_substep!(
            u_nc1, mod_v6, u_nc, convert(T, 0.05); cg_maxiter = 4, rayleigh_ritz = true)
        @test r_nc.converged && r_nc.status == GeometricSolvers.SUCCESS
        @test all(isfinite, u_nc1)
        inv_nc0 = invariants(mod_v6, u_nc)
        inv_nc1 = invariants(mod_v6, u_nc1)
        @test abs(inv_nc1.energy - inv_nc0.energy) / abs(inv_nc0.energy) <
              (T === Float64 ? 1e-13 : 2.0f-5)
        @test inv_nc1.kinetic_energy < inv_nc0.kinetic_energy
        @test inv_nc1.entropy > inv_nc0.entropy

        u_wideT = copy(u_v6_base)
        m_wT = field_view(u_wideT, lay_v6, :m)
        st_wT = field_view(u_wideT, lay_v6, :stilde)
        s_lo_w, s_hi_w = T === Float32 ? (-70.0f0, 105.0f0) : (-500.0, 550.0)
        for j in axes(st_wT, 2), i in axes(st_wT, 1)

            st_wT[i, j] = m_wT[i, j] * (i <= div(size(st_wT, 1), 2) ? s_lo_w : s_hi_w)
        end
        u_wideT1 = similar(u_wideT)
        r_wideT = viscous_substep!(
            u_wideT1, mod_v6, u_wideT, convert(T, 0.05); cg_maxiter = 4, rayleigh_ritz = true)
        @test r_wideT.converged && r_wideT.status == GeometricSolvers.SUCCESS
        @test all(isfinite, u_wideT1)
        inv_w0 = invariants(mod_v6, u_wideT)
        inv_w1 = invariants(mod_v6, u_wideT1)
        @test abs(inv_w1.energy - inv_w0.energy) / abs(inv_w0.energy) <
              (T === Float64 ? 1e-13 : 2.0f-5)
        @test inv_w1.entropy > inv_w0.entropy

        # Deterministic ULP-perturbation robustness across BLAS/FMA rounding shifts (including trial 36)
        rng_wT = MersenneTwister(42)
        for trial_wT in 1:40
            u_wTp = copy(u_wideT)
            for k_wT in eachindex(u_wTp)
                sh_wT = rand(rng_wT, -4:4)
                if sh_wT != 0 && !iszero(u_wTp[k_wT])
                    u_wTp[k_wT] = nextfloat(u_wTp[k_wT], sh_wT)
                end
            end
            if trial_wT in (1, 3, 6, 12, 24, 36, 40)
                u_wTp1 = similar(u_wTp)
                r_wTp = viscous_substep!(
                    u_wTp1, mod_v6, u_wTp, convert(T, 0.05);
                    cg_maxiter = 4, rayleigh_ritz = true)
                @test r_wTp.converged && r_wTp.status == GeometricSolvers.SUCCESS
                inv_p0 = invariants(mod_v6, u_wTp)
                inv_p1 = invariants(mod_v6, u_wTp1)
                @test abs(inv_p1.energy - inv_p0.energy) / abs(inv_p0.energy) <
                      (T === Float64 ? 1e-13 : 2.0f-5)
                @test inv_p1.entropy > inv_p0.entropy
            end
        end

        # Simultaneous hot+cold nonlinear viscous heating requires iterative refinement (max_ir > 1)
        u_dualh = copy(u_v6_base)
        m_dh = field_view(u_dualh, lay_v6, :m)
        st_dh = field_view(u_dualh, lay_v6, :stilde)
        gm1_dh = mod_v6.gamma - one(T)
        pexp_dh, elo_dh, ehi_dh = T === Float64 ? (100, -200, 200) : (20, -40, 40)
        field_view(u_dualh, lay_v6, :phi) .*= ldexp(one(T), pexp_dh)
        field_view(u_dualh, lay_v6, :varpi) .*= ldexp(one(T), pexp_dh)
        for j in axes(st_dh, 2), i in axes(st_dh, 1)

            Ti_dh = i <= div(size(st_dh, 1), 2) ? ldexp(one(T), elo_dh) :
                    ldexp(one(T), ehi_dh)
            st_dh[i, j] = m_dh[i, j] * log(Ti_dh) / gm1_dh
        end
        u_dualh1 = similar(u_dualh)
        r_dualh = viscous_substep!(
            u_dualh1, mod_v6, u_dualh, convert(T, 0.05); cg_maxiter = 4, rayleigh_ritz = true)
        @test r_dualh.converged && r_dualh.status == GeometricSolvers.SUCCESS
        inv_dh0 = invariants(mod_v6, u_dualh)
        inv_dh1 = invariants(mod_v6, u_dualh1)
        @test abs(inv_dh1.energy - inv_dh0.energy) / abs(inv_dh0.energy) <
              (T === Float64 ? 1e-13 : 2.0f-5)
        @test inv_dh1.entropy > inv_dh0.entropy

        # Moderate-contrast T0 (between 1/eps and half-exponent-range) exercises do_ir without full-span T0
        u_modT = copy(u_v6_base)
        m_mT = field_view(u_modT, lay_v6, :m)
        st_mT = field_view(u_modT, lay_v6, :stilde)
        s_lo_m, s_hi_m = T === Float32 ? (-30.0f0, 30.0f0) : (-200.0, 200.0)
        for j in axes(st_mT, 2), i in axes(st_mT, 1)

            st_mT[i, j] = m_mT[i, j] * (i <= div(size(st_mT, 1), 2) ? s_lo_m : s_hi_m)
        end
        u_modT1 = similar(u_modT)
        r_modT = viscous_substep!(
            u_modT1, mod_v6, u_modT, convert(T, 0.05); cg_maxiter = 4, rayleigh_ritz = true)
        @test r_modT.converged && r_modT.status == GeometricSolvers.SUCCESS
        inv_m0 = invariants(mod_v6, u_modT)
        inv_m1 = invariants(mod_v6, u_modT1)
        @test abs(inv_m1.energy - inv_m0.energy) / abs(inv_m0.energy) <
              (T === Float64 ? 1e-13 : 2.0f-5)
        @test inv_m1.entropy > inv_m0.entropy

        u_hugeT = copy(u_v6_base)
        s_huge = T === Float32 ? 115.0f0 : 1000.0
        field_view(u_hugeT, lay_v6, :stilde) .= field_view(u_hugeT, lay_v6, :m) .* s_huge
        ps_tiny = T === Float32 ? 1.0f-20 : 1.0e-150
        field_view(u_hugeT, lay_v6, :phi) .*= ps_tiny
        field_view(u_hugeT, lay_v6, :varpi) .*= ps_tiny
        u_hugeT1 = similar(u_hugeT)
        r_hugeT = viscous_substep!(
            u_hugeT1, mod_v6, u_hugeT, convert(T, 0.05); cg_maxiter = 4, rayleigh_ritz = true)
        @test r_hugeT.converged && r_hugeT.status == GeometricSolvers.SUCCESS
        @test r_hugeT.heat_iterations == 0 && all(isfinite, u_hugeT1)
        @test field_view(u_hugeT1, lay_v6, :stilde) == field_view(u_hugeT, lay_v6, :stilde)

        # Wide T0 (> 1074-bit span) with tiny heating requires midpoint k_bar centering,
        # and a localized high-amplitude phi spike exercises the log_phys_max headroom cap.
        if T === Float64
            u_midk = copy(u_v6_base)
            m_mk = field_view(u_midk, lay_v6, :m)
            st_mk = field_view(u_midk, lay_v6, :stilde)
            m_mk .= one(T)
            gm1_mk = mod_v6.gamma - one(T)
            for j in axes(m_mk, 2), i in axes(m_mk, 1)

                Ti_mk = i <= div(size(m_mk, 1), 2) ? ldexp(one(T), -550) :
                        ldexp(one(T), 560)
                st_mk[i, j] = m_mk[i, j] * log(Ti_mk) / gm1_mk
            end
            field_view(u_midk, lay_v6, :phi) .*= ldexp(one(T), -300)
            field_view(u_midk, lay_v6, :varpi) .*= ldexp(one(T), -300)
            u_midk1 = similar(u_midk)
            r_midk = viscous_substep!(
                u_midk1, mod_v6, u_midk, convert(T, 0.05);
                cg_maxiter = 4, rayleigh_ritz = true)
            @test r_midk.converged && r_midk.status == GeometricSolvers.SUCCESS
            @test all(isfinite, u_midk1)

            u_sp = copy(u_v6_base)
            pv_sp = field_view(u_sp, lay_v6, :phi)
            pv_sp .= convert(T, 1e-10)
            pv_sp[1, 1] = convert(T, 1e100)
            field_view(u_sp, lay_v6, :m) .= one(T)
            fill!(field_view(u_sp, lay_v6, :stilde), zero(T))
            u_sp1 = similar(u_sp)
            r_sp = viscous_substep!(
                u_sp1, mod_v6, u_sp, convert(T, 0.05);
                cg_maxiter = 4, rayleigh_ritz = true)
            @test r_sp.converged && r_sp.status == GeometricSolvers.SUCCESS
            @test r_sp.heat_iterations <= 50 && all(isfinite, u_sp1)
        end

        # Non-power-of-2 3.7 * 1e+-8 on viscous_substep!
        for s_np2 in (convert(T, 3.7e8), convert(T, 3.7e-8))
            u_np2 = _mt4_blob_state(mod_v; phi0 = s_np2)
            u_np2_1 = similar(u_np2)
            r_np2 = viscous_substep!(
                u_np2_1, mod_v, u_np2, convert(T, 0.05);
                cg_maxiter = 4, rayleigh_ritz = true)
            @test r_np2.converged && all(isfinite, u_np2_1)
            H_n0 = invariants(mod_v, u_np2).energy
            H_n1 = invariants(mod_v, u_np2_1).energy
            @test abs(H_n1 - H_n0) / abs(H_n0) < (T === Float64 ? 1e-13 : 2.0f-5)
        end

        # Physical overflow returns NONFINITE cleanly without mutating sentinel u_next
        p_ovf = T === Float64 ? 1e160 : 1.0f20
        u_ovf = _mt4_blob_state(mod_v; phi0 = p_ovf)
        sentinel_v = fill(convert(T, -7.25), length(u_ovf))
        u_ovf_out = copy(sentinel_v)
        r_ovf = viscous_substep!(
            u_ovf_out, mod_v, u_ovf, convert(T, 0.05);
            cg_maxiter = 4, rayleigh_ritz = true)
        @test !r_ovf.converged
        @test r_ovf.status == GeometricSolvers.NONFINITE
        @test u_ovf_out == sentinel_v

        # +-Inf in u_prev throws ArgumentError and leaves sentinel u_next unmutated
        for inf_val in (convert(T, Inf), -convert(T, Inf))
            u_inf = copy(u_unit_base)
            u_inf[1] = inf_val
            u_inf_out = copy(sentinel_v)
            @test_throws r"^ArgumentError: viscous_substep!: u_prev contains non-finite" viscous_substep!(
                u_inf_out, mod_v, u_inf, convert(T, 0.05))
            @test u_inf_out == sentinel_v
        end

        # --- logmean_heat_step!: extreme log bounds, wide range, non-power-of-2, edge guards ---
        L4 = _mt4_chain_laplacian(T, 4)
        m4 = ones(T, 4)
        ws_lm4 = LogMeanHeatWorkspace(4, T)
        Tv_hit = T === Float64 ?
                 T[floatmax(Float64), floatmax(Float64) / 2, floatmax(Float64) / 4,
            ldexp(1.0, -1017)] :
                 T[floatmax(Float32), floatmax(Float32) / 2, floatmax(Float32) / 4,
            ldexp(1.0f0, -103)]
        T_lm_cases = (
            (5 * floatmin(T)) .* T[1, 2, 1, 1],
            floatmin(T) .* T[1, 2, 1, 1],
            nextfloat(zero(T)) .* T[1, 2, 1, 1],
            T[nextfloat(zero(T)), one(T), one(T), one(T)],
            T[nextfloat(zero(T)), floatmax(T) / convert(T, 4),
                floatmax(T) / convert(T, 4), one(T)],
            (floatmax(T) / convert(T, 4)) .* T[1, 2, 1, 1],
            Tv_hit,
            T === Float64 ? T[1e-100, 1e200, 1e200, 1.0] : T[1.0f-5, 1.0f20, 1.0f20, 1.0f0]
        )
        for T_case in T_lm_cases
            T_out = similar(T_case)
            r_lm = logmean_heat_step!(
                T_out, T_case, m4, L4, one(T); kappa = one(T), workspace = ws_lm4)
            @test r_lm.converged && r_lm.status == GeometricSolvers.SUCCESS
            @test all(isfinite, T_out) && all(T_out .> zero(T))
            # Check energy conservation in power-of-2 shifted units so sum never overflows floatmax(T)
            if maximum(T_case) < floatmin(T)
                # Pure 1-bit subnormals quantize in steps of nextfloat(zero(T))
                @test abs(sum(T_out) - sum(T_case)) <= length(T_case) * nextfloat(zero(T))
            else
                k_c = exponent(maximum(T_case))
                U_c0 = sum(ldexp.(T_case, -k_c))
                U_c1 = sum(ldexp.(T_out, -k_c))
                @test abs(U_c1 - U_c0) / U_c0 < (T === Float64 ? 1e-11 : convert(T, 1e-3))
            end
        end

        # Large cooling step in logmean_heat_step! (uniform and stiff non-uniform Laplacian)
        if T === Float64
            T_cool = [1e10, 1e-2, 1e-2, 1e-2]
            m_cool = [1e-2, 1.0, 1.0, 1.0]
            T_cool_out = similar(T_cool)
            r_cool = logmean_heat_step!(
                T_cool_out, T_cool, m_cool, L4, 1.0; kappa = 1.0, workspace = ws_lm4)
            @test r_cool.converged && all(isfinite, T_cool_out) && all(T_cool_out .> 0.0)
            @test abs(dot(m_cool, T_cool_out) - dot(m_cool, T_cool)) / dot(m_cool, T_cool) <
                  1e-12

            w_cool = 1e12
            L_cool3 = [1.0 -1.0 0.0; -1.0 (1.0 + w_cool) -w_cool; 0.0 -w_cool w_cool]
            T_cool3 = [1.0, 1e-30, 1e30]
            m_cool3 = ones(Float64, 3)
            T_cool3_out = similar(T_cool3)
            r_cool3 = logmean_heat_step!(T_cool3_out, T_cool3, m_cool3, L_cool3, 100.0;
                kappa = 1.0)
            @test r_cool3.converged && r_cool3.status == GeometricSolvers.SUCCESS
            @test all(isfinite, T_cool3_out) && all(T_cool3_out .> 0.0)
            @test abs(sum(T_cool3_out) - sum(T_cool3)) / sum(T_cool3) < 1e-4
        end

        # Physical Ti_phys overflow guard inside _eval_logmean_heat_residual!
        let
            ws_lm2 = LogMeanHeatWorkspace{T}(2)
            k_T_ov = 100
            lmin_ov = log(nextfloat(zero(T)))
            lmax_ov = log(floatmax(T))
            ln2_ov = log(convert(T, 2))
            lpad_ov = convert(T, 64) * eps(T) * abs(lmin_ov)
            lsc_ov = convert(T, k_T_ov) * ln2_ov
            ws_lm2.xi .= T[lmax_ov - lsc_ov + convert(T, 0.5) * lpad_ov, zero(T)]
            ws_lm2.c .= one(T)
            ws_lm2.alpha_L_row .= one(T)
            ws_lm2.k_L_row .= 0
            ws_lm2.comp_nodes .= [1, 2]
            Tp_ov = T[ldexp(one(T), k_T_ov), ldexp(one(T), k_T_ov)]
            L2_ov = T[1 -1; -1 1]
            rn_ov = Magnetohydrodynamics._eval_logmean_heat_residual!(
                ws_lm2.res, ws_lm2.T_cur, ws_lm2.T_bar, ws_lm2.dTbar_dxi,
                ws_lm2.xi, Tp_ov, ws_lm2.c, L2_ov, ws_lm2.alpha_L_row, k_T_ov,
                ws_lm2.k_L_row, ws_lm2.comp_nodes, 0, 2,
                max(lmin_ov, lmin_ov - lsc_ov) - lpad_ov,
                min(lmax_ov, lmax_ov - lsc_ov) + lpad_ov; need_deriv = false)
            @test !isfinite(rn_ov)
        end

        # Non-power-of-2 3.7 * 1e+-8 on logmean_heat_step!
        for s_np2 in (convert(T, 3.7e8), convert(T, 3.7e-8))
            T_np = s_np2 .* T[1, 4, 2, 1.5]
            m_np = s_np2 .* T[1.1, 0.9, 1.2, 0.8]
            T_np_out = similar(T_np)
            r_np = logmean_heat_step!(
                T_np_out, T_np, m_np, L4, one(T); kappa = s_np2, workspace = ws_lm4)
            @test r_np.converged && all(isfinite, T_np_out) && all(T_np_out .> zero(T))
            @test abs(dot(m_np, T_np_out) - dot(m_np, T_np)) / dot(m_np, T_np) <
                  (T === Float64 ? 1e-12 : convert(T, 5e-4))
        end

        # Empty (ArgumentError), 1-element (0 iters, exact preservation), and NaN/+-Inf guards
        @test_throws r"^ArgumentError: logmean_heat_step!: .*non-empty" logmean_heat_step!(
            zeros(T, 0), zeros(T, 0), zeros(T, 0), zeros(T, 0, 0), one(T))
        T1_in = T[2.5]
        T1_out = T[-1.0]
        r_lm1 = logmean_heat_step!(T1_out, T1_in, T[1.3], zeros(T, 1, 1), one(T))
        @test r_lm1.converged && r_lm1.iterations == 0 && T1_out == T1_in
        for bad_v in (convert(T, NaN), convert(T, Inf), -convert(T, Inf))
            L_bad = copy(L4)
            L_bad[1, 1] = bad_v
            m_bad = copy(m4)
            m_bad[1] = bad_v
            T_bad = T[1, 2, 1, 1]
            T_bad[1] = bad_v
            @test_throws r"^ArgumentError: logmean_heat_step!: L" logmean_heat_step!(
                similar(m4), T[1, 2, 1, 1], m4, L_bad, one(T))
            @test_throws r"^ArgumentError: logmean_heat_step!: m must be" logmean_heat_step!(
                similar(m4), T[1, 2, 1, 1], m_bad, L4, one(T))
            @test_throws r"^ArgumentError: logmean_heat_step!: T_prev must be" logmean_heat_step!(
                similar(m4), T_bad, m4, L4, one(T))
            @test_throws r"^ArgumentError: logmean_heat_step!: dt must be" logmean_heat_step!(
                similar(m4), T[1, 2, 1, 1], m4, L4, bad_v)
        end

        # Multi-halving backtracking in logmean_heat_step! (preserves T_cur across rejected trials)
        let
            L3 = T[1.0 -1.0 0.0; -1.0 51.0 -50.0; 0.0 -50.0 50.0]
            Tp3 = T[6000.0, 0.02, 750.0]
            m3 = T[76.0, 4.0, 0.25]
            dt3 = convert(T, 2500.0)
            c3 = m3 ./ (gamma - one(T))
            ws_lm3 = LogMeanHeatWorkspace(3, T)
            T_bt = similar(Tp3)
            res_bt = logmean_heat_step!(
                T_bt, Tp3, m3, L3, dt3; gamma = gamma, kappa = one(T), workspace = ws_lm3)
            @test res_bt.converged === true
            @test res_bt.status == GeometricSolvers.SUCCESS
            @test eltype(T_bt) === T
            @test all(isfinite, T_bt)
            @test minimum(T_bt) > zero(T)
            @test T_bt != Tp3
            U_bt0 = dot(c3, Tp3)
            U_bt1 = dot(c3, T_bt)
            U_bt_tol = T === Float64 ? 1e-12 : convert(T, 5e-4)
            @test abs(U_bt1 - U_bt0) / U_bt0 < U_bt_tol
            dS_bt = sum(c3 .* log.(T_bt ./ Tp3))
            @test dS_bt >= zero(T)
            T_bar_bt = logmean.(Tp3, T_bt)
            T_min_bt = minimum(Tp3)
            T_max_bt = maximum(Tp3)
            bd_bt_tol = T === Float64 ? 1e-12 : convert(T, 1e-4)
            @test minimum(T_bar_bt) >= T_min_bt - bd_bt_tol
            @test maximum(T_bar_bt) <= T_max_bt + bd_bt_tol
            @test all(T_bt .>= Tp3 .* exp.(-Tp3 ./ T_min_bt))
            # Skipped where a run forces --check-bounds=yes
            if Base.JLOptions().check_bounds != 1
                f_lm_bt = (tn, tp, mv, Lm, d, w) -> logmean_heat_step!(
                    tn, tp, mv, Lm, d; gamma = gamma, kappa = one(T), workspace = w)
                @test _mt4_alloc6(f_lm_bt, T_bt, Tp3, m3, L3, dt3, ws_lm3) == 0
            end

            # Non-power-of-2 and near-floatmax/floatmin shifted multi-halving profiles
            scaled_bt_profiles = (
                convert(T, 3.7e8) .* Tp3,
                convert(T, 3.7e-8) .* Tp3,
                (floatmax(T) / convert(T, 1e6)) .* (Tp3 ./ maximum(Tp3)),
                (floatmin(T) * convert(T, 1e6)) .* (Tp3 ./ minimum(Tp3))
            )
            for Tp_sc in scaled_bt_profiles
                T_sc_out = similar(Tp_sc)
                res_sc = logmean_heat_step!(
                    T_sc_out, Tp_sc, m3, L3, dt3;
                    gamma = gamma, kappa = one(T), workspace = ws_lm3)
                @test res_sc.converged === true
                @test res_sc.status == GeometricSolvers.SUCCESS
                @test eltype(T_sc_out) === T
                @test all(isfinite, T_sc_out)
                @test minimum(T_sc_out) > zero(T)
                k_sc = exponent(maximum(Tp_sc))
                U_sc0 = dot(c3, ldexp.(Tp_sc, -k_sc))
                U_sc1 = dot(c3, ldexp.(T_sc_out, -k_sc))
                @test abs(U_sc1 - U_sc0) / U_sc0 < U_bt_tol
                dS_sc = sum(c3 .* log.(ldexp.(T_sc_out, -k_sc) ./ ldexp.(Tp_sc, -k_sc)))
                @test dS_sc >= zero(T)
            end

            # kappa = 0 exact identity on L3 and n = 1 cell ([0;;])
            T_bt_k0 = zeros(T, 3)
            res_bt_k0 = logmean_heat_step!(
                T_bt_k0, Tp3, m3, L3, dt3;
                gamma = gamma, kappa = zero(T), workspace = ws_lm3)
            @test res_bt_k0.converged === true
            @test res_bt_k0.iterations == 0
            @test T_bt_k0 == Tp3
            T_1cell_out = T[-1.0]
            res_1cell = logmean_heat_step!(
                T_1cell_out, T[3.25], T[1.5], T[0;;], dt3; gamma = gamma)
            @test res_1cell.converged === true
            @test res_1cell.iterations == 0
            @test T_1cell_out == T[3.25]
        end

        # --- dual_mass_heat_step!: decoupled bounds, T_e2-free wide range, log-step cap, non-power-of-2, edge guards ---
        ws_dm4 = DualMassHeatWorkspace(4, T)
        m_dm_base = T[1.2, 0.8, 1.5, 0.9]
        T_dm_base = T[1.0, 4.0, 2.0, 1.5]
        # Decoupled log bounds and stiff conservation-row replacement near floatmin/floatmax
        dm_bound_cases = (
            ((5 * floatmin(T)) .* m_dm_base, T_dm_base),
            (m_dm_base, (floatmax(T) / convert(T, 4)) .* T[1, 2, 1, 1]),
            (m_dm_base, (5 * floatmin(T)) .* T[1, 2, 1, 1]),
            (
                T[floatmax(T), floatmax(T) / convert(T, 2),
                    floatmax(T) / convert(T, 2), floatmax(T) / convert(T, 4)],
                T_dm_base)
        )
        for (mc, Tc) in dm_bound_cases
            mo = similar(mc)
            To = similar(Tc)
            r_dm = dual_mass_heat_step!(
                mo, To, mc, Tc, L4, convert(T, 0.25);
                D = convert(T, 0.3), kappa = convert(T, 0.4), workspace = ws_dm4)
            @test r_dm.converged && r_dm.status == GeometricSolvers.SUCCESS
            @test all(isfinite, mo) && all(mo .> zero(T))
            @test all(isfinite, To) && all(To .> zero(T))
            km = exponent(maximum(mc))
            kT = exponent(maximum(Tc))
            M0 = sum(ldexp.(mc, -km))
            M1 = sum(ldexp.(mo, -km))
            U0 = sum(ldexp.(mc, -km) .* ldexp.(Tc, -kT))
            U1 = sum(ldexp.(mo, -km) .* ldexp.(To, -kT))
            tol_c = T === Float64 ? 1e-11 : convert(T, 1e-3)
            @test abs(M1 - M0) / M0 < tol_c
            @test abs(U1 - U0) / U0 < tol_c
        end

        # Wide-range T_e > sqrt(floatmax(T)) without T_e^2 overflow in :fickian and :diagonal
        T_wide_dm = T === Float64 ? T[1e-100, 1e200, 1e200, 1.0] :
                    T[1.0f-35, 1.0f30, 1.0f30, 1.0f0]
        for cc in (:fickian, :diagonal)
            for D_w in (zero(T), T === Float64 ? 1e-6 : 1.0f-5)
                (cc === :diagonal && !iszero(D_w)) && continue
                mo = similar(m4)
                To = similar(T_wide_dm)
                r_w = dual_mass_heat_step!(
                    mo, To, m4, T_wide_dm, L4, one(T);
                    D = D_w, kappa = one(T), cross_coupling = cc, workspace = ws_dm4)
                @test r_w.converged && r_w.status == GeometricSolvers.SUCCESS
                @test all(isfinite, mo) && all(mo .> zero(T))
                @test all(isfinite, To) && all(To .> zero(T))
                kT = exponent(maximum(T_wide_dm))
                M0 = sum(m4)
                M1 = sum(mo)
                U0 = sum(m4 .* ldexp.(T_wide_dm, -kT))
                U1 = sum(mo .* ldexp.(To, -kT))
                tol_c = T === Float64 ? 1e-11 : convert(T, 1e-3)
                @test abs(M1 - M0) / M0 < tol_c
                @test abs(U1 - U0) / U0 < tol_c
            end
        end
        # D = 0 extreme wide-range and subnormal-to-floatmax/4 dual_mass_heat_step!
        # (cell-local specific-entropy shift + clamped k_T + pre-scaled scale_u Jacobian)
        for T_ext_case in (
            T === Float64 ? T[1e-300, 1e306, 1e306, 1.0] :
            T[1.0f-35, 1.0f35, 1.0f35, 1.0f0],
            T[nextfloat(zero(T)), floatmax(T) / convert(T, 4),
            floatmax(T) / convert(T, 4), one(T)]
        )
            mo_e = similar(m4)
            To_e = similar(T_ext_case)
            r_ext_dm = dual_mass_heat_step!(
                mo_e, To_e, m4, T_ext_case, L4, one(T);
                D = zero(T), kappa = one(T), workspace = ws_dm4)
            @test r_ext_dm.converged && r_ext_dm.status == GeometricSolvers.SUCCESS
            @test all(isfinite, mo_e) && all(mo_e .> zero(T))
            @test all(isfinite, To_e) && all(To_e .> zero(T))
            kT_e = exponent(maximum(T_ext_case))
            U0_e = sum(m4 .* ldexp.(T_ext_case, -kT_e))
            U1_e = sum(mo_e .* ldexp.(To_e, -kT_e))
            tol_e = T === Float64 ? 1e-11 : convert(T, 1e-3)
            @test abs(sum(mo_e) - sum(m4)) / sum(m4) < tol_e
            @test abs(U1_e - U0_e) / U0_e < tol_e
        end

        # Stiff wide-range T_e with small m verifying T_hat_max inclusion in scale_u exponent
        m_su = fill(convert(T, 1e-4), 4)
        mo_su = similar(m_su)
        To_su = similar(T_wide_dm)
        r_su = dual_mass_heat_step!(
            mo_su, To_su, m_su, T_wide_dm, L4, one(T);
            D = zero(T), kappa = one(T), workspace = ws_dm4)
        @test r_su.converged && all(isfinite, mo_su) && all(isfinite, To_su)
        @test all(mo_su .> zero(T)) && all(To_su .> zero(T))

        # Isolated-component graph: +1 ULP floatmax T round-trip guard and exponent-balanced
        # ui_su/up_su scaling across extreme Ti << scale_u (scale_u >> 1) and scale_u < 1
        L_iso = zeros(T, 4, 4)
        for i in 2:3
            L_iso[i, i] += one(T)
            L_iso[i + 1, i + 1] += one(T)
            L_iso[i, i + 1] -= one(T)
            L_iso[i + 1, i] -= one(T)
        end
        let
            mo_hit = similar(m4)
            To_hit = similar(Tv_hit)
            r_hit = dual_mass_heat_step!(
                mo_hit, To_hit, m4, Tv_hit, L_iso, one(T);
                D = zero(T), kappa = one(T), workspace = ws_dm4)
            @test r_hit.converged && r_hit.status == GeometricSolvers.SUCCESS
            @test all(isfinite, mo_hit) && all(isfinite, To_hit)
            @test all(mo_hit .> zero(T)) && all(To_hit .> zero(T))
            kT_hit = exponent(maximum(Tv_hit))
            U0_hit = sum(m4 .* ldexp.(Tv_hit, -kT_hit))
            U1_hit = sum(mo_hit .* ldexp.(To_hit, -kT_hit))
            tol_hit = T === Float64 ? 1e-11 : convert(T, 1e-3)
            @test abs(sum(mo_hit) - sum(m4)) / sum(m4) < tol_hit
            @test abs(U1_hit - U0_hit) / U0_hit < tol_hit
        end
        let
            m_iso = T === Float64 ?
                    T[
                ldexp(1.0, 550), ldexp(1.0, 550), ldexp(1.0, -150), ldexp(1.0, -150)] :
                    T[ldexp(1.0f0, 70), ldexp(1.0f0, 70), ldexp(1.0f0, -20),
                ldexp(1.0f0, -20)]
            T_iso = T === Float64 ?
                    T[ldexp(1.0, -550), ldexp(1.0, 350), ldexp(1.0, 300), ldexp(1.0, 250)] :
                    T[ldexp(1.0f0, -70), ldexp(1.0f0, 40), ldexp(1.0f0, 35),
                ldexp(1.0f0, 30)]
            iso_params = T === Float64 ?
                         ((ldexp(1.0, 560), 0.0), (ldexp(1.0, 550), 1.0e-200)) :
                         ((ldexp(1.0f0, 70), 0.0f0), (ldexp(1.0f0, 75), 0.0f0))
            km_iso = exponent(maximum(m_iso))
            kT_iso = exponent(maximum(T_iso))
            M0_iso = sum(ldexp.(m_iso, -km_iso))
            U0_iso = sum(ldexp.(m_iso, -km_iso) .* ldexp.(T_iso, -kT_iso))
            tol_iso = T === Float64 ? 1e-11 : convert(T, 1e-3)
            for (kap_iso, D_iso) in iso_params
                mo_iso = similar(m_iso)
                To_iso = similar(T_iso)
                r_iso = dual_mass_heat_step!(
                    mo_iso, To_iso, m_iso, T_iso, L_iso, one(T);
                    D = D_iso, kappa = kap_iso, workspace = ws_dm4)
                @test r_iso.converged && r_iso.status == GeometricSolvers.SUCCESS
                @test all(isfinite, mo_iso) && all(isfinite, To_iso)
                @test all(mo_iso .> zero(T)) && all(To_iso .> zero(T))
                M1_iso = sum(ldexp.(mo_iso, -km_iso))
                U1_iso = sum(ldexp.(mo_iso, -km_iso) .* ldexp.(To_iso, -kT_iso))
                @test abs(M1_iso - M0_iso) / M0_iso < tol_iso
                @test abs(U1_iso - U0_iso) / U0_iso < tol_iso
            end
        end
        let
            m_lt1 = T === Float64 ?
                    T[ldexp(1.0, 900), ldexp(1.0, -900), ldexp(1.0, -900),
                ldexp(1.0, -900)] :
                    T[ldexp(1.0f0, 110), ldexp(1.0f0, -110), ldexp(1.0f0, -110),
                ldexp(1.0f0, -110)]
            T_lt1 = T === Float64 ?
                    T[ldexp(1.0, -500), ldexp(1.0, 100), ldexp(1.0, 101), ldexp(1.0, 102)] :
                    T[ldexp(1.0f0, -60), ldexp(1.0f0, 10), ldexp(1.0f0, 11),
                ldexp(1.0f0, 12)]
            mu_lt1 = T === Float64 ? T[ldexp(1.0, -800), 1.0, 1.0, 1.0] :
                     T[ldexp(1.0f0, -95), 1.0f0, 1.0f0, 1.0f0]
            kap_lt1 = T === Float64 ? ldexp(1.0, -600) : ldexp(1.0f0, -70)
            mo_lt1 = similar(m_lt1)
            To_lt1 = similar(T_lt1)
            r_lt1 = dual_mass_heat_step!(
                mo_lt1, To_lt1, m_lt1, T_lt1, L_iso, one(T);
                D = zero(T), kappa = kap_lt1, mu = mu_lt1, workspace = ws_dm4)
            @test r_lt1.converged && r_lt1.status == GeometricSolvers.SUCCESS
            @test all(isfinite, mo_lt1) && all(isfinite, To_lt1)
            @test all(mo_lt1 .> zero(T)) && all(To_lt1 .> zero(T))
        end

        # Physical Ti_phys/mi_phys overflow guard inside _dual_mh_eval!
        let
            ws_dm2 = DualMassHeatWorkspace{T}(2)
            k_T_ov = 100
            lmin_ov = log(nextfloat(zero(T)))
            lmax_ov = log(floatmax(T))
            ln2_ov = log(convert(T, 2))
            lpad_ov = convert(T, 64) * eps(T) * abs(lmin_ov)
            lsc_ov = convert(T, k_T_ov) * ln2_ov
            th_ov = lmax_ov - lsc_ov + convert(T, 0.5) * lpad_ov
            inv_gm1_ov = inv(gamma - one(T))
            ws_dm2.y .= T[(th_ov - gamma) * inv_gm1_ov, -gamma * inv_gm1_ov, th_ov, zero(T)]
            ws_dm2.comp_nodes .= [1, 2]
            Tp_ov = T[ldexp(one(T), k_T_ov), ldexp(one(T), k_T_ov)]
            L2_ov = T[1 -1; -1 1]
            rn_ov, _, _ = Magnetohydrodynamics._dual_mh_eval!(
                ws_dm2.res, nothing, ws_dm2.y, ones(T, 2), Tp_ov, zeros(T, 2),
                ones(T, 2), ones(T, 2), ones(T, 2), L2_ov, one(T), one(T), gamma,
                :fickian, ws_dm2, max(lmin_ov, lmin_ov - lsc_ov) - lpad_ov,
                min(lmax_ov, lmax_ov - lsc_ov) + lpad_ov, lmin_ov - lpad_ov,
                lmax_ov + lpad_ov, ws_dm2.comp_nodes, 0, 2; k_m = 0, k_T = k_T_ov)
            @test !isfinite(rn_ov)
        end

        # High-T ForwardDiff Jacobian <= 8 * eps(T) where T_e^2 overflows to Inf
        T_hi_scale = T === Float64 ? 1e160 : 2.0f19
        @test isinf(T_hi_scale * T_hi_scale)
        T_hi = T_hi_scale .* T[1.0, 2.0, 1.5, 1.2]
        R4 = ones(T, 4)
        V4 = ones(T, 4)
        mu4 = ones(T, 4)
        inv_gm1 = inv(gamma - one(T))
        st_hi = T[m_dm_base[i] * (inv_gm1 * log(T_hi[i]) - log(m_dm_base[i])) for i in 1:4]
        y0_hi = Vector{T}(undef, 8)
        Magnetohydrodynamics._dual_primal_to_vars!(y0_hi, m_dm_base, T_hi, R4, gamma)
        rng_hi = MersenneTwister(41)
        y_hi = y0_hi .+ convert(T, 0.08) .* T[convert(T, randn(rng_hi)) for _ in 1:8]
        for cc in (:fickian, :diagonal)
            F_hi = Vector{T}(undef, 8)
            J_hi = Matrix{T}(undef, 8, 8)
            Magnetohydrodynamics._dual_mh_residual_and_jacobian!(
                F_hi, J_hi, y_hi, m_dm_base, T_hi, st_hi, R4, V4, mu4, L4,
                convert(T, 0.25), convert(T, 0.35), convert(T, 0.2), gamma, cc, ws_dm4)
            J_hi_ad = ForwardDiff.jacobian(
                y -> _mt4_dual_mh_residual_generic(
                    y, m_dm_base, T_hi, st_hi, R4, V4, mu4, L4,
                    convert(T, 0.25), convert(T, 0.35), convert(T, 0.2), gamma, cc),
                y_hi)
            @test all(isfinite, J_hi)
            @test norm(J_hi .- J_hi_ad) <= 8 * eps(T) * max(opnorm(J_hi_ad, 2), one(T))
        end

        # Wide-ratio Newton log-step cap in dual_mass_heat_step!
        T_cap = T === Float64 ? T[1e-14, 1.0, 1.0, 1.0] : T[1.0f-15, 1.0f0, 1.0f0, 1.0f0]
        for D_cap in (zero(T), T === Float64 ? 1e-6 : 1.0f-5)
            mo = similar(m4)
            To = similar(T_cap)
            r_cap = dual_mass_heat_step!(
                mo, To, m4, T_cap, L4, one(T);
                D = D_cap, kappa = one(T), workspace = ws_dm4)
            @test r_cap.converged && all(isfinite, mo) && all(isfinite, To)
            @test all(mo .> zero(T)) && all(To .> zero(T))
            @test abs(sum(mo) - sum(m4)) / sum(m4) <
                  (T === Float64 ? 1e-12 : convert(T, 5e-4))
            @test abs(sum(mo .* To) - sum(m4 .* T_cap)) / sum(m4 .* T_cap) <
                  (T === Float64 ? 1e-12 : convert(T, 5e-4))
        end

        # Non-power-of-2 3.7 * 1e+-8 on dual_mass_heat_step!
        for s_np2 in (convert(T, 3.7e8), convert(T, 3.7e-8))
            # (m, T) * s
            ms = s_np2 .* m_dm_base
            Ts = s_np2 .* T_dm_base
            mos = similar(ms)
            Tos = similar(Ts)
            r_np1 = dual_mass_heat_step!(
                mos, Tos, ms, Ts, L4, convert(T, 0.25);
                D = convert(T, 0.3), kappa = convert(T, 0.4), workspace = ws_dm4)
            @test r_np1.converged && all(isfinite, mos) && all(isfinite, Tos)
            @test all(mos .> zero(T)) && all(Tos .> zero(T))
            @test abs(sum(mos) - sum(ms)) / sum(ms) <
                  (T === Float64 ? 1e-12 : convert(T, 5e-4))
            # (m, T, mu, R) * s with matched D, kappa
            mus = s_np2 .* T[1.0, 1.2, 0.9, 1.1]
            Rs = s_np2 .* T[1.0, 1.1, 1.2, 1.3]
            mos2 = similar(ms)
            Tos2 = similar(Ts)
            D_m = s_np2 * s_np2 * s_np2 * convert(T, 0.3)
            kap_m = s_np2 * s_np2 * convert(T, 0.4)
            if isfinite(D_m) && D_m > zero(T) && isfinite(kap_m) && kap_m > zero(T)
                r_np2 = dual_mass_heat_step!(
                    mos2, Tos2, ms, Ts, L4, convert(T, 0.25);
                    D = D_m, kappa = kap_m, mu = mus, R = Rs, workspace = ws_dm4)
                @test r_np2.converged && all(isfinite, mos2) && all(isfinite, Tos2)
                @test all(mos2 .> zero(T)) && all(Tos2 .> zero(T))
                @test abs(dot(mus, mos2) - dot(mus, ms)) / dot(mus, ms) <
                      (T === Float64 ? 1e-12 : convert(T, 5e-4))
            end
        end

        # Empty (ArgumentError), 1-element (0 iters, exact preservation), and NaN/+-Inf guards
        @test_throws r"^ArgumentError: dual_mass_heat_step!: .*non-empty" dual_mass_heat_step!(
            zeros(T, 0), zeros(T, 0), zeros(T, 0), zeros(T, 0), zeros(T, 0, 0), one(T))
        m1_in = T[1.3]
        T1_in_dm = T[2.5]
        m1_out = T[-1.0]
        T1_out_dm = T[-1.0]
        r_dm1 = dual_mass_heat_step!(
            m1_out, T1_out_dm, m1_in, T1_in_dm, zeros(T, 1, 1), one(T))
        @test r_dm1.converged && r_dm1.iterations == 0
        @test m1_out == m1_in && T1_out_dm == T1_in_dm
        for bad_v in (convert(T, NaN), convert(T, Inf), -convert(T, Inf))
            L_bad = copy(L4)
            L_bad[1, 1] = bad_v
            m_bad = copy(m_dm_base)
            m_bad[1] = bad_v
            T_bad = copy(T_dm_base)
            T_bad[1] = bad_v
            @test_throws r"^ArgumentError: dual_mass_heat_step!: L" dual_mass_heat_step!(
                similar(m4), similar(m4), m_dm_base, T_dm_base, L_bad, one(T))
            @test_throws r"^ArgumentError: dual_mass_heat_step!: m_prev must be" dual_mass_heat_step!(
                similar(m4), similar(m4), m_bad, T_dm_base, L4, one(T))
            @test_throws r"^ArgumentError: dual_mass_heat_step!: T_prev must be" dual_mass_heat_step!(
                similar(m4), similar(m4), m_dm_base, T_bad, L4, one(T))
            @test_throws r"^ArgumentError: dual_mass_heat_step!: dt must be" dual_mass_heat_step!(
                similar(m4), similar(m4), m_dm_base, T_dm_base, L4, bad_v)
        end
    end
end
