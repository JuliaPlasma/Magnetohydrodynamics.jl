using Test
using Magnetohydrodynamics

include("../helpers/metriplectic_clebsch.jl")

@testset "MetriplecticMHDAugmentedClebsch channels, order=2 JOREK LU, and wall_bc=:dirichlet" begin
    for T in Any[Float64, Float32]
        mR, mZ = _mt6_mesh(T, 6, 6)
        dt = convert(T, 0.008)
        f_tol = T === Float64 ? 1e-12 : 5.0f-6
        m_tol = T === Float64 ? 1e-12 : 1.0f-5
        aug_ideal = MetriplecticMHDAugmentedClebsch(mR, mZ, 2)
        full_diss = CompositeDissipation(
            JorekViscosity(convert(T, 0.01); order = 1),
            NewtonianViscosity(convert(T, 0.008), convert(T, 0.004)),
            OnsagerDiffusion(
                convert(T, 0.015), convert(T, 0.01);
                coupling = :type_a, cross_coupling = :fickian)
        )

        # Test individual dissipation channels (JorekViscosity order=2, NewtonianViscosity,
        # OnsagerDiffusion Type B fickian and diagonal) standalone and inside the same
        # 3-operator CompositeDissipation concrete type
        for single_d in Any[
            JorekViscosity(convert(T, 0.01); order = 2),
            NewtonianViscosity(convert(T, 0.01), convert(T, 0.005)),
            OnsagerDiffusion(
                convert(T, 0.02), convert(T, 0.01);
                coupling = :type_b, cross_coupling = :fickian),
            OnsagerDiffusion(
                convert(T, 0.02), convert(T, 0.01);
                coupling = :type_b, cross_coupling = :diagonal)
        ]
            aug_s = MetriplecticMHDAugmentedClebsch(mR, mZ, 2; dissipation = single_d)
            aug_c = MetriplecticMHDAugmentedClebsch(
                mR, mZ, 2; dissipation = CompositeDissipation(single_d))
            u_i = _mt6_make_nontrivial_state(
                aug_s; alpha0 = convert(T, 0.03), lambda0 = convert(T, -0.02),
                pi_a0 = convert(T, 0.03), pi_b0 = convert(T, -0.02))
            r_s = similar(u_i)
            r_c = similar(u_i)
            r_id_i = similar(u_i)
            residual!(r_s, aug_s, u_i)
            residual!(r_c, aug_c, u_i)
            residual!(r_id_i, aug_ideal, u_i)
            @test r_s == r_c
            r_d_i = r_s .- r_id_i
            @test norm(r_d_i) > zero(T)
            @test all(iszero, field_view(r_d_i, layout(aug_s), :a))
            @test all(iszero, field_view(r_d_i, layout(aug_s), :b))
            # Instantaneous entropy production rate int (M^{-1} r_stilde_diss) dmu >= 0
            st_dot_d = Matrix{T}(undef, size(field_view(u_i, layout(aug_s), :stilde))...)
            SimpleSplines.mass_solve!(
                st_dot_d, aug_s.M_free_mu, field_view(r_d_i, layout(aug_s), :stilde),
                aug_s.work.work_free)
            @test dot(aug_s.iota_free_mu, st_dot_d) > zero(T)
        end

        # Physical JorekViscosity(0.01; order = 2) DiscreteGradient with LUFactorization
        # (Clebsch preconditioner has visc_data === nothing, so stiff order >= 2 uses LU)
        mR_lu, mZ_lu = _mt6_mesh(T, 3, 3)
        gentle_blobs = ((convert(T, 9.95), convert(T, 0.04), convert(T, 0.25),
            convert(T, 0.4), convert(T, 1.5)),)
        aug_j2 = MetriplecticMHDAugmentedClebsch(
            mR_lu, mZ_lu, 2; dissipation = JorekViscosity(convert(T, 0.01); order = 2))
        u_j2 = blob_metriplectic_mhd(
            aug_j2; blobs = gentle_blobs,
            alpha0 = convert(T, 0.03), lambda0 = convert(T, -0.02),
            phi0 = convert(T, 0.02))
        inv_j2_0 = invariants(aug_j2, u_j2)
        u_j2_0 = copy(u_j2)
        c_j2 = init_integrator(
            aug_j2, DiscreteGradient(), u_j2, convert(T, 1e-4);
            linsolve = LUFactorization(),
            f_abstol = T === Float64 ? 1e-12 : 1.0f-3,
            f_reltol = T === Float64 ? 0.0 : 1.0f-5)
        @test step!(u_j2, c_j2).code == GeometricSolvers.SUCCESS
        @test norm(u_j2 .- u_j2_0) > zero(T)
        inv_j2_1 = invariants(aug_j2, u_j2)
        @test abs(inv_j2_1.mass - inv_j2_0.mass) / abs(inv_j2_0.mass) < m_tol
        # The step's Jacobian has a condition number of about 1e13, with near-null directions in
        # pi_a and pi_b that couple into stilde (K82). In Float32 the forward error of one step
        # moves the entropy change by more than its value (2.7e-3) and the energy by up to 1e-3,
        # so these two are checked in Float64 only.
        if T === Float64
            @test inv_j2_1.entropy > inv_j2_0.entropy + 1e-3
            @test abs(inv_j2_1.energy - inv_j2_0.energy) / abs(inv_j2_0.energy) < 1e-6
        end

        # DiscreteGradient integration across order=1 JOREK, Newtonian, and Type B fickian/diagonal
        # channels using the 3-operator CompositeDissipation concrete type
        for comp_d in Any[
            CompositeDissipation(
                JorekViscosity(convert(T, 0.01); order = 1),
                NewtonianViscosity(convert(T, 0.01), convert(T, 0.005)),
                OnsagerDiffusion(
                    convert(T, 0.02), convert(T, 0.01);
                    coupling = :type_b, cross_coupling = :fickian)),
            CompositeDissipation(
                JorekViscosity(convert(T, 0.01); order = 1),
                NewtonianViscosity(convert(T, 1e-4), zero(T)),
                OnsagerDiffusion(
                    convert(T, 0.02), convert(T, 0.01);
                    coupling = :type_b, cross_coupling = :diagonal))
        ]
            aug_i = MetriplecticMHDAugmentedClebsch(mR, mZ, 2; dissipation = comp_d)
            u_i = _mt6_make_nontrivial_state(
                aug_i; alpha0 = convert(T, 0.03), lambda0 = convert(T, -0.02),
                pi_a0 = convert(T, 0.03), pi_b0 = convert(T, -0.02))
            inv_i0 = invariants(aug_i, u_i)
            c_i = init_integrator(
                aug_i, DiscreteGradient(), u_i, dt;
                linsolve = _mt6_gmres(MetriplecticMHDPreconditioner(aug_i)),
                f_abstol = f_tol, f_reltol = f_tol)
            st_i = step!(u_i, c_i)
            @test st_i.code == GeometricSolvers.SUCCESS
            inv_i1 = invariants(aug_i, u_i)
            @test abs(inv_i1.mass - inv_i0.mass) / abs(inv_i0.mass) < m_tol
            @test inv_i1.entropy > inv_i0.entropy
            @test abs(inv_i1.energy - inv_i0.energy) / abs(inv_i0.energy) <
                  (T === Float64 ? 5e-5 : 5.0f-4)
        end

        # wall_bc = :dirichlet pins boundary DOFs of BOTH m and stilde when OnsagerDiffusion active
        aug_dir = MetriplecticMHDAugmentedClebsch(
            mR, mZ, 2; dissipation = full_diss, wall_bc = :dirichlet)
        u_dir = blob_metriplectic_mhd(aug_dir; blobs = _mt6_smooth_blobs(T))
        m_dir = field_view(u_dir, layout(aug_dir), :m)
        st_dir = field_view(u_dir, layout(aug_dir), :stilde)
        m_lift = field_space(aug_dir).dynamical.m.lift
        st_lift = field_space(aug_dir).dynamical.stilde.lift
        for (fld, lft) in ((m_dir, m_lift), (st_dir, st_lift))
            @test fld[1, :] == lft[1, :]
            @test fld[end, :] == lft[end, :]
            @test fld[:, 1] == lft[:, 1]
            @test fld[:, end] == lft[:, end]
        end
        m_dir[1, :] .+= convert(T, 0.25)
        st_dir[end, :] .-= convert(T, 0.5)
        project_constraints!(u_dir, aug_dir)
        for (fld, lft) in ((m_dir, m_lift), (st_dir, st_lift))
            @test fld[1, :] == lft[1, :]
            @test fld[end, :] == lft[end, :]
            @test fld[:, 1] == lft[:, 1]
            @test fld[:, end] == lft[:, end]
        end
        c_dir = init_integrator(
            aug_dir, DiscreteGradient(), u_dir, dt;
            linsolve = _mt6_gmres(MetriplecticMHDPreconditioner(aug_dir)),
            f_abstol = f_tol, f_reltol = f_tol)
        @test step!(u_dir, c_dir).code == GeometricSolvers.SUCCESS
        m_dir2 = field_view(u_dir, layout(aug_dir), :m)
        st_dir2 = field_view(u_dir, layout(aug_dir), :stilde)
        pin_tol = T === Float64 ? 1e-10 : 1.0f-4
        for (fld, lft) in ((m_dir2, m_lift), (st_dir2, st_lift))
            @test norm(fld[1, :] .- lft[1, :]) <= pin_tol
            @test norm(fld[end, :] .- lft[end, :]) <= pin_tol
            @test norm(fld[:, 1] .- lft[:, 1]) <= pin_tol
            @test norm(fld[:, end] .- lft[:, end]) <= pin_tol
        end
    end
end

@testset "MetriplecticMHDAugmentedClebsch J_aug convergence to Formulation II" begin
    # J_aug-projected trajectory convergence to MetriplecticMHDPotential (Formulation II)
    # at rate O(h^(p+1)) across Float64/Float32, wall_bc (:isolated, :dirichlet),
    # and OnsagerDiffusion coupling (:type_a, :type_b)
    for (T, p, wbc, cpl) in Any[
        (Float64, 2, :isolated, :type_a),
        (Float64, 3, :isolated, :type_a),
        (Float64, 2, :dirichlet, :type_a),
        (Float64, 2, :isolated, :type_b),
        (Float64, 2, :dirichlet, :type_b),
        (Float32, 2, :isolated, :type_a),
        (Float32, 2, :dirichlet, :type_b)
    ]
        diss = CompositeDissipation(
            JorekViscosity(convert(T, 0.004); order = 1),
            NewtonianViscosity(convert(T, 0.005), convert(T, 0.002)),
            OnsagerDiffusion(
                convert(T, 0.01), convert(T, 0.008);
                coupling = cpl, cross_coupling = :fickian)
        )
        errs_phi = T[]
        errs_vp = T[]
        errs_m = T[]
        errs_st = T[]
        dt = convert(T, 0.005)
        nsteps = 2
        f_tol = T === Float64 ? 1e-12 : 5.0f-6
        meshes = p == 3 ? (4, 8) : (5, 10)
        for m_n in meshes
            mR, mZ = _mt6_mesh(T, m_n, m_n)
            pot = MetriplecticMHDPotential(mR, mZ, p; dissipation = diss, wall_bc = wbc)
            aug = MetriplecticMHDAugmentedClebsch(
                mR, mZ, p; dissipation = diss, wall_bc = wbc)

            # Matching initial state with nontrivial Clebsch gauge (alpha0, lambda0 != 0)
            # so omitting -mdot*grad(alpha) - sdot*grad(lambda) breaks equivalence
            u_aug = blob_metriplectic_mhd(
                aug;
                blobs = _mt6_smooth_blobs(T),
                phi0 = zero(T), alpha0 = convert(T, 0.08), lambda0 = convert(T, -0.06),
                pi_a0 = convert(T, 0.04), pi_b0 = convert(T, -0.03))
            # Project u_aug via J_aug into MetriplecticMHDPotential initial condition
            u_pot = zeros(T, state_length(pot))
            field_view(u_pot, layout(pot), :m) .= field_view(u_aug, layout(aug), :m)
            field_view(u_pot, layout(pot), :stilde) .= field_view(u_aug, layout(aug), :stilde)
            field_view(u_pot, layout(pot), :varpi) .= momentum_map(aug, u_aug)
            project_constraints!(u_pot, pot)

            # Verify identical initial phi
            @test norm(field_view(u_pot, layout(pot), :phi) .-
                       field_view(u_aug, layout(aug), :phi)) <=
                  (T === Float64 ? 1e-11 : 1.0f-4) *
                  max(norm(field_view(u_pot, layout(pot), :phi)), one(T))

            c_pot = init_integrator(
                pot, DiscreteGradient(), u_pot, dt;
                linsolve = _mt6_gmres(MetriplecticMHDPreconditioner(pot)),
                f_abstol = f_tol, f_reltol = f_tol)
            c_aug = init_integrator(
                aug, DiscreteGradient(), u_aug, dt;
                linsolve = _mt6_gmres(MetriplecticMHDPreconditioner(aug)),
                f_abstol = f_tol, f_reltol = f_tol)
            for _ in 1:nsteps
                @test step!(u_pot, c_pot).code == GeometricSolvers.SUCCESS
                @test step!(u_aug, c_aug).code == GeometricSolvers.SUCCESS
            end

            # Compare J_aug(u_aug) vs u_pot in L2(Omega, mu) norm on quadrature nodes
            fs_f = field_space(pot).dynamical.m
            fs_d = field_space(pot).algebraic.phi
            W_w = fs_f.W_weighted
            dm_q = fs_f.X0T *
                   (field_view(u_aug, layout(aug), :m) .-
                    field_view(u_pot, layout(pot), :m)) * fs_f.Y0
            m_ref_q = fs_f.X0T * field_view(u_pot, layout(pot), :m) * fs_f.Y0
            dst_q = fs_f.X0T *
                    (field_view(u_aug, layout(aug), :stilde) .-
                     field_view(u_pot, layout(pot), :stilde)) * fs_f.Y0
            st_ref_q = fs_f.X0T * field_view(u_pot, layout(pot), :stilde) * fs_f.Y0
            dp_q = fs_d.X0T *
                   (field_view(u_aug, layout(aug), :phi) .-
                    field_view(u_pot, layout(pot), :phi)) * fs_d.Y0
            p_ref_q = fs_d.X0T * field_view(u_pot, layout(pot), :phi) * fs_d.Y0
            dvp_q = fs_d.X0T *
                    (momentum_map(aug, u_aug) .-
                     field_view(u_pot, layout(pot), :varpi)) * fs_d.Y0
            vp_ref_q = fs_d.X0T * field_view(u_pot, layout(pot), :varpi) * fs_d.Y0

            push!(errs_m, sqrt(sum(W_w .* dm_q .^ 2) / sum(W_w .* m_ref_q .^ 2)))
            push!(errs_st, sqrt(sum(W_w .* dst_q .^ 2) / sum(W_w .* st_ref_q .^ 2)))
            push!(errs_phi, sqrt(sum(W_w .* dp_q .^ 2) / sum(W_w .* p_ref_q .^ 2)))
            push!(errs_vp, sqrt(sum(W_w .* dvp_q .^ 2) / sum(W_w .* vp_ref_q .^ 2)))
        end
        rate_phi = log2(errs_phi[1] / errs_phi[2])
        @test errs_phi[2] < convert(T, 5e-4)
        @test rate_phi >= p + 0.5 # O(h^(p+1)) convergence under mesh refinement
        @test errs_vp[2] < errs_vp[1]
        @test errs_m[2] < errs_m[1]
        @test errs_st[2] < errs_st[1]
    end
end

# ---------------------------------------------------------------------------
# 3. Exact gauge re-initialization reinitialize_labels!
# ---------------------------------------------------------------------------

@testset "reinitialize_labels! (:Z and :R axes, preservation, GradedMesh, wall_bc, and sign/axis controls)" begin
    for T in Any[Float64, Float32], graded in (false, true)

        mR, mZ = _mt6_mesh(T, 8, 8; graded = graded)
        aug = MetriplecticMHDAugmentedClebsch(mR, mZ, 3)

        # Build a state with deformed nonlinear {a, b} = 1 labels and smooth interior residual vorticity
        u0 = blob_metriplectic_mhd(
            aug; blobs = _mt6_smooth_blobs(T),
            phi0 = convert(T, 0.05), alpha0 = convert(T, 0.06), lambda0 = convert(T, -0.04))
        _mt6_deform_labels!(u0, aug)
        # Re-add smooth pi_a, pi_b with deformed (a, b) so varpi_res is nontrivial
        fs_f = field_space(aug).dynamical.m
        R_q, Z_q = aug.R_q, aug.Z_q
        W_w = fs_f.W_weighted
        pi_T = convert(T, π)
        pia_q = [convert(T, 0.08) * sin(pi_T * (R_q[i] - aug.R_min))^2 *
                 sin(pi_T * (Z_q[j] - aug.Z_min))^2
                 for i in eachindex(R_q), j in eachindex(Z_q)]
        pib_q = [convert(T, -0.06) * sin(pi_T * (R_q[i] - aug.R_min))^2 *
                 sin(pi_T * (Z_q[j] - aug.Z_min))^2
                 for i in eachindex(R_q), j in eachindex(Z_q)]
        SimpleSplines.mass_solve!(
            field_view(u0, layout(aug), :pi_a), aug.M_free_mu,
            fs_f.X0 * (pia_q .* W_w) * fs_f.Y0T, aug.work.work_free)
        SimpleSplines.mass_solve!(
            field_view(u0, layout(aug), :pi_b), aug.M_free_mu,
            fs_f.X0 * (pib_q .* W_w) * fs_f.Y0T, aug.work.work_free)
        project_constraints!(u0, aug)

        vp0 = momentum_map(aug, u0)
        inv0 = invariants(aug, u0)
        m0 = copy(field_view(u0, layout(aug), :m))
        st0 = copy(field_view(u0, layout(aug), :stilde))

        # Helper for residual vorticity varpi_res = M_dir_mu^{-1} R_dir' (T_bar(a, pi_a) + T_bar(b, pi_b))
        eval_vp_res = (u_vec) -> begin
            b_a = bracket(aug.bracket, field_view(u_vec, layout(aug), :a),
                field_view(u_vec, layout(aug), :pi_a))
            b_b = bracket(aug.bracket, field_view(u_vec, layout(aug), :b),
                field_view(u_vec, layout(aug), :pi_b))
            nR_d, nZ_d = size(vp0)
            rhs = [b_a[i + 1, j + 1] + b_b[i + 1, j + 1] for i in 1:nR_d, j in 1:nZ_d]
            out_r = Matrix{T}(undef, nR_d, nZ_d)
            SimpleSplines.mass_solve!(out_r, aug.M_dir_mu, rhs, aug.work.work_dir)
            return out_r
        end
        vp_res0 = eval_vp_res(u0)

        for axis in (:Z, :R)
            u_re = copy(u0)
            ret = reinitialize_labels!(u_re, aug; axis = axis)
            @test ret === u_re
            @test field_view(u_re, layout(aug), :m) == m0
            @test field_view(u_re, layout(aug), :stilde) == st0
            @test field_view(u_re, layout(aug), :a) == aug.a_init
            @test field_view(u_re, layout(aug), :b) == aug.b_init
            if axis === :Z
                @test all(iszero, field_view(u_re, layout(aug), :pi_b))
                @test norm(field_view(u_re, layout(aug), :pi_a)) > zero(T)
            else
                @test all(iszero, field_view(u_re, layout(aug), :pi_a))
                @test norm(field_view(u_re, layout(aug), :pi_b)) > zero(T)
            end

            vp1 = momentum_map(aug, u_re)
            vp_res1 = eval_vp_res(u_re)
            inv1 = invariants(aug, u_re)
            # Preserves varpi_res, varpi, H_h, S_h to spline projection accuracy
            @test norm(vp_res1 .- vp_res0) <= convert(T, 5e-2) * norm(vp_res0)
            @test norm(vp1 .- vp0) <= convert(T, 2e-2) * norm(vp0)
            @test abs(inv1.energy - inv0.energy) / abs(inv0.energy) <=
                  (T === Float64 ? 1e-4 : 5.0f-4)
            @test abs(inv1.entropy - inv0.entropy) <=
                  convert(T, 32) * eps(T) * max(abs(inv0.entropy), one(T))
            # Resets {a, b} = 1 to machine precision (domain-integrated) and canonical initial accuracy
            @test abs(inv1.label_jacobian_mean - one(T)) <= convert(T, 64) * eps(T)
            @test inv1.label_jacobian_error < (T === Float64 ? 1e-6 : 5.0f-4)

            # Negative control: flipping sign of pi_b (or swapping pi_a into pi_b) fails varpi_res
            if axis === :R
                u_wrong_sign = copy(u_re)
                field_view(u_wrong_sign, layout(aug), :pi_b) .*= -one(T)
                vp_wrong_res = eval_vp_res(u_wrong_sign)
                @test norm(vp_wrong_res .- vp_res0) > convert(T, 1.5) * norm(vp_res0)
            else
                u_wrong_axis = copy(u_re)
                field_view(u_wrong_axis, layout(aug), :pi_b) .= field_view(u_re, layout(aug), :pi_a)
                fill!(field_view(u_wrong_axis, layout(aug), :pi_a), zero(T))
                vp_wrong_res = eval_vp_res(u_wrong_axis)
                @test norm(vp_wrong_res .- vp_res0) > convert(T, 1.5) * norm(vp_res0)
            end
        end

        if !graded
            # Unsupported axis (Symbol or non-Symbol) throws ArgumentError without mutating u
            for bad_axis in Any[:X, "Z", 1]
                u_guard = copy(u0)
                @test_throws r"^ArgumentError: reinitialize_labels!: axis must be :Z or :R" reinitialize_labels!(
                    u_guard, aug; axis = bad_axis)
                @test u_guard == u0
            end

            # Under wall_bc = :dirichlet, reinitialize_labels! preserves already-pinned m and stilde
            # identically and pins unpinned boundary DOFs via project_constraints!
            aug_d = MetriplecticMHDAugmentedClebsch(
                mR, mZ, 3;
                dissipation = OnsagerDiffusion(convert(T, 0.01), convert(T, 0.01)),
                wall_bc = :dirichlet)
            u_d_pin = _mt6_make_nontrivial_state(aug_d; deform = true)
            project_constraints!(u_d_pin, aug_d)
            m_pin0 = copy(field_view(u_d_pin, layout(aug_d), :m))
            st_pin0 = copy(field_view(u_d_pin, layout(aug_d), :stilde))
            S_pin0 = invariants(aug_d, u_d_pin).entropy
            reinitialize_labels!(u_d_pin, aug_d; axis = :Z)
            @test field_view(u_d_pin, layout(aug_d), :m) == m_pin0
            @test field_view(u_d_pin, layout(aug_d), :stilde) == st_pin0
            @test invariants(aug_d, u_d_pin).entropy == S_pin0

            u_d = _mt6_make_nontrivial_state(aug_d; deform = true)
            field_view(u_d, layout(aug_d), :m)[1, :] .= convert(T, -50.0)
            field_view(u_d, layout(aug_d), :stilde)[1, :] .+= convert(T, 10.0)
            S_unpin_before = invariants(aug_d, u_d).entropy
            reinitialize_labels!(u_d, aug_d; axis = :Z)
            @test field_view(u_d, layout(aug_d), :m)[1, :] ==
                  field_space(aug_d).dynamical.m.lift[1, :]
            @test field_view(u_d, layout(aug_d), :stilde)[1, :] ==
                  field_space(aug_d).dynamical.stilde.lift[1, :]
            @test invariants(aug_d, u_d).entropy != S_unpin_before
            @test all(isfinite, u_d)

            # Narrow radial domain: shifted a(R) = ln(R / R_min) and stable _log_ratio preserve
            # domain-averaged {a, b} = 1 to machine precision without log(R_max) - log(R_min) cancellation
            R_nar_lo = T === Float64 ? 1e8 : 1.0f4
            R_nar_hi = R_nar_lo + convert(T, 2)
            mR_nar = UniformMesh(2, R_nar_lo .. R_nar_hi)
            mZ_nar = UniformMesh(2, convert(T, -0.5) .. convert(T, 0.5))
            for p_nar in (1, 2, 3)
                aug_nar = MetriplecticMHDAugmentedClebsch(
                    mR_nar, mZ_nar, p_nar; n_bg = convert(T, 0.1), T_bg = one(T))
                u_nar = blob_metriplectic_mhd(aug_nar; blobs = (), phi0 = zero(T))
                iu_nar = invariants(aug_nar, u_nar)
                @test abs(iu_nar.label_jacobian_mean - one(T)) <= convert(T, 32) * eps(T)
                if p_nar >= 2
                    @test iu_nar.label_jacobian_error < (T === Float64 ? 1e-12 : 2.0f-5)
                end
                inv_ok_nar, _ = Magnetohydrodynamics._verify_invariants(
                    aug_nar, u_nar, zero(T), convert(T, 128) * eps(T))
                @test inv_ok_nar
                reinitialize_labels!(u_nar, aug_nar; axis = :Z)
                @test abs(invariants(aug_nar, u_nar).label_jacobian_mean - one(T)) <=
                      convert(T, 32) * eps(T)
            end
            # Wide radial domain (R_max > 2 * R_min) and extreme ratio overflow fallback in _log_ratio
            mR_wide = UniformMesh(2, convert(T, 0.5) .. convert(T, 50.0))
            aug_wide = MetriplecticMHDAugmentedClebsch(
                mR_wide, mZ_nar, 2; n_bg = convert(T, 0.1), T_bg = one(T))
            u_wide = blob_metriplectic_mhd(aug_wide; blobs = (), phi0 = zero(T))
            @test abs(invariants(aug_wide, u_wide).label_jacobian_mean - one(T)) <=
                  convert(T, 32) * eps(T)
            lr_ext = Magnetohydrodynamics._log_ratio(
                floatmax(T) / convert(T, 4), floatmin(T) * convert(T, 4))
            lr_ext_ref = convert(T, log(big(floatmax(T) / convert(T, 4)) /
                                        big(floatmin(T) * convert(T, 4))))
            @test isfinite(lr_ext) &&
                  isapprox(lr_ext, lr_ext_ref; rtol = convert(T, 8) * eps(T))

            # Atomic commit: failure inside project_constraints! (negative interior m) leaves u untouched
            u_fail = copy(u0)
            field_view(u_fail, layout(aug), :m)[4, 4] = convert(T, -100.0)
            u_fail_snap = copy(u_fail)
            @test_throws r"^ArgumentError: project_constraints!: density m must be finite and strictly positive" reinitialize_labels!(
                u_fail, aug; axis = :Z)
            @test u_fail == u_fail_snap

            # Cell prefix-sum cumulative integrator matches dense reference and stays O(Q) on 4000 cells
            qR_f, qZ_f = SimpleSplines.quadratures(field_space(aug).dynamical.m.quadrature)
            ci_R = aug.Q_R_int
            ci_Z = aug.Q_Z_int
            @test ci_R isa Magnetohydrodynamics._CumInt1D{T}
            @test ci_Z isa Magnetohydrodynamics._CumInt1D{T}
            f_probe = [sin(convert(T, 0.7) * aug.R_q[i]) *
                       cos(convert(T, 1.3) * aug.Z_q[j])
                       for i in eachindex(aug.R_q), j in eachindex(aug.Z_q)]
            out_R = similar(f_probe)
            out_Z = similar(f_probe)
            Magnetohydrodynamics._apply_cumint_R!(out_R, ci_R, f_probe)
            Magnetohydrodynamics._apply_cumint_Z!(out_Z, f_probe, ci_Z)
            # Independent dense cumulative matrix reference on the same 1D quadratures
            dense_cumint = (q1d) -> begin
                bp = SimpleSplines.breakpoints(SimpleSplines.mesh(SimpleSplines.basis(q1d)))
                nd = collect(Float64, SimpleSplines.quadrature_nodes(q1d))
                wt = collect(Float64, SimpleSplines.quadrature_weights(q1d))
                nc = length(bp) - 1
                Q1 = length(nd)
                nq1 = Q1 ÷ nc
                a1, b1 = Float64(bp[1]), Float64(bp[2])
                xi = [2.0 * (nd[k] - a1) / (b1 - a1) - 1.0 for k in 1:nq1]
                V = [xi[k]^(m - 1) for k in 1:nq1, m in 1:nq1]
                Ir = [(xi[k]^m - (-1.0)^m) / m for k in 1:nq1, m in 1:nq1]
                Qr = (Ir / V) .* 0.5
                Qm = zeros(Float64, Q1, Q1)
                for c in 1:nc
                    hc = Float64(bp[c + 1]) - Float64(bp[c])
                    ic = ((c - 1) * nq1 + 1):(c * nq1)
                    for pc in 1:(c - 1)
                        ip = ((pc - 1) * nq1 + 1):(pc * nq1)
                        for rr in ic, cc in ip

                            Qm[rr, cc] = wt[cc]
                        end
                    end
                    Qm[ic, ic] .= hc .* Qr
                end
                return Matrix{T}(Qm)
            end
            @test norm(out_R .- dense_cumint(qR_f) * f_probe) <=
                  convert(T, 32) * eps(T) * norm(out_R)
            @test norm(out_Z .- f_probe * transpose(dense_cumint(qZ_f))) <=
                  convert(T, 32) * eps(T) * norm(out_Z)
            if T === Float64
                b_big = SimpleSplines.BSplineBasis(
                    UniformMesh(4000, 9.5 .. 10.5), 2, SimpleSplines.Free())
                q_big = SimpleSplines.SplineQuadrature(b_big; nq = 3)
                ci_big = Magnetohydrodynamics._build_cumint_1d(q_big, Float64)
                mem_big = sizeof(ci_big.Qref) + sizeof(ci_big.h) + sizeof(ci_big.wts)
                @test mem_big < 500_000
            end
        end
    end
end
