using Test
using Magnetohydrodynamics

include("../helpers/metriplectic_splitting.jl")

# ---------------------------------------------------------------------------
# 1. viscous_substep! with 2x2 Rayleigh-Ritz Galerkin projection (Prop. 6.2)
# ---------------------------------------------------------------------------

@testset "viscous_substep!: exact & inexact CG + 2x2 Rayleigh-Ritz (Float64 & Float32)" begin
    for T in (Float64, Float32)
        for graded in (false, true)
            mR, mZ = _mt4_meshes(T, 6, 6; graded = graded)
            mod = MetriplecticMHDPotential(
                mR, mZ, 2; dissipation = JorekViscosity(convert(T, 0.08)))
            u0 = _mt4_blob_state(mod; phi0 = convert(T, 0.08), vp_amp = convert(T, 0.05))
            inv0 = invariants(mod, u0)
            T0_q = _mt4_quad_temperatures(mod, u0)
            dt_big = convert(T, 10.0)

            # Must-fail control: raw 4-iteration CG without Rayleigh-Ritz breaks First Law by > 1e-4
            u_raw = similar(u0)
            res_raw = viscous_substep!(
                u_raw, mod, u0, dt_big; cg_maxiter = 4, rayleigh_ritz = false)
            @test eltype(u_raw) === T
            @test res_raw.cg_iterations == 4
            @test res_raw.rayleigh_ritz_dim == 0
            @test res_raw.cg_residual_norm > convert(T, 1e-3)
            inv_raw = invariants(mod, u_raw)
            @test abs(inv_raw.energy - inv0.energy) / abs(inv0.energy) > convert(T, 1e-4)

            # With 2x2 Rayleigh-Ritz projection: exact First Law, dK < 0, dS > 0, T^{n+1} >= T^n > 0
            u_rr = similar(u0)
            res_rr = viscous_substep!(
                u_rr, mod, u0, dt_big; cg_maxiter = 4, rayleigh_ritz = true)
            @test eltype(u_rr) === T
            @test res_rr.converged
            @test res_rr.status == GeometricSolvers.SUCCESS
            @test res_rr.cg_iterations == 4
            @test res_rr.rayleigh_ritz_dim == 2
            inv_rr = invariants(mod, u_rr)
            T_rr_q = _mt4_quad_temperatures(mod, u_rr)
            H_tol = T === Float64 ? 1e-13 : 2.0f-5
            @test abs(inv_rr.energy - inv0.energy) / abs(inv0.energy) < H_tol
            @test abs(inv_rr.mass - inv0.mass) / abs(inv0.mass) <= 8 * eps(T)
            @test inv_rr.kinetic_energy < inv0.kinetic_energy
            @test inv_rr.entropy > inv0.entropy
            @test all(T_rr_q .>= T0_q)
            @test all(T_rr_q .> zero(T))
            @test norm(u_rr .- u0) > convert(T, 1e-3)
            @test _mt4_elliptic_residual(mod, u_rr) <= 64 * eps(T)

            # 2D Galerkin optimality (rules out a 1D-only c2 = 0 projection):
            # (A_LHS * phi_rr - b_rhs) must be orthogonal to both phi0 and phi_raw
            lay_m = layout(mod)
            phi0_v = field_view(u0, lay_m, :phi)
            phi_raw_v = field_view(u_raw, lay_m, :phi)
            phi_rr_v = field_view(u_rr, lay_m, :phi)
            fs_m = mod.space.dynamical.m
            mul!(mod.work.tmp_qR_f, fs_m.X0T, field_view(u0, lay_m, :m))
            mul!(mod.work.m_q, mod.work.tmp_qR_f, fs_m.Y0)
            @. mod.work.coeff_q = mod.work.m_q * mod.RW_u
            A_phi_rr = similar(phi_rr_v)
            b_rhs_chk = similar(phi_rr_v)
            Magnetohydrodynamics._viscous_apply_lhs!(A_phi_rr, mod, phi_rr_v, dt_big)
            Magnetohydrodynamics._viscous_apply_rhs!(b_rhs_chk, mod, phi0_v, dt_big)
            r_gal = A_phi_rr .- b_rhs_chk
            bn_gal = norm(b_rhs_chk)
            @test abs(dot(phi0_v, r_gal)) <= 64 * eps(T) * norm(phi0_v) * bn_gal
            @test abs(dot(phi_raw_v, r_gal)) <= 64 * eps(T) * norm(phi_raw_v) * bn_gal

            # Converged CG (cg_maxiter = nothing)
            u_ex = similar(u0)
            res_ex = viscous_substep!(u_ex, mod, u0, dt_big)
            @test res_ex.converged
            @test res_ex.status == GeometricSolvers.SUCCESS
            inv_ex = invariants(mod, u_ex)
            T_ex_q = _mt4_quad_temperatures(mod, u_ex)
            @test abs(inv_ex.energy - inv0.energy) / abs(inv0.energy) < H_tol
            @test inv_ex.kinetic_energy < inv0.kinetic_energy
            @test inv_ex.entropy > inv0.entropy
            @test all(T_ex_q .>= T0_q)
            @test _mt4_elliptic_residual(mod, u_ex) <= 64 * eps(T)
        end

        # Spline degrees p in 1:4, order-2 hyperviscosity, CompositeDissipation, and ideal (no viscosity)
        for p in 1:4
            mR, mZ = _mt4_meshes(T, 5, 5)
            mod_p = MetriplecticMHDPotential(
                mR, mZ, p; dissipation = JorekViscosity(convert(T, 0.05)))
            u0_p = _mt4_blob_state(mod_p; phi0 = convert(T, 0.06))
            inv0_p = invariants(mod_p, u0_p)
            T0_p = _mt4_quad_temperatures(mod_p, u0_p)
            u1_p = similar(u0_p)
            res_p = viscous_substep!(
                u1_p, mod_p, u0_p, convert(T, 2.0); cg_maxiter = 4, rayleigh_ritz = true)
            @test res_p.converged
            inv1_p = invariants(mod_p, u1_p)
            T1_p = _mt4_quad_temperatures(mod_p, u1_p)
            @test abs(inv1_p.energy - inv0_p.energy) / abs(inv0_p.energy) <
                  (T === Float64 ? 1e-13 : 2.0f-5)
            @test inv1_p.kinetic_energy < inv0_p.kinetic_energy
            @test inv1_p.entropy > inv0_p.entropy
            @test all(T1_p .>= T0_p)
        end

        # Composite JOREK (order 1 + order 2)
        mR, mZ = _mt4_meshes(T, 5, 5)
        mod_comp = MetriplecticMHDPotential(
            mR, mZ, 2;
            dissipation = CompositeDissipation(
                JorekViscosity(convert(T, 0.04); order = 1),
                JorekViscosity(convert(T, 1e-4); order = 2)))
        u0_c = _mt4_blob_state(mod_comp; phi0 = convert(T, 0.06))
        inv0_c = invariants(mod_comp, u0_c)
        u1_c = similar(u0_c)
        res_c = viscous_substep!(
            u1_c, mod_comp, u0_c, convert(T, 1.0); cg_maxiter = 4, rayleigh_ritz = true)
        @test res_c.converged
        inv1_c = invariants(mod_comp, u1_c)
        @test abs(inv1_c.energy - inv0_c.energy) / abs(inv0_c.energy) <
              (T === Float64 ? 1e-13 : 2.0f-5)
        @test inv1_c.kinetic_energy < inv0_c.kinetic_energy
        @test inv1_c.entropy > inv0_c.entropy

        # Zero / ideal dissipation leaves state invariant (only refreshes elliptic varpi)
        mod_id = MetriplecticMHDPotential(mR, mZ, 2)
        u0_id = _mt4_blob_state(mod_id; phi0 = convert(T, 0.05))
        u1_id = similar(u0_id)
        res_id = viscous_substep!(u1_id, mod_id, u0_id, convert(T, 1.0))
        @test res_id.converged
        @test res_id.cg_iterations == 0
        @test norm(u1_id .- u0_id) <= 64 * eps(T) * max(norm(u0_id), one(T))

        # Exact T-equivariance of viscous_substep!: T ∘ Phi_visc ∘ T = Phi_visc
        mod_eq = MetriplecticMHDPotential(
            mR, mZ, 2; dissipation = JorekViscosity(convert(T, 0.06)))
        u0_eq = _mt4_blob_state(mod_eq; phi0 = convert(T, 0.07), vp_amp = convert(T, 0.04))
        u_fwd = similar(u0_eq)
        viscous_substep!(
            u_fwd, mod_eq, u0_eq, convert(T, 1.5); cg_maxiter = 4, rayleigh_ritz = true)
        Tu0 = time_reversal(mod_eq, u0_eq)
        u_rev_tmp = similar(u0_eq)
        viscous_substep!(
            u_rev_tmp, mod_eq, Tu0, convert(T, 1.5); cg_maxiter = 4, rayleigh_ritz = true)
        Tu_rev = time_reversal(mod_eq, u_rev_tmp)
        @test norm(Tu_rev .- u_fwd) <= 64 * eps(T) * max(norm(u_fwd), one(T))

        # In-place aliasing u_next === u_prev matches out-of-place
        u_inp = copy(u0_eq)
        res_inp = viscous_substep!(
            u_inp, mod_eq, u_inp, convert(T, 1.5); cg_maxiter = 4, rayleigh_ritz = true)
        @test res_inp.converged
        @test norm(u_inp .- u_fwd) <= 16 * eps(T) * max(norm(u_fwd), one(T))

        # Partially overlapping SubArray views u_next and u_prev match out-of-place across all paths
        n_eq = state_length(mod_eq)
        buf_ov = zeros(T, n_eq + 4)
        u_pv = @view buf_ov[1:n_eq]
        u_nv = @view buf_ov[2:(n_eq + 1)]
        copyto!(u_pv, u0_eq)
        res_ov = viscous_substep!(
            u_nv, mod_eq, u_pv, convert(T, 1.5); cg_maxiter = 4, rayleigh_ritz = true)
        @test res_ov.converged
        @test norm(u_nv .- u_fwd) <= 64 * eps(T) * max(norm(u_fwd), one(T))

        # Partially overlapping views on ideal (no-JOREK) and zero-flow short-circuit paths
        copyto!(u_pv, u0_id)
        res_ov_id = viscous_substep!(u_nv, mod_id, u_pv, convert(T, 1.0))
        @test res_ov_id.converged
        @test norm(u_nv .- u1_id) <= 64 * eps(T) * max(norm(u1_id), one(T))
        u0_zf = _mt4_blob_state(mod_eq; phi0 = zero(T))
        u_zf_ref = similar(u0_zf)
        viscous_substep!(u_zf_ref, mod_eq, u0_zf, convert(T, 1.0))
        copyto!(u_pv, u0_zf)
        res_ov_zf = viscous_substep!(u_nv, mod_eq, u_pv, convert(T, 1.0))
        @test res_ov_zf.converged
        @test norm(u_nv .- u_zf_ref) <= 64 * eps(T) * max(norm(u_zf_ref), one(T))

        # wall_bc = :dirichlet with pinned stilde boundary is rejected by viscous_substep!
        mod_pin = MetriplecticMHDPotential(
            mR, mZ, 2;
            dissipation = CompositeDissipation(
                JorekViscosity(convert(T, 0.08)),
                OnsagerDiffusion(convert(T, 0.02), convert(T, 0.01))),
            wall_bc = :dirichlet)
        u_pin = _mt4_blob_state(mod_pin; phi0 = convert(T, 0.05))
        @test_throws r"^ArgumentError: viscous_substep!: wall_bc = :dirichlet" viscous_substep!(
            similar(u_pin), mod_pin, u_pin, one(T); cg_maxiter = 4, rayleigh_ritz = true)
    end
end

@testset "viscous_substep!: degenerate 2x2 RR subspaces, hostile scales, and guards" begin
    for T in (Float64, Float32)
        mR, mZ = _mt4_meshes(T, 5, 5)
        mod = MetriplecticMHDPotential(
            mR, mZ, 2; dissipation = JorekViscosity(convert(T, 0.08)))
        u0 = _mt4_blob_state(mod; phi0 = zero(T))
        inv0 = invariants(mod, u0)

        # Degenerate case 1: Phi^n == 0 -> clean zero fallback (rayleigh_ritz_dim == 0)
        u1 = similar(u0)
        res_zero = viscous_substep!(
            u1, mod, u0, convert(T, 5.0); cg_maxiter = 4, rayleigh_ritz = true)
        @test res_zero.converged
        @test res_zero.rayleigh_ritz_dim == 0
        @test iszero(norm(field_view(u1, layout(mod), :phi)))
        @test iszero(norm(field_view(u1, layout(mod), :varpi)))
        @test all(isfinite, u1)
        inv1 = invariants(mod, u1)
        @test abs(inv1.energy - inv0.energy) <= 16 * eps(T) * max(abs(inv0.energy), one(T))

        # Degenerate case 2: Phi_tilde || Phi^n (1D subspace on 1x1 interior Dirichlet space)
        mR_1 = UniformMesh(2, convert(T, 9.5) .. convert(T, 10.5))
        mZ_1 = UniformMesh(2, convert(T, -0.5) .. convert(T, 0.5))
        mod_1d = MetriplecticMHDPotential(
            mR_1, mZ_1, 1; dissipation = JorekViscosity(convert(T, 0.08)))
        @test length(field_view(zeros(T, state_length(mod_1d)), layout(mod_1d), :phi)) == 1
        u0_1d = _mt4_blob_state(mod_1d; phi0 = convert(T, 0.08))
        inv0_1d = invariants(mod_1d, u0_1d)
        u1_1d = similar(u0_1d)
        res_1d = viscous_substep!(
            u1_1d, mod_1d, u0_1d, convert(T, 5.0); cg_maxiter = 4, rayleigh_ritz = true)
        @test res_1d.converged
        @test res_1d.rayleigh_ritz_dim == 1
        @test all(isfinite, u1_1d)
        inv1_1d = invariants(mod_1d, u1_1d)
        @test abs(inv1_1d.energy - inv0_1d.energy) / abs(inv0_1d.energy) <
              (T === Float64 ? 1e-13 : 2.0f-5)
        @test inv1_1d.kinetic_energy < inv0_1d.kinetic_energy
        @test inv1_1d.entropy > inv0_1d.entropy

        # Also test parallel Phi_tilde directly via internal RR helper on full 5x5 mesh
        u0_nz = _mt4_blob_state(mod; phi0 = convert(T, 0.08))
        phi0_m = copy(field_view(u0_nz, layout(mod), :phi))
        phi_par = convert(T, 0.37) .* phi0_m
        phi_out = similar(phi0_m)
        w = mod.work
        fs_f = mod.space.dynamical.m
        mul!(w.tmp_qR_f, fs_f.X0T, field_view(u0_nz, layout(mod), :m))
        mul!(w.m_q, w.tmp_qR_f, fs_f.Y0)
        @. w.coeff_q = w.m_q * mod.RW_u
        b_rhs = similar(phi0_m)
        Magnetohydrodynamics._viscous_apply_rhs!(b_rhs, mod, phi0_m, convert(T, 1.0))
        rr_dim = Magnetohydrodynamics._viscous_rayleigh_ritz_project!(
            phi_out, mod, phi0_m, phi_par, b_rhs, convert(T, 1.0))
        @test rr_dim == 1
        @test all(isfinite, phi_out)

        # Also verify _viscous_rayleigh_ritz_project! directly on zero phi0
        phi_zero_in = zeros(T, size(phi0_m))
        phi_zero_out = ones(T, size(phi0_m))
        rr_dim_z = Magnetohydrodynamics._viscous_rayleigh_ritz_project!(
            phi_zero_out, mod, phi_zero_in, phi_par, b_rhs, convert(T, 1.0))
        @test rr_dim_z == 0
        @test all(iszero, phi_zero_out)

        # Reachable a11 == 0 and c1_1d = Inf zero-fill guards of _viscous_rayleigh_ritz_project!
        if T === Float64
            mR_rr = UniformMesh(4, 9.5 .. 10.5)
            mZ_rr = UniformMesh(4, -0.5 .. 0.5)
            mod_rr = MetriplecticMHDPotential(
                mR_rr, mZ_rr, 1; dissipation = JorekViscosity(nextfloat(0.0)))
            lay_rr = layout(mod_rr)
            u0_rr = zeros(Float64, state_length(mod_rr))
            fill!(field_view(u0_rr, lay_rr, :m), nextfloat(0.0))
            fill!(field_view(u0_rr, lay_rr, :stilde), 2.45e-321)
            fill!(field_view(u0_rr, lay_rr, :phi), 1.0)
            u1_rr = similar(u0_rr)
            res_a11 = viscous_substep!(
                u1_rr, mod_rr, u0_rr, nextfloat(0.0); cg_maxiter = 4, rayleigh_ritz = true)
            @test res_a11.converged === true
            @test res_a11.status === GeometricSolvers.SUCCESS
            @test res_a11.rayleigh_ritz_dim == 0
            @test all(iszero, field_view(u1_rr, lay_rr, :phi))

            fs_rr = mod_rr.space.dynamical.m
            w_rr = mod_rr.work
            m_tiny = fill(1e-300, size(fs_rr))
            mul!(w_rr.tmp_qR_f, fs_rr.X0T, m_tiny)
            mul!(w_rr.m_q, w_rr.tmp_qR_f, fs_rr.Y0)
            @. w_rr.coeff_q = w_rr.m_q * mod_rr.RW_u
            sz_rr = size(mod_rr.space.algebraic.phi)
            phi0_ov = ones(Float64, sz_rr)
            b_ov = fill(1e300, sz_rr)
            phi_out_ov = ones(Float64, sz_rr)
            rr_dim_ov = Magnetohydrodynamics._viscous_rayleigh_ritz_project!(
                phi_out_ov, mod_rr, phi0_ov, phi0_ov, b_ov, nextfloat(0.0))
            @test rr_dim_ov == 0
            @test all(iszero, phi_out_ov)
        end

        # Hostile scales: tiny phi0 and both large and small dt (scale-invariant CG and heating tolerances)
        u0_tiny = _mt4_blob_state(mod; phi0 = convert(T, 1e-8))
        u1_tiny = similar(u0_tiny)
        res_tiny = viscous_substep!(
            u1_tiny, mod, u0_tiny, convert(T, 100.0); cg_maxiter = 4, rayleigh_ritz = true)
        @test res_tiny.converged
        @test all(isfinite, u1_tiny)
        inv0_t = invariants(mod, u0_tiny)
        inv1_t = invariants(mod, u1_tiny)
        @test abs(inv1_t.energy - inv0_t.energy) / abs(inv0_t.energy) <
              (T === Float64 ? 1e-13 : 2.0f-5)

        phi0_small = T === Float64 ? 1e-8 : 1.0f-10
        u0_sm = _mt4_blob_state(mod; phi0 = phi0_small)
        u1_sm = similar(u0_sm)
        res_sm = viscous_substep!(
            u1_sm, mod, u0_sm, convert(T, 0.01); cg_maxiter = nothing, rayleigh_ritz = false)
        @test res_sm.converged
        @test res_sm.cg_iterations > 0
        @test res_sm.cg_residual_norm <= convert(T, 64) * eps(T)
        @test norm(field_view(u1_sm, layout(mod), :phi) .-
                   field_view(u0_sm, layout(mod), :phi)) > zero(T)
        u1_sm_rr = similar(u0_sm)
        res_sm_rr = viscous_substep!(
            u1_sm_rr, mod, u0_sm, convert(T, 0.01); cg_maxiter = 4, rayleigh_ritz = true)
        @test res_sm_rr.converged
        @test res_sm_rr.cg_iterations > 0
        @test res_sm_rr.rayleigh_ritz_dim == 2

        # Extreme phi0 & low-temperature stilde scales (coupled SPD heating Newton + scaled CG)
        phi_scales = T === Float64 ? (1e-165, 0.08 * 1e3, 0.08 * 1e4) :
                     (1.0f-20, 0.08f0 * 1.0f8)
        for ps in phi_scales
            u_sc = copy(u0_nz)
            scale_fac = convert(T, ps) / convert(T, 0.08)
            field_view(u_sc, layout(mod), :phi) .*= scale_fac
            field_view(u_sc, layout(mod), :varpi) .*= scale_fac
            u_sc1 = similar(u_sc)
            dt_sc = ps > one(T) ? convert(T, 10.0) : one(T)
            res_sc = viscous_substep!(
                u_sc1, mod, u_sc, dt_sc; cg_maxiter = 4, rayleigh_ritz = true)
            @test res_sc.converged
            @test res_sc.cg_iterations == 4
            @test res_sc.rayleigh_ritz_dim == 2
            @test all(isfinite, u_sc1)
        end
        if T === Float64
            u_cold = copy(u0_nz)
            field_view(u_cold, layout(mod), :stilde) .-= 30.0
            u_cold1 = similar(u_cold)
            res_cold = viscous_substep!(
                u_cold1, mod, u_cold, 1.0; cg_maxiter = 4, rayleigh_ritz = true)
            @test res_cold.converged
            inv_c0 = invariants(mod, u_cold)
            inv_c1 = invariants(mod, u_cold1)
            @test abs(inv_c1.energy - inv_c0.energy) / abs(inv_c0.energy) < 1e-13
        end

        # Guards: invalid dt, cg_maxiter, non-finite / non-positive state, sizes, offset arrays
        u_guard = copy(u0_nz)
        u_out_g = copy(u0_nz)
        for bad_dt in (zero(T), -one(T), convert(T, NaN), convert(T, Inf), -convert(T, Inf), true, false)
            @test_throws r"^ArgumentError: viscous_substep!: dt must be" viscous_substep!(
                u_out_g, mod, u_guard, bad_dt)
        end
        for bad_k in (0, -3, true, false)
            @test_throws r"^ArgumentError: viscous_substep!: cg_maxiter must be" viscous_substep!(
                u_out_g, mod, u_guard, one(T); cg_maxiter = bad_k)
        end
        @test u_guard == u0_nz
        @test u_out_g == u0_nz

        u_nan = copy(u0_nz)
        u_nan[1] = convert(T, NaN)
        @test_throws r"^ArgumentError: viscous_substep!: u_prev contains non-finite" viscous_substep!(
            u_out_g, mod, u_nan, one(T))
        u_negm = copy(u0_nz)
        field_view(u_negm, layout(mod), :m) .= -one(T)
        @test_throws r"^ArgumentError: viscous_substep!: density m must be" viscous_substep!(
            u_out_g, mod, u_negm, one(T))
        @test u_out_g == u0_nz

        @test_throws r"^DimensionMismatch: viscous_substep!: u_next has length" viscous_substep!(
            zeros(T, state_length(mod) - 1), mod, u_guard, one(T))
        @test_throws r"^DimensionMismatch: viscous_substep!: u_prev has length" viscous_substep!(
            u_out_g, mod, zeros(T, state_length(mod) - 1), one(T))
        @test_throws r"^ArgumentError: viscous_substep!: .* 1-based indexing" viscous_substep!(
            _MT4OffsetVec(copy(u0_nz)), mod, u_guard, one(T))
        OtherT = T === Float64 ? Float32 : Float64
        @test_throws r"^ArgumentError: viscous_substep!: .* element type" viscous_substep!(
            zeros(OtherT, state_length(mod)), mod, u_guard, one(T))
    end
end

# ---------------------------------------------------------------------------
# 2. logmean_heat_step! (Theorem 7.3)
# ---------------------------------------------------------------------------

@testset "logmean_heat_step!: Theorem 7.3 bounds, conservation, midpoint & backtracking controls" begin
    for T in (Float64, Float32)
        n = 8
        gamma = convert(T, 5) / convert(T, 3)
        # Canonical T_blob/T_bg = 100 profile on uniform chain Laplacian
        m_unit = ones(T, n)
        L_unit = _mt4_chain_laplacian(T, n)
        T_init = convert.(T, [1.0, 1.0, 1.0, 100.0, 100.0, 1.0, 1.0, 1.0])
        T_min = minimum(T_init)
        T_max = maximum(T_init)
        c_unit = m_unit ./ (gamma - one(T))
        U0 = dot(c_unit, T_init)
        S0 = sum(c_unit .* log.(T_init))

        ws = LogMeanHeatWorkspace(n, T)
        T_next = similar(T_init)
        for dt_val in (1e-2, 1.0, 100.0, 1e4)
            dt_T = convert(T, dt_val)
            res = logmean_heat_step!(
                T_next, T_init, m_unit, L_unit, dt_T;
                gamma = gamma, kappa = one(T), workspace = ws)
            @test eltype(T_next) === T
            @test res.converged
            @test res.status == GeometricSolvers.SUCCESS
            @test all(isfinite, T_next)
            @test all(T_next .> zero(T))

            U1 = dot(c_unit, T_next)
            S1 = sum(c_unit .* log.(T_next))
            U_tol = T === Float64 ? 1e-12 : convert(T, 1e-3)
            @test abs(U1 - U0) / U0 < U_tol
            @test S1 > S0

            T_bar = logmean.(T_init, T_next)
            bd_tol = T === Float64 ? 1e-12 : convert(T, 1e-4)
            @test minimum(T_bar) >= T_min - bd_tol
            @test maximum(T_bar) <= T_max + bd_tol
            @test all(T_next .>= T_init .* exp.(-T_init ./ T_min))
            @test maximum(abs.(T_next .- T_init)) > convert(T, 1e-3)
        end

        # Must-fail control: arithmetic-midpoint Crank-Nicolson at dt = 100 gives T < -1
        dt_huge = convert(T, 100.0)
        C_diag = Diagonal(c_unit)
        T_cn = (C_diag + convert(T, 0.5) * dt_huge * L_unit) \
               ((C_diag - convert(T, 0.5) * dt_huge * L_unit) * T_init)
        @test minimum(T_cn) < -one(T)

        # Must-fail control: dropping backtracking fails convergence at dt = 1e4 on T_blob/T_bg = 100
        T_nobt = copy(T_init)
        res_nobt = logmean_heat_step!(
            T_nobt, T_init, m_unit, L_unit, convert(T, 1e4);
            gamma = gamma, kappa = one(T), backtrack = false, workspace = ws)
        @test !res_nobt.converged
        @test T_nobt == T_init

        # Heterogeneous non-unit m, mu, kappa, and weighted L
        m_het = convert.(T, [0.7, 1.3, 2.1, 0.9, 1.8, 1.1, 2.4, 0.8])
        mu_het = convert.(T, [0.5, 0.8, 1.2, 0.9, 1.4, 0.7, 1.1, 0.6])
        L_het = _mt4_chain_laplacian(T, n; weights = [0.6, 1.4, 0.9, 2.1, 0.7, 1.3, 1.1])
        kap_het = convert(T, 2.3)
        c_het = (mu_het .* m_het) ./ (gamma - one(T))
        U0_h = dot(c_het, T_init)
        S0_h = sum(c_het .* log.(T_init))
        res_h = logmean_heat_step!(
            T_next, T_init, m_het, L_het, convert(T, 5.0);
            mu = mu_het, gamma = gamma, kappa = kap_het, workspace = ws)
        @test res_h.converged
        @test abs(dot(c_het, T_next) - U0_h) / U0_h <
              (T === Float64 ? 1e-12 : convert(T, 1e-4))
        @test sum(c_het .* log.(T_next)) > S0_h
        T_bar_h = logmean.(T_init, T_next)
        @test minimum(T_bar_h) >= T_min - (T === Float64 ? 1e-12 : convert(T, 1e-4))
        @test maximum(T_bar_h) <= T_max + (T === Float64 ? 1e-12 : convert(T, 1e-4))

        # kappa == 0 leaves state unchanged with 0 iterations
        T_k0 = zeros(T, n)
        res_k0 = logmean_heat_step!(
            T_k0, T_init, m_unit, L_unit, one(T); kappa = zero(T), workspace = ws)
        @test res_k0.converged
        @test res_k0.iterations == 0
        @test T_k0 == T_init

        # Scale invariance across T, m, and kappa + non-default gamma != 5/3 + reltol != 0
        T_s_lo = convert(T, T === Float64 ? 1e-12 : 1.0f-8) .* T_init
        T_s_lo_out = similar(T_s_lo)
        r_s_lo = logmean_heat_step!(
            T_s_lo_out, T_s_lo, m_unit, L_unit, convert(T, 100.0); workspace = ws)
        @test r_s_lo.converged && r_s_lo.iterations > 0
        @test norm(T_s_lo_out .- T_s_lo) / norm(T_s_lo) > convert(T, 0.5)
        @test abs(dot(c_unit, T_s_lo_out) - dot(c_unit, T_s_lo)) / dot(c_unit, T_s_lo) <
              (T === Float64 ? 1e-12 : convert(T, 1e-3))

        T_mk_out = similar(T_init)
        r_mk = logmean_heat_step!(
            T_mk_out, T_init, fill(convert(T, 1e-8), n), L_unit, one(T);
            kappa = convert(T, 1e-8), workspace = ws)
        @test r_mk.converged && r_mk.iterations > 0
        @test norm(T_mk_out .- T_init) / norm(T_init) > convert(T, 0.5)

        T_mhi_out = similar(T_init)
        r_mhi = logmean_heat_step!(
            T_mhi_out, T_init, fill(convert(T, 1e4), n), L_unit, convert(T, 100.0); workspace = ws)
        @test r_mhi.converged && r_mhi.iterations > 0

        T_big_scale = T === Float64 ? 1e160 : 1.0f20
        T_s_hi = T_big_scale .* T_init
        T_s_hi_out = similar(T_s_hi)
        r_s_hi = logmean_heat_step!(
            T_s_hi_out, T_s_hi, m_unit, L_unit, convert(T, 100.0); workspace = ws)
        @test r_s_hi.converged && r_s_hi.iterations > 0

        # Non-default gamma = 1.4 (distinct from 5/3) and reltol != 0
        gamma_14 = convert(T, 1.4)
        c_14 = m_unit ./ (gamma_14 - one(T))
        T_g14 = similar(T_init)
        T_g53 = similar(T_init)
        r_g14 = logmean_heat_step!(
            T_g14, T_init, m_unit, L_unit, one(T); gamma = gamma_14, workspace = ws)
        r_g53 = logmean_heat_step!(
            T_g53, T_init, m_unit, L_unit, one(T); gamma = gamma, workspace = ws)
        @test r_g14.converged && r_g53.converged
        @test abs(dot(c_14, T_g14) - dot(c_14, T_init)) / dot(c_14, T_init) <
              (T === Float64 ? 1e-12 : convert(T, 1e-4))
        @test norm(T_g14 .- T_g53) / norm(T_g53) > convert(T, 1e-2)

        T_rt = similar(T_init)
        r_rt = logmean_heat_step!(
            T_rt, T_init, m_unit, L_unit, one(T);
            abstol = zero(T), reltol = T === Float64 ? 1e-8 : 1.0f-4, workspace = ws)
        @test r_rt.converged && r_rt.iterations > 0

        # Scale-invariant Laplacian guard rejects small-scale invalid matrices
        L_small_bad = convert(T, 1e-8) .* copy(L_unit)
        L_small_bad[1, 1] += convert(T, 1e-8)
        @test_throws r"^ArgumentError: logmean_heat_step!: L must have zero row sums" logmean_heat_step!(
            T_next, T_init, m_unit, L_small_bad, convert(T, 1e8))
        L_asym_sm = convert.(T, [1e-6 -1e-6; 0.0 0.0])
        @test_throws r"^ArgumentError: logmean_heat_step!: L must be symmetric" logmean_heat_step!(
            zeros(T, 2), convert.(T, [1.0, 100.0]), ones(T, 2), L_asym_sm, convert(T, 1e6))

        # Precision mismatch throws ArgumentError (not MethodError)
        OtherT = T === Float64 ? Float32 : Float64
        @test_throws r"^ArgumentError: logmean_heat_step!: T_next element type" logmean_heat_step!(
            zeros(OtherT, n), T_init, m_unit, L_unit, one(T))
        @test_throws r"^ArgumentError: logmean_heat_step!: workspace element type" logmean_heat_step!(
            T_next, T_init, m_unit, L_unit, one(T); workspace = LogMeanHeatWorkspace(n, OtherT))

        # Non-convergent Newton returns failure status without mutating caller's previous or output state
        T_prev_snap = copy(T_init)
        T_out_snap = fill(convert(T, 42.0), n)
        res_fail = logmean_heat_step!(
            T_out_snap, T_prev_snap, m_unit, L_unit, convert(T, 100.0);
            maxiter = 1, workspace = ws)
        @test !res_fail.converged
        @test res_fail.status == GeometricSolvers.MAXITERS
        @test T_prev_snap == T_init
        @test all(==(convert(T, 42.0)), T_out_snap)

        # Edge guards
        for bad_val in (zero(T), -one(T), convert(T, NaN), convert(T, Inf))
            T_bad = copy(T_init)
            T_bad[3] = bad_val
            @test_throws r"^ArgumentError: logmean_heat_step!: T_prev" logmean_heat_step!(
                T_next, T_bad, m_unit, L_unit, one(T))
            m_bad = copy(m_unit)
            m_bad[2] = bad_val
            @test_throws r"^ArgumentError: logmean_heat_step!: m" logmean_heat_step!(
                T_next, T_init, m_bad, L_unit, one(T))
        end
        for bad_dt in (zero(T), -one(T), convert(T, NaN), convert(T, Inf), true)
            @test_throws r"^ArgumentError: logmean_heat_step!: dt" logmean_heat_step!(
                T_next, T_init, m_unit, L_unit, bad_dt)
        end
        @test_throws r"^ArgumentError: logmean_heat_step!: gamma" logmean_heat_step!(
            T_next, T_init, m_unit, L_unit, one(T); gamma = one(T))
        @test_throws r"^ArgumentError: logmean_heat_step!: kappa" logmean_heat_step!(
            T_next, T_init, m_unit, L_unit, one(T); kappa = -one(T))
        @test_throws r"^ArgumentError: logmean_heat_step!: maxiter" logmean_heat_step!(
            T_next, T_init, m_unit, L_unit, one(T); maxiter = 0)
        @test_throws r"^ArgumentError: logmean_heat_step!: maxiter" logmean_heat_step!(
            T_next, T_init, m_unit, L_unit, one(T); maxiter = true)
        mu_bad = copy(mu_het)
        mu_bad[1] = zero(T)
        @test_throws r"^ArgumentError: logmean_heat_step!: mu" logmean_heat_step!(
            T_next, T_init, m_unit, L_unit, one(T); mu = mu_bad)
        L_asym = copy(L_unit)
        L_asym[1, 1] += one(T)
        L_asym[1, 2] -= one(T)
        @test_throws r"^ArgumentError: logmean_heat_step!: L must be symmetric" logmean_heat_step!(
            T_next, T_init, m_unit, L_asym, one(T))
        L_pos_off = copy(L_unit)
        L_pos_off[1, 1] -= convert(T, 2)
        L_pos_off[2, 2] -= convert(T, 2)
        L_pos_off[1, 2] = one(T)
        L_pos_off[2, 1] = one(T)
        @test_throws r"^ArgumentError: logmean_heat_step!: L must have non-positive off-diagonal" logmean_heat_step!(
            T_next, T_init, m_unit, L_pos_off, one(T))
        L_bad_row = copy(L_unit)
        L_bad_row[1, 1] += one(T)
        @test_throws r"^ArgumentError: logmean_heat_step!: L must have zero row sums" logmean_heat_step!(
            T_next, T_init, m_unit, L_bad_row, one(T))
        @test_throws r"^DimensionMismatch: logmean_heat_step!: T_next has length" logmean_heat_step!(
            zeros(T, n - 1), T_init, m_unit, L_unit, one(T))
        @test_throws r"^DimensionMismatch: logmean_heat_step!: workspace has length" logmean_heat_step!(
            T_next, T_init, m_unit, L_unit, one(T); workspace = LogMeanHeatWorkspace(n + 1, T))
        @test_throws r"^ArgumentError: logmean_heat_step!: .* 1-based indexing" logmean_heat_step!(
            _MT4OffsetVec(copy(T_init)), T_init, m_unit, L_unit, one(T))
    end
end

# ---------------------------------------------------------------------------
# 3. dual_mass_heat_step! & entropy-Hessian / boundary-barrier asymmetry (Prop. 7.4)
# ---------------------------------------------------------------------------

@testset "dual_mass_heat_step!: Prop. 7.4 dual solver, laws, ForwardDiff Jacobian, barrier" begin
    for T in (Float64, Float32)
        n = 6
        gamma = convert(T, 5) / convert(T, 3)
        gm1 = gamma - one(T)
        m_prev = convert.(T, [0.4, 1.8, 3.5, 2.2, 0.9, 0.5])
        T_prev = convert.(T, [1.2, 4.5, 18.0, 9.0, 2.5, 1.0])
        mu = convert.(T, [0.8, 1.1, 1.3, 0.9, 1.2, 0.7])
        R_cells = convert.(T, [9.6, 9.8, 10.0, 10.2, 10.4, 10.6])
        L = _mt4_chain_laplacian(T, n; weights = [0.7, 1.2, 1.5, 0.9, 1.1])

        V_cells = T[(R_cells[i]^(convert(T, 2) - convert(T, 2) * gamma)) / gm1 for i in 1:n]
        u_prev = (m_prev .* T_prev) ./ gm1
        st_prev = T[(m_prev[i] / gm1) * log(u_prev[i] / (V_cells[i] * m_prev[i]^gamma))
                    for i in 1:n]
        M0 = dot(mu, m_prev)
        U0 = dot(mu, u_prev)
        S0 = dot(mu, st_prev)

        ws = DualMassHeatWorkspace(n, T)
        m_next = similar(m_prev)
        T_next = similar(T_prev)

        # Test both :fickian (including dense-blob kappa < D * n / (gamma - 1)^2) and :diagonal
        for (cc, D_val, kap_val, dt_val) in (
            (:fickian, 0.4, 0.05, 0.3),
            (:fickian, 0.5, 0.8, 5.0),
            (:diagonal, 0.3, 0.6, 0.5)
        )
            res = dual_mass_heat_step!(
                m_next, T_next, m_prev, T_prev, L, convert(T, dt_val);
                D = convert(T, D_val), kappa = convert(T, kap_val),
                mu = mu, R = R_cells, gamma = gamma,
                cross_coupling = cc, workspace = ws)
            @test eltype(m_next) === T
            @test eltype(T_next) === T
            @test res.converged
            @test res.status == GeometricSolvers.SUCCESS
            @test res.min_m_iterate > zero(T)
            @test res.min_T_iterate > zero(T)
            @test all(m_next .> zero(T))
            @test all(T_next .> zero(T))

            u_next = (m_next .* T_next) ./ gm1
            st_next = T[(m_next[i] / gm1) * log(u_next[i] / (V_cells[i] * m_next[i]^gamma))
                        for i in 1:n]
            M1 = dot(mu, m_next)
            U1 = dot(mu, u_next)
            S1 = dot(mu, st_next)
            tol_cons = T === Float64 ? 1e-12 : convert(T, 2e-4)
            @test abs(M1 - M0) / M0 < tol_cons
            @test abs(U1 - U0) / U0 < tol_cons
            @test S1 > S0
            @test norm(m_next .- m_prev) > convert(T, 1e-4)
            @test norm(T_next .- T_prev) > convert(T, 1e-3)
        end

        # Pure heat limit (D = 0) agrees with logmean_heat_step!
        m_d0 = similar(m_prev)
        T_d0 = similar(T_prev)
        res_d0 = dual_mass_heat_step!(
            m_d0, T_d0, m_prev, T_prev, L, convert(T, 0.4);
            D = zero(T), kappa = convert(T, 0.7), mu = mu, R = R_cells,
            gamma = gamma, cross_coupling = :fickian, workspace = ws)
        @test res_d0.converged
        @test norm(m_d0 .- m_prev) <=
              (T === Float64 ? 1e-12 : convert(T, 1e-5)) * norm(m_prev)
        T_lm = similar(T_prev)
        res_lm = logmean_heat_step!(
            T_lm, T_prev, m_prev, L, convert(T, 0.4);
            mu = mu, gamma = gamma, kappa = convert(T, 0.7))
        @test res_lm.converged
        @test norm(T_d0 .- T_lm) <= (T === Float64 ? 1e-11 : convert(T, 5e-5)) * norm(T_lm)

        # Analytic dual Jacobian vs ForwardDiff to 8 * eps(T) (scaled by opnorm)
        for cc in (:fickian, :diagonal)
            dt_j = convert(T, 0.25)
            D_j = convert(T, 0.35)
            kap_j = convert(T, 0.2)
            y0 = Vector{T}(undef, 2 * n)
            Magnetohydrodynamics._dual_primal_to_vars!(
                y0, m_prev, T_prev, R_cells, gamma)
            # Perturb away from initial point so dg_internal_energy is non-coincident
            rng_j = MersenneTwister(41)
            y_eval = y0 .+
                     convert(T, 0.08) .* T[convert(T, randn(rng_j)) for _ in 1:(2 * n)]
            F_an = Vector{T}(undef, 2 * n)
            J_an = Matrix{T}(undef, 2 * n, 2 * n)
            Magnetohydrodynamics._dual_mh_residual_and_jacobian!(
                F_an, J_an, y_eval, m_prev, T_prev, st_prev, R_cells, V_cells, mu, L,
                dt_j, D_j, kap_j, gamma, cc, ws)
            J_ad = ForwardDiff.jacobian(
                y -> _mt4_dual_mh_residual_generic(
                    y, m_prev, T_prev, st_prev, R_cells, V_cells, mu, L,
                    dt_j, D_j, kap_j, gamma, cc),
                y_eval)
            @test norm(J_an .- J_ad) <= 8 * eps(T) * max(opnorm(J_ad, 2), one(T))
        end

        # Soret-dip tests verify intermediate iterate tracking for both min_m and min_T
        m_uni = ones(T, n)
        T_grad = convert.(T, [1.0, 1.0, 20.0, 20.0, 1.0, 1.0])
        mo_dm = similar(m_uni)
        To_dm = similar(T_grad)
        r_dm = dual_mass_heat_step!(
            mo_dm, To_dm, m_uni, T_grad, L, convert(T, 0.3);
            D = convert(T, 0.5), kappa = convert(T, 0.1), cross_coupling = :fickian, workspace = ws)
        @test r_dm.converged
        @test r_dm.min_m_iterate > zero(T)
        @test r_dm.min_m_iterate < minimum(m_uni)
        @test r_dm.min_m_iterate <= minimum(mo_dm)

        m_grad = convert.(T, [0.5, 0.5, 5.0, 5.0, 0.5, 0.5])
        T_uni = fill(convert(T, 2.0), n)
        mo_dT = similar(m_grad)
        To_dT = similar(T_uni)
        r_dT = dual_mass_heat_step!(
            mo_dT, To_dT, m_grad, T_uni, L, convert(T, 0.3);
            D = convert(T, 0.5), kappa = convert(T, 0.05), cross_coupling = :fickian, workspace = ws)
        @test r_dT.converged
        @test r_dT.min_T_iterate > zero(T)
        @test r_dT.min_T_iterate < minimum(T_uni)
        @test r_dT.min_T_iterate <= minimum(To_dT)

        # Scale invariance across (m, T), T-only, and extreme scales + gamma = 1.4, reltol != 0, backtrack = false
        scales_both = T === Float64 ? (1e-8, 1e8, 1e160) : (1.0f-8, 1.0f8)
        for s_val in scales_both
            ms = convert(T, s_val) .* m_prev
            Ts = convert(T, s_val) .* T_prev
            mos = similar(ms)
            Tos = similar(Ts)
            rs = dual_mass_heat_step!(mos, Tos, ms, Ts, L, convert(T, 0.5); workspace = ws)
            @test rs.converged && rs.iterations > 0
            @test all(mos .> zero(T)) && all(Tos .> zero(T))
            @test abs(sum(mos) - sum(ms)) / sum(ms) <
                  (T === Float64 ? 1e-12 : convert(T, 2e-4))
        end
        T_tiny_scale = T === Float64 ? 1e-160 : 1.0f-20
        r_tt = dual_mass_heat_step!(
            similar(m_prev), similar(T_prev), m_prev, T_tiny_scale .* T_prev, L, convert(T, 0.3);
            D = convert(T, 0.4), kappa = convert(T, 0.2), workspace = ws)
        @test r_tt.converged && r_tt.iterations > 0

        # Non-default gamma = 1.4 (distinct from 5/3), reltol != 0, and backtrack = false
        gamma_14 = convert(T, 1.4)
        mo_14 = similar(m_prev)
        To_14 = similar(T_prev)
        mo_53 = similar(m_prev)
        To_53 = similar(T_prev)
        r_d14 = dual_mass_heat_step!(
            mo_14, To_14, m_prev, T_prev, L, convert(T, 0.3);
            D = convert(T, 0.4), kappa = convert(T, 0.3), gamma = gamma_14, workspace = ws)
        r_d53 = dual_mass_heat_step!(
            mo_53, To_53, m_prev, T_prev, L, convert(T, 0.3);
            D = convert(T, 0.4), kappa = convert(T, 0.3), gamma = gamma, workspace = ws)
        @test r_d14.converged && r_d53.converged
        @test norm(To_14 .- To_53) / norm(To_53) > convert(T, 1e-2)

        mo_rt = similar(m_prev)
        To_rt = similar(T_prev)
        r_drt = dual_mass_heat_step!(
            mo_rt, To_rt, m_prev, T_prev, L, convert(T, 0.3);
            abstol = zero(T), reltol = T === Float64 ? 1e-8 : 1.0f-4, workspace = ws)
        @test r_drt.converged && r_drt.iterations > 0

        mo_nb = similar(m_prev)
        To_nb = similar(T_prev)
        r_dnb = dual_mass_heat_step!(
            mo_nb, To_nb, m_prev, T_prev, L, convert(T, 0.3);
            D = convert(T, 0.4), kappa = convert(T, 0.3), backtrack = false, workspace = ws)
        @test r_dnb.converged
        @test norm(To_nb .- To_53) <=
              (T === Float64 ? 1e-11 : convert(T, 1e-4)) * norm(To_53)

        # Output aliasing m_next === T_next throws ArgumentError; swapped D=0, kappa=0 aliases cleanly
        buf_al = similar(m_prev)
        @test_throws r"^ArgumentError: dual_mass_heat_step!: m_next and T_next" dual_mass_heat_step!(
            buf_al, buf_al, m_prev, T_prev, L, convert(T, 0.3))
        ma_sw = copy(m_prev)
        Ta_sw = copy(T_prev)
        r_sw = dual_mass_heat_step!(
            Ta_sw, ma_sw, ma_sw, Ta_sw, L, one(T); D = zero(T), kappa = zero(T), workspace = ws)
        @test r_sw.converged && ma_sw == T_prev && Ta_sw == m_prev

        # Precision mismatch throws ArgumentError (not MethodError)
        OtherT = T === Float64 ? Float32 : Float64
        @test_throws r"^ArgumentError: dual_mass_heat_step!: m_next element type" dual_mass_heat_step!(
            zeros(OtherT, n), T_next, m_prev, T_prev, L, convert(T, 0.3))
        @test_throws r"^ArgumentError: dual_mass_heat_step!: workspace element type" dual_mass_heat_step!(
            m_next, T_next, m_prev, T_prev, L, convert(T, 0.3);
            workspace = DualMassHeatWorkspace(n, OtherT))

        # Proposition 7.4 (1) & (2): entropy-Hessian concavity & boundary barrier asymmetry
        m_pt = convert(T, 2.0)
        u_pt = convert(T, 5.0)
        V_pt = convert(T, 1.3)
        st_fn(mm, uu) = (mm / gm1) * (log(uu) - log(V_pt) - gamma * log(mm))
        H_ad = ForwardDiff.hessian(v -> -st_fn(v[1], v[2]), T[m_pt, u_pt])
        @test H_ad[1, 1] > zero(T)
        @test H_ad[2, 2] > zero(T)
        @test isapprox(H_ad[1, 1], gamma / (gm1 * m_pt); rtol = 8 * eps(T))
        @test isapprox(H_ad[2, 2], m_pt / (gm1 * u_pt^2); rtol = 8 * eps(T))
        @test isapprox(H_ad[1, 2], -one(T) / (gm1 * u_pt); rtol = 8 * eps(T))
        det_H = H_ad[1, 1] * H_ad[2, 2] - H_ad[1, 2]^2
        @test det_H > zero(T)
        @test isapprox(det_H, one(T) / (gm1 * u_pt^2); rtol = 16 * eps(T))

        # As u -> 0+ at fixed m > 0: stilde -> -Inf
        u_tiny = T === Float64 ? 1e-100 : 1.0f-30
        @test st_fn(m_pt, u_tiny) < (T === Float64 ? -500.0 : -150.0f0)

        # As m -> 0+ at fixed u > 0: stilde -> 0 (finite), d(stilde)/dm = -mu_ch/T -> +Inf
        m_tiny = T === Float64 ? 1e-30 : 1.0f-20
        @test abs(st_fn(m_tiny, u_pt)) < (T === Float64 ? 1e-25 : 1.0f-15)
        dst_dm = ForwardDiff.derivative(mm -> st_fn(mm, u_pt), m_tiny)
        @test dst_dm > convert(T, 100.0)

        # Non-convergent Newton returns failure status without mutating caller's state
        m_snap = fill(convert(T, 7.0), n)
        T_snap = fill(convert(T, 9.0), n)
        m_in_snap = copy(m_prev)
        T_in_snap = copy(T_prev)
        res_fail = dual_mass_heat_step!(
            m_snap, T_snap, m_in_snap, T_in_snap, L, convert(T, 5.0);
            D = convert(T, 0.5), kappa = convert(T, 0.5), mu = mu, R = R_cells,
            maxiter = 1, workspace = ws)
        @test !res_fail.converged
        @test res_fail.status == GeometricSolvers.MAXITERS
        @test m_in_snap == m_prev
        @test T_in_snap == T_prev
        @test all(==(convert(T, 7.0)), m_snap)
        @test all(==(convert(T, 9.0)), T_snap)

        # D = 0, kappa = 0 leaves state unchanged with 0 iterations
        m_z = zeros(T, n)
        T_z = zeros(T, n)
        res_z = dual_mass_heat_step!(
            m_z, T_z, m_prev, T_prev, L, one(T); D = zero(T), kappa = zero(T), workspace = ws)
        @test res_z.converged
        @test res_z.iterations == 0
        @test m_z == m_prev && T_z == T_prev

        # Edge guards
        for bad_val in (zero(T), -one(T), convert(T, NaN), convert(T, Inf))
            m_bad = copy(m_prev)
            m_bad[2] = bad_val
            @test_throws r"^ArgumentError: dual_mass_heat_step!: m_prev" dual_mass_heat_step!(
                m_next, T_next, m_bad, T_prev, L, one(T))
            T_bad = copy(T_prev)
            T_bad[3] = bad_val
            @test_throws r"^ArgumentError: dual_mass_heat_step!: T_prev" dual_mass_heat_step!(
                m_next, T_next, m_prev, T_bad, L, one(T))
        end
        for bad_dt in (zero(T), -one(T), convert(T, NaN), convert(T, Inf), true)
            @test_throws r"^ArgumentError: dual_mass_heat_step!: dt" dual_mass_heat_step!(
                m_next, T_next, m_prev, T_prev, L, bad_dt)
        end
        @test_throws r"^ArgumentError: dual_mass_heat_step!: D" dual_mass_heat_step!(
            m_next, T_next, m_prev, T_prev, L, one(T); D = -one(T))
        @test_throws r"^ArgumentError: dual_mass_heat_step!: kappa" dual_mass_heat_step!(
            m_next, T_next, m_prev, T_prev, L, one(T); kappa = -one(T))
        @test_throws r"^ArgumentError: dual_mass_heat_step!: cross_coupling" dual_mass_heat_step!(
            m_next, T_next, m_prev, T_prev, L, one(T); cross_coupling = :bogus)
        R_bad = copy(R_cells)
        R_bad[1] = zero(T)
        @test_throws r"^ArgumentError: dual_mass_heat_step!: R" dual_mass_heat_step!(
            m_next, T_next, m_prev, T_prev, L, one(T); R = R_bad)
        @test_throws r"^DimensionMismatch: dual_mass_heat_step!: m_next has length" dual_mass_heat_step!(
            zeros(T, n - 1), T_next, m_prev, T_prev, L, one(T))
        @test_throws r"^DimensionMismatch: dual_mass_heat_step!: workspace has length" dual_mass_heat_step!(
            m_next, T_next, m_prev, T_prev, L, one(T);
            workspace = DualMassHeatWorkspace(n + 1, T))
    end
end

# ---------------------------------------------------------------------------
# 4. Zero-allocation warm substeps on matching buffers (Float64 & Float32)
# ---------------------------------------------------------------------------

@testset "Zero-allocation warm substeps (Float64 & Float32)" begin
    if Base.JLOptions().check_bounds != 1
        # Control: allocation helper sees an allocation
        @test _mt4_alloc1(collect, 1:8) > 0

        for T in (Float64, Float32)
            mR, mZ = _mt4_meshes(T, 4, 4)
            dt = convert(T, 0.05)

            # 1. viscous_substep!
            mod_v = MetriplecticMHDPotential(
                mR, mZ, 2; dissipation = JorekViscosity(convert(T, 0.08)))
            u0_v = _mt4_blob_state(mod_v; phi0 = convert(T, 0.06))
            u1_v = similar(u0_v)
            f_visc = (un, m, up, d) -> viscous_substep!(
                un, m, up, d; cg_maxiter = 4, rayleigh_ritz = true)
            @test _mt4_alloc4(f_visc, u1_v, mod_v, u0_v, dt) == 0

            # 2. logmean_heat_step! with LogMeanHeatWorkspace
            n = 8
            m_u = ones(T, n)
            L_u = _mt4_chain_laplacian(T, n)
            T_in = convert.(T, [1.0, 1.0, 1.0, 100.0, 100.0, 1.0, 1.0, 1.0])
            T_out = similar(T_in)
            ws_lm = LogMeanHeatWorkspace(n, T)
            f_lm = (tn, tp, mv, Lm, d, w) -> logmean_heat_step!(
                tn, tp, mv, Lm, d; workspace = w)
            @test _mt4_alloc6(f_lm, T_out, T_in, m_u, L_u, one(T), ws_lm) == 0

            # 3. dual_mass_heat_step! with DualMassHeatWorkspace
            n6 = 6
            m_p = convert.(T, [0.5, 1.5, 2.5, 2.0, 1.1, 0.7])
            T_p = convert.(T, [1.0, 3.0, 8.0, 5.0, 2.0, 1.2])
            L6 = _mt4_chain_laplacian(T, n6)
            m_o = similar(m_p)
            T_o = similar(T_p)
            ws_dm = DualMassHeatWorkspace(n6, T)
            f_dm = (mo, to, mp, tp, Lm, w) -> dual_mass_heat_step!(
                mo, to, mp, tp, Lm, convert(T, 0.2);
                D = convert(T, 0.3), kappa = convert(T, 0.4), workspace = w)
            @test _mt4_alloc6(f_dm, m_o, T_o, m_p, T_p, L6, ws_dm) == 0

            # 4. MetriplecticStrangSplitting warm step! (both DG diss and viscous_substep = true)
            abstol = T === Float64 ? 1e-13 : 2.0f-6
            pc_v = MetriplecticMHDPreconditioner(mod_v)
            ls_v = GMRES(; maxiter = 100, restart = 50, flexible = true,
                preconditioner = pc_v, forcing = EisenstatWalkerChoice2())
            for use_vs in (false, true)
                meth = MetriplecticStrangSplitting(;
                    viscous_substep = use_vs, cg_maxiter = 4, rayleigh_ritz = true)
                cache_s = init_integrator(
                    mod_v, meth, u0_v, dt; linsolve = ls_v, f_abstol = abstol)
                u_s = copy(u0_v)
                @test _mt4_alloc2(step!, u_s, cache_s) == 0
            end
        end
    end
end

@testset "Overflow, nonpositive mass, underflow, Float16 Laplacian, workspace aliasing, and multi-component decoupling" begin
    for T in (Float64, Float32)
        mR, mZ = _mt4_meshes(T, 4, 4)

        # 1. _add_jorek_heat_quad!: exponent-combined ldexp avoids both uv * uv overflow and dt * eta underflow
        eta_small = T === Float64 ? 1e-20 : 1.0f-10
        dt_small = T === Float64 ? 1e-20 : 1.0f-10
        phi_big_val = T === Float64 ? 1e156 : 1.0f21
        mod_q = MetriplecticMHDPotential(
            mR, mZ, 2; dissipation = JorekViscosity(eta_small))
        u_q0 = _mt4_blob_state(mod_q; phi0 = convert(T, 0.05))
        phibar_big = fill(phi_big_val, size(field_view(u_q0, layout(mod_q), :phi)))
        Q_q = zeros(T, size(mod_q.work.q_buf2))
        Magnetohydrodynamics._add_jorek_heat_quad!(
            Q_q, mod_q, mod_q.dissipation, mod_q.diss_work, phibar_big, dt_small)
        @test all(isfinite, Q_q)
        @test maximum(Q_q) > zero(T)

        # Tiny dt and eta whose product dt * eta underflows to 0 still yield positive representable heating
        eta_tiny = T === Float64 ? ldexp(one(T), -600) : ldexp(one(T), -80)
        dt_tiny = eta_tiny
        phi_huge = T === Float64 ? ldexp(one(T), 450) : ldexp(one(T), 60)
        @test iszero(dt_tiny * eta_tiny)
        mod_qt = MetriplecticMHDPotential(
            mR, mZ, 2; dissipation = JorekViscosity(eta_tiny))
        phibar_huge = fill(phi_huge, size(field_view(u_q0, layout(mod_qt), :phi)))
        Q_qt = zeros(T, size(mod_qt.work.q_buf2))
        Magnetohydrodynamics._add_jorek_heat_quad!(
            Q_qt, mod_qt, mod_qt.dissipation, mod_qt.diss_work, phibar_huge, dt_tiny)
        @test all(isfinite, Q_qt)
        @test maximum(Q_qt) > zero(T)
        if Base.JLOptions().check_bounds != 1
            f_jq = (Qq, md, ds, dw, pb, dt_) -> Magnetohydrodynamics._add_jorek_heat_quad!(
                Qq, md, ds, dw, pb, dt_)
            @test _mt4_alloc6(
                f_jq, Q_qt, mod_qt, mod_qt.dissipation, mod_qt.diss_work, phibar_huge,
                dt_tiny) == 0
        end

        # Non-finite phibar propagates non-finite entries into Q_q rather than skipping
        phibar_nf = fill(convert(T, Inf), size(field_view(u_q0, layout(mod_q), :phi)))
        Q_qnf = zeros(T, size(mod_q.work.q_buf2))
        Magnetohydrodynamics._add_jorek_heat_quad!(
            Q_qnf, mod_q, mod_q.dissipation, mod_q.diss_work, phibar_nf, dt_small)
        @test any(!isfinite, Q_qnf)

        # 2. viscous_substep! & step!: two floatmax(T) phi0 coefficients return NONFINITE (never DomainError)
        mod_v = MetriplecticMHDPotential(
            mR, mZ, 2; dissipation = JorekViscosity(convert(T, 0.05)))
        u_fm = _mt4_blob_state(mod_v; phi0 = convert(T, 0.05))
        phi_fm = field_view(u_fm, layout(mod_v), :phi)
        phi_fm[1, 1] = floatmax(T)
        phi_fm[1, 2] = floatmax(T)
        u_fm_sentinel = fill(convert(T, -7.25), length(u_fm))
        u_fm_out = copy(u_fm_sentinel)
        r_fm = viscous_substep!(u_fm_out, mod_v, u_fm, convert(T, 0.05))
        @test !r_fm.converged
        @test r_fm.status == GeometricSolvers.NONFINITE
        @test u_fm_out == u_fm_sentinel

        # Ideal (no-JOREK) viscous_substep! checks finiteness of mass_solve! output before committing u_next
        mod_noj = MetriplecticMHDPotential(mR, mZ, 2)
        u_noj = _mt4_blob_state(mod_noj; phi0 = convert(T, 0.05))
        big_mf = T === Float64 ? ldexp(one(T), 600) : ldexp(one(T), 80)
        field_view(u_noj, layout(mod_noj), :m) .= big_mf
        field_view(u_noj, layout(mod_noj), :stilde) .= zero(T)
        field_view(u_noj, layout(mod_noj), :phi) .= big_mf
        u_noj_sentinel = fill(convert(T, -3.5), length(u_noj))
        u_noj_out = copy(u_noj_sentinel)
        r_noj = viscous_substep!(u_noj_out, mod_noj, u_noj, convert(T, 0.05))
        @test !r_noj.converged
        @test r_noj.status == GeometricSolvers.NONFINITE
        @test u_noj_out == u_noj_sentinel
        if Base.JLOptions().check_bounds != 1
            f_vs_noj = (uo, md, ui, dt_) -> viscous_substep!(uo, md, ui, dt_)
            @test _mt4_alloc4(f_vs_noj, u_noj_out, mod_noj, u_noj, convert(T, 0.05)) == 0
        end

        # MetriplecticStrangSplitting step! accumulates iterations across stages on stage 2 and stage 3 failure
        ls_lu_st = LUFactorization()
        u_st_ok = _mt4_blob_state(mod_v; phi0 = convert(T, 0.05))
        c_s2 = init_integrator(
            mod_v, MetriplecticStrangSplitting(; viscous_substep = true),
            u_st_ok, convert(T, 0.05); linsolve = ls_lu_st, max_iterations = 1,
            f_abstol = zero(T), f_reltol = zero(T))
        st1_s2_ref = Magnetohydrodynamics._strang_diss_halfstep!(
            copy(u_st_ok), c_s2, u_st_ok, convert(T, 0.025))
        @test st1_s2_ref.code == GeometricSolvers.SUCCESS && st1_s2_ref.iterations > 0
        u_s2 = copy(u_st_ok)
        st_s2 = step!(u_s2, c_s2; throw_on_failure = false)
        @test st_s2.code != GeometricSolvers.SUCCESS
        @test st_s2.iterations == st1_s2_ref.iterations + 1
        @test u_s2 == u_st_ok

        mod_s3 = MetriplecticMHDPotential(
            mR, mZ, 2; dissipation = JorekViscosity(convert(T, 1e-4); order = 2))
        A_T_s3 = T === Float64 ? convert(T, 5.0) : convert(T, 2.0)
        phi0_s3 = T === Float64 ? convert(T, 1e-6) : convert(T, 1e-7)
        u_s3_0 = blob_metriplectic_mhd(
            mod_s3;
            blobs = ((
                convert(T, 10.0), zero(T), convert(T, 0.18), convert(T, 0.5), A_T_s3),),
            phi0 = phi0_s3)
        c_s3 = init_integrator(
            mod_s3, MetriplecticStrangSplitting(; viscous_substep = false),
            u_s3_0, convert(T, 0.05); linsolve = ls_lu_st, max_iterations = 10)
        b1_s3 = copy(u_s3_0)
        b2_s3 = copy(u_s3_0)
        st1_s3_ref = Magnetohydrodynamics._strang_diss_halfstep!(
            b1_s3, c_s3, u_s3_0, convert(T, 0.025))
        st2_s3_ref = Magnetohydrodynamics._strang_rev_step!(
            b2_s3, c_s3, b1_s3, convert(T, 0.05))
        @test st1_s3_ref.code == GeometricSolvers.SUCCESS && st1_s3_ref.iterations > 0
        @test st2_s3_ref.code == GeometricSolvers.SUCCESS && st2_s3_ref.iterations > 0
        u_s3 = copy(u_s3_0)
        st_s3 = step!(u_s3, c_s3; throw_on_failure = false)
        @test st_s3.code == GeometricSolvers.MAXITERS
        @test st_s3.iterations == st1_s3_ref.iterations + st2_s3_ref.iterations + 10
        @test u_s3 == u_s3_0

        pc_v = MetriplecticMHDPreconditioner(mod_v)
        ls_v = GMRES(; maxiter = 100, restart = 50, flexible = true,
            preconditioner = pc_v, forcing = EisenstatWalkerChoice2())
        u_ok = _mt4_blob_state(mod_v; phi0 = convert(T, 0.05))
        c_vs = init_integrator(
            mod_v, MetriplecticStrangSplitting(; viscous_substep = true),
            u_ok, convert(T, 0.05); linsolve = ls_v)
        u_fm_step = copy(u_fm)
        st_fm = step!(u_fm_step, c_vs; throw_on_failure = false)
        @test st_fm.code == GeometricSolvers.NONFINITE
        @test u_fm_step == u_fm

        # 3. MetriplecticStrangSplitting(viscous_substep = true) + throw_on_failure = false on nonpositive mass:
        #    returns NONFINITE without mutating u, while standalone viscous_substep! throws ArgumentError.
        u_negm = copy(u_ok)
        field_view(u_negm, layout(mod_v), :m) .= -one(T)
        u_negm_orig = copy(u_negm)
        st_negm = step!(u_negm, c_vs; throw_on_failure = false)
        @test st_negm.code == GeometricSolvers.NONFINITE
        @test u_negm == u_negm_orig
        r_negm_int = integrate!(u_negm, c_vs, 2; throw_on_failure = false)
        @test !r_negm_int.converged
        @test r_negm_int.status.code == GeometricSolvers.NONFINITE
        @test r_negm_int.steps == 0
        @test u_negm == u_negm_orig
        @test_throws r"^step!: first dissipative half-step failed" step!(
            u_negm, c_vs; throw_on_failure = true)
        @test u_negm == u_negm_orig
        @test_throws r"^ArgumentError: viscous_substep!: density m" viscous_substep!(
            copy(u_negm), mod_v, u_negm, convert(T, 0.05))

        # 4. Positive nonzero kappa / D that underflow to zero in T are rejected; explicit zero accepted
        L2 = T[1 -1; -1 1]
        T2 = T[1, 2]
        m2 = ones(T, 2)
        T2_out = zeros(T, 2)
        m2_out = zeros(T, 2)
        underflow_val = T === Float32 ? 2.0^-150 : big"1e-400"
        @test_throws r"^ArgumentError: logmean_heat_step!: kappa" logmean_heat_step!(
            T2_out, T2, m2, L2, one(T); kappa = underflow_val)
        @test_throws r"^ArgumentError: dual_mass_heat_step!: D" dual_mass_heat_step!(
            m2_out, T2_out, m2, T2, L2, one(T); D = underflow_val, kappa = zero(T))
        @test_throws r"^ArgumentError: dual_mass_heat_step!: kappa" dual_mass_heat_step!(
            m2_out, T2_out, m2, T2, L2, one(T); D = zero(T), kappa = underflow_val)
        r_k0 = logmean_heat_step!(T2_out, T2, m2, L2, one(T); kappa = 0)
        @test r_k0.converged && r_k0.iterations == 0 && T2_out == T2
        r_d0 = dual_mass_heat_step!(
            m2_out, T2_out, m2, T2, L2, one(T); D = 0, kappa = 0)
        @test r_d0.converged && r_d0.iterations == 0 && m2_out == m2 && T2_out == T2

        # 5. Workspace aliasing rejected without modifying caller outputs; caller aliasing preserved
        ws_lm2 = LogMeanHeatWorkspace(2, T)
        ws_lm2.T_cur .= T[9, 10]
        @test_throws r"^ArgumentError: logmean_heat_step!: T_next must not alias workspace\.T_cur" logmean_heat_step!(
            ws_lm2.T_cur, T2, m2, L2, one(T); workspace = ws_lm2)
        @test ws_lm2.T_cur == T[9, 10]
        @test_throws r"^ArgumentError: logmean_heat_step!: T_next must not alias workspace\.J" logmean_heat_step!(
            view(ws_lm2.J, :, 1), T2, m2, L2, one(T); workspace = ws_lm2)
        T_ip = copy(T2)
        r_ip = logmean_heat_step!(T_ip, T_ip, m2, L2, one(T); workspace = ws_lm2)
        @test r_ip.converged && T_ip[1] > T2[1] && T_ip[2] < T2[2]

        ws_dm2 = DualMassHeatWorkspace(2, T)
        ws_dm2.m_cur .= T[7, 8]
        T_guard = T[3, 4]
        @test_throws r"^ArgumentError: dual_mass_heat_step!: m_next must not alias workspace\.m_cur" dual_mass_heat_step!(
            ws_dm2.m_cur, T_guard, m2, T2, L2, one(T); workspace = ws_dm2)
        @test ws_dm2.m_cur == T[7, 8] && T_guard == T[3, 4]
        @test_throws r"^ArgumentError: dual_mass_heat_step!: T_next must not alias workspace\.y" dual_mass_heat_step!(
            copy(T_guard), view(ws_dm2.y, 1:2), m2, T2, L2, one(T); workspace = ws_dm2)
        m_sw = T[1, 1.5]
        T_sw = T[2, 3]
        r_sw = dual_mass_heat_step!(
            T_sw, m_sw, m_sw, T_sw, L2, convert(T, 0.5); workspace = ws_dm2)
        @test r_sw.converged

        # 6. Disconnected multi-scale components (2^60 or 2^30 vs 1.0): decoupled exact solve, zero leakage
        w_hi = T === Float64 ? ldexp(one(T), 60) : ldexp(one(T), 30)
        L_disc = T[w_hi -w_hi 0 0; -w_hi w_hi 0 0; 0 0 1 -1; 0 0 -1 1]
        Tp_disc = T[1, 1, 1, 2]
        mp_disc = ones(T, 4)
        T_ref2 = zeros(T, 2)
        r_ref2 = logmean_heat_step!(
            T_ref2, T[1, 2], ones(T, 2), L2, one(T);
            gamma = convert(T, 2), kappa = one(T))
        @test r_ref2.converged

        T_lm_d = zeros(T, 4)
        ws_lm4 = LogMeanHeatWorkspace(4, T)
        r_lm_d = logmean_heat_step!(
            T_lm_d, Tp_disc, mp_disc, L_disc, one(T);
            gamma = convert(T, 2), kappa = one(T), workspace = ws_lm4)
        @test r_lm_d.converged
        @test r_lm_d.iterations > 0
        @test T_lm_d[1:2] == T[1, 1]
        @test isapprox(T_lm_d[3:4], T_ref2; rtol = 8 * eps(T))
        @test isapprox(sum(T_lm_d[3:4]), convert(T, 3); rtol = T === Float64 ? 1e-13 :
                                                               1.0f-5)

        m_dm_d = zeros(T, 4)
        T_dm_d = zeros(T, 4)
        ws_dm4 = DualMassHeatWorkspace(4, T)
        r_dm_d = dual_mass_heat_step!(
            m_dm_d, T_dm_d, mp_disc, Tp_disc, L_disc, one(T);
            D = zero(T), gamma = convert(T, 2), kappa = one(T), workspace = ws_dm4)
        @test r_dm_d.converged
        @test r_dm_d.iterations > 0
        @test T_dm_d[1:2] == T[1, 1]
        @test isapprox(T_dm_d[3:4], T_ref2; rtol = T === Float64 ? 1e-12 : 1.0f-4)
        @test isapprox(sum(m_dm_d[1:2] .* T_dm_d[1:2]), convert(T, 2);
            rtol = T === Float64 ? 1e-13 : 1.0f-5)
        @test isapprox(sum(m_dm_d[3:4] .* T_dm_d[3:4]), convert(T, 3);
            rtol = T === Float64 ? 1e-13 : 1.0f-5)

        # Connected 3-cell extreme contrast (w_hi vs 1.0): logmean returns !converged without
        # mutating caller state; dual_mass_heat_step! replaces the stiff row + equilibrates rows
        # to converge accurately to the exact BigFloat w_hi -> Inf limit across all permutations.
        L_conn3 = T[w_hi -w_hi 0; -w_hi (w_hi + one(T)) -one(T); 0 -one(T) one(T)]
        T_c3_in = T[1, 1, 2]
        T_c3_lm = fill(convert(T, -9), 3)
        r_c3_lm = logmean_heat_step!(
            T_c3_lm, T_c3_in, ones(T, 3), L_conn3, one(T);
            gamma = convert(T, 2), kappa = one(T))
        @test !r_c3_lm.converged
        @test T_c3_lm == fill(convert(T, -9), 3)

        # Independent 256-bit BigFloat limit for (2 - 2*Ta) + logmean(2, 4 - 2*Ta) - logmean(1, Ta) = 0
        T_c3_ref = convert.(T, [1.2829185874401265, 1.2829185874401265, 1.434162825119747])
        for perm_c3 in ([1, 2, 3], [3, 1, 2], [1, 3, 2])
            Lp_c3 = L_conn3[perm_c3, perm_c3]
            Tp_c3 = T_c3_in[perm_c3]
            m_c3_dm = zeros(T, 3)
            T_c3_dm = zeros(T, 3)
            r_c3_dm = dual_mass_heat_step!(
                m_c3_dm, T_c3_dm, ones(T, 3), Tp_c3, Lp_c3, one(T);
                D = zero(T), gamma = convert(T, 2), kappa = one(T))
            @test r_c3_dm.converged && r_c3_dm.status == GeometricSolvers.SUCCESS
            @test isapprox(sum(m_c3_dm .* T_c3_dm), convert(T, 4);
                rtol = T === Float64 ? 1e-12 : 1.0f-4)
            @test isapprox(T_c3_dm, T_c3_ref[perm_c3];
                rtol = T === Float64 ? 1e-12 : 1.0f-4)
        end

        # Connected 3-cell extreme contrast with D > 0, kappa = 0 (:diagonal) exercises rep_m_cand != nc
        let
            mp_c3d = T[1, 3, 2]
            Tp_c3d = T[1, 1, 2]
            mo_c3d = zeros(T, 3)
            To_c3d = zeros(T, 3)
            r_c3d = dual_mass_heat_step!(
                mo_c3d, To_c3d, mp_c3d, Tp_c3d, L_conn3, one(T);
                D = one(T), kappa = zero(T), gamma = convert(T, 2),
                cross_coupling = :diagonal)
            @test eltype(mo_c3d) === T && eltype(To_c3d) === T
            @test r_c3d.converged && r_c3d.status == GeometricSolvers.SUCCESS
            @test all(isfinite, mo_c3d) && all(isfinite, To_c3d)
            @test all(mo_c3d .> zero(T)) && all(To_c3d .> zero(T))
            @test mo_c3d != mp_c3d
            tol_c3d = T === Float64 ? 1e-12 : 1.0f-4
            @test abs(sum(mo_c3d) - sum(mp_c3d)) / sum(mp_c3d) <= tol_c3d
            @test abs(sum(mo_c3d .* To_c3d) - sum(mp_c3d .* Tp_c3d)) /
                  sum(mp_c3d .* Tp_c3d) <= tol_c3d
        end

        # Mixed stiff/moderate connected 3-cell contrast (e_hi = 50/20, kappa = 2^24..2^26 / 2^10..2^11):
        # stiff-row replacement + conservation gate enforce exact U_h conservation and Theorem 7.3 bounds
        # and approach the exact analytic golden-ratio limit [phi, phi, 4 - 2*phi].
        e_hi_mix, ke_mix_list = T === Float64 ? (50, (24, 26)) : (20, (10, 11))
        w_hi_mix = ldexp(one(T), e_hi_mix)
        L_mix = T[w_hi_mix -w_hi_mix 0; -w_hi_mix (w_hi_mix + one(T)) -one(T);
                  0 -one(T) one(T)]
        phi_gr = (one(T) + sqrt(convert(T, 5))) / convert(T, 2)
        T_gr_lim = T[phi_gr, phi_gr, convert(T, 4) - convert(T, 2) * phi_gr]
        for ke_m in ke_mix_list
            m_mix = zeros(T, 3)
            T_mix = zeros(T, 3)
            r_mix = dual_mass_heat_step!(
                m_mix, T_mix, ones(T, 3), T_c3_in, L_mix, one(T);
                D = zero(T), kappa = ldexp(one(T), ke_m), gamma = convert(T, 2))
            @test r_mix.converged && r_mix.status == GeometricSolvers.SUCCESS
            @test isapprox(sum(m_mix .* T_mix), convert(T, 4);
                rtol = T === Float64 ? 1e-12 : 1.0f-4)
            Tb_mix = logmean.(T_c3_in, T_mix)
            @test all(
                tb -> one(T) - convert(T, 16) * eps(T) <= tb <=
                      convert(T, 2) + convert(T, 16) * eps(T),
                Tb_mix)
            @test maximum(T_mix) <= convert(T, 2) + convert(T, 16) * eps(T)
            @test all(i -> T_mix[i] >= T_c3_in[i] * exp(-T_c3_in[i]), 1:3)
            @test isapprox(T_mix, T_gr_lim; rtol = T === Float64 ? 1e-6 : 1.0f-2)
        end

        # Opposing mu and m scales across cells (max(mu) and max(m) on different cells)
        L2_opp = T[1 -1; -1 1]
        mu_opp = T[convert(T, 1e6), one(T)]
        m_opp = T[one(T), convert(T, 1e6)]
        T_opp = T[1, 2]
        m_opp_o = zeros(T, 2)
        T_opp_o = zeros(T, 2)
        r_opp = dual_mass_heat_step!(
            m_opp_o, T_opp_o, m_opp, T_opp, L2_opp, one(T);
            mu = mu_opp, D = zero(T), kappa = convert(T, 1e12), gamma = convert(T, 2))
        @test r_opp.converged && r_opp.status == GeometricSolvers.SUCCESS
        @test isapprox(sum(mu_opp .* m_opp_o .* T_opp_o), sum(mu_opp .* m_opp .* T_opp);
            rtol = T === Float64 ? 1e-12 : 1.0f-4)

        # Rejected equilibrium y_trial must not clobber ws.m_cur/ws.T_cur or overwrite T_prev when kappa = 0 (:diagonal)
        D_hi_eq = T === Float64 ? 1.0e20 : 1.0f10
        m1_eq = T[one(T), convert(T, 2) ^ convert(T, 1.5)]
        T1_eq = T[1, 2]
        m_eq_o = zeros(T, 2)
        T_eq_o = zeros(T, 2)
        r_eq_stat = dual_mass_heat_step!(
            m_eq_o, T_eq_o, m1_eq, T1_eq, L2_opp, one(T);
            D = D_hi_eq, kappa = zero(T), cross_coupling = :diagonal)
        @test r_eq_stat.converged && r_eq_stat.status == GeometricSolvers.SUCCESS
        @test r_eq_stat.iterations == 0
        @test isapprox(m_eq_o, m1_eq; rtol = T === Float64 ? 1e-12 : 1.0f-4)
        @test isapprox(T_eq_o, T1_eq; rtol = T === Float64 ? 1e-12 : 1.0f-4)

        # Diagonal cross_coupling with stiff D and O(1) kappa must not inflate Ju_coeff by Jm_term
        m_dk_o = zeros(T, 2)
        T_dk_o = zeros(T, 2)
        r_dk = dual_mass_heat_step!(
            m_dk_o, T_dk_o, m1_eq, T1_eq, L2_opp, one(T);
            D = D_hi_eq, kappa = one(T), cross_coupling = :diagonal)
        @test r_dk.converged && r_dk.status == GeometricSolvers.SUCCESS
        @test T_dk_o[1] > T1_eq[1] + convert(T, 0.1) &&
              T_dk_o[2] < T1_eq[2] - convert(T, 1e-3)
        @test isapprox(sum(m_dk_o .* T_dk_o), sum(m1_eq .* T1_eq);
            rtol = T === Float64 ? 1e-12 : 1.0f-4)

        m1_ns = T[1, 3]
        m_ns_o = zeros(T, 2)
        T_ns_o = zeros(T, 2)
        r_eq_ns = dual_mass_heat_step!(
            m_ns_o, T_ns_o, m1_ns, T1_eq, L2_opp, one(T);
            D = D_hi_eq, kappa = zero(T), cross_coupling = :diagonal)
        @test r_eq_ns.converged && r_eq_ns.status == GeometricSolvers.SUCCESS
        @test isapprox(sum(m_ns_o), sum(m1_ns); rtol = T === Float64 ? 1e-12 : 1.0f-4)
        @test isapprox(m_ns_o .* T_ns_o, m1_ns .* T1_eq;
            rtol = T === Float64 ? 1e-12 : 1.0f-4)

        # Row-scaled symmetry and strict off-diagonal non-positivity in _pos_validate_laplacian
        tiny_asym = T === Float64 ? 1.0e-16 : 1.0f-6
        L_asym0 = T[one(T) -one(T) zero(T);
                    -one(T) one(T) -tiny_asym;
                    zero(T) zero(T) zero(T)]
        @test_throws r"^ArgumentError: logmean_heat_step!: L must be symmetric" logmean_heat_step!(
            zeros(T, 3), T[1, 2, 3], ones(T, 3), L_asym0, one(T))
        @test_throws r"^ArgumentError: dual_mass_heat_step!: L must be symmetric" dual_mass_heat_step!(
            zeros(T, 3), zeros(T, 3), ones(T, 3), T[1, 2, 3], L_asym0, one(T))

        L_negdef_weak = T[w_hi -w_hi 0 0; -w_hi w_hi 0 0; 0 0 -one(T) one(T);
                          0 0 one(T) -one(T)]
        @test_throws r"^ArgumentError: dual_mass_heat_step!: L must have non-positive off-diagonal" dual_mass_heat_step!(
            zeros(T, 4), zeros(T, 4), ones(T, 4), T[1, 1, 1, 2], L_negdef_weak, one(T);
            D = zero(T))
        @test_throws r"^ArgumentError: logmean_heat_step!: L must have non-positive off-diagonal" logmean_heat_step!(
            zeros(T, 4), T[1, 1, 1, 2], ones(T, 4), L_negdef_weak, one(T))

        # Tiny positive off-diagonal 0 < e_pos <= sym_eps * row_max is strictly rejected
        # (column 1 sets row_max = 1 before e_pos in both rows 2 and 3)
        e_pos = T === Float64 ? 1.0e-16 : 1.0f-6
        L_tiny_pos = T[convert(T, 2) -one(T) -one(T);
                       -one(T) one(T) - e_pos e_pos;
                       -one(T) e_pos one(T) - e_pos]
        @test_throws r"^ArgumentError: logmean_heat_step!: L must have non-positive off-diagonal" logmean_heat_step!(
            zeros(T, 3), T[1, 2, 3], ones(T, 3), L_tiny_pos, one(T))
        @test_throws r"^ArgumentError: dual_mass_heat_step!: L must have non-positive off-diagonal" dual_mass_heat_step!(
            zeros(T, 3), zeros(T, 3), ones(T, 3), T[1, 2, 3], L_tiny_pos, one(T))

        L_asym_weak = T[w_hi -w_hi 0 0; -w_hi w_hi 0 0; 0 0 one(T) -one(T);
                        0 0 -convert(T, 2) convert(T, 2)]
        @test_throws r"^ArgumentError: dual_mass_heat_step!: L must be symmetric" dual_mass_heat_step!(
            zeros(T, 4), zeros(T, 4), ones(T, 4), T[1, 1, 1, 2], L_asym_weak, one(T);
            D = zero(T))

        # Valid isolated node (all-zero row and column) alongside a connected component passes
        L_iso_node = T[one(T) -one(T) zero(T); -one(T) one(T) zero(T);
                       zero(T) zero(T) zero(T)]
        T_iso_o = zeros(T, 3)
        r_iso_lm = logmean_heat_step!(T_iso_o, T[1, 3, 5], ones(T, 3), L_iso_node, one(T))
        @test r_iso_lm.converged && T_iso_o[3] == convert(T, 5)

        # Disconnected extreme temperature-ratio components converge independently without cross-component underflow
        L_ext = T[1 -1 0 0; -1 1 0 0; 0 0 1 -1; 0 0 -1 1]
        T_ext = T === Float64 ?
                T[ldexp(one(T), -600), ldexp(one(T), -599), ldexp(one(T), 600),
            ldexp(one(T), 601)] :
                T[ldexp(one(T), -80), ldexp(one(T), -79), ldexp(one(T), 80),
            ldexp(one(T), 81)]
        m_ext_out = zeros(T, 4)
        T_ext_out = zeros(T, 4)
        r_ext = dual_mass_heat_step!(
            m_ext_out, T_ext_out, ones(T, 4), T_ext, L_ext, one(T);
            D = zero(T), kappa = one(T), workspace = ws_dm4)
        @test r_ext.converged
        @test all(isfinite, T_ext_out) && all(T_ext_out .> zero(T))
        @test T_ext_out[1] > T_ext[1] && T_ext_out[2] < T_ext[2]
        @test T_ext_out[3] > T_ext[3] && T_ext_out[4] < T_ext[4]
        @test isapprox(sum(T_ext_out[1:2]), sum(T_ext[1:2]);
            rtol = T === Float64 ? 1e-12 : 1.0f-4)
        @test isapprox(sum(T_ext_out[3:4]), sum(T_ext[3:4]);
            rtol = T === Float64 ? 1e-12 : 1.0f-4)

        # Connected 3-cell balanced ldexp scaling in _dual_mh_eval!: Ti / scale_u underflows while mi * Ti / scale_u stays positive
        L_u3 = T[1 -1 0; -1 2 -1; 0 -1 1]
        m_u3 = T === Float64 ?
               T[ldexp(one(T), 550), ldexp(one(T), 550), ldexp(one(T), -150)] :
               T[ldexp(one(T), 70), ldexp(one(T), 70), ldexp(one(T), -20)]
        T_u3 = T === Float64 ?
               T[ldexp(one(T), -550), ldexp(one(T), 350), ldexp(one(T), 300)] :
               T[ldexp(one(T), -70), ldexp(one(T), 40), ldexp(one(T), 35)]
        km_u3, kT_u3 = T === Float64 ? (200, -100) : (25, -15)
        sm_u3 = T === Float64 ? ldexp(one(T), 350) : ldexp(one(T), 45)
        su_u3 = T === Float64 ? ldexp(one(T), 800) : ldexp(one(T), 100)
        ws_u3 = DualMassHeatWorkspace(3, T)
        F_u3 = zeros(T, 6)
        J_u3 = zeros(T, 6, 6)
        y_u3 = zeros(T, 6)
        st_u3 = zeros(T, 3)
        gamma_u3 = convert(T, 5) / convert(T, 3)
        inv_gm1_u3 = inv(gamma_u3 - one(T))
        g_ratio_u3 = gamma_u3 * inv_gm1_u3
        for idx in 1:3
            xim, th, si = Magnetohydrodynamics._dual_init_y_cell(
                ldexp(m_u3[idx], -km_u3), ldexp(T_u3[idx], -kT_u3), one(T),
                km_u3, kT_u3, gamma_u3, inv_gm1_u3, g_ratio_u3)
            st_u3[idx] = ldexp(m_u3[idx], -km_u3) * si
            y_u3[idx] = xim
            y_u3[3 + idx] = th
            ws_u3.comp_nodes[idx] = idx
        end
        rn_u3, _, _ = Magnetohydrodynamics._dual_mh_eval!(
            F_u3, J_u3, y_u3, m_u3, T_u3, st_u3, ones(T, 3), fill(inv_gm1_u3, 3),
            ones(T, 3), L_u3, zero(T), ldexp(one(T), -km_u3), gamma_u3, :fickian, ws_u3,
            log(nextfloat(zero(T))), log(floatmax(T)), log(nextfloat(zero(T))),
            log(floatmax(T)), ws_u3.comp_nodes, 0, 3;
            k_m = km_u3, k_T = kT_u3, k_L = 0, scale_m = sm_u3, scale_u = su_u3)
        @test isfinite(rn_u3)
        @test J_u3[4, 1] < zero(T)
        @test J_u3[4, 4] > zero(T)

        # One-sided tiny edge with mismatched sparsity support is rejected as non-symmetric
        tiny_edge = T === Float64 ? ldexp(one(T), -48) : ldexp(one(T), -20)
        L_onesided = T[1 -1 0 0; -1 (one(T) + tiny_edge) -tiny_edge 0; 0 0 1 -1; 0 0 -1 1]
        @test_throws r"^ArgumentError: logmean_heat_step!: L must be symmetric" logmean_heat_step!(
            zeros(T, 4), T[1, 1, 2, 2], ones(T, 4), L_onesided, one(T))
        @test_throws r"^ArgumentError: dual_mass_heat_step!: L must be symmetric" dual_mass_heat_step!(
            zeros(T, 4), zeros(T, 4), ones(T, 4), T[1, 1, 2, 2], L_onesided, one(T))
        @test_throws r"^ArgumentError: dual_mass_heat_step!: L must be symmetric" dual_mass_heat_step!(
            zeros(T, 4), zeros(T, 4), ones(T, 4), T[1, 1, 2, 2],
            collect(transpose(L_onesided)), one(T))

        # Two stiff clusters joined by a unit bridge: logmean_heat_step! resolves bridge transfer
        # without premature iteration-0 acceptance, keeps isothermal iteration-0 SUCCESS, and
        # returns non-convergence cleanly on unresolvable stiffness.
        w_br = T === Float64 ? ldexp(one(T), 46) : ldexp(one(T), 18)
        L_br = T[w_br -w_br 0 0; -w_br (w_br + one(T)) -1 0;
                 0 -1 (w_br + one(T)) -w_br; 0 0 -w_br w_br]
        Tp_br = T[1, 1, 2, 2]
        m_br = ones(T, 4)
        T_br_out = zeros(T, 4)
        r_br = logmean_heat_step!(
            T_br_out, Tp_br, m_br, L_br, one(T);
            gamma = convert(T, 2), kappa = one(T), workspace = ws_lm4)
        @test r_br.converged
        @test r_br.iterations >= 2
        @test T_br_out[1] > convert(T, 1.3) && T_br_out[4] < convert(T, 1.7)
        @test abs(T_br_out[1] - T_br_out[2]) < convert(T, 1e-3)
        @test abs(T_br_out[3] - T_br_out[4]) < convert(T, 1e-3)
        @test isapprox(sum(T_br_out), sum(Tp_br);
            rtol = T === Float64 ? 1e-12 : 1.0f-5)

        Tp_br_iso = fill(convert(T, 2), 4)
        T_br_iso = zeros(T, 4)
        r_br_iso = logmean_heat_step!(
            T_br_iso, Tp_br_iso, m_br, L_br, one(T);
            gamma = convert(T, 2), kappa = one(T), workspace = ws_lm4)
        @test r_br_iso.converged && r_br_iso.iterations == 0
        @test T_br_iso == Tp_br_iso

        w_hi = T === Float64 ? ldexp(one(T), 56) : ldexp(one(T), 26)
        L_hi = T[w_hi -w_hi 0 0; -w_hi (w_hi + one(T)) -1 0;
                 0 -1 (w_hi + one(T)) -w_hi; 0 0 -w_hi w_hi]
        T_hi_sent = fill(convert(T, -9.0), 4)
        T_hi_out = copy(T_hi_sent)
        r_hi = logmean_heat_step!(
            T_hi_out, Tp_br, m_br, L_hi, one(T);
            gamma = convert(T, 2), kappa = one(T), workspace = ws_lm4)
        @test !r_hi.converged
        @test T_hi_out == T_hi_sent

        # Asymmetric heat-capacity 2-cluster (m and mu), 3-cluster [m_hi, 1, m_hi],
        # and 3-tier hierarchical weak-bridge balance checks
        m_hi = T === Float64 ? convert(T, 1e15) : convert(T, 1.0f7)
        m_asym = T[one(T), one(T), m_hi, m_hi]
        T_asym = zeros(T, 4)
        r_asym = logmean_heat_step!(
            T_asym, Tp_br, m_asym, L_br, one(T);
            gamma = convert(T, 2), kappa = one(T), workspace = ws_lm4)
        @test r_asym.converged && r_asym.iterations >= 2
        @test T_asym[1] > convert(T, 1.35) && T_asym[2] > convert(T, 1.35)
        @test isapprox(sum(m_asym .* T_asym), sum(m_asym .* Tp_br);
            rtol = T === Float64 ? 1e-12 : 1.0f-5)

        m_asym_rev = T[m_hi, m_hi, one(T), one(T)]
        Tp_asym_rev = T[2, 2, 1, 1]
        T_asym_rev = zeros(T, 4)
        r_asym_rev = logmean_heat_step!(
            T_asym_rev, Tp_asym_rev, m_asym_rev, L_br, one(T);
            gamma = convert(T, 2), kappa = one(T), workspace = ws_lm4)
        @test r_asym_rev.converged && r_asym_rev.iterations >= 2
        @test T_asym_rev[3] > convert(T, 1.35) && T_asym_rev[4] > convert(T, 1.35)

        T_asym_mu = zeros(T, 4)
        r_asym_mu = logmean_heat_step!(
            T_asym_mu, Tp_br, m_br, L_br, one(T);
            mu = m_asym, gamma = convert(T, 2), kappa = one(T), workspace = ws_lm4)
        @test r_asym_mu.converged && r_asym_mu.iterations >= 2
        @test T_asym_mu[1] > convert(T, 1.35) && T_asym_mu[2] > convert(T, 1.35)

        L6 = zeros(T, 6, 6)
        for (i, j, w) in (
            (1, 2, w_br), (2, 3, one(T)), (3, 4, w_br), (4, 5, one(T)), (5, 6, w_br))
            L6[i, j] -= w
            L6[j, i] -= w
            L6[i, i] += w
            L6[j, j] += w
        end
        Tp6 = T[1, 1, 1, 1, 2, 2]
        m6 = T[m_hi, m_hi, one(T), one(T), m_hi, m_hi]
        T6_out = zeros(T, 6)
        ws_lm6 = LogMeanHeatWorkspace{T}(6)
        r6 = logmean_heat_step!(
            T6_out, Tp6, m6, L6, one(T);
            gamma = convert(T, 2), kappa = one(T), workspace = ws_lm6)
        @test r6.converged && r6.iterations >= 2
        @test T6_out[3] > convert(T, 1.3) && T6_out[4] > convert(T, 1.3)
        @test isapprox(sum(m6 .* T6_out), sum(m6 .* Tp6);
            rtol = T === Float64 ? 1e-12 : 1.0f-5)

        w_mid = T === Float64 ? ldexp(one(T), 23) : ldexp(one(T), 9)
        L8 = zeros(T, 8, 8)
        for (i, j, w) in (
            (1, 2, w_br), (2, 3, one(T)), (3, 4, w_br), (4, 5, w_mid),
            (5, 6, w_br), (6, 7, one(T)), (7, 8, w_br))
            L8[i, j] -= w
            L8[j, i] -= w
            L8[i, i] += w
            L8[j, j] += w
        end
        Tp8 = T[1, 1, 1, 1, 1, 1, 2, 2]
        m8 = T[m_hi, m_hi, one(T), one(T), one(T), one(T), m_hi, m_hi]
        T8_out = zeros(T, 8)
        ws_lm8 = LogMeanHeatWorkspace{T}(8)
        r8 = logmean_heat_step!(
            T8_out, Tp8, m8, L8, one(T);
            gamma = convert(T, 2), kappa = one(T), workspace = ws_lm8)
        @test r8.converged && r8.iterations >= 2
        @test T8_out[3] > convert(T, 1.15) && T8_out[6] > convert(T, 1.15)

        # Warm 0-byte allocation checks on disconnected multi-component and weak-cut stiff solves
        if Base.JLOptions().check_bounds != 1
            f_lm_d = (tn, tp, mv, Lm, d, w) -> logmean_heat_step!(
                tn, tp, mv, Lm, d; gamma = convert(T, 2), kappa = one(T), workspace = w)
            @test _mt4_alloc6(f_lm_d, T_lm_d, Tp_disc, mp_disc, L_disc, one(T), ws_lm4) == 0
            @test _mt4_alloc6(f_lm_d, T_br_out, Tp_br, m_br, L_br, one(T), ws_lm4) == 0
            @test _mt4_alloc6(f_lm_d, T_asym, Tp_br, m_asym, L_br, one(T), ws_lm4) == 0
            @test _mt4_alloc6(f_lm_d, T6_out, Tp6, m6, L6, one(T), ws_lm6) == 0
            @test _mt4_alloc6(f_lm_d, T8_out, Tp8, m8, L8, one(T), ws_lm8) == 0
            mu_br = ones(T, 4)
            f_lm_mu = (tn, tp, mv, Lm, mu_, w) -> logmean_heat_step!(
                tn, tp, mv, Lm, one(T);
                mu = mu_, gamma = convert(T, 2), kappa = one(T), workspace = w)
            @test _mt4_alloc6(f_lm_mu, T_br_out, Tp_br, m_br, L_br, mu_br, ws_lm4) == 0
            f_dm_d = (mo, to, mp, tp, Lm, w) -> dual_mass_heat_step!(
                mo, to, mp, tp, Lm, one(T);
                D = zero(T), gamma = convert(T, 2), kappa = one(T), workspace = w)
            @test _mt4_alloc6(f_dm_d, m_dm_d, T_dm_d, mp_disc, Tp_disc, L_disc, ws_dm4) == 0
        end
    end

    # Stiff-row threshold boundary (e_dtkL_a == e_ca + 4 and e_ca + 3) and Float16 cut_tol
    w32_b = ldexp(1.0f0, 18)
    L32_b = Float32[w32_b -w32_b 0 0; -w32_b (w32_b + 1.0f0) -1.0f0 0;
                    0 -1.0f0 (w32_b + 1.0f0) -w32_b; 0 0 -w32_b w32_b]
    T32_1e4 = zeros(Float32, 4)
    r32_1e4 = logmean_heat_step!(
        T32_1e4, Float32[1, 1, 2, 2], ones(Float32, 4), L32_b, 1.0f-4; gamma = 2.0f0)
    @test r32_1e4.converged && r32_1e4.iterations >= 1
    @test T32_1e4[1] > 1.0f0 + 4.0f-5

    T32_5e5 = zeros(Float32, 4)
    r32_5e5 = logmean_heat_step!(
        T32_5e5, Float32[1, 1, 2, 2], ones(Float32, 4), L32_b, 5.0f-5; gamma = 2.0f0)
    @test r32_5e5.converged && r32_5e5.iterations >= 1
    @test T32_5e5[1] > 1.0f0 + 2.0f-5

    w16_16 = Float16(16)
    L16_16 = Float16[w16_16 -w16_16 0 0; -w16_16 (w16_16 + Float16(1)) -1 0;
                     0 -1 (w16_16 + Float16(1)) -w16_16; 0 0 -w16_16 w16_16]
    T16_16 = zeros(Float16, 4)
    r16_16 = logmean_heat_step!(
        T16_16, Float16[1, 1, 2, 2], ones(Float16, 4), L16_16, Float16(1);
        gamma = Float16(2))
    @test r16_16.converged && r16_16.iterations >= 2
    @test T16_16[1] > Float16(1.25)

    w16_32 = Float16(32)
    L16_32 = Float16[w16_32 -w16_32 0 0; -w16_32 (w16_32 + Float16(1)) -1 0;
                     0 -1 (w16_32 + Float16(1)) -w16_32; 0 0 -w16_32 w16_32]
    T16_32 = zeros(Float16, 4)
    r16_32 = logmean_heat_step!(
        T16_32, Float16[1, 1, 1.5, 1.5], ones(Float16, 4), L16_32, Float16(1);
        gamma = Float16(2))
    @test r16_32.converged && r16_32.iterations >= 2
    @test T16_32[1] > Float16(1.12) && T16_32[4] < Float16(1.38)

    L16_8 = zeros(Float16, 8, 8)
    for (i, j, w) in (
        (1, 2, w16_32), (2, 3, w16_32), (3, 4, w16_32), (4, 5, Float16(1)),
        (5, 6, w16_32), (6, 7, w16_32), (7, 8, w16_32))
        L16_8[i, j] -= w
        L16_8[j, i] -= w
        L16_8[i, i] += w
        L16_8[j, j] += w
    end
    T16_8 = zeros(Float16, 8)
    r16_8 = logmean_heat_step!(
        T16_8, Float16[1, 1, 1, 1, 2, 2, 2, 2], ones(Float16, 8), L16_8, Float16(1);
        gamma = Float16(2))
    @test r16_8.converged && r16_8.iterations >= 2
    @test T16_8[1] > Float16(1.12) && T16_8[8] < Float16(1.88)

    # Stiff-row gate at delta = 1 and delta = 2 (e_dtkL_a == e_ca + 1 and e_ca + 2):
    # Float32/Float16 bridged chains exercise the exact e_dtkL_a > e_ca threshold where
    # bridge residuals sit below roundoff_floor; Float64 companion checks precision parity.
    Tp32_sr = Float32[1, 1, 1.0f4, 1.0f4]
    m32_sr = ones(Float32, 4)
    for (dt_sr, T1_min) in ((ldexp(1.0f0, -17), 1.02f0), (ldexp(1.0f0, -16), 1.05f0))
        T32_sr = zeros(Float32, 4)
        r32_sr = logmean_heat_step!(
            T32_sr, Tp32_sr, m32_sr, L32_b, dt_sr; gamma = 2.0f0)
        @test r32_sr.converged && r32_sr.iterations >= 1
        @test eltype(T32_sr) === Float32
        @test all(isfinite, T32_sr) && all(T32_sr .> zero(Float32))
        @test T32_sr[1] > T1_min
        @test isapprox(sum(m32_sr .* T32_sr), sum(m32_sr .* Tp32_sr); rtol = 1.0f-5)
    end

    Tp16_sr = Float16[1, 1, 2, 2]
    m16_sr = ones(Float16, 4)
    for (dt_sr, T1_min) in (
        (Float16(0.0625), Float16(1.01)), (Float16(0.125), Float16(1.03)))
        T16_sr = zeros(Float16, 4)
        r16_sr = logmean_heat_step!(
            T16_sr, Tp16_sr, m16_sr, L16_32, dt_sr; gamma = Float16(2))
        @test r16_sr.converged && r16_sr.iterations >= 1
        @test eltype(T16_sr) === Float16
        @test all(isfinite, T16_sr) && all(T16_sr .> zero(Float16))
        @test T16_sr[1] > T1_min
        U16_sr0 = sum(Float32.(m16_sr) .* Float32.(Tp16_sr))
        U16_sr1 = sum(Float32.(m16_sr) .* Float32.(T16_sr))
        @test abs(U16_sr1 - U16_sr0) / U16_sr0 <= Float32(4 * eps(Float16))
    end

    w64_sr = ldexp(1.0, 46)
    L64_sr = Float64[w64_sr -w64_sr 0 0; -w64_sr (w64_sr + 1.0) -1.0 0;
                     0 -1.0 (w64_sr + 1.0) -w64_sr; 0 0 -w64_sr w64_sr]
    Tp64_sr = Float64[1, 1, 1e4, 1e4]
    m64_sr = ones(Float64, 4)
    for (dt_sr, T1_min) in ((ldexp(1.0, -45), 1.0 + 5e-11), (ldexp(1.0, -44), 1.0 + 1e-10))
        T64_sr = zeros(Float64, 4)
        r64_sr = logmean_heat_step!(
            T64_sr, Tp64_sr, m64_sr, L64_sr, dt_sr; gamma = 2.0)
        @test r64_sr.converged && r64_sr.iterations >= 1
        @test eltype(T64_sr) === Float64
        @test all(isfinite, T64_sr) && all(T64_sr .> 0.0)
        @test T64_sr[1] > T1_min
        @test isapprox(sum(m64_sr .* T64_sr), sum(m64_sr .* Tp64_sr); rtol = 1e-12)
    end

    # Weak MST edge detection uses max(k_L_row[e0], k_L_row[p0]): asymmetric stiff-endpoint
    # chains in both orientations ensure neither endpoint scale alone misses the weak bridge.
    for (T, w_hi_ep, w_lo_ep, m_hi_ep, dT_ep, tol_ep, min_gain) in (
        (Float32, ldexp(1.0f0, 18), 8.0f0, 1.0f7, 1.0f-4, 1.0f-5, 4.0f-5),
        (Float64, ldexp(1.0, 46), 8.0, 1e14, 1e-4, 1e-12, 4e-5),
        (Float16, Float16(32), Float16(4), Float16(200), Float16(1), Float16(0),
        Float16(0.4))
    )
        L_e0 = zeros(T, 4, 4)
        for (i, j, w) in ((1, 2, w_hi_ep), (2, 3, one(T)), (3, 4, w_lo_ep))
            L_e0[i, j] -= w
            L_e0[j, i] -= w
            L_e0[i, i] += w
            L_e0[j, j] += w
        end
        Tp_e0 = T[one(T) + dT_ep, one(T) + dT_ep, one(T), one(T)]
        m_e0 = T[m_hi_ep, m_hi_ep, one(T), one(T)]
        To_e0 = zeros(T, 4)
        r_e0 = logmean_heat_step!(
            To_e0, Tp_e0, m_e0, L_e0, one(T); gamma = convert(T, 2))
        @test r_e0.converged && r_e0.iterations >= 1
        @test eltype(To_e0) === T
        @test all(isfinite, To_e0) && all(To_e0 .> zero(T))
        @test To_e0[3] - one(T) > min_gain
        if T === Float16
            U0_ep = sum(Float32.(m_e0) .* Float32.(Tp_e0))
            U1_ep = sum(Float32.(m_e0) .* Float32.(To_e0))
            @test abs(U1_ep - U0_ep) / U0_ep <= Float32(4 * eps(Float16))
        else
            @test isapprox(sum(m_e0 .* To_e0), sum(m_e0 .* Tp_e0); rtol = tol_ep)
        end

        L_p0 = zeros(T, 4, 4)
        for (i, j, w) in ((1, 2, w_lo_ep), (2, 3, one(T)), (3, 4, w_hi_ep))
            L_p0[i, j] -= w
            L_p0[j, i] -= w
            L_p0[i, i] += w
            L_p0[j, j] += w
        end
        Tp_p0 = T[one(T), one(T), one(T) + dT_ep, one(T) + dT_ep]
        m_p0 = T[one(T), one(T), m_hi_ep, m_hi_ep]
        To_p0 = zeros(T, 4)
        r_p0 = logmean_heat_step!(
            To_p0, Tp_p0, m_p0, L_p0, one(T); gamma = convert(T, 2))
        @test r_p0.converged && r_p0.iterations >= 1
        @test eltype(To_p0) === T
        @test all(isfinite, To_p0) && all(To_p0 .> zero(T))
        @test To_p0[2] - one(T) > min_gain
        if T === Float16
            U0_ep = sum(Float32.(m_p0) .* Float32.(Tp_p0))
            U1_ep = sum(Float32.(m_p0) .* Float32.(To_p0))
            @test abs(U1_ep - U0_ep) / U0_ep <= Float32(4 * eps(Float16))
        else
            @test isapprox(sum(m_p0 .* To_p0), sum(m_p0 .* Tp_p0); rtol = tol_ep)
        end
    end

    # Weak-cut threshold deduplication ignores earlier non-weak MST edges sharing the same
    # exponent (Float16 exercises the deduplication guard below roundoff_floor; Float32 and
    # Float64 companions verify cross-precision agreement).
    T_gap4_ref64 = zeros(Float64, 5)
    let
        L5_64 = zeros(Float64, 5, 5)
        for (i, j, w) in ((1, 2, 1.0), (2, 3, 1.0), (3, 4, 1.0), (4, 5, 32.0))
            L5_64[i, j] -= w
            L5_64[j, i] -= w
            L5_64[i, i] += w
            L5_64[j, j] += w
        end
        Tp5_64 = Float64[1, 1, 1, 2, 2]
        m5_64 = Float64[1, 1, 1, 200, 200]
        r5_64 = logmean_heat_step!(
            T_gap4_ref64, Tp5_64, m5_64, L5_64, 1.0; gamma = 2.0)
        @test r5_64.converged && r5_64.iterations >= 2
        @test eltype(T_gap4_ref64) === Float64
        @test all(isfinite, T_gap4_ref64) && all(T_gap4_ref64 .> 0.0)
        @test T_gap4_ref64[3] > 1.55
        @test isapprox(sum(m5_64 .* T_gap4_ref64), sum(m5_64 .* Tp5_64); rtol = 1e-12)
    end
    for T in (Float32, Float16)
        L5_g4 = zeros(T, 5, 5)
        for (i, j, w) in (
            (1, 2, one(T)), (2, 3, one(T)), (3, 4, one(T)), (4, 5, convert(T, 32)))
            L5_g4[i, j] -= w
            L5_g4[j, i] -= w
            L5_g4[i, i] += w
            L5_g4[j, j] += w
        end
        Tp5_g4 = T[1, 1, 1, 2, 2]
        m5_g4 = T[1, 1, 1, 200, 200]
        To5_g4 = zeros(T, 5)
        r5_g4 = logmean_heat_step!(
            To5_g4, Tp5_g4, m5_g4, L5_g4, one(T); gamma = convert(T, 2))
        @test r5_g4.converged && r5_g4.iterations >= 2
        @test eltype(To5_g4) === T
        @test all(isfinite, To5_g4) && all(To5_g4 .> zero(T))
        @test To5_g4[3] > convert(T, 1.545)
        @test isapprox(Float64(To5_g4[3]), T_gap4_ref64[3];
            rtol = T === Float32 ? 1e-4 : 5e-3)
        if T === Float16
            U0_g4 = sum(Float32.(m5_g4) .* Float32.(Tp5_g4))
            U1_g4 = sum(Float32.(m5_g4) .* Float32.(To5_g4))
            @test abs(U1_g4 - U0_g4) / U0_g4 <= Float32(4 * eps(Float16))
        else
            @test isapprox(sum(m5_g4 .* To5_g4), sum(m5_g4 .* Tp5_g4); rtol = 1.0f-5)
        end
    end

    # 7. 16x16 Float16 identity matrix and Float16 asymmetric zero-row rejected;
    #    conservative 16x16 and 2x2 Float16 Laplacians transfer heat and conserve weighted energy
    L16_asym0 = Float16[Float16(1) Float16(-1) Float16(0);
                        Float16(-1) Float16(1) -Float16(0.01);
                        Float16(0) Float16(0) Float16(0)]
    @test_throws r"^ArgumentError: logmean_heat_step!: L must be symmetric" logmean_heat_step!(
        zeros(Float16, 3), Float16[1, 2, 3], ones(Float16, 3), L16_asym0, Float16(1))
    L16_id = Matrix{Float16}(I, 16, 16)
    T16_in = ones(Float16, 16)
    m16_in = ones(Float16, 16)
    @test_throws r"^ArgumentError: logmean_heat_step!: L must have zero row sums" logmean_heat_step!(
        zeros(Float16, 16), T16_in, m16_in, L16_id, Float16(1))
    @test_throws r"^ArgumentError: dual_mass_heat_step!: L must have zero row sums" dual_mass_heat_step!(
        zeros(Float16, 16), zeros(Float16, 16), m16_in, T16_in, L16_id, Float16(1))
    L16_cons = fill(Float16(-1), 16, 16)
    for i in 1:16
        L16_cons[i, i] = Float16(15)
    end
    T16_prof = Float16[isodd(i) ? Float16(1) : Float16(2) for i in 1:16]
    T16_out = zeros(Float16, 16)
    r16 = logmean_heat_step!(T16_out, T16_prof, m16_in, L16_cons, Float16(0.1))
    @test r16.converged && r16.iterations >= 2
    @test all(isfinite, T16_out) && all(T16_out .> Float16(0))
    @test maximum(abs, T16_out .- T16_prof) > Float16(0.2)
    U16_0 = sum(Float32.(m16_in) .* Float32.(T16_prof))
    U16_1 = sum(Float32.(m16_in) .* Float32.(T16_out))
    @test abs(U16_1 - U16_0) / U16_0 <= Float32(4 * eps(Float16))

    L16_2 = Float16[1 -1; -1 1]
    T16_2 = Float16[1, 2]
    m16_2 = ones(Float16, 2)
    T16_2_out = zeros(Float16, 2)
    r16_2 = logmean_heat_step!(
        T16_2_out, T16_2, m16_2, L16_2, Float16(1);
        gamma = Float16(2), kappa = Float16(1))
    @test r16_2.converged && r16_2.iterations >= 2
    @test all(isfinite, T16_2_out) && all(T16_2_out .> Float16(0))
    @test T16_2_out[1] > Float16(1.4) && T16_2_out[2] < Float16(1.6)
    U16_2_0 = sum(Float32.(m16_2) .* Float32.(T16_2))
    U16_2_1 = sum(Float32.(m16_2) .* Float32.(T16_2_out))
    @test abs(U16_2_1 - U16_2_0) / U16_2_0 <= Float32(4 * eps(Float16))
end

@testset "viscous_substep!: post-heating stilde + dx overflow returns NONFINITE without mutation (Float64 & Float32)" begin
    for T in (Float64, Float32)
        mR, mZ = _mt4_meshes(T, 4, 4)
        gamma_ov = T === Float64 ? 1.0 + 1e-12 : 1.0f0 + 1.0f-5
        model = MetriplecticMHDPotential(
            mR, mZ, 2; gamma = gamma_ov, dissipation = JorekViscosity(convert(T, 0.05)))
        n = state_length(model)
        lay = layout(model)

        u_prev = zeros(T, n)
        field_view(u_prev, lay, :m) .= (T === Float64 ? 1e296 : 1.0f33)
        field_view(u_prev, lay, :stilde) .= prevfloat(floatmax(T), 10)
        field_view(u_prev, lay, :phi)[2, 2] = one(T)
        dt_sub = T === Float64 ? 1e290 : 1.0f30

        # Disjoint output sentinel remains completely untouched on stilde + dx overflow
        sentinel = fill(convert(T, -7.25), n)
        u_out = copy(sentinel)
        res = viscous_substep!(u_out, model, u_prev, dt_sub)
        @test !res.converged
        @test res.status == GeometricSolvers.NONFINITE
        @test u_out == sentinel
        @test eltype(u_out) === T

        # In-place aliasing (u_next === u_prev) preserves u_prev on stilde + dx overflow
        u_inp = copy(u_prev)
        res_inp = viscous_substep!(u_inp, model, u_inp, dt_sub)
        @test !res_inp.converged
        @test res_inp.status == GeometricSolvers.NONFINITE
        @test u_inp == u_prev
        @test eltype(u_inp) === T

        # Partial-overlap aliasing preserves the entire backing buffer on stilde + dx overflow
        buf = fill(convert(T, -3.5), n + 4)
        u_p1 = @view buf[1:n]
        u_p2 = @view buf[2:(n + 1)]
        copyto!(u_p1, u_prev)
        buf_orig = copy(buf)
        res_pa = viscous_substep!(u_p2, model, u_p1, dt_sub)
        @test !res_pa.converged
        @test res_pa.status == GeometricSolvers.NONFINITE
        @test buf == buf_orig
        @test eltype(u_p2) === T

        # MetriplecticStrangSplitting(; viscous_substep = true) catches overflow in the first half-step
        u_prev_proj = copy(u_prev)
        field_view(u_prev_proj, lay, :varpi)[2, 2] = T === Float64 ? 1e301 : 1.0f38
        project_constraints!(u_prev_proj, model)
        r_direct = viscous_substep!(copy(u_prev_proj), model, u_prev_proj, dt_sub)
        @test !r_direct.converged && r_direct.status == GeometricSolvers.NONFINITE

        meth = MetriplecticStrangSplitting(; viscous_substep = true)
        u_str = copy(u_prev_proj)
        cache = init_integrator(model, meth, u_str, convert(T, 2) * dt_sub)
        st = step!(u_str, cache; throw_on_failure = false)
        @test st.code == GeometricSolvers.NONFINITE
        @test u_str == u_prev_proj
        @test eltype(u_str) === T
        @test st.iterations == r_direct.cg_iterations + r_direct.heat_iterations
        @test isfinite(st.fnorm)
        @test_throws r"first dissipative half-step failed" step!(
            copy(u_prev_proj), cache; throw_on_failure = true)
    end
end

@testset "positivity solvers: symmetric edge weights, exact Jacobian, O(nc^2) cut balance, and dual pure-heat weak-cut checks" begin
    # 1. Undirected symmetric edge weights (_pos_edge_weight): vertex-order invariance on
    #    asymmetric off-diagonals accepted by _pos_validate_laplacian (Float16, Float32, Float64)
    let
        perm = [4, 3, 2, 1]
        L16 = Float16[16 -16 0 0; -16 17 -1 0; 0 -2 18 -16; 0 0 -16 16]
        L16_rev = L16[perm, perm]
        Tp16 = Float16[1, 1, 2, 2]
        m16 = ones(Float16, 4)

        To_fwd = zeros(Float16, 4)
        To_rev = zeros(Float16, 4)
        r_fwd = logmean_heat_step!(To_fwd, Tp16, m16, L16, Float16(1); gamma = Float16(2))
        r_rev = logmean_heat_step!(
            To_rev, Tp16[perm], m16, L16_rev, Float16(1); gamma = Float16(2))
        @test r_fwd.converged && r_fwd.iterations >= 1
        @test r_rev.converged && r_rev.iterations >= 1
        @test eltype(To_fwd) === Float16 && eltype(To_rev) === Float16
        @test To_fwd[1] > Float16(1.3) && To_fwd[4] < Float16(1.7)
        @test isapprox(To_fwd, To_rev[perm]; rtol = Float16(8) * eps(Float16))
        U0_16 = sum(Float32.(m16) .* Float32.(Tp16))
        U1_16 = sum(Float32.(m16) .* Float32.(To_fwd))
        @test abs(U1_16 - U0_16) / U0_16 <= Float32(4 * eps(Float16))

        # Dual pure-heat (D = 0) on L16 and coupled (D = 0.25) on moderate-weight asymmetric bridge
        let
            mo_fwd = zeros(Float16, 4)
            To_d_fwd = zeros(Float16, 4)
            mo_rev = zeros(Float16, 4)
            To_d_rev = zeros(Float16, 4)
            rd_fwd = dual_mass_heat_step!(
                mo_fwd, To_d_fwd, m16, Tp16, L16, Float16(1);
                D = Float16(0), kappa = Float16(1), gamma = Float16(2),
                cross_coupling = :diagonal)
            rd_rev = dual_mass_heat_step!(
                mo_rev, To_d_rev, m16, Tp16[perm], L16_rev, Float16(1);
                D = Float16(0), kappa = Float16(1), gamma = Float16(2),
                cross_coupling = :diagonal)
            @test rd_fwd.converged && rd_fwd.iterations >= 1
            @test rd_rev.converged && rd_rev.iterations >= 1
            @test To_d_fwd[1] > Float16(1.3) && To_d_fwd[4] < Float16(1.7)
            @test isapprox(mo_fwd, mo_rev[perm]; rtol = Float16(8) * eps(Float16))
            @test isapprox(To_d_fwd, To_d_rev[perm]; rtol = Float16(8) * eps(Float16))

            L16_c = Float16[4 -4 0 0; -4 5 -1 0; 0 -1.25 5.25 -4; 0 0 -4 4]
            L16_c_rev = L16_c[perm, perm]
            m16_c = Float16[1, 1, 2, 2]
            rdc_fwd = dual_mass_heat_step!(
                mo_fwd, To_d_fwd, m16_c, Tp16, L16_c, Float16(1);
                D = Float16(0.25), kappa = Float16(1), gamma = Float16(2),
                cross_coupling = :fickian)
            rdc_rev = dual_mass_heat_step!(
                mo_rev, To_d_rev, m16_c[perm], Tp16[perm], L16_c_rev, Float16(1);
                D = Float16(0.25), kappa = Float16(1), gamma = Float16(2),
                cross_coupling = :fickian)
            @test rdc_fwd.converged && rdc_rev.converged
            @test rdc_fwd.iterations >= 1 && rdc_rev.iterations >= 1
            @test isapprox(mo_fwd, mo_rev[perm]; rtol = Float16(8) * eps(Float16))
            @test isapprox(To_d_fwd, To_d_rev[perm]; rtol = Float16(8) * eps(Float16))

            # Wide temperature contrast triggers the Backward-Euler predictor in dual_mass_heat_step!;
            # using symmetric implied diagonal preserves vertex-order invariance and energy conservation
            # at D = 0 and D = 0.25 (raw asymmetric L violates energy by >13% at iter 0).
            Tp16_wide = Float16[1, 1, 2048, 2048]
            for D_val in (Float16(0), Float16(0.25))
                cc = iszero(D_val) ? :diagonal : :fickian
                mf_w = zeros(Float16, 4)
                Tf_w = zeros(Float16, 4)
                mr_w = zeros(Float16, 4)
                Tr_w = zeros(Float16, 4)
                rf_w = dual_mass_heat_step!(
                    mf_w, Tf_w, m16, Tp16_wide, L16, Float16(0.5);
                    D = D_val, kappa = Float16(1), gamma = Float16(2), cross_coupling = cc)
                rr_w = dual_mass_heat_step!(
                    mr_w, Tr_w, m16, Tp16_wide[perm], L16_rev, Float16(0.5);
                    D = D_val, kappa = Float16(1), gamma = Float16(2), cross_coupling = cc)
                @test rf_w.converged && rr_w.converged
                if !iszero(D_val)
                    @test rf_w.iterations == 0 && rr_w.iterations == 0
                end
                @test eltype(mf_w) === Float16 && eltype(Tf_w) === Float16
                @test all(isfinite, mf_w) && all(mf_w .> Float16(0))
                @test all(isfinite, Tf_w) && all(Tf_w .> Float16(0))
                @test isapprox(mf_w, mr_w[perm]; rtol = Float16(8) * eps(Float16))
                @test isapprox(Tf_w, Tr_w[perm]; rtol = Float16(8) * eps(Float16))
                U0_w = sum(Float32.(m16) .* Float32.(Tp16_wide))
                U1_w = sum(Float32.(mf_w) .* Float32.(Tf_w))
                @test abs(U1_w - U0_w) / U0_w <= Float32(4 * eps(Float16))
            end
        end

        for (T, w_end) in ((Float64, ldexp(1.0, 46)), (Float32, ldexp(1.0f0, 18)))
            L_as = T[w_end -w_end 0 0;
                     -w_end (w_end + one(T)) -one(T) 0;
                     0 -convert(T, 2) (w_end + convert(T, 2)) -w_end;
                     0 0 -w_end w_end]
            L_as_rev = L_as[perm, perm]
            Tp_as = T[1, 1, 2, 2]
            m_as = ones(T, 4)
            To_f = zeros(T, 4)
            To_r = zeros(T, 4)
            rf = logmean_heat_step!(To_f, Tp_as, m_as, L_as, one(T); gamma = convert(T, 2))
            rr = logmean_heat_step!(
                To_r, Tp_as[perm], m_as, L_as_rev, one(T); gamma = convert(T, 2))
            @test rf.converged && rf.iterations >= 2
            @test rr.converged && rr.iterations >= 2
            @test eltype(To_f) === T && eltype(To_r) === T
            @test To_f[1] > convert(T, 1.35) && To_f[4] < convert(T, 1.65)
            @test isapprox(To_f, To_r[perm]; rtol = T === Float64 ? 1e-12 : 1.0f-5)
            @test isapprox(sum(m_as .* To_f), sum(m_as .* Tp_as);
                rtol = T === Float64 ? 1e-12 : 1.0f-5)

            # Dual solver vertex-order invariance on asymmetric bridge within row_sym_tol
            w_end_d = T === Float64 ? ldexp(1.0, 20) : ldexp(1.0f0, 10)
            dw = convert(T, 32) * eps(T) * w_end_d
            w_hi_b = one(T) + dw
            L_dm_as = T[w_end_d -w_end_d 0 0;
                        -w_end_d (w_end_d + one(T)) -one(T) 0;
                        0 -w_hi_b (w_end_d + w_hi_b) -w_end_d;
                        0 0 -w_end_d w_end_d]
            L_dm_rev = L_dm_as[perm, perm]
            for (D_val, cc) in ((zero(T), :diagonal), (convert(T, 0.25), :fickian))
                mo_f = zeros(T, 4)
                Td_f = zeros(T, 4)
                mo_r = zeros(T, 4)
                Td_r = zeros(T, 4)
                rdf = dual_mass_heat_step!(
                    mo_f, Td_f, m_as, Tp_as, L_dm_as, one(T);
                    D = D_val, kappa = one(T), gamma = convert(T, 2), cross_coupling = cc)
                rdr = dual_mass_heat_step!(
                    mo_r, Td_r, m_as, Tp_as[perm], L_dm_rev, one(T);
                    D = D_val, kappa = one(T), gamma = convert(T, 2), cross_coupling = cc)
                @test rdf.converged && rdf.iterations >= 1
                @test rdr.converged && rdr.iterations >= 1
                @test eltype(Td_f) === T && eltype(mo_f) === T
                @test isapprox(mo_f, mo_r[perm]; rtol = convert(T, 64) * eps(T))
                @test isapprox(Td_f, Td_r[perm]; rtol = convert(T, 64) * eps(T))
            end
        end
    end

    # 2. Exact analytic Jacobian differentiating the edge-difference residual (implied diagonal)
    let
        # End-to-end 33-node Float16 star graph with diagonal perturbed within row_tol (-18.75%):
        # reading raw L[1, 1] = 26 makes J indefinite and hits MAXITERS, whereas implied diag = 32 converges
        n_star = 33
        L_star = zeros(Float16, n_star, n_star)
        L_star[1, 1] = Float16(26)
        for j in 2:n_star
            L_star[1, j] = -Float16(1)
            L_star[j, 1] = -Float16(1)
            L_star[j, j] = Float16(1)
        end
        Tp_star = fill(Float16(1), n_star)
        Tp_star[1] = Float16(2)
        To_star = zeros(Float16, n_star)
        r_star = logmean_heat_step!(
            To_star, Tp_star, ones(Float16, n_star), L_star, Float16(100);
            gamma = Float16(2))
        @test r_star.converged && r_star.iterations <= 5
        @test eltype(To_star) === Float16
        @test all(isfinite, To_star) && all(To_star .> Float16(0))
        U0_st = sum(Float32.(Tp_star))
        U1_st = sum(Float32.(To_star))
        @test abs(U1_st - U0_st) / U0_st <= Float32(4 * eps(Float16))

        # Direct Jacobian vs ForwardDiff (Float64 & Float32) and exact edge-difference derivative (Float16)
        L16_d = Float16[1.0078125 -1; -1 1]
        To16_d = zeros(Float16, 2)
        r16_d = logmean_heat_step!(
            To16_d, Float16[1, 2], ones(Float16, 2), L16_d, Float16(1); gamma = Float16(2))
        @test r16_d.converged && r16_d.iterations <= 3
        @test abs(Float32(sum(To16_d)) - 3.0f0) / 3.0f0 <= Float32(4 * eps(Float16))

        let
            # Check _assemble_logmean_heat_jacobian! on Float16[1.0078125 -1; -1 1]
            c16 = Float16[1, 1]
            dT16 = Float16[0.5, 0.5]
            al16 = Float16[1, 1]
            kL16 = Int[0, 0]
            cn16 = Int[1, 2]
            J16 = zeros(Float16, 2, 2)
            Magnetohydrodynamics._assemble_logmean_heat_jacobian!(
                J16, c16, dT16, L16_d, al16, kL16, cn16, 0, 2)
            @test J16 == Float16[1.5 -0.5; -0.5 1.5]
        end

        for T in (Float64, Float32)
            # 4-node complete graph with L[1, 1] perturbed by +20 * eps(T) (within row_tol = 24 * eps(T))
            L_p = fill(-one(T), 4, 4)
            for i in 1:4
                L_p[i, i] = convert(T, 3)
            end
            L_p[1, 1] = convert(T, 3) * (one(T) + convert(T, 20) * eps(T))
            Tp_p = T[1.1, 2.3, 0.7, 1.9]
            Tc_p = T[1.4, 1.8, 1.1, 1.6]
            c_p = T[0.8, 1.2, 0.9, 1.1]
            al_p = T[1.5, 1.5, 1.5, 1.5]
            kL_p = Int[1, 1, 1, 1]
            cn_p = Int[1, 2, 3, 4]
            Tb_p = zeros(T, 4)
            dTb_p = zeros(T, 4)
            for a in 1:4
                tb, _, db = Magnetohydrodynamics._logmean_with_partials_unchecked(
                    Tp_p[a], Tc_p[a])
                Tb_p[a] = tb
                dTb_p[a] = db
            end
            J_ana = zeros(T, 4, 4)
            Magnetohydrodynamics._assemble_logmean_heat_jacobian!(
                J_ana, c_p, dTb_p, L_p, al_p, kL_p, cn_p, 0, 4)
            res_fn = Tv -> begin
                R = eltype(Tv)
                out = Vector{R}(undef, 4)
                tbar = [logmean(convert(R, Tp_p[a]), Tv[a]) for a in 1:4]
                for a in 1:4
                    lt = zero(R)
                    for b in 1:4
                        b == a && continue
                        w_ab = Magnetohydrodynamics._pos_edge_weight(L_p, a, b)
                        lt += ldexp(w_ab, -kL_p[a]) * (tbar[a] - tbar[b])
                    end
                    out[a] = c_p[a] * (Tv[a] - Tp_p[a]) + al_p[a] * lt
                end
                return out
            end
            J_ad = ForwardDiff.jacobian(res_fn, Tc_p)
            @test norm(J_ana .- J_ad) <= convert(T, 8) * eps(T) * opnorm(J_ad)

            # Perturbed-diagonal complete graph with wide Tp in dual_mass_heat_step!
            hi_p = T === Float64 ? ldexp(one(T), 55) : ldexp(one(T), 25)
            Tp_dp = T[hi_p, one(T), one(T), one(T)]
            m_dp = ones(T, 4)
            mo_dp = zeros(T, 4)
            To_dp = zeros(T, 4)
            r_dp = dual_mass_heat_step!(
                mo_dp, To_dp, m_dp, Tp_dp, L_p, convert(T, 100);
                D = zero(T), kappa = one(T), gamma = convert(T, 2))
            @test r_dp.converged
            @test eltype(mo_dp) === T && eltype(To_dp) === T
            @test all(isfinite, mo_dp) && all(mo_dp .> zero(T))
            @test all(isfinite, To_dp) && all(To_dp .> zero(T))
            @test isapprox(sum(mo_dp .* To_dp), sum(m_dp .* Tp_dp);
                rtol = T === Float64 ? 1e-12 : 1.0f-4)
        end

        # Perturbed-diagonal Laplacians in dual_mass_heat_step! (Float16 33-node star and 2x2)
        let
            m_star = ones(Float16, n_star)
            mo_s0 = zeros(Float16, n_star)
            To_s0 = zeros(Float16, n_star)
            r_s0 = dual_mass_heat_step!(
                mo_s0, To_s0, m_star, Tp_star, L_star, Float16(100);
                D = Float16(0), kappa = Float16(1), gamma = Float16(2))
            @test r_s0.converged
            @test eltype(mo_s0) === Float16 && eltype(To_s0) === Float16
            @test all(isfinite, mo_s0) && all(mo_s0 .> Float16(0))
            @test all(isfinite, To_s0) && all(To_s0 .> Float16(0))
            U0_s0 = sum(Float32.(m_star) .* Float32.(Tp_star))
            U1_s0 = sum(Float32.(mo_s0) .* Float32.(To_s0))
            @test abs(U1_s0 - U0_s0) / U0_s0 <= Float32(4 * eps(Float16))

            Tp_star_hi = fill(Float16(1), n_star)
            Tp_star_hi[1] = Float16(2048)
            mo_s1 = zeros(Float16, n_star)
            To_s1 = zeros(Float16, n_star)
            r_s1 = dual_mass_heat_step!(
                mo_s1, To_s1, m_star, Tp_star_hi, L_star, Float16(100);
                D = Float16(0.25), kappa = Float16(1), gamma = Float16(2),
                cross_coupling = :fickian)
            @test r_s1.converged
            @test eltype(mo_s1) === Float16 && eltype(To_s1) === Float16
            @test all(isfinite, mo_s1) && all(mo_s1 .> Float16(0))
            @test all(isfinite, To_s1) && all(To_s1 .> Float16(0))

            mo_d2 = zeros(Float16, 2)
            To_d2 = zeros(Float16, 2)
            r_d2 = dual_mass_heat_step!(
                mo_d2, To_d2, ones(Float16, 2), Float16[1, 2048], L16_d, Float16(100);
                D = Float16(0), kappa = Float16(1), gamma = Float16(2))
            @test r_d2.converged
            @test eltype(mo_d2) === Float16 && eltype(To_d2) === Float16
            @test abs(Float32(sum(mo_d2 .* To_d2)) - 2049.0f0) / 2049.0f0 <=
                  Float32(4 * eps(Float16))

            # _pos_implied_row_scale Float16 mantissa carry branch (m_La >= 2 -> k1 == 1, m1 == 1)
            w_carry = Float16[1.0, 0.999, 0.0006]
            L_c16 = zeros(Float16, 4, 4)
            for (j, wj) in zip(2:4, w_carry)
                L_c16[1, j] = -wj
                L_c16[j, 1] = -wj
                L_c16[j, j] = wj
                L_c16[1, 1] += wj
            end
            k1, m1 = Magnetohydrodynamics._pos_implied_row_scale(
                L_c16, [1, 2, 3, 4], 0, 4, 1)
            @test k1 == 1 && m1 == one(Float16)
            @test ldexp(m1, k1) == Float16(2)
        end
    end

    # 3. O(nc^2)-per-threshold single-pass cluster balance: 250-cell isothermal chain
    #    (w_i = 2^(-4i), dt = 32) with 0-byte warm allocation + 12-cell multi-cluster non-isothermal chain
    let
        n250 = 250
        L250 = zeros(Float64, n250, n250)
        for i in 1:(n250 - 1)
            w = ldexp(1.0, -4 * i)
            L250[i, i + 1] = -w
            L250[i + 1, i] = -w
            L250[i, i] += w
            L250[i + 1, i + 1] += w
        end
        ws250 = LogMeanHeatWorkspace{Float64}(n250)
        T250_prev = ones(Float64, n250)
        T250_out = zeros(Float64, n250)
        m250 = ones(Float64, n250)
        r250 = logmean_heat_step!(
            T250_out, T250_prev, m250, L250, 32.0;
            gamma = 2.0, maxiter = 5, workspace = ws250)
        @test r250.converged && r250.iterations == 0
        @test T250_out == T250_prev
        @test eltype(T250_out) === Float64
        if Base.JLOptions().check_bounds != 1
            f_lm250 = (tn, tp, mv, Lm, d, w) -> logmean_heat_step!(
                tn, tp, mv, Lm, d; gamma = 2.0, kappa = 1.0, maxiter = 5, workspace = w)
            @test _mt4_alloc6(f_lm250, T250_out, T250_prev, m250, L250, 32.0, ws250) == 0
        end

        for T in (Float64, Float32)
            w_s = T === Float64 ? ldexp(one(T), 36) : ldexp(one(T), 16)
            w_m = T === Float64 ? ldexp(one(T), 18) : ldexp(one(T), 8)
            L12 = zeros(T, 12, 12)
            ws_edges = (
                w_s, w_s, one(T), w_s, w_s, w_m, w_s, w_s, one(T), w_s, w_s)
            for i in 1:11
                w = ws_edges[i]
                L12[i, i + 1] -= w
                L12[i + 1, i] -= w
                L12[i, i] += w
                L12[i + 1, i + 1] += w
            end
            m_hi = T === Float64 ? convert(T, 1e10) : convert(T, 1.0f5)
            m12 = T[m_hi, m_hi, m_hi, one(T), one(T), one(T),
                one(T), one(T), one(T), m_hi, m_hi, m_hi]
            Tp12 = T[1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2]
            To12 = zeros(T, 12)
            ws12 = LogMeanHeatWorkspace{T}(12)
            r12 = logmean_heat_step!(
                To12, Tp12, m12, L12, one(T); gamma = convert(T, 2), workspace = ws12)
            @test r12.converged && r12.iterations >= 2
            @test eltype(To12) === T
            @test To12[4] > convert(T, 1.1) && To12[9] > convert(T, 1.1)
            @test isapprox(sum(m12 .* To12), sum(m12 .* Tp12);
                rtol = T === Float64 ? 1e-12 : 1.0f-5)
            if Base.JLOptions().check_bounds != 1
                f_lm12 = (tn, tp, mv, Lm, d, w) -> logmean_heat_step!(
                    tn, tp, mv, Lm, d; gamma = convert(T, 2), kappa = one(T), workspace = w)
                @test _mt4_alloc6(f_lm12, To12, Tp12, m12, L12, one(T), ws12) == 0
            end
        end
    end

    # 4. Weak-cut balance checked unconditionally for nc > 2 (matching/smaller transport exponent)
    let
        L16_32 = Float16[32 -32 0 0; -32 33 -1 0; 0 -1 33 -32; 0 0 -32 32]
        Tp16 = Float16[1, 1, 2, 2]
        m16 = ones(Float16, 4)
        L64_32 = Float64.(L16_32)
        for (dt16, T2_lo, T3_hi) in (
            (Float16(1 / 32), Float16(1.015), Float16(1.985)),
            (Float16(1 / 64), Float16(1.008), Float16(1.992)))
            To16 = zeros(Float16, 4)
            r16 = logmean_heat_step!(
                To16, Tp16, m16, L16_32, dt16; gamma = Float16(2), kappa = Float16(1))
            To64_ref = zeros(Float64, 4)
            r64_ref = logmean_heat_step!(
                To64_ref, Float64.(Tp16), ones(Float64, 4), L64_32, Float64(dt16);
                gamma = 2.0, kappa = 1.0)
            @test r16.converged && r16.iterations >= 1 && r64_ref.converged
            @test eltype(To16) === Float16
            @test To16[2] > T2_lo && To16[3] < T3_hi
            @test isapprox(Float64.(To16), To64_ref; rtol = Float64(4 * eps(Float16)))
            U0 = sum(Float32.(m16) .* Float32.(Tp16))
            U1 = sum(Float32.(m16) .* Float32.(To16))
            @test abs(U1 - U0) / U0 <= Float32(4 * eps(Float16))
        end
        # Isothermal control still returns at iterations == 0
        Tp16_iso = fill(Float16(2), 4)
        To16_iso = zeros(Float16, 4)
        r16_iso = logmean_heat_step!(
            To16_iso, Tp16_iso, m16, L16_32, Float16(1 / 32);
            gamma = Float16(2), kappa = Float16(1))
        @test r16_iso.converged && r16_iso.iterations == 0
        @test To16_iso == Tp16_iso

        # Float32 and Float64 matching-exponent (e_dtkL_a == e_ca) companions
        for (T, w_eq, dt_eq, T1_min, tol_u) in (
            (Float32, ldexp(1.0f0, 18), ldexp(1.0f0, -18), 1.008f0, 1.0f-5),
            (Float64, ldexp(1.0, 46), ldexp(1.0, -46), 1.0 + 2e-11, 1e-12))
            L_eq = T[w_eq -w_eq 0 0; -w_eq (w_eq + one(T)) -one(T) 0;
                     0 -one(T) (w_eq + one(T)) -w_eq; 0 0 -w_eq w_eq]
            Tp_eq = T[1, 1, convert(T, 1e4), convert(T, 1e4)]
            m_eq = ones(T, 4)
            To_eq = zeros(T, 4)
            r_eq = logmean_heat_step!(
                To_eq, Tp_eq, m_eq, L_eq, dt_eq; gamma = convert(T, 2))
            @test r_eq.converged && r_eq.iterations >= 1
            @test eltype(To_eq) === T
            @test To_eq[1] > T1_min
            @test isapprox(sum(m_eq .* To_eq), sum(m_eq .* Tp_eq); rtol = tol_u)

            Tp_iso = fill(convert(T, 2), 4)
            To_iso = zeros(T, 4)
            r_iso = logmean_heat_step!(
                To_iso, Tp_iso, m_eq, L_eq, dt_eq; gamma = convert(T, 2))
            @test r_iso.converged && r_iso.iterations == 0
            @test To_iso == Tp_iso
        end
    end

    # 5. Dual pure-heat (D = 0, kappa > 0) local heat balance at all convergence gates
    let
        L16_32 = Float16[32 -32 0 0; -32 33 -1 0; 0 -1 33 -32; 0 0 -32 32]
        Tp16 = Float16[1, 1, 2, 2]
        m16 = ones(Float16, 4)
        for cc in (:diagonal, :fickian)
            mo16 = zeros(Float16, 4)
            To16 = zeros(Float16, 4)
            r16 = dual_mass_heat_step!(
                mo16, To16, m16, Tp16, L16_32, Float16(1);
                D = Float16(0), kappa = Float16(1), gamma = Float16(2), cross_coupling = cc)
            @test r16.converged && r16.iterations >= 1
            @test eltype(mo16) === Float16 && eltype(To16) === Float16
            @test To16[1] > Float16(1.25) && To16[4] < Float16(1.75)
            @test isapprox(mo16, m16; rtol = Float16(4) * eps(Float16))
            U0 = sum(Float32.(m16) .* Float32.(Tp16))
            U1 = sum(Float32.(mo16) .* Float32.(To16))
            @test abs(U1 - U0) / U0 <= Float32(4 * eps(Float16))

            # Paired isothermal control
            Tp16_iso = fill(Float16(2), 4)
            mo16_iso = zeros(Float16, 4)
            To16_iso = zeros(Float16, 4)
            r16_iso = dual_mass_heat_step!(
                mo16_iso, To16_iso, m16, Tp16_iso, L16_32, Float16(1);
                D = Float16(0), kappa = Float16(1), gamma = Float16(2), cross_coupling = cc)
            @test r16_iso.converged && r16_iso.iterations == 0
            @test To16_iso == Tp16_iso && mo16_iso == m16
        end

        # Float64 & Float32 D = 0 weak-cut companions, stiff-cluster unit-bridge guard, and 0-byte warm allocs
        for (T, w_mod, w_k12, w_k34, dt_stiff) in (
            (Float64, ldexp(1.0, 20), ldexp(1.0, 60), ldexp(1.0, 50), 1e20),
            (Float32, ldexp(1.0f0, 10), ldexp(1.0f0, 30), ldexp(1.0f0, 24), 1.0f8))
            L_mod = T[w_mod -w_mod 0 0; -w_mod (w_mod + one(T)) -one(T) 0;
                      0 -one(T) (w_mod + one(T)) -w_mod; 0 0 -w_mod w_mod]
            Tp_d = T[1, 1, 2, 2]
            mp_d = ones(T, 4)
            ws_dm = DualMassHeatWorkspace{T}(4)
            mo_d = zeros(T, 4)
            To_d = zeros(T, 4)
            r_dm = dual_mass_heat_step!(
                mo_d, To_d, mp_d, Tp_d, L_mod, one(T);
                D = zero(T), kappa = one(T), gamma = convert(T, 2), workspace = ws_dm)
            @test r_dm.converged && r_dm.iterations >= 1
            @test eltype(mo_d) === T && eltype(To_d) === T
            @test To_d[1] > convert(T, 1.3) && To_d[4] < convert(T, 1.7)
            @test isapprox(mo_d, mp_d; rtol = T === Float64 ? 1e-12 : 1.0f-5)
            @test isapprox(sum(mo_d .* To_d), sum(mp_d .* Tp_d);
                rtol = T === Float64 ? 1e-12 : 1.0f-5)

            # Ultra-stiff dt on uniform chain still converges cleanly under D = 0 and D = 1
            # (for m = 1, T_prev = [1, 1, 2, 2], discrete-gradient T_bar = const gives T = [2, 2, 1, 1])
            L_unif = T[1 -1 0 0; -1 2 -1 0; 0 -1 2 -1; 0 0 -1 1]
            mo_st = zeros(T, 4)
            To_st = zeros(T, 4)
            r_st0 = dual_mass_heat_step!(
                mo_st, To_st, mp_d, Tp_d, L_unif, dt_stiff;
                D = zero(T), kappa = one(T), gamma = convert(T, 2), workspace = ws_dm)
            @test r_st0.converged
            @test isapprox(To_st, T[2, 2, 1, 1];
                rtol = T === Float64 ? 1e-12 : 1.0f-4)

            r_st1 = dual_mass_heat_step!(
                mo_st, To_st, mp_d, Tp_d, L_unif, dt_stiff;
                D = one(T), kappa = one(T), gamma = convert(T, 2), workspace = ws_dm)
            @test r_st1.converged
            @test isapprox(To_st, T[2, 2, 1, 1];
                rtol = T === Float64 ? 1e-12 : 1.0f-4)

            # Two-stiff-cluster unit bridge below machine epsilon: returns non-convergent without mutation
            L_k77 = T[w_k12 -w_k12 0 0; -w_k12 (w_k12 + one(T)) -one(T) 0;
                      0 -one(T) (w_k34 + one(T)) -w_k34; 0 0 -w_k34 w_k34]
            m_sent = fill(convert(T, -5.0), 4)
            T_sent = fill(convert(T, -7.0), 4)
            mo_k77 = copy(m_sent)
            To_k77 = copy(T_sent)
            r_k77 = dual_mass_heat_step!(
                mo_k77, To_k77, mp_d, Tp_d, L_k77, one(T);
                D = zero(T), kappa = one(T), gamma = convert(T, 2), workspace = ws_dm)
            @test !r_k77.converged
            @test r_k77.status == GeometricSolvers.LINESEARCH_FAILED
            @test mo_k77 == m_sent && To_k77 == T_sent

            if Base.JLOptions().check_bounds != 1
                f_dm_w = (mo, to, mp, tp, Lm, w) -> dual_mass_heat_step!(
                    mo, to, mp, tp, Lm, one(T);
                    D = zero(T), kappa = one(T), gamma = convert(T, 2), workspace = w)
                @test _mt4_alloc6(f_dm_w, mo_d, To_d, mp_d, Tp_d, L_mod, ws_dm) == 0
            end
        end

        # Float16 stiff weak-cut (w = 128, u_frac < sqrt(eps(Float16)) -> rep_u > 0):
        # rejecting the non-balanced y_trial equilibrium predictor lets Newton converge accurately
        L16_128 = Float16[128 -128 0 0; -128 129 -1 0; 0 -1 129 -128; 0 0 -128 128]
        mo16_128 = zeros(Float16, 4)
        To16_128 = zeros(Float16, 4)
        r16_128 = dual_mass_heat_step!(
            mo16_128, To16_128, m16, Tp16, L16_128, Float16(1);
            D = Float16(0), kappa = Float16(1), gamma = Float16(2))
        @test r16_128.converged && r16_128.iterations >= 1
        @test eltype(To16_128) === Float16
        @test To16_128[1] > Float16(1.3) && To16_128[4] < Float16(1.7)
        U0_128 = sum(Float32.(m16) .* Float32.(Tp16))
        U1_128 = sum(Float32.(mo16_128) .* Float32.(To16_128))
        @test abs(U1_128 - U0_128) / U0_128 <= Float32(4 * eps(Float16))

        # Float32 stiff-bridge (w = 2^18, rep_u > 0) must never falsely accept equilibrium 1.5 at iter 0
        w32_18 = ldexp(1.0f0, 18)
        L32_18 = Float32[w32_18 -w32_18 0 0; -w32_18 (w32_18 + 1.0f0) -1.0f0 0;
                         0 -1.0f0 (w32_18 + 1.0f0) -w32_18; 0 0 -w32_18 w32_18]
        mo32_18 = fill(-5.0f0, 4)
        To32_18 = fill(-7.0f0, 4)
        r32_18 = dual_mass_heat_step!(
            mo32_18, To32_18, ones(Float32, 4), Float32[1, 1, 2, 2], L32_18, 1.0f0;
            D = 0.0f0, kappa = 1.0f0, gamma = 2.0f0)
        if r32_18.converged
            @test r32_18.status == GeometricSolvers.SUCCESS
            @test r32_18.iterations >= 1 && To32_18[1] < 1.4f0 && To32_18[4] > 1.6f0
        else
            @test r32_18.status == GeometricSolvers.LINESEARCH_FAILED
            @test mo32_18 == fill(-5.0f0, 4)
            @test To32_18 == fill(-7.0f0, 4)
        end

        # Iter-0 BE weak-cut D = 0 with rejected y_trial restores ws.Tb across Float16, Float32, Float64
        for (T, ws_val, ww_val, Tp_val) in (
            (Float16, Float16(1024), Float16(2.0^-8), Float16[1, 1, 2048, 2048]),
            (Float32, ldexp(1.0f0, 20), 1.0f-10,
            Float32[1, 1, ldexp(1.0f0, 25), ldexp(1.0f0, 25)]),
            (Float64, ldexp(1.0, 45), 1e-20,
            Float64[1.0, 1.0, ldexp(1.0, 54), ldexp(1.0, 54)])
        )
            L_tb = T[ws_val -ws_val 0 0;
                     -ws_val (ws_val + ww_val) -ww_val 0;
                     0 -ww_val (ws_val + ww_val) -ws_val;
                     0 0 -ws_val ws_val]
            m_tb = ones(T, 4)
            mo_tb = zeros(T, 4)
            To_tb = zeros(T, 4)
            r_tb = dual_mass_heat_step!(
                mo_tb, To_tb, m_tb, Tp_val, L_tb, one(T);
                D = zero(T), kappa = one(T), gamma = convert(T, 2))
            @test r_tb.converged && r_tb.iterations == 0
            @test eltype(mo_tb) === T && eltype(To_tb) === T
            @test all(isfinite, mo_tb) && all(mo_tb .> zero(T))
            @test all(isfinite, To_tb) && all(To_tb .> zero(T))
            @test To_tb[1] < convert(T, 10)
            if T === Float16
                U0_tb = sum(Float32.(m_tb) .* Float32.(Tp_val))
                U1_tb = sum(Float32.(mo_tb) .* Float32.(To_tb))
                @test abs(U1_tb - U0_tb) / U0_tb <= Float32(4 * eps(Float16))
            else
                @test isapprox(sum(mo_tb .* To_tb), sum(m_tb .* Tp_val);
                    rtol = T === Float64 ? 1e-12 : 1.0f-5)
            end
        end

        # Workspace alias guards cover the Float64 cluster scratch buffers
        ws_lm_al = LogMeanHeatWorkspace{Float64}(4)
        ws_dm_al = DualMassHeatWorkspace{Float64}(4)
        L_al = Float64[1 -1 0 0; -1 2 -1 0; 0 -1 2 -1; 0 0 -1 1]
        @test_throws r"^ArgumentError: logmean_heat_step!: T_next must not alias workspace\.cut_res_c" logmean_heat_step!(
            ws_lm_al.cut_res_c, ones(Float64, 4), ones(Float64, 4), L_al, 1.0;
            workspace = ws_lm_al)
        @test_throws r"^ArgumentError: logmean_heat_step!: T_next must not alias workspace\.cut_scale_c" logmean_heat_step!(
            ws_lm_al.cut_scale_c, ones(Float64, 4), ones(Float64, 4), L_al, 1.0;
            workspace = ws_lm_al)
        @test_throws r"^ArgumentError: dual_mass_heat_step!: T_next must not alias workspace\.cut_res_c" dual_mass_heat_step!(
            zeros(Float64, 4), ws_dm_al.cut_res_c, ones(Float64, 4), ones(Float64, 4),
            L_al, 1.0; workspace = ws_dm_al)
        @test_throws r"^ArgumentError: dual_mass_heat_step!: T_next must not alias workspace\.cut_scale_c" dual_mass_heat_step!(
            zeros(Float64, 4), ws_dm_al.cut_scale_c, ones(Float64, 4), ones(Float64, 4),
            L_al, 1.0; workspace = ws_dm_al)
    end
end

@testset "MetriplecticStrangSplitting: a NONFINITE retry counts the discarded solve (Float64 & Float32)" begin
    # The predictor history, shifted by `offset` from the state, gives the extrapolated guess.
    # On this setup (4x4 uniform mesh, p = 2, no dissipation, blob state, dt = 0.04, flexible
    # GMRES with MetriplecticMHDPreconditioner and EisenstatWalkerChoice2), an offset from 3 to
    # 1e3 makes the first reversible solve stop NONFINITE after at least one iteration, in
    # Float64 and Float32. At 1e4 it stops at the guess, before any JVP; at 0.1 and 1 it
    # converges without a retry.
    offset = 30
    for T in (Float64, Float32)
        mR, mZ = _mt4_meshes(T, 4, 4)
        mod = MetriplecticMHDPotential(mR, mZ, 2)
        u = _mt4_blob_state(mod; phi0 = convert(T, 0.05), vp_amp = convert(T, 0.04))
        dt = convert(T, 0.04)
        abstol = T === Float64 ? 1e-13 : 2.0f-6
        function strang_cache(predictor)
            pc = MetriplecticMHDPreconditioner(mod)
            ls = GMRES(; maxiter = 100, restart = 50, flexible = true,
                preconditioner = pc, forcing = EisenstatWalkerChoice2())
            return init_integrator(mod, MetriplecticStrangSplitting(), u, dt;
                linsolve = ls, predictor = predictor, f_abstol = abstol)
        end
        c = strang_cache(LinearExtrapolation())
        @test integrate!(u, c, 2).converged
        c.history.u1 .= u .- convert(T, offset)

        # The discarded solve, independently: a fresh solver from the same extrapolated guess.
        c_first = strang_cache(PreviousState())
        guess = similar(u)
        Magnetohydrodynamics._predict_at!(guess, u, c.history, dt, one(T))
        p_first = c_first.params.rev_params
        copyto!(p_first.u_prev, u)
        p_first.dt = dt
        _, st_first = GeometricSolvers.solve!(c_first.solver, guess, p_first)
        @test st_first.code == GeometricSolvers.NONFINITE
        @test st_first.iterations > 0
        jvp_first = Int(GeometricSolvers.jvp_calls(c_first.solver))
        @test jvp_first > 0

        # The retry solves from the state, as a step without a predictor does: its reference.
        c_ref = strang_cache(PreviousState())
        u_ref = copy(u)
        st_ref = step!(u_ref, c_ref)
        @test st_ref.code == GeometricSolvers.SUCCESS
        jvp_ref = c_ref.last_jvp_calls

        # The retry, independently: a fresh solver from the state.
        c_retry = strang_cache(PreviousState())
        x_retry = copy(u)
        p_retry = c_retry.params.rev_params
        copyto!(p_retry.u_prev, u)
        p_retry.dt = dt
        _, st_retry = GeometricSolvers.solve!(c_retry.solver, x_retry, p_retry)
        @test st_retry.code == GeometricSolvers.SUCCESS
        jvp_retry = Int(GeometricSolvers.jvp_calls(c_retry.solver))
        @test jvp_ref == jvp_retry

        u_before = copy(u)
        r = integrate!(u, c, 1)
        @test r.converged
        @test u != u_before
        @test isapprox(u, u_ref; rtol = 8 * eps(T))
        @test r.total_jvp_calls == jvp_first + jvp_ref
        @test c.last_jvp_calls == jvp_first + jvp_retry
        @test r.total_iterations == st_first.iterations + st_ref.iterations
        # The returned status counts the calls of the discarded solve and of the retry.
        @test r.status.f_calls == st_first.f_calls + st_retry.f_calls
        @test r.status.jvp_calls == jvp_first + jvp_retry
    end
end

@testset "MetriplecticStrangSplitting: the status counts the calls of the solves of its step (Float64 & Float32)" begin
    for T in (Float64, Float32)
        mR, mZ = _mt4_meshes(T, 4, 4)
        dt = convert(T, 0.04)
        abstol = T === Float64 ? 1e-13 : 2.0f-6
        mod = MetriplecticMHDPotential(
            mR, mZ, 2; dissipation = JorekViscosity(convert(T, 0.08)))
        u0 = _mt4_blob_state(mod; phi0 = convert(T, 0.05), vp_amp = convert(T, 0.04))
        function strang_cache(; kwargs...)
            pc = MetriplecticMHDPreconditioner(mod)
            ls = GMRES(; maxiter = 100, restart = 50, flexible = true,
                preconditioner = pc, forcing = EisenstatWalkerChoice2())
            return init_integrator(mod, MetriplecticStrangSplitting(), u0, dt;
                linsolve = ls, f_abstol = abstol, kwargs...)
        end

        # The three solves of a step, independently, on the solvers of a fresh cache: the
        # dissipative half-step, the reversible step and the dissipative half-step.
        c_ind = strang_cache()
        p_diss = c_ind.params.diss_params
        p_rev = c_ind.params.rev_params
        diss_solver = c_ind.params.diss_solver
        x1 = copy(u0)
        copyto!(p_diss.u_prev, u0)
        p_diss.dt = dt / 2
        _, st1 = GeometricSolvers.solve!(diss_solver, x1, p_diss)
        jvp1 = Int(GeometricSolvers.jvp_calls(diss_solver))
        project_constraints!(x1, mod)
        x2 = copy(x1)
        copyto!(p_rev.u_prev, x1)
        p_rev.dt = dt
        _, st2 = GeometricSolvers.solve!(c_ind.solver, x2, p_rev)
        jvp2 = Int(GeometricSolvers.jvp_calls(c_ind.solver))
        project_constraints!(x2, mod)
        x3 = copy(x2)
        copyto!(p_diss.u_prev, x2)
        _, st3 = GeometricSolvers.solve!(diss_solver, x3, p_diss)
        jvp3 = Int(GeometricSolvers.jvp_calls(diss_solver))
        project_constraints!(x3, mod)
        @test all(st -> st.code == GeometricSolvers.SUCCESS, (st1, st2, st3))
        @test all(>(0), (jvp1, jvp2, jvp3))

        c = strang_cache()
        u = copy(u0)
        st = step!(u, c)
        @test st.code == GeometricSolvers.SUCCESS
        @test u != u0
        @test isapprox(u, x3; rtol = 8 * eps(T))
        @test st.f_calls == st1.f_calls + st2.f_calls + st3.f_calls
        @test st.jvp_calls == jvp1 + jvp2 + jvp3
        @test c.last_jvp_calls == jvp1 + jvp2 + jvp3

        # A failed first dissipative half-step returns the status of its solve.
        c_fail = strang_cache(; max_iterations = 1)
        u = copy(u0)
        st = step!(u, c_fail)
        @test st.code == GeometricSolvers.MAXITERS
        @test u == u0
        c_ind1 = strang_cache(; max_iterations = 1)
        p_diss = c_ind1.params.diss_params
        x1 = copy(u0)
        copyto!(p_diss.u_prev, u0)
        p_diss.dt = dt / 2
        _, st1 = GeometricSolvers.solve!(c_ind1.params.diss_solver, x1, p_diss)
        jvp1 = Int(GeometricSolvers.jvp_calls(c_ind1.params.diss_solver))
        @test st1.code == GeometricSolvers.MAXITERS
        @test jvp1 > 0
        @test st.f_calls == st1.f_calls
        @test st.jvp_calls == jvp1
        @test c_fail.last_jvp_calls == jvp1

        # A failed reversible substep, with no dissipation, counts the calls of its solve.
        mod0 = MetriplecticMHDPotential(mR, mZ, 2)
        function strang_cache0()
            pc = MetriplecticMHDPreconditioner(mod0)
            ls = GMRES(; maxiter = 100, restart = 50, flexible = true,
                preconditioner = pc, forcing = EisenstatWalkerChoice2())
            return init_integrator(mod0, MetriplecticStrangSplitting(), u0, dt;
                linsolve = ls, f_abstol = abstol, max_iterations = 1)
        end
        c_fail0 = strang_cache0()
        u = copy(u0)
        st = step!(u, c_fail0)
        @test st.code == GeometricSolvers.MAXITERS
        @test u == u0
        c_ind0 = strang_cache0()
        p_rev = c_ind0.params.rev_params
        x2 = copy(u0)
        copyto!(p_rev.u_prev, u0)
        p_rev.dt = dt
        _, st2 = GeometricSolvers.solve!(c_ind0.solver, x2, p_rev)
        jvp2 = Int(GeometricSolvers.jvp_calls(c_ind0.solver))
        @test st2.code == GeometricSolvers.MAXITERS
        @test jvp2 > 0
        @test st.f_calls == st2.f_calls
        @test st.jvp_calls == jvp2
        @test c_fail0.last_jvp_calls == jvp2
    end
end

@testset "MetriplecticStrangSplitting: the status of a step merges the statuses of its substeps (Float64 & Float32)" begin
    merged = Magnetohydrodynamics._strang_merged_status
    for T in (Float64, Float32)
        function substep_status(
                f_calls, iterations, stepnorm, step_failures, promoted, jvp_calls)
            return GeometricSolvers.SolverStatus{T}(
                GeometricSolvers.SUCCESS, Int16(f_calls), Int32(iterations), convert(T, 0.25),
                convert(T, stepnorm), Int32(step_failures), promoted, false, Int16(jvp_calls),
                Int32(-1), T(NaN), T(NaN))
        end
        s1 = substep_status(20000, 3, 0.5, 1, false, 15000)
        s2 = substep_status(7, 11, 2.0, 0, true, 9)
        s3 = substep_status(20000, 5, 0.125, 2, false, 20000)

        # The code and the residual norm given; the rest summed, maximised or combined.
        st = @inferred merged(GeometricSolvers.MAXITERS, convert(T, 0.75), s1, s2)
        @test st isa GeometricSolvers.SolverStatus{T}
        @test st.code == GeometricSolvers.MAXITERS
        @test st.fnorm == convert(T, 0.75)
        @test st.f_calls == 20007
        @test st.jvp_calls == 15009
        @test st.iterations == 14
        @test st.stepnorm == convert(T, 2.0)
        @test st.step_failures == 1
        @test st.promoted

        # The calls saturate at typemax(Int16) and do not wrap.
        st = @inferred merged(GeometricSolvers.SUCCESS, convert(T, 0.5), s1, s2, s3)
        @test st.code == GeometricSolvers.SUCCESS
        @test st.fnorm == convert(T, 0.5)
        @test st.f_calls == typemax(Int16)
        @test st.jvp_calls == typemax(Int16)
        @test st.iterations == 19
        @test st.stepnorm == convert(T, 2.0)
        @test st.step_failures == 3
        @test st.promoted

        # One status keeps its counts.
        st = @inferred merged(GeometricSolvers.NONFINITE, T(NaN), s1)
        @test st.code == GeometricSolvers.NONFINITE
        @test isnan(st.fnorm)
        @test st.f_calls == 20000
        @test st.jvp_calls == 15000
        @test st.iterations == 3
        @test st.stepnorm == convert(T, 0.5)
        @test st.step_failures == 1
        @test !st.promoted
    end
end
