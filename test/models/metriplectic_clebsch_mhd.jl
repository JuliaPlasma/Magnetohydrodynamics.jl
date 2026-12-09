using ForwardDiff
using GeometricSolvers
using LinearAlgebra
using Magnetohydrodynamics
using Random
using SimpleSplines
using Test

const _MT6_ALLOC_RTOL = 0.0

@noinline _mt6_alloc1(f::F, a::A) where {F, A} = (f(a); @allocated f(a))
@noinline _mt6_alloc2(f::F, a::A, b::B) where {F, A, B} = (f(a, b); @allocated f(a, b))
@noinline function _mt6_alloc3(f::F, a::A, b::B, c::C) where {F, A, B, C}
    f(a, b, c)
    return @allocated f(a, b, c)
end
@noinline function _mt6_alloc4(f::F, a::A, b::B, c::C, d::D) where {F, A, B, C, D}
    f(a, b, c, d)
    return @allocated f(a, b, c, d)
end
@noinline function _mt6_alloc5(f::F, a::A, b::B, c::C, d::D, e::E) where {F, A, B, C, D, E}
    f(a, b, c, d, e)
    return @allocated f(a, b, c, d, e)
end
@noinline function _mt6_alloc6(
        f::F, a::A, b::B, c::C, d::D, e::E, g::G
) where {F, A, B, C, D, E, G}
    f(a, b, c, d, e, g)
    return @allocated f(a, b, c, d, e, g)
end

struct _MT6OffsetVector{T} <: AbstractVector{T}
    data::Vector{T}
end
Base.size(v::_MT6OffsetVector) = size(v.data)
Base.axes(v::_MT6OffsetVector) = (0:(length(v.data) - 1),)
Base.getindex(v::_MT6OffsetVector, i::Int) = v.data[i + 1]
Base.setindex!(v::_MT6OffsetVector, x, i::Int) = (v.data[i + 1] = x)

struct _MT6DummyDissipation <: AbstractMetriplecticDissipation end

function _mt6_gmres(pc)
    return GeometricSolvers.GMRES(;
        maxiter = 100, restart = 50, flexible = true,
        preconditioner = pc, forcing = GeometricSolvers.EisenstatWalkerChoice2())
end

function _mt6_mesh(::Type{T}, nR::Int, nZ::Int; graded::Bool = false) where {T}
    if graded
        return GradedMesh(nR, convert(T, 9.5) .. convert(T, 10.5)),
        GradedMesh(nZ, convert(T, -0.5) .. convert(T, 0.5))
    else
        return UniformMesh(nR, convert(T, 9.5) .. convert(T, 10.5)),
        UniformMesh(nZ, convert(T, -0.5) .. convert(T, 0.5))
    end
end

function _mt6_smooth_blobs(::Type{T}) where {T}
    return ((convert(T, 9.95), convert(T, 0.04), convert(T, 0.18),
        convert(T, 0.7), convert(T, 8.0)),)
end

function _mt6_asymmetric_blobs(::Type{T}) where {T}
    return (
        (convert(T, 9.90), convert(T, 0.06), convert(T, 0.18),
            convert(T, 0.7), convert(T, 8.0)),
        (convert(T, 10.12), convert(T, -0.08), convert(T, 0.20),
            convert(T, 0.4), convert(T, 5.0))
    )
end

function _mt6_eval_label_jacobian(model::MetriplecticMHDAugmentedClebsch{T}, u) where {T}
    lay = model.layout
    fs_f = model.space.dynamical.m
    a_c = field_view(u, lay, :a)
    b_c = field_view(u, lay, :b)
    aR = fs_f.X1T * a_c * fs_f.Y0
    aZ = fs_f.X0T * a_c * fs_f.Y1
    bR = fs_f.X1T * b_c * fs_f.Y0
    bZ = fs_f.X0T * b_c * fs_f.Y1
    R_q = model.R_q
    ab = [R_q[i] * (aR[i, j] * bZ[i, j] - aZ[i, j] * bR[i, j])
          for i in eachindex(R_q), j in axes(aR, 2)]
    return ab
end

function _mt6_deform_labels!(
        u::Vector{T}, model::MetriplecticMHDAugmentedClebsch{T};
        eps_a = convert(T, 0.12), eps_b = convert(T, 0.09)
) where {T}
    lay = model.layout
    fs_f = model.space.dynamical.m
    R_q, Z_q = model.R_q, model.Z_q
    W_w = fs_f.W_weighted
    pi_T = convert(T, π)
    two = convert(T, 2)
    a_q = [log(R_q[i]) + eps_a * sin(pi_T * Z_q[j])
           for i in eachindex(R_q), j in eachindex(Z_q)]
    b_q = [Z_q[j] + eps_b * cos(two * pi_T * a_q[i, j])
           for i in eachindex(R_q), j in eachindex(Z_q)]
    a_c = field_view(u, lay, :a)
    b_c = field_view(u, lay, :b)
    SimpleSplines.mass_solve!(
        a_c, model.M_free_mu, fs_f.X0 * (a_q .* W_w) * fs_f.Y0T, model.work.work_free)
    SimpleSplines.mass_solve!(
        b_c, model.M_free_mu, fs_f.X0 * (b_q .* W_w) * fs_f.Y0T, model.work.work_free)
    return u
end

function _mt6_make_nontrivial_state(
        model::MetriplecticMHDClebsch{T};
        alpha0 = convert(T, 0.08),
        lambda0 = convert(T, -0.06)
) where {T}
    return blob_metriplectic_mhd(
        model; blobs = _mt6_asymmetric_blobs(T), alpha0 = alpha0, lambda0 = lambda0)
end

function _mt6_make_nontrivial_state(
        model::MetriplecticMHDAugmentedClebsch{T};
        phi0 = convert(T, 0.04),
        alpha0 = convert(T, 0.07),
        lambda0 = convert(T, -0.05),
        pi_a0 = convert(T, 0.03),
        pi_b0 = convert(T, -0.04),
        deform = false
) where {T}
    u = blob_metriplectic_mhd(
        model;
        blobs = _mt6_asymmetric_blobs(T),
        phi0 = phi0, alpha0 = alpha0, lambda0 = lambda0,
        pi_a0 = pi_a0, pi_b0 = pi_b0)
    if deform
        _mt6_deform_labels!(u, model)
        project_constraints!(u, model)
    end
    return u
end

function _mt6_spectral_norm_lb(J_mat::Matrix{Float64})
    n = size(J_mat, 2)
    x = fill(inv(sqrt(Float64(n))), n)
    y = Vector{Float64}(undef, size(J_mat, 1))
    sigma = 0.0
    for _ in 1:16
        mul!(y, J_mat, x)
        ny = norm(y)
        (isfinite(ny) && ny > 0.0) || break
        sigma = ny
        mul!(x, transpose(J_mat), y)
        nx = norm(x)
        (isfinite(nx) && nx > 0.0) || break
        x ./= nx
    end
    return sigma
end

function _mt6_check_forwarddiff_jvp(
        model, u::Vector{T}, v::Vector{T}; tol_ulps = convert(T, 8)
) where {T}
    n = state_length(model)
    Jv = Vector{T}(undef, n)
    jvp!(Jv, model, u, v)
    @test eltype(Jv) === T
    @test all(isfinite, Jv)

    # Exact ForwardDiff directional derivative using a shared Dual tag
    D = ForwardDiff.Dual{Nothing, T, 1}
    u_d = D[D(u[i], ForwardDiff.Partials((v[i],))) for i in 1:n]
    r_d = Vector{D}(undef, n)
    residual!(r_d, model, u_d)
    Jv_ad = T[ForwardDiff.partials(r_d[i], 1) for i in 1:n]
    @test eltype(Jv_ad) === T

    scale = max(norm(Jv_ad), one(T))
    err = norm(Jv .- Jv_ad)
    if err > tol_ulps * eps(T) * scale
        # Rigorous spectral-norm lower bound sigma <= ||J||_2 via power iteration (no LAPACK SVD)
        J_mat = Matrix{Float64}(undef, n, n)
        e_k = zeros(T, n)
        col = Vector{T}(undef, n)
        for k in 1:n
            e_k[k] = one(T)
            jvp!(col, model, u, e_k)
            e_k[k] = zero(T)
            J_mat[:, k] .= Float64.(col)
        end
        scale = max(scale, convert(T, _mt6_spectral_norm_lb(J_mat)) * norm(v))
    end
    @test err <= tol_ulps * eps(T) * scale
    return err / scale
end

function _mt6_check_forwarddiff_dg_jvp(
        model, u_prev::Vector{T}, u_next::Vector{T}, v::Vector{T}, dt::T;
        tol_ulps = convert(T, 8)
) where {T}
    n = state_length(model)
    Jv = Vector{T}(undef, n)
    Magnetohydrodynamics.dg_jvp!(Jv, model, u_prev, u_next, v, dt)
    @test eltype(Jv) === T
    @test all(isfinite, Jv)

    D = ForwardDiff.Dual{Nothing, T, 1}
    un_d = D[D(u_next[i], ForwardDiff.Partials((v[i],))) for i in 1:n]
    F_d = Vector{D}(undef, n)
    Magnetohydrodynamics.dg_residual!(F_d, model, u_prev, un_d, dt)
    Jv_ad = T[ForwardDiff.partials(F_d[i], 1) for i in 1:n]
    @test eltype(Jv_ad) === T

    scale = max(norm(Jv_ad), one(T))
    err = norm(Jv .- Jv_ad)
    if err > tol_ulps * eps(T) * scale
        J_mat = Matrix{Float64}(undef, n, n)
        e_k = zeros(T, n)
        col = Vector{T}(undef, n)
        for k in 1:n
            e_k[k] = one(T)
            Magnetohydrodynamics.dg_jvp!(col, model, u_prev, u_next, e_k, dt)
            e_k[k] = zero(T)
            J_mat[:, k] .= Float64.(col)
        end
        scale = max(scale, convert(T, _mt6_spectral_norm_lb(J_mat)) * norm(v))
    end
    @test err <= tol_ulps * eps(T) * scale
    return err / scale
end

# ---------------------------------------------------------------------------
# 1. MetriplecticMHDClebsch: construction, Noether entropy, conservation,
#    symplectic integration, and Proposition 4.2 obstruction diagnostics
# ---------------------------------------------------------------------------

@testset "MetriplecticMHDClebsch construction, Noether-momentum entropy, and conservation" begin
    for T in Any[Float64, Float32]
        for graded in (false, true), br_sym in (:cyclic, :raw)

            mR, mZ = _mt6_mesh(T, 5, 4; graded = graded)
            cl = MetriplecticMHDClebsch(mR, mZ, 2; bracket = br_sym)
            @test eltype(cl) === T
            @test eltype(typeof(cl)) === T
            @test has_gauge(cl) === false
            @test dynamical_fields(cl) == (:m, :stilde, :alpha, :lambda)
            @test algebraic_fields(cl) == (:phi,)

            # TensorProductBasis constructor
            b_free = SimpleSplines.basis(field_space(cl).dynamical.m)
            cl_b = MetriplecticMHDClebsch(b_free; bracket = br_sym)
            @test state_length(cl_b) == state_length(cl)
            @test eltype(cl_b) === T

            # Rest state edge: alpha = lambda = 0 => exact Phi = 0
            u_rest = blob_metriplectic_mhd(cl; blobs = _mt6_smooth_blobs(T))
            @test eltype(u_rest) === T
            @test all(iszero, field_view(u_rest, layout(cl), :alpha))
            @test all(iszero, field_view(u_rest, layout(cl), :lambda))
            @test all(iszero, field_view(u_rest, layout(cl), :phi))
            vp_rest = momentum_map(cl, u_rest)
            @test eltype(vp_rest) === T
            @test all(iszero, vp_rest)

            # Non-trivial state and Noether gauge symmetry lambda -> lambda + c
            u = _mt6_make_nontrivial_state(cl)
            @test eltype(u) === T
            vp0 = momentum_map(cl, u)
            inv0 = invariants(cl, u)
            @test eltype(vp0) === T
            @test typeof(inv0.energy) === T
            @test typeof(inv0.mass) === T
            @test typeof(inv0.entropy) === T

            # Constant shift lambda -> lambda + c leaves momentum_map, phi, and H invariant
            c_shift = convert(T, 2.75)
            u_shift = copy(u)
            field_view(u_shift, layout(cl), :lambda) .+= c_shift
            vp_shift = momentum_map(cl, u_shift)
            M1_d, M2_d = cl.M_dir_mu.ops[1].M, cl.M_dir_mu.ops[2].M
            weak_diff = M1_d * (vp_shift .- vp0) * M2_d'
            weak_scale = max(
                norm(M1_d * vp0 * M2_d'),
                abs(c_shift) * norm(field_view(u, layout(cl), :stilde)), one(T))
            @test norm(weak_diff) <= convert(T, 256) * eps(T) * weak_scale
            project_constraints!(u_shift, cl)
            inv_shift = invariants(cl, u_shift)
            @test abs(inv_shift.energy - inv0.energy) <=
                  convert(T, 256) * eps(T) * max(abs(inv0.energy), one(T))

            # Canonical bracket {Htilde, Stilde}_can = -int Htilde_lambda dmu = -iota' * M^{-1} * r_stilde = 0
            r = similar(u)
            residual!(r, cl, u)
            r_st = field_view(r, layout(cl), :stilde)
            # 1' * r_st = -1' * T_bar(stilde, phi_pad) = 0
            noether_rate = abs(sum(r_st))
            @test noether_rate <= convert(T, 128) * eps(T) * max(norm(r_st), one(T))
            # Negative control: non-constant lambda shift changes momentum_map
            u_bad = copy(u)
            lam_bad = field_view(u_bad, layout(cl), :lambda)
            for j in axes(lam_bad, 2), i in axes(lam_bad, 1)

                lam_bad[i, j] += convert(T, 0.5) * convert(T, i) /
                                 convert(T, size(lam_bad, 1))
            end
            vp_bad = momentum_map(cl, u_bad)
            @test norm(vp_bad .- vp0) > convert(T, 1e-2) * norm(vp0)

            # T-parity: T(m, stilde, alpha, lambda, phi) = (m, stilde, -alpha, -lambda, -phi)
            u_rev = time_reversal(cl, u)
            @test eltype(u_rev) === T
            @test field_view(u_rev, layout(cl), :m) == field_view(u, layout(cl), :m)
            @test field_view(u_rev, layout(cl), :stilde) ==
                  field_view(u, layout(cl), :stilde)
            @test field_view(u_rev, layout(cl), :alpha) ==
                  -field_view(u, layout(cl), :alpha)
            @test field_view(u_rev, layout(cl), :lambda) ==
                  -field_view(u, layout(cl), :lambda)
            @test field_view(u_rev, layout(cl), :phi) == -field_view(u, layout(cl), :phi)
            @test norm(momentum_map(cl, u_rev) .+ vp0) <=
                  convert(T, 32) * eps(T) * max(norm(vp0), one(T))

            # Reversible residual is T-odd: T(r(u)) + r(T(u)) = 0 on dynamical block
            r_rev = similar(u)
            Tr = similar(u)
            residual!(r_rev, cl, u_rev)
            time_reversal!(Tr, cl, r)
            n_dyn = state_length(cl) - length(field_view(u, layout(cl), :phi))
            @test norm(view(Tr, 1:n_dyn) .+ view(r_rev, 1:n_dyn)) <=
                  convert(T, 64) * eps(T) * max(norm(view(r, 1:n_dyn)), one(T))

            if br_sym === :cyclic
                vs = verify_structure(cl, u)
                @test vs.passed
            end
        end

        # Ideal conservation under DiscreteGradient(), ImplicitMidpoint(), and GaussLegendreRK(2)
        mR, mZ = _mt6_mesh(T, 4, 4)
        cl = MetriplecticMHDClebsch(mR, mZ, 2)
        u0 = _mt6_make_nontrivial_state(cl; alpha0 = convert(T, 0.05), lambda0 = convert(T, -0.04))
        inv0 = invariants(cl, u0)
        dt = convert(T, 0.01)
        f_tol = T === Float64 ? 1e-13 : 2.0f-6

        # DiscreteGradient(): exact energy, mass, entropy conservation
        u_dg = copy(u0)
        pc = MetriplecticMHDPreconditioner(cl)
        c_dg = init_integrator(
            cl, DiscreteGradient(), u_dg, dt;
            linsolve = _mt6_gmres(pc), f_abstol = f_tol, f_reltol = f_tol)
        for _ in 1:4
            st = step!(u_dg, c_dg)
            @test st.code == GeometricSolvers.SUCCESS
        end
        @test norm(u_dg .- u0) > convert(T, 1e-5) * norm(u0)
        inv_dg = invariants(cl, u_dg)
        e_tol = T === Float64 ? 1e-12 : 5.0f-5
        m_tol = T === Float64 ? 1e-13 : 5.0f-6
        @test abs(inv_dg.energy - inv0.energy) / abs(inv0.energy) < e_tol
        @test abs(inv_dg.mass - inv0.mass) / abs(inv0.mass) < m_tol
        @test abs(inv_dg.entropy - inv0.entropy) / max(abs(inv0.entropy), one(T)) < m_tol

        # Symplectic ImplicitMidpoint() & GaussLegendreRK(2): exact mass/entropy, bounded energy
        for method in (ImplicitMidpoint(), GaussLegendreRK(2))
            u_sym = copy(u0)
            c_sym = init_integrator(
                cl, method, u_sym, dt;
                linsolve = LUFactorization(), f_abstol = f_tol, f_reltol = f_tol)
            for _ in 1:3
                st = step!(u_sym, c_sym)
                @test st.code == GeometricSolvers.SUCCESS
            end
            @test norm(u_sym .- u0) > convert(T, 1e-5) * norm(u0)
            inv_sym = invariants(cl, u_sym)
            @test abs(inv_sym.mass - inv0.mass) / abs(inv0.mass) < m_tol
            @test abs(inv_sym.entropy - inv0.entropy) / max(abs(inv0.entropy), one(T)) <
                  m_tol
            @test abs(inv_sym.energy - inv0.energy) / abs(inv0.energy) <
                  (T === Float64 ? 1e-5 : 5.0f-4)
        end

        # Verify spline degrees p in 1:4 construct cleanly
        for p in 1:4
            mR_p, mZ_p = _mt6_mesh(T, 4, 4)
            cl_p = MetriplecticMHDClebsch(mR_p, mZ_p, p)
            u_p = blob_metriplectic_mhd(cl_p; blobs = _mt6_smooth_blobs(T))
            @test eltype(u_p) === T
            @test all(iszero, field_view(u_p, layout(cl_p), :phi))
        end
    end
end

@testset "Proposition 4.2 minimal-Clebsch obstruction diagnostics" begin
    for T in Any[Float64, Float32]
        mR, mZ = _mt6_mesh(T, 8, 8)
        cl = MetriplecticMHDClebsch(mR, mZ, 3)
        fs_f = field_space(cl).dynamical.m
        R_q, Z_q = cl.R_q, cl.Z_q
        W_w = fs_f.W_weighted
        gamma = cl.gamma
        gm1 = gamma - one(T)

        # (1a) Symmetric Gaussian blob centered at (10.0, 0.0): {m, stilde} == 0 on midline Z = 0,
        #      nonzero off the midline (Z != 0)
        n_sym(r, z) = convert(T, 0.2) +
                      convert(T, 2.0) *
                      exp(-((r - convert(T, 10.0))^2 + z^2) / convert(T, 0.15)^2)
        T_sym(r, z) = one(T) +
                      convert(T, 20.0) *
                      exp(-((r - convert(T, 10.0))^2 + convert(T, 4.0) * z^2) /
                          convert(T, 0.20)^2)
        T_hom(r, z) = convert(T, 3.0) * n_sym(r, z)^gm1

        m_q = [n_sym(R_q[i], Z_q[j]) * R_q[i]^2
               for i in eachindex(R_q), j in eachindex(Z_q)]
        st_sym_q = [let nv = n_sym(R_q[i], Z_q[j]), tv = T_sym(R_q[i], Z_q[j]),
                        mv = nv * R_q[i]^2

                        mv / gm1 * log(tv / nv^gm1)
                    end
                    for i in eachindex(R_q), j in eachindex(Z_q)]
        st_hom_q = [let nv = n_sym(R_q[i], Z_q[j]), tv = T_hom(R_q[i], Z_q[j]),
                        mv = nv * R_q[i]^2

                        mv / gm1 * log(tv / nv^gm1)
                    end
                    for i in eachindex(R_q), j in eachindex(Z_q)]

        m_c = similar(cl.iota_free_mu)
        st_sym_c = similar(cl.iota_free_mu)
        st_hom_c = similar(cl.iota_free_mu)
        SimpleSplines.mass_solve!(
            m_c, cl.M_free_mu, fs_f.X0 * (m_q .* W_w) * fs_f.Y0T, cl.work.work_free)
        SimpleSplines.mass_solve!(
            st_sym_c, cl.M_free_mu, fs_f.X0 * (st_sym_q .* W_w) * fs_f.Y0T, cl.work.work_free)
        SimpleSplines.mass_solve!(
            st_hom_c, cl.M_free_mu, fs_f.X0 * (st_hom_q .* W_w) * fs_f.Y0T, cl.work.work_free)

        # Evaluate spline derivatives at Z = 0 midline and off-midline points
        bR_f, bZ_f = SimpleSplines.bases(SimpleSplines.basis(fs_f))
        eval_pb = (f_c, g_c, r, z) -> begin
            iR, vR = SimpleSplines.evaluate_all(bR_f, r)
            _, dR = SimpleSplines.evaluate_all(bR_f, r, 1)
            iZ, vZ = SimpleSplines.evaluate_all(bZ_f, z)
            _, dZ = SimpleSplines.evaluate_all(bZ_f, z, 1)
            fR = zero(T)
            fZ = zero(T)
            gR = zero(T)
            gZ = zero(T)
            for b in eachindex(vZ), a in eachindex(vR)

                fc = f_c[iR + a - 1, iZ + b - 1]
                gc = g_c[iR + a - 1, iZ + b - 1]
                fR += fc * dR[a] * vZ[b]
                fZ += fc * vR[a] * dZ[b]
                gR += gc * dR[a] * vZ[b]
                gZ += gc * vR[a] * dZ[b]
            end
            pb = r * (fR * gZ - fZ * gR)
            sc = r * (abs(fR * gZ) + abs(fZ * gR) + abs(fR * gR))
            return pb, sc
        end

        mid_tol = T === Float64 ? 1e-11 : 5.0f-5
        max_mid = zero(T)
        for r in range(convert(T, 9.8), convert(T, 10.2); length = 9)
            pb, sc = eval_pb(m_c, st_sym_c, r, zero(T))
            max_mid = max(max_mid, abs(pb) / max(sc, one(T)))
        end
        @test max_mid < mid_tol

        # Negative control: off the symmetry line {m, stilde} != 0
        pb_off, sc_off = eval_pb(m_c, st_sym_c, convert(T, 10.08), convert(T, 0.08))
        @test abs(pb_off) > convert(T, 1e-3) * sc_off

        # (1b) Homentropic profile: {m, stilde} == 0 everywhere on Omega
        max_hom = zero(T)
        for r in range(convert(T, 9.8), convert(T, 10.2); length = 5),
            z in range(convert(T, -0.2), convert(T, 0.2); length = 5)

            pb, sc = eval_pb(m_c, st_hom_c, r, z)
            max_hom = max(max_hom, abs(pb) / max(sc, one(T)))
        end
        @test max_hom < (T === Float64 ? 1e-4 : 5.0f-4)

        # (2) Non-surjectivity integral constraint on closed level curves of m:
        #     int_{D} {m, g} dmu = 0 for every smooth g, while a general viscous vorticity rate
        #     has nonzero integral over D
        m_rad(r, z) = exp(-((r - convert(T, 10.0))^2 + z^2) / convert(T, 0.05))
        g_any(r, z) = sin(convert(T, 5.0) * r) * cos(convert(T, 7.0) * z) + r * z^2
        # Analytic derivatives for exact quadrature check in precision T
        dm_dR(r, z) = -convert(T, 40.0) * (r - convert(T, 10.0)) * m_rad(r, z)
        dm_dZ(r, z) = -convert(T, 40.0) * z * m_rad(r, z)
        dg_dR(r, z) = convert(T, 5.0) * cos(convert(T, 5.0) * r) *
                      cos(convert(T, 7.0) * z) + z^2
        dg_dZ(r, z) = -convert(T, 7.0) * sin(convert(T, 5.0) * r) *
                      sin(convert(T, 7.0) * z) +
                      convert(T, 2.0) * r * z
        Nr_q, Nt_q = 48, 96
        r0_q = convert(T, 0.2)
        acc = zero(T)
        ref = zero(T)
        visc_acc = zero(T)
        two_pi = convert(T, 2) * convert(T, π)
        for ir in 1:Nr_q, it in 1:Nt_q

            rho = (convert(T, ir) - convert(T, 0.5)) * r0_q / convert(T, Nr_q)
            th = two_pi * convert(T, it - 1) / convert(T, Nt_q)
            rr = convert(T, 10.0) + rho * cos(th)
            zz = rho * sin(th)
            wq = rho * (r0_q / convert(T, Nr_q)) * (two_pi / convert(T, Nt_q)) / rr
            pb_v = rr * (dm_dR(rr, zz) * dg_dZ(rr, zz) - dm_dZ(rr, zz) * dg_dR(rr, zz))
            acc += pb_v * wq
            ref += abs(pb_v) * wq
            # Positive-sign viscous rate violates the zero-integral constraint
            visc_acc += exp(-(rho / convert(T, 0.1))^2) * wq
        end
        @test abs(acc) < convert(T, 1e-5) * ref
        @test abs(visc_acc) > convert(T, 1e-3)
    end
end

# ---------------------------------------------------------------------------
# 2. MetriplecticMHDAugmentedClebsch: lift, dissipation, conservation,
#    T-parity, J_aug convergence to Formulation II, and negative controls
# ---------------------------------------------------------------------------

@testset "MetriplecticMHDAugmentedClebsch lift, energy degeneracy, and negative controls" begin
    for T in Any[Float64, Float32]
        mR, mZ = _mt6_mesh(T, 6, 6)
        diss = CompositeDissipation(
            NewtonianViscosity(convert(T, 0.02), convert(T, 0.01)),
            OnsagerDiffusion(convert(T, 0.03), convert(T, 0.02); coupling = :type_a)
        )
        aug = MetriplecticMHDAugmentedClebsch(mR, mZ, 3; dissipation = diss)
        @test eltype(aug) === T
        @test dynamical_fields(aug) == (:m, :stilde, :a, :b, :alpha, :lambda, :pi_a, :pi_b)
        @test algebraic_fields(aug) == (:phi,)
        @test has_gauge(aug) === false

        # Rest state edge: exact Phi = 0, alpha = lambda = pi_a = pi_b = 0, {a, b} = 1
        u_rest = blob_metriplectic_mhd(aug; blobs = _mt6_smooth_blobs(T))
        @test all(iszero, field_view(u_rest, layout(aug), :phi))
        @test all(iszero, field_view(u_rest, layout(aug), :alpha))
        @test all(iszero, field_view(u_rest, layout(aug), :lambda))
        @test all(iszero, field_view(u_rest, layout(aug), :pi_a))
        @test all(iszero, field_view(u_rest, layout(aug), :pi_b))
        inv_rest = invariants(aug, u_rest)
        @test abs(inv_rest.label_jacobian_mean - one(T)) <= convert(T, 64) * eps(T)
        @test inv_rest.label_jacobian_error < (T === Float64 ? 1e-6 : 2.0f-4)

        # Non-trivial state with deformed area-preserving Lin labels {a, b} = 1
        u = _mt6_make_nontrivial_state(aug; deform = true)
        fs_f = field_space(aug).dynamical.m
        fs_d = field_space(aug).algebraic.phi
        R_q, Z_q = aug.R_q, aug.Z_q

        # Build pullback derivatives of Htilde = H o J_aug and an arbitrary functional Ftilde = F o J_aug
        H_derivs = Magnetohydrodynamics._clebsch_hamiltonian_pullback_derivs(aug, u)
        lift_H = Magnetohydrodynamics._clebsch_lift(aug, u, H_derivs)

        # Compare w_H with {a, b} * v (exact identity) and with v (up to deformed {a, b} - 1 error)
        ab_u = _mt6_eval_label_jacobian(aug, u)
        phi = field_view(u, layout(aug), :phi)
        pR = fs_d.X1T * phi * fs_d.Y0
        pZ = fs_d.X0T * phi * fs_d.Y1
        vR = [R_q[i] * pZ[i, j] for i in eachindex(R_q), j in eachindex(Z_q)]
        vZ = [-R_q[i] * pR[i, j] for i in eachindex(R_q), j in eachindex(Z_q)]
        # Exact T_q from m_q, st_q
        m_q = fs_f.X0T * field_view(u, layout(aug), :m) * fs_f.Y0
        st_q = fs_f.X0T * field_view(u, layout(aug), :stilde) * fs_f.Y0
        gm1 = aug.gamma - one(T)
        T_q = [gm1 * aug.V_q[i] * (m_q[i, j]^gm1) * exp(gm1 * (st_q[i, j] / m_q[i, j]))
               for i in eachindex(R_q), j in eachindex(Z_q)]

        @test max(norm(lift_H.w_R .- ab_u .* vR), norm(lift_H.w_Z .- ab_u .* vZ)) <=
              convert(T, 64) * eps(T) * max(norm(vR), norm(vZ))
        ab_err_u = maximum(abs.(ab_u .- one(T)))
        @test max(norm(lift_H.w_R .- vR), norm(lift_H.w_Z .- vZ)) <=
              convert(T, 2) * ab_err_u * max(norm(vR), norm(vZ))
        @test norm(lift_H.Fhat_st .- T_q) <= convert(T, 1e-3) * norm(T_q)

        # Also check canonical (undeformed) labels give w_H = v to ~1e-6 (Float64) / 2e-4 (Float32)
        u_can = _mt6_make_nontrivial_state(aug; deform = false)
        H_can = Magnetohydrodynamics._clebsch_hamiltonian_pullback_derivs(aug, u_can)
        lift_can = Magnetohydrodynamics._clebsch_lift(aug, u_can, H_can)
        phi_c = field_view(u_can, layout(aug), :phi)
        vR_c = [R_q[i] * (fs_d.X0T * phi_c * fs_d.Y1)[i, j]
                for i in eachindex(R_q), j in eachindex(Z_q)]
        vZ_c = [-R_q[i] * (fs_d.X1T * phi_c * fs_d.Y0)[i, j]
                for i in eachindex(R_q), j in eachindex(Z_q)]
        can_tol = T === Float64 ? 1e-5 : 3.0f-4
        @test max(norm(lift_can.w_R .- vR_c), norm(lift_can.w_Z .- vZ_c)) <=
              can_tol * max(norm(vR_c), norm(vZ_c))

        # Arbitrary test functional F: energy degeneracy (F, Htilde)_Clebsch == 0
        F_q = [convert(T, 0.3) * sin(convert(T, 2) * convert(T, π) * (R_q[i] - aug.R_min)) *
               cos(convert(T, π) * Z_q[j]) for i in eachindex(R_q), j in eachindex(Z_q)]
        F_m_q = [convert(T, 0.2) * cos(convert(T, π) * (R_q[i] - aug.R_min)) +
                 convert(T, 0.1) * Z_q[j] for i in eachindex(R_q), j in eachindex(Z_q)]
        F_st_q = [convert(T, 0.4) * sin(convert(T, π) * Z_q[j]) + convert(T, 0.15) * R_q[i]
                  for i in eachindex(R_q), j in eachindex(Z_q)]
        F_pia_q = F_q
        F_pib_q = [convert(T, -0.25) *
                   cos(convert(T, 2) * convert(T, π) * (R_q[i] - aug.R_min)) *
                   sin(convert(T, π) * Z_q[j]) for i in eachindex(R_q), j in eachindex(Z_q)]
        F_derivs = (; F_m = F_m_q, F_st = F_st_q, F_pia = F_pia_q, F_pib = F_pib_q)

        br_FF = Magnetohydrodynamics._clebsch_metric_bracket(aug, u, F_derivs, F_derivs)
        br_FH = Magnetohydrodynamics._clebsch_metric_bracket(aug, u, F_derivs, H_derivs)
        br_HF = Magnetohydrodynamics._clebsch_metric_bracket(aug, u, H_derivs, F_derivs)
        @test typeof(br_FF) === T
        @test br_FF > zero(T)
        @test abs(br_FH - br_HF) <= convert(T, 64) * eps(T) * max(abs(br_FF), one(T))
        # Energy degeneracy (F, Htilde)_Clebsch vanishes to {a, b} = 1 accuracy
        @test abs(br_FH) <= (T === Float64 ? 1e-4 : 1.0f-3) * br_FF

        # Negative control: omitting -w_F . grad(lambda) leaves Htilde_stilde != T and breaks (F, Htilde) = 0
        @test norm(H_derivs.F_st .- T_q) > convert(T, 1e-3) * norm(T_q)
        lift_H_no_shift = (;
            w_R = lift_H.w_R, w_Z = lift_H.w_Z,
            Fhat_m = lift_H.Fhat_m, Fhat_st = H_derivs.F_st)
        lift_F = Magnetohydrodynamics._clebsch_lift(aug, u, F_derivs)
        br_FH_broken = Magnetohydrodynamics._clebsch_metric_bracket_from_lifts(
            aug, u, lift_F, lift_H_no_shift)
        @test abs(br_FH_broken) > convert(T, 1e-2) * br_FF

        # Negative control: perturbing {a, b} != 1 breaks w_H = v proportionally to {a, b} - 1
        u_off = copy(u)
        a_off = field_view(u_off, layout(aug), :a)
        pert_q = [convert(T, 0.15) * (R_q[i] - aug.R_min) * (Z_q[j] + convert(T, 0.5))
                  for i in eachindex(R_q), j in eachindex(Z_q)]
        pert_c = similar(aug.iota_free_mu)
        SimpleSplines.mass_solve!(
            pert_c, aug.M_free_mu, fs_f.X0 * (pert_q .* fs_f.W_weighted) * fs_f.Y0T,
            aug.work.work_free)
        a_off .+= pert_c
        ab_off = _mt6_eval_label_jacobian(aug, u_off)
        @test maximum(abs.(ab_off .- one(T))) > convert(T, 1e-2)
        H_off = Magnetohydrodynamics._clebsch_hamiltonian_pullback_derivs(aug, u_off)
        lift_H_off = Magnetohydrodynamics._clebsch_lift(aug, u_off, H_off)
        # w_H = {a, b} * v identically
        @test max(norm(lift_H_off.w_R .- ab_off .* vR), norm(lift_H_off.w_Z .-
                                                             ab_off .* vZ)) <=
              convert(T, 64) * eps(T) * max(norm(vR), norm(vZ)) * convert(T, 100)
        # And w_H != v proportionally to {a, b} - 1
        @test max(norm(lift_H_off.w_R .- vR), norm(lift_H_off.w_Z .- vZ)) >
              convert(T, 1e-2) * max(norm(vR), norm(vZ))
    end
end

@testset "MetriplecticMHDAugmentedClebsch dissipation laws, T-parity, {a,b}=1, and Formulation II convergence" begin
    for T in Any[Float64, Float32]
        mR, mZ = _mt6_mesh(T, 6, 6)
        full_diss = CompositeDissipation(
            JorekViscosity(convert(T, 0.01); order = 1),
            NewtonianViscosity(convert(T, 0.008), convert(T, 0.004)),
            OnsagerDiffusion(
                convert(T, 0.015), convert(T, 0.01);
                coupling = :type_a, cross_coupling = :fickian)
        )
        aug = MetriplecticMHDAugmentedClebsch(mR, mZ, 2; dissipation = full_diss)
        aug_ideal = MetriplecticMHDAugmentedClebsch(mR, mZ, 2)

        # Zero-parameter dissipation short-circuits bit-for-bit to ideal
        zero_diss = CompositeDissipation(
            JorekViscosity(zero(T)),
            NewtonianViscosity(zero(T), zero(T)),
            OnsagerDiffusion(zero(T), zero(T))
        )
        aug_zero = MetriplecticMHDAugmentedClebsch(mR, mZ, 2; dissipation = zero_diss)
        @test aug_zero.dissipation === nothing
        u_test = _mt6_make_nontrivial_state(aug_ideal)
        r_id = similar(u_test)
        r_z = similar(u_test)
        residual!(r_id, aug_ideal, u_test)
        residual!(r_z, aug_zero, u_test)
        @test r_z == r_id

        # Anti-symplectic T-parity: T(q; p) = (q; -p), J_aug o T = T o J_aug,
        # reversible part is T-odd, dissipative part is T-even
        u = _mt6_make_nontrivial_state(aug; deform = true)
        u_rev = time_reversal(aug, u)
        @test eltype(u_rev) === T
        for fname in (:m, :stilde, :a, :b)
            @test field_view(u_rev, layout(aug), fname) == field_view(u, layout(aug), fname)
        end
        for fname in (:alpha, :lambda, :pi_a, :pi_b, :phi)
            @test field_view(u_rev, layout(aug), fname) ==
                  -field_view(u, layout(aug), fname)
        end
        vp = momentum_map(aug, u)
        vp_rev = momentum_map(aug, u_rev)
        @test norm(vp_rev .+ vp) <= convert(T, 64) * eps(T) * max(norm(vp), one(T))

        r_full = similar(u)
        r_full_rev = similar(u)
        r_rev_only = similar(u)
        r_rev_only_rev = similar(u)
        residual!(r_full, aug, u)
        residual!(r_full_rev, aug, u_rev)
        residual!(r_rev_only, aug_ideal, u)
        residual!(r_rev_only_rev, aug_ideal, u_rev)
        r_diss = r_full .- r_rev_only
        r_diss_rev = r_full_rev .- r_rev_only_rev

        Tr_rev = time_reversal(aug, r_rev_only)
        Tr_diss = time_reversal(aug, r_diss)
        n_dyn = state_length(aug) - length(field_view(u, layout(aug), :phi))
        parity_tol = convert(T, 128) * eps(T)
        # Reversible part is T-odd
        @test norm(view(Tr_rev, 1:n_dyn) .+ view(r_rev_only_rev, 1:n_dyn)) <=
              parity_tol * max(norm(view(r_rev_only, 1:n_dyn)), one(T))
        # Dissipative part is T-even
        @test norm(view(Tr_diss, 1:n_dyn) .- view(r_diss_rev, 1:n_dyn)) <=
              parity_tol * max(norm(view(r_diss, 1:n_dyn)), one(T))
        # Negative control: dissipative part is NOT T-odd
        @test norm(view(Tr_diss, 1:n_dyn) .+ view(r_diss_rev, 1:n_dyn)) >
              convert(T, 1e-2) * norm(view(r_diss, 1:n_dyn))

        # Pure advection of labels: D_t a = D_t b = 0 strictly (no dissipative terms in r_a, r_b)
        @test field_view(r_diss, layout(aug), :a) ==
              zeros(T, size(field_view(u, layout(aug), :a)))
        @test field_view(r_diss, layout(aug), :b) ==
              zeros(T, size(field_view(u, layout(aug), :b)))

        # Full-dissipation DiscreteGradient() integration:
        # {a, b} = 1 preserved, H_h conserved to {a,b}=1 accuracy, M_h conserved, Delta S_h >= 0
        dt = convert(T, 0.008)
        f_tol = T === Float64 ? 1e-12 : 5.0f-6
        u_run = _mt6_make_nontrivial_state(
            aug; phi0 = convert(T, 0.03), alpha0 = convert(T, 0.04),
            lambda0 = convert(T, -0.03))
        inv0 = invariants(aug, u_run)
        pc = MetriplecticMHDPreconditioner(aug)
        cache = init_integrator(
            aug, DiscreteGradient(), u_run, dt;
            linsolve = _mt6_gmres(pc), f_abstol = f_tol, f_reltol = f_tol)
        for _ in 1:4
            st = step!(u_run, cache)
            @test st.code == GeometricSolvers.SUCCESS
        end
        inv1 = invariants(aug, u_run)
        m_tol = T === Float64 ? 1e-12 : 1.0f-5
        @test abs(inv1.mass - inv0.mass) / abs(inv0.mass) < m_tol
        @test inv1.entropy > inv0.entropy # strictly positive entropy production under active dissipation
        @test abs(inv1.energy - inv0.energy) / abs(inv0.energy) <
              (T === Float64 ? 5e-5 : 5.0f-4)
        @test abs(inv1.label_jacobian_mean - one(T)) < (T === Float64 ? 5e-3 : 5.0f-3)
        @test inv1.label_jacobian_error < convert(T, 5e-2)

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
                aug_s; phi0 = convert(T, 0.02), alpha0 = convert(T, 0.03),
                lambda0 = convert(T, -0.02))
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

        # DiscreteGradient integration across order=2 JOREK, Newtonian, and Type B fickian/diagonal
        # channels using the same 3-operator CompositeDissipation concrete type
        for comp_d in Any[
            CompositeDissipation(
                JorekViscosity(convert(T, 1e-8); order = 2),
                NewtonianViscosity(convert(T, 0.01), convert(T, 0.005)),
                OnsagerDiffusion(
                    convert(T, 0.02), convert(T, 0.01);
                    coupling = :type_b, cross_coupling = :fickian)),
            CompositeDissipation(
                JorekViscosity(convert(T, 1e-8); order = 2),
                NewtonianViscosity(convert(T, 1e-4), zero(T)),
                OnsagerDiffusion(
                    convert(T, 0.02), convert(T, 0.01);
                    coupling = :type_b, cross_coupling = :diagonal))
        ]
            aug_i = MetriplecticMHDAugmentedClebsch(mR, mZ, 2; dissipation = comp_d)
            u_i = _mt6_make_nontrivial_state(
                aug_i; phi0 = convert(T, 0.02), alpha0 = convert(T, 0.03),
                lambda0 = convert(T, -0.02))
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

        # wall_bc = :dirichlet pins boundary DOFs of m and stilde when OnsagerDiffusion active
        aug_dir = MetriplecticMHDAugmentedClebsch(
            mR, mZ, 2; dissipation = full_diss, wall_bc = :dirichlet)
        u_dir = blob_metriplectic_mhd(aug_dir; blobs = _mt6_smooth_blobs(T))
        m_dir = field_view(u_dir, layout(aug_dir), :m)
        m_lift = field_space(aug_dir).dynamical.m.lift
        @test m_dir[1, :] == m_lift[1, :]
        @test m_dir[end, :] == m_lift[end, :]
        m_dir[1, :] .+= convert(T, 0.25)
        project_constraints!(u_dir, aug_dir)
        @test m_dir[1, :] == m_lift[1, :]
        c_dir = init_integrator(
            aug_dir, DiscreteGradient(), u_dir, dt;
            linsolve = _mt6_gmres(MetriplecticMHDPreconditioner(aug_dir)),
            f_abstol = f_tol, f_reltol = f_tol)
        @test step!(u_dir, c_dir).code == GeometricSolvers.SUCCESS
        m_dir2 = field_view(u_dir, layout(aug_dir), :m)
        @test norm(m_dir2[1, :] .- m_lift[1, :]) <= convert(T, 1e-4)
    end

    # J_aug-projected trajectory convergence to MetriplecticMHDPotential (Formulation II)
    # at rate O(h^(p+1)) under mesh refinement
    for p in (2, 3)
        T = Float64
        diss = CompositeDissipation(
            JorekViscosity(0.004; order = 1),
            NewtonianViscosity(0.005, 0.002),
            OnsagerDiffusion(0.01, 0.008; coupling = :type_a, cross_coupling = :fickian)
        )
        errs_phi = Float64[]
        errs_m = Float64[]
        errs_st = Float64[]
        dt = 0.005
        nsteps = 3
        for m_n in (5, 10)
            mR, mZ = _mt6_mesh(T, m_n, m_n)
            pot = MetriplecticMHDPotential(mR, mZ, p; dissipation = diss)
            aug = MetriplecticMHDAugmentedClebsch(mR, mZ, p; dissipation = diss)

            # Matching initial state with nontrivial Clebsch gauge (alpha0, lambda0 != 0)
            # so omitting -mdot*grad(alpha) - sdot*grad(lambda) breaks equivalence
            u_aug = blob_metriplectic_mhd(
                aug;
                blobs = _mt6_smooth_blobs(T),
                phi0 = 0.0, alpha0 = 0.08, lambda0 = -0.06, pi_a0 = 0.04, pi_b0 = -0.03)
            # Project u_aug via J_aug into MetriplecticMHDPotential initial condition
            u_pot = zeros(T, state_length(pot))
            field_view(u_pot, layout(pot), :m) .= field_view(u_aug, layout(aug), :m)
            field_view(u_pot, layout(pot), :stilde) .= field_view(u_aug, layout(aug), :stilde)
            field_view(u_pot, layout(pot), :varpi) .= momentum_map(aug, u_aug)
            project_constraints!(u_pot, pot)

            # Verify identical initial phi
            @test norm(field_view(u_pot, layout(pot), :phi) .-
                       field_view(u_aug, layout(aug), :phi)) <=
                  1e-11 * max(norm(field_view(u_pot, layout(pot), :phi)), 1.0)

            c_pot = init_integrator(
                pot, DiscreteGradient(), u_pot, dt;
                linsolve = _mt6_gmres(MetriplecticMHDPreconditioner(pot)),
                f_abstol = 1e-13, f_reltol = 1e-13)
            c_aug = init_integrator(
                aug, DiscreteGradient(), u_aug, dt;
                linsolve = _mt6_gmres(MetriplecticMHDPreconditioner(aug)),
                f_abstol = 1e-13, f_reltol = 1e-13)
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

            push!(errs_m, sqrt(sum(W_w .* dm_q .^ 2) / sum(W_w .* m_ref_q .^ 2)))
            push!(errs_st, sqrt(sum(W_w .* dst_q .^ 2) / sum(W_w .* st_ref_q .^ 2)))
            push!(errs_phi, sqrt(sum(W_w .* dp_q .^ 2) / sum(W_w .* p_ref_q .^ 2)))
        end
        rate_phi = log2(errs_phi[1] / errs_phi[2])
        @test errs_phi[2] < 5e-4
        @test rate_phi >= p + 0.5 # O(h^(p+1)) convergence under mesh refinement
        @test errs_m[2] < errs_m[1]
        @test errs_st[2] < errs_st[1]
    end
end

# ---------------------------------------------------------------------------
# 3. Exact gauge re-initialization reinitialize_labels!
# ---------------------------------------------------------------------------

@testset "reinitialize_labels! (:Z and :R axes, preservation, and sign/axis controls)" begin
    for T in Any[Float64, Float32]
        mR, mZ = _mt6_mesh(T, 8, 8)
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

        # Unsupported axis throws ArgumentError without mutating u
        u_guard = copy(u0)
        @test_throws r"^ArgumentError: reinitialize_labels!: axis must be :Z or :R" reinitialize_labels!(
            u_guard, aug; axis = :X)
        @test u_guard == u0
    end
end

# ---------------------------------------------------------------------------
# 4. ForwardDiff JVP checks (<= 8 * eps(T)) in Float64 and Float32
# ---------------------------------------------------------------------------

@noinline function _mt6_run_fd_case(model, dt, rng)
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
        dt = convert(T, 0.02)
        rng = MersenneTwister(1234)

        _mt6_run_fd_case(MetriplecticMHDClebsch(mR, mZ, 2), dt, rng)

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
            CompositeDissipation(
                JorekViscosity(convert(T, 0.008)),
                NewtonianViscosity(convert(T, 0.007), convert(T, 0.004)),
                OnsagerDiffusion(
                    convert(T, 0.015), convert(T, 0.01);
                    coupling = :type_b, cross_coupling = :fickian)
            )
        ]
            aug = MetriplecticMHDAugmentedClebsch(mR, mZ, 2; dissipation = diss)
            _mt6_run_fd_case(aug, dt, rng)
        end
    end
end

# ---------------------------------------------------------------------------
# 5. MetriplecticMHDPreconditioner Clebsch dispatch and 0-byte hot paths
# ---------------------------------------------------------------------------

@testset "MetriplecticMHDPreconditioner Clebsch dispatch and 0-byte hot paths" begin
    # Control proving the allocation helper detects allocations
    @test _mt6_alloc1(collect, [1.0, 2.0, 3.0]) > 0

    for T in Any[Float64, Float32]
        mR, mZ = _mt6_mesh(T, 5, 4)
        dt = convert(T, 0.01)
        f_tol = T === Float64 ? 1e-12 : 5.0f-6

        models = Any[
            MetriplecticMHDClebsch(mR, mZ, 2),
            MetriplecticMHDAugmentedClebsch(mR, mZ, 2),
            MetriplecticMHDAugmentedClebsch(
                mR, mZ, 2;
                dissipation = CompositeDissipation(
                    JorekViscosity(convert(T, 0.01)),
                    NewtonianViscosity(convert(T, 0.008), convert(T, 0.004)),
                    OnsagerDiffusion(
                        convert(T, 0.015), convert(T, 0.01);
                        coupling = :type_b, cross_coupling = :fickian)
                ))
        ]

        for model in models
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
            @test step!(u_pc, cache_pc).code == GeometricSolvers.SUCCESS
            F_chk = Vector{T}(undef, n)
            Magnetohydrodynamics.dg_residual!(F_chk, model, u_prev_chk, u_pc, dt)
            @test norm(F_chk) <= convert(T, 10) * f_tol * max(norm(u_pc), one(T))
            if model isa MetriplecticMHDClebsch
                u_lu = copy(u)
                cache_lu = init_integrator(
                    model, DiscreteGradient(), u_lu, dt;
                    linsolve = LUFactorization(), f_abstol = f_tol, f_reltol = f_tol)
                @test step!(u_lu, cache_lu).code == GeometricSolvers.SUCCESS
                @test norm(u_pc .- u_lu) <= (T === Float64 ? 1e-10 : 1.0f-4) * norm(u_lu)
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
                step!(u_pc, cache_pc)
                @test _mt6_alloc2(step!, u_pc, cache_pc) == 0
            end
        end
    end
end

# ---------------------------------------------------------------------------
# 6. Guards, decided edges, and hostile inputs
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
    end
end
