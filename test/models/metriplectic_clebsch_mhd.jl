using ForwardDiff
using GeometricSolvers
using LinearAlgebra
using Magnetohydrodynamics
using Random
using SimpleSplines
using Test

include("../helpers/clebsch_metric_bracket.jl")

@noinline _mt6_alloc1(f::F, a::A) where {F, A} = (f(a); @allocated f(a))
@noinline _mt6_alloc2(f::F, a::A, b::B) where {F, A, B} = (f(a, b); @allocated f(a, b))
@noinline function _mt6_alloc_step(u::U, cache::C) where {U, C}
    res_warm = step!(u, cache)
    bytes = @allocated (res = step!(u, cache))
    return bytes, res_warm.code, res.code
end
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
        alpha0 = convert(T, 0.07),
        lambda0 = convert(T, -0.05),
        pi_a0 = convert(T, 0.05),
        pi_b0 = convert(T, -0.04),
        deform = false
) where {T}
    u = blob_metriplectic_mhd(
        model;
        blobs = _mt6_asymmetric_blobs(T),
        alpha0 = alpha0, lambda0 = lambda0,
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
        @nospecialize(model), u::Vector{T}, v::Vector{T}; tol_ulps = convert(T, 8)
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
    @test all(isfinite, Jv_ad)

    scale = max(norm(Jv_ad), one(T))
    err = norm(Jv .- Jv_ad)
    @test isfinite(err) && isfinite(scale)
    if isfinite(err) && isfinite(scale) && err > tol_ulps * eps(T) * scale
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
    @test isfinite(err) && isfinite(scale)
    @test err <= tol_ulps * eps(T) * scale
    return err / scale
end

function _mt6_check_forwarddiff_dg_jvp(
        @nospecialize(model), u_prev::Vector{T}, u_next::Vector{T}, v::Vector{T}, dt::T;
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
    @test all(isfinite, Jv_ad)

    scale = max(norm(Jv_ad), one(T))
    err = norm(Jv .- Jv_ad)
    @test isfinite(err) && isfinite(scale)
    if isfinite(err) && isfinite(scale) && err > tol_ulps * eps(T) * scale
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
    @test isfinite(err) && isfinite(scale)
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
        # and genuinely nonzero pi_a and pi_b
        u = _mt6_make_nontrivial_state(aug; deform = true)
        @test norm(field_view(u, layout(aug), :pi_a)) > zero(T)
        @test norm(field_view(u, layout(aug), :pi_b)) > zero(T)
        @test norm(field_view(u, layout(aug), :phi)) > zero(T)
        fs_f = field_space(aug).dynamical.m
        fs_d = field_space(aug).algebraic.phi
        R_q, Z_q = aug.R_q, aug.Z_q

        # Build pullback derivatives of Htilde = H o J_aug and an arbitrary functional Ftilde = F o J_aug
        H_derivs = _clebsch_hamiltonian_pullback_derivs(aug, u)
        lift_H = _clebsch_lift(aug, u, H_derivs)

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
        H_can = _clebsch_hamiltonian_pullback_derivs(aug, u_can)
        lift_can = _clebsch_lift(aug, u_can, H_can)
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

        br_FF = _clebsch_metric_bracket(aug, u, F_derivs, F_derivs)
        br_FH = _clebsch_metric_bracket(aug, u, F_derivs, H_derivs)
        br_HF = _clebsch_metric_bracket(aug, u, H_derivs, F_derivs)
        @test typeof(br_FF) === T
        @test br_FF > zero(T)
        @test abs(br_FH - br_HF) <= convert(T, 64) * eps(T) * max(abs(br_FF), one(T))
        # Energy degeneracy (F, Htilde)_Clebsch vanishes to {a, b} = 1 accuracy
        @test abs(br_FH) <= (T === Float64 ? 1e-4 : 1.0f-3) * br_FF

        # Verify lifted metric bracket supports JorekViscosity (order=2) and OnsagerDiffusion (type_b)
        for d_br in Any[
            JorekViscosity(convert(T, 0.01); order = 2),
            OnsagerDiffusion(
                convert(T, 0.02), convert(T, 0.01);
                coupling = :type_b, cross_coupling = :fickian),
            OnsagerDiffusion(
                convert(T, 0.02), convert(T, 0.01);
                coupling = :type_b, cross_coupling = :diagonal)
        ]
            aug_br = MetriplecticMHDAugmentedClebsch(mR, mZ, 3; dissipation = d_br)
            u_br = _mt6_make_nontrivial_state(aug_br; deform = false)
            H_br = _clebsch_hamiltonian_pullback_derivs(aug_br, u_br)
            vFF = _clebsch_metric_bracket(
                aug_br, u_br, F_derivs, F_derivs)
            vFH = _clebsch_metric_bracket(
                aug_br, u_br, F_derivs, H_br)
            vHF = _clebsch_metric_bracket(
                aug_br, u_br, H_br, F_derivs)
            @test typeof(vFF) === T
            @test vFF > zero(T)
            @test abs(vFH - vHF) <= convert(T, 64) * eps(T) * max(abs(vFF), one(T))
            @test abs(vFH) <= (T === Float64 ? 1e-6 : 5.0f-5) * vFF
        end
        # Negative control: JorekViscosity(order=2) differs from order=1 in lifted metric bracket
        aug_j1_br = MetriplecticMHDAugmentedClebsch(
            mR, mZ, 3; dissipation = JorekViscosity(convert(T, 0.01); order = 1))
        aug_j2_br = MetriplecticMHDAugmentedClebsch(
            mR, mZ, 3; dissipation = JorekViscosity(convert(T, 0.01); order = 2))
        u_j_br = _mt6_make_nontrivial_state(aug_j1_br; deform = false)
        br_j1 = _clebsch_metric_bracket(
            aug_j1_br, u_j_br, F_derivs, F_derivs)
        br_j2 = _clebsch_metric_bracket(
            aug_j2_br, u_j_br, F_derivs, F_derivs)
        @test abs(br_j2 - br_j1) > convert(T, 10) * br_j1

        # Negative control: Type B Onsager bracket differs from Type A on nonzero flow
        aug_oa = MetriplecticMHDAugmentedClebsch(
            mR, mZ, 3;
            dissipation = OnsagerDiffusion(
                convert(T, 0.02), convert(T, 0.01); coupling = :type_a))
        aug_ob = MetriplecticMHDAugmentedClebsch(
            mR, mZ, 3;
            dissipation = OnsagerDiffusion(
                convert(T, 0.02), convert(T, 0.01);
                coupling = :type_b, cross_coupling = :fickian))
        aug_ob_diag = MetriplecticMHDAugmentedClebsch(
            mR, mZ, 3;
            dissipation = OnsagerDiffusion(
                convert(T, 0.02), convert(T, 0.01);
                coupling = :type_b, cross_coupling = :diagonal))
        u_ab = _mt6_make_nontrivial_state(aug_oa; deform = false)
        br_oa = _clebsch_metric_bracket(
            aug_oa, u_ab, F_derivs, F_derivs)
        br_ob = _clebsch_metric_bracket(
            aug_ob, u_ab, F_derivs, F_derivs)
        br_ob_diag = _clebsch_metric_bracket(
            aug_ob_diag, u_ab, F_derivs, F_derivs)
        @test abs(br_ob - br_oa) > convert(T, 1e-4) * br_oa
        @test abs(br_ob - br_ob_diag) > convert(T, 0.25) * br_ob_diag

        # Negative control: omitting -w_F . grad(lambda) leaves Htilde_stilde != T and breaks (F, Htilde) = 0
        @test norm(H_derivs.F_st .- T_q) > convert(T, 1e-3) * norm(T_q)
        lift_H_no_shift = (;
            w_R = lift_H.w_R, w_Z = lift_H.w_Z,
            Fhat_m = lift_H.Fhat_m, Fhat_st = H_derivs.F_st)
        lift_F = _clebsch_lift(aug, u, F_derivs)
        br_FH_broken = _clebsch_metric_bracket_from_lifts(
            aug, u, lift_F, lift_H_no_shift)
        @test abs(br_FH_broken) > convert(T, 1e-3) * br_FF
        @test abs(br_FH_broken) > convert(T, 20) * abs(br_FH)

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
        H_off = _clebsch_hamiltonian_pullback_derivs(aug, u_off)
        lift_H_off = _clebsch_lift(aug, u_off, H_off)
        # w_H = {a, b} * v identically
        @test max(norm(lift_H_off.w_R .- ab_off .* vR), norm(lift_H_off.w_Z .-
                                                             ab_off .* vZ)) <=
              convert(T, 64) * eps(T) * max(norm(vR), norm(vZ)) * convert(T, 100)
        # And w_H != v proportionally to {a, b} - 1
        @test max(norm(lift_H_off.w_R .- vR), norm(lift_H_off.w_Z .- vZ)) >
              convert(T, 1e-2) * max(norm(vR), norm(vZ))
    end
end

@testset "MetriplecticMHDAugmentedClebsch dissipation laws, T-parity, and {a,b}=1" begin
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
            aug; alpha0 = convert(T, 0.04), lambda0 = convert(T, -0.03),
            pi_a0 = convert(T, 0.04), pi_b0 = convert(T, -0.03))
        @test norm(field_view(u_run, layout(aug), :pi_b)) > zero(T)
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
    end
end

@testset "MetriplecticMHDAugmentedClebsch verify_structure across dissipation operators" begin
    for T in Any[Float64, Float32]
        mR_vs, mZ_vs = _mt6_mesh(T, 4, 4)
        full_diss = CompositeDissipation(
            JorekViscosity(convert(T, 0.01); order = 1),
            NewtonianViscosity(convert(T, 0.008), convert(T, 0.004)),
            OnsagerDiffusion(
                convert(T, 0.015), convert(T, 0.01);
                coupling = :type_a, cross_coupling = :fickian)
        )
        for (d_vs, wbc_vs) in Any[
            (nothing, :isolated),
            (JorekViscosity(convert(T, 0.01); order = 1), :isolated),
            (JorekViscosity(convert(T, 0.01); order = 2), :isolated),
            (NewtonianViscosity(convert(T, 0.008), convert(T, 0.004)), :isolated),
            (
                OnsagerDiffusion(
                    convert(T, 0.015), convert(T, 0.01);
                    coupling = :type_a, cross_coupling = :fickian),
                :isolated),
            (
                OnsagerDiffusion(
                    convert(T, 0.015), convert(T, 0.01);
                    coupling = :type_b, cross_coupling = :fickian),
                :isolated),
            (full_diss, :isolated),
            (full_diss, :dirichlet)
        ]
            aug_vs = MetriplecticMHDAugmentedClebsch(
                mR_vs, mZ_vs, 2; dissipation = d_vs, wall_bc = wbc_vs)
            u_vs = blob_metriplectic_mhd(
                aug_vs; blobs = _mt6_smooth_blobs(T),
                phi0 = convert(T, 0.02), alpha0 = convert(T, 0.03),
                lambda0 = convert(T, -0.02))
            vs = verify_structure(aug_vs, u_vs)
            @test vs.passed
            @test hasproperty(vs.invariant_errors, :energy)
            @test isfinite(vs.invariant_errors.energy)
            @test vs.invariant_errors.energy <= convert(T, 128) * eps(T)
        end
    end
end

@testset "Metriplectic Clebsch _verify_invariants energy rate, second law, and extreme scales" begin
    for T in Any[Float64, Float32]
        mR_lo, mZ_lo = _mt6_mesh(T, 4, 4)
        rtol_T = convert(T, 128) * eps(T)

        # Z-symmetric T_bg = 100 state (AugClebsch and Clebsch)
        blobs_sym = (
            (convert(T, 9.85), zero(T), convert(T, 0.18), convert(T, 0.7), convert(T, 800)),)
        aug_100 = MetriplecticMHDAugmentedClebsch(mR_lo, mZ_lo, 2; T_bg = convert(T, 100))
        u_100 = blob_metriplectic_mhd(
            aug_100; blobs = blobs_sym, phi0 = convert(T, 0.05))
        vs_100 = verify_structure(aug_100, u_100)
        @test vs_100.passed
        @test vs_100.invariant_errors.energy <= rtol_T
        @test typeof(vs_100.invariant_errors.energy) === T

        cl_100 = MetriplecticMHDClebsch(mR_lo, mZ_lo, 2; T_bg = convert(T, 100))
        u_cl_100 = blob_metriplectic_mhd(
            cl_100; blobs = blobs_sym, alpha0 = convert(T, 0.05))
        vs_cl_100 = verify_structure(cl_100, u_cl_100)
        @test vs_cl_100.passed
        @test vs_cl_100.invariant_errors.energy <= rtol_T
        @test typeof(vs_cl_100.invariant_errors.energy) === T

        # Must-fail controls on _clebsch_rev_energy_rate
        aug_lo = MetriplecticMHDAugmentedClebsch(mR_lo, mZ_lo, 2)
        u_ctl = blob_metriplectic_mhd(
            aug_lo; blobs = _mt6_asymmetric_blobs(T),
            phi0 = convert(T, 0.05), alpha0 = convert(T, 0.03),
            lambda0 = convert(T, -0.02))
        lay = layout(aug_lo)
        fs_f = field_space(aug_lo).dynamical.m
        fs_d = field_space(aug_lo).algebraic.phi
        m_q = fs_f.X0T * field_view(u_ctl, lay, :m) * fs_f.Y0
        st_q = fs_f.X0T * field_view(u_ctl, lay, :stilde) * fs_f.Y0
        p_R = fs_d.X1T * field_view(u_ctl, lay, :phi) * fs_d.Y0
        p_Z = fs_d.X0T * field_view(u_ctl, lay, :phi) * fs_d.Y1

        r_valid = Vector{T}(undef, state_length(aug_lo))
        residual!(r_valid, aug_lo, u_ctl)
        e_ok_v, e_rel_v = Magnetohydrodynamics._clebsch_rev_energy_rate(
            aug_lo, u_ctl, r_valid, m_q, st_q, p_R, p_Z, zero(T), rtol_T)
        @test e_ok_v
        @test e_rel_v <= rtol_T
        @test typeof(e_rel_v) === T

        # (a) omit -load_hm from :alpha
        r_no_hm = copy(r_valid)
        field_view(r_no_hm, lay, :alpha) .+= aug_lo.work.load_hm
        e_ok_a, e_rel_a = Magnetohydrodynamics._clebsch_rev_energy_rate(
            aug_lo, u_ctl, r_no_hm, m_q, st_q, p_R, p_Z, zero(T), rtol_T)
        @test !e_ok_a
        @test e_rel_a > rtol_T

        # (b) flip kinetic-energy load sign in :alpha
        q_ke = aug_lo.half_R2_W_w .* (p_R .* p_R .+ p_Z .* p_Z)
        load_ke = fs_f.X0 * q_ke * fs_f.Y0T
        r_flip_ke = copy(r_valid)
        field_view(r_flip_ke, lay, :alpha) .-= convert(T, 2) .* load_ke
        e_ok_b, e_rel_b = Magnetohydrodynamics._clebsch_rev_energy_rate(
            aug_lo, u_ctl, r_flip_ke, m_q, st_q, p_R, p_Z, zero(T), rtol_T)
        @test !e_ok_b
        @test e_rel_b > rtol_T

        # (c) perturb :pi_a residual with a Z-varying mode (not orthogonal to phi under {ln R, .} = d_Z)
        r_pia = copy(r_valid)
        field_view(r_pia, lay, :pi_a) .+= convert(T, 0.5) .* field_view(u_ctl, lay, :b)
        e_ok_c, e_rel_c = Magnetohydrodynamics._clebsch_rev_energy_rate(
            aug_lo, u_ctl, r_pia, m_q, st_q, p_R, p_Z, zero(T), rtol_T)
        @test !e_ok_c
        @test e_rel_c > rtol_T

        # (c2) perturb :pi_b residual in isolation (kills omitting (:b, :pi_b) from pairs)
        r_pib = copy(r_valid)
        field_view(r_pib, lay, :pi_b) .+= convert(T, 0.5)
        e_ok_pib, e_rel_pib = Magnetohydrodynamics._clebsch_rev_energy_rate(
            aug_lo, u_ctl, r_pib, m_q, st_q, p_R, p_Z, zero(T), rtol_T)
        @test !e_ok_pib
        @test e_rel_pib > rtol_T

        # (d) garbage residual
        r_garbage = convert.(T, collect(1:state_length(aug_lo)) .* 0.123)
        e_ok_d, e_rel_d = Magnetohydrodynamics._clebsch_rev_energy_rate(
            aug_lo, u_ctl, r_garbage, m_q, st_q, p_R, p_Z, zero(T), rtol_T)
        @test !e_ok_d
        @test e_rel_d > rtol_T

        # Branch coverage: _clebsch_check_second_law
        sl_ok1, sl_rel1 = Magnetohydrodynamics._clebsch_check_second_law(
            convert(T, 2.5), convert(T, 15), zero(T), rtol_T)
        @test sl_ok1 && sl_rel1 === zero(T)

        sl_ok2, sl_rel2 = Magnetohydrodynamics._clebsch_check_second_law(
            -one(T), convert(T, 10), zero(T), rtol_T)
        @test !sl_ok2
        @test isapprox(sl_rel2, convert(T, 0.1); rtol = convert(T, 8) * eps(T))
        @test typeof(sl_rel2) === T

        sl_ok3, sl_rel3 = Magnetohydrodynamics._clebsch_check_second_law(
            -eps(T), one(T), zero(T), rtol_T)
        @test sl_ok3 && sl_rel3 === eps(T)

        sl_ok4, sl_rel4 = Magnetohydrodynamics._clebsch_check_second_law(
            -one(T), zero(T), zero(T), rtol_T)
        @test !sl_ok4 && sl_rel4 === one(T)

        # Positive atol honored when s_scale == 0
        sl_ok4b, sl_rel4b = Magnetohydrodynamics._clebsch_check_second_law(
            -convert(T, 1e-8), zero(T), convert(T, 1e-4), zero(T))
        @test sl_ok4b && sl_rel4b === convert(T, 1e-8)
        sl_ok4c, sl_rel4c = Magnetohydrodynamics._clebsch_check_second_law(
            -convert(T, 1e-3), zero(T), convert(T, 1e-4), zero(T))
        @test !sl_ok4c && sl_rel4c === convert(T, 1e-3)

        sl_ok5, sl_rel5 = Magnetohydrodynamics._clebsch_check_second_law(
            convert(T, NaN), one(T), zero(T), rtol_T)
        @test !sl_ok5 && isnan(sl_rel5) && typeof(sl_rel5) === T

        # Branch coverage: rest state, single-pair-zero, and zero-residual early exit
        u_rest = blob_metriplectic_mhd(aug_lo; blobs = ())
        vs_rest = verify_structure(aug_lo, u_rest)
        @test vs_rest.passed
        @test vs_rest.invariant_errors.energy == zero(T)

        u_zero_phi = blob_metriplectic_mhd(
            aug_lo; blobs = _mt6_asymmetric_blobs(T), phi0 = zero(T))
        vs_zp = verify_structure(aug_lo, u_zero_phi)
        @test vs_zp.passed
        @test vs_zp.invariant_errors.energy == zero(T)

        m_q_r = fs_f.X0T * field_view(u_rest, lay, :m) * fs_f.Y0
        st_q_r = fs_f.X0T * field_view(u_rest, lay, :stilde) * fs_f.Y0
        p_R_r = fs_d.X1T * field_view(u_rest, lay, :phi) * fs_d.Y0
        p_Z_r = fs_d.X0T * field_view(u_rest, lay, :phi) * fs_d.Y1
        ok_z, rel_z = Magnetohydrodynamics._clebsch_rev_energy_rate(
            aug_lo, u_rest, zeros(T, state_length(aug_lo)),
            m_q_r, st_q_r, p_R_r, p_Z_r, zero(T), rtol_T)
        @test ok_z && rel_z === zero(T)

        # Branch coverage: zero-density guard (mv > zero(T))
        all_ok_z, errs_z = Magnetohydrodynamics._verify_invariants(
            aug_lo, zeros(T, state_length(aug_lo)), zero(T), rtol_T)
        @test !all_ok_z
        @test isnan(errs_z.energy)
        ok_zd, rel_zd = Magnetohydrodynamics._clebsch_rev_energy_rate(
            aug_lo, u_rest, zeros(T, state_length(aug_lo)),
            zeros(T, size(m_q)...), fill(-one(T), size(st_q)...),
            zeros(T, size(p_R)...), zeros(T, size(p_Z)...), zero(T), rtol_T)
        @test !ok_zd && isnan(rel_zd)

        # Extreme-scale probes (non-power-of-2 factors)
        for (nb, tb, p0) in (
            (convert(T, 3.7e-8), convert(T, 2.3e-8), convert(T, 1.3e-8)),
            (convert(T, 3.7e8), convert(T, 2.3e8), convert(T, 1.3e4)),
            (floatmin(T) * convert(T, 1.7e5), one(T), convert(T, 1.3e-3))
        )
            aug_sc = MetriplecticMHDAugmentedClebsch(
                mR_lo, mZ_lo, 2; n_bg = nb, T_bg = tb)
            u_sc = blob_metriplectic_mhd(aug_sc; blobs = (), phi0 = p0)
            vs_sc = verify_structure(aug_sc, u_sc)
            @test vs_sc.passed
            @test vs_sc.invariant_errors.energy <= rtol_T
        end

        # Near-floatmin probe at floatmin(T) * 1.7e3 (including scaled _verify_jvp in Float64 and Float32)
        aug_fm = MetriplecticMHDAugmentedClebsch(
            mR_lo, mZ_lo, 2; n_bg = floatmin(T) * convert(T, 1.7e3), T_bg = one(T))
        u_fm = blob_metriplectic_mhd(aug_fm; blobs = (), phi0 = convert(T, 1.3e-3))
        inv_ok_fm, inv_errs_fm = Magnetohydrodynamics._verify_invariants(
            aug_fm, u_fm, zero(T), rtol_T)
        @test inv_ok_fm
        @test inv_errs_fm.energy <= rtol_T
        vs_fm = verify_structure(aug_fm, u_fm)
        @test vs_fm.passed
        @test vs_fm.invariant_errors.energy <= rtol_T
        @test isfinite(vs_fm.jvp_error) && vs_fm.jvp_error <= rtol_T

        # Extreme low-density / high-potential states where unscaled fd_scale overflows
        nb_opp, p0_opp = T === Float64 ? (1e-160, 1e80) : (1.0f-20, 1.0f12)
        aug_opp = MetriplecticMHDAugmentedClebsch(
            mR_lo, mZ_lo, 2; n_bg = nb_opp, T_bg = one(T))
        u_opp = blob_metriplectic_mhd(aug_opp; blobs = (), phi0 = p0_opp)
        vs_opp = verify_structure(aug_opp, u_opp)
        @test vs_opp.passed
        @test vs_opp.invariant_errors.energy <= rtol_T
        @test isfinite(vs_opp.jvp_error) && vs_opp.jvp_error <= rtol_T

        # Representable low-density / high-temperature background where exp(gm1 * s) alone
        # overflows T while exp(gm1 * (s + log(m))) remains finite and accurate.
        nb_comb, tb_comb = T === Float64 ? (1e-280, 1e150) : (1.0f-32, 1.0f18)
        aug_comb = MetriplecticMHDAugmentedClebsch(
            mR_lo, mZ_lo, 2; n_bg = nb_comb, T_bg = tb_comb)
        u_comb = blob_metriplectic_mhd(aug_comb; blobs = (), phi0 = zero(T))
        iu_comb = invariants(aug_comb, u_comb)
        @test isfinite(iu_comb.internal_energy) && iu_comb.internal_energy > zero(T)
        @test isfinite(iu_comb.min_temperature) &&
              isapprox(iu_comb.min_temperature, tb_comb; rtol = convert(T, 1e-3))
        r_comb = Vector{T}(undef, state_length(aug_comb))
        residual!(r_comb, aug_comb, u_comb)
        @test all(isfinite, r_comb)
        inv_ok_comb, inv_errs_comb = Magnetohydrodynamics._verify_invariants(
            aug_comb, u_comb, zero(T), rtol_T)
        @test inv_ok_comb
        @test inv_errs_comb.energy <= rtol_T
        v_comb = zeros(T, state_length(aug_comb))
        field_view(v_comb, layout(aug_comb), :m) .= convert(T, 1e-2) * nb_comb
        field_view(v_comb, layout(aug_comb), :stilde) .= convert(T, 1e-2) * nb_comb
        _mt6_check_forwarddiff_jvp(aug_comb, u_comb, v_comb)

        # Extreme-exponent regimes where intermediate exp(gm1 * (s + log(mv))) overflows
        # to Inf or underflows to 0 while V_q[i] * exp(gm1 * (s + log(mv))) is representable.
        # Exercises all 6 Tv/uv sites: residual!, jvp! + ForwardDiff, pullback derivs,
        # metric bracket, invariants (Tv and uv), and _verify_invariants.
        g_ext = T === Float64 ? 101.0 : 15.0f0
        m_ov, st_ov = T === Float64 ? (2.0, 13.0) : (2.0f0, 12.6f0)
        mR_ov = UniformMesh(3, convert(T, 2.0) .. convert(T, 2.1))
        mZ_ext = UniformMesh(3, convert(T, -0.5) .. convert(T, 0.5))
        aug_ov = MetriplecticMHDAugmentedClebsch(
            mR_ov, mZ_ext, 2; gamma = g_ext, n_bg = convert(T, 0.5), T_bg = one(T))
        u_ov = blob_metriplectic_mhd(
            aug_ov; blobs = (), alpha0 = convert(T, 1e-3), lambda0 = convert(T, -1e-3),
            pi_a0 = convert(T, 1e-3), pi_b0 = convert(T, -1e-3))
        mv_ov = field_view(u_ov, layout(aug_ov), :m)
        stv_ov = field_view(u_ov, layout(aug_ov), :stilde)
        for j in axes(mv_ov, 2), i in axes(mv_ov, 1)

            bump = convert(T, 0.01) * sin(convert(T, π) * i / size(mv_ov, 1)) *
                   cos(convert(T, π) * j / size(mv_ov, 2))
            mv_ov[i, j] = m_ov * (one(T) + bump)
            stv_ov[i, j] = st_ov * (one(T) + bump)
        end
        project_constraints!(u_ov, aug_ov)
        @test isinf(exp((g_ext - one(T)) * (st_ov / m_ov + log(m_ov))))
        # 1. invariants (Tv and uv) vs BigFloat reference (condition number |log(T)| ~ 700 -> 2048*eps)
        iu_ov = invariants(aug_ov, u_ov)
        fs_ov = field_space(aug_ov).dynamical.m
        mq_ov = fs_ov.X0T * mv_ov * fs_ov.Y0
        stq_ov = fs_ov.X0T * stv_ov * fs_ov.Y0
        T_ov_ref_min = minimum(
            exp(log(big(g_ext - one(T))) + log(big(aug_ov.V_q[i])) +
                big(g_ext - one(T)) *
                (big(stq_ov[i, j]) / big(mq_ov[i, j]) + log(big(mq_ov[i, j]))))
        for i in eachindex(aug_ov.R_q), j in eachindex(aug_ov.Z_q))
        u_ov_ref = sum(
            big(fs_ov.W_weighted[i, j]) *
            exp(log(big(aug_ov.V_q[i])) + log(big(mq_ov[i, j])) +
                big(g_ext - one(T)) *
                (big(stq_ov[i, j]) / big(mq_ov[i, j]) + log(big(mq_ov[i, j]))))
        for i in eachindex(aug_ov.R_q), j in eachindex(aug_ov.Z_q))
        @test isfinite(iu_ov.min_temperature) && iu_ov.min_temperature > zero(T)
        @test isapprox(iu_ov.min_temperature, convert(T, T_ov_ref_min);
            rtol = convert(T, 2048) * eps(T))
        @test isfinite(iu_ov.internal_energy) && iu_ov.internal_energy > zero(T)
        @test isapprox(iu_ov.internal_energy, convert(T, u_ov_ref);
            rtol = convert(T, 2048) * eps(T))
        # 2. residual!
        r_ov = Vector{T}(undef, state_length(aug_ov))
        residual!(r_ov, aug_ov, u_ov)
        @test all(isfinite, r_ov)
        # 3. jvp! + ForwardDiff JVP
        v_ov = zeros(T, state_length(aug_ov))
        field_view(v_ov, layout(aug_ov), :m) .= convert(T, 1e-4)
        field_view(v_ov, layout(aug_ov), :stilde) .= convert(T, -1e-4)
        _mt6_check_forwarddiff_jvp(aug_ov, u_ov, v_ov)
        # 4. _clebsch_hamiltonian_pullback_derivs
        H_ov = _clebsch_hamiltonian_pullback_derivs(aug_ov, u_ov)
        @test all(isfinite, H_ov.F_st) && all(>(zero(T)), H_ov.F_st)
        @test all(isfinite, H_ov.F_m)
        # 5. _clebsch_metric_bracket on R in [10, 10.5] where exp(gm1*(s+log(m))) == Inf while Tv^2 stays finite
        mR_mb = UniformMesh(3, convert(T, 10.0) .. convert(T, 10.5))
        aug_mb = MetriplecticMHDAugmentedClebsch(
            mR_mb, mZ_ext, 2; gamma = g_ext, n_bg = convert(T, 0.5), T_bg = one(T))
        u_mb = blob_metriplectic_mhd(
            aug_mb; blobs = (), alpha0 = convert(T, 1e-3), lambda0 = convert(T, -1e-3),
            pi_a0 = convert(T, 1e-3), pi_b0 = convert(T, -1e-3))
        fill!(field_view(u_mb, layout(aug_mb), :m), m_ov)
        fill!(field_view(u_mb, layout(aug_mb), :stilde), st_ov)
        project_constraints!(u_mb, aug_mb)
        Q_R_mb, Q_Z_mb = length(aug_mb.R_q), length(aug_mb.Z_q)
        scale_F = T === Float64 ? 1e-60 : 1.0f-10
        F_mb_d = (;
            F_m = fill(scale_F, Q_R_mb, Q_Z_mb),
            F_st = fill(scale_F, Q_R_mb, Q_Z_mb),
            F_pia = fill(scale_F, Q_R_mb, Q_Z_mb),
            F_pib = fill(scale_F, Q_R_mb, Q_Z_mb))
        br_mb = _clebsch_metric_bracket(aug_mb, u_mb, F_mb_d, F_mb_d)
        @test isfinite(br_mb) && br_mb > zero(T)
        # 6. _verify_invariants (_clebsch_rev_energy_rate)
        inv_ok_ov, inv_errs_ov = Magnetohydrodynamics._verify_invariants(
            aug_ov, u_ov, zero(T), rtol_T)
        @test inv_ok_ov
        @test inv_errs_ov.energy <= rtol_T

        # Symmetric underflow regime: V_q[i] is large while exp(gm1 * (s + log(mv))) underflows to 0
        g_un = T === Float64 ? 101.0 : 16.0f0
        m_un, st_un = T === Float64 ? (1.0, -8.0) : (4.0f0, -34.0f0)
        mR_un = UniformMesh(3, convert(T, 0.4) .. convert(T, 0.5))
        aug_un = MetriplecticMHDAugmentedClebsch(
            mR_un, mZ_ext, 2; gamma = g_un, n_bg = convert(T, 0.5), T_bg = one(T))
        u_un = blob_metriplectic_mhd(
            aug_un; blobs = (), alpha0 = zero(T), lambda0 = zero(T),
            pi_a0 = convert(T, 1e-3), pi_b0 = convert(T, -1e-3))
        mv_un = field_view(u_un, layout(aug_un), :m)
        stv_un = field_view(u_un, layout(aug_un), :stilde)
        for j in axes(mv_un, 2), i in axes(mv_un, 1)

            bump = convert(T, 0.01) * sin(convert(T, π) * i / size(mv_un, 1)) *
                   cos(convert(T, π) * j / size(mv_un, 2))
            mv_un[i, j] = m_un * (one(T) + bump)
            stv_un[i, j] = st_un * (one(T) + bump)
        end
        project_constraints!(u_un, aug_un)
        @test iszero(exp((g_un - one(T)) * (st_un / m_un + log(m_un))))
        iu_un = invariants(aug_un, u_un)
        fs_un = field_space(aug_un).dynamical.m
        mq_un = fs_un.X0T * mv_un * fs_un.Y0
        stq_un = fs_un.X0T * stv_un * fs_un.Y0
        T_un_ref_min = minimum(
            exp(log(big(g_un - one(T))) + log(big(aug_un.V_q[i])) +
                big(g_un - one(T)) *
                (big(stq_un[i, j]) / big(mq_un[i, j]) + log(big(mq_un[i, j]))))
        for i in eachindex(aug_un.R_q), j in eachindex(aug_un.Z_q))
        u_un_ref = sum(
            big(fs_un.W_weighted[i, j]) *
            exp(log(big(aug_un.V_q[i])) + log(big(mq_un[i, j])) +
                big(g_un - one(T)) *
                (big(stq_un[i, j]) / big(mq_un[i, j]) + log(big(mq_un[i, j]))))
        for i in eachindex(aug_un.R_q), j in eachindex(aug_un.Z_q))
        @test isfinite(iu_un.min_temperature) && iu_un.min_temperature > zero(T)
        @test isapprox(iu_un.min_temperature, convert(T, T_un_ref_min);
            rtol = convert(T, 2048) * eps(T))
        @test isfinite(iu_un.internal_energy) && iu_un.internal_energy > zero(T)
        @test isapprox(iu_un.internal_energy, convert(T, u_un_ref);
            rtol = convert(T, 2048) * eps(T))
        r_un = Vector{T}(undef, state_length(aug_un))
        residual!(r_un, aug_un, u_un)
        @test all(isfinite, r_un)
        H_un = _clebsch_hamiltonian_pullback_derivs(aug_un, u_un)
        @test all(isfinite, H_un.F_st) && all(>(zero(T)), H_un.F_st)
        inv_ok_un, inv_errs_un = Magnetohydrodynamics._verify_invariants(
            aug_un, u_un, zero(T), rtol_T)
        @test inv_ok_un
        @test inv_errs_un.energy <= rtol_T

        # Near-floatmax / overflow boundary probes (including unscaled dot-product and Casimir overflow)
        if T === Float64
            aug_hi_4 = MetriplecticMHDAugmentedClebsch(
                mR_lo, mZ_lo, 2; n_bg = 1.3e120, T_bg = 1.7e120)
            u_hi_4 = blob_metriplectic_mhd(aug_hi_4; blobs = (), phi0 = 1.1e60)
            vs_hi_4 = verify_structure(aug_hi_4, u_hi_4)
            @test vs_hi_4.passed
            @test vs_hi_4.invariant_errors.energy <= rtol_T
            @test vs_hi_4.invariant_errors.stilde_l2 <= rtol_T

            hi_cases = (
                (1.3e120, 1.7e120, 1.1e60),
                (1.3e124, 1.7e124, 1.1e61)
            )
        else
            aug_hi_4 = MetriplecticMHDAugmentedClebsch(
                mR_lo, mZ_lo, 2; n_bg = 1.3f13, T_bg = 1.7f13)
            u_hi_4 = blob_metriplectic_mhd(aug_hi_4; blobs = (), phi0 = 1.1f6)
            vs_hi_4 = verify_structure(aug_hi_4, u_hi_4)
            @test vs_hi_4.passed
            @test vs_hi_4.invariant_errors.energy <= rtol_T
            @test vs_hi_4.invariant_errors.stilde_l2 <= rtol_T

            hi_cases = (
                (1.3f13, 1.7f13, 1.1f6),
                (1.3f15, 1.7f15, 1.1f6)
            )
        end
        for (nb_hi, tb_hi, p0_hi) in hi_cases
            aug_hi = MetriplecticMHDAugmentedClebsch(
                mR_lo, mZ_lo, 2; n_bg = nb_hi, T_bg = tb_hi)
            u_hi = blob_metriplectic_mhd(aug_hi; blobs = (), phi0 = p0_hi)
            inv_ok_hi, inv_errs_hi = Magnetohydrodynamics._verify_invariants(
                aug_hi, u_hi, zero(T), rtol_T)
            @test inv_ok_hi
            @test inv_errs_hi.energy <= rtol_T
            @test inv_errs_hi.m_l2 <= rtol_T
            @test inv_errs_hi.stilde_l2 <= rtol_T
            @test inv_errs_hi.m_stilde_cross <= rtol_T
            lay_hi = layout(aug_hi)
            fs_f_hi = field_space(aug_hi).dynamical.m
            fs_d_hi = field_space(aug_hi).algebraic.phi
            r_hi = Vector{T}(undef, state_length(aug_hi))
            residual!(r_hi, aug_hi, u_hi)
            e_ok_hi, e_rel_hi = Magnetohydrodynamics._clebsch_rev_energy_rate(
                aug_hi, u_hi, r_hi,
                fs_f_hi.X0T * field_view(u_hi, lay_hi, :m) * fs_f_hi.Y0,
                fs_f_hi.X0T * field_view(u_hi, lay_hi, :stilde) * fs_f_hi.Y0,
                fs_d_hi.X1T * field_view(u_hi, lay_hi, :phi) * fs_d_hi.Y0,
                fs_d_hi.X0T * field_view(u_hi, lay_hi, :phi) * fs_d_hi.Y1,
                zero(T), rtol_T)
            @test e_ok_hi
            @test e_rel_hi <= rtol_T
        end

        # Opposite-scale mismatches (valid verify_structure + corrupted r_alpha detection)
        d10_valid_cases = T === Float64 ?
                          Any[
            (MetriplecticMHDAugmentedClebsch, 1.0, 1e160, 1e-160, :phi0),
            (MetriplecticMHDClebsch, 1.0, 1e160, 1e-160, :alpha0),
            (MetriplecticMHDAugmentedClebsch, 1.0, 1e-160, 1e80, :phi0),
            (MetriplecticMHDAugmentedClebsch, 1e-160, 1.0, 1e40, :phi0)
        ] :
                          Any[
            (MetriplecticMHDAugmentedClebsch, 1.0f0, 1.0f15, 1.0f-30, :phi0),
            (MetriplecticMHDAugmentedClebsch, 1.0f0, 1.0f20, 1.0f-25, :phi0),
            (MetriplecticMHDAugmentedClebsch, 1.0f0, 1.0f30, 1.0f-15, :phi0),
            (MetriplecticMHDAugmentedClebsch, 1.0f0, 1.0f-20, 1.0f12, :phi0)
        ]
        for (cls_d10, nb_d, tb_d, sv_d, kw_d) in d10_valid_cases
            mod_d = cls_d10(mR_lo, mZ_lo, 2; n_bg = nb_d, T_bg = tb_d)
            blobs_d = (
                (convert(T, 9.90), convert(T, 0.06), convert(T, 0.18),
                    convert(T, 0.7) * nb_d, convert(T, 0.8) * tb_d),
                (convert(T, 10.12), convert(T, -0.08), convert(T, 0.20),
                    convert(T, 0.4) * nb_d, convert(T, 0.5) * tb_d)
            )
            u_d = kw_d === :phi0 ?
                  blob_metriplectic_mhd(mod_d; blobs = blobs_d, phi0 = sv_d) :
                  blob_metriplectic_mhd(mod_d; blobs = blobs_d, alpha0 = sv_d)
            vs_d = verify_structure(mod_d, u_d)
            @test vs_d.passed
            @test vs_d.invariant_errors.energy <= rtol_T
            @test typeof(vs_d.invariant_errors.energy) === T
        end

        d10_corrupt_cases = T === Float64 ?
                            Any[
            (MetriplecticMHDAugmentedClebsch, 1.0, 1e200, 1e-150, :phi0)
        ] :
                            Any[
            (MetriplecticMHDAugmentedClebsch, 1.0f0, 1.0f30, 1.0f-30, :phi0),
            (MetriplecticMHDClebsch, 1.0f0, 1.0f20, 1.0f-25, :alpha0)
        ]
        for (cls_d10, nb_d, tb_d, sv_d, kw_d) in d10_corrupt_cases
            mod_d = cls_d10(mR_lo, mZ_lo, 2; n_bg = nb_d, T_bg = tb_d)
            blobs_d = (
                (convert(T, 9.90), convert(T, 0.06), convert(T, 0.18),
                    convert(T, 0.7) * nb_d, convert(T, 0.8) * tb_d),
                (convert(T, 10.12), convert(T, -0.08), convert(T, 0.20),
                    convert(T, 0.4) * nb_d, convert(T, 0.5) * tb_d)
            )
            u_d = kw_d === :phi0 ?
                  blob_metriplectic_mhd(mod_d; blobs = blobs_d, phi0 = sv_d) :
                  blob_metriplectic_mhd(mod_d; blobs = blobs_d, alpha0 = sv_d)
            lay_d = layout(mod_d)
            fs_fd = field_space(mod_d).dynamical.m
            fs_dd = field_space(mod_d).algebraic.phi
            mq_d = fs_fd.X0T * field_view(u_d, lay_d, :m) * fs_fd.Y0
            stq_d = fs_fd.X0T * field_view(u_d, lay_d, :stilde) * fs_fd.Y0
            pR_d = fs_dd.X1T * field_view(u_d, lay_d, :phi) * fs_dd.Y0
            pZ_d = fs_dd.X0T * field_view(u_d, lay_d, :phi) * fs_dd.Y1
            r_d = Vector{T}(undef, state_length(mod_d))
            residual!(r_d, mod_d, u_d)
            r_d_bad = copy(r_d)
            field_view(r_d_bad, lay_d, :alpha) .+= mod_d.work.load_hm
            ok_dv, rel_dv = Magnetohydrodynamics._clebsch_rev_energy_rate(
                mod_d, u_d, r_d, mq_d, stq_d, pR_d, pZ_d, zero(T), rtol_T)
            ok_db, rel_db = Magnetohydrodynamics._clebsch_rev_energy_rate(
                mod_d, u_d, r_d_bad, mq_d, stq_d, pR_d, pZ_d, zero(T), rtol_T)
            @test ok_dv && rel_dv <= rtol_T
            @test !ok_db && rel_db > rtol_T
        end

        # Subnormal m_dot and direct subnormal pair scaling (kills dropping -exponent(floatmax(T)) floor)
        sub_cases = T === Float64 ?
                    ((1e-160, 1.0, 1e-151),) :
                    ((1.0f-20, 1.0f0, 1.0f-20), (1.0f-20, 1.0f0, 1.0f-22))
        for (nb_sub, tb_sub, p0_sub) in sub_cases
            aug_sub = MetriplecticMHDAugmentedClebsch(
                mR_lo, mZ_lo, 2; n_bg = nb_sub, T_bg = tb_sub)
            u_sub = blob_metriplectic_mhd(aug_sub; blobs = (), phi0 = p0_sub)
            lay_s = layout(aug_sub)
            fs_fs = field_space(aug_sub).dynamical.m
            fs_ds = field_space(aug_sub).algebraic.phi
            r_sub = Vector{T}(undef, state_length(aug_sub))
            residual!(r_sub, aug_sub, u_sub)
            e_ok_sub, e_rel_sub = Magnetohydrodynamics._clebsch_rev_energy_rate(
                aug_sub, u_sub, r_sub,
                fs_fs.X0T * field_view(u_sub, lay_s, :m) * fs_fs.Y0,
                fs_fs.X0T * field_view(u_sub, lay_s, :stilde) * fs_fs.Y0,
                fs_ds.X1T * field_view(u_sub, lay_s, :phi) * fs_ds.Y0,
                fs_ds.X0T * field_view(u_sub, lay_s, :phi) * fs_ds.Y1,
                zero(T), rtol_T)
            @test e_ok_sub && e_rel_sub <= rtol_T
        end
        if T === Float64
            aug_deep = MetriplecticMHDAugmentedClebsch(
                mR_lo, mZ_lo, 2; n_bg = 1e-160, T_bg = 1.0)
            u_deep = blob_metriplectic_mhd(aug_deep; blobs = (), phi0 = 1e-155)
            lay_dp = layout(aug_deep)
            fs_fdp = field_space(aug_deep).dynamical.m
            fs_ddp = field_space(aug_deep).algebraic.phi
            r_dp = Vector{T}(undef, state_length(aug_deep))
            residual!(r_dp, aug_deep, u_deep)
            _, e_rel_dp = Magnetohydrodynamics._clebsch_rev_energy_rate(
                aug_deep, u_deep, r_dp,
                fs_fdp.X0T * field_view(u_deep, lay_dp, :m) * fs_fdp.Y0,
                fs_fdp.X0T * field_view(u_deep, lay_dp, :stilde) * fs_fdp.Y0,
                fs_ddp.X1T * field_view(u_deep, lay_dp, :phi) * fs_ddp.Y0,
                fs_ddp.X0T * field_view(u_deep, lay_dp, :phi) * fs_ddp.Y1,
                zero(T), rtol_T)
            @test isfinite(e_rel_dp) && e_rel_dp < 1e-9
        end
        sub_mat = fill(nextfloat(zero(T)), 2, 2)
        one_mat = ones(T, 2, 2)
        k_floor = -exponent(floatmax(T))
        for (A_sub, B_sub, k_exp) in (
            (sub_mat, sub_mat, 2 * k_floor),
            (sub_mat, one_mat, k_floor),
            (one_mat, sub_mat, k_floor)
        )
            act_s, dot_s, na_s, nb_s,
            k_s = Magnetohydrodynamics._clebsch_pair_dot_and_norms(
                A_sub, B_sub)
            @test act_s && isfinite(dot_s) && dot_s > 0.0
            @test isfinite(na_s) && na_s > 0.0 && isfinite(nb_s) && nb_s > 0.0
            @test k_s == k_exp
        end

        # Absolute-tolerance scaling check with rtol == 0 (kills replacing ldexp(1.0, kmax) by 1.0)
        nb_at, tb_at, p0_at = T === Float64 ? (1e8, 1e8, 1e4) : (1.0f4, 1.0f4, 1.0f2)
        aug_at = MetriplecticMHDAugmentedClebsch(
            mR_lo, mZ_lo, 2; n_bg = nb_at, T_bg = tb_at)
        u_at = blob_metriplectic_mhd(aug_at; blobs = (), phi0 = p0_at)
        lay_at = layout(aug_at)
        fs_fat = field_space(aug_at).dynamical.m
        fs_dat = field_space(aug_at).algebraic.phi
        r_at = Vector{T}(undef, state_length(aug_at))
        residual!(r_at, aug_at, u_at)
        field_view(r_at, lay_at, :pi_a) .+= one(T)
        e_ok_at, e_rel_at = Magnetohydrodynamics._clebsch_rev_energy_rate(
            aug_at, u_at, r_at,
            fs_fat.X0T * field_view(u_at, lay_at, :m) * fs_fat.Y0,
            fs_fat.X0T * field_view(u_at, lay_at, :stilde) * fs_fat.Y0,
            fs_dat.X1T * field_view(u_at, lay_at, :phi) * fs_dat.Y0,
            fs_dat.X0T * field_view(u_at, lay_at, :phi) * fs_dat.Y1,
            convert(T, 1e-4), zero(T))
        @test !e_ok_at && isfinite(e_rel_at)

        # Minimal 1x1 p = 2 element mesh (AugClebsch and Clebsch)
        mR_1, mZ_1 = _mt6_mesh(T, 1, 1)
        aug_1 = MetriplecticMHDAugmentedClebsch(mR_1, mZ_1, 2; T_bg = convert(T, 100))
        u_aug_1 = blob_metriplectic_mhd(
            aug_1; blobs = blobs_sym, phi0 = convert(T, 0.05))
        lay_a1 = layout(aug_1)
        fs_fa1 = field_space(aug_1).dynamical.m
        fs_da1 = field_space(aug_1).algebraic.phi
        r_aug_1 = Vector{T}(undef, state_length(aug_1))
        residual!(r_aug_1, aug_1, u_aug_1)
        e_ok_a1, e_rel_a1 = Magnetohydrodynamics._clebsch_rev_energy_rate(
            aug_1, u_aug_1, r_aug_1,
            fs_fa1.X0T * field_view(u_aug_1, lay_a1, :m) * fs_fa1.Y0,
            fs_fa1.X0T * field_view(u_aug_1, lay_a1, :stilde) * fs_fa1.Y0,
            fs_da1.X1T * field_view(u_aug_1, lay_a1, :phi) * fs_da1.Y0,
            fs_da1.X0T * field_view(u_aug_1, lay_a1, :phi) * fs_da1.Y1,
            zero(T), rtol_T)
        @test e_ok_a1
        @test e_rel_a1 <= rtol_T

        cl_1 = MetriplecticMHDClebsch(mR_1, mZ_1, 2; T_bg = convert(T, 100))
        u_cl_1 = blob_metriplectic_mhd(
            cl_1; blobs = blobs_sym, alpha0 = convert(T, 0.05))
        lay_c1 = layout(cl_1)
        fs_fc1 = field_space(cl_1).dynamical.m
        fs_dc1 = field_space(cl_1).algebraic.phi
        r_cl_1 = Vector{T}(undef, state_length(cl_1))
        residual!(r_cl_1, cl_1, u_cl_1)
        e_ok_c1, e_rel_c1 = Magnetohydrodynamics._clebsch_rev_energy_rate(
            cl_1, u_cl_1, r_cl_1,
            fs_fc1.X0T * field_view(u_cl_1, lay_c1, :m) * fs_fc1.Y0,
            fs_fc1.X0T * field_view(u_cl_1, lay_c1, :stilde) * fs_fc1.Y0,
            fs_dc1.X1T * field_view(u_cl_1, lay_c1, :phi) * fs_dc1.Y0,
            fs_dc1.X0T * field_view(u_cl_1, lay_c1, :phi) * fs_dc1.Y1,
            zero(T), rtol_T)
        @test e_ok_c1
        @test e_rel_c1 <= rtol_T

        # Subnormal kinetic energy and normal-KE ke_quad overflow/underflow regimes
        u_sub_phi = blob_metriplectic_mhd(aug_lo; blobs = (), phi0 = nextfloat(zero(T)))
        inv_ok_sp, inv_errs_sp = Magnetohydrodynamics._verify_invariants(
            aug_lo, u_sub_phi, zero(T), rtol_T)
        @test inv_ok_sp
        @test invariants(aug_lo, u_sub_phi).kinetic_energy === zero(T)
        @test inv_errs_sp.energy == zero(T)

        u_sub_direct = copy(u_sub_phi)
        field_view(u_sub_direct, lay, :phi) .= nextfloat(zero(T))
        @test invariants(aug_lo, u_sub_direct).kinetic_energy === zero(T)
        pR_sd = fs_d.X1T * field_view(u_sub_direct, lay, :phi) * fs_d.Y0
        pZ_sd = fs_d.X0T * field_view(u_sub_direct, lay, :phi) * fs_d.Y1
        @test zero(T) < maximum(abs, pR_sd) < floatmin(T)
        @test Magnetohydrodynamics._clebsch_ke_quad(
            fs_f.X0T * field_view(u_sub_direct, lay, :m) * fs_f.Y0,
            aug_lo.RW_u, pR_sd, pZ_sd) === zero(T)
        @test Magnetohydrodynamics._clebsch_ke_quad(
            ones(T, 2, 2), ones(T, 2, 2),
            fill(nextfloat(zero(T)), 2, 2), zeros(T, 2, 2)) === zero(T)

        if T === Float32
            aug_s32 = MetriplecticMHDAugmentedClebsch(
                mR_lo, mZ_lo, 2; n_bg = 1.0f0, T_bg = 1.0f0)
            blobs_s32 = (
                (9.90f0, 0.06f0, 0.18f0, 0.7f0, 0.8f0),
                (10.12f0, -0.08f0, 0.20f0, 0.4f0, 0.5f0)
            )
            u_s32 = blob_metriplectic_mhd(aug_s32; blobs = blobs_s32, phi0 = 1.0f-23)
            vs_s32 = verify_structure(aug_s32, u_s32)
            @test vs_s32.passed
            @test vs_s32.invariant_errors.energy <= rtol_T
            @test invariants(aug_s32, u_s32).kinetic_energy > zero(T)

            # Normal-KE ke_quad underflow (1f15, 1f0, 1f-25) and overflow (1f-20, 1f0, 1f20)
            aug_nk1 = MetriplecticMHDAugmentedClebsch(
                mR_lo, mZ_lo, 2; n_bg = 1.0f15, T_bg = 1.0f0)
            u_nk1 = blob_metriplectic_mhd(aug_nk1; blobs = (), phi0 = 1.0f-25)
            ok_nk1, errs_nk1 = Magnetohydrodynamics._verify_invariants(
                aug_nk1, u_nk1, zero(T), rtol_T)
            @test ok_nk1 && errs_nk1.energy <= rtol_T
            @test invariants(aug_nk1, u_nk1).kinetic_energy > zero(T)

            aug_nk2 = MetriplecticMHDAugmentedClebsch(
                mR_lo, mZ_lo, 2; n_bg = 1.0f-20, T_bg = 1.0f0)
            u_nk2 = blob_metriplectic_mhd(aug_nk2; blobs = (), phi0 = 1.0f20)
            ke_nk2 = invariants(aug_nk2, u_nk2).kinetic_energy
            lay_nk2 = layout(aug_nk2)
            fs_fnk2 = field_space(aug_nk2).dynamical.m
            fs_dnk2 = field_space(aug_nk2).algebraic.phi
            ke_q_nk2 = Magnetohydrodynamics._clebsch_ke_quad(
                fs_fnk2.X0T * field_view(u_nk2, lay_nk2, :m) * fs_fnk2.Y0,
                aug_nk2.RW_u,
                fs_dnk2.X1T * field_view(u_nk2, lay_nk2, :phi) * fs_dnk2.Y0,
                fs_dnk2.X0T * field_view(u_nk2, lay_nk2, :phi) * fs_dnk2.Y1)
            @test isfinite(ke_nk2) && ke_nk2 > zero(T)
            @test isfinite(ke_q_nk2) && isapprox(ke_q_nk2, ke_nk2; rtol = rtol_T)
        else
            # Normal-KE ke_quad underflow (1e150, 1.0, 1e-165)
            aug_nk64 = MetriplecticMHDAugmentedClebsch(
                mR_lo, mZ_lo, 2; n_bg = 1e150, T_bg = 1.0)
            u_nk64 = blob_metriplectic_mhd(aug_nk64; blobs = (), phi0 = 1e-165)
            _, errs_nk64 = Magnetohydrodynamics._verify_invariants(
                aug_nk64, u_nk64, zero(T), rtol_T)
            ke_nk64 = invariants(aug_nk64, u_nk64).kinetic_energy
            @test isfinite(ke_nk64) && ke_nk64 > zero(T)
            @test errs_nk64.energy <= rtol_T
        end

        # NaN / Inf / -Inf propagation in invariants and _clebsch_ke_quad with m == 0 and phi == 0
        for bad_val in (convert(T, NaN), convert(T, Inf), convert(T, -Inf))
            u_m0 = zeros(T, state_length(aug_lo))
            field_view(u_m0, lay, :phi)[1, 1] = bad_val
            @test isnan(invariants(aug_lo, u_m0).kinetic_energy)
            ok_m0, errs_m0 = Magnetohydrodynamics._verify_invariants(
                aug_lo, u_m0, zero(T), rtol_T)
            @test !ok_m0 && isnan(errs_m0.energy)

            u_p0 = zeros(T, state_length(aug_lo))
            field_view(u_p0, lay, :m)[1, 1] = bad_val
            @test isnan(invariants(aug_lo, u_p0).kinetic_energy)
            ok_p0, errs_p0 = Magnetohydrodynamics._verify_invariants(
                aug_lo, u_p0, zero(T), rtol_T)
            @test !ok_p0 && isnan(errs_p0.energy)

            # Isolate each conjunct of all(isfinite, m_q) && all(isfinite, p_R) && all(isfinite, p_Z)
            z_q = zeros(T, size(m_q)...)
            mq_bad = zeros(T, size(m_q)...)
            mq_bad[1, 1] = bad_val
            @test isnan(Magnetohydrodynamics._clebsch_ke_quad(mq_bad, aug_lo.RW_u, z_q, z_q))
            pR_bad = zeros(T, size(p_R)...)
            pR_bad[1, 1] = bad_val
            @test isnan(Magnetohydrodynamics._clebsch_ke_quad(z_q, aug_lo.RW_u, pR_bad, z_q))
            pZ_bad = zeros(T, size(p_Z)...)
            pZ_bad[1, 1] = bad_val
            @test isnan(Magnetohydrodynamics._clebsch_ke_quad(z_q, aug_lo.RW_u, z_q, pZ_bad))
        end

        # NaN / Inf refusal in verify_structure and non-finite propagation in _clebsch_rev_energy_rate
        for bad_val in (convert(T, NaN), convert(T, Inf))
            u_bad = copy(u_ctl)
            u_bad[1] = bad_val
            @test_throws r"^ArgumentError: verify_structure: state contains non-finite entries" verify_structure(
                aug_lo, u_bad)

            r_bad = copy(r_valid)
            r_bad[1] = bad_val
            ok_nf, rel_nf = Magnetohydrodynamics._clebsch_rev_energy_rate(
                aug_lo, u_ctl, r_bad, m_q, st_q, p_R, p_Z, zero(T), rtol_T)
            @test !ok_nf && isnan(rel_nf) && typeof(rel_nf) === T

            # Isolated :pi_a-only non-finite entry (kills dropping all(isfinite, vp_dot_load))
            r_bad_pia = copy(r_valid)
            field_view(r_bad_pia, lay, :pi_a)[1, 1] = bad_val
            ok_nf_pia, rel_nf_pia = Magnetohydrodynamics._clebsch_rev_energy_rate(
                aug_lo, u_ctl, r_bad_pia, m_q, st_q, p_R, p_Z, zero(T), rtol_T)
            @test !ok_nf_pia && isnan(rel_nf_pia) && typeof(rel_nf_pia) === T
        end
    end
end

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
        (Float32, 2, :dirichlet, :type_a),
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
        for m_n in (5, 10)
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

# ---------------------------------------------------------------------------
# 4. ForwardDiff JVP checks (<= 8 * eps(T)) in Float64 and Float32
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
# 5. MetriplecticMHDPreconditioner Clebsch dispatch and 0-byte hot paths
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
