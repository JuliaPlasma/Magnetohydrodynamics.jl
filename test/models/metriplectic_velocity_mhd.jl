using ForwardDiff
using GeometricSolvers
using LinearAlgebra
using Magnetohydrodynamics
import PoissonSolvers
using Random
using SimpleSplines
using SparseArrays
using Test

struct _VelOffsetVec{T} <: AbstractVector{T}
    data::Vector{T}
end
Base.size(v::_VelOffsetVec) = (length(v.data),)
Base.axes(v::_VelOffsetVec) = (0:(length(v.data) - 1),)
Base.getindex(v::_VelOffsetVec, i::Int) = v.data[i + 1]
Base.setindex!(v::_VelOffsetVec, x, i::Int) = (v.data[i + 1] = x)

const _VEL_ALLOC_ENABLED = Base.JLOptions().check_bounds != 1

@noinline _vel_alloc(f::F, a::A) where {F, A} = (f(a); @allocated f(a))
@noinline _vel_alloc(f::F, a::A, b::B) where {F, A, B} = (f(a, b); @allocated f(a, b))
@noinline _vel_alloc(f::F, a::A, b::B, c::C) where {F, A, B, C} = (
    f(a, b, c); @allocated f(a, b, c))
@noinline function _vel_alloc(f::F, a::A, b::B, c::C, d::D) where {F, A, B, C, D}
    f(a, b, c, d)
    return @allocated f(a, b, c, d)
end
@noinline function _vel_alloc(f::F, a::A, b::B, c::C, d::D, e::E) where {F, A, B, C, D, E}
    f(a, b, c, d, e)
    return @allocated f(a, b, c, d, e)
end
@noinline function _vel_alloc(
        f::F, a::A, b::B, c::C, d::D, e::E, g::G
) where {F, A, B, C, D, E, G}
    f(a, b, c, d, e, g)
    return @allocated f(a, b, c, d, e, g)
end

function _vel_build_meshes(::Type{T}, nR::Int = 5, nZ::Int = 4; graded::Bool = false) where {T}
    R_dom = convert(T, 9.5) .. convert(T, 10.5)
    Z_dom = convert(T, -0.5) .. convert(T, 0.5)
    mR = graded ? GradedMesh(nR, R_dom) : UniformMesh(nR, R_dom)
    mZ = graded ? GradedMesh(nZ, Z_dom) : UniformMesh(nZ, Z_dom)
    return mR, mZ
end

function _vel_rand_vec(::Type{T}, n::Int, seed::Int) where {T}
    rng = MersenneTwister(seed)
    return T[convert(T, 2.0 * rand(rng) - 1.0) for _ in 1:n]
end

function _vel_fv(u::AbstractVector, lay::FieldLayout, sym::Symbol)
    return field_view(view(u, 1:length(lay)), lay, sym)
end

function _vel_w_slice(u::AbstractVector, model::MetriplecticMHDVelocity)
    lay = layout(model)
    r1 = lay.ranges[3]
    r2 = lay.ranges[4]
    return view(u, first(r1):last(r2))
end

function _vel_l2n_inner(
        model::MetriplecticMHDVelocity{T},
        n_mat::AbstractMatrix{T},
        w1::AbstractVector{T},
        w2::AbstractVector{T}
) where {T}
    sz1R = size(model.complex.V1[1])
    sz1Z = size(model.complex.V1[2])
    n1R = prod(sz1R)
    w1R = reshape(view(w1, 1:n1R), sz1R)
    w1Z = reshape(view(w1, (n1R + 1):length(w1)), sz1Z)
    w2R = reshape(view(w2, 1:n1R), sz1R)
    w2Z = reshape(view(w2, (n1R + 1):length(w2)), sz1Z)
    fs_n = model.space.dynamical.n
    n_q = fs_n.X0T * n_mat * fs_n.Y0
    w1R_q = model.X0T_1R * w1R * model.Y0_1R
    w1Z_q = model.X0T_1Z * w1Z * model.Y0_1Z
    w2R_q = model.X0T_1R * w2R * model.Y0_1R
    w2Z_q = model.X0T_1Z * w2Z * model.Y0_1Z
    return convert(T, sum(model.R3W_u .* n_q .* (w1R_q .* w2R_q .+ w1Z_q .* w2Z_q)))
end

function _vel_dense_dg_jacobian(
        model::MetriplecticMHDVelocity{T},
        u_prev::Vector{T},
        u_next::Vector{T},
        dt::T
) where {T}
    n = state_length(model)
    J = Matrix{T}(undef, n, n)
    e = zeros(T, n)
    col = Vector{T}(undef, n)
    for k in 1:n
        e[k] = one(T)
        Magnetohydrodynamics.dg_jvp!(col, model, u_prev, u_next, e, dt)
        e[k] = zero(T)
        J[:, k] .= col
    end
    return J
end

@noinline function _vel_check_regime(
        @nospecialize(m), @nospecialize(m_ideal), label::Symbol, @nospecialize(diss),
        u0_ref::Vector{T}, ::Type{T}, dt::T, f_tol::T, law_tol::T
) where {T}
    u0 = copy(u0_ref)
    inv0 = invariants(m, u0)

    # T-parity check: T(n, S, w, lambda) = (n, S, -w, lambda)
    u_rev = time_reversal(m, u0)
    @test eltype(u_rev) === T
    @test time_reversal(m, u_rev) == u0
    @test _vel_fv(u_rev, layout(m), :n) == _vel_fv(u0, layout(m), :n)
    @test _vel_fv(u_rev, layout(m), :S) == _vel_fv(u0, layout(m), :S)
    @test _vel_fv(u_rev, layout(m), :wR) == -_vel_fv(u0, layout(m), :wR)
    @test _vel_fv(u_rev, layout(m), :wZ) == -_vel_fv(u0, layout(m), :wZ)
    @test _vel_fv(u_rev, layout(m), :lambda) == _vel_fv(u0, layout(m), :lambda)
    @test u_rev[end] == u0[end]

    # Reversible residual is T-odd; dissipative tendency is T-even
    r_tot = Vector{T}(undef, state_length(m))
    r_tot_rev = Vector{T}(undef, state_length(m))
    r_id = Vector{T}(undef, state_length(m))
    r_id_rev = Vector{T}(undef, state_length(m))
    residual!(r_tot, m, u0)
    residual!(r_tot_rev, m, u_rev)
    residual!(r_id, m_ideal, u0)
    residual!(r_id_rev, m_ideal, u_rev)

    n_dyn = length(_vel_fv(u0, layout(m), :n)) +
            length(_vel_fv(u0, layout(m), :S)) +
            length(_vel_fv(u0, layout(m), :wR)) +
            length(_vel_fv(u0, layout(m), :wZ))
    Tr_id = time_reversal(m_ideal, r_id)
    @test norm(view(Tr_id, 1:n_dyn) .+ view(r_id_rev, 1:n_dyn)) <=
          64 * eps(T) * max(norm(view(r_id, 1:n_dyn)), one(T))

    if diss !== nothing
        r_diss = r_tot .- r_id
        r_diss_rev = r_tot_rev .- r_id_rev
        Tr_diss = time_reversal(m, r_diss)
        @test norm(view(Tr_diss, 1:n_dyn) .- view(r_diss_rev, 1:n_dyn)) <=
              128 * eps(T) * max(norm(view(r_diss, 1:n_dyn)), one(T))

        # Must-fail control: wrong sign of w in T breaks T-parity
        u_bad_rev = copy(u_rev)
        _vel_fv(u_bad_rev, layout(m), :wR) .= _vel_fv(u0, layout(m), :wR)
        _vel_fv(u_bad_rev, layout(m), :wZ) .= _vel_fv(u0, layout(m), :wZ)
        r_bad_rev = Vector{T}(undef, state_length(m))
        residual!(r_bad_rev, m_ideal, u_bad_rev)
        Tr_bad = copy(r_id)
        @test norm(view(Tr_bad, 1:n_dyn) .+ view(r_bad_rev, 1:n_dyn)) >
              convert(T, 1e-2) * norm(view(r_id, 1:n_dyn))
    end

    # DiscreteGradient integration: UMFPACKFactorization (Float64) / LUFactorization (Float32)
    linsolve_direct = T === Float64 ? UMFPACKFactorization() : LUFactorization()
    cache = init_integrator(
        m, DiscreteGradient(), u0, dt;
        linsolve = linsolve_direct, f_abstol = f_tol, f_reltol = f_tol
    )
    u = copy(u0)
    S_prev = inv0.entropy
    for _ in 1:2
        st = step!(u, cache)
        @test st.code == GeometricSolvers.SUCCESS
        inv_k = invariants(m, u)
        @test abs(inv_k.energy - inv0.energy) <= law_tol * abs(inv0.energy)
        @test abs(inv_k.mass - inv0.mass) <= law_tol * abs(inv0.mass)
        if diss === nothing
            @test abs(inv_k.entropy - inv0.entropy) <=
                  law_tol * max(abs(inv0.entropy), one(T))
        else
            @test inv_k.entropy >= S_prev - law_tol * max(abs(S_prev), one(T))
        end
        @test inv_k.div_w_norm <=
              32 * eps(T) * max(norm(_vel_w_slice(u, m)), one(T))
        @test abs(inv_k.lambda_mean) <=
              64 * eps(T) * max(norm(_vel_fv(u, layout(m), :lambda)), one(T))
        S_prev = inv_k.entropy
    end
    @test norm(u .- u0) > zero(T)
    if diss !== nothing
        @test S_prev > inv0.entropy + convert(T, 1e-6)
    end

    # Also verify GMRES converges nonsingularly on ideal and composite_a
    if label === :ideal || label === :composite_a
        gmres_solver = GMRES(; maxiter = 400, restart = 200)
        cache_g = init_integrator(
            m, DiscreteGradient(), u0, dt;
            linsolve = gmres_solver, f_abstol = f_tol, f_reltol = f_tol
        )
        u_g = copy(u0)
        st_g = step!(u_g, cache_g)
        @test st_g.code == GeometricSolvers.SUCCESS
        inv_g = invariants(m, u_g)
        @test abs(inv_g.energy - inv0.energy) <= law_tol * abs(inv0.energy)
        @test abs(inv_g.mass - inv0.mass) <= law_tol * abs(inv0.mass)
    end
    return nothing
end

@noinline function _vel_check_forwarddiff(@nospecialize(m), ::Type{T}, dt::T) where {T}
    u1 = blob_metriplectic_mhd(
        m;
        blobs = ((convert(T, 9.9), convert(T, 0.05), convert(T, 0.2),
            convert(T, 0.5), convert(T, 3.0)),),
        phi0 = convert(T, 0.04)
    )
    # Add non-trivial lambda and gauge values
    lay = layout(m)
    n_tot = state_length(m)
    lam_v = _vel_fv(u1, lay, :lambda)
    lam_v .= reshape(_vel_rand_vec(T, length(lam_v), 501), size(lam_v))
    u1[end] = convert(T, 0.13)

    u2 = copy(u1)
    u2 .+= convert(T, 0.01) .* _vel_rand_vec(T, n_tot, 502)
    # Keep density strictly positive
    n2 = _vel_fv(u2, lay, :n)
    n2 .= max.(n2, convert(T, 0.05))
    v = _vel_rand_vec(T, n_tot, 503)

    # 1. residual! vs jvp!
    jv = Vector{T}(undef, n_tot)
    jvp!(jv, m, u1, v)
    @test eltype(jv) === T
    f_res(x) = begin
        out = Vector{eltype(x)}(undef, n_tot)
        residual!(out, m, x)
        return out
    end
    jv_ad = ForwardDiff.derivative(t -> f_res(u1 .+ t .* v), zero(T))
    scale_r = max(norm(jv_ad), norm(jv), one(T))
    # Estimate ||J(u1)||_2 from v and single-field directions so high-order
    # (p = 4) banded Cholesky solves match ForwardDiff to 8 * eps(T) * ||J|| * ||v||.
    op_est = norm(jv) / max(norm(v), one(T))
    w_probe = zeros(T, n_tot)
    jw_probe = Vector{T}(undef, n_tot)
    for fn in (:n, :S, :wR, :wZ, :lambda)
        fill!(w_probe, zero(T))
        fp = _vel_fv(w_probe, lay, fn)
        fp .= reshape(_vel_rand_vec(T, length(fp), 700), size(fp))
        jvp!(jw_probe, m, u1, w_probe)
        op_est = max(op_est, norm(jw_probe) / norm(w_probe))
    end
    @test norm(jv .- jv_ad) <= 16 * eps(T) * scale_r
    @test norm(jv .- jv_ad) <= 8 * eps(T) * max(op_est * norm(v), scale_r)

    # 2. dg_residual! vs dg_jvp!
    dgjv = Vector{T}(undef, n_tot)
    Magnetohydrodynamics.dg_jvp!(dgjv, m, u1, u2, v, dt)
    @test eltype(dgjv) === T
    f_dg(x) = begin
        out = Vector{eltype(x)}(undef, n_tot)
        Magnetohydrodynamics.dg_residual!(out, m, u1, x, dt)
        return out
    end
    dgjv_ad = ForwardDiff.derivative(t -> f_dg(u2 .+ t .* v), zero(T))
    scale_dg = max(norm(dgjv_ad), norm(dgjv), one(T))
    @test norm(dgjv .- dgjv_ad) <= 8 * eps(T) * scale_dg
    return nothing
end

@noinline function _vel_check_allocs(@nospecialize(m), ::Type{T}, nR::Int) where {T}
    u1 = blob_metriplectic_mhd(
        m;
        blobs = ((convert(T, 9.95), zero(T), convert(T, 0.2),
            convert(T, 0.4), convert(T, 3.0)),),
        phi0 = convert(T, 0.03)
    )
    u2 = copy(u1)
    v = _vel_rand_vec(T, state_length(m), 601)
    out = Vector{T}(undef, state_length(m))
    dt = convert(T, 0.01)

    n_mat = _vel_fv(u1, layout(m), :n)
    n_vec = collect(T, vec(n_mat))
    w_in = collect(T, _vel_w_slice(u1, m))
    w_out = similar(w_in)

    if _VEL_ALLOC_ENABLED
        # Skipped where a run forces --check-bounds=yes
        @test _vel_alloc(mass_apply!, out, m, u1) == 0
        @test _vel_alloc(residual!, out, m, u1) == 0
        @test _vel_alloc(jvp!, out, m, u1, v) == 0
        @test _vel_alloc(
            Magnetohydrodynamics.dg_residual!, out, m, u1, u2, dt) == 0
        @test _vel_alloc(
            Magnetohydrodynamics.dg_jvp!, out, m, u1, u2, v, dt) == 0
        @test _vel_alloc(time_reversal!, out, m, u1) == 0
        @test _vel_alloc(leray_project!, w_out, m, n_mat, w_in) == 0
        @test _vel_alloc(leray_project!, w_out, m, n_vec, w_in) == 0
        @test _vel_alloc(project_constraints!, u2, m) == 0

        # Warm DiscreteGradient GMRES step allocates 0 bytes
        if nR == 4
            gmres_s = GMRES(; maxiter = 300, restart = 150)
            cache = init_integrator(
                m, DiscreteGradient(), u1, dt;
                linsolve = gmres_s,
                f_abstol = T === Float64 ? 1e-12 : 2.0f-5,
                f_reltol = T === Float64 ? 1e-12 : 2.0f-5)
            u_step = copy(u1)
            st1 = step!(u_step, cache)
            @test st1.code == GeometricSolvers.SUCCESS
            @test _vel_alloc(step!, u_step, cache) == 0
        end
    end
    return nothing
end

@testset "MetriplecticMHDVelocity" begin
    @testset "Construction, DeRhamComplex(:div) contract, gauge, and edge guards" begin
        for T in (Float64, Float32)
            for graded in (false, true), p in 1:4

                mR, mZ = _vel_build_meshes(T, 4, 3; graded = graded)
                bR_d = BSplineBasis(mR, p, Dirichlet())
                bZ_d = BSplineBasis(mZ, p, Dirichlet())
                V0_dir = bR_d ⊗ bZ_d

                m_mesh = MetriplecticMHDVelocity(mR, mZ, p)
                m_v0 = MetriplecticMHDVelocity(V0_dir)
                dr = SimpleSplines.DeRhamComplex(V0_dir; form = :div)
                m_dr = MetriplecticMHDVelocity(dr)

                @test m_mesh isa AbstractFieldModel
                @test eltype(m_mesh) === T
                @test eltype(typeof(m_mesh)) === T
                @test eltype(m_v0) === T
                @test eltype(m_dr) === T
                @test dynamical_fields(m_mesh) == (:n, :S, :wR, :wZ)
                @test algebraic_fields(m_mesh) == (:lambda,)
                @test has_gauge(m_mesh) === true
                @test state_length(m_mesh) == length(layout(m_mesh)) + 1
                @test state_length(m_v0) == state_length(m_mesh)
                @test state_length(m_dr) == state_length(m_mesh)
                @test m_mesh.wall_bc === :isolated
                @test m_mesh.dissipation === nothing

                # Impermeable walls built strongly into V1_div
                bc1R = SimpleSplines.boundary.(SimpleSplines.bases(m_mesh.complex.V1[1]))
                bc1Z = SimpleSplines.boundary.(SimpleSplines.bases(m_mesh.complex.V1[2]))
                @test bc1R[1] == (Dirichlet(), Dirichlet())
                @test bc1Z[2] == (Dirichlet(), Dirichlet())

                # Exact de Rham complex: dr.C * dr.G == 0
                @test iszero(norm(m_mesh.complex.C * m_mesh.complex.G))

                # Initial blob state satisfies strong div(w) = 0, lambda mean zero, and zero virtual work
                u0 = blob_metriplectic_mhd(
                    m_mesh;
                    blobs = ((convert(T, 9.9), convert(T, 0.05), convert(T, 0.2),
                        convert(T, 0.6), convert(T, 4.0)),),
                    phi0 = convert(T, 0.04)
                )
                @test eltype(u0) === T
                @test length(u0) == state_length(m_mesh)
                w_vec = collect(T, _vel_w_slice(u0, m_mesh))
                @test norm(m_mesh.complex.C * w_vec) <=
                      16 * eps(T) * max(norm(w_vec), one(T))

                # Exact zero virtual work of -R^{-2} grad(lambda) for arbitrary lambda
                u_lam = copy(u0)
                lam_v = _vel_fv(u_lam, layout(m_mesh), :lambda)
                lam_v .= reshape(_vel_rand_vec(T, length(lam_v), 101), size(lam_v))
                inv_lam = invariants(m_mesh, u_lam)
                @test eltype(values(inv_lam)) === T
                @test abs(inv_lam.constraint_work) <=
                      32 * eps(T) * max(norm(w_vec) * norm(lam_v), one(T))
                @test inv_lam.div_w_norm <= 16 * eps(T) * max(norm(w_vec), one(T))

                # project_constraints! enforces mean-zero lambda and zero gauge slot
                project_constraints!(u_lam, m_mesh)
                inv_proj = invariants(m_mesh, u_lam)
                @test abs(inv_proj.lambda_mean) <= 32 * eps(T) * max(norm(lam_v), one(T))
                @test iszero(u_lam[end])

                # Multi-blob constructor works and produces positive finite state
                if p == 2 && !graded
                    um = multi_blob_metriplectic_mhd(
                        m_mesh; n_blobs = 3, seed = 7, phi0 = convert(T, 0.02))
                    @test eltype(um) === T
                    im = invariants(m_mesh, um)
                    @test isfinite(im.energy) && im.min_density > zero(T) &&
                          im.min_temperature > zero(T)
                    @test im.div_w_norm <=
                          16 * eps(T) * max(norm(_vel_w_slice(um, m_mesh)), one(T))
                end
            end

            # Decided edge guards: R_min <= 0, gamma <= 1, invalid BCs, p < 2 with NewtonianViscosity,
            # wrong DeRhamComplex form, unsupported dissipation, invalid wall_bc / n_bg / T_bg
            mR_ok, mZ_ok = _vel_build_meshes(T, 4, 4)
            mR_zero = UniformMesh(4, zero(T) .. one(T))
            mR_neg = UniformMesh(4, -one(T) .. one(T))

            @test_throws r"^ArgumentError: MetriplecticMHDVelocity: mR must satisfy R_min > 0" MetriplecticMHDVelocity(
                mR_zero, mZ_ok, 2)
            @test_throws r"^ArgumentError: MetriplecticMHDVelocity: mR must satisfy R_min > 0" MetriplecticMHDVelocity(
                mR_neg, mZ_ok, 2)
            V0_zero = BSplineBasis(mR_zero, 2, Dirichlet()) ⊗
                      BSplineBasis(mZ_ok, 2, Dirichlet())
            @test_throws r"^ArgumentError: MetriplecticMHDVelocity: mR must satisfy R_min > 0" MetriplecticMHDVelocity(V0_zero)
            @test_throws r"^ArgumentError: MetriplecticMHDVelocity: gamma must be a finite Real > 1" MetriplecticMHDVelocity(
                mR_ok, mZ_ok, 2; gamma = one(T))
            @test_throws r"^ArgumentError: MetriplecticMHDVelocity: gamma must be a finite Real > 1" MetriplecticMHDVelocity(
                mR_ok, mZ_ok, 2; gamma = convert(T, 0.5))
            @test_throws r"^ArgumentError: MetriplecticMHDVelocity: gamma must be a finite Real > 1" MetriplecticMHDVelocity(
                mR_ok, mZ_ok, 2; gamma = T(NaN))
            @test_throws r"^ArgumentError: MetriplecticMHDVelocity: gamma must be a finite Real > 1" MetriplecticMHDVelocity(
                mR_ok, mZ_ok, 2; gamma = T(Inf))
            @test_throws r"^ArgumentError: MetriplecticMHDVelocity: n_bg must be a finite positive Real" MetriplecticMHDVelocity(
                mR_ok, mZ_ok, 2; n_bg = zero(T))
            @test_throws r"^ArgumentError: MetriplecticMHDVelocity: T_bg must be a finite positive Real" MetriplecticMHDVelocity(
                mR_ok, mZ_ok, 2; T_bg = -one(T))
            @test_throws r"^ArgumentError: MetriplecticMHDVelocity: wall_bc must be :isolated or :dirichlet" MetriplecticMHDVelocity(
                mR_ok, mZ_ok, 2; wall_bc = :periodic)

            # Invalid BCs on V0_dir (Free or Periodic rejected; must be Dirichlet on both axes)
            V0_free = BSplineBasis(mR_ok, 2, Free()) ⊗ BSplineBasis(mZ_ok, 2, Free())
            V0_per = BSplineBasis(mR_ok, 2, Periodic()) ⊗ BSplineBasis(mZ_ok, 2, Periodic())
            V0_mix = BSplineBasis(mR_ok, 2, Dirichlet()) ⊗ BSplineBasis(mZ_ok, 2, Free())
            @test_throws r"^ArgumentError: MetriplecticMHDVelocity: V0_dir must have homogeneous Dirichlet\(\)" MetriplecticMHDVelocity(V0_free)
            @test_throws r"^ArgumentError: MetriplecticMHDVelocity: V0_dir must have homogeneous Dirichlet\(\)" MetriplecticMHDVelocity(V0_per)
            @test_throws r"^ArgumentError: MetriplecticMHDVelocity: V0_dir must have homogeneous Dirichlet\(\)" MetriplecticMHDVelocity(V0_mix)

            # Wrong DeRhamComplex form (:curl instead of :div)
            V0_dir = BSplineBasis(mR_ok, 2, Dirichlet()) ⊗
                     BSplineBasis(mZ_ok, 2, Dirichlet())
            dr_curl = SimpleSplines.DeRhamComplex(V0_dir; form = :curl)
            @test_throws r"^ArgumentError: MetriplecticMHDVelocity: DeRhamComplex must have form === :div" MetriplecticMHDVelocity(dr_curl)

            # p < 2 with NewtonianViscosity (including mixed (1, 2), (2, 1), and zero-param NewtonianViscosity(0, 0))
            @test_throws r"^ArgumentError: NewtonianViscosity requires spline degree p >= 2" MetriplecticMHDVelocity(
                mR_ok, mZ_ok, 1;
                dissipation = NewtonianViscosity(convert(T, 0.01), convert(T, 0.005)))
            @test_throws r"^ArgumentError: NewtonianViscosity requires spline degree p >= 2" MetriplecticMHDVelocity(
                mR_ok, mZ_ok, (1, 2); dissipation = NewtonianViscosity(zero(T), zero(T)))
            @test_throws r"^ArgumentError: NewtonianViscosity requires spline degree p >= 2" MetriplecticMHDVelocity(
                mR_ok, mZ_ok, (2, 1);
                dissipation = CompositeDissipation(
                    NewtonianViscosity(convert(T, 0.01), zero(T)),
                    OnsagerDiffusion(convert(T, 0.02), convert(T, 0.01))))

            # Unsupported dissipation operator (JorekViscosity or non-metriplectic dissipation)
            @test_throws r"^ArgumentError: MetriplecticMHDVelocity: unsupported dissipation operator" MetriplecticMHDVelocity(
                mR_ok, mZ_ok, 2; dissipation = JorekViscosity(convert(T, 0.01)))
            @test_throws r"^ArgumentError: MetriplecticMHDVelocity: dissipation must be nothing or an AbstractMetriplecticDissipation" MetriplecticMHDVelocity(
                mR_ok, mZ_ok, 2; dissipation = DoubleBracketDissipation(convert(T, 0.01)))

            # Zero-parameter Newtonian / Onsager short-circuits to ideal (dissipation === nothing)
            m_zero_diss = MetriplecticMHDVelocity(
                mR_ok, mZ_ok, 2;
                dissipation = CompositeDissipation(
                    NewtonianViscosity(zero(T), zero(T)),
                    OnsagerDiffusion(zero(T), zero(T))))
            @test m_zero_diss.dissipation === nothing
        end
    end

    @testset "Leray projector leray_project! idempotency, L2_n self-adjointness, and S_m identity" begin
        for T in (Float64, Float32)
            for graded in (false, true), p in 1:4

                mR, mZ = _vel_build_meshes(T, 5, 4; graded = graded)
                model = MetriplecticMHDVelocity(mR, mZ, p)
                u0 = blob_metriplectic_mhd(
                    model;
                    blobs = ((convert(T, 9.8), convert(T, 0.1), convert(T, 0.2),
                        convert(T, 1.3), convert(T, 5.0)),),
                    phi0 = convert(T, 0.03)
                )
                n_mat = _vel_fv(u0, layout(model), :n)
                n1R = prod(size(model.complex.V1[1]))
                n1Z = prod(size(model.complex.V1[2]))
                nw = n1R + n1Z

                w1 = _vel_rand_vec(T, nw, 201 + p)
                w2 = _vel_rand_vec(T, nw, 301 + p)
                Pw1 = Vector{T}(undef, nw)
                P2w1 = Vector{T}(undef, nw)
                Pw2 = Vector{T}(undef, nw)

                leray_project!(Pw1, model, n_mat, w1)
                leray_project!(P2w1, model, n_mat, Pw1)
                leray_project!(Pw2, model, n_mat, w2)
                @test eltype(Pw1) === T

                # Output lies strongly in ker(dr.C) = ran(curl)
                @test norm(model.complex.C * Pw1) <= 32 * eps(T) * max(norm(Pw1), one(T))
                @test norm(model.complex.C * Pw2) <= 32 * eps(T) * max(norm(Pw2), one(T))

                # Idempotency in physical L^2_n norm: ||P_n^2 w - P_n w||_{L^2_n} <= 32 * eps(T) ||P_n w||_{L^2_n}
                dP = P2w1 .- Pw1
                nrm_dP = sqrt(max(_vel_l2n_inner(model, n_mat, dP, dP), zero(T)))
                nrm_Pw1 = sqrt(max(_vel_l2n_inner(model, n_mat, Pw1, Pw1), zero(T)))
                @test nrm_dP <= 32 * eps(T) * max(nrm_Pw1, one(T))

                # L^2_n self-adjointness normalized by ||w1||_{L^2_n} * ||w2||_{L^2_n}
                ip1 = _vel_l2n_inner(model, n_mat, w1, Pw2)
                ip2 = _vel_l2n_inner(model, n_mat, Pw1, w2)
                ip3 = _vel_l2n_inner(model, n_mat, Pw1, Pw2)
                nrm_w1 = sqrt(max(_vel_l2n_inner(model, n_mat, w1, w1), zero(T)))
                nrm_w2 = sqrt(max(_vel_l2n_inner(model, n_mat, w2, w2), zero(T)))
                scale_ip = max(nrm_w1 * nrm_w2, one(T))
                @test abs(ip1 - ip2) <= 32 * eps(T) * scale_ip
                @test abs(ip1 - ip3) <= 32 * eps(T) * scale_ip

                # Orthogonality of remainder: <w1 - P_n w1, P_n w2>_{L^2_n} == 0
                ip_orth = _vel_l2n_inner(model, n_mat, w1 .- Pw1, Pw2)
                @test abs(ip_orth) <= 32 * eps(T) * scale_ip

                # In-place aliasing w_out === w_in and flat vector n supported
                w_inplace = copy(w1)
                leray_project!(w_inplace, model, vec(n_mat), w_inplace)
                d_inp = w_inplace .- Pw1
                @test sqrt(max(_vel_l2n_inner(model, n_mat, d_inp, d_inp), zero(T))) <=
                      8 * eps(T) * max(nrm_Pw1, one(T))

                # Zero input returns exact zero while still validating n
                if p == 2 && !graded
                    w_zero = similar(w1)
                    leray_project!(w_zero, model, n_mat, zeros(T, nw))
                    @test iszero(norm(w_zero))
                end

                # Nearly L^2_n-orthogonal pair stays well within 32 * eps(T) * ||w_a|| ||w_b||
                if p == 2 && graded
                    wb_orth = w2 .-
                              (_vel_l2n_inner(model, n_mat, w2, Pw1) /
                               _vel_l2n_inner(model, n_mat, Pw1, Pw1)) .* Pw1
                    Pwb_orth = similar(wb_orth)
                    leray_project!(Pwb_orth, model, n_mat, wb_orth)
                    ip_a = _vel_l2n_inner(model, n_mat, w1, Pwb_orth)
                    ip_b = _vel_l2n_inner(model, n_mat, Pw1, wb_orth)
                    scale_orth = max(
                        nrm_w1 *
                        sqrt(max(_vel_l2n_inner(model, n_mat, wb_orth, wb_orth), zero(T))),
                        one(T))
                    @test abs(ip_a - ip_b) <= 32 * eps(T) * scale_orth
                end

                # Exact identity dr.G' * M_{n R^3} * dr.G == S_m on R-independent n for p >= 2
                if p >= 2 && !graded
                    mp = MetriplecticMHDPotential(mR, mZ, p)
                    n_unif = fill(convert(T, 1.7), size(model.space.dynamical.n)...)
                    # m(R) = n_unif * R^2 is exact in V^0_Free for p >= 2
                    fs_m = mp.space.dynamical.m
                    m_q_ex = convert(T, 1.7) .* (mp.R_q .^ 2) .* ones(T, 1, length(mp.Z_q))
                    m_unif = mp.M_free_mu \
                             (fs_m.X0 * (fs_m.W_weighted .* m_q_ex) * fs_m.Y0T)
                    phi_t = reshape(_vel_rand_vec(T, prod(size(model.complex.V0)), 405),
                        size(model.complex.V0))
                    w_t = model.complex.G * vec(phi_t)
                    wR_t = reshape(view(w_t, 1:n1R), size(model.complex.V1[1]))
                    wZ_t = reshape(view(w_t, (n1R + 1):nw), size(model.complex.V1[2]))
                    n_q_u = model.space.dynamical.n.X0T * n_unif *
                            model.space.dynamical.n.Y0
                    MwR = model.X0_1R *
                          (n_q_u .* model.R3W_u .* (model.X0T_1R * wR_t * model.Y0_1R)) *
                          model.Y0T_1R
                    MwZ = model.X0_1Z *
                          (n_q_u .* model.R3W_u .* (model.X0T_1Z * wZ_t * model.Y0_1Z)) *
                          model.Y0T_1Z
                    GtMG_phi = MwR * model.Dy .- model.DxT * MwZ
                    Sm_phi = similar(phi_t)
                    Magnetohydrodynamics._mt_apply_S_m!(
                        Sm_phi, mp, m_unif, phi_t, mp.work; add = false)
                    @test norm(GtMG_phi .- Sm_phi) <= 16 * eps(T) * norm(Sm_phi)
                end

                # Input guards on leray_project! (no mutation on error)
                if p == 2 && !graded
                    w_guard = copy(w1)
                    n_bad = copy(n_mat)
                    n_bad[1, 1] = -one(T)
                    @test_throws r"^ArgumentError: leray_project!: density n must be finite and strictly positive" leray_project!(
                        w_guard, model, n_bad, w1)
                    @test w_guard == w1
                    w_nan = copy(w1)
                    w_nan[1] = T(NaN)
                    @test_throws r"^ArgumentError: leray_project!: w_in contains non-finite entries" leray_project!(
                        w_guard, model, n_mat, w_nan)
                    @test w_guard == w1
                    @test_throws r"^DimensionMismatch: leray_project!: w_out has length" leray_project!(
                        zeros(T, nw - 1), model, n_mat, w1)
                    @test_throws r"^DimensionMismatch: leray_project!: w_in has length" leray_project!(
                        w_guard, model, n_mat, zeros(T, nw + 1))
                    @test_throws r"^ArgumentError: leray_project!: w_out must use 1-based indexing" leray_project!(
                        _VelOffsetVec(zeros(T, nw)), model, n_mat, w1)

                    # Extreme-scale invariance: huge w_in (~ floatmax/2), extreme (n_bg, n) ratios,
                    # and 10^3-10^4 single-DOF density spikes stay finite and idempotent
                    w_big = fill(floatmax(T) / convert(T, 2), nw)
                    w_big_out = similar(w_big)
                    leray_project!(w_big_out, model, n_mat, w_big)
                    @test all(isfinite, w_big_out)

                    n_hi_val = T === Float64 ? 1e80 : 1.0f15
                    n_lo_val = T === Float64 ? 1e-80 : 1.0f-15
                    nbg_lo = T === Float64 ? 1e-120 : 1.0f-30
                    nbg_hi = T === Float64 ? 1e120 : 1.0f30
                    m_hi = MetriplecticMHDVelocity(mR, mZ, 2; n_bg = nbg_lo)
                    m_lo = MetriplecticMHDVelocity(mR, mZ, 2; n_bg = nbg_hi)
                    w_ext = similar(w1)
                    leray_project!(w_ext, m_hi, fill(n_hi_val, size(n_mat)), ones(T, nw))
                    @test all(isfinite, w_ext)
                    leray_project!(w_ext, m_lo, fill(n_lo_val, size(n_mat)), ones(T, nw))
                    @test all(isfinite, w_ext)
                    leray_project!(
                        w_ext, model, fill(floatmax(T) / convert(T, 4), size(n_mat)),
                        ones(T, nw))
                    @test all(isfinite, w_ext)
                    if T === Float32
                        m_cs = MetriplecticMHDVelocity(
                            UniformMesh(4, 1.0f-9 .. 2.0f-9),
                            UniformMesh(3, -1.0f5 .. 1.0f5), 2)
                        nw_cs = prod(size(m_cs.complex.V1[1])) +
                                prod(size(m_cs.complex.V1[2]))
                        w_cs = Vector{Float32}(undef, nw_cs)
                        leray_project!(
                            w_cs, m_cs, fill(1.0f0, size(m_cs.space.dynamical.n)),
                            ones(Float32, nw_cs))
                        @test all(isfinite, w_cs)
                    end

                    m_sp = MetriplecticMHDVelocity(
                        UniformMesh(4, convert(T, 9.5) .. convert(T, 10.5)),
                        UniformMesh(3, convert(T, -0.5) .. convert(T, 0.5)), 2)
                    u_sp0 = blob_metriplectic_mhd(
                        m_sp;
                        blobs = ((convert(T, 9.95), zero(T), convert(T, 0.2),
                            convert(T, 0.4), convert(T, 3.0)),),
                        phi0 = convert(T, 0.03))
                    n_sp0 = copy(Matrix(_vel_fv(u_sp0, layout(m_sp), :n)))
                    nw_sp = prod(size(m_sp.complex.V1[1])) + prod(size(m_sp.complex.V1[2]))
                    for spike in (convert(T, 1e3), convert(T, 1e4))
                        n_sp = copy(n_sp0)
                        n_sp[1, 1] = spike * n_sp[end, end]
                        ws1 = Vector{T}(undef, nw_sp)
                        ws2 = Vector{T}(undef, nw_sp)
                        leray_project!(ws1, m_sp, n_sp, ones(T, nw_sp))
                        leray_project!(ws2, m_sp, n_sp, ws1)
                        d_sp = ws2 .- ws1
                        @test sqrt(max(_vel_l2n_inner(m_sp, n_sp, d_sp, d_sp), zero(T))) <=
                              32 * eps(T) *
                              sqrt(max(_vel_l2n_inner(m_sp, n_sp, ws1, ws1), zero(T)))
                        @test norm(d_sp) <= 32 * eps(T) * max(norm(ws1), one(T))
                    end

                    # Extreme single-DOF density contrast exercises symmetric power-of-2
                    # centering of the congruent preconditioner scaling D
                    n_contrast = ones(T, size(m_sp.space.dynamical.n))
                    n_contrast[1, 1] = T === Float64 ? 1.3e156 : 1.3f20
                    for w_in in (ones(T, nw_sp), _vel_rand_vec(T, nw_sp, 209))
                        ws1 = Vector{T}(undef, nw_sp)
                        ws2 = Vector{T}(undef, nw_sp)
                        leray_project!(ws1, m_sp, n_contrast, w_in)
                        leray_project!(ws2, m_sp, n_contrast, ws1)
                        @test eltype(ws1) === T && all(isfinite, ws1) && all(isfinite, ws2)
                        @test norm(m_sp.complex.C * ws1) <=
                              32 * eps(T) * max(norm(ws1), one(T))
                        d_con = ws2 .- ws1
                        @test sqrt(max(_vel_l2n_inner(m_sp, n_contrast, d_con, d_con),
                            zero(T))) <=
                              32 * eps(T) *
                              max(
                                  sqrt(max(_vel_l2n_inner(m_sp, n_contrast, ws1, ws1),
                                      zero(T))),
                                  one(T))
                    end
                end
            end

            # Tight-aspect p = 4 mesh stays within 32 * eps(T) in physical L^2_n norm
            mR_t = UniformMesh(5, convert(T, 0.4) .. convert(T, 1.9))
            mZ_t = UniformMesh(4, convert(T, -0.5) .. convert(T, 0.5))
            m_t = MetriplecticMHDVelocity(mR_t, mZ_t, 4)
            u_t = blob_metriplectic_mhd(
                m_t;
                blobs = ((convert(T, 1.0), convert(T, 0.05), convert(T, 0.22),
                    convert(T, 0.7), convert(T, 3.0)),),
                phi0 = convert(T, 0.04))
            n_t = _vel_fv(u_t, layout(m_t), :n)
            nw_t = prod(size(m_t.complex.V1[1])) + prod(size(m_t.complex.V1[2]))
            wt = _vel_rand_vec(T, nw_t, 205)
            Pwt = similar(wt)
            P2wt = similar(wt)
            leray_project!(Pwt, m_t, n_t, wt)
            leray_project!(P2wt, m_t, n_t, Pwt)
            d_t = P2wt .- Pwt
            @test sqrt(max(_vel_l2n_inner(m_t, n_t, d_t, d_t), zero(T))) <=
                  32 * eps(T) * sqrt(max(_vel_l2n_inner(m_t, n_t, Pwt, Pwt), zero(T)))
        end
    end

    @testset "Metriplectic laws (H, M, dS >= 0), T-parity, UMFPACK & GMRES, non-clamping" begin
        for T in (Float64, Float32)
            mR, mZ = _vel_build_meshes(T, 4, 3)
            dt = convert(T, 0.01)
            f_tol = T === Float64 ? 1e-13 : 2.0f-6
            law_tol = T === Float64 ? 1e-12 : 2.0f-5

            regimes = [
                (:ideal, nothing),
                (:newtonian, NewtonianViscosity(convert(T, 0.01), convert(T, 0.005))),
                (:onsager_a_fick,
                    OnsagerDiffusion(convert(T, 0.02), convert(T, 0.01);
                        coupling = :type_a, cross_coupling = :fickian)),
                (:onsager_b_fick,
                    OnsagerDiffusion(convert(T, 0.02), convert(T, 0.01);
                        coupling = :type_b, cross_coupling = :fickian)),
                (:onsager_a_diag,
                    OnsagerDiffusion(convert(T, 0.02), convert(T, 0.01);
                        coupling = :type_a, cross_coupling = :diagonal)),
                (:composite_a,
                    CompositeDissipation(
                        NewtonianViscosity(convert(T, 0.01), convert(T, 0.005)),
                        OnsagerDiffusion(convert(T, 0.02), convert(T, 0.01);
                            coupling = :type_a))),
                (:composite_b,
                    CompositeDissipation(
                        NewtonianViscosity(convert(T, 0.01), convert(T, 0.005)),
                        OnsagerDiffusion(convert(T, 0.02), convert(T, 0.01);
                            coupling = :type_b)))
            ]

            m_ideal = MetriplecticMHDVelocity(mR, mZ, 2)
            u0_ref = blob_metriplectic_mhd(
                m_ideal;
                blobs = ((convert(T, 9.95), convert(T, 0.05), convert(T, 0.2),
                    convert(T, 0.5), convert(T, 4.0)),),
                phi0 = convert(T, 0.04)
            )

            for (label, diss) in regimes
                m = MetriplecticMHDVelocity(mR, mZ, 2; dissipation = diss)
                _vel_check_regime(m, m_ideal, label, diss, u0_ref, T, dt, f_tol, law_tol)
            end

            # Verify wall_bc = :dirichlet pins boundary DOFs when OnsagerDiffusion is active
            m_dir = MetriplecticMHDVelocity(
                mR, mZ, 2;
                dissipation = OnsagerDiffusion(convert(T, 0.02), convert(T, 0.01)),
                wall_bc = :dirichlet
            )
            u_dir = blob_metriplectic_mhd(
                m_dir;
                blobs = ((convert(T, 10.0), zero(T), convert(T, 0.2),
                    convert(T, 0.4), convert(T, 3.0)),),
                phi0 = convert(T, 0.02)
            )
            n_dir = _vel_fv(u_dir, layout(m_dir), :n)
            S_dir = _vel_fv(u_dir, layout(m_dir), :S)
            @test n_dir[1, :] == m_dir.space.dynamical.n.lift[1, :]
            @test S_dir[1, :] == m_dir.space.dynamical.S.lift[1, :]

            # project_constraints! under wall_bc = :dirichlet uses the pinned boundary density
            # for the L^2_n-orthogonal Leray projection and leaves u unmutated on non-finite n
            u_dir_pert = copy(u_dir)
            _vel_fv(u_dir_pert, layout(m_dir), :n)[1, :] .= convert(T, 5.0)
            w_dir_pert = _vel_rand_vec(T, length(_vel_w_slice(u_dir_pert, m_dir)), 777)
            _vel_w_slice(u_dir_pert, m_dir) .= w_dir_pert
            project_constraints!(u_dir_pert, m_dir)
            n_dir_after = _vel_fv(u_dir_pert, layout(m_dir), :n)
            @test n_dir_after[1, :] == m_dir.space.dynamical.n.lift[1, :]
            w_dir_expected = similar(w_dir_pert)
            leray_project!(w_dir_expected, m_dir, n_dir_after, w_dir_pert)
            @test norm(_vel_w_slice(u_dir_pert, m_dir) .- w_dir_expected) <=
                  32 * eps(T) * max(norm(w_dir_expected), one(T))
            u_dir_nan = copy(u_dir)
            _vel_fv(u_dir_nan, layout(m_dir), :n)[1, 1] = T(NaN)
            u_dir_nan_orig = copy(u_dir_nan)
            @test_throws r"^ArgumentError: project_constraints!: density n must be finite" project_constraints!(
                u_dir_nan, m_dir)
            @test isequal(u_dir_nan, u_dir_nan_orig)

            # Non-clamping edge: n <= 0 propagates NaN cleanly (never clamped, never DomainError)
            # Testing both S != 0 and S == 0 distinguishes true non-clamping from eps-clamping
            u_neg = copy(u0_ref)
            _vel_fv(u_neg, layout(m_ideal), :n) .= -convert(T, 0.5)
            r_neg = Vector{T}(undef, state_length(m_ideal))
            residual!(r_neg, m_ideal, u_neg)
            @test any(isnan, r_neg)
            u_neg_s0 = copy(u_neg)
            _vel_fv(u_neg_s0, layout(m_ideal), :S) .= zero(T)
            residual!(r_neg, m_ideal, u_neg_s0)
            @test any(isnan, r_neg)
            inv_neg = invariants(m_ideal, u_neg)
            @test isnan(inv_neg.internal_energy) && isnan(inv_neg.min_temperature)
            @test inv_neg.min_density < zero(T)

            # Non-clamping in dissipative models: test BOTH n <= 0 AND T <= 0 with n > 0
            # (exercises Tv > 0 independently in NewtonianViscosity and OnsagerDiffusion)
            m_nv_nc = MetriplecticMHDVelocity(
                mR, mZ, 2;
                dissipation = NewtonianViscosity(convert(T, 0.01), convert(T, 0.005)))
            m_oa_nc = MetriplecticMHDVelocity(
                mR, mZ, 2;
                dissipation = OnsagerDiffusion(convert(T, 0.02), convert(T, 0.01);
                    coupling = :type_a))
            m_diss = MetriplecticMHDVelocity(
                mR, mZ, 2;
                dissipation = CompositeDissipation(
                    NewtonianViscosity(convert(T, 0.01), convert(T, 0.005)),
                    OnsagerDiffusion(convert(T, 0.02), convert(T, 0.01); coupling = :type_a))
            )
            r_neg_d = Vector{T}(undef, state_length(m_diss))
            residual!(r_neg_d, m_diss, u_neg)
            @test any(isnan, r_neg_d)

            # T <= 0 with strictly positive n > 0 (S = -1e4 underflows T = n^(gamma-1) exp((gamma-1) S/n) to 0)
            u_tzero = copy(u0_ref)
            _vel_fv(u_tzero, layout(m_diss), :S) .= -convert(T, 1e4)
            inv_tzero = invariants(m_diss, u_tzero)
            @test inv_tzero.min_density > zero(T)
            @test inv_tzero.min_temperature == zero(T)
            r_nv_t0 = Vector{T}(undef, state_length(m_nv_nc))
            residual!(r_nv_t0, m_nv_nc, u_tzero)
            @test any(isnan, r_nv_t0)
            r_oa_t0 = Vector{T}(undef, state_length(m_oa_nc))
            residual!(r_oa_t0, m_oa_nc, u_tzero)
            @test any(isnan, r_oa_t0)

            # DiscreteGradient step! propagates NONFINITE cleanly for both n <= 0 and T <= 0
            linsolve_nc = T === Float64 ? UMFPACKFactorization() : LUFactorization()
            for u_bad_dg in (u_neg, u_tzero)
                c_bad = init_integrator(
                    m_diss, DiscreteGradient(), u_bad_dg, dt;
                    linsolve = linsolve_nc, f_abstol = f_tol, f_reltol = f_tol)
                u_bad_step = copy(u_bad_dg)
                @test step!(u_bad_step, c_bad).code == GeometricSolvers.NONFINITE
            end

            # p = 4 conservation and verify_structure (ideal + composite dissipation)
            mR_p4, mZ_p4 = _vel_build_meshes(T, 3, 3)
            for diss_p4 in (
                nothing,
                CompositeDissipation(
                NewtonianViscosity(convert(T, 0.01), convert(T, 0.005)),
                OnsagerDiffusion(convert(T, 0.02), convert(T, 0.01); coupling = :type_a))
            )
                m_p4 = MetriplecticMHDVelocity(mR_p4, mZ_p4, 4; dissipation = diss_p4)
                u_p4 = blob_metriplectic_mhd(
                    m_p4;
                    blobs = ((convert(T, 9.95), convert(T, 0.05), convert(T, 0.22),
                        convert(T, 0.5), convert(T, 4.0)),),
                    phi0 = convert(T, 0.03)
                )
                @test verify_structure(m_p4, u_p4).passed
                inv_p4_0 = invariants(m_p4, u_p4)
                c_p4 = init_integrator(
                    m_p4, DiscreteGradient(), u_p4, dt;
                    linsolve = linsolve_nc, f_abstol = f_tol, f_reltol = f_tol)
                u_p4_s = copy(u_p4)
                @test step!(u_p4_s, c_p4).code == GeometricSolvers.SUCCESS
                inv_p4_1 = invariants(m_p4, u_p4_s)
                @test abs(inv_p4_1.energy - inv_p4_0.energy) <=
                      law_tol * abs(inv_p4_0.energy)
                @test abs(inv_p4_1.mass - inv_p4_0.mass) <= law_tol * abs(inv_p4_0.mass)
                if diss_p4 === nothing
                    @test abs(inv_p4_1.entropy - inv_p4_0.entropy) <=
                          law_tol * max(abs(inv_p4_0.entropy), one(T))
                else
                    @test inv_p4_1.entropy >=
                          inv_p4_0.entropy - law_tol * max(abs(inv_p4_0.entropy), one(T))
                end
            end

            # Coarse p = 3 lumped-fallback blob lumps S_c consistently with n_c
            mR_c3 = UniformMesh(5, convert(T, 2.0) .. convert(T, 5.5))
            mZ_c3 = UniformMesh(4, convert(T, -1.2) .. convert(T, 0.8))
            m_c3 = MetriplecticMHDVelocity(
                mR_c3, mZ_c3, 3;
                dissipation = OnsagerDiffusion(convert(T, 0.02), convert(T, 0.01);
                    coupling = :type_a))
            u_c3 = blob_metriplectic_mhd(
                m_c3;
                blobs = ((convert(T, 3.6), convert(T, -0.25), convert(T, 0.45),
                    convert(T, 0.5), convert(T, 3.0)),),
                phi0 = convert(T, 0.04))
            @test verify_structure(m_c3, u_c3).passed
            c_c3 = init_integrator(
                m_c3, DiscreteGradient(), u_c3, dt;
                linsolve = linsolve_nc, f_abstol = f_tol, f_reltol = f_tol)
            u_c3_s = copy(u_c3)
            @test step!(u_c3_s, c_c3).code == GeometricSolvers.SUCCESS

            # verify_structure passes on ideal and dissipative states
            vs_id = verify_structure(m_ideal, u0_ref)
            @test vs_id.passed
            vs_d = verify_structure(m_diss, u0_ref)
            @test vs_d.passed
        end
    end

    @testset "Constant-mass integrators are rejected (state-dependent velocity mass)" begin
        for T in (Float64, Float32)
            mR, mZ = _vel_build_meshes(T, 4, 3; graded = false)
            m = MetriplecticMHDVelocity(mR, mZ, 2)
            u0 = blob_metriplectic_mhd(m)
            for (method, name) in ((ImplicitMidpoint(), "ImplicitMidpoint\\(\\)"),
                (GaussLegendreRK(1), "GaussLegendreRK\\(1\\)"),
                (GaussLegendreRK(2), "GaussLegendreRK\\(2\\)"))
                @test_throws Regex("^ArgumentError: MetriplecticMHDVelocity: $name assumes a state-independent mass operator; use DiscreteGradient\\(\\)") init_integrator(
                    m, method, u0, convert(T, 0.01))
            end
            cache = init_integrator(m, DiscreteGradient(), u0, convert(T, 0.01))
            @test cache isa IntegratorCache
        end
    end

    @testset "Exact discrete isomorphism with MetriplecticMHDPotential (ideal + Newtonian + Onsager A/B)" begin
        for T in (Float64, Float32)
            mR, mZ = _vel_build_meshes(T, 5, 5)
            p = 2
            dt = convert(T, 0.01)
            f_tol = T === Float64 ? 1e-13 : 2.0f-6
            linsolve = T === Float64 ? UMFPACKFactorization() : LUFactorization()

            # 1. Exact machine-precision isomorphism for R-independent initial (n, S) and w_0 = curl(Phi_0)
            # (where m = n R^2 and stilde = S R^2 lie identically in V^0_Free for p >= 2)
            for diss in (
                nothing,
                NewtonianViscosity(convert(T, 0.01), convert(T, 0.005))
            )
                mp = MetriplecticMHDPotential(mR, mZ, p; dissipation = diss)
                mv = MetriplecticMHDVelocity(mR, mZ, p; dissipation = diss)

                # Uniform n = 0.8, T = 2.5 => m = 0.8 * R^2, stilde = 0.8 * s0 * R^2 exact in V^0_Free
                u_p = blob_metriplectic_mhd(
                    mp;
                    blobs = ((
                        convert(T, 10.0), zero(T), convert(T, 0.2), zero(T), zero(T)),),
                    phi0 = convert(T, 0.05)
                )
                u_v = blob_metriplectic_mhd(
                    mv;
                    blobs = ((
                        convert(T, 10.0), zero(T), convert(T, 0.2), zero(T), zero(T)),),
                    phi0 = convert(T, 0.05)
                )
                ip = invariants(mp, u_p)
                iv = invariants(mv, u_v)
                @test abs(iv.kinetic_energy - ip.kinetic_energy) <=
                      64 * eps(T) * ip.kinetic_energy
                @test abs(iv.internal_energy - ip.internal_energy) <=
                      64 * eps(T) * ip.internal_energy
                @test abs(iv.mass - ip.mass) <= 64 * eps(T) * ip.mass
                @test abs(iv.entropy - ip.entropy) <=
                      64 * eps(T) * max(abs(ip.entropy), one(T))

                if diss !== nothing
                    # Exact machine-precision match of instantaneous Newtonian entropy production rate
                    rp = Vector{T}(undef, state_length(mp))
                    rv = Vector{T}(undef, state_length(mv))
                    residual!(rp, mp, u_p)
                    residual!(rv, mv, u_v)
                    Sdot_p = sum(field_view(rp, layout(mp), :stilde))
                    Sdot_v = sum(_vel_fv(rv, layout(mv), :S))
                    @test Sdot_v > zero(T)
                    @test abs(Sdot_v - Sdot_p) <= 128 * eps(T) * abs(Sdot_p)
                end
            end

            # 2. Dynamical trajectory isomorphism across ideal, Newtonian + Type A, and Newtonian + Type B
            blobs = ((convert(T, 10.0), zero(T), convert(T, 0.18),
                convert(T, 0.5), convert(T, 5.0)),)
            phi0 = convert(T, 0.05)
            iso_regimes = [
                (:ideal, nothing),
                (:newtonian_type_a,
                    CompositeDissipation(
                        NewtonianViscosity(convert(T, 0.01), convert(T, 0.005)),
                        OnsagerDiffusion(convert(T, 0.02), convert(T, 0.01);
                            coupling = :type_a))),
                (:newtonian_type_b,
                    CompositeDissipation(
                        NewtonianViscosity(convert(T, 0.01), convert(T, 0.005)),
                        OnsagerDiffusion(convert(T, 0.02), convert(T, 0.01);
                            coupling = :type_b)))
            ]

            for (label, diss) in iso_regimes
                mp = MetriplecticMHDPotential(mR, mZ, p; dissipation = diss)
                mv = MetriplecticMHDVelocity(mR, mZ, p; dissipation = diss)
                u_p0 = blob_metriplectic_mhd(mp; blobs = blobs, phi0 = phi0)
                u_v0 = blob_metriplectic_mhd(mv; blobs = blobs, phi0 = phi0)

                cp = init_integrator(
                    mp, DiscreteGradient(), u_p0, dt;
                    linsolve = GMRES(;
                        maxiter = 100, restart = 50, flexible = true,
                        preconditioner = MetriplecticMHDPreconditioner(mp),
                        forcing = GeometricSolvers.EisenstatWalkerChoice2()),
                    f_abstol = f_tol, f_reltol = f_tol)
                cv = init_integrator(
                    mv, DiscreteGradient(), u_v0, dt;
                    linsolve = linsolve, f_abstol = f_tol, f_reltol = f_tol)

                u_p = copy(u_p0)
                u_v = copy(u_v0)
                for _ in 1:2
                    @test step!(u_p, cp).code == GeometricSolvers.SUCCESS
                    @test step!(u_v, cv).code == GeometricSolvers.SUCCESS
                end

                ip0 = invariants(mp, u_p0)
                ip = invariants(mp, u_p)
                iv0 = invariants(mv, u_v0)
                iv = invariants(mv, u_v)

                @test abs(iv.kinetic_energy - ip.kinetic_energy) / ip.kinetic_energy <
                      convert(T, 1e-4)
                @test abs(iv.internal_energy - ip.internal_energy) / ip.internal_energy <
                      convert(T, 1e-4)
                if diss !== nothing
                    dS_p = ip.entropy - ip0.entropy
                    dS_v = iv.entropy - iv0.entropy
                    @test dS_v > zero(T) && dS_p > zero(T)
                    @test abs(dS_v - dS_p) / dS_p < convert(T, 1e-4)
                end

                # Compare velocity fields w_R = d_Z Phi, w_Z = -d_R Phi at quadrature points
                phi_p = field_view(u_p, layout(mp), :phi)
                fs_d = mp.space.algebraic.phi
                wRp_q = fs_d.X0T * phi_p * fs_d.Y1
                wZp_q = -(fs_d.X1T * phi_p * fs_d.Y0)
                wRv = _vel_fv(u_v, layout(mv), :wR)
                wZv = _vel_fv(u_v, layout(mv), :wZ)
                wRv_q = mv.X0T_1R * wRv * mv.Y0_1R
                wZv_q = mv.X0T_1Z * wZv * mv.Y0_1Z
                w_rel = sqrt(sum((wRv_q .- wRp_q) .^ 2 .+ (wZv_q .- wZp_q) .^ 2) /
                             sum(wRp_q .^ 2 .+ wZp_q .^ 2))
                @test w_rel < convert(T, 1e-3)
            end

            # 3. wall_bc = :dirichlet isomorphism with OnsagerDiffusion(:type_a)
            #    Interior-pinned ndot matches MetriplecticMHDPotential dK and dS closely
            diss_da = OnsagerDiffusion(convert(T, 0.02), convert(T, 0.01);
                coupling = :type_a)
            mp_da = MetriplecticMHDPotential(
                mR, mZ, p; dissipation = diss_da, wall_bc = :dirichlet)
            mv_da = MetriplecticMHDVelocity(
                mR, mZ, p; dissipation = diss_da, wall_bc = :dirichlet)
            up_da0 = blob_metriplectic_mhd(mp_da; blobs = blobs, phi0 = phi0)
            uv_da0 = blob_metriplectic_mhd(mv_da; blobs = blobs, phi0 = phi0)
            cp_da = init_integrator(
                mp_da, DiscreteGradient(), up_da0, dt;
                linsolve = GMRES(;
                    maxiter = 100, restart = 50, flexible = true,
                    preconditioner = MetriplecticMHDPreconditioner(mp_da),
                    forcing = GeometricSolvers.EisenstatWalkerChoice2()),
                f_abstol = f_tol, f_reltol = f_tol)
            cv_da = init_integrator(
                mv_da, DiscreteGradient(), uv_da0, dt;
                linsolve = linsolve, f_abstol = f_tol, f_reltol = f_tol)
            up_da = copy(up_da0)
            uv_da = copy(uv_da0)
            for _ in 1:2
                @test step!(up_da, cp_da).code == GeometricSolvers.SUCCESS
                @test step!(uv_da, cv_da).code == GeometricSolvers.SUCCESS
            end
            ip_da0 = invariants(mp_da, up_da0)
            ip_da1 = invariants(mp_da, up_da)
            iv_da0 = invariants(mv_da, uv_da0)
            iv_da1 = invariants(mv_da, uv_da)
            dK_p = ip_da1.kinetic_energy - ip_da0.kinetic_energy
            dK_v = iv_da1.kinetic_energy - iv_da0.kinetic_energy
            dS_p = ip_da1.entropy - ip_da0.entropy
            dS_v = iv_da1.entropy - iv_da0.entropy
            @test abs(dK_v - dK_p) / max(abs(dK_p), convert(T, 1e-6)) < convert(T, 0.02)
            @test abs(dS_v - dS_p) / dS_p < convert(T, 0.02)
        end
    end

    @testset "Must-fail controls (hoop strain & adjoint, Type A coupling, lambda gauge)" begin
        for T in (Float64, Float32)
            mR, mZ = _vel_build_meshes(T, 5, 4)
            eta = convert(T, 0.05)
            zb = convert(T, 0.03)
            m_nv = MetriplecticMHDVelocity(
                mR, mZ, 2; dissipation = NewtonianViscosity(eta, zb))
            u0 = blob_metriplectic_mhd(
                m_nv;
                blobs = ((convert(T, 9.9), convert(T, 0.05), convert(T, 0.2),
                    convert(T, 0.5), convert(T, 4.0)),),
                phi0 = convert(T, 0.05)
            )
            lay = layout(m_nv)
            wR = _vel_fv(u0, lay, :wR)
            wZ = _vel_fv(u0, lay, :wZ)

            # Evaluate cylindrical strain-rate tensor from velocity model
            ERR, EZZ, Ephi, _ = Magnetohydrodynamics._vel_eval_cylindrical_strain(
                wR, wZ, m_nv)
            wR_q = m_nv.X0T_1R * wR * m_nv.Y0_1R
            div_v = convert(T, 2) .* wR_q
            trE = ERR .+ EZZ .+ Ephi
            @test norm(trE .- div_v) <= 64 * eps(T) * norm(div_v)

            # Must-fail control: dropping E_phiphi = w_R breaks tr(E) = 2 v_R / R
            trE_no_hoop = ERR .+ EZZ
            @test norm(trE_no_hoop .- div_v) > convert(T, 0.25) * norm(div_v)

            # Exact First Law rate for Newtonian viscosity: dot(w, r_w_visc) + dot(T_hat, r_S_visc) == 0
            m_id = MetriplecticMHDVelocity(mR, mZ, 2)
            r_nv = Vector{T}(undef, state_length(m_nv))
            r_id = Vector{T}(undef, state_length(m_id))
            residual!(r_nv, m_nv, u0)
            residual!(r_id, m_id, u0)
            r_visc = r_nv .- r_id
            rwR_v = _vel_fv(r_visc, lay, :wR)
            rwZ_v = _vel_fv(r_visc, lay, :wZ)
            rS_v = _vel_fv(r_visc, lay, :S)

            # Compute projected T_hat
            Magnetohydrodynamics._vel_compute_functional_derivs!(
                m_nv, _vel_fv(u0, lay, :n), _vel_fv(u0, lay, :S), wR, wZ, m_nv.work)
            T_hat = m_nv.work.T_hat
            Kdot_v = dot(wR, rwR_v) + dot(wZ, rwZ_v)
            Udot_v = dot(T_hat, rS_v)
            @test Kdot_v < zero(T) && Udot_v > zero(T)
            @test abs(Kdot_v + Udot_v) <= 64 * eps(T) * Udot_v

            # Must-fail control: dropping the discrete adjoint corresponding to -tau_phiphi/R
            # (i.e. removing -W_V * tphi from the wR weak pairing) breaks First Law conservation
            two_eta = convert(T, 2) * eta
            c_iso = (zb - two_eta / convert(T, 3)) .* trE
            tphi = two_eta .* Ephi .+ c_iso
            hoop_work = sum(m_nv.W_V .* tphi .* wR_q)
            @test abs(hoop_work) > convert(T, 1e-4) * Udot_v
            @test abs((Kdot_v + hoop_work) + Udot_v) > convert(T, 1e-4) * Udot_v

            # Must-fail control: Type A Onsager diffusion velocity-momentum coupling
            m_oa = MetriplecticMHDVelocity(
                mR, mZ, 2;
                dissipation = OnsagerDiffusion(convert(T, 0.05), convert(T, 0.02);
                    coupling = :type_a))
            r_oa = Vector{T}(undef, state_length(m_oa))
            residual!(r_oa, m_oa, u0)
            r_diff = r_oa .- r_id
            rn_d = _vel_fv(r_diff, lay, :n)
            rS_d = _vel_fv(r_diff, lay, :S)
            rwR_d = _vel_fv(r_diff, lay, :wR)
            rwZ_d = _vel_fv(r_diff, lay, :wZ)
            Magnetohydrodynamics._vel_compute_functional_derivs!(
                m_oa, _vel_fv(u0, lay, :n), _vel_fv(u0, lay, :S), wR, wZ, m_oa.work;
                need_B = true)
            Hn_B = m_oa.work.Hn_B_hat
            T_hat_a = m_oa.work.T_hat
            # With coupling: w' * r_w_diff + Hn_B' * r_n_diff + T_hat' * r_S_diff == 0
            w_work = dot(wR, rwR_d) + dot(wZ, rwZ_d)
            n_work = dot(Hn_B, rn_d)
            S_work = dot(T_hat_a, rS_d)
            scale_a = abs(w_work) + abs(n_work) + abs(S_work)
            @test abs(w_work + n_work + S_work) <= 64 * eps(T) * scale_a
            # Dropping the velocity-momentum coupling (setting w_work -> 0) breaks First Law!
            @test abs(w_work) > convert(T, 1e-4) * scale_a
            @test abs(n_work + S_work) > convert(T, 1e-4) * scale_a

            # Must-fail control: coupled DG Jacobian is nonsingular with gauge, singular without gauge
            dt_j = convert(T, 0.02)
            J_full = _vel_dense_dg_jacobian(m_id, u0, u0, dt_j)
            sv_full = svdvals(Float64.(J_full))
            @test last(sv_full) > 1e-10 * first(sv_full)
            # Dropping the gauge row and column leaves exact constant-lambda nullspace
            J_nogauge = J_full[1:(end - 1), 1:(end - 1)]
            sv_nogauge = svdvals(Float64.(J_nogauge))
            @test last(sv_nogauge) < 1e-12 * first(sv_nogauge)
        end
    end

    @testset "ForwardDiff analytic JVP verification (jvp! and dg_jvp! <= 8 * eps(T))" begin
        for T in (Float64, Float32)
            for graded in (false, true)
                mR, mZ = _vel_build_meshes(T, 4, 3; graded = graded)
                dt = convert(T, 0.02)
                models = graded ?
                         [
                    MetriplecticMHDVelocity(mR, mZ, 2),
                    MetriplecticMHDVelocity(
                        mR, mZ, 2;
                        dissipation = CompositeDissipation(
                            NewtonianViscosity(convert(T, 0.015), convert(T, 0.008)),
                            OnsagerDiffusion(convert(T, 0.02), convert(T, 0.01);
                                coupling = :type_a)),
                        wall_bc = :dirichlet)
                ] :
                         [
                    MetriplecticMHDVelocity(mR, mZ, 2),
                    MetriplecticMHDVelocity(
                        mR, mZ, 2;
                        dissipation = NewtonianViscosity(convert(T, 0.02), convert(T, 0.01))),
                    MetriplecticMHDVelocity(
                        mR, mZ, 2;
                        dissipation = OnsagerDiffusion(convert(T, 0.03), convert(T, 0.015);
                            coupling = :type_a)),
                    MetriplecticMHDVelocity(
                        mR, mZ, 2;
                        dissipation = OnsagerDiffusion(convert(T, 0.03), convert(T, 0.015);
                            coupling = :type_b, cross_coupling = :diagonal)),
                    MetriplecticMHDVelocity(
                        mR, mZ, 2;
                        dissipation = CompositeDissipation(
                            NewtonianViscosity(convert(T, 0.015), convert(T, 0.008)),
                            OnsagerDiffusion(convert(T, 0.02), convert(T, 0.01);
                                coupling = :type_a)),
                        wall_bc = :dirichlet),
                    MetriplecticMHDVelocity(
                        _vel_build_meshes(T, 3, 3)..., 4;
                        dissipation = CompositeDissipation(
                            NewtonianViscosity(convert(T, 0.015), convert(T, 0.008)),
                            OnsagerDiffusion(convert(T, 0.02), convert(T, 0.01);
                                coupling = :type_a)))
                ]

                for m in models
                    _vel_check_forwarddiff(m, T, dt)
                end
            end

            # Zero-flow (phi0 = 0) ForwardDiff check and NewtonianViscosity deRZ finite/overflow tangent guards
            mR_zf, mZ_zf = _vel_build_meshes(T, 4, 3)
            dt_zf = convert(T, 0.02)
            m_zf = MetriplecticMHDVelocity(
                mR_zf, mZ_zf, 2;
                dissipation = NewtonianViscosity(convert(T, 0.02), convert(T, 0.01)))
            u_zf = blob_metriplectic_mhd(
                m_zf;
                blobs = ((convert(T, 9.9), convert(T, 0.05), convert(T, 0.2),
                    convert(T, 0.5), convert(T, 3.0)),),
                phi0 = zero(T))
            n_zf = state_length(m_zf)
            v_zf = _vel_rand_vec(T, n_zf, 599)
            jv_zf = Vector{T}(undef, n_zf)
            jvp!(jv_zf, m_zf, u_zf, v_zf)
            f_res_zf(x) = (o = Vector{eltype(x)}(undef, n_zf); residual!(o, m_zf, x); o)
            jv_zf_ad = ForwardDiff.derivative(t -> f_res_zf(u_zf .+ t .* v_zf), zero(T))
            @test norm(jv_zf .- jv_zf_ad) <=
                  8 * eps(T) * max(norm(jv_zf_ad), norm(jv_zf), one(T))
            dgjv_zf = Vector{T}(undef, n_zf)
            Magnetohydrodynamics.dg_jvp!(dgjv_zf, m_zf, u_zf, u_zf, v_zf, dt_zf)
            f_dg_zf(x) = (o = Vector{eltype(x)}(undef, n_zf);
                Magnetohydrodynamics.dg_residual!(o, m_zf, u_zf, x, dt_zf); o)
            dgjv_zf_ad = ForwardDiff.derivative(t -> f_dg_zf(u_zf .+ t .* v_zf), zero(T))
            @test norm(dgjv_zf .- dgjv_zf_ad) <=
                  8 * eps(T) * max(norm(dgjv_zf_ad), norm(dgjv_zf), one(T))

            # Single-component deRZ tangent at zero flow: huge finite adds zero viscous heating,
            # while overflowing deRZ alone (deRR = deZZ = dephi = dTv = 0) propagates NaN
            m_zf_id = MetriplecticMHDVelocity(mR_zf, mZ_zf, 2)
            lay_zf = layout(m_zf)
            u_zf_unif = blob_metriplectic_mhd(m_zf; blobs = (), phi0 = zero(T))
            sz_wZ = size(_vel_fv(u_zf_unif, lay_zf, :wZ))
            pattern_R = T[convert(T, (-1)^i) for i in 1:sz_wZ[1]] * ones(T, 1, sz_wZ[2])

            v_fin = zeros(T, n_zf)
            _vel_fv(v_fin, lay_zf, :wZ) .= (floatmax(T) / convert(T, 1e5)) .* pattern_R
            jv_fin = zeros(T, n_zf)
            jv_fin_id = zeros(T, n_zf)
            jvp!(jv_fin, m_zf, u_zf_unif, v_fin)
            jvp!(jv_fin_id, m_zf_id, u_zf_unif, v_fin)
            @test all(isfinite, _vel_fv(jv_fin, lay_zf, :S))
            @test _vel_fv(jv_fin, lay_zf, :S) == _vel_fv(jv_fin_id, lay_zf, :S)

            v_ovf = zeros(T, n_zf)
            _vel_fv(v_ovf, lay_zf, :wZ) .= (floatmax(T) / convert(T, 500)) .* pattern_R
            jv_ovf = zeros(T, n_zf)
            jvp!(jv_ovf, m_zf, u_zf_unif, v_ovf)
            @test any(isnan, _vel_fv(jv_ovf, lay_zf, :S))
        end
    end

    @testset "Zero-allocation hot paths under --check-bounds=auto" begin
        # Positive control: _vel_alloc detects a real allocation
        @test _vel_alloc(collect, 1:8) > 0

        for T in (Float64, Float32)
            for (nR, nZ) in ((4, 3), (6, 5))
                mR, mZ = _vel_build_meshes(T, nR, nZ)
                diss = CompositeDissipation(
                    NewtonianViscosity(convert(T, 0.01), convert(T, 0.005)),
                    OnsagerDiffusion(convert(T, 0.02), convert(T, 0.01); coupling = :type_a))
                for m in Any[
                    MetriplecticMHDVelocity(mR, mZ, 2),
                    MetriplecticMHDVelocity(mR, mZ, 2; dissipation = diss),
                    MetriplecticMHDVelocity(
                        mR, mZ, 2; dissipation = diss, wall_bc = :dirichlet)
                ]
                    _vel_check_allocs(m, T, nR)
                end
            end
        end
    end

    @testset "Hostile inputs and vector guards" begin
        for T in (Float64, Float32)
            mR, mZ = _vel_build_meshes(T, 4, 3)
            m = MetriplecticMHDVelocity(mR, mZ, 2)
            n_tot = state_length(m)
            u0 = blob_metriplectic_mhd(
                m;
                blobs = ((convert(T, 9.95), zero(T), convert(T, 0.2),
                    convert(T, 0.4), convert(T, 3.0)),),
                phi0 = convert(T, 0.02)
            )
            out = Vector{T}(undef, n_tot)

            # Aliasing, length, offset, and narrowing guards
            @test_throws r"^ArgumentError: residual!: output aliases input u" residual!(u0, m, u0)
            @test_throws r"^ArgumentError: mass_apply!: output aliases input u" mass_apply!(u0, m, u0)
            @test_throws r"^ArgumentError: time_reversal!: output aliases input u" time_reversal!(u0, m, u0)
            @test_throws r"^DimensionMismatch: residual!: u has length" residual!(out, m, zeros(T, n_tot -
                                                                                                   1))
            @test_throws r"^ArgumentError: residual!: u must use 1-based indexing" residual!(
                out, m, _VelOffsetVec(copy(u0)))
            if T === Float32
                @test_throws r"^ArgumentError: residual!: output element type Float32 cannot hold element type Float64" residual!(
                    out, m, Float64.(u0))
            end

            # Hostile non-finite and zero states propagate non-finite without throwing DomainError
            for bad_val in (zero(T), -zero(T), T(Inf), -T(Inf), T(NaN))
                u_bad = copy(u0)
                _vel_fv(u_bad, layout(m), :n) .= bad_val
                residual!(out, m, u_bad)
                @test !all(isfinite, out)
            end
        end
    end
end

@testset "MetriplecticMHDVelocity PCG Poisson operator decomposes in T, BigFloat in Float64" begin
    # Float32 and Float64 decompose in T: the operator equals the default construction, which
    # runs the same code, so the comparison is exact; a Float32 basis decomposed in Float64
    # differs by 2-27 eps(Float32) in the factors.
    for T in (Float64, Float32)
        m = MetriplecticMHDVelocity(
            UniformMesh(6, T(9.5) .. T(10.5)), UniformMesh(5, T(-0.5) .. T(0.5)), 2)
        op = m.pcg_work.poisson_solver
        ref = PoissonSolvers.SplineOperator2DEigen(m.complex.V0)
        @test op.V1 == ref.V1
        @test op.V2 == ref.V2
        @test op.inv_eig == ref.inv_eig
    end
    # BigFloat has no LAPACK eigen, so it decomposes in Float64: one solve agrees with a dense
    # Galerkin solve in BigFloat to a few eps(Float64) (measured 3.9-4.5 eps(Float64) here, at
    # both precisions and all three domain scales; a Float32 eigenbasis gives 2-5 eps(Float32)).
    for prec in (128, 256), s in (3e-8, 1.0, 3e8)

        setprecision(BigFloat, prec) do
            T = BigFloat
            S = T(s)
            m = MetriplecticMHDVelocity(UniformMesh(4, S * T(9.5) .. S * T(10.5)),
                UniformMesh(4, S * T(-0.5) .. S * T(0.5)), 2)
            op = m.pcg_work.poisson_solver
            @test op isa PoissonSolvers.SplineOperator2DEigen{BigFloat}
            q_R, q_Z = SimpleSplines.quadratures(SimpleSplines.TensorProductQuadrature(
                m.complex.V0))
            K0 = kron(Matrix(SimpleSplines.mass_matrix(q_Z)),
                Matrix(SimpleSplines.stiffness_matrix(q_R))) +
                 kron(Matrix(SimpleSplines.stiffness_matrix(q_Z)),
                Matrix(SimpleSplines.mass_matrix(q_R)))
            r = convert.(T, randn(MersenneTwister(31), size(op)...))
            x = similar(r)
            PoissonSolvers.solve!(x, op, r)
            x_ref = reshape(K0 \ vec(r), size(r))
            @test norm(x - x_ref) <= 64 * eps(Float64) * norm(x_ref)
        end
    end
end
