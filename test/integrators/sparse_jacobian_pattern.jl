using GeometricSolvers
using LinearAlgebra
using Magnetohydrodynamics
using SimpleSplines
using SparseArrays
using Test

const MHD = Magnetohydrodynamics

const _MISS = r"^ArgumentError: sparse Jacobian: column \d+ has a nonzero entry outside jacobian_prototype"

function _rmhd_model()
    L = 2π
    B = BSplineBasis(UniformMesh(3, 0.0 .. L), 2, Periodic()) ⊗
        BSplineBasis(UniformMesh(3, 0.0 .. L), 2, Periodic())
    return ReducedMHD(FieldSpace(B); de = 0.2, formulation = :reduced)
end

# The prototype without its entry (i, k): the largest entry of column k in the dense Jacobian J.
function _drop_largest(proto::SparseMatrixCSC, J::AbstractMatrix, k::Int)
    rows = rowvals(proto)[nzrange(proto, k)]
    i = rows[argmax(abs.(J[rows, k]))]
    @test !iszero(J[i, k])
    keep = [(r, c) for c in axes(proto, 2)
            for r in rowvals(proto)[nzrange(proto, c)]
            if (r, c) != (i, k)]
    return sparse(first.(keep), last.(keep), ones(length(keep)), size(proto)...)
end

# A sparse fill with the full prototype reproduces the dense Jacobian; with one true entry of
# column k removed from the prototype it throws instead of dropping that entry.
function _check_fill(sparse_jac!, dense_jac!, proto, x, p; k::Int = 3)
    N = size(proto, 1)
    J = zeros(N, N)
    dense_jac!(J, x, p)
    Js = copy(proto)
    sparse_jac!(Js, x, p)
    @test isapprox(Matrix(Js), J; rtol = 8 * eps())
    @test_throws _MISS sparse_jac!(_drop_largest(proto, J, k), x, p)
    return nothing
end

@testset "An off-pattern entry counts above n eps times the column maximum" begin
    # Column of length n = 4 with pattern rows 1 and 3; row 4 is outside the pattern. The rounding
    # residue of a structurally zero entry is below n eps max|col| and passes; an entry of twice
    # the bound throws.
    n = 4
    bound = n * eps() * 3.0
    row_covered = [1, 0, 1, 0]
    for (v4, throws) in ((0.05 * eps() * 3.0, false), (2 * bound, true), (0.0, false))
        col = [3.0, 0.0, -1.5, v4]
        if throws
            @test_throws _MISS MHD._check_uncovered_rows(col, row_covered, 1, 7)
        else
            @test MHD._check_uncovered_rows(col, row_covered, 1, 7) === nothing
        end
    end
end

@testset "Sparse fills reject a Jacobian entry outside the prototype" begin
    m = _rmhd_model()
    u0 = orszag_tang(m)
    dt = 0.04
    n = length(u0)

    c_mid = init_integrator(
        m, ImplicitMidpoint(), u0, dt; linsolve = UMFPACKFactorization())
    copyto!(c_mid.params.u_prev, u0)
    _check_fill(MHD._midpoint_sparse_jac!, MHD._midpoint_dense_jac!,
        MHD._build_sparse_jacobian_prototype(m, 1), copy(u0), c_mid.params)

    c_gl = init_integrator(m, GaussLegendreRK(2), u0, dt; linsolve = UMFPACKFactorization())
    copyto!(c_gl.params.u_prev, u0)
    _check_fill(MHD._gauss_rk_sparse_jac!, MHD._gauss_rk_dense_jac!,
        MHD._build_sparse_jacobian_prototype(m, 2), repeat(u0, 2), c_gl.params; k = n + 3)

    c_dg = init_integrator(m, DiscreteGradient(), u0, dt; linsolve = UMFPACKFactorization())
    copyto!(c_dg.params.u_prev, u0)
    _check_fill(MHD._dg_sparse_jac!, MHD._dg_dense_jac!,
        MHD._build_dg_sparse_jacobian_prototype(m), u0 .+ 1e-3 .* sin.(1:n), c_dg.params)

    mR = UniformMesh(3, 9.5 .. 10.5)
    mZ = UniformMesh(3, -0.5 .. 0.5)
    mt = MetriplecticMHDPotential(mR, mZ, 2; dissipation = JorekViscosity(0.05))
    v0 = blob_metriplectic_mhd(mt; phi0 = 0.04)
    c_st = init_integrator(mt, MetriplecticStrangSplitting(), v0, dt;
        linsolve = UMFPACKFactorization())
    p_st = c_st.params.diss_params
    copyto!(p_st.u_prev, v0)
    p_st.dt = dt / 2
    _check_fill(MHD._strang_sub_sparse_jac!, MHD._strang_sub_dense_jac!,
        MHD._build_strang_sparse_prototype(mt, MHD._mt_diss_dg_jvp!), copy(v0), p_st)
end

# The DG and the midpoint pattern coincide on ReducedMHD; on this MetriplecticMHDVelocity mesh
# the midpoint pattern is a strict superset, so only there does the DG case tell the builders
# apart.
@testset "Each UMFPACK method gets its own sparse prototype" begin
    m = _rmhd_model()
    u0 = orszag_tang(m)
    c_mid = init_integrator(
        m, ImplicitMidpoint(), u0, 0.04; linsolve = UMFPACKFactorization())
    @test c_mid.solver.prob.jacobian_prototype == MHD._build_sparse_jacobian_prototype(m, 1)
    c_gl = init_integrator(
        m, GaussLegendreRK(2), u0, 0.04; linsolve = UMFPACKFactorization())
    @test c_gl.solver.prob.jacobian_prototype == MHD._build_sparse_jacobian_prototype(m, 2)

    mv = MetriplecticMHDVelocity(UniformMesh(3, 9.5 .. 10.5), UniformMesh(3, -0.5 .. 0.5), 2)
    P_dg = MHD._build_dg_sparse_jacobian_prototype(mv)
    @test nnz(P_dg) < nnz(MHD._build_sparse_jacobian_prototype(mv, 1))
    c_dg = init_integrator(mv, DiscreteGradient(), ones(state_length(mv)), 0.04;
        linsolve = UMFPACKFactorization())
    @test c_dg.solver.prob.jacobian_prototype == P_dg
end

# A fill at an x that is a buffer of the step parameters runs the operations of a fill at a copy
# of x on the same values, so the two agree to the few ulp of a change of compilation context:
# the bound is 8 eps. A fill whose first column overwrites x linearises the later columns at
# another state. The must-fail case is a fill at x scaled by 1 + sqrt(eps), which the same bound
# must tell apart. ToroidalMHDPotential has its own DG hooks, ReducedMHD the default ones.
@testset "Jacobian fills at an x that aliases a step buffer" begin
    m = _rmhd_model()
    mt = ToroidalMHDPotential(UniformMesh(3, 9.5 .. 10.5), UniformMesh(3, -0.5 .. 0.5), 2)
    ut = blob_toroidal_mhd(mt; blobs = ((9.85, 0.05, 0.18, 0.5, 2.0),), phi0 = 0.03)
    cases = (
        ("IM", m, orszag_tang(m), ImplicitMidpoint(),
            MHD._midpoint_dense_jac!, MHD._midpoint_sparse_jac!),
        ("DG", m, orszag_tang(m), DiscreteGradient(),
            MHD._dg_dense_jac!, MHD._dg_sparse_jac!),
        ("DG toroidal", mt, ut, DiscreteGradient(),
            MHD._dg_dense_jac!, MHD._dg_sparse_jac!))
    rtol = 8 * eps()
    @testset "$label" for (label, model, u, method, dense!, sparse!) in cases
        c = init_integrator(model, method, u, 0.04; linsolve = UMFPACKFactorization())
        p = c.params
        copyto!(p.u_prev, 0.9 .* u)
        n = length(u)
        proto = c.solver.prob.jacobian_prototype
        J_ref = dense!(zeros(n, n), copy(u), p)
        Js_ref = sparse!(copy(proto), copy(u), p)
        @test isapprox(Matrix(Js_ref), J_ref; rtol)
        @test !isapprox(dense!(zeros(n, n), (1 + sqrt(eps())) .* u, p), J_ref; rtol)
        for name in (:u_mid, :diff, :res_buf, :e_k, :col_buf)
            buf = getfield(p, name)
            isempty(buf) && continue
            copyto!(buf, u)
            @test isapprox(dense!(zeros(n, n), buf, p), J_ref; rtol)
            copyto!(buf, u)
            @test isapprox(Matrix(sparse!(copy(proto), buf, p)), J_ref; rtol)
        end
    end
end

# alpha = c max(0, T - Tc) vanishes at the probe states of the pattern builders, whose
# temperature is far below Tc, and is active on the physical state.
struct _ThresholdAlpha
    c::Float64
    Tc::Float64
end
(f::_ThresholdAlpha)(z) = f.c * max(zero(z.T), z.T - f.Tc)

@testset "UMFPACK step with a coefficient that vanishes at the probe states" begin
    mR = UniformMesh(3, 9.5 .. 10.5)
    mZ = UniformMesh(3, -0.5 .. 0.5)
    m = MetriplecticMHDPotential(mR, mZ, 2;
        dissipation = StateDependentClosure(alpha = _ThresholdAlpha(1e-6, 0.5)))
    u0 = blob_metriplectic_mhd(m;
        blobs = ((9.85, 0.08, 0.19, 0.6, 3.0), (10.18, -0.11, 0.16, 0.35, 1.5)), phi0 = 0.02)
    for method in (ImplicitMidpoint(), DiscreteGradient(), MetriplecticStrangSplitting())
        u = copy(u0)
        c_umf = init_integrator(m, method, u, 0.04; linsolve = UMFPACKFactorization())
        @test_throws _MISS step!(u, c_umf)
        u_lu = copy(u0)
        c_lu = init_integrator(m, method, u_lu, 0.04; linsolve = LUFactorization())
        @test step!(u_lu, c_lu).code == GeometricSolvers.SUCCESS
        @test u_lu != u0
    end
end

@testset "Distance-2 column coloring reduces JVP evaluations and matches dense Jacobians" begin
    mR = UniformMesh(6, 9.5 .. 10.5)
    mZ = UniformMesh(6, -0.5 .. 0.5)
    mt = MetriplecticMHDPotential(mR, mZ, 2; dissipation = JorekViscosity(0.05))
    v0 = blob_metriplectic_mhd(mt; phi0 = 0.04)
    n = length(v0)

    c_mid = init_integrator(
        mt, ImplicitMidpoint(), v0, 0.04; linsolve = UMFPACKFactorization())
    coloring = c_mid.params.jac_coloring
    @test coloring.ncols == n
    @test length(coloring.color_cols) < n

    # Every color has pairwise disjoint pattern row sets and covers 1:n exactly once.
    proto = c_mid.solver.prob.jacobian_prototype
    seen_cols = Int[]
    for cols in coloring.color_cols
        seen_rows = Set{Int}()
        for k in cols
            push!(seen_cols, k)
            for r in rowvals(proto)[nzrange(proto, k)]
                @test !(r in seen_rows)
                push!(seen_rows, r)
            end
        end
    end
    @test sort(seen_cols) == collect(1:n)

    # Colored sparse Jacobian matches dense Jacobian to round-off on IM, DG, GL2, and Strang.
    copyto!(c_mid.params.u_prev, v0)
    J_dense = zeros(n, n)
    MHD._midpoint_dense_jac!(J_dense, copy(v0), c_mid.params)
    J_sparse = copy(proto)
    MHD._midpoint_sparse_jac!(J_sparse, copy(v0), c_mid.params)
    @test isapprox(Matrix(J_sparse), J_dense; rtol = 8 * eps())

    c_dg = init_integrator(
        mt, DiscreteGradient(), v0, 0.04; linsolve = UMFPACKFactorization())
    @test length(c_dg.params.jac_coloring.color_cols) < n
    copyto!(c_dg.params.u_prev, v0)
    J_dg_dense = zeros(n, n)
    MHD._dg_dense_jac!(J_dg_dense, copy(v0), c_dg.params)
    J_dg_sparse = copy(c_dg.solver.prob.jacobian_prototype)
    MHD._dg_sparse_jac!(J_dg_sparse, copy(v0), c_dg.params)
    @test isapprox(Matrix(J_dg_sparse), J_dg_dense; rtol = 8 * eps())

    c_gl2 = init_integrator(
        mt, GaussLegendreRK(2), v0, 0.04; linsolve = UMFPACKFactorization())
    @test length(c_gl2.params.jac_coloring.color_cols) < n
    copyto!(c_gl2.params.u_prev, v0)
    U2 = repeat(v0, 2)
    J_gl_dense = zeros(2n, 2n)
    MHD._gauss_rk_dense_jac!(J_gl_dense, U2, c_gl2.params)
    J_gl_sparse = copy(c_gl2.solver.prob.jacobian_prototype)
    MHD._gauss_rk_sparse_jac!(J_gl_sparse, U2, c_gl2.params)
    @test isapprox(Matrix(J_gl_sparse), J_gl_dense; rtol = 8 * eps())

    c_st = init_integrator(
        mt, MetriplecticStrangSplitting(; viscous_substep = false), v0, 0.04;
        linsolve = UMFPACKFactorization())
    @test length(c_st.params.rev_params.jac_coloring.color_cols) < n
    @test length(c_st.params.diss_params.jac_coloring.color_cols) < n
    copyto!(c_st.params.rev_params.u_prev, v0)
    J_rev_dense = zeros(n, n)
    MHD._strang_sub_dense_jac!(J_rev_dense, copy(v0), c_st.params.rev_params)
    J_rev_sparse = copy(c_st.solver.prob.jacobian_prototype)
    MHD._strang_sub_sparse_jac!(J_rev_sparse, copy(v0), c_st.params.rev_params)
    @test isapprox(Matrix(J_rev_sparse), J_rev_dense; rtol = 8 * eps())
    copyto!(c_st.params.diss_params.u_prev, v0)
    J_diss_dense = zeros(n, n)
    MHD._strang_sub_dense_jac!(J_diss_dense, copy(v0), c_st.params.diss_params)
    J_diss_sparse = copy(c_st.params.diss_solver.prob.jacobian_prototype)
    MHD._strang_sub_sparse_jac!(J_diss_sparse, copy(v0), c_st.params.diss_params)
    @test isapprox(Matrix(J_diss_sparse), J_diss_dense; rtol = 8 * eps())

    # Warm colored sparse Jacobian fill allocates 0 bytes on the cached pattern
    # (skipped where a run forces --check-bounds=yes).
    if Base.JLOptions().code_coverage == 0 && Base.JLOptions().check_bounds != 1
        x_in = copy(v0)
        fill_alloc(f::F, J, x, p) where {F} = (f(J, x, p); @allocated f(J, x, p))
        @test fill_alloc(MHD._midpoint_sparse_jac!, J_sparse, x_in, c_mid.params) == 0
        @test fill_alloc(MHD._dg_sparse_jac!, J_dg_sparse, x_in, c_dg.params) == 0
        @test fill_alloc(MHD._gauss_rk_sparse_jac!, J_gl_sparse, U2, c_gl2.params) == 0
        @test fill_alloc(
            MHD._strang_sub_sparse_jac!, J_rev_sparse, x_in, c_st.params.rev_params) == 0
        @test fill_alloc(
            MHD._strang_sub_sparse_jac!, J_diss_sparse, x_in, c_st.params.diss_params) == 0
    end
end
