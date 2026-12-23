using Test
using Random
using SimpleSplines
using Magnetohydrodynamics

include("../helpers/allocations.jl")

struct ZeroBasedMatrix{T} <: AbstractMatrix{T}
    data::Matrix{T}
end
Base.size(A::ZeroBasedMatrix) = size(A.data)
Base.axes(A::ZeroBasedMatrix) = (0:(size(A.data, 1) - 1), 0:(size(A.data, 2) - 1))
Base.getindex(A::ZeroBasedMatrix, i::Int, j::Int) = A.data[i + 1, j + 1]
Base.setindex!(A::ZeroBasedMatrix, v, i::Int, j::Int) = (A.data[i + 1, j + 1] = v)

struct ZeroBasedVector{T} <: AbstractVector{T}
    data::Vector{T}
end
Base.size(v::ZeroBasedVector) = size(v.data)
Base.axes(v::ZeroBasedVector) = (0:(length(v.data) - 1),)
Base.getindex(v::ZeroBasedVector, i::Int) = v.data[i + 1]
Base.setindex!(v::ZeroBasedVector, val, i::Int) = (v.data[i + 1] = val)

@noinline function _check_layout_config(
        @nospecialize(dyn), @nospecialize(alg), ::Type{T}
) where {T}
    mfs = isempty(alg) ? MultiFieldSpace(dyn) : MultiFieldSpace(dyn, alg)
    layout = FieldLayout(mfs)

    @test eltype(mfs) === T
    @test eltype(typeof(mfs)) === T
    @test dynamical_fields(mfs) === keys(dyn)
    @test algebraic_fields(mfs) === keys(alg)
    @test dynamical_fields(layout) === keys(dyn)
    @test algebraic_fields(layout) === keys(alg)

    all_pairs = vcat(collect(pairs(dyn)), collect(pairs(alg)))
    expected_total = sum(length(sp) for (_, sp) in all_pairs)
    @test length(mfs) == expected_total
    @test length(layout) == expected_total
    @test keys(mfs) === Tuple(first.(all_pairs))
    @test keys(layout) === Tuple(first.(all_pairs))

    # Round-trip distinct sentinel values through every field_view.
    u = fill(T(-999), length(layout))
    views = Dict{Symbol, Any}()
    expected_offset = 0
    for (k, (name, sp)) in enumerate(all_pairs)
        @test mfs[name] === sp
        v = field_view(u, layout, name)
        @test eltype(v) === T
        @test size(v) == size(sp)
        sentinel = reshape(
            T.(collect((1000 * k + 1):(1000 * k + length(sp)))), size(sp))
        v .= sentinel
        views[name] = (
            v, sentinel, (expected_offset + 1):(expected_offset + length(sp)))
        expected_offset += length(sp)
    end

    # Verify every slice is contiguous, disjoint, uncorrupted, and matches column-major order.
    for (name, (v, sentinel, rng_expected)) in views
        @test v == sentinel
        @test u[rng_expected] == vec(sentinel)
    end
    all_names = first.(all_pairs)
    for i in eachindex(all_names), j in (i + 1):length(all_names)

        @test !Base.mightalias(views[all_names[i]][1], views[all_names[j]][1])
    end

    # Type uniformity across heterogeneous shapes and zero-allocation check.
    v_first = views[all_names[1]][1]
    for name in all_names
        @test typeof(views[name][1]) === typeof(v_first)
    end

    # Zero-allocation behind concrete function barrier (skipped where a run forces --check-bounds=yes).
    @test min_allocated(collect, u) > 0
    if Base.JLOptions().check_bounds != 1
        for name in all_names
            @test min_allocated(field_view, u, layout, name) == 0
        end
    end

    # SubArray vector input to field_view aliases its slice cleanly.
    u_padded = fill(T(-777), length(layout) + 4)
    u_sub = view(u_padded, 3:(length(layout) + 2))
    u_sub .= u
    v_sub = field_view(u_sub, layout, all_names[1])
    @test eltype(v_sub) === T
    @test v_sub == views[all_names[1]][2]
    v_sub[1, 1] = T(123.5)
    @test u_padded[3] == T(123.5)

    # Guard checks on field_view.
    @test_throws r"^DimensionMismatch: field_view:" field_view(
        zeros(T, length(layout) - 1), layout, all_names[1])
    @test_throws r"^DimensionMismatch: field_view:" field_view(
        zeros(T, length(layout) + 1), layout, all_names[1])
    @test_throws r"^ArgumentError: field_view:" field_view(
        ZeroBasedVector(zeros(T, length(layout))), layout, all_names[1])
    @test_throws KeyError(:nonexistent) field_view(u, layout, :nonexistent)
    @test_throws KeyError(:nonexistent) mfs[:nonexistent]
    return nothing
end

@testset "FieldSpace construction, accessors, lift, and weights" begin
    rng = MersenneTwister(101)

    for T in (Float64, Float32)
        # Sweep degrees 1:4, uniform & graded meshes, all 4 BCs, non-square grids and domains.
        bcs = (Periodic(), Dirichlet(), Free(), Neumann())
        for p in 1:4
            bc_x = bcs[p]
            bc_y = bcs[mod1(p + 1, 4)]
            mx = UniformMesh(6 + p, zero(T) .. T(1.3))
            my = GradedMesh(8 + p, T(0.25) .. T(2.1))
            B = BSplineBasis(mx, p, bc_x) ⊗ BSplineBasis(my, mod1(p + 1, 4), bc_y)

            fs = FieldSpace(B)
            @test eltype(fs) === T
            @test eltype(typeof(fs)) === T
            @test ndims(fs) == 2
            @test ndims(typeof(fs)) == 2
            @test size(fs) == size(B)
            @test size(fs, 1) == size(B, 1)
            @test size(fs, 2) == size(B, 2)
            @test size(fs, 3) == 1
            @test_throws BoundsError size(fs, 0)
            @test nbasis(fs) == nbasis(B)
            @test length(fs) == length(B)
            @test basis(fs) === B
            @test fs.lift === nothing

            q_ref = TensorProductQuadrature(B)
            @test mass_matrix(mass_operator(fs)) == mass_matrix(mass_operator(q_ref))

            qx, qy = quadratures(q_ref)
            @test fs.X0 == basis_values(qx, 0)
            @test fs.X1 == basis_values(qx, 1)
            @test fs.Y0 == basis_values(qy, 0)
            @test fs.Y1 == basis_values(qy, 1)
            @test fs.X0T == transpose(fs.X0)
            @test fs.X1T == transpose(fs.X1)
            @test fs.Y0T == transpose(fs.Y0)
            @test fs.Y1T == transpose(fs.Y1)
            @test fs.W_unweighted isa Matrix{T}
            @test fs.W_weighted isa Matrix{T}
            @test fs.W_weighted == fs.W_unweighted
            @test fs.W_weighted !== fs.W_unweighted
        end

        # Custom nq (scalar and tuple) and dmax.
        bx = BSplineBasis(UniformMesh(7, T(1.0) .. T(2.5)), 2, Free())
        by = BSplineBasis(GradedMesh(9, T(-0.5) .. T(1.4)), 3, Periodic())
        B = bx ⊗ by

        fs_nq_scalar = FieldSpace(B; nq = 4, dmax = 2)
        @test size(fs_nq_scalar.W_unweighted) == (7 * 4, 9 * 4)
        @test size(basis_values(quadratures(fs_nq_scalar.quadrature)[1], 2)) ==
              (nbasis(bx), 7 * 4)

        fs_nq_tuple = FieldSpace(B; nq = (3, 5), dmax = (2, 3))
        @test size(fs_nq_tuple.W_unweighted) == (7 * 3, 9 * 5)
        @test size(basis_values(quadratures(fs_nq_tuple.quadrature)[1], 2)) ==
              (nbasis(bx), 7 * 3)
        @test size(basis_values(quadratures(fs_nq_tuple.quadrature)[2], 3)) ==
              (nbasis(by), 9 * 5)
        @test eltype(fs_nq_tuple) === T

        # Lower-bound dmax = 1 (scalar and tuple) and nq = 1 (valid on degree-1 Dirichlet basis).
        fs_dmax_1 = FieldSpace(B; nq = (3, 5), dmax = 1)
        @test eltype(fs_dmax_1) === T
        @test size(fs_dmax_1.W_unweighted) == (7 * 3, 9 * 5)
        @test size(basis_values(quadratures(fs_dmax_1.quadrature)[1], 1)) ==
              (nbasis(bx), 7 * 3)
        @test_throws ArgumentError basis_values(quadratures(fs_dmax_1.quadrature)[1], 2)
        @test_throws ArgumentError basis_values(quadratures(fs_dmax_1.quadrature)[2], 2)

        fs_dmax_12 = FieldSpace(B; nq = (3, 5), dmax = (1, 2))
        @test eltype(fs_dmax_12) === T
        @test size(fs_dmax_12.W_unweighted) == (7 * 3, 9 * 5)
        @test size(basis_values(quadratures(fs_dmax_12.quadrature)[1], 1)) ==
              (nbasis(bx), 7 * 3)
        @test_throws ArgumentError basis_values(quadratures(fs_dmax_12.quadrature)[1], 2)
        @test size(basis_values(quadratures(fs_dmax_12.quadrature)[2], 2)) ==
              (nbasis(by), 9 * 5)

        B_p1 = BSplineBasis(UniformMesh(6, zero(T) .. one(T)), 1, Dirichlet()) ⊗
               BSplineBasis(UniformMesh(7, zero(T) .. T(1.5)), 1, Dirichlet())
        fs_nq1_scalar = FieldSpace(B_p1; nq = 1, dmax = 1)
        @test eltype(fs_nq1_scalar) === T
        @test size(fs_nq1_scalar.W_unweighted) == (6, 7)

        fs_nq1_tuple = FieldSpace(B_p1; nq = (1, 2), dmax = (1, 2))
        @test eltype(fs_nq1_tuple) === T
        @test size(fs_nq1_tuple.W_unweighted) == (6, 7 * 2)

        # Non-Int integer types (Int32, BigInt) are accepted for nq and dmax.
        fs_int32 = FieldSpace(B; nq = (Int32(3), BigInt(4)), dmax = Int32(2))
        @test size(fs_int32.W_unweighted) == (7 * 3, 9 * 4)

        # Lift storage in precision T and defensive copy (mutating caller input does not affect fs.lift).
        lift_in = randn(rng, Float64, size(B)...)
        lift_copy = copy(lift_in)
        fs_lift = FieldSpace(B; lift = lift_in)
        @test fs_lift.lift isa Matrix{T}
        @test fs_lift.lift == T.(lift_copy)
        lift_in .= 999.0
        @test fs_lift.lift == T.(lift_copy)

        # SubArray and Transpose lift matrices are accepted.
        lift_pad = randn(rng, T, size(B, 1) + 2, size(B, 2) + 2)
        lift_sub = view(lift_pad, 2:(size(B, 1) + 1), 2:(size(B, 2) + 1))
        fs_lift_sub = FieldSpace(B; lift = lift_sub)
        @test fs_lift_sub.lift == Matrix(lift_sub)
        lift_tr_src = randn(rng, T, size(B, 2), size(B, 1))
        fs_lift_tr = FieldSpace(B; lift = transpose(lift_tr_src))
        @test fs_lift_tr.lift == Matrix(transpose(lift_tr_src))

        # Geometric weight: 1/R via w(x, y), w((x, y)), and Matrix{T} / Matrix{Float64}.
        w_2arg(x, y) = inv(x) + T(0.1) * y^2
        w_1arg(pt) = inv(pt[1]) + T(0.1) * pt[2]^2
        fs_w2 = FieldSpace(B; weight = w_2arg)
        fs_w1 = FieldSpace(B; weight = w_1arg)
        qx, qy = quadratures(fs_w2.quadrature)
        xs = quadrature_nodes(qx)
        ys = quadrature_nodes(qy)
        W_user = [T(inv(x) + T(0.1) * y^2) for x in xs, y in ys]
        fs_wmat = FieldSpace(B; weight = W_user)

        @test fs_w2.W_weighted isa Matrix{T}
        @test fs_w1.W_weighted isa Matrix{T}
        @test fs_wmat.W_weighted isa Matrix{T}
        @test fs_w2.W_weighted ≈ fs_w1.W_weighted rtol = 8 * eps(T)
        @test fs_w2.W_weighted ≈ fs_wmat.W_weighted rtol = 8 * eps(T)
        @test fs_w2.W_unweighted == fs_wmat.W_unweighted
        @test !(fs_w2.W_weighted ≈ fs_w2.W_unweighted)

        # Pure 1/R weight integral check: ∫∫ (1/R) dR dZ = log(2.5 / 1.0) * 1.9.
        fs_invR = FieldSpace(B; weight = (r, z) -> inv(r))
        expected_int = T(log(2.5 / 1.0) * (1.4 - (-0.5)))
        @test sum(fs_invR.W_weighted) ≈ expected_int rtol = 1e-4

        # Weight matrix in wider precision narrows cleanly to T and copies caller storage.
        W_f64 = Float64.(W_user)
        W_f64_snap = copy(W_f64)
        fs_wf64 = FieldSpace(B; weight = W_f64)
        W_f64 .= -1.0
        @test fs_wf64.W_weighted isa Matrix{T}
        @test fs_wf64.W_weighted ≈ T.(fs_wf64.W_unweighted .* W_f64_snap) rtol = 8 * eps(T)

        # SubArray and Transpose weight matrices.
        qx_n, qy_n = size(fs_w2.W_unweighted)
        W_pad = ones(T, qx_n + 2, qy_n + 2)
        W_pad[2:(qx_n + 1), 2:(qy_n + 1)] .= W_user
        fs_w_sub = FieldSpace(B; weight = view(W_pad, 2:(qx_n + 1), 2:(qy_n + 1)))
        @test fs_w_sub.W_weighted ≈ fs_wmat.W_weighted rtol = 8 * eps(T)
        fs_w_tr = FieldSpace(B; weight = transpose(Matrix(transpose(W_user))))
        @test fs_w_tr.W_weighted ≈ fs_wmat.W_weighted rtol = 8 * eps(T)

        # Rejected inputs validate all FieldSpace constructor guards.
        @test_throws r"^ArgumentError: FieldSpace: dmax" FieldSpace(B; dmax = 0)
        @test_throws r"^ArgumentError: FieldSpace: dmax" FieldSpace(B; dmax = -2)
        @test_throws r"^ArgumentError: FieldSpace: dmax" FieldSpace(B; dmax = (1, 0))
        @test_throws r"^ArgumentError: FieldSpace: dmax" FieldSpace(B; dmax = true)
        @test_throws r"^ArgumentError: FieldSpace: dmax" FieldSpace(B; dmax = (2, false))
        @test_throws r"^ArgumentError: FieldSpace: dmax" FieldSpace(B; dmax = 2.0)
        @test_throws r"^ArgumentError: FieldSpace: dmax" FieldSpace(B; dmax = 2.5)
        @test_throws r"^ArgumentError: FieldSpace: dmax" FieldSpace(B; dmax = "2")
        @test_throws r"^ArgumentError: FieldSpace: dmax" FieldSpace(B; dmax = (2, 1.5))
        @test_throws r"^ArgumentError: FieldSpace: dmax" FieldSpace(
            B; dmax = BigInt(10)^30)
        @test_throws r"^DimensionMismatch: FieldSpace: dmax" FieldSpace(B; dmax = (2,))
        @test_throws r"^ArgumentError: FieldSpace: nq" FieldSpace(B; nq = 0)
        @test_throws r"^ArgumentError: FieldSpace: nq" FieldSpace(B; nq = -1)
        @test_throws r"^ArgumentError: FieldSpace: nq" FieldSpace(B; nq = (3, 0))
        @test_throws r"^ArgumentError: FieldSpace: nq" FieldSpace(B; nq = true)
        @test_throws r"^ArgumentError: FieldSpace: nq" FieldSpace(B; nq = (true, 2))
        @test_throws r"^ArgumentError: FieldSpace: nq" FieldSpace(B; nq = 2.0)
        @test_throws r"^ArgumentError: FieldSpace: nq" FieldSpace(B; nq = 2.5)
        @test_throws r"^ArgumentError: FieldSpace: nq" FieldSpace(B; nq = "2")
        @test_throws r"^ArgumentError: FieldSpace: nq" FieldSpace(B; nq = (2.0, 3))
        @test_throws r"^ArgumentError: FieldSpace: nq" FieldSpace(B; nq = [2, 2])
        @test_throws r"^ArgumentError: FieldSpace: nq" FieldSpace(
            B; nq = BigInt(10)^30)
        @test_throws r"^ArgumentError: FieldSpace: nq" FieldSpace(
            B; nq = (2, BigInt(10)^30))
        @test_throws r"^DimensionMismatch: FieldSpace: nq" FieldSpace(B; nq = (3,))

        bad_lift = zeros(T, size(B, 1) + 1, size(B, 2))
        @test_throws r"^DimensionMismatch: FieldSpace: lift" FieldSpace(B; lift = bad_lift)
        bad_lift2 = zeros(T, size(B, 1), size(B, 2) - 1)
        @test_throws r"^DimensionMismatch: FieldSpace: lift" FieldSpace(B; lift = bad_lift2)
        @test_throws r"^ArgumentError: FieldSpace: lift" FieldSpace(B; lift = 1.0)
        @test_throws r"^ArgumentError: FieldSpace: lift" FieldSpace(
            B; lift = ZeroBasedMatrix(zeros(T, size(B)...)))
        @test_throws r"^ArgumentError: FieldSpace: lift matrix must have Real eltype" FieldSpace(
            B; lift = fill("a", size(B)...))
        @test_throws r"^ArgumentError: FieldSpace: lift matrix must have Real eltype" FieldSpace(
            B; lift = fill(1 + 1im, size(B)...))
        @test_throws r"^ArgumentError: FieldSpace: lift matrix must have Real eltype" FieldSpace(
            B; lift = ones(ComplexF64, size(B)...))

        bad_w1 = ones(T, qx_n + 1, qy_n)
        bad_w2 = ones(T, qx_n, qy_n - 1)
        @test_throws r"^DimensionMismatch: FieldSpace: weight" FieldSpace(B; weight = bad_w1)
        @test_throws r"^DimensionMismatch: FieldSpace: weight" FieldSpace(B; weight = bad_w2)
        @test_throws r"^ArgumentError: FieldSpace: weight" FieldSpace(B; weight = 42)
        @test_throws r"^ArgumentError: FieldSpace: weight" FieldSpace(
            B; weight = ZeroBasedMatrix(ones(T, qx_n, qy_n)))
        @test_throws r"^ArgumentError: FieldSpace: weight matrix must have Real eltype" FieldSpace(
            B; weight = fill("a", qx_n, qy_n))
        @test_throws r"^ArgumentError: FieldSpace: weight matrix must have Real eltype" FieldSpace(
            B; weight = ones(ComplexF64, qx_n, qy_n))
        @test_throws r"^ArgumentError: FieldSpace: weight callable" FieldSpace(
            B; weight = x -> inv(x))
        @test_throws r"^ArgumentError: FieldSpace: weight callable" FieldSpace(
            B; weight = x -> 2x)
        @test_throws r"^ArgumentError: FieldSpace: weight callable must return a Real value" FieldSpace(
            B; weight = (x, y) -> "bad")
        @test_throws r"^ArgumentError: FieldSpace: weight callable must return a Real value" FieldSpace(
            B; weight = (x, y) -> 1 + 0im)
        @test_throws r"^ArgumentError: FieldSpace: weight callable must return a Real value" FieldSpace(
            B; weight = pt -> pt)
    end
end

@testset "MultiFieldSpace and FieldLayout heterogeneous layouts, views, and guards" begin
    for T in (Float64, Float32)
        # Homogeneous-type FieldSpaces with distinct grid sizes/degrees for 1..5-field layouts.
        fs1 = FieldSpace(
            BSplineBasis(UniformMesh(5, zero(T) .. T(1.0)), 1, Periodic()) ⊗
            BSplineBasis(UniformMesh(6, zero(T) .. T(1.5)), 2, Periodic()))
        fs2 = FieldSpace(
            BSplineBasis(UniformMesh(6, zero(T) .. T(1.2)), 2, Periodic()) ⊗
            BSplineBasis(UniformMesh(5, zero(T) .. T(1.3)), 3, Periodic()))
        fs3 = FieldSpace(
            BSplineBasis(UniformMesh(7, T(0.1) .. T(1.4)), 3, Periodic()) ⊗
            BSplineBasis(UniformMesh(5, zero(T) .. T(2.0)), 1, Periodic()))
        fs4 = FieldSpace(
            BSplineBasis(UniformMesh(5, zero(T) .. T(1.1)), 4, Periodic()) ⊗
            BSplineBasis(UniformMesh(7, zero(T) .. T(0.9)), 2, Periodic()))
        fs5 = FieldSpace(
            BSplineBasis(UniformMesh(6, T(1.0) .. T(2.2)), 2, Periodic()) ⊗
            BSplineBasis(UniformMesh(8, zero(T) .. T(1.7)), 3, Periodic()))

        # Dedicated heterogeneous-BC / heterogeneous-mesh FieldSpaces (Periodic, Free, Dirichlet, Neumann).
        fs_het_dir_free = FieldSpace(
            BSplineBasis(UniformMesh(8, zero(T) .. T(1.2)), 2, Dirichlet()) ⊗
            BSplineBasis(GradedMesh(6, zero(T) .. T(1.3)), 3, Free()))
        fs_het_neu_dir = FieldSpace(
            BSplineBasis(GradedMesh(5, T(0.1) .. T(1.4)), 3, Neumann()) ⊗
            BSplineBasis(UniformMesh(9, zero(T) .. T(2.0)), 1, Dirichlet()))

        configs = Any[
            ("1-field (1 dyn, 0 alg)", (f1 = fs1,), NamedTuple()),
            ("2-field (2 dyn, 0 alg)", (f1 = fs1, f2 = fs2), NamedTuple()),
            ("3-field (2 dyn, 1 alg)", (f1 = fs1, f2 = fs2), (g1 = fs3,)),
            ("4-field (2 dyn, 2 alg)", (f1 = fs1, f2 = fs2), (g1 = fs3, g2 = fs4)),
            ("4-field (3 dyn, 1 alg)", (f1 = fs1, f2 = fs2, f3 = fs3), (g1 = fs4,)),
            (
                "5-field (4 dyn, 1 alg)",
                (f1 = fs1, f2 = fs2, f3 = fs3, f4 = fs4),
                (g1 = fs5,)
            ),
            (
                "3-field heterogeneous BCs/meshes (2 dyn, 1 alg)",
                (f1 = fs1, f2 = fs_het_dir_free),
                (g1 = fs_het_neu_dir,)
            )
        ]

        for (_, dyn, alg) in configs
            _check_layout_config(dyn, alg, T)
        end

        # MultiFieldSpace constructor guards.
        @test_throws r"^ArgumentError: MultiFieldSpace: dynamical fields must be non-empty" MultiFieldSpace(
            NamedTuple())
        @test_throws r"^ArgumentError: MultiFieldSpace: duplicate field name :b" MultiFieldSpace(
            (a = fs1, b = fs2), (b = fs3,))
        @test_throws r"^ArgumentError: MultiFieldSpace: dynamical field :a must be a FieldSpace" MultiFieldSpace(
            (a = 123,))
        @test_throws r"^ArgumentError: MultiFieldSpace: algebraic field :g must be a FieldSpace" MultiFieldSpace(
            (a = fs1,), (g = "bad",))

        other_T = T === Float64 ? Float32 : Float64
        fs_other = FieldSpace(
            BSplineBasis(UniformMesh(6, zero(other_T) .. one(other_T)), 2, Periodic()) ⊗
            BSplineBasis(UniformMesh(6, zero(other_T) .. one(other_T)), 2, Periodic()))
        @test_throws r"^ArgumentError: MultiFieldSpace: dynamical field :b has eltype" MultiFieldSpace(
            (a = fs1, b = fs_other))
        @test_throws r"^ArgumentError: MultiFieldSpace: algebraic field :g has eltype" MultiFieldSpace(
            (a = fs1,), (g = fs_other,))
    end
end

mutable struct _MinAllocProbe
    calls::Int
    target_call::Int
    mode::Symbol
    last_kw_n::Int
    sink::Base.RefValue{Vector{Float64}}
end

function _make_min_alloc_probe(mode::Symbol, target_call::Int = 0)
    return _MinAllocProbe(0, target_call, mode, 0, Ref(Float64[]))
end

function (p::_MinAllocProbe)(; n::Int = 0, alloc::Bool = false)
    p.calls += 1
    p.last_kw_n = n
    should_alloc = if p.mode === :always_alloc
        true
    elseif p.mode === :never_alloc
        alloc
    elseif p.mode === :alloc_except_at
        p.calls != p.target_call
    elseif p.mode === :alloc_only_at
        p.calls == p.target_call
    else
        false
    end
    if should_alloc
        p.sink[] = Vector{Float64}(undef, 64)
    end
    return p.calls
end

@testset "min_allocated" begin
    # Positive controls: detects allocations on both Base and stateful probe callables.
    @test min_allocated(collect, 1:8) > 0
    p_pos = _make_min_alloc_probe(:always_alloc)
    @test min_allocated(p_pos) > 0
    @test p_pos.calls == 6

    # Rejects n <= 0 before invoking the warm-up call.
    for bad_n in (0, -1, typemin(Int))
        p_bad = _make_min_alloc_probe(:never_alloc)
        @test_throws Regex("^ArgumentError: min_allocated requires n >= 1, got $bad_n\$") min_allocated(
            bad_n, p_bad)
        @test p_bad.calls == 0
    end

    # Warm-up exclusion in both directions:
    # (1) allocation on warm-up call 1 only is excluded from the minimum.
    p_warm_only = _make_min_alloc_probe(:alloc_only_at, 1)
    @test min_allocated(p_warm_only) == 0
    @test p_warm_only.calls == 6
    # (2) 0-byte warm-up call 1 cannot mask allocations on measured calls 2..6.
    p_meas_all = _make_min_alloc_probe(:alloc_except_at, 1)
    @test min_allocated(p_meas_all) > 0
    @test p_meas_all.calls == 6

    # Single allocation spike on first, middle, or final measured call is filtered out.
    for spike_call in (2, 4, 6)
        p_spike = _make_min_alloc_probe(:alloc_only_at, spike_call)
        @test min_allocated(p_spike) == 0
        @test p_spike.calls == 6
    end

    # Final measured reading (call n + 1) is included, and call n + 2 is not reached.
    p_def_last = _make_min_alloc_probe(:alloc_except_at, 6)
    @test min_allocated(p_def_last) == 0
    @test p_def_last.calls == 6
    p_def_past = _make_min_alloc_probe(:alloc_except_at, 7)
    @test min_allocated(p_def_past) > 0
    @test p_def_past.calls == 6

    p_n3_last = _make_min_alloc_probe(:alloc_except_at, 4)
    @test min_allocated(3, p_n3_last) == 0
    @test p_n3_last.calls == 4
    p_n3_past = _make_min_alloc_probe(:alloc_except_at, 5)
    @test min_allocated(3, p_n3_past) > 0
    @test p_n3_past.calls == 4

    # Explicit n = 1 runs one warm-up call plus one measured call.
    p_n1_warm = _make_min_alloc_probe(:alloc_only_at, 1)
    @test min_allocated(1, p_n1_warm) == 0
    @test p_n1_warm.calls == 2
    p_n1_meas = _make_min_alloc_probe(:alloc_only_at, 2)
    @test min_allocated(1, p_n1_meas) > 0
    @test p_n1_meas.calls == 2

    # Keyword forwarding, including a callee keyword named `n` and an allocating kwarg.
    p_kw_def = _make_min_alloc_probe(:never_alloc)
    @test min_allocated(p_kw_def; n = 17) == 0
    @test p_kw_def.calls == 6
    @test p_kw_def.last_kw_n == 17

    p_kw_pos = _make_min_alloc_probe(:never_alloc)
    @test min_allocated(3, p_kw_pos; n = 42) == 0
    @test p_kw_pos.calls == 4
    @test p_kw_pos.last_kw_n == 42

    p_kw_alloc = _make_min_alloc_probe(:never_alloc)
    @test min_allocated(p_kw_alloc; n = 9, alloc = true) > 0
    @test p_kw_alloc.calls == 6
    @test p_kw_alloc.last_kw_n == 9
end
