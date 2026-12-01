using Test
using LinearAlgebra
using Random
using ForwardDiff
using SimpleSplines
using Magnetohydrodynamics

struct ZeroBasedMatrix{T} <: AbstractMatrix{T}
    data::Matrix{T}
end
Base.size(A::ZeroBasedMatrix) = size(A.data)
Base.axes(A::ZeroBasedMatrix) = (0:(size(A.data, 1) - 1), 0:(size(A.data, 2) - 1))
Base.getindex(A::ZeroBasedMatrix, i::Int, j::Int) = A.data[i + 1, j + 1]
Base.setindex!(A::ZeroBasedMatrix, v, i::Int, j::Int) = (A.data[i + 1, j + 1] = v)

function _eval_scale(fs::FieldSpace{T}, W::AbstractMatrix{T}, a, b, c) where {T}
    eval3(u) = (fs.X0T * u * fs.Y0, fs.X1T * u * fs.Y0, fs.X0T * u * fs.Y1)
    a0, ax, ay = eval3(a)
    b0, bx, by = eval3(b)
    c0, cx, cy = eval3(c)
    s1 = sum(abs, W .* a0 .* (bx .* cy .- by .* cx))
    s2 = sum(abs, W .* b0 .* (cx .* ay .- cy .* ax))
    s3 = sum(abs, W .* c0 .* (ax .* by .- ay .* bx))
    return (s1 + s2 + s3) / T(3)
end

_alloc_collect(a) = (collect(a); @allocated collect(a))
function _alloc_bracket!(out::O, br::B, a::A, b::C) where {O, B, A, C}
    bracket!(out, br, a, b)
    return @allocated bracket!(out, br, a, b)
end
function _alloc_bracket_jvp!(
        out::O, br::B, a::A, b::C, δa::DA, δb::DB) where {O, B, A, C, DA, DB}
    bracket_jvp!(out, br, a, b, δa, δb)
    return @allocated bracket_jvp!(out, br, a, b, δa, δb)
end

@testset "CyclicBracket total antisymmetry and RawBracket must-fail control" begin
    rng = MersenneTwister(202)

    for T in (Float64, Float32)
        # Sweep degrees 1:4, mixed degrees, uniform & graded meshes, all 4 BCs, non-square grids/domains.
        cases = [
            (1, 1, UniformMesh(7, zero(T) .. T(1.1)),
                UniformMesh(9, zero(T) .. T(1.7)), Periodic(), Periodic(), nothing),
            (2, 3, UniformMesh(6, zero(T) .. T(1.3)),
                GradedMesh(8, T(0.1) .. T(1.9)), Dirichlet(), Free(), nothing),
            (3, 2, GradedMesh(7, T(0.2) .. T(1.5)),
                UniformMesh(9, zero(T) .. T(1.6)), Free(), Neumann(), nothing),
            (4, 3, UniformMesh(6, zero(T) .. T(1.4)),
                GradedMesh(7, zero(T) .. T(1.2)), Neumann(), Periodic(), nothing),
            (3, 4, GradedMesh(6, T(0.3) .. T(1.8)),
                GradedMesh(8, T(0.1) .. T(1.4)), Free(), Free(), nothing),
            (3, 3, UniformMesh(6, zero(T) .. T(1.3)),
                UniformMesh(7, zero(T) .. T(1.7)), Periodic(), Periodic(), 2),
            (3, 3, UniformMesh(6, zero(T) .. T(1.3)),
                UniformMesh(7, zero(T) .. T(1.7)), Dirichlet(), Dirichlet(), 2)
        ]

        for (px, py, mx, my, bcx, bcy, nq_opt) in cases
            B = BSplineBasis(mx, px, bcx) ⊗ BSplineBasis(my, py, bcy)
            fs = nq_opt === nothing ? FieldSpace(B) : FieldSpace(B; nq = nq_opt)
            br = CyclicBracket(fs)
            raw = RawBracket(fs)

            @test eltype(br) === T
            @test eltype(typeof(br)) === T
            @test eltype(raw) === T
            @test size(br) == size(B)
            @test length(br) == length(B)

            a = randn(rng, T, size(B)...)
            b = randn(rng, T, size(B)...)
            c = randn(rng, T, size(B)...)

            # Antisymmetry of bracket!(out, br, a, b) in (a, b) and return-value identity.
            out_ab = zeros(T, size(B)...)
            out_ba = zeros(T, size(B)...)
            @test bracket!(out_ab, br, a, b) === out_ab
            @test bracket!(out_ba, br, b, a) === out_ba
            @test eltype(out_ab) === T
            @test norm(out_ab .+ out_ba) <= 16 * eps(T) * max(norm(out_ab), one(T))
            @test isapprox(
                bracket!(out_ba, br, b, a), -bracket!(out_ab, br, a, b);
                rtol = 16 * eps(T))

            # RawBracket is also antisymmetric in (a, b) (its last two arguments).
            raw_ab = zeros(T, size(B)...)
            raw_ba = zeros(T, size(B)...)
            @test bracket!(raw_ab, raw, a, b) === raw_ab
            @test bracket!(raw_ba, raw, b, a) === raw_ba
            @test norm(raw_ab .+ raw_ba) <= 16 * eps(T) * max(norm(raw_ab), one(T))

            # Total antisymmetry of CyclicBracket trilinear_form.
            t_abc = trilinear_form(br, a, b, c)
            t_bac = trilinear_form(br, b, a, c)
            t_cab = trilinear_form(br, c, a, b)
            t_aab = trilinear_form(br, a, a, b)
            @test typeof(t_abc) === T
            @test typeof(t_aab) === T

            S_abc = _eval_scale(fs, fs.W_unweighted, a, b, c)
            S_aab = _eval_scale(fs, fs.W_unweighted, a, a, b)
            tol_abc = 16 * eps(T) * S_abc
            tol_aab = 16 * eps(T) * S_aab

            @test abs(t_abc + t_bac) <= tol_abc
            @test abs(t_abc - t_cab) <= tol_abc
            @test abs(t_aab) <= tol_aab

            # Self-bracket bracket!(out, br, a, a) == 0 (also validates aliasing a === b is permitted).
            out_aa = fill(T(7), size(B)...)
            @test bracket!(out_aa, br, a, a) === out_aa
            @test norm(out_aa) <= 16 * eps(T) * norm(out_ab)

            # Must-fail control: RawBracket violates total antisymmetry on Free/Neumann or under-integrated Periodic/Dirichlet.
            must_fail = (bcx isa Free) || (bcx isa Neumann) || (bcy isa Free) ||
                        (bcy isa Neumann) || (nq_opt == 2)
            if must_fail
                factor = T === Float64 ? T(1e10) : T(1e4)
                max_ratio_aab = zero(T)
                max_ratio_sum = zero(T)
                for _ in 1:8
                    aa = randn(rng, T, size(B)...) .+ T(0.5)
                    bb = randn(rng, T, size(B)...) .- T(0.3)
                    cc = randn(rng, T, size(B)...) .+ T(0.7)
                    Sn_aab = norm(aa) * norm(bracket(br, aa, bb))
                    Sn_abc = norm(aa) * norm(bracket(br, bb, cc))
                    # CyclicBracket holds on every draw.
                    @test abs(trilinear_form(br, aa, aa, bb)) <= 16 * eps(T) * Sn_aab
                    @test abs(trilinear_form(br, aa, bb, cc) +
                              trilinear_form(br, bb, aa, cc)) <=
                          16 * eps(T) * Sn_abc
                    r_aab = abs(trilinear_form(raw, aa, aa, bb))
                    r_sum = abs(trilinear_form(raw, aa, bb, cc) +
                                trilinear_form(raw, bb, aa, cc))
                    max_ratio_aab = max(max_ratio_aab, r_aab / (16 * eps(T) * Sn_aab))
                    max_ratio_sum = max(max_ratio_sum, r_sum / (16 * eps(T) * Sn_abc))
                end
                @test max_ratio_aab > factor
                @test max_ratio_sum > factor
                @test abs(trilinear_form(raw, a, a, b)) > T(1e-4) * (norm(a) * norm(out_ab))
                @test abs(trilinear_form(raw, a, b, c) + trilinear_form(raw, b, a, c)) >
                      T(1e-4) * (norm(a) * norm(bracket(br, b, c)))
            end
        end

        # Weighted vs unweighted CyclicBracket and RawBracket: verify which quadrature matrix is used.
        B_w = BSplineBasis(UniformMesh(7, T(1.0) .. T(2.5)), 3, Free()) ⊗
              BSplineBasis(GradedMesh(8, T(-0.5) .. T(1.5)), 2, Neumann())
        fs_unw = FieldSpace(B_w)
        fs_w = FieldSpace(B_w; weight = (r, z) -> inv(r))
        br_unw = CyclicBracket(fs_w; weighted = false)
        br_w = CyclicBracket(fs_w; weighted = true)
        raw_unw = RawBracket(fs_w; weighted = false)
        raw_w = RawBracket(fs_w; weighted = true)
        a = randn(rng, T, size(B_w)...)
        b = randn(rng, T, size(B_w)...)
        c = randn(rng, T, size(B_w)...)

        R_unw = bracket(br_unw, a, b)
        R_w = bracket(br_w, a, b)
        @test eltype(R_w) === T
        @test R_unw == bracket(CyclicBracket(fs_unw), a, b)
        @test R_unw == bracket(CyclicBracket(fs_w), a, b)
        @test norm(R_w .- R_unw) > T(0.1) * norm(R_unw)

        Raw_unw = bracket(raw_unw, a, b)
        Raw_w = bracket(raw_w, a, b)
        @test eltype(Raw_w) === T
        @test Raw_unw == bracket(RawBracket(fs_unw), a, b)
        @test Raw_unw == bracket(RawBracket(fs_w), a, b)
        @test norm(Raw_w .- Raw_unw) > T(0.1) * norm(Raw_unw)

        # Direct weighted quadrature reference for both RawBracket and CyclicBracket.
        a0 = fs_w.X0T * a * fs_w.Y0
        ax = fs_w.X1T * a * fs_w.Y0
        ay = fs_w.X0T * a * fs_w.Y1
        b0 = fs_w.X0T * b * fs_w.Y0
        bx = fs_w.X1T * b * fs_w.Y0
        by = fs_w.X0T * b * fs_w.Y1
        Raw_w_ref = fs_w.X0 * ((fs_w.W_weighted .* (ax .* by .- ay .* bx)) * fs_w.Y0T)
        @test Raw_w ≈ Raw_w_ref rtol = 16 * eps(T)
        c0 = fs_w.X0T * c * fs_w.Y0
        cx = fs_w.X1T * c * fs_w.Y0
        cy = fs_w.X0T * c * fs_w.Y1
        tril_w_ref = (sum(fs_w.W_weighted .* c0 .* (ax .* by .- ay .* bx)) +
                      sum(fs_w.W_weighted .* a0 .* (bx .* cy .- by .* cx)) +
                      sum(fs_w.W_weighted .* b0 .* (cx .* ay .- cy .* ax))) / T(3)
        @test trilinear_form(br_w, c, a, b) ≈ tril_w_ref rtol = 32 * eps(T)

        # Constant non-unit weight scales weighted = true by c_w while weighted = false is unchanged.
        c_w = T(3.5)
        fs_const = FieldSpace(B_w; weight = (r, z) -> c_w)
        @test bracket(CyclicBracket(fs_const; weighted = false), a, b) == R_unw
        @test bracket(CyclicBracket(fs_const; weighted = true), a, b) ≈ c_w .* R_unw rtol = 16 *
                                                                                            eps(T)
        @test bracket(RawBracket(fs_const; weighted = false), a, b) == Raw_unw
        @test bracket(RawBracket(fs_const; weighted = true), a, b) ≈ c_w .* Raw_unw rtol = 16 *
                                                                                           eps(T)

        S_w_abc = _eval_scale(fs_w, fs_w.W_weighted, a, b, c)
        S_w_aab = _eval_scale(fs_w, fs_w.W_weighted, a, a, b)
        @test abs(trilinear_form(br_w, a, b, c) + trilinear_form(br_w, b, a, c)) <=
              16 * eps(T) * S_w_abc
        @test abs(trilinear_form(br_w, a, a, b)) <= 16 * eps(T) * S_w_aab
        @test abs(trilinear_form(raw_w, a, a, b)) > T(1e-4) * S_w_aab
    end
end

@testset "Analytic bracket sign, value, and spatial convergence" begin
    for T in (Float64, Float32)
        Lx = T(1.7)
        Ly = T(2.3)
        kx = T(2π) / Lx
        ky = T(2π) / Ly
        a_fn(x, y) = sin(kx * x) * cos(ky * y)
        b_fn(x, y) = cos(kx * x) * sin(2 * ky * y)
        # Exact Poisson bracket ∂_x a ∂_y b - ∂_y a ∂_x b:
        # ∂_x a = kx cos(kx x) cos(ky y),   ∂_y a = -ky sin(kx x) sin(ky y)
        # ∂_x b = -kx sin(kx x) sin(2 ky y), ∂_y b = 2 ky cos(kx x) cos(2 ky y)
        exact_pb(x, y) = (kx * cos(kx * x) * cos(ky * y)) *
                         (2 * ky * cos(kx * x) * cos(2 * ky * y)) -
                         (-ky * sin(kx * x) * sin(ky * y)) *
                         (-kx * sin(kx * x) * sin(2 * ky * y))

        for p in 1:3
            ns = T === Float64 ? (8, 16, 32) : (8, 16)
            errs_cyc = Float64[]
            errs_raw = Float64[]
            for n in ns
                nx = n
                ny = n + 2
                B = BSplineBasis(UniformMesh(nx, zero(T) .. Lx), p, Periodic()) ⊗
                    BSplineBasis(UniformMesh(ny, zero(T) .. Ly), p, Periodic())
                fs = FieldSpace(B)
                q = fs.quadrature
                a_hat = l2_projection(q, pt -> a_fn(pt[1], pt[2]))
                b_hat = l2_projection(q, pt -> b_fn(pt[1], pt[2]))

                # Exact load vector of {a, b}: ∫∫ Φ_ij (∂_x a ∂_y b - ∂_y a ∂_x b) dx dy.
                qx, qy = quadratures(q)
                xs, ys = quadrature_nodes(qx), quadrature_nodes(qy)
                F_exact = [T(exact_pb(x, y)) for x in xs, y in ys]
                load_exact = fs.X0 * ((fs.W_unweighted .* F_exact) * fs.Y0T)

                br_cyc = CyclicBracket(fs)
                br_raw = RawBracket(fs)
                R_cyc = bracket(br_cyc, a_hat, b_hat)
                R_raw = bracket(br_raw, a_hat, b_hat)
                @test eltype(R_cyc) === T
                @test eltype(R_raw) === T

                # Sign check: R must agree in sign with load_exact, not -load_exact.
                @test norm(R_cyc .- load_exact) < T(0.5) * norm(load_exact)
                @test norm(R_cyc .+ load_exact) > T(1.5) * norm(load_exact)
                @test norm(R_raw .- load_exact) < T(0.5) * norm(load_exact)
                @test norm(R_raw .+ load_exact) > T(1.5) * norm(load_exact)

                # Compare spline L2-projected bracket function against exact_pb at quadrature points.
                u_cyc = mass_operator(fs) \ R_cyc
                u_raw = mass_operator(fs) \ R_raw
                vals_cyc = fs.X0T * u_cyc * fs.Y0
                vals_raw = fs.X0T * u_raw * fs.Y0
                err_cyc = sqrt(sum(fs.W_unweighted .* (vals_cyc .- F_exact) .^ 2)) /
                          sqrt(sum(fs.W_unweighted .* F_exact .^ 2))
                err_raw = sqrt(sum(fs.W_unweighted .* (vals_raw .- F_exact) .^ 2)) /
                          sqrt(sum(fs.W_unweighted .* F_exact .^ 2))
                push!(errs_cyc, Float64(err_cyc))
                push!(errs_raw, Float64(err_raw))
            end
            # Convergence rate >= p - 0.25 (derivatives reduce spline order by 1).
            rate_cyc = log2(errs_cyc[end - 1] / errs_cyc[end])
            rate_raw = log2(errs_raw[end - 1] / errs_raw[end])
            @test rate_cyc >= p - 0.25
            @test rate_raw >= p - 0.25
        end
    end
end

@testset "Analytic JVP matches ForwardDiff and supports Dual / mixed types" begin
    rng = MersenneTwister(303)

    for T in (Float64, Float32)
        B = BSplineBasis(UniformMesh(7, T(1.0) .. T(2.4)), 3, Free()) ⊗
            BSplineBasis(GradedMesh(9, T(-0.3) .. T(1.6)), 2, Neumann())
        fs = FieldSpace(B; weight = (r, z) -> inv(r))

        a = randn(rng, T, size(B)...)
        b = randn(rng, T, size(B)...)
        δa = randn(rng, T, size(B)...)
        δb = randn(rng, T, size(B)...)

        for weighted in (false, true)
            for br in (CyclicBracket(fs; weighted = weighted), RawBracket(fs; weighted = weighted))
                # ForwardDiff directional derivative along (δa, δb).
                fd_both = ForwardDiff.derivative(
                    ε -> vec(bracket(br, a .+ ε .* δa, b .+ ε .* δb)), zero(T))
                fd_a = ForwardDiff.derivative(
                    ε -> vec(bracket(br, a .+ ε .* δa, b)), zero(T))
                fd_b = ForwardDiff.derivative(
                    ε -> vec(bracket(br, a, b .+ ε .* δb)), zero(T))

                out = fill(T(NaN), size(B)...)
                @test bracket_jvp!(out, br, a, b, δa, δb) === out
                out_oop = bracket_jvp(br, a, b, δa, δb)
                @test eltype(out) === T
                @test eltype(out_oop) === T
                @test out ≈ out_oop rtol = 8 * eps(T)

                # Operator-norm-like scale: ||R(δa, b)|| + ||R(a, δb)|| and ||fd_both||.
                op_scale = norm(bracket(br, δa, b)) + norm(bracket(br, a, δb))
                @test norm(vec(out) .- fd_both) <= 8 * eps(T) * op_scale
                @test norm(vec(out) .- fd_both) <= 16 * eps(T) * norm(fd_both)

                # Individual perturbations verify both R(δa, b) and R(a, δb) independently.
                out_a = bracket_jvp(br, a, b, δa, zeros(T, size(B)...))
                out_b = bracket_jvp(br, a, b, zeros(T, size(B)...), δb)
                @test norm(vec(out_a) .- fd_a) <= 8 * eps(T) * norm(fd_a)
                @test norm(vec(out_b) .- fd_b) <= 8 * eps(T) * norm(fd_b)

                # Input aliasing (a === b, δa === δb, a === δa) is permitted.
                out_same = zeros(T, size(B)...)
                @test bracket_jvp!(out_same, br, a, a, δa, δa) === out_same
                fd_same = ForwardDiff.derivative(
                    ε -> vec(bracket(br, a .+ ε .* δa, a .+ ε .* δa)), zero(T))
                @test norm(vec(out_same) .- fd_same) <= 16 * eps(T) * op_scale

                # Dual differentiation through trilinear_form.
                c = randn(rng, T, size(B)...)
                d_tril = ForwardDiff.derivative(
                    ε -> trilinear_form(br, c, a .+ ε .* δa, b .+ ε .* δb), zero(T))
                @test abs(d_tril - sum(c .* out)) <= 16 * eps(T) * norm(c) * op_scale
            end
        end

        # Promoted element types (Float32 bracket with Float64 inputs).
        if T === Float32
            br32 = CyclicBracket(fs)
            a64 = Float64.(a)
            b64 = Float64.(b)
            δa64 = Float64.(δa)
            δb64 = Float64.(δb)
            R64 = bracket(br32, a64, b64)
            J64 = bracket_jvp(br32, a64, b64, δa64, δb64)
            t64 = trilinear_form(br32, a64, a64, b64)
            @test eltype(R64) === Float64
            @test eltype(J64) === Float64
            @test typeof(t64) === Float64
            out64 = zeros(Float64, size(B)...)
            bracket!(out64, br32, a64, b64)
            @test out64 ≈ R64 rtol = 8 * eps(Float64)
        end
    end
end

@testset "Zero-allocation hot paths on Matrix and field_view buffers" begin
    rng = MersenneTwister(404)

    for T in (Float64, Float32)
        B = BSplineBasis(UniformMesh(8, zero(T) .. T(1.3)), 3, Periodic()) ⊗
            BSplineBasis(UniformMesh(10, zero(T) .. T(1.7)), 3, Periodic())
        fs = FieldSpace(B)
        mfs = MultiFieldSpace((a = fs, b = fs, da = fs, db = fs), (out = fs,))
        layout = FieldLayout(mfs)
        u = randn(rng, T, length(layout))

        a_mat = randn(rng, T, size(B)...)
        b_mat = randn(rng, T, size(B)...)
        δa_mat = randn(rng, T, size(B)...)
        δb_mat = randn(rng, T, size(B)...)
        out_mat = zeros(T, size(B)...)

        a_v = field_view(u, layout, :a)
        b_v = field_view(u, layout, :b)
        δa_v = field_view(u, layout, :da)
        δb_v = field_view(u, layout, :db)
        out_v = field_view(u, layout, :out)

        @test _alloc_collect(a_mat) > 0
        if Base.JLOptions().check_bounds != 1
            for br in (CyclicBracket(fs), RawBracket(fs))
                @test _alloc_bracket!(out_mat, br, a_mat, b_mat) == 0
                @test _alloc_bracket!(out_v, br, a_v, b_v) == 0
                @test _alloc_bracket_jvp!(out_mat, br, a_mat, b_mat, δa_mat, δb_mat) == 0
                @test _alloc_bracket_jvp!(out_v, br, a_v, b_v, δa_v, δb_v) == 0
            end
        end
    end
end

@testset "Guarded edges, aliasing, hostile inputs, and non-finite propagation" begin
    rng = MersenneTwister(505)

    for T in (Float64, Float32)
        B = BSplineBasis(UniformMesh(6, zero(T) .. T(1.2)), 2, Free()) ⊗
            BSplineBasis(UniformMesh(7, zero(T) .. T(1.5)), 2, Dirichlet())
        fs = FieldSpace(B)
        sz = size(B)
        n = length(B)

        a = randn(rng, T, sz...)
        b = randn(rng, T, sz...)
        δa = randn(rng, T, sz...)
        δb = randn(rng, T, sz...)
        out_init = fill(T(42.5), sz...)

        for br in (CyclicBracket(fs), RawBracket(fs))
            # Aliasing guards: identical buffers and overlapping reshaped views.
            @test_throws r"^ArgumentError: bracket!: output aliases" bracket!(a, br, a, b)
            @test_throws r"^ArgumentError: bracket!: output aliases" bracket!(b, br, a, b)
            @test_throws r"^ArgumentError: bracket_jvp!: output aliases" bracket_jvp!(
                a, br, a, b, δa, δb)
            @test_throws r"^ArgumentError: bracket_jvp!: output aliases" bracket_jvp!(
                b, br, a, b, δa, δb)
            @test_throws r"^ArgumentError: bracket_jvp!: output aliases" bracket_jvp!(
                δa, br, a, b, δa, δb)
            @test_throws r"^ArgumentError: bracket_jvp!: output aliases" bracket_jvp!(
                δb, br, a, b, δa, δb)

            # Overlapping views on a flat vector.
            flat = randn(rng, T, 2n)
            v_a = reshape(view(flat, 1:n), sz)
            v_ov = reshape(view(flat, (n ÷ 2):(n ÷ 2 + n - 1)), sz)
            snap_flat = copy(flat)
            @test_throws r"^ArgumentError: bracket!: output aliases" bracket!(
                v_ov, br, v_a, b)
            @test flat == snap_flat
            @test_throws r"^ArgumentError: bracket_jvp!: output aliases" bracket_jvp!(
                v_ov, br, a, b, v_a, δb)
            @test flat == snap_flat

            # Reshaped matrix aliasing a view of the same flat vector.
            mat_same = reshape(flat[1:n], sz)
            v_same_base = reshape(view(vec(mat_same), 1:n), sz)
            @test_throws r"^ArgumentError: bracket!: output aliases" bracket!(
                v_same_base, br, mat_same, b)

            # Disjoint StepRange SubArrays succeed while overlapping StepRange SubArrays throw.
            M_str = randn(rng, T, 2 * sz[1] + 2, 2 * sz[2] + 2)
            a_st = view(M_str, 1:2:(2 * sz[1]), 1:2:(2 * sz[2]))
            b_st = view(M_str, 2:2:(2 * sz[1]), 1:2:(2 * sz[2]))
            out_st = view(M_str, 1:2:(2 * sz[1]), 2:2:(2 * sz[2]))
            @test bracket!(out_st, br, a_st, b_st) === out_st
            @test out_st ≈ bracket(br, Matrix(a_st), Matrix(b_st)) rtol = 16 * eps(T)
            @test bracket_jvp!(out_st, br, a_st, b_st, a_st, b_st) === out_st
            @test out_st ≈ bracket_jvp(
                br, Matrix(a_st), Matrix(b_st), Matrix(a_st), Matrix(b_st)) rtol = 16 *
                                                                                   eps(T)

            # Negative-step disjoint StepRange views and Slice + StepRange disjoint views.
            M_sl = randn(rng, T, sz[1], 2 * sz[2])
            a_sl = view(M_sl, :, 1:2:(2 * sz[2]))
            out_sl = view(M_sl, :, 2:2:(2 * sz[2]))
            @test bracket!(out_sl, br, a_sl, b) === out_sl
            @test out_sl ≈ bracket(br, Matrix(a_sl), b) rtol = 16 * eps(T)
            a_neg = view(M_str, (2 * sz[1]):-2:2, 1:2:(2 * sz[2]))
            out_neg = view(M_str, (2 * sz[1] - 1):-2:1, 1:2:(2 * sz[2]))
            @test bracket!(out_neg, br, a_neg, b) === out_neg
            @test out_neg ≈ bracket(br, Matrix(a_neg), b) rtol = 16 * eps(T)

            # Overlapping StepRange SubArrays are rejected without modifying M_str.
            out_st_ov = view(M_str, 3:2:(2 * sz[1] + 1), 1:2:(2 * sz[2]))
            snap_M = copy(M_str)
            @test_throws r"^ArgumentError: bracket!: output aliases" bracket!(
                out_st_ov, br, a_st, b_st)
            @test M_str == snap_M

            # 2D slices of a 3D array mixing Integer and OrdinalRange parent indices.
            M3 = randn(rng, T, sz[1], sz[2], 2 * sz[2] + 2)
            v3_s1 = view(M3, :, :, 1)
            v3_s1_dup = view(M3, 1:sz[1], 1:sz[2], 1)
            v3_s3 = view(M3, :, :, 3)
            v3_ir_ov = view(M3, :, 1, 1:2:(2 * sz[2]))
            v3_ir_disj = view(M3, :, 1, 2:2:(2 * sz[2]))

            snap_M3 = copy(M3)
            @test_throws r"^ArgumentError: bracket!: output aliases" bracket!(
                v3_s1, br, v3_ir_ov, b)
            @test M3 == snap_M3
            @test_throws r"^ArgumentError: bracket!: output aliases" bracket!(
                v3_ir_ov, br, v3_s1, b)
            @test M3 == snap_M3
            @test_throws r"^ArgumentError: bracket_jvp!: output aliases" bracket_jvp!(
                v3_s1, br, a, v3_ir_ov, δa, δb)
            @test M3 == snap_M3
            @test_throws r"^ArgumentError: bracket_jvp!: output aliases" bracket_jvp!(
                v3_ir_ov, br, v3_s1, b, δa, δb)
            @test M3 == snap_M3
            @test_throws r"^ArgumentError: bracket!: output aliases" bracket!(
                v3_s1, br, v3_s1_dup, b)
            @test M3 == snap_M3

            @test bracket!(v3_s3, br, v3_ir_disj, b) === v3_s3
            @test v3_s3 ≈ bracket(br, Matrix(v3_ir_disj), b) rtol = 16 * eps(T)
            @test bracket!(v3_ir_disj, br, v3_s3, b) === v3_ir_disj
            @test v3_ir_disj ≈ bracket(br, Matrix(v3_s3), b) rtol = 16 * eps(T)
            @test bracket_jvp!(v3_s3, br, a, v3_ir_disj, δa, δb) === v3_s3
            @test v3_s3 ≈ bracket_jvp(br, a, Matrix(v3_ir_disj), δa, δb) rtol = 16 * eps(T)
            @test bracket_jvp!(v3_ir_disj, br, v3_s3, b, δa, δb) === v3_ir_disj
            @test v3_ir_disj ≈ bracket_jvp(br, Matrix(v3_s3), b, δa, δb) rtol = 16 * eps(T)
            @test bracket!(v3_s3, br, v3_s1, b) === v3_s3
            @test v3_s3 ≈ bracket(br, Matrix(v3_s1), b) rtol = 16 * eps(T)

            # Non-1-based arrays rejected without modifying out.
            out = copy(out_init)
            zb = ZeroBasedMatrix(copy(a))
            @test_throws r"^ArgumentError: bracket!: out must use 1-based indexing" bracket!(
                zb, br, a, b)
            @test_throws r"^ArgumentError: bracket!: a must use 1-based indexing" bracket!(
                out, br, zb, b)
            @test out == out_init
            @test_throws r"^ArgumentError: bracket!: b must use 1-based indexing" bracket!(
                out, br, a, zb)
            @test out == out_init
            @test_throws r"^ArgumentError: bracket_jvp!: out must use 1-based indexing" bracket_jvp!(
                zb, br, a, b, δa, δb)
            @test_throws r"^ArgumentError: bracket_jvp!: a must use 1-based indexing" bracket_jvp!(
                out, br, zb, b, δa, δb)
            @test out == out_init
            @test_throws r"^ArgumentError: bracket_jvp!: b must use 1-based indexing" bracket_jvp!(
                out, br, a, zb, δa, δb)
            @test_throws r"^ArgumentError: bracket_jvp!: δa must use 1-based indexing" bracket_jvp!(
                out, br, a, b, zb, δb)
            @test_throws r"^ArgumentError: bracket_jvp!: δb must use 1-based indexing" bracket_jvp!(
                out, br, a, b, δa, zb)
            @test out == out_init
            @test_throws r"^ArgumentError: bracket: a must use 1-based indexing" bracket(
                br, zb, b)
            @test_throws r"^ArgumentError: bracket_jvp: δa must use 1-based indexing" bracket_jvp(
                br, a, b, zb, δb)
            @test_throws r"^ArgumentError: trilinear_form: c must use 1-based indexing" trilinear_form(
                br, zb, a, b)

            # Mismatched shapes throw DimensionMismatch before modifying out.
            bad_sz = zeros(T, sz[1] + 1, sz[2])
            @test_throws r"^DimensionMismatch: bracket!: out has size" bracket!(
                bad_sz, br, a, b)
            @test_throws r"^DimensionMismatch: bracket!: a has size" bracket!(
                out, br, bad_sz, b)
            @test out == out_init
            @test_throws r"^DimensionMismatch: bracket!: b has size" bracket!(
                out, br, a, bad_sz)
            @test out == out_init
            @test_throws r"^DimensionMismatch: bracket_jvp!: out has size" bracket_jvp!(
                bad_sz, br, a, b, δa, δb)
            @test_throws r"^DimensionMismatch: bracket_jvp!: a has size" bracket_jvp!(
                out, br, bad_sz, b, δa, δb)
            @test_throws r"^DimensionMismatch: bracket_jvp!: b has size" bracket_jvp!(
                out, br, a, bad_sz, δa, δb)
            @test_throws r"^DimensionMismatch: bracket_jvp!: δa has size" bracket_jvp!(
                out, br, a, b, bad_sz, δb)
            @test_throws r"^DimensionMismatch: bracket_jvp!: δb has size" bracket_jvp!(
                out, br, a, b, δa, bad_sz)
            @test out == out_init
            @test_throws r"^DimensionMismatch: bracket: a has size" bracket(br, bad_sz, b)
            @test_throws r"^DimensionMismatch: bracket_jvp: δa has size" bracket_jvp(
                br, a, b, bad_sz, δb)
            @test_throws r"^DimensionMismatch: trilinear_form: c has size" trilinear_form(
                br, bad_sz, a, b)

            # Narrowing output buffer guard (Float32 output for Float64 bracket).
            if T === Float64
                out32 = zeros(Float32, sz...)
                @test_throws r"^ArgumentError: bracket!: output element type Float32 cannot hold" bracket!(
                    out32, br, a, b)
                @test_throws r"^ArgumentError: bracket_jvp!: output element type Float32 cannot hold" bracket_jvp!(
                    out32, br, a, b, δa, δb)
            end

            # Hostile finite scales: bilinear scaling R(s*a, b) ≈ s * R(a, b) across scales.
            ref_R = bracket(br, a, b)
            for k in (-8, -4, 0, 4, 8)
                s = T(10.0)^k
                scaled = bracket(br, s .* a, b)
                @test eltype(scaled) === T
                @test all(isfinite, scaled)
                @test scaled ≈ s .* ref_R rtol = 32 * eps(T)
            end
            for val in (zero(T), -zero(T), nextfloat(zero(T)), floatmin(T), eps(T), one(T))
                z = fill(val, sz...)
                Rz = bracket(br, z, b)
                @test all(isfinite, Rz)
            end

            # NaN and Inf propagate cleanly to out without throwing.
            a_nan = copy(a)
            a_nan[2, 2] = T(NaN)
            out_nan = zeros(T, sz...)
            bracket!(out_nan, br, a_nan, b)
            @test any(isnan, out_nan)
            bracket_jvp!(out_nan, br, a_nan, b, δa, δb)
            @test any(isnan, out_nan)
            @test isnan(trilinear_form(br, a, a_nan, b))

            a_inf = copy(a)
            a_inf[2, 2] = T(Inf)
            out_inf = zeros(T, sz...)
            bracket!(out_inf, br, a_inf, b)
            @test any(!isfinite, out_inf)
            a_ninf = copy(a)
            a_ninf[2, 2] = -T(Inf)
            bracket_jvp!(out_inf, br, a, b, a_ninf, δb)
            @test any(!isfinite, out_inf)
        end
    end
end
