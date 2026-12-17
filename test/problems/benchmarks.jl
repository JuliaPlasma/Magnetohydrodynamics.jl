using LinearAlgebra
using Magnetohydrodynamics
using SimpleSplines
using Test

function _periodic_space(::Type{T}, nx::Int, ny::Int, p::Int,
        xdom::Tuple{Real, Real}, ydom::Tuple{Real, Real};
        graded::Bool = false) where {T}
    mx = graded ? GradedMesh{T}(nx, (T(xdom[1]), T(xdom[2])); amplitude = T(0.1)) :
         UniformMesh{T}(nx, (T(xdom[1]), T(xdom[2])))
    my = graded ? GradedMesh{T}(ny, (T(ydom[1]), T(ydom[2])); amplitude = T(0.12)) :
         UniformMesh{T}(ny, (T(ydom[1]), T(ydom[2])))
    B = BSplineBasis(mx, p, Periodic()) ⊗ BSplineBasis(my, p, Periodic())
    return FieldSpace(B)
end

function _exact_sech2_fourier_l2(psi0::Float64, N::Int)
    β = [k / sqrt(4.0 * k^2 - 1.0) for k in 1:7]
    F = eigen(SymTridiagonal(zeros(8), β))
    xi = F.values
    wi = 2.0 .* (F.vectors[1, :] .^ 2)
    nsub = max(64, 4 * N + 32)
    h = Float64(π) / nsub
    a = zeros(Float64, N + 1)
    for s in 1:nsub
        xc = (s - 0.5) * h
        hh = 0.5 * h
        for q in 1:8
            x = xc + hh * xi[q]
            w = hh * wi[q] * (psi0 / cosh(x)^2) * (2.0 / Float64(π))
            for k in 0:N
                a[k + 1] += w * cos(k * x)
            end
        end
    end
    # 2D L2 norm squared on [-π, π] × [-π, π]: 2π * (2π*(a0/2)^2 + π*sum_{k=1}^N a_k^2)
    l2_1d_sq = 2.0 * Float64(π) * (a[1] / 2.0)^2 + Float64(π) * sum(abs2, a[2:end])
    return sqrt(2.0 * Float64(π) * l2_1d_sq)
end

@testset "project_l2 accuracy and guards" begin
    for T in (Float64, Float32)
        B = BSplineBasis(GradedMesh{T}(6, (T(-1.2), T(2.3)); amplitude = T(0.15)), 3, Free()) ⊗
            BSplineBasis(UniformMesh{T}(5, (T(-0.7), T(1.5))), 2, Free())
        fs = FieldSpace(B)

        # Degree-(3, 2) polynomial is reproduced exactly by Free (3, 2) spline space.
        poly2(x, y) = T(0.4) * x^3 - T(1.3) * x * y^2 + T(0.7) * y - T(0.25)
        poly1(pt) = poly2(pt[1], pt[2])

        c2 = project_l2(fs, poly2)
        c1 = project_l2(fs, poly1)
        @test eltype(c2) === T
        @test size(c2) == size(fs)
        @test c1 ≈ c2 rtol=8*eps(T) atol=8*eps(T)

        # Pre-sampled quadrature matrix matches callable projection.
        qx, qy = SimpleSplines.quadratures(fs.quadrature)
        xs = SimpleSplines.quadrature_nodes(qx)
        ys = SimpleSplines.quadrature_nodes(qy)
        Fmat = [poly2(x, y) for x in xs, y in ys]
        cm = project_l2(fs, Fmat)
        @test eltype(cm) === T
        @test cm ≈ c2 rtol=8*eps(T) atol=8*eps(T)

        for (x, y) in ((T(-0.8), T(0.2)), (T(0.5), T(-0.3)), (T(1.9), T(1.1)))
            val = SimpleSplines.evaluate(B, c2, (x, y))
            @test isapprox(val, poly2(x, y); rtol = 64 * eps(T), atol = 64 * eps(T))
        end

        # Guards on invalid inputs
        @test_throws r"^DimensionMismatch: project_l2: sample matrix has size" project_l2(
            fs, zeros(T, 2, 2))
        @test_throws r"^ArgumentError: project_l2: sample matrix must have Real eltype" project_l2(
            fs, fill(true, size(Fmat)))
        bad_nan = copy(Fmat)
        bad_nan[1, 1] = T(NaN)
        @test_throws r"^ArgumentError: project_l2: sample matrix contains non-finite" project_l2(
            fs, bad_nan)
        @test_throws r"^ArgumentError: project_l2: f must be an AbstractMatrix or callable" project_l2(
            fs, 42)
        @test_throws r"^ArgumentError: project_l2: callable returned non-finite or non-Real" project_l2(
            fs, (x, y) -> T(Inf))
        @test_throws r"^ArgumentError: project_l2: callable returned non-finite or non-Real" project_l2(
            fs, (x, y) -> true)
    end
end

@testset "project_initial_condition consistency and guards" begin
    for T in (Float64, Float32)
        for graded in (false, true)
            fs = _periodic_space(T, 8, 8, 3, (0, 2π), (0, 2π); graded = graded)
            phi_fn(x, y) = T(1.4) * cos(x) - T(0.9) * sin(y) + T(0.3)
            psi_fn(x, y) = T(0.8) * cos(x) - T(0.5) * cos(T(2) * y) + T(0.7)

            for de in (zero(T), T(0.2))
                m_red = ReducedMHD(fs; de = de, formulation = :reduced)
                m_cpl = ReducedMHD(fs; de = de, formulation = :coupled)

                u_fs_red = project_initial_condition(
                    fs, phi_fn, psi_fn; de = de, formulation = :reduced)
                u_m_red = project_initial_condition(m_red, phi_fn, psi_fn)
                u_fs_cpl = project_initial_condition(
                    fs, phi_fn, psi_fn; de = de, formulation = :coupled)
                u_m_cpl = project_initial_condition(m_cpl, phi_fn, psi_fn)

                @test eltype(u_fs_red) === T
                @test eltype(u_m_red) === T
                @test eltype(u_fs_cpl) === T
                @test eltype(u_m_cpl) === T
                @test length(u_fs_red) == state_length(m_red)
                @test length(u_fs_cpl) == state_length(m_cpl)

                @test isapprox(u_fs_red, u_m_red; rtol = 64 * eps(T), atol = 64 * eps(T))
                @test isapprox(u_fs_cpl, u_m_cpl; rtol = 256 * eps(T), atol = 256 * eps(T))

                # Zero-mean phi gauge on periodic coupled state
                phi_cpl = field_view(view(u_m_cpl, 1:length(layout(m_cpl))), layout(m_cpl), :phi)
                @test abs(dot(m_cpl.iota, phi_cpl)) <=
                      128 * eps(T) * max(one(T), norm(phi_cpl))

                # Both reduced and coupled pass verify_structure
                @test verify_structure(m_red, u_m_red).passed
                @test verify_structure(m_cpl, u_m_cpl).passed

                # Invariants match between reduced and coupled
                inv_red = invariants(m_red, u_m_red)
                inv_cpl = invariants(m_cpl, u_m_cpl)
                for k in keys(inv_red)
                    scale = max(one(T), abs(inv_red[k]), abs(inv_cpl[k]))
                    @test abs(inv_red[k] - inv_cpl[k]) <= 256 * eps(T) * scale
                end
            end
        end

        # Also works on a non-periodic (Free / Dirichlet) FieldSpace
        B_free = BSplineBasis(UniformMesh{T}(6, (zero(T), one(T))), 2, Free()) ⊗
                 BSplineBasis(UniformMesh{T}(6, (zero(T), one(T))), 2, Free())
        fs_free = FieldSpace(B_free)
        u_free = project_initial_condition(
            fs_free, (x, y) -> sin(T(π) * x) * sin(T(π) * y), (x, y) -> x * y)
        @test eltype(u_free) === T
        @test all(isfinite, u_free)
        @test length(u_free) == 2 * length(fs_free)

        # Guards
        fs = _periodic_space(T, 6, 6, 2, (0, 2π), (0, 2π))
        @test_throws r"^ArgumentError: project_initial_condition: de must be" project_initial_condition(
            fs, (x, y) -> cos(x), (x, y) -> sin(y); de = -T(0.1))
        @test_throws r"^ArgumentError: project_initial_condition: de must be" project_initial_condition(
            fs, (x, y) -> cos(x), (x, y) -> sin(y); de = true)
        @test_throws r"^ArgumentError: project_initial_condition: unknown formulation" project_initial_condition(
            fs, (x, y) -> cos(x), (x, y) -> sin(y); formulation = :bad)
        @test_throws r"^ArgumentError: project_initial_condition: de\^2 overflows" project_initial_condition(
            fs, (x, y) -> cos(x), (x, y) -> sin(y); de = floatmax(T))
        @test_throws r"^ArgumentError: project_initial_condition: positive de\^2 underflows" project_initial_condition(
            fs, (x, y) -> cos(x), (x, y) -> sin(y); de = sqrt(nextfloat(zero(T))) * T(0.5))
        if T === Float32
            @test_throws r"^ArgumentError: project_initial_condition: positive de underflows" project_initial_condition(
                fs, (x, y) -> cos(x), (x, y) -> sin(y); de = 1.0e-46)
            @test_throws r"^ArgumentError: project_initial_condition: positive de\^2 underflows" project_initial_condition(
                fs, (x, y) -> cos(x), (x, y) -> sin(y); de = 1.0f-23)
        end
        # Negative zero is treated as zero, not positive underflow
        u_negzero = project_initial_condition(
            fs, (x, y) -> cos(x), (x, y) -> sin(y); de = -zero(T))
        @test eltype(u_negzero) === T
        @test all(isfinite, u_negzero)
    end
end

@testset "Orszag-Tang vortex" begin
    for T in (Float64, Float32)
        fs = _periodic_space(T, 12, 12, 3, (0, 2π), (0, 2π))
        m_red = ReducedMHD(fs; de = zero(T), formulation = :reduced)
        m_cpl = ReducedMHD(fs; de = zero(T), formulation = :coupled)

        u_fs = orszag_tang(fs)
        u_red = orszag_tang(m_red)
        u_cpl = orszag_tang(m_cpl)
        @test eltype(u_fs) === T
        @test eltype(u_red) === T
        @test eltype(u_cpl) === T
        @test isapprox(u_fs, u_red; rtol = 64 * eps(T), atol = 64 * eps(T))
        @test verify_structure(m_red, u_red).passed
        @test verify_structure(m_cpl, u_cpl).passed

        # Analytical energies on [0, 2π]^2:
        # phi = 2 cos(x) - 2 sin(y) => |∇phi|^2 = 4 sin^2(x) + 4 cos^2(y), avg = 4, E_k = 0.5 * 4 * 4π^2 = 8π^2
        # psi = 2 cos(x) - cos(2y) => |∇psi|^2 = 4 sin^2(x) + 4 sin^2(2y), avg = 4, E_m = 0.5 * 4 * 4π^2 = 8π^2
        # psi_l2 = ∫∫ (4 cos^2(x) + cos^2(2y)) dx dy = (2 + 0.5) * 4π^2 = 10π^2
        inv = invariants(m_red, u_red)
        @test isapprox(inv.kinetic_energy, T(8) * T(π)^2; rtol = T(1e-3))
        @test isapprox(inv.magnetic_energy, T(8) * T(π)^2; rtol = T(1e-3))
        @test isapprox(inv.psi_l2, T(10) * T(π)^2; rtol = T(1e-3))
        @test abs(inv.magnetic_helicity) <= 256 * eps(T) * T(10) * T(π)^2
        @test abs(inv.circulation) <= 256 * eps(T) * T(10) * T(π)^2
    end
end

@testset "Travelling Alfven wave" begin
    for T in (Float64, Float32)
        fs = _periodic_space(T, 12, 8, 3, (0, 2), (0, 2))
        m_red = ReducedMHD(fs; de = zero(T), formulation = :reduced)
        m_cpl = ReducedMHD(fs; de = zero(T), formulation = :coupled)

        # Default parameters
        u_def = alfven_wave(m_red)
        @test eltype(u_def) === T
        @test verify_structure(m_red, u_def).passed

        # Non-default parameters (all factors distinct from 1)
        phi0 = T(1.7)
        psi0 = T(-0.8)
        kx = T(2π)
        u_fs = alfven_wave(fs; phi0 = phi0, psi0 = psi0, kx = kx)
        u_m = alfven_wave(m_red; phi0 = phi0, psi0 = psi0, kx = kx)
        u_c = alfven_wave(m_cpl; phi0 = phi0, psi0 = psi0, kx = kx)
        @test isapprox(u_fs, u_m; rtol = 64 * eps(T), atol = 64 * eps(T))
        @test verify_structure(m_cpl, u_c).passed

        # Exact energies on [0, 2]^2 (area = 4):
        # E_k = 0.5 * kx^2 * phi0^2 * (4 / 2) = kx^2 * phi0^2
        # E_m = kx^2 * psi0^2
        # C_CH = ∫∫ (kx^2 phi0 cos(kx x)) * (psi0 cos(kx x)) dx dy = 2 * kx^2 * phi0 * psi0
        inv = invariants(m_red, u_m)
        @test isapprox(inv.kinetic_energy, kx^2 * phi0^2; rtol = T(2e-2))
        @test isapprox(inv.magnetic_energy, kx^2 * psi0^2; rtol = T(2e-2))
        @test isapprox(inv.cross_helicity, T(2) * kx^2 * phi0 * psi0; rtol = T(2e-2))

        @test_throws r"^ArgumentError: alfven_wave: phi0 must be" alfven_wave(fs; phi0 = T(NaN))
        @test_throws r"^ArgumentError: alfven_wave: psi0 must be" alfven_wave(fs; psi0 = T(Inf))
        @test_throws r"^ArgumentError: alfven_wave: kx must be" alfven_wave(fs; kx = true)
    end
end

@testset "Island coalescence" begin
    for T in (Float64, Float32)
        fs = _periodic_space(T, 14, 14, 3, (-0.5, 0.5), (-0.5, 0.5); graded = true)
        m_red = ReducedMHD(fs; de = zero(T), formulation = :reduced)
        m_cpl = ReducedMHD(fs; de = zero(T), formulation = :coupled)

        u0_val = T(0.0025)
        A0_val = T(0.07)
        u_fs = island_coalescence(fs; u0 = u0_val, A0 = A0_val)
        u_m = island_coalescence(m_red; u0 = u0_val, A0 = A0_val)
        u_c = island_coalescence(m_cpl; u0 = u0_val, A0 = A0_val)
        @test eltype(u_fs) === T
        @test isapprox(u_fs, u_m; rtol = 128 * eps(T), atol = 128 * eps(T))
        @test verify_structure(m_red, u_m).passed
        @test verify_structure(m_cpl, u_c).passed

        # On [-0.5, 0.5]^2 (area = 1):
        # psi = A0 (cos(4π x) - cos(4π y)) => psi_l2 = A0^2 * (0.5 + 0.5) = A0^2
        # E_m = 0.5 * (16π^2 * A0^2) * 1 = 8π^2 * A0^2
        # E_k = 0.5 * (8π^2 * u0^2) * (1/4) = π^2 * u0^2
        inv = invariants(m_red, u_m)
        @test isapprox(inv.psi_l2, A0_val^2; rtol = T(2e-2))
        @test isapprox(inv.magnetic_energy, T(8) * T(π)^2 * A0_val^2; rtol = T(2e-2))
        @test isapprox(inv.kinetic_energy, T(π)^2 * u0_val^2; rtol = T(2e-2))

        @test_throws r"^ArgumentError: island_coalescence: u0 must be" island_coalescence(
            fs; u0 = T(NaN))
        @test_throws r"^ArgumentError: island_coalescence: A0 must be" island_coalescence(
            fs; A0 = true)
    end
end

@testset "Current sheet and 22-mode Fourier truncation" begin
    # High-x-resolution 1D-varying check pinning the 22-mode Fourier truncation strictly.
    fs64 = _periodic_space(Float64, 96, 6, 3, (-π, π), (-π, π))
    m64 = ReducedMHD(fs64; de = 0.0, formulation = :reduced)
    u_trunc = current_sheet(m64)
    u_untrunc = current_sheet(m64; nfourier = nothing)

    inv_trunc = invariants(m64, u_trunc)
    inv_untrunc = invariants(m64, u_untrunc)
    l2_trunc = sqrt(inv_trunc.psi_l2)
    l2_untrunc = sqrt(inv_untrunc.psi_l2)
    l2_ref_22 = _exact_sech2_fourier_l2(1.29, 22)

    # 22-mode spline projection matches exact 22-mode Parseval L2 norm to 1e-10.
    @test abs(l2_trunc - l2_ref_22) <= 1e-10 * l2_ref_22
    # Dropping the 22-mode truncation measurably shifts the L2 norm (> 100x the tolerance).
    @test abs(l2_untrunc - l2_ref_22) > 1e-9 * l2_ref_22
    @test abs(l2_untrunc - l2_trunc) > 1e-9 * l2_ref_22
    # Positive +psi0 / cosh^2(x) flux gives positive magnetic helicity and psi(0, 0) ≈ +1.29
    @test inv_trunc.magnetic_helicity > 0.0
    @test inv_untrunc.magnetic_helicity > 0.0
    B64 = SimpleSplines.basis(fs64)
    @test isapprox(
        SimpleSplines.evaluate(B64, field_view(u_trunc, layout(m64), :psi_bar), (0.0, 0.0)),
        1.29; rtol = 1e-4)
    @test isapprox(
        SimpleSplines.evaluate(B64, field_view(u_untrunc, layout(m64), :psi_bar), (
            0.0, 0.0)),
        1.29; rtol = 1e-4)

    # Non-default parameters and both precisions
    for T in (Float64, Float32)
        fs = _periodic_space(T, 16, 8, 3, (-π, π), (-π, π))
        m_red = ReducedMHD(fs; de = zero(T), formulation = :reduced)
        m_cpl = ReducedMHD(fs; de = zero(T), formulation = :coupled)

        u_fs = current_sheet(fs; psi0 = T(1.5), phi0 = T(2e-3), nfourier = 6)
        u_m = current_sheet(m_red; psi0 = T(1.5), phi0 = T(2e-3), nfourier = 6)
        u_c = current_sheet(m_cpl; psi0 = T(1.5), phi0 = T(2e-3), nfourier = 6)
        @test eltype(u_fs) === T
        @test isapprox(u_fs, u_m; rtol = 64 * eps(T), atol = 64 * eps(T))
        @test verify_structure(m_red, u_m).passed
        @test verify_structure(m_cpl, u_c).passed
        @test invariants(m_red, u_m).magnetic_helicity > zero(T)
        @test SimpleSplines.evaluate(
            SimpleSplines.basis(fs), field_view(u_m, layout(m_red), :psi_bar),
            (zero(T), zero(T))) > one(T)

        # nfourier = 0 keeps only the constant mode => magnetic_energy == 0
        u_zero_mode = current_sheet(m_red; nfourier = 0)
        @test invariants(m_red, u_zero_mode).magnetic_energy <= 64 * eps(T)

        # Guards
        @test_throws r"^ArgumentError: current_sheet: nfourier must be" current_sheet(
            fs; nfourier = -1)
        @test_throws r"^ArgumentError: current_sheet: nfourier must be" current_sheet(
            fs; nfourier = true)
        @test_throws r"^ArgumentError: current_sheet: psi0 must be" current_sheet(
            fs; psi0 = T(NaN))
        @test_throws r"^ArgumentError: current_sheet: phi0 must be" current_sheet(
            fs; phi0 = T(Inf))
    end
end

@testset "Collisionless reconnection" begin
    for T in (Float64, Float32)
        fs = _periodic_space(T, 16, 8, 3, (-π, π), (-π, π))
        m_red = ReducedMHD(fs; de = T(0.2), formulation = :reduced)
        m_cpl = ReducedMHD(fs; de = T(0.2), formulation = :coupled)

        # FieldSpace default uses de = 0.2
        u_fs = collisionless_reconnection(fs)
        u_m = collisionless_reconnection(m_red)
        u_c = collisionless_reconnection(m_cpl)
        @test eltype(u_fs) === T
        @test eltype(u_m) === T
        @test eltype(u_c) === T
        @test isapprox(u_fs, u_m; rtol = 128 * eps(T), atol = 128 * eps(T))
        @test verify_structure(m_red, u_m).passed
        @test verify_structure(m_cpl, u_c).passed

        inv = invariants(m_red, u_m)
        @test inv.inertial_energy > zero(T)
        @test inv.magnetic_energy > zero(T)
        @test inv.kinetic_energy > zero(T)
        @test inv.magnetic_helicity > zero(T)
        lay_c = layout(m_cpl)
        psi_c = field_view(view(u_c, 1:length(lay_c)), lay_c, :psi)
        @test SimpleSplines.evaluate(SimpleSplines.basis(fs), psi_c, (zero(T), zero(T))) >
              one(T)

        # Differs from ideal current_sheet (de = 0) because psi_bar = psi + de^2 * j
        u_ideal = current_sheet(fs)
        @test norm(u_fs .- u_ideal) > T(1e-2)

        @test_throws r"^ArgumentError: collisionless_reconnection: nfourier must be" collisionless_reconnection(
            fs; nfourier = -2)
        @test_throws r"^ArgumentError: collisionless_reconnection: nfourier must be" collisionless_reconnection(
            fs; nfourier = false)
    end
end

@testset "Lamb dipole" begin
    for T in (Float64, Float32)
        fs = _periodic_space(T, 32, 32, 3, (-1, 1), (-1, 1))
        m_red = ReducedMHD(fs; de = zero(T), formulation = :reduced)
        m_cpl = ReducedMHD(fs; de = zero(T), formulation = :coupled)

        # Canonical R = 0.2, U = 1.0 on [-1, 1]^2: exact R^2 KE is 2π R^2 U^2 ≈ 0.2513
        # (periodic box ≈ 0.2474) and peak vorticity is ≈ 55.36 (bounded, not diverging).
        u_can_fs = lamb_dipole(fs; R = T(0.2), U = one(T))
        u_can_m = lamb_dipole(m_red; R = T(0.2), U = one(T))
        u_can_cpl_fs = lamb_dipole(fs; R = T(0.2), U = one(T), formulation = :coupled)
        u_can_cpl_m = lamb_dipole(m_cpl; R = T(0.2), U = one(T))
        @test eltype(u_can_fs) === T
        @test isapprox(u_can_fs, u_can_m; rtol = 64 * eps(T), atol = 64 * eps(T))
        @test isapprox(u_can_cpl_fs, u_can_cpl_m; rtol = 256 * eps(T), atol = 256 * eps(T))
        @test verify_structure(m_red, u_can_m).passed
        @test verify_structure(m_cpl, u_can_cpl_m).passed

        inv_can = invariants(m_red, u_can_m)
        ke_exact = T(2) * T(π) * T(0.2)^2 * one(T)^2
        @test isapprox(inv_can.kinetic_energy, ke_exact; rtol = T(0.03))
        @test inv_can.magnetic_energy == zero(T)
        @test inv_can.psi_l2 == zero(T)
        omega_can = field_view(u_can_m, layout(m_red), :omega)
        @test T(40) < maximum(abs, omega_can) < T(100)

        # Non-default parameters and U-scaling check (KE ~ U^2, omega ~ U)
        u_fs = lamb_dipole(fs; R = T(0.35), U = T(1.5), x0 = T(0.1), y0 = T(-0.05))
        u_m = lamb_dipole(m_red; R = T(0.35), U = T(1.5), x0 = T(0.1), y0 = T(-0.05))
        u_2 = lamb_dipole(m_red; R = T(0.35), U = T(3.0), x0 = T(0.1), y0 = T(-0.05))
        @test isapprox(u_fs, u_m; rtol = 64 * eps(T), atol = 64 * eps(T))
        @test isapprox(u_2, T(2) .* u_m; rtol = 64 * eps(T), atol = 64 * eps(T))
        inv_1 = invariants(m_red, u_m)
        inv_2 = invariants(m_red, u_2)
        @test isapprox(inv_2.kinetic_energy, T(4) * inv_1.kinetic_energy; rtol = 256 *
                                                                                 eps(T))

        # Default parameters also work
        u_def = lamb_dipole(m_red)
        @test eltype(u_def) === T
        @test all(isfinite, u_def)
        @test isapprox(
            invariants(m_red, u_def).kinetic_energy,
            T(2) * T(π) * T(0.1)^2; rtol = T(0.1))

        # Non-elliptic Free() FieldSpace works in both :reduced and :coupled (C^1 lab-frame phi)
        B_free = BSplineBasis(UniformMesh{T}(12, (T(-1), T(1))), 3, Free()) ⊗
                 BSplineBasis(UniformMesh{T}(12, (T(-1), T(1))), 3, Free())
        fs_free = FieldSpace(B_free)
        u_free_red = lamb_dipole(fs_free; R = T(0.3), U = T(1.2), formulation = :reduced)
        u_free_cpl = lamb_dipole(fs_free; R = T(0.3), U = T(1.2), formulation = :coupled)
        @test eltype(u_free_red) === T
        @test eltype(u_free_cpl) === T
        @test all(isfinite, u_free_red)
        @test all(isfinite, u_free_cpl)
        @test length(u_free_cpl) == 4 * length(fs_free)
        mfs_free = MultiFieldSpace(
            (; omega = fs_free, psi = fs_free), (; phi = fs_free, j = fs_free))
        lay_free = FieldLayout(mfs_free)
        @test maximum(abs, field_view(u_free_cpl, lay_free, :omega)) > one(T)
        phi_free = field_view(u_free_cpl, lay_free, :phi)
        @test maximum(abs, phi_free) > T(1e-2)
        @test SimpleSplines.evaluate(B_free, phi_free, (T(0.5), zero(T))) < zero(T)

        # A periodic space of degree 0 is not solvable, so :coupled projects the lab-frame phi
        # (non-finite phi from the solve route up to PoissonSolvers 0.10.2)
        B_p0 = BSplineBasis(UniformMesh{T}(8, (T(-1), T(1))), 0, Periodic()) ⊗
               BSplineBasis(UniformMesh{T}(8, (T(-1), T(1))), 0, Periodic())
        fs_p0 = FieldSpace(B_p0)
        u_p0 = lamb_dipole(fs_p0; R = T(0.3), formulation = :coupled)
        @test eltype(u_p0) === T
        @test all(isfinite, u_p0)
        lay_p0 = FieldLayout(MultiFieldSpace(
            (; omega = fs_p0, psi = fs_p0), (; phi = fs_p0, j = fs_p0)))
        @test length(u_p0) == length(lay_p0) + 1
        @test maximum(abs, field_view(view(u_p0, 1:length(lay_p0)), lay_p0, :phi)) > T(1e-2)

        # Guards
        @test_throws r"^ArgumentError: lamb_dipole: R must be" lamb_dipole(fs; R = zero(T))
        @test_throws r"^ArgumentError: lamb_dipole: R must be" lamb_dipole(fs; R = -T(0.1))
        @test_throws r"^ArgumentError: lamb_dipole: R must be" lamb_dipole(fs; R = true)
        @test_throws r"^ArgumentError: lamb_dipole: U must be" lamb_dipole(fs; U = T(NaN))
        @test_throws r"^ArgumentError: lamb_dipole: x0 must be" lamb_dipole(fs; x0 = T(Inf))
        @test_throws r"^ArgumentError: lamb_dipole: y0 must be" lamb_dipole(fs; y0 = T(NaN))
        @test_throws r"^ArgumentError: lamb_dipole: unknown formulation" lamb_dipole(
            fs; formulation = :bad)
        @test_throws r"^ArgumentError: lamb_dipole: de must be" lamb_dipole(
            fs; de = -T(0.1))
    end
end

@testset "Loop advection" begin
    for T in (Float64, Float32)
        fs = _periodic_space(T, 32, 16, 3, (-1, 1), (-0.5, 0.5))
        m_red = ReducedMHD(fs; de = zero(T), formulation = :reduced)
        m_cpl = ReducedMHD(fs; de = zero(T), formulation = :coupled)

        u_def = loop_advection(m_red)
        u_def_c = loop_advection(m_cpl)
        @test eltype(u_def) === T
        @test verify_structure(m_red, u_def).passed
        @test verify_structure(m_cpl, u_def_c).passed

        # Check interior advection velocity (-dphi/dy, +dphi/dx) matches (+vx, +vy) = (2, 1).
        B = SimpleSplines.basis(fs)
        bx, by = SimpleSplines.bases(B)
        lay_c = layout(m_cpl)
        phi_def = field_view(view(u_def_c, 1:length(lay_c)), lay_c, :phi)
        dphidx_def = sum(
            phi_def[i, j] * SimpleSplines.evaluate(bx, i, zero(T), 1) *
            SimpleSplines.evaluate(by, j, zero(T), 0)
        for i in 1:size(fs, 1), j in 1:size(fs, 2)
        )
        dphidy_def = sum(
            phi_def[i, j] * SimpleSplines.evaluate(bx, i, zero(T), 0) *
            SimpleSplines.evaluate(by, j, zero(T), 1)
        for i in 1:size(fs, 1), j in 1:size(fs, 2)
        )
        @test dphidx_def > T(0.5)
        @test dphidy_def < -T(1.0)
        @test invariants(m_red, u_def).kinetic_energy > zero(T)

        # Verify u0 scaling and theta rotation affect phi and omega
        u_2u0_c = loop_advection(m_cpl; u0 = T(2) * sqrt(T(5)))
        phi_2u0 = field_view(view(u_2u0_c, 1:length(lay_c)), lay_c, :phi)
        omega_def = field_view(view(u_def_c, 1:length(lay_c)), lay_c, :omega)
        omega_2u0 = field_view(view(u_2u0_c, 1:length(lay_c)), lay_c, :omega)
        @test isapprox(phi_2u0, T(2) .* phi_def; rtol = 64 * eps(T), atol = 64 * eps(T))
        @test isapprox(omega_2u0, T(2) .* omega_def; rtol = 64 * eps(T), atol = 64 * eps(T))

        u_flip_c = loop_advection(m_cpl; theta = atan(T(0.5)) + T(π))
        phi_flip = field_view(view(u_flip_c, 1:length(lay_c)), lay_c, :phi)
        @test isapprox(phi_flip, -phi_def; rtol = 128 * eps(T), atol = 128 * eps(T))

        u_fs = loop_advection(fs; A0 = T(2e-3), R0 = T(0.25), u0 = T(1.8),
            theta = T(0.3), x0 = T(0.1), y0 = T(-0.05))
        u_m = loop_advection(m_red; A0 = T(2e-3), R0 = T(0.25), u0 = T(1.8),
            theta = T(0.3), x0 = T(0.1), y0 = T(-0.05))
        u_c = loop_advection(m_cpl; A0 = T(2e-3), R0 = T(0.25), u0 = T(1.8),
            theta = T(0.3), x0 = T(0.1), y0 = T(-0.05))
        @test eltype(u_fs) === T
        @test isapprox(u_fs, u_m; rtol = 128 * eps(T), atol = 128 * eps(T))
        @test verify_structure(m_cpl, u_c).passed

        inv = invariants(m_red, u_m)
        @test inv.magnetic_energy > zero(T)
        @test inv.psi_l2 > zero(T)
        @test inv.kinetic_energy > zero(T)

        # Exact L2^2 of A0*(R0 - r) over disk r < R0 is 2π * A0^2 * R0^4 / 12 = π * A0^2 * R0^4 / 6
        psi_l2_exact = T(π) * T(2e-3)^2 * T(0.25)^4 / T(6)
        @test isapprox(inv.psi_l2, psi_l2_exact; rtol = T(5e-2))

        # Guards
        @test_throws r"^ArgumentError: loop_advection: R0 must be" loop_advection(
            fs; R0 = zero(T))
        @test_throws r"^ArgumentError: loop_advection: R0 must be" loop_advection(
            fs; R0 = -T(0.2))
        @test_throws r"^ArgumentError: loop_advection: R0 must be" loop_advection(
            fs; R0 = true)
        @test_throws r"^ArgumentError: loop_advection: A0 must be" loop_advection(
            fs; A0 = T(NaN))
        @test_throws r"^ArgumentError: loop_advection: u0 must be" loop_advection(
            fs; u0 = T(Inf))
        @test_throws r"^ArgumentError: loop_advection: theta must be" loop_advection(
            fs; theta = T(NaN))
    end
end
