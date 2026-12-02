using Magnetohydrodynamics
using SimpleSplines
using Test
using TOML

@testset "CairoMakie dependency placement in Project.toml" begin
    proj = TOML.parsefile(joinpath(pkgdir(Magnetohydrodynamics), "Project.toml"))
    @test !haskey(get(proj, "deps", Dict()), "CairoMakie")
    @test haskey(get(proj, "weakdeps", Dict()), "CairoMakie")
    @test get(get(proj, "extensions", Dict()), "MagnetohydrodynamicsCairoMakieExt", nothing) ==
          "CairoMakie"
end

@testset "Plotting stubs before CairoMakie is loaded" begin
    @test Base.get_extension(Magnetohydrodynamics, :MagnetohydrodynamicsCairoMakieExt) ===
          nothing
    B = BSplineBasis(UniformMesh(6, 0.0 .. 2π), 2, Periodic()) ⊗
        BSplineBasis(UniformMesh(6, 0.0 .. 2π), 2, Periodic())
    fs = FieldSpace(B)
    m = ReducedMHD(fs)
    u0 = orszag_tang(m)

    @test_throws ErrorException(
        "plot_fields requires the CairoMakie extension; load CairoMakie first with `using CairoMakie`") plot_fields(
        m, u0)
    @test_throws ErrorException(
        "plot_invariants requires the CairoMakie extension; load CairoMakie first with `using CairoMakie`") plot_invariants(
        [0.0, 0.1], [invariants(m, u0), invariants(m, u0)])
    @test_throws ErrorException(
        "plot_reconnection_growth requires the CairoMakie extension; load CairoMakie first with `using CairoMakie`") plot_reconnection_growth(
        [0.0, 0.1], [1.0, 2.0])
end

using CairoMakie

@testset "MagnetohydrodynamicsCairoMakieExt diagnostic plots" begin
    @test Base.get_extension(Magnetohydrodynamics, :MagnetohydrodynamicsCairoMakieExt) !==
          nothing

    mktempdir() do dir
        for T in (Float64, Float32)
            B = BSplineBasis(UniformMesh{T}(8, (zero(T), T(2π))), 2, Periodic()) ⊗
                BSplineBasis(UniformMesh{T}(8, (zero(T), T(2π))), 2, Periodic())
            fs = FieldSpace(B)

            for form in (:reduced, :coupled)
                m = ReducedMHD(fs; de = T(0.2), formulation = form)
                u0 = orszag_tang(m)

                # plot_fields on (model, u) with all 4 panels and subset
                fig4 = plot_fields(m, u0; nx = 16, ny = 16)
                @test fig4 isa CairoMakie.Figure
                @test length(fig4.content[1].scene.plots) == 2
                f_png = joinpath(dir, "fields_$(form)_$(T).png")
                CairoMakie.save(f_png, fig4)
                @test isfile(f_png) && filesize(f_png) > 0
                @test read(f_png)[1:4] == UInt8[0x89, 0x50, 0x4e, 0x47]

                fig2 = plot_fields(m, u0; fields = (:omega, :psi), nx = 12, ny = 12)
                @test fig2 isa CairoMakie.Figure

                # Flat zero state skips degenerate contours and renders heatmap cleanly
                fig_zero = plot_fields(m, zeros(T, state_length(m)); nx = 10, ny = 10)
                @test fig_zero isa CairoMakie.Figure
                @test length(fig_zero.content[1].scene.plots) == 1
                z_png = joinpath(dir, "fields_zero_$(form)_$(T).png")
                CairoMakie.save(z_png, fig_zero)
                @test isfile(z_png) && filesize(z_png) > 0
            end

            # Trajectory checkpoint for plot_fields, plot_invariants, plot_reconnection_growth
            m = ReducedMHD(fs; de = T(0.2), formulation = :reduced)
            u0 = collisionless_reconnection(m)
            gamma_true = T(0.4)
            times = T[0.0, 0.1, 0.2, 0.3, 0.4]
            states = hcat([exp(gamma_true * t) .* u0 for t in times]...)
            ckpt = RMHDCheckpoint(m, times, states)

            fig_ckpt = plot_fields(ckpt; index = 3, nx = 12, ny = 12)
            @test fig_ckpt isa CairoMakie.Figure

            # Invariant drift traces (relative and absolute, including zero initial invariant)
            fig_inv_rel = plot_invariants(ckpt; relative = true)
            @test fig_inv_rel isa CairoMakie.Figure
            fig_inv_abs = plot_invariants(ckpt.times, ckpt.invariants;
                keys = (:energy, :cross_helicity, :magnetic_helicity), relative = false)
            @test fig_inv_abs isa CairoMakie.Figure
            inv_png = joinpath(dir, "invariants_$(T).png")
            CairoMakie.save(inv_png, fig_inv_rel)
            @test isfile(inv_png) && filesize(inv_png) > 0

            # Reconnection growth rate gamma(t)
            fig_g_ckpt = plot_reconnection_growth(ckpt)
            @test fig_g_ckpt isa CairoMakie.Figure
            fig_g_vec = plot_reconnection_growth(times, exp.(gamma_true .* times))
            @test fig_g_vec isa CairoMakie.Figure
            g_png = joinpath(dir, "growth_$(T).png")
            CairoMakie.save(g_png, fig_g_ckpt)
            @test isfile(g_png) && filesize(g_png) > 0
        end

        # Verify pure growth-rate accuracy helper on exact exponential A(t) = A0 * exp(gamma0 * t)
        times = collect(0.0:0.1:1.0)
        gamma0 = 0.75
        vals = 1e-3 .* exp.(gamma0 .* times)
        gammas = Magnetohydrodynamics._reconnection_growth_rate(times, vals; is_energy = false)
        @test all(g -> isapprox(g, gamma0; rtol = 1e-12), gammas)
        # Energy scales as A(t)^2 ~ exp(2 * gamma0 * t) => is_energy = true recovers gamma0
        gammas_e = Magnetohydrodynamics._reconnection_growth_rate(
            times, vals .^ 2; is_energy = true)
        @test all(g -> isapprox(g, gamma0; rtol = 1e-12), gammas_e)

        # Guards after extension loaded
        B = BSplineBasis(UniformMesh(6, 0.0 .. 2π), 2, Periodic()) ⊗
            BSplineBasis(UniformMesh(6, 0.0 .. 2π), 2, Periodic())
        fs = FieldSpace(B)
        m = ReducedMHD(fs)
        u0 = orszag_tang(m)

        @test_throws MethodError plot_fields("bad_arg")
        @test_throws r"^DimensionMismatch: plot_fields: u has length" plot_fields(
            m, zeros(3))
        @test_throws r"^ArgumentError: plot_fields: unknown field" plot_fields(
            m, u0; fields = (:bogus,))
        @test_throws r"^ArgumentError: plot_fields: nx must be" plot_fields(
            m, u0; nx = 1)
        @test_throws r"^ArgumentError: plot_fields: nx must be" plot_fields(
            m, u0; nx = typemax(Int128))
        @test_throws r"^ArgumentError: plot_fields: levels must be" plot_fields(
            m, u0; levels = 0)
        @test_throws r"^ArgumentError: plot_fields: levels must be" plot_fields(
            m, u0; levels = true)
        @test_throws r"^ArgumentError: plot_fields: levels must be" plot_fields(
            m, u0; levels = typemax(Int128))
        @test_throws r"^ArgumentError: plot_invariants: times must be non-empty" plot_invariants(
            Float64[], NamedTuple[])
        @test_throws r"^DimensionMismatch: plot_invariants: times length" plot_invariants(
            [0.0, 0.1], [invariants(m, u0)])
        @test_throws r"^ArgumentError: plot_reconnection_growth: need at least 2 time points" plot_reconnection_growth(
            [0.0], [1.0])
        @test_throws r"^ArgumentError: plot_reconnection_growth: times must be strictly increasing" plot_reconnection_growth(
            [0.0, 0.0, 0.1], [1.0, 2.0, 3.0])
        @test_throws r"^ArgumentError: plot_reconnection_growth: values must be finite and strictly positive" plot_reconnection_growth(
            [0.0, 0.1], [1.0, 0.0])
    end
end
