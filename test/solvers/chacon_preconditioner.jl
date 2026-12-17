using Test
using LinearAlgebra
using Random
using SimpleSplines
using GeometricBase
using GeometricSolvers
using Magnetohydrodynamics

struct _OffsetVec{T} <: AbstractVector{T}
    data::Vector{T}
end
Base.size(v::_OffsetVec) = size(v.data)
Base.axes(v::_OffsetVec) = (0:(length(v.data) - 1),)
Base.getindex(v::_OffsetVec, i::Int) = v.data[i + 1]
Base.setindex!(v::_OffsetVec, x, i::Int) = (v.data[i + 1] = x)

@noinline function _alloc_pc(f::F, z::Z, pc::P, v::V) where {F, Z, P, V}
    f(z, pc, v)
    return @allocated f(z, pc, v)
end

@noinline function _alloc_ctrl(f::F, x::X) where {F, X}
    f(x)
    return @allocated f(x)
end

function _build_dense_midpoint_jacobian(
        @nospecialize(model), u_mid::Vector{T}, dt::T
) where {T}
    n = state_length(model)
    J = Matrix{T}(undef, n, n)
    e_k = zeros(T, n)
    m_col = Vector{T}(undef, n)
    j_col = Vector{T}(undef, n)
    c = dt / convert(T, 2)
    for k in 1:n
        e_k[k] = one(T)
        mass_apply!(m_col, model, e_k)
        jvp!(j_col, model, u_mid, e_k)
        e_k[k] = zero(T)
        @inbounds for i in 1:n
            J[i, k] = m_col[i] - c * j_col[i]
        end
    end
    return J
end

function _make_rmhd_ic(
        @nospecialize(model);
        amp_omega = nothing,
        amp_psi = nothing,
        periodic_ic::Bool = true
)
    T = eltype(model)
    amp_omega_T = amp_omega === nothing ? T(1.5) : convert(T, amp_omega)
    amp_psi_T = amp_psi === nothing ? T(1.2) : convert(T, amp_psi)
    n = state_length(model)
    u0 = zeros(T, n)
    lay = layout(model)
    uf = view(u0, 1:length(lay))
    ω = field_view(uf, lay, :omega)
    ψ_name = model.formulation === :reduced ? :psi_bar : :psi
    ψ = field_view(uf, lay, ψ_name)
    nx, ny = size(ω)
    if periodic_ic
        for j in 1:ny, i in 1:nx

            x = T(2π) * T(i - 1) / T(nx)
            y = T(2π) * T(j - 1) / T(ny)
            ω[i, j] = amp_omega_T *
                      (T(0.7) * cos(x) + T(1.1) * sin(y) + T(0.4) * cos(x - y))
            ψ[i, j] = amp_psi_T *
                      (T(1.3) * cos(x) + T(0.8) * cos(T(2) * y) + T(0.3) * sin(x + y))
        end
    else
        for j in 1:ny, i in 1:nx

            x = T(i) / T(nx + 1)
            y = T(j) / T(ny + 1)
            s = sin(T(π) * x) * sin(T(π) * y)
            ω[i, j] = amp_omega_T * s * (one(T) + T(0.4) * sin(T(2π) * x))
            ψ[i, j] = amp_psi_T * s * (one(T) + T(0.5) * sin(T(2π) * y))
        end
    end
    project_constraints!(u0, model)
    return u0
end

function _make_stiff_ic(@nospecialize(model); amp_psi, amp_omega)
    T = eltype(model)
    amp_psi_T = convert(T, amp_psi)
    amp_omega_T = convert(T, amp_omega)
    n = state_length(model)
    u0 = zeros(T, n)
    lay = layout(model)
    uf = view(u0, 1:length(lay))
    ω = field_view(uf, lay, :omega)
    ψ_name = model.formulation === :reduced ? :psi_bar : :psi
    ψ = field_view(uf, lay, ψ_name)
    nx, ny = size(ω)
    for j in 1:ny, i in 1:nx

        x = T(2π) * T(i - 1) / T(nx)
        y = T(2π) * T(j - 1) / T(ny)
        ω[i, j] = amp_omega_T * (sin(x) * cos(y) + T(0.35) * cos(T(2) * x - y))
        ψ[i, j] = amp_psi_T * (cos(x) + T(0.5) * cos(T(2) * y) + T(0.2) * sin(x + y))
    end
    project_constraints!(u0, model)
    return u0
end

@testset "Constructor validation and eltype" begin
    for T in (Float64, Float32)
        B_per = BSplineBasis(UniformMesh(6, zero(T) .. T(2π)), 2, Periodic()) ⊗
                BSplineBasis(UniformMesh(6, zero(T) .. T(2π)), 2, Periodic())
        B_dir = BSplineBasis(UniformMesh(6, zero(T) .. one(T)), 2, Dirichlet()) ⊗
                BSplineBasis(UniformMesh(6, zero(T) .. one(T)), 2, Dirichlet())
        for B in (B_per, B_dir), form in (:reduced, :coupled), de in (zero(T), T(0.2))
            m = ReducedMHD(FieldSpace(B); de = de, formulation = form)
            pc = ChaconPreconditioner(m)
            @test eltype(pc) === T
            @test eltype(typeof(pc)) === T
            @test pc.jacobi_iters == 3
            @test pc.cg_maxiter == 5
            @test pc.cg_rtol == T(1e-5)

            pc_custom = ChaconPreconditioner(
                m; jacobi_iters = Int32(2), cg_maxiter = UInt8(4), cg_rtol = T(1e-4)
            )
            @test pc_custom.jacobi_iters == 2
            @test pc_custom.cg_maxiter == 4
            @test pc_custom.cg_rtol == T(1e-4)
        end

        m = ReducedMHD(FieldSpace(B_per); de = T(0.2), formulation = :reduced)
        for bad_j in (0, -1, true, false, Int128(typemax(Int)) + 1, 1.5, NaN, Inf)
            @test_throws r"^ArgumentError: ChaconPreconditioner: jacobi_iters" ChaconPreconditioner(
                m; jacobi_iters = bad_j
            )
        end
        for bad_c in (0, -2, true, false, Int128(typemax(Int)) + 1, 2.5, NaN, Inf)
            @test_throws r"^ArgumentError: ChaconPreconditioner: cg_maxiter" ChaconPreconditioner(
                m; cg_maxiter = bad_c
            )
        end
        for bad_r in (zero(T), -T(1e-5), true, false, T(NaN), T(Inf), -T(Inf), "1e-5")
            @test_throws r"^ArgumentError: ChaconPreconditioner: cg_rtol" ChaconPreconditioner(
                m; cg_rtol = bad_r
            )
        end
        if T === Float32
            @test_throws r"^ArgumentError: ChaconPreconditioner: cg_rtol" ChaconPreconditioner(
                m; cg_rtol = 1e-50
            )
            @test_throws r"^ArgumentError: ChaconPreconditioner: cg_rtol" ChaconPreconditioner(
                m; cg_rtol = 1e40
            )
        end

        err_msg = try
            ChaconPreconditioner(m; jacobi_iters = 0)
            ""
        catch e
            sprint(showerror, e)
        end
        @test 0 < length(err_msg) < 200

        # Non-default keywords visibly affect preconditioner output on nontrivial background
        u0 = _make_rmhd_ic(m; amp_omega = T(2.0), amp_psi = T(3.0))
        v = collect(T, range(T(-1), T(1); length = state_length(m)))
        p = (; model = m, u_prev = u0, dt = T(0.2))
        pc1 = ChaconPreconditioner(m; jacobi_iters = 1, cg_maxiter = 5, cg_rtol = T(1e-6))
        pc3 = ChaconPreconditioner(m; jacobi_iters = 3, cg_maxiter = 5, cg_rtol = T(1e-6))
        pc_cg1 = ChaconPreconditioner(m; jacobi_iters = 3, cg_maxiter = 1, cg_rtol = T(1e-6))
        pc_loose = ChaconPreconditioner(m; jacobi_iters = 3, cg_maxiter = 5, cg_rtol = T(0.5))
        for pc_i in (pc1, pc3, pc_cg1, pc_loose)
            GeometricSolvers.refresh!(pc_i, nothing, u0, u0, p)
        end
        z1 = similar(v)
        z3 = similar(v)
        z_cg1 = similar(v)
        z_loose = similar(v)
        GeometricSolvers.apply_preconditioner!(z1, pc1, v)
        GeometricSolvers.apply_preconditioner!(z3, pc3, v)
        GeometricSolvers.apply_preconditioner!(z_cg1, pc_cg1, v)
        GeometricSolvers.apply_preconditioner!(z_loose, pc_loose, v)
        @test z1 != z3
        @test z_cg1 != z3
        @test z_loose != z3
    end
end

@testset "refresh! and apply_preconditioner! guards and scratch isolation" begin
    for T in (Float64, Float32)
        otherT = T === Float64 ? Float32 : Float64
        B = BSplineBasis(UniformMesh(6, zero(T) .. T(2π)), 2, Periodic()) ⊗
            BSplineBasis(UniformMesh(6, zero(T) .. T(2π)), 2, Periodic())
        fs = FieldSpace(B)
        for form in (:reduced, :coupled), de in (zero(T), T(0.2))

            m = ReducedMHD(fs; de = de, formulation = form)
            m_other = ReducedMHD(fs; de = de, formulation = form)
            pc = ChaconPreconditioner(m)
            n = state_length(m)
            z = fill(T(7.25), n)
            v = fill(T(1.5), n)

            # Unrefreshed guard does not mutate z
            @test_throws r"^ArgumentError: apply_preconditioner!: preconditioner has not been refreshed" GeometricSolvers.apply_preconditioner!(
                z, pc, v
            )
            @test all(==(T(7.25)), z)

            # Valid refresh!
            u0 = _make_rmhd_ic(m)
            p_good = (; model = m, u_prev = u0, dt = T(0.1))
            GeometricSolvers.refresh!(pc, nothing, u0, u0, p_good)
            z_ref = similar(v)
            @test GeometricSolvers.apply_preconditioner!(z_ref, pc, v) === z_ref
            @test eltype(z_ref) === T

            # Invalid refresh! and apply_preconditioner! bad-type guard matrix (checked in both
            # Float64 and Float32 on :reduced de = 0.2)
            if form === :reduced && !iszero(de)
                @test_throws r"^ArgumentError: refresh!: p must expose" GeometricSolvers.refresh!(
                    pc, nothing, u0, u0, (; model = m, dt = T(0.1))
                )
                @test_throws r"^ArgumentError: refresh!: p\.model does not match" GeometricSolvers.refresh!(
                    pc, nothing, u0, u0, (; model = m_other, u_prev = u0, dt = T(0.1))
                )
                # The pencil is one-stage: one-stage methods step, GaussLegendreRK(s >= 2) is rejected
                f_tol = T === Float64 ? T(1e-12) : T(1e-5)
                for method in (ImplicitMidpoint(), DiscreteGradient(), GaussLegendreRK(1))
                    c_one = init_integrator(m, method, u0, T(0.05); f_abstol = f_tol,
                        linsolve = GMRES(; flexible = true, preconditioner = ChaconPreconditioner(m)))
                    u_one = copy(u0)
                    @test step!(u_one, c_one).code == GeometricSolvers.SUCCESS
                    @test u_one != u0
                end
                for s in (2, 3)
                    c_multi = init_integrator(m, GaussLegendreRK(s), u0, T(0.05);
                        linsolve = GMRES(; flexible = true, preconditioner = ChaconPreconditioner(m)))
                    @test_throws Regex("^ArgumentError: refresh!: ChaconPreconditioner supports ImplicitMidpoint, DiscreteGradient and GaussLegendreRK\\(1\\), got GaussLegendreRK\\($s\\)") step!(
                        copy(u0), c_multi)
                end
                # GaussLegendreRK(1) linearises at its stage x, which is the midpoint itself;
                # ImplicitMidpoint linearises at (u_prev + x) / 2
                u_alt = convert(T, 2) .* u0
                v_r = convert.(T, randn(MersenneTwister(2024), n))
                c_rk1 = init_integrator(m, GaussLegendreRK(1), u0, one(T))
                c_im = init_integrator(m, ImplicitMidpoint(), u0, one(T))
                z_lin = map((c_rk1.params, c_im.params,
                    (; model = m, u_prev = u_alt, dt = one(T)))) do p_lin
                    pc_lin = ChaconPreconditioner(m)
                    GeometricSolvers.refresh!(pc_lin, nothing, u_alt, u_alt, p_lin)
                    GeometricSolvers.apply_preconditioner!(similar(v_r), pc_lin, v_r)
                end
                @test isapprox(z_lin[1], z_lin[3]; rtol = 8 * eps(T))
                @test !isapprox(z_lin[2], z_lin[3]; rtol = 8 * eps(T))
                for bad_dt in (zero(T), -T(0.1), T(NaN), T(Inf), true, nextfloat(zero(T)))
                    @test_throws r"^ArgumentError: refresh!: dt" GeometricSolvers.refresh!(
                        pc, nothing, u0, u0, (; model = m, u_prev = u0, dt = bad_dt)
                    )
                end
                if T === Float32
                    @test_throws r"^ArgumentError: refresh!: dt" GeometricSolvers.refresh!(
                        pc, nothing, u0, u0, (; model = m, u_prev = u0, dt = 1e-50)
                    )
                    @test_throws r"^ArgumentError: refresh!: dt" GeometricSolvers.refresh!(
                        pc, nothing, u0, u0, (; model = m, u_prev = u0, dt = 1e40)
                    )
                end
                @test_throws r"^DimensionMismatch: refresh!: x has length" GeometricSolvers.refresh!(
                    pc, nothing, zeros(T, n + 1), u0, p_good
                )
                @test_throws r"^DimensionMismatch: refresh!: u_prev has length" GeometricSolvers.refresh!(
                    pc, nothing, u0, u0, (;
                        model = m, u_prev = zeros(T, n - 1), dt = T(0.1))
                )
                @test_throws r"^ArgumentError: refresh!: x must use 1-based indexing" GeometricSolvers.refresh!(
                    pc, nothing, _OffsetVec(copy(u0)), u0, p_good
                )
                @test_throws r"^ArgumentError: refresh!: u_prev must use 1-based indexing" GeometricSolvers.refresh!(
                    pc, nothing, u0, u0,
                    (;
                        model = m, u_prev = _OffsetVec(copy(u0)), dt = T(0.1))
                )
                @test_throws r"^ArgumentError: refresh!: x element type" GeometricSolvers.refresh!(
                    pc, nothing, zeros(otherT, n), u0, p_good
                )
                @test_throws r"^ArgumentError: refresh!: u_prev element type" GeometricSolvers.refresh!(
                    pc, nothing, u0, u0, (;
                        model = m, u_prev = zeros(otherT, n), dt = T(0.1))
                )

                # Workspace aliasing guards in refresh! do not mutate u_mid or cached state
                u_mid_before = copy(pc.work.u_mid)
                @test_throws r"^ArgumentError: refresh!: x must not alias preconditioner workspace$" GeometricSolvers.refresh!(
                    pc, nothing, pc.work.u_mid, u0, p_good
                )
                @test_throws r"^ArgumentError: refresh!: x must not alias preconditioner workspace$" GeometricSolvers.refresh!(
                    pc, nothing, view(pc.work.u_mid, 1:n), u0, p_good
                )
                @test pc.work.u_mid == u_mid_before
                @test_throws r"^ArgumentError: refresh!: u_prev must not alias preconditioner workspace$" GeometricSolvers.refresh!(
                    pc, nothing, u0, u0, (;
                        model = m, u_prev = pc.work.u_mid, dt = T(0.1))
                )
                @test_throws r"^ArgumentError: refresh!: u_prev must not alias preconditioner workspace$" GeometricSolvers.refresh!(
                    pc, nothing, u0, u0,
                    (;
                        model = m, u_prev = view(pc.work.u_mid, 1:n), dt = T(0.1))
                )
                @test pc.work.u_mid == u_mid_before

                # Cached state still matches z_ref after failed refresh! calls
                z_after = similar(v)
                GeometricSolvers.apply_preconditioner!(z_after, pc, v)
                @test z_after == z_ref

                # apply_preconditioner! structural guards run before mutating z
                fill!(z, T(9.5))
                @test_throws r"^DimensionMismatch: apply_preconditioner!: z has length" GeometricSolvers.apply_preconditioner!(
                    zeros(T, n - 1), pc, v
                )
                @test_throws r"^DimensionMismatch: apply_preconditioner!: v has length" GeometricSolvers.apply_preconditioner!(
                    z, pc, zeros(T, n + 1)
                )
                @test all(==(T(9.5)), z)
                @test_throws r"^ArgumentError: apply_preconditioner!: z must use 1-based indexing" GeometricSolvers.apply_preconditioner!(
                    _OffsetVec(copy(z)), pc, v
                )
                @test_throws r"^ArgumentError: apply_preconditioner!: v must use 1-based indexing" GeometricSolvers.apply_preconditioner!(
                    z, pc, _OffsetVec(copy(v))
                )
                @test all(==(T(9.5)), z)
                @test_throws r"^ArgumentError: apply_preconditioner!: z element type" GeometricSolvers.apply_preconditioner!(
                    zeros(otherT, n), pc, v
                )
                @test_throws r"^ArgumentError: apply_preconditioner!: v element type" GeometricSolvers.apply_preconditioner!(
                    z, pc, zeros(otherT, n)
                )
                @test all(==(T(9.5)), z)
            end

            fill!(z, T(9.5))
            @test_throws r"^ArgumentError: apply_preconditioner!: z must not alias v" GeometricSolvers.apply_preconditioner!(
                z, pc, z
            )
            @test all(==(T(9.5)), z)

            buf2 = zeros(T, 2n)
            buf2[1:n] .= T(3.25)
            v_ov = @view buf2[2:(n + 1)]
            z_ov = @view buf2[1:n]
            @test_throws r"^ArgumentError: apply_preconditioner!: z must not alias v" GeometricSolvers.apply_preconditioner!(
                z_ov, pc, v_ov
            )
            @test all(==(T(3.25)), z_ov)

            # Non-overlapping SubArray views of same parent succeed
            z_disj = @view buf2[1:n]
            v_disj = @view buf2[(n + 1):(2n)]
            v_disj .= v
            @test GeometricSolvers.apply_preconditioner!(z_disj, pc, v_disj) === z_disj
            @test z_disj == z_ref

            # Scratch isolation: model.work must never be modified by refresh! or apply_preconditioner!
            sentinel = T(12345.625)
            for fname in fieldnames(typeof(m.work))
                fill!(getfield(m.work, fname), sentinel)
            end
            GeometricSolvers.refresh!(pc, nothing, u0, u0, p_good)
            GeometricSolvers.apply_preconditioner!(z, pc, v)
            for fname in fieldnames(typeof(m.work))
                @test all(x -> x === sentinel, getfield(m.work, fname))
            end
        end
    end
end

@testset "Zero-RHS, zero-inner-RHS, non-finite, and scale guards" begin
    for T in (Float64, Float32)
        B = BSplineBasis(UniformMesh(6, zero(T) .. T(2π)), 2, Periodic()) ⊗
            BSplineBasis(UniformMesh(6, zero(T) .. T(2π)), 2, Periodic())
        fs = FieldSpace(B)
        for form in (:reduced, :coupled), de in (zero(T), T(0.2))

            m = ReducedMHD(fs; de = de, formulation = form)
            pc = ChaconPreconditioner(m)
            n = state_length(m)
            u_zero = zeros(T, n)
            p0 = (; model = m, u_prev = u_zero, dt = T(0.1))
            GeometricSolvers.refresh!(pc, nothing, u_zero, u_zero, p0)

            # Outer zero-RHS guard (including -0.0 and NaN-poisoned output z)
            v0 = fill(-zero(T), n)
            z = fill(T(NaN), n)
            @test GeometricSolvers.apply_preconditioner!(z, pc, v0) === z
            @test all(iszero, z)
            @test all(isfinite, z)
            @test pc.last_cg_iters == 0

            # Nonzero v producing zero inner CG RHS: psi_mid == 0, v_omega != 0, v_psi_bar == 0
            # Tests inner-CG zero-RHS guard past the outer v == 0 guard.
            v_zero_cg = zeros(T, n)
            lay = layout(m)
            vf = view(v_zero_cg, 1:length(lay))
            v_ω = field_view(vf, lay, :omega)
            for idx in eachindex(v_ω)
                v_ω[idx] = sin(T(idx) * T(0.7)) + T(0.5)
            end
            fill!(z, T(NaN))
            GeometricSolvers.apply_preconditioner!(z, pc, v_zero_cg)
            @test all(isfinite, z)
            @test norm(z) > zero(T)
            @test pc.last_cg_iters == 0
            zf = view(z, 1:length(lay))
            ψ_key = form === :reduced ? :psi_bar : :psi
            @test all(iszero, field_view(zf, lay, ψ_key))

            # Same check with nonzero phi_mid and zero psi_mid
            u_phi_only = zeros(T, n)
            uf_po = view(u_phi_only, 1:length(lay))
            ω_po = field_view(uf_po, lay, :omega)
            for j in axes(ω_po, 2), i in axes(ω_po, 1)

                ω_po[i, j] = cos(T(2π) * T(i - 1) / T(size(ω_po, 1)))
            end
            project_constraints!(u_phi_only, m)
            GeometricSolvers.refresh!(
                pc, nothing, u_phi_only, u_phi_only,
                (; model = m, u_prev = u_phi_only, dt = T(0.1))
            )
            fill!(z, T(NaN))
            GeometricSolvers.apply_preconditioner!(z, pc, v_zero_cg)
            @test all(isfinite, z)
            @test norm(z) > zero(T)
            @test pc.last_cg_iters == 0
            @test all(iszero, field_view(zf, lay, ψ_key))

            # Non-finite v guard: NaN, +Inf, -Inf return NaN immediately without looping
            for bad_val in (T(NaN), T(Inf), -T(Inf))
                for pos in (1, n ÷ 2, n)
                    v_bad = ones(T, n)
                    v_bad[pos] = bad_val
                    fill!(z, zero(T))
                    GeometricSolvers.apply_preconditioner!(z, pc, v_bad)
                    @test all(isnan, z)
                    @test pc.last_cg_iters == 0
                end
            end

            # Linearity across extreme scales without overflow/underflow in inner PCG
            u_bg = _make_rmhd_ic(m)
            GeometricSolvers.refresh!(
                pc, nothing, u_bg, u_bg, (; model = m, u_prev = u_bg, dt = T(0.1))
            )
            rng = MersenneTwister(42)
            v_unit = randn(rng, T, n)
            v_unit ./= norm(v_unit)
            z_unit = similar(v_unit)
            GeometricSolvers.apply_preconditioner!(z_unit, pc, v_unit)
            @test all(isfinite, z_unit)
            for k in -8:4:8
                s = T(10)^k
                z_s = similar(v_unit)
                GeometricSolvers.apply_preconditioner!(z_s, pc, s .* v_unit)
                @test all(isfinite, z_s)
                @test isapprox(z_s ./ s, z_unit; rtol = T(256) * eps(T))
            end

            # Overflow-safe midpoint in refresh! (u_prev + x would overflow floatmax(T))
            big_val = floatmax(T) * T(0.75)
            x_big = fill(big_val, n)
            GeometricSolvers.refresh!(
                pc, nothing, x_big, x_big, (; model = m, u_prev = x_big, dt = T(0.1))
            )
            @test all(isfinite, pc.work.u_mid)
            # Outer zero-RHS guard exits immediately even when background fields overflowed
            fill!(z, T(NaN))
            GeometricSolvers.apply_preconditioner!(z, pc, zeros(T, n))
            @test all(iszero, z)
            @test all(isfinite, z)
        end
    end
end

@testset "Coupled nontrivial-background Jacobian residual and periodic mean deflation" begin
    for T in (Float64, Float32)
        B_per = BSplineBasis(UniformMesh(6, zero(T) .. T(2π)), 2, Periodic()) ⊗
                BSplineBasis(UniformMesh(6, zero(T) .. T(2π)), 2, Periodic())
        B_dir = BSplineBasis(UniformMesh(6, zero(T) .. T(2π)), 2, Dirichlet()) ⊗
                BSplineBasis(UniformMesh(6, zero(T) .. T(2π)), 2, Dirichlet())
        kx = T(2π) .* T[0.0, 0.18, 0.45, 0.74, 1.0]
        ky = T(2π) .* T[0.0, 0.22, 0.55, 0.82, 1.0]
        B_grd = BSplineBasis(GeneralMesh(kx), 2, Periodic()) ⊗
                BSplineBasis(GeneralMesh(ky), 2, Periodic())

        # Nontrivial-background coupled Jacobian-residual checks
        for B in (B_per, B_dir)
            fs = FieldSpace(B)
            nx, ny = size(fs)
            g = [sin(T(2π) * T(i - 1) / T(nx)) * cos(T(2π) * T(j - 1) / T(ny)) +
                 T(0.4) * cos(T(2π) * T(2 * (i - 1)) / T(nx) - T(2π) * T(j - 1) / T(ny)) +
                 T(0.25) * sin(T(π) * T(i) / T(nx + 1)) * sin(T(π) * T(j) / T(ny + 1))
                 for i in 1:nx, j in 1:ny]
            bg = [cos(T(2π) * T(i - 1) / T(nx)) + T(0.7) * sin(T(2π) * T(j - 1) / T(ny)) +
                  T(0.3) * sin(T(2π) * T(i - 1) / T(nx) + T(2π) * T(j - 1) / T(ny)) +
                  T(0.5) * sin(T(π) * T(i) / T(nx + 1)) * sin(T(π) * T(j) / T(ny + 1))
                  for i in 1:nx, j in 1:ny]

            m0 = ReducedMHD(fs; de = zero(T), formulation = :coupled)
            lay = layout(m0)
            n = state_length(m0)
            pc0 = ChaconPreconditioner(m0; jacobi_iters = 3, cg_maxiter = 10, cg_rtol = T(1e-6))
            c_small = T(1e-3)
            dt_small = T(2) * c_small
            mz = Vector{T}(undef, n)
            jz = Vector{T}(undef, n)

            # 1. Nontrivial phi_mid with v_omega = -g, v_phi = -c * g isolates c * R(phi_mid, M^-1 * vphi_tilde)
            u_phi = zeros(T, n)
            field_view(view(u_phi, 1:length(lay)), lay, :phi) .= bg
            v_phi_case = zeros(T, n)
            field_view(view(v_phi_case, 1:length(lay)), lay, :omega) .= .-g
            field_view(view(v_phi_case, 1:length(lay)), lay, :phi) .= .-c_small .* g
            GeometricSolvers.refresh!(
                pc0, nothing, u_phi, u_phi, (; model = m0, u_prev = u_phi, dt = dt_small)
            )
            z_phi_case = similar(v_phi_case)
            GeometricSolvers.apply_preconditioner!(z_phi_case, pc0, v_phi_case)
            @test eltype(z_phi_case) === T
            mass_apply!(mz, m0, z_phi_case)
            jvp!(jz, m0, u_phi, z_phi_case)
            phi_tol = T === Float64 ? 1e-5 : 1.0f-4
            @test norm(mz .- c_small .* jz .- v_phi_case) / norm(v_phi_case) <= phi_tol

            # 2. Nontrivial psi_mid with v = (0, 0, 0, c * g) isolates c * R(psi_mid, M^-1 * vj_tilde)
            u_psi = zeros(T, n)
            field_view(view(u_psi, 1:length(lay)), lay, :psi) .= bg
            v_psi_case = zeros(T, n)
            field_view(view(v_psi_case, 1:length(lay)), lay, :j) .= c_small .* g
            GeometricSolvers.refresh!(
                pc0, nothing, u_psi, u_psi, (; model = m0, u_prev = u_psi, dt = dt_small)
            )
            z_psi_case = similar(v_psi_case)
            GeometricSolvers.apply_preconditioner!(z_psi_case, pc0, v_psi_case)
            @test eltype(z_psi_case) === T
            mass_apply!(mz, m0, z_psi_case)
            jvp!(jz, m0, u_psi, z_psi_case)
            @test norm(mz .- c_small .* jz .- v_psi_case) / norm(v_psi_case) < T(0.4)

            # 3. Inertial coupled (de = 0.5, jacobi_iters = 3) with nontrivial phi_mid and v_j = c * g
            #    isolates +vj_tilde inside the Jacobi dpsi_bar update
            m_de = ReducedMHD(fs; de = T(0.5), formulation = :coupled)
            pc_de = ChaconPreconditioner(
                m_de; jacobi_iters = 3, cg_maxiter = 10, cg_rtol = T(1e-6)
            )
            c_de = T(0.05)
            dt_de = T(2) * c_de
            v_de_case = zeros(T, n)
            field_view(view(v_de_case, 1:length(lay)), lay, :j) .= c_de .* g
            GeometricSolvers.refresh!(
                pc_de, nothing, u_phi, u_phi, (; model = m_de, u_prev = u_phi, dt = dt_de)
            )
            z_de_case = similar(v_de_case)
            GeometricSolvers.apply_preconditioner!(z_de_case, pc_de, v_de_case)
            @test eltype(z_de_case) === T
            mass_apply!(mz, m_de, z_de_case)
            jvp!(jz, m_de, u_phi, z_de_case)
            r_de = mz .- c_de .* jz .- v_de_case
            r_de_psi = field_view(view(r_de, 1:length(lay)), lay, :psi)
            @test norm(r_de_psi) / norm(v_de_case) <= T(256) * eps(T)
        end

        # Direct periodic mean deflation check in _apply_stiffness_defl!
        for B in (B_per, B_grd)
            fs = FieldSpace(B)
            m = ReducedMHD(fs; de = T(0.2), formulation = :reduced)
            nx, ny = size(fs)
            u_osc = [cos(T(2π) * T(i - 1) / T(nx)) for i in 1:nx, j in 1:ny]
            offset = T === Float64 ? T(1e10) : T(1.0f4)
            u_shift = u_osc .+ offset
            u_rem = u_shift .- offset
            out_ref = similar(u_osc)
            out_defl = similar(u_osc)
            tmp = similar(u_osc)
            defl = similar(u_osc)
            Magnetohydrodynamics._apply_stiffness!(
                out_ref, tmp, m.M1, m.K1, m.M2T, m.K2T, u_rem
            )
            Magnetohydrodynamics._apply_stiffness_defl!(out_defl, tmp, defl, m, u_shift)
            @test eltype(out_defl) === T
            @test norm(out_defl - out_ref) / norm(out_ref) <= T(64) * eps(T)
        end

        # Dirichlet _apply_stiffness_defl! must not subtract the mean
        fs_dir = FieldSpace(B_dir)
        m_dir = ReducedMHD(fs_dir; de = T(0.2), formulation = :reduced)
        nx_d, ny_d = size(fs_dir)
        u_dir = [one(T) +
                 T(0.3) * sin(T(π) * T(i) / T(nx_d + 1)) * sin(T(π) * T(j) / T(ny_d + 1))
                 for i in 1:nx_d, j in 1:ny_d]
        out_dir_ref = similar(u_dir)
        out_dir_defl = similar(u_dir)
        tmp_d = similar(u_dir)
        defl_d = similar(u_dir)
        Magnetohydrodynamics._apply_stiffness!(
            out_dir_ref, tmp_d, m_dir.M1, m_dir.K1, m_dir.M2T, m_dir.K2T, u_dir
        )
        Magnetohydrodynamics._apply_stiffness_defl!(
            out_dir_defl, tmp_d, defl_d, m_dir, u_dir)
        @test eltype(out_dir_defl) === T
        @test norm(out_dir_defl - out_dir_ref) / norm(out_dir_ref) <= T(8) * eps(T)
    end
end

@testset "Zero-background exact Jacobian inverse and 1-iteration inner PCG" begin
    rng = MersenneTwister(2026)
    for T in (Float64, Float32)
        tol = T(256) * eps(T)
        kx = T(2π) .* T[0.0, 0.18, 0.45, 0.74, 1.0]
        ky = T(2π) .* T[0.0, 0.22, 0.55, 0.82, 1.0]
        bases = (
            (
                "uniform periodic",
                BSplineBasis(UniformMesh(4, zero(T) .. T(2π)), 2, Periodic()) ⊗
                BSplineBasis(UniformMesh(5, zero(T) .. T(2π)), 3, Periodic())
            ),
            (
                "graded periodic",
                BSplineBasis(GeneralMesh(kx), 2, Periodic()) ⊗
                BSplineBasis(GeneralMesh(ky), 2, Periodic())
            ),
            (
                "uniform Dirichlet",
                BSplineBasis(UniformMesh(4, zero(T) .. T(2π)), 2, Dirichlet()) ⊗
                BSplineBasis(UniformMesh(5, zero(T) .. T(7)), 3, Dirichlet())
            ),
            (
                "graded Dirichlet",
                BSplineBasis(GeneralMesh(kx), 2, Dirichlet()) ⊗
                BSplineBasis(GeneralMesh(ky), 2, Dirichlet())
            )
        )

        for (label, B) in bases
            fs = FieldSpace(B)
            for form in (:reduced, :coupled), de in (zero(T), T(0.2))

                m = ReducedMHD(fs; de = de, formulation = form)
                pc = ChaconPreconditioner(m)
                n = state_length(m)
                u_zero = zeros(T, n)
                dt = T(0.17)
                GeometricSolvers.refresh!(
                    pc, nothing, u_zero, u_zero, (; model = m, u_prev = u_zero, dt = dt)
                )

                # Include nonzero mean offset so constant vorticity, delta_lambda, and mean(delta_phi)
                # are all exercised.
                V = randn(rng, T, n, 3) .+ T(1.25)
                v_vec = Vector{T}(V[:, 2])
                v_sub = @view V[:, 2]

                J = _build_dense_midpoint_jacobian(m, u_zero, dt)
                # Wider-precision reference avoids Float32 dense-LU amplification on high-cond J.
                z_exact = T.(Float64.(J) \ Float64.(v_vec))

                for v_in in (v_vec, v_sub)
                    z = similar(v_vec)
                    GeometricSolvers.apply_preconditioner!(z, pc, v_in)
                    @test eltype(z) === T
                    @test pc.last_cg_iters == 1
                    @test norm(z - z_exact) / norm(z_exact) <= tol

                    # Per-block accuracy checks
                    lay = layout(m)
                    zf = view(z, 1:length(lay))
                    ef = view(z_exact, 1:length(lay))
                    if form === :reduced
                        for key in (:omega, :psi_bar)
                            zb = field_view(zf, lay, key)
                            eb = field_view(ef, lay, key)
                            @test norm(zb - eb) / norm(eb) <= tol
                        end
                    else
                        for key in (:omega, :psi, :phi, :j)
                            zb = field_view(zf, lay, key)
                            eb = field_view(ef, lay, key)
                            @test norm(zb - eb) / norm(eb) <= tol
                        end
                        if m.gauge
                            @test abs(z[end] - z_exact[end]) / abs(z_exact[end]) <= tol
                            φ_mean_z = dot(m.iota, field_view(zf, lay, :phi)) / m.area
                            φ_mean_e = dot(m.iota, field_view(ef, lay, :phi)) / m.area
                            @test abs(φ_mean_z - φ_mean_e) / abs(φ_mean_e) <= tol
                        end
                    end
                end
            end
        end
    end
end

@testset "Zero-allocation apply_preconditioner! (Vector and SubArray)" begin
    if Base.JLOptions().check_bounds != 1
        # Control proves the allocation barrier detects heap allocations.
        @test _alloc_ctrl(collect, zeros(Float64, 16)) > 0

        for T in (Float64, Float32)
            B_per = BSplineBasis(UniformMesh(8, zero(T) .. T(2π)), 2, Periodic()) ⊗
                    BSplineBasis(UniformMesh(8, zero(T) .. T(2π)), 2, Periodic())
            B_dir = BSplineBasis(UniformMesh(8, zero(T) .. one(T)), 2, Dirichlet()) ⊗
                    BSplineBasis(UniformMesh(8, zero(T) .. one(T)), 2, Dirichlet())
            for B in (B_per, B_dir), form in (:reduced, :coupled), de in (zero(T), T(0.2))
                m = ReducedMHD(FieldSpace(B); de = de, formulation = form)
                pc = ChaconPreconditioner(m)
                u0 = _make_rmhd_ic(m; periodic_ic = (B === B_per))
                GeometricSolvers.refresh!(
                    pc, nothing, u0, u0, (; model = m, u_prev = u0, dt = T(0.05))
                )
                n = state_length(m)
                V = ones(T, n, 3)
                for j in 1:3, i in 1:n

                    V[i, j] = sin(T(i) * T(0.3) + T(j))
                end
                v_vec = Vector{T}(V[:, 2])
                v_sub = @view V[:, 2]
                z = zeros(T, n)
                @test _alloc_pc(GeometricSolvers.apply_preconditioner!, z, pc, v_vec) == 0
                @test _alloc_pc(GeometricSolvers.apply_preconditioner!, z, pc, v_sub) == 0
            end
        end
    else
        # Skipped where a run forces --check-bounds=yes.
        @test true
    end
end

@testset "Preconditioned ImplicitMidpoint root and invariant equivalence" begin
    for T in (Float64, Float32)
        f_abstol = T === Float64 ? 1e-13 : 1.0f-5
        root_tol = T === Float64 ? 1e-11 : 1.0f-4
        inv_tol = T === Float64 ? 1e-11 : 1.0f-4

        B_per = BSplineBasis(UniformMesh(6, zero(T) .. T(2π)), 2, Periodic()) ⊗
                BSplineBasis(UniformMesh(6, zero(T) .. T(2π)), 2, Periodic())
        B_dir = BSplineBasis(UniformMesh(6, zero(T) .. T(2π)), 2, Dirichlet()) ⊗
                BSplineBasis(UniformMesh(6, zero(T) .. T(2π)), 2, Dirichlet())

        for (B, is_per) in ((B_per, true), (B_dir, false)),
            form in (:reduced, :coupled),
            de in (zero(T), T(0.2))
            m = ReducedMHD(FieldSpace(B); de = de, formulation = form)
            u0 = _make_rmhd_ic(m; amp_omega = T(0.5), amp_psi = T(0.6), periodic_ic = is_per)
            dt = T(0.05)

            ls_unpc = GMRES(;
                maxiter = 300,
                restart = 100,
                flexible = true,
                forcing = EisenstatWalkerChoice2()
            )
            pc = ChaconPreconditioner(m)
            ls_pc = GMRES(;
                maxiter = 100,
                restart = 50,
                flexible = true,
                forcing = EisenstatWalkerChoice2(),
                preconditioner = pc
            )

            c_unpc = init_integrator(
                m, ImplicitMidpoint(), u0, dt; linsolve = ls_unpc, f_abstol = f_abstol
            )
            c_pc = init_integrator(
                m, ImplicitMidpoint(), u0, dt; linsolve = ls_pc, f_abstol = f_abstol
            )

            res_unpc = integrate!(c_unpc, 2)
            res_pc = integrate!(c_pc, 2)
            @test res_unpc.converged
            @test res_pc.converged
            @test eltype(c_pc.u) === T

            @test norm(c_pc.u - c_unpc.u) / max(one(T), norm(c_unpc.u)) <= root_tol

            inv0 = invariants(m, u0)
            inv_unpc = invariants(m, c_unpc.u)
            inv_pc = invariants(m, c_pc.u)
            conserved_keys = is_per ?
                             (
                :energy, :magnetic_helicity, :psi_l2, :cross_helicity, :circulation) :
                             (:energy, :psi_l2, :cross_helicity)
            for key in (:energy, :magnetic_helicity, :psi_l2, :cross_helicity, :circulation)
                v0 = getfield(inv0, key)
                vu = getfield(inv_unpc, key)
                vp = getfield(inv_pc, key)
                scale = max(one(T), abs(v0))
                @test abs(vp - vu) / scale <= inv_tol
                if key in conserved_keys
                    @test abs(vp - v0) / scale <= inv_tol
                end
            end
        end
    end
end

@testset "Stiff 64x64 iteration reduction and 32^2 -> 64^2 -> 128^2 mesh-independent scaling" begin
    # 1. Stiff 64x64 (p = 3, dt = 0.05) >= 3x jvp_calls reduction for Ideal (de = 0, large Alfven CFL)
    #    and Inertial (de = 0.2, stiff reconnection), plus convergence on both :reduced and :coupled.
    B64 = BSplineBasis(UniformMesh(64, 0.0 .. 2π), 3, Periodic()) ⊗
          BSplineBasis(UniformMesh(64, 0.0 .. 2π), 3, Periodic())
    fs64 = FieldSpace(B64)
    dt = 0.05

    for (de, amp_psi, amp_omega) in ((0.0, 4.0, 1.0), (0.2, 4.0, 1.0))
        m_red = ReducedMHD(fs64; de = de, formulation = :reduced)
        u0_red = _make_stiff_ic(m_red; amp_psi = amp_psi, amp_omega = amp_omega)

        ls_unpc = GMRES(;
            maxiter = 500,
            restart = 100,
            flexible = true,
            forcing = EisenstatWalkerChoice2()
        )
        pc_red = ChaconPreconditioner(m_red)
        ls_pc_red = GMRES(;
            maxiter = 100,
            restart = 50,
            flexible = true,
            forcing = EisenstatWalkerChoice2(),
            preconditioner = pc_red
        )

        c_unpc = init_integrator(
            m_red, ImplicitMidpoint(), u0_red, dt;
            linsolve = ls_unpc, f_abstol = 1e-10, max_iterations = 15
        )
        c_pc_red = init_integrator(
            m_red, ImplicitMidpoint(), u0_red, dt;
            linsolve = ls_pc_red, f_abstol = 1e-10, max_iterations = 15
        )

        st_unpc = step!(c_unpc)
        st_pc_red = step!(c_pc_red)
        @test st_unpc.code == SUCCESS
        @test st_pc_red.code == SUCCESS

        jvp_unpc = Int(jvp_calls(c_unpc.solver))
        jvp_pc_red = Int(jvp_calls(c_pc_red.solver))
        @test jvp_pc_red > 0
        @test jvp_unpc >= 3 * jvp_pc_red
        @test norm(c_pc_red.u - c_unpc.u) / max(1.0, norm(c_unpc.u)) <= 1e-8

        # Preconditioned :coupled succeeds cleanly on the same 64x64 stiff problem
        m_cpl = ReducedMHD(fs64; de = de, formulation = :coupled)
        u0_cpl = _make_stiff_ic(m_cpl; amp_psi = amp_psi, amp_omega = amp_omega)
        pc_cpl = ChaconPreconditioner(m_cpl)
        ls_pc_cpl = GMRES(;
            maxiter = 100,
            restart = 50,
            flexible = true,
            forcing = EisenstatWalkerChoice2(),
            preconditioner = pc_cpl
        )
        c_pc_cpl = init_integrator(
            m_cpl, ImplicitMidpoint(), u0_cpl, dt;
            linsolve = ls_pc_cpl, f_abstol = 1e-10, max_iterations = 15
        )
        st_pc_cpl = step!(c_pc_cpl)
        @test st_pc_cpl.code == SUCCESS
        @test Int(jvp_calls(c_pc_cpl.solver)) > 0
        @test jvp_unpc >= 3 * Int(jvp_calls(c_pc_cpl.solver))
    end

    # 2. Direct unpreconditioned vs preconditioned :coupled comparison at 32x32 (p = 3, dt = 0.05)
    B32 = BSplineBasis(UniformMesh(32, 0.0 .. 2π), 3, Periodic()) ⊗
          BSplineBasis(UniformMesh(32, 0.0 .. 2π), 3, Periodic())
    fs32 = FieldSpace(B32)
    for (de, amp_psi) in ((0.0, 2.0), (0.2, 4.0))
        m = ReducedMHD(fs32; de = de, formulation = :coupled)
        u0 = _make_stiff_ic(m; amp_psi = amp_psi, amp_omega = 1.0)
        ls_unpc = GMRES(;
            maxiter = 500, restart = 100, flexible = true, forcing = EisenstatWalkerChoice2()
        )
        pc = ChaconPreconditioner(m)
        ls_pc = GMRES(;
            maxiter = 100,
            restart = 50,
            flexible = true,
            forcing = EisenstatWalkerChoice2(),
            preconditioner = pc
        )
        c_unpc = init_integrator(
            m, ImplicitMidpoint(), u0, dt;
            linsolve = ls_unpc, f_abstol = 1e-10, max_iterations = 15
        )
        c_pc = init_integrator(
            m, ImplicitMidpoint(), u0, dt;
            linsolve = ls_pc, f_abstol = 1e-10, max_iterations = 15
        )
        st_unpc = step!(c_unpc)
        st_pc = step!(c_pc)
        @test st_unpc.code == SUCCESS
        @test st_pc.code == SUCCESS
        @test Int(jvp_calls(c_unpc.solver)) >= 3 * Int(jvp_calls(c_pc.solver))
        @test norm(c_pc.u - c_unpc.u) / max(1.0, norm(c_unpc.u)) <= 1e-8
    end

    # 3. Float32 stiff iteration reduction on 32x32 (p = 3, dt = 0.05f0)
    B32_f32 = BSplineBasis(UniformMesh(32, 0.0f0 .. Float32(2π)), 3, Periodic()) ⊗
              BSplineBasis(UniformMesh(32, 0.0f0 .. Float32(2π)), 3, Periodic())
    fs32_f32 = FieldSpace(B32_f32)
    for (de, form, amp_psi) in ((0.0f0, :reduced, 6.0f0), (0.2f0, :coupled, 4.0f0))
        m = ReducedMHD(fs32_f32; de = de, formulation = form)
        u0 = _make_stiff_ic(m; amp_psi = amp_psi, amp_omega = 1.0f0)
        ls_unpc = GMRES(;
            maxiter = 500, restart = 100, flexible = true, forcing = EisenstatWalkerChoice2()
        )
        pc = ChaconPreconditioner(m)
        ls_pc = GMRES(;
            maxiter = 100,
            restart = 50,
            flexible = true,
            forcing = EisenstatWalkerChoice2(),
            preconditioner = pc
        )
        c_unpc = init_integrator(
            m, ImplicitMidpoint(), u0, 0.05f0;
            linsolve = ls_unpc, f_abstol = 1.0f-4, max_iterations = 15
        )
        c_pc = init_integrator(
            m, ImplicitMidpoint(), u0, 0.05f0;
            linsolve = ls_pc, f_abstol = 1.0f-4, max_iterations = 15
        )
        st_unpc = step!(c_unpc)
        st_pc = step!(c_pc)
        @test st_unpc.code == SUCCESS
        @test st_pc.code == SUCCESS
        @test Int(jvp_calls(c_unpc.solver)) >= 3 * Int(jvp_calls(c_pc.solver))
    end

    # 4. Mesh-independent scaling across 32^2 -> 64^2 -> 128^2 (p = 3, dt = 0.05):
    #    average GMRES iterations per Newton step grow by < 1.5x per resolution doubling.
    for (de, amp_psi, amp_omega) in ((0.0, 2.0, 1.0), (0.2, 4.0, 1.0))
        avg_iters = Float64[]
        for N in (32, 64, 128)
            BN = BSplineBasis(UniformMesh(N, 0.0 .. 2π), 3, Periodic()) ⊗
                 BSplineBasis(UniformMesh(N, 0.0 .. 2π), 3, Periodic())
            m = ReducedMHD(FieldSpace(BN); de = de, formulation = :reduced)
            u0 = _make_stiff_ic(m; amp_psi = amp_psi, amp_omega = amp_omega)
            pc = ChaconPreconditioner(m)
            ls_pc = GMRES(;
                maxiter = 100,
                restart = 50,
                flexible = true,
                forcing = EisenstatWalkerChoice2(),
                preconditioner = pc
            )
            c_pc = init_integrator(
                m, ImplicitMidpoint(), u0, dt;
                linsolve = ls_pc, f_abstol = 1e-10, max_iterations = 15
            )
            st = step!(c_pc)
            @test st.code == SUCCESS
            @test st.iterations >= 1
            push!(avg_iters, Float64(jvp_calls(c_pc.solver)) / Float64(st.iterations))
        end
        @test avg_iters[2] < 1.5 * avg_iters[1]
        @test avg_iters[3] < 1.5 * avg_iters[2]
    end
end
