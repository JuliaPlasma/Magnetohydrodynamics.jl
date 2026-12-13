using Test
using LinearAlgebra
using SimpleSplines
using GeometricBase
using GeometricSolvers
using Magnetohydrodynamics

function _slope(hs::AbstractVector, errs::AbstractVector)
    x = log.(Float64.(hs))
    y = log.(Float64.(errs))
    xm = sum(x) / length(x)
    ym = sum(y) / length(y)
    return sum((x .- xm) .* (y .- ym)) / sum((x .- xm) .^ 2)
end

function _smooth_rmhd_ic(model::ReducedMHD{T}) where {T}
    fs = field_space(model)[:omega]
    lay = layout(model)
    u = zeros(T, state_length(model))
    ω0 = Matrix{T}(SimpleSplines.l2_projection(
        fs.quadrature, pt -> -cos(pt[1]) - cos(pt[2]) + T(0.3) * sin(pt[1] - pt[2])))
    ψ̄0 = Matrix{T}(SimpleSplines.l2_projection(
        fs.quadrature, pt -> cos(pt[2]) + T(0.5) * cos(2 * pt[1]) +
                             T(0.2) * sin(pt[1] + pt[2])))
    field_view(u, lay, :omega) .= ω0
    field_view(u, lay, :psi_bar) .= ψ̄0
    return u
end

# Continuous L2 error between spline state u_h on B_h and reference u_ref on B_ref,
# integrated on the reference TensorProductQuadrature nodes.
function _spline_l2_error(
        m_h::ReducedMHD{T}, u_h::Vector{T}, m_ref::ReducedMHD{T}, u_ref::Vector{T}
) where {T}
    fs_h = field_space(m_h)[:omega]
    fs_ref = field_space(m_ref)[:omega]
    B_h = SimpleSplines.basis(fs_h)
    B_ref = SimpleSplines.basis(fs_ref)
    lay_h = layout(m_h)
    lay_ref = layout(m_ref)

    ω_h = field_view(u_h, lay_h, :omega)
    ψ_h = field_view(u_h, lay_h, :psi_bar)
    ω_r = field_view(u_ref, lay_ref, :omega)
    ψ_r = field_view(u_ref, lay_ref, :psi_bar)

    qx, qy = SimpleSplines.quadratures(fs_ref.quadrature)
    xs = vec(SimpleSplines.quadrature_nodes(qx))
    ys = vec(SimpleSplines.quadrature_nodes(qy))
    wx = vec(SimpleSplines.quadrature_weights(qx))
    wy = vec(SimpleSplines.quadrature_weights(qy))

    # Evaluate 1D basis matrices on the reference quadrature nodes for fast O(N_q * p) evaluation
    bx_h, by_h = SimpleSplines.bases(B_h)
    bx_r, by_r = SimpleSplines.bases(B_ref)
    nx_h, ny_h = size(B_h)
    nx_r, ny_r = size(B_ref)

    Ex_h = Matrix{T}(undef, length(xs), nx_h)
    for j in 1:nx_h, i in eachindex(xs)

        Ex_h[i, j] = SimpleSplines.evaluate(bx_h, j, xs[i])
    end
    Ey_h = Matrix{T}(undef, length(ys), ny_h)
    for j in 1:ny_h, i in eachindex(ys)

        Ey_h[i, j] = SimpleSplines.evaluate(by_h, j, ys[i])
    end
    Ex_r = Matrix{T}(undef, length(xs), nx_r)
    for j in 1:nx_r, i in eachindex(xs)

        Ex_r[i, j] = SimpleSplines.evaluate(bx_r, j, xs[i])
    end
    Ey_r = Matrix{T}(undef, length(ys), ny_r)
    for j in 1:ny_r, i in eachindex(ys)

        Ey_r[i, j] = SimpleSplines.evaluate(by_r, j, ys[i])
    end

    dω = Ex_h * ω_h * transpose(Ey_h) .- Ex_r * ω_r * transpose(Ey_r)
    dψ = Ex_h * ψ_h * transpose(Ey_h) .- Ex_r * ψ_r * transpose(Ey_r)

    acc = zero(T)
    for j in eachindex(ys), i in eachindex(xs)

        w = wx[i] * wy[j]
        acc += w * (dω[i, j]^2 + dψ[i, j]^2)
    end
    return sqrt(acc)
end

@testset "Temporal convergence order 2s" begin
    # Float64: verify exact order 2s within 0.15 for ImplicitMidpoint and GaussLegendreRK(1:3)
    B = BSplineBasis(UniformMesh(6, 0.0 .. 2π), 2, Periodic()) ⊗
        BSplineBasis(UniformMesh(6, 0.0 .. 2π), 2, Periodic())
    fs = FieldSpace(B)
    m = ReducedMHD(fs; de = 0.0, formulation = :reduced)
    u0 = _smooth_rmhd_ic(m)
    Tf = 0.6

    # High-accuracy reference via GaussLegendreRK(3) at fine dt
    c_ref = init_integrator(
        m, GaussLegendreRK(3), u0, Tf / 60;
        f_abstol = 1e-14, predictor = HermiteExtrapolation())
    r_ref = integrate!(c_ref, 60)
    @test r_ref.converged === true
    u_ref = copy(c_ref.u)
    @test norm(u_ref .- u0) > 1e-2

    for (method, expected_order, step_counts) in (
        (ImplicitMidpoint(), 2.0, (6, 12, 24, 48)),
        (GaussLegendreRK(1), 2.0, (6, 12, 24, 48)),
        (GaussLegendreRK(2), 4.0, (4, 6, 8, 12)),
        (GaussLegendreRK(3), 6.0, (2, 3, 4, 6))
    )
        dts = [Tf / ns for ns in step_counts]
        errs = Float64[]
        for ns in step_counts
            dt = Tf / ns
            c = init_integrator(
                m, method, u0, dt; f_abstol = 1e-14, predictor = HermiteExtrapolation())
            res = integrate!(c, ns)
            @test res.converged === true
            @test eltype(c.u) === Float64
            push!(errs, norm(c.u .- u_ref) / norm(u_ref))
        end
        slope = _slope(dts, errs)
        @test abs(slope - expected_order) <= 0.15
    end

    # ImplicitMidpoint and GaussLegendreRK(1) agree to solver tolerance
    c_mp = init_integrator(m, ImplicitMidpoint(), u0, Tf / 12; f_abstol = 1e-14)
    c_g1 = init_integrator(m, GaussLegendreRK(1), u0, Tf / 12; f_abstol = 1e-14)
    integrate!(c_mp, 12)
    integrate!(c_g1, 12)
    @test norm(c_mp.u .- c_g1.u) <= 1e-12

    # Float32 temporal convergence (order 2s for ImplicitMidpoint and GaussLegendreRK(1:2)).
    # Compute the reference in Float64 on the identical Float32-widened domain so Float32
    # reference roundoff (~1e-6) does not contaminate the error norms.
    B32 = BSplineBasis(UniformMesh(6, 0.0f0 .. Float32(2π)), 2, Periodic()) ⊗
          BSplineBasis(UniformMesh(6, 0.0f0 .. Float32(2π)), 2, Periodic())
    fs32 = FieldSpace(B32)
    m32 = ReducedMHD(fs32; de = 0.0f0, formulation = :reduced)
    u0_32 = _smooth_rmhd_ic(m32)
    Tf32 = 2.0f0
    L32 = Float64(Float32(2π))
    B_ref32 = BSplineBasis(UniformMesh(6, 0.0 .. L32), 2, Periodic()) ⊗
              BSplineBasis(UniformMesh(6, 0.0 .. L32), 2, Periodic())
    m_ref32 = ReducedMHD(FieldSpace(B_ref32); de = 0.0, formulation = :reduced)
    c_ref32 = init_integrator(
        m_ref32, GaussLegendreRK(3), Float64.(u0_32), Float64(Tf32) / 80;
        f_abstol = 1e-14, predictor = HermiteExtrapolation())
    @test integrate!(c_ref32, 80).converged === true
    u_ref32 = copy(c_ref32.u)

    for (method, expected_order, step_counts) in (
        (ImplicitMidpoint(), 2.0, (8, 16, 32)),
        (GaussLegendreRK(1), 2.0, (8, 16, 32)),
        (GaussLegendreRK(2), 4.0, (6, 8, 10))
    )
        dts32 = [Tf32 / ns for ns in step_counts]
        errs32 = Float64[]
        for ns in step_counts
            c = init_integrator(
                m32, method, u0_32, Tf32 / ns;
                f_abstol = 1.0f-6, predictor = HermiteExtrapolation())
            res = integrate!(c, ns)
            @test res.converged === true
            @test eltype(c.u) === Float32
            push!(errs32, norm(Float64.(c.u) .- u_ref32) / norm(u_ref32))
        end
        slope32 = _slope(dts32, errs32)
        @test abs(slope32 - expected_order) <= 0.15
    end

    # GaussLegendreRK(3) reaches the Float32 error floor, about 1e-6 from the rounding of its
    # residual, before its 6th order shows in a slope: at 5, 6 and 7 steps the floor moves the
    # slope by up to 0.1. In Float32 it reproduces the Float64 run of the same steps to within
    # that floor instead; its order is tested in Float64 above.
    for ns in (5, 6, 7)
        c32 = init_integrator(
            m32, GaussLegendreRK(3), u0_32, Tf32 / ns;
            f_abstol = 1.0f-6, predictor = HermiteExtrapolation())
        @test integrate!(c32, ns).converged === true
        @test eltype(c32.u) === Float32
        c64 = init_integrator(
            m_ref32, GaussLegendreRK(3), Float64.(u0_32), Float64(Tf32) / ns;
            f_abstol = 1e-14, predictor = HermiteExtrapolation())
        @test integrate!(c64, ns).converged === true
        err32 = norm(Float64.(c32.u) .- u_ref32) / norm(u_ref32)
        err64 = norm(c64.u .- u_ref32) / norm(u_ref32)
        @test abs(err32 - err64) <= 10 * 1e-6
    end
end

@testset "Spatial L2 convergence order >= p + 1 - 0.15" begin
    Tf = 0.2
    nsteps = 8
    dt = Tf / nsteps
    Ns = (6, 8, 12, 16)
    N_ref = 32  # >= 2 * N_max

    for p in 1:4
        B_ref = BSplineBasis(UniformMesh(N_ref, 0.0 .. 2π), p, Periodic()) ⊗
                BSplineBasis(UniformMesh(N_ref, 0.0 .. 2π), p, Periodic())
        fs_ref = FieldSpace(B_ref)
        m_ref = ReducedMHD(fs_ref; de = 0.0, formulation = :reduced)
        u0_ref = _smooth_rmhd_ic(m_ref)
        c_ref = init_integrator(
            m_ref, GaussLegendreRK(3), u0_ref, dt;
            f_abstol = 1e-13, predictor = HermiteExtrapolation())
        @test integrate!(c_ref, nsteps).converged === true
        u_ref = copy(c_ref.u)

        hs = [2π / N for N in Ns]
        errs = Float64[]
        for N in Ns
            B_h = BSplineBasis(UniformMesh(N, 0.0 .. 2π), p, Periodic()) ⊗
                  BSplineBasis(UniformMesh(N, 0.0 .. 2π), p, Periodic())
            fs_h = FieldSpace(B_h)
            m_h = ReducedMHD(fs_h; de = 0.0, formulation = :reduced)
            u0_h = _smooth_rmhd_ic(m_h)
            c_h = init_integrator(
                m_h, GaussLegendreRK(3), u0_h, dt;
                f_abstol = 1e-13, predictor = HermiteExtrapolation())
            res_h = integrate!(c_h, nsteps)
            @test res_h.converged === true
            @test eltype(c_h.u) === Float64
            push!(errs, _spline_l2_error(m_h, c_h.u, m_ref, u_ref))
        end
        slope = _slope(hs, errs)
        @test slope >= (p + 1) - 0.15
    end

    # Float32 spatial convergence for p in (1, 2, 3, 4)
    Tf32 = 0.2f0
    dt32 = Tf32 / 6
    Ns32 = (6, 8, 12)
    N_ref32 = 24
    for p in (1, 2, 3, 4)
        B_ref = BSplineBasis(UniformMesh(N_ref32, 0.0f0 .. Float32(2π)), p, Periodic()) ⊗
                BSplineBasis(UniformMesh(N_ref32, 0.0f0 .. Float32(2π)), p, Periodic())
        fs_ref = FieldSpace(B_ref)
        m_ref = ReducedMHD(fs_ref; de = 0.0f0, formulation = :reduced)
        u0_ref = _smooth_rmhd_ic(m_ref)
        c_ref = init_integrator(
            m_ref, GaussLegendreRK(3), u0_ref, dt32;
            f_abstol = 1.0f-5, predictor = HermiteExtrapolation())
        @test integrate!(c_ref, 6).converged === true
        u_ref = copy(c_ref.u)

        hs32 = [Float32(2π) / N for N in Ns32]
        errs32 = Float32[]
        for N in Ns32
            B_h = BSplineBasis(UniformMesh(N, 0.0f0 .. Float32(2π)), p, Periodic()) ⊗
                  BSplineBasis(UniformMesh(N, 0.0f0 .. Float32(2π)), p, Periodic())
            fs_h = FieldSpace(B_h)
            m_h = ReducedMHD(fs_h; de = 0.0f0, formulation = :reduced)
            u0_h = _smooth_rmhd_ic(m_h)
            c_h = init_integrator(
                m_h, GaussLegendreRK(3), u0_h, dt32;
                f_abstol = 1.0f-5, predictor = HermiteExtrapolation())
            res_h = integrate!(c_h, 6)
            @test res_h.converged === true
            @test eltype(c_h.u) === Float32
            push!(errs32, _spline_l2_error(m_h, c_h.u, m_ref, u_ref))
        end
        slope32 = _slope(hs32, errs32)
        @test slope32 >= (p + 1) - 0.15
    end
end
