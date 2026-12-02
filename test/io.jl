using GeometricBase
using GeometricSolvers
using HDF5
using LinearAlgebra
using Magnetohydrodynamics
using SimpleSplines
using Test

@testset "FieldSpace HDF5 roundtrip across meshes, BCs, lift, and weight" begin
    mktempdir() do dir
        for T in (Float64, Float32)
            cases = [
                ("uniform_periodic",
                    BSplineBasis(UniformMesh{T}(6, (zero(T), T(2π))), 3, Periodic()) ⊗
                    BSplineBasis(UniformMesh{T}(7, (T(-1), T(1))), 2, Periodic()),
                    (4, 3), (3, 2), nothing, nothing),
                ("graded_dirichlet_free",
                    BSplineBasis(GradedMesh{T}(6, (T(-1), T(2)); amplitude = T(0.15)), 3,
                        (Dirichlet(), Free())) ⊗
                    BSplineBasis(UniformMesh{T}(5, (zero(T), T(1.5))), 2, Dirichlet()),
                    5, 3, ones(T, 8, 5), (x, y) -> one(T) + T(0.2) * x^2 + T(0.1) * y),
                ("random_neumann_natural",
                    BSplineBasis(
                        RandomMesh{T}(6, (T(-0.5), T(1.5)); seed = UInt(17),
                            spread = T(0.4)),
                        3,
                        (Neumann(), Natural())) ⊗
                    BSplineBasis(GeneralMesh{T}(T[-1.0, -0.3, 0.1, 0.4, 1.0]), 3,
                        (Robin(T(1.5), T(0.5)), Constraint(T(1), T(-2), T(0.5)))),
                    (5, 5), (3, 3), nothing, nothing)
            ]

            for (name, B, nq, dmax, lift, weight) in cases
                fs = FieldSpace(B; nq = nq, dmax = dmax, lift = lift, weight = weight)
                fpath = joinpath(dir, "$(name)_$(T).h5")
                h5save(fpath, fs)
                fs2 = h5load(FieldSpace, fpath)

                @test eltype(fs2) === T
                @test size(fs2) == size(fs)
                @test SimpleSplines.degree(SimpleSplines.basis(fs2)) ==
                      SimpleSplines.degree(SimpleSplines.basis(fs))
                @test SimpleSplines.boundary(SimpleSplines.basis(fs2)) ==
                      SimpleSplines.boundary(SimpleSplines.basis(fs))
                for ax in 1:2
                    m1 = SimpleSplines.mesh(SimpleSplines.bases(SimpleSplines.basis(fs))[ax])
                    m2 = SimpleSplines.mesh(SimpleSplines.bases(SimpleSplines.basis(fs2))[ax])
                    @test typeof(m2) === typeof(m1)
                    @test SimpleSplines.breakpoints(m2) == SimpleSplines.breakpoints(m1)
                end
                @test fs2.X0 == fs.X0
                @test fs2.Y0 == fs.Y0
                @test fs2.W_unweighted == fs.W_unweighted
                @test isapprox(fs2.W_weighted, fs.W_weighted; rtol = 8 * eps(T), atol = 8 *
                                                                                        eps(T))
                @test fs2.lift == fs.lift
            end

            # Nested path inside an open H5DataStore
            B = BSplineBasis(UniformMesh{T}(6, (zero(T), T(2π))), 2, Periodic()) ⊗
                BSplineBasis(UniformMesh{T}(6, (zero(T), T(2π))), 2, Periodic())
            fs = FieldSpace(B)
            fpath = joinpath(dir, "nested_$(T).h5")
            HDF5.h5open(fpath, "w") do h5
                h5save(h5, fs; path = "nested/my_space")
            end
            fs_loaded = HDF5.h5open(fpath, "r") do h5
                h5load(FieldSpace, h5; path = "nested/my_space")
            end
            @test SimpleSplines.basis(fs_loaded) == SimpleSplines.basis(fs)
        end
    end
end

@testset "ReducedMHD HDF5 roundtrip across formulations, de, dissipation, brackets" begin
    mktempdir() do dir
        for T in (Float64, Float32)
            B_per = BSplineBasis(UniformMesh{T}(6, (zero(T), T(2π))), 2, Periodic()) ⊗
                    BSplineBasis(GradedMesh{T}(6, (zero(T), T(2π)); amplitude = T(0.1)), 2, Periodic())
            fs_per = FieldSpace(B_per; weight = (x, y) -> one(T) + T(0.1) * cos(x))
            B_dir = BSplineBasis(UniformMesh{T}(6, (zero(T), one(T))), 2, Dirichlet()) ⊗
                    BSplineBasis(UniformMesh{T}(6, (zero(T), one(T))), 2, Dirichlet())
            fs_dir = FieldSpace(B_dir)

            configs = [
                (fs_per, zero(T), :reduced, CyclicBracket(fs_per), nothing),
                (fs_per, T(0.2), :coupled, CyclicBracket(fs_per; weighted = true),
                    DoubleBracketDissipation(T(0.015))),
                (fs_per, T(0.2), :reduced, RawBracket(fs_per),
                    DoubleBracketDissipation(zero(T))),
                (fs_dir, T(0.15), :coupled, CyclicBracket(fs_dir),
                    DoubleBracketDissipation(T(0.005)))
            ]

            for (idx, (fs, de, form, br, diss)) in enumerate(configs)
                m = ReducedMHD(
                    fs; de = de, formulation = form, bracket = br, dissipation = diss)
                fpath = joinpath(dir, "model_$(idx)_$(T).h5")
                h5save(fpath, m)
                m2 = h5load(ReducedMHD, fpath)

                @test eltype(m2) === T
                @test m2.de == m.de
                @test m2.formulation === m.formulation
                @test typeof(m2.bracket) === typeof(m.bracket)
                @test m2.bracket.weighted == m.bracket.weighted
                @test m2.dissipation == m.dissipation
                @test state_length(m2) == state_length(m)

                u = orszag_tang(m)
                r1 = zeros(T, state_length(m))
                r2 = zeros(T, state_length(m2))
                residual!(r1, m, u)
                residual!(r2, m2, u)
                @test isapprox(r2, r1; rtol = 16 * eps(T), atol = 16 * eps(T))
                @test invariants(m2, u) == invariants(m, u)
            end
        end
    end
end

@testset "RMHDCheckpoint constructors, defensive copy, and HDF5 roundtrip" begin
    mktempdir() do dir
        for T in (Float64, Float32)
            B = BSplineBasis(UniformMesh{T}(6, (zero(T), T(2π))), 2, Periodic()) ⊗
                BSplineBasis(UniformMesh{T}(6, (zero(T), T(2π))), 2, Periodic())
            fs = FieldSpace(B)
            m = ReducedMHD(fs; de = T(0.2), formulation = :reduced)
            u0 = orszag_tang(m)
            u1 = T(0.95) .* u0

            # Single-snapshot constructor copies caller state
            u_mut = copy(u0)
            ckpt1 = RMHDCheckpoint(m, T(0.5), u_mut)
            u_mut .= zero(T)
            @test ckpt1.states[:, 1] == u0
            @test length(ckpt1) == 1
            @test eltype(ckpt1) === T
            @test ckpt1.invariants[1] == invariants(m, u0)

            # Multi-snapshot constructor (vector of vectors)
            times = T[0.0, 0.25]
            ckpt2 = RMHDCheckpoint(m, times, [u0, u1])
            @test length(ckpt2) == 2
            @test ckpt2.times == times
            @test ckpt2.states[:, 1] == u0
            @test ckpt2.states[:, 2] == u1
            @test ckpt2.invariants[2] == invariants(m, u1)

            fpath = joinpath(dir, "ckpt_$(T).h5")
            h5save(fpath, ckpt2)
            loaded = h5load(RMHDCheckpoint, fpath)

            @test eltype(loaded) === T
            @test length(loaded) == length(ckpt2)
            @test loaded.times == ckpt2.times
            @test loaded.states == ckpt2.states
            @test loaded.invariants == ckpt2.invariants
            @test loaded.model.de == m.de
            @test loaded.model.formulation === m.formulation

            # Constructor guards
            @test_throws r"^ArgumentError: RMHDCheckpoint: times must be non-empty" RMHDCheckpoint(
                m, T[], Matrix{T}(undef, state_length(m), 0))
            @test_throws r"^ArgumentError: RMHDCheckpoint: times must be non-decreasing" RMHDCheckpoint(
                m, T[1.0, 0.5], hcat(u0, u1))
            @test_throws r"^ArgumentError: RMHDCheckpoint: times contains non-finite" RMHDCheckpoint(
                m, T[0.0, T(NaN)], hcat(u0, u1))
            @test_throws r"^DimensionMismatch: RMHDCheckpoint: states has size" RMHDCheckpoint(
                m, T[0.0, 0.25], zeros(T, state_length(m) + 1, 2))
            bad_u = copy(u0)
            bad_u[1] = T(Inf)
            @test_throws r"^ArgumentError: RMHDCheckpoint: states contains non-finite" RMHDCheckpoint(
                m, T(0.0), bad_u)
            @test_throws r"^DimensionMismatch: RMHDCheckpoint: invariants has length" RMHDCheckpoint(
                m, times, hcat(u0, u1); invariants = [invariants(m, u0)])
        end
    end
end

@testset "Split-run checkpoint-restart equivalence (<= 16 * eps(T))" begin
    mktempdir() do dir
        for T in (Float64, Float32)
            dt = T(0.05)
            n_half = 3
            n_full = 2 * n_half
            tol_nl = T === Float64 ? 1e-13 : 1.0f-6
            linsolve = GeometricSolvers.LUFactorization()

            cases = [
                ("uniform_red_ideal", :uniform, 2, Periodic(), false, :reduced,
                    zero(T), nothing, ImplicitMidpoint()),
                ("uniform_cpl_inertial", :uniform, 2, Periodic(), false, :coupled,
                    T(0.2), nothing, ImplicitMidpoint()),
                ("graded_red_db", :graded, 2, Periodic(), false, :reduced, T(0.2),
                    DoubleBracketDissipation(T(0.01)), ImplicitMidpoint()),
                ("uniform_red_gl2", :uniform, 2, Periodic(), false, :reduced, zero(T),
                    nothing, GaussLegendreRK(2)),
                ("dirichlet_random_general_p3_weighted", :random_general, 3, Dirichlet(),
                    true, :reduced, T(0.15), nothing, ImplicitMidpoint())
            ]

            for (label, mesh_mode, p_deg, bc_kind, weighted, form, de, diss, method) in cases
                if mesh_mode === :uniform
                    mx = UniformMesh{T}(6, (zero(T), T(2π)))
                    my = UniformMesh{T}(6, (zero(T), T(2π)))
                elseif mesh_mode === :graded
                    mx = GradedMesh{T}(6, (zero(T), T(2π)); amplitude = T(0.1))
                    my = GradedMesh{T}(6, (zero(T), T(2π)); amplitude = T(0.12))
                else
                    mx = RandomMesh{T}(5, (zero(T), one(T)); seed = UInt(11), spread = T(0.3))
                    my = GeneralMesh{T}(T[0.0, 0.18, 0.42, 0.65, 0.84, 1.0])
                end
                B = BSplineBasis(mx, p_deg, bc_kind) ⊗ BSplineBasis(my, p_deg, bc_kind)
                w_fn = weighted ? (x, y) -> one(T) + T(0.1) * x + T(0.05) * y : nothing
                fs = FieldSpace(B; weight = w_fn)
                br = CyclicBracket(fs; weighted = weighted)
                m = ReducedMHD(
                    fs; de = de, formulation = form, bracket = br, dissipation = diss)
                u0 = if bc_kind isa Periodic
                    orszag_tang(m)
                else
                    project_initial_condition(
                        m,
                        (x, y) -> T(0.5) * sinpi(x) * sinpi(y),
                        (x, y) -> T(0.4) * sinpi(x) * sinpi(T(2) * y)
                    )
                end

                # Uninterrupted run: 0 -> T
                u_full = copy(u0)
                c_full = init_integrator(m, method, u_full, dt;
                    linsolve = linsolve, f_abstol = tol_nl)
                res_full = integrate!(u_full, c_full, n_full; throw_on_failure = true)
                @test res_full.converged
                @test norm(u_full .- u0) > zero(T)

                # Split run: 0 -> T/2, save, load, T/2 -> T
                u_half = copy(u0)
                c_half = init_integrator(m, method, u_half, dt;
                    linsolve = linsolve, f_abstol = tol_nl)
                res_half = integrate!(u_half, c_half, n_half; throw_on_failure = true)
                @test res_half.converged

                ckpt = RMHDCheckpoint(m, T[zero(T), T(n_half) * dt], [u0, u_half])
                fpath = joinpath(dir, "restart_$(label)_$(T).h5")
                h5save(fpath, ckpt)

                loaded = h5load(RMHDCheckpoint, fpath)
                @test SimpleSplines.degree(SimpleSplines.basis(loaded.model.bracket.space)) ==
                      SimpleSplines.degree(B)
                @test SimpleSplines.boundary(SimpleSplines.basis(loaded.model.bracket.space)) ==
                      SimpleSplines.boundary(B)
                @test loaded.model.bracket.weighted == weighted
                for ax in 1:2
                    @test SimpleSplines.breakpoints(
                        SimpleSplines.mesh(SimpleSplines.bases(
                        SimpleSplines.basis(loaded.model.bracket.space))[ax])
                    ) ==
                          SimpleSplines.breakpoints(SimpleSplines.mesh(SimpleSplines.bases(B)[ax]))
                end

                u_split = copy(@view loaded.states[:, end])
                c_rest = init_integrator(loaded.model, method, u_split, dt;
                    linsolve = linsolve, f_abstol = tol_nl)
                res_rest = integrate!(u_split, c_rest, n_half; throw_on_failure = true)
                @test res_rest.converged

                scale = max(one(T), maximum(abs, u_full))
                err = maximum(abs, u_split .- u_full)
                @test err <= T(16) * eps(T) * scale

                inv_full = invariants(m, u_full)
                inv_split = invariants(loaded.model, u_split)
                for k in keys(inv_full)
                    iscale = max(one(T), abs(inv_full[k]))
                    @test abs(inv_split[k] - inv_full[k]) <= T(16) * eps(T) * iscale
                end
            end
        end
    end
end

@testset "Corrupt or missing HDF5 schema and basis metadata throws ArgumentError" begin
    mktempdir() do dir
        B = BSplineBasis(UniformMesh{Float64}(6, (0.0, 2π)), 2, Periodic()) ⊗
            BSplineBasis(UniformMesh{Float64}(6, (0.0, 2π)), 2, Periodic())
        fs = FieldSpace(B)
        m = ReducedMHD(fs; de = 0.2, formulation = :reduced)
        u0 = orszag_tang(m)
        ckpt = RMHDCheckpoint(m, 0.0, u0)

        function make_copy(tag)
            p = joinpath(dir, "corrupt_$(tag).h5")
            h5save(p, ckpt)
            return p
        end

        # Missing root path
        p = make_copy("missing_path")
        @test_throws r"^ArgumentError: h5load: group" h5load(RMHDCheckpoint, p; path = "nonexistent")

        # Missing schema_version
        p = make_copy("missing_schema")
        HDF5.h5open(p, "r+") do h5
            HDF5.delete_attribute(h5["checkpoint"], "schema_version")
        end
        @test_throws r"^ArgumentError: h5load: missing required attribute 'schema_version'" h5load(
            RMHDCheckpoint, p)

        # Unsupported schema_version
        p = make_copy("bad_schema")
        HDF5.h5open(p, "r+") do h5
            HDF5.delete_attribute(h5["checkpoint"], "schema_version")
            HDF5.write_attribute(h5["checkpoint"], "schema_version", 99)
        end
        @test_throws r"^ArgumentError: h5load: unsupported schema_version" h5load(
            RMHDCheckpoint, p)

        # Wrong object_kind
        p = make_copy("wrong_kind")
        HDF5.h5open(p, "r+") do h5
            HDF5.delete_attribute(h5["checkpoint"], "object_kind")
            HDF5.write_attribute(h5["checkpoint"], "object_kind", "WrongType")
        end
        @test_throws r"^ArgumentError: h5load: expected object_kind" h5load(
            RMHDCheckpoint, p)

        # Missing degree attribute in basis metadata
        p = make_copy("missing_degree")
        HDF5.h5open(p, "r+") do h5
            HDF5.delete_attribute(h5["checkpoint/model/field_space/axis_1"], "degree")
        end
        @test_throws r"^ArgumentError: h5load: missing required attribute 'degree'" h5load(
            RMHDCheckpoint, p)

        # Invalid degree attribute
        p = make_copy("bad_degree")
        HDF5.h5open(p, "r+") do h5
            HDF5.delete_attribute(h5["checkpoint/model/field_space/axis_1"], "degree")
            HDF5.write_attribute(h5["checkpoint/model/field_space/axis_1"], "degree", 0)
        end
        @test_throws r"^ArgumentError: h5load: invalid spline degree" h5load(
            RMHDCheckpoint, p)

        # Missing breakpoints dataset
        p = make_copy("missing_breakpoints")
        HDF5.h5open(p, "r+") do h5
            HDF5.delete_object(h5["checkpoint/model/field_space/axis_1"], "breakpoints")
        end
        @test_throws r"^ArgumentError: h5load: missing required dataset 'breakpoints'" h5load(
            RMHDCheckpoint, p)

        # Corrupt breakpoints (non-increasing)
        p = make_copy("nonincreasing_breakpoints")
        HDF5.h5open(p, "r+") do h5
            g = h5["checkpoint/model/field_space/axis_1"]
            HDF5.delete_object(g, "breakpoints")
            g["breakpoints"] = [0.0, 2.0, 1.0, 3.0, 4.0, 5.0, 2π]
        end
        @test_throws r"^ArgumentError: h5load: breakpoints must be finite and strictly increasing" h5load(
            RMHDCheckpoint, p)

        # Breakpoints inconsistent with UniformMesh parameters
        p = make_copy("mismatched_breakpoints")
        HDF5.h5open(p, "r+") do h5
            g = h5["checkpoint/model/field_space/axis_1"]
            bps = collect(Float64, read(g["breakpoints"]))
            bps[3] += 0.1
            HDF5.delete_object(g, "breakpoints")
            g["breakpoints"] = bps
        end
        @test_throws r"^ArgumentError: h5load: stored breakpoints do not match" h5load(
            RMHDCheckpoint, p)

        # Unknown mesh_kind
        p = make_copy("unknown_mesh")
        HDF5.h5open(p, "r+") do h5
            g = h5["checkpoint/model/field_space/axis_1"]
            HDF5.delete_attribute(g, "mesh_kind")
            HDF5.write_attribute(g, "mesh_kind", "BogusMesh")
        end
        @test_throws r"^ArgumentError: h5load: unknown mesh_kind" h5load(
            RMHDCheckpoint, p)

        # Unknown bc_kind
        p = make_copy("unknown_bc")
        HDF5.h5open(p, "r+") do h5
            g = h5["checkpoint/model/field_space/axis_1"]
            HDF5.delete_attribute(g, "bc_kind")
            HDF5.write_attribute(g, "bc_kind", "BogusBC")
        end
        @test_throws r"^ArgumentError: h5load: unknown bc_kind" h5load(
            RMHDCheckpoint, p)

        # Unknown eltype
        p = make_copy("unknown_eltype")
        HDF5.h5open(p, "r+") do h5
            g = h5["checkpoint/model/field_space"]
            HDF5.delete_attribute(g, "eltype")
            HDF5.write_attribute(g, "eltype", "Float128")
        end
        @test_throws r"^ArgumentError: h5load: unsupported eltype" h5load(
            RMHDCheckpoint, p)

        # Unknown formulation
        p = make_copy("unknown_form")
        HDF5.h5open(p, "r+") do h5
            g = h5["checkpoint/model"]
            HDF5.delete_attribute(g, "formulation")
            HDF5.write_attribute(g, "formulation", "bogus")
        end
        @test_throws r"^ArgumentError: h5load: unknown formulation" h5load(
            RMHDCheckpoint, p)

        # Missing invariants dataset
        p = make_copy("missing_inv")
        HDF5.h5open(p, "r+") do h5
            HDF5.delete_object(h5["checkpoint/invariants"], "energy")
        end
        @test_throws r"^ArgumentError: h5load: missing required dataset 'energy'" h5load(
            RMHDCheckpoint, p)

        # Corrupted states shape
        p = make_copy("bad_states_shape")
        HDF5.h5open(p, "r+") do h5
            g = h5["checkpoint"]
            HDF5.delete_object(g, "states")
            g["states"] = zeros(Float64, 3, 1)
        end
        @test_throws r"^ArgumentError: h5load: states has size" h5load(
            RMHDCheckpoint, p)

        # Mismatched HDF5 object kinds (dataset where group expected, group where dataset expected)
        p = make_copy("group_is_dataset")
        HDF5.h5open(p, "r+") do h5
            HDF5.delete_object(h5["checkpoint"], "invariants")
            h5["checkpoint/invariants"] = [1.0]
        end
        @test_throws r"^ArgumentError: h5load: object at \"invariants\" is not an HDF5 group" h5load(
            RMHDCheckpoint, p)

        p = make_copy("dataset_is_group")
        HDF5.h5open(p, "r+") do h5
            HDF5.delete_object(h5["checkpoint"], "times")
            HDF5.create_group(h5["checkpoint"], "times")
        end
        @test_throws r"^ArgumentError: h5load: object 'times' is not an HDF5 dataset" h5load(
            RMHDCheckpoint, p)

        # Bool attributes rejected in mesh metadata
        p = make_copy("bool_mesh_endpoints")
        HDF5.h5open(p, "r+") do h5
            g = h5["checkpoint/model/field_space/axis_1"]
            HDF5.delete_attribute(g, "a")
            HDF5.write_attribute(g, "a", false)
            HDF5.delete_attribute(g, "b")
            HDF5.write_attribute(g, "b", true)
        end
        @test_throws r"^ArgumentError: h5load: invalid mesh domain endpoints" h5load(
            RMHDCheckpoint, p)

        # Bool amplitude on GradedMesh and Bool spread on RandomMesh rejected
        B_gr = BSplineBasis(GradedMesh{Float64}(6, (0.0, 1.0); amplitude = 0.1), 2, Periodic()) ⊗
               BSplineBasis(RandomMesh{Float64}(6, (0.0, 1.0); seed = UInt(3), spread = 0.2), 2, Periodic())
        p_gr = joinpath(dir, "corrupt_bool_amp.h5")
        h5save(p_gr, FieldSpace(B_gr))
        HDF5.h5open(p_gr, "r+") do h5
            g = h5["field_space/axis_1"]
            HDF5.delete_attribute(g, "amplitude")
            HDF5.write_attribute(g, "amplitude", false)
        end
        @test_throws r"^ArgumentError: h5load: invalid GradedMesh amplitude" h5load(
            FieldSpace, p_gr)

        p_rm = joinpath(dir, "corrupt_bool_spread.h5")
        h5save(p_rm, FieldSpace(B_gr))
        HDF5.h5open(p_rm, "r+") do h5
            g = h5["field_space/axis_2"]
            HDF5.delete_attribute(g, "spread")
            HDF5.write_attribute(g, "spread", true)
        end
        @test_throws r"^ArgumentError: h5load: invalid RandomMesh spread" h5load(
            FieldSpace, p_rm)

        # Non-numeric and Bool BC coefficients rejected with ArgumentError (not MethodError)
        B_rc = BSplineBasis(
            UniformMesh{Float64}(6, (0.0, 1.0)), 3, (Robin(1.0, 2.0), Constraint(0.0, 1.0))) ⊗
               BSplineBasis(UniformMesh{Float64}(6, (0.0, 1.0)), 3, Dirichlet())
        for (tag, field, bad_val, pat) in [
            ("robin_str", "bc_left_coeffs", ["a", "b"],
                r"^ArgumentError: h5load: Robin boundary condition requires"),
            ("robin_bool", "bc_left_coeffs", [true, false],
                r"^ArgumentError: h5load: Robin boundary condition requires"),
            ("constraint_str", "bc_right_coeffs", ["a", "b"],
                r"^ArgumentError: h5load: Constraint boundary condition requires"),
            ("constraint_bool", "bc_right_coeffs", [true, false],
                r"^ArgumentError: h5load: Constraint boundary condition requires")
        ]
            p_rc = joinpath(dir, "corrupt_$(tag).h5")
            h5save(p_rc, FieldSpace(B_rc))
            HDF5.h5open(p_rc, "r+") do h5
                g = h5["field_space/axis_1"]
                HDF5.delete_object(g, field)
                g[field] = bad_val
            end
            @test_throws pat h5load(FieldSpace, p_rc)
        end

        # Float32 overflow and non-numeric / Bool datasets in lift, weight, times, states, invariants
        B32 = BSplineBasis(UniformMesh{Float32}(6, (0.0f0, Float32(2π))), 2, Periodic()) ⊗
              BSplineBasis(UniformMesh{Float32}(6, (0.0f0, Float32(2π))), 2, Periodic())
        fs32 = FieldSpace(B32)
        m32 = ReducedMHD(fs32; de = 0.2f0)
        ckpt32 = RMHDCheckpoint(m32, 0.0f0, orszag_tang(m32))
        for (tag, mut, pat) in [
            ("times_overflow_f32",
                h5 -> (HDF5.delete_object(h5["checkpoint"], "times");
                    h5["checkpoint/times"] = Float64[1e39]),
                r"^ArgumentError: h5load: times entry overflows Float32"),
            ("states_overflow_f32",
                h5 -> (s = Float64.(read(h5["checkpoint/states"])); s[1, 1] = 1e39;
                    HDF5.delete_object(h5["checkpoint"], "states");
                    h5["checkpoint/states"] = s),
                r"^ArgumentError: h5load: states entry overflows Float32"),
            ("inv_overflow_f32",
                h5 -> (HDF5.delete_object(h5["checkpoint/invariants"], "energy");
                    h5["checkpoint/invariants/energy"] = Float64[1e39]),
                r"^ArgumentError: h5load: invariant dataset 'energy' overflows Float32"),
            ("lift_str",
                h5 -> (g = h5["checkpoint/model/field_space"];
                    HDF5.delete_attribute(g, "has_lift");
                    HDF5.write_attribute(g, "has_lift", true);
                    g["lift"] = fill("a", 6, 6)),
                r"^ArgumentError: h5load: stored lift matrix"),
            ("lift_bool",
                h5 -> (g = h5["checkpoint/model/field_space"];
                    HDF5.delete_attribute(g, "has_lift");
                    HDF5.write_attribute(g, "has_lift", true);
                    g["lift"] = fill(true, 6, 6)),
                r"^ArgumentError: h5load: stored lift matrix"),
            ("lift_overflow_f32",
                h5 -> (g = h5["checkpoint/model/field_space"];
                    HDF5.delete_attribute(g, "has_lift");
                    HDF5.write_attribute(g, "has_lift", true);
                    g["lift"] = fill(1e39, 6, 6)),
                r"^ArgumentError: h5load: stored lift matrix overflows Float32"),
            ("weight_str",
                h5 -> (g = h5["checkpoint/model/field_space"];
                    HDF5.delete_attribute(g, "has_weight");
                    HDF5.write_attribute(g, "has_weight", true);
                    g["weight"] = fill("a", 18, 18)),
                r"^ArgumentError: h5load: stored weight matrix"),
            ("weight_overflow_f32",
                h5 -> (g = h5["checkpoint/model/field_space"];
                    HDF5.delete_attribute(g, "has_weight");
                    HDF5.write_attribute(g, "has_weight", true);
                    g["weight"] = fill(1e39, 18, 18)),
                r"^ArgumentError: h5load: stored weight matrix overflows Float32")
        ]
            p32 = joinpath(dir, "corrupt_$(tag).h5")
            h5save(p32, ckpt32)
            HDF5.h5open(p32, "r+") do h5
                mut(h5)
            end
            @test_throws pat h5load(RMHDCheckpoint, p32)
        end
    end
end
