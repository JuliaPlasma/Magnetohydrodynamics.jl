# Shared utilities for running, diagnosing, and animating Magnetohydrodynamics.jl model examples:
# - Common CLI parsing helpers (--runs-dir, --results-dir, --example, --animate, etc.)
# - Precomputed 2D B-spline evaluation samplers for ReducedMHD, IdealMHD, InertialMHD,
#   and axisymmetric toroidal models (ToroidalMHDPotential, ToroidalMHDClebsch)
# - Diagnostic PNG snapshot panels, invariant drift plots, HDF5/CSV archiving,
#   and smooth CairoMakie.record MP4 animations.

using CairoMakie
using GeometricSolvers
using HDF5
using LinearAlgebra
using Magnetohydrodynamics
using Printf
using SimpleSplines
using Statistics

# ---------------------------------------------------------------------------
# Common CLI option parser shared by model example scripts
# ---------------------------------------------------------------------------

function parse_example_cli_args(
        script_name::AbstractString,
        args::AbstractVector{<:AbstractString},
        valid_examples::Tuple{Vararg{String}};
        default_fps::Int = 20,
        default_frame_stride::Int = 1,
        default_plot_grid::Int = 96
)
    runs_dir = joinpath(pwd(), "runs")
    results_dir = joinpath(pwd(), "results")
    example = "all"
    animate = true
    high_resolution = false
    fps = default_fps
    frame_stride = default_frame_stride
    plot_grid = default_plot_grid
    nx = nothing
    ny = nothing
    degree = nothing
    dt = nothing
    nt = nothing

    value_flags = (
        "--runs-dir",
        "--results-dir",
        "--example",
        "--fps",
        "--frame-stride",
        "--plot-grid",
        "--nx",
        "--ny",
        "--degree",
        "--dt",
        "--nt"
    )
    bool_flags = ("--animate", "--no-animate", "--high-resolution")

    i = 1
    while i <= length(args)
        raw = String(args[i])
        if raw in bool_flags
            if raw == "--animate"
                animate = true
            elseif raw == "--no-animate"
                animate = false
            elseif raw == "--high-resolution"
                high_resolution = true
            end
            i += 1
            continue
        end

        if occursin('=', raw)
            flag_sub, val_sub = split(raw, '='; limit = 2)
            flag = String(flag_sub)
            val = String(val_sub)
            flag in value_flags ||
                throw(ArgumentError("$script_name: unknown argument $(repr(raw))"))
            isempty(val) &&
                throw(ArgumentError("$script_name: empty value for $flag"))
            i += 1
        elseif raw in value_flags
            flag = raw
            i < length(args) ||
                throw(ArgumentError("$script_name: missing value for $flag"))
            val = String(args[i + 1])
            isempty(val) &&
                throw(ArgumentError("$script_name: empty value for $flag"))
            i += 2
        else
            throw(ArgumentError("$script_name: unknown argument $(repr(raw))"))
        end

        if flag == "--runs-dir"
            runs_dir = val
        elseif flag == "--results-dir"
            results_dir = val
        elseif flag == "--example"
            example = val
        elseif flag == "--fps"
            fps = parse(Int, val)
        elseif flag == "--frame-stride"
            frame_stride = parse(Int, val)
        elseif flag == "--plot-grid"
            plot_grid = parse(Int, val)
        elseif flag == "--nx"
            nx = parse(Int, val)
        elseif flag == "--ny"
            ny = parse(Int, val)
        elseif flag == "--degree"
            degree = parse(Int, val)
        elseif flag == "--dt"
            dt = parse(Float64, val)
        elseif flag == "--nt"
            nt = parse(Int, val)
        end
    end

    if example != "all" && !(example in valid_examples)
        throw(ArgumentError(
            "$script_name: unknown --example $(repr(example)); expected \"all\" or one of $(valid_examples)"
        ))
    end
    fps >= 1 || throw(ArgumentError("$script_name: --fps must be >= 1, got $fps"))
    frame_stride >= 1 ||
        throw(ArgumentError("$script_name: --frame-stride must be >= 1, got $frame_stride"))
    plot_grid >= 16 ||
        throw(ArgumentError("$script_name: --plot-grid must be >= 16, got $plot_grid"))
    if nx !== nothing && nx < 8
        throw(ArgumentError("$script_name: --nx must be >= 8, got $nx"))
    end
    if ny !== nothing && ny < 8
        throw(ArgumentError("$script_name: --ny must be >= 8, got $ny"))
    end
    if degree !== nothing && degree < 1
        throw(ArgumentError("$script_name: --degree must be >= 1, got $degree"))
    end
    if dt !== nothing && (!isfinite(dt) || dt <= 0.0)
        throw(ArgumentError("$script_name: --dt must be finite and > 0, got $dt"))
    end
    if nt !== nothing && nt < 2
        throw(ArgumentError("$script_name: --nt must be >= 2, got $nt"))
    end

    selected = example == "all" ? collect(valid_examples) : [example]

    return (;
        runs_dir = runs_dir,
        results_dir = results_dir,
        example = example,
        selected = selected,
        animate = animate,
        high_resolution = high_resolution,
        fps = fps,
        frame_stride = frame_stride,
        plot_grid = plot_grid,
        nx = nx,
        ny = ny,
        degree = degree,
        dt = dt,
        nt = nt
    )
end

# ---------------------------------------------------------------------------
# Precomputed 1D/2D B-spline evaluation samplers
# ---------------------------------------------------------------------------

function _eval_1d_basis_matrix(b::SimpleSplines.AbstractBSplineBasis{T}, pts::Vector{T}) where {T}
    npts = length(pts)
    nbas = SimpleSplines.nbasis(b)
    Bmat = Matrix{T}(undef, npts, nbas)
    for k in 1:nbas, i in 1:npts

        @inbounds Bmat[i, k] = convert(T, SimpleSplines.evaluate(b, k, pts[i]))
    end
    return Bmat
end

struct ScalarBasisSampler{T}
    xs::Vector{T}
    ys::Vector{T}
    Bx::Matrix{T}
    ByT::Matrix{T}
end

function ScalarBasisSampler(
        tpb::SimpleSplines.TensorProductBasis{T, 2}, nx_plot::Int, ny_plot::Int
) where {T}
    bx, by = SimpleSplines.bases(tpb)
    bps_x = SimpleSplines.breakpoints(SimpleSplines.mesh(bx))
    bps_y = SimpleSplines.breakpoints(SimpleSplines.mesh(by))
    xs = collect(T, range(first(bps_x), last(bps_x); length = nx_plot))
    ys = collect(T, range(first(bps_y), last(bps_y); length = ny_plot))
    Bx = _eval_1d_basis_matrix(bx, xs)
    By = _eval_1d_basis_matrix(by, ys)
    return ScalarBasisSampler{T}(xs, ys, Bx, Matrix{T}(transpose(By)))
end

function sample_coeffs(s::ScalarBasisSampler{T}, coeffs::AbstractMatrix) where {T}
    return s.Bx * coeffs * s.ByT
end

struct DeRhamSampler{T}
    xs::Vector{T}
    ys::Vector{T}
    s0::ScalarBasisSampler{T}
    s1x::ScalarBasisSampler{T}
    s1y::ScalarBasisSampler{T}
    s2::ScalarBasisSampler{T}
end

function DeRhamSampler(dr::SimpleSplines.DeRhamComplex{T}, nx_plot::Int, ny_plot::Int) where {T}
    s0 = ScalarBasisSampler(dr.V0, nx_plot, ny_plot)
    bx1x, by1x = SimpleSplines.bases(dr.V1[1])
    bx1y, by1y = SimpleSplines.bases(dr.V1[2])
    bx2, by2 = SimpleSplines.bases(dr.V2)
    s1x = ScalarBasisSampler{T}(
        s0.xs, s0.ys,
        _eval_1d_basis_matrix(bx1x, s0.xs),
        Matrix{T}(transpose(_eval_1d_basis_matrix(by1x, s0.ys)))
    )
    s1y = ScalarBasisSampler{T}(
        s0.xs, s0.ys,
        _eval_1d_basis_matrix(bx1y, s0.xs),
        Matrix{T}(transpose(_eval_1d_basis_matrix(by1y, s0.ys)))
    )
    s2 = ScalarBasisSampler{T}(
        s0.xs, s0.ys,
        _eval_1d_basis_matrix(bx2, s0.xs),
        Matrix{T}(transpose(_eval_1d_basis_matrix(by2, s0.ys)))
    )
    return DeRhamSampler{T}(s0.xs, s0.ys, s0, s1x, s1y, s2)
end

function sample_derham_state(model::IdealMHD{T}, u::AbstractVector{T}, ds::DeRhamSampler{T}) where {T}
    lay = layout(model)
    uf = view(u, 1:length(lay))
    vx_c = field_view(uf, lay, :vx)
    vy_c = field_view(uf, lay, :vy)
    bx_c = field_view(uf, lay, :bx)
    by_c = field_view(uf, lay, :by)

    dV = model.Dx * vy_c - vx_c * model.DyT
    dB = model.Dx * by_c - bx_c * model.DyT
    a_c = reconstruct_potential(model, u)

    Vx = sample_coeffs(ds.s1x, vx_c)
    Vy = sample_coeffs(ds.s1y, vy_c)
    Bx = sample_coeffs(ds.s1x, bx_c)
    By = sample_coeffs(ds.s1y, by_c)
    omega = sample_coeffs(ds.s2, dV)
    J = sample_coeffs(ds.s2, dB)
    A = sample_coeffs(ds.s2, a_c)
    Bmag = hypot.(Bx, By)
    return (; Vx, Vy, Bx, By, Bmag, omega, J, A)
end

function sample_derham_state(
        model::InertialMHD{T}, u::AbstractVector{T}, ds::DeRhamSampler{T}
) where {T}
    lay = layout(model)
    uf = view(u, 1:length(lay))
    vx_c = field_view(uf, lay, :vx)
    vy_c = field_view(uf, lay, :vy)
    bx_c = field_view(uf, lay, :bx)
    by_c = field_view(uf, lay, :by)

    dV = model.Dx * vy_c - vx_c * model.DyT
    dB = model.Dx * by_c - bx_c * model.DyT
    a_bar_c = reconstruct_potential(model, u)

    Vx = sample_coeffs(ds.s1x, vx_c)
    Vy = sample_coeffs(ds.s1y, vy_c)
    Bx = sample_coeffs(ds.s1x, bx_c)
    By = sample_coeffs(ds.s1y, by_c)
    omega = sample_coeffs(ds.s2, dV)
    J = sample_coeffs(ds.s2, dB)
    A_bar = sample_coeffs(ds.s2, a_bar_c)
    return (; Vx, Vy, Bx, By, omega, J, A_bar)
end

struct ToroidalSampler{T}
    Rs::Vector{T}
    Zs::Vector{T}
    s_free::ScalarBasisSampler{T}
    s_dir::ScalarBasisSampler{T}
    inv_R2::Vector{T}
    R_pow_2m2g::Vector{T}
end

function ToroidalSampler(model, nR_plot::Int, nZ_plot::Int)
    T = eltype(model)
    b_free = SimpleSplines.basis(model.space.dynamical.m)
    b_dir = SimpleSplines.basis(model.space.algebraic.phi)
    s_free = ScalarBasisSampler(b_free, nR_plot, nZ_plot)
    bx_d, by_d = SimpleSplines.bases(b_dir)
    s_dir = ScalarBasisSampler{T}(
        s_free.xs, s_free.ys,
        _eval_1d_basis_matrix(bx_d, s_free.xs),
        Matrix{T}(transpose(_eval_1d_basis_matrix(by_d, s_free.ys)))
    )
    inv_R2 = T[inv(r * r) for r in s_free.xs]
    exp_pow = convert(T, 2) - convert(T, 2) * model.gamma
    R_pow_2m2g = T[r^exp_pow for r in s_free.xs]
    return ToroidalSampler{T}(s_free.xs, s_free.ys, s_free, s_dir, inv_R2, R_pow_2m2g)
end

function sample_toroidal_state(
        model::ToroidalMHDPotential{T}, u::AbstractVector{T}, ts::ToroidalSampler{T}
) where {T}
    lay = layout(model)
    m_c = field_view(u, lay, :m)
    s_c = field_view(u, lay, :sigma)
    z_c = field_view(u, lay, :zeta)
    p_c = field_view(u, lay, :phi)

    M = sample_coeffs(ts.s_free, m_c)
    S = sample_coeffs(ts.s_free, s_c)
    Phi = sample_coeffs(ts.s_dir, p_c)
    Zeta = sample_coeffs(ts.s_dir, z_c)
    n = M .* ts.inv_R2
    T_field = (S ./ M) .* ts.R_pow_2m2g
    p = n .* T_field
    return (; n, T = T_field, p, Phi, Zeta)
end

function sample_toroidal_state(
        model::ToroidalMHDClebsch{T}, u::AbstractVector{T}, ts::ToroidalSampler{T}
) where {T}
    lay = layout(model)
    m_c = field_view(u, lay, :m)
    s_c = field_view(u, lay, :sigma)
    p_c = field_view(u, lay, :phi)
    varpi_c = momentum_map(model, u)

    M = sample_coeffs(ts.s_free, m_c)
    S = sample_coeffs(ts.s_free, s_c)
    Phi = sample_coeffs(ts.s_dir, p_c)
    Zeta = sample_coeffs(ts.s_dir, .-varpi_c)
    n = M .* ts.inv_R2
    T_field = (S ./ M) .* ts.R_pow_2m2g
    p = n .* T_field
    return (; n, T = T_field, p, Phi, Zeta)
end

# ---------------------------------------------------------------------------
# Solver & regression helpers
# ---------------------------------------------------------------------------

function make_flexible_gmres(pc; maxiter::Int = 100, restart::Int = 50)
    return GMRES(;
        maxiter = maxiter,
        restart = restart,
        flexible = true,
        forcing = EisenstatWalkerChoice2(),
        preconditioner = pc
    )
end

function ols_slope(xs::AbstractVector{Float64}, ys::AbstractVector{Float64})
    xm = mean(xs)
    ym = mean(ys)
    return sum((xs .- xm) .* (ys .- ym)) / sum((xs .- xm) .^ 2)
end

# ---------------------------------------------------------------------------
# Colorrange helpers
# ---------------------------------------------------------------------------

function symmetric_range(frames::AbstractVector{<:AbstractMatrix}; floor::Float64 = 1e-10)
    vmax = floor
    for F in frames
        lo, hi = extrema(F)
        vmax = max(vmax, abs(lo), abs(hi))
    end
    return (-vmax, vmax)
end

function positive_range(frames::AbstractVector{<:AbstractMatrix}; floor::Float64 = 1e-10)
    lo = Inf
    hi = -Inf
    for F in frames
        a, b = extrema(F)
        lo = min(lo, a)
        hi = max(hi, b)
    end
    if !(hi > lo + floor)
        hi = lo + floor
    end
    return (lo, hi)
end

# ---------------------------------------------------------------------------
# Snapshot PNG renderer (initial / mid / final across 1 to 3 fields)
# ---------------------------------------------------------------------------

function save_evolution_snapshots(
        path::AbstractString,
        xs::AbstractVector{<:Real},
        ys::AbstractVector{<:Real},
        times::AbstractVector{<:Real},
        field_specs::Vector{NamedTuple};
        suptitle::AbstractString = "",
        xlabel::AbstractString = "x",
        ylabel::AbstractString = "y",
        contour_frames = nothing,
        contour_levels::Int = 12
)
    nf = length(times)
    idx_list = nf >= 3 ? [1, cld(nf, 2), nf] : collect(1:nf)
    ncols = length(idx_list)
    nrows = length(field_specs)

    fig = Figure(; size = (380 * ncols + 90, 320 * nrows + 70))
    if !isempty(suptitle)
        Label(fig[0, 1:(ncols + 1)], suptitle; fontsize = 16, font = :bold)
    end

    for (r, spec) in enumerate(field_specs)
        frames = spec.frames
        crange = spec.symmetric ? symmetric_range(frames) : positive_range(frames)
        cmap = spec.colormap
        hm_ref = nothing
        for (c, idx) in enumerate(idx_list)
            t_str = @sprintf("t = %.2f", times[idx])
            ax = Axis(
                fig[r, c];
                title = "$(spec.label)  ($t_str)",
                xlabel = r == nrows ? xlabel : "",
                ylabel = c == 1 ? ylabel : "",
                aspect = DataAspect()
            )
            hm = heatmap!(ax, xs, ys, frames[idx]; colormap = cmap, colorrange = crange)
            hm_ref = hm
            overlay = hasproperty(spec, :overlay) ? spec.overlay : contour_frames
            if overlay !== nothing
                Zov = overlay[idx]
                zmin, zmax = extrema(Zov)
                if zmax > zmin + 1e-12
                    contour!(
                        ax, xs, ys, Zov;
                        levels = contour_levels,
                        color = (:black, 0.55),
                        linewidth = 0.8
                    )
                end
            end
        end
        Colorbar(fig[r, ncols + 1], hm_ref; label = spec.label)
    end

    save(path, fig)
    return path
end

# ---------------------------------------------------------------------------
# Invariant drift / diagnostic time-series PNG renderer
# ---------------------------------------------------------------------------

function save_invariants_summary_figure(
        path::AbstractString,
        times::AbstractVector{<:Real},
        traces::Vector{NamedTuple};
        suptitle::AbstractString = "Invariant Conservation",
        log_abs::Bool = true
)
    npanels = length(traces)
    ncols = npanels <= 2 ? npanels : 2
    nrows = cld(npanels, ncols)
    fig = Figure(; size = (460 * ncols, 300 * nrows + 55))
    Label(fig[0, 1:ncols], suptitle; fontsize = 15, font = :bold)

    for (idx, tr) in enumerate(traces)
        r = fld(idx - 1, ncols) + 1
        c = mod(idx - 1, ncols) + 1
        use_log = hasproperty(tr, :log_abs) ? tr.log_abs : log_abs
        ax = Axis(
            fig[r, c];
            title = tr.title,
            xlabel = "t",
            ylabel = tr.ylabel,
            yscale = use_log ? log10 : identity
        )
        for s in tr.series
            vals = use_log ? max.(abs.(s.values), 1e-17) : s.values
            lines!(ax, times, vals; linewidth = 2.0, label = s.label)
        end
        if length(tr.series) > 1
            axislegend(ax; position = :rt)
        end
    end

    save(path, fig)
    return path
end

# ---------------------------------------------------------------------------
# Smooth CairoMakie.record MP4 animation renderer (2-panel or 3-panel)
# ---------------------------------------------------------------------------

function render_fields_animation(
        mp4_path::AbstractString,
        xs::AbstractVector{<:Real},
        ys::AbstractVector{<:Real},
        times::AbstractVector{<:Real},
        panel_specs::Vector{NamedTuple},
        banner_fn::Function;
        fps::Int = 20,
        xlabel::AbstractString = "x",
        ylabel::AbstractString = "y",
        contour_levels::Int = 12
)
    npanels = length(panel_specs)
    nf = length(times)
    nf >= 2 || error("render_fields_animation: need at least 2 frames, got $nf")

    # Compute fixed global color ranges across all frames
    cranges = [spec.symmetric ? symmetric_range(spec.frames) : positive_range(spec.frames)
               for spec in panel_specs]

    fig_w = npanels == 2 ? 1040 : (npanels == 3 ? 1440 : 620)
    fig_h = 470
    fig = Figure(; size = (fig_w, fig_h))
    title_obs = Observable(banner_fn(1))
    Label(fig[0, 1:(2 * npanels)], title_obs; fontsize = 15, font = :bold)

    data_obs = Observable{Matrix{Float64}}[]
    overlay_obs = Union{Nothing, Observable{Matrix{Float64}}}[]

    for (p, spec) in enumerate(panel_specs)
        ax = Axis(
            fig[1, 2 * p - 1];
            title = spec.label,
            xlabel = xlabel,
            ylabel = p == 1 ? ylabel : "",
            aspect = DataAspect()
        )
        Z0 = Observable(Matrix{Float64}(spec.frames[1]))
        push!(data_obs, Z0)
        hm = heatmap!(
            ax, xs, ys, Z0;
            colormap = spec.colormap,
            colorrange = cranges[p]
        )
        Colorbar(fig[1, 2 * p], hm)

        if hasproperty(spec, :overlay) && spec.overlay !== nothing
            ov_frames = spec.overlay
            ov_lo, ov_hi = positive_range(ov_frames)
            levels_vec = collect(range(ov_lo, ov_hi; length = contour_levels + 2))[2:(end - 1)]
            O0 = Observable(Matrix{Float64}(ov_frames[1]))
            push!(overlay_obs, O0)
            contour!(
                ax, xs, ys, O0;
                levels = levels_vec,
                color = (:black, 0.55),
                linewidth = 0.85
            )
        else
            push!(overlay_obs, nothing)
        end
    end

    record(fig, mp4_path, 1:nf; framerate = fps) do k
        title_obs[] = banner_fn(k)
        for p in 1:npanels
            data_obs[p][] = panel_specs[p].frames[k]
            if overlay_obs[p] !== nothing
                overlay_obs[p][] = panel_specs[p].overlay[k]
            end
        end
    end

    return mp4_path
end

# ---------------------------------------------------------------------------
# Generic HDF5 & CSV archiving helpers
# ---------------------------------------------------------------------------

function save_diagnostics_h5(
        h5_path::AbstractString,
        times::AbstractVector{Float64},
        series_dict::Dict{String, Vector{Float64}},
        attrs_dict::Dict{String, Any};
        xs::Union{Nothing, AbstractVector{Float64}} = nothing,
        ys::Union{Nothing, AbstractVector{Float64}} = nothing,
        snapshots::Dict{String, Array{Float64}} = Dict{String, Array{Float64}}()
)
    HDF5.h5open(h5_path, "w") do f
        f["time"] = collect(times)
        for (k, v) in series_dict
            f["traces/$k"] = collect(v)
        end
        if xs !== nothing
            f["grid/x"] = collect(xs)
        end
        if ys !== nothing
            f["grid/y"] = collect(ys)
        end
        for (k, arr) in snapshots
            f["snapshots/$k"] = arr
        end
        for (k, v) in attrs_dict
            HDF5.attributes(f)[k] = v
        end
    end
    return h5_path
end

function save_traces_csv(
        csv_path::AbstractString,
        times::AbstractVector{Float64},
        cols::Vector{Pair{String, Vector{Float64}}}
)
    open(csv_path, "w") do io
        header = join(vcat(["time"], [p.first for p in cols]), ",")
        println(io, header)
        for i in eachindex(times)
            print(io, @sprintf("%.8f", times[i]))
            for p in cols
                print(io, @sprintf(",%.15e", p.second[i]))
            end
            println(io)
        end
    end
    return csv_path
end

function max_rel_drift(vals::AbstractVector{Float64})
    v0 = vals[1]
    denom = max(abs(v0), 1.0)
    return maximum(abs(v - v0) / denom for v in vals)
end

function max_rel_drift_strict(vals::AbstractVector{Float64})
    v0 = vals[1]
    denom = abs(v0) > 1e-14 ? abs(v0) : 1.0
    return maximum(abs(v - v0) / denom for v in vals)
end
