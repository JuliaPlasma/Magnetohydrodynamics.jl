module MagnetohydrodynamicsCairoMakieExt

import CairoMakie
import Magnetohydrodynamics

const _FIELD_LABELS = Dict{Symbol, String}(
    :omega => "ω (vorticity)",
    :psi => "ψ (magnetic flux)",
    :phi => "φ (streamfunction)",
    :j => "j (current density)"
)

const _DEFAULT_INVARIANT_KEYS = (
    :energy,
    :magnetic_helicity,
    :psi_l2,
    :cross_helicity,
    :circulation
)

function _validate_grid_n(name::String, n)
    if !(n isa Integer) || n isa Bool || n < 2 || n > typemax(Int)
        throw(ArgumentError(
            "plot_fields: $name must be an Integer >= 2 (not Bool), got $(repr(n))"))
    end
    return Int(n)
end

function Magnetohydrodynamics.plot_fields(
        model::Magnetohydrodynamics.ReducedMHD,
        u::AbstractVector;
        fields = Magnetohydrodynamics._PLOT_FIELD_NAMES,
        nx::Integer = 64,
        ny::Integer = 64,
        levels::Integer = 12,
        resolution = nothing
)
    nx_int = _validate_grid_n("nx", nx)
    ny_int = _validate_grid_n("ny", ny)
    if levels isa Bool || levels < 1 || levels > typemax(Int)
        throw(ArgumentError(
            "plot_fields: levels must be an Integer >= 1 (not Bool), got $(repr(levels))"))
    end
    levels_int = Int(levels)

    field_syms = collect(Symbol, fields)
    isempty(field_syms) && throw(ArgumentError(
        "plot_fields: fields must be non-empty"))
    for f in field_syms
        f in Magnetohydrodynamics._PLOT_FIELD_NAMES || throw(ArgumentError(
            "plot_fields: unknown field $(repr(f)), expected one of $(Magnetohydrodynamics._PLOT_FIELD_NAMES)"))
    end

    all_fields = Magnetohydrodynamics._extract_rmhd_fields(model, u)
    space = Magnetohydrodynamics._scalar_space(model)

    npanels = length(field_syms)
    ncols = npanels <= 3 ? npanels : 2
    nrows = cld(npanels, ncols)
    fig_size = resolution === nothing ? (420 * ncols, 360 * nrows) : resolution
    fig = CairoMakie.Figure(; size = fig_size)

    for (idx, sym) in enumerate(field_syms)
        row = fld(idx - 1, ncols) + 1
        col = mod(idx - 1, ncols) + 1
        coeffs = getproperty(all_fields, sym)
        xs, ys, Z = Magnetohydrodynamics._sample_field_grid(space, coeffs, nx_int, ny_int)
        ax = CairoMakie.Axis(
            fig[row, 2 * col - 1];
            title = _FIELD_LABELS[sym],
            xlabel = "x",
            ylabel = "y",
            aspect = CairoMakie.DataAspect()
        )
        hm = CairoMakie.heatmap!(ax, xs, ys, Z)
        zmin, zmax = extrema(Z)
        if zmax > zmin
            CairoMakie.contour!(
                ax, xs, ys, Z; levels = levels_int, color = (:black, 0.45), linewidth = 0.75)
        end
        CairoMakie.Colorbar(fig[row, 2 * col], hm)
    end

    return fig
end

function Magnetohydrodynamics.plot_fields(
        ckpt::Magnetohydrodynamics.RMHDCheckpoint;
        index::Integer = length(ckpt),
        kwargs...
)
    if index isa Bool || index < 1 || index > length(ckpt)
        throw(ArgumentError(
            "plot_fields: index must be in 1:$(length(ckpt)), got $(repr(index))"))
    end
    return Magnetohydrodynamics.plot_fields(
        ckpt.model, @view(ckpt.states[:, Int(index)]); kwargs...)
end

function Magnetohydrodynamics.plot_invariants(
        times::AbstractVector{<:Real},
        invs::AbstractVector{<:NamedTuple};
        keys = _DEFAULT_INVARIANT_KEYS,
        relative::Bool = true
)
    Base.has_offset_axes(times) && throw(ArgumentError(
        "plot_invariants: times must use 1-based indexing"))
    Base.has_offset_axes(invs) && throw(ArgumentError(
        "plot_invariants: invs must use 1-based indexing"))
    nt = length(times)
    nt >= 1 || throw(ArgumentError(
        "plot_invariants: times must be non-empty"))
    length(invs) == nt || throw(DimensionMismatch(
        "plot_invariants: times length $nt does not match invs length $(length(invs))"))

    key_syms = collect(Symbol, keys)
    isempty(key_syms) && throw(ArgumentError(
        "plot_invariants: keys must be non-empty"))

    ts = Float64[]
    sizehint!(ts, nt)
    for k in 1:nt
        tk = @inbounds times[k]
        (tk isa Real && !(tk isa Bool) && isfinite(tk)) || throw(ArgumentError(
            "plot_invariants: times must contain finite Real entries"))
        push!(ts, Float64(tk))
    end

    fig = CairoMakie.Figure(; size = (720, 420))
    ylabel = relative ? "Normalized drift ΔI(t)" : "Absolute drift ΔI(t)"
    ax = CairoMakie.Axis(
        fig[1, 1];
        title = "Invariant Drift Traces",
        xlabel = "t",
        ylabel = ylabel
    )

    for sym in key_syms
        haskey(invs[1], sym) || throw(ArgumentError(
            "plot_invariants: unknown invariant key $(repr(sym))"))
        v0 = Float64(getproperty(invs[1], sym))
        isfinite(v0) || throw(ArgumentError(
            "plot_invariants: invariant $(repr(sym)) contains non-finite entry"))
        denom = (relative && !iszero(v0)) ? abs(v0) : 1.0
        drift = Vector{Float64}(undef, nt)
        for k in 1:nt
            haskey(invs[k], sym) || throw(ArgumentError(
                "plot_invariants: snapshot $k is missing invariant key $(repr(sym))"))
            vk = Float64(getproperty(invs[k], sym))
            isfinite(vk) || throw(ArgumentError(
                "plot_invariants: invariant $(repr(sym)) contains non-finite entry"))
            @inbounds drift[k] = (vk - v0) / denom
        end
        CairoMakie.lines!(ax, ts, drift; label = String(sym))
    end
    CairoMakie.axislegend(ax; position = :lt)
    return fig
end

function Magnetohydrodynamics.plot_invariants(
        ckpt::Magnetohydrodynamics.RMHDCheckpoint;
        kwargs...
)
    return Magnetohydrodynamics.plot_invariants(ckpt.times, ckpt.invariants; kwargs...)
end

function Magnetohydrodynamics.plot_reconnection_growth(
        times::AbstractVector{<:Real},
        values::AbstractVector{<:Real};
        is_energy::Bool = false,
        ylabel = nothing
)
    gamma = Magnetohydrodynamics._reconnection_growth_rate(
        times, values; is_energy = is_energy)
    ts = Float64.(times)
    vals = Float64.(values)
    g64 = Float64.(gamma)

    fig = CairoMakie.Figure(; size = (720, 560))
    amp_label = ylabel === nothing ? (is_energy ? "E_k(t)" : "A(t)") : String(ylabel)
    ax1 = CairoMakie.Axis(
        fig[1, 1];
        title = "Reconnection Amplitude",
        xlabel = "t",
        ylabel = amp_label,
        yscale = log10
    )
    CairoMakie.lines!(ax1, ts, vals)

    ax2 = CairoMakie.Axis(
        fig[2, 1];
        title = "Instantaneous Reconnection Growth Rate",
        xlabel = "t",
        ylabel = "γ(t)"
    )
    CairoMakie.lines!(ax2, ts, g64)
    return fig
end

function Magnetohydrodynamics.plot_reconnection_growth(
        ckpt::Magnetohydrodynamics.RMHDCheckpoint;
        quantity::Symbol = :kinetic_energy
)
    haskey(ckpt.invariants[1], quantity) || throw(ArgumentError(
        "plot_reconnection_growth: unknown invariant quantity $(repr(quantity))"))
    vals = [getproperty(rec, quantity) for rec in ckpt.invariants]
    is_e = quantity in (:energy, :kinetic_energy, :magnetic_energy, :inertial_energy)
    return Magnetohydrodynamics.plot_reconnection_growth(
        ckpt.times, vals; is_energy = is_e, ylabel = String(quantity))
end

end
