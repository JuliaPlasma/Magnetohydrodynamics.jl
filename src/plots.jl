# Diagnostic plotting stubs and pure-Julia evaluation helpers for the CairoMakie extension.

const _PLOT_FIELD_NAMES = (:omega, :psi, :phi, :j)

function _check_plotting_extension(fn::Symbol, args)
    if Base.get_extension(@__MODULE__, :MagnetohydrodynamicsCairoMakieExt) === nothing
        throw(ErrorException(
            "$fn requires the CairoMakie extension; load CairoMakie first with `using CairoMakie`"))
    end
    throw(MethodError(getfield(@__MODULE__, fn), args))
end

# Extract all four physical coefficient matrices (omega, psi, phi, j) from a ReducedMHD state.
function _extract_rmhd_fields(model::ReducedMHD{T}, u::AbstractVector) where {T}
    n = state_length(model)
    Base.has_offset_axes(u) && throw(ArgumentError(
        "plot_fields: u must use 1-based indexing"))
    length(u) == n || throw(DimensionMismatch(
        "plot_fields: u has length $(length(u)), expected $n"))
    all(isfinite, u) || throw(ArgumentError(
        "plot_fields: u contains non-finite entries"))
    _check_precision_input("plot_fields", "u", u, T)

    lay = model.layout
    space = _scalar_space(model)
    nx, ny = size(space)
    if model.formulation === :reduced
        ω = Matrix{T}(field_view(u, lay, :omega))
        ψ̄ = Matrix{T}(field_view(u, lay, :psi_bar))
        w = model.work
        hs = model.helmholtz_solver
        if hs === nothing
            _solve_reduced_phi_j_ideal!(w.phi, w.j, w.rhs, w.tmp, model, ω, ψ̄)
            return (; omega = ω, psi = copy(ψ̄), phi = copy(w.phi), j = copy(w.j))
        else
            _solve_reduced_phi_psi_j_inertial!(
                w.phi, w.psi, w.j, w.rhs, w.tmp, model, hs, ω, ψ̄, true)
            return (; omega = ω, psi = copy(w.psi), phi = copy(w.phi), j = copy(w.j))
        end
    else
        uf = view(u, 1:length(lay))
        return (;
            omega = Matrix{T}(field_view(uf, lay, :omega)),
            psi = Matrix{T}(field_view(uf, lay, :psi)),
            phi = Matrix{T}(field_view(uf, lay, :phi)),
            j = Matrix{T}(field_view(uf, lay, :j))
        )
    end
end

# Evaluate a 2D spline coefficient matrix on a regular (nx, ny) plotting grid over the domain.
function _sample_field_grid(
        space::FieldSpace{T}, coeffs::Matrix{T}, nx::Int, ny::Int
) where {T}
    bx, by = SimpleSplines.bases(SimpleSplines.basis(space))
    bps_x = SimpleSplines.breakpoints(SimpleSplines.mesh(bx))
    bps_y = SimpleSplines.breakpoints(SimpleSplines.mesh(by))
    xs = collect(T, range(first(bps_x), last(bps_x); length = nx))
    ys = collect(T, range(first(bps_y), last(bps_y); length = ny))

    Nx, Ny = size(space)
    Bx = Matrix{T}(undef, nx, Nx)
    for k in 1:Nx, i in 1:nx

        @inbounds Bx[i, k] = convert(T, SimpleSplines.evaluate(bx, k, xs[i]))
    end
    By = Matrix{T}(undef, ny, Ny)
    for l in 1:Ny, j in 1:ny

        @inbounds By[j, l] = convert(T, SimpleSplines.evaluate(by, l, ys[j]))
    end
    Z = Bx * coeffs * transpose(By)
    return xs, ys, Z
end

# Compute instantaneous exponential growth rate gamma(t) = (1 / factor) * d/dt log(values(t)).
function _reconnection_growth_rate(
        times::AbstractVector{<:Real},
        values::AbstractVector{<:Real};
        is_energy::Bool = false
)
    Base.has_offset_axes(times) && throw(ArgumentError(
        "plot_reconnection_growth: times must use 1-based indexing"))
    Base.has_offset_axes(values) && throw(ArgumentError(
        "plot_reconnection_growth: values must use 1-based indexing"))
    nt = length(times)
    nt == length(values) || throw(DimensionMismatch(
        "plot_reconnection_growth: times length $nt does not match values length $(length(values))"))
    nt >= 2 || throw(ArgumentError(
        "plot_reconnection_growth: need at least 2 time points, got $nt"))

    T = float(promote_type(eltype(times), eltype(values)))
    ts = Vector{T}(undef, nt)
    logv = Vector{T}(undef, nt)
    for k in 1:nt
        tk = @inbounds times[k]
        vk = @inbounds values[k]
        (tk isa Real && !(tk isa Bool) && isfinite(tk)) || throw(ArgumentError(
            "plot_reconnection_growth: times must contain finite Real entries"))
        (vk isa Real && !(vk isa Bool) && isfinite(vk) && vk > 0) || throw(ArgumentError(
            "plot_reconnection_growth: values must be finite and strictly positive, got $(repr(vk))"))
        @inbounds ts[k] = convert(T, tk)
        @inbounds logv[k] = log(convert(T, vk))
        if k > 1 && !(ts[k] > ts[k - 1])
            throw(ArgumentError(
                "plot_reconnection_growth: times must be strictly increasing, got $(ts[k - 1]) >= $(ts[k])"))
        end
    end

    scale = is_energy ? inv(convert(T, 2)) : one(T)
    gamma = Vector{T}(undef, nt)
    @inbounds gamma[1] = scale * (logv[2] - logv[1]) / (ts[2] - ts[1])
    @inbounds for k in 2:(nt - 1)
        gamma[k] = scale * (logv[k + 1] - logv[k - 1]) / (ts[k + 1] - ts[k - 1])
    end
    @inbounds gamma[nt] = scale * (logv[nt] - logv[nt - 1]) / (ts[nt] - ts[nt - 1])
    return gamma
end

"""
    plot_fields(model::ReducedMHD, u::AbstractVector;
                fields = (:omega, :psi, :phi, :j), nx = 64, ny = 64,
                levels = 12, resolution = nothing)
    plot_fields(ckpt::RMHDCheckpoint; index = length(ckpt), kwargs...)

Plot 2D contour and heatmap diagnostic panels for selected fields (`:omega`, `:psi`, `:phi`,
`:j`) of a [`ReducedMHD`](@ref) state or [`RMHDCheckpoint`](@ref).

Implemented by the `CairoMakie` package extension; load `CairoMakie` (`using CairoMakie`)
before calling.
"""
plot_fields(args...; kwargs...) = _check_plotting_extension(:plot_fields, args)

"""
    plot_invariants(times::AbstractVector, invs::AbstractVector{<:NamedTuple};
                    keys = (:energy, :magnetic_helicity, :psi_l2, :cross_helicity, :circulation),
                    relative = true)
    plot_invariants(ckpt::RMHDCheckpoint; kwargs...)

Plot invariant drift traces over time from a sequence of [`invariants`](@ref) records or an
[`RMHDCheckpoint`](@ref).

Implemented by the `CairoMakie` package extension; load `CairoMakie` (`using CairoMakie`)
before calling.
"""
plot_invariants(args...; kwargs...) = _check_plotting_extension(:plot_invariants, args)

@doc raw"""
    plot_reconnection_growth(times::AbstractVector, values::AbstractVector;
                             is_energy = false, ylabel = nothing)
    plot_reconnection_growth(ckpt::RMHDCheckpoint; quantity = :kinetic_energy)

Plot the perturbation amplitude trace and instantaneous reconnection growth rate
``\gamma(t) = \frac{d}{dt}\ln A(t)`` (or ``\frac{1}{2}\frac{d}{dt}\ln E_k(t)`` when
`is_energy = true`).

Implemented by the `CairoMakie` package extension; load `CairoMakie` (`using CairoMakie`)
before calling.
"""
function plot_reconnection_growth(args...; kwargs...)
    return _check_plotting_extension(:plot_reconnection_growth, args)
end
