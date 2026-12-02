# HDF5 serialization and checkpoint/restart I/O extending GeometricBase.h5save / h5load.

const _H5_SCHEMA_VERSION = 1

const _INVARIANT_KEYS = (
    :energy,
    :magnetic_energy,
    :kinetic_energy,
    :inertial_energy,
    :magnetic_helicity,
    :psi_l2,
    :cross_helicity,
    :circulation
)

const _RMHDInvariantTuple{T} = NamedTuple{_INVARIANT_KEYS, NTuple{8, T}}

"""
    RMHDCheckpoint{T, M <: ReducedMHD{T}}

Self-contained checkpoint and trajectory container for a [`ReducedMHD`](@ref) simulation,
storing the model (with its full spline basis and solver metadata), the time grid `times`,
the flat state coefficient matrix `states` of size `(state_length(model), length(times))`,
and the per-snapshot invariant records `invariants`.

Construct from a single snapshot `RMHDCheckpoint(model, t, u; invariants = nothing)` or from
a trajectory `RMHDCheckpoint(model, times, states; invariants = nothing)`, and persist with
[`h5save`](@ref) and [`h5load`](@ref).
"""
struct RMHDCheckpoint{T <: AbstractFloat, M <: ReducedMHD{T}}
    model::M
    times::Vector{T}
    states::Matrix{T}
    invariants::Vector{_RMHDInvariantTuple{T}}
end

Base.eltype(::RMHDCheckpoint{T}) where {T} = T
Base.eltype(::Type{<:RMHDCheckpoint{T}}) where {T} = T
Base.length(ckpt::RMHDCheckpoint) = length(ckpt.times)

_rmhd_invariants(model::ReducedMHD, u::AbstractVector) = invariants(model, u)

function _normalize_invariant_record(::Type{T}, rec::NamedTuple) where {T <: AbstractFloat}
    for k in _INVARIANT_KEYS
        haskey(rec, k) || throw(ArgumentError(
            "RMHDCheckpoint: invariant record is missing key $(repr(k))"))
        v = getproperty(rec, k)
        (v isa Real && !(v isa Bool) && isfinite(v)) || throw(ArgumentError(
            "RMHDCheckpoint: invariant $(repr(k)) must be a finite Real, got $(repr(v))"))
    end
    vals = ntuple(i -> convert(T, getproperty(rec, _INVARIANT_KEYS[i])), 8)
    all(isfinite, vals) || throw(ArgumentError(
        "RMHDCheckpoint: invariant value overflows $T"))
    return NamedTuple{_INVARIANT_KEYS}(vals)
end

function RMHDCheckpoint(
        model::M,
        times::AbstractVector{<:Real},
        states::AbstractMatrix{<:Real};
        invariants = nothing
) where {T <: AbstractFloat, M <: ReducedMHD{T}}
    Base.has_offset_axes(times) && throw(ArgumentError(
        "RMHDCheckpoint: times must use 1-based indexing"))
    Base.has_offset_axes(states) && throw(ArgumentError(
        "RMHDCheckpoint: states must use 1-based indexing"))
    nt = length(times)
    nt >= 1 || throw(ArgumentError(
        "RMHDCheckpoint: times must be non-empty"))
    n_state = state_length(model)
    size(states) == (n_state, nt) || throw(DimensionMismatch(
        "RMHDCheckpoint: states has size $(size(states)), expected ($n_state, $nt)"))

    times_T = Vector{T}(undef, nt)
    for k in 1:nt
        tk = @inbounds times[k]
        (tk isa Real && !(tk isa Bool) && isfinite(tk)) || throw(ArgumentError(
            "RMHDCheckpoint: times contains non-finite or Bool entry $(repr(tk))"))
        tk_T = convert(T, tk)
        isfinite(tk_T) || throw(ArgumentError(
            "RMHDCheckpoint: times entry $(repr(tk)) overflows $T"))
        if k > 1 && tk_T < times_T[k - 1]
            throw(ArgumentError(
                "RMHDCheckpoint: times must be non-decreasing, got $(times_T[k - 1]) > $tk_T"))
        end
        @inbounds times_T[k] = tk_T
    end

    states_T = Matrix{T}(undef, n_state, nt)
    for j in 1:nt, i in 1:n_state

        val = @inbounds states[i, j]
        (val isa Real && !(val isa Bool) && isfinite(val)) || throw(ArgumentError(
            "RMHDCheckpoint: states contains non-finite or Bool entry"))
        v = convert(T, val)
        isfinite(v) || throw(ArgumentError(
            "RMHDCheckpoint: states entry overflows $T"))
        @inbounds states_T[i, j] = v
    end

    invs_T = if invariants === nothing
        [_normalize_invariant_record(T, _rmhd_invariants(model, view(states_T, :, k)))
         for k in 1:nt]
    else
        Base.has_offset_axes(invariants) && throw(ArgumentError(
            "RMHDCheckpoint: invariants must use 1-based indexing"))
        length(invariants) == nt || throw(DimensionMismatch(
            "RMHDCheckpoint: invariants has length $(length(invariants)), expected $nt"))
        [_normalize_invariant_record(T, invariants[k]) for k in 1:nt]
    end

    return RMHDCheckpoint{T, M}(model, times_T, states_T, invs_T)
end

function RMHDCheckpoint(
        model::ReducedMHD{T},
        times::AbstractVector{<:Real},
        states::AbstractVector{<:AbstractVector{<:Real}};
        invariants = nothing
) where {T <: AbstractFloat}
    Base.has_offset_axes(states) && throw(ArgumentError(
        "RMHDCheckpoint: states vector must use 1-based indexing"))
    nt = length(times)
    length(states) == nt || throw(DimensionMismatch(
        "RMHDCheckpoint: states has $(length(states)) snapshots, expected $nt"))
    nt >= 1 || throw(ArgumentError(
        "RMHDCheckpoint: times must be non-empty"))
    n_state = state_length(model)
    mat = Matrix{T}(undef, n_state, nt)
    for k in 1:nt
        uk = states[k]
        Base.has_offset_axes(uk) && throw(ArgumentError(
            "RMHDCheckpoint: snapshot $k must use 1-based indexing"))
        length(uk) == n_state || throw(DimensionMismatch(
            "RMHDCheckpoint: states has size ($(length(uk)), $nt), expected ($n_state, $nt)"))
        for i in 1:n_state
            val = @inbounds uk[i]
            (val isa Real && !(val isa Bool) && isfinite(val)) || throw(ArgumentError(
                "RMHDCheckpoint: states contains non-finite or Bool entry"))
            v = convert(T, val)
            isfinite(v) || throw(ArgumentError(
                "RMHDCheckpoint: states entry overflows $T"))
            @inbounds mat[i, k] = v
        end
    end
    return RMHDCheckpoint(model, times, mat; invariants = invariants)
end

function RMHDCheckpoint(
        model::ReducedMHD{T},
        t::Real,
        u::AbstractVector{<:Real};
        invariants = nothing
) where {T <: AbstractFloat}
    Base.has_offset_axes(u) && throw(ArgumentError(
        "RMHDCheckpoint: state vector must use 1-based indexing"))
    n_state = state_length(model)
    length(u) == n_state || throw(DimensionMismatch(
        "RMHDCheckpoint: states has size ($(length(u)), 1), expected ($n_state, 1)"))
    inv_vec = invariants === nothing ? nothing :
              (invariants isa NamedTuple ? [invariants] : invariants)
    return RMHDCheckpoint(model, [t], reshape(collect(u), n_state, 1); invariants = inv_vec)
end

# ---------------------------------------------------------------------------
# Internal HDF5 helpers with strict validation
# ---------------------------------------------------------------------------

@inline _is_finite_real(v) = v isa Real && !(v isa Bool) && isfinite(v)

function _open_or_create_group(h5::HDF5.H5DataStore, path::AbstractString)
    isempty(path) && throw(ArgumentError("h5save: path must be non-empty"))
    if haskey(h5, path)
        HDF5.delete_object(h5, path)
    end
    return HDF5.create_group(h5, path)
end

function _require_group(h5::HDF5.H5DataStore, path::AbstractString)
    (isempty(path) || !haskey(h5, path)) && throw(ArgumentError(
        "h5load: group $(repr(path)) not found in HDF5 store"))
    obj = h5[path]
    if !(obj isa HDF5.H5DataStore)
        close(obj)
        throw(ArgumentError(
            "h5load: object at $(repr(path)) is not an HDF5 group"))
    end
    return obj
end

function _require_attr(g::HDF5.H5DataStore, name::String)
    attrs = HDF5.attributes(g)
    haskey(attrs, name) || throw(ArgumentError(
        "h5load: missing required attribute '$name'"))
    return HDF5.read_attribute(g, name)
end

function _require_dataset(g::HDF5.H5DataStore, name::String)
    haskey(g, name) || throw(ArgumentError(
        "h5load: missing required dataset '$name'"))
    obj = g[name]
    if obj isa HDF5.H5DataStore
        close(obj)
        throw(ArgumentError("h5load: object '$name' is not an HDF5 dataset"))
    end
    close(obj)
    dset = try
        HDF5.open_dataset(g, name)
    catch
        throw(ArgumentError("h5load: object '$name' is not an HDF5 dataset"))
    end
    try
        return read(dset)
    finally
        close(dset)
    end
end

function _write_header!(g::HDF5.H5DataStore, kind::String, ::Type{T}) where {T}
    HDF5.write_attribute(g, "schema_version", Int64(_H5_SCHEMA_VERSION))
    HDF5.write_attribute(g, "object_kind", kind)
    HDF5.write_attribute(g, "eltype", string(nameof(T)))
    return nothing
end

function _read_header(g::HDF5.H5DataStore, expected_kind::String)
    ver = _require_attr(g, "schema_version")
    if !(ver isa Integer) || ver isa Bool || ver != _H5_SCHEMA_VERSION
        throw(ArgumentError(
            "h5load: unsupported schema_version $(repr(ver)), expected $_H5_SCHEMA_VERSION"))
    end
    kind = _require_attr(g, "object_kind")
    if !(kind isa AbstractString) || String(kind) != expected_kind
        throw(ArgumentError(
            "h5load: expected object_kind '$expected_kind', got $(repr(kind))"))
    end
    etype_str = _require_attr(g, "eltype")
    if etype_str == "Float64"
        return Float64
    elseif etype_str == "Float32"
        return Float32
    else
        throw(ArgumentError(
            "h5load: unsupported eltype $(repr(etype_str)), expected 'Float64' or 'Float32'"))
    end
end

# ---------------------------------------------------------------------------
# 1D Mesh and BoundaryCondition serialization
# ---------------------------------------------------------------------------

function _save_mesh!(g::HDF5.H5DataStore, m::SimpleSplines.Mesh{T}) where {T}
    bps = collect(T, SimpleSplines.breakpoints(m))
    g["breakpoints"] = bps
    if m isa SimpleSplines.UniformMesh
        HDF5.write_attribute(g, "mesh_kind", "UniformMesh")
        HDF5.write_attribute(g, "ncells", Int64(SimpleSplines.ncells(m)))
        HDF5.write_attribute(g, "a", m.a)
        HDF5.write_attribute(g, "b", m.b)
    elseif m isa SimpleSplines.GradedMesh
        HDF5.write_attribute(g, "mesh_kind", "GradedMesh")
        HDF5.write_attribute(g, "ncells", Int64(SimpleSplines.ncells(m)))
        HDF5.write_attribute(g, "a", m.a)
        HDF5.write_attribute(g, "b", m.b)
        HDF5.write_attribute(g, "amplitude", m.amplitude)
    elseif m isa SimpleSplines.RandomMesh
        HDF5.write_attribute(g, "mesh_kind", "RandomMesh")
        HDF5.write_attribute(g, "ncells", Int64(SimpleSplines.ncells(m)))
        HDF5.write_attribute(g, "a", m.a)
        HDF5.write_attribute(g, "b", m.b)
        HDF5.write_attribute(g, "seed", UInt64(m.seed))
        HDF5.write_attribute(g, "spread", m.spread)
    elseif m isa SimpleSplines.GeneralMesh
        HDF5.write_attribute(g, "mesh_kind", "GeneralMesh")
    else
        throw(ArgumentError("h5save: unsupported mesh type $(typeof(m))"))
    end
    return nothing
end

function _validate_breakpoints(::Type{T}, raw) where {T <: AbstractFloat}
    raw isa AbstractVector || throw(ArgumentError(
        "h5load: breakpoints must be a 1D vector"))
    length(raw) >= 2 || throw(ArgumentError(
        "h5load: breakpoints must have length >= 2, got $(length(raw))"))
    bps = Vector{T}(undef, length(raw))
    for i in eachindex(raw)
        v = raw[i]
        (v isa Real && !(v isa Bool) && isfinite(v)) || throw(ArgumentError(
            "h5load: breakpoints must be finite and strictly increasing"))
        vt = convert(T, v)
        isfinite(vt) || throw(ArgumentError(
            "h5load: breakpoints must be finite and strictly increasing"))
        @inbounds bps[i] = vt
    end
    for i in 1:(length(bps) - 1)
        bps[i] < bps[i + 1] || throw(ArgumentError(
            "h5load: breakpoints must be finite and strictly increasing"))
    end
    return bps
end

function _verify_mesh_breakpoints(m::SimpleSplines.Mesh{T}, bps::Vector{T}) where {T}
    mbps = SimpleSplines.breakpoints(m)
    length(mbps) == length(bps) || throw(ArgumentError(
        "h5load: stored breakpoints do not match reconstructed mesh length"))
    scale = max(one(T), abs(first(mbps)), abs(last(mbps)))
    tol = convert(T, 16) * eps(T) * scale
    for i in eachindex(mbps, bps)
        abs(mbps[i] - bps[i]) <= tol || throw(ArgumentError(
            "h5load: stored breakpoints do not match reconstructed mesh"))
    end
    return m
end

function _load_mesh(::Type{T}, g::HDF5.H5DataStore) where {T <: AbstractFloat}
    bps = _validate_breakpoints(T, _require_dataset(g, "breakpoints"))
    kind = _require_attr(g, "mesh_kind")
    kind isa AbstractString || throw(ArgumentError(
        "h5load: unknown mesh_kind $(repr(kind))"))
    kind_s = String(kind)

    if kind_s == "GeneralMesh"
        return SimpleSplines.GeneralMesh{T}(bps)
    end

    nc_raw = _require_attr(g, "ncells")
    if !(nc_raw isa Integer) || nc_raw isa Bool || nc_raw < 1 || nc_raw > typemax(Int) ||
       Int(nc_raw) != length(bps) - 1
        throw(ArgumentError(
            "h5load: ncells $(repr(nc_raw)) is invalid or inconsistent with breakpoints"))
    end
    nc = Int(nc_raw)
    a_raw = _require_attr(g, "a")
    b_raw = _require_attr(g, "b")
    if !_is_finite_real(a_raw) || !_is_finite_real(b_raw) || !(b_raw > a_raw)
        throw(ArgumentError(
            "h5load: invalid mesh domain endpoints ($(repr(a_raw)), $(repr(b_raw)))"))
    end
    a_T = convert(T, a_raw)
    b_T = convert(T, b_raw)
    if !isfinite(a_T) || !isfinite(b_T) || !(b_T > a_T)
        throw(ArgumentError(
            "h5load: invalid mesh domain endpoints ($(repr(a_raw)), $(repr(b_raw))) for $T"))
    end

    if kind_s == "UniformMesh"
        m = SimpleSplines.UniformMesh{T}(nc, (a_T, b_T))
        return _verify_mesh_breakpoints(m, bps)
    elseif kind_s == "GradedMesh"
        amp_raw = _require_attr(g, "amplitude")
        if !_is_finite_real(amp_raw) || !(abs(amp_raw) < 1)
            throw(ArgumentError(
                "h5load: invalid GradedMesh amplitude $(repr(amp_raw))"))
        end
        amp_T = convert(T, amp_raw)
        if !isfinite(amp_T) || !(abs(amp_T) < one(T))
            throw(ArgumentError(
                "h5load: invalid GradedMesh amplitude $(repr(amp_raw)) for $T"))
        end
        m = SimpleSplines.GradedMesh{T}(nc, (a_T, b_T); amplitude = amp_T)
        return _verify_mesh_breakpoints(m, bps)
    elseif kind_s == "RandomMesh"
        seed_raw = _require_attr(g, "seed")
        spread_raw = _require_attr(g, "spread")
        if !(seed_raw isa Integer) || seed_raw isa Bool || seed_raw < 0 ||
           seed_raw > typemax(UInt)
            throw(ArgumentError("h5load: invalid RandomMesh seed $(repr(seed_raw))"))
        end
        if !_is_finite_real(spread_raw) || spread_raw < 0
            throw(ArgumentError("h5load: invalid RandomMesh spread $(repr(spread_raw))"))
        end
        spread_T = convert(T, spread_raw)
        isfinite(spread_T) || throw(ArgumentError(
            "h5load: invalid RandomMesh spread $(repr(spread_raw)) for $T"))
        m = SimpleSplines.RandomMesh{T}(
            nc, (a_T, b_T); seed = UInt(seed_raw), spread = spread_T)
        return _verify_mesh_breakpoints(m, bps)
    else
        throw(ArgumentError("h5load: unknown mesh_kind $(repr(kind_s))"))
    end
end

function _save_single_bc!(g::HDF5.H5DataStore, prefix::String, bc::SimpleSplines.BoundaryCondition)
    if bc isa SimpleSplines.Free
        HDF5.write_attribute(g, prefix * "_kind", "Free")
    elseif bc isa SimpleSplines.Dirichlet
        HDF5.write_attribute(g, prefix * "_kind", "Dirichlet")
    elseif bc isa SimpleSplines.Neumann
        HDF5.write_attribute(g, prefix * "_kind", "Neumann")
    elseif bc isa SimpleSplines.Natural
        HDF5.write_attribute(g, prefix * "_kind", "Natural")
    elseif bc isa SimpleSplines.Robin
        HDF5.write_attribute(g, prefix * "_kind", "Robin")
        g[prefix * "_coeffs"] = [bc.α, bc.β]
    elseif bc isa SimpleSplines.Constraint
        HDF5.write_attribute(g, prefix * "_kind", "Constraint")
        g[prefix * "_coeffs"] = collect(bc.c)
    else
        throw(ArgumentError("h5save: unsupported boundary condition $(typeof(bc))"))
    end
    return nothing
end

function _load_single_bc(g::HDF5.H5DataStore, prefix::String)
    kind = _require_attr(g, prefix * "_kind")
    kind isa AbstractString || throw(ArgumentError(
        "h5load: unknown boundary condition kind $(repr(kind))"))
    k = String(kind)
    if k == "Free"
        return SimpleSplines.Free()
    elseif k == "Dirichlet"
        return SimpleSplines.Dirichlet()
    elseif k == "Neumann"
        return SimpleSplines.Neumann()
    elseif k == "Natural"
        return SimpleSplines.Natural()
    elseif k == "Robin"
        c = _require_dataset(g, prefix * "_coeffs")
        if !(c isa AbstractVector) || length(c) != 2 || !all(_is_finite_real, c)
            throw(ArgumentError(
                "h5load: Robin boundary condition requires 2 finite Real coefficients"))
        end
        return SimpleSplines.Robin(c[1], c[2])
    elseif k == "Constraint"
        c = _require_dataset(g, prefix * "_coeffs")
        if !(c isa AbstractVector) || isempty(c) || !all(_is_finite_real, c)
            throw(ArgumentError(
                "h5load: Constraint boundary condition requires non-empty finite Real coefficients"))
        end
        return SimpleSplines.Constraint(Tuple(c))
    else
        throw(ArgumentError("h5load: unknown boundary condition kind $(repr(k))"))
    end
end

function _save_axis!(g::HDF5.H5DataStore, b::SimpleSplines.AbstractBSplineBasis,
        q::SimpleSplines.SplineQuadrature)
    _save_mesh!(g, SimpleSplines.mesh(b))
    HDF5.write_attribute(g, "degree", Int64(SimpleSplines.degree(b)))
    bc = SimpleSplines.boundary(b)
    if bc isa SimpleSplines.Periodic
        HDF5.write_attribute(g, "bc_kind", "Periodic")
    elseif bc isa Tuple{SimpleSplines.BoundaryCondition, SimpleSplines.BoundaryCondition}
        HDF5.write_attribute(g, "bc_kind", "Pair")
        _save_single_bc!(g, "bc_left", bc[1])
        _save_single_bc!(g, "bc_right", bc[2])
    else
        throw(ArgumentError("h5save: unsupported axis boundary specification $(typeof(bc))"))
    end
    nq = length(SimpleSplines.quadrature_nodes(q)) ÷ SimpleSplines.ncells(b)
    dmax = length(q.Φ) - 1
    HDF5.write_attribute(g, "nq", Int64(nq))
    HDF5.write_attribute(g, "dmax", Int64(dmax))
    return nothing
end

function _load_axis(::Type{T}, g::HDF5.H5DataStore) where {T <: AbstractFloat}
    m = _load_mesh(T, g)
    p_raw = _require_attr(g, "degree")
    if !(p_raw isa Integer) || p_raw isa Bool || p_raw < 1 || p_raw > typemax(Int)
        throw(ArgumentError(
            "h5load: invalid spline degree $(repr(p_raw)), expected integer >= 1"))
    end
    p = Int(p_raw)

    bc_kind = _require_attr(g, "bc_kind")
    bc_kind isa AbstractString || throw(ArgumentError(
        "h5load: unknown bc_kind $(repr(bc_kind))"))
    bc_s = String(bc_kind)
    bc = if bc_s == "Periodic"
        SimpleSplines.Periodic()
    elseif bc_s == "Pair"
        (_load_single_bc(g, "bc_left"), _load_single_bc(g, "bc_right"))
    else
        throw(ArgumentError("h5load: unknown bc_kind $(repr(bc_s))"))
    end

    nq_raw = _require_attr(g, "nq")
    if !(nq_raw isa Integer) || nq_raw isa Bool || nq_raw < 1 || nq_raw > typemax(Int)
        throw(ArgumentError("h5load: invalid quadrature order nq $(repr(nq_raw))"))
    end
    dmax_raw = _require_attr(g, "dmax")
    if !(dmax_raw isa Integer) || dmax_raw isa Bool || dmax_raw < 1 ||
       dmax_raw > typemax(Int)
        throw(ArgumentError("h5load: invalid derivative order dmax $(repr(dmax_raw))"))
    end

    b = try
        SimpleSplines.BSplineBasis(m, p, bc)
    catch e
        throw(ArgumentError(
            "h5load: failed to construct BSplineBasis from stored metadata: $(sprint(showerror, e))"))
    end
    return b, Int(nq_raw), Int(dmax_raw)
end

# ---------------------------------------------------------------------------
# GeometricBase.h5save / h5load for FieldSpace
# ---------------------------------------------------------------------------

"""
    h5save(h5::HDF5.H5DataStore, space::FieldSpace; path = "field_space")
    h5save(h5::HDF5.H5DataStore, model::ReducedMHD; path = "model")
    h5save(h5::HDF5.H5DataStore, ckpt::RMHDCheckpoint; path = "checkpoint")
    h5save(fpath::AbstractString, x, args...; mode = "w", kwargs...)

Extends `GeometricBase.h5save` to persist [`FieldSpace`](@ref), [`ReducedMHD`](@ref), and
[`RMHDCheckpoint`](@ref) objects together with schema version, spline basis metadata (mesh
family, breakpoints, degree, boundary conditions, quadrature order, lift, and weights),
model parameters, time grid, field coefficients, and invariants.
"""
function h5save(
        h5::HDF5.H5DataStore, space::FieldSpace{T}; path::AbstractString = "field_space"
) where {T}
    g = _open_or_create_group(h5, path)
    _write_header!(g, "FieldSpace", T)

    bx, by = SimpleSplines.bases(SimpleSplines.basis(space))
    qx, qy = SimpleSplines.quadratures(space.quadrature)
    _save_axis!(HDF5.create_group(g, "axis_1"), bx, qx)
    _save_axis!(HDF5.create_group(g, "axis_2"), by, qy)

    has_lift = space.lift !== nothing
    HDF5.write_attribute(g, "has_lift", has_lift)
    if has_lift
        g["lift"] = space.lift
    end

    has_weight = space.W_weighted != space.W_unweighted
    HDF5.write_attribute(g, "has_weight", has_weight)
    if has_weight
        g["weight"] = Matrix{T}(space.W_weighted ./ space.W_unweighted)
    end
    return g
end

"""
    h5load(::Type{FieldSpace}, h5::HDF5.H5DataStore; path = "field_space") -> FieldSpace
    h5load(::Type{ReducedMHD}, h5::HDF5.H5DataStore; path = "model") -> ReducedMHD
    h5load(::Type{RMHDCheckpoint}, h5::HDF5.H5DataStore; path = "checkpoint") -> RMHDCheckpoint
    h5load(T::Type, fpath::AbstractString, args...; kwargs...)

Extends `GeometricBase.h5load` to reconstruct [`FieldSpace`](@ref), [`ReducedMHD`](@ref),
and [`RMHDCheckpoint`](@ref) objects from an HDF5 store or file path. Throws `ArgumentError`
if the schema version, basis metadata, model metadata, or dataset dimensions are missing or
corrupt.
"""
function h5load(
        ::Type{FieldSpace}, h5::HDF5.H5DataStore; path::AbstractString = "field_space"
)
    g = _require_group(h5, path)
    T = _read_header(g, "FieldSpace")
    return _load_field_space_typed(T, g)
end

function _load_field_space_typed(::Type{T}, g::HDF5.H5DataStore) where {T <: AbstractFloat}
    g1 = _require_group(g, "axis_1")
    g2 = _require_group(g, "axis_2")
    bx, nqx, dmaxx = _load_axis(T, g1)
    by, nqy, dmaxy = _load_axis(T, g2)
    B = SimpleSplines.TensorProductBasis(bx, by)

    has_lift = _require_attr(g, "has_lift")
    has_lift isa Bool || throw(ArgumentError(
        "h5load: attribute 'has_lift' must be Bool, got $(repr(has_lift))"))
    lift = if has_lift
        L_raw = _require_dataset(g, "lift")
        if !(L_raw isa AbstractMatrix) || size(L_raw) != size(B)
            throw(ArgumentError(
                "h5load: stored lift matrix has invalid size or non-finite entries"))
        end
        L = Matrix{T}(undef, size(B))
        for idx in eachindex(L, L_raw)
            v = @inbounds L_raw[idx]
            _is_finite_real(v) || throw(ArgumentError(
                "h5load: stored lift matrix has invalid size or non-finite entries"))
            vt = convert(T, v)
            isfinite(vt) || throw(ArgumentError(
                "h5load: stored lift matrix overflows $T"))
            @inbounds L[idx] = vt
        end
        L
    else
        nothing
    end

    has_weight = _require_attr(g, "has_weight")
    has_weight isa Bool || throw(ArgumentError(
        "h5load: attribute 'has_weight' must be Bool, got $(repr(has_weight))"))
    weight = if has_weight
        W_raw = _require_dataset(g, "weight")
        qsz = (SimpleSplines.ncells(bx) * nqx, SimpleSplines.ncells(by) * nqy)
        if !(W_raw isa AbstractMatrix) || size(W_raw) != qsz
            throw(ArgumentError(
                "h5load: stored weight matrix has invalid size or non-finite entries"))
        end
        W = Matrix{T}(undef, qsz)
        for idx in eachindex(W, W_raw)
            v = @inbounds W_raw[idx]
            _is_finite_real(v) || throw(ArgumentError(
                "h5load: stored weight matrix has invalid size or non-finite entries"))
            vt = convert(T, v)
            isfinite(vt) || throw(ArgumentError(
                "h5load: stored weight matrix overflows $T"))
            @inbounds W[idx] = vt
        end
        W
    else
        nothing
    end

    return FieldSpace(
        B; nq = (nqx, nqy), dmax = (dmaxx, dmaxy), lift = lift, weight = weight)
end

# ---------------------------------------------------------------------------
# GeometricBase.h5save / h5load for ReducedMHD
# ---------------------------------------------------------------------------

function h5save(
        h5::HDF5.H5DataStore, model::ReducedMHD{T}; path::AbstractString = "model"
) where {T}
    g = _open_or_create_group(h5, path)
    _write_header!(g, "ReducedMHD", T)
    h5save(g, _scalar_space(model); path = "field_space")

    HDF5.write_attribute(g, "de", model.de)
    HDF5.write_attribute(g, "formulation", String(model.formulation))

    br_kind = if model.bracket isa CyclicBracket
        "CyclicBracket"
    elseif model.bracket isa RawBracket
        "RawBracket"
    else
        throw(ArgumentError("h5save: unsupported bracket type $(typeof(model.bracket))"))
    end
    HDF5.write_attribute(g, "bracket_kind", br_kind)
    HDF5.write_attribute(g, "bracket_weighted", model.bracket.weighted)

    if model.dissipation === nothing
        HDF5.write_attribute(g, "dissipation_kind", "none")
    elseif model.dissipation isa DoubleBracketDissipation
        HDF5.write_attribute(g, "dissipation_kind", "DoubleBracketDissipation")
        HDF5.write_attribute(g, "dissipation_nu", model.dissipation.nu)
    else
        throw(ArgumentError(
            "h5save: unsupported dissipation type $(typeof(model.dissipation))"))
    end
    return g
end

function h5load(::Type{ReducedMHD}, h5::HDF5.H5DataStore; path::AbstractString = "model")
    g = _require_group(h5, path)
    T = _read_header(g, "ReducedMHD")
    return _load_rmhd_typed(T, g)
end

function _load_rmhd_typed(::Type{T}, g::HDF5.H5DataStore) where {T <: AbstractFloat}
    space = h5load(FieldSpace, g; path = "field_space")
    eltype(space) === T || throw(ArgumentError(
        "h5load: FieldSpace eltype $(eltype(space)) does not match ReducedMHD eltype $T"))

    de_raw = _require_attr(g, "de")
    if !_is_finite_real(de_raw) || de_raw < 0
        throw(ArgumentError("h5load: invalid de $(repr(de_raw))"))
    end
    de_T = convert(T, de_raw)
    if !isfinite(de_T) || (de_raw > 0 && iszero(de_T))
        throw(ArgumentError("h5load: invalid de $(repr(de_raw)) for $T"))
    end

    form_raw = _require_attr(g, "formulation")
    form = if form_raw == "reduced"
        :reduced
    elseif form_raw == "coupled"
        :coupled
    else
        throw(ArgumentError("h5load: unknown formulation $(repr(form_raw))"))
    end

    br_kind = _require_attr(g, "bracket_kind")
    br_weighted = _require_attr(g, "bracket_weighted")
    br_weighted isa Bool || throw(ArgumentError(
        "h5load: attribute 'bracket_weighted' must be Bool, got $(repr(br_weighted))"))
    br = if br_kind == "CyclicBracket"
        CyclicBracket(space; weighted = br_weighted)
    elseif br_kind == "RawBracket"
        RawBracket(space; weighted = br_weighted)
    else
        throw(ArgumentError("h5load: unknown bracket_kind $(repr(br_kind))"))
    end

    diss_kind = _require_attr(g, "dissipation_kind")
    diss = if diss_kind == "none"
        nothing
    elseif diss_kind == "DoubleBracketDissipation"
        nu_raw = _require_attr(g, "dissipation_nu")
        if !_is_finite_real(nu_raw) || nu_raw < 0
            throw(ArgumentError("h5load: invalid dissipation_nu $(repr(nu_raw))"))
        end
        nu_T = convert(T, nu_raw)
        if !isfinite(nu_T) || (nu_raw > 0 && iszero(nu_T))
            throw(ArgumentError("h5load: invalid dissipation_nu $(repr(nu_raw)) for $T"))
        end
        DoubleBracketDissipation{T}(nu_T)
    else
        throw(ArgumentError("h5load: unknown dissipation_kind $(repr(diss_kind))"))
    end

    return ReducedMHD(
        space; de = de_T, formulation = form, bracket = br, dissipation = diss)
end

# ---------------------------------------------------------------------------
# GeometricBase.h5save / h5load for RMHDCheckpoint
# ---------------------------------------------------------------------------

function h5save(
        h5::HDF5.H5DataStore, ckpt::RMHDCheckpoint{T}; path::AbstractString = "checkpoint"
) where {T}
    g = _open_or_create_group(h5, path)
    _write_header!(g, "RMHDCheckpoint", T)
    h5save(g, ckpt.model; path = "model")

    g["times"] = ckpt.times
    g["states"] = ckpt.states

    gi = HDF5.create_group(g, "invariants")
    nt = length(ckpt.times)
    for k in _INVARIANT_KEYS
        vec_k = Vector{T}(undef, nt)
        @inbounds for j in 1:nt
            vec_k[j] = getproperty(ckpt.invariants[j], k)
        end
        gi[String(k)] = vec_k
    end
    return g
end

function h5load(
        ::Type{RMHDCheckpoint}, h5::HDF5.H5DataStore; path::AbstractString = "checkpoint"
)
    g = _require_group(h5, path)
    T = _read_header(g, "RMHDCheckpoint")
    return _load_checkpoint_typed(T, g)
end

function _load_checkpoint_typed(::Type{T}, g::HDF5.H5DataStore) where {T <: AbstractFloat}
    model = h5load(ReducedMHD, g; path = "model")
    eltype(model) === T || throw(ArgumentError(
        "h5load: ReducedMHD eltype $(eltype(model)) does not match RMHDCheckpoint eltype $T"))

    times_raw = _require_dataset(g, "times")
    (times_raw isa AbstractVector && !isempty(times_raw)) || throw(ArgumentError(
        "h5load: times dataset must be a non-empty 1D vector"))
    nt = length(times_raw)
    times = Vector{T}(undef, nt)
    for j in 1:nt
        tj = times_raw[j]
        _is_finite_real(tj) || throw(ArgumentError(
            "h5load: times contains non-finite entry"))
        tj_T = convert(T, tj)
        isfinite(tj_T) || throw(ArgumentError(
            "h5load: times entry overflows $T"))
        @inbounds times[j] = tj_T
        if j > 1 && times[j] < times[j - 1]
            throw(ArgumentError("h5load: times must be non-decreasing"))
        end
    end

    states_raw = _require_dataset(g, "states")
    n_state = state_length(model)
    if !(states_raw isa AbstractMatrix) || size(states_raw) != (n_state, nt)
        throw(ArgumentError(
            "h5load: states has size $(size(states_raw)), expected ($n_state, $nt)"))
    end
    states = Matrix{T}(undef, n_state, nt)
    for j in 1:nt, i in 1:n_state

        val = @inbounds states_raw[i, j]
        _is_finite_real(val) || throw(ArgumentError(
            "h5load: states contains non-finite entry"))
        v = convert(T, val)
        isfinite(v) || throw(ArgumentError(
            "h5load: states entry overflows $T"))
        @inbounds states[i, j] = v
    end

    gi = _require_group(g, "invariants")
    inv_cols = ntuple(8) do idx
        k = _INVARIANT_KEYS[idx]
        raw = _require_dataset(gi, String(k))
        if !(raw isa AbstractVector) || length(raw) != nt
            throw(ArgumentError(
                "h5load: invariant dataset '$(String(k))' has length $(length(raw)), expected $nt"))
        end
        col = Vector{T}(undef, nt)
        for j in 1:nt
            v = raw[j]
            _is_finite_real(v) || throw(ArgumentError(
                "h5load: invariant dataset '$(String(k))' contains non-finite entry"))
            vt = convert(T, v)
            isfinite(vt) || throw(ArgumentError(
                "h5load: invariant dataset '$(String(k))' overflows $T"))
            @inbounds col[j] = vt
        end
        col
    end

    invs = Vector{_RMHDInvariantTuple{T}}(undef, nt)
    for j in 1:nt
        vals = ntuple(idx -> @inbounds(inv_cols[idx][j]), 8)
        @inbounds invs[j] = NamedTuple{_INVARIANT_KEYS}(vals)
    end

    return RMHDCheckpoint{T, typeof(model)}(model, times, states, invs)
end
