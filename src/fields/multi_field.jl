"""
    MultiFieldSpace(dynamical::NamedTuple, algebraic::NamedTuple = NamedTuple())

Named collection of dynamical and algebraic [`FieldSpace`](@ref) objects sharing a common
element type `T`.

Throws `ArgumentError` if `dynamical` is empty, if any field name appears in both `dynamical`
and `algebraic`, if any entry is not a [`FieldSpace`](@ref), or if entries do not share a
common element type.
"""
struct MultiFieldSpace{T, D <: NamedTuple, A <: NamedTuple}
    dynamical::D
    algebraic::A

    function MultiFieldSpace(
            dynamical::D, algebraic::A = NamedTuple()
    ) where {D <: NamedTuple, A <: NamedTuple}
        isempty(dynamical) && throw(ArgumentError(
            "MultiFieldSpace: dynamical fields must be non-empty"))

        dyn_names = keys(dynamical)
        alg_names = keys(algebraic)
        for name in alg_names
            name in dyn_names && throw(ArgumentError(
                "MultiFieldSpace: duplicate field name :$name in dynamical and algebraic"))
        end

        for (name, sp) in pairs(dynamical)
            sp isa FieldSpace || throw(ArgumentError(
                "MultiFieldSpace: dynamical field :$name must be a FieldSpace, got $(typeof(sp))"))
        end
        for (name, sp) in pairs(algebraic)
            sp isa FieldSpace || throw(ArgumentError(
                "MultiFieldSpace: algebraic field :$name must be a FieldSpace, got $(typeof(sp))"))
        end

        T = eltype(first(values(dynamical)))
        for (name, sp) in pairs(dynamical)
            eltype(sp) === T || throw(ArgumentError(
                "MultiFieldSpace: dynamical field :$name has eltype $(eltype(sp)), expected $T"))
        end
        for (name, sp) in pairs(algebraic)
            eltype(sp) === T || throw(ArgumentError(
                "MultiFieldSpace: algebraic field :$name has eltype $(eltype(sp)), expected $T"))
        end

        return new{T, D, A}(dynamical, algebraic)
    end
end

"""
    dynamical_fields(x)

Return the tuple of dynamical field names (`Symbol`s) of a [`MultiFieldSpace`](@ref) or
[`FieldLayout`](@ref).
"""
dynamical_fields(mfs::MultiFieldSpace) = keys(mfs.dynamical)

"""
    algebraic_fields(x)

Return the tuple of algebraic field names (`Symbol`s) of a [`MultiFieldSpace`](@ref) or
[`FieldLayout`](@ref), or `()` when no algebraic fields are present.
"""
algebraic_fields(mfs::MultiFieldSpace) = keys(mfs.algebraic)

Base.eltype(::MultiFieldSpace{T}) where {T} = T
Base.eltype(::Type{<:MultiFieldSpace{T}}) where {T} = T
Base.keys(mfs::MultiFieldSpace) = (keys(mfs.dynamical)..., keys(mfs.algebraic)...)

function Base.length(mfs::MultiFieldSpace)
    total = 0
    for sp in values(mfs.dynamical)
        total += length(sp)
    end
    for sp in values(mfs.algebraic)
        total += length(sp)
    end
    return total
end

function Base.getindex(mfs::MultiFieldSpace, name::Symbol)
    if haskey(mfs.dynamical, name)
        return mfs.dynamical[name]
    elseif haskey(mfs.algebraic, name)
        return mfs.algebraic[name]
    else
        throw(KeyError(name))
    end
end

"""
    FieldLayout(mfs::MultiFieldSpace)

Contiguous 1-based column-major flat-vector layout assigning disjoint index ranges and 2D
shapes to each field of `mfs` in `(dynamical..., algebraic...)` order.

Use [`field_view`](@ref) to obtain zero-allocation reshaped 2D views aliasing a flat state
vector.
"""
struct FieldLayout{K, Kd, Ka}
    names::NTuple{K, Symbol}
    dynamical::NTuple{Kd, Symbol}
    algebraic::NTuple{Ka, Symbol}
    ranges::NTuple{K, UnitRange{Int}}
    shapes::NTuple{K, NTuple{2, Int}}
    total_length::Int
end

function FieldLayout(mfs::MultiFieldSpace)
    dyn = keys(mfs.dynamical)
    alg = keys(mfs.algebraic)
    all_names = (dyn..., alg...)
    all_spaces = (values(mfs.dynamical)..., values(mfs.algebraic)...)
    K = length(all_names)
    Kd = length(dyn)
    Ka = length(alg)

    ranges_vec = Vector{UnitRange{Int}}(undef, K)
    shapes_vec = Vector{NTuple{2, Int}}(undef, K)
    offset = 0
    for i in 1:K
        sp = all_spaces[i]
        n = length(sp)
        ranges_vec[i] = (offset + 1):(offset + n)
        shapes_vec[i] = size(sp)
        offset += n
    end

    ranges = NTuple{K, UnitRange{Int}}(ranges_vec)
    shapes = NTuple{K, NTuple{2, Int}}(shapes_vec)
    return FieldLayout{K, Kd, Ka}(all_names, dyn, alg, ranges, shapes, offset)
end

dynamical_fields(layout::FieldLayout) = layout.dynamical
algebraic_fields(layout::FieldLayout) = layout.algebraic
Base.length(layout::FieldLayout) = layout.total_length
Base.keys(layout::FieldLayout) = layout.names

@noinline function _throw_field_view_offset()
    throw(ArgumentError("field_view: state vector must use 1-based indexing"))
end

@noinline function _throw_field_view_length(lu::Int, lt::Int)
    throw(DimensionMismatch(
        "field_view: state vector has length $lu, expected $lt"))
end

@noinline function _throw_field_view_key(name::Symbol)
    throw(KeyError(name))
end

"""
    field_view(u::AbstractVector, layout::FieldLayout, name::Symbol)

Return a reshaped 2D view aliasing the slice of `u` assigned to `name` by `layout`.

Throws `ArgumentError` if `u` is not 1-based indexed, `DimensionMismatch` if
`length(u) != length(layout)`, and `KeyError` if `name` is not in `layout`.
"""
function field_view(u::AbstractVector, layout::FieldLayout{K}, name::Symbol) where {K}
    Base.has_offset_axes(u) && _throw_field_view_offset()
    length(u) == layout.total_length ||
        _throw_field_view_length(length(u), layout.total_length)
    idx = 0
    for i in 1:K
        if @inbounds layout.names[i] === name
            idx = i
            break
        end
    end
    idx == 0 && _throw_field_view_key(name)
    r = @inbounds layout.ranges[idx]
    sh = @inbounds layout.shapes[idx]
    return reshape(view(u, r), sh)
end
