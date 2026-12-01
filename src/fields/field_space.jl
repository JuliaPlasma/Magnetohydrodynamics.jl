"""
    FieldSpace(basis::SimpleSplines.TensorProductBasis{T, 2};
               nq = map(SimpleSplines.quadrature_order, SimpleSplines.degree(basis)),
               dmax = 3,
               lift = nothing,
               weight = nothing)

Two-dimensional scalar spline field space wrapping a `SimpleSplines.TensorProductBasis{T, 2}`,
its tensor-product quadrature, factored Kronecker mass operator, one-dimensional sparse basis
tabulations (`X0`, `X1`, `Y0`, `Y1`) together with their materialized transposes
(`X0T`, `X1T`, `Y0T`, `Y1T`), unweighted and weighted quadrature weight matrices, and an
optional background `lift` matrix of size `size(basis)`.

# Keyword arguments
- `nq`: Gauss–Legendre quadrature points per cell (scalar `Integer` or 2-tuple of `Integer`s,
  each at least `1`).
- `dmax`: highest derivative order tabulated per axis (scalar `Integer` or 2-tuple of
  `Integer`s, each at least `1`).
- `lift`: `nothing` or a 1-based `AbstractMatrix` of size `size(basis)`, copied and stored as
  `Matrix{T}`.
- `weight`: `nothing`, a 1-based `AbstractMatrix` of quadrature grid size `(Q_x, Q_y)`, or a
  callable `w(x, y)` / `w((x, y))` evaluated at the physical quadrature nodes.
"""
struct FieldSpace{
    T,
    BT <: SimpleSplines.TensorProductBasis{T, 2},
    QT <: SimpleSplines.TensorProductQuadrature{T, 2, BT},
    MT <: SimpleSplines.KroneckerMass{T, 2},
    LT <: Union{Nothing, Matrix{T}}
}
    basis::BT
    quadrature::QT
    mass::MT
    X0::SparseArrays.SparseMatrixCSC{T, Int}
    X1::SparseArrays.SparseMatrixCSC{T, Int}
    Y0::SparseArrays.SparseMatrixCSC{T, Int}
    Y1::SparseArrays.SparseMatrixCSC{T, Int}
    X0T::SparseArrays.SparseMatrixCSC{T, Int}
    X1T::SparseArrays.SparseMatrixCSC{T, Int}
    Y0T::SparseArrays.SparseMatrixCSC{T, Int}
    Y1T::SparseArrays.SparseMatrixCSC{T, Int}
    W_unweighted::Matrix{T}
    W_weighted::Matrix{T}
    lift::LT
end

function _validate_axis_ints(name::String, val, minval::Int)
    if val isa Integer
        val >= minval || throw(ArgumentError(
            "FieldSpace: $name must be >= $minval, got $name = $val"))
        return (Int(val), Int(val))
    elseif val isa Tuple
        length(val) == 2 || throw(DimensionMismatch(
            "FieldSpace: $name tuple has length $(length(val)), expected 2"))
        all(v -> v isa Integer && v >= minval, val) || throw(ArgumentError(
            "FieldSpace: $name entries must be integers >= $minval, got $name = $val"))
        return (Int(val[1]), Int(val[2]))
    else
        throw(ArgumentError(
            "FieldSpace: $name must be an Integer or 2-tuple of Integers, got $(typeof(val))"))
    end
end

function _build_weighted_matrix(
        ::Type{T},
        W_unweighted::Matrix{T},
        xs::AbstractVector{T},
        ys::AbstractVector{T},
        weight
) where {T}
    if weight === nothing
        return copy(W_unweighted)
    elseif weight isa AbstractMatrix
        Base.has_offset_axes(weight) && throw(ArgumentError(
            "FieldSpace: weight matrix must use 1-based indexing"))
        size(weight) == size(W_unweighted) || throw(DimensionMismatch(
            "FieldSpace: weight matrix has size $(size(weight)), expected $(size(W_unweighted))"))
        return Matrix{T}(W_unweighted .* weight)
    else
        x0 = first(xs)
        y0 = first(ys)
        W_weighted = Matrix{T}(undef, size(W_unweighted))
        if applicable(weight, x0, y0)
            for j in axes(W_weighted, 2), i in axes(W_weighted, 1)

                W_weighted[i, j] = convert(T, W_unweighted[i, j] * weight(xs[i], ys[j]))
            end
            return W_weighted
        elseif applicable(weight, (x0, y0))
            for j in axes(W_weighted, 2), i in axes(W_weighted, 1)

                W_weighted[i, j] = convert(T, W_unweighted[i, j] * weight((xs[i], ys[j])))
            end
            return W_weighted
        else
            throw(ArgumentError(
                "FieldSpace: weight must be nothing, an AbstractMatrix, or a callable " *
                "w(x, y) / w((x, y)), got $(typeof(weight))"))
        end
    end
end

function FieldSpace(
        b::SimpleSplines.TensorProductBasis{T, 2};
        nq = map(SimpleSplines.quadrature_order, SimpleSplines.degree(b)),
        dmax = 3,
        lift = nothing,
        weight = nothing
) where {T}
    nqs = _validate_axis_ints("nq", nq, 1)
    dmaxs = _validate_axis_ints("dmax", dmax, 1)

    lift_mat = if lift === nothing
        nothing
    elseif lift isa AbstractMatrix
        Base.has_offset_axes(lift) && throw(ArgumentError(
            "FieldSpace: lift matrix must use 1-based indexing"))
        size(lift) == size(b) || throw(DimensionMismatch(
            "FieldSpace: lift has size $(size(lift)), expected $(size(b))"))
        Matrix{T}(lift)
    else
        throw(ArgumentError(
            "FieldSpace: lift must be nothing or an AbstractMatrix, got $(typeof(lift))"))
    end

    quad = SimpleSplines.TensorProductQuadrature(b; nq = nqs, dmax = dmaxs)
    mass = SimpleSplines.mass_operator(quad)
    qx, qy = SimpleSplines.quadratures(quad)

    X0 = SimpleSplines.basis_values(qx, 0)
    X1 = SimpleSplines.basis_values(qx, 1)
    Y0 = SimpleSplines.basis_values(qy, 0)
    Y1 = SimpleSplines.basis_values(qy, 1)

    X0T = SparseArrays.SparseMatrixCSC(transpose(X0))
    X1T = SparseArrays.SparseMatrixCSC(transpose(X1))
    Y0T = SparseArrays.SparseMatrixCSC(transpose(Y0))
    Y1T = SparseArrays.SparseMatrixCSC(transpose(Y1))

    wx = SimpleSplines.quadrature_weights(qx)
    wy = SimpleSplines.quadrature_weights(qy)
    W_unweighted = Matrix{T}(wx * transpose(wy))
    W_weighted = _build_weighted_matrix(
        T,
        W_unweighted,
        SimpleSplines.quadrature_nodes(qx),
        SimpleSplines.quadrature_nodes(qy),
        weight
    )

    return FieldSpace{T, typeof(b), typeof(quad), typeof(mass), typeof(lift_mat)}(
        b, quad, mass, X0, X1, Y0, Y1, X0T, X1T, Y0T, Y1T, W_unweighted, W_weighted, lift_mat
    )
end

SimpleSplines.basis(fs::FieldSpace) = fs.basis
SimpleSplines.nbasis(fs::FieldSpace) = SimpleSplines.nbasis(fs.basis)
SimpleSplines.mass_operator(fs::FieldSpace) = fs.mass

Base.size(fs::FieldSpace) = size(fs.basis)
function Base.size(fs::FieldSpace, d::Integer)
    d >= 1 || throw(BoundsError(size(fs), d))
    return d <= 2 ? size(fs.basis)[d] : 1
end
Base.length(fs::FieldSpace) = length(fs.basis)
Base.ndims(::FieldSpace) = 2
Base.ndims(::Type{<:FieldSpace}) = 2
Base.eltype(::FieldSpace{T}) where {T} = T
Base.eltype(::Type{<:FieldSpace{T}}) where {T} = T
