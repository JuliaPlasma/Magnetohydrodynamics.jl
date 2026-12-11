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
- `nq`: Gauss–Legendre quadrature points per cell (scalar non-`Bool` `Integer` or 2-tuple of
  non-`Bool` `Integer`s, each in `1:typemax(Int)`).
- `dmax`: highest derivative order tabulated per axis (scalar non-`Bool` `Integer` or 2-tuple of
  non-`Bool` `Integer`s, each in `1:typemax(Int)`).
- `lift`: `nothing` or a real-valued 1-based `AbstractMatrix` of size `size(basis)`, copied and
  stored as `Matrix{T}`.
- `weight`: `nothing`, a real-valued 1-based `AbstractMatrix` of quadrature grid size
  `(Q_x, Q_y)`, or a real-valued callable `w(x, y)` / `w((x, y))` evaluated at the physical
  quadrature nodes.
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

function _validate_axis_int(name::String, v, minval::Int)
    if !(v isa Integer) || v isa Bool
        throw(ArgumentError(
            "FieldSpace: $name must be an Integer (not Bool) >= $minval, got $(typeof(v))"))
    end
    v < minval && throw(ArgumentError(
        "FieldSpace: $name must be >= $minval, got $name = $v"))
    v > typemax(Int) && throw(ArgumentError(
        "FieldSpace: $name exceeds typemax(Int) ($(typemax(Int)))"))
    return Int(v)
end

function _validate_axis_ints(name::String, val, minval::Int)
    if val isa Tuple
        length(val) == 2 || throw(DimensionMismatch(
            "FieldSpace: $name tuple has length $(length(val)), expected 2"))
        return (_validate_axis_int(name, val[1], minval),
            _validate_axis_int(name, val[2], minval))
    else
        n = _validate_axis_int(name, val, minval)
        return (n, n)
    end
end

function _fill_weighted!(
        W_weighted::Matrix{T},
        W_unweighted::Matrix{T},
        xs::AbstractVector{T},
        ys::AbstractVector{T},
        f::F
) where {T, F}
    for j in axes(W_weighted, 2), i in axes(W_weighted, 1)

        v = f(xs[i], ys[j])
        v isa Real || throw(ArgumentError(
            "FieldSpace: weight callable must return a Real value, got $(typeof(v))"))
        W_weighted[i, j] = convert(T, W_unweighted[i, j] * v)
    end
    return W_weighted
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
        eltype(weight) <: Real || throw(ArgumentError(
            "FieldSpace: weight matrix must have Real eltype, got $(eltype(weight))"))
        size(weight) == size(W_unweighted) || throw(DimensionMismatch(
            "FieldSpace: weight matrix has size $(size(weight)), expected $(size(W_unweighted))"))
        return Matrix{T}(W_unweighted .* weight)
    else
        x0 = first(xs)
        y0 = first(ys)
        f = if applicable(weight, x0, y0)
            weight
        elseif applicable(weight, (x0, y0))
            (x, y) -> weight((x, y))
        else
            throw(ArgumentError(
                "FieldSpace: weight must be nothing, an AbstractMatrix, or a callable " *
                "w(x, y) / w((x, y)), got $(typeof(weight))"))
        end
        try
            f(x0, y0)
        catch e
            e isa MethodError && throw(ArgumentError(
                "FieldSpace: weight callable $(typeof(weight)) could not be evaluated at a 2D point"))
            rethrow()
        end
        W_weighted = Matrix{T}(undef, size(W_unweighted))
        return _fill_weighted!(W_weighted, W_unweighted, xs, ys, f)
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
        eltype(lift) <: Real || throw(ArgumentError(
            "FieldSpace: lift matrix must have Real eltype, got $(eltype(lift))"))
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

# ---------------------------------------------------------------------------
# Concrete 1-parameter scalar operator bundle and 2D Dirichlet Poisson solver
# (shared across UniformMesh and GradedMesh so hot kernels compile once per T)
# ---------------------------------------------------------------------------

struct _ScalarOps{T}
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
    sz::Tuple{Int, Int}
end

function _ScalarOps(fs::FieldSpace{T}) where {T}
    return _ScalarOps{T}(
        fs.X0, fs.X1, fs.Y0, fs.Y1,
        fs.X0T, fs.X1T, fs.Y0T, fs.Y1T,
        fs.W_unweighted, fs.W_weighted, size(fs)
    )
end

struct _DirichletPoisson2D{T}
    V1::Matrix{T}
    V1T::Matrix{T}
    V2::Matrix{T}
    V2T::Matrix{T}
    inv_eig::Matrix{T}
    W1::Matrix{T}
    W2::Matrix{T}
end

function _build_dirichlet_poisson_2d(b_dir::SimpleSplines.TensorProductBasis{
        T, 2}) where {T}
    q = SimpleSplines.TensorProductQuadrature(b_dir)
    q1, q2 = SimpleSplines.quadratures(q)
    K1 = Matrix{Float64}(SimpleSplines.stiffness_matrix(q1))
    M1 = Matrix{Float64}(SimpleSplines.mass_matrix(q1))
    K2 = Matrix{Float64}(SimpleSplines.stiffness_matrix(q2))
    M2 = Matrix{Float64}(SimpleSplines.mass_matrix(q2))
    eg1 = LinearAlgebra.eigen(LinearAlgebra.Symmetric(K1), LinearAlgebra.Symmetric(M1))
    eg2 = LinearAlgebra.eigen(LinearAlgebra.Symmetric(K2), LinearAlgebra.Symmetric(M2))
    V1 = Matrix{T}(eg1.vectors)
    V1T = Matrix{T}(transpose(V1))
    V2 = Matrix{T}(eg2.vectors)
    V2T = Matrix{T}(transpose(V2))
    n1, n2 = size(b_dir)
    inv_eig = Matrix{T}(undef, n1, n2)
    @inbounds for j in 1:n2, i in 1:n1

        inv_eig[i, j] = inv(convert(T, eg1.values[i] + eg2.values[j]))
    end
    W1 = Matrix{T}(undef, n1, n2)
    W2 = Matrix{T}(undef, n1, n2)
    return _DirichletPoisson2D{T}(V1, V1T, V2, V2T, inv_eig, W1, W2)
end

@noinline function _solve_dirichlet_poisson!(
        out::Matrix{T}, op::_DirichletPoisson2D{T}, rhs::Matrix{T}
) where {T}
    LinearAlgebra.mul!(op.W1, op.V1T, rhs)
    LinearAlgebra.mul!(op.W2, op.W1, op.V2)
    W2 = op.W2
    inv_eig = op.inv_eig
    @inbounds for idx in eachindex(W2, inv_eig)
        W2[idx] *= inv_eig[idx]
    end
    LinearAlgebra.mul!(op.W1, op.V1, W2)
    LinearAlgebra.mul!(out, op.W1, op.V2T)
    return out
end
