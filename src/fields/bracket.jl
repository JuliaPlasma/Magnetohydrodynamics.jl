abstract type AbstractBracket{T} end

Base.eltype(::AbstractBracket{T}) where {T} = T
Base.eltype(::Type{<:AbstractBracket{T}}) where {T} = T
Base.size(br::AbstractBracket) = size(br.space)
Base.size(br::AbstractBracket, d::Integer) = size(br.space, d)
Base.length(br::AbstractBracket) = length(br.space)

struct _CyclicScratch{T}
    tmp::Matrix{T}
    A0::Matrix{T}
    Ax::Matrix{T}
    Ay::Matrix{T}
    B0::Matrix{T}
    Bx::Matrix{T}
    By::Matrix{T}
    G00::Matrix{T}
    G01::Matrix{T}
    G10::Matrix{T}
end

function _CyclicScratch(::Type{T}, ny::Int, qx::Int, qy::Int) where {T}
    return _CyclicScratch{T}(
        Matrix{T}(undef, qx, ny),
        Matrix{T}(undef, qx, qy),
        Matrix{T}(undef, qx, qy),
        Matrix{T}(undef, qx, qy),
        Matrix{T}(undef, qx, qy),
        Matrix{T}(undef, qx, qy),
        Matrix{T}(undef, qx, qy),
        Matrix{T}(undef, qx, qy),
        Matrix{T}(undef, qx, qy),
        Matrix{T}(undef, qx, qy)
    )
end

struct _RawScratch{T}
    tmp::Matrix{T}
    Ax::Matrix{T}
    Ay::Matrix{T}
    Bx::Matrix{T}
    By::Matrix{T}
    G00::Matrix{T}
end

function _RawScratch(::Type{T}, ny::Int, qx::Int, qy::Int) where {T}
    return _RawScratch{T}(
        Matrix{T}(undef, qx, ny),
        Matrix{T}(undef, qx, qy),
        Matrix{T}(undef, qx, qy),
        Matrix{T}(undef, qx, qy),
        Matrix{T}(undef, qx, qy),
        Matrix{T}(undef, qx, qy)
    )
end

struct _BracketOps{T}
    ops::_ScalarOps{T}
    W::Matrix{T}
    cyclic::Bool
    cyclic_scratch::_CyclicScratch{T}
    raw_scratch::_RawScratch{T}
end

function _BracketOps(space::FieldSpace{T}, W::Matrix{T}, cyclic::Bool,
        sc::_CyclicScratch{T}) where {T}
    empty_raw = _RawScratch(T, 0, 0, 0)
    return _BracketOps{T}(_ScalarOps(space), W, cyclic, sc, empty_raw)
end

function _BracketOps(space::FieldSpace{T}, W::Matrix{T}, cyclic::Bool,
        sc::_RawScratch{T}) where {T}
    empty_cyc = _CyclicScratch(T, 0, 0, 0)
    return _BracketOps{T}(_ScalarOps(space), W, cyclic, empty_cyc, sc)
end

@doc raw"""
    CyclicBracket(space::FieldSpace; weighted::Bool = false)

Matrix-free cyclically averaged Galerkin Poisson bracket operator on a 2D [`FieldSpace`](@ref):

```math
\bar{T}(\Phi_{ij}, a, b) = \frac{1}{3}\bigl(T(\Phi_{ij}, a, b) + T(a, b, \Phi_{ij}) + T(b, \Phi_{ij}, a)\bigr),
```

where ``T(c, a, b) = \iint_\Omega c\,(\partial_x a\,\partial_y b - \partial_y a\,\partial_x b)\,w\,dx\,dy``.
By default (`weighted = false`) the unweighted quadrature matrix is used; pass `weighted = true`
to include the user geometric weight stored in `space`.

The preallocated scratch buffers make in-place [`bracket!`](@ref) and [`bracket_jvp!`](@ref)
allocation-free on matching element types. One instance belongs to one task.
"""
struct CyclicBracket{T, FS <: FieldSpace{T}} <: AbstractBracket{T}
    space::FS
    weighted::Bool
    W::Matrix{T}
    scratch::_CyclicScratch{T}
    ops::_BracketOps{T}
end

function CyclicBracket(space::FieldSpace{T}; weighted::Bool = false) where {T}
    W = weighted ? space.W_weighted : space.W_unweighted
    _, ny = size(space)
    qx, qy = size(W)
    scratch = _CyclicScratch(T, ny, qx, qy)
    ops = _BracketOps(space, W, true, scratch)
    return CyclicBracket{T, typeof(space)}(space, weighted, W, scratch, ops)
end

@doc raw"""
    RawBracket(space::FieldSpace; weighted::Bool = false)

Matrix-free raw (un-symmetrized) Galerkin Poisson bracket operator on a 2D [`FieldSpace`](@ref):

```math
T(\Phi_{ij}, a, b) = \iint_\Omega \Phi_{ij}\,(\partial_x a\,\partial_y b - \partial_y a\,\partial_x b)\,w\,dx\,dy.
```

By default (`weighted = false`) the unweighted quadrature matrix is used; pass `weighted = true`
to include the user geometric weight stored in `space`. Unlike [`CyclicBracket`](@ref), this
operator is not totally antisymmetric in the presence of boundary fluxes or under-integrated
quadrature.
"""
struct RawBracket{T, FS <: FieldSpace{T}} <: AbstractBracket{T}
    space::FS
    weighted::Bool
    W::Matrix{T}
    scratch::_RawScratch{T}
    ops::_BracketOps{T}
end

function RawBracket(space::FieldSpace{T}; weighted::Bool = false) where {T}
    W = weighted ? space.W_weighted : space.W_unweighted
    _, ny = size(space)
    qx, qy = size(W)
    scratch = _RawScratch(T, ny, qx, qy)
    ops = _BracketOps(space, W, false, scratch)
    return RawBracket{T, typeof(space)}(space, weighted, W, scratch, ops)
end

# ---------------------------------------------------------------------------
# Aliasing and input guards (public Base APIs only, zero allocation)
# ---------------------------------------------------------------------------

@inline function _unwrap_storage(x::AbstractArray)
    p = parent(x)
    return p === x ? x : _unwrap_storage(p)
end

@inline function _unwrap_subarray(x::AbstractArray)
    x isa SubArray && return x
    p = parent(x)
    return p === x ? x : _unwrap_subarray(p)
end

@inline _idx_overlap(a::OrdinalRange, b::OrdinalRange) = !isempty(intersect(a, b))
@inline _idx_overlap(a::Integer, b::OrdinalRange) = a in b
@inline _idx_overlap(a::OrdinalRange, b::Integer) = b in a
@inline _idx_overlap(a::Integer, b::Integer) = a == b
@inline _idx_overlap(::Any, ::Any) = true

@inline function _strided_byte_span(A::StridedArray)
    el = UInt(Base.elsize(A))
    p = UInt(pointer(A))
    sz = size(A)
    st = strides(A)
    neg = UInt(0)
    pos = UInt(0)
    for d in eachindex(sz, st)
        sd = st[d]
        delta = UInt(sz[d] - 1) * UInt(abs(sd)) * el
        if sd < 0
            neg += delta
        else
            pos += delta
        end
    end
    return (p - neg, p + pos + el)
end

@inline function _strided_ptr_overlap(A::StridedArray, B::StridedArray)
    GC.@preserve A B begin
        loA, hiA = _strided_byte_span(A)
        loB, hiB = _strided_byte_span(B)
    end
    return loA < hiB && loB < hiA
end

function _arrays_alias(A::AbstractArray, B::AbstractArray)
    A === B && return true
    (isempty(A) || isempty(B)) && return false
    pA = _unwrap_storage(A)
    pB = _unwrap_storage(B)
    if pA === pB
        sA = _unwrap_subarray(A)
        sB = _unwrap_subarray(B)
        if sA isa SubArray && sB isa SubArray && parent(sA) === parent(sB)
            iA = parentindices(sA)
            iB = parentindices(sB)
            length(iA) == length(iB) && return all(map(_idx_overlap, iA, iB))
        end
        return true
    end
    if pA isa StridedArray && pB isa StridedArray
        sA = A isa StridedArray ? A : pA
        sB = B isa StridedArray ? B : pB
        return _strided_ptr_overlap(sA, sB)
    end
    return false
end

@noinline function _throw_offset_arg(fn::String, arg::String)
    throw(ArgumentError("$fn: $arg must use 1-based indexing"))
end

@noinline function _throw_alias_arg(fn::String, arg::String)
    throw(ArgumentError("$fn: output aliases input $arg"))
end

@noinline function _throw_shape_arg(fn::String, arg::String, got::Tuple, expected::Tuple)
    throw(DimensionMismatch("$fn: $arg has size $got, expected $expected"))
end

@noinline function _throw_narrow_arg(fn::String, outT::Type, reqT::Type)
    throw(ArgumentError(
        "$fn: output element type $outT cannot hold promoted element type $reqT without narrowing"))
end

@inline function _check_matrix(fn::String, arg::String, A::AbstractMatrix, sz::NTuple{
        2, Int})
    Base.has_offset_axes(A) && _throw_offset_arg(fn, arg)
    size(A) == sz || _throw_shape_arg(fn, arg, size(A), sz)
    return nothing
end

# ---------------------------------------------------------------------------
# Core factored sparse contraction kernels (1-parameter _ScalarOps{T} / _BracketOps{T})
# ---------------------------------------------------------------------------

function _accum_cyclic_ops!(
        out::AbstractMatrix,
        fs::_ScalarOps{T},
        W::Matrix{T},
        a::AbstractMatrix,
        b::AbstractMatrix,
        sc::_CyclicScratch{R},
        add::Bool
) where {T, R}
    tmp = sc.tmp
    A0, Ax, Ay = sc.A0, sc.Ax, sc.Ay
    B0, Bx, By = sc.B0, sc.Bx, sc.By
    G00, G01, G10 = sc.G00, sc.G01, sc.G10

    LinearAlgebra.mul!(tmp, fs.X0T, a)
    LinearAlgebra.mul!(A0, tmp, fs.Y0)
    LinearAlgebra.mul!(Ay, tmp, fs.Y1)
    LinearAlgebra.mul!(tmp, fs.X1T, a)
    LinearAlgebra.mul!(Ax, tmp, fs.Y0)

    LinearAlgebra.mul!(tmp, fs.X0T, b)
    LinearAlgebra.mul!(B0, tmp, fs.Y0)
    LinearAlgebra.mul!(By, tmp, fs.Y1)
    LinearAlgebra.mul!(tmp, fs.X1T, b)
    LinearAlgebra.mul!(Bx, tmp, fs.Y0)

    @. G00 = W * (Ax * By - Ay * Bx)
    @. G01 = W * (A0 * Bx - B0 * Ax)
    @. G10 = W * (B0 * Ay - A0 * By)

    LinearAlgebra.mul!(tmp, G00, fs.Y0T)
    LinearAlgebra.mul!(tmp, G01, fs.Y1T, one(R), one(R))
    if add
        LinearAlgebra.mul!(out, fs.X0, tmp, one(R), one(R))
    else
        LinearAlgebra.mul!(out, fs.X0, tmp)
    end
    LinearAlgebra.mul!(tmp, G10, fs.Y0T)
    LinearAlgebra.mul!(out, fs.X1, tmp, one(R), one(R))
    return out
end

function _accum_raw_ops!(
        out::AbstractMatrix,
        fs::_ScalarOps{T},
        W::Matrix{T},
        a::AbstractMatrix,
        b::AbstractMatrix,
        sc::_RawScratch{R},
        add::Bool
) where {T, R}
    tmp = sc.tmp
    Ax, Ay = sc.Ax, sc.Ay
    Bx, By = sc.Bx, sc.By
    G00 = sc.G00

    LinearAlgebra.mul!(tmp, fs.X1T, a)
    LinearAlgebra.mul!(Ax, tmp, fs.Y0)
    LinearAlgebra.mul!(tmp, fs.X0T, a)
    LinearAlgebra.mul!(Ay, tmp, fs.Y1)

    LinearAlgebra.mul!(tmp, fs.X1T, b)
    LinearAlgebra.mul!(Bx, tmp, fs.Y0)
    LinearAlgebra.mul!(tmp, fs.X0T, b)
    LinearAlgebra.mul!(By, tmp, fs.Y1)

    @. G00 = W * (Ax * By - Ay * Bx)

    LinearAlgebra.mul!(tmp, G00, fs.Y0T)
    if add
        LinearAlgebra.mul!(out, fs.X0, tmp, one(R), one(R))
    else
        LinearAlgebra.mul!(out, fs.X0, tmp)
    end
    return out
end

@noinline function _eval_bracket_ops!(
        out::AbstractMatrix,
        bo::_BracketOps{T},
        a::AbstractMatrix,
        b::AbstractMatrix,
        ::Type{R},
        reuse::Bool
) where {T, R}
    if bo.cyclic
        sc = (reuse && R === T) ? bo.cyclic_scratch :
             _CyclicScratch(R, bo.ops.sz[2], size(bo.W, 1), size(bo.W, 2))
        _accum_cyclic_ops!(out, bo.ops, bo.W, a, b, sc, false)
        out ./= convert(eltype(out), 3)
    else
        sc = (reuse && R === T) ? bo.raw_scratch :
             _RawScratch(R, bo.ops.sz[2], size(bo.W, 1), size(bo.W, 2))
        _accum_raw_ops!(out, bo.ops, bo.W, a, b, sc, false)
    end
    return out
end

@noinline function _eval_jvp_ops!(
        out::AbstractMatrix,
        bo::_BracketOps{T},
        a::AbstractMatrix,
        b::AbstractMatrix,
        δa::AbstractMatrix,
        δb::AbstractMatrix,
        ::Type{R},
        reuse::Bool
) where {T, R}
    if bo.cyclic
        sc = (reuse && R === T) ? bo.cyclic_scratch :
             _CyclicScratch(R, bo.ops.sz[2], size(bo.W, 1), size(bo.W, 2))
        _accum_cyclic_ops!(out, bo.ops, bo.W, δa, b, sc, false)
        _accum_cyclic_ops!(out, bo.ops, bo.W, a, δb, sc, true)
        out ./= convert(eltype(out), 3)
    else
        sc = (reuse && R === T) ? bo.raw_scratch :
             _RawScratch(R, bo.ops.sz[2], size(bo.W, 1), size(bo.W, 2))
        _accum_raw_ops!(out, bo.ops, bo.W, δa, b, sc, false)
        _accum_raw_ops!(out, bo.ops, bo.W, a, δb, sc, true)
    end
    return out
end

@inline function _bracket_ops!(
        out::AbstractMatrix, bo::_BracketOps{T}, a::AbstractMatrix, b::AbstractMatrix
) where {T}
    R = promote_type(T, eltype(a), eltype(b))
    return _eval_bracket_ops!(out, bo, a, b, R, true)
end

@inline function _bracket_jvp_ops!(
        out::AbstractMatrix,
        bo::_BracketOps{T},
        a::AbstractMatrix,
        b::AbstractMatrix,
        δa::AbstractMatrix,
        δb::AbstractMatrix
) where {T}
    R = promote_type(T, eltype(a), eltype(b), eltype(δa), eltype(δb))
    return _eval_jvp_ops!(out, bo, a, b, δa, δb, R, true)
end

# ---------------------------------------------------------------------------
# Public API: bracket!, bracket, bracket_jvp!, bracket_jvp, trilinear_form
# ---------------------------------------------------------------------------

"""
    bracket!(out::AbstractMatrix, br::Union{CyclicBracket, RawBracket},
             a::AbstractMatrix, b::AbstractMatrix)

Evaluate the Galerkin Poisson bracket of coefficient matrices `a` and `b` in place into `out`,
and return `out`.

Throws `ArgumentError` if `out` aliases `a` or `b`, if any array is not 1-based indexed, or if
`eltype(out)` cannot hold the promoted element type without narrowing. Throws
`DimensionMismatch` if any array size differs from `size(br)`. All checks run before modifying
`out`. Non-finite (`NaN`/`Inf`) entries in `a` or `b` propagate to `out` without throwing.
"""
function bracket!(
        out::AbstractMatrix, br::AbstractBracket{T}, a::AbstractMatrix, b::AbstractMatrix
) where {T}
    bo = br.ops
    sz = bo.ops.sz
    _check_matrix("bracket!", "out", out, sz)
    _check_matrix("bracket!", "a", a, sz)
    _check_matrix("bracket!", "b", b, sz)
    _arrays_alias(out, a) && _throw_alias_arg("bracket!", "a")
    _arrays_alias(out, b) && _throw_alias_arg("bracket!", "b")

    R = promote_type(T, eltype(a), eltype(b))
    promote_type(eltype(out), R) === eltype(out) ||
        _throw_narrow_arg("bracket!", eltype(out), R)

    return _eval_bracket_ops!(out, bo, a, b, R, true)
end

"""
    bracket(br::Union{CyclicBracket, RawBracket}, a::AbstractMatrix, b::AbstractMatrix)

Out-of-place Galerkin Poisson bracket returning a newly allocated `Matrix` of the promoted
element type of `br`, `a`, and `b` (including dual numbers).
"""
function bracket(br::AbstractBracket{T}, a::AbstractMatrix, b::AbstractMatrix) where {T}
    bo = br.ops
    sz = bo.ops.sz
    _check_matrix("bracket", "a", a, sz)
    _check_matrix("bracket", "b", b, sz)

    R = promote_type(T, eltype(a), eltype(b))
    out = Matrix{R}(undef, sz)
    return _eval_bracket_ops!(out, bo, a, b, R, false)
end

"""
    bracket_jvp!(out::AbstractMatrix, br::Union{CyclicBracket, RawBracket},
                 a::AbstractMatrix, b::AbstractMatrix,
                 δa::AbstractMatrix, δb::AbstractMatrix)

Evaluate the directional derivative (Jacobian-vector product) ``R(\\delta a, b) + R(a, \\delta b)``
of `br` in place into `out`, and return `out`.

Throws `ArgumentError` if `out` aliases any of `a`, `b`, `δa`, `δb`, if any array is not
1-based indexed, or if `eltype(out)` cannot hold the promoted element type without narrowing.
Throws `DimensionMismatch` if any array size differs from `size(br)`. Input arguments may alias
one another. All checks run before modifying `out`. Non-finite entries propagate cleanly.
"""
function bracket_jvp!(
        out::AbstractMatrix,
        br::AbstractBracket{T},
        a::AbstractMatrix,
        b::AbstractMatrix,
        δa::AbstractMatrix,
        δb::AbstractMatrix
) where {T}
    bo = br.ops
    sz = bo.ops.sz
    _check_matrix("bracket_jvp!", "out", out, sz)
    _check_matrix("bracket_jvp!", "a", a, sz)
    _check_matrix("bracket_jvp!", "b", b, sz)
    _check_matrix("bracket_jvp!", "δa", δa, sz)
    _check_matrix("bracket_jvp!", "δb", δb, sz)
    _arrays_alias(out, a) && _throw_alias_arg("bracket_jvp!", "a")
    _arrays_alias(out, b) && _throw_alias_arg("bracket_jvp!", "b")
    _arrays_alias(out, δa) && _throw_alias_arg("bracket_jvp!", "δa")
    _arrays_alias(out, δb) && _throw_alias_arg("bracket_jvp!", "δb")

    R = promote_type(T, eltype(a), eltype(b), eltype(δa), eltype(δb))
    promote_type(eltype(out), R) === eltype(out) ||
        _throw_narrow_arg("bracket_jvp!", eltype(out), R)

    return _eval_jvp_ops!(out, bo, a, b, δa, δb, R, true)
end

"""
    bracket_jvp(br::Union{CyclicBracket, RawBracket},
                a::AbstractMatrix, b::AbstractMatrix,
                δa::AbstractMatrix, δb::AbstractMatrix)

Out-of-place directional derivative ``R(\\delta a, b) + R(a, \\delta b)`` returning a newly
allocated `Matrix` of the promoted element type.
"""
function bracket_jvp(
        br::AbstractBracket{T},
        a::AbstractMatrix,
        b::AbstractMatrix,
        δa::AbstractMatrix,
        δb::AbstractMatrix
) where {T}
    bo = br.ops
    sz = bo.ops.sz
    _check_matrix("bracket_jvp", "a", a, sz)
    _check_matrix("bracket_jvp", "b", b, sz)
    _check_matrix("bracket_jvp", "δa", δa, sz)
    _check_matrix("bracket_jvp", "δb", δb, sz)

    R = promote_type(T, eltype(a), eltype(b), eltype(δa), eltype(δb))
    out = Matrix{R}(undef, sz)
    return _eval_jvp_ops!(out, bo, a, b, δa, δb, R, false)
end

"""
    trilinear_form(br::Union{CyclicBracket, RawBracket},
                   c::AbstractMatrix, a::AbstractMatrix, b::AbstractMatrix)

Evaluate the scalar Galerkin trilinear form ``\\sum_{i,j} c_{ij}\\,R_{ij}(a, b)`` using the
promoted element type of `br`, `c`, `a`, and `b` (including dual numbers).
"""
function trilinear_form(
        br::AbstractBracket{T}, c::AbstractMatrix, a::AbstractMatrix, b::AbstractMatrix
) where {T}
    sz = size(br.space)
    _check_matrix("trilinear_form", "c", c, sz)
    _check_matrix("trilinear_form", "a", a, sz)
    _check_matrix("trilinear_form", "b", b, sz)

    R_mat = bracket(br, a, b)
    S = promote_type(eltype(c), eltype(R_mat))
    acc = zero(S)
    for k in eachindex(c, R_mat)
        acc += c[k] * R_mat[k]
    end
    return acc
end
