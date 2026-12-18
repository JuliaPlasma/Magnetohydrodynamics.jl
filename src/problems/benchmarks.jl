# Benchmark initial conditions and exact L2 spline projection for 2D Reduced MHD.

function _validate_bench_real(fn::String, name::String, val, ::Type{T};
        positive::Bool = false, nonnegative::Bool = false) where {T <: AbstractFloat}
    if !(val isa Real) || val isa Bool || !isfinite(val)
        throw(ArgumentError(
            "$fn: $name must be a finite Real (not Bool), got $(repr(val))"))
    end
    if positive && !(val > 0)
        throw(ArgumentError(
            "$fn: $name must be a finite positive Real, got $(repr(val))"))
    end
    if nonnegative && !(val >= 0)
        throw(ArgumentError(
            "$fn: $name must be a finite non-negative Real, got $(repr(val))"))
    end
    v = convert(T, val)
    isfinite(v) || throw(ArgumentError(
        "$fn: $name overflows $T for value $(repr(val))"))
    if positive && !(v > zero(T))
        throw(ArgumentError(
            "$fn: $name underflows to zero in $T for value $(repr(val))"))
    end
    return v
end

function _validate_bench_de(fn::String, de, ::Type{T}) where {T <: AbstractFloat}
    de_T = _validate_bench_real(fn, "de", de, T; nonnegative = true)
    if de > 0 && iszero(de_T)
        throw(ArgumentError(
            "$fn: positive de underflows to zero in $T for value $(repr(de))"))
    end
    de_T = iszero(de_T) ? zero(T) : de_T
    de2 = de_T * de_T
    isfinite(de2) || throw(ArgumentError(
        "$fn: de^2 overflows $T for de = $(repr(de))"))
    if de > 0 && iszero(de2)
        throw(ArgumentError(
            "$fn: positive de^2 underflows to zero in $T for value $(repr(de))"))
    end
    return de_T
end

function _validate_nfourier(fn::String, nfourier)
    nfourier === nothing && return nothing
    if !(nfourier isa Integer) || nfourier isa Bool || nfourier < 0 ||
       nfourier > typemax(Int)
        throw(ArgumentError(
            "$fn: nfourier must be nothing or a non-negative Integer (not Bool), got $(repr(nfourier))"))
    end
    return Int(nfourier)
end

function _sample_callable_2d!(
        F::Matrix{T}, xs::AbstractVector{T}, ys::AbstractVector{T}, f::FF
) where {T, FF}
    for j in axes(F, 2), i in axes(F, 1)

        val = f(xs[i], ys[j])
        if !(val isa Real) || val isa Bool || !isfinite(val)
            throw(ArgumentError(
                "project_l2: callable returned non-finite or non-Real value $(repr(val))"))
        end
        v = convert(T, val)
        isfinite(v) || throw(ArgumentError(
            "project_l2: callable value $(repr(val)) overflows $T"))
        @inbounds F[i, j] = v
    end
    return F
end

@doc raw"""
    project_l2(space::FieldSpace{T}, f) -> Matrix{T}

Compute the exact ``L^2``-projected spline coefficient matrix of `f` onto `space`, solving
``\mathbb{M} \hat{f} = \iint_\Omega f(x, y)\,\Phi(x, y)\,dx\,dy`` with the quadrature and
Kronecker mass operator of `space`.

`f` may be a two-argument callable `f(x, y)`, a tuple-argument callable `f((x, y))`, or a
1-based real-valued `AbstractMatrix` already sampled on the quadrature grid
`size(space.W_unweighted)`.
"""
function project_l2(space::FieldSpace{T}, f) where {T}
    qx, qy = SimpleSplines.quadratures(space.quadrature)
    xs = SimpleSplines.quadrature_nodes(qx)
    ys = SimpleSplines.quadrature_nodes(qy)
    qsz = (length(xs), length(ys))

    F = if f isa AbstractMatrix
        Base.has_offset_axes(f) && throw(ArgumentError(
            "project_l2: sample matrix must use 1-based indexing"))
        (eltype(f) <: Real && eltype(f) !== Bool) || throw(ArgumentError(
            "project_l2: sample matrix must have Real eltype (not Bool), got $(eltype(f))"))
        size(f) == qsz || throw(DimensionMismatch(
            "project_l2: sample matrix has size $(size(f)), expected $qsz"))
        M = Matrix{T}(undef, qsz)
        for j in axes(M, 2), i in axes(M, 1)

            val = @inbounds f[i, j]
            isfinite(val) || throw(ArgumentError(
                "project_l2: sample matrix contains non-finite entry"))
            v = convert(T, val)
            isfinite(v) || throw(ArgumentError(
                "project_l2: sample matrix entry overflows $T"))
            @inbounds M[i, j] = v
        end
        M
    else
        x0 = first(xs)
        y0 = first(ys)
        fn = if applicable(f, x0, y0)
            f
        elseif applicable(f, (x0, y0))
            (x, y) -> f((x, y))
        else
            throw(ArgumentError(
                "project_l2: f must be an AbstractMatrix or callable f(x, y) / f((x, y)), " *
                "got $(typeof(f))"))
        end
        M = Matrix{T}(undef, qsz)
        _sample_callable_2d!(M, xs, ys, fn)
    end

    return Matrix{T}(SimpleSplines.l2_projection(space.quadrature, F))
end

function _project_ic_from_space(
        space::FieldSpace{T},
        phi_fn,
        psi_fn,
        de_T::T,
        formulation::Symbol
) where {T}
    phi_hat = project_l2(space, phi_fn)
    psi_hat = project_l2(space, psi_fn)

    b = SimpleSplines.basis(space)
    elliptic_quad = SimpleSplines.TensorProductQuadrature(b)
    qx, qy = SimpleSplines.quadratures(elliptic_quad)
    M1 = SparseArrays.SparseMatrixCSC{T, Int}(SimpleSplines.mass_matrix(qx))
    K1 = SparseArrays.SparseMatrixCSC{T, Int}(SimpleSplines.stiffness_matrix(qx))
    M2T = SparseArrays.SparseMatrixCSC{T, Int}(transpose(SimpleSplines.mass_matrix(qy)))
    K2T = SparseArrays.SparseMatrixCSC{T, Int}(transpose(SimpleSplines.stiffness_matrix(qy)))
    mass_op = SimpleSplines.mass_operator(elliptic_quad)

    ix = SimpleSplines.basis_integrals(qx)
    iy = SimpleSplines.basis_integrals(qy)
    iota = Matrix{T}(ix * transpose(iy))
    area = sum(iota)
    periodic = _is_periodic_space(space)

    if periodic
        phi_mean = convert(T, LinearAlgebra.dot(iota, phi_hat)) / area
        phi_hat .-= phi_mean
    end

    nx, ny = size(space)
    tmp = Matrix{T}(undef, nx, ny)
    rhs = Matrix{T}(undef, nx, ny)

    # Consistent discrete vorticity omega = M^{-1} K phi and current j = M^{-1} K psi.
    _apply_stiffness!(rhs, tmp, M1, K1, M2T, K2T, phi_hat)
    omega_hat = Matrix{T}(mass_op \ rhs)

    psi_work = if periodic
        psi_mean = convert(T, LinearAlgebra.dot(iota, psi_hat)) / area
        psi_hat .- psi_mean
    else
        psi_hat
    end
    _apply_stiffness!(rhs, tmp, M1, K1, M2T, K2T, psi_work)
    j_hat = Matrix{T}(mass_op \ rhs)

    if formulation === :reduced
        psi_bar_hat = iszero(de_T) ? psi_hat : psi_hat .+ (de_T * de_T) .* j_hat
        u = Vector{T}(undef, 2 * length(space))
        mfs = MultiFieldSpace((; omega = space, psi_bar = space))
        lay = FieldLayout(mfs)
        copyto!(field_view(u, lay, :omega), omega_hat)
        copyto!(field_view(u, lay, :psi_bar), psi_bar_hat)
        return u
    else
        gauge = periodic
        mfs = MultiFieldSpace((; omega = space, psi = space), (; phi = space, j = space))
        lay = FieldLayout(mfs)
        n_fields = length(lay)
        u = Vector{T}(undef, n_fields + (gauge ? 1 : 0))
        uf = view(u, 1:n_fields)
        copyto!(field_view(uf, lay, :omega), omega_hat)
        copyto!(field_view(uf, lay, :psi), psi_hat)
        copyto!(field_view(uf, lay, :phi), phi_hat)
        copyto!(field_view(uf, lay, :j), j_hat)
        if gauge
            @inbounds u[end] = convert(T, LinearAlgebra.dot(iota, omega_hat)) / area
        end
        return u
    end
end

@doc raw"""
    project_initial_condition(space::FieldSpace{T}, phi_fn, psi_fn;
                              de = zero(T), formulation = :reduced) -> Vector{T}
    project_initial_condition(model::ReducedMHD{T}, phi_fn, psi_fn) -> Vector{T}

Build a flat Reduced MHD initial state vector by ``L^2``-projecting streamfunction `phi_fn`
and magnetic flux `psi_fn` onto `space` (or `model`'s scalar [`FieldSpace`](@ref)), removing
the constant mode of ``\phi`` on periodic spaces, and computing consistent discrete vorticity
``\omega = \mathbb{M}^{-1}\mathbb{K}\phi``, current ``j = \mathbb{M}^{-1}\mathbb{K}\psi``,
and canonical flux ``\bar{\psi} = \psi + d_e^2 j``.

When passed a [`ReducedMHD`](@ref) instance, `de` and `formulation` are taken from `model`
and [`project_constraints!`](@ref) is applied so the returned state lies strictly on the
discrete elliptic constraint manifold.
"""
function project_initial_condition(
        space::FieldSpace{T},
        phi_fn,
        psi_fn;
        de = zero(T),
        formulation::Symbol = :reduced
) where {T}
    de_T = _validate_bench_de("project_initial_condition", de, T)
    if formulation !== :reduced && formulation !== :coupled
        throw(ArgumentError(
            "project_initial_condition: unknown formulation $(repr(formulation)), expected :reduced or :coupled"))
    end
    return _project_ic_from_space(space, phi_fn, psi_fn, de_T, formulation)
end

function project_initial_condition(
        model::ReducedMHD{T}, phi_fn, psi_fn
) where {T}
    space = _scalar_space(model)
    phi_hat = project_l2(space, phi_fn)
    psi_hat = project_l2(space, psi_fn)

    if model.periodic
        phi_mean = convert(T, LinearAlgebra.dot(model.iota, phi_hat)) / model.area
        phi_hat .-= phi_mean
    end

    w = model.work
    _apply_stiffness!(w.rhs, w.tmp, model.M1, model.K1, model.M2T, model.K2T, phi_hat)
    omega_hat = Matrix{T}(undef, size(space))
    PoissonSolvers.solve!(omega_hat, model.mass_solver, w.rhs)

    if model.periodic
        psi_mean = convert(T, LinearAlgebra.dot(model.iota, psi_hat)) / model.area
        @. w.psi = psi_hat - psi_mean
        _apply_stiffness!(w.rhs, w.tmp, model.M1, model.K1, model.M2T, model.K2T, w.psi)
    else
        _apply_stiffness!(w.rhs, w.tmp, model.M1, model.K1, model.M2T, model.K2T, psi_hat)
    end
    j_hat = Matrix{T}(undef, size(space))
    PoissonSolvers.solve!(j_hat, model.mass_solver, w.rhs)

    u = Vector{T}(undef, state_length(model))
    lay = model.layout
    if model.formulation === :reduced
        psi_bar_hat = iszero(model.de) ? psi_hat :
                      psi_hat .+ (model.de * model.de) .* j_hat
        copyto!(field_view(u, lay, :omega), omega_hat)
        copyto!(field_view(u, lay, :psi_bar), psi_bar_hat)
    else
        uf = view(u, 1:length(lay))
        copyto!(field_view(uf, lay, :omega), omega_hat)
        copyto!(field_view(uf, lay, :psi), psi_hat)
        copyto!(field_view(uf, lay, :phi), phi_hat)
        copyto!(field_view(uf, lay, :j), j_hat)
        if model.gauge
            @inbounds u[end] = zero(T)
        end
        project_constraints!(u, model)
    end
    return u
end

# ---------------------------------------------------------------------------
# Pure-Julia helpers for Fourier cosine series and Bessel J0 / J1
# ---------------------------------------------------------------------------

function _gl8_nodes_weights()
    beta = [k / sqrt(4.0 * k^2 - 1.0) for k in 1:7]
    F = LinearAlgebra.eigen(LinearAlgebra.SymTridiagonal(zeros(Float64, 8), beta))
    return F.values, 2.0 .* (F.vectors[1, :] .^ 2)
end

const _GL8_NODES, _GL8_WEIGHTS = _gl8_nodes_weights()

function _sech2_fourier_cosine_coeffs(psi0::Float64, nfourier::Int)
    nsub = max(32, 2 * nfourier + 16)
    h = Float64(π) / nsub
    half_h = 0.5 * h
    scale = 2.0 / Float64(π)
    coeffs = zeros(Float64, nfourier + 1)
    for s in 1:nsub
        xc = (s - 0.5) * h
        for q in 1:8
            x = xc + half_h * _GL8_NODES[q]
            cx = cosh(x)
            w = half_h * _GL8_WEIGHTS[q] * (psi0 / (cx * cx)) * scale
            @inbounds for k in 0:nfourier
                coeffs[k + 1] += w * cos(k * x)
            end
        end
    end
    return coeffs
end

struct _CosineSeries{T <: AbstractFloat}
    a0_half::T
    ak::Vector{T}
end

function (cs::_CosineSeries{T})(x::T, ::T) where {T}
    s = cs.a0_half
    ak = cs.ak
    @inbounds for k in eachindex(ak)
        s += ak[k] * cos(convert(T, k) * x)
    end
    return s
end

function _bessel_j0(z::Float64)
    z2 = -0.25 * z * z
    term = 1.0
    s = 1.0
    for m in 1:64
        term *= z2 / (m * m)
        s += term
        abs(term) <= eps(Float64) * abs(s) && break
    end
    return s
end

# Computes J1(z) / z smoothly for all z >= 0 (limit 1/2 at z = 0).
function _bessel_j1_over_z(z::Float64)
    z2 = -0.25 * z * z
    term = 0.5
    s = 0.5
    for m in 1:64
        term *= z2 / (m * (m + 1))
        s += term
        abs(term) <= eps(Float64) * abs(s) && break
    end
    return s
end

const _LAMB_LAMBDA_R = 3.83170597020751231561
const _LAMB_J0_LAMBDA_R = _bessel_j0(_LAMB_LAMBDA_R)

# ---------------------------------------------------------------------------
# Seven named benchmark initial-condition constructors
# ---------------------------------------------------------------------------

@doc raw"""
    orszag_tang(space::FieldSpace{T}; de = zero(T), formulation = :reduced) -> Vector{T}
    orszag_tang(model::ReducedMHD{T}) -> Vector{T}

Construct the ``L^2``-projected Orszag–Tang vortex initial state on `space` or `model`
(canonical periodic domain ``[0, 2\pi]^2``):

```math
\phi(x, y) = 2\cos(x) - 2\sin(y), \qquad \psi(x, y) = 2\cos(x) - \cos(2y).
```
"""
function orszag_tang(
        space::FieldSpace{T}; de = zero(T), formulation::Symbol = :reduced
) where {T}
    phi_fn(x, y) = convert(T, 2) * cos(x) - convert(T, 2) * sin(y)
    psi_fn(x, y) = convert(T, 2) * cos(x) - cos(convert(T, 2) * y)
    return project_initial_condition(space, phi_fn, psi_fn;
        de = de, formulation = formulation)
end

function orszag_tang(model::ReducedMHD{T}) where {T}
    phi_fn(x, y) = convert(T, 2) * cos(x) - convert(T, 2) * sin(y)
    psi_fn(x, y) = convert(T, 2) * cos(x) - cos(convert(T, 2) * y)
    return project_initial_condition(model, phi_fn, psi_fn)
end

@doc raw"""
    alfven_wave(space::FieldSpace{T}; phi0 = one(T), psi0 = one(T),
                kx = convert(T, π), de = zero(T), formulation = :reduced) -> Vector{T}
    alfven_wave(model::ReducedMHD{T}; phi0 = one(T), psi0 = one(T),
                kx = convert(T, π)) -> Vector{T}

Construct the ``L^2``-projected travelling Alfvén wave initial state on `space` or `model`
(canonical periodic domain ``[0, 2]^2``):

```math
\phi(x, y) = \phi_0 \cos(k_x x), \qquad \psi(x, y) = \psi_0 \cos(k_x x).
```
"""
function alfven_wave(
        space::FieldSpace{T};
        phi0 = one(T),
        psi0 = one(T),
        kx = convert(T, π),
        de = zero(T),
        formulation::Symbol = :reduced
) where {T}
    phi0_T = _validate_bench_real("alfven_wave", "phi0", phi0, T)
    psi0_T = _validate_bench_real("alfven_wave", "psi0", psi0, T)
    kx_T = _validate_bench_real("alfven_wave", "kx", kx, T)
    phi_fn(x, y) = phi0_T * cos(kx_T * x)
    psi_fn(x, y) = psi0_T * cos(kx_T * x)
    return project_initial_condition(space, phi_fn, psi_fn;
        de = de, formulation = formulation)
end

function alfven_wave(
        model::ReducedMHD{T};
        phi0 = one(T),
        psi0 = one(T),
        kx = convert(T, π)
) where {T}
    phi0_T = _validate_bench_real("alfven_wave", "phi0", phi0, T)
    psi0_T = _validate_bench_real("alfven_wave", "psi0", psi0, T)
    kx_T = _validate_bench_real("alfven_wave", "kx", kx, T)
    phi_fn(x, y) = phi0_T * cos(kx_T * x)
    psi_fn(x, y) = psi0_T * cos(kx_T * x)
    return project_initial_condition(model, phi_fn, psi_fn)
end

@doc raw"""
    island_coalescence(space::FieldSpace{T}; u0 = convert(T, 1e-3),
                       A0 = convert(T, 0.05), de = zero(T),
                       formulation = :reduced) -> Vector{T}
    island_coalescence(model::ReducedMHD{T}; u0 = convert(T, 1e-3),
                       A0 = convert(T, 0.05)) -> Vector{T}

Construct the ``L^2``-projected island coalescence initial state on `space` or `model`
(canonical periodic domain ``[-0.5, 0.5]^2``):

```math
\phi(x, y) = u_0 \sin(2\pi x)\sin(2\pi y), \qquad
\psi(x, y) = A_0 \bigl(\cos(4\pi x) - \cos(4\pi y)\bigr).
```
"""
function island_coalescence(
        space::FieldSpace{T};
        u0 = convert(T, 1e-3),
        A0 = convert(T, 0.05),
        de = zero(T),
        formulation::Symbol = :reduced
) where {T}
    u0_T = _validate_bench_real("island_coalescence", "u0", u0, T)
    A0_T = _validate_bench_real("island_coalescence", "A0", A0, T)
    phi_fn(x, y) = u0_T * sinpi(convert(T, 2) * x) * sinpi(convert(T, 2) * y)
    psi_fn(x, y) = A0_T * (cospi(convert(T, 4) * x) - cospi(convert(T, 4) * y))
    return project_initial_condition(space, phi_fn, psi_fn;
        de = de, formulation = formulation)
end

function island_coalescence(
        model::ReducedMHD{T};
        u0 = convert(T, 1e-3),
        A0 = convert(T, 0.05)
) where {T}
    u0_T = _validate_bench_real("island_coalescence", "u0", u0, T)
    A0_T = _validate_bench_real("island_coalescence", "A0", A0, T)
    phi_fn(x, y) = u0_T * sinpi(convert(T, 2) * x) * sinpi(convert(T, 2) * y)
    psi_fn(x, y) = A0_T * (cospi(convert(T, 4) * x) - cospi(convert(T, 4) * y))
    return project_initial_condition(model, phi_fn, psi_fn)
end

function _current_sheet_fns(
        fn::String, ::Type{T}, psi0, phi0, nfourier
) where {T <: AbstractFloat}
    psi0_T = _validate_bench_real(fn, "psi0", psi0, T)
    phi0_T = _validate_bench_real(fn, "phi0", phi0, T)
    nf = _validate_nfourier(fn, nfourier)
    # cos(x + y) - cos(x - y) == -2 * sin(x) * sin(y), avoiding cancellation near x = 0 or y = 0.
    phi_fn(x, y) = -convert(T, 2) * phi0_T * sin(x) * sin(y)
    if nf === nothing
        psi_fn = (x, y) -> begin
            cx = cosh(x)
            psi0_T / (cx * cx)
        end
        return phi_fn, psi_fn
    else
        coeffs = _sech2_fourier_cosine_coeffs(Float64(psi0_T), nf)
        a0_half = convert(T, 0.5 * coeffs[1])
        ak = Vector{T}(undef, nf)
        @inbounds for k in 1:nf
            ak[k] = convert(T, coeffs[k + 1])
        end
        return phi_fn, _CosineSeries{T}(a0_half, ak)
    end
end

@doc raw"""
    current_sheet(space::FieldSpace{T}; psi0 = convert(T, 1.29),
                  phi0 = convert(T, 1e-3), nfourier = 22,
                  de = zero(T), formulation = :reduced) -> Vector{T}
    current_sheet(model::ReducedMHD{T}; psi0 = convert(T, 1.29),
                  phi0 = convert(T, 1e-3), nfourier = 22) -> Vector{T}

Construct the ``L^2``-projected Harris current sheet initial state on `space` or `model`
(canonical periodic domain ``[-\pi, \pi]^2``):

```math
\phi(x, y) = \phi_0\bigl(\cos(x + y) - \cos(x - y)\bigr), \qquad
\psi(x, y) = \mathcal{F}_{N}\!\left(\frac{\psi_0}{\cosh^2(x)}\right),
```

where ``\mathcal{F}_N`` is the `nfourier`-mode Fourier cosine expansion on ``[-\pi, \pi]``
(default `nfourier = 22`, or un-truncated when `nfourier = nothing`).
"""
function current_sheet(
        space::FieldSpace{T};
        psi0 = convert(T, 1.29),
        phi0 = convert(T, 1e-3),
        nfourier = 22,
        de = zero(T),
        formulation::Symbol = :reduced
) where {T}
    phi_fn, psi_fn = _current_sheet_fns("current_sheet", T, psi0, phi0, nfourier)
    return project_initial_condition(space, phi_fn, psi_fn;
        de = de, formulation = formulation)
end

function current_sheet(
        model::ReducedMHD{T};
        psi0 = convert(T, 1.29),
        phi0 = convert(T, 1e-3),
        nfourier = 22
) where {T}
    phi_fn, psi_fn = _current_sheet_fns("current_sheet", T, psi0, phi0, nfourier)
    return project_initial_condition(model, phi_fn, psi_fn)
end

@doc raw"""
    collisionless_reconnection(space::FieldSpace{T}; de = convert(T, 0.2),
                               psi0 = convert(T, 1.29), phi0 = convert(T, 1e-3),
                               nfourier = 22, formulation = :reduced) -> Vector{T}
    collisionless_reconnection(model::ReducedMHD{T}; psi0 = convert(T, 1.29),
                               phi0 = convert(T, 1e-3), nfourier = 22) -> Vector{T}

Construct the ``L^2``-projected collisionless magnetic reconnection initial state on `space`
or `model` (canonical periodic domain ``[-\pi, \pi]^2``, default electron skin depth
``d_e = 0.2``). Uses the same ``(\phi, \psi)`` profile as [`current_sheet`](@ref) and forms
``\bar{\psi} = \psi + d_e^2 j``.
"""
function collisionless_reconnection(
        space::FieldSpace{T};
        de = convert(T, 0.2),
        psi0 = convert(T, 1.29),
        phi0 = convert(T, 1e-3),
        nfourier = 22,
        formulation::Symbol = :reduced
) where {T}
    phi_fn, psi_fn = _current_sheet_fns(
        "collisionless_reconnection", T, psi0, phi0, nfourier)
    return project_initial_condition(space, phi_fn, psi_fn;
        de = de, formulation = formulation)
end

function collisionless_reconnection(
        model::ReducedMHD{T};
        psi0 = convert(T, 1.29),
        phi0 = convert(T, 1e-3),
        nfourier = 22
) where {T}
    phi_fn, psi_fn = _current_sheet_fns(
        "collisionless_reconnection", T, psi0, phi0, nfourier)
    return project_initial_condition(model, phi_fn, psi_fn)
end

function _lamb_dipole_fns(
        ::Type{T}, R, U, x0, y0
) where {T <: AbstractFloat}
    R_T = _validate_bench_real("lamb_dipole", "R", R, T; positive = true)
    U_T = _validate_bench_real("lamb_dipole", "U", U, T)
    x0_T = _validate_bench_real("lamb_dipole", "x0", x0, T)
    y0_T = _validate_bench_real("lamb_dipole", "y0", y0, T)
    R64 = Float64(R_T)
    U64 = Float64(U_T)
    x0_64 = Float64(x0_T)
    y0_64 = Float64(y0_T)
    lam = _LAMB_LAMBDA_R / R64
    omega_pref = 2.0 * lam * lam * U64 / _LAMB_J0_LAMBDA_R
    omega_fn = (x, y) -> begin
        dx = Float64(x) - x0_64
        dy = Float64(y) - y0_64
        r = hypot(dx, dy)
        if r < R64
            # 2 * lam * U * J1(lam * r) / J0(lambdaR) * (dx / r) = omega_pref * dx * (J1(lam*r)/(lam*r))
            return convert(T, omega_pref * dx * _bessel_j1_over_z(lam * r))
        else
            return zero(T)
        end
    end
    # C^1 lab-frame streamfunction in R^2 satisfying -Delta phi = omega_0:
    # r < R:  (2*U / (lam * J0(lambdaR)) * J1(lam*r) - U*r) * cos(theta)
    # r >= R: -(U * R^2 / r) * cos(theta)
    phi_in_pref = 2.0 * U64 / _LAMB_J0_LAMBDA_R
    phi_out_pref = -U64 * R64 * R64
    phi_lab_fn = (x, y) -> begin
        dx = Float64(x) - x0_64
        dy = Float64(y) - y0_64
        r = hypot(dx, dy)
        if r < R64
            return convert(T, (phi_in_pref * _bessel_j1_over_z(lam * r) - U64) * dx)
        else
            return convert(T, phi_out_pref * (dx / r) / r)
        end
    end
    return omega_fn, phi_lab_fn
end

@doc raw"""
    lamb_dipole(space::FieldSpace{T}; R = convert(T, 0.1), U = one(T),
                x0 = zero(T), y0 = zero(T), de = zero(T),
                formulation = :reduced) -> Vector{T}
    lamb_dipole(model::ReducedMHD{T}; R = convert(T, 0.1), U = one(T),
                x0 = zero(T), y0 = zero(T)) -> Vector{T}

Construct the ``L^2``-projected Lamb–Chaplygin dipole initial state on `space` or `model`
(canonical periodic domain ``[-1, 1]^2``): ``\psi = 0`` and vorticity

```math
\omega(x, y) = \begin{cases}
\dfrac{2\lambda U}{J_0(\lambda R)} J_1(\lambda r) \cos\theta, & r < R, \\
0, & r \ge R,
\end{cases}
```

where ``r = \sqrt{(x - x_0)^2 + (y - y_0)^2}``, ``\cos\theta = (x - x_0)/r``, and
``\lambda R \approx 3.83170597020751231561`` is the first positive zero of ``J_1``.
For `:coupled` states, ``\phi`` is obtained by solving ``-\Delta\phi = \omega`` on elliptic
spaces, those whose basis `PoissonSolvers.issolvable` accepts (or by ``L^2``-projecting the
``C^1`` lab-frame streamfunction on non-elliptic `FieldSpace` instances such as `Free ⊗ Free`
or `Periodic ⊗ Free` bases).

The `de` keyword is validated and has no effect: with ``\psi = 0``,
``\bar\psi = \psi - d_e^2 \Delta\psi = 0`` for every ``d_e``. It keeps the signature that the
other `FieldSpace` benchmarks share.
"""
function lamb_dipole(
        space::FieldSpace{T};
        R = convert(T, 0.1),
        U = one(T),
        x0 = zero(T),
        y0 = zero(T),
        de = zero(T),
        formulation::Symbol = :reduced
) where {T}
    _validate_bench_de("lamb_dipole", de, T)
    if formulation !== :reduced && formulation !== :coupled
        throw(ArgumentError(
            "lamb_dipole: unknown formulation $(repr(formulation)), expected :reduced or :coupled"))
    end
    omega_fn, phi_lab_fn = _lamb_dipole_fns(T, R, U, x0, y0)
    omega_hat = project_l2(space, omega_fn)

    if formulation === :reduced
        u = zeros(T, 2 * length(space))
        mfs = MultiFieldSpace((; omega = space, psi_bar = space))
        lay = FieldLayout(mfs)
        copyto!(field_view(u, lay, :omega), omega_hat)
        return u
    else
        b = SimpleSplines.basis(space)
        elliptic_quad = SimpleSplines.TensorProductQuadrature(b)
        qx, qy = SimpleSplines.quadratures(elliptic_quad)
        M1 = SparseArrays.SparseMatrixCSC{T, Int}(SimpleSplines.mass_matrix(qx))
        M2T = SparseArrays.SparseMatrixCSC{T, Int}(transpose(SimpleSplines.mass_matrix(qy)))
        ix = SimpleSplines.basis_integrals(qx)
        iy = SimpleSplines.basis_integrals(qy)
        iota = Matrix{T}(ix * transpose(iy))
        area = sum(iota)
        periodic = _is_periodic_space(space)

        phi_hat = if PoissonSolvers.issolvable(b)
            ps = PoissonSolvers.PoissonSolverSpline(b)
            nx, ny = size(space)
            tmp = Matrix{T}(undef, nx, ny)
            rhs = Matrix{T}(undef, nx, ny)
            _apply_mass!(rhs, tmp, M1, M2T, omega_hat)
            out = Matrix{T}(undef, nx, ny)
            PoissonSolvers.solve!(out, ps, rhs)
            out
        else
            project_l2(space, phi_lab_fn)
        end

        mfs = MultiFieldSpace((; omega = space, psi = space), (; phi = space, j = space))
        lay = FieldLayout(mfs)
        n_fields = length(lay)
        u = zeros(T, n_fields + (periodic ? 1 : 0))
        uf = view(u, 1:n_fields)
        copyto!(field_view(uf, lay, :omega), omega_hat)
        copyto!(field_view(uf, lay, :phi), phi_hat)
        if periodic
            @inbounds u[end] = convert(T, LinearAlgebra.dot(iota, omega_hat)) / area
        end
        return u
    end
end

function lamb_dipole(
        model::ReducedMHD{T};
        R = convert(T, 0.1),
        U = one(T),
        x0 = zero(T),
        y0 = zero(T)
) where {T}
    omega_fn, _ = _lamb_dipole_fns(T, R, U, x0, y0)
    space = _scalar_space(model)
    omega_hat = project_l2(space, omega_fn)

    u = zeros(T, state_length(model))::Vector{T}
    lay = model.layout
    if model.formulation === :reduced
        copyto!(field_view(u, lay, :omega), omega_hat)
    else
        uf = view(u, 1:length(lay))
        copyto!(field_view(uf, lay, :omega), omega_hat)
        project_constraints!(u, model)
    end
    return u
end

function _loop_advection_fns(
        ::Type{T}, A0, R0, u0, theta, x0, y0
) where {T <: AbstractFloat}
    A0_T = _validate_bench_real("loop_advection", "A0", A0, T)
    R0_T = _validate_bench_real("loop_advection", "R0", R0, T; positive = true)
    u0_T = _validate_bench_real("loop_advection", "u0", u0, T)
    theta_T = _validate_bench_real("loop_advection", "theta", theta, T)
    x0_T = _validate_bench_real("loop_advection", "x0", x0, T)
    y0_T = _validate_bench_real("loop_advection", "y0", y0, T)
    vx = u0_T * cos(theta_T)
    vy = u0_T * sin(theta_T)
    phi_fn = (x, y) -> vy * x - vx * y
    psi_fn = (x, y) -> begin
        r = hypot(x - x0_T, y - y0_T)
        r < R0_T ? A0_T * (R0_T - r) : zero(T)
    end
    return phi_fn, psi_fn
end

@doc raw"""
    loop_advection(space::FieldSpace{T}; A0 = convert(T, 1e-3), R0 = convert(T, 0.3),
                   u0 = sqrt(convert(T, 5)), theta = atan(convert(T, 0.5)),
                   x0 = zero(T), y0 = zero(T), de = zero(T),
                   formulation = :reduced) -> Vector{T}
    loop_advection(model::ReducedMHD{T}; A0 = convert(T, 1e-3), R0 = convert(T, 0.3),
                   u0 = sqrt(convert(T, 5)), theta = atan(convert(T, 0.5)),
                   x0 = zero(T), y0 = zero(T)) -> Vector{T}

Construct the ``L^2``-projected magnetic loop advection initial state on `space` or `model`
(canonical periodic domain ``[-1, 1] \times [-0.5, 0.5]``):

```math
\phi(x, y) = v_y x - v_x y, \qquad
\psi(x, y) = \begin{cases} A_0(R_0 - r), & r < R_0, \\ 0, & r \ge R_0, \end{cases}
```

where ``v_x = u_0 \cos\theta``, ``v_y = u_0 \sin\theta``, and
``r = \sqrt{(x - x_0)^2 + (y - y_0)^2}``, giving interior advection velocity
``(-\partial_y \phi, +\partial_x \phi) = (v_x, v_y)``. On periodic spaces, the linear
streamfunction is ``L^2``-projected directly onto the periodic spline space without a
separate linear background lift.
"""
function loop_advection(
        space::FieldSpace{T};
        A0 = convert(T, 1e-3),
        R0 = convert(T, 0.3),
        u0 = sqrt(convert(T, 5)),
        theta = atan(convert(T, 0.5)),
        x0 = zero(T),
        y0 = zero(T),
        de = zero(T),
        formulation::Symbol = :reduced
) where {T}
    phi_fn, psi_fn = _loop_advection_fns(T, A0, R0, u0, theta, x0, y0)
    return project_initial_condition(space, phi_fn, psi_fn;
        de = de, formulation = formulation)
end

function loop_advection(
        model::ReducedMHD{T};
        A0 = convert(T, 1e-3),
        R0 = convert(T, 0.3),
        u0 = sqrt(convert(T, 5)),
        theta = atan(convert(T, 0.5)),
        x0 = zero(T),
        y0 = zero(T)
) where {T}
    phi_fn, psi_fn = _loop_advection_fns(T, A0, R0, u0, theta, x0, y0)
    return project_initial_condition(model, phi_fn, psi_fn)
end
