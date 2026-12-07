```@meta
CurrentModule = Magnetohydrodynamics
```

# [Field Spaces, Brackets, and the de Rham Complex](@id theory-fields-brackets)

Every spatial discretization in `Magnetohydrodynamics.jl` is built on tensor-product B-spline
spaces from `SimpleSplines.jl`. Two spatial primitives support all three model families:

1. Scalar 2D B-spline Galerkin spaces ([`FieldSpace`](@ref)) paired with a factored
   matrix-free cyclically averaged Poisson bracket ([`CyclicBracket`](@ref)), used by
   [`ReducedMHD`](@ref), [`ToroidalMHDPotential`](@ref), and [`ToroidalMHDClebsch`](@ref).
2. A compatible primal 2D B-spline de Rham complex (`SimpleSplines.DeRhamComplex`), used by
   [`IdealMHD`](@ref) and [`InertialMHD`](@ref).

## 2D B-Spline Galerkin Field Spaces

Let ``\Omega = [x_{\min}, x_{\max}] \times [y_{\min}, y_{\max}]`` be a rectangular domain
partitioned by 1D meshes ``\mathcal{M}_x, \mathcal{M}_y`` (uniform, graded, or arbitrary)
with univariate B-spline bases ``\{B_i^x\}_{i=1}^{N_x}`` of degree ``p_x`` and
``\{B_j^y\}_{j=1}^{N_y}`` of degree ``p_y`` satisfying specified boundary conditions
(`Periodic()`, homogeneous `Dirichlet()`, or `Free()`). A scalar field ``f_h \in V_h`` is
expanded as

```math
f_h(x, y) = \sum_{i=1}^{N_x} \sum_{j=1}^{N_y} \hat{f}_{ij}\, B_i^x(x)\, B_j^y(y),
```

with coefficient matrix ``\hat{f} \in \mathbb{R}^{N_x \times N_y}``.

A [`FieldSpace`](@ref) precomputes and stores:

- the 1D tensor-product Gauss–Legendre quadrature nodes ``\{x_q\}_{q=1}^{Q_x}``,
  ``\{y_r\}_{r=1}^{Q_y}`` and weights ``w_q^x, w_r^y``;
- the sparse 1D basis evaluation matrices ``(X_0)_{i,q} = B_i^x(x_q)``,
  ``(X_1)_{i,q} = (B_i^x)'(x_q)``, ``(Y_0)_{j,r} = B_j^y(y_r)``,
  ``(Y_1)_{j,r} = (B_j^y)'(y_r)`` together with their materialized transposes;
- the unweighted quadrature weight matrix ``W_{qr} = w_q^x w_r^y`` and an optional weighted
  matrix ``W_{qr}^{(w)} = w(x_q, y_r)\, w_q^x w_r^y`` (for example, ``w(R, Z) = 1/R`` for the
  axisymmetric measure ``d\mu = dR\,dZ / R``);
- the factored `KroneckerMass` operator ``\mathbb{M} = M_x \otimes M_y`` (or weighted mass
  operator when a separable weight is used), enabling ``O(p N)`` matrix-vector products and
  fast mass solves;
- an optional background coefficient matrix `lift` representing a non-homogeneous wall or
  equilibrium reference field (used in [`ToroidalMHDPotential`](@ref) and [`ToroidalMHDClebsch`](@ref)
  to store ``m_{\mathrm{bg}}`` and ``\sigma_{\mathrm{bg}}``).

A [`MultiFieldSpace`](@ref) groups named scalar [`FieldSpace`](@ref) objects into
[`dynamical_fields`](@ref) (which carry a time derivative) and [`algebraic_fields`](@ref)
(Lagrange multipliers or elliptic potentials). A [`FieldLayout`](@ref) maps those field names
to contiguous slices of a flat state vector ``u \in \mathbb{R}^n``, and [`field_view`](@ref)
returns zero-allocation reshaped 2D views directly into ``u``.

## The Factored Matrix-Free Cyclic Bracket

In 2D slab and axisymmetric reduced MHD, nonlinear advection and magnetic tension enter
through the canonical Poisson bracket

```math
\{a, b\} = \partial_x a\, \partial_y b - \partial_y a\, \partial_x b.
```

Given any three fields ``a, b, c \in V_h``, define the raw Galerkin trilinear form

```math
T(c, a, b) = \iint_\Omega c\, (\partial_x a\, \partial_y b - \partial_y a\, \partial_x b)\, w(x, y)\, dx\, dy.
```

At the continuous level, integration by parts on a periodic domain (or whenever at least one
argument vanishes on ``\partial\Omega`` and ``w \equiv 1``) shows that ``T`` is invariant
under cyclic permutations of its three arguments. Under finite-element discretization,
however, boundary fluxes or inexact quadrature break this symmetry in the raw form
([`RawBracket`](@ref)). Following Salmon and Talley (1989) and Kraus, Tassi, and Grasso
(2016) (generalizing Arakawa 1966), [`CyclicBracket`](@ref) forms the cyclically averaged
trilinear form:

```math
\bar{T}(c, a, b) = \frac{1}{3}\bigl(T(c, a, b) + T(a, b, c) + T(b, c, a)\bigr).
```

### Proof of Total Antisymmetry

Let ``a, b, c \in V_h`` be arbitrary spline functions on any mesh, of any degree, with any
quadrature rule and any positive or sign-indefinite weight matrix ``W``. Because the raw
integrand satisfies ``\{a, b\} = -\{b, a\}`` pointwise at every quadrature node, we have
``T(c, a, b) = -T(c, b, a)`` identically. Therefore:

1. **Cyclic invariance:**
   ```math
   \bar{T}(a, b, c)
   = \frac{1}{3}\bigl(T(a, b, c) + T(b, c, a) + T(c, a, b)\bigr)
   = \bar{T}(b, c, a) = \bar{T}(c, a, b).
   ```
2. **Transposition antisymmetry:**
   ```math
   \bar{T}(c, b, a)
   = \frac{1}{3}\bigl(T(c, b, a) + T(b, a, c) + T(a, c, b)\bigr)
   = -\frac{1}{3}\bigl(T(c, a, b) + T(b, c, a) + T(a, b, c)\bigr)
   = -\bar{T}(c, a, b).
   ```
3. **Vanishing on repeated arguments:** setting ``c = a`` or ``c = b`` or ``a = b`` yields
   ```math
   \bar{T}(a, a, b) = \bar{T}(a, b, a) = \bar{T}(b, a, a) = 0
   ```
   identically to machine precision, regardless of spline degree, mesh grading, boundary
   conditions, or quadrature order.

This algebraic identity is the sole ingredient needed to guarantee exact semi-discrete
conservation of total energy and quadratic Casimirs across [`ReducedMHD`](@ref),
[`ToroidalMHDPotential`](@ref), and [`ToroidalMHDClebsch`](@ref).

### Sum-Factorized Matrix-Free Evaluation and Analytic JVP

Testing against every basis function ``\Phi_{ij}(x, y) = B_i^x(x) B_j^y(y)`` defines the
weak bracket vector ``R(a, b)_{ij} = \bar{T}(\Phi_{ij}, a, b)``. Evaluating ``a, \partial_x a,
\partial_y a`` and ``b, \partial_x b, \partial_y b`` at all ``Q_x \times Q_y`` quadrature nodes
via 1D sparse contractions:

```math
A_0 = X_0^\top \hat{a}\, Y_0, \qquad
A_x = X_1^\top \hat{a}\, Y_0, \qquad
A_y = X_0^\top \hat{a}\, Y_1,
```

(and analogously ``B_0, B_x, B_y``), each term of ``\bar{T}(\Phi_{ij}, a, b)`` isolates the
derivatives acting on ``\Phi_{ij}``:

```math
\begin{aligned}
G_{00} &= \frac{1}{3} W \odot (A_x \odot B_y - A_y \odot B_x), \\
G_{10} &= \frac{1}{3} W \odot (A_0 \odot B_y - B_0 \odot A_y), \\
G_{01} &= \frac{1}{3} W \odot (B_0 \odot A_x - A_0 \odot B_x),
\end{aligned}
```

where ``\odot`` denotes pointwise multiplication. Contracting back to coefficient space gives

```math
R(a, b) = X_0\, G_{00}\, Y_0^\top + X_1\, G_{10}\, Y_0^\top + X_0\, G_{01}\, Y_1^\top.
```

Because each 1D sparse matrix has at most ``p + 1`` nonzeros per quadrature point,
[`bracket!`](@ref) runs in ``O(p^2 N)`` floating-point operations with zero heap allocations
and never forms a dense or sparse 3-tensor.

Since ``R(a, b)`` is bilinear in ``(a, b)``, its exact Fréchet directional derivative in
direction ``(\delta a, \delta b)`` is

```math
\mathrm{d}R(a, b)[\delta a, \delta b] = R(\delta a, b) + R(a, \delta b),
```

implemented in [`bracket_jvp!`](@ref) by linearizing ``(G_{00}, G_{10}, G_{01})`` directly on
the quadrature grid before a single pair of transpose contractions back to coefficient space.

## Primal 2D B-Spline de Rham Complex

For primitive-variable incompressible MHD ([`IdealMHD`](@ref) and [`InertialMHD`](@ref)),
velocity ``V`` and magnetic field ``B`` are discretized as differential 1-forms while
pressure ``P`` is a 0-form and vorticity/current density ``\mathrm{d}V, \mathrm{d}B`` are
2-forms (Buffa et al. 2011; Kraus and Maj 2017).

Starting from a 0-form tensor-product B-spline space
``V^0_h = S_{p_x}^x \otimes S_{p_y}^y`` (with `Periodic()` or homogeneous `Dirichlet()`
boundary conditions on both axes), the compatible primal 2D curl complex
`SimpleSplines.DeRhamComplex(V0; form = :curl)` defines

```math
V^0_h \xrightarrow{\;\nabla\;} V^1_h \xrightarrow{\;\mathrm{rot}\;} V^2_h,
```

with spaces

```math
\begin{aligned}
V^0_h &= S_{p_x}^x \otimes S_{p_y}^y, \\
V^1_h &= V^{1,x}_h \times V^{1,y}_h
       = \bigl(S_{p_x - 1}^x \otimes S_{p_y}^y\bigr) \times \bigl(S_{p_x}^x \otimes S_{p_y - 1}^y\bigr), \\
V^2_h &= S_{p_x - 1}^x \otimes S_{p_y - 1}^y,
\end{aligned}
```

where ``S_{p - 1}`` is the Curry–Schoenberg derivative spline space of degree ``p - 1``.

Let ``D_x`` and ``D_y`` denote the sparse 1D incidence (differentiation) matrices mapping
coefficients in ``S_p`` to ``S_{p - 1}``. The discrete exterior derivatives act purely on
degrees of freedom without quadrature approximation:

- **Discrete gradient** ``G : V^0_h \to V^1_h``:
  ```math
  (G P)^x = D_x P, \qquad (G P)^y = P D_y^\top.
  ```
- **Discrete scalar curl** ``C : V^1_h \to V^2_h``:
  ```math
  C (V^x, V^y) = D_x V^y - V^x D_y^\top.
  ```

Because matrix multiplication is associative,

```math
C (G P) = D_x (P D_y^\top) - (D_x P) D_y^\top = 0
```

holds **identically at the algebraic level** (exact sequence property
``\operatorname{im}(G) \subseteq \ker(C)``). Transposing gives ``G^\top C^\top = 0``, which
guarantees that the weak divergence operator ``G^\top \mathbb{M}_1`` annihilates every
discrete weak curl ``C^\top f_2``:

```math
G^\top (C^\top f_2) = (C G)^\top f_2 = 0.
```

Consequently, in both [`IdealMHD`](@ref) and [`InertialMHD`](@ref), weak
``\nabla \cdot B = 0`` (or ``\nabla \cdot \bar{B} = 0``) is preserved identically by the
induction equation without divergence cleaning, and checker-boarding of pressure ``P`` is
absent.
