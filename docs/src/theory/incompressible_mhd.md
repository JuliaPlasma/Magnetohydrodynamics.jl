```@meta
CurrentModule = Magnetohydrodynamics
```

# [Ideal and Inertial Incompressible MHD](@id theory-incompressible-mhd)

[`IdealMHD`](@ref) and [`InertialMHD`](@ref) discretize two-dimensional Ideal and Inertial
incompressible magnetohydrodynamics in primitive differential-form variables on a compatible
2D B-spline de Rham complex, following the differential-form formal-Lagrangian formulation
of Kraus and Maj (2017) and Kraus (2018) (with the extended inertial MHD model of Lingam,
Morrison, and Miloshevich 2015).

## Primitive Differential-Form Formulation

In two spatial dimensions with constant density ``\rho = 1`` and Alfvén-normalized magnetic
field, the ideal incompressible MHD equations for velocity ``V = (V^x, V^y)``, magnetic field
``B = (B^x, B^y)``, and total effective pressure ``P = p + \frac{1}{2}|V|^2`` can be written
using the bilinear operators of Gawlik et al. (2011) and Kraus and Maj (2017):

```math
\begin{aligned}
\partial_t V + \psi(V, V) &= \psi(B, B) - \nabla P, \\
\partial_t B + \phi(V, B) &= 0, \\
\nabla \cdot V &= 0,
\end{aligned}
```

with ``\nabla \cdot B = 0`` implied for all time by the induction equation once satisfied at
``t = 0``. Componentwise,

```math
\begin{aligned}
\psi^x(V, B) &= V^y (\partial_y B^x - \partial_x B^y), &
\psi^y(V, B) &= V^x (\partial_x B^y - \partial_y B^x), \\
\phi^x(V, B) &= \partial_y (V^y B^x - V^x B^y), &
\phi^y(V, B) &= \partial_x (V^x B^y - V^y B^x).
\end{aligned}
```

Identifying ``V, B \in \Lambda^1(\Omega)`` as differential 1-forms and
``P \in \Lambda^0(\Omega)`` as a 0-form, the bilinear operators become geometric operations
built from the exterior derivative ``\mathrm{d}``, Hodge star ``\star``, and interior product
``\iota``:

```math
\psi(V, B) = \iota_{V^\sharp}\,\mathrm{d}B, \qquad
\phi(V, B) = -\star\,\mathrm{d}(\iota_{V^\sharp}\star B).
```

With the ``L^2`` inner product ``\langle \alpha, \beta \rangle = \int_\Omega \alpha \wedge \star\beta``
and adjoint variables ``\alpha, \beta \in \Lambda^1(\Omega)``, ``\gamma \in \Lambda^0(\Omega)``,
integrating the induction term by parts produces the formal Lagrangian expressed purely in
differential forms (Kraus and Maj 2017):

```math
L = \langle \partial_t V, \alpha \rangle
  + \langle \mathrm{d}V, V \wedge \alpha \rangle
  - \langle \mathrm{d}B, B \wedge \alpha \rangle
  + \langle \mathrm{d}P, \alpha \rangle
  + \langle \partial_t B, \beta \rangle
  - \langle V \wedge B, \mathrm{d}\beta \rangle
  + \langle \star\mathrm{d}\star V, \gamma \rangle.
```

Crucially, the three nonlinear terms are **all built from the single trilinear pairing**
``\langle \mathrm{d}W, U \wedge Z \rangle`` between a 2-form ``\mathrm{d}W \in \Lambda^2``
and the wedge product ``U \wedge Z = (U^x Z^y - U^y Z^x)\,dx \wedge dy \in \Lambda^2`` of
two 1-forms!

## Semi-Discrete Weak Form of `IdealMHD`

On the primal 2D B-spline de Rham complex ``V^0_h \xrightarrow{G} V^1_h \xrightarrow{C} V^2_h``
of `SimpleSplines.DeRhamComplex(V0; form = :curl)` (see [Field Spaces & Brackets](@ref theory-fields-brackets)),
choose ``V, B \in V^1_h`` and ``P \in V^0_h`` with discrete exterior derivatives
``\mathrm{d}V = C V \in V^2_h`` and ``\mathrm{d}B = C B \in V^2_h``.

Evaluating every field on the **shared tensor-product Gauss–Legendre quadrature grid**
``(Q_x, Q_y)`` of the complex yields the weak semi-discrete DAE system
``\mathbb{M}_{\mathrm{sys}}\,\dot{u} = r(u)`` implemented in [`IdealMHD`](@ref):

```math
\begin{aligned}
\mathbb{M}_1 \dot{V} &= r_V^{\mathrm{nl}}(V, B) - \mathbb{M}_1 G P, \\
\mathbb{M}_1 \dot{B} &= C^\top f_2(V \wedge B), \\
0 &= G^\top \mathbb{M}_1 V + \lambda\,\iota_0, \\
0 &= \iota_0^\top P \qquad (\text{periodic domains only}),
\end{aligned}
```

where the nonlinear weak pairings for test 1-forms ``\alpha = (\alpha^x, \alpha^y) \in V^1_h``
and ``\beta \in V^1_h`` are

```math
\begin{aligned}
\alpha^\top r_V^{\mathrm{nl}}(V, B)
&= \iint_\Omega \Bigl[\mathrm{d}V\,(V^y \alpha^x - V^x \alpha^y)
                    - \mathrm{d}B\,(B^y \alpha^x - B^x \alpha^y)\Bigr]\,dx\,dy
 = -\langle \mathrm{d}V, V \wedge \alpha \rangle + \langle \mathrm{d}B, B \wedge \alpha \rangle, \\
\beta^\top C^\top f_2(V \wedge B)
&= \iint_\Omega (\mathrm{d}\beta)\,(V^x B^y - V^y B^x)\,dx\,dy
 = \langle \mathrm{d}\beta, V \wedge B \rangle.
\end{aligned}
```

Notice that ``\mathrm{d}V = \partial_x V^y - \partial_y V^x`` and
``V \wedge \alpha = V^x \alpha^y - V^y \alpha^x``, so every term uses the exact same
quadrature weights ``W`` and basis tabulations ``X_0, Y_0``. On doubly periodic spaces, the
appended scalar Lagrange multiplier ``\lambda`` (`has_gauge(model) == true`) fixes the
pressure constant mode via ``\iota_0^\top P = 0``; on homogeneous Dirichlet spaces, ``P``
vanishes on ``\partial\Omega`` and `has_gauge(model) == false`.

### Exact Conservation Proofs (`IdealMHD`)

Because all three nonlinear terms share the same quadrature rule and ``C G = 0`` holds
identically:

1. **Total energy** ``E = \frac{1}{2} V^\top \mathbb{M}_1 V + \frac{1}{2} B^\top \mathbb{M}_1 B``:
   testing the momentum equation with ``\alpha = V`` and the induction equation with
   ``\beta = B`` gives
   ```math
   \dot{E}
   = -\langle \mathrm{d}V, V \wedge V \rangle
     + \langle \mathrm{d}B, B \wedge V \rangle
     - P^\top G^\top \mathbb{M}_1 V
     + \langle \mathrm{d}B, V \wedge B \rangle
   = 0,
   ```
   because ``V \wedge V = 0`` pointwise, ``B \wedge V = -V \wedge B`` pointwise, and
   ``G^\top \mathbb{M}_1 V = -\lambda \iota_0`` with ``\iota_0^\top P = 0``.
2. **Cross helicity** ``C_{\mathrm{CH}} = V^\top \mathbb{M}_1 B``:
   testing momentum with ``\alpha = B`` and induction with ``\beta = V`` gives
   ```math
   \dot{C}_{\mathrm{CH}}
   = -\langle \mathrm{d}V, V \wedge B \rangle
     + \langle \mathrm{d}B, B \wedge B \rangle
     - P^\top G^\top \mathbb{M}_1 B
     + \langle \mathrm{d}V, V \wedge B \rangle
   = -P^\top G^\top \mathbb{M}_1 B,
   ```
   which vanishes identically whenever ``B`` is weakly divergence-free (``G^\top \mathbb{M}_1 B = 0``).
3. **Weak divergence of ``B``:** multiplying the induction equation by ``G^\top`` yields
   ```math
   \frac{d}{dt}\bigl(G^\top \mathbb{M}_1 B\bigr) = G^\top C^\top f_2(V \wedge B) = (C G)^\top f_2(V \wedge B) = 0
   ```
   identically at every time step without projection or cleaning.
4. **Periodic magnetic fluxes:** on periodic domains, constant 1-forms ``e_{1x}, e_{1y}``
   satisfy ``C e_{1x} = C e_{1y} = 0``, so
   ``\frac{d}{dt}(\iota_{1x}^\top B^x) = e_{1x}^\top C^\top f_2 = 0`` and
   ``\frac{d}{dt}(\iota_{1y}^\top B^y) = e_{1y}^\top C^\top f_2 = 0``.

Because ``E``, ``C_{\mathrm{CH}}``, ``G^\top \mathbb{M}_1 B``, and the periodic fluxes are
linear or quadratic in ``(V, B)``, symplectic integrators ([`ImplicitMidpoint`](@ref) and
[`GaussLegendreRK`](@ref)) conserve all of them to solver tolerance.

### Weak Magnetic Potential Reconstruction

In primitive variables ``(V, B, P)``, the 2D magnetic vector potential ``\tilde{A} \in V^2_h``
is not evolved directly. [`reconstruct_potential`](@ref) recovers the unique zero-mean
potential ``\tilde{A}`` solving the weak curl relation

```math
C^\top \mathbb{M}_2 \tilde{A} = \mathbb{M}_1 (B - B_{\mathrm{mean}}),
```

where ``B_{\mathrm{mean}}`` is the harmonic constant mean of ``B`` on periodic domains and
zero on homogeneous Dirichlet domains. Applying ``C`` reduces this to the separable normal
equation ``(C C^\top) Z = C \mathbb{M}_1 (B - B_{\mathrm{mean}})`` with
``Z = \mathbb{M}_2 \tilde{A}``, solved directly via 1D eigendecompositions of
``L_x = D_x D_x^\top`` and ``L_y = D_y D_y^\top``, followed by ``\mathbb{M}_2^{-1} Z`` and
exact projection onto ``\iota_2^\top \tilde{A} = 0``. This defines the magnetic potential
``L^2`` diagnostic `magnetic_potential_l2` ``= \frac{1}{2} \tilde{A}^\top \mathbb{M}_2 \tilde{A}``
returned by [`invariants`](@ref).

## Inertial Incompressible MHD (`InertialMHD`)

Adding finite electron inertia with constant electron skin depth ``d_e \ge 0`` (Lingam,
Morrison, and Miloshevich 2015; Kraus 2018) introduces the generalized magnetic field
``\bar{B} = B + d_e^2 \nabla \times (\nabla \times B)``:

```math
\begin{aligned}
\partial_t V + \psi(V, V) &= \psi(\bar{B}, B) - \nabla P, \\
\partial_t \bar{B} + \phi(V, \bar{B}) &= 0, \\
\nabla \cdot V &= 0, \\
\bar{B} &= B + d_e^2 \nabla \times (\nabla \times B).
\end{aligned}
```

Integrating the curl-curl constraint by parts against an auxiliary 1-form ``\sigma \in \Lambda^1``
yields the weak coupled algebraic relation

```math
\mathbb{M}_1 (\bar{B} - B) - d_e^2\, C^\top \mathbb{M}_2 (C B) = 0.
```

[`InertialMHD`](@ref) keeps all four fields ``(V, \bar{B}, B, P[, \lambda])`` coupled in
the flat DAE state vector—dynamical ``(V^x, V^y, \bar{B}^x, \bar{B}^y)`` and algebraic
``(B^x, B^y, P)`` plus optional periodic gauge ``\lambda``—so [`residual!`](@ref) and
[`jvp!`](@ref) perform **zero nested linear solves**:

```math
\begin{aligned}
\mathbb{M}_1 \dot{V} &= r_V^{\mathrm{nl}}(V, \bar{B}, B) - \mathbb{M}_1 G P, \\
\mathbb{M}_1 \dot{\bar{B}} &= C^\top f_2(V \wedge \bar{B}), \\
0 &= \mathbb{M}_1 (\bar{B} - B) - d_e^2\, C^\top \mathbb{M}_2 (C B), \\
0 &= G^\top \mathbb{M}_1 V + \lambda\,\iota_0, \\
0 &= \iota_0^\top P \qquad (\text{periodic domains only}),
\end{aligned}
```

where the Lorentz-force pairing in ``r_V^{\mathrm{nl}}`` uses ``\mathrm{d}B = C B`` and
``\bar{B} \wedge \alpha``:
``\alpha^\top r_V^{\mathrm{nl}} = -\langle \mathrm{d}V, V \wedge \alpha \rangle + \langle \mathrm{d}B, \bar{B} \wedge \alpha \rangle``.

### Exact Conservation Proofs (`InertialMHD`)

1. **Modified total energy:** using the algebraic relation
   ``\mathbb{M}_1 \bar{B} = (\mathbb{M}_1 + d_e^2 C^\top \mathbb{M}_2 C) B``, the symmetric
   positive-definite operator ``S_B = \mathbb{M}_1 + d_e^2 C^\top \mathbb{M}_2 C`` gives
   ```math
   \bar{E}
   = \frac{1}{2} V^\top \mathbb{M}_1 V + \frac{1}{2} B^\top \mathbb{M}_1 \bar{B}
   = \underbrace{\frac{1}{2} V^\top \mathbb{M}_1 V}_{E_{\mathrm{kin}}}
   + \underbrace{\frac{1}{2} B^\top \mathbb{M}_1 B}_{E_{\mathrm{mag}}}
   + \underbrace{\frac{d_e^2}{2} (C B)^\top \mathbb{M}_2 (C B)}_{E_{\mathrm{inert}}}.
   ```
   Because ``B^\top \mathbb{M}_1 \dot{\bar{B}} = B^\top S_B \dot{B} = \frac{1}{2}\frac{d}{dt}(B^\top S_B B)``,
   testing momentum with ``\alpha = V`` and induction with ``\beta = B`` gives
   ```math
   \dot{\bar{E}}
   = -\langle \mathrm{d}V, V \wedge V \rangle
     + \langle \mathrm{d}B, \bar{B} \wedge V \rangle
     + \langle \mathrm{d}B, V \wedge \bar{B} \rangle
   = 0.
   ```
2. **Modified cross helicity** ``\bar{C}_{\mathrm{CH}} = V^\top \mathbb{M}_1 \bar{B}``:
   testing momentum with ``\alpha = \bar{B}`` and induction with ``\beta = V`` yields
   ``\langle \mathrm{d}B, \bar{B} \wedge \bar{B} \rangle = 0`` and cancels the two
   ``\langle \mathrm{d}V, V \wedge \bar{B} \rangle`` terms identically whenever
   ``G^\top \mathbb{M}_1 \bar{B} = 0``.
3. **Weak divergence of both ``\bar{B}`` and ``B``:** ``G^\top C^\top = 0`` implies
   ``\frac{d}{dt}(G^\top \mathbb{M}_1 \bar{B}) = 0``, and multiplying the algebraic relation
   by ``G^\top`` gives ``G^\top \mathbb{M}_1 B = G^\top \mathbb{M}_1 \bar{B} = 0`` identically!
4. **Exact ``d_e = 0`` limit:** setting ``d_e = 0`` enforces ``\mathbb{M}_1(\bar{B} - B) = 0``
   (``\bar{B} = B``) and reduces every equation, invariant, and diagnostic identically to
   [`IdealMHD`](@ref).
