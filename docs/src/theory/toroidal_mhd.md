```@meta
CurrentModule = Magnetohydrodynamics
```

# [Axisymmetric Toroidal MHD](@id theory-toroidal-mhd)

[`ToroidalMHDPotential`](@ref), [`ToroidalMHDClebsch`](@ref), [`ToroidalMHDDissipation`](@ref), and
[`ToroidalMHDPreconditioner`](@ref) implement structure-preserving B-spline Galerkin
discretizations of the axisymmetric toroidal reduced MHD plasma-blob model derived from the
JOREK reduced MHD equations (Franck et al. 2015; Hoelzl et al. 2021; Gopakumar et al. 2024)
and its Lie–Poisson / canonical Clebsch geometric structure (see [References](@ref references-page)).

## Geometry, Symplectic Area Form, and Advected Variables

Consider an axisymmetric poloidal cross-section
``\Omega = [R_{\min}, R_{\max}] \times [Z_{\min}, Z_{\max}]`` with major radius
``R_{\min} > 0`` and height ``Z`` (canonically ``[9.5, 10.5] \times [-0.5, 0.5]``). Dropping
the constant toroidal factor ``2\pi``, the cylindrical volume element and differential
operators are

```math
dV = R\,dR\,dZ, \qquad
\nabla \cdot \mathbf{F} = \frac{1}{R}\partial_R(R F_R) + \partial_Z F_Z, \qquad
\Delta f = \frac{1}{R}\partial_R(R \partial_R f) + \partial_Z^2 f.
```

In the reduced MHD electrostatic / interchange limit, the poloidal ``\mathbf{E} \times \mathbf{B}``
velocity is expressed through a scalar streamfunction ``\Phi`` vanishing at the wall
(``\Phi|_{\partial\Omega} = 0``):

```math
\mathbf{v}(\Phi) = R\,\mathbf{e}_\varphi \times \nabla\Phi
\quad\Longleftrightarrow\quad
v_R = R\,\partial_Z \Phi, \qquad v_Z = -R\,\partial_R \Phi.
```

Define the weighted area form, geometric measure, and canonical weighted Poisson bracket

```math
\omega = \frac{dR \wedge dZ}{R}, \qquad
d\mu = \frac{dR\,dZ}{R} = \frac{dV}{R^2}, \qquad
\{f, g\} = R\,(\partial_R f\,\partial_Z g - \partial_Z f\,\partial_R g).
```

The velocity field is Hamiltonian with respect to ``\omega`` (``\iota_{\mathbf{v}} \omega = d\Phi``
and ``\mathbf{v}\cdot\nabla f = \{f, \Phi\}``), so fluid parcels move by ``\mu``-preserving
diffeomorphisms even though the physical divergence is nonzero:

```math
\nabla \cdot \mathbf{v} = 2\,\partial_Z \Phi = \frac{2 v_R}{R} \neq 0, \qquad
\nabla \cdot \left(\frac{\mathbf{v}}{R^2}\right) = 0.
```

Consequently, physical density ``n`` and pressure ``p`` (with temperature ``T = p / n`` and
adiabatic index ``\gamma = 5/3``) are not passively advected; instead, the rescaled
quantities

```math
m := n R^2, \qquad \sigma := p R^{2\gamma}, \qquad \zeta := R^2 W = -\varpi
```

are advected by ``D_t = \partial_t + \mathbf{v} \cdot \nabla`` in the ideal limit, where
``W = A_n \Phi := R^{-1}[\partial_R(n R^3 \partial_R\Phi) + \partial_Z(n R^3 \partial_Z\Phi)]``
is the generalized vorticity. Notice the identity
``\{g, h\}\,d\mu = (\partial_R g\,\partial_Z h - \partial_Z g\,\partial_R h)\,dR\,dZ = dg \wedge dh``:
the ``R`` factor in ``\{g, h\}`` and the ``1/R`` factor in ``d\mu`` cancel identically in
every weak bracket integral, so the **unweighted** [`CyclicBracket`](@ref) evaluates
``\int_\Omega f \{g, h\}\,d\mu`` exactly!

## Ideal Lie–Poisson Structure and Potential Form (`ToroidalMHDPotential`)

In the advected variables ``(m, \sigma, \zeta)`` with kinetic energy density
``k = \frac{1}{2}|\mathbf{v}|^2 = \frac{1}{2} R^2 |\nabla\Phi|^2`` and curvature potential
``V(R) = R^{2 - 2\gamma} / (\gamma - 1)``, the ideal equations read

```math
\partial_t m + \{m, \Phi\} = 0, \qquad
\partial_t \sigma + \{\sigma, \Phi\} = 0, \qquad
\partial_t \zeta + \{\zeta, \Phi\} = \{\sigma, V\} - \{m, k\},
```

coupled to the state-dependent elliptic relation
``\zeta = R\,[\partial_R(m R\,\partial_R\Phi) + \partial_Z(m R\,\partial_Z\Phi)]``.
With momentum variable ``\varpi = -\zeta``, this is a semidirect-product Lie–Poisson system
(Holm, Marsden, and Ratiu 1998) with total Hamiltonian

```math
H = K + U = \frac{1}{2} \int_\Omega m R^2 |\nabla\Phi|^2\,d\mu + \int_\Omega \sigma V(R)\,d\mu
```

and infinite family of Casimirs ``C_f = \int_\Omega f(m, \sigma)\,d\mu`` (including total
mass ``M = \int_\Omega m\,d\mu``, ``\int_\Omega \sigma\,d\mu``, and the quadratic Casimirs
``\int_\Omega m^2\,d\mu``, ``\int_\Omega \sigma^2\,d\mu``, and ``\int_\Omega m\sigma\,d\mu``).

### Spatial Discretization of `ToroidalMHDPotential`

[`ToroidalMHDPotential`](@ref) pairs `Free()` scalar B-spline spaces ``V^0_{\mathrm{Free}}`` for
``(m, \sigma)`` (storing ``L^2(\Omega, \mu)`` background projections
``m_{\mathrm{bg}}(R) = n_{\mathrm{bg}} R^2`` and
``\sigma_{\mathrm{bg}}(R) = n_{\mathrm{bg}} T_{\mathrm{bg}} R^{2\gamma}`` in
`FieldSpace.lift`) with homogeneous `Dirichlet()` spaces ``V^0_0 \subset V^0_{\mathrm{Free}}``
for ``(\zeta, \Phi)`` on one shared Gauss–Legendre quadrature grid. Let
``R_{\mathrm{dir}} : V^0_0 \hookrightarrow V^0_{\mathrm{Free}}`` denote the zero-padding
inclusion (`_pad_dirichlet!`) and ``R_{\mathrm{dir}}^\top`` interior restriction.

Define the ``\mu``-weighted mass matrices ``\mathbb{M}_{\mu,\mathrm{free}}`` and
``\mathbb{M}_{\mu,\mathrm{dir}}``, the state-dependent symmetric positive-definite elliptic
operator ``\mathbb{S}_m : V^0_0 \to (V^0_0)^*``

```math
\hat{\Psi}^\top \mathbb{S}_m \hat{\Phi}
= \int_\Omega m R^2\,(\nabla\Psi \cdot \nabla\Phi)\,d\mu
= \iint_\Omega m R\,(\nabla\Psi \cdot \nabla\Phi)\,dR\,dZ,
```

the projected curvature potential ``\hat{V} = \mathbb{M}_{\mu,\mathrm{free}}^{-1} \mathrm{load}_\mu(V)``,
and the projected kinetic energy density
``\hat{k}(\Phi) = \mathbb{M}_{\mu,\mathrm{free}}^{-1} \mathrm{load}_\mu\bigl(\tfrac{1}{2} R^2 |\nabla\Phi|^2\bigr)``.
The ideal semi-discrete DAE system in flat state ``u = (m, \sigma, \zeta, \Phi)`` is:

```math
\begin{aligned}
\mathbb{M}_{\mu,\mathrm{free}}\,\dot{m} &= -\bar{T}(m, R_{\mathrm{dir}}\Phi), \\
\mathbb{M}_{\mu,\mathrm{free}}\,\dot{\sigma} &= -\bar{T}(\sigma, R_{\mathrm{dir}}\Phi), \\
\mathbb{M}_{\mu,\mathrm{dir}}\,\dot{\zeta} &= R_{\mathrm{dir}}^\top\Bigl(
    -\bar{T}(R_{\mathrm{dir}}\zeta, R_{\mathrm{dir}}\Phi)
    + \bar{T}(\sigma, \hat{V})
    - \bar{T}(m, \hat{k}(\Phi))
\Bigr), \\
0 &= \mathbb{S}_m \Phi + \mathbb{M}_{\mu,\mathrm{dir}}\,\zeta.
\end{aligned}
```

Note that ``\mathbb{M}_{\mu,\mathrm{free}}^{-1}`` is a fast factored `KroneckerMass` solve,
and no elliptic solve is nested inside [`residual!`](@ref) or [`jvp!`](@ref).

## Canonical Clebsch Representation (`ToroidalMHDClebsch`)

Introducing canonical conjugate momenta ``(\alpha, \beta)`` paired with ``(m, \sigma)`` on
``L^2(\Omega, \mu)`` realizes the Lie–Poisson system as the image of a canonical Hamiltonian
system via the Clebsch momentum map (Marsden and Weinstein 1983):

```math
J(m, \sigma, \alpha, \beta) = (\varpi, m, \sigma), \qquad
\varpi = \{m, \alpha\} + \{\sigma, \beta\}.
```

[`ToroidalMHDClebsch`](@ref) discretizes the flat coupled state ``u = (m, \sigma, \alpha, \beta, \Phi)``
with ``(m, \sigma, \alpha, \beta) \in V^0_{\mathrm{Free}}`` and algebraic
``\Phi \in V^0_0``:

```math
\begin{aligned}
\mathbb{M}_{\mu,\mathrm{free}}\,\dot{m} &= -\bar{T}(m, R_{\mathrm{dir}}\Phi), \\
\mathbb{M}_{\mu,\mathrm{free}}\,\dot{\sigma} &= -\bar{T}(\sigma, R_{\mathrm{dir}}\Phi), \\
\mathbb{M}_{\mu,\mathrm{free}}\,\dot{\alpha} &= -\bar{T}(\alpha, R_{\mathrm{dir}}\Phi) + \mathrm{load}_\mu\bigl(\tfrac{1}{2} R^2 |\nabla\Phi|^2\bigr), \\
\mathbb{M}_{\mu,\mathrm{free}}\,\dot{\beta} &= -\bar{T}(\beta, R_{\mathrm{dir}}\Phi) - \mathrm{load}_\mu(V), \\
0 &= \mathbb{S}_m \Phi - R_{\mathrm{dir}}^\top\bigl(\bar{T}(m, \alpha) + \bar{T}(\sigma, \beta)\bigr).
\end{aligned}
```

Every residual term is **purely quadratic** in the state variables with zero nested linear
solves. The exported [`momentum_map`](@ref) computes the weak `Dirichlet()` canonical
vorticity projection

```math
\hat{\varpi}_h = \mathbb{M}_{\mu,\mathrm{dir}}^{-1}\,
R_{\mathrm{dir}}^\top\bigl(\bar{T}(m, \alpha) + \bar{T}(\sigma, \beta)\bigr),
```

which converges at rate ``O(h^{p+1})`` to ``-\hat{\zeta}`` of [`ToroidalMHDPotential`](@ref).

## Polarized Discrete-Gradient Exact Energy Conservation

Unlike [`ReducedMHD`](@ref), [`IdealMHD`](@ref), and [`InertialMHD`](@ref), the axisymmetric
toroidal MHD kinetic energy

```math
K(m, \Phi) = \frac{1}{2}\,\Phi^\top \mathbb{S}_m \Phi
```

is **cubic** in ``(m, \Phi)``. Consequently, [`ImplicitMidpoint`](@ref) conserves mass and
quadratic Casimirs exactly on this model, while its energy error is ``O(\Delta t^2)``.

To achieve exact discrete conservation of total energy ``H = K + U`` (Gonzalez 1996;
McLachlan, Quispel, and Robidoux 1999), [`DiscreteGradient`](@ref) replaces the midpoint
kinetic-energy density ``k(\Phi^{n+1/2})`` with the symmetric **polarized** two-point
kinetic-energy density:

```math
k_{\mathrm{DG}}(\Phi^n, \Phi^{n+1})
= \frac{1}{2}\,R^2\,(\nabla\Phi^n \cdot \nabla\Phi^{n+1}),
```

while evaluating advective brackets at midpoints ``u^{n+1/2} = \frac{1}{2}(u^n + u^{n+1})``
and enforcing the algebraic elliptic constraint at ``t^{n+1}``.

### Proof of Exact Discrete Energy Conservation

Let ``\Delta f = f^{n+1} - f^n`` and ``f^{1/2} = \frac{1}{2}(f^n + f^{n+1})``. By the
trilinear polarization identity for the symmetric bilinear form ``\mathbb{S}_m``:

```math
\begin{aligned}
K^{n+1} - K^n
&= \frac{1}{2}(\Phi^{n+1})^\top \mathbb{S}_{m^{n+1}} \Phi^{n+1}
 - \frac{1}{2}(\Phi^n)^\top \mathbb{S}_{m^n} \Phi^n \\
&= \frac{1}{2}\Bigl(
    (\Phi^{n+1})^\top \mathbb{S}_{m^{n+1}} \Phi^{n+1}
  - (\Phi^n)^\top \mathbb{S}_{m^n} \Phi^n
  + (\Phi^n)^\top \mathbb{S}_{m^{n+1}} \Phi^{n+1}
  - (\Phi^{n+1})^\top \mathbb{S}_{m^n} \Phi^n
  - (\Phi^n)^\top \mathbb{S}_{\Delta m} \Phi^{n+1}
   \Bigr) \\
&= (\Phi^{1/2})^\top\bigl(\mathbb{S}_{m^{n+1}} \Phi^{n+1} - \mathbb{S}_{m^n} \Phi^n\bigr)
 - \frac{1}{2}(\Phi^n)^\top \mathbb{S}_{\Delta m} \Phi^{n+1}.
\end{aligned}
```

Substituting ``\mathbb{S}_{m^k}\Phi^k = -\mathbb{M}_{\mu,\mathrm{dir}}\zeta^k`` at both
endpoints ``k \in \{n, n+1\}`` and noting that
``\frac{1}{2}(\Phi^n)^\top \mathbb{S}_{\Delta m} \Phi^{n+1} = (\Delta m)^\top \mathrm{load}_\mu(k_{\mathrm{DG}}) = (\hat{k}_{\mathrm{DG}})^\top \mathbb{M}_{\mu,\mathrm{free}} \Delta m``
gives

```math
H^{n+1} - H^n
= -(\Phi^{1/2})^\top \mathbb{M}_{\mu,\mathrm{dir}}\,\Delta\zeta
  - \hat{k}_{\mathrm{DG}}^\top \mathbb{M}_{\mu,\mathrm{free}}\,\Delta m
  + \hat{V}^\top \mathbb{M}_{\mu,\mathrm{free}}\,\Delta\sigma.
```

Inserting the [`DiscreteGradient`](@ref) step equations for ``\Delta\zeta``, ``\Delta m``,
and ``\Delta\sigma``:

```math
\begin{aligned}
\frac{H^{n+1} - H^n}{\Delta t}
&= \bar{T}(R_{\mathrm{dir}}\Phi^{1/2}, R_{\mathrm{dir}}\zeta^{1/2}, R_{\mathrm{dir}}\Phi^{1/2})
 - \bar{T}(R_{\mathrm{dir}}\Phi^{1/2}, \sigma^{1/2}, \hat{V})
 + \bar{T}(R_{\mathrm{dir}}\Phi^{1/2}, m^{1/2}, \hat{k}_{\mathrm{DG}}) \\
&\quad + \bar{T}(\hat{k}_{\mathrm{DG}}, m^{1/2}, R_{\mathrm{dir}}\Phi^{1/2})
       - \bar{T}(\hat{V}, \sigma^{1/2}, R_{\mathrm{dir}}\Phi^{1/2})
 = 0
\end{aligned}
```

identically by total antisymmetry of ``\bar{T}``! The same calculation holds for
[`ToroidalMHDClebsch`](@ref) (where ``\mathbb{S}_{m^k}\Phi^k = R_{\mathrm{dir}}^\top(\bar{T}(m^k, \alpha^k) + \bar{T}(\sigma^k, \beta^k))``
and ``k_{\mathrm{DG}}`` enters the ``\alpha`` equation directly). Furthermore, testing
``\Delta m`` and ``\Delta\sigma`` against ``1, m^{1/2}, \sigma^{1/2}`` proves exact discrete
conservation of mass, ``\int\sigma\,d\mu``, and all three quadratic Casimirs simultaneously.

## Axisymmetric Dissipation and Wall-Dirichlet Pinning (`ToroidalMHDDissipation`)

[`ToroidalMHDDissipation`](@ref)`(D, eta, chi)` attaches the three dissipative channels of the
axisymmetric toroidal blob model to [`ToroidalMHDPotential`](@ref):

1. **Particle diffusion (``D > 0``) and wall pinning:**
   Boundary DOFs of ``m`` are pinned to the background wall lift `m.lift`
   (``m_B - m_{\mathrm{bg},B} = 0``), while interior DOFs receive the weak first-derivative
   axisymmetric diffusion residual (with ``n = m R^{-2}``):
   ```math
   (r_m^{\mathrm{diff}})_I = -D \iint_\Omega R\,(\nabla\psi_I \cdot \nabla n)\,dR\,dZ.
   ```
   To keep pure particle diffusion velocity-preserving (``\dot{\Phi}_{\mathrm{diff}} = 0``),
   the vorticity equation receives the exact momentum correction
   ```math
   r_\zeta^{\mathrm{mom}} = -\mathbb{S}_{\hat{\dot{m}}_{\mathrm{diff}}}\,\Phi, \qquad
   \hat{\dot{m}}_{\mathrm{diff}} = R_{\mathrm{dir}}\,\mathbb{M}_{\mu,\mathrm{dir}}^{-1}\,(r_m^{\mathrm{diff}})_{\mathrm{int}}.
   ```
2. **Heat conduction (``\chi > 0``) and wall pinning:**
   Boundary DOFs of ``\sigma`` are pinned to `sigma.lift`, while interior DOFs receive the
   weak axisymmetric conduction residual for ``T = (\sigma / m) R^{2 - 2\gamma}``:
   ```math
   (r_\sigma^{\mathrm{cond}})_I
   = -\chi \iint_\Omega \Bigl[
       R^{2\gamma - 1}(\nabla\psi_I \cdot \nabla T)
     + (2\gamma - 2) R^{2\gamma - 2} \psi_I\,\partial_R T
     \Bigr]\,dR\,dZ.
   ```
   Non-positive density ``m \le 0`` is never silently clamped; invalid states propagate
   `NaN`/`Inf` cleanly into `GeometricSolvers.NONFINITE`.
3. **Symmetric positive-semidefinite 4th-order viscosity (``\eta > 0``):**
   The vorticity equation receives ``r_\zeta^{\mathrm{visc}} = +\mathbb{B}_\eta \Phi`` on
   `Dirichlet()` DOFs with
   ```math
   \mathbb{B}_\eta = \eta\,\mathbb{S}_1\,\mathbb{M}_{R^3,\mathrm{dir}}^{-1}\,\mathbb{S}_1,
   ```
   where ``\mathbb{S}_1`` is the ``n \equiv 1`` (``m = R^2``) stiffness operator with
   weight ``R^3`` and ``\mathbb{M}_{R^3,\mathrm{dir}}`` is the ``R^3``-weighted `Dirichlet()`
   mass matrix. Testing with ``-\Phi`` proves non-positive viscous kinetic-energy dissipation:
   ```math
   \dot{K}_{\mathrm{visc}} = -\Phi^\top \mathbb{B}_\eta \Phi
   = -\eta\,(\mathbb{S}_1 \Phi)^\top \mathbb{M}_{R^3,\mathrm{dir}}^{-1} (\mathbb{S}_1 \Phi) \le 0.
   ```

!!! note "Thermodynamic Openness of the Blob Model"
    With Dirichlet wall values ``n = n_{\mathrm{bg}}, T = T_{\mathrm{bg}}``, the dissipative
    blob model is thermodynamically open; moreover, the standard JOREK/BOUT++ viscosity
    removes kinetic energy without viscous heating and Fickian diffusion at fixed velocity
    does not conserve energy. Setting ``D = \eta = \chi = 0`` allocates no dissipation
    workspace and reduces bit-for-bit to the exact conservative ideal model.

## Congruent Density Scaling and Viscous Schur Preconditioning

Inside [`ToroidalMHDPreconditioner`](@ref) (and the matrix-free PCG elliptic projection in
[`project_constraints!`](@ref)), the variable-coefficient elliptic operator ``\mathbb{S}_m``
is preconditioned by a congruent symmetric positive-definite scaling around a constant-coefficient
tensor-product spectral Dirichlet Poisson solve:

```math
P_{\mathrm{ell}}^{-1} = D\, \mathbb{K}_{\mathrm{dir}}^{-1}\, D, \qquad
D_{ij} = \bigl(n(R_i, Z_j) / n_{\mathrm{bg}}\bigr)^{-\gamma_p}\,(n_{\mathrm{bg}} R_0^3)^{-1/2},
```

evaluated at the interior Greville nodes ``(R_i, Z_j)`` with default exponent
``\gamma_p = 0.15`` and midpoint radius ``R_0 = \frac{1}{2}(R_{\min} + R_{\max})``.

When wall pinning is active (``D > 0`` or ``\chi > 0``), the pinned mass+BC blocks for ``m``
and ``\sigma`` are inverted exactly in upper-triangular form without allocations. When
viscosity is active (``\eta > 0``), [`ToroidalMHDPreconditioner`](@ref) forms the exact 1D
``R^3``-weighted generalized eigenpairs

```math
K_{R,R^3} V_R = M_{R,R^3} V_R \Lambda_R, \qquad
K_Z V_Z = M_Z V_Z \Lambda_Z,
```

with ``\mu_{ij} = (\Lambda_R)_i + (\Lambda_Z)_j``, which simultaneously diagonalize the
constant-density elliptic and 4th-order viscous operators on ``V^0_0``:

```math
P_{\mathrm{visc}}^{-1}
= D_{\mathrm{sc}}\,(V_R \otimes V_Z)\,
  \operatorname{diag}\!\Bigl(\bigl(n_{\mathrm{bg}}\mu_{ij} + c\,\eta\,\mu_{ij}^2\bigr)^{-1}\Bigr)\,
  (V_R \otimes V_Z)^\top\, D_{\mathrm{sc}},
```

with ``c = \Delta t / 2`` and dimensionless density scaling
``(D_{\mathrm{sc}})_{ij} = \bigl(n(R_i, Z_j) / n_{\mathrm{bg}}\bigr)^{-\gamma_p}``, followed
by exact back-substitution
``z_\zeta = \mathbb{M}_{\mu,\mathrm{dir}}^{-1}(r_\zeta + c\,\mathbb{B}_\eta z_\Phi)``.
