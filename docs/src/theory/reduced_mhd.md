```@meta
CurrentModule = Magnetohydrodynamics
```

# [Reduced Magnetohydrodynamics](@id theory-rmhd)

[`ReducedMHD`](@ref) implements structure-preserving B-spline Galerkin discretizations of
two-dimensional Ideal (``d_e = 0``) and Inertial (``d_e > 0``) Reduced Magnetohydrodynamics
(Strauss 1976; Morrison and Hazeltine 1984; Schep, Pegoraro, and Kuvshinov 1994), following
the formal-Lagrangian variational discretization framework of Kraus and Maj (2015) and Kraus,
Tassi, and Grasso (2016).

## Governing Equations and Hamiltonian Structure

On a 2D domain ``\Omega \subset \mathbb{R}^2`` with periodic or homogeneous Dirichlet
boundary conditions, Inertial RMHD governs the scalar vorticity ``\omega``, streamfunction
``\phi``, magnetic flux ``\psi``, current density ``j``, and canonical magnetic flux
``\bar{\psi} = \psi + d_e^2 j`` (where ``d_e \ge 0`` is the constant electron skin depth):

```math
\begin{aligned}
\partial_t \omega + \{\phi, \omega\} + \{j, \psi\} &= 0, & -\Delta \phi &= \omega, \\
\partial_t \bar{\psi} + \{\phi, \bar{\psi}\} &= 0, & -\Delta \psi &= j,
\end{aligned}
```

with canonical Poisson bracket ``\{a, b\} = \partial_x a\,\partial_y b - \partial_y a\,\partial_x b``.
Setting ``d_e = 0`` gives ``\bar{\psi} = \psi`` and recovers Ideal RMHD.

The system is a noncanonical Hamiltonian PDE ``\dot{F} = [F, H]`` with total energy
(Hamiltonian)

```math
H = \frac{1}{2} \iint_\Omega \Bigl(|\nabla\psi|^2 + d_e^2 (\Delta\psi)^2 + |\nabla\phi|^2\Bigr)\,dx\,dy
  = \frac{1}{2} \iint_\Omega (\bar{\psi}\,j + \phi\,\omega)\,dx\,dy
```

and Lie–Poisson bracket

```math
[F, G] = -\iint_\Omega \left(
    \omega \left\{\frac{\delta F}{\delta\omega}, \frac{\delta G}{\delta\omega}\right\}
    + \bar{\psi}\left(
        \left\{\frac{\delta F}{\delta\omega}, \frac{\delta G}{\delta\bar{\psi}}\right\}
        + \left\{\frac{\delta F}{\delta\bar{\psi}}, \frac{\delta G}{\delta\omega}\right\}
    \right)
\right) dx\,dy.
```

The bracket possesses two infinite families of Casimir invariants,

```math
C_1 = \iint_\Omega f(\bar{\psi})\,dx\,dy, \qquad
C_2 = \iint_\Omega \omega\, g(\bar{\psi})\,dx\,dy,
```

for arbitrary smooth functions ``f, g``. In particular, the generalized magnetic helicity
``C_{\mathrm{MH}} = \iint_\Omega \bar{\psi}\,dx\,dy``, the ``L^2`` Casimir
``C_{L^2} = \iint_\Omega \bar{\psi}^2\,dx\,dy``, the generalized cross helicity
``C_{\mathrm{CH}} = \iint_\Omega \omega\,\bar{\psi}\,dx\,dy``, and total circulation
``\iint_\Omega \omega\,dx\,dy`` are exact invariants of the ideal flow.

## Formal Lagrangian Action Principle

Because Eulerian RMHD has no direct natural Lagrangian in ``(\omega, \psi, \phi, j)``,
Kraus and Maj (2015) and Kraus, Tassi, and Grasso (2016) embed the system into a larger
Lagrangian field theory via the method of formal (adjoint) Lagrangians (Ibragimov 2006, 2007).
Introducing adjoint fields ``(\xi, \chi, \mu, \zeta)``, symmetrizing the time derivatives and
Laplacians by integration by parts, and applying the cyclic bracket symmetrization of Salmon
and Talley (1989) yields the first-order formal Lagrangian density (shown here for ``d_e = 0``,
with ``\psi`` replaced by ``\bar{\psi}`` in the time-derivative and Ohm's-law terms when
``d_e > 0``):

```math
\begin{aligned}
\mathcal{L}
&= \frac{1}{2}(\xi\,\partial_t\omega - \omega\,\partial_t\xi
             + \chi\,\partial_t\bar{\psi} - \bar{\psi}\,\partial_t\chi) \\
&\quad + \frac{1}{3}\bigl(\xi\{\phi, \omega\} + \phi\{\omega, \xi\} + \omega\{\xi, \phi\}\bigr) \\
&\quad + \frac{1}{3}\bigl(\xi\{j, \psi\} + j\{\psi, \xi\} + \psi\{\xi, j\}\bigr) \\
&\quad + \frac{1}{3}\bigl(\chi\{\phi, \bar{\psi}\} + \phi\{\bar{\psi}, \chi\} + \bar{\psi}\{\chi, \phi\}\bigr) \\
&\quad + \mu\,\omega - \nabla\mu\cdot\nabla\phi + \zeta\,j - \nabla\zeta\cdot\nabla\psi.
\end{aligned}
```

Stationarity of ``\mathcal{A} = \iint \mathcal{L}\,dt\,dx\,dy`` with respect to the adjoint
fields reproduces the weak Galerkin RMHD equations directly, while the adjoint equations
admit the self-adjoint restriction embedding

```math
(\omega, \bar{\psi}, \phi, j) \longmapsto (\xi, \chi, \mu, \zeta) = (\bar{\psi}, \omega, 0, 0).
```

Vertical field symmetries of this formal Lagrangian generate energy, ``C_{\mathrm{MH}}``,
``C_{L^2}``, and ``C_{\mathrm{CH}}`` via Noether's theorem—and because vertical symmetries
do not deform the space-time grid, they survive discretization intact.

## Weak Galerkin Discretizations

Let ``\mathbb{M}`` and ``\mathbb{K}`` be the scalar mass and stiffness matrices of a 2D
[`FieldSpace`](@ref), ``\iota`` the vector of basis integrals ``\iota_I = \iint_\Omega \Phi_I\,dx\,dy``,
and ``R(a, b)_I = \bar{T}(\Phi_I, a, b)`` the matrix-free [`CyclicBracket`](@ref) operator
(note that ``R(a, b)`` corresponds to ``\{a, b\}`` with the sign convention
``\mathbb{M}\dot{\omega} = R(\omega, \phi) + R(\psi, j)`` because ``\{\omega, \phi\} = -\{\phi, \omega\}``
and ``\{\psi, j\} = -\{j, \psi\}``).

[`ReducedMHD`](@ref) provides two algebraically equivalent formulations:

### Reduced 2-Field Formulation (`formulation = :reduced`)

State vector ``u = (\omega, \bar{\psi})`` with no algebraic fields (`has_gauge == false`):

```math
\mathbb{M}\,\dot{\omega} = R(\omega, \phi) + R(\psi, j), \qquad
\mathbb{M}\,\dot{\bar{\psi}} = R(\bar{\psi}, \phi),
```

where the auxiliary fields ``(\phi, \psi, j)`` are reconstructed inside each residual
evaluation via exact fast 2D spline solvers from `PoissonSolvers`:

- ``\mathbb{K}\,\phi = \mathbb{M}\,\omega`` (with zero-mean gauge ``\iota^\top \phi = 0`` on
  periodic domains via `PoissonSolverSpline`);
- when ``d_e = 0``: ``\psi = \bar{\psi}`` and ``\mathbb{M}\,j = \mathbb{K}\,\psi``;
- when ``d_e > 0``: ``(\mathbb{M} + d_e^2 \mathbb{K})\,\psi = \mathbb{M}\,\bar{\psi}``
  (via `HelmholtzSolverSpline`, deflating the constant mode on periodic spaces so ``\mathbb{K}\psi``
  does not differentiate roundoff in ``\bar{\psi}_{\mathrm{mean}}``) followed by
  ``\mathbb{M}\,j = \mathbb{K}\,\psi``.

### Coupled 4-Field Formulation (`formulation = :coupled`)

State vector ``u = (\omega, \psi, \phi, j)`` on Dirichlet spaces (`has_gauge == false`) or
``u = (\omega, \psi, \phi, j, \lambda)`` on doubly periodic spaces (`has_gauge == true`),
forming an index-1 differential-algebraic system ``\mathbb{M}_{\mathrm{sys}}\,\dot{u} = r(u)``
with zero nested elliptic solves inside `residual!`:

```math
\begin{aligned}
\mathbb{M}\,\dot{\omega} &= R(\omega, \phi) + R(\psi, j), \\
\mathbb{M}\,(\dot{\psi} + d_e^2 \dot{j}) &= R(\psi + d_e^2 j, \phi), \\
0 &= \mathbb{K}\,\phi + \lambda\,\iota - \mathbb{M}\,\omega, \\
0 &= \mathbb{M}\,j - \mathbb{K}\,\psi, \\
0 &= \iota^\top \phi \qquad (\text{periodic domains only}).
\end{aligned}
```

## Exact Semi-Discrete and Discrete Invariant Conservation

Define the discrete invariants returned by [`invariants`](@ref):

```math
\begin{aligned}
E_{\mathrm{kin}} &= \frac{1}{2}\,\phi^\top \mathbb{K}\,\phi = \frac{1}{2}\,\phi^\top \mathbb{M}\,\omega, &
E_{\mathrm{mag}} &= \frac{1}{2}\,\psi^\top \mathbb{K}\,\psi = \frac{1}{2}\,\psi^\top \mathbb{M}\,j, \\
E_{\mathrm{inert}} &= \frac{d_e^2}{2}\,j^\top \mathbb{M}\,j, &
E &= E_{\mathrm{kin}} + E_{\mathrm{mag}} + E_{\mathrm{inert}}
   = \frac{1}{2}(\phi^\top \mathbb{M}\,\omega + j^\top \mathbb{M}\,\bar{\psi}), \\
C_{\mathrm{MH}} &= \iota^\top \bar{\psi}, &
C_{L^2} &= \bar{\psi}^\top \mathbb{M}\,\bar{\psi}, \\
C_{\mathrm{CH}} &= \omega^\top \mathbb{M}\,\bar{\psi}, &
\Gamma &= \iota^\top \omega.
\end{aligned}
```

Because ``\mathbb{M}`` and ``\mathbb{K}`` are symmetric and ``\bar{T}`` is totally
antisymmetric:

1. **Total energy:**
   ```math
   \dot{E}
   = \phi^\top \mathbb{M}\,\dot{\omega} + j^\top \mathbb{M}\,\dot{\bar{\psi}}
   = \bar{T}(\phi, \omega, \phi) + \bar{T}(\phi, \psi, j) + \bar{T}(j, \bar{\psi}, \phi).
   ```
   Using ``\bar{T}(\phi, \omega, \phi) = 0``, ``\bar{\psi} = \psi + d_e^2 j``,
   ``\bar{T}(j, j, \phi) = 0``, and ``\bar{T}(j, \psi, \phi) = -\bar{T}(\phi, \psi, j)``
   yields ``\dot{E} = 0`` identically.
2. **``L^2`` Casimir:**
   ```math
   \frac{1}{2}\frac{d}{dt} C_{L^2} = \bar{\psi}^\top \mathbb{M}\,\dot{\bar{\psi}} = \bar{T}(\bar{\psi}, \bar{\psi}, \phi) = 0.
   ```
3. **Cross helicity:**
   ```math
   \dot{C}_{\mathrm{CH}}
   = \bar{\psi}^\top \mathbb{M}\,\dot{\omega} + \omega^\top \mathbb{M}\,\dot{\bar{\psi}}
   = \bar{T}(\bar{\psi}, \omega, \phi) + \bar{T}(\bar{\psi}, \psi, j) + \bar{T}(\omega, \bar{\psi}, \phi).
   ```
   The first and third terms cancel by antisymmetry; the middle term is
   ``\bar{T}(\psi + d_e^2 j, \psi, j) = \bar{T}(\psi, \psi, j) + d_e^2 \bar{T}(j, \psi, j) = 0``.
4. **Magnetic helicity and circulation (periodic spaces):** because constants lie in the
   periodic B-spline space (``1 = \sum_I \Phi_I`` with ``\nabla 1 = 0``),
   ``\dot{C}_{\mathrm{MH}} = \bar{T}(1, \bar{\psi}, \phi) = 0`` and
   ``\dot{\Gamma} = \bar{T}(1, \omega, \phi) + \bar{T}(1, \psi, j) = 0``.

Because every invariant above is linear or quadratic in the state variables (and the elliptic
constraints are linear), every symplectic Runge–Kutta method ([`ImplicitMidpoint`](@ref) and
[`GaussLegendreRK`](@ref)) conserves all five discrete invariants **exactly** in discrete time
up to nonlinear solver tolerance (Hairer, Lubich, and Wanner 2006).

## Casimir-Preserving Double-Bracket Dissipation

Attaching `dissipation = DoubleBracketDissipation(nu)` (``\nu \ge 0``; [`DoubleBracketDissipation`](@ref))
implements selective energy decay on coadjoint orbits (Bloch et al. 1996; Gay-Balmaz and Holm
2013). Define the ideal right-hand-side projections in ``V_h``:

```math
Z_1 = \mathbb{M}^{-1}\bigl(R(\omega, \phi) + R(\psi, j)\bigr), \qquad
Z_2 = \mathbb{M}^{-1} R(\bar{\psi}, \phi).
```

The weak double-bracket tendencies added to the vorticity and Ohm's-law residuals are

```math
\Delta r_\omega = +\nu\bigl(R(\omega, Z_1) + R(\bar{\psi}, Z_2)\bigr), \qquad
\Delta r_{\bar{\psi}} = +\nu\, R(\bar{\psi}, Z_1).
```

### Exact Energy Decay and Casimir Invariance

Using total antisymmetry of ``\bar{T}`` and the definitions of ``Z_1, Z_2``:

- **Energy dissipation:**
  ```math
  \begin{aligned}
  \dot{E}_{\mathrm{DB}}
  &= \phi^\top \Delta r_\omega + j^\top \Delta r_{\bar{\psi}} \\
  &= \nu\Bigl(\bar{T}(\phi, \omega, Z_1) + \bar{T}(\phi, \bar{\psi}, Z_2) + \bar{T}(j, \bar{\psi}, Z_1)\Bigr) \\
  &= -\nu\Bigl(\bar{T}(Z_1, \omega, \phi) + \bar{T}(Z_1, \psi, j) + \bar{T}(Z_2, \bar{\psi}, \phi)\Bigr) \\
  &= -\nu\bigl(Z_1^\top \mathbb{M}\, Z_1 + Z_2^\top \mathbb{M}\, Z_2\bigr) \le 0,
  \end{aligned}
  ```
  where ``\bar{T}(j, \bar{\psi}, Z_1) = \bar{T}(j, \psi, Z_1) = -\bar{T}(Z_1, \psi, j)``
  holds for every ``d_e \ge 0``.
- **Casimir preservation:**
  ```math
  \begin{aligned}
  \frac{1}{2}\dot{C}_{L^2,\mathrm{DB}} &= \nu\,\bar{T}(\bar{\psi}, \bar{\psi}, Z_1) = 0, \\
  \dot{C}_{\mathrm{CH},\mathrm{DB}} &= \nu\bigl(\bar{T}(\bar{\psi}, \omega, Z_1) + \bar{T}(\bar{\psi}, \bar{\psi}, Z_2) + \bar{T}(\omega, \bar{\psi}, Z_1)\bigr) = 0,
  \end{aligned}
  ```
  and on periodic spaces ``\dot{C}_{\mathrm{MH},\mathrm{DB}} = \nu\,\bar{T}(1, \bar{\psi}, Z_1) = 0``
  and ``\dot{\Gamma}_{\mathrm{DB}} = \nu(\bar{T}(1, \omega, Z_1) + \bar{T}(1, \bar{\psi}, Z_2)) = 0``.
  Under [`ImplicitMidpoint`](@ref), all discrete Casimirs remain conserved to solver
  tolerance while total energy decays strictly monotonically whenever ``Z_1`` or ``Z_2`` is
  nonzero.
