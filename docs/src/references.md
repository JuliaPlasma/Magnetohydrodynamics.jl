```@meta
CurrentModule = Magnetohydrodynamics
```

# [References](@id references-page)

This page collects the mathematical and computational literature underlying the models,
discretizations, integrators, preconditioners, and benchmarks implemented in
`Magnetohydrodynamics.jl`.

## Variational Integrators and Formal Lagrangians

- **M. Kraus and O. Maj** (2015). *Variational Integrators for Nonvariational Partial
  Differential Equations*. Physica D: Nonlinear Phenomena, 310, 37–71.
  DOI: [10.1016/j.physd.2015.08.002](https://doi.org/10.1016/j.physd.2015.08.002),
  arXiv: [1412.2011](https://arxiv.org/abs/1412.2011).
- **M. Kraus, E. Tassi, and D. Grasso** (2016). *Variational Integrators for Reduced
  Magnetohydrodynamics*. Journal of Computational Physics, 321, 435–458.
  DOI: [10.1016/j.jcp.2016.05.047](https://doi.org/10.1016/j.jcp.2016.05.047),
  arXiv: [1511.09314](https://arxiv.org/abs/1511.09314).
- **M. Kraus and O. Maj** (2017; revised 2018). *Variational Integrators for Ideal
  Magnetohydrodynamics*. Preprint,
  arXiv: [1707.03227](https://arxiv.org/abs/1707.03227),
  DOI: [10.48550/arXiv.1707.03227](https://doi.org/10.48550/arXiv.1707.03227).
- **M. Kraus** (2018). *Variational Integrators for Inertial Magnetohydrodynamics*.
  Physics of Plasmas, 25, 082307.
  DOI: [10.1063/1.5026750](https://doi.org/10.1063/1.5026750),
  arXiv: [1802.09676](https://arxiv.org/abs/1802.09676).
- **N. H. Ibragimov** (2006). *Integrating factors, adjoint equations and Lagrangians*.
  Journal of Mathematical Analysis and Applications, 318(2), 742–757.
  DOI: [10.1016/j.jmaa.2005.11.012](https://doi.org/10.1016/j.jmaa.2005.11.012).
- **N. H. Ibragimov** (2007). *A new conservation theorem*.
  Journal of Mathematical Analysis and Applications, 333(1), 311–328.
  DOI: [10.1016/j.jmaa.2006.10.078](https://doi.org/10.1016/j.jmaa.2006.10.078).
- **E. S. Gawlik, P. Mullen, D. Pavlov, J. E. Marsden, and M. Desbrun** (2011).
  *Geometric, Variational Discretization of Continuum Theories*.
  Physica D: Nonlinear Phenomena, 240, 1724–1760.
  DOI: [10.1016/j.physd.2011.07.011](https://doi.org/10.1016/j.physd.2011.07.011),
  arXiv: [1010.4851](https://arxiv.org/abs/1010.4851).

## Magnetohydrodynamics Models and Hamiltonian Structure

- **H. R. Strauss** (1976). *Nonlinear, three-dimensional magnetohydrodynamics of noncircular
  tokamaks*. The Physics of Fluids, 19(1), 134–140.
  DOI: [10.1063/1.861310](https://doi.org/10.1063/1.861310).
- **P. J. Morrison and J. M. Greene** (1980). *Noncanonical Hamiltonian Density Formulation
  of Hydrodynamics and Ideal Magnetohydrodynamics*. Physical Review Letters, 45(10), 790–794
  (Erratum: 48, 569, 1982).
  DOI: [10.1103/PhysRevLett.45.790](https://doi.org/10.1103/PhysRevLett.45.790).
- **P. J. Morrison and R. D. Hazeltine** (1984). *Hamiltonian formulation of reduced
  magnetohydrodynamics*. The Physics of Fluids, 27(4), 886–897.
  DOI: [10.1063/1.864718](https://doi.org/10.1063/1.864718).
- **T. J. Schep, F. Pegoraro, and B. N. Kuvshinov** (1994). *Generalized two-fluid theory of
  nonlinear magnetic structures*. Physics of Plasmas, 1(9), 2843–2852.
  DOI: [10.1063/1.870523](https://doi.org/10.1063/1.870523).
- **P. J. Morrison** (1998). *Hamiltonian description of the ideal fluid*.
  Reviews of Modern Physics, 70(2), 467–521.
  DOI: [10.1103/RevModPhys.70.467](https://doi.org/10.1103/RevModPhys.70.467).
- **M. Lingam, P. J. Morrison, and G. Miloshevich** (2015). *Remarkable connections between
  extended magnetohydrodynamics models*. Physics of Plasmas, 22, 072111.
  DOI: [10.1063/1.4926821](https://doi.org/10.1063/1.4926821),
  arXiv: [1504.08293](https://arxiv.org/abs/1504.08293).
- **J. E. Marsden and A. Weinstein** (1983). *Coadjoint orbits, vortices, and Clebsch
  variables for incompressible fluids*. Physica D: Nonlinear Phenomena, 7(1–3), 305–323.
  DOI: [10.1016/0167-2789(83)90134-3](https://doi.org/10.1016/0167-2789(83)90134-3).
- **D. D. Holm, J. E. Marsden, and T. S. Ratiu** (1998). *The Euler–Poincaré Equations and
  Semidirect Products with Applications to Continuum Theories*. Advances in Mathematics,
  137(1), 1–81.
  DOI: [10.1006/aima.1998.1721](https://doi.org/10.1006/aima.1998.1721).

## Structure-Preserving Spatial Discretization and Dissipation

- **A. Arakawa** (1966). *Computational Design for Long-Term Numerical Integration of the
  Equations of Fluid Motion: Two-Dimensional Incompressible Flow. Part I*.
  Journal of Computational Physics, 1(1), 119–143.
  DOI: [10.1016/0021-9991(66)90015-5](https://doi.org/10.1016/0021-9991(66)90015-5).
- **R. Salmon and L. D. Talley** (1989). *Generalizations of Arakawa's Jacobian*.
  Journal of Computational Physics, 83(2), 247–259.
  DOI: [10.1016/0021-9991(89)90118-6](https://doi.org/10.1016/0021-9991(89)90118-6).
- **A. Buffa, J. Rivas, G. Sangalli, and R. Vázquez** (2011). *Isogeometric Discrete
  Differential Forms in Three Dimensions*. SIAM Journal on Numerical Analysis, 49(2), 818–844.
  DOI: [10.1137/100786708](https://doi.org/10.1137/100786708).
- **A. M. Bloch, P. S. Krishnaprasad, J. E. Marsden, and T. S. Ratiu** (1996). *The
  Euler–Poincaré Equations and Double Bracket Dissipation*.
  Communications in Mathematical Physics, 175(1), 1–42.
  DOI: [10.1007/BF02101622](https://doi.org/10.1007/BF02101622).
- **F. Gay-Balmaz and D. D. Holm** (2013). *Selective decay by Casimir dissipation in fluids*.
  Nonlinearity, 26(2), 495–524.
  DOI: [10.1088/0951-7715/26/2/495](https://doi.org/10.1088/0951-7715/26/2/495),
  arXiv: [1206.2607](https://arxiv.org/abs/1206.2607).

## Time Integration, Solvers, and Preconditioning

- **E. Hairer, C. Lubich, and G. Wanner** (2006). *Geometric Numerical Integration:
  Structure-Preserving Algorithms for Ordinary Differential Equations* (2nd ed.).
  Springer Berlin Heidelberg. ISBN 978-3-540-30663-4.
  DOI: [10.1007/3-540-30666-8](https://doi.org/10.1007/3-540-30666-8).
- **O. Gonzalez** (1996). *Time Integration and Discrete Hamiltonian Systems*.
  Journal of Nonlinear Science, 6(5), 449–467.
  DOI: [10.1007/BF02440162](https://doi.org/10.1007/BF02440162).
- **R. I. McLachlan, G. R. W. Quispel, and N. Robidoux** (1999). *Geometric integration
  using discrete gradients*. Philosophical Transactions of the Royal Society of London.
  Series A: Mathematical, Physical and Engineering Sciences, 357(1754), 1021–1045.
  DOI: [10.1098/rsta.1999.0363](https://doi.org/10.1098/rsta.1999.0363).
- **L. Chacón, D. A. Knoll, and J. M. Finn** (2002). *An implicit, nonlinear reduced
  resistive MHD solver*. Journal of Computational Physics, 178(1), 15–36.
  DOI: [10.1006/jcph.2002.7015](https://doi.org/10.1006/jcph.2002.7015).
- **D. A. Knoll and D. E. Keyes** (2004). *Jacobian-free Newton–Krylov methods: a survey of
  approaches and applications*. Journal of Computational Physics, 193(2), 357–397.
  DOI: [10.1016/j.jcp.2003.08.010](https://doi.org/10.1016/j.jcp.2003.08.010).

## Tokamak Blob Models and Benchmarks

- **S. A. Orszag and C.-M. Tang** (1979). *Small-scale structure of two-dimensional
  magnetohydrodynamic turbulence*. Journal of Fluid Mechanics, 90(1), 129–143.
  DOI: [10.1017/S002211207900210X](https://doi.org/10.1017/S002211207900210X).
- **B. D. Dudson, M. V. Umansky, X. Q. Xu, P. B. Snyder, and H. R. Wilson** (2009).
  *BOUT++: A framework for parallel plasma fluid simulations*.
  Computer Physics Communications, 180(9), 1467–1480.
  DOI: [10.1016/j.cpc.2009.03.008](https://doi.org/10.1016/j.cpc.2009.03.008),
  arXiv: [0810.5757](https://arxiv.org/abs/0810.5757).
- **E. Franck, M. Hölzl, A. Lessig, and E. Sonnendrücker** (2015). *Energy conservation and
  numerical stability for the reduced MHD models of the non-linear JOREK code*.
  ESAIM: Mathematical Modelling and Numerical Analysis, 49(5), 1331–1365.
  DOI: [10.1051/m2an/2015014](https://doi.org/10.1051/m2an/2015014).
- **M. Hoelzl et al.** (2021). *The JOREK non-linear extended MHD code and applications to
  large-scale instabilities and their control in magnetically confined fusion plasmas*.
  Nuclear Fusion, 61, 065001.
  DOI: [10.1088/1741-4326/abf99f](https://doi.org/10.1088/1741-4326/abf99f).
- **V. Gopakumar, S. Pamela, L. Zanisi, Z. Li, A. Gray, D. Brennand, N. Bhatia,
  G. Stathopoulos, M. J. Kusner, M. P. Deisenroth, A. Anandkumar, the JOREK Team, and the
  MAST Team** (2024). *Plasma surrogate modelling using Fourier neural operators*.
  Nuclear Fusion, 64(5), 056025.
  DOI: [10.1088/1741-4326/ad313a](https://doi.org/10.1088/1741-4326/ad313a),
  arXiv: [2311.05967](https://arxiv.org/abs/2311.05967).

## Unpublished Manuscripts and Working Notes

- *Long-Time Prediction of Plasma Blob Dynamics by a Symplectic Neural Operator Based on the
  Lie–Poisson Structure* (unpublished manuscript). Source of the
  axisymmetric toroidal reduced MHD blob equations, weighted area form
  ``\omega = dR \wedge dZ / R``, Lie–Poisson and canonical Clebsch representations, positive
  semidefinite 4th-order viscosity block, and congruent density-scaled elliptic preconditioner
  discretized in [`ToroidalMHDPotential`](@ref), [`ToroidalMHDClebsch`](@ref),
  [`ToroidalMHDDissipation`](@ref), and [`ToroidalMHDPreconditioner`](@ref).
- **M. Kraus**. *Metriplectic Formulations of Toroidal Reduced Magnetohydrodynamics: Velocity,
  Potential, and Clebsch Representations* (unpublished working note). Develops the
  thermodynamic diagnosis and metriplectic analysis of the axisymmetric toroidal reduced MHD
  blob model across constrained velocity, potential/vorticity, and Clebsch representations.
