"""
Structure-preserving magnetohydrodynamics models and solvers.
"""
module Magnetohydrodynamics

import ForwardDiff
import GeometricBase: invariants, integrate!, reset!, h5save, h5load
import GeometricSolvers
import HDF5
import LinearAlgebra
import PoissonSolvers
import Random
import SimpleSplines
import SparseArrays

export FieldSpace, MultiFieldSpace, FieldLayout
export dynamical_fields, algebraic_fields, field_view
export CyclicBracket, RawBracket
export bracket!, bracket, bracket_jvp!, bracket_jvp, trilinear_form
export AbstractFieldModel, ReducedMHD, IdealMHD, InertialMHD, ToroidalMHDPotential,
       ToroidalMHDClebsch, MetriplecticMHDPotential, MetriplecticMHDVelocity,
       MetriplecticMHDClebsch, MetriplecticMHDAugmentedClebsch
export AbstractDissipation, DoubleBracketDissipation, ToroidalMHDDissipation,
       AbstractMetriplecticDissipation, CompositeDissipation,
       JorekViscosity, NewtonianViscosity, OnsagerDiffusion,
       MetriplecticDoubleBracket, GlobalRelaxation, StateDependentClosure,
       ConvexDissipationPotential
export field_space, layout, state_length, has_gauge
export mass_apply!, residual!, jvp!, project_constraints!, leray_project!
export time_reversal, time_reversal!, logmean, dg_internal_energy
export invariants, verify_structure, reconstruct_potential, momentum_map,
       reinitialize_labels!
export AbstractTimeIntegrator, ImplicitMidpoint, GaussLegendreRK, DiscreteGradient,
       MetriplecticStrangSplitting, stages
export viscous_substep!, logmean_heat_step!, LogMeanHeatWorkspace,
       dual_mass_heat_step!, DualMassHeatWorkspace
export AbstractPredictor, PreviousState, LinearExtrapolation, HermiteExtrapolation
export IntegratorCache, init_integrator, step!, reset!, integrate!
export ChaconPreconditioner, IdealMHDPreconditioner, InertialMHDPreconditioner,
       ToroidalMHDPreconditioner, MetriplecticMHDPreconditioner
export project_l2, project_initial_condition
export orszag_tang, alfven_wave, island_coalescence, current_sheet
export collisionless_reconnection, lamb_dipole, loop_advection
export alfven_wave_ideal_mhd, orszag_tang_ideal_mhd
export loop_advection_ideal_mhd, current_sheet_ideal_mhd
export reconnection_inertial_mhd, blob_toroidal_mhd, multi_blob_toroidal_mhd,
       blob_metriplectic_mhd, multi_blob_metriplectic_mhd
export RMHDCheckpoint, h5save, h5load
export plot_fields, plot_invariants, plot_reconnection_growth

include("fields/field_space.jl")
include("fields/multi_field.jl")
include("fields/bracket.jl")
include("models/abstract_model.jl")
include("models/double_bracket.jl")
include("models/rmhd.jl")
include("integrators/predictors.jl")
include("integrators/midpoint.jl")
include("integrators/gauss_rk.jl")
include("integrators/discrete_gradient.jl")
include("solvers/chacon_preconditioner.jl")
include("problems/benchmarks.jl")
include("models/derham_mhd.jl")
include("models/ideal_mhd.jl")
include("models/inertial_mhd.jl")
include("models/toroidal_dissipation.jl")
include("solvers/elliptic_pcg.jl")
include("models/toroidal_mhd.jl")
include("solvers/toroidal_preconditioner.jl")
include("models/thermodynamics.jl")
include("models/metriplectic_mhd.jl")
include("models/metriplectic_dissipation.jl")
include("models/metriplectic_relaxation.jl")
include("models/metriplectic_clebsch_mhd.jl")
include("solvers/metriplectic_preconditioner.jl")
include("models/metriplectic_velocity_mhd.jl")
include("integrators/positivity_solvers.jl")
include("integrators/metriplectic_splitting.jl")
include("io.jl")
include("plots.jl")

end
