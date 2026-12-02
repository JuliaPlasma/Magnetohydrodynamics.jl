"""
Structure-preserving magnetohydrodynamics models and solvers.
"""
module Magnetohydrodynamics

import GeometricBase: invariants, integrate!, reset!, h5save, h5load
import GeometricSolvers
import HDF5
import LinearAlgebra
import PoissonSolvers
import SimpleSplines
import SparseArrays

export FieldSpace, MultiFieldSpace, FieldLayout
export dynamical_fields, algebraic_fields, field_view
export CyclicBracket, RawBracket
export bracket!, bracket, bracket_jvp!, bracket_jvp, trilinear_form
export AbstractFieldModel, ReducedMHD
export AbstractDissipation, DoubleBracketDissipation
export field_space, layout, state_length, has_gauge
export mass_apply!, residual!, jvp!, project_constraints!
export invariants, verify_structure
export AbstractTimeIntegrator, ImplicitMidpoint, GaussLegendreRK, stages
export AbstractPredictor, PreviousState, LinearExtrapolation, HermiteExtrapolation
export IntegratorCache, init_integrator, step!, reset!, integrate!
export ChaconPreconditioner
export project_l2, project_initial_condition
export orszag_tang, alfven_wave, island_coalescence, current_sheet
export collisionless_reconnection, lamb_dipole, loop_advection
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
include("solvers/chacon_preconditioner.jl")
include("problems/benchmarks.jl")
include("io.jl")
include("plots.jl")

end
