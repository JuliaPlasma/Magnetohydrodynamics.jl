"""
Structure-preserving magnetohydrodynamics models and solvers.
"""
module Magnetohydrodynamics

import GeometricBase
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

include("fields/field_space.jl")
include("fields/multi_field.jl")
include("fields/bracket.jl")

end
