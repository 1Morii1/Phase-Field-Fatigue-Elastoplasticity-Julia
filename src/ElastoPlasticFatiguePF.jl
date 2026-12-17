module ElastoPlasticFatiguePF

using Gridap
using Gridap.Geometry
using Gridap.Geometry: get_node_coordinates, get_cell_coordinates
using Gridap.TensorValues
using Gridap.CellData
using Gridap.FESpaces
using Gridap.Algebra
using Gridap.Arrays: array_cache, getindex!
using GridapGmsh
using LinearAlgebra
using SparseArrays
using Statistics
using Printf
using Plots
using DelimitedFiles

# Avoid OpenBLAS thread contention inside CHOLMOD sparse Cholesky supernodes
function __init__()
    BLAS.set_num_threads(1)
end
BLAS.set_num_threads(1)

const ε = symmetric_gradient

include("materials.jl")
include("plasticity.jl")
include("energy.jl")
include("phasefield.jl")
include("solver.jl")
include("projection.jl")
include("visualization.jl")

export MaterialData, elastic_stiffness_2D,
       yield_stress, yield_stress_derivative, plastic_strain_energy,
       PlasticStateData, copy_plastic_state, copy_plastic_states!,
       elastic_stress_components_plane_strain, von_mises_eq_3d,
       effective_von_mises, return_mapping!,
       tensile_elastic_strain_energy, tensile_elastic_strain_energy_components,
       principal_strains_2D, update_history_variable,
       g_degradation,
       fatigue_degradation_threshold, fatigue_degradation_smooth,
       PhaseFieldCache, solve_phase_field,
       EquilibriumNonConvergenceError, DisplacementCache, anderson_step!,
       compute_stress!, compute_effective_von_mises,
       solve_displacement, solve_equilibrium,
       project_to_fe_space, array_to_fe_field,
       QPScalarField, QPTensor2DField,
       build_qp_info, qp_scalar_cellfield, qp_tensor_cellfield, qp_to_cell_mean,
       plot_cell_scalar_png, plot_mesh_png,
       track_crack_tip_x, track_crack_tip_y, write_state_vtk,
       ε

end # module
