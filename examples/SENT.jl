#!/usr/bin/env julia
# ============================================================================
# SENT specimen -- baseline fatigue crack growth
# Reproduces Section 4.2 / Table 2 / Fig. 8 & Fig. 9 of Article.pdf.
#
# Environment overrides (optional):
#   SENT_CYCLES=<n>   number of cycles            (default: 800)
#   SENT_HFINE=<x>    crack-path element size     (default: 0.005 mm)
#   SENT_OUT=<dir>    output directory            (default: results_SENT)
#   SENT_SNAP=list    comma-separated snapshots   (default: 200,450,650)
# ============================================================================

using Gmsh: gmsh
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
using Statistics
using Printf
ENV["GKSwstype"] = "100"
using Plots; gr(show=false)
using DelimitedFiles

using ElastoPlasticFatiguePF

# ============================================================================
# Parameters (Section 4.2, Table 2)
# ============================================================================

# Geometry [mm]
const W  = 1.0        # specimen width
const H  = 1.0        # specimen height
const a0 = 0.5        # initial crack length

# Material (Table 2)
const mat = MaterialData(210000.0, 0.3, 440.0, 0.1)
const C_tensor = elastic_stiffness_2D(mat)

# Phase-field / fatigue (Table 2)
const l0         = 0.02     # regularisation length [mm]
const Gc         = 2.7      # fracture toughness [N/mm]
const αT         = 11.25    # fatigue threshold [N/mm^2]
const η_stab     = 1e-6     # residual stiffness
const η_plastic  = 1.0      # Taylor--Quinney weight β

# Loading (Section 4.2)
const u_max  = 0.001   # displacement amplitude [mm]
const R_load = 0.0     # load ratio
const u_min  = R_load * u_max

# Cycling & solver
const N_CYCLES          = parse(Int, get(ENV, "SENT_CYCLES", "800"))
const N_STEPS_PER_CYCLE = 20
const max_stagger       = 10
const stagger_tol       = 1e-3
const n_picard          = 100
const picard_tol        = 1e-4
const aa_depth          = 5

# Mesh
const h_fine   = parse(Float64, get(ENV, "SENT_HFINE", "0.005"))
const h_coarse = 0.05

# Output
const OUTPUT_DIR     = get(ENV, "SENT_OUT", "results_SENT")
const ENABLE_PNG     = true
const SAVE_PNG_EVERY = 10
const PNG_DPI        = 110
const FORCE_GC_EVERY = 20
const SNAP_CYCLES    = Tuple(parse.(Int, split(get(ENV, "SENT_SNAP", "200,450,650"), ",")))

# ============================================================================
# Mesh generation (with 0D boundary endpoints tagged for GridapGmsh)
# ============================================================================

function create_mesh()
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("SENT")

    y_crack = H / 2.0
    CH = h_fine

    gmsh.model.geo.addPoint(0.0, 0.0, 0.0, h_coarse, 1)
    gmsh.model.geo.addPoint(W, 0.0, 0.0, h_coarse, 2)
    gmsh.model.geo.addPoint(W, H/2, 0.0, h_coarse, 22)
    gmsh.model.geo.addPoint(W, H, 0.0, h_coarse, 3)
    gmsh.model.geo.addPoint(0.0, H, 0.0, h_coarse, 4)
    gmsh.model.geo.addPoint(0.0, y_crack + 0.5*CH, 0.0, h_coarse, 5)
    gmsh.model.geo.addPoint(a0 - CH, y_crack + 0.5*CH, 0.0, h_fine, 6)
    gmsh.model.geo.addPoint(a0, y_crack, 0.0, h_fine, 7)
    gmsh.model.geo.addPoint(a0 - CH, y_crack - 0.5*CH, 0.0, h_fine, 8)
    gmsh.model.geo.addPoint(0.0, y_crack - 0.5*CH, 0.0, h_coarse, 9)

    gmsh.model.geo.addLine(1, 2, 1)
    gmsh.model.geo.addLine(2, 22, 11)
    gmsh.model.geo.addLine(22, 3, 2)
    gmsh.model.geo.addLine(3, 4, 3)
    gmsh.model.geo.addLine(4, 5, 4)
    gmsh.model.geo.addLine(5, 6, 5)
    gmsh.model.geo.addLine(6, 7, 6)
    gmsh.model.geo.addLine(7, 8, 7)
    gmsh.model.geo.addLine(8, 9, 8)
    gmsh.model.geo.addLine(9, 1, 9)

    gmsh.model.geo.addCurveLoop([1, 11, 2, 3, 4, 5, 6, 7, 8, 9], 1)
    gmsh.model.geo.addPlaneSurface([1], 1)
    gmsh.model.geo.synchronize()

    gmsh.model.addPhysicalGroup(2, [1], 1)
    gmsh.model.setPhysicalName(2, 1, "Domain")
    gmsh.model.addPhysicalGroup(1, [1], 1)
    gmsh.model.setPhysicalName(1, 1, "bottom")
    gmsh.model.addPhysicalGroup(0, [1, 2], 11)
    gmsh.model.setPhysicalName(0, 11, "bottom_pts")
    gmsh.model.addPhysicalGroup(1, [3], 2)
    gmsh.model.setPhysicalName(1, 2, "top")
    gmsh.model.addPhysicalGroup(0, [3, 4], 12)
    gmsh.model.setPhysicalName(0, 12, "top_pts")

    gmsh.model.mesh.field.add("Box", 1)
    gmsh.model.mesh.field.setNumber(1, "VIn", h_fine)
    gmsh.model.mesh.field.setNumber(1, "VOut", h_coarse)
    gmsh.model.mesh.field.setNumber(1, "XMin", a0 - 0.1)
    gmsh.model.mesh.field.setNumber(1, "XMax", W)
    gmsh.model.mesh.field.setNumber(1, "YMin", y_crack - 0.2)
    gmsh.model.mesh.field.setNumber(1, "YMax", y_crack + 0.2)

    gmsh.model.mesh.field.setAsBackgroundMesh(1)
    gmsh.model.mesh.generate(2)

    mesh_file = joinpath(OUTPUT_DIR, "mesh.msh")
    gmsh.write(mesh_file)
    gmsh.finalize()
    return mesh_file
end

# ============================================================================
# Simulation driver
# ============================================================================

function run_simulation()
    mkpath(OUTPUT_DIR)
    println("\n" * "="^70)
    println("  SENT baseline -- Section 4.2 / Fig. 8-9")
    println("="^70)

    mesh_file = create_mesh()
    model = GmshDiscreteModel(mesh_file)
    labels = get_face_labeling(model)
    add_tag_from_tags!(labels, "bottom_all", ["bottom", "bottom_pts"])
    add_tag_from_tags!(labels, "top_all",    ["top",    "top_pts"])

    Ω  = Triangulation(model)
    @assert num_cell_dims(Ω) == 2 && num_cells(Ω) > 0 "Mesh generation produced no 2D triangles"
    dΩ = Measure(Ω, 2)

    reffe_u = ReferenceFE(lagrangian, VectorValue{2,Float64}, 1)
    V_u = TestFESpace(model, reffe_u, conformity=:H1,
                      dirichlet_tags=["bottom_all", "top_all"],
                      dirichlet_masks=[(true, true), (false, true)])
    u_bottom(x) = VectorValue(0.0, 0.0)
    u_top(x, u) = VectorValue(0.0, u)
    U_u = TrialFESpace(V_u, [u_bottom, x -> u_top(x, u_min)])

    reffe_s = ReferenceFE(lagrangian, Float64, 1)
    V_s = TestFESpace(model, reffe_s, conformity=:H1)
    U_s = TrialFESpace(V_s)

    V_dg0 = FESpace(model, ReferenceFE(lagrangian, Float64, 0), conformity=:L2)

    u_cache = DisplacementCache(U_u, V_u)
    s_cache = PhaseFieldCache(U_s, V_s)

    quad_cache        = CellQuadrature(Ω, 2)
    cell_points_cache = get_cell_points(quad_cache)

    n_cells = num_cells(Ω)
    println("  Nodes: $(num_vertices(model)), Elements: $(n_cells)")
    flush(stdout)

    # State initialisation
    plastic_states = [PlasticStateData() for _ in 1:n_cells]
    H_arr   = zeros(Float64, n_cells)
    H_trial = zeros(Float64, n_cells)
    ᾱ_acc   = zeros(Float64, n_cells)
    ᾱ_trial = zeros(Float64, n_cells)
    f_trial = ones(Float64, n_cells)
    α_prev  = zeros(Float64, n_cells)
    α_trial = zeros(Float64, n_cells)
    ψ_total = zeros(Float64, n_cells)

    sh = interpolate_everywhere(x -> 0.0, U_s)
    uh = zero(U_u)

    cycle_history = Int[]
    a_history     = Float64[]
    da_history    = Float64[]

    n_half       = N_STEPS_PER_CYCLE ÷ 2
    load_steps   = range(u_min, u_max, length=n_half + 1)[2:end]
    unload_steps = range(u_max, u_min, length=n_half + 1)[2:end]
    cycle_steps  = vcat(collect(load_steps), collect(unload_steps))

    cell_coords = get_cell_coordinates(Ω)
    println("  Starting fatigue cycling ($(N_CYCLES) cycles, $(length(cycle_steps)) substeps/cycle)...")
    flush(stdout)

    # Solve one load substep with transactional rollback and automatic bisection
    function advance_substep!(u_from::Float64, u_to::Float64, depth::Int = 0)
        U_cur = TrialFESpace(V_u, [u_bottom, x -> u_top(x, u_to)])
        step_plastic  = [copy_plastic_state(ps) for ps in plastic_states]
        H_snap        = copy(H_arr)
        ᾱ_snap        = copy(ᾱ_acc)
        α_prev_snap   = copy(α_prev)
        sh_step_start = sh
        uh_step_start = uh

        function rollback_step!()
            copy_plastic_states!(plastic_states, step_plastic)
            copyto!(H_arr, H_snap)
            copyto!(ᾱ_acc, ᾱ_snap)
            copyto!(α_prev, α_prev_snap)
            sh = sh_step_start
            uh = uh_step_start
        end

        try
            stagger_converged = false
            last_res = Inf
            for _ in 1:max_stagger
                copy_plastic_states!(plastic_states, step_plastic)

                uh = solve_equilibrium(sh, plastic_states, V_u, U_cur, dΩ, Ω, uh,
                                       cell_points_cache, mat, C_tensor, η_stab;
                                       max_picard=n_picard, picard_tol=picard_tol,
                                       aa_depth=aa_depth, strict=true, cache=u_cache)

                ε_qp = evaluate(ε(uh), cell_points_cache)
                s_qp = evaluate(sh, cell_points_cache)
                cε = array_cache(ε_qp)
                cs = array_cache(s_qp)

                for i in 1:n_cells
                    ε_cell = getindex!(cε, ε_qp, i)[1]
                    ψ_p = plastic_strain_energy(mat, plastic_states[i].εp_eq)
                    ψ_e = tensile_elastic_strain_energy(ε_cell, plastic_states[i], mat)
                    ψ_total[i] = ψ_e + η_plastic * ψ_p
                    H_trial[i] = max(H_arr[i], ψ_total[i])

                    s_qps  = getindex!(cs, s_qp, i)
                    g_mean = 0.0
                    nqp    = length(s_qps)
                    @inbounds for q in 1:nqp
                        g_mean += g_degradation(clamp(Float64(s_qps[q]), 0.0, 1.0), η_stab)
                    end
                    gs = g_mean / max(nqp, 1)
                    αi = gs * ψ_total[i]
                    α_trial[i] = αi
                    ᾱ_t = ᾱ_acc[i] + max(αi - α_prev[i], 0.0)
                    ᾱ_trial[i] = ᾱ_t
                    f_trial[i] = fatigue_degradation_threshold(ᾱ_t, αT)
                end

                H_field = FEFunction(V_dg0, H_trial)
                f_field = FEFunction(V_dg0, f_trial)
                sh_new  = solve_phase_field(sh_step_start, H_field, nothing, V_s, U_s, dΩ;
                                            Gc=Gc, l0=l0, αT=αT,
                                            cache=s_cache, H_key=H_trial, f_key=f_trial,
                                            f_field=f_field)

                last_res = norm(get_free_dof_values(sh_new) - get_free_dof_values(sh)) /
                           (norm(get_free_dof_values(sh_new)) + 1e-10)
                sh = sh_new
                if last_res < stagger_tol
                    stagger_converged = true
                    break
                end
            end

            stagger_converged || throw(StaggerNonConvergenceError(last_res, max_stagger))

            # Commit fatigue increment using the converged phase field sh
            s_qp_end = evaluate(sh, cell_points_cache)
            cs_end   = array_cache(s_qp_end)
            for i in 1:n_cells
                s_qps  = getindex!(cs_end, s_qp_end, i)
                g_mean = 0.0
                nqp    = length(s_qps)
                @inbounds for q in 1:nqp
                    g_mean += g_degradation(clamp(Float64(s_qps[q]), 0.0, 1.0), η_stab)
                end
                αi = (g_mean / max(nqp, 1)) * ψ_total[i]
                α_trial[i] = αi
                ᾱ_trial[i] = ᾱ_acc[i] + max(αi - α_prev[i], 0.0)
            end

            copyto!(H_arr, H_trial)
            copyto!(ᾱ_acc, ᾱ_trial)
            copyto!(α_prev, α_trial)
        catch e
            rollback_step!()
            if (e isa EquilibriumNonConvergenceError || e isa StaggerNonConvergenceError) && depth < 4
                @warn "SENT substep ($(u_from) -> $(u_to)) did not converge ($(typeof(e))); bisecting (depth=$(depth + 1))"
                u_mid = 0.5 * (u_from + u_to)
                try
                    advance_substep!(u_from, u_mid, depth + 1)
                    advance_substep!(u_mid, u_to, depth + 1)
                catch e2
                    rollback_step!()
                    rethrow(e2)
                end
            else
                rethrow(e)
            end
        end
    end

    current_cycle = 0
    u_last = u_min
    for cur in 1:N_CYCLES
        current_cycle = cur
        t0 = time()

        for u_val in cycle_steps
            advance_substep!(u_last, u_val)
            u_last = u_val
        end

        a_current = track_crack_tip_x(sh, Ω, a0, H/2.0, l0)
        Δa = a_current - a0
        push!(cycle_history, cur)
        push!(a_history, a_current)
        push!(da_history, Δa)

        if cur == 1 || cur % 10 == 0 || cur in SNAP_CYCLES || cur == N_CYCLES
            max_s = maximum(get_free_dof_values(sh))
            @printf("  N=%4d  max(s)=%.4f  max(ᾱ)=%.3f  a=%.4f mm  Δa=%.4f mm  (%.1fs)\n",
                    cur, max_s, maximum(ᾱ_acc), a_current, Δa, time() - t0)
            flush(stdout)
        end

        if ENABLE_PNG && (cur % SAVE_PNG_EVERY == 0 || cur in SNAP_CYCLES)
            s_at = evaluate(sh, cell_points_cache)
            cs = array_cache(s_at)
            s_cell_vals = [mean(clamp.(Float64.(getindex!(cs, s_at, i)), 0.0, 1.0)) for i in 1:n_cells]
            cycle_str = lpad(cur, 6, '0')
            plot_cell_scalar_png(cell_coords, s_cell_vals;
                title="SENT Damage | N=$(cur), a=$(round(a_current, digits=3)) mm",
                out_file=joinpath(OUTPUT_DIR, "damage_N$(cycle_str).png"),
                dpi=PNG_DPI, cmap=:jet, vmin=0.0, vmax=1.0)
        end

        if cur % 10 == 0 || cur in SNAP_CYCLES
            cycle_str = lpad(cur, 6, '0')
            epspeq_cf  = CellField([ps.εp_eq for ps in plastic_states], Ω)
            psip_cf    = CellField([plastic_strain_energy(mat, ps.εp_eq) for ps in plastic_states], Ω)
            sigmaeq_cf = CellField(compute_effective_von_mises(uh, plastic_states, mat, Ω, cell_points_cache), Ω)
            αbar_cf    = CellField(copy(ᾱ_acc), Ω)
            write_state_vtk(Ω, joinpath(OUTPUT_DIR, "result_N$(cycle_str)");
                            d=sh, u=uh, epspeq=epspeq_cf, psip=psip_cf,
                            sigmaeq=sigmaeq_cf, alpha_bar=αbar_cf, nsubcells=2)
        end

        cur % FORCE_GC_EVERY == 0 && GC.gc(false)
        Δa > 0.4 && break
    end

    if !isempty(cycle_history)
        writedlm(joinpath(OUTPUT_DIR, "data.csv"),
                 hcat(cycle_history, a_history, da_history), ',')
        println("  Done: $(current_cycle) cycles, a=$(round(a_history[end], digits=4)) mm, Δa=$(round(da_history[end], digits=4)) mm")
    end
    return cycle_history, a_history, da_history
end

# ============================================================================
# Entry point
# ============================================================================

function main()
    cycles, a_vals, _ = run_simulation()
    if !isempty(cycles)
        p = plot(cycles, a_vals,
                 xlabel="Number of cycles N",
                 ylabel="Crack length a (mm)",
                 title="SENT Fatigue Crack Growth",
                 label="Simulation", linewidth=2, grid=true,
                 size=(800, 600), dpi=300)
        savefig(p, joinpath(OUTPUT_DIR, "crack_growth.png"))
    end
end

main()
