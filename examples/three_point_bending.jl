#!/usr/bin/env julia
# ============================================================================
# Three-point bending (SENB / 3PB) fatigue specimen
# Reproduces Section 4.4 / Fig. 13 & Fig. 14 of Article.pdf.
#
# Environment overrides (optional):
#   TPB_CYCLES=<n>   number of cycles            (default: 350)
#   TPB_HFINE=<x>    crack-path element size     (default: 0.08 mm)
#   TPB_HSUP=<x>     support element size        (default: 0.25 mm)
#   TPB_OUT=<dir>    output directory            (default: results_3PB)
#   TPB_SNAP=list    comma-separated snapshots   (default: 50,150,250,350)
# ============================================================================

using Gmsh: gmsh
using Gridap, Gridap.Geometry, Gridap.TensorValues, Gridap.CellData
using Gridap.FESpaces, Gridap.Algebra
using Gridap.Geometry: get_node_coordinates, get_cell_coordinates
using GridapGmsh, LinearAlgebra, Statistics, Printf
ENV["GKSwstype"] = "100"
using Plots; gr(show=false)
using DelimitedFiles

include(joinpath(@__DIR__, "..", "src", "ElastoPlasticFatiguePF.jl"))
using .ElastoPlasticFatiguePF

# ============================================================================
# Parameters (Section 4.4)
# ============================================================================
const W = 50.0;  const H_beam = 10.0
const x_support_L = 10.0; const x_support_R = 40.0; const x_load = 25.0
const support_halfwidth = 0.5; const load_halfwidth = 0.5
const notch_depth = 1.0; const notch_halfwidth = 0.05

const mat = MaterialData(210000.0, 0.3, 440.0, 0.1)
const C_tensor = elastic_stiffness_2D(mat)

const l0 = 0.1; const Gc = 2.7; const αT = 2.25
const η_stab = 1e-8; const η_plastic = 1.0

const u_max = 0.02; const R_load = 0.0; const u_min = R_load * u_max

const N_CYCLES = parse(Int, get(ENV, "TPB_CYCLES", "350"))
const N_STEPS_PER_CYCLE = 20
const max_stagger = 10; const stagger_tol = 1e-3
const n_picard = 50; const picard_tol = 1e-4
const h_fine = parse(Float64, get(ENV, "TPB_HFINE", "0.08"))
const h_coarse = 1.0
const h_sup = parse(Float64, get(ENV, "TPB_HSUP", "0.25"))
const OUTPUT_DIR = get(ENV, "TPB_OUT", "results_3PB")
const FORCE_GC_EVERY = 20
const SNAP_CYCLES = Tuple(parse.(Int, split(get(ENV, "TPB_SNAP", "50,150,250,350"), ",")))

# ============================================================================
# Mesh (with 0D boundary endpoints tagged for GridapGmsh)
# ============================================================================
function create_mesh()
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("3PB")

    p1    = gmsh.model.geo.addPoint(0, 0, 0, h_coarse)
    p_s1a = gmsh.model.geo.addPoint(x_support_L - support_halfwidth, 0, 0, h_sup)
    p_s1b = gmsh.model.geo.addPoint(x_support_L + support_halfwidth, 0, 0, h_sup)
    p2    = gmsh.model.geo.addPoint(x_load - notch_halfwidth, 0, 0, h_fine)
    p3    = gmsh.model.geo.addPoint(x_load - notch_halfwidth, notch_depth, 0, h_fine)
    p4    = gmsh.model.geo.addPoint(x_load + notch_halfwidth, notch_depth, 0, h_fine)
    p5    = gmsh.model.geo.addPoint(x_load + notch_halfwidth, 0, 0, h_fine)
    p_s2a = gmsh.model.geo.addPoint(x_support_R - support_halfwidth, 0, 0, h_sup)
    p_s2b = gmsh.model.geo.addPoint(x_support_R + support_halfwidth, 0, 0, h_sup)
    p6    = gmsh.model.geo.addPoint(W, 0, 0, h_coarse)
    p7    = gmsh.model.geo.addPoint(W, H_beam, 0, h_coarse)
    p8    = gmsh.model.geo.addPoint(x_load + load_halfwidth, H_beam, 0, h_fine)
    p9    = gmsh.model.geo.addPoint(x_load - load_halfwidth, H_beam, 0, h_fine)
    p10   = gmsh.model.geo.addPoint(0, H_beam, 0, h_coarse)

    l1a = gmsh.model.geo.addLine(p1, p_s1a)
    l1b = gmsh.model.geo.addLine(p_s1a, p_s1b)
    l1c = gmsh.model.geo.addLine(p_s1b, p2)
    l2  = gmsh.model.geo.addLine(p2, p3)
    l3  = gmsh.model.geo.addLine(p3, p4)
    l4  = gmsh.model.geo.addLine(p4, p5)
    l5a = gmsh.model.geo.addLine(p5, p_s2a)
    l5b = gmsh.model.geo.addLine(p_s2a, p_s2b)
    l5c = gmsh.model.geo.addLine(p_s2b, p6)
    l6  = gmsh.model.geo.addLine(p6, p7)
    l7  = gmsh.model.geo.addLine(p7, p8)
    l8  = gmsh.model.geo.addLine(p8, p9)
    l9  = gmsh.model.geo.addLine(p9, p10)
    l10 = gmsh.model.geo.addLine(p10, p1)

    cl = gmsh.model.geo.addCurveLoop([l1a, l1b, l1c, l2, l3, l4, l5a, l5b, l5c, l6, l7, l8, l9, l10])
    sf = gmsh.model.geo.addPlaneSurface([cl])
    gmsh.model.geo.synchronize()

    gmsh.model.addPhysicalGroup(2, [sf], 1)
    gmsh.model.setPhysicalName(2, 1, "Domain")
    gmsh.model.addPhysicalGroup(1, [l1b], 1)
    gmsh.model.setPhysicalName(1, 1, "support_left")
    gmsh.model.addPhysicalGroup(0, [p_s1a, p_s1b], 11)
    gmsh.model.setPhysicalName(0, 11, "support_left_pts")
    gmsh.model.addPhysicalGroup(1, [l5b], 2)
    gmsh.model.setPhysicalName(1, 2, "support_right")
    gmsh.model.addPhysicalGroup(0, [p_s2a, p_s2b], 12)
    gmsh.model.setPhysicalName(0, 12, "support_right_pts")
    gmsh.model.addPhysicalGroup(1, [l8], 3)
    gmsh.model.setPhysicalName(1, 3, "load_top")
    gmsh.model.addPhysicalGroup(0, [p8, p9], 13)
    gmsh.model.setPhysicalName(0, 13, "load_top_pts")
    gmsh.model.addPhysicalGroup(1, [l7, l9], 4)
    gmsh.model.setPhysicalName(1, 4, "top_side")

    gmsh.model.mesh.field.add("Box", 1)
    gmsh.model.mesh.field.setNumber(1, "VIn", h_fine)
    gmsh.model.mesh.field.setNumber(1, "VOut", h_coarse)
    gmsh.model.mesh.field.setNumber(1, "XMin", x_load - 3.0)
    gmsh.model.mesh.field.setNumber(1, "XMax", x_load + 3.0)
    gmsh.model.mesh.field.setNumber(1, "YMin", 0.0)
    gmsh.model.mesh.field.setNumber(1, "YMax", H_beam)
    gmsh.model.mesh.field.setAsBackgroundMesh(1)
    gmsh.model.mesh.generate(2)

    mf = joinpath(OUTPUT_DIR, "mesh.msh"); gmsh.write(mf); gmsh.finalize()
    return mf
end

# ============================================================================
# Simulation driver
# ============================================================================
function run_simulation()
    mkpath(OUTPUT_DIR)
    println("\n" * "="^70)
    println("  Three-point bending (SENB) -- Section 4.4 / Fig. 13-14")
    println("="^70)

    mesh_file = create_mesh()
    model = GmshDiscreteModel(mesh_file)
    labels = get_face_labeling(model)
    add_tag_from_tags!(labels, "support_left_all",  ["support_left",  "support_left_pts"])
    add_tag_from_tags!(labels, "support_right_all", ["support_right", "support_right_pts"])
    add_tag_from_tags!(labels, "load_top_all",      ["load_top",      "load_top_pts"])

    Ω = Triangulation(model)
    @assert num_cell_dims(Ω) == 2 && num_cells(Ω) > 0 "Mesh generation produced no 2D triangles"
    dΩ = Measure(Ω, 2)

    reffe_u = ReferenceFE(lagrangian, VectorValue{2,Float64}, 1)
    V_u = TestFESpace(model, reffe_u, conformity=:H1,
                      dirichlet_tags=["support_left_all", "support_right_all", "load_top_all"],
                      dirichlet_masks=[(true, true), (false, true), (false, true)])

    V_s = TestFESpace(model, ReferenceFE(lagrangian, Float64, 1), conformity=:H1)
    U_s = TrialFESpace(V_s)
    V_dg0 = FESpace(model, ReferenceFE(lagrangian, Float64, 0), conformity=:L2)
    V_L2  = FESpace(model, ReferenceFE(lagrangian, Float64, 1), conformity=:L2)

    qc = CellQuadrature(Ω, 2); cpc = get_cell_points(qc)
    n_cells = num_cells(Ω)
    println("  Nodes: $(num_vertices(model)), Elements: $(n_cells)")
    flush(stdout)

    plastic_states     = [PlasticStateData() for _ in 1:n_cells]
    plastic_step_start = [PlasticStateData() for _ in 1:n_cells]
    H_arr   = zeros(Float64, n_cells)
    H_trial = zeros(Float64, n_cells)
    ᾱ_acc   = zeros(Float64, n_cells)
    ᾱ_trial = zeros(Float64, n_cells)
    α_prev  = zeros(Float64, n_cells)
    α_trial = zeros(Float64, n_cells)
    ψ_t     = zeros(Float64, n_cells)

    sh = interpolate_everywhere(x -> 0.0, U_s)
    u_bot(x)     = VectorValue(0.0, 0.0)
    u_load(x, u) = VectorValue(0.0, -u)

    U_u = TrialFESpace(V_u, [u_bot, u_bot, x -> u_load(x, u_min)])
    uh = zero(U_u)

    n_half = N_STEPS_PER_CYCLE ÷ 2
    load_steps   = range(u_min, u_max, length=n_half + 1)[2:end]
    unload_steps = range(u_max, u_min, length=n_half + 1)[2:end]
    cycle_steps  = vcat(collect(load_steps), collect(unload_steps))
    cycle_hist = Int[]; a_hist = Float64[]; da_hist = Float64[]

    cell_coords = get_cell_coordinates(Ω)
    println("  Starting fatigue cycling ($(N_CYCLES) cycles, $(length(cycle_steps)) substeps/cycle)...")
    flush(stdout)

    for cur in 1:N_CYCLES
        t0 = time()
        for uv in cycle_steps
            U_u = TrialFESpace(V_u, [u_bot, u_bot, x -> u_load(x, uv)])
            copy_plastic_states!(plastic_step_start, plastic_states)
            sh_step_start = sh

            # ---- Coupled staggered (u, d) loop with full step-start rollback ----
            for _ in 1:max_stagger
                copy_plastic_states!(plastic_states, plastic_step_start)

                uh = solve_equilibrium(sh, plastic_states, V_u, U_u, dΩ, Ω,
                                       uh, cpc, mat, C_tensor, η_stab;
                                       max_picard=n_picard, picard_tol=picard_tol)

                ε_qp = evaluate(ε(uh), cpc)
                s_qp = evaluate(sh, cpc)
                for i in 1:n_cells
                    ψp = plastic_strain_energy(mat, plastic_states[i].εp_eq)
                    ψe = tensile_elastic_strain_energy(ε_qp[i][1], plastic_states[i], mat)
                    ψ_t[i]     = ψe + η_plastic * ψp
                    H_trial[i] = max(H_arr[i], ψ_t[i])

                    s_qps = s_qp[i]
                    s_mean = 0.0
                    nqp = length(s_qps)
                    @inbounds for q in 1:nqp
                        s_mean += clamp(Float64(s_qps[q]), 0.0, 1.0)
                    end
                    s_cell = s_mean / max(nqp, 1)
                    gs = (1.0 - s_cell)^2 + η_stab
                    αi = gs * ψ_t[i]
                    α_trial[i] = αi
                    ᾱ_trial[i] = ᾱ_acc[i] + max(αi - α_prev[i], 0.0)
                end

                Hf = array_to_fe_field(H_trial, V_dg0, V_L2, dΩ)
                af = array_to_fe_field(ᾱ_trial, V_dg0, V_L2, dΩ)
                sh_new = solve_phase_field(sh_step_start, Hf, af, V_s, U_s, dΩ;
                                           Gc=Gc, l0=l0, αT=αT,
                                           fatigue_func=fatigue_degradation_threshold)
                res = norm(get_free_dof_values(sh_new) - get_free_dof_values(sh)) /
                      (norm(get_free_dof_values(sh_new)) + 1e-10)
                sh = sh_new
                res < stagger_tol && break
            end

            # Commit converged substep state once
            copyto!(H_arr, H_trial)
            copyto!(ᾱ_acc, ᾱ_trial)
            copyto!(α_prev, α_trial)
        end

        a_total = track_crack_tip_y(sh, Ω, notch_depth, x_load, l0)
        push!(cycle_hist, cur); push!(a_hist, a_total); push!(da_hist, a_total - notch_depth)

        if cur in SNAP_CYCLES
            s_at = evaluate(sh, cpc)
            s_cell = [mean(clamp.(Float64.(s_at[i]), 0.0, 1.0)) for i in 1:n_cells]
            plot_cell_scalar_png(cell_coords, s_cell;
                title="Three-point bending | N=$(cur), a=$(round(a_total, digits=3)) mm",
                out_file=joinpath(OUTPUT_DIR, "damage_N$(lpad(cur,4,'0')).png"),
                dpi=220, cmap=:jet, vmin=0.0, vmax=1.0)
            epspeq_cf  = CellField([ps.εp_eq for ps in plastic_states], Ω)
            psip_cf    = CellField([plastic_strain_energy(mat, ps.εp_eq) for ps in plastic_states], Ω)
            sigmaeq_cf = CellField(compute_effective_von_mises(uh, plastic_states, mat, Ω, cpc), Ω)
            αbar_cf    = CellField(copy(ᾱ_acc), Ω)
            write_state_vtk(Ω, joinpath(OUTPUT_DIR, "result_N$(lpad(cur,4,'0'))");
                            d=sh, u=uh, epspeq=epspeq_cf, psip=psip_cf,
                            sigmaeq=sigmaeq_cf, alpha_bar=αbar_cf, nsubcells=2)
        end

        if cur == 1 || cur % 10 == 0 || cur in SNAP_CYCLES || cur == N_CYCLES
            max_s = maximum(get_free_dof_values(sh))
            @printf("  N=%5d  max(s)=%.4f  max(ᾱ)=%.3f  a=%.4f mm  da=%.4f mm  (%.1fs)\n",
                    cur, max_s, maximum(ᾱ_acc), a_total, a_total - notch_depth, time() - t0)
            flush(stdout)
        end

        cur % FORCE_GC_EVERY == 0 && GC.gc(false)
    end

    if !isempty(cycle_hist)
        writedlm(joinpath(OUTPUT_DIR, "data.csv"), hcat(cycle_hist, a_hist, da_hist), ',')
        println("  Done: $(length(cycle_hist)) cycles, a=$(round(a_hist[end], digits=3)) mm")
    end
    return cycle_hist, a_hist
end

function main()
    cycles, a_total = run_simulation()
    if !isempty(cycles)
        p = plot(cycles, a_total, xlabel="N", ylabel="a (mm)",
                 title="3PB Fatigue Crack Growth", label="Simulation",
                 linewidth=2, grid=true, size=(800, 600), dpi=300)
        savefig(p, joinpath(OUTPUT_DIR, "crack_growth.png"))
    end
end

main()
