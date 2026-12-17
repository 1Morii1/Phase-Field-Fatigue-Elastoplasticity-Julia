#!/usr/bin/env julia
# ============================================================================
# Compact tension (CT) specimen
# Reproduces Section 4.3 / Table 4 / Fig. 11 & Fig. 12 of the manuscript.
#
# Environment overrides (optional):
#   CT_CYCLES=<n>   target number of cycles     (default: 20000)
#   CT_HFINE=<x>    crack-band element size     (default: 0.1 mm)
#   CT_HHOLE=<x>    pin-hole element size       (default: 0.4 mm)
#   CT_BAND=<x>     half-height of fine band    (default: 1.0 mm)
#   CT_VTIP=<x>     V-notch tip x-coordinate    (default: 14.0 mm)
#   CT_AT=<x>       fatigue threshold alpha_T   (default: 5000.0 N/mm^2)
#   CT_OUT=<dir>    output directory            (default: results_CT)
#   CT_SNAP=list    comma-separated snapshots   (default: 4000,8000,12000,16000)
# ============================================================================

using Gmsh: gmsh
using Gridap, Gridap.Geometry, Gridap.TensorValues, Gridap.CellData
using Gridap.FESpaces, Gridap.Algebra
using Gridap.Geometry: get_node_coordinates, get_cell_coordinates
using GridapGmsh, LinearAlgebra, Statistics, Printf, Plots; gr(show=false)
using DelimitedFiles
ENV["GKSwstype"] = "100"

include(joinpath(@__DIR__, "..", "src", "ElastoPlasticFatiguePF.jl"))
using .ElastoPlasticFatiguePF

# ============================================================================
# Parameters (Section 4.3, Table 4)
# ============================================================================
const W_CT = 50.0; const H_CT = 48.0; const THICKNESS = 25.0
const PIN_RADIUS = 5.0
const PIN1_X = 8.0; const PIN1_Y = 13.0
const PIN2_X = 8.0; const PIN2_Y = 35.0
const Y_CENTER = 24.0
const V_TIP_X = parse(Float64, get(ENV, "CT_VTIP", "14.0"))
const V_TIP_Y = Y_CENTER
const V_ANGLE = 30.0; const V_BASE_WIDTH = 2.0
const V_HALF_WIDTH = V_BASE_WIDTH / 2.0
const V_HALF_ANGLE_RAD = deg2rad(V_ANGLE / 2.0)
const V_DEPTH = V_HALF_WIDTH / tan(V_HALF_ANGLE_RAD)
const RECT_LENGTH = V_TIP_X - V_DEPTH

# Material (GH4169 @ 550 deg C, Table 4 -- linear isotropic hardening)
const mat = MaterialData(1.61e5, 0.3, 900.0, 0.0; H=14600.0, linear=true)
const C_tensor = elastic_stiffness_2D(mat)

const l0 = 0.4; const GcI = 47.5
const η_stab = 1e-6; const η_plastic = 1.0
const αT = parse(Float64, get(ENV, "CT_AT", "5000.0"))

const F_MAX_3D = 25000.0
const F_MAX = F_MAX_3D / THICKNESS
const R_LOAD = 0.1; const F_MIN = R_LOAD * F_MAX

const N_CYCLES_TOTAL = parse(Int, get(ENV, "CT_CYCLES", "20000"))
const N_STEPS_PER_CYCLE = 20
const CYCLE_JUMP = 100; const N_RAMP_CYCLES = 5
const max_stagger = 5; const stagger_tol = 1e-3
const n_picard = 15; const picard_tol = 1e-4

const h_fine = parse(Float64, get(ENV, "CT_HFINE", "0.1"))
const h_coarse = 1.5
const h_hole = parse(Float64, get(ENV, "CT_HHOLE", "0.4"))
const FINE_BAND = parse(Float64, get(ENV, "CT_BAND", "1.0"))
const OUTPUT_DIR = get(ENV, "CT_OUT", "results_CT")
const FORCE_GC_EVERY = 20
const SNAP_CYCLES = Tuple(parse.(Int, split(get(ENV, "CT_SNAP", "4000,8000,12000,16000"), ",")))

# ============================================================================
# Mesh
# ============================================================================
function create_CT_mesh()
    gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("CT")

    # Outer rectangle with a short symmetric rigid-body constraint at right mid-height
    p1     = gmsh.model.geo.addPoint(0, 0, 0, h_coarse)
    p2     = gmsh.model.geo.addPoint(W_CT, 0, 0, h_coarse)
    pfix_a = gmsh.model.geo.addPoint(W_CT, Y_CENTER - 0.5, 0, h_coarse)
    pfix_b = gmsh.model.geo.addPoint(W_CT, Y_CENTER + 0.5, 0, h_coarse)
    p3     = gmsh.model.geo.addPoint(W_CT, H_CT, 0, h_coarse)
    p4     = gmsh.model.geo.addPoint(0, H_CT, 0, h_coarse)

    # V-notch
    pv1 = gmsh.model.geo.addPoint(0, Y_CENTER - V_HALF_WIDTH, 0, h_fine)
    pv2 = gmsh.model.geo.addPoint(RECT_LENGTH, Y_CENTER - V_HALF_WIDTH, 0, h_fine)
    pv3 = gmsh.model.geo.addPoint(V_TIP_X, V_TIP_Y, 0, h_fine)
    pv4 = gmsh.model.geo.addPoint(RECT_LENGTH, Y_CENTER + V_HALF_WIDTH, 0, h_fine)
    pv5 = gmsh.model.geo.addPoint(0, Y_CENTER + V_HALF_WIDTH, 0, h_fine)

    l1  = gmsh.model.geo.addLine(p1, p2)
    l2a = gmsh.model.geo.addLine(p2, pfix_a)
    l2f = gmsh.model.geo.addLine(pfix_a, pfix_b)
    l2b = gmsh.model.geo.addLine(pfix_b, p3)
    l3  = gmsh.model.geo.addLine(p3, p4)
    l4  = gmsh.model.geo.addLine(p4, pv5)
    l5  = gmsh.model.geo.addLine(pv5, pv4)
    l6  = gmsh.model.geo.addLine(pv4, pv3)
    l7  = gmsh.model.geo.addLine(pv3, pv2)
    l8  = gmsh.model.geo.addLine(pv2, pv1)
    l9  = gmsh.model.geo.addLine(pv1, p1)

    # Pin holes (20 segments each, closed loop without duplicate endpoint)
    arc1_pts = Int[]
    for i in 0:19
        θ = 2π * i / 20
        push!(arc1_pts, gmsh.model.geo.addPoint(
            PIN1_X + PIN_RADIUS*cos(θ), PIN1_Y + PIN_RADIUS*sin(θ), 0, h_hole))
    end
    pin1_lines = [gmsh.model.geo.addLine(arc1_pts[i], arc1_pts[i+1]) for i in 1:19]
    push!(pin1_lines, gmsh.model.geo.addLine(arc1_pts[end], arc1_pts[1]))
    pin1_cl = gmsh.model.geo.addCurveLoop(pin1_lines)

    arc2_pts = Int[]
    for i in 0:19
        θ = 2π * i / 20
        push!(arc2_pts, gmsh.model.geo.addPoint(
            PIN2_X + PIN_RADIUS*cos(θ), PIN2_Y + PIN_RADIUS*sin(θ), 0, h_hole))
    end
    pin2_lines = [gmsh.model.geo.addLine(arc2_pts[i], arc2_pts[i+1]) for i in 1:19]
    push!(pin2_lines, gmsh.model.geo.addLine(arc2_pts[end], arc2_pts[1]))
    pin2_cl = gmsh.model.geo.addCurveLoop(pin2_lines)

    outer_cl = gmsh.model.geo.addCurveLoop([l1, l2a, l2f, l2b, l3, l4, l5, l6, l7, l8, l9])
    sf = gmsh.model.geo.addPlaneSurface([outer_cl, pin1_cl, pin2_cl])
    gmsh.model.geo.synchronize()

    gmsh.model.addPhysicalGroup(2, [sf], 1)
    gmsh.model.setPhysicalName(2, 1, "Domain")
    gmsh.model.addPhysicalGroup(1, pin1_lines, 1)
    gmsh.model.setPhysicalName(1, 1, "pin_lower")
    gmsh.model.addPhysicalGroup(1, pin2_lines, 2)
    gmsh.model.setPhysicalName(1, 2, "pin_upper")
    gmsh.model.addPhysicalGroup(1, [l2f], 3)
    gmsh.model.setPhysicalName(1, 3, "fix_right")
    # Bearing half-arcs: lower half of lower pin, upper half of upper pin
    gmsh.model.addPhysicalGroup(1, pin1_lines[11:20], 4)
    gmsh.model.setPhysicalName(1, 4, "pin_lower_contact")
    gmsh.model.addPhysicalGroup(1, pin2_lines[1:10], 5)
    gmsh.model.setPhysicalName(1, 5, "pin_upper_contact")

    # Refinement along crack path
    gmsh.model.mesh.field.add("Box", 1)
    gmsh.model.mesh.field.setNumber(1, "VIn", h_fine)
    gmsh.model.mesh.field.setNumber(1, "VOut", h_coarse)
    gmsh.model.mesh.field.setNumber(1, "XMin", V_TIP_X - 1.0)
    gmsh.model.mesh.field.setNumber(1, "XMax", W_CT)
    gmsh.model.mesh.field.setNumber(1, "YMin", Y_CENTER - FINE_BAND)
    gmsh.model.mesh.field.setNumber(1, "YMax", Y_CENTER + FINE_BAND)
    gmsh.model.mesh.field.setAsBackgroundMesh(1)

    gmsh.model.mesh.generate(2)
    mf = joinpath(OUTPUT_DIR, "CT_mesh.msh"); gmsh.write(mf); gmsh.finalize()
    return mf
end

# ============================================================================
# Simulation driver
# ============================================================================
function run_simulation()
    mkpath(OUTPUT_DIR)
    println("\n" * "="^70)
    println("  CT specimen -- Fig. 11/12 (V_TIP_X=$(V_TIP_X), αT=$(αT))")
    println("="^70)

    mesh_file = create_CT_mesh()
    model = GmshDiscreteModel(mesh_file)
    Ω = Triangulation(model); dΩ = Measure(Ω, 2)

    Γ_upper = BoundaryTriangulation(model; tags="pin_upper_contact")
    Γ_lower = BoundaryTriangulation(model; tags="pin_lower_contact")
    dΓ_upper = Measure(Γ_upper, 2)
    dΓ_lower = Measure(Γ_lower, 2)
    L_upper = sum(∫(x -> 1.0) * dΓ_upper)
    L_lower = sum(∫(x -> 1.0) * dΓ_lower)
    @printf("  Contact arc lengths: upper=%.4f mm, lower=%.4f mm\n", L_upper, L_lower)

    reffe_u = ReferenceFE(lagrangian, VectorValue{2,Float64}, 1)
    V_u = TestFESpace(model, reffe_u, conformity=:H1,
                      dirichlet_tags=["fix_right"])
    U_u = TrialFESpace(V_u)

    V_s = TestFESpace(model, ReferenceFE(lagrangian, Float64, 1), conformity=:H1)
    U_s = TrialFESpace(V_s)
    V_dg0 = FESpace(model, ReferenceFE(lagrangian, Float64, 0), conformity=:L2)
    V_L2  = FESpace(model, ReferenceFE(lagrangian, Float64, 1), conformity=:L2)

    qc = CellQuadrature(Ω, 2); cpc = get_cell_points(qc)
    n_cells = num_cells(Ω)
    cell_coords = get_cell_coordinates(Ω)
    println("  Nodes: $(num_vertices(model)), Elements: $(n_cells)")

    plastic_states = [PlasticStateData() for _ in 1:n_cells]
    H_prev = CellState(0.0, dΩ)
    ᾱ_acc = zeros(n_cells); α_prev = zeros(n_cells)
    sh = interpolate_everywhere(x -> 0.0, U_s); uh = zero(U_u)

    n_half = N_STEPS_PER_CYCLE ÷ 2
    load_steps   = range(F_MIN, F_MAX, length=n_half + 1)
    unload_steps = range(F_MAX, F_MIN, length=n_half + 1)[2:end]
    cycle_hist = Int[]; a_hist = Float64[]; da_hist = Float64[]
    ψ_t = zeros(n_cells)

    t_upper(F) = VectorValue(0.0,  F / L_upper)
    t_lower(F) = VectorValue(0.0, -F / L_lower)

    println("  Starting fatigue cycling...")
    flush(stdout)
    cur = 0
    block = 0

    while cur < N_CYCLES_TOTAL
        njump = cur < N_RAMP_CYCLES ? 1 : CYCLE_JUMP
        Δα_cycle = zeros(n_cells)
        t0 = time()

        for (_, fr) in [("load", load_steps), ("unload", unload_steps)]
            for fv in fr
                extra = v -> ∫(t_upper(fv) ⋅ v) * dΓ_upper +
                             ∫(t_lower(fv) ⋅ v) * dΓ_lower
                plastic_step_start = [copy_plastic_state(ps) for ps in plastic_states]

                # ---- Staggered (u, s) loop with plastic state rollback ----
                for _ in 1:max_stagger
                    for i in 1:n_cells
                        plastic_states[i].εp    = plastic_step_start[i].εp
                        plastic_states[i].εp33  = plastic_step_start[i].εp33
                        plastic_states[i].εp_eq = plastic_step_start[i].εp_eq
                    end

                    uh = solve_equilibrium(sh, plastic_states, V_u, U_u, dΩ, Ω,
                                           uh, cpc, mat, C_tensor, η_stab;
                                           max_picard=n_picard, picard_tol=picard_tol,
                                           extra_load=extra)

                    ε_qp = evaluate(ε(uh), cpc)
                    for i in 1:n_cells
                        ψp = plastic_strain_energy(mat, plastic_states[i].εp_eq)
                        mx = 0.0
                        for q in 1:length(ε_qp[i])
                            mx = max(mx, tensile_elastic_strain_energy(
                                         ε_qp[i][q], plastic_states[i], mat))
                        end
                        ψ_t[i] = mx + η_plastic * ψp
                    end
                    update_state!(update_history_variable, H_prev, FEFunction(V_dg0, ψ_t))

                    so = copy(get_free_dof_values(sh))
                    Hf = project_to_fe_space(H_prev, V_L2, dΩ)
                    af = array_to_fe_field(ᾱ_acc, V_dg0, V_L2, dΩ)
                    sh = solve_phase_field(sh, Hf, af, V_s, U_s, dΩ;
                                           Gc=GcI, l0=l0, αT=αT,
                                           fatigue_func=fatigue_degradation_threshold)
                    res = norm(get_free_dof_values(sh) - so) /
                          (norm(get_free_dof_values(sh)) + 1e-10)
                    res < stagger_tol && break
                end

                # Accumulate representative-cycle fatigue increment once per converged substep
                s_qp = evaluate(sh, cpc)
                for i in 1:n_cells
                    gs = (1.0 - clamp(s_qp[i][1], 0.0, 1.0))^2 + η_stab
                    αi = gs * ψ_t[i]
                    Δα_cycle[i] += max(αi - α_prev[i], 0.0)
                    α_prev[i] = αi
                end
            end
        end

        # ---- Cycle-jump extrapolation after representative cycle ----
        ᾱ_acc .+= njump .* Δα_cycle
        cur_prev = cur
        cur += njump
        block += 1

        Hf = project_to_fe_space(H_prev, V_L2, dΩ)
        af = array_to_fe_field(ᾱ_acc, V_dg0, V_L2, dΩ)
        sh = solve_phase_field(sh, Hf, af, V_s, U_s, dΩ;
                               Gc=GcI, l0=l0, αT=αT,
                               fatigue_func=fatigue_degradation_threshold)

        # Track crack tip
        x_tip = track_crack_tip_x(sh, Ω, V_TIP_X, Y_CENTER, l0)
        a_total = x_tip
        Δa = a_total - V_TIP_X
        push!(cycle_hist, cur); push!(a_hist, a_total); push!(da_hist, Δa)

        for tgt in SNAP_CYCLES
            if cur_prev < tgt <= cur
                s_at = evaluate(sh, cpc)
                s_cell = [mean(clamp.(Float64.(s_at[i]), 0.0, 1.0)) for i in 1:n_cells]
                plot_cell_scalar_png(cell_coords, s_cell;
                    title="CT phase-field damage | N=$(tgt), Δa=$(round(Δa, digits=3)) mm",
                    out_file=joinpath(OUTPUT_DIR, "damage_N$(lpad(tgt,6,'0')).png"),
                    dpi=240, cmap=:jet, vmin=0.0, vmax=1.0)
                epspeq_cf = CellField([ps.εp_eq for ps in plastic_states], Ω)
                psip_cf   = CellField([plastic_strain_energy(mat, ps.εp_eq)
                                       for ps in plastic_states], Ω)
                αbar_cf   = CellField(copy(ᾱ_acc), Ω)
                write_state_vtk(Ω, joinpath(OUTPUT_DIR, "result_N$(lpad(tgt,6,'0'))");
                                d=sh, u=uh, epspeq=epspeq_cf, psip=psip_cf,
                                alpha_bar=αbar_cf, nsubcells=2)
            end
        end

        if cur <= N_RAMP_CYCLES || div(cur_prev, 1000) < div(cur, 1000) || cur >= N_CYCLES_TOTAL
            max_s = maximum(get_free_dof_values(sh))
            @printf("  N=%6d  max(s)=%.4f  max(ᾱ)=%.2f  a=%.3f mm  Δa=%.3f mm  (%.1fs)\n",
                    cur, max_s, maximum(ᾱ_acc), a_total, Δa, time() - t0)
            flush(stdout)
        end

        block % FORCE_GC_EVERY == 0 && GC.gc(false)
        x_tip > W_CT - 5.0 && break
    end

    if !isempty(cycle_hist)
        writedlm(joinpath(OUTPUT_DIR, "data.csv"), hcat(cycle_hist, a_hist, da_hist), ',')
        println("  Done: $(cur) cycles, a=$(round(a_hist[end], digits=3)) mm, Δa=$(round(da_hist[end], digits=3)) mm")
    end
    return cycle_hist, da_hist
end

function main()
    cycles, da = run_simulation()
    if !isempty(cycles)
        p = plot(cycles, da, xlabel="N", ylabel="Δa (mm)",
                 title="CT Crack Growth", label="Simulation",
                 linewidth=2, grid=true, size=(800, 600), dpi=300)
        savefig(p, joinpath(OUTPUT_DIR, "crack_growth.png"))
    end
end

main()
