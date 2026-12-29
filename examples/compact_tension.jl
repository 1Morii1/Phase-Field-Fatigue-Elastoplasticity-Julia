#!/usr/bin/env julia
# ============================================================================
# Compact tension (CT) specimen
# Reproduces Section 4.3 / Table 4 / Fig. 11 & Fig. 12 of Article.pdf.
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
using Gridap.Arrays: array_cache, getindex!
using GridapGmsh, LinearAlgebra, Statistics, Printf
ENV["GKSwstype"] = "100"
using Plots; gr(show=false)
using DelimitedFiles

using ElastoPlasticFatiguePF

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
const max_stagger = 10; const stagger_tol = 1e-3
const n_picard = 100; const picard_tol = 1e-4; const aa_depth = 5

const h_fine = parse(Float64, get(ENV, "CT_HFINE", "0.1"))
const h_coarse = 1.5
const h_hole = parse(Float64, get(ENV, "CT_HHOLE", "0.4"))
const FINE_BAND = parse(Float64, get(ENV, "CT_BAND", "1.0"))
const OUTPUT_DIR = get(ENV, "CT_OUT", "results_CT")
const FORCE_GC_EVERY = 20
const SNAP_CYCLES = Tuple(parse.(Int, split(get(ENV, "CT_SNAP", "4000,8000,12000,16000"), ",")))

# ============================================================================
# Mesh (with 0D boundary endpoints tagged for GridapGmsh)
# ============================================================================
function create_CT_mesh()
    gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("CT")

    p1     = gmsh.model.geo.addPoint(0, 0, 0, h_coarse)
    p2     = gmsh.model.geo.addPoint(W_CT, 0, 0, h_coarse)
    pfix_a = gmsh.model.geo.addPoint(W_CT, Y_CENTER - 0.5, 0, h_coarse)
    pfix_b = gmsh.model.geo.addPoint(W_CT, Y_CENTER + 0.5, 0, h_coarse)
    p3     = gmsh.model.geo.addPoint(W_CT, H_CT, 0, h_coarse)
    p4     = gmsh.model.geo.addPoint(0, H_CT, 0, h_coarse)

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
    gmsh.model.addPhysicalGroup(0, [pfix_a, pfix_b], 13)
    gmsh.model.setPhysicalName(0, 13, "fix_right_pts")
    gmsh.model.addPhysicalGroup(1, pin1_lines[11:20], 4)
    gmsh.model.setPhysicalName(1, 4, "pin_lower_contact")
    gmsh.model.addPhysicalGroup(1, pin2_lines[1:10], 5)
    gmsh.model.setPhysicalName(1, 5, "pin_upper_contact")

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

function next_cycle_jump(cur::Int, N_target::Int, base_jump::Int, snap_targets)
    next_stop = N_target
    for tgt in snap_targets
        if cur < tgt < next_stop
            next_stop = tgt
        end
    end
    return min(base_jump, next_stop - cur)
end

# ============================================================================
# Simulation driver
# ============================================================================
function run_simulation()
    mkpath(OUTPUT_DIR)
    println("\n" * "="^70)
    println("  CT specimen -- Section 4.3 / Fig. 11-12 (V_TIP_X=$(V_TIP_X), αT=$(αT))")
    println("="^70)

    mesh_file = create_CT_mesh()
    model = GmshDiscreteModel(mesh_file)
    labels = get_face_labeling(model)
    add_tag_from_tags!(labels, "fix_right_all", ["fix_right", "fix_right_pts"])

    Ω = Triangulation(model)
    @assert num_cell_dims(Ω) == 2 && num_cells(Ω) > 0 "Mesh generation produced no 2D triangles"
    dΩ = Measure(Ω, 2)

    Γ_upper = BoundaryTriangulation(model; tags="pin_upper_contact")
    Γ_lower = BoundaryTriangulation(model; tags="pin_lower_contact")
    dΓ_upper = Measure(Γ_upper, 2)
    dΓ_lower = Measure(Γ_lower, 2)
    L_upper = sum(∫(x -> 1.0) * dΓ_upper)
    L_lower = sum(∫(x -> 1.0) * dΓ_lower)
    @printf("  Contact arc lengths: upper=%.4f mm, lower=%.4f mm\n", L_upper, L_lower)

    reffe_u = ReferenceFE(lagrangian, VectorValue{2,Float64}, 1)
    V_u = TestFESpace(model, reffe_u, conformity=:H1,
                      dirichlet_tags=["fix_right_all"])
    U_u = TrialFESpace(V_u)

    V_s = TestFESpace(model, ReferenceFE(lagrangian, Float64, 1), conformity=:H1)
    U_s = TrialFESpace(V_s)
    V_dg0 = FESpace(model, ReferenceFE(lagrangian, Float64, 0), conformity=:L2)

    u_cache = DisplacementCache(U_u, V_u)
    s_cache = PhaseFieldCache(U_s, V_s)

    qc = CellQuadrature(Ω, 2); cpc = get_cell_points(qc)
    n_cells = num_cells(Ω)
    cell_coords = get_cell_coordinates(Ω)
    println("  Nodes: $(num_vertices(model)), Elements: $(n_cells)")
    flush(stdout)

    plastic_states = [PlasticStateData() for _ in 1:n_cells]
    H_arr   = zeros(Float64, n_cells)
    H_trial = zeros(Float64, n_cells)
    ᾱ_acc   = zeros(Float64, n_cells)
    f_arr   = ones(Float64, n_cells)
    α_prev  = zeros(Float64, n_cells)
    α_curr  = zeros(Float64, n_cells)
    ψ_t     = zeros(Float64, n_cells)
    sh = interpolate_everywhere(x -> 0.0, U_s)
    uh = zero(U_u)

    n_half = N_STEPS_PER_CYCLE ÷ 2
    load_steps   = range(F_MIN, F_MAX, length=n_half + 1)[2:end]
    unload_steps = range(F_MAX, F_MIN, length=n_half + 1)[2:end]
    cycle_steps  = vcat(collect(load_steps), collect(unload_steps))
    cycle_hist = Int[]; a_hist = Float64[]; da_hist = Float64[]

    t_upper(F) = VectorValue(0.0,  F / L_upper)
    t_lower(F) = VectorValue(0.0, -F / L_lower)
    extra_for(F) = v -> ∫(t_upper(F) ⋅ v) * dΓ_upper + ∫(t_lower(F) ⋅ v) * dΓ_lower

    function eval_driving!(ψ_out, α_out, u_field, s_field, pstates)
        ε_qp = evaluate(ε(u_field), cpc)
        s_qp = evaluate(s_field, cpc)
        cε = array_cache(ε_qp)
        cs = array_cache(s_qp)
        for i in 1:n_cells
            ε_cell = getindex!(cε, ε_qp, i)[1]
            ψp = plastic_strain_energy(mat, pstates[i].εp_eq)
            ψe = tensile_elastic_strain_energy(ε_cell, pstates[i], mat)
            ψ_out[i] = ψe + η_plastic * ψp

            s_qps  = getindex!(cs, s_qp, i)
            g_mean = 0.0
            nqp    = length(s_qps)
            @inbounds for q in 1:nqp
                g_mean += g_degradation(clamp(Float64(s_qps[q]), 0.0, 1.0), η_stab)
            end
            gs = g_mean / max(nqp, 1)
            α_out[i] = gs * ψ_out[i]
        end
    end

    # Pre-load smoothly to F_MIN so Cycle 1 starts cleanly at the lower turning point
    uh = solve_equilibrium(sh, plastic_states, V_u, U_u, dΩ, Ω,
                           uh, cpc, mat, C_tensor, η_stab;
                           max_picard=n_picard, picard_tol=picard_tol,
                           extra_load=extra_for(F_MIN), aa_depth=aa_depth,
                           strict=true, cache=u_cache)
    eval_driving!(ψ_t, α_prev, uh, sh, plastic_states)
    @inbounds for i in 1:n_cells
        H_arr[i] = max(H_arr[i], ψ_t[i])
    end

    println("  Starting fatigue cycling ($(N_CYCLES_TOTAL) cycles, $(length(cycle_steps)) substeps/cycle)...")
    flush(stdout)

    function advance_substep!(f_from::Float64, f_to::Float64, Δα_cycle::Vector{Float64},
                              f_field_cycle, depth::Int = 0)
        extra = extra_for(f_to)
        step_plastic  = [copy_plastic_state(ps) for ps in plastic_states]
        H_snap        = copy(H_arr)
        α_prev_snap   = copy(α_prev)
        Δα_snap       = copy(Δα_cycle)
        sh_step_start = sh
        uh_step_start = uh

        function rollback_step!()
            copy_plastic_states!(plastic_states, step_plastic)
            copyto!(H_arr, H_snap)
            copyto!(α_prev, α_prev_snap)
            copyto!(Δα_cycle, Δα_snap)
            sh = sh_step_start
            uh = uh_step_start
        end

        try
            stagger_converged = false
            last_res = Inf
            for _ in 1:max_stagger
                copy_plastic_states!(plastic_states, step_plastic)

                uh = solve_equilibrium(sh, plastic_states, V_u, U_u, dΩ, Ω,
                                       uh, cpc, mat, C_tensor, η_stab;
                                       max_picard=n_picard, picard_tol=picard_tol,
                                       extra_load=extra, aa_depth=aa_depth,
                                       strict=true, cache=u_cache)

                eval_driving!(ψ_t, α_curr, uh, sh, plastic_states)
                @inbounds for i in 1:n_cells
                    H_trial[i] = max(H_arr[i], ψ_t[i])
                end

                Hf = FEFunction(V_dg0, H_trial)
                sh_new = solve_phase_field(sh_step_start, Hf, nothing, V_s, U_s, dΩ;
                                           Gc=GcI, l0=l0, αT=αT,
                                           cache=s_cache, H_key=H_trial, f_key=f_arr,
                                           f_field=f_field_cycle)
                last_res = norm(get_free_dof_values(sh_new) - get_free_dof_values(sh)) /
                           (norm(get_free_dof_values(sh_new)) + 1e-10)
                sh = sh_new
                if last_res < stagger_tol
                    stagger_converged = true
                    break
                end
            end

            stagger_converged || throw(StaggerNonConvergenceError(last_res, max_stagger))

            copyto!(H_arr, H_trial)
            eval_driving!(ψ_t, α_curr, uh, sh, plastic_states)
            @inbounds for i in 1:n_cells
                Δα_cycle[i] += max(α_curr[i] - α_prev[i], 0.0)
                α_prev[i] = α_curr[i]
            end
        catch e
            rollback_step!()
            if (e isa EquilibriumNonConvergenceError || e isa StaggerNonConvergenceError) && depth < 4
                @warn "CT substep ($(f_from) -> $(f_to)) did not converge ($(typeof(e))); bisecting (depth=$(depth + 1))"
                f_mid = 0.5 * (f_from + f_to)
                try
                    advance_substep!(f_from, f_mid, Δα_cycle, f_field_cycle, depth + 1)
                    advance_substep!(f_mid, f_to, Δα_cycle, f_field_cycle, depth + 1)
                catch e2
                    rollback_step!()
                    rethrow(e2)
                end
            else
                rethrow(e)
            end
        end
    end

    cur = 0
    block = 0

    while cur < N_CYCLES_TOTAL
        base_jump = cur < N_RAMP_CYCLES ? 1 : CYCLE_JUMP
        njump = next_cycle_jump(cur, N_CYCLES_TOTAL, base_jump, SNAP_CYCLES)
        Δα_cycle = zeros(Float64, n_cells)
        t0 = time()

        @inbounds for i in 1:n_cells
            f_arr[i] = fatigue_degradation_threshold(ᾱ_acc[i], αT)
        end
        f_field_cycle = FEFunction(V_dg0, f_arr)

        f_last = F_MIN
        for fv in cycle_steps
            advance_substep!(f_last, fv, Δα_cycle, f_field_cycle)
            f_last = fv
        end

        # ---- Cycle-jump extrapolation after representative cycle ----
        ᾱ_acc .+= njump .* Δα_cycle
        cur_prev = cur
        cur += njump
        block += 1

        @inbounds for i in 1:n_cells
            f_arr[i] = fatigue_degradation_threshold(ᾱ_acc[i], αT)
        end
        Hf = FEFunction(V_dg0, H_arr)
        ff = FEFunction(V_dg0, f_arr)
        sh = solve_phase_field(sh, Hf, nothing, V_s, U_s, dΩ;
                               Gc=GcI, l0=l0, αT=αT,
                               cache=s_cache, H_key=H_arr, f_key=f_arr,
                               f_field=ff)

        # Synchronize displacement & α_prev at F_MIN with post-jump phase field
        uh = solve_equilibrium(sh, plastic_states, V_u, U_u, dΩ, Ω,
                               uh, cpc, mat, C_tensor, η_stab;
                               max_picard=n_picard, picard_tol=picard_tol,
                               extra_load=extra_for(F_MIN), aa_depth=aa_depth,
                               strict=true, cache=u_cache)
        eval_driving!(ψ_t, α_prev, uh, sh, plastic_states)
        @inbounds for i in 1:n_cells
            H_arr[i] = max(H_arr[i], ψ_t[i])
        end

        x_tip = track_crack_tip_x(sh, Ω, V_TIP_X, Y_CENTER, l0)
        a_total = x_tip
        Δa = a_total - V_TIP_X
        push!(cycle_hist, cur); push!(a_hist, a_total); push!(da_hist, Δa)

        if cur in SNAP_CYCLES
            s_at = evaluate(sh, cpc)
            cs = array_cache(s_at)
            s_cell = [mean(clamp.(Float64.(getindex!(cs, s_at, i)), 0.0, 1.0)) for i in 1:n_cells]
            plot_cell_scalar_png(cell_coords, s_cell;
                title="CT phase-field damage | N=$(cur), Δa=$(round(Δa, digits=3)) mm",
                out_file=joinpath(OUTPUT_DIR, "damage_N$(lpad(cur,6,'0')).png"),
                dpi=240, cmap=:jet, vmin=0.0, vmax=1.0)
            epspeq_cf  = CellField([ps.εp_eq for ps in plastic_states], Ω)
            psip_cf    = CellField([plastic_strain_energy(mat, ps.εp_eq) for ps in plastic_states], Ω)
            sigmaeq_cf = CellField(compute_effective_von_mises(uh, plastic_states, mat, Ω, cpc), Ω)
            αbar_cf    = CellField(copy(ᾱ_acc), Ω)
            write_state_vtk(Ω, joinpath(OUTPUT_DIR, "result_N$(lpad(cur,6,'0'))");
                            d=sh, u=uh, epspeq=epspeq_cf, psip=psip_cf,
                            sigmaeq=sigmaeq_cf, alpha_bar=αbar_cf, nsubcells=2)
        end

        if cur <= N_RAMP_CYCLES || cur in SNAP_CYCLES || div(cur_prev, 1000) < div(cur, 1000) || cur >= N_CYCLES_TOTAL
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
