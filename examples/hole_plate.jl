#!/usr/bin/env julia
# ============================================================================
# Perforated (hole) plate fatigue specimen -- quarter-symmetric model
# Reproduces Section 4.1 / Fig. 6 & Fig. 7 of the manuscript.
# Two sub-cases: force-controlled and displacement-controlled.
#
# Environment overrides (optional):
#   HP_CASE=force|disp|both   which case(s) to run (default: both)
#   HP_TARGET=<n>             target physical cycles (default: 140 force / 400 disp)
#   HP_HFINE=<x>              hole-edge element size [mm] (default: 0.08)
#   HP_AT=<x>                 fatigue threshold alpha_T [N/mm^2] (default: 100.0)
#   HP_OUT=<dir>              output base directory (default: results_hole_plate)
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
# Parameters (Section 4.1)
# ============================================================================
const E_mod  = 213.0e3;  const ν_val = 0.33
const λ_lame = E_mod*ν_val/((1+ν_val)*(1-2ν_val))
const μ_lame = E_mod/(2*(1+ν_val))
const σ_y0 = 100.0; const n_hard = 0.1
const mat = MaterialData(E_mod, ν_val, σ_y0, n_hard)

const l_0 = 0.3; const Gc_val = 54.0; const η_stab = 1e-10
const α_T = parse(Float64, get(ENV, "HP_AT", "100.0"))
const η_plastic = 1.0

const L_half = 30.0; const R_hole = 6.0
const h_fine = parse(Float64, get(ENV, "HP_HFINE", "0.08"))
const h_coarse = 1.2; const refine_dist = 16.0
const n_steps_half = 20
const f_max = 125.0; const f_min = -25.0
const u_max_load = 0.018; const u_min_load = -0.006
const cycle_jump = 10; const n_ramp_cycles = 5
const tol_am = 1e-3; const max_am_iter = 20
const max_picard = 20; const tol_picard = 1e-4
const damage_stop = 0.95; const quad_degree = 4
const OUTPUT_BASE = get(ENV, "HP_OUT", "results_hole_plate")

# ============================================================================
# QP-level state (flat arrays for this benchmark)
# ============================================================================
mutable struct HoleState
    εp11::Vector{Float64}; εp22::Vector{Float64}
    εp12::Vector{Float64}; εp33::Vector{Float64}; εp_eq::Vector{Float64}
    HI::Vector{Float64}; ψe::Vector{Float64}; ψp::Vector{Float64}
    ψd_old::Vector{Float64}; α_bar::Vector{Float64}
    σp11::Vector{Float64}; σp22::Vector{Float64}; σp12::Vector{Float64}
    nqp::Int
end
HoleState(n) = HoleState([zeros(n) for _ in 1:13]..., n)

struct PlasticSnapshot
    εp11::Vector{Float64}; εp22::Vector{Float64}
    εp12::Vector{Float64}; εp33::Vector{Float64}; εp_eq::Vector{Float64}
    HI::Vector{Float64}
end
snapshot_plastic(st::HoleState) = PlasticSnapshot(
    copy(st.εp11), copy(st.εp22), copy(st.εp12),
    copy(st.εp33), copy(st.εp_eq), copy(st.HI)
)
function restore_plastic!(st::HoleState, snap::PlasticSnapshot)
    copyto!(st.εp11, snap.εp11); copyto!(st.εp22, snap.εp22)
    copyto!(st.εp12, snap.εp12); copyto!(st.εp33, snap.εp33)
    copyto!(st.εp_eq, snap.εp_eq); copyto!(st.HI, snap.HI)
end

function compute_σp!(st::HoleState)
    @inbounds for i in 1:st.nqp
        tr_ep = st.εp11[i] + st.εp22[i] + st.εp33[i]
        st.σp11[i] = λ_lame*tr_ep + 2μ_lame*st.εp11[i]
        st.σp22[i] = λ_lame*tr_ep + 2μ_lame*st.εp22[i]
        st.σp12[i] = 2μ_lame*st.εp12[i]
    end
end

# ============================================================================
# Local return mapping (component-level)
# ============================================================================
function rm_local(e11, e22, e12, ep11, ep22, ep12, ep33, ep_eq)
    ee11 = e11 - ep11; ee22 = e22 - ep22; ee12 = e12 - ep12; ee33 = -ep33
    tr = ee11 + ee22 + ee33
    s11_tr = λ_lame*tr + 2μ_lame*ee11; s22_tr = λ_lame*tr + 2μ_lame*ee22
    s33_tr = λ_lame*tr + 2μ_lame*ee33; s12_tr = 2μ_lame*ee12
    σm = (s11_tr + s22_tr + s33_tr) / 3
    d11 = s11_tr - σm; d22 = s22_tr - σm; d33 = s33_tr - σm; d12 = s12_tr
    J2 = 0.5*(d11^2 + d22^2 + d33^2) + d12^2; σeq = sqrt(3J2)
    σy_c = yield_stress(mat, ep_eq)
    if σeq <= σy_c + 1e-10
        ψp_v = plastic_strain_energy(mat, ep_eq)
        ψe_v = tensile_elastic_strain_energy_components(ee11, ee22, ee12, ee33, λ_lame, μ_lame)
        return (s11_tr, s22_tr, s12_tr, s33_tr, ep11, ep22, ep12, ep33, ep_eq, ψp_v, ψe_v)
    end
    Δγ = 0.0; epk = ep_eq
    for _ in 1:50
        σy_k = yield_stress(mat, epk); dσy = yield_stress_derivative(mat, epk)
        fv = (σeq - 3μ_lame*Δγ) - σy_k; abs(fv) < 1e-10 && break
        Δγ -= fv / (-3μ_lame - dσy); Δγ = max(Δγ, 0.0); epk = ep_eq + Δγ
    end
    r = σeq > 1e-14 ? 3μ_lame*Δγ / σeq : 0.0
    fac = σeq > 1e-14 ? 1.5Δγ / σeq : 0.0
    ep11_n = ep11 + fac*d11; ep22_n = ep22 + fac*d22
    ep33_n = ep33 + fac*d33; ep12_n = ep12 + fac*d12
    ee11_n = e11 - ep11_n; ee22_n = e22 - ep22_n; ee12_n = e12 - ep12_n; ee33_n = -ep33_n
    ψe_v = tensile_elastic_strain_energy_components(ee11_n, ee22_n, ee12_n, ee33_n, λ_lame, μ_lame)
    ψp_v = plastic_strain_energy(mat, ep_eq + Δγ)
    return (s11_tr - r*d11, s22_tr - r*d22, s12_tr - r*d12, s33_tr - r*d33,
            ep11_n, ep22_n, ep12_n, ep33_n, ep_eq + Δγ, ψp_v, ψe_v)
end

# ============================================================================
# Mesh
# ============================================================================
function create_mesh(msh_file)
    gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("perf")
    p1 = gmsh.model.geo.addPoint(R_hole, 0, 0, h_fine)
    p2 = gmsh.model.geo.addPoint(L_half, 0, 0, h_coarse)
    p3 = gmsh.model.geo.addPoint(L_half, L_half, 0, h_coarse)
    p4 = gmsh.model.geo.addPoint(0, L_half, 0, h_coarse)
    p5 = gmsh.model.geo.addPoint(0, R_hole, 0, h_fine)
    p0 = gmsh.model.geo.addPoint(0, 0, 0, h_fine)
    lb = gmsh.model.geo.addLine(p1, p2)
    lr = gmsh.model.geo.addLine(p2, p3)
    lt = gmsh.model.geo.addLine(p3, p4)
    ll = gmsh.model.geo.addLine(p4, p5)
    lh = gmsh.model.geo.addCircleArc(p5, p0, p1)
    cl = gmsh.model.geo.addCurveLoop([lb, lr, lt, ll, lh])
    sf = gmsh.model.geo.addPlaneSurface([cl]); gmsh.model.geo.synchronize()
    gmsh.model.addPhysicalGroup(2, [sf], 100); gmsh.model.setPhysicalName(2, 100, "domain")
    gmsh.model.addPhysicalGroup(1, [lb], 1); gmsh.model.setPhysicalName(1, 1, "bottom")
    gmsh.model.addPhysicalGroup(1, [ll], 2); gmsh.model.setPhysicalName(1, 2, "left")
    gmsh.model.addPhysicalGroup(1, [lt], 3); gmsh.model.setPhysicalName(1, 3, "top")
    gmsh.model.mesh.field.add("Distance", 1)
    gmsh.model.mesh.field.setNumbers(1, "CurvesList", [lh])
    gmsh.model.mesh.field.setNumber(1, "Sampling", 200)
    gmsh.model.mesh.field.add("Threshold", 2)
    gmsh.model.mesh.field.setNumber(2, "InField", 1)
    gmsh.model.mesh.field.setNumber(2, "SizeMin", h_fine)
    gmsh.model.mesh.field.setNumber(2, "SizeMax", h_coarse)
    gmsh.model.mesh.field.setNumber(2, "DistMin", 0.0)
    gmsh.model.mesh.field.setNumber(2, "DistMax", refine_dist)
    gmsh.model.mesh.field.add("Min", 3)
    gmsh.model.mesh.field.setNumbers(3, "FieldsList", [2])
    gmsh.model.mesh.field.setAsBackgroundMesh(3)
    gmsh.option.setNumber("Mesh.Algorithm", 6)
    gmsh.model.mesh.generate(2); gmsh.write(msh_file); gmsh.finalize()
end

# ============================================================================
# QP-level updates
# ============================================================================
function update_plasticity!(st::HoleState, snap::PlasticSnapshot,
                            offsets, nqp_cell, uh, cpc)
    restore_plastic!(st, snap)
    ε_v = evaluate(ε(uh), cpc)
    for ic in 1:length(ε_v)
        for iq in 1:nqp_cell[ic]
            gid = offsets[ic] + iq; eq = ε_v[ic][iq]
            (_, _, _, _, ep11, ep22, ep12, ep33, epeq, ψp, ψe) =
                rm_local(eq[1,1], eq[2,2], eq[1,2],
                         st.εp11[gid], st.εp22[gid], st.εp12[gid],
                         st.εp33[gid], st.εp_eq[gid])
            st.εp11[gid] = ep11; st.εp22[gid] = ep22
            st.εp12[gid] = ep12; st.εp33[gid] = ep33; st.εp_eq[gid] = epeq
            st.ψe[gid] = ψe; st.ψp[gid] = ψp
            st.HI[gid] = max(st.HI[gid], ψe + η_plastic*ψp)
        end
    end
    compute_σp!(st)
end

"""
    accumulate_fatigue!(st, offsets, nqp_cell, s_field, cpc, Δα)

Accumulate positive increments of instantaneous fatigue driving force
α̃ = g(d)[ψ_e⁺ + β ψ_p] for one substep into Δα (Eq. 20).
"""
function accumulate_fatigue!(st::HoleState, offsets, nqp_cell, s_field, cpc, Δα)
    s_v = evaluate(s_field, cpc)
    for ic in 1:length(s_v)
        for iq in 1:nqp_cell[ic]
            gid = offsets[ic] + iq
            s_qp = s_v[ic] isa Number ? s_v[ic] : s_v[ic][iq]
            gs = g_degradation(clamp(s_qp, 0.0, 1.0), η_stab)
            ψd = gs * (st.ψe[gid] + η_plastic * st.ψp[gid])
            Δα[gid] += max(0.0, ψd - st.ψd_old[gid])
            st.ψd_old[gid] = ψd
        end
    end
end

# ============================================================================
# Solvers (QP-level)
# ============================================================================
function solve_u_hole!(uh, V, U, dΩ, Ω, cpc, st::HoleState, snap::PlasticSnapshot,
                       offsets, nqp_cell, s_field, load_term)
    gs_cf = g_degradation.(s_field, η_stab)
    a(u, v) = ∫(gs_cf * (λ_lame*tr(ε(u))*tr(ε(v)) + 2μ_lame*(ε(u)⊙ε(v)))) * dΩ
    uh_c = uh
    for _ in 1:max_picard
        σp_cf = qp_tensor_cellfield(st.σp11, st.σp12, st.σp22, offsets, nqp_cell, Ω)
        l = if load_term === nothing
            v -> ∫(gs_cf * (σp_cf ⊙ ε(v))) * dΩ
        else
            v -> ∫(gs_cf * (σp_cf ⊙ ε(v))) * dΩ + load_term(v)
        end
        op = AffineFEOperator(a, l, U, V)
        uh_new = solve(op)
        update_plasticity!(st, snap, offsets, nqp_cell, uh_new, cpc)
        err = norm(get_free_dof_values(uh_new) - get_free_dof_values(uh_c)) /
              (norm(get_free_dof_values(uh_new)) + 1e-14)
        uh_c = uh_new
        err < tol_picard && break
    end
    return uh_c
end

function solve_s_hole!(sh, V_s, S_s, dΩ, Ω, st::HoleState, offsets, nqp_cell)
    HI_cf   = qp_scalar_cellfield(st.HI, offsets, nqp_cell, Ω)
    αbar_cf = qp_scalar_cellfield(st.α_bar, offsets, nqp_cell, Ω)
    f_cf    = (x -> fatigue_degradation_threshold(x, α_T)) ∘ αbar_cf
    a_s(s, δs) = ∫((2.0*HI_cf + f_cf*Gc_val/l_0)*s*δs + (f_cf*Gc_val*l_0)*(∇(s)⋅∇(δs))) * dΩ
    l_s(δs)    = ∫(2.0*HI_cf*δs) * dΩ
    op = AffineFEOperator(a_s, l_s, S_s, V_s)
    sh_new = solve(op)
    sv = get_free_dof_values(sh_new); sv_old = get_free_dof_values(sh)
    n_bad = 0
    for i in eachindex(sv)
        if isnan(sv[i]) || isinf(sv[i])
            sv[i] = sv_old[i]
            n_bad += 1
        end
        sv[i] = clamp(max(sv[i], sv_old[i]), 0.0, 1.0)
    end
    n_bad > 0 && @warn "solve_s_hole! encountered $(n_bad) NaN/Inf DOFs"
    return FEFunction(S_s, sv)
end

# ============================================================================
# Simulation driver
# ============================================================================
function run_simulation(case_name, is_force, N_target)
    outdir = joinpath(OUTPUT_BASE, case_name); mkpath(outdir)
    println("\n" * "="^60)
    println("  HOLE PLATE: $(uppercase(case_name)) control (N_target=$(N_target), αT=$(α_T))")
    println("="^60)

    msh_file = joinpath(outdir, "mesh.msh")
    create_mesh(msh_file)
    model = GmshDiscreteModel(msh_file); Ω = Triangulation(model)
    dΩ = Measure(Ω, quad_degree)
    offsets, nqp_cell, total_nqp = build_qp_info(Ω, quad_degree)
    cpc = get_cell_points(CellQuadrature(Ω, quad_degree))
    cpc_snap = get_cell_points(CellQuadrature(Ω, 2))
    cell_coords = get_cell_coordinates(Ω)
    println("  Nodes: $(num_vertices(model)), Elements: $(num_cells(Ω)), QPs: $(total_nqp)")

    st = HoleState(total_nqp)
    V_s = TestFESpace(model, ReferenceFE(lagrangian, Float64, 1); conformity=:H1)
    S_s = TrialFESpace(V_s)
    sh = FEFunction(S_s, zeros(num_free_dofs(S_s)))

    reffe_u = ReferenceFE(lagrangian, VectorValue{2,Float64}, 1)
    Γ_top = BoundaryTriangulation(model; tags="top"); dΓ = Measure(Γ_top, quad_degree)
    if is_force
        V = TestFESpace(model, reffe_u; conformity=:H1,
            dirichlet_tags=["bottom", "left"], dirichlet_masks=[(false, true), (true, false)])
        U0 = TrialFESpace(V, [VectorValue(0.0, 0.0), VectorValue(0.0, 0.0)])
        load_term = lv -> (v -> ∫(VectorValue(0.0, lv) ⋅ v) * dΓ)
        U_builder = lv -> U0
    else
        V = TestFESpace(model, reffe_u; conformity=:H1,
            dirichlet_tags=["bottom", "left", "top"],
            dirichlet_masks=[(false, true), (true, false), (false, true)])
        U0 = TrialFESpace(V, [VectorValue(0.0, 0.0), VectorValue(0.0, 0.0), VectorValue(0.0, 0.0)])
        load_term = lv -> nothing
        U_builder = lv -> TrialFESpace(V, [VectorValue(0.0, 0.0), VectorValue(0.0, 0.0), VectorValue(0.0, lv)])
    end
    uh = FEFunction(U0, zeros(num_free_dofs(U0)))

    lmin = is_force ? f_min : u_min_load
    lmax = is_force ? f_max : u_max_load
    snap_targets = is_force ? (20, 80, 140) : (20, 210, 400)

    cycle_hist = Int[]; a_hist = Float64[]; da_hist = Float64[]
    N_phys = 0
    t_all = time()

    while N_phys < N_target
        njump = N_phys < n_ramp_cycles ? 1 : cycle_jump
        Δα_cycle = zeros(total_nqp)
        t0 = time()

        for half in 1:2
            for step in 1:n_steps_half
                lv = half == 1 ?
                     (lmin + step / n_steps_half * (lmax - lmin)) :
                     (lmax - step / n_steps_half * (lmax - lmin))
                U = U_builder(lv)
                step_snap = snapshot_plastic(st)
                for _ in 1:max_am_iter
                    sv_old = copy(get_free_dof_values(sh))
                    uh = solve_u_hole!(uh, V, U, dΩ, Ω, cpc, st, step_snap,
                                       offsets, nqp_cell, sh, load_term(lv))
                    sh = solve_s_hole!(sh, V_s, S_s, dΩ, Ω, st, offsets, nqp_cell)
                    am_err = norm(get_free_dof_values(sh) - sv_old) /
                             (norm(get_free_dof_values(sh)) + 1e-14)
                    am_err < tol_am && break
                end
                accumulate_fatigue!(st, offsets, nqp_cell, sh, cpc, Δα_cycle)
            end
        end

        st.α_bar .+= njump .* Δα_cycle
        N_prev = N_phys
        N_phys += njump

        # Re-solve phase field after cycle-jump extrapolation
        sh = solve_s_hole!(sh, V_s, S_s, dΩ, Ω, st, offsets, nqp_cell)

        x_tip = track_crack_tip_x(sh, Ω, R_hole, 0.0, l_0; tol=0.5)
        push!(cycle_hist, N_phys); push!(a_hist, x_tip); push!(da_hist, x_tip - R_hole)

        max_s = maximum(get_free_dof_values(sh))
        @printf("  N_phys=%4d  max(s)=%.4f  max(ᾱ)=%.2f  a=%.2f mm  (%.1fs)\n",
                N_phys, max_s, maximum(st.α_bar), x_tip, time() - t0)
        flush(stdout)

        for tgt in snap_targets
            if N_prev < tgt <= N_phys
                s_at = evaluate(sh, cpc_snap)
                s_cell = [mean(clamp.(Float64.(s_at[i]), 0.0, 1.0)) for i in 1:num_cells(Ω)]
                plot_cell_scalar_png(cell_coords, s_cell;
                    title="Perforated plate ($(case_name)) | N=$(tgt)",
                    out_file=joinpath(outdir, "damage_N$(lpad(tgt,4,'0')).png"),
                    dpi=220, cmap=:jet, vmin=0.0, vmax=1.0)

                ψdrive = st.ψe .+ η_plastic .* st.ψp
                ψcell  = qp_to_cell_mean(ψdrive, offsets, nqp_cell)
                ψmax   = quantile(ψcell, 0.98)
                ψmax   = ψmax > 0.0 ? ψmax : max(maximum(ψcell), 1e-12)
                plot_cell_scalar_png(cell_coords, ψcell;
                    title="Driving energy density ($(case_name)) | N=$(tgt)",
                    out_file=joinpath(outdir, "drive_N$(lpad(tgt,4,'0')).png"),
                    dpi=220, cmap=:turbo, vmin=0.0, vmax=ψmax)

                epspeq_cf = qp_scalar_cellfield(st.εp_eq, offsets, nqp_cell, Ω)
                psip_cf   = qp_scalar_cellfield(st.ψp, offsets, nqp_cell, Ω)
                αbar_cf   = qp_scalar_cellfield(st.α_bar, offsets, nqp_cell, Ω)
                write_state_vtk(Ω, joinpath(outdir, "result_N$(lpad(tgt,4,'0'))");
                                d=sh, u=uh, epspeq=epspeq_cf, psip=psip_cf,
                                alpha_bar=αbar_cf, nsubcells=2)
            end
        end

        max_s > damage_stop && (println("  Damage stop reached (max(s)=$(round(max_s, digits=4)))."); break)
    end

    if !isempty(cycle_hist)
        writedlm(joinpath(outdir, "data.csv"), hcat(cycle_hist, a_hist, da_hist), ',')
        p = plot(cycle_hist, da_hist, xlabel="N", ylabel="Δa (mm)",
                 title="Perforated Plate Crack Growth ($(case_name))", label="Simulation",
                 linewidth=2, grid=true, size=(800, 600), dpi=300)
        savefig(p, joinpath(outdir, "crack_growth.png"))
    end
    println("  Done: N_phys=$(N_phys), elapsed=$(round(time() - t_all, digits=1)) s -> $(outdir)/")
    return cycle_hist, a_hist
end

function main()
    println("Perforated specimen fatigue simulation")
    which = get(ENV, "HP_CASE", "both")
    if which in ("force", "both")
        N_target = parse(Int, get(ENV, "HP_TARGET", "140"))
        run_simulation("force", true, N_target)
    end
    if which in ("disp", "both")
        N_target = parse(Int, get(ENV, "HP_TARGET", "400"))
        run_simulation("disp", false, N_target)
    end
end

main()
