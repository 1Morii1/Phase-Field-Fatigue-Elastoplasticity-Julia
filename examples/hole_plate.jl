#!/usr/bin/env julia
# ============================================================================
# Perforated (hole) plate fatigue specimen -- quarter-symmetric model
# Reproduces Section 4.1 / Fig. 6 & Fig. 7 of Article.pdf.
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
using GridapGmsh, LinearAlgebra, Statistics, Printf
ENV["GKSwstype"] = "100"
using Plots; gr(show=false)
using DelimitedFiles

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
const n_steps_quarter = 10          # 10 + 20 + 10 = 40 substeps per cycle (Fig. 6)
const f_max = 125.0; const f_min = -25.0
const u_max_load = 0.018; const u_min_load = -0.006
const cycle_jump = 10; const n_ramp_cycles = 5
const tol_am = 1e-3; const max_am_iter = 20
const max_picard = 250; const tol_picard = 1e-4
const quad_degree = 4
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
    σeq::Vector{Float64}
    nqp::Int
end
HoleState(n) = HoleState([zeros(n) for _ in 1:14]..., n)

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

# ---- Quadrature-weighted cell averaging helpers ----
function build_qp_weights(Ω, degree, offsets, nqp_cell, total_nqp)
    quad = CellQuadrature(Ω, degree)
    w_cells = quad.cell_weight
    w_norm = Vector{Float64}(undef, total_nqp)
    for ic in eachindex(offsets)
        o = offsets[ic]; n = nqp_cell[ic]
        wc = w_cells[ic]
        s = sum(wc)
        @inbounds for q in 1:n
            w_norm[o + q] = wc[q] / s
        end
    end
    return w_norm
end

function qp_weighted_cell_vals(data::Vector{Float64}, w_norm::Vector{Float64}, offsets, nqp_cell)
    nc = length(offsets)
    vals = Vector{Float64}(undef, nc)
    for i in 1:nc
        o = offsets[i]; n = nqp_cell[i]
        acc = 0.0
        @inbounds for j in 1:n
            acc += w_norm[o + j] * data[o + j]
        end
        vals[i] = acc
    end
    return vals
end

function qp_weighted_scalar_cellfield(data::Vector{Float64}, w_norm::Vector{Float64},
                                      offsets, nqp_cell, Ω)
    return CellData.CellField(qp_weighted_cell_vals(data, w_norm, offsets, nqp_cell), Ω)
end

function qp_weighted_tensor_cellfield(d11, d12, d22, w_norm::Vector{Float64},
                                      offsets, nqp_cell, Ω)
    nc = length(offsets)
    vals = Vector{SymTensorValue{2,Float64,3}}(undef, nc)
    for i in 1:nc
        o = offsets[i]; n = nqp_cell[i]
        s11 = 0.0; s12 = 0.0; s22 = 0.0
        @inbounds for j in 1:n
            w = w_norm[o + j]
            s11 += w * d11[o + j]
            s12 += w * d12[o + j]
            s22 += w * d22[o + j]
        end
        vals[i] = SymTensorValue{2,Float64,3}(s11, s12, s22)
    end
    return CellData.CellField(vals, Ω)
end

# ============================================================================
# Local return mapping (safeguarded classical J2 in 3D effective stress space)
# ============================================================================
function rm_local(e11, e22, e12, ep11, ep22, ep12, ep33, ep_eq)
    ee11 = e11 - ep11; ee22 = e22 - ep22; ee12 = e12 - ep12; ee33 = -ep33
    tr = ee11 + ee22 + ee33
    s11_tr = λ_lame*tr + 2μ_lame*ee11; s22_tr = λ_lame*tr + 2μ_lame*ee22
    s33_tr = λ_lame*tr + 2μ_lame*ee33; s12_tr = 2μ_lame*ee12
    σm = (s11_tr + s22_tr + s33_tr) / 3
    d11 = s11_tr - σm; d22 = s22_tr - σm; d33 = s33_tr - σm; d12 = s12_tr
    J2 = 0.5*(d11^2 + d22^2 + d33^2) + d12^2; σeq_tr = sqrt(3J2)
    σy_c = yield_stress(mat, ep_eq)
    f_trial = σeq_tr - σy_c
    if f_trial <= 0.0 || σeq_tr < 1e-10
        ψp_v = plastic_strain_energy(mat, ep_eq)
        ψe_v = tensile_elastic_strain_energy_components(ee11, ee22, ee12, ee33, λ_lame, μ_lame)
        return (ep11, ep22, ep12, ep33, ep_eq, ψp_v, ψe_v, σeq_tr)
    end

    lo = 0.0
    hi = f_trial / (3.0 * μ_lame)
    Δγ = 0.5 * hi
    tol = 1e-9 * max(σ_y0, 1.0)
    converged = false
    for _ in 1:60
        epk  = ep_eq + Δγ
        σy_k = yield_stress(mat, epk)
        fv   = (σeq_tr - 3.0 * μ_lame * Δγ) - σy_k
        if abs(fv) < tol
            converged = true
            break
        end
        if fv > 0.0
            lo = Δγ
        else
            hi = Δγ
        end
        dσy = yield_stress_derivative(mat, epk)
        dR  = -3.0 * μ_lame - dσy
        Δγ_new = abs(dR) > 1e-15 ? (Δγ - fv / dR) : 0.5 * (lo + hi)
        Δγ = (lo < Δγ_new < hi) ? Δγ_new : 0.5 * (lo + hi)
        if (hi - lo) <= 1e-14 * max(1.0, hi)
            converged = true
            break
        end
    end
    (!converged || !isfinite(Δγ)) && error("rm_local failed to converge (σeq_tr=$(σeq_tr), Δγ=$(Δγ))")

    fac = σeq_tr > 1e-14 ? 1.5 * Δγ / σeq_tr : 0.0
    ep11_n = ep11 + fac*d11; ep22_n = ep22 + fac*d22
    ep33_n = ep33 + fac*d33; ep12_n = ep12 + fac*d12
    ee11_n = e11 - ep11_n; ee22_n = e22 - ep22_n; ee12_n = e12 - ep12_n; ee33_n = -ep33_n
    ψe_v   = tensile_elastic_strain_energy_components(ee11_n, ee22_n, ee12_n, ee33_n, λ_lame, μ_lame)
    ep_new = ep_eq + Δγ
    ψp_v   = plastic_strain_energy(mat, ep_new)
    σeq_n  = max(σeq_tr - 3.0 * μ_lame * Δγ, 0.0)
    return (ep11_n, ep22_n, ep12_n, ep33_n, ep_new, ψp_v, ψe_v, σeq_n)
end

# ============================================================================
# Mesh (with 0D boundary endpoints tagged for GridapGmsh)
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
    gmsh.model.addPhysicalGroup(1, [lb], 1);   gmsh.model.setPhysicalName(1, 1, "bottom")
    gmsh.model.addPhysicalGroup(0, [p1, p2], 11); gmsh.model.setPhysicalName(0, 11, "bottom_pts")
    gmsh.model.addPhysicalGroup(1, [ll], 2);   gmsh.model.setPhysicalName(1, 2, "left")
    gmsh.model.addPhysicalGroup(0, [p4, p5], 12); gmsh.model.setPhysicalName(0, 12, "left_pts")
    gmsh.model.addPhysicalGroup(1, [lt], 3);   gmsh.model.setPhysicalName(1, 3, "top")
    gmsh.model.addPhysicalGroup(0, [p3, p4], 13); gmsh.model.setPhysicalName(0, 13, "top_pts")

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
            (ep11, ep22, ep12, ep33, epeq, ψp, ψe, σeq) =
                rm_local(eq[1,1], eq[2,2], eq[1,2],
                         st.εp11[gid], st.εp22[gid], st.εp12[gid],
                         st.εp33[gid], st.εp_eq[gid])
            st.εp11[gid] = ep11; st.εp22[gid] = ep22
            st.εp12[gid] = ep12; st.εp33[gid] = ep33; st.εp_eq[gid] = epeq
            st.ψe[gid] = ψe; st.ψp[gid] = ψp; st.σeq[gid] = σeq
            st.HI[gid] = max(st.HI[gid], ψe + η_plastic*ψp)
        end
    end
    compute_σp!(st)
end

function sync_fatigue_ref!(st::HoleState, offsets, nqp_cell, s_field, cpc)
    s_v = evaluate(s_field, cpc)
    for ic in 1:length(s_v)
        for iq in 1:nqp_cell[ic]
            gid = offsets[ic] + iq
            s_qp = s_v[ic] isa Number ? s_v[ic] : s_v[ic][iq]
            gs = g_degradation(clamp(Float64(s_qp), 0.0, 1.0), η_stab)
            st.ψd_old[gid] = gs * (st.ψe[gid] + η_plastic * st.ψp[gid])
        end
    end
end

"""
    accumulate_fatigue!(st, offsets, nqp_cell, s_field, cpc, Δα)

Accumulate positive increments of instantaneous fatigue driving force
α̃ = g(d)[ψ_e⁺ + β ψ_p] for one converged substep into Δα (Eq. 20).
"""
function accumulate_fatigue!(st::HoleState, offsets, nqp_cell, s_field, cpc, Δα)
    s_v = evaluate(s_field, cpc)
    for ic in 1:length(s_v)
        for iq in 1:nqp_cell[ic]
            gid = offsets[ic] + iq
            s_qp = s_v[ic] isa Number ? s_v[ic] : s_v[ic][iq]
            gs = g_degradation(clamp(Float64(s_qp), 0.0, 1.0), η_stab)
            ψd = gs * (st.ψe[gid] + η_plastic * st.ψp[gid])
            Δα[gid] += max(0.0, ψd - st.ψd_old[gid])
            st.ψd_old[gid] = ψd
        end
    end
end

# ============================================================================
# Solvers (QP-level with cached LU factorization & residual-checked Picard)
# ============================================================================
function solve_u_hole!(uh, V, U, dΩ, Ω, cpc, st::HoleState, snap::PlasticSnapshot,
                       offsets, nqp_cell, w_norm, s_field, load_term)
    gs_cf = g_degradation.(s_field, η_stab)
    a(u, v) = ∫(gs_cf * (λ_lame*tr(ε(u))*tr(ε(v)) + 2μ_lame*(ε(u)⊙ε(v)))) * dΩ
    A    = assemble_matrix(a, U, V)
    F_lu = lu(A)
    uh_D = FEFunction(U, zeros(num_free_dofs(U)))

    function build_rhs()
        σp_cf = qp_weighted_tensor_cellfield(st.σp11, st.σp12, st.σp22,
                                             w_norm, offsets, nqp_cell, Ω)
        if load_term === nothing
            return assemble_vector(v -> ∫(gs_cf * (σp_cf ⊙ ε(v))) * dΩ - a(uh_D, v), V)
        else
            return assemble_vector(v -> ∫(gs_cf * (σp_cf ⊙ ε(v))) * dΩ + load_term(v) - a(uh_D, v), V)
        end
    end

    # Start Picard from step-initial plastic state
    restore_plastic!(st, snap)
    compute_σp!(st)
    b      = build_rhs()
    u_free = copy(get_free_dof_values(uh))
    uh_c   = uh
    converged = false
    rel_res   = Inf
    u_change  = Inf

    for _ in 1:max_picard
        u_old  = u_free
        u_free = F_lu \ b
        uh_c   = FEFunction(U, u_free)

        update_plasticity!(st, snap, offsets, nqp_cell, uh_c, cpc)
        b_new = build_rhs()

        Au = A * u_free
        denom_r  = max(norm(b_new), norm(Au), 1e-12)
        rel_res  = norm(Au - b_new) / denom_r
        u_change = norm(u_free - u_old) / (norm(u_free) + 1e-12)
        b = b_new

        if rel_res < tol_picard && (rel_res < 1e-12 || u_change < tol_picard)
            converged = true
            break
        end
    end

    if !converged
        @warn "solve_u_hole! Picard did not converge in $(max_picard) iterations (rel_res=$(rel_res), u_change=$(u_change))"
    end
    return uh_c
end

function solve_s_hole!(sh_min, V_s, S_s, dΩ, Ω, st::HoleState,
                       offsets, nqp_cell, w_norm)
    HI_cf = qp_weighted_scalar_cellfield(st.HI, w_norm, offsets, nqp_cell, Ω)
    # Evaluate nonlinear fatigue degradation pointwise at QPs before quadrature-weighted averaging
    f_qp  = [fatigue_degradation_threshold(st.α_bar[i], α_T) for i in 1:st.nqp]
    f_cf  = qp_weighted_scalar_cellfield(f_qp, w_norm, offsets, nqp_cell, Ω)

    a_s(s, δs) = ∫((2.0*HI_cf + f_cf*Gc_val/l_0)*s*δs + (f_cf*Gc_val*l_0)*(∇(s)⋅∇(δs))) * dΩ
    l_s(δs)    = ∫(2.0*HI_cf*δs) * dΩ
    op = AffineFEOperator(a_s, l_s, S_s, V_s)
    sh_new = solve(op)

    sv = copy(get_free_dof_values(sh_new))
    sv_lb = get_free_dof_values(sh_min)
    n_bad = 0
    @inbounds for i in eachindex(sv)
        if !isfinite(sv[i])
            n_bad += 1
        else
            sv[i] = clamp(max(sv[i], sv_lb[i]), 0.0, 1.0)
        end
    end
    n_bad > 0 && error("solve_s_hole! encountered $(n_bad) NaN/Inf DOFs")
    return FEFunction(S_s, sv)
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
function run_simulation(case_name, is_force, N_target)
    outdir = joinpath(OUTPUT_BASE, case_name); mkpath(outdir)
    println("\n" * "="^60)
    println("  HOLE PLATE: $(uppercase(case_name)) control (N_target=$(N_target), αT=$(α_T))")
    println("="^60)

    msh_file = joinpath(outdir, "mesh.msh")
    create_mesh(msh_file)
    model = GmshDiscreteModel(msh_file)
    labels = get_face_labeling(model)
    add_tag_from_tags!(labels, "bottom_all", ["bottom", "bottom_pts"])
    add_tag_from_tags!(labels, "left_all",   ["left",   "left_pts"])
    add_tag_from_tags!(labels, "top_all",    ["top",    "top_pts"])

    Ω = Triangulation(model)
    @assert num_cell_dims(Ω) == 2 && num_cells(Ω) > 0 "Mesh generation produced no 2D triangles"
    dΩ = Measure(Ω, quad_degree)
    offsets, nqp_cell, total_nqp = build_qp_info(Ω, quad_degree)
    w_norm = build_qp_weights(Ω, quad_degree, offsets, nqp_cell, total_nqp)
    cpc = get_cell_points(CellQuadrature(Ω, quad_degree))
    cpc_snap = get_cell_points(CellQuadrature(Ω, 2))
    cell_coords = get_cell_coordinates(Ω)
    println("  Nodes: $(num_vertices(model)), Elements: $(num_cells(Ω)), QPs: $(total_nqp)")
    flush(stdout)

    st = HoleState(total_nqp)
    V_s = TestFESpace(model, ReferenceFE(lagrangian, Float64, 1); conformity=:H1)
    S_s = TrialFESpace(V_s)
    sh = FEFunction(S_s, zeros(num_free_dofs(S_s)))

    reffe_u = ReferenceFE(lagrangian, VectorValue{2,Float64}, 1)
    Γ_top = BoundaryTriangulation(model; tags="top"); dΓ = Measure(Γ_top, quad_degree)
    if is_force
        V = TestFESpace(model, reffe_u; conformity=:H1,
            dirichlet_tags=["bottom_all", "left_all"],
            dirichlet_masks=[(false, true), (true, false)])
        U0 = TrialFESpace(V, [VectorValue(0.0, 0.0), VectorValue(0.0, 0.0)])
        load_term = lv -> (v -> ∫(VectorValue(0.0, lv) ⋅ v) * dΓ)
        U_builder = lv -> U0
    else
        V = TestFESpace(model, reffe_u; conformity=:H1,
            dirichlet_tags=["bottom_all", "left_all", "top_all"],
            dirichlet_masks=[(false, true), (true, false), (false, true)])
        U0 = TrialFESpace(V, [VectorValue(0.0, 0.0), VectorValue(0.0, 0.0), VectorValue(0.0, 0.0)])
        load_term = lv -> nothing
        U_builder = lv -> TrialFESpace(V, [VectorValue(0.0, 0.0), VectorValue(0.0, 0.0), VectorValue(0.0, lv)])
    end
    uh = FEFunction(U0, zeros(num_free_dofs(U0)))

    lmin = is_force ? f_min : u_min_load
    lmax = is_force ? f_max : u_max_load
    snap_targets = is_force ? (20, 80, 140) : (20, 210, 400)

    # Smooth triangular load cycle matching Fig. 6: 0 -> lmax -> lmin -> 0 (40 substeps)
    seg1 = range(0.0,  lmax, length=n_steps_quarter + 1)[2:end]
    seg2 = range(lmax, lmin, length=2*n_steps_quarter + 1)[2:end]
    seg3 = range(lmin, 0.0,  length=n_steps_quarter + 1)[2:end]
    cycle_loads = vcat(collect(seg1), collect(seg2), collect(seg3))

    cycle_hist = Int[]; a_hist = Float64[]; da_hist = Float64[]
    N_phys = 0
    t_all = time()

    while N_phys < N_target
        base_jump = N_phys < n_ramp_cycles ? 1 : cycle_jump
        njump = next_cycle_jump(N_phys, N_target, base_jump, snap_targets)
        Δα_cycle = zeros(total_nqp)
        t0 = time()

        for lv in cycle_loads
            U = U_builder(lv)
            step_snap = snapshot_plastic(st)
            sh_step_start = sh

            # ---- Coupled AM (staggered) loop with step-start rollback ----
            for _ in 1:max_am_iter
                sv_old = copy(get_free_dof_values(sh))
                uh = solve_u_hole!(uh, V, U, dΩ, Ω, cpc, st, step_snap,
                                   offsets, nqp_cell, w_norm, sh, load_term(lv))
                sh_new = solve_s_hole!(sh_step_start, V_s, S_s, dΩ, Ω, st,
                                       offsets, nqp_cell, w_norm)
                am_err = norm(get_free_dof_values(sh_new) - sv_old) /
                         (norm(get_free_dof_values(sh_new)) + 1e-14)
                sh = sh_new
                am_err < tol_am && break
            end
            accumulate_fatigue!(st, offsets, nqp_cell, sh, cpc, Δα_cycle)
        end

        st.α_bar .+= njump .* Δα_cycle
        N_phys += njump

        # Re-solve phase field after cycle-jump extrapolation
        sh = solve_s_hole!(sh, V_s, S_s, dΩ, Ω, st, offsets, nqp_cell, w_norm)

        # Synchronize displacement & fatigue reference at lv = 0.0 with post-jump sh
        post_snap = snapshot_plastic(st)
        uh = solve_u_hole!(uh, V, U_builder(0.0), dΩ, Ω, cpc, st, post_snap,
                           offsets, nqp_cell, w_norm, sh, load_term(0.0))
        sync_fatigue_ref!(st, offsets, nqp_cell, sh, cpc)

        x_tip = track_crack_tip_x(sh, Ω, R_hole, 0.0, l_0; tol=0.5)
        push!(cycle_hist, N_phys); push!(a_hist, x_tip); push!(da_hist, x_tip - R_hole)

        max_s = maximum(get_free_dof_values(sh))
        @printf("  N_phys=%4d  max(s)=%.4f  max(ᾱ)=%.2f  a=%.2f mm  Δa=%.2f mm  (%.1fs)\n",
                N_phys, max_s, maximum(st.α_bar), x_tip, x_tip - R_hole, time() - t0)
        flush(stdout)

        if N_phys in snap_targets
            s_at = evaluate(sh, cpc_snap)
            s_cell = [mean(clamp.(Float64.(s_at[i]), 0.0, 1.0)) for i in 1:num_cells(Ω)]
            plot_cell_scalar_png(cell_coords, s_cell;
                title="Perforated plate ($(case_name)) | N=$(N_phys)",
                out_file=joinpath(outdir, "damage_N$(lpad(N_phys,4,'0')).png"),
                dpi=220, cmap=:jet, vmin=0.0, vmax=1.0)

            ψdrive = st.ψe .+ η_plastic .* st.ψp
            ψcell  = qp_weighted_cell_vals(ψdrive, w_norm, offsets, nqp_cell)
            ψmax   = quantile(ψcell, 0.98)
            ψmax   = ψmax > 0.0 ? ψmax : max(maximum(ψcell), 1e-12)
            plot_cell_scalar_png(cell_coords, ψcell;
                title="Driving energy density ($(case_name)) | N=$(N_phys)",
                out_file=joinpath(outdir, "drive_N$(lpad(N_phys,4,'0')).png"),
                dpi=220, cmap=:turbo, vmin=0.0, vmax=ψmax)

            epspeq_cf  = qp_weighted_scalar_cellfield(st.εp_eq, w_norm, offsets, nqp_cell, Ω)
            psip_cf    = qp_weighted_scalar_cellfield(st.ψp,    w_norm, offsets, nqp_cell, Ω)
            sigmaeq_cf = qp_weighted_scalar_cellfield(st.σeq,   w_norm, offsets, nqp_cell, Ω)
            αbar_cf    = qp_weighted_scalar_cellfield(st.α_bar, w_norm, offsets, nqp_cell, Ω)
            write_state_vtk(Ω, joinpath(outdir, "result_N$(lpad(N_phys,4,'0'))");
                            d=sh, u=uh, epspeq=epspeq_cf, psip=psip_cf,
                            sigmaeq=sigmaeq_cf, alpha_bar=αbar_cf, nsubcells=2)
        end

        if x_tip >= L_half - 2.0 * l_0
            println("  Ligament fractured (x_tip=$(round(x_tip, digits=2)) mm).")
            break
        end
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
