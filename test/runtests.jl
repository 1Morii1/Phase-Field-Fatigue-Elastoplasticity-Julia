ENV["GKSwstype"] = "100"

using Test
using LinearAlgebra
using DelimitedFiles
using Gmsh: gmsh
using Gridap
using Gridap.Geometry
using Gridap.TensorValues
using Gridap.CellData
using Gridap.FESpaces
using GridapGmsh
using ElastoPlasticFatiguePF

@testset "ElastoPlasticFatiguePF" begin

    @testset "Materials & Hardening" begin
        mat_pl = MaterialData(210_000.0, 0.3, 440.0, 0.1)
        @test mat_pl.G ≈ 210_000.0 / (2.0 * 1.3)
        @test mat_pl.λ ≈ 210_000.0 * 0.3 / (1.3 * 0.4)
        @test yield_stress(mat_pl, 0.0) ≈ 440.0
        @test plastic_strain_energy(mat_pl, 0.0) == 0.0

        # Derivative check via central finite differences
        h = 1e-7
        for α in (1e-4, 1e-2, 0.05)
            fd = (yield_stress(mat_pl, α + h) - yield_stress(mat_pl, α - h)) / (2.0 * h)
            @test isapprox(yield_stress_derivative(mat_pl, α), fd; rtol=1e-6)
        end

        # Analytical plastic strain energy vs composite Simpson integration
        α_end = 0.05
        n_simpson = 2000
        xs = range(0.0, α_end, length=n_simpson + 1)
        dx = step(xs)
        ys = [yield_stress(mat_pl, x) for x in xs]
        ψp_num = (dx / 3.0) * (ys[1] + ys[end] +
                               4.0 * sum(ys[2:2:end-1]) +
                               2.0 * sum(ys[3:2:end-2]))
        @test isapprox(plastic_strain_energy(mat_pl, α_end), ψp_num; rtol=1e-7)

        # Linear isotropic hardening
        mat_lin = MaterialData(1.61e5, 0.3, 900.0, 0.0; H=14_600.0, linear=true)
        α_test = 0.02
        @test yield_stress(mat_lin, α_test) ≈ 900.0 + 14_600.0 * α_test
        @test yield_stress_derivative(mat_lin, α_test) == 14_600.0
        @test plastic_strain_energy(mat_lin, α_test) ≈ 900.0 * α_test + 0.5 * 14_600.0 * α_test^2

        # Plane-strain stiffness tensor matches component-wise Hooke's law
        C = elastic_stiffness_2D(mat_pl)
        ε_test = SymTensorValue{2,Float64}(1.2e-3, -4.0e-4, -3.0e-4)
        σ_tensor = C ⊙ ε_test
        σ11, σ22, _, σ12 = elastic_stress_components_plane_strain(ε_test, PlasticStateData(), mat_pl)
        @test σ_tensor[1,1] ≈ σ11
        @test σ_tensor[2,2] ≈ σ22
        @test σ_tensor[1,2] ≈ σ12
    end

    @testset "Plane-Strain 3D J2 Return Mapping" begin
        mat_pl  = MaterialData(210_000.0, 0.3, 440.0, 0.1)
        mat_lin = MaterialData(1.61e5, 0.3, 900.0, 0.0; H=14_600.0, linear=true)
        C_pl    = elastic_stiffness_2D(mat_pl)
        η       = 1e-6

        # 1. Purely elastic step
        ps_el = PlasticStateData()
        ε_el  = SymTensorValue{2,Float64}(5e-4, 1e-4, 0.0)
        σ_el  = return_mapping!(ε_el, ps_el, mat_pl, 0.3, η; update_state=true)
        @test ps_el.εp_eq == 0.0
        @test ps_el.εp33  == 0.0
        @test σ_el ≈ g_degradation(0.3, η) * (C_pl ⊙ ε_el)

        # 2. Plastic yielding for both power-law and linear hardening
        ε_pl = SymTensorValue{2,Float64}(0.01, 0.004, -0.002)
        for mat in (mat_pl, mat_lin)
            ps = PlasticStateData()
            # Trial call must not mutate state
            σ_trial = return_mapping!(ε_pl, ps, mat, 0.25, η; update_state=false)
            @test ps.εp_eq == 0.0
            @test ps.εp33  == 0.0

            # Updating call
            σ_upd = return_mapping!(ε_pl, ps, mat, 0.25, η; update_state=true)
            @test σ_upd ≈ σ_trial
            @test ps.εp_eq > 0.0
            # Plastic incompressibility: tr(Δεp) = 0
            @test abs(ps.εp[1,1] + ps.εp[2,2] + ps.εp33) < 1e-12
            # Yield consistency in undamaged effective stress space
            σeq_eff = effective_von_mises(ε_pl, ps, mat)
            @test abs(σeq_eff - yield_stress(mat, ps.εp_eq)) < 1e-7

            # Nominal stress equals g(s) * undamaged stress
            σ11, σ22, _, σ12 = elastic_stress_components_plane_strain(ε_pl, ps, mat)
            @test σ_upd ≈ g_degradation(0.25, η) * SymTensorValue{2,Float64}(σ11, σ12, σ22)

            # Elastic unloading (within elastic domain) preserves εp_eq
            εp_eq_peak = ps.εp_eq
            return_mapping!(0.85 * ε_pl, ps, mat, 0.25, η; update_state=true)
            @test ps.εp_eq == εp_eq_peak
            @test effective_von_mises(0.85 * ε_pl, ps, mat) < yield_stress(mat, εp_eq_peak)
        end

        # 3. Effective-stress decoupling: phase field s does not alter plastic evolution
        ps_s0 = PlasticStateData()
        ps_s8 = PlasticStateData()
        σ_s0 = return_mapping!(ε_pl, ps_s0, mat_pl, 0.0, η; update_state=true)
        σ_s8 = return_mapping!(ε_pl, ps_s8, mat_pl, 0.8, η; update_state=true)
        @test ps_s0.εp_eq ≈ ps_s8.εp_eq
        @test ps_s0.εp33  ≈ ps_s8.εp33
        @test σ_s8 ≈ (g_degradation(0.8, η) / g_degradation(0.0, η)) * σ_s0
    end

    @testset "Amor Energy Split & Fatigue Degradation" begin
        mat = MaterialData(210_000.0, 0.3, 440.0, 0.1)
        K   = mat.λ + (2.0 / 3.0) * mat.G
        ps0 = PlasticStateData()

        # Plane-strain in-plane equibiaxial tension vs compression (ε33 = 0)
        e = 1e-3
        ε_ten = SymTensorValue{2,Float64}(e, 0.0, e)
        ε_com = SymTensorValue{2,Float64}(-e, 0.0, -e)
        tr_e  = 2.0 * e
        dev_norm2 = (e - tr_e / 3.0)^2 + (e - tr_e / 3.0)^2 + (-tr_e / 3.0)^2

        ψ_ten = tensile_elastic_strain_energy(ε_ten, ps0, mat)
        ψ_com = tensile_elastic_strain_energy(ε_com, ps0, mat)
        @test ψ_ten ≈ 0.5 * K * tr_e^2 + mat.G * dev_norm2
        @test ψ_com ≈ mat.G * dev_norm2
        @test ψ_ten - ψ_com ≈ 0.5 * K * tr_e^2

        # Consistency with component-level interface (including non-zero plastic strain)
        ps = PlasticStateData(SymTensorValue{2,Float64}(2e-4, -1e-4, -1e-4), -1e-4, 3e-4)
        ε_mix = SymTensorValue{2,Float64}(1.5e-3, 3e-4, -2e-4)
        ψ_a = tensile_elastic_strain_energy(ε_mix, ps, mat)
        ψ_b = tensile_elastic_strain_energy_components(
            ε_mix[1,1] - ps.εp[1,1],
            ε_mix[2,2] - ps.εp[2,2],
            ε_mix[1,2] - ps.εp[1,2],
            -ps.εp33, mat.λ, mat.G
        )
        @test ψ_a ≈ ψ_b

        # Fatigue degradation functions
        αT = 11.25
        @test fatigue_degradation_threshold(0.0, αT) == 1.0
        @test fatigue_degradation_threshold(0.5 * αT, αT) == 1.0
        @test fatigue_degradation_threshold(αT, αT) == 1.0
        @test isapprox(fatigue_degradation_threshold(αT + 1e-10, αT), 1.0; atol=1e-9)
        @test fatigue_degradation_threshold(3.0 * αT, αT) ≈ 0.25
        @test fatigue_degradation_threshold(10.0 * αT, αT) < fatigue_degradation_threshold(3.0 * αT, αT)

        @test fatigue_degradation_smooth(0.0, αT) == 1.0
        @test fatigue_degradation_smooth(αT, αT) ≈ 0.25
        @test fatigue_degradation_smooth(5.0 * αT, αT) < fatigue_degradation_smooth(αT, αT)
    end

    @testset "Solvers, Caches, Lifting, Rollback & Trackers" begin
        model  = simplexify(CartesianDiscreteModel((0.0, 1.0, 0.0, 1.0), (4, 4)))
        labels = get_face_labeling(model)
        add_tag_from_tags!(labels, "bottom_all", ["tag_1", "tag_2", "tag_5"])
        add_tag_from_tags!(labels, "top_all",    ["tag_3", "tag_4", "tag_6"])
        add_tag_from_tags!(labels, "right_all",  ["tag_2", "tag_4", "tag_8"])

        Ω  = Triangulation(model)
        dΩ = Measure(Ω, 2)
        n_cells = num_cells(Ω)
        @test n_cells == 32

        # QP offset metadata helper
        offsets, nqp_cell, total_nqp = build_qp_info(Ω, 4)
        @test length(offsets) == n_cells
        @test sum(nqp_cell) == total_nqp
        @test all(==(6), nqp_cell)
        @test offsets[1] == 0
        @test offsets[end] + nqp_cell[end] == total_nqp

        mat      = MaterialData(210_000.0, 0.3, 440.0, 0.1)
        C_tensor = elastic_stiffness_2D(mat)
        η_stab   = 1e-6

        reffe_u = ReferenceFE(lagrangian, VectorValue{2,Float64}, 1)
        V_u = TestFESpace(model, reffe_u; conformity=:H1,
                          dirichlet_tags=["bottom_all", "top_all"],
                          dirichlet_masks=[(true, true), (false, true)])
        U_u1 = TrialFESpace(V_u, [x -> VectorValue(0.0, 0.0), x -> VectorValue(0.0, 0.006)])
        U_u2 = TrialFESpace(V_u, [x -> VectorValue(0.0, 0.0), x -> VectorValue(0.0, 0.008)])

        V_s   = TestFESpace(model, ReferenceFE(lagrangian, Float64, 1); conformity=:H1)
        U_s   = TrialFESpace(V_s)
        V_dg0 = FESpace(model, ReferenceFE(lagrangian, Float64, 0); conformity=:L2)

        cpc = get_cell_points(CellQuadrature(Ω, 2))
        sh0 = interpolate_everywhere(x -> 0.0, U_s)

        # Cached vs uncached elastoplastic solve consistency
        ps_cached   = [PlasticStateData() for _ in 1:n_cells]
        ps_uncached = [PlasticStateData() for _ in 1:n_cells]
        u_cache     = DisplacementCache(U_u1, V_u)

        uh_c = solve_equilibrium(sh0, ps_cached, V_u, U_u1, dΩ, Ω, zero(U_u1),
                                 cpc, mat, C_tensor, η_stab;
                                 max_picard=80, picard_tol=1e-6, aa_depth=5,
                                 strict=true, cache=u_cache)
        uh_u = solve_equilibrium(sh0, ps_uncached, V_u, U_u1, dΩ, Ω, zero(U_u1),
                                 cpc, mat, C_tensor, η_stab;
                                 max_picard=80, picard_tol=1e-6, aa_depth=5,
                                 strict=true, cache=nothing)

        @test u_cache.factorizations == 1
        @test u_cache.hits == 0
        @test norm(get_free_dof_values(uh_c) - get_free_dof_values(uh_u)) < 1e-10
        @test maximum(ps.εp_eq for ps in ps_cached) > 0.0
        @test all(ps_cached[i].εp_eq ≈ ps_uncached[i].εp_eq for i in 1:n_cells)

        # Second solve with bit-identical operator & phase field hits DisplacementCache
        uh_c2 = solve_equilibrium(sh0, ps_cached, V_u, U_u2, dΩ, Ω, uh_c,
                                  cpc, mat, C_tensor, η_stab;
                                  max_picard=80, picard_tol=1e-6, aa_depth=5,
                                  strict=true, cache=u_cache)
        @test u_cache.factorizations == 1
        @test u_cache.hits == 1
        @test maximum(compute_effective_von_mises(uh_c2, ps_cached, mat, Ω, cpc)) > mat.σy0

        # Regression (P0): DisplacementCache invalidates when η_stab or C_tensor changes
        sh_hi = interpolate_everywhere(x -> 0.999, U_s)
        ps_e1 = [PlasticStateData() for _ in 1:n_cells]
        ps_e2 = [PlasticStateData() for _ in 1:n_cells]
        ps_e2_ref = [PlasticStateData() for _ in 1:n_cells]
        uc_op = DisplacementCache(U_u1, V_u)
        solve_equilibrium(sh_hi, ps_e1, V_u, U_u1, dΩ, Ω, zero(U_u1),
                          cpc, mat, C_tensor, 1e-6; strict=true, cache=uc_op)
        uh_eta_c = solve_equilibrium(sh_hi, ps_e2, V_u, U_u1, dΩ, Ω, zero(U_u1),
                                     cpc, mat, C_tensor, 1e-8; strict=true, cache=uc_op)
        uh_eta_ref = solve_equilibrium(sh_hi, ps_e2_ref, V_u, U_u1, dΩ, Ω, zero(U_u1),
                                       cpc, mat, C_tensor, 1e-8; strict=true, cache=nothing)
        @test uc_op.factorizations == 2
        @test uc_op.hits == 0
        @test norm(get_free_dof_values(uh_eta_c) - get_free_dof_values(uh_eta_ref)) < 1e-10

        # Non-convergence with strict=true throws and leaves plastic_states untouched
        ps_before = [copy_plastic_state(ps) for ps in ps_cached]
        U_u_big   = TrialFESpace(V_u, [x -> VectorValue(0.0, 0.0), x -> VectorValue(0.0, 0.05)])
        @test_throws EquilibriumNonConvergenceError solve_equilibrium(
            sh0, ps_cached, V_u, U_u_big, dΩ, Ω, uh_c2,
            cpc, mat, C_tensor, η_stab;
            max_picard=1, picard_tol=1e-15, aa_depth=0, strict=true, cache=u_cache
        )
        @test all(ps_cached[i].εp_eq == ps_before[i].εp_eq &&
                  ps_cached[i].εp33  == ps_before[i].εp33  &&
                  ps_cached[i].εp    == ps_before[i].εp    for i in 1:n_cells)

        # Regression (P1): strict=false non-converged exit still pairs uh and plastic_states
        ps_nf = [copy_plastic_state(ps) for ps in ps_cached]
        uh_nf = @test_logs (:warn, r"did not converge") solve_equilibrium(
            sh0, ps_nf, V_u, U_u_big, dΩ, Ω, uh_c2,
            cpc, mat, C_tensor, η_stab;
            max_picard=1, picard_tol=1e-15, aa_depth=0, strict=false, cache=u_cache
        )
        σeq_nf = compute_effective_von_mises(uh_nf, ps_nf, mat, Ω, cpc)
        @test all(σeq_nf[i] <= yield_stress(mat, ps_nf[i].εp_eq) + 1e-5 for i in 1:n_cells)

        # StaggerNonConvergenceError formatting check
        serr = StaggerNonConvergenceError(0.25, 10)
        @test occursin("Staggered loop did not converge", sprint(showerror, serr))

        # Phase-field cache reuse, fatigue degradation effect & irreversibility enforcement
        s_cache = PhaseFieldCache(U_s, V_s)
        H_vals  = fill(50.0, n_cells)
        f_vals  = fill(1.0, n_cells)
        H_cf    = FEFunction(V_dg0, H_vals)
        f_cf    = FEFunction(V_dg0, f_vals)

        sh1 = solve_phase_field(sh0, H_cf, nothing, V_s, U_s, dΩ;
                                Gc=2.7, l0=0.1, αT=11.25,
                                cache=s_cache, H_key=H_vals, f_key=f_vals, f_field=f_cf)
        s1_vals = get_free_dof_values(sh1)
        @test s_cache.solves == 1
        @test s_cache.hits == 0
        @test all(0.0 .<= s1_vals .<= 1.0)
        @test maximum(s1_vals) > 0.0

        # Lower bound higher than raw solution is enforced while hitting cache
        sh_lb = interpolate_everywhere(x -> 0.9, U_s)
        sh2 = solve_phase_field(sh_lb, H_cf, nothing, V_s, U_s, dΩ;
                                Gc=2.7, l0=0.1, αT=11.25,
                                cache=s_cache, H_key=H_vals, f_key=f_vals, f_field=f_cf)
        @test s_cache.solves == 1
        @test s_cache.hits == 1
        @test all(get_free_dof_values(sh2) .>= get_free_dof_values(sh_lb))

        # Regression (P0): PhaseFieldCache invalidates when Gc or l0 changes
        sh_gc2 = solve_phase_field(sh0, H_cf, nothing, V_s, U_s, dΩ;
                                   Gc=5.4, l0=0.1, αT=11.25,
                                   cache=s_cache, H_key=H_vals, f_key=f_vals, f_field=f_cf)
        sh_gc2_ref = solve_phase_field(sh0, H_cf, nothing, V_s, U_s, dΩ;
                                       Gc=5.4, l0=0.1, αT=11.25,
                                       cache=nothing, f_field=f_cf)
        @test s_cache.solves == 2
        @test norm(get_free_dof_values(sh_gc2) - get_free_dof_values(sh_gc2_ref)) < 1e-12
        @test maximum(get_free_dof_values(sh_gc2)) < maximum(s1_vals)

        # Fatigue degradation (ᾱ > αT => f < 1) strictly increases damage
        f_deg = fill(fatigue_degradation_threshold(30.0, 11.25), n_cells)
        sh_deg = solve_phase_field(sh0, H_cf, nothing, V_s, U_s, dΩ;
                                   Gc=2.7, l0=0.1, αT=11.25,
                                   cache=s_cache, H_key=H_vals, f_key=f_deg,
                                   f_field=FEFunction(V_dg0, f_deg))
        @test maximum(get_free_dof_values(sh_deg)) > maximum(s1_vals)

        # Regression (P1): nonzero Dirichlet BC lifting on phase field (cached & uncached)
        V_s_dir  = TestFESpace(model, ReferenceFE(lagrangian, Float64, 1);
                               conformity=:H1, dirichlet_tags=["right_all"])
        U_s_dir1 = TrialFESpace(V_s_dir, x -> 1.0)
        U_s_dir2 = TrialFESpace(V_s_dir, x -> 0.5)
        H_zero   = zeros(n_cells)
        f_ones   = ones(n_cells)
        H_zcf    = FEFunction(V_dg0, H_zero)
        f_ocf    = FEFunction(V_dg0, f_ones)
        sh_min_d = FEFunction(U_s_dir1, zeros(num_free_dofs(U_s_dir1)))
        sc_dir   = PhaseFieldCache(U_s_dir1, V_s_dir)

        sh_dir_c = solve_phase_field(sh_min_d, H_zcf, nothing, V_s_dir, U_s_dir1, dΩ;
                                     Gc=2.7, l0=0.3, αT=11.25,
                                     cache=sc_dir, H_key=H_zero, f_key=f_ones, f_field=f_ocf)
        sh_dir_u = solve_phase_field(sh_min_d, H_zcf, nothing, V_s_dir, U_s_dir1, dΩ;
                                     Gc=2.7, l0=0.3, αT=11.25,
                                     cache=nothing, f_field=f_ocf)
        a_ref(s, ϕ) = ∫((2.7 / 0.3) * s * ϕ + (2.7 * 0.3) * (∇(s) ⋅ ∇(ϕ))) * dΩ
        b_ref(ϕ)    = ∫(0.0 * ϕ) * dΩ
        sh_dir_ref  = solve(AffineFEOperator(a_ref, b_ref, U_s_dir1, V_s_dir))

        @test maximum(get_free_dof_values(sh_dir_c)) > 0.2
        @test norm(get_free_dof_values(sh_dir_c) - get_free_dof_values(sh_dir_ref)) < 1e-12
        @test norm(get_free_dof_values(sh_dir_u) - get_free_dof_values(sh_dir_ref)) < 1e-12

        # Changing Dirichlet value invalidates PhaseFieldCache
        sh_min_d2 = FEFunction(U_s_dir2, zeros(num_free_dofs(U_s_dir2)))
        sh_dir_c2 = solve_phase_field(sh_min_d2, H_zcf, nothing, V_s_dir, U_s_dir2, dΩ;
                                      Gc=2.7, l0=0.3, αT=11.25,
                                      cache=sc_dir, H_key=H_zero, f_key=f_ones, f_field=f_ocf)
        @test sc_dir.solves == 2
        @test norm(get_free_dof_values(sh_dir_c2) - 0.5 .* get_free_dof_values(sh_dir_ref)) < 1e-12

        # Regression (P1/P2): non-tautological & constrained crack-tip tracking
        sh_x = interpolate_everywhere(x -> x[1] <= 0.75 + 1e-9 ? 1.0 : 0.0, U_s)
        sh_y = interpolate_everywhere(x -> x[2] <= 0.75 + 1e-9 ? 1.0 : 0.0, U_s)
        @test track_crack_tip_x(sh_x, Ω, 0.2, 0.5, 0.1; tol=0.5) ≈ 0.75
        @test track_crack_tip_y(sh_y, Ω, 0.2, 0.5, 0.1; tol=0.5) ≈ 0.75
        @test track_crack_tip_x(sh_dir_c, Ω, 0.0, 0.5, 0.1; tol=0.5) ≈ 1.0

        # VTK export smoke check
        mktempdir() do tmpdir
            vtk_base = joinpath(tmpdir, "state_test")
            write_state_vtk(Ω, vtk_base; d=sh1, u=uh_c2,
                            epspeq=CellField([ps.εp_eq for ps in ps_cached], Ω))
            @test isfile(vtk_base * ".vtu")
            @test filesize(vtk_base * ".vtu") > 0
        end
    end

    @testset "Hole-Plate Corner BC Non-Overlap Regression" begin
        mktempdir() do tmpdir
            msh_file = joinpath(tmpdir, "hole_corner.msh")
            gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0)
            gmsh.model.add("perf_test")
            L_half = 30.0; R_hole = 6.0; h = 3.0
            p1 = gmsh.model.geo.addPoint(R_hole, 0, 0, h)
            p2 = gmsh.model.geo.addPoint(L_half, 0, 0, h)
            p3 = gmsh.model.geo.addPoint(L_half, L_half, 0, h)
            p4 = gmsh.model.geo.addPoint(0, L_half, 0, h)
            p5 = gmsh.model.geo.addPoint(0, R_hole, 0, h)
            p0 = gmsh.model.geo.addPoint(0, 0, 0, h)
            lb = gmsh.model.geo.addLine(p1, p2)
            lr = gmsh.model.geo.addLine(p2, p3)
            lt = gmsh.model.geo.addLine(p3, p4)
            ll = gmsh.model.geo.addLine(p4, p5)
            lh = gmsh.model.geo.addCircleArc(p5, p0, p1)
            cl = gmsh.model.geo.addCurveLoop([lb, lr, lt, ll, lh])
            sf = gmsh.model.geo.addPlaneSurface([cl]); gmsh.model.geo.synchronize()

            gmsh.model.addPhysicalGroup(2, [sf], 100);     gmsh.model.setPhysicalName(2, 100, "domain")
            gmsh.model.addPhysicalGroup(1, [lb], 1);       gmsh.model.setPhysicalName(1, 1, "bottom")
            gmsh.model.addPhysicalGroup(0, [p1, p2], 11);  gmsh.model.setPhysicalName(0, 11, "bottom_pts")
            gmsh.model.addPhysicalGroup(1, [ll], 2);       gmsh.model.setPhysicalName(1, 2, "left")
            gmsh.model.addPhysicalGroup(0, [p5], 12);      gmsh.model.setPhysicalName(0, 12, "left_pts")
            gmsh.model.addPhysicalGroup(1, [lt], 3);       gmsh.model.setPhysicalName(1, 3, "top")
            gmsh.model.addPhysicalGroup(0, [p3], 13);      gmsh.model.setPhysicalName(0, 13, "top_pts")
            gmsh.model.addPhysicalGroup(0, [p4], 14);      gmsh.model.setPhysicalName(0, 14, "corner_tl")
            gmsh.model.mesh.generate(2); gmsh.write(msh_file); gmsh.finalize()

            model  = GmshDiscreteModel(msh_file)
            labels = get_face_labeling(model)
            add_tag_from_tags!(labels, "bottom_all",    ["bottom", "bottom_pts"])
            add_tag_from_tags!(labels, "left_interior", ["left",   "left_pts"])
            add_tag_from_tags!(labels, "top_interior",  ["top",    "top_pts"])

            reffe_u = ReferenceFE(lagrangian, VectorValue{2,Float64}, 1)
            V = TestFESpace(model, reffe_u; conformity=:H1,
                dirichlet_tags=["bottom_all", "left_interior", "top_interior", "corner_tl"],
                dirichlet_masks=[(false, true), (true, false), (false, true), (true, true)])
            u_top_val = 0.018
            U = TrialFESpace(V, [VectorValue(0.0, 0.0), VectorValue(0.0, 0.0),
                                 VectorValue(0.0, u_top_val), VectorValue(0.0, u_top_val)])
            uh_dir = FEFunction(U, zeros(num_free_dofs(U)))

            # Verify p4 = (0, 30) enforces both ux = 0 and uy = 0.018
            u_p4 = uh_dir(Point(0.0, L_half))
            @test isapprox(u_p4[1], 0.0; atol=1e-12)
            @test isapprox(u_p4[2], u_top_val; atol=1e-12)
            u_p3 = uh_dir(Point(L_half, L_half))
            @test isapprox(u_p3[2], u_top_val; atol=1e-12)
            u_p5 = uh_dir(Point(0.0, R_hole))
            @test isapprox(u_p5[1], 0.0; atol=1e-12)
        end
    end

    @testset "End-to-End SENT Coarse Smoke Test" begin
        pkg_root = dirname(@__DIR__)
        sent_script = joinpath(pkg_root, "examples", "SENT.jl")
        mktempdir() do tmpdir
            env = copy(ENV)
            env["SENT_CYCLES"] = "2"
            env["SENT_HFINE"]  = "0.05"
            env["SENT_SNAP"]   = "2"
            env["SENT_OUT"]    = tmpdir
            cmd = setenv(`$(Base.julia_cmd()) --project=$(pkg_root) $(sent_script)`, env)
            @test success(cmd)

            csv_path = joinpath(tmpdir, "data.csv")
            @test isfile(csv_path)
            data = readdlm(csv_path, ',')
            @test size(data, 1) == 2
            @test all(isfinite, data)
            @test isfile(joinpath(tmpdir, "damage_N000002.png"))
            @test isfile(joinpath(tmpdir, "result_N000002.vtu"))
            @test isfile(joinpath(tmpdir, "crack_growth.png"))
        end
    end

end
