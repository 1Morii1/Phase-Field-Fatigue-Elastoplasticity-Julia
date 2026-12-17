# Displacement solver with Picard iteration for elastoplastic equilibrium.

"""
    compute_stress!(uh, sh, plastic_states, mat, η_stab, Ω, cell_points,
                    update_state) -> Vector{SymTensorValue{2}}

Evaluate the constitutive response per cell (strain is constant on P1 triangles;
phase field is averaged over the cell's quadrature points, which equals the
exact centroid value for symmetric rules on P1 elements).
"""
function compute_stress!(
    uh, sh,
    plastic_states::Vector{PlasticStateData},
    mat::MaterialData,
    η_stab::Float64,
    Ω, cell_points,
    update_state::Bool
)
    εh = ε(uh)
    ε_at_qp = evaluate(εh, cell_points)
    s_at_qp = evaluate(sh, cell_points)

    n_cells  = num_cells(Ω)
    σ_values = Vector{SymTensorValue{2,Float64,3}}(undef, n_cells)

    for i in 1:n_cells
        ε_cell = ε_at_qp[i][1]
        s_qps  = s_at_qp[i]
        s_mean = 0.0
        nqp    = length(s_qps)
        @inbounds for q in 1:nqp
            s_mean += clamp(Float64(s_qps[q]), 0.0, 1.0)
        end
        s_cell = s_mean / max(nqp, 1)
        σ_values[i] = return_mapping!(ε_cell, plastic_states[i],
                                      mat, s_cell, η_stab,
                                      update_state=update_state)
    end

    return σ_values
end

"""
    compute_effective_von_mises(uh, plastic_states, mat, Ω, cell_points) -> Vector{Float64}

Compute per-cell undamaged effective von Mises stress σ̃_eq (Table B.2 `sigmaeq`).
"""
function compute_effective_von_mises(
    uh,
    plastic_states::Vector{PlasticStateData},
    mat::MaterialData,
    Ω, cell_points
)
    ε_at_qp = evaluate(ε(uh), cell_points)
    n_cells = num_cells(Ω)
    σ_eq    = Vector{Float64}(undef, n_cells)
    for i in 1:n_cells
        σ_eq[i] = effective_von_mises(ε_at_qp[i][1], plastic_states[i], mat)
    end
    return σ_eq
end

"""
    solve_equilibrium(sh, plastic_states, V_u, U_u, dΩ, Ω, uh_prev, cell_points,
                      mat, C_tensor, η_stab; max_picard=50, picard_tol=1e-4,
                      extra_load=nothing, strict=false) -> FEFunction

Picard iteration for the elastoplastic equilibrium problem (Eq. 24) at a fixed
load level and phase field `sh`. The stiffness matrix is assembled and
LU-factorized once per call; convergence requires the discrete equilibrium
residual `‖A u - b(εp_new)‖ / max(‖b‖, ‖A u‖)` to fall below `picard_tol`
after updating the plastic state.
"""
function solve_equilibrium(
    sh, plastic_states,
    V_u, U_u, dΩ, Ω,
    uh_prev,
    cell_points,
    mat::MaterialData,
    C_tensor,
    η_stab::Float64;
    max_picard::Int = 50,
    picard_tol::Float64 = 1e-4,
    extra_load = nothing,
    strict::Bool = false
)
    g_s(s) = (1.0 - s)^2 + η_stab
    g_cf   = g_s ∘ sh
    n_cells = num_cells(Ω)

    plastic_start = [copy_plastic_state(ps) for ps in plastic_states]
    plastic_work  = [copy_plastic_state(ps) for ps in plastic_states]

    a(u, v) = ∫(g_cf * (C_tensor ⊙ ε(u)) ⊙ ε(v)) * dΩ
    A    = assemble_matrix(a, U_u, V_u)
    F_lu = lu(A)
    uh_D = FEFunction(U_u, zeros(num_free_dofs(U_u)))

    σp_vals = Vector{SymTensorValue{2,Float64,3}}(undef, n_cells)
    function fill_σp!(vals, pstates)
        @inbounds for i in 1:n_cells
            σp_in   = C_tensor ⊙ pstates[i].εp
            add     = mat.λ * pstates[i].εp33
            vals[i] = σp_in + SymTensorValue{2,Float64}(add, 0.0, add)
        end
        return vals
    end

    function build_rhs(vals)
        σp_field = CellField(vals, Ω)
        if extra_load === nothing
            return assemble_vector(v -> ∫(g_cf * σp_field ⊙ ε(v)) * dΩ - a(uh_D, v), V_u)
        else
            return assemble_vector(v -> ∫(g_cf * σp_field ⊙ ε(v)) * dΩ + extra_load(v) - a(uh_D, v), V_u)
        end
    end

    fill_σp!(σp_vals, plastic_work)
    b      = build_rhs(σp_vals)
    u_free = copy(get_free_dof_values(uh_prev))
    uh     = uh_prev

    converged = false
    rel_res   = Inf
    u_change  = Inf

    for _ in 1:max_picard
        u_old  = u_free
        u_free = F_lu \ b
        uh     = FEFunction(U_u, u_free)

        copy_plastic_states!(plastic_work, plastic_start)
        compute_stress!(uh, sh, plastic_work, mat, η_stab,
                        Ω, cell_points, true)

        fill_σp!(σp_vals, plastic_work)
        b_new = build_rhs(σp_vals)

        Au = A * u_free
        denom_r  = max(norm(b_new), norm(Au), 1e-12)
        rel_res  = norm(Au - b_new) / denom_r
        u_change = norm(u_free - u_old) / (norm(u_free) + 1e-12)
        b = b_new

        if rel_res < picard_tol && (rel_res < 1e-12 || u_change < picard_tol)
            converged = true
            break
        end
    end

    if !converged
        msg = "solve_equilibrium Picard did not converge in $(max_picard) iterations (rel_res=$(rel_res), u_change=$(u_change))"
        strict ? error(msg) : @warn msg
    end

    copy_plastic_states!(plastic_states, plastic_work)
    return uh
end

"""
    solve_displacement(sh, plastic_states, u_val, V_u, U_u, dΩ, Ω,
                       uh_prev, u_prev, cell_points, mat, C_tensor,
                       η_stab, u_max; max_picard=50, picard_tol=1e-4) -> FEFunction

Single-step elastoplastic equilibrium solve for the prescribed `U_u`.
(Load-path discretization is handled explicitly by the caller.)
"""
function solve_displacement(
    sh, plastic_states,
    u_val::Float64, V_u, U_u, dΩ, Ω,
    uh_prev, u_prev::Float64,
    cell_points,
    mat::MaterialData,
    C_tensor,
    η_stab::Float64,
    u_max::Float64;
    max_picard::Int = 50,
    picard_tol::Float64 = 1e-4
)
    return solve_equilibrium(sh, plastic_states, V_u, U_u, dΩ, Ω, uh_prev,
                             cell_points, mat, C_tensor, η_stab;
                             max_picard=max_picard, picard_tol=picard_tol)
end
