# Displacement solver with CHOLMOD factorization reuse and safeguarded
# Anderson-accelerated Picard iteration for elastoplastic equilibrium (Eq. 24).

struct EquilibriumNonConvergenceError <: Exception
    rel_res::Float64
    u_change::Float64
    iters::Int
end

function Base.showerror(io::IO, e::EquilibriumNonConvergenceError)
    print(io, "Equilibrium solver did not converge in $(e.iters) iterations " *
              "(rel_res=$(e.rel_res), u_change=$(e.u_change))")
end

struct StaggerNonConvergenceError <: Exception
    res::Float64
    iters::Int
end

function Base.showerror(io::IO, e::StaggerNonConvergenceError)
    print(io, "Staggered loop did not converge in $(e.iters) iterations " *
              "(res=$(e.res))")
end

# ---- Reusable CHOLMOD + CSC + exact-operator cache for displacement solves ----

mutable struct DisplacementCache
    assem::Any
    V_ref::Any
    dΩ_ref::Any
    A::Union{Nothing, SparseMatrixCSC{Float64,Int}}
    F::Any
    use_cholesky::Bool
    b_ext::Vector{Float64}
    b_p::Vector{Float64}
    b_new::Vector{Float64}
    Au::Vector{Float64}
    s_cached::Vector{Float64}
    s_dir_cached::Vector{Float64}
    C_cached::Any
    η_cached::Float64
    hits::Int
    factorizations::Int
end

function DisplacementCache(U_u, V_u)
    assem = SparseMatrixAssembler(U_u, V_u)
    ndofs = num_free_dofs(V_u)
    return DisplacementCache(
        assem, V_u, nothing, nothing, nothing, true,
        zeros(Float64, ndofs), zeros(Float64, ndofs),
        zeros(Float64, ndofs), zeros(Float64, ndofs),
        Float64[], Float64[], nothing, NaN, 0, 0
    )
end

function _factorize_u_spd!(cache_F, A::SparseMatrixCSC{Float64,Int}, use_cholesky::Bool)
    if use_cholesky
        try
            if cache_F === nothing
                return cholesky(Symmetric(A)), true
            else
                cholesky!(cache_F, Symmetric(A))
                return cache_F, true
            end
        catch e
            @warn "Displacement CHOLMOD Cholesky failed ($(typeof(e))); falling back to LU"
            return lu(A), false
        end
    else
        return lu(A), false
    end
end

# ---- Safeguarded Anderson Acceleration AA(m) ----

"""
    anderson_step!(ΔU, ΔR, u_cur, g_cur, r_cur, u_prev, r_prev, m) -> Vector{Float64}

Compute one safeguarded Anderson Acceleration step for fixed-point iteration
`u_{k+1} = g(u_k)` with residual `r_k = g(u_k) - u_k`. Uses SVD rank truncation
and coefficient norm safeguarding; falls back to pure Picard `g_cur` if the
least-squares system is ill-conditioned.
"""
function anderson_step!(
    ΔU::Vector{Vector{Float64}},
    ΔR::Vector{Vector{Float64}},
    u_cur::Vector{Float64},
    g_cur::Vector{Float64},
    r_cur::Vector{Float64},
    u_prev::Union{Nothing, Vector{Float64}},
    r_prev::Union{Nothing, Vector{Float64}},
    m::Int
)
    if m <= 0 || u_prev === nothing || r_prev === nothing
        return copy(g_cur)
    end

    du = u_cur .- u_prev
    dr = r_cur .- r_prev
    if norm(dr) <= 1e-15 * max(norm(r_cur), 1.0)
        return copy(g_cur)
    end

    push!(ΔU, du)
    push!(ΔR, dr)
    if length(ΔR) > m
        popfirst!(ΔU)
        popfirst!(ΔR)
    end

    mk = length(ΔR)
    n  = length(r_cur)
    Rmat = Matrix{Float64}(undef, n, mk)
    @inbounds for j in 1:mk
        Rmat[:, j] .= ΔR[j]
    end

    # Rank-truncated SVD least squares: min_γ ||Rmat * γ - r_cur||_2
    F_svd = svd(Rmat)
    smax = isempty(F_svd.S) ? 0.0 : F_svd.S[1]
    if smax <= 1e-14
        empty!(ΔU); empty!(ΔR)
        return copy(g_cur)
    end
    tol_s = 1e-10 * smax
    Ut_r  = F_svd.U' * r_cur
    y     = zeros(Float64, length(F_svd.S))
    @inbounds for j in eachindex(F_svd.S)
        if F_svd.S[j] > tol_s
            y[j] = Ut_r[j] / F_svd.S[j]
        end
    end
    γ = F_svd.Vt' * y

    if !all(isfinite, γ) || norm(γ) > 1e4
        empty!(ΔU); empty!(ΔR)
        return copy(g_cur)
    end

    u_next = copy(g_cur)
    @inbounds for j in 1:mk
        cj = γ[j]
        duj = ΔU[j]
        drj = ΔR[j]
        for i in 1:n
            u_next[i] -= cj * (duj[i] + drj[i])
        end
    end

    if !all(isfinite, u_next)
        empty!(ΔU); empty!(ΔR)
        return copy(g_cur)
    end
    return u_next
end

# ---- Constitutive evaluation (cached Gridap array access) ----

"""
    compute_stress!(uh, sh, plastic_states, mat, η_stab, Ω, cell_points,
                    update_state) -> Vector{SymTensorValue{2}}

Evaluate the constitutive response per cell using cached Gridap array access.
Strain is constant on P1 triangles; phase field is averaged over the cell's
quadrature points (exact centroid value for symmetric rules on P1 elements).
"""
function compute_stress!(
    uh, sh,
    plastic_states::Vector{PlasticStateData},
    mat::MaterialData,
    η_stab::Float64,
    Ω, cell_points,
    update_state::Bool
)
    ε_at_qp = evaluate(ε(uh), cell_points)
    s_at_qp = evaluate(sh, cell_points)
    cε = array_cache(ε_at_qp)
    cs = array_cache(s_at_qp)

    n_cells  = num_cells(Ω)
    σ_values = Vector{SymTensorValue{2,Float64,3}}(undef, n_cells)

    for i in 1:n_cells
        ε_cell = getindex!(cε, ε_at_qp, i)[1]
        s_qps  = getindex!(cs, s_at_qp, i)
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
    cε = array_cache(ε_at_qp)
    n_cells = num_cells(Ω)
    σ_eq    = Vector{Float64}(undef, n_cells)
    for i in 1:n_cells
        ε_cell = getindex!(cε, ε_at_qp, i)[1]
        σ_eq[i] = effective_von_mises(ε_cell, plastic_states[i], mat)
    end
    return σ_eq
end

# ---- Equilibrium solver ----

"""
    solve_equilibrium(sh, plastic_states, V_u, U_u, dΩ, Ω, uh_prev, cell_points,
                      mat, C_tensor, η_stab; max_picard=100, picard_tol=1e-4,
                      extra_load=nothing, strict=true, aa_depth=5,
                      cache=nothing) -> FEFunction

Solve the elastoplastic equilibrium problem (Eq. 24) at a fixed load level and
phase field `sh` via CHOLMOD sparse Cholesky + safeguarded Anderson-accelerated
Picard iteration.

- When `cache::DisplacementCache` is supplied and `sh` is bit-identical to the
  cached solve, the stiffness matrix `A` and its Cholesky factor `F` are reused
  directly with zero assembly or factorization cost.
- `b_ext` (external tractions + Dirichlet lifting) is assembled once per call.
- Convergence requires the discrete equilibrium residual
  `‖A u - b(εp_new)‖ / max(‖b‖, ‖A u‖)` to drop below `picard_tol` after
  updating the plastic state.
- When `strict=true` (default), non-convergence throws
  `EquilibriumNonConvergenceError` without mutating `plastic_states`.
"""
function solve_equilibrium(
    sh, plastic_states,
    V_u, U_u, dΩ, Ω,
    uh_prev,
    cell_points,
    mat::MaterialData,
    C_tensor,
    η_stab::Float64;
    max_picard::Int = 100,
    picard_tol::Float64 = 1e-4,
    extra_load = nothing,
    strict::Bool = true,
    aa_depth::Int = 5,
    cache::Union{Nothing, DisplacementCache} = nothing
)
    g_s(s) = (1.0 - s)^2 + η_stab
    g_cf   = g_s ∘ sh
    n_cells = num_cells(Ω)

    plastic_start = [copy_plastic_state(ps) for ps in plastic_states]
    plastic_work  = [copy_plastic_state(ps) for ps in plastic_states]

    u_basis = get_trial_fe_basis(U_u)
    v_basis = get_fe_basis(V_u)
    a(u, v) = ∫(g_cf * (C_tensor ⊙ ε(u)) ⊙ ε(v)) * dΩ

    s_cur = get_free_dof_values(sh)
    s_dir = get_dirichlet_dof_values(get_fe_space(sh))
    ndofs = num_free_dofs(V_u)
    local A::SparseMatrixCSC{Float64,Int}
    local F
    local assem
    local b_ext::Vector{Float64}
    local b_p::Vector{Float64}
    local b_new::Vector{Float64}
    local Au::Vector{Float64}

    if cache !== nothing
        space_changed = (cache.V_ref !== V_u) ||
                        (cache.dΩ_ref !== nothing && cache.dΩ_ref !== dΩ) ||
                        (length(cache.b_ext) != ndofs)
        if space_changed
            cache.assem        = SparseMatrixAssembler(U_u, V_u)
            cache.V_ref        = V_u
            cache.dΩ_ref       = dΩ
            cache.A            = nothing
            cache.F            = nothing
            cache.use_cholesky = true
            resize!(cache.b_ext, ndofs)
            resize!(cache.b_p, ndofs)
            resize!(cache.b_new, ndofs)
            resize!(cache.Au, ndofs)
            empty!(cache.s_cached)
            empty!(cache.s_dir_cached)
            cache.C_cached = nothing
            cache.η_cached = NaN
        elseif cache.dΩ_ref === nothing
            cache.dΩ_ref = dΩ
        end

        assem = cache.assem
        b_ext = cache.b_ext
        b_p   = cache.b_p
        b_new = cache.b_new
        Au    = cache.Au

        cache_hit = cache.A !== nothing &&
                    cache.V_ref === V_u &&
                    cache.dΩ_ref === dΩ &&
                    cache.C_cached == C_tensor &&
                    cache.η_cached === η_stab &&
                    length(cache.s_cached) == length(s_cur) && cache.s_cached == s_cur &&
                    length(cache.s_dir_cached) == length(s_dir) && cache.s_dir_cached == s_dir

        if cache_hit
            A = cache.A
            F = cache.F
            cache.hits += 1
        else
            matdata = collect_cell_matrix(U_u, V_u, a(u_basis, v_basis))
            if cache.A === nothing
                cache.A = assemble_matrix(assem, matdata)
                cache.F, cache.use_cholesky = _factorize_u_spd!(nothing, cache.A, true)
            else
                assemble_matrix!(cache.A, assem, matdata)
                cache.F, cache.use_cholesky = _factorize_u_spd!(cache.F, cache.A, cache.use_cholesky)
            end
            if length(cache.s_cached) != length(s_cur)
                resize!(cache.s_cached, length(s_cur))
            end
            copyto!(cache.s_cached, s_cur)
            if length(cache.s_dir_cached) != length(s_dir)
                resize!(cache.s_dir_cached, length(s_dir))
            end
            copyto!(cache.s_dir_cached, s_dir)
            cache.C_cached = C_tensor
            cache.η_cached = η_stab
            cache.dΩ_ref   = dΩ
            cache.factorizations += 1
            A = cache.A
            F = cache.F
        end
    else
        assem = SparseMatrixAssembler(U_u, V_u)
        b_ext = zeros(Float64, ndofs)
        b_p   = zeros(Float64, ndofs)
        b_new = zeros(Float64, ndofs)
        Au    = zeros(Float64, ndofs)
        A = assemble_matrix(assem, collect_cell_matrix(U_u, V_u, a(u_basis, v_basis)))
        F, _ = _factorize_u_spd!(nothing, A, true)
    end

    # Precompute constant external + Dirichlet lifting RHS once per solve
    has_dirichlet_val = !all(iszero, get_dirichlet_dof_values(U_u))
    if !has_dirichlet_val && extra_load === nothing
        fill!(b_ext, 0.0)
    elseif !has_dirichlet_val
        assemble_vector!(b_ext, assem, collect_cell_vector(V_u, extra_load(v_basis)))
    else
        uh_D = FEFunction(U_u, zeros(num_free_dofs(U_u)))
        lift = ∫((-1.0) * (g_cf * ((C_tensor ⊙ ε(uh_D)) ⊙ ε(v_basis)))) * dΩ
        if extra_load === nothing
            assemble_vector!(b_ext, assem, collect_cell_vector(V_u, lift))
        else
            assemble_vector!(b_ext, assem, collect_cell_vector(V_u, extra_load(v_basis) + lift))
        end
    end

    σp_vals = Vector{SymTensorValue{2,Float64,3}}(undef, n_cells)
    function assemble_total_rhs!(b_out, pstates)
        has_plastic = false
        @inbounds for i in 1:n_cells
            if pstates[i].εp_eq > 0.0
                has_plastic = true
            end
            σp_in   = C_tensor ⊙ pstates[i].εp
            add     = mat.λ * pstates[i].εp33
            σp_vals[i] = σp_in + SymTensorValue{2,Float64}(add, 0.0, add)
        end
        if has_plastic
            σp_field = CellField(σp_vals, Ω)
            assemble_vector!(b_p, assem,
                             collect_cell_vector(V_u, ∫(g_cf * (σp_field ⊙ ε(v_basis))) * dΩ))
            @. b_out = b_p + b_ext
        else
            copyto!(b_out, b_ext)
        end
        return b_out
    end

    # Initial elastic/fixed-plastic predictor
    assemble_total_rhs!(b_new, plastic_work)
    u_free = F \ b_new
    uh     = FEFunction(U_u, u_free)

    ΔU = Vector{Vector{Float64}}()
    ΔR = Vector{Vector{Float64}}()
    u_prev_aa = nothing
    r_prev_aa = nothing

    converged    = false
    rel_res      = Inf
    rel_res_best = Inf
    u_change     = Inf
    iters_used   = 0

    for it in 1:max_picard
        iters_used = it

        copy_plastic_states!(plastic_work, plastic_start)
        compute_stress!(uh, sh, plastic_work, mat, η_stab,
                        Ω, cell_points, true)
        assemble_total_rhs!(b_new, plastic_work)

        mul!(Au, A, u_free)
        denom_r = max(norm(b_new), norm(Au), 1e-12)
        rel_res = norm(Au .- b_new) / denom_r

        if rel_res < picard_tol && (it == 1 || rel_res < 1e-12 || u_change < picard_tol)
            converged = true
            break
        end

        # Fixed-point map g(u) = F \ b(p(u))
        g_u = F \ b_new
        r_u = g_u .- u_free

        # On the final failed iteration, keep (uh, plastic_work) paired consistently
        if it == max_picard
            u_change = norm(r_u) / (norm(g_u) + 1e-12)
            break
        end

        # Safeguard against Anderson overshoot: restart history and reset best residual
        if aa_depth > 0 && it > 2 && rel_res > 10.0 * rel_res_best
            empty!(ΔU); empty!(ΔR)
            u_prev_aa = nothing
            r_prev_aa = nothing
            rel_res_best = rel_res
            u_next = g_u
        else
            u_next = anderson_step!(ΔU, ΔR, u_free, g_u, r_u, u_prev_aa, r_prev_aa, aa_depth)
            u_prev_aa = u_free
            r_prev_aa = r_u
            if rel_res < rel_res_best
                rel_res_best = rel_res
            end
        end

        u_change = norm(u_next .- u_free) / (norm(u_next) + 1e-12)
        u_free   = u_next
        uh       = FEFunction(U_u, u_free)
    end

    if !converged
        err = EquilibriumNonConvergenceError(rel_res, u_change, iters_used)
        if strict
            throw(err)
        else
            @warn sprint(showerror, err)
        end
    end

    copy_plastic_states!(plastic_states, plastic_work)
    return uh
end

"""
    build_qp_info(Ω, degree) -> (offsets, nqp_cell, total_nqp)

Compute per-cell quadrature-point offsets for flat-array state storage.
"""
function build_qp_info(Ω, degree)
    quad   = CellQuadrature(Ω, degree)
    coords = collect(get_data(get_cell_points(quad)))
    nc     = length(coords)
    offsets  = zeros(Int, nc)
    nqp_cell = zeros(Int, nc)
    running  = 0
    for i in 1:nc
        offsets[i]  = running
        nqp_cell[i] = length(coords[i])
        running    += nqp_cell[i]
    end
    return offsets, nqp_cell, running
end
