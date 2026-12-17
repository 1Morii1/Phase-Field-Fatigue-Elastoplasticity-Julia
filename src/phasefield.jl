# Phase-field equation and fatigue degradation functions.
# AT-2 regularisation with threshold-based or smooth fatigue degradation.

# ---- degradation functions ----
# (Eq. 15) degradation function
@inline g_degradation(s::Real, η::Float64) = (1.0 - s)^2 + η

"""
    fatigue_degradation_threshold(ᾱ, αT) -> Float64

Threshold-based fatigue degradation (Eq. 21):
  f(ᾱ) = 1                   if ᾱ ≤ αT
  f(ᾱ) = (2αT / (ᾱ + αT))²  if ᾱ > αT
"""
@inline function fatigue_degradation_threshold(ᾱ::Real, αT::Real)
    return ᾱ <= αT ? 1.0 : (2.0 * αT / (ᾱ + αT))^2
end

"""
    fatigue_degradation_smooth(ᾱ, αT) -> Float64

Smooth fatigue degradation (no threshold):
  f(ᾱ) = (αT / (ᾱ + αT))²
"""
@inline function fatigue_degradation_smooth(ᾱ::Real, αT::Real)
    return (αT / (ᾱ + αT))^2
end

# ---- Reusable CHOLMOD + exact-dependency cache for AT-2 phase-field solve ----

mutable struct PhaseFieldCache
    assem::Any
    A::Union{Nothing, SparseMatrixCSC{Float64,Int}}
    b::Vector{Float64}
    F::Any
    use_cholesky::Bool
    H_cached::Vector{Float64}
    f_cached::Vector{Float64}
    s_unclipped::Vector{Float64}
    hits::Int
    solves::Int
end

function PhaseFieldCache(U_s, V_s)
    assem = SparseMatrixAssembler(U_s, V_s)
    ndofs = num_free_dofs(V_s)
    return PhaseFieldCache(
        assem, nothing, zeros(Float64, ndofs), nothing, true,
        Float64[], Float64[], zeros(Float64, ndofs), 0, 0
    )
end

function _factorize_spd!(cache_F, A::SparseMatrixCSC{Float64,Int}, use_cholesky::Bool)
    if use_cholesky
        try
            if cache_F === nothing
                return cholesky(Symmetric(A)), true
            else
                cholesky!(cache_F, Symmetric(A))
                return cache_F, true
            end
        catch e
            @warn "Phase-field CHOLMOD Cholesky failed ($(typeof(e))); falling back to LU"
            return lu(A), false
        end
    else
        return lu(A), false
    end
end

# ---- standard AT-2 phase-field solver ----

"""
    solve_phase_field(sh_min, H_field, ᾱ_field, V_s, U_s, dΩ;
                      Gc, l0, αT, fatigue_func, cache, H_key, f_key, f_field) -> FEFunction

Solve the AT-2 phase-field equation (Eq. 26) with irreversibility constraint
`s >= sh_min`. Inside a staggered loop, pass the previous converged step's
phase field `sh_step_start` as `sh_min` so trial overshoots are not locked in.

When `cache::PhaseFieldCache` is provided, reuses the CSC sparsity pattern and
CHOLMOD symbolic factorization via `cholesky!`. If `H_key` and `f_key` (the
evaluated fatigue degradation values `f(ᾱ)`) are also provided and match the
cached solve bit-for-bit, reuses the cached unclipped solution directly.
"""
function solve_phase_field(sh_min, H_field, ᾱ_field, V_s, U_s, dΩ;
    Gc::Float64, l0::Float64, αT::Float64,
    fatigue_func::Function = fatigue_degradation_threshold,
    cache::Union{Nothing, PhaseFieldCache} = nothing,
    H_key::Union{Nothing, Vector{Float64}} = nothing,
    f_key::Union{Nothing, Vector{Float64}} = nothing,
    f_field = nothing)

    s_raw = nothing

    if cache !== nothing && cache.A !== nothing &&
       H_key !== nothing && f_key !== nothing &&
       length(cache.H_cached) == length(H_key) &&
       length(cache.f_cached) == length(f_key) &&
       cache.H_cached == H_key && cache.f_cached == f_key
        s_raw = cache.s_unclipped
        cache.hits += 1
    else
        f_dg = f_field === nothing ? ((x -> fatigue_func(x, αT)) ∘ ᾱ_field) : f_field
        P = H_field
        u_basis = get_trial_fe_basis(U_s)
        v_basis = get_fe_basis(V_s)
        mat_contrib = ∫((2.0 * P + (f_dg * (Gc / l0))) * u_basis * v_basis +
                        (f_dg * (Gc * l0)) * (∇(u_basis) ⋅ ∇(v_basis))) * dΩ
        vec_contrib = ∫((2.0 * P) * v_basis) * dΩ

        if cache !== nothing
            matdata = collect_cell_matrix(U_s, V_s, mat_contrib)
            vecdata = collect_cell_vector(V_s, vec_contrib)
            if cache.A === nothing
                cache.A = assemble_matrix(cache.assem, matdata)
                assemble_vector!(cache.b, cache.assem, vecdata)
                cache.F, cache.use_cholesky = _factorize_spd!(nothing, cache.A, true)
            else
                assemble_matrix!(cache.A, cache.assem, matdata)
                assemble_vector!(cache.b, cache.assem, vecdata)
                cache.F, cache.use_cholesky = _factorize_spd!(cache.F, cache.A, cache.use_cholesky)
            end
            s_raw = cache.F \ cache.b
            copyto!(cache.s_unclipped, s_raw)
            if H_key !== nothing && f_key !== nothing
                if length(cache.H_cached) != length(H_key)
                    resize!(cache.H_cached, length(H_key))
                end
                if length(cache.f_cached) != length(f_key)
                    resize!(cache.f_cached, length(f_key))
                end
                copyto!(cache.H_cached, H_key)
                copyto!(cache.f_cached, f_key)
            else
                empty!(cache.H_cached)
                empty!(cache.f_cached)
            end
            cache.solves += 1
        else
            a(s, ϕ) = ∫((2.0 * P + (f_dg * (Gc / l0))) * s * ϕ +
                        (f_dg * (Gc * l0)) * (∇(s) ⋅ ∇(ϕ))) * dΩ
            b(ϕ)    = ∫((2.0 * P) * ϕ) * dΩ
            A_s = assemble_matrix(a, U_s, V_s)
            b_s = assemble_vector(b, V_s)
            F_s, _ = _factorize_spd!(nothing, A_s, true)
            s_raw = F_s \ b_s
        end
    end

    s_lb  = get_free_dof_values(sh_min)
    s_new = Vector{Float64}(undef, length(s_raw))
    n_bad = 0
    @inbounds for i in eachindex(s_new)
        val = s_raw[i]
        if !isfinite(val)
            n_bad += 1
            s_new[i] = s_lb[i]
        else
            s_new[i] = clamp(max(val, s_lb[i]), 0.0, 1.0)
        end
    end
    n_bad > 0 && error("solve_phase_field encountered $(n_bad) NaN/Inf DOFs")

    return FEFunction(U_s, s_new)
end
