# Phase-field equation and fatigue degradation functions.
# AT-2 regularisation with threshold-based or smooth fatigue degradation.

# ---- degradation functions ----
#（Eq.15)降解函数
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

# ---- standard AT-2 phase-field solver ----

"""
    solve_phase_field(sh_min, H_field, ᾱ_field, V_s, U_s, dΩ;
                      Gc, l0, αT, fatigue_func) -> FEFunction

Solve the AT-2 phase-field equation (Eq. 26) with irreversibility constraint
`s >= sh_min`. Inside a staggered loop, pass the previous converged step's
phase field `sh_step_start` as `sh_min` so trial overshoots are not locked in.
"""
function solve_phase_field(sh_min, H_field, ᾱ_field, V_s, U_s, dΩ;
    Gc::Float64, l0::Float64, αT::Float64,
    fatigue_func::Function = fatigue_degradation_threshold)

    f_dg = (x -> fatigue_func(x, αT)) ∘ ᾱ_field
    P = H_field

    a(s, ϕ) = ∫((2.0 * P + (f_dg * Gc / l0)) * s * ϕ + f_dg * Gc * l0 * ∇(s) ⋅ ∇(ϕ)) * dΩ
    b(ϕ)    = ∫(2.0 * P * ϕ) * dΩ

    op = AffineFEOperator(a, b, U_s, V_s)
    sh_solved = solve(op)

    s_new = copy(get_free_dof_values(sh_solved))
    s_lb  = get_free_dof_values(sh_min)

    n_bad = 0
    @inbounds for i in eachindex(s_new)
        if !isfinite(s_new[i])
            n_bad += 1
        else
            s_new[i] = clamp(max(s_new[i], s_lb[i]), 0.0, 1.0)
        end
    end
    n_bad > 0 && error("solve_phase_field encountered $(n_bad) NaN/Inf DOFs")

    return FEFunction(U_s, s_new)
end
