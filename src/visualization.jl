# Visualization utilities: cell-level PNG contour plots and mesh display.

"""
    plot_cell_scalar_png(cell_coords, cell_values; title, out_file, ...)

Render a per-cell scalar field as a filled contour PNG.
"""
function plot_cell_scalar_png(
    cell_coords, cell_values::Vector{Float64};
    title::String,
    out_file::String,
    dpi::Int = 120,
    cmap     = :jet,
    vmin::Union{Nothing,Float64} = nothing,
    vmax::Union{Nothing,Float64} = nothing,
    nbins::Int = 64
)
    vmin_use = isnothing(vmin) ? minimum(cell_values) : vmin
    vmax_use = isnothing(vmax) ? maximum(cell_values) : vmax
    if !(vmax_use > vmin_use)
        vmax_use = vmin_use + 1e-12
    end
    grad = cgrad(cmap)
    inv_span = 1.0 / (vmax_use - vmin_use)

    bx = [Float64[] for _ in 1:nbins]
    by = [Float64[] for _ in 1:nbins]
    for i in eachindex(cell_coords)
        verts = cell_coords[i]
        val = isfinite(cell_values[i]) ? cell_values[i] : vmin_use
        ξ = clamp((val - vmin_use) * inv_span, 0.0, 1.0)
        b = clamp(floor(Int, ξ * nbins) + 1, 1, nbins)
        xb = bx[b]; yb = by[b]
        for v in verts
            push!(xb, v[1]); push!(yb, v[2])
        end
        push!(xb, NaN); push!(yb, NaN)
    end

    p = plot(aspect_ratio=:equal, size=(700, 700), dpi=dpi,
             xlabel="x (mm)", ylabel="y (mm)", title=title, legend=false)

    for b in 1:nbins
        isempty(bx[b]) && continue
        c = grad[(b - 0.5) / nbins]
        plot!(p, Shape(bx[b], by[b]),
              fillcolor=c, linecolor=:transparent,
              linewidth=0.0, label="")
    end

    savefig(p, out_file)
    closeall()
end

"""
    plot_mesh_png(model, out_file; title)

Save a mesh wireframe as PNG.
"""
function plot_mesh_png(model, out_file::String; title::String = "Mesh")
    try
        Ω = Triangulation(model)
        cell_coords = get_cell_coordinates(Ω)
        xs = Float64[]; ys = Float64[]
        for i_cell in 1:num_cells(Ω)
            verts = cell_coords[i_cell]
            for v in verts
                push!(xs, v[1]); push!(ys, v[2])
            end
            push!(xs, verts[1][1]); push!(ys, verts[1][2])
            push!(xs, NaN); push!(ys, NaN)
        end
        p = plot(xs, ys, aspect_ratio=:equal, size=(700, 700), dpi=300,
                 xlabel="x (mm)", ylabel="y (mm)", legend=false,
                 linecolor=:black, linewidth=0.3,
                 title="$(title) ($(num_cells(Ω)) elements)")
        savefig(p, out_file)
        closeall()
    catch e
        @warn "Mesh plotting failed: $e"
    end
end

"""
    write_state_vtk(Ω, file; d, u, epspeq, psip, sigmaeq, alpha_bar, nsubcells=2)

Write the six fields listed in Table B.2 (`d`, `u`, `epspeq`, `psip`, `sigmaeq`,
`alpha_bar`) to a `.vtu` file. Any field passed as `nothing` is skipped.
"""
function write_state_vtk(Ω, file::String;
                         d = nothing,
                         u = nothing,
                         epspeq = nothing,
                         psip = nothing,
                         sigmaeq = nothing,
                         alpha_bar = nothing,
                         nsubcells::Int = 2)
    fields = Pair{String,Any}[]
    d         !== nothing && push!(fields, "d"         => d)
    u         !== nothing && push!(fields, "u"         => u)
    epspeq    !== nothing && push!(fields, "epspeq"    => epspeq)
    psip      !== nothing && push!(fields, "psip"      => psip)
    sigmaeq   !== nothing && push!(fields, "sigmaeq"   => sigmaeq)
    alpha_bar !== nothing && push!(fields, "alpha_bar" => alpha_bar)
    isempty(fields) && return nothing
    writevtk(Ω, file, cellfields = fields, nsubcells = nsubcells)
    return nothing
end

"""
    track_crack_tip_x(sh, Ω, x0, y_crack, l0; tol=0.5)

Track the crack tip position along the x-axis (for horizontal cracks) using
cell-vertex coordinates and local DOF values, so both Dirichlet-constrained
fields and higher-order Lagrange elements are indexed safely.
"""
function track_crack_tip_x(sh, Ω, x0::Float64, y_crack::Float64,
                           l0::Float64; tol::Float64 = 0.5)
    cell_coords = get_cell_coordinates(Ω)
    cell_dofs   = get_cell_dof_values(sh)
    cc = array_cache(cell_coords)
    cd = array_cache(cell_dofs)
    x_max = x0
    for i in 1:num_cells(Ω)
        verts = getindex!(cc, cell_coords, i)
        dofs  = getindex!(cd, cell_dofs, i)
        @inbounds for j in eachindex(verts)
            x, y = verts[j][1], verts[j][2]
            if x > x0 - l0 && abs(y - y_crack) < 2.0 * l0 && dofs[j] > tol
                x_max = max(x_max, x)
            end
        end
    end
    return x_max
end

"""
    track_crack_tip_y(sh, Ω, y0, x_crack, l0; tol=0.5)

Track the crack tip position along the y-axis (for vertical cracks, e.g. SENB)
using cell-vertex coordinates and local DOF values.
"""
function track_crack_tip_y(sh, Ω, y0::Float64, x_crack::Float64,
                           l0::Float64; tol::Float64 = 0.5)
    cell_coords = get_cell_coordinates(Ω)
    cell_dofs   = get_cell_dof_values(sh)
    cc = array_cache(cell_coords)
    cd = array_cache(cell_dofs)
    y_max = y0
    for i in 1:num_cells(Ω)
        verts = getindex!(cc, cell_coords, i)
        dofs  = getindex!(cd, cell_dofs, i)
        @inbounds for j in eachindex(verts)
            x, y = verts[j][1], verts[j][2]
            if y > y0 - l0 && abs(x - x_crack) < 2.0 * l0 && dofs[j] > tol
                y_max = max(y_max, y)
            end
        end
    end
    return y_max
end
