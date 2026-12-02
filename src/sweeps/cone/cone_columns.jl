
""" Builds the columns in a light cone form. Input is Nt timesteps and velocity for the light cone `vwidth`.
"""
function build_cols_cone(b, Nt::Int, cone_slope::Int=1, midL::Int=2; fold_op, fold_op2=nothing, op_site=nothing)

    @info "Building light cone columns with $(cone_slope) steps (v < $(1/(b.tp.dt*cone_slope)))"
    clens = cone_col_lengths(Nt, cone_slope, midL)

    build_cols_cone(b, clens; fold_op, fold_op2, op_site)
end


""" `fold_op2`, when given, puts a second operator on the column immediately to
the right of `op_site`, so the contraction returns a two-site (nearest-neighbour
in SPACE, equal time) correlator such as <X_i X_{i+1}> instead of a one-site
expectation value. Both columns must lie in the plateau -- they have to be the
same length for the pair to sit at equal time.

Every operator column also needs a full-height neighbour on BOTH sides: the operator
couples to its neighbours at every time step, so if a neighbour column is shorter the
coupling is cut for the last steps. That is an O(cone_slope*dt) error, not an
exponentially small light-cone tail, so it is rejected here. With the centred
`plateau_op_site` rule this means `midL >= 1` for one operator and `midL >= 3` for a
pair (plateau = midL+2 columns). The plateau width, more than the slope, sets the
accuracy: the side with fewer plateau columns dominates the error. """
function build_cols_cone(b, clens::Vector{Int}; fold_op, fold_op2=nothing, op_site=nothing)

    @info "Building cone columns"

    check_cone_supported(b)

    # Copies of b.iP: with QNs the time sites must carry its fused QN space.
    ts = folded_time_sites(b, maximum(clens))

    # Trim outlier zero columns 
    start = findfirst(>(0), clens)
    stop = findlast(>(0), clens)
    clens = clens[start:stop]
    
    dclens = diff(clens)

    Ncols = length(clens)

    # Centre of the plateau, i.e. the same formula `extend_cols!` uses to locate
    # the operator column. Deriving it from `Ncols` instead would put the
    # operator on a different column whenever the two disagree (even `Ncols`),
    # and the first `extend_cone!` would then silently move it.
    op_site = something(op_site, plateau_op_site(clens))

    # A pair operator only means <O_i O_{i+1}> at EQUAL time if both columns are
    # full height; on a shorter column the second operator would sit at a
    # different time and the result would be a different correlator entirely,
    # with nothing to signal it.
    check_op_in_plateau(clens, op_site; pair = fold_op2 !== nothing)

    ll = folded_tMPS(b, ts[1:clens[1]];   LR=:left)
    rr = folded_tMPS(b, ts[1:clens[end]]; LR=:right)


    cols = Vector{MPO}(undef, Ncols-2)
    
    @debug clens, dclens
    
    for jj = 2:Ncols-1

        # A column can extend on one side only: `folded_tMPO_ext` builds either
        # extra p legs (:left) or extra p' legs (:right), never both. A column
        # that grows on its left *and* shrinks on its right (a one-column peak,
        # or mismatched slopes) would silently get the wrong number of legs and
        # break the leg count against its neighbours.
        dclens[jj-1] > 0 && dclens[jj] < 0 && throw(ArgumentError(
            "column $jj grows on the left (+$(dclens[jj-1])) and shrinks on the right " *
            "($(dclens[jj])); a cone needs a plateau of at least two columns at its peak"))

        LOR = if dclens[jj-1]+dclens[jj] > 0
            :L
        elseif dclens[jj-1]+dclens[jj] == 0
            :C
        else
            :R
        end

        @debug  jj,  dclens[jj-1]+dclens[jj], LOR


        cols[jj-1] = if LOR==:L
            #@info "Left col [$(jj)]"
            folded_tMPO_ext(b, ts[1:clens[jj]];  LR=:left, n_ext=dclens[jj-1])
        elseif LOR==:C
            if jj == op_site
                folded_tMPO(b, ts[1:clens[jj]]; fold_op)
            elseif fold_op2 !== nothing && jj == op_site + 1
                folded_tMPO(b, ts[1:clens[jj]]; fold_op=fold_op2)
            else
                folded_tMPO(b, ts[1:clens[jj]])
            end
        else # :R
            folded_tMPO_ext(b, ts[1:clens[jj]];  LR=:right, n_ext=abs.(dclens[jj]))
        end

    end

    return Columns(ll, cols, rr)

end

function check_cone_supported(b)
    b.tp.nbeta == 0 || throw(ArgumentError(
        "light cones need nbeta == 0 (got nbeta = $(b.tp.nbeta)): imaginary-time " *
        "extension is not implemented"))
    is_product_boundary(b.rho0) || throw(ArgumentError(
        "light cones need a product initial state: non-product boundaries (b.rho0 adds " *
        "$(n_boundary_sites(b.rho0)) boundary site) are not supported for cones yet"))
    return true
end

""" Column index of the operator: the centre of the plateau (the maximal-length
columns). Shared by `build_cols_cone` and `extend_cols!` so that extending a cone
does not move the operator to a different column.

`lens` may be the column lengths of an existing `Columns` or the `clens` vector
used to build one. """
function plateau_op_site(lens::AbstractVector{Int})
    maxlen       = maximum(lens)
    start_center = findfirst(==(maxlen), lens)
    end_center   = findlast(==(maxlen), lens)
    return start_center + halfsite(end_center - start_center)
end

plateau_op_site(cc::Columns) = plateau_op_site(length.(collect(cc)))

""" Checks that the operator column(s) `op_site` (and `op_site+1` if `pair`) are full
height and have a full-height neighbour on each side, see `build_cols_cone`. """
function check_op_in_plateau(clens::AbstractVector{Int}, op_site::Int; pair::Bool=false)
    Nt = maximum(clens)
    last_op = op_site + pair
    full(j) = 1 <= j <= length(clens) && clens[j] == Nt
    all(full, op_site-1:last_op+1) || throw(ArgumentError(
        "operator column(s) $(op_site):$(last_op) need full-height ($(Nt)) neighbours on both sides, " *
        "got lengths $(clens[max(1,op_site-1):min(end,last_op+1)]) around them; otherwise the " *
        "operator's couplings are cut for the last steps (O(slope*dt) error). Widen the plateau " *
        "(larger midL) or move op_site."))
    return true
end

""" Column lengths of a cone with slope `vwidth` time steps per site and a flat top of
`midL + 2` columns of length Nt (the two slopes each end on a length-Nt column).
Odd `midL` makes the plateau symmetric around `plateau_op_site`. """
function cone_col_lengths(Nt::Int, vwidth::Int, midL::Int)
    
    edge_length = mod(Nt, vwidth)  
    if edge_length == 0
        edge_length = vwidth  
    end
  
    right_lengths = Nt:-vwidth:edge_length

    clens = vcat(reverse(right_lengths), fill(Nt, midL), right_lengths)
 
    return clens
end