function extend_cone!(b, cc::Columns, left_envs, right_envs;
    fold_op, cone_slope::Int=1, op_site::Union{Int,Nothing}=nothing, truncp...)

    start_center, end_center = extend_cols!(b, cc, fold_op, cone_slope; op_site)
    extend_envs!(cc, left_envs, right_envs, start_center, end_center; truncp...)
end


""" We find the plateau sites at the center of the cone. We then  
- replace the first column of the plateau with an extender column L extending by a vwidth
- the central ones with central columns extended by vwidth + 2 more to compensate the replaced L, R columns 
at the plateau edges (so we conserve the width of the plateau). 
The center will include the operator site as well, assumed to sit at the center of
the plateau (`plateau_op_site`, the same rule `build_cols_cone` uses). Pass
`op_site` to override it — every plateau column other than that one is rebuilt
with the identity, so a wrong `op_site` silently drops the operator.
- the last column of the plateau with an extender column R which brings us back down.

So overall we end up with 2 more columns.
"""
function extend_cols!(b, cc::Columns, fold_op, vwidth; op_site::Union{Int,Nothing}=nothing)

    lcols = length.(collect(cc))
    Nt = maximum(lcols)

    start_center = findfirst(==(Nt), lcols)
    end_center   = findlast(==(Nt), lcols)

    op_site = something(op_site, plateau_op_site(lcols))
    start_center < op_site < end_center || throw(ArgumentError(
        "op_site=$op_site is not strictly inside the plateau $(start_center):$(end_center); " *
        "the operator column would be overwritten with the identity"))

    @debug "Plateau at $(start_center)-$(end_center), Operator on site $(op_site)"

    # Extend timesites by vwidth 
    #first_col = max(start_center,2)
    ts = vcat(siteinds(cc[start_center], plev=0)...)
    curr_t = length(ts)
    for jj = 1:vwidth
        push!(ts, Index(dim(ts[end]), tags="Site,n=$(curr_t+jj),time"))
    end

    newL = folded_tMPO_ext(b, ts; LR=:left, n_ext=vwidth)
    newC_op = folded_tMPO(b, ts; fold_op = fold_op)
    newC_id = folded_tMPO(b, ts; fold_op = [1,0,0,1])
    newR = folded_tMPO_ext(b, ts; LR=:right, n_ext=vwidth)

    # Replace mid columns with longer ones 
    for jj = start_center+1:end_center-1 # +1 ? 2?
       cc[jj] = jj == op_site ? newC_op : newC_id
    end

    # Insert extending cols at the edge of the center 
    insert!(cc, end_center, newR)    
    insert!(cc, start_center+1, newL)


    @debug "Cols info: $(length(cc)), $(length.(cc))"
    @debug "Should rebuild L[i>$(start_center)] and R[i<$(end_center+1)]"

    return start_center, end_center
end


""" Rebuild the environments around a freshly extended cone.

The rebuild here is only a *seed*: the following `rebuild_envs!` re-derives every
environment with the RTM truncation. It is therefore capped at `seed_maxdim`,
the smaller of the sweeps' own `maxdim` and the bond dimension the environments
currently carry (plus `maxdim_buffer` of headroom). Without that cap the plain
apply+truncate used below — a conjugated SVD, which keeps far more than the RTM
truncation does — fills `maxdim` even when the converged environments need only a
handful of states, and every later step pays for it. Capping costs nothing: the
two-column sweeps grow χ back up whenever the physics calls for it. """
function extend_envs!(cc::Columns, left_envs, right_envs, start_sw, end_sw;
    alg, direction, cutoff, maxdim::Int=typemax(Int), maxdim_buffer::Int=4,
    seed_maxdim::Int=min(maxdim,
        max(maxlinkdim(left_envs), maxlinkdim(right_envs)) + maxdim_buffer),
    kwargs...)

    maxdim = seed_maxdim
    @debug "start/end = $(start_sw)/$(end_sw), seed maxdim = $(maxdim)"

    NN = length(cc)

    # For mental sanity: extend envs first with dummy, rebuild afterwards 
    splice!(left_envs.envs, start_sw+1, fill(MPS(),3))
    splice!(left_envs.log_norms, start_sw+1, zeros(3))   # neutral log-norm; all three are overwritten below

    splice!(right_envs.envs, end_sw-2, fill(MPS(),3))
    splice!(right_envs.log_norms, end_sw-2, zeros(3))    # neutral log-norm; all three are overwritten below


    # Rebuild all Lenvs after start_center 
  
    for jj = start_sw:end_sw+1 #start_sw:NN-2

        @debug "ReBuilding L[$(jj+1)] = LL[$(jj)]*E[$(jj+1)] (naive apply + truncate)"

        ll = applyns(cc[jj+1], left_envs[jj]; cutoff, maxdim)
        update_env!(left_envs, jj+1, ll)

    end

 # Rebuild all Renvs before end_center 
    for jj = end_sw+1:-1:start_sw # end_sw+1:-1:2

        @debug "ReBuilding R[$(jj-1)] = E[$(jj)]*R[$(jj)] (naive apply + truncate)"

        rr = applyn(cc[jj], right_envs[jj]; cutoff, maxdim)
        update_env!(right_envs, jj-1, rr)

    end

    # Remaining Lenvs 
    for jj = end_sw+2:NN-3

        @debug "ReBuilding L[$(jj+1)] = LL[$(jj)]*E[$(jj+1)] ($(alg))"

        ll, rr, _ = tlapply(left_envs[jj], cc[jj+1], right_envs[jj+1]; alg, direction, cutoff, maxdim)
        update_env!(left_envs, jj+1, ll)

    end

    # Remainin Renvs 
    for jj = start_sw-1:-1:3

        @debug "ReBuilding R[$(jj-1)] = E[$(jj)]*R[$(jj)]  ($(alg))"

        ll, rr, _ = trapply(left_envs[jj-1], cc[jj], right_envs[jj]; alg, direction, cutoff, maxdim)
        update_env!(right_envs, jj-1, rr)

    end
end

