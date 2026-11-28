""" Builds left and right envs from a Columns struct.

Note this is a *naive* apply: `applyns`/`applyn` build the full (χ·w) product and
then `truncate!` it with an ordinary SVD sweep. The environments are overwritten by
the first `rebuild_envs!` sweep anyway, so this only has to be a usable seed.
`cutoff_on` only concerns RTM truncations and is dropped here; `alg` and the other
`trunc_kwargs` flow to the apply.

Returns left_envs, right_envs """
function initialize_envs(cc::Columns; cutoff_on=nothing, alg=nothing, trunc_kwargs...)
    dm_kw = alg === nothing ? trunc_kwargs : (; alg, trunc_kwargs...)

    NN = length(cc)

    @debug "Initialize L[1]"
    left_envs  = LEnvironments(NN, cc[1])    # Seeds L[1]; L[NN-1] slot does not exist

    @debug "Initialize R[$(NN-1)]"
    right_envs = REnvironments(NN, cc[NN])   # Seeds R[NN-1]; R[1] slot does not exist

    p = Progress(2*(NN-3); dt=20, showspeed=true)
    tick(tag, jj, ψ) = next!(p; showvalues = [(:Info,"[RDM Init envs][$(tag)$(jj)][χ=$(maxlinkdim(ψ))]")])

    #  L[jj] = L[jj-1] * E[jj]  ;  R[jj-1] = E[jj] * R[jj]
    for jj in 2:NN-2
        @debug "Building L[$(jj)] = L[$(jj-1)]*E[$(jj)]"
        ll = applyns(cc[jj], left_envs[jj-1]; dm_kw...)
        update_env!(left_envs, jj, ll)
        tick("L", jj, ll)
    end
    for jj = NN-1:-1:3
        @debug "Building R[$(jj-1)] = E[$(jj)]*R[$(jj)]"
        rr = applyn(cc[jj], right_envs[jj]; dm_kw...)
        update_env!(right_envs, jj-1, rr)
        tick("R", jj-1, rr)
    end

    finish!(p)
    return left_envs, right_envs
end
