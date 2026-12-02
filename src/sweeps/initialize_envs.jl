""" Builds left and right envs from a Columns struct, each environment by a one-sided
truncated apply, `tapplys`/`tapply` with `Algorithm(init_alg)`.

`init_alg` (default `"densitymatrix"`) is independent of the sweep algorithm `alg`,
which is accepted and ignored: the RTM algorithms need both environments, so they
cannot build them in the first place. For RTM runs these environments are only the
seed of the first `rebuild_envs!` sweep; for one-sided algorithms `rebuild_envs!`
calls this with `init_alg=alg` and they are the final environments.

Any `init_alg` with a single-sided `tcontract` method is accepted, but a cone needs
one that can extend (column longer than the environment it is applied to) and does
not assume a left-right symmetric network: in practice `"densitymatrix"` or `"naive"`
(`"zipup"` cannot extend; `"RTM"`/`"RTMsym"`/`"naiveRTMsym"` truncate as if L == R).
`cutoff_on` only concerns RTM truncations and is dropped here.

Returns left_envs, right_envs """
function initialize_envs(cc::Columns; init_alg="densitymatrix", alg=nothing, cutoff_on=nothing,
                         trunc_kwargs...)
    ialg = Algorithm(init_alg)

    NN = length(cc)

    @debug "Initialize L[1]"
    left_envs  = LEnvironments(NN, cc[1])    # Seeds L[1]; L[NN-1] slot does not exist

    @debug "Initialize R[$(NN-1)]"
    right_envs = REnvironments(NN, cc[NN])   # Seeds R[NN-1]; R[1] slot does not exist

    p = Progress(2*(NN-3); dt=20, showspeed=true)
    tick(tag, jj, ψ) = next!(p; showvalues = [(:Info,"[$(init_alg) init envs][$(tag)$(jj)][χ=$(maxlinkdim(ψ))]")])

    #  L[jj] = L[jj-1] * E[jj]  ;  R[jj-1] = E[jj] * R[jj]
    for jj in 2:NN-2
        @debug "Building L[$(jj)] = L[$(jj-1)]*E[$(jj)]"
        ll, _ = tapplys(ialg, cc[jj], left_envs[jj-1]; trunc_kwargs...)
        update_env!(left_envs, jj, ll)
        tick("L", jj, ll)
    end
    for jj = NN-1:-1:3
        @debug "Building R[$(jj-1)] = E[$(jj)]*R[$(jj)]"
        rr, _ = tapply(ialg, cc[jj], right_envs[jj]; trunc_kwargs...)
        update_env!(right_envs, jj-1, rr)
        tick("R", jj-1, rr)
    end

    finish!(p)
    return left_envs, right_envs
end
