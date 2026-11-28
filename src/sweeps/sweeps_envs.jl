
""" Sweep rebuilding adjacent L-R environments using RTM.
Recall rules:
-  L[jj] = L[jj-1] * E[jj] 
-  R[jj] = E[jj-1] * R[jj-1] 

`profile`: if a `Vector` is passed, it is resized and filled with the overlaps
`<L[j]|R[j]>` for j = 2..NN-2 *after* the sweep (`profile[k]` <-> site `k+1`, the
order of [`overlaps_envs`](@ref)), at no extra contraction cost -- see
[`sweep_profile_value`](@ref).
"""
function sweep_rebuild_envs!(
    left_envs::LEnvironments, right_envs::REnvironments, cc::Columns;
    ortho_psi::Int=-1,
    showvalues=[],
    show_bar::Bool=_stdout_isatty(),
    profile::Union{Nothing,Vector}=nothing,
    kwargs...)

    NN = length(cc)
    @assert length(left_envs) == length(right_envs) == NN-1

    max_left_entropies  = zeros(NN-1)
    max_right_entropies = zeros(NN-1)

    @debug "Setting L[1] = E[1]"
    update_env!(left_envs, 1, cc[1]; ortho_psi)

    @debug "Setting R[$(NN-1)] = E[$(NN)]"
    update_env!(right_envs, NN-1, cc[NN]; ortho_psi)

    isnothing(profile) || resize!(profile, NN-3)

    bar = LRProgressBar(active=show_bar, width=40, trail=6)
    try

        local_sv = collect(Pair, showvalues)

        for jj in 2:NN-2

            @debug "updating L[$(jj)]  via overlap (L[$(jj-1)]E[$(jj)] | R[$(jj)])"
            tlr = tlapply(left_envs[jj-1], cc[jj], right_envs[jj]; kwargs...)
            ll = tlr.L  
            update_env!(left_envs, jj, ll; ortho_psi)

            max_left_entropies[jj] = maximum(vn_from_matrix(tlr.sv))
            svset!(local_sv, :χ, maxlinkdim(ll))
            update_pbar!(bar, jj, NN; dir=:left, showvalues=local_sv)

        end

        # Update Right envs using {left_envs},  R[jj-1] = E[jj] * R[jj]  
        for jj in reverse(2:NN-2)

            @debug "updating R[$(jj)] via overlap (L[$(jj)] | E[$(jj+1)]R[$(jj+1)])"
            tlr = trapply(left_envs[jj], cc[jj+1], right_envs[jj+1]; kwargs...)
          
            rr = tlr.R 
            # before update_env!: the scale uses R[jj+1..], which is final
            ovb = isnothing(profile) ? NaN : sweep_profile_value(tlr.ov_before, left_envs, right_envs, jj)
            update_env!(right_envs, jj, rr; ortho_psi)
            if !isnothing(profile)
                # algorithms that do not compute ov_before (e.g. naiveRTM) leave it NaN
                profile[jj-1] = isnan(ovb) ? overlap_at(left_envs, right_envs, jj) : ovb
            end
            max_right_entropies[jj] = maximum(vn_from_matrix(tlr.sv))
            svset!(local_sv, :χ, maxlinkdim(rr))
            update_pbar!(bar, jj, NN; dir=:right, showvalues=local_sv)

        end

    finally
        close!(bar)
    end

    return maxlinkdim(left_envs), maxlinkdim(right_envs), max_left_entropies, max_right_entropies

end


""" Sweep rebuilding adjacent L-R environments using RTM. 
At each site i we take Li and Ri+2, build L[i+1]= L[i]E[i] and R[i+1] = E[i+1]R[i+2] and truncate over their overlap.
This should allow for the bond dimension to grow as necessary """
function sweep_rebuild_envs_twocol!(
    left_envs::LEnvironments, right_envs::REnvironments, cc::Columns; 
    ortho_psi::Int=-1,
    showvalues=[],
    show_bar::Bool=_stdout_isatty(),
    kwargs...)

    NN = length(cc)
    @assert length(left_envs) == length(right_envs) == NN-1

    @debug "Setting L[1] = E[1]"
    update_env!(left_envs, 1, cc[1]; ortho_psi)

    @debug "Setting R[$(NN-1)] = E[$(NN)]"
    update_env!(right_envs, NN-1, cc[NN]; ortho_psi)

    bar = LRProgressBar(active=show_bar, width=40, trail=6) # , style=Heatmap)
    try
        local_sv = collect(Pair, showvalues)

        # Left envs update using current right_envs as input,  L[jj] = L[jj-1] * E[jj]
        for jj in 2:NN-2  
            @debug "updating L[$(jj)] from opt. overlap (L[$(jj-1)]E[$(jj)] | E[$(jj+1)]R[$(jj+1)])"
            tlr = tlrapply(left_envs[jj-1], cc[jj], cc[jj+1], right_envs[jj+1]; kwargs...)     
            update_env!(left_envs,  jj, tlr.L; ortho_psi)
            svset!(local_sv, :χ, maxlinkdim(tlr.L))
            update_pbar!(bar, jj, NN; dir=:left, showvalues=local_sv)
        end

        # Update Right envs using {left_envs},  R[jj-1] = E[jj] * R[jj]  
        for jj in reverse(2:NN-2)
            @debug "updating R[$(jj)] from overlap  (L[$(jj-1)]E[$(jj)] | E[$(jj+1)]R[$(jj+1)])"
            tlr = tlrapply(left_envs[jj-1], cc[jj], cc[jj+1], right_envs[jj+1]; kwargs...)
            update_env!(right_envs, jj, tlr.R; ortho_psi)
            svset!(local_sv, :χ, maxlinkdim(tlr.R))
            update_pbar!(bar, jj, NN; dir=:right, showvalues=local_sv)
        end

    finally
        close!(bar)
    end

    return maxlinkdim(left_envs), maxlinkdim(right_envs)

end


"""
    sweep_profile_value(ov_before, left_envs, right_envs, jj)

Physical `<L[jj]|R[jj]>` at the end of a sweep, from the pre-truncation overlap
`ov_before = <L[jj]|E[jj+1]|R[jj+1]>` (of the stored, unit-norm environments)
returned by the RTM step that builds `R[jj]` in the right-to-left half-sweep.
Call it before `R[jj]` is stored.

Why it is exact: `R[jj]` is truncated against `L[jj]`, whose bond dimension is at
most `maxdim`, so the reduced transition matrix at every time bond has rank at most
`maxdim` and the truncation keeps the overlap with `L[jj]` (up to what `cutoff`
discards; measured |ov_after/ov_before - 1| <= 1e-8). `L[jj]` is not touched again
in that half-sweep, so this is the value `overlap_at` would give after the sweep.
Not valid for two-column sweeps (lossy, and the jointly truncated partner is not
stored) or when the new `R[jj]` is mixed with the old one (damping).
"""
sweep_profile_value(ov_before::Number, le, re, jj::Int) =
    ov_before * exp(sum(@view le.log_norms[1:jj]) + sum(@view re.log_norms[jj+1:length(re)]))

""" `(mean, std)` over the three probe sites of [`overlap_envs_3sites`](@ref), read from
a sweep profile (`profile[k]` <-> site `k+1`); falls back to the full range when the
probe sites collapse, as `overlap_envs_3sites` does. """
function profile_probe_stats(profile::AbstractVector, le; boundary_offset::Int=2)
    sites = overlap_probe_sites(le; boundary_offset)
    length(sites) >= 2 || return mean(profile), std(profile)
    vals = [profile[j-1] for j in sites]
    return mean(vals), std(vals)
end
