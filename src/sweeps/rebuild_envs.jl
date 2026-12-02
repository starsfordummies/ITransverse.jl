
# SweepParams fields only the optimized (OptColumns) backend implements, with
# their "off" values. Setting one here would otherwise be silently ignored.
const _OPT_ONLY_SWEEP_FIELDS = (twoc_every=0, dm_every=0, dm_kick_at=0, damping=1.0,
                                noise=0.0, noise_every=0, max_seconds=0.0, symmetric=false)

function _check_supported_sweep_params(swp::SweepParams)
    bad = [k for (k, off) in pairs(_OPT_ONLY_SWEEP_FIELDS) if getfield(swp, k) != off]
    isempty(bad) || throw(ArgumentError(
        "SweepParams fields $(join(bad, ", ")) are only implemented for the OptColumns " *
        "backend; the ITensors-based rebuild_envs!(::LEnvironments, ::REnvironments, " *
        "::Columns) would ignore them. Leave them at their defaults or use OptColumns."))
    return nothing
end

function rebuild_envs!(left_envs::LEnvironments, right_envs::REnvironments,
                       cc::Columns;
                       swp::SweepParams = SweepParams(),
                       alg,  # TODO: if not RTM-based, just do one sweep
                       kwargs...)

    _check_supported_sweep_params(swp)

    curr_maxL = curr_maxR = 0
    DL = DR = typemax(Int)
    history_std   = Float64[]
    history_ov    = ComplexF64[]
    history_chi   = Int[]
    # Full-range checks are run only every `check_interval` sweeps, and their std
    # is systematically larger than the 3-probe one (more sites in the spread).
    # Mixing both into `history_std` would make `is_stuck` compare unlike
    # quantities on consecutive sweeps, so they get their own history.
    history_std_full = Float64[]
    history_ov_full  = ComplexF64[]
    maxlentropies = Float64[]
    maxrentropies = Float64[]
    converged     = false

    if alg == "densitymatrix" || alg == "naive"
    #@info "using alg $(alg), no sweeps required"
        le, re = initialize_envs(cc; init_alg=alg, kwargs...)
        for i in eachindex(left_envs)
            left_envs.envs[i]      = le.envs[i]
            left_envs.log_norms[i] = le.log_norms[i]
        end
        for i in eachindex(right_envs)
            right_envs.envs[i]      = re.envs[i]
            right_envs.log_norms[i] = re.log_norms[i]
        end

        push!(history_chi, max(maxlinkdim(left_envs), maxlinkdim(right_envs)))
        # No iteration here, so nothing to converge: report how well the one-sided
        # environments agree across bonds, on the same criterion as the sweeps.
        ov, stdev = overlap_envs(left_envs, right_envs)
        push!(history_ov, ov); push!(history_std, stdev)
        push!(history_ov_full, ov); push!(history_std_full, stdev)
        converged = stdev < swp.target_std
        # init: a one-site environment (cone edge of length 1) has no bond, hence no entropy
        maxlentropies = [maximum(vn_entanglement_entropy(e); init=0.0) for e in left_envs]
        maxrentropies = [maximum(vn_entanglement_entropy(e); init=0.0) for e in right_envs]

    else 

        showvalues = [:sweep => 1, :twocol => 1 <= swp.twoc_sweeps, :χ => (maxlinkdim(left_envs), maxlinkdim(right_envs))]

        # Overlap profile of the last regular sweep, read off the RTM steps for free
        # (see `sweep_profile_value`); after two-column sweeps it is not available and
        # the overlaps are contracted explicitly, as before.
        profile = ComplexF64[]
        nsweeps, stop_reason = 0, :max_sweeps
        for jj = 1:swp.max_sweeps
            nsweeps = jj

            # First few sweeps: use twocol update to grow bond dim
            if jj <= swp.twoc_sweeps
                curr_maxL, curr_maxR = sweep_rebuild_envs_twocol!(left_envs, right_envs, cc; alg, showvalues, kwargs...)
            else
                maxL, maxR, lents, rents = sweep_rebuild_envs!(left_envs, right_envs, cc; alg, showvalues, profile, kwargs...)
                DL = maxL - curr_maxL
                DR = maxR - curr_maxR
                curr_maxL, curr_maxR = maxL, maxR
                maxlentropies = lents
                maxrentropies = rents
            end
            # a regular sweep ran last in this iteration: its profile is current
            have_profile = jj > swp.twoc_sweeps

            # Cheap check every sweep: same estimator each time, so the series is
            # comparable across sweeps and can drive the stuck detection.
            ov, stdev = have_profile ? profile_probe_stats(profile, left_envs) :
                                      overlap_envs_3sites(left_envs, right_envs)

            push!(history_ov, ov)
            push!(history_std, stdev)
            push!(history_chi, max(curr_maxL, curr_maxR))

            # Full (expensive) overlap every check_interval sweeps
            if jj % swp.check_interval == 0
                ov_full, std_full = have_profile ? (mean(profile), std(profile)) : overlap_envs(left_envs, right_envs)
                push!(history_ov_full, ov_full)
                push!(history_std_full, std_full)
            end
            # Not during the mandatory two-column growth sweeps: a non-decreasing std
            # is expected there while chi is still growing (see `is_stuck`).
            std_stuck = jj > swp.twoc_sweeps && is_stuck(history_std; patience=swp.stuck_patience)

            showvalues = [:sweep => jj+1,
                :twocol => jj+1 <= swp.twoc_sweeps,
                :χ => (maxlinkdim(left_envs), maxlinkdim(right_envs)),
                :std => stdev,
                :stuck => std_stuck]

            chi_converged = DL < 1 && DR < 1

            @debug "Sweep $jj: χ=($curr_maxL,$curr_maxR) Δχ=($DL,$DR) std=$stdev stuck=$std_stuck"

            # The cheap 3-probe check only gates the decision; convergence is
            # always confirmed on the full site range, so it cannot be declared
            # on a spread measured at three sites that happen to agree. The
            # confirmation contracts the STORED environments explicitly: the sweep
            # profile is built from pre-truncation overlaps, exact only up to what
            # `cutoff` discards, and that error is not bounded by `target_std`.
            if chi_converged && stdev < swp.target_std
                ov_full, std_full = overlap_envs(left_envs, right_envs)
                if jj % swp.check_interval == 0
                    # replace this sweep's profile-based entry rather than adding a second one
                    history_ov_full[end], history_std_full[end] = ov_full, std_full
                else
                    push!(history_ov_full, ov_full)
                    push!(history_std_full, std_full)
                end
                if std_full < swp.target_std
                    converged = true
                    break
                end
            end

            if std_stuck
                stop_reason = :stuck
                !swp.quiet && @warn "Stopping early at sweep $jj: std has been non-decreasing for $(swp.stuck_patience) consecutive checks (std=$stdev)"
                break
            end
        end

        if !converged && !swp.quiet
             @warn "Not converged after $(nsweeps) of $(swp.max_sweeps) sweeps (stopped: $(stop_reason)): "*
                        "final χ=($curr_maxL,$curr_maxR), std=$(isempty(history_std) ? NaN : last(history_std))"
        end

    end

    return (; converged, history_chi, history_std, history_ov,
              history_std_full, history_ov_full, maxlentropies, maxrentropies)

end
