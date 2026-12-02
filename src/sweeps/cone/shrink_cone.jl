""" Largest bond dimension of an environment (array backends add their own methods). """
env_bonddim(ψ) = maxlinkdim(ψ)

"""
    safe_chop_counts(le, re; chop_buffer=2, rtol=nothing, rtol_floor=1e-12,
                     spread_factor=10, require_trivial_chi=true)
        -> (chop_left, chop_right)

How many columns may be trimmed from each edge *without changing the value of
the network*.

Trimming `k` columns from the left replaces columns `1:k+1` by the environment
`L[k+1]`, which already represents them exactly, so the trimmed network
contracts to `overlap_at(le, re, 1+k)`. The error committed by trimming there is
therefore exactly the difference between the overlap at that bond and the
overlap in the middle of the cone -- known in advance, from environments that
have already been built. This scans outward-in and stops at the first bond where
that difference exceeds the tolerance, so the count returned is always safe.

`rtol = nothing` (the default) calibrates the tolerance to the environments
themselves: `spread_factor` times the worst bond-to-bond variation already
present among the central (well-converged) bonds, floored at `rtol_floor`. A
fixed tolerance below that spread would reject every candidate and silently stop
trimming altogether, since no bond agrees with the centre to better than the
calculation's own precision.

`require_trivial_chi` (default `true`) additionally caps the count at the old
criterion -- consecutive environments of bond dimension 1 -- so the result can
only ever be *more* conservative than before. Setting it to `false` lets the
overlap criterion decide alone, which is what a cone whose environments decay
into long low-χ tails (rather than dropping to χ=1) needs in order to trim at
all; it is still exact to `rtol` by the argument above.

A ragged or bell-shaped cone is handled by construction: the scan is contiguous
from each edge and stops at the first bond that fails, so a tail that carries
information halts the trimming rather than being chopped through.
"""
function safe_chop_counts(le, re; chop_buffer::Int=2,
                          rtol::Union{Float64,Nothing}=nothing,
                          rtol_floor::Float64=1e-12, spread_factor::Real=10,
                          require_trivial_chi::Bool=true)
    chop_buffer >= 2 || throw(ArgumentError("chop_buffer must be >= 2 (got $chop_buffer)"))
    NN = length(le) + 1                      # number of columns
    lo, hi = 2, NN - 2                       # bonds carrying both environments
    lo <= hi || return (0, 0)

    ovs = [overlap_at(le, re, jj) for jj in lo:hi]
    ref = ovs[cld(length(ovs), 2)]
    abs(ref) > 0 || return (0, 0)

    # Default tolerance, calibrated to the environments themselves. The overlap
    # already differs slightly from bond to bond -- that spread is the precision
    # the environments have actually achieved (it is what `overlap_envs` reports
    # as `std`). Demanding that a chop bond agree with the centre to better than
    # that is demanding more than the calculation delivers anywhere, and would
    # refuse every candidate. The reference spread is taken over the central half
    # of the bonds, which are the well-converged ones, so that outliers near the
    # edges -- exactly the bonds under test -- cannot loosen their own criterion.
    tol = if rtol !== nothing
        rtol
    else
        n = length(ovs)
        core = ovs[max(1, n ÷ 4):min(n, 3n ÷ 4)]
        spread = isempty(core) ? 0.0 : maximum(abs.(core .- ref)) / abs(ref)
        max(rtol_floor, spread_factor * spread)
    end

    unchanged(jj) = abs(overlap_at(le, re, jj) - ref) <= tol * abs(ref)

    # Upper bounds: the historical chi == 1 criterion, or "up to the middle".
    max_left, max_right = if require_trivial_chi
        cl = 0
        for i in max(chop_buffer, 2):div(NN, 2)
            env_bonddim(right_envs_at(re, i)) == 1 ? cl += 1 : break
        end
        cr = 0
        for i in min(NN - chop_buffer, NN - 2):-1:div(NN, 2)
            env_bonddim(left_envs_at(le, i)) == 1 ? cr += 1 : break
        end
        (cl, cr)
    else
        (div(NN, 2) - 2, div(NN, 2) - 2)
    end

    chop_left = 0
    for k in 1:max_left
        bond = 1 + k
        (lo <= bond <= hi && unchanged(bond)) || break
        chop_left = k
    end

    chop_right = 0
    for k in 1:max_right
        bond = NN - 1 - k
        (lo <= bond <= hi && unchanged(bond)) || break
        chop_right = k
    end

    return chop_left, chop_right
end

# Accessors so `safe_chop_counts` works for both environment flavours.
left_envs_at(le, i)  = le[i]
right_envs_at(re, i) = re[i]

function shrink_cone!(cc::Columns, left_envs::LEnvironments, right_envs::REnvironments;
                      chop_buffer::Int=2, chop_rtol::Union{Float64,Nothing}=nothing,
                      require_trivial_chi::Bool=true,
                      kwargs...)

    NN = length(cc)
    # How far in we may trim without moving the value of the network; see
    # `safe_chop_counts` for why that is decidable in advance and exactly.
    chop_left, chop_right = safe_chop_counts(left_envs, right_envs;
                                             chop_buffer, rtol=chop_rtol,
                                             require_trivial_chi)

    if chop_left == 0 && chop_right == 0
        # Nothing to trim means the cone had no slack anywhere -- every column
        # is carrying information. For a cone built with a *geometric* slope
        # that is the signature of a cone narrower than the physical light cone:
        # it starts inside it, so the neglected contributions are not the
        # exponentially small out-of-cone tail but a systematic error that no
        # amount of trimming can recover. Measured for J=1, g=-1.05, h=0.5,
        # dt=0.1: cone_slope=4 supplies 20/24/34 columns at T=3/4/6 where the
        # physical cone needs 25/29/37, and <Z> is off by ~1e-4, while slope 1
        # and 2 (which do have slack) agree with each other to ~1e-7.
        @warn "shrink_cone!: no trimming possible -- the cone has no slack. " *
              "If it was built with a geometric slope, that slope is likely too " *
              "steep (the cone may start inside the physical light cone); " *
              "compare against a smaller cone_slope." maxlog=3
        @debug "χ = $(maxlinkdim.(left_envs)) - $(maxlinkdim.(right_envs))"
        return
    end

    # Each side keeps its boundary MPS plus the columns that survive. Leave at least
    # 5 columns standing: the convergence checks need two paired interior bonds
    # (`overlap_probe_sites` throws with 3 columns; with 4 the single overlap
    # sample gives std = NaN, which can neither converge nor be flagged stuck).
    if NN - chop_left - chop_right < 5
        @warn "Refusing to trim $(chop_left)+$(chop_right) of $(NN) columns: fewer than 5 would remain"
        return
    end

    @info "Trimming $(chop_left) layers from left, $(chop_right) layers from right."

    # Chop right side: accumulate log-norms of popped entries, then combine with
    # the surviving boundary's own log_norm to recover the true unscaled redge.
    log_normfactor = 0.0
    for _ in 1:chop_right
        pop!(left_envs)
        _, log_popnorm = pop!(right_envs)
        log_normfactor += log_popnorm
        pop!(cc.cols)
    end
    cc.redge = right_envs[end] * exp(right_envs.log_norms[end] + log_normfactor)

    # Chop left side: same logic in the forward direction.
    log_normfactor = 0.0
    for _ in 1:chop_left
        _, log_popnorm = popfirst!(left_envs)
        log_normfactor += log_popnorm
        popfirst!(right_envs)
        popfirst!(cc.cols)
    end
    cc.ledge = left_envs[1] * exp(left_envs.log_norms[1] + log_normfactor)

    sweep_rebuild_envs_twocol!(left_envs, right_envs, cc; kwargs...)


end