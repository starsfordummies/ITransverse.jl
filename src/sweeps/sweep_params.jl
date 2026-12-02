"""
Sweep schedule.

`twoc_sweeps` two-column sweeps run first (they truncate on the *untruncated*
two-column RTM, so they can grow chi), then single-column sweeps.

`twoc_every`/`dm_every` interleave extra sweeps periodically. Both exist because
the environment iteration is a coupled fixed point with no variational
principle: the RTM truncation of each environment depends on the other, so it
can settle into a subspace that excludes directions the true solution needs, and
single-column sweeps cannot recover them (they only re-truncate within the
subspace they are given). A periodic two-column or density-matrix sweep
re-injects directions -- the density-matrix truncation in particular keeps the
states of largest *norm*, which is a different criterion from the RTM's and so
sees what it misses.

Both default to 0 (off), preserving the original schedule.
"""
Base.@kwdef struct SweepParams
    target_std::Float64    = 1e-6
    target_dchi::Int       = 0       # stop if linkdim stops growing
    twoc_sweeps::Int       = 2       # always do at least this many
    max_sweeps::Int        = 10
    check_interval::Int    = 2       # how often to run full (expensive) overlap_envs
    stuck_patience::Int    = 2       # stop if std is non-decreasing for N checks
    twoc_every::Int        = 0       # >0: also do a two-column sweep every N sweeps
    dm_every::Int          = 0       # >0: also do a density-matrix sweep every N sweeps
    dm_kick_at::Int        = 0       # >0: ONE density-matrix sweep at this sweep only
    damping::Float64       = 1.0     # <1: mix new env with old (1.0 = undamped)
    noise::Float64         = 0.0     # >0: relative amplitude of noise added periodically
    noise_every::Int       = 0       # >0: inject noise every N sweeps
    # Wall-clock budget for the whole sweep loop, seconds (0 = unlimited).
    # `rebuild_envs!` stops before starting a sweep it predicts cannot finish
    # inside the budget, and returns what it has. Without this a rung that
    # overruns its Slurm allocation is killed mid-sweep and writes NOTHING --
    # the whole allocation is lost rather than yielding a usable, if
    # unconverged, value. The prediction uses the slowest sweep seen so far,
    # which is the conservative choice since sweep cost grows with chi.
    max_seconds::Float64   = 0.0
    quiet::Bool            = false
    # Stall stop (0 = off): quit when the best std of the last `stall_patience`
    # sweeps is not below `stall_factor` x the best std before them. Unlike
    # `stuck_patience`, a single noisy dip does not reset it -- an oscillating std
    # that never improves on its record is caught. Only single-column sweeps count
    # (the two-column ones use a different estimator).
    stall_patience::Int    = 0
    stall_factor::Float64  = 1.0
    # Symmetry-exploiting sweeps of the array backend (DevTransverse, OptColumns only).
    symmetric::Bool        = false
    # Value-settled criterion (on by default since 1.12; `target_dov=0` restores the std-only criterion). When `target_dov > 0`, convergence needs BOTH
    #   (a) the within-sweep spread `std` is small (`std < target_std`, confirmed on the full range) OR no longer
    #       improving (`stall_patience` > 0 and `is_stalled`), AND
    #   (b) the overlap value is settled across sweeps: the last `dov_patience` regular-sweep values lie within
    #       `target_dov` of each other (`value_settled`) -- a steady value and a small oscillation both pass.
    # `stuck_patience` is ignored in this mode and the stall/stuck stops no longer end the run by themselves
    # (they only satisfy (a)); the run continues to `max_sweeps` or `max_seconds` until (a) and (b) both hold.
    # OptColumns only: the ITensors `rebuild_envs!` ignores these two fields.
    target_dov::Float64    = 5e-4
    dov_patience::Int      = 2
end

""" `true` if the last `patience` entries of `h` (overlap values, regular sweeps only) span at most `tol`
(max - min of the real parts, relative-free). Covers a flat series and a bounded oscillation alike. """
function value_settled(h::AbstractVector{<:Number}; patience::Int=3, tol::Real=1e-4)
    patience <= 1 && return false
    length(h) < patience && return false
    w = real.(@view h[end-patience+1:end])
    return maximum(w) - minimum(w) <= tol
end

""" `true` if none of the last `patience` entries of `h` beats `factor` x the best
entry before them. `h` must hold comparable estimates (single-column sweeps only). """
function is_stalled(h::AbstractVector{<:Real}; patience::Int=3, factor::Real=1.0)
    patience <= 0 && return false
    length(h) <= patience && return false
    return minimum(@view h[end-patience+1:end]) >= factor * minimum(@view h[1:end-patience])
end

""" `true` if the *last* `patience` consecutive steps of `history_std` were all
non-decreasing, i.e. the sweeps are no longer making progress right now.

Only the tail matters: an early non-decreasing streak (normal while the bond
dimension is still growing during the two-column sweeps) must not latch the
result to `true` for the rest of the run. """
function is_stuck(history_std::AbstractVector{<:Real}; patience::Int=3)
    patience <= 0 && return false
    length(history_std) <= patience && return false

    for ii in (length(history_std) - patience + 1):length(history_std)
        history_std[ii] >= history_std[ii - 1] || return false
    end

    return true
end

# Custom show for SweepParams
function Base.show(io::IO, obj::SweepParams)
    println(io, "$(typeof(obj))")
    for field in fieldnames(typeof(obj))
        value = getfield(obj, field)
        println(io, "  $(field): ", value isa AbstractArray ? summary(value) : value)
    end
end
