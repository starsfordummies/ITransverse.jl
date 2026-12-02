import ITensorMPS: maxlinkdim 

"""
 Environment structures for transverse contraction.
 For a finite network of N columns, we build N-1 left and N-1 right environments.

 Indexing convention (N=6 example):

    L[1](-L[2](-L[3](-L[4](-L[5](
    (T1)   T2    T3    T4    T5  (T6)
          )R[2])R[3])R[4])R[5])R[6-1=5]... wait

 Actually:
    L[jj] = L[jj-1] * E[jj]   (L[1] = left boundary column E[1])
    R[jj] = E[jj+1] * R[jj+1] (R[NN-1] = right boundary column E[NN])

 The full contraction of the network is L[jj] * R[jj] for any interior jj.

 The two types:
  - LEnvironments: holds L[1..NN-2]. Slot NN-1 does not exist (never produced by sweeps).
  - REnvironments: holds R[2..NN-1]. Slot 1 does not exist (never produced by sweeps).
"""
abstract type AbstractEnvironments{T} end

# ── shared helpers ─────────────────────────────────────────────────────────────

Base.length(ee::AbstractEnvironments)   = length(ee.envs)
Base.size(ee::AbstractEnvironments)     = (length(ee.envs),)
Base.lastindex(ee::AbstractEnvironments) = last(_valid_range(ee))

function Base.pop!(ee::AbstractEnvironments)
    return pop!(ee.envs), pop!(ee.log_norms)
end
function Base.popfirst!(ee::AbstractEnvironments)
    return popfirst!(ee.envs), popfirst!(ee.log_norms)
end

function ITensorMPS.maxlinkdim(ee::AbstractEnvironments)
    r = _valid_range(ee)
    isempty(r) && return 0
    return maximum(maxlinkdim(ee.envs[i]) for i in r)::Int
end

function _setindex_unsafe!(ee::AbstractEnvironments, v, i::Int)
    ee.envs[i] = v
end

""" if ortho_psi=0, do not orthogonalize; -1 orthogonalizes on last site;
    >0 orthogonalizes on that site. """
function update_env!(ee::AbstractEnvironments, jj::Int, psi::MPS; ortho_psi::Int=-1)
    _check_valid(ee, jj)
    # Orthogonalize a (shallow) copy: `psi` is often a column of the network itself
    # (the boundary seeds `cc[1]`, `cc[NN]`), and regauging it in place changed the
    # edge tensors elementwise -- harmless for the value, but it broke any elementwise
    # comparison of the columns (symmetry checks) as soon as environments were built.
    if ortho_psi == -1
        psi = orthogonalize(psi, length(psi))
    elseif ortho_psi > 0
        psi = orthogonalize(psi, ortho_psi)
    end
    ee.log_norms[jj] = log(norm(psi))
    ee.envs[jj]      = normalize(psi)
end

function Base.setindex!(ee::AbstractEnvironments, psi::MPS, i::Int)
    update_env!(ee, i, psi; ortho_psi=0)
end

function Base.show(io::IO, ::MIME"text/plain", ee::AbstractEnvironments)
    r    = _valid_range(ee)
    lens = length.(ee.envs[r])
    dims = maxlinkdim.(ee.envs[r])
    print(io, "$(typeof(ee)) range=$(r)|lengths=$lens|χ=$dims")
end

# ── LEnvironments ──────────────────────────────────────────────────────────────

""" Left environments L[1..NN-2] for a network of NN columns.
    L[1] is the left boundary; L[NN-1] is never produced by sweeps and does not exist. """
struct LEnvironments{T} <: AbstractEnvironments{T}
    envs::Vector{T}
    log_norms::Vector{Float64}
end

""" Construct LEnvironments for a network of `n` columns, seeding L[1] from `boundary`. """
function LEnvironments(n::Int, boundary::MPS; ortho_psi::Int=-1)
    envs      = Vector{MPS}(undef, n-1)
    log_norms = fill(0.0, n-1)
    ee = LEnvironments(envs, log_norms)
    update_env!(ee, 1, boundary; ortho_psi)
    return ee
end

_valid_range(ee::LEnvironments) = 1:length(ee.envs)-1

function _check_valid(ee::LEnvironments, i::Int)
    i == length(ee.envs) && error(
        "LEnvironments[$i] is the unused boundary slot (NN-1); it is never produced by sweeps")
    1 <= i <= length(ee.envs) || throw(BoundsError(ee, i))
end

function Base.getindex(ee::LEnvironments, i::Int)
    _check_valid(ee, i)
    return ee.envs[i]
end

function Base.eachindex(ee::LEnvironments) 
    return _valid_range(ee)
end

function Base.iterate(ee::LEnvironments, state=1)
    state > length(ee.envs)-1 && return nothing
    return (ee.envs[state], state + 1)
end

# Broadcasting (e.g. maxlinkdim.(le)) operates on the valid slice, skipping the dead last slot.
Base.broadcastable(ee::LEnvironments) = view(ee.envs, 1:length(ee.envs)-1)

# Dead slot is at envs[end]; pop the last *valid* entry (at end-1) without touching it.
function Base.pop!(ee::LEnvironments)
    n = length(ee.envs)
    n < 2 && throw(ArgumentError("LEnvironments has no valid entries to pop"))
    val     = ee.envs[n-1]
    lognorm = ee.log_norms[n-1]
    deleteat!(ee.envs,      n-1)
    deleteat!(ee.log_norms, n-1)
    return val, lognorm
end

# ── REnvironments ──────────────────────────────────────────────────────────────

""" Right environments R[2..NN-1] for a network of NN columns.
    R[NN-1] is the right boundary; R[1] is never produced by sweeps and does not exist. """
struct REnvironments{T} <: AbstractEnvironments{T}
    envs::Vector{T}
    log_norms::Vector{Float64}
end

""" Construct REnvironments for a network of `n` columns, seeding R[NN-1] from `boundary`. """
function REnvironments(n::Int, boundary::MPS; ortho_psi::Int=-1)
    envs      = Vector{MPS}(undef, n-1)
    log_norms = fill(0.0, n-1)
    ee = REnvironments(envs, log_norms)
    update_env!(ee, n-1, boundary; ortho_psi)
    return ee
end

_valid_range(ee::REnvironments) = 2:length(ee.envs)

function _check_valid(ee::REnvironments, i::Int)
    i == 1 && error(
        "REnvironments[1] is the unused boundary slot; it is never produced by sweeps")
    1 <= i <= length(ee.envs) || throw(BoundsError(ee, i))
end

function Base.getindex(ee::REnvironments, i::Int)
    _check_valid(ee, i)
    return ee.envs[i]
end

function Base.eachindex(ee::REnvironments)
    return _valid_range(ee)
end

function Base.iterate(ee::REnvironments, state=2)
    state > length(ee.envs) && return nothing
    return (ee.envs[state], state + 1)
end

# Broadcasting (e.g. maxlinkdim.(re)) operates on the valid slice, skipping the dead first slot.
Base.broadcastable(ee::REnvironments) = view(ee.envs, 2:length(ee.envs))

# Dead slot is at envs[1]; pop the first *valid* entry (at position 2) without touching it.
function Base.popfirst!(ee::REnvironments)
    length(ee.envs) < 2 && throw(ArgumentError("REnvironments has no valid entries to popfirst"))
    val     = ee.envs[2]
    lognorm = ee.log_norms[2]
    deleteat!(ee.envs,      2)
    deleteat!(ee.log_norms, 2)
    return val, lognorm
end

# ── paired functions ───────────────────────────────────────────────────────────

function overlap_at(le::LEnvironments, re::REnvironments, jj::Int)
    NN = length(le)
    overlap  = overlap_noconj(le[jj], re[jj])
    overlap *= exp(sum(@view le.log_norms[1:jj]) + sum(@view re.log_norms[jj:NN]))
    return overlap
end

function overlap_mid(le::LEnvironments, re::REnvironments)
    overlap_at(le, re, cld(length(le), 2))
end

function overlap_probe_sites(le::LEnvironments; boundary_offset::Int=2)
    lo, hi = 2, length(le)-1
    lo <= hi || throw(ArgumentError("LEnvironments too small to have paired sites"))
    left_site   = clamp(lo + boundary_offset - 1, lo, hi)
    center_site = cld(lo + hi, 2)
    right_site  = clamp(hi - boundary_offset + 1, lo, hi)
    @debug "evaluating at $(left_site), $(center_site), $(right_site)"
    return unique((left_site, center_site, right_site))
end

""" Compute mean overlaps on three probe sites and their (absolute) stdev. """
function overlap_envs_3sites(le::LEnvironments, re::REnvironments; boundary_offset::Int=2)
    site_range = overlap_probe_sites(le; boundary_offset)
    overlaps   = overlaps_envs(le, re; site_range)
    return mean(overlaps), std(overlaps)::Float64
end

""" Compute mean overlaps in `site_range` and their (absolute) stdev. """
function overlap_envs(le::LEnvironments, re::REnvironments; site_range=2:length(le)-1)
    overlaps = overlaps_envs(le, re; site_range)
    return mean(overlaps), std(overlaps)::Float64
end

""" Compute overlaps between envs at sites in `site_range`. """
function overlaps_envs(le::LEnvironments, re::REnvironments; site_range=2:length(le)-1)
    return [overlap_at(le, re, jj) for jj in site_range]
end

""" Compute Generalized Renyi-2 for the two central envs. """
function half_gen_renyi2(le::LEnvironments, re::REnvironments)
    hs = cld(2 + length(le)-1, 2)
    gen_renyi2(le[hs], re[hs])
end

""" Compute Generalized SVD entropy for the two central envs. """
function half_gen_svd_vn(le::LEnvironments, re::REnvironments)
    hs = cld(2 + length(le)-1, 2)
    generalized_svd_vn_entropy(le[hs], re[hs])
end

"""
    check_envs_consistent(le, re, cc) -> nothing

Check that `le` (LEnvironments), `re` (REnvironments), and `cc` are mutually
consistent with sweep update rules.
"""
function check_envs_consistent(le::LEnvironments, re::REnvironments, cc::Columns)
    NN = length(cc)
    NL, NR = length(le), length(re)

    NL == NN - 1 || throw(DimensionMismatch(
        "LEnvironments has $NL entries; expected $(NN-1)"))
    NR == NN - 1 || throw(DimensionMismatch(
        "REnvironments has $NR entries; expected $(NN-1)"))

    for jj in _valid_range(le)
        isassigned(le.envs, jj) || error("LEnvironments[$jj] is uninitialized")
        lL      = length(le[jj])
        lcol_jj = length(cc[jj])
        lcol_j1 = length(cc[jj+1])

        lL <= lcol_jj || throw(DimensionMismatch(
            "LEnvironments[$jj] (length $lL) > cc[$jj] (length $lcol_jj)"))
        if jj < NN-2
            lcol_j1 >= lL || throw(DimensionMismatch(
                "cc[$(jj+1)] (length $lcol_j1) < LEnvironments[$jj] (length $lL); column too short to extend left env"))
        end
    end

    for jj in _valid_range(re)
        isassigned(re.envs, jj) || error("REnvironments[$jj] is uninitialized")
        lR      = length(re[jj])
        lcol_jj = length(cc[jj])
        lcol_j1 = length(cc[jj+1])

        lR <= lcol_j1 || throw(DimensionMismatch(
            "REnvironments[$jj] (length $lR) > cc[$(jj+1)] (length $lcol_j1)"))
        if jj > 2
            lcol_jj >= lR || throw(DimensionMismatch(
                "cc[$jj] (length $lcol_jj) < REnvironments[$jj] (length $lR); column too short to extend right env"))
        end
    end

    return nothing
end

