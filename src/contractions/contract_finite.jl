""" The two halves of a simple transverse contraction: returns `(L, R)`, the left edge
with the first `Nhalf` bulk MPOs applied and the right edge with the remaining ones.
Shared by `contract_tn_transverse`, `contract_cols` and `contract_cols_ratio`.

`alg = nothing` (default) keeps the original scheme: `applyns` on the left, `apply`
on the right, each contracting exactly and truncating to `cutoff`/`maxdim` after.
With an `alg` (e.g. `"densitymatrix"`, `"naive"`) both halves use the truncating
`tapplys`/`tapply` with that algorithm, so they are truncated the same way and a
disagreement between them can be read as a truncation effect. The left vector
absorbs each column through its primed site index (`tapplys` swapprimes the MPO),
the right one through the unprimed one (`tapply`). """
function contract_halves(left_mps::TMPSorMPS, mpos_bulk::Vector, right_mps::TMPSorMPS; cutoff=1e-12, maxdim=512,
                         Nhalf::Int=halfsite(mpos_bulk), alg=nothing)
    left_mps, right_mps = unsided(left_mps), unsided(right_mps)  # accept a tagged boundary vector, work on the MPS

    @info "Total length L=$(1+length(mpos_bulk)+1) Nt = $(length(left_mps)) ||  L=1:$(Nhalf), R=$(Nhalf+1:length(mpos_bulk)) "
    L = left_mps
    @showprogress for mpo in mpos_bulk[1:Nhalf]
        L = alg === nothing ? applyns(mpo, L; cutoff, maxdim) : first(tapplys(mpo, L; alg, cutoff, maxdim))
    end

    R = right_mps
    @showprogress for mpo in reverse(mpos_bulk[Nhalf+1:end])
        R = alg === nothing ? apply(mpo, R; cutoff, maxdim) : first(tapply(mpo, R; alg, cutoff, maxdim))
    end

    return L, R
end


""" Simple transverse contraction: `contract_halves` (same kwargs, incl. `alg` and
`Nhalf`), then the overlap of the two halves. Returns `(value, χmax)`. """
function contract_tn_transverse(left_edge::TMPSorMPS, MPO_list::Vector{MPO}, right_edge::TMPSorMPS; kwargs...)
    left_edge, right_edge = unsided(left_edge), unsided(right_edge)  # accept a tagged boundary vector, work on the MPS

    ll, rr = contract_halves(left_edge, MPO_list, right_edge; kwargs...)
    overlap_noconj(ll,rr), max(maxlinkdim(ll), maxlinkdim(rr))
end


""" Traditional contraction scheme: applies all N rows of rows_mpo to bottom_mps and computes <top_mps|evolved bottom mps>, 
so the order of rows is from bottom to top """
function contract_tn_tetris(bottom_mps::TMPSorMPS, rows_mpo::Vector{MPO}, top_mps::TMPSorMPS; cutoff::Float64=1e-10, maxdim::Int=512)
    bottom_mps, top_mps = unsided(bottom_mps), unsided(top_mps)  # accept a tagged boundary vector, work on the MPS

    bottom_evolved = bottom_mps
    for mm in rows_mpo 
        bottom_evolved = apply(mm, bottom_evolved; cutoff, maxdim)
    end

    return inner(top_mps, bottom_evolved),  maxlinkdim(bottom_evolved)
end
