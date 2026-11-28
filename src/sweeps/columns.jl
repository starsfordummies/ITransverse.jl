""" Columns struct for a system of length N: stores
 - `ledge` : left boundary (MPS)  → logical index 1
 - `cols`  : N-2 inner columns (MPO), 1-indexed internally → logical indices 2..N-1
 - `redge` : right boundary (MPS) → logical index N

`length(cc) == length(cc.cols) + 2 == N`.
Access via `cc[i]` (1-based, public API); direct field access `cc.cols[k]`
corresponds to logical column `k+1`.
"""
mutable struct Columns
    ledge::MPS
    cols::Vector{MPO}
    redge::MPS
end

""" Construct a Columns of logical length `L` (= L-2 inner MPOs + 2 edges).
All inner MPOs are initialised as independent copies of `col`. """
function Columns(L::Int, ledge::MPS, col::MPO, redge::MPS)
    L >= 2 || throw(ArgumentError("L must be >= 2 (got $L)"))
    cols = [copy(col) for _ in 1:L-2]
    Columns(ledge, cols, redge)
end

""" Written out rather than `Adapt.@adapt_structure Columns`, because the macro
recurses into the `ledge`/`redge` MPS but NOT into `cols::Vector{MPO}` -- `adapt`
on a plain Vector leaves its elements untouched. That silently produces a
half-converted `Columns` (F32 edges, F64 interior) whose contraction promotes
straight back to F64, so a precision experiment run through it measures nothing.

Defining this alongside the macro is not an option: the macro emits the same
method, and the duplicate is a warning on Julia 1.13 but a hard "Method
overwriting is not permitted during Module precompilation" error on 1.12. """
Adapt.adapt_structure(to, cc::Columns) = Columns(
    Adapt.adapt(to, cc.ledge),
    [Adapt.adapt(to, m) for m in cc.cols],
    Adapt.adapt(to, cc.redge),
)

Base.length(cc::Columns)    = length(cc.cols) + 2   # L-2 inner cols + 2 edges
Base.size(cc::Columns)      = (length(cc),)
Base.eachindex(cc::Columns) = 1:length(cc)
Base.lastindex(cc::Columns) = length(cc)

function Base.getindex(cc::Columns, i::Int)
    n = length(cc)
    @boundscheck 1 <= i <= n || throw(BoundsError(cc, i))
    if i == 1
        return cc.ledge
    elseif i == n
        return cc.redge
    else
        return cc.cols[i - 1]   # logical 2..N-1  →  cols[1..N-2]
    end
end
function Base.getindex(cc::Columns, r::AbstractRange{Int})
    return [cc[i] for i in r] 
end

""" The edges are MPS and the inner columns MPO; assigning the wrong type at a
position is caught here rather than surfacing later as an index mismatch. """
function Base.setindex!(cc::Columns, v, i::Int)
    n = length(cc)
    @boundscheck 1 <= i <= n || throw(BoundsError(cc, i))
    if i == 1
        v isa MPS || throw(ArgumentError("cc[1] is the left boundary and must be an MPS, got $(typeof(v))"))
        cc.ledge = v
    elseif i == n
        v isa MPS || throw(ArgumentError("cc[$n] is the right boundary and must be an MPS, got $(typeof(v))"))
        cc.redge = v
    else
        v isa MPO || throw(ArgumentError("cc[$i] is an inner column and must be an MPO, got $(typeof(v))"))
        cc.cols[i - 1] = v
    end
end

""" Insert MPO `v` at logical position `i` (2 ≤ i ≤ length(cc)).
After insertion `cc[i] === v` and the previous `cc[i:end]` shift right. """
function Base.insert!(cc::Columns, i::Int, v::MPO)
    @boundscheck 2 <= i <= length(cc) || throw(BoundsError(cc, i))
    insert!(cc.cols, i - 1, v)
end

function Base.iterate(cc::Columns, state=1)
    n = length(cc)   # = length(cols) + 2
    state > n && return nothing
    return (cc[state], state + 1)
end

function Base.show(io::IO, ::MIME"text/plain", cc::Columns)
    npl1(x) = count(!isempty, siteinds(x, plev=1))
    npl0(x) = count(!isempty, siteinds(x, plev=0))

    LR = vcat("L", [  npl0(col) > npl1(col) ? "L" : npl1(col) == npl0(col) ? "C" : "R" for col in cc[2:end-1] ], "R")
    println(io, "N=$(length(cc)) Columns (max length = $(maximum(length.(cc)))), plateau = $(get_plateau(cc))")
    println(io, ["$(LR[ii])$(length(cc[ii]))" for ii = 1:length(LR)])
end

function ITensorMPS.siteinds(cc::Columns)
    half = halfsite(cc)
    ts = firstsiteinds(cc[half])
end

""" Return the logical indices of all columns (edges included) that have the
maximum length.  For a symmetric cone with lengths [1,2,3,4,4,4,3,2,1] this
returns [4,5,6]; if all columns have equal length (including both edges) it
returns 1:N. """
function get_plateau(cc::Columns)
    lens = length.(collect(cc))
    isempty(lens) && return Int[]
    maxlen = maximum(lens)
    return findall(==(maxlen), lens)
end


""" Given a Columns struct,
performs the exact (up to maxdim) contraction from the edges towawrds the center, without using environments

Both halves truncate with `alg` (default `"densitymatrix"`). They call different
routines only because they travel in opposite directions: the left half absorbs
each column from the right, so the tMPO's *primed* site index is the one facing
the accumulated MPS and `tapplys` (which swapprimes the MPO before contracting)
is the correct application; the right half absorbs from the left and uses the
plain `tapply`. Getting this backwards silently contracts the wrong leg.

The left half used to accumulate with `applyns(...; truncate=true)`, i.e.
contract exactly and then `truncate!` the product. That made the two halves
inconsistent -- one naive, one density-matrix -- so a disagreement between them
could not be read as a truncation effect. """
function contract_cols(cc::Columns; cutoff=1e-12, maxdim=512, alg="densitymatrix")

    NN = length(cc)

    ll = cc[1]

    prog_l = Progress(div(NN,2)-1; dt=10, desc="contract_cols →", showspeed=true)
    for jj = 2:div(NN,2)
        ll, _ = tapplys(cc[jj], ll; alg, cutoff, maxdim)
        next!(prog_l; showvalues=[(:maxdim_ll, maxlinkdim(ll))])
    end

    rr = cc[end]

    prog_r = Progress(NN-1-div(NN,2); dt=10, desc="contract_cols ←", showspeed=true)
    for jj = NN-1:-1:div(NN,2)+1
        rr, _ = tapply(cc[jj], rr; alg, cutoff, maxdim)
        next!(prog_r; showvalues=[(:maxdim_rr, maxlinkdim(rr))])
    end

    @info "χmax = $(maxlinkdim(ll)), $(maxlinkdim(rr)))"
    overlap_noconj(ll,rr)
end


""" Sweepless contraction returning `<op>` as the RATIO `<L|op|R> / <L|1|R>`,
both evaluated on the same truncated boundaries.

`contract_cols` returns the folded network value directly, which is right only
because the operator-free network equals `<psi0|psi0> = 1` exactly. Under
truncation it does not, and `expval_LR` already says so: *"Does NOT normalize
here by `<L|1|R>`, need to do it separately."* This is that division, done with
boundaries that never saw the operator, so the two contractions differ in one
column and share every truncation the accumulation made.

`cc` must be the OPERATOR-FREE cone (`fold_op=nothing`): the operator column is
never absorbed, it is built at the end by `expval_LR` from the time sites of the
accumulated boundary, so both columns automatically carry the right indices.

Returns a NamedTuple. `imag(value)` is a free error monitor -- the exact value is
real -- and `gnorm_l/nrm_l` compares the bilinear norm the contraction pairs
through against the Euclidean norm `alg="densitymatrix"` optimizes. """
function contract_cols_ratio(cc::Columns, b::FoldtMPOBlocks;
                             fold_op::AbstractVector,
                             op_site::Int=plateau_op_site(cc),
                             cutoff=1e-12, maxdim=512, alg="densitymatrix")

    NN = length(cc)
    2 < op_site < NN || throw(ArgumentError("op_site=$op_site outside 3:$(NN-1)"))

    ll = cc[1]
    prog_l = Progress(op_site-2; dt=10, desc="contract_cols_ratio →", showspeed=true)
    for jj = 2:op_site-1
        ll, _ = tapplys(cc[jj], ll; alg, cutoff, maxdim)
        next!(prog_l; showvalues=[(:maxdim_ll, maxlinkdim(ll))])
    end

    rr = cc[end]
    prog_r = Progress(NN-1-op_site; dt=10, desc="contract_cols_ratio ←", showspeed=true)
    for jj = NN-1:-1:op_site+1
        rr, _ = tapply(cc[jj], rr; alg, cutoff, maxdim)
        next!(prog_r; showvalues=[(:maxdim_rr, maxlinkdim(rr))])
    end

    num = expval_LR(ll, rr, fold_op, b)
    den = expval_LR(ll, rr, vectorized_identity(length(fold_op)), b)

    return (; value=num/nan_if_zero(den), num, den, op_site,
            chi_l=maxlinkdim(ll), chi_r=maxlinkdim(rr),
            nrm_l=norm(ll), nrm_r=norm(rr),
            gnorm_l=sqrt(complex(overlap_noconj(ll, ll))),
            gnorm_r=sqrt(complex(overlap_noconj(rr, rr))))
end

# den underflowing to zero would turn a diagnosable amplitude collapse into a
# silent NaN/Inf; make it an explicit NaN instead.
nan_if_zero(x) = iszero(x) ? oftype(x, NaN) : x