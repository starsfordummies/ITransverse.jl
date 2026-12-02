"""
    build_cols_rect(b, Nt, L; fold_op, fold_op2=nothing, op_site=cld(L, 2)) -> Columns

Rectangular network of `L` columns, all `Nt` time steps tall: a finite open chain of
`L` sites, whose ends are the edge tMPSs (`folded_tMPS`, `LR=:left`/`:right`). This is
the finite-chain counterpart of `build_cols_cone`, which approximates the infinite
chain inside a light cone; the two agree once `L` is wide enough that the chain ends
cannot reach the operator within `Nt` steps.

`fold_op` sits on column `op_site`; `fold_op2`, when given, on `op_site+1` (equal-time
nearest-neighbour correlator). Both must be inner columns. All columns share the same
time sites. The sweeps (`initialize_envs`, `rebuild_envs!`) work on it unchanged; the
cone-only tools (`extend_cone!`, `shrink_cone!`) do not apply: to go to a larger `Nt`,
build the network again.
"""
function build_cols_rect(b, Nt::Int, L::Int; fold_op, fold_op2=nothing, op_site::Int=cld(L, 2))
    L >= 5 || throw(ArgumentError("a rectangular sweep network needs L >= 5 columns (got $L)"))
    last_op = op_site + (fold_op2 !== nothing)
    2 <= op_site && last_op <= L - 1 || throw(ArgumentError(
        "operator column(s) $(op_site):$(last_op) must be inner columns, i.e. within 2:$(L-1)"))

    ts = folded_time_sites(b, Nt)
    ll = MPS(folded_tMPS(b, ts; LR=:left))
    rr = MPS(folded_tMPS(b, ts; LR=:right))

    cc = Columns(L, ll, folded_tMPO(b, ts), rr)    # identity-top inner columns
    cc[op_site] = folded_tMPO(b, ts; fold_op)
    fold_op2 === nothing || (cc[op_site + 1] = folded_tMPO(b, ts; fold_op=fold_op2))
    return cc
end
