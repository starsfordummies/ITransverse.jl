using ITensors
using ITensorMPS
using ITransverse

# Loschmidt echo of the 3-state Potts chain from the paramagnetic product state, by power
# method on the forward tMPO, with and without Z3 QN conservation.
#
#  - :sigma, SymSVD: H = -J Σ(Σ_iΣ†_{i+1} + h.c.) - f Σ(τ+τ†), symmetric-SVD gates,
#                    initial state |+> = (1,1,1)/√3 (the τ = 1 eigenstate)
#  - :tau,   Murg:   the same model Fourier-rotated (Σ ↔ τ), so that the Z3 generator ∏Σ is
#                    diagonal; initial state [0,0,1] (Σ = 1, Z3 neutral) - the image of |+>
#  - :tau,   Murg, Z3 QNs: the same network as the previous one, block sparse
#
# All three describe the same network. With QNs the single Murg tensor is symmetric only up to
# charge conjugation C (p -> -p on the bond), Tᵀ = C T C; the neutral initial state is
# C-invariant, so C T C = T and L = Rᵀ holds: the RTM truncations apply. (A charged initial
# state, e.g. [1,0,0], would break this.)
#
# Why QNs matter here beyond speed: the edge vectors live in one Z3 sector of the time chain.
# Without QNs, roundoff seeds the other sectors and, once the column is long enough that one
# of those has a larger eigenvalue, the power method converges there - to a fixed point with
# ~zero overlap with the boundaries, irrelevant for the echo. The QN run cannot leave the
# sector. Watch `edge_overlap` below (ts=12 is already long enough to show it).

function potts_loschmidt(b::FwtMPOBlocks, ts::Int, pm_params)
    tp = b.tp
    Nsteps = tp.nbeta + ts
    # copies of the rotated site index: keeps the QN space (and arrows) of the time sites
    time_sites = [sim(b.iP; tags="Site,time,t=$i") for i in 1:Nsteps]

    mpo       = fw_tMPO(b, time_sites; tr=tp.bl)
    start_mps = fw_tMPS(b, time_sites; tr=tp.bl, LR=:right)
    left_edge = fw_tMPS(b, time_sites; tr=tp.bl, LR=:left)

    pm_observer = observer("chi" => (; state) -> maxlinkdim(state))

    right, ds2 = powermethod_sym(start_mps, mpo, pm_params; (observer!)=pm_observer)

    left = transpose(right)
    normalization = overlap_noconj(left, right)
    leading_eig = overlap_noconj(left, apply_column(mpo, right)) / normalization

    # does the fixed point talk to the boundary at all?
    edge_overlap = abs(overlap_noconj(left_edge, right)) / (norm(left_edge) * norm(right))

    return right, (; ds2, leading_eig, edge_overlap, pm_observer,
                     entropy=gensym_renyi_entropies(right / sqrt(normalization)))
end


function main_losch_potts(; ts=12, J=1.0, f=0.5, dt=0.1, nbeta=2, maxdim=64)

    pm_params = PMParams(;
        truncp        = (; cutoff=1e-12, maxdim, alg="RTMsym"),
        itermax       = 400,
        eps_converged = 1e-10,
        normalization = "overlap",
    )

    plus    = ComplexF64[1, 1, 1] / sqrt(3)
    neutral = ComplexF64[0, 0, 1]
    s_qn    = siteind("S1_Z3"; conserve_qns=true)

    runs = (
        ("sigma/SymSVD", PottsParams(J, f; coupling=:sigma),                 SymSVD(), plus),
        ("tau/Murg",     PottsParams(J, f; coupling=:tau),                   Murg(),   neutral),
        ("tau/Murg Z3",  PottsParams(J, f; coupling=:tau, phys_site=s_qn),   Murg(),   neutral),
    )

    results = map(runs) do (name, mp, scheme, init_state)
        b = FwtMPOBlocks(tMPOParams(mp; dt, nbeta, scheme, init_state))
        psi, res = potts_loschmidt(b, ts, pm_params)
        @info "$(rpad(name, 13)) λ = $(round(res.leading_eig, digits=8)) |λ| = $(round(abs(res.leading_eig), digits=6))  edge overlap = $(round(res.edge_overlap, sigdigits=3))  χ = $(maxlinkdim(psi))  QNs: $(hasqns(psi))"
        (; name, psi, res)
    end

    return results
end


results = main_losch_potts()
