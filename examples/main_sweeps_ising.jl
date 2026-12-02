using ITensors
using ITensorMPS
using ITransverse
using Observers

# <Z> at time T for the integrable Ising chain H = -J Σ XX - g Σ Z, starting from |↑↑…↑>,
# from the folded transverse network with the column/environment RTM sweeps:
#
#  1. `build_cols_cone`  : the network as a light cone of columns, <Z> inserted in the middle
#  2. `initialize_envs`  : a first (density-matrix) seed for the left/right environments
#  3. `rebuild_envs!`    : sweep the environments until the network value settles
#
# The folded network without the operator equals <ψ0|ψ0> = 1, so the converged overlap is <Z>
# directly. As a cross-check we compare against TEBD on a finite chain, wide enough that the
# light cone (v ≤ 2 min(J,g)) from the middle never reaches the edges within T.

function main_sweeps_ising(; T=5.0, g=0.7, J=1.0, dt=0.1, maxdim=128, cutoff=1e-12,
                             cone_slope=1, midL=3)

    Nt = round(Int, T / dt)

    mp = IsingParams(J, g, 0.0)
    tp = tMPOParams(mp; dt, scheme=Murg(), nbeta=0, init_state=up_state)
    b  = FoldtMPOBlocks(tp)

    truncp = (; cutoff, maxdim, direction=:right, alg="RTM")

    cc = build_cols_cone(b, Nt, cone_slope, midL; fold_op=vZ)
    @info "Light cone" cc

    le, re = initialize_envs(cc; truncp...)

    swp = SweepParams(; max_sweeps=10, target_std=1e-8)
    res = rebuild_envs!(le, re, cc; truncp..., swp)

    Z, Zstd = overlap_envs(le, re)

    @info "Sweeps" converged=res.converged nsweeps=length(res.history_ov) χ=res.history_chi[end]
    @info "⟨Z⟩(T=$T) = $(real(Z))  (|Im| = $(abs(imag(Z))), spread over sites = $Zstd)"

    # ── TEBD reference ────────────────────────────────────────────────────────
    LL  = 2 * ceil(Int, 2 * min(J, g) * T) + 11   # odd, with margin around the light cone
    obs = observer("Z" => (; state) -> expect(state, "Z")[halfsite(state)])
    tebd(LL, tp, Nt; maxdim=256, cutoff=1e-12, (observer!)=obs)
    Zref = real(obs[!, "Z"][end])

    @info "TEBD (L=$LL) ⟨Z⟩(T=$T) = $Zref  |Δ| = $(abs(Z - Zref))"

    return Z, Zref, res
end

Z, Zref, res = main_sweeps_ising()
