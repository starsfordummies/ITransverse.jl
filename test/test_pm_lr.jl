using ITensors, ITensorMPS, ITransverse
using Test
using Random

# The fixed point of a NON-symmetric transfer column (Murg gates) needs the left-right
# power method: its generalized Renyi-2 must reproduce the one of the symmetric (SymSVD)
# column, which describes the same physics in another gauge. The symmetric power method
# applied to the Murg column ("fake symmetric") converges, but to the wrong value.
@testset "powermethod_lr on a non-symmetric column (Potts)" begin
    Random.seed!(1)
    ts = siteinds(3, 20)
    psi0 = random_mps(ts)
    # χ saturates at 18 here, so maxdim=32 truncates nothing beyond the cutoff
    pm_params = PMParams(truncp=(cutoff=1e-12, maxdim=32, direction=:right, alg="densitymatrix"), quiet=true)

    bsym = FwtMPOBlocks(SymSVD(), PottsParams(1, 0.9); init_state=[1,0,0])
    psi_pmsym, _ = powermethod_sym(psi0, fw_tMPO(bsym, ts), pm_params)

    bns = FwtMPOBlocks(Murg(), PottsParams(1, 0.9); init_state=[1,0,0])
    fwmpo = fw_tMPO(bns, ts)
    psi_fakesym, _ = powermethod_sym(psi0, fwmpo, pm_params)
    left, right, _ = ITransverse.powermethod_lr(psi0, fwmpo, fwmpo, pm_params)

    s2_sym  = gen_renyi2(psi_pmsym, psi_pmsym)
    s2_lr   = gen_renyi2(left, right)
    s2_fake = gen_renyi2(psi_fakesym, psi_fakesym)

    @test maximum(abs.(s2_lr .- s2_sym)) < 1e-4      # measured 3e-6
    @test maximum(abs.(s2_fake .- s2_sym)) > 1e-1    # measured 0.74
end
