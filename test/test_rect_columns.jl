using ITensors
using ITensorMPS
using ITransverse
using Test

# Rectangular (finite open chain) networks: the sweeps must reproduce the exact
# contraction of the same network.
@testset "rectangular columns" begin
    b  = FoldtMPOBlocks(ising_tp(integrable=false))
    fz = [1,0,0,-1]
    tp = (cutoff=1e-12, maxdim=64, direction=:right)

    function swept(cc, alg)
        le, re = initialize_envs(cc; tp...)
        r = rebuild_envs!(le, re, cc; tp..., alg, swp=SweepParams(quiet=true))
        return first(overlap_envs(le, re)), r
    end

    @testset "one operator" begin
        cc = build_cols_rect(b, 8, 12; fold_op=fz)
        @test all(==(8), length.(collect(cc))) && length(cc) == 12
        exact = contract_cols(cc; cutoff=1e-14, maxdim=512)
        for alg in ("RTM", "naiveRTM")
            ev, r = swept(cc, alg)
            @test r.converged
            @test ev ≈ exact atol=1e-8
        end
        # one-sided: no sweeps, but `converged` and the history now reflect the result
        ev, r = swept(cc, "densitymatrix")
        @test ev ≈ exact atol=1e-6
        @test r.converged && length(r.history_std) == 1
    end

    @testset "pair operator" begin
        cc = build_cols_rect(b, 6, 10; fold_op=fz, fold_op2=fz)
        exact = contract_cols(cc; cutoff=1e-14, maxdim=512)
        ev, _ = swept(cc, "RTM")
        @test ev ≈ exact atol=1e-8
        # really a two-site correlator, not <Z>
        @test abs(exact - contract_cols(build_cols_rect(b, 6, 10; fold_op=fz); cutoff=1e-14, maxdim=512)) > 1e-3
    end

    @test_throws ArgumentError build_cols_rect(b, 8, 12; fold_op=fz, op_site=1)
    @test_throws ArgumentError build_cols_rect(b, 8, 12; fold_op=fz, fold_op2=fz, op_site=11)
end
