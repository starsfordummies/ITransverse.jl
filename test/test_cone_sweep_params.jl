using ITensors
using ITensorMPS
using ITransverse
using Test

@testset "is_stuck looks at the tail only" begin
    # A non-decreasing streak early on (normal while chi is still growing during
    # the two-column sweeps) must not latch the result for the rest of the run.
    @test !is_stuck([1.0, 2.0, 3.0, 0.1, 0.01, 0.001]; patience=2)
    @test  is_stuck([1.0, 0.1, 0.01, 0.02, 0.03]; patience=2)
    @test  is_stuck([1.0, 1.0, 1.0, 1.0]; patience=2)      # flat is non-decreasing
    @test !is_stuck([1.0, 0.1, 0.01]; patience=3)          # history too short
    @test !is_stuck([3.0, 2.0, 1.0]; patience=0)           # disabled
end

@testset "operator column survives extension" begin
    Nt = 12
    tp = ising_tp(integrable=true)
    b  = FoldtMPOBlocks(tp)
    truncp = (cutoff=1e-12, maxdim=32, direction=:right, alg="naiveRTM")

    # `build_cols_cone` and `extend_cols!` must agree on where the operator sits,
    # otherwise the first extension overwrites the operator column with the
    # identity and silently moves the measurement one site over.
    for midL in (4, 5)   # even midL -> even Ncols, where the two rules used to differ
        clens = cone_col_lengths(Nt, 2, midL)
        cc = build_cols_cone(b, Nt, 2, midL; fold_op=[1,0,0,-1])

        op_site = plateau_op_site(cc)
        @test op_site == plateau_op_site(clens)

        # the operator column must be a bulk (:C) plateau column, strictly inside
        # the plateau -- that is what `extend_cols!` requires in order to rebuild
        # the plateau around it without overwriting it
        nlegs(x, pl) = count(!isempty, siteinds(x; plev=pl))
        bulk = [j for j in get_plateau(cc)
                if 1 < j < length(cc) && nlegs(cc[j], 0) == nlegs(cc[j], 1)]
        @test op_site in bulk

        le, re = initialize_envs(cc; truncp...)
        rebuild_envs!(le, re, cc; truncp..., swp=SweepParams(max_sweeps=4, quiet=true))
        ev_before, _ = overlap_envs(le, re)

        extend_cone!(b, cc, le, re; fold_op=[1,0,0,-1], truncp...)
        rebuild_envs!(le, re, cc; truncp..., swp=SweepParams(max_sweeps=4, quiet=true))
        ev_after, _ = overlap_envs(le, re)

        # extending the cone adds time steps, so the value moves, but the operator
        # must still be there: dropping it would send <Z> to the identity value 1
        @test abs(ev_after - 1) > 1e-3
        @test abs(ev_after - ev_before) < 0.2
    end
end

@testset "build_cols_cone rejects a one-column peak" begin
    tp = ising_tp(integrable=true)
    b  = FoldtMPOBlocks(tp)
    # grows on the left and shrinks on the right at column 3: not representable
    @test_throws ArgumentError build_cols_cone(b, [2, 4, 6, 4, 2]; fold_op=[1,0,0,-1])
end

@testset "extend_cols! rejects an op_site outside the plateau" begin
    tp = ising_tp(integrable=true)
    b  = FoldtMPOBlocks(tp)
    cc = build_cols_cone(b, 12, 2, 4; fold_op=[1,0,0,-1])
    # would rebuild the whole plateau with the identity and drop the operator
    @test_throws ArgumentError extend_cols!(b, cc, [1,0,0,-1], 1; op_site=2)
end

@testset "value_settled: flat or bounded-oscillating tail" begin
    @test  value_settled([0.5, 0.4, 0.3001, 0.3000, 0.3002]; patience=3, tol=1e-3)
    @test !value_settled([0.5, 0.4, 0.31, 0.30, 0.3002]; patience=3, tol=1e-3)
    @test  value_settled([0.3, 0.30004, 0.29996, 0.30003]; patience=4, tol=1e-4)   # small oscillation
    @test !value_settled([0.3, 0.3]; patience=3, tol=1e-3)                          # too short
    @test  SweepParams().target_dov == 5e-4 && SweepParams().dov_patience == 2   # on by default (1.12)
end
