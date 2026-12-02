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

# Shared helper for the regression tests below: build, sweep, optionally extend, return <..>.
function _cone_value(b, Nt, slope, midL; fold_op, fold_op2=nothing, extend_by=0,
                     truncp=(cutoff=1e-12, maxdim=64, direction=:right, alg="naiveRTM"))
    swp = SweepParams(max_sweeps=8, quiet=true)
    cc = build_cols_cone(b, Nt, slope, midL; fold_op, fold_op2)
    le, re = initialize_envs(cc; truncp...)
    rebuild_envs!(le, re, cc; truncp..., swp)
    for _ in 1:extend_by
        extend_cone!(b, cc, le, re; fold_op, fold_op2, cone_slope=slope, truncp...)
        rebuild_envs!(le, re, cc; truncp..., swp)
    end
    return first(overlap_envs(le, re))
end

@testset "pair operator survives extension" begin
    # extend_cone! used to rebuild the op_site+1 column with the identity, turning
    # <Z_i Z_{i+1}> into <Z_i>. Extended cone must equal the one built at full size.
    b  = FoldtMPOBlocks(ising_tp(integrable=false))
    fz = [1,0,0,-1]
    zz_ext = _cone_value(b, 8, 2, 3; fold_op=fz, fold_op2=fz, extend_by=1)
    zz_dir = _cone_value(b, 10, 2, 3; fold_op=fz, fold_op2=fz)
    z_dir  = _cone_value(b, 10, 2, 3; fold_op=fz)
    @test zz_ext ≈ zz_dir atol=1e-10
    @test abs(zz_ext - z_dir) > 1e-2
end

@testset "extension of a d=3 (Potts) cone" begin
    # the identity cap of the rebuilt plateau columns used to be hard-coded to d=2
    tp = tMPOParams(PottsParams(1.0, 0.5; coupling=:tau); dt=0.1, nbeta=0, scheme=Murg(),
                    init_state=ComplexF64[0,0,1])
    b  = FoldtMPOBlocks(tp)
    P3 = vec(ComplexF64[0 0 0; 0 0 0; 0 0 1])
    @test _cone_value(b, 6, 2, 3; fold_op=P3, extend_by=1) ≈ _cone_value(b, 8, 2, 3; fold_op=P3) atol=1e-10
end

@testset "cones reject imaginary time" begin
    b = FoldtMPOBlocks(tMPOParams(IsingParams(1.0, 0.4, 0.0); dt=0.1, scheme=Murg(), nbeta=2,
                                  init_state=[1,0]))
    @test_throws ArgumentError build_cols_cone(b, 12, 2, 3; fold_op=[1,0,0,-1])
end

@testset "densitymatrix rebuild is not naive" begin
    # rebuild_envs!(alg="densitymatrix") used to drop `alg` and run the naive apply
    b  = FoldtMPOBlocks(ising_tp(integrable=false))
    cc = build_cols_cone(b, 12, 1, 3; fold_op=[1,0,0,-1])
    ev(alg) = begin
        le, re = initialize_envs(cc; cutoff=1e-12, maxdim=64)
        rebuild_envs!(le, re, cc; cutoff=1e-12, maxdim=4, alg)   # slope 1: length-1 edge env
        first(overlap_envs(le, re))
    end
    @test abs(ev("densitymatrix") - ev("naive")) > 1e-5
end

@testset "cones reject a non-product initial state" begin
    mp = IsingParams(1.0, 0.7, 0.0)
    sp = addtags(sim(mp.phys_site), "Site"); il = Index(2, "il"); ir = Index(2, "ir")
    bl = ITransverse.boundary_tensor(random_itensor(ComplexF64, sp, il, ir); phys=sp, left=il, right=ir)
    b  = FoldtMPOBlocks(tMPOParams(mp; dt=0.1, scheme=Murg(), nbeta=0, init_state=bl))
    @test_throws ArgumentError build_cols_cone(b, 8, 2, 3; fold_op=[1,0,0,-1])
end
