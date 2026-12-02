using ITensors
using ITensorMPS
using ITransverse
using Test

# The operator couples to its neighbours at every time step: if a neighbouring column is
# shorter, that coupling is dropped for the last steps, an O(slope*dt) error rather than
# an exponentially small light-cone tail. `build_cols_cone` must refuse such shapes.
# (Ising Murg g=-1.05 h=0.5, T=1: a 2-wide top with the operator on one end was off by
# ~1e-2 in <Z>; a 5-wide centred top by 2e-4.)

@testset "cone plateau around the operator" begin
    tp = ising_tp(integrable=true)
    b  = FoldtMPOBlocks(tp)
    Nt = 8
    fz = [1,0,0,-1]

    @testset "plateau is midL+2 wide" for midL in 0:4
        clens = cone_col_lengths(Nt, 2, midL)
        @test count(==(Nt), clens) == midL + 2
    end

    # one operator: needs midL >= 1
    @test_throws ArgumentError build_cols_cone(b, Nt, 2, 0; fold_op=fz)
    @test build_cols_cone(b, Nt, 2, 1; fold_op=fz) isa Columns
    # explicit op_site on the plateau edge
    @test_throws ArgumentError build_cols_cone(b, cone_col_lengths(Nt, 2, 3); fold_op=fz, op_site=4)
    # pair operator: both columns need an outer full-height neighbour -> midL >= 3
    @test_throws ArgumentError build_cols_cone(b, Nt, 2, 2; fold_op=fz, fold_op2=fz)
    @test build_cols_cone(b, Nt, 2, 3; fold_op=fz, fold_op2=fz) isa Columns
end
