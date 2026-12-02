module ITransverse

using JLD2
using LinearAlgebra
using NDTensors
using ITensors
using ITensorMPS
using ProgressMeter
using Observers
using ITensors.Adapt
using Statistics: mean, std
using KrylovKit: eigsolve

using ITensors: OneITensor

using ITensors: @Algorithm_str, Algorithm

using ITensors.Adapt: adapt

using ITensorMPS: setleftlim!, setrightlim!, set_ortho_lims!

using NDTensors:
    replace_nothing,
    truncate!!

# Collection of utilities 
include("ITenUtils/ITenUtils.jl")

# The boundary-vector type the sweeps, entropies and contraction routines accept alongside a
# plain `MPS` (see `TMPSorMPS`); defined in ITenUtils, which already uses it.
export TransverseMPS, TMPSorMPS, sided, unsided, side, apply_column, tapply_column, flipside

#export mergedicts!, mergedicts, dictfromlist

export halfsite

export pMPS,
    overlap_noconj,
    check_symmetry_itensor_mpo,
    check_symmetry_swap,
    normbyfactor,
    ttruncate!,
    tapply, tapplys, applyn, applys, applyns,
    match_siteinds, match_siteinds!,
    replace_linkinds!,
    phys_ind,
    gaugefix_left,
    fidelity, logfidelity, gen_fidelity,
    normalize_for_overlap!,
    allsiteinds,
    tcontract,
    arrow_match,
    transpose_arrows,
    #no_qns_supported,
    #spectrum_vector,
    #transpose_matrix,
    #blockwise_sqrt,
    #blockwise_matfun,
    #blockwise_invsqrt,
    #arrows_clash,
    #stored_ind,
    #dominant_eigenvectors

export 
    #randsymITensor,
    isid, isdiag,
    #pinvten,
    #randITensor_decayspec

export symmetrize,
    check_id_matrix,
    isapproxdiag,
    #randmat_decayspec,
    #matrix_svd,
    #truncated_svd,
    vectorized_identity,
    #itensor_to_vector,
    #to_itensor,
    vectorized_op,
    trace_mpo, 
    trace_mpo_squared
    #max_diff

export symm_svd, symm_oeig, mytrunc_eig, ceigen, svd_cutoff

export beta_lims

include("BenchData/BenchData.jl")
using .BenchData


include("chain_models/model_params.jl")
export ModelParams, IsingParams, PottsParams, XXZParams, NoParams
export ExpHRecipe, Murg, SymSVD, Floquet
export expH

include("chain_models/helpers.jl")
include("chain_models/id_mpo.jl")
include("chain_models/ising_parallel.jl")
include("chain_models/potts.jl")
include("chain_models/xxzmodel.jl")
include("chain_models/random_mpo.jl")
include("chain_models/floq_ising.jl")
include("chain_models/trotter_schemes.jl")

export up_state, down_state, plus_state
export vX, vZ, vI


# from ising.jl
export H_ising

#from potts.jl
export H_potts_manual,
    H_potts

export build_H, build_Ut

#include("truncation_sweeps/trunc_params.jl")
include("truncation_sweeps/sweeps.jl")
include("truncation_sweeps/sweeps_sym.jl")
include("truncation_sweeps/gen_orthogonalize.jl")
include("truncation_sweeps/gen_orthogonalize_qr.jl")
include("truncation_sweeps/gen_form_checks.jl")
include("truncation_sweeps/trunclr_apply.jl")
include("truncation_sweeps/rtm_svd.jl")
include("truncation_sweeps/rtm_r_contract.jl")
include("truncation_sweeps/rtm_lr_contract.jl")
include("truncation_sweeps/rtm_eig.jl")
include("truncation_sweeps/rtm_eigs.jl")

export truncparams 

#export truncate_sweep, truncate_sweep_rtm
#export truncate_lsweep_sym, truncate_rsweep_sym, truncate_sweep_sym

export tlapply, trapply, tlrapply
export TruncLR

#export svd_ERL, eig_rtm # likely don't need to export these

export gen_canonical, gen_orthogonalize!, gen_orthogonalize, complex_orthogonal_qr

include("entropies/build_entropies.jl")

include("entropies/rdm_svd_entropies.jl")
include("entropies/gen_sym_entropies.jl")
include("entropies/diagonalize_sym_rtm.jl")
include("entropies/compute_rho2.jl")
include("entropies/diagonalize_rtm_lr.jl")

include("entropies/mutual_infos.jl")
include("entropies/fwback_ents.jl")

export vn_entanglement_entropy, 
    renyi_entropies,
    gensym_renyi_entropies,
    diagonalize_rdm,
    generalized_vn_entropy_symmetric,
    generalized_svd_vn_entropy,
    diagonalize_rtm_symmetric,
    gen_renyi2,
    diagonalize_rtm_lr,
    gen_renyi_entropies


# from compute_rho2.jl
export rho2, rtm2_contracted

include("tmpo/construct-tMPO-tMPS.jl")
export construct_tMPS_tMPO

include("tmpo/boundary_states.jl")
# Probably can stay internals 
export boundary_tensor,
     close_boundary
     fold_boundary,
     to_boundary
#     check_boundary,
#     boundary_phys_ind,
#     boundary_bond_ind,
#     boundary_linkdim,
#     is_product_boundary,
#     n_boundary_sites,
#     attach_boundary_bottom!,
#     attach_boundary_top!


include("tmpo/tmpo_params.jl")
export tMPOParams, ising_tp

include("tmpo/fw_tmpo_blocks.jl")
include("tmpo/fold_tmpo_blocks.jl")

export FoldtMPOBlocks, FwtMPOBlocks

include("tmpo/build_Ut.jl")
include("tmpo/build_ww.jl")
include("tmpo/qn_fold.jl")

include("tmpo/build_fw_tmpo.jl")
export fw_tMPO, fw_tMPS

include("tmpo/build_fwback_tmpo.jl")
export fwback_tMPO, fwback_tMPS


include("tmpo/build_fold_tmpo.jl")
include("tmpo/build_fold_tmpo_in.jl")

export 
    folded_tMPO,
    folded_time_sites,
    folded_tMPO_op,
    folded_tMPS,
    folded_left_tMPS,
    folded_right_tMPS,
    folded_tMPO_in,
    fw_tMPO_in,
    tMPO_in

include("folding/foldings.jl")
include("folding/vectorize_mpo.jl")



include("checkpoints/checkpoints.jl")
export DoCheckpoint, write_cp

include("power_method/pm_params.jl")
include("power_method/pm.jl")
include("power_method/symm_pm.jl")
export PMParams, powermethod_op, powermethod_sym

include("contractions/contract_finite.jl")

include("contractions/expvals_lr.jl")
export expval_LR, expval_LR_ops, compute_expvals

include("lightcone/cone_tmpo.jl")
include("lightcone/cone_params.jl")
include("lightcone/init_cone.jl")
include("lightcone/run_cone.jl")

export ConeParams, folded_tMPO_ext, init_cone, run_cone, resume_cone

# ── sweeps: column/environment RTM sweeps on a (light-cone) transverse network ──
# ITensors backend. DevTransverse's plain-array backend (OptColumns, AllocEfficientTN)
# builds on these types and adds methods to the generic functions.
include("sweeps/lrprogressbar.jl")
export BarStyle, KnightRider, Heatmap,
       LRProgressBar, update_pbar!, set_info!, svset!, close!

include("sweeps/columns.jl")
export Columns, get_plateau, contract_cols, contract_cols_ratio

include("sweeps/environments.jl")
export AbstractEnvironments, LEnvironments, REnvironments,
       update_env!,
       overlap_at, overlap_mid, overlap_probe_sites,
       overlap_envs_3sites, overlap_envs, overlaps_envs,
       half_gen_renyi2, half_gen_svd_vn,
       check_envs_consistent

include("sweeps/initialize_envs.jl")
export initialize_envs

include("sweeps/sweep_params.jl")
export SweepParams, is_stuck, value_settled

include("sweeps/sweeps_envs.jl")
export sweep_rebuild_envs!, sweep_rebuild_envs_twocol!, sweep_profile_value, profile_probe_stats

include("sweeps/rebuild_envs.jl")
export rebuild_envs!

include("sweeps/rect_columns.jl")
export build_cols_rect

include("sweeps/cone/cone_columns.jl")
export build_cols_cone, cone_col_lengths, plateau_op_site, check_op_in_plateau

include("sweeps/cone/extend_cone_envs.jl")
export extend_cone!, extend_cols!, extend_envs!

include("sweeps/cone/shrink_cone.jl")
export shrink_cone!, safe_chop_counts, env_bonddim

include("tebd/tebd.jl")

export tebd
export observer

# Everything `TransverseMPS` *does* - applying a column from its own side, the pairing
# guards, and the tag-preserving returns - lives here, after the routines it wraps.
include("tmpo/transverse_mps_ops.jl")

# legacy functions 
include("legacy/old_legacy.jl")
include("legacy/symm_svd_legacy.jl")

function togpu end


end #module ITransverse
