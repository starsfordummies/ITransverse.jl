# Column / Environment Sweeps

RTM sweeps on a transverse network stored as columns: a left edge MPS, `N-2` tMPO
columns, a right edge MPS. Left and right environments are swept until the network value
settles. This is the ITensors backend. DevTransverse's plain-array backend (`OptColumns`,
AllocEfficientTN) builds its columns from a `Columns` and adds methods to the same generic
functions.

## Columns and environments

```@docs
Columns
LEnvironments
REnvironments
update_env!
overlap_at
overlap_envs
```

## Initialising and sweeping

```@docs
initialize_envs
SweepParams
sweep_rebuild_envs!
sweep_rebuild_envs_twocol!
rebuild_envs!
```

## Light-cone geometry

```@docs
build_cols_cone
cone_col_lengths
plateau_op_site
extend_cone!
shrink_cone!
safe_chop_counts
```


## Rectangular networks

A finite open chain: all columns full height. The sweeps work on it unchanged; the
light-cone extension and trimming above do not apply.

```@docs
build_cols_rect
```
