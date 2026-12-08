# Several levels of theory: multi-head training

Worked example: [`examples/04-multi-head`](../examples/04-multi-head).

Datasets whose labels come from different methods (PBE, a hybrid, coupled
cluster) cannot share one energy head. DeePMD-kit's multi-task training gives
them one shared descriptor and a head each, and `dp_lr` works inside it
unchanged. `model_dict` switches it on.

## What is shared and what is not

- **Shared:** `type_map`, `descriptor` and `fitting_net`, written once in
  `shared_dict` and referenced by name. The branches then hold the same
  weights.
- **Per branch:** `long_range.charge_net`. Branches are tied through the
  backbone only.
- **One theory, two boundaries:** use
  [`same_as`](same-as.md#one-theory-two-boundaries-same_as), which ties
  everything.
- **Two theories, one electrostatics:** use
  [`charge_same_as`](#one-charge-head-under-two-theories-charge_same_as).

DPA4C and DPA4 share at `shared_level: 0` only. Write the descriptor once in
`shared_dict`: DPA4C refuses copies that differ in any structural setting.

## Set `gradient_max_norm`

**Not optional with DPA4C branches of different kinds.** DPA4C divides each
descriptor coordinate by its spread on the branch's own data. A dense,
isotropic branch such as bulk water has coordinates with almost no spread, so
its gradient on the shared backbone is orders of magnitude larger and
overwrites what the others learn. [Example 04](../examples/04-multi-head),
gradient norm at initialization and `rmse_f` after 600 steps:

| branch | gradient norm | unclipped | `gradient_max_norm: 5` |
|---|---:|---:|---:|
| bulk water | 5.0e+09 | 0.403 | 0.221 |
| molecules | 1.9e+06 | 1.43 | 1.24 |
| slab | 4.8e+05 | 15.0 | 1.00 |

The signs: one branch stuck far above the others although it trains well
alone, or results that depend on the order of the branches. DPA4 reads no
statistics of the data and is not affected.

## Rules that will bite you

- **One `type_map` for all heads.** With the converter's default, the whole
  periodic table, there is nothing to work out.
- **Branches inherit nothing from the top level.** Write every option in
  every branch.
- **`alpha` is the same in every branch.** `mesh_dimensions` follows each
  branch's cells.
- **`data_stat_nbatch` is a model key, per branch**, not a `training` key.
  Set it to 1 for large frames: the default 10 builds a dense neighbour
  matrix over ten frames at once.
- **`rcut` must suit the smallest cell of any branch.**
- **`start_pref_v: 0` for a branch without a cell.**
- **Charged systems** need `add_chg_spin_ebd: true` on the shared descriptor,
  a `charge_spin.npy` of shape `(nframes, 2)` holding
  `[charge, multiplicity]`, and `default_chg_spin: [0, 1]` for the neutral
  branches. Decide before the first long run: adding the flag later
  invalidates the checkpoints.

## Running and reading it

One head is drawn per step by `model_prob` (default: proportional to each
branch's system count). `lcurve.out` has columns per head
(`rmse_f_val_bulk`, ...).

```bash
dp --pt-expt train input.json
dp --pt-expt show  model.ckpt.pt model-branch     # list the heads
```

```python
from deepmd_lr.ase import LongRangeCalculator
atoms.calc = LongRangeCalculator("model.ckpt.pt", head="interface")
```

- `head` is required for a multi-head checkpoint; aliases are accepted.
- Any head runs any boundary ([non-periodic](non-periodic.md)). Do not mix
  heads in one simulation: each has its own energy zero.
- Not available in multi-task mode: `zero_stage`,
  `validating.full_validation`, `lora`, `change-bias`.
- Compare each branch with a single-task model on the same data. If one is
  clearly worse, raise its `model_prob` or train it apart.

## One charge head under two theories: `charge_same_as`

`charge_same_as: "<owner branch>"` on a base branch makes it use the owner's
charge head, and its multipole head if there is one. The branch keeps its own
`fitting_net` and energy zero. Each of these is checked:

- **One descriptor:** both branches point at the same `shared_dict` entry.
- **Identical `charge_net` blocks and the same `alpha`.**
- **Identical `multipole_net` blocks, or none** ([multipoles](multipoles.md)).
- **The owner is a base branch:** not a `same_as` link, not borrowing itself.

The `same_as` links of either branch follow. With `ttt` and `ttf` naming bulk
and slab:

```json
"ttt_dft":  {"type": "dp_lr", "descriptor": "backbone", "fitting_net": {...},
             "long_range": {"charge_net": {...}, "reciprocal": {...3D...}}},
"ttf_dft":  {"same_as": "ttt_dft",
             "long_range": {"reciprocal": {...slab...}}},
"ttt_mace": {"type": "dp_lr", "descriptor": "backbone", "fitting_net": {...},
             "charge_same_as": "ttt_dft",
             "long_range": {"charge_net": {...identical...},
                            "reciprocal": {...3D...}}},
"ttf_mace": {"same_as": "ttt_mace",
             "long_range": {"reciprocal": {...slab...}}}
```
