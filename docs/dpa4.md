# DPA4 as the backbone

`dp_lr` also runs on DPA4, DeePMD-kit's message-passing descriptor. Only the
descriptor block changes:

```json
{
  "model": {
    "type": "dp_lr",
    "type_map": ["O", "H"],
    "descriptor": { "type": "dpa4", "rcut": 6.0, "n_blocks": 3 },
    "fitting_net": { "type": "dpa4_ener", "neuron": [0] },
    "long_range": {
      "charge_net": { "neuron": [64, 64] },
      "reciprocal": { "alpha": 0.4, "mesh_dimensions": [16, 16, 16] }
    }
  }
}
```

`fitting_net.type` may be `ener` or `dpa4_ener`. The charge head reads the
descriptor's invariant per-atom features, from the same backbone pass as the
energy head.

## What works

| | DPA4 |
|---|---|
| training, restart, the `ener_lr` loss, staged SR → LR → FT ([training](training.md#plan-b-sr--lr--ft-staged)) | yes |
| energy, force, virial, charges, the charge filter, `charge_spin` | yes |
| ASE calculator; MD and relaxation on one GPU | yes |
| `same_as` links; a shared backbone across heads ([multi-head](multi-head.md)) | yes |
| Born effective charges, an external field | yes, [in the pair form](#the-born-tensor) |
| short contacts | `bridging_method` with a charge shield, [below](#short-contacts); the `zbl` block is DPA4C only |
| several GPUs | `n_blocks: 1` only ([below](#several-gpus)) |
| compression | not available in DeePMD-kit |
| export of a long-range model | refused, as with DPA4C |

## Short contacts

DPA4 uses DeePMD-kit's own short-contact treatment:

```json
"bridging_method": "ZBL",
"bridging_r_inner": 0.5,
"bridging_r_outer": 0.8
```

- **The energy is DeePMD-kit's**: ZBL over every pair inside the cutoff, with
  the descriptor's distances frozen below `bridging_r_inner` (Å). It needs
  `fitting_net.type: dpa4_ener`.
- **The charges are shielded here.** An atom's charge is weighted by a C² step
  over its neighbours, 0 at `bridging_r_inner` and 1 at `bridging_r_outer`,
  inside the total-charge projection.
- `long_range.charge_shield: [r_lo, r_hi]` sets other radii, and works without
  `bridging_method` too.

Set `training.training_data.min_pair_dist` to `bridging_r_inner`, as DeePMD-kit
recommends.

## How far an atom sees

An atom's energy and charge reach `n_blocks` neighbour shells, and one more
with `use_env_seed` (the default): 24 Å at three blocks and a 6 Å cutoff.
`receptive_hops(model)` returns the number of shells. Bridging adds
`bridging_r_outer` to the reach.

## Several GPUs

Supported for **one interaction block**; deeper models are refused on several
devices and run on one. A partition's halo is as many cutoffs deep as the
descriptor reaches (12 Å for one block with the seed), so an owned atom sees
what it sees in the whole system, and every result equals the undivided
model's to rounding.

## The Born tensor

The tensor keeps the pair form it has on DPA4C,
`Z_i = q_i 1 + ½ Σ_j r_ji ⊗ (∂q/∂r_ji)`, from one backward pass of the charges
through the edge vectors. On DPA4 every charge within reach depends on
`r_ji`, and the pair's two atoms share that whole derivative. The tensors
still sum to the total charge exactly.

## Speed at inference

DPA4 has no compression. DeePMD-kit's Triton kernels are switched on by an
environment variable read when the model is built:

```bash
DP_TRITON_INFER=2 python run_md.py ...
```

On 1,536 water atoms (one block, 64 channels, `lmax` 3, GB10) a step takes
1.7 s without them and 0.6 s with them, with forces equal to 5e-6 eV/Å. The
first call compiles the kernels. `DP_AMP_INFER=1` is not recommended: it moves
the forces by 0.002 eV/Å for a smaller gain.

## Checks

`tests/test_dpa4.py` covers, with random weights in float64: forces and virial
against energy differences, training gradients, the evaluator and partitions
against the serial model, the Born tensor against finite differences, and the
bridged model against DeePMD-kit's own.
