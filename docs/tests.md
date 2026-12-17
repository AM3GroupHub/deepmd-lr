# Tests

Run from the repository root in the [prepared environment](install.md):

```bash
pytest tests/ -q
DP_CUDA_INFER=1 DEEPMD_LR_REQUIRE_COMPRESS=1 pytest tests/ -q
```

Most modules need CUDA. The second command needs the
[compiled compression operator](compression.md#building-the-cuda-operators)
and turns skips for a missing GPU or operator into failures.

## Checks with a trained checkpoint

Opt-in, with a trained water checkpoint; `DEEPMD_LR_WATER_COMPRESS=1`
compresses it first.

```bash
DEEPMD_LR_WATER_MODEL=model.ckpt.pt pytest tests/test_nvalchemi.py -k long_water -s
DEEPMD_LR_WATER_MODEL=model.ckpt.pt pytest tests/test_md.py -k water_relaxes
```

The first runs 25 ps without wrapping and checks the forces every 500 steps
(about 10 minutes). The second relaxes a box stretched by 4 % in each cell
mode (about 20 seconds).

## Coverage

Each name is `tests/test_<name>.py`.

**Model and physics**

| tests | checks |
|---|---|
| `lr_term`, `pme_physics` | Ewald reference, PME, Madelung constant, slab correction, gradients |
| `isolated_term` | periodic limit, invariances, differentiability, frames without a cell |
| `joint_model` | forces and virial against finite differences, shared backbone, training, serialization |
| `charge_head`, `charge_filter` | total-charge projection, masking, symmetries; the filter's zeros and gradients |
| `born`, `eps_inf` | tensor derivatives, sum rules, field forces, screening |
| `neutrality_loss`, `born_loss` | the `ener_lr` terms: values, schedules, gradients, `dp train` |
| `hessian` | Hessians against finite differences, the long-range chain rule, the row loss, the step pass by pass (joint gradient, each pass freed, flat peak), `dp train` with a pseudo-head |
| `bridging`, `bridging_gpu` | DeePMD-kit's bridging in a `dp_lr` model, the charge shield, forces and Born tensors, every evaluation route, `.pt2` exports |
| `dpa4c_blocks` | a DPA4C of several blocks: reach, forces, Hessian, partitions, the compression refusal |
| `multipole_term`, `multipole_model`, `moment_table` | multipole energies against references, covariance, forces, Born tensors, the compressed moments |
| `induced_dipole` | the field against the energy's slope, the induced energy, forces, virial and Born tensor by finite differences |
| `dpa4` | the model on DPA4: forces, training, bridging, partitions, Born tensor, refusals |
| `multi_task`, `same_as`, `charge_same_as` | branch expansion and parameter sharing |

**Inference and MD**

| tests | checks |
|---|---|
| `neighbors`, `nlist` | graphs against the dense builder: periodic images, small, triclinic and slab cells, overflow recovery |
| `nvalchemi` | partitions, halos, skin, cell deformation, agreement with a fresh evaluation |
| `sync` | host-transfer counts in the warm path |
| `thermo`, `md`, `optimize` | measurements, integrators and relaxations, conservation, checkpoints, constraints |
| `compress` | requirements, rollback, agreement with the uncompressed model, the merged backward |
| `shield_kernel` | the charge shield's fused envelope against the torch route; the routes that must not take it |
| `one_backward` | one backward against separate ones, in the model and the evaluator |
| `launch_order` | the order a partitioned step queues its work in; heads on owned atoms |
| `ase_calculator`, `read_structure` | model agreement, boundaries, export guards, structure reading |

**Configuration and tools**

| tests | checks |
|---|---|
| `ema_default`, `plugin_registration`, `import_order` | training defaults, entry point, schema, import order |
| `compat` | checkpoints written by DeePMD-kit 3.2.0 |
| `cli`, `xyz_to_deepmd`, `graft_short_range`, `calibrate_born` | the `deepmd-lr` command and its tools |
| `curriculum` | SR → LR → FT through `dp train` |
