# Tests

Run from the repository root in the [prepared environment](install.md):

```bash
pytest tests/ -q
DP_CUDA_INFER=1 DEEPMD_LR_REQUIRE_COMPRESS=1 pytest tests/ -q
```

Most test modules need CUDA. The second command requires the
[compiled compression operator](compression.md#building-the-cuda-operators)
and turns missing CUDA/operator skips into failures.

## Checks with a trained checkpoint

These workflows are opt-in. Supply a trained water checkpoint; add
`DEEPMD_LR_WATER_COMPRESS=1` to compress it first:

```bash
DEEPMD_LR_WATER_MODEL=model.ckpt.pt pytest tests/test_nvalchemi.py -k long_water -s
DEEPMD_LR_WATER_MODEL=model.ckpt.pt pytest tests/test_md.py -k water_relaxes
```

The first runs 25 ps without wrapping and checks forces every 500 steps
(about 10 minutes). The second relaxes a box stretched by 4% in each cell mode
(about 20 seconds). Timings depend on hardware.

## Physics and model coverage

| tests | checks |
|---|---|
| [lr_term](../tests/test_lr_term.py), [pme_physics](../tests/test_pme_physics.py) | Ewald reference, PME, NaCl Madelung constant, slab correction, gradients and double backward |
| [isolated_term](../tests/test_isolated_term.py) | periodic limit, invariances, differentiability and no-cell inference |
| [joint_model](../tests/test_joint_model.py) | finite-difference forces and virial, shared backbone, training and serialization |
| [charge_head](../tests/test_charge_head.py) | total-charge projection, masking and symmetries |
| [born](../tests/test_born.py), [eps_inf](../tests/test_eps_inf.py) | tensor derivatives, sum rules, field forces and screening on each path |
| [charge_filter](../tests/test_charge_filter.py) | exact zeros, total charge, C³ weights, force gradients and agreement across interfaces |
| [neutrality_loss](../tests/test_neutrality_loss.py) | `ener_lr` penalty, schedule, gradients, schema and serialization |
| [hessian](../tests/test_hessian.py) | Hessians against finite differences of the forces on DPA4C and DPA4, with the long-range term (Ewald, PME, clusters, charged frames), the charge filter and ZBL contacts; the long-range chain rule against autograd on the dense isolated sum and against finite differences on Ewald, PME and slabs, rows and weight gradients; training rows reaching the weights; refusals; the row loss, its label flag, every row giving the full error; `dp train` with a Hessian pseudo-head and a restart |
| [born_loss](../tests/test_born_loss.py) | the Born term of `ener_lr`: value and schedule, no contribution without the label, the label requirement, the factory switching the model's Born tensors on, a student's tensors brought to a teacher's by the term alone (DPA4C and DPA4), `dp train` with labelled and unlabelled systems, also charge-head-only |
| [zbl](../tests/test_zbl.py), [zbl_gpu](../tests/test_zbl_gpu.py) | a window per pair, the ZBL pair term and the envelope (exact ends, C²), offsets plus ZBL and no charge below a window, finite-difference forces, virial and Born tensors, the list of contacts against the arithmetic over every edge, refusals; the kernel against torch, agreement of compressed, partitioned, level-2 and canonical evaluation, compiled `.pt2` exports read back, download counts |
| [multipole_term](../tests/test_multipole_term.py) | periodic, slab and isolated multipole energies against independent references; charge-only limit, finite-difference derivatives, double backward, masking and coincident atoms |
| [multipole_model](../tests/test_multipole_model.py) | DPA4/DPA4C rotation covariance, forces, virial and Born tensors; partitions, ASE, short-contact envelopes, serialization and SR → LR → FT training |
| [moment_table](../tests/test_moment_table.py) | tabulated and Triton moments against the descriptor, including gradients and exclusions; cache invalidation and device-read avoidance; compressed/uncompressed agreement, serial and partitioned |
| [dpa4](../tests/test_dpa4.py) | the model on DPA4: building and serialization, the reach of the message passing, finite-difference forces and virial, a training step, the frame condition, the one-device evaluator, DeePMD-kit's ZBL bridging with the charge shield, partitions with a halo as deep as the reach, the Born tensor against finite differences over the edge vectors and across partitions, two theories on one backbone and one charge head (in memory and through `dp train`), and the refusals (one-hop partitions, compression) |
| [multi_task](../tests/test_multi_task.py), [same_as](../tests/test_same_as.py), [charge_same_as](../tests/test_charge_same_as.py) | branch expansion and parameter sharing, the multipole head included |

## Inference and MD coverage

| tests | checks |
|---|---|
| [neighbors](../tests/test_neighbors.py) | fallback cell-list graph against the dense builder |
| [nlist](../tests/test_nlist.py) | GPU graph, periodic images, small/triclinic/slab cells, cell changes, CSR, overflow recovery, gradients and deterministic Born reduction |
| [nvalchemi](../tests/test_nvalchemi.py) | partition ownership, halos, skin, cell deformation, memory probing, gathered quantities and agreement with fresh evaluation |
| [sync](../tests/test_sync.py) | host-transfer counts, no pageable uploads, `nonzero` or `bincount` in the warm path |
| [thermo](../tests/test_thermo.py) | measurements, Warp views, cell updates, evaluator sharing and fixed atoms |
| [md](../tests/test_md.py) | integrators and the three relaxations against kernel loops, conservation, cell conventions, the cell gradient, triclinic and rotated cells coming back in their own frame, stage sharing, checkpoints, observers and constraints |
| [compress](../tests/test_compress.py) | requirements, failed-compression rollback, kernel dispatch and agreement with uncompressed evaluation; one merged backward ending at the edge vectors against the two passes, at 1, 2 and 4 partitions, and the Born tensor's own backward beside it |
| [launch_order](../tests/test_launch_order.py) | the order a partitioned step queues its work in: every search before any forward, the gather device's rows of `dE/dq` before any backward; a partition sent its own rows of the coordinates, and the graph built from them; the node offsets as one array; a partition's heads given its owned nodes alone |
| [one_backward](../tests/test_one_backward.py) | the serial forward leaving the lower's backward to the long-range term (total charge, several frames, Born tensors, a short-contact term, a multipole head) with the outputs of the separate backwards; the same weight gradient in training; what does not defer; the evaluator merging with a short-contact term and at any inference level |
| [ase_calculator](../tests/test_ase_calculator.py) | model agreement, boundaries, export guards, NVE drift, mesh selection and head loading |
| [read_structure](../tests/test_read_structure.py) | periodicity, slab padding and centring, fixed atoms and unsupported structures |

## Configuration and tools

| tests | checks |
|---|---|
| [ema_default](../tests/test_ema_default.py) | EMA training defaults |
| [plugin_registration](../tests/test_plugin_registration.py), [import_order](../tests/test_import_order.py) | entry point, schema and independent module imports |
| [xyz_to_deepmd](../tests/test_xyz_to_deepmd.py) | dataset conversion, including Hessian labels from an extxyz per-atom array and their reordering by element |
| [graft_short_range](../tests/test_graft_short_range.py) | checkpoint grafting |
| [curriculum](../tests/test_curriculum.py) | SR → LR → FT through `dp train` on DPA4C, DPA4 and bridged DPA4: `train_charge_head_only` leaves only the charge head trainable, the LR stage moves no other weight, the FT stage moves all three parts |
| [calibrate_born](../tests/test_calibrate_born.py) | signed scale fitting and calibration CLI |
