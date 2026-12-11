# DeepMD-LR: A long-range electrostatics plugin for DPA4C

A charge head on the shared DPA4C descriptor and a reciprocal-space Ewald/PME
term from `nvalchemi-toolkit-ops`, trained jointly with the short-range model.
It registers through DeePMD-kit's `deepmd.pt_expt` entry point and works with
stock `deepmd-kit==3.2.1`.

On the periodic water benchmark the joint model improves the force RMSE
**4.9×** over the local baseline ([training](https://github.com/AM3GroupHub/deepmd-lr/blob/main/docs/training.md)). The
compressed backbone gives **13.7× faster MD**
([cost](https://github.com/AM3GroupHub/deepmd-lr/blob/main/docs/cost.md#with-the-compressed-backbone)).

## Install

Install the PyTorch build for your CUDA first ([installation](https://github.com/AM3GroupHub/deepmd-lr/blob/main/docs/install.md)),
then:

```bash
pip install deepmd-lr
```

This brings DeePMD-kit 3.2.1 with its PyTorch backend, `nvalchemi-toolkit-ops`
and ASE. The [compressed backbone](https://github.com/AM3GroupHub/deepmd-lr#compressed-backbone) needs a CUDA source
build of DeePMD-kit. From a clone: `pip install -e .`.

## Train

The plugin adds `type: "dp_lr"` and a `long_range` block to the model:

```json
{
  "model": {
    "type": "dp_lr",
    "type_map": ["O", "H"],
    "descriptor": { "type": "dpa4c", "rcut": 6.0 },
    "fitting_net": { "neuron": [192, 192, 192] },
    "long_range": {
      "charge_net": { "neuron": [64, 64] },
      "reciprocal": { "alpha": 0.4, "mesh_dimensions": [16, 16, 16] }
    }
  }
}
```

```bash
dp --pt-expt train input.json
```

- [Example 01](https://github.com/AM3GroupHub/deepmd-lr/tree/main/examples/01-bulk) has the data preparation and a complete
  `input.json`.
- Choose [alpha and the mesh](https://github.com/AM3GroupHub/deepmd-lr/blob/main/docs/alpha-and-mesh.md) together.
- Train the same input without `long_range` as the baseline.
- The converter writes the full periodic table as `type_map`; the model's
  must then be the full table too ([dataset layout](https://github.com/AM3GroupHub/deepmd-lr/blob/main/docs/dataset-layout.md)).
- DPA4 works as the backbone as well: `"descriptor": {"type": "dpa4"}`
  ([what works there](https://github.com/AM3GroupHub/deepmd-lr/blob/main/docs/dpa4.md)).

## Examples

| | case | teaches |
|---|---|---|
| [01](https://github.com/AM3GroupHub/deepmd-lr/tree/main/examples/01-bulk) | bulk water, 3D-periodic | xyz → dataset → `input.json` → train |
| [02](https://github.com/AM3GroupHub/deepmd-lr/tree/main/examples/02-molecules) | molecules, no cell | `nopbc`, `charge_spin.npy`, the isolated sum |
| [03](https://github.com/AM3GroupHub/deepmd-lr/tree/main/examples/03-slab) | Li/LiFSI interface, 2D-periodic | vacuum padding, `slab_correction` + `pbc` |
| [04](https://github.com/AM3GroupHub/deepmd-lr/tree/main/examples/04-multi-head) | all three at once | `shared_dict`/`model_dict` and gradient clipping |
| [05](https://github.com/AM3GroupHub/deepmd-lr/tree/main/examples/05-pseudo-head) | bulk + slab, one weight set | `same_as`; the long-range type set at load |
| [06](https://github.com/AM3GroupHub/deepmd-lr/tree/main/examples/06-md_nvalchemi) | MD on the GPU engine | NVE, NVT, NPT, NPH; a field run; your own thermostat |
| [07](https://github.com/AM3GroupHub/deepmd-lr/tree/main/examples/07-ase-calculator) | the ASE calculator | single points, charges, Born tensors, ASE's optimizers and MD |
| [08](https://github.com/AM3GroupHub/deepmd-lr/tree/main/examples/08-nemd) | thermal conductance by NEMD | a region thermostat, fixed layers, a slab on the GPU path |
| [09](https://github.com/AM3GroupHub/deepmd-lr/tree/main/examples/09-fire-swap) | B-site order in PMN by FIRE-Swap | relaxed-swap Metropolis on one evaluator |
| [10](https://github.com/AM3GroupHub/deepmd-lr/tree/main/examples/10-short-contacts) | short contacts | `bridging_method`, the charge shield, a scan of every pair |
| [11](https://github.com/AM3GroupHub/deepmd-lr/tree/main/examples/11-sr-lr-ft) | staged training | SR → LR → FT with `train_charge_head_only` |
| [12](https://github.com/AM3GroupHub/deepmd-lr/tree/main/examples/12-hessian) | distilling a teacher's Hessians | a `same_as` branch with `hessian_rows` |

## Run MD

`dp freeze`, `DeepPot`, `dp test` and LAMMPS do not see the cell, so they are
refused for a long-range model ([why](https://github.com/AM3GroupHub/deepmd-lr/blob/main/docs/md.md)). On the GPU engine one
evaluator serves relaxation and MD:

```python
from ase import units
from ase.md.velocitydistribution import Stationary, thermalize_momenta
from deepmd_lr.nvalchemi import FIRE2, Langevin, build_evaluator, read_structure

atoms = read_structure("start.xyz")
ev = build_evaluator("run_joint/model.ckpt.pt", atoms)  # one GPU by default
FIRE2(ev, atoms).run(fmax=0.05)
thermalize_momenta(atoms, temperature_K=300)
Stationary(atoms)
Langevin(ev, atoms, 0.5 * units.fs, temperature_K=300, friction=0.01 / units.fs,
         logfile="md.log", loginterval=100).run(10000)
```

- Ensembles, cell relaxation, several GPUs and checkpoints:
  [partitioned MD](https://github.com/AM3GroupHub/deepmd-lr/blob/main/docs/partitioned-md.md).
- ASE's integrators and optimizers: attach `LongRangeCalculator`
  ([ASE workflow](https://github.com/AM3GroupHub/deepmd-lr/blob/main/docs/md.md)).
- An external electric field: [Born charges](https://github.com/AM3GroupHub/deepmd-lr/blob/main/docs/born-charges.md).

### Compressed backbone

```python
ev = build_evaluator("model.ckpt.pt", atoms, compress=True)
```

DeePMD-kit's DPA4C compression, radial tables and a fused CUDA kernel, for
inference. `LongRangeCalculator` accepts `compress=True` too. See the
[requirements and the build](https://github.com/AM3GroupHub/deepmd-lr/blob/main/docs/compression.md).

## Tools

The `deepmd-lr` command (`deepmd-lr --help`):

- `deepmd-lr xyz-to-deepmd` converts any trajectory ASE reads into a DeePMD
  dataset.
- `deepmd-lr graft-short-range` turns a short-range checkpoint into the
  initial state of a joint model ([training](https://github.com/AM3GroupHub/deepmd-lr/blob/main/docs/training.md)).
- `deepmd-lr calibrate-born` fits the scale and sign of the Born tensors to
  DFPT labels
  ([calibration](https://github.com/AM3GroupHub/deepmd-lr/blob/main/docs/born-charges.md#calibrating-the-scale-and-sign-against-dfpt-labels)).

## Documentation

| | |
|---|---|
| [install](https://github.com/AM3GroupHub/deepmd-lr/blob/main/docs/install.md) | dependencies and an import check |
| [alpha-and-mesh](https://github.com/AM3GroupHub/deepmd-lr/blob/main/docs/alpha-and-mesh.md) | does the term apply to your data; `alpha` and the mesh; `pme` or `ewald` |
| [dataset-layout](https://github.com/AM3GroupHub/deepmd-lr/blob/main/docs/dataset-layout.md) | systems, `type_map.raw`, HDF5 |
| [training](https://github.com/AM3GroupHub/deepmd-lr/blob/main/docs/training.md) | schedules, EMA, the `ener_lr` loss, what to watch, troubleshooting |
| [dpa4](https://github.com/AM3GroupHub/deepmd-lr/blob/main/docs/dpa4.md) | DPA4 as the backbone |
| [multi-head](https://github.com/AM3GroupHub/deepmd-lr/blob/main/docs/multi-head.md) | several levels of theory; `charge_same_as` |
| [same-as](https://github.com/AM3GroupHub/deepmd-lr/blob/main/docs/same-as.md) | one theory, bulk and slab; the long-range type at load |
| [non-periodic](https://github.com/AM3GroupHub/deepmd-lr/blob/main/docs/non-periodic.md) | molecules and clusters |
| [multipoles](https://github.com/AM3GroupHub/deepmd-lr/blob/main/docs/multipoles.md) | atomic dipoles and quadrupoles |
| [short-contacts](https://github.com/AM3GroupHub/deepmd-lr/blob/main/docs/short-contacts.md) | short contacts: `bridging_method` and the charge shield |
| [hessian](https://github.com/AM3GroupHub/deepmd-lr/blob/main/docs/hessian.md) | Hessians, and training on a teacher's |
| [md](https://github.com/AM3GroupHub/deepmd-lr/blob/main/docs/md.md) | the ASE workflow, energy conservation, the charge filter |
| [partitioned-md](https://github.com/AM3GroupHub/deepmd-lr/blob/main/docs/partitioned-md.md) | GPU MD: the classes, cell relaxation, several GPUs |
| [born-charges](https://github.com/AM3GroupHub/deepmd-lr/blob/main/docs/born-charges.md) | Born effective charges and MD in a field |
| [compression](https://github.com/AM3GroupHub/deepmd-lr/blob/main/docs/compression.md) | the compressed backbone and its CUDA build |
| [cost](https://github.com/AM3GroupHub/deepmd-lr/blob/main/docs/cost.md) | step time and memory |
| [neighbour-lists](https://github.com/AM3GroupHub/deepmd-lr/blob/main/docs/neighbour-lists.md) | which neighbour list runs |
| [tests](https://github.com/AM3GroupHub/deepmd-lr/blob/main/docs/tests.md) | running the tests; what they cover |

## License

MIT, see [LICENSE](https://github.com/AM3GroupHub/deepmd-lr/blob/main/LICENSE). DeePMD-kit (LGPL-3.0-or-later) and nvalchemiops
(Apache-2.0) are dependencies the plugin imports, not code it includes.
