# Non-periodic systems

Worked example: [`examples/02-molecules`](../examples/02-molecules).

The long-range sum follows the frame's boundary, whatever method the model was
trained with. One `dp_lr` model therefore trains on, and runs, bulk cells,
slabs and molecules:

| `pbc` | sum |
|---|---|
| `T T T` | the 3D Ewald/PME reciprocal sum minus the self term |
| two periodic, one open | the same plus the Yeh–Berkowitz slab correction |
| `F F F` | the isolated sum below |
| one periodic (a wire) | refused |

A frame has no cell with an empty `nopbc` file in its training system,
`box=None` in the model, or `pbc` all `False` in ASE and the GPU engine.
`method: "isolated"` is for a model that never sees a periodic frame: it
refuses every periodic setting and every periodic frame.

## The isolated sum

The periodic term is the smooth half of Coulomb, `erf(αr)/r`; the network
learns the rest, `erfc(αr)/r`. Without a cell the same half is summed
directly, at the same α:

```
Eᵢ = ½ Σ_{j≠i} qᵢqⱼ erf(α rᵢⱼ) / rᵢⱼ
```

It is the periodic term's limit in an infinite cell, which is what lets one
backbone serve both.

- No self term, no cutoff, and no neutralising background for a charged
  molecule.
- The virial is still computed in training and the ASE calculator; stress is
  not reported, since there is no volume.

## Two kernels

| kernel | memory | derivatives |
|---|---|---|
| dense | every pair at once, O(N²) | any order: force training, Hessians |
| chunked | blocks of 1024 atoms against all, O(1024 N) | first only |

`reciprocal.isolated_kernel` chooses, in training and the ASE calculator:

- `auto` (default): dense up to `max_isolated_atoms` atoms per call (default
  5000; all frames of a batch count), chunked beyond.
- `dense` refuses a larger call; `chunked` always takes the chunked kernel.

Force training needs the dense kernel: keep the batch within the cap, or
raise it if memory permits. On CUDA the chunked kernel is compiled once per
process and system size, a few seconds; 27,000 atoms in float32 then take
8 ms forward and 37 ms backward on a GB10.

## Running MD

Any `dp_lr` model, through the ASE calculator:

```python
from ase import units
from ase.md.verlet import VelocityVerlet
from deepmd_lr.ase import LongRangeCalculator

atoms.pbc = False
atoms.calc = LongRangeCalculator("model.ckpt.pt")
VelocityVerlet(atoms, 0.25 * units.fs).run(2000)
```

or on the GPU engine:

```python
from deepmd_lr.nvalchemi import Langevin, build_evaluator, read_structure

atoms = read_structure("droplet.xyz")    # pbc F F F: no cell needed
ev = build_evaluator("model.ckpt.pt", atoms)
Langevin(ev, atoms, 0.5 * units.fs, temperature_K=300,
         friction=0.01 / units.fs).run(10000)
```

- The engine runs a cluster on one device with the chunked kernel. The file's
  cell is never read.
- There is no virial: NVE, NVT and position relaxation run; NPT, NPH and cell
  relaxation are refused.
- `long_range={"isolated_dtype": "float64"}` asks for a float64 pair sum:
  0.8 s per step at 27,000 atoms on a GB10, against 45 ms in float32.

The electrostatics are exact for a molecule. Whether the short-range part of
a bulk-trained model transfers to one depends on the training data.
