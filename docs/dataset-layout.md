# Dataset layout

`scripts/xyz_to_deepmd.py` writes this layout for the common cases.

One system is one composition in one fixed atom order. `type.raw` and
`type_map.raw` sit at the system root; each `set.*` is a batch of frames:

```
data/water/type.raw
data/water/type_map.raw
data/water/set.000/coord.npy
data/water/set.001/coord.npy
```

## The indices in `type.raw` are local to that system

`type.raw` indexes the system's own `type_map.raw`, and DeePMD-kit remaps to
the model's `type_map` at load. With model
`type_map = ["Cl", "H", "Na", "O"]`:

| system | `type_map.raw` | `type.raw` | remapped | elements |
|---|---|---|---|---|
| water | `["H", "O"]` | `[1, 0, 0]` | `[3, 1, 1]` | O H H |
| nacl | `["Cl", "Na"]` | `[0, 1, 0, 1]` | `[0, 2, 0, 2]` | Cl Na Cl Na |

- **Always write `type_map.raw`.** Without it the indices are taken as
  global, with no error: the water system above would load as H Cl Cl.
- An element missing from the model's `type_map` fails at load.
- **The converter writes the full periodic table**, so a type index is the
  atomic number and the dataset works with any model whose `type_map` is the
  full table too. `--type-map present` writes a per-dataset map instead.

## Several compositions in one training set

Each composition is its own system; `dpdata` groups the frames:

```python
import dpdata
ms = dpdata.MultiSystems()
for frame in whatever_you_have:      # any dpdata LabeledSystem
    ms.append(frame)
ms.to_deepmd_npy("data")             # or ms.to_deepmd_hdf5("data.hdf5")
```

Point `systems` at the parent: every directory holding a `type.raw` is taken.

```json
"training_data": { "systems": ["./data"], "batch_size": "auto:8" }
```

With systems of different sizes, `"batch_size": "auto:N"` targets about N
atoms per batch, and `auto_prob: "prob_uniform"` or `sys_probs` reweights the
draws.

## Composition that varies frame to frame

A fixed atom count with the element at each site changing per frame is one
system in `mixed_type` format: add `real_atom_types.npy`, `(nframes, natoms)`
local indices with `-1` for padding, to every set. `type_map.raw` and
`type.raw` are still required.

## Directories or HDF5

DeePMD-kit reads either. A system inside a file is addressed with `#`:

```json
"training_data": { "systems": ["./data.hdf5#/train"], "batch_size": 1 }
```

Choose HDF5 for the file count (inode quotas, one file to `rsync`), not the
size: on MD data gzip saves 7 % and reads 24 times slower. Training
throughput is comparable either way.
