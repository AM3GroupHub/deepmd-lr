# Short contacts: `zbl`

Worked example: [`examples/10-zbl`](../examples/10-zbl).

A fitted model has seen no pair closer than the shortest contact in its data,
and below it the energy can fall by hundreds of eV. The `zbl` block adds a
screened nuclear repulsion there and switches the network off:

```json
"model": {"type": "dp_lr", "zbl": {}}
```

A window is `[x_lo, x_hi]` in units of the pair's covalent-radius sum (ASE's
radii), with a C² step `s` that is 0 below `x_lo` and 1 above `x_hi`.

- **ZBL in.** The pair contributes `V_ZBL(r) (1 − s)`.
- **The network out.** Each atom has an envelope `w_i = Π_j s(r_ij)` over its
  neighbours. It multiplies the atom's fitted energy and weights its charge,
  `q_i = w_i (raw_i + shift)`.

With every neighbour beyond its window the envelope is exactly 1 and the model
is the one that was trained.

## The windows

| key | default | |
|---|---|---|
| `window` | `[0.6, 0.85]` | every pair's window; `null` for none |
| `pairs` | `{}` | a window for single pairs, e.g. `{"O-O": [1.5, 1.75]}` |

- **The default sits just below a bond** (0.58–0.82 Å for O–H).
- **Pairs that never bond in the data need their own window**, placed at or
  below their shortest contact. For liquid water:
  `"pairs": {"H-H": [1.45, 2.00], "O-O": [1.50, 1.75]}`.
- **Training checks the windows against its data** and refuses one that
  reaches into fitted geometries, naming the pair and a window that fits.
  Bonds shorter than 0.85 radius sums (triple bonds, some metal–oxygen bonds,
  amorphous networks) trigger it.
- `scan.py --data train.xyz` in the example prints every pair's shortest
  contact and runs the same check.

Each window must end inside `descriptor.rcut`.

## A trained model

The term holds no weights, so a trained model can be given one:

```python
from deepmd_lr.ase import load_model

model = load_model("model.ckpt.pt")
model.set_zbl({"pairs": {"H-H": [1.45, 2.00], "O-O": [1.50, 1.75]}})
model.check_zbl_against(sampled)       # training's check, on DeePMD-kit statistics samples
```

With every window below its pair's data nothing fitted changes (float32
noise). `set_zbl(None)` removes the term.

## DeePMD-kit's own routes: level 2, `dp freeze`, LAMMPS

The term stays outside the learned model, so every DeePMD-kit route works
unchanged: training, `DP_CUDA_INFER` 0 to 2, `dp freeze`, `dp compress`, and
LAMMPS with `pair_style deepmd` (Kokkos and several ranks included).

```bash
dp --pt-expt freeze -c model.ckpt.pt -o model.pt2
dp --pt-expt compress -i model.pt2 -o model_c.pt2
```

On a frame with a 132 eV/Å contact force the routes agree to better than
1e-4 eV/Å. This
applies to a short-range model; one with `long_range` does not export
([MD](md.md)).

## What it does not do

- **It guards a pair contact in normal surroundings.** A badly packed box
  still collapses; pre-relax it with a classical force field
  ([MD](md.md#relaxing-a-packed-box-first)).
- **The wall is not accurate.** Standard ZBL is 2–3 times stiffer than a
  reference model inside the window. It keeps a run alive through a collision.
- **A charged frame needs one open atom** to carry its charge; if every
  envelope closes, the energy is NaN and the run stops.

## Refused

| | why |
|---|---|
| the dense lower, `forward_lower` | the term lives on the graph lowers |
| DeePMD-kit's `enable_hessian()` | use `model.hessian()` or the `hessian_rows` loss ([Hessians](hessian.md)) |
| `use_srtab`, atom or pair exclusions, a descriptor other than DPA4C | not supported; DPA4 has [its own](dpa4.md#short-contacts) |
| `charge_same_as` branches with different `zbl` blocks | one charge head has one envelope |

An MD checkpoint records the block and restores only onto a model with the
same one.

## Cost

One pass over the edges finds the contacts; forces and virials come from that
list, which is empty in a healthy run. On a GPU it is one kernel with no host
read: about 1 ms per evaluation plus 1 ms per 100,000 atoms.
