# Does it apply to your data?

- **Any boundary works.** The frame's `pbc` picks the sum
  ([non-periodic](non-periodic.md)).
- **You need energies and forces, not charges.** The charge head is trained
  through the electrostatic energy.
- **Measure the headroom first.** The term recovers only the signal beyond
  the descriptor cutoff. Compare exact Ewald forces with Coulomb truncated at
  your cutoff: on the benchmark system 17.7 % of the force signal lies beyond
  6 Å. At about 1 %, expect little.

## Choosing `alpha` and the mesh

The term supplies the reciprocal half of the Ewald split, so `alpha` decides
who does what:

```
full Coulomb  =  erfc(alpha·r)/r     +     the reciprocal sum
                 the network's job         this term's job
```

- **`alpha` large enough** that `erfc(alpha·rcut)` is 1e-3 or less. A smaller
  `alpha` leaves the network a tail beyond its cutoff.
- **Mesh fine enough.** A spacing of `1/(2·alpha)` gives a relative error of
  about 1e-4 in the reciprocal energy; one step finer gives about 1e-6.

### Recommended pairings

| descriptor `rcut` | `alpha` | `erfc(alpha·rcut)` | mesh spacing | for a 20 Å cell |
|---:|---:|---:|---:|---:|
| 6 Å | 0.4 | 6.9e-04 | ≤ 1.25 Å | `[16, 16, 16]` |
| 5 Å | 0.5 | 4.1e-04 | ≤ 1.00 Å | `[20, 20, 20]` |
| 4 Å | 0.7 | 7.5e-05 | ≤ 0.75 Å | `[28, 28, 28]` |

- **`alpha` defines the model.** It must be the same in training and in MD.
- **Prefer `mesh_dimensions` to `mesh_spacing`.** A mesh derived from a
  spacing gains a point when a cell length crosses a multiple of it, and the
  energy jumps: harmless at a fixed cell, wrong under NPT and in the virial.
- **At inference the mesh follows the cell.** Each axis gets at least
  `ceil(2 alpha L)` points and never fewer than the model asks for. The GPU
  evaluator sets the mesh once, when built; the ASE calculator per frame.

## `pme` or `ewald`

| | `pme` (default) | `ewald` |
|---|---|---|
| how | charges onto a mesh, then an FFT | explicit sum over k-vectors |
| scaling | `O(N log N)` | `O(N · K)`, with `K` growing with the cell volume |
| error | mesh interpolation | none, to its `k_cutoff` |
| settings | `mesh_dimensions` / `mesh_spacing`, `spline_order` | `k_cutoff` (or `accuracy`) |

Train with `pme`: it is faster at every size, 40× at 2,048 atoms. Use `ewald`
to check a mesh:

```python
from deepmd_lr.lr import LongRangeEnergy
pme   = LongRangeEnergy(alpha=0.4, mesh_dimensions=[16, 16, 16])
ewald = LongRangeEnergy(alpha=0.4, method="ewald")
a, b = pme(coord, q, box).sum(), ewald(coord, q, box).sum()
print(abs(a - b) / abs(b))       # want <= 1e-4; if not, refine the mesh
```

Settings that belong to the other method are refused, not ignored.
