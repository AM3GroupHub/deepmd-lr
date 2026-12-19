# Running MD

> **`dp freeze` is refused for a model with a `long_range` block**, and so are
> `DeepPot`, `deepmd.calculator.DP`, `dp test` and `enable_compile`: those
> routes pass edge vectors and no cell, so they cannot evaluate the reciprocal
> term. A short-range model still freezes.

Use the ASE calculator, which has the cell:

```python
from ase import units
from ase.io import read
from ase.md.verlet import VelocityVerlet
from deepmd_lr.ase import LongRangeCalculator

atoms = read("start.xyz")                 # cell and pbc come from the file
atoms.calc = LongRangeCalculator("run_joint/model.ckpt.pt")
VelocityVerlet(atoms, timestep=0.5 * units.fs).run(10000)
```

## Check energy conservation before trusting a trajectory

Run NVE at two timesteps: the drift must vanish as the timestep shrinks. On
water (192 atoms, 340 K) it is −0.40 meV/atom/ps at 0.5 fs and −0.005 at
0.25 fs.

## On the GPU

ASE moves positions and forces between host and GPU every step. The classes in
`deepmd_lr.nvalchemi` keep them on the GPU: see
[partitioned MD](partitioned-md.md#the-md-classes) and
[example 06](../examples/06-md_nvalchemi).
[Example 07](../examples/07-ase-calculator) covers the ASE calculator.

## Switching small charges off: `charge_filter`

A charge head can leave a small charge on every atom of a bulk material. In a
slab these add up to a potential drop that grows with thickness and breaks MD.
The [`ener_lr` loss](training.md#keeping-the-raw-charges-neutral-the-ener_lr-loss)
removes the cause in training; the filter removes what is left. It switches
charges off smoothly below `c_t − delta`, keeps them above `c_t + delta`, and
restores the total charge.

Train with it, so the model learns with the charges it will run with:

```jsonc
"long_range": {
  "charge_net": {...},
  "reciprocal": {...},
  "charge_filter": [3.5e-3, 1.5e-3]     // [c_t, delta] in e
}
```

It is saved with the model and used by `LongRangeCalculator` and
`build_evaluator`; `charge_filter=False` switches it off. It can also be
applied at run time to a model trained without it:

```python
ev = build_evaluator("model.ckpt.pt", atoms, charge_filter=(3.5e-3, 1.5e-3))
```

- **Applied only at run time it changes what the model learned.** It
  stabilises long cells, but interface forces and properties move (20 % in an
  interfacial conductance); train with it for results you publish.
- **Choose `c_t` from the bulk charges at the run temperature**, so that
  `c_t − delta` sits at the top of their range. Too low and thermal
  fluctuations switch bulk atoms on; too high and the interfacial charge goes
  too.
- **Born charges and fields work with it.** Each atom's charge derivative
  is scaled by the filter's slope, with the restored total held fixed as the
  projection's is: an atom switched off moves no charge of its own.

## Traps

- **A freshly packed box collapses.** The model has no repulsive wall below
  its training contacts. Pre-relax with a classical force field
  ([below](#relaxing-a-packed-box-first)); [bridging](short-contacts.md)
  guards single contacts only. Relaxations stop with a `RelaxationError` when they
  diverge.
- **Check conservation with NVE first.** Langevin conserves nothing, and
  neither does a run under a field.
- **`friction` is per ASE time unit** (10.18 fs): `friction=0.01 / units.fs`
  relaxes in 100 fs ([units](partitioned-md.md#the-md-classes)).
- **Custom integrators must follow the kernel conventions**
  ([your own loop](partitioned-md.md#your-own-loop),
  [conserved quantities](partitioned-md.md#what-is-conserved)).
- **NPT needs the virial**, and is refused under a field. Relax a liquid's
  cell isotropically ([relaxing the cell](partitioned-md.md#relaxing-the-cell)).
- **An MD object built before an NPT stage refuses to step afterwards**
  ([sharing one evaluator](partitioned-md.md#sharing-one-evaluator)).
- **Unwrapped positions are fine**: integrators never wrap, and trajectories
  are written unwrapped.

## Relaxing a packed box first

A packed box starts with clashes that the model cannot push apart. Separate
the molecules with rigid TIP3P, then refine with the model:

```python
import numpy as np
from ase import Atoms
from ase.calculators.tip3p import TIP3P, angleHOH, rOH
from ase.constraints import FixBondLengths
from ase.geometry import get_distances
from ase.optimize import FIRE as AseFIRE
from deepmd_lr.nvalchemi import FIRE2, build_evaluator


def tip3p_prerelax(atoms, fmax=0.05, steps=5000):
    """Push a packed water box apart with rigid TIP3P. Positions only; the
    cell and the atom order are kept."""
    sym = np.array(atoms.get_chemical_symbols())
    O, H = np.flatnonzero(sym == "O"), np.flatnonzero(sym == "H")
    owner = get_distances(atoms.positions[H], atoms.positions[O],
                          cell=atoms.cell, pbc=True)[1].argmin(axis=1)
    if not (np.bincount(owner, minlength=len(O)) == 2).all():
        raise ValueError("every O must own exactly two H")
    order, pos = [], []
    for k, o in enumerate(O):          # TIP3P wants O,H,H triplets, each H
        hs = H[owner == k]             # in the minimum image of its own O
        oh = get_distances(atoms.positions[o], atoms.positions[hs],
                           cell=atoms.cell, pbc=True)[0][0]
        order += [o, *hs]
        pos += [atoms.positions[o], *(atoms.positions[o] + oh)]
    w = Atoms("OH2" * len(O), positions=pos, cell=atoms.cell, pbc=True)
    hh = 2 * rOH * np.sin(np.radians(angleHOH) / 2)
    pairs = [p for i in range(0, len(w), 3)
             for p in ((i, i + 1), (i, i + 2), (i + 1, i + 2))]
    w.set_constraint(FixBondLengths(pairs, bondlengths=[rOH, rOH, hh] * len(O)))
    w.calc = TIP3P(rc=min(atoms.cell.lengths()) / 2 - 0.1)
    AseFIRE(w, logfile=None).run(fmax=fmax, steps=steps)
    out = atoms.copy()
    out.positions[order] = w.positions
    return out


atoms = tip3p_prerelax(atoms)
ev = build_evaluator("model.ckpt.pt", atoms)
FIRE2(ev, atoms).run(fmax=0.05)            # the model's own minimum, on the GPU
```
