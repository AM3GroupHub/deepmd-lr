# Running MD over partitions

`DistributedEvaluator` computes energies and forces; the MD classes integrate
on the GPU. Build the evaluator once with `build_evaluator` and share it
across stages. One entry in `devices` runs the whole system on that device;
several entries split it into one partition per entry.

## The MD classes

The classes follow ASE: evaluator and `ase.Atoms` first, parameters to
`__init__`, `run(steps)` advances.

```python
from ase import units
from ase.md.velocitydistribution import Stationary, thermalize_momenta
from deepmd_lr.nvalchemi import (
    FIRE2, MTKNPT, NoseHooverChainNVT, build_evaluator, read_structure,
)

atoms = read_structure("start.xyz")
ev = build_evaluator("model.ckpt.pt", atoms)        # devices=["cuda:0", "cuda:1"] to split
FIRE2(ev, atoms).run(fmax=0.05)
thermalize_momenta(atoms, temperature_K=300)
Stationary(atoms)
NoseHooverChainNVT(ev, atoms, 0.5 * units.fs, temperature_K=300,
                   tdamp=100 * units.fs, logfile="nvt.log",
                   loginterval=100).run(20_000)
ev.set_compute_virial(True)                         # only NPT needs the virial
MTKNPT(ev, atoms, 0.5 * units.fs, temperature_K=300,
       pressure_au=1e-4 * units.GPa, tdamp=100 * units.fs,
       pdamp=1000 * units.fs, cell="isotropic", logfile="npt.log",
       trajectory="npt.traj", traj_interval=500).run(20_000)
```

| class | ensemble | `Econs` column |
|---|---|---|
| `VelocityVerlet` | NVE | total energy |
| `Langevin` | NVT, BAOAB; `fixcm=True` holds the centre of mass | none |
| `NoseHooverChainNVT` | NVT | total + chain energy |
| `VelocityRescaling` | velocity rescaling, for equilibration only | none |
| `MTKNPT` | NPT; `cell="full"` (default), `"orthorhombic"` or `"isotropic"` | the MTK H′ |
| `MTKNPH` | NPH; `cell` as for `MTKNPT` | the enthalpy |
| `FIRE`, `FIRE2`, `LBFGS` | relaxation of the positions, and of the cell with `relax_cell` | — |

Units are ASE's: `timestep`, `tdamp` and `pdamp` in ASE time
(`0.5 * units.fs`), `friction` in 1/ASE time, `pressure_au` in eV/Å³,
`temperature_K` in kelvin. One ASE time unit is 10.18 fs, so `friction=0.1`
relaxes in about 100 fs.

## Relaxing the cell

```python
ev.set_compute_virial(True)
FIRE2(ev, atoms, relax_cell="isotropic", pressure_au=1e-4 * units.GPa).run(fmax=0.05)
```

| `relax_cell` | the cell | for |
|---|---|---|
| `None` (default) | fixed | — |
| `"isotropic"` | scales uniformly | liquids |
| `"orthorhombic"` | three lengths of a diagonal cell | orthorhombic crystals |
| `"full"` | six degrees of freedom, orientation kept | any crystal |

`pressure_au` is the target and `run(smax=...)` the stress tolerance (default
0.01 GPa). The cell cannot rotate, and the result comes back in the
orientation of the start. An MD object built before the relaxation refuses to
step afterwards; build it from the relaxed `atoms`.

## Sharing one evaluator

The evaluator owns the model replicas, the partitioning, the forces buffer and
the cell; each MD object owns its integrator state, log, trajectory and
checkpoints. Stages share the evaluator one after another, not at once.

- **Forces and cell.** An MD object re-evaluates if another has used the
  evaluator since, and refuses to step if the cell has changed under it.
- **Atoms.** `atoms` must match the evaluator's atom order, cell and pbc.
  `FixAtoms` is honoured; any other constraint is refused.
- **Boundary.** The structure's `pbc` picks the sum
  ([non-periodic](non-periodic.md)). A slab refuses NPT, NPH and cell
  relaxation; a cluster runs on one device and refuses the virial
  ([running MD on a cluster](non-periodic.md#running-md)).
- **PME mesh.** Set from the cell when the evaluator is built and kept for the
  run ([alpha and mesh](alpha-and-mesh.md)).
- **Virial.** `set_compute_virial` switches it on for the stage that needs it;
  it is refused under a field.
- **`atoms` stays current.** Positions (unwrapped), momenta, the cell and a
  `SinglePointCalculator` are written back at log, trajectory and observer
  intervals and at the end of every `run`. Edits between runs are uploaded
  before the next step.
- **Checkpoints.** `Cls.from_checkpoint(ev, atoms, path)` continues exactly;
  a checkpoint records the model, the system and the boundary.

## Your own loop

Subclass `MolecularDynamics` and write `step()` around one
`self.thermo.evaluate()` to keep the log, trajectory and checkpoints
([`07_custom_berendsen.py`](../examples/06-md_nvalchemi/07_custom_berendsen.py)),
or drive nvalchemiops' kernels on a `Thermo` directly:

```python
from deepmd_lr.nvalchemi import Thermo
from nvalchemiops.dynamics.integrators import (
    velocity_verlet_position_update, velocity_verlet_velocity_finalize,
)

th = Thermo(ev, atoms.get_positions(), velocities=atoms.get_velocities(),
            masses=atoms.get_masses())
dt = th.scalar(0.5 * units.fs)
th.evaluate()
for _ in range(10_000):
    velocity_verlet_position_update(th.positions, th.velocities, th.forces, th.masses, dt)
    th.evaluate()
    velocity_verlet_velocity_finalize(th.velocities, th.forces, th.masses, dt)
```

What the kernels expect, and the classes already handle:

- Temperature is `k_B T` in eV (`ase.units.kB * T`), over `Thermo.ndof`
  degrees of freedom (`3N − 3`: remove the centre-of-mass motion first).
- Pass the full `dt` to every Nosé–Hoover call and call the chain update at
  both ends of the step; reset `total_scale` to 1 before each.
- `ndof` is int32 for `nhc_compute_masses` and float64 for the chain update
  and chain energy.
- The NPT kernels count `3 ×` the atom count given: pass `N − 1`. Refresh the
  kinetic energy and pressure before each barostat half-step.
- Never rebind a `Thermo` array; `th.set_state(...)` copies new values in.

## What is conserved

Watch the `Econs` column, not the physical total. For the Nosé–Hoover chain it
is

```
E_pot + E_kin + sum_k Q_k eta_dot_k^2 / 2 + N_f kT eta_1 + kT sum_{k>1} eta_k
```

with `eta` half the kernel's own array. NPT adds `P V + W |eps_dot|² / 2` and
takes its kernel's `eta` as it is.
NVE, the Nosé–Hoover invariant and the NPH enthalpy fall as dt² and are the
checks to trust; the NPT invariant does so only while the thermostat is
nearly idle.

## How the atoms are split

| `devices` | nodes | `skin` |
|---|---|---|
| one entry (default) | the atoms; periodic images are edge shifts | unused |
| two or more | owned atoms plus ghosts within `rcut + skin` | lets the partitioning be reused |

- Blocks form a grid cut at equal atom count, chosen to minimise the halo
  (`decomposition_grid`): slabs for two partitions or along a long axis,
  2 × 2 × 1 for four on a cubic box.
- Each partition runs the descriptor on all its nodes, the heads on its owned
  atoms, and its own backward. The charge projection and the reciprocal sum
  run on one device, on the gathered charges.
- Neighbours are searched at `rcut` every step, from owned atoms only, so
  each edge belongs to exactly one partition.
- Positions may be unwrapped: every rebuild folds them into the cell.
- One host thread queues the work of every device, all searches first, so
  the devices overlap. Threads were tried and removed: they raced in lazy
  library initialisation.

Water at 1,956,864 atoms on H200s, compressed, ms per MD step:

| | 1 GPU | 2 GPUs |
|---|---:|---:|
| short-range | 101 | 60 |
| long-range | 121 | 72 |
| long-range with Born tensors | 160 | 94 |

Of the long-range step on two GPUs, 12 ms are the reciprocal sum on one
device; the rest divides.

## Reusing a partitioning across steps

Ghosts are gathered within `rcut + skin`, and the partitioning is rebuilt when
`2 · max displacement > skin`, with the cell's deformation counted in. A
rebuild is a host step: about one second at two million atoms.

- `skin="auto"` (default) is the largest skin whose halo holds at most 25 %
  more nodes than a zero-skin halo; `evaluator.skin` reports it. Pass a
  number to override.
- The first evaluation measures memory per node and caps the halo at
  `memory_headroom` (default 0.8) of what the device can hold.
- On an out-of-memory the skin is halved and the step retried
  (`evaluator.skin_backoffs`); an explicit skin is never overridden.
- `repartition_every=1` forces a rebuild each step and changes timing only.

Cell and pressure updates stay on the device: an NPT step downloads what an
NVE step does.

## The neighbour list lives on the device

`GpuNeighborList` (`deepmd_lr/nvalchemi/nlist.py`) runs nvalchemiops' cell
list every step and turns its neighbour matrix into DeePMD-kit's graph with
two Warp kernels, without a sort. A compressed model needs no host read for
it; an uncompressed one downloads one edge count per partition. Buffers are
sized by the first search; an overflow widens them, repeats the step and is
counted in `evaluator.list_growths`.

## What the driver returns

```python
from deepmd_lr.nvalchemi import DistributedEvaluator, evaluate_partitioned, to_numpy

ev = DistributedEvaluator(model, atype, cell, devices=["cuda:0"])
energy, forces = ev(positions)        # eV, and eV/Å as a float64 tensor on the device

out = evaluate_partitioned(model, coord, atype, cell, n_partitions=2,
                           devices=["cuda:0", "cuda:1"])
to_numpy(out)["force"]                # one explicit download
```

`ev.results` holds the energy split and the charges and converts to NumPy only
when read. `evaluate_partitioned` is the low-level call: it builds ghosts even
for one partition, so use the evaluator for MD.

A warm evaluation reads the energy and the list status in one small copy. The
virial if requested, one bool for the halo check with several partitions, and
an uncompressed model's edge counts come on top
([`test_sync.py`](../tests/test_sync.py)).

## Limits

- **Stress is opt-in.** Pass `compute_virial=True` and read `evaluator.virial`
  (eV) or `evaluator.stress` (eV/Å³, ASE's sign). It equals the serial virial
  at any partition count.
- **Several GPUs pay where the devices are the bottleneck.** Results are the
  same at any partition count. Small compressed systems are bound by the host
  and one GPU is as fast; measure the intended system first.
- **A model that passes messages runs on several devices with one such
  block only**: a DPA4 with `n_blocks: 1` ([DPA4](dpa4.md)), a DPA4C with
  `n_blocks` 1 or 2. Deeper models run on one device.
- **Neighbour lists:** [which builder runs](neighbour-lists.md).
