# Atomic dipoles and quadrupoles

`long_range.multipole_net` gives every atom a dipole and, with `lmax: 2`, a
traceless quadrupole. They interact with each other and with the charges in
the long-range energy.

```json
"descriptor": {"type": "dpa4", "rcut": 6.0, "n_blocks": 1, "lmax": 3},
"fitting_net": {"type": "dpa4_ener"},
"long_range": {
    "charge_net":    {"neuron": [64, 64]},
    "multipole_net": {"lmax": 2, "neuron": [64, 64]},
    "reciprocal":    {"alpha": 0.4, "mesh_dimensions": [20, 20, 20]}
}
```

Omit `multipole_net` for the charge-only model.

## The head

The descriptor carries channels that rotate as vectors (`l = 1`) and as
traceless tensors (`l = 2`). The head mixes them with invariant coefficients
from an ordinary fitting net, whose keys are the charge head's:

```
mu_i = 1/C1  sum_c a_c(D_i) X1_i,c        Q_i = 1/C2  sum_c b_c(D_i) X2_i,c
```

The moments therefore turn with the frame by construction.

- **DPA4:** the last entry of the `l` schedule must be at least the head's
  `lmax`. Every moment has the descriptor's full width.
- **DPA4C:** the head reads the descriptor's degree-wise moments, 8 vectors
  and 4 tensors at `channels: 32`.
- The charge head's `exclude_types` and the short-contact envelope mask the
  moments too. `multipole_net.exclude_types` excludes more types from the
  moments alone.

## The energy

Each atom is a Gaussian carrying a charge, a dipole and a quadrupole:

```
E = 2 pi k_e / V  sum_{k != 0} exp(-k^2 / 4 alpha^2) / k^2  |S(k)|^2  -  E_self
S(k) = sum_i ( q_i + i k.mu_i - 1/2 k.Q_i.k ) exp(i k.r_i)
```

Without moments this is the charge term exactly.

| boundary | sum |
|---|---|
| 3D periodic | `pme` or `ewald`, as for charges |
| slab | the 3D sum plus a Yeh–Berkowitz correction that counts the moments |
| no cell | every pair directly: dense, float64, at most `max_isolated_atoms` (default 5000) atoms per call |

**The mesh must be finer than for charges.** Largest force error against the
explicit sum (96 atoms, tilted 12.4 Å cell, alpha 0.4, spline order 6), in
eV/Å:

| mesh (spacing) | charges | dipoles | quadrupoles |
|---|---|---|---|
| 10 (1.24 Å, `1/(2 alpha)`) | 1.3e-3 | 4.3e-3 | 1.2e-3 |
| 16 (0.78 Å) | 9e-5 | 2e-4 | 1.9e-4 |
| 20 (0.62 Å, `1/(4 alpha)`) | 2e-5 | 5e-5 | 1.1e-4 |
| 32 (0.39 Å) | 1e-6 | 7e-6 | 2e-5 |

The MD evaluator and the ASE calculator give a multipole model at least
`ceil(4 alpha L)` points per cell vector, twice the rule for charges. In
training the mesh is the config's `mesh_dimensions`.

The model reports `dipole` `(nf, nloc, 3)` in e Å and `quadrupole`
`(nf, nloc, 3, 3)` in e Å²; the ASE calculator `results["dipoles"]` and
`results["quadrupoles"]`. `eps_inf` scales them as it scales the charges.

## The Born tensor

The dipoles add their derivative to the [Born tensor](born-charges.md):

```
Z_i  +=  sum_j d mu_j / d r_i
```

- It costs three more backward passes and works at any depth of message
  passing. The added response sums to zero over the atoms.
- Quadrupoles add nothing to `Z`.
- The Born loss (`pref_bec`) and field forces include it, also with
  [bridging](short-contacts.md) or `charge_shield`.

## Induced dipoles

`long_range.induced_dipole` gives every atom a polarizability `alpha_i` and a
dipole induced by the long-range field, after Kim et al., arXiv:2605.05746:

```json
"long_range": {
    "charge_net":     {"neuron": [64, 64]},
    "induced_dipole": {"neuron": [64, 64], "anisotropic": true},
    "reciprocal":     {"alpha": 0.4, "mesh_dimensions": [20, 20, 20]}
}
```

```
E_i = -dE_lr / d mu_i          d_mu_i = alpha_i E_i          U = -1/2 sum_i E_i . alpha_i E_i
```

- `E_i` is the field of the model's charges, dipoles and quadrupoles at the
  atom, smooth part only. The response is linear, not self-consistent: the
  induced dipoles do not enter the sum. `multipole_net` is optional.
- `anisotropic: true` (default) gives a symmetric 3 x 3 `alpha_i`: a number
  times the identity plus the descriptor's `l = 2` channels. It needs a
  `dpa4` whose last degree is at least 2, or a `dpa4c`. `false` gives one
  number per atom.
- `alpha_scale` (default 0.01) multiplies the head's output. `positive: true`
  squares the result, so that `U` cannot be positive. The other keys are the
  charge head's.
- The Born tensor gains `sum_j d(d_mu_j) / d r_i`, exact in a periodic cell;
  it sums to zero over the atoms.
- Outputs: `induced_dipole` in e Å (scaled by `eps_inf` like the dipoles),
  `polarizability` in e Å²/V (times 14.3996 for Å³) and `field` in V/Å, both
  the model's own; in the ASE calculator `induced_dipoles`,
  `polarizabilities` and `field`.
- The model's own forward (training, the ASE calculator) sums the field
  over explicit k-vectors whatever `reciprocal.method` is, so it suits cells
  of training size (atoms times k-vectors at most 1.3e8).
- The MD engine takes the field from the term's own sum (the mesh with
  `pme`) and needs no second derivative of it: forces and Born tensors come
  from the cross energy of the moments and the fixed induced dipoles, two
  more sums per step and six more with Born tensors. It agrees with the
  calculator to the mesh's error (PMN: forces 3e-3 meV/Å, Born 5e-6 e).
- Compressed ([below](#dpa4c)) as well. One step of the PMN model, 8,640
  atoms, GB10: 22 ms without the head, 46 ms with it, 98 ms with Born
  tensors.
- Hessians include it, exactly ([hessian.md](hessian.md)).
- For the same charges, moments and polarizabilities the field agrees with
  mace-er's to 2e-10 V/Å.

## Training and MD

- SR → LR → FT works as before: the graft starts the multipole head small,
  and `train_charge_head_only` leaves both heads trainable.
- Partitions carry the moments beside each charge. DPA4 partitions need
  `n_blocks: 1`.
- The virial is symmetric.
- In multi-head training the multipole head goes with the charge head: a
  [`same_as`](same-as.md) link uses its base's, and
  [`charge_same_as`](multi-head.md#one-charge-head-under-two-theories-charge_same_as)
  shares it between theories, which must write the same `multipole_net` block
  or none.

## DPA4C

Training and uncompressed evaluation need nothing new. A compressed DPA4C
returns the invariant features only, so the model computes the moments, and
the `l = 2` features an anisotropic polarizability reads, beside the kernel
from a radial table
([moment_table.py](../deepmd_lr/fitting/moment_table.py)):

- The table is built at the first evaluation for the types present. It grows
  with new types, follows the frame condition folded into the compression, is
  rebuilt after loading or recompressing, and is not stored in checkpoints.
- A step is a cubic Hermite lookup per edge and one sum per atom. Against the
  uncompressed model the moments agree to 2e-7 and the forces to 1e-5 eV/Å.
- On CUDA it runs as one Triton kernel (single precision, no second
  derivative). `DP_LR_TRITON=0` selects the torch route, with the same
  numbers.

One MD step with dipoles and quadrupoles, 1,536 water atoms, GB10: 41 ms
uncompressed, 15 ms compressed; 7 to 9 ms compressed with charges only.
