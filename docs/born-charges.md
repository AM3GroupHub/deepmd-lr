# Born effective charges and MD in an external field

The derivative of the model's charges gives a Born effective charge tensor per
atom, with no extra training labels:

```python
calc = LongRangeCalculator(model, efield=[0.0, 0.0, 0.05])   # V/Å
atoms.calc = calc
atoms.get_forces()             # includes the field force F = Z.T E
calc.results["born_charge"]    # (natoms, 3, 3)
```

Following 10.1021/acs.jctc.6c00146,

```
Z_iab = q_i d_ab + 1/2 sum_{j!=i} ( r_ji,a dq_i/dr_ji,b  -  r_ij,a dq_j/dr_ij,b )
```

The first axis is polarization and the second displacement, so
`F_ib = sum_a E_a Z_iab`. `sum_i Z_i = Q·I` holds exactly, so the net field
force is `Q·E`. Atomic dipoles add their own derivative
([multipoles](multipoles.md)).

On the GPU evaluator:

```python
ev = DistributedEvaluator(model, atype, cell, devices=[...], compute_born=True)
ev(positions)
ev.results["born_charge"]          # (natoms, 3, 3)

ev = DistributedEvaluator(model, atype, cell, devices=[...], efield=[0, 0, 0.05])
energy, forces = ev(positions)     # forces include the field force
ev.results["field_force"]          # the field term alone
ev.results["force"]                # the field-free force
```

## Electronic screening: `eps_inf`

`eps_inf` multiplies the reported charges and Born tensors by
`sqrt(eps_inf)`, and the field force with them. The energy, the field-free
forces, the stress and the model itself are unchanged.

```python
calc = LongRangeCalculator(model, efield=[0, 0, 0.05], eps_inf=1.78)
ev = DistributedEvaluator(model, atype, cell, devices=[...], efield=[0, 0, 0.05], eps_inf=1.78)
```

`evaluate_partitioned` and `born_charges` take it too.

## Calibrating the scale and sign against DFPT labels

Training does not supervise Born tensors unless `pref_bec` is set
([training](training.md#supervising-the-charges-with-born-tensors-pref_bec)).
Without it, fit one signed scale to DFPT labels afterwards,
`s = sum(Z_raw * Z_dft) / sum(Z_raw * Z_raw)`:

```bash
python scripts/calibrate_born.py model.pt valid_BEC.xyz test_BEC.xyz
```

- The scale is fitted on the first file and scored on the second. Atoms carry
  the DFPT tensor as nine numbers under `BEC`, laid out
  `[polarization, displacement]`.
- The script prints `s`, `eps_inf = s²`, the sign and the errors. Use
  `eps_inf = s²` in later field runs.
- `eps_inf` applies the magnitude only: it cannot express a negative `s`.
- The fitted `eps_inf` need not equal the dielectric constant. The water
  model has `s = 1.754`, so `eps_inf = 3.08` where DFPT gives 1.84, at a test
  RMSE of 0.049 e.

## Read this before interpreting a field run

- **`F = Z.T·E` is not the gradient of `−M·E`.** The tensor keeps the local,
  translation-invariant part of the dipole derivative, which is what makes it
  usable in a periodic cell. A constant-field NVE run does not conserve
  `E − M·E`: use a thermostat.
- **No stress is reported under a field**, and `compute_virial` cannot be
  combined with one.
- **`Z` is only as meaningful as the charges.** If `mean|q|` collapsed
  towards zero in training, the field response means nothing.
- **Refused:** `DP_CUDA_INFER >= 2`, and a model without a `long_range`
  block.

## Implementation notes

- **One extra backward pass**, of the raw charges onto the edge vectors, not
  one per atom. On DPA4 the same pass covers every charge within reach
  ([DPA4](dpa4.md#the-born-tensor)).
- **Raw charges in the derivative, projected charges in `q_i d_ab`.** The
  projection ties every charge to every position. The split keeps the tensor
  local and the sum rule exact, and makes the partitioned tensor equal the
  serial one.
- **A step with Born tensors takes two backwards through the descriptor:**
  this one and the merged energy backward
  ([cost](cost.md#one-backward-for-both-energies)).
- On the GPU list the edge sum is one Warp kernel over the list's CSR rows
  (`deepmd_lr/nvalchemi/born_csr.py`).
