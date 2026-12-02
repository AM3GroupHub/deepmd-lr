# 12 — Distilling a teacher's Hessians

A small DPA4C long-range model learns water from a teacher, MACE-MH-1. The
`main` branch trains on periodic water: energies and forces. The `hess` branch
is the same model (`same_as`) on water clusters that also carry the teacher's
Hessian, and its loss compares four random rows of each cluster's Hessian per
step with the teacher's. Only `hess` loads Hessian labels and pays for rows.
See [Hessians](../../docs/hessian.md) for how the rows are computed, how
accurate they are and what they cost.

| file | what |
|---|---|
| `bulk.xyz` | 24 periodic frames of 192 atoms: the teacher's energies and forces |
| `clusters.xyz` | 20 clusters of 8 molecules (24 atoms): energies, forces and the Hessian |
| `input.json` | the two branches, their data and losses |
| `make_data.py` | how the two files were made |
| `evaluate.py` | Hessian and force errors on the held-out clusters |

The teacher's labels come from MACE-MH-1's `matpes_r2scan` head, one head for
both files. The geometries come from the group's RPBE-D3 water set, whose own
labels are not used. The clusters are the molecules nearest a random one, cut
from frames that are not in `bulk.xyz`.

## The Hessian label

In `clusters.xyz` the Hessian is a per-atom array, `hessian:R:216` in the
header. Atom `i` carries its three rows of the `(3N, 3N)` matrix
`d2E / dx_{i,a} dx_{j,b}`, in eV/Å², with columns atom-major (`3 j + b`).
`scripts/xyz_to_deepmd.py` turns it into DeePMD-kit's `hessian.npy`. Any
teacher works if it writes its Hessian this way: `make_data.py` shows how, and
checks the teacher's Hessian against finite differences of its own forces.

## Running

```bash
# 1. The two datasets, each split 80/20 into train and valid
python ../../scripts/xyz_to_deepmd.py bulk.xyz -o data/main \
    --type-map present --valid-fraction 0.2
python ../../scripts/xyz_to_deepmd.py clusters.xyz -o data/hessian \
    --type-map present --valid-fraction 0.2

# 2. Train: about 2 minutes on one GB10
dp --pt-expt train input.json

# 3. The Hessian and the forces on the four held-out clusters
python evaluate.py model.ckpt.pt
```

`lcurve.out` has `rmse_h_trn_hess` and `rmse_h_val_hess`: the rms error of the
rows drawn at that step, in eV/Å².

## What it gives

Held-out clusters after the run above (GB10, float64). Each run is compared
with the same run with the Hessian term off (`start_pref_h` and `limit_pref_h`
at 0):

| run | Hessian RMSE | cluster force RMSE | bulk force RMSE |
|---|---:|---:|---:|
| as shipped: `pref_h` 10 → 1, `hess` in 20% of steps, 2000 steps | 0.643 eV/Å² | 0.167 eV/Å | 0.225 eV/Å |
| the same without the Hessian term | 0.720 | 0.165 | 0.216 |
| stronger: `pref_h` 100 → 10, `hess` in 50%, 4000 steps | 0.285 | 0.137 | 0.212 |
| the same without the Hessian term | 0.393 | 0.102 | 0.154 |

The bulk column is the validation `rmse_f_val_main`, averaged over the last
five displays.

- **The Hessian term lowers the Hessian error**, by 11% as shipped and by 27%
  in the stronger run.
- **Weighted heavily, it costs force accuracy** in a model this small and a
  run this short: the stronger run's forces are a third worse than its
  control's.
- **When distilling for real**, raise `pref_h` until `rmse_h` moves, and watch
  `rmse_f` for the price. Model size and training length shift that balance;
  this example is only big enough to show the mechanism.
