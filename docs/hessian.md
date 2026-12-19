# Hessians

The Hessian of a `dp_lr` model is exact: autograd through the network, and a
chain rule over the charges (and a multipole head's dipoles and quadrupoles)
through the long-range term; induced dipoles' energy is plain PyTorch.
Evaluate it for any frame, or train on a few random rows of a teacher's
Hessian per step.

## Evaluating

```python
model.eval()
H = model.hessian(coord, atype, box)                        # (nf, 3N, 3N), eV/Å²
some = model.hessian(coord, atype, box, rows=[0, 5, 11])    # (nf, 3, 3N)
```

Rows are atom-major, `3 i + axis`. `box=None` or an all-zero box is a cluster;
`charge_spin` gives a charged frame.

- **Use float64**, and `use_amp: false` on DPA4.
- **The inference kernels are switched off** while a Hessian is computed
  (`DP_CUDA_INFER`, `DP_TRITON_INFER`, `DP_CUTE_INFER`, `DP_AMP_INFER`): they
  have no second derivative.
- **A compressed model** gives the Hessian of the network its tables
  approximate, at the charge state they hold: compression keeps the weights,
  and the Hessian runs on them. It differs from finite differences of the
  compressed forces by the tables' error.
- **Not DeePMD-kit's `enable_hessian()`.** It misses the long-range term,
  and is refused on a model with one.

On DPA4C and DPA4, with Ewald, PME and bridged contacts, multipole heads and
induced dipoles, the Hessian agrees with finite differences of the forces to
the differences' own error, 1e-7 to 1e-6 relative (`tests/test_hessian.py`).

## Training on Hessian rows

A step supervises `hessian_rows` rows (default 4), drawn at random and shared
by the frames of the batch:

```text
pref_h * mean (H_rows - H_label_rows)^2
```

The label is DeePMD-kit's `hessian.npy`, `(nframes, 9 N²)` in eV/Å².

The Hessian-labelled systems go in their own branch, a
[`same_as`](same-as.md) pseudo-head of the main branch, with the Hessian
prefactors in that branch's loss only. It is the same model with its own data
and loss, so only its batches load the label and pay for rows. Hessian
prefactors anywhere else are refused.

```jsonc
"model": {
  "shared_dict": {"tm": [...], "des": {...}},
  "model_dict": {
    "main": {"type": "dp_lr", "type_map": "tm", "descriptor": "des", ...},
    "hess": {"same_as": "main"}       // add long_range.reciprocal for clusters
  }
},
"loss_dict": {
  "main": {"type": "ener_lr", ...},
  "hess": {"type": "ener_lr", ...,
           "start_pref_h": 1.0, "limit_pref_h": 1.0, "hessian_rows": 4}
},
"training": {
  "model_prob": {"main": 0.8, "hess": 0.2},
  "data_dict": {"main": {...}, "hess": {"training_data": {"systems": [...]}}}
}
```

- **Short-range models** train the same way: a `dp_lr` main branch without
  `long_range`, and the bare link `"hess": {"same_as": "main"}`.
- **Memory:** the loss builds the rows one pass at a time and sends each
  pass into the weights before building the next, so memory does not grow
  with `hessian_rows`. The gradient is the same as one backward over all rows,
  to round-off.
- **`rmse_h`** in `lcurve.out` is the rows' rms error.
- **`hessian_rows`** of `3N` or more supervises every row.
- **`hessian_row_seed`** (an integer, in the pseudo-head's loss) draws the
  rows from a generator of their own, seeded with it and the training step.
  Runs with the same seed then take the same rows at the same step, whatever
  else they draw, as a sweep of `pref_h` needs; validation uses one fixed set
  of rows. Without it the rows come from PyTorch's global generator.
- **`hessian_norm: "row"`** sums the squared error over each row instead of
  averaging it over the row's `3N` elements (the default, `"element"`). A row
  has about as many significant elements whatever the cell size, so the
  default weakens the term as `1/N`; `"row"` weighs cells of different sizes
  alike. It is `3N` times larger, so lower `pref_h` by about `3N` of the cell
  it was tuned on. `rmse_h` stays per element.
- **Clusters** take `"long_range": {"reciprocal": {"method": "isolated",
  "alpha": ...}}` in the pseudo-head, with the main branch's alpha.
- **Prefactor:** start with `pref_h` near `pref_f` and watch both errors.

[Example 12](../examples/12-hessian) distils MACE-MH-1 on water this way. In
an extxyz file a Hessian is the per-atom array `hessian`, which
`deepmd-lr xyz-to-deepmd` converts into `hessian.npy`.

## The long-range term

`E = ½ qᵀ J(x) q`. nvalchemiops differentiates `J` to second order, and a
Hessian loss needs a third, in the weights. The weights reach `J` only through
the charges, so

```text
H v = E_xx v + E_xq p + Dᵀ(E_qx v + E_qq p) + Σ_j φ_j ∇²q_j v,     p = D v,  D = ∂q/∂x,  φ = J q
```

Every derivative of `E` there is a linear or bilinear map in charge space.
`deepmd_lr/hessian.py` implements them as autograd functions whose backward
calls the others. One third-order coefficient enters the weight gradient
only; it is a central difference of exact second derivatives.

## Cost

One training step with `hessian_rows` k: float64 DPA4C (32 channels) with
PME, one frame of water, GB10. Another job shared the GPU during the
measurement, so the times are upper bounds.

| atoms | k = 0 | k = 1 | k = 4 | k = 16 | peak GiB at k = 16 |
|---:|---:|---:|---:|---:|---:|
| 60 | 70 ms | 277 ms | 389 ms | 883 ms | 2.5 |
| 192 | 92 ms | 373 ms | 771 ms | 2882 ms | 3.4 |
| 480 | 184 ms | 722 ms | 1701 ms | 6222 ms | 4.2 |

The first row carries the fixed cost. A pass takes as many rows as copies
of the frame fit in 1024 atoms (17 at 60 atoms, 5 at 192, 2 at 480), and
the peak stops growing once the passes are full: 4.2 GiB at 480 atoms for
k = 4 and k = 16 alike. With `model_prob` 0.2 on the pseudo-head, k = 4 at
192 atoms costs about 2.5 times the plain step on average.

## Not supported

- The chunked isolated kernel, which serves calls above `max_isolated_atoms`
  (default 5000) atoms.
- Partitioned MD and the MD engine.
