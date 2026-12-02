# Hessians

The Hessian of a `dp_lr` model is exact: autograd through the network, and
through the long-range term by a chain rule over the charges. You can
evaluate it for any frame, and train on a few random rows of it per step
against a teacher's Hessian, for some of the training data.

## Which backbones

DPA4C and DPA4 give exact Hessians on their plain PyTorch path. Checked in
float64 against finite differences of the forces (`tests/test_hessian.py`):

| model | max \|H − FD\| | max \|H\| |
|---|---:|---:|
| DPA4C, short range | 2.7e-8 | 0.25 |
| DPA4 (two blocks), short range | 4.3e-5 | 148 |
| DPA4C + long range (Ewald) | 2.3e-8 | 0.33 |
| DPA4C + long range (PME) | 2.6e-7 | 0.33 |
| DPA4C + long range + ZBL contact | 1.1e-3 | 928 |

The remaining differences are the finite differences' own error: relative
1e-7 to 1e-6, and PME's force is not exactly the gradient of its mesh
energy. For Hessians:

- **Use float64**, and `use_amp: false` on DPA4 (its default is bf16).
- **Inference kernels are switched off for it.** `DP_CUDA_INFER`,
  `DP_TRITON_INFER`, `DP_CUTE_INFER` and `DP_AMP_INFER` select kernels with no
  second derivative (fused fitting, compressed DPA4C, DPA4's Triton and CuTe
  kernels), which would drop terms without an error. `model.hessian` and the
  training rows set all four to 0 while they run and restore them afterwards.
- **Use an uncompressed model.** A compressed one is refused.
- **Not DeePMD-kit's `enable_hessian()`.** It evaluates the atomic model
  directly, past where the short-contact and long-range terms are added, so on
  a `dp_lr` model with either it is refused. DeePMD-kit's pt_expt trainer never
  calls it anyway, and its `start_pref_h` does nothing there.

## Evaluating

```python
model.eval()
H = model.hessian(coord, atype, box)        # (nf, 3N, 3N), eV/A^2
some = model.hessian(coord, atype, box, rows=[0, 5, 11])  # (nf, 3, 3N)
```

Rows are atom-major, `3 i + axis`. `box=None` (or an all-zero box) is a
cluster, summed by the isolated term; `charge_spin` gives a charged frame.

## Training on Hessian rows

A full Hessian is `3N` backward passes per frame. A step supervises only
`hessian_rows` rows instead, drawn at random each step and shared by the frames
of the batch:

```text
pref_h * mean (H_rows - H_label_rows)^2
```

That is an unbiased estimate of the full Hessian's mean square error. The
label is DeePMD-kit's: `hessian.npy`, one `(3N, 3N)` matrix per frame, in
eV/Å² (`(nframes, 9 N^2)`), for example a teacher's.

The Hessian-labelled systems go in their own branch, a
[`same_as`](same-as.md) pseudo-head of the main branch, and the Hessian
prefactors go in that branch's loss only. It is the same model, with the same
weights, its own data and its own loss. Only its systems load a `(3N)^2` label
(9 N² numbers per frame), and only its batches pay for Hessian rows. Hessian
prefactors anywhere else, in a single-branch run or on the main branch, are
refused at the first training step: there every batch would compute rows, and
DeePMD-kit would fill the missing label with zeros of that size for every
system without one.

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

- **`rmse_h`** in `lcurve.out` is the rows' rms error, on the training batch
  and on validation.
- **`hessian_rows`** is 4 by default. At least `3N` supervises every row.
- **Clusters** take `"long_range": {"reciprocal": {"method": "isolated",
  "alpha": ...}}` in the pseudo-head, with the main branch's alpha.
- **Prefactor**: Hessian elements are in eV/Å², forces in eV/Å. Start with
  `pref_h` near `pref_f` and watch both errors.

[Example 12](../examples/12-hessian) runs all of it in two minutes on one GB10.
It distils MACE-MH-1 on water, from bulk frames and from clusters carrying
the teacher's Hessians, and compares the Hessian and force errors with and
without the term. A Hessian in an extxyz file is the per-atom array `hessian`
(each atom's three rows), which `scripts/xyz_to_deepmd.py` converts into
`hessian.npy`.

## The long-range term

`E = ½ qᵀ J(x) q` is quadratic in the charges. `J`, the smooth Ewald kernel
and the slab correction, is evaluated by nvalchemiops, whose derivatives stop
at second order. A Hessian loss needs a third, in the weights, and the
weights reach `J` only through the charges:

```text
H v = E_xx v + E_xq p + Dᵀ(E_qx v + E_qq p) + Σ_j φ_j ∇²q_j v,     p = D v,  D = ∂q/∂x,  φ = J q
```

Every derivative of `E` there is a linear or bilinear map in charge space, and
so is every derivative of those maps with respect to the charges.
`deepmd_lr/hessian.py` implements them as autograd functions whose backward
calls the others, so autograd composes them to any order in the charges. The
charges, projection, envelope and filter are plain PyTorch. In positions they
go to second order, which is all a Hessian takes.

One coefficient is third order, `J_xx[a, b] q`. It enters the weight gradient,
never the Hessian itself, and it is a fourth-order central difference of exact
second derivatives. On the dense isolated sum, which autograd differentiates
to any order, the weight gradients agree to 4e-13.

## Cost

One training step with `hessian_rows` k, measured on the GB10. Float64 DPA4C
(32 channels) with PME, one frame of water:

| atoms | k = 0 | k = 1 | k = 4 | k = 16 | peak GiB at k = 16 |
|---:|---:|---:|---:|---:|---:|
| 60 | 41 ms | 160 ms | 217 ms | 525 ms | 3.1 |
| 192 | 67 ms | 229 ms | 496 ms | 1687 ms | 8.0 |
| 480 | 132 ms | 434 ms | 1040 ms | 3269 ms | 14.5 |

Rows are evaluated together, as copies of the batch, up to 1024 atoms at a
time: below that a pass is bound by launch latency and the copies come almost
free. The first row carries the fixed cost: the graph is rebuilt and the
long-range operators run once each. With `model_prob` 0.2 on the pseudo-head,
k = 4 at 192 atoms costs about 2.3 times the plain training step on average.

## Not supported yet

- **Multipole heads.** The chain rule covers charges only.
- **The chunked isolated kernel.** It is first-order only and is chosen above
  `max_isolated_atoms` (5000) atoms per call. Hessian frames are small, so the
  dense kernel serves them.
- **Partitioned MD and the MD engine.** The Hessian is a single-device
  evaluation.
