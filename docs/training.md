# The training schedule

### Plan A: joint from scratch (default)

Train everything at once, LR 1e-3 → 1e-5 with exponential decay. The benchmark
used it and converged without trouble: 4.9× better forces than the baseline,
charges settling near ±1 within a few thousand steps. Use it unless you hit a
symptom in [Troubleshooting](#troubleshooting).

### Plan B: SR → LR → FT (staged)

Three runs, each started from the one before
([example 11](../examples/11-sr-lr-ft) has the three inputs and a script):

| stage | what trains | learning rate | started from |
|-------|-------------|---------------|--------------|
| SR | descriptor + energy head; no `long_range` block | 1e-3 → 1e-5 | scratch |
| LR | the charge head alone, on the SR model frozen (`long_range.train_charge_head_only: true`) | 1e-3 → 1e-5 | the SR checkpoint, grafted |
| FT | everything | a tenth: 1e-4 → 1e-6 | the LR checkpoint |

```bash
dp --pt-expt train sr.json                    # long_range block removed

python scripts/graft_short_range.py \
    --short-range sr/model.ckpt.pt --input lr.json --out init.ckpt.pt
dp --pt-expt train lr.json --init-model init.ckpt

dp --pt-expt train ft.json --init-model lr/model.ckpt
```

Why stage it. Trained jointly from scratch, the charges are fitted while the
short-range model is still wrong, so they absorb error that is not
electrostatic. In the LR stage they are fitted to what a converged
short-range model left unexplained, and in the FT stage both adapt together
from there. The curriculum comes from mace-lr, where on water the joint run
gave nearly rigid charges and too little Born anisotropy; there it did not
give a Born-charge improvement that held across seeds, so compare against
Plan A on your own system before adopting it.

- **`train_charge_head_only` freezes the whole short-range model**: every
  weight of the descriptor and the energy fitting net, with bridging the
  bridged composition too. Use it rather than the two `trainable: false`
  keys: DeePMD-kit's `dpa4_ener` fitting net trains on with its key false.
  The FT input is the LR input without the key.
- **The same `long_range` block in LR and FT**: α belongs to the trained
  charges and cannot change between them.
- **Continue from `model.ckpt.pt`**, the live weights; each stage starts its
  own average ([EMA](#ema-is-always-on)) and the model to deploy is the FT
  stage's `model_ema.ckpt.pt`.
- **The graft is needed once**, between SR and LR, because
  `dp train --init-model` loads the state dict strictly and refuses a
  checkpoint missing the charge head's weights. LR to FT needs none.
- The LR stage can be left out (SR, graft, joint): the earlier form of this
  plan, which the table below was measured with.

The script scales the charge head's output layer by 0.01, and the scale has to
be small but not zero. Too large (a fresh head) predicts random charges whose
spurious long-range energy undoes the warm start: on the water set the warm-up
ended at 0.176 eV/Å and an unscaled graft restarted at **0.789**. Exactly zero
fails silently: the electrostatic energy is quadratic in charge, so at `q = 0`
every gradient reaching the charge head is zero (`sum|grad| = 0.000e+00`), the
head stays frozen, and training looks healthy because the short-range model
carries on alone. The script rejects zero. At 0.01 the graft is continuous and
the head alive:

| | long-range energy | max abs charge | training force RMSE |
|---|---:|---:|---:|
| warm-up ended | — | — | 0.176 eV/Å |
| grafted init  | 0.0002 eV | 4.1e-03 | 0.168 eV/Å |
| after stage 3 | 0.0492 eV | 8.7e-02 | 0.175 eV/Å |

### EMA is always on

Training keeps an exponential moving average of the parameters,
`ema = 0.999 * ema + 0.001 * param` after every optimizer step, written next to
the live checkpoint as `model_ema.ckpt-<step>.pt` (pointer `model_ema.ckpt.pt`).
While the plugin is installed `enable_ema` is forced to `true` for every
training run, `dp_lr` or not; `ema_decay` defaults to 0.999 and a decay you
write is kept. The saved `out.json` shows what ran; your input file is not
rewritten.

Why: the default loss schedule weights forces a thousand times more than
energy at the start and hands the weight to energy as the learning rate decays,
so late in training the force-shaped parameters drift on a small, noisy
gradient. Averaging the last ~1000 steps (the window is about `1/(1-decay)`)
gives a model that does not depend on which step training stopped at.

- **Deploy the EMA snapshot, restart from the live one.** `model_ema.ckpt.pt`
  holds averaged parameters plus the live buffers and no optimizer or EMA
  state; the calculator, the evaluator and `load_model` take it like any
  checkpoint. `--restart` needs `model.ckpt.pt`.
- **A new run is a new average.** `--init-model` drops the accumulator and
  starts from the loaded weights; only `--restart` continues it.
- **Short runs: shorten the window.** After 200 steps a 0.999 average is still
  82% initial weights; below a few thousand steps use 0.99 (~100 steps).
- **`zero_stage >= 2` is refused**: DeePMD-kit supports EMA only below it.

### Keeping the raw charges neutral: the `ener_lr` loss

The raw charges are made to sum to the frame's total charge by adding one
constant to every atom, so a constant offset in the raw charges costs nothing
and each material ends training with an offset of its own. A C/Si interface
model came out at +0.84963 e per atom in bulk diamond and +0.84664 e in bulk
silicon; at the interface the projection removes the common mean and leaves
the 0.3% difference as +q on every C and −q on every Si. That charge grows with
the thickness of each material, and on longer cells its forces broke MD.

`ener_lr` is DeePMD-kit's `ener` loss plus a term on the shift the projection
applied, `delta_f = (Q_f - sum_i raw_i) / N_f`:

```jsonc
"loss": {
  "type": "ener_lr",
  "start_pref_e": 1, "limit_pref_e": 1, "start_pref_f": 1000, "limit_pref_f": 1,
  "start_pref_qn": 1, "limit_pref_qn": 1
}
```

The term is `pref_qn * mean_f delta_f^2` (`mean_f |delta_f|` under
`loss_func: "mae"`) on the usual prefactor schedule. Every single-material
frame then pins its offset near zero, so two materials cannot disagree by more
than the term allows. Inference is unchanged: the projection still enforces
the total charge exactly. Every other `ener` argument works as before; in a
multi-task run set it in each branch's `loss_dict` entry.

- **Watch `rmse_qn`** in `lcurve.out`, the rms shift in e per atom. It bounds
  the offset difference between materials; the bulk charge of an interface
  scales with that difference and the long-range energy with its square, so
  1e-4 e against the 3e-3 e above is about 1,000 times less energy.
- **Prefactor.** Match the energy term's scale: under `mae`, `pref_qn = 1`
  weighs a 1e-3 e shift like a 1e-3 eV/atom energy error; under `mse`, take it
  of the order of `pref_e`. On example 01's water, `pref_qn = 100` took
  `rmse_qn` from 0.23 to 0.005 e in 300 steps, energies and forces improving
  alongside.
- **Fine-tuning with `--init-model` is enough**; the offset falls within the
  first few hundred steps.
- **Limits.** `validating.full_validation` accepts only `ener` and
  `ener_spin`; a penalty-only loss (every `ener` prefactor zero) fails inside
  DeePMD-kit's own loss, so keep an energy term.

### Sharing the deficit by softness: `softness_net`

The projection gives every atom an equal share of the frame's deficit. With a
`softness_net` block the share follows a softness `s_i > 0` that a second head
predicts from the same features as the charges:

```text
q_i = w_i (raw_i + s_i delta),    delta = (Q - sum_j w_j raw_j) / sum_j w_j s_j
```

This is charge equilibration in closed form, with `raw_i = -chi_i / eta_i` and
`s_i = 1 / eta_i` and no Coulomb coupling in the solve (QET's LQeq,
arXiv:2511.07249). It costs two sums per frame and no extra reciprocal-space
evaluation. A charge a frame gains or loses goes mostly to its soft atoms, a
metal's for instance, without any atom being labelled as metal.

```jsonc
"long_range": {
  "charge_net":   {"neuron": [64, 64, 64]},
  "softness_net": {"neuron": [64, 64, 64]},   // the charge head's keys
  "reciprocal":   {"method": "pme", "alpha": 0.4}
}
```

- **A new head changes nothing.** Its output layer starts at zero, so every
  softness is 1 and the projection is the uniform one; the head moves only
  as training finds a reason.
- **Only ratios matter.** Scaling every softness by one factor leaves the
  charges unchanged. The head learns from frames whose deficit is not zero:
  charged frames, mainly, since `ener_lr` drives a neutral frame's deficit
  to zero. On neutral data alone expect it to stay close to equal shares.
- **`rmse_qn` keeps its meaning**: the penalised `delta_f` is still the deficit
  per atom, `(Q - sum w raw) / sum w`, however it is shared out.
- **With `same_as` and `charge_same_as`** the softness head is shared like the
  charge head; `charge_same_as` requires an identical block on both sides, or
  none.
- **It is reported** as `softness` by the model, the MD evaluator
  (`results["softness"]`) and the ASE calculator.
- **Not an electrode.** No Coulomb term enters the solve, so the shares do
  not respond to the field: no image charges and no constant potential.

### Supervising the charges with Born tensors: `pref_bec`

Energies and forces see the charges only through an energy quadratic in them.
That fixes neither their sign nor much of their response to a displacement,
and what a run lands on varies: on water, joint DPA4 training gave rigid
charges of 0.50 e on oxygen and the staged run 0.05 e, both needing an
after-the-fact scale. Where DFT Born effective charges exist for some frames,
the `ener_lr` loss can use them:

```json
"loss": {
  "type": "ener_lr",
  "start_pref_bec": 100, "limit_pref_bec": 10,
  "bec_scale": 1.355
}
```

- **The label** is `set.*/born_charge.npy`, `(nframes, natoms * 9)` in e, per
  atom the 3×3 tensor row by row with `[polarization, displacement]` indices,
  the layout of the calculator's `results["born_charge"]`. A system without
  the file contributes nothing to the term, so a few labelled systems can
  sit beside the unlabelled training set; raise their share of the batches
  with `training_data.sys_probs`.
- **`bec_scale`** is the factor from the model's tensors to the labels',
  `sqrt(eps_inf)`: the model's Coulomb energy is between bare charges, the
  labels are screened ones ([Born charges](born-charges.md)). It is a
  setting, not fitted: with it fixed the term decides the sign and the size
  of the charges, not only the shape of their response.
- **The term** is the mean over atoms and components of
  `(bec_scale * Z_model - Z_label)^2`, absolute under `loss_func: mae`, on
  the prefactor schedule of the others; `lcurve.out` gains `rmse_bec` (and
  `mae_bec`).
- **Where in the curriculum:** in the LR and FT stages. With
  `train_charge_head_only` the term trains the charge head alone on a frozen
  short-range model.
- **What it costs:** the Born tensor is computed on every training batch and
  differentiated once more, as the forces are.
- **What it changes:** Born tensors are then fitted, not predicted. Keep
  labelled frames out of the fit to judge them, and say so when comparing
  with DFPT.
- Not with `long_range.charge_filter` (the Born tensor is refused with it).

## What to watch

```python
out = model(coord, atype, box=box)
out["energy_short_range"]   # DPA4C
out["energy_long_range"]    # the reciprocal term, self term subtracted
out["charge"]               # per-atom, after the total-charge projection
```

| signal | healthy | trouble |
|--------|---------|---------|
| `energy_long_range / energy_short_range` | a few % to tens of % | ~0 (term is doing nothing) or dominant (it is absorbing short-range physics) |
| charge magnitudes | stable, physically plausible | growing without bound, or drifting run to run |
| charge spread across frames | small for chemically equivalent atoms | large: the head is fitting noise |
| val force RMSE vs the baseline | clearly below | at or above: the term is not paying for itself |

`energy_long_range` is `recip − self`, the reciprocal sum with the Ewald self
term `(alpha/sqrt(pi)) * sum q_i^2` subtracted, so its complement is exactly
the screened real-space sum `sum_{i<j} q_i q_j erfc(alpha r_ij) / r_ij` the
network has to represent. Unlike DeePMD-kit's DPLR `ewald_reciprocal_energy`,
the self piece is not added back: it is an on-site quantity (103.0 eV of
208.8 eV on the LiFSI frame) and, being positive-definite in the charges, it
would bias the optimiser toward small charges.

## Validating a trained model

**Against the baseline**, the only claim that matters: held-out energy and
force RMSE against the identically configured run without `long_range`.

**The charges.** Expect the right magnitudes and relative signs, not the
overall sign: the energy is bilinear in charge, so `q → −q` leaves every
`q_i q_j` unchanged and for a neutral cell the two branches are exactly
degenerate (to 1.4e-14). Two runs of the benchmark converged to `+0.96/−0.96`
and `−0.94/+0.94`. The sign, and the scale, of the Born tensors are fitted
afterwards
([calibration](born-charges.md#calibrating-the-scale-and-sign-against-dfpt-labels)).

**Energy conservation.** Run NVE and watch the drift
([md](md.md#check-energy-conservation-before-trusting-a-trajectory)).

## Troubleshooting

| symptom | likely cause | fix |
|---------|--------------|-----|
| No improvement over baseline | little signal beyond the cutoff | check the [headroom](alpha-and-mesh.md#does-it-apply-to-your-data); if it is ~1%, the term cannot help |
| No improvement, but headroom is large | `alpha` too small, so the network is still being handed a long tail | raise `alpha` |
| Loss spikes when long-range switches on | charge head initialized random | use `scripts/graft_short_range.py` |
| Charges grow without bound | short-range and long-range trading off against each other | raise the force weight, or add a charge regularizer |
| Virial wrong by a few % | mesh jumping with the cell | use `mesh_dimensions`, not `mesh_spacing` |
| One multi-head branch stuck orders of magnitude high | branches pushing the shared backbone with very different gradient norms | set `gradient_max_norm` |
| `TypeError: unexpected long-range parameters: ['rcut']` | stale config | `rcut` was removed; only the reciprocal half is computed, so there is no real-space cutoff |
| `ValueError: ... only apply to method='pme'` | mesh knob set with `method: ewald` | use `k_cutoff`, or drop `method` to stay on PME |
| `pme` and `ewald` disagree by more than ~1e-4 | mesh too coarse for this `alpha` | refine the mesh, or lower `alpha` |
| Energies fine, forces bad | `alpha`/mesh mismatch | check the mesh resolves `1/(2·alpha)` |
| CUDA OOM during statistics | `data_stat_nbatch` default of 10 on large frames | set `data_stat_nbatch: 1` in the model block |
| `RuntimeError: compression needs the compiled operator ...` | the PyPI wheel has no `dpa4c_graph_compress` kernel | [build the CUDA operators](compression.md#building-the-cuda-operators), or drop `compress=` |
| `RuntimeError: DP_CUDA_INFER=2 selects the fused energy/force kernel ...` when compressing, or `DP_CUDA_INFER=2 on a compressed model` at run time | level 2 bypasses `call_graph` and the shared backbone (refused only with `long_range`) | `export DP_CUDA_INFER=1` |
| `RuntimeError: ... needs the destination CSR views` | a hand-built graph reached a compressed model | build it with `build_neighbor_graph_fast(..., with_csr=True)` |
| `ValueError: charge_spin ... differs from the state ... folded into the compressed tables` | the run's condition is not the one compressed with | pass that `charge_spin` to the calculator/evaluator, which folds it in |
| `NotImplementedError: The graph-lower interface (DeepPot, dp test, ...)` | a long-range checkpoint evaluated through DeepPot/`dp test` | use `LongRangeCalculator` or the nvalchemi evaluator; only they see the cell |
