# The training schedule

## Plan A: joint from scratch (default)

Train everything at once, learning rate 1e-3 → 1e-5. On the benchmark it gave
4.9× better forces than the short-range baseline. Use it unless you hit a
symptom in [Troubleshooting](#troubleshooting).

## Plan B: SR → LR → FT (staged)

Three runs, each started from the one before
([example 11](../examples/11-sr-lr-ft)):

| stage | what trains | learning rate | started from |
|---|---|---|---|
| SR | descriptor + energy head; no `long_range` block | 1e-3 → 1e-5 | scratch |
| LR | the charge head alone (`long_range.train_charge_head_only: true`) | 1e-3 → 1e-5 | the SR checkpoint, grafted |
| FT | everything | 1e-4 → 1e-6 | the LR checkpoint |

```bash
dp --pt-expt train sr.json
python scripts/graft_short_range.py \
    --short-range sr/model.ckpt.pt --input lr.json --out init.ckpt.pt
dp --pt-expt train lr.json --init-model init.ckpt
dp --pt-expt train ft.json --init-model lr/model.ckpt
```

The charges are then fitted to what a converged short-range model left
unexplained. Compare with Plan A on your own system before adopting it.

- `train_charge_head_only` freezes the whole short-range model. Use it rather
  than `trainable: false`, which `dpa4_ener` ignores.
- Keep the same `long_range` block in LR and FT: α belongs to the charges.
- Continue from `model.ckpt.pt`; deploy the FT stage's `model_ema.ckpt.pt`.
- The graft is needed once, between SR and LR. It scales the new charge
  head's output by 0.01: a fresh head disturbs the warm start, and zero
  charges give the head no gradient at all.

## EMA is always on

Training keeps an exponential moving average of the parameters
(`ema_decay`, default 0.999) and writes it as `model_ema.ckpt.pt`.

- Deploy the EMA snapshot; `--restart` needs the live `model.ckpt.pt`.
- `--init-model` starts a new average; only `--restart` continues it.
- For runs of a few thousand steps or fewer use `ema_decay: 0.99`.
- `zero_stage >= 2` is refused.

## Keeping the raw charges neutral: the `ener_lr` loss

The projection onto the total charge adds one constant to every atom, so the
raw charges are free to carry an offset, and each material ends up with its
own. At an interface the difference becomes a bulk charge that grows with
thickness. `ener_lr` is the `ener` loss plus a penalty on that shift:

```jsonc
"loss": {
  "type": "ener_lr",
  "start_pref_e": 1, "limit_pref_e": 1, "start_pref_f": 1000, "limit_pref_f": 1,
  "start_pref_qn": 1, "limit_pref_qn": 1
}
```

- The term is `pref_qn * mean_f delta_f²` with
  `delta_f = (Q_f − sum_i raw_i) / N_f`; inference is unchanged.
- Watch `rmse_qn` in `lcurve.out`, the rms shift in e per atom.
- Take `pref_qn` of the order of `pref_e`. Fine-tuning with `--init-model`
  is enough.
- Keep an energy term, and note that `validating.full_validation` accepts
  only `ener` and `ener_spin`.

## Supervising the charges with Born tensors: `pref_bec`

Energies and forces fix neither the sign of the charges nor much of their
response. Where DFT Born effective charges exist, the `ener_lr` loss can use
them:

```json
"loss": {
  "type": "ener_lr",
  "start_pref_bec": 100, "limit_pref_bec": 10,
  "bec_scale": 1.355
}
```

- **Label:** `set.*/born_charge.npy`, `(nframes, natoms * 9)` in e, each
  tensor row by row with `[polarization, displacement]` indices. Systems
  without the file contribute nothing; raise the labelled systems' share with
  `training_data.sys_probs`.
- **`bec_scale`** is `sqrt(eps_inf)`, the factor from the model's tensors to
  the labels' ([Born charges](born-charges.md)). It is a setting, not fitted.
- **Use it in the LR and FT stages.** `lcurve.out` gains `rmse_bec`.
- **Cost:** the Born tensor is computed and differentiated on every batch.
- Born tensors are then fitted, not predicted: keep labelled frames aside to
  judge them. Not available with `long_range.charge_filter`.

## Supervising Hessians: `pref_h`

`start_pref_h`/`limit_pref_h` with `hessian_rows` fit a few random Hessian
rows per step to a `hessian.npy` label, in a `same_as` pseudo-head only. See
[Hessians](hessian.md).

## What to watch

```python
out = model(coord, atype, box=box)
out["energy_short_range"]
out["energy_long_range"]    # reciprocal sum minus the self term
out["charge"]               # per atom, after the total-charge projection
```

| signal | healthy | trouble |
|---|---|---|
| long-range / short-range energy | a few % to tens of % | ~0, or dominant |
| charges | stable and plausible | growing, or different run to run |
| charges of equivalent atoms | small spread | large spread |
| validation force RMSE | below the short-range baseline | at or above it |

## Validating a trained model

- **Against the baseline:** held-out energy and force errors against the same
  run without `long_range`.
- **The charges:** expect the right magnitudes and relative signs. The
  overall sign is free (`q → −q` leaves the energy unchanged); it and the
  scale are fitted afterwards
  ([calibration](born-charges.md#calibrating-the-scale-and-sign-against-dfpt-labels)).
- **Energy conservation:** run NVE
  ([MD](md.md#check-energy-conservation-before-trusting-a-trajectory)).

## Troubleshooting

| symptom | likely cause | fix |
|---|---|---|
| no improvement over the baseline | little signal beyond the cutoff | check the [headroom](alpha-and-mesh.md#does-it-apply-to-your-data) |
| no improvement, large headroom | `alpha` too small | raise `alpha` |
| loss spikes when the long-range term starts | random charge head | `scripts/graft_short_range.py` |
| charges grow without bound | the two terms trading off | raise the force weight |
| virial off by a few % | mesh changing with the cell | use `mesh_dimensions` |
| one multi-head branch stuck high | unequal gradient norms | set `gradient_max_norm` |
| `pme` and `ewald` disagree by more than 1e-4 | mesh too coarse | refine the mesh or lower `alpha` |
| CUDA OOM during statistics | `data_stat_nbatch` default of 10 | set `data_stat_nbatch: 1` |
| `compression needs the compiled operator` | the PyPI wheel has no kernel | [build the CUDA operators](compression.md#building-the-cuda-operators) |
| `DP_CUDA_INFER=2 ...` with a long-range model | level 2 bypasses the shared backbone | `export DP_CUDA_INFER=1` |
| `charge_spin ... differs from the state ... folded into the compressed tables` | compressed under another condition | pass that `charge_spin` to the calculator or evaluator |
| `NotImplementedError: The graph-lower interface (DeepPot, dp test, ...)` | a long-range checkpoint through DeepPot or `dp test` | use `LongRangeCalculator` or the evaluator |
