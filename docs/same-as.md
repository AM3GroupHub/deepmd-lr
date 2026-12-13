# One theory, two boundaries: `same_as`

Worked example: [`examples/05-pseudo-head`](../examples/05-pseudo-head).

A training branch has one boundary treatment, so one level of theory with
both bulk cells and slabs needs two branches. The long-range term holds no
weights, so the two can be the same model. `same_as` declares a branch to be
another branch with a different long-range term:

```json
"model_dict": {
  "bulk": { "type": "dp_lr", "type_map": "type_map_all",
            "descriptor": {...}, "fitting_net": {...},
            "long_range": { "charge_net": {...},
                            "reciprocal": {"alpha": 0.4,
                                           "slab_correction": false,
                                           "pbc": [true, true, true]} } },

  "slab": { "same_as": "bulk",
            "long_range": { "reciprocal": {"alpha": 0.4,
                                           "slab_correction": true,
                                           "pbc": [true, true, false]} } }
}
```

- **Everything with weights is shared:** descriptor, energy head, charge head
  and the per-type energy offsets, which are fitted once over both datasets.
- **The two datasets must share** one level of theory, one `type_map` and one
  `alpha`. Different theories take separate heads
  ([multi-head](multi-head.md)).
- **A `same_as` branch may set only** `long_range.reciprocal`,
  `model_branch_alias` and `info`. A `descriptor`, `fitting_net`, `type_map`,
  `charge_net` or `multipole_net` there, a different `alpha`,
  `fitting_net.dim_case_embd > 0` and a link to another `same_as` branch are
  all refused.
- **A base without `long_range`** takes bare links, `{"same_as": "bulk"}`:
  the same short-range model with its own data and loss, as a
  [Hessian](hessian.md) pseudo-head needs.
- **Keep `shared_dict` for the `type_map`:** a multi-task config needs one
  shared reference.
- **Remove `stat_file`** when you add or change `same_as`. The offsets are
  otherwise restored from it, fitted on one branch's frames.

**Do you need it?** The slab correction is zero for a non-polar slab, and one
3D branch then serves both. It matters for polar slabs: an electrode under
electrolyte, an asymmetric interface.

## Setting the long-range type at load

At inference any head runs any boundary: the frame's `pbc` picks the sum and
its cell the PME mesh ([non-periodic](non-periodic.md)). What remains to
choose is how the sum is taken:

```python
from deepmd_lr.ase import LongRangeCalculator, load_model

model = load_model("model.ckpt.pt", head="slab")
model.set_long_range({"method": "ewald"})
```

`long_range=` is also a keyword of `load_model`, `LongRangeCalculator` and
`build_evaluator`. It replaces the reciprocal block. `alpha` comes from the
checkpoint, and a different one is refused.
