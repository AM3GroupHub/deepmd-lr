# Short contacts

Worked example: [`examples/10-short-contacts`](../examples/10-short-contacts).

A fitted model has seen no pair closer than the shortest contact in its data.
DeePMD-kit's zone bridging gives close pairs an analytical repulsion and
freezes what the descriptor reads there. A `dp_lr` model takes it as it is,
on DPA4C and DPA4, and switches an atom's charge off across the same window:

```json
"model": {"type": "dp_lr", "bridging_method": "zbl"}
```

| key | default | |
|---|---|---|
| `bridging_method` | none | `"zbl"` or `"nlh"`, the pair potential |
| `bridging_truncation` | `1.1` | where the potential ends, in covalent bond lengths of the pair |
| `bridging_clamp` | `0.75` | the descriptor reads a frozen distance below this fraction of the pair's data edge |
| `bridging_support` | `3` | the data edge is the third smallest of the frames' shortest contacts |
| `long_range.charge_shield` | the clamp's window | `[r_lo, r_hi]` in Å, one window for every pair |

- **The energy is DeePMD-kit's.** Each pair's data edge is recorded from the
  training batches, capped at its covalent bond length, and stored in the
  checkpoint. See DeePMD-kit's
  [zone bridging](https://docs.deepmodeling.com/projects/deepmd/en/latest/model/dpa4c.html#zone-bridging).
- **The charges are shielded here.** An atom's charge is weighted by
  `w_i = Π_j s(r_ij)` over its neighbours, inside the total-charge
  projection: `q_i = w_i (raw_i + shift)`. The C² step `s` is 0 at
  `bridging_clamp` times the pair's data edge, where the descriptor's
  reading freezes, and 1 at the edge, where it is the true distance again.
- `long_range.charge_shield: [r_lo, r_hi]` sets one window for every pair
  instead, and works without `bridging_method`.

With every neighbour beyond its window the shield is exactly 1. A bridged
model runs wherever a plain one does: the engine on one GPU or several, the
compressed kernel, Born tensors and Hessians, and for a short-range model
`dp freeze` and `dp compress`. In MD the shield is one kernel each way: 4 % of
a step at 12,288 water atoms and 9 % at 98,304 (compressed, GB10).

## It is part of training

- **Train with it.** The repulsion reaches into ordinary bonds (1.1 covalent
  bond lengths), so the network is fitted with it in place. A model trained
  without it is fine-tuned into its bridged form: add the key and run
  `dp --pt-expt train input.json --finetune model.ckpt.pt`.
- `type_map` holds element symbols; the placeholder `X` of a periodic-table
  type map is accepted.
- `descriptor.rcut` must exceed twice the largest covalent radius in
  `type_map` (4.64 Å for the whole table).
- **A pair that never bonds in the data keeps its covalent bond length as
  edge.** Between 1.1 times that length and its shortest contact the network
  is on its own: add such contacts to the data.
- With `bridging_clamp: null` there are no data edges, and a long-range model
  needs `long_range.charge_shield`.

## What it does not do

- **It guards a pair contact in normal surroundings.** A badly packed box
  still collapses; pre-relax it with a classical force field
  ([MD](md.md#relaxing-a-packed-box-first)).
- **A charged frame needs one open atom** to carry its charge; if every
  shield closes, the energy is NaN and the run stops.

## The `zbl` block

deepmd-lr's own `zbl` block is gone. An input with it is refused, naming
`bridging_method`. A checkpoint trained with it loads without it, with a
warning: the same model wherever no pair is in contact, and no wall below.
Fine-tune it with `bridging_method` to get one.
