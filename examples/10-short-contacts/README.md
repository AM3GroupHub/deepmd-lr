# 10 — Short contacts

A model fitted to condensed-phase data falls apart when two atoms are pushed
closer than anything in that data. DeePMD-kit's zone bridging hands such a
pair over to an analytical repulsion, and `dp_lr` switches the charges of the
atoms in contact off ([short contacts](../../docs/short-contacts.md)). One key
on the model, and training does the rest:

```json
"model": {"type": "dp_lr", "bridging_method": "zbl"}
```

A model trained without it is fine-tuned into its bridged form:

```bash
dp --pt-expt train input.json --finetune model.ckpt.pt
```

[`scan.py`](scan.py) shows what the trained model does at a contact. For
every pair of elements in a frame it pushes one pair together and prints the
energy change, its long-range part and the two charges, beside the window
across which the charges are switched off:

```bash
python scan.py model.ckpt.pt frame.xyz --png scan.png
```

A bonded pair is compressed by moving one atom along the bond; for any other
pair the neighbour's whole molecule moves, rigid (`--head` picks the branch of
a multi-task checkpoint).

The term guards a pair contact in otherwise normal surroundings; a badly
packed box still needs a classical pre-relaxation
([MD](../../docs/md.md#relaxing-a-packed-box-first)).
