# Cost

Measured on one GB10 with the water model, 192 atoms per frame. Other
hardware and models will differ.

## One backward for both energies

The backbone runs once per evaluation: the charge head reads the features the
energy head produced. The short-range energy and the long-range term are then
differentiated together, once, onto the edge vectors: in the model's own
forward, and in the MD evaluator (`evaluator.merge_backward`, on by default).
Born tensors add one backward of their own.

| | short-range | long-range | with Born tensors |
|---|---:|---:|---:|
| training, batch 32 (s/batch) | 0.410 | 0.473 | |
| MD, 12,288 atoms (ms/step) | 4.7 | 8.1 | 9.9 |
| MD, 98,304 atoms (ms/step) | 35.5 | 41.0 | 54.2 |
| MD, 786,432 atoms (ms/step) | 243 | 310 | 425 |

MD is NVE with the compressed model on one device. Peak memory at 786,432
atoms is 10.2 GiB, and 11.2 GiB with Born tensors. The reciprocal sum grows
with the mesh as well as with the atom count
([choosing the mesh](alpha-and-mesh.md#choosing-alpha-and-the-mesh)). For
several GPUs see [partitioned MD](partitioned-md.md).

## With the compressed backbone

6,144 water atoms, 1,000 NVE steps. These rows were measured with two
backward passes per step, so compare within the table:

| | ms/step | peak GiB |
|---|---:|---:|
| short-range | 226.8 | 6.28 |
| short-range, compressed | 20.9 | 0.32 |
| long-range | 373.3 | 6.41 |
| long-range, compressed | 27.2 | 0.34 |

Compression makes the long-range model 13.7× faster and cuts its memory 19×,
with the NVE drift unchanged. The tabulation error is 1e-5 eV/Å in the forces
and 1e-7 e in the charges and Born tensors, three orders below the model's
error against DFT. A stride finer than the default 0.01 Å gains nothing.
