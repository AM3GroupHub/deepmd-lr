# Which neighbour list runs

| path | builder |
|---|---|
| training and ASE inference | DeePMD-kit's descriptor graph |
| charge fallback, when the captured features cannot carry gradients | `build_neighbor_graph_fast` |
| GPU MD through `DistributedEvaluator` | `GpuNeighborList` |

## The descriptor's

`neighbor_graph_method` resolves once at training startup (`auto` is `nv`,
the nvalchemiops cell list, on CUDA) and is not stored in the checkpoint.
`load_model` and `LongRangeCalculator` resolve it again. A model rebuilt by
hand falls back to `dense`, which is O(N²): 48 GB and 724 ms against 4 GB and
201 ms on a 6,520-atom frame, for the same energy.

## The charge fallback

`build_neighbor_graph_fast(method="auto")` takes the cell list on CUDA for
every frame with a cell, and from 1,024 atoms for a frame without one.
`"cell_list"` or `"dense"` forces either; the graph is the same. Compressed
models never take this path.

## The virial

The strain is applied to the finished edge vectors, so the virial needs no
derivative through the box and is exact with every builder.

## GPU MD

`GpuNeighborList` searches at `rcut` every evaluation, on the device. One
device searches the real cell and records periodic edge shifts; several
search owned atoms and halo nodes
([partitioning](partitioned-md.md#how-the-atoms-are-split)). The skin
controls halo reuse, not pair-list reuse.

More in [the device list](partitioned-md.md#the-neighbour-list-lives-on-the-device)
and [host transfers](partitioned-md.md#what-the-driver-returns). The same CSR
rows serve the [Born kernel](born-charges.md#implementation-notes).
