# Compressed backbone

DeePMD-kit compresses DPA4C into radial tables and one fused CUDA kernel. The
descriptor is where the time goes, so a long-range model gets the full
benefit: 13.7× per step and 19× less memory
([cost](cost.md#with-the-compressed-backbone)).

```python
atoms.calc = LongRangeCalculator("model.ckpt.pt", compress=True)   # ASE
ev = build_evaluator("model.ckpt.pt", atoms, compress=True)        # GPU MD
model.enable_compression(table_stride_1=0.01)                      # a loaded model, on the GPU
```

- `compress=True` uses a 0.01 Å table stride; a float sets another.
- **Inference only.** A compressed model refuses training mode.
- **Compress once per process, after loading.** The tables are not saved,
  and `load_model` rejects a `state_dict` saved from a compressed model.
- **The run's `charge_spin` is folded into the tables.** A forward with
  another one is refused.
- The multi-GPU evaluator compresses once, before making replicas.
- `model.hessian(...)` works on a compressed model: the Hessian of the network
  the tables approximate ([hessian.md](hessian.md)).
- A multipole or induced-dipole head takes its moments from a table beside
  the kernel ([multipoles](multipoles.md#dpa4c)).
- The only new error is the tabulation, 1e-5 eV/Å in the forces.

## Requirements

- A deepmd-kit **built from source with the CUDA operators**
  ([below](#building-the-cuda-operators)). On the PyPI wheel `compress=True`
  raises.
- `DP_CUDA_INFER=1`, set for you if unset. Level 2 is refused for a model
  with `long_range`; a short-range model may use it, with or without
  [bridging](short-contacts.md).
- A `float32` descriptor of one block (`n_blocks: 1`) with no
  `exclude_types`. DeePMD-kit compresses a deeper DPA4C for its export route
  only ([LAMMPS](#lammps)); here it is refused.

## LAMMPS

A short-range model goes through DeePMD-kit's own commands, which write the
compressed `.pt2` that `pair_style deepmd` runs, Kokkos included.
[Bridging](short-contacts.md) stays with it, and a DPA4C of several blocks
goes the same way.

```bash
dp --pt-expt freeze -c model.ckpt.pt -o model.pt2
dp --pt-expt compress -i model.pt2 -o model_c.pt2
```

The compact file needs a `float32` fitting net with `"resnet_dt": false`.
With the default `resnet_dt`, `dp compress` still writes a correct file, on
the graph lower instead. A model with `long_range` has no export
([MD](md.md)).

## Building the CUDA operators

For an aarch64 GB10 with CUDA 13.0, cmake 3.28, gcc 13 and torch
2.11.0+cu130, starting from the `dpmd` environment
([installation](install.md)). Adjust the CUDA path and the architecture flags
for your machine. About two minutes on 20 cores.

```bash
conda create --clone dpmd -n dpmd-cuda && conda activate dpmd-cuda
pip install "scikit-build-core>=1" setuptools_scm dependency_groups packaging ninja hatch-fancy-pypi-readme
git clone --branch v3.2.1 --depth 1 https://github.com/deepmodeling/deepmd-kit.git && cd deepmd-kit
export DP_VARIANT=cuda CUDAToolkit_ROOT=/usr/local/cuda DP_ENABLE_TENSORFLOW=0 \
       TORCH_CUDA_ARCH_LIST="12.0" SETUPTOOLS_SCM_PRETEND_VERSION=3.2.1 \
       SKBUILD_CMAKE_DEFINE="CMAKE_CUDA_ARCHITECTURES=120;DEEPMD_CUDA_PORTABLE_PTX=OFF;CMAKE_DISABLE_FIND_PACKAGE_MPI=ON;CMAKE_CUDA_FLAGS=-gencode arch=compute_120,code=sm_120"
pip install --no-build-isolation --no-deps -v .
cd /path/to/deepmd-lr
pip install --no-deps -e .
```

On the NUS clusters the recipe is one script:
`bash scripts/cluster/build_deepmd_cuda_cluster.sh vanda` (A40) or `hopper`
(H200). `scripts/cluster/fix_prefix.py` renames the resulting environment
without a rebuild.

Verify from the `deepmd-lr` repository root:

```bash
python -c "import deepmd.pt_expt; from deepmd.pt_expt.kernels.dpa4c.graph_compress import op_available; print(op_available())"   # True
DEEPMD_LR_REQUIRE_COMPRESS=1 pytest tests/      # fails collection if CUDA or the operator is missing
```
