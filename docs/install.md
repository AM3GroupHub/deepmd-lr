# Installing

Use Python 3.11–3.13. Install the PyTorch build for your CUDA first, so pip
keeps it; DeePMD-kit 3.2.1 requires `torch==2.11.0.*`. For the tested aarch64
GB10 with CUDA 13:

```bash
pip install --index-url https://download.pytorch.org/whl/cu130 "torch==2.11.0+cu130"
pip install deepmd-lr
```

`deepmd-lr` brings DeePMD-kit 3.2.1 with its PyTorch backend (e3nn, vesin,
warp), `nvalchemi-toolkit-ops`, ASE and `mpich`, which DeePMD-kit's wheel loads
without declaring it.

From a clone, for development (add `--no-deps` on an environment with a
[source build](compression.md#building-the-cuda-operators) of DeePMD-kit):

```bash
pip install -e ".[test]" ruff
```

- **The wheel's DeePMD operators are CPU-only**, which suffices for the
  uncompressed path. The compressed backbone needs a
  [source build](compression.md#building-the-cuda-operators).
- **Checkpoints written under deepmd-kit 3.2.0 load, restart and fine-tune.**
  DeePMD-kit 3.2.1 alone refuses them; the plugin drops the tables it no
  longer stores.

## Smoke test

```bash
deepmd-lr --version
python -c "
import torch, warp, deepmd, deepmd_lr
warp.init()
print('torch', torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))
from nvalchemiops.torch.interactions.electrostatics.pme import particle_mesh_ewald
from deepmd.pt_expt.descriptor.dpa4c import DescrptDPA4C
print('ok')
"
```

This checks imports and GPU discovery only. [Tests](tests.md) exercise the
kernels.

## Releasing

The version is `__version__` in `deepmd_lr/__init__.py`.

```bash
pip install build twine
python -m build                                   # dist/*.tar.gz and dist/*.whl
twine check dist/*
twine upload --repository testpypi dist/*         # try it from TestPyPI first
twine upload dist/*
```

Try the TestPyPI upload in a fresh environment before the real one:
`pip install --index-url https://test.pypi.org/simple/ --extra-index-url
https://pypi.org/simple/ deepmd-lr`, then `deepmd-lr --version`. A PyPI version
cannot be uploaded twice: bump `__version__` for every release, and tag the
commit `v<version>`.
