# Installing

Use Python 3.11–3.13. Install the dependencies first and the package last,
without them, so pip does not replace a chosen CUDA build of torch or
DeePMD-kit. The recipe is for the tested aarch64 GB10 environment with
CUDA 13; deepmd-kit 3.2.1 requires `torch==2.11.0.*`.

```bash
pip install --index-url https://download.pytorch.org/whl/cu130 "torch==2.11.0+cu130"
pip install "deepmd-kit==3.2.1"
pip install "e3nn>=0.5.9" "vesin[torch]" mpich                    # deepmd's torch-path extras
pip install "nvalchemi-toolkit-ops>=0.6.0" "warp-lang>=1.16.0"    # the PME engine
pip install "dpdata>=0.2.7" "ase>=3.29" pytest pytest-cov ruff     # data, MD, dev tools
pip install -e . --no-deps                                        # from the repository root
```

- **The PyPI wheel needs `mpich`.** Without it
  `import deepmd.pt_expt.descriptor` raises `PackageNotFoundError`.
- **The wheel's DeePMD operators are CPU-only**, which suffices for the
  uncompressed path. The compressed backbone needs a
  [source build](compression.md#building-the-cuda-operators).
- **Checkpoints written under deepmd-kit 3.2.0 load, restart and fine-tune.**
  DeePMD-kit 3.2.1 alone refuses them; the plugin drops the tables it no
  longer stores.

## Smoke test

```bash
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
