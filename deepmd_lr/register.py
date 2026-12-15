# SPDX-License-Identifier: MIT
"""Entry-point target: importing this module registers the plugin's types.

``deepmd/pt_expt/__init__.py`` calls ``load_entry_point("deepmd.pt_expt")``,
whose implementation is ``[ep.load() for ep in eps]``. Note that it *loads*
each entry point and never calls it -- so registration has to be a side
effect of importing this module, not the body of a function. The entry point
in ``pyproject.toml`` therefore names this module, not a callable inside it.

The model, fitting head and schema register at import time. The training and
compression hooks are installed below, after those imports. This module runs
during every ``deepmd.pt_expt`` import, including ones that never touch this
plugin.

Ordering is safe. The model registry is read when a model is built, and
``argcheck``'s ``ArgsPlugin`` registry is read lazily by ``model_args()`` at
input-normalization time -- both strictly after the backend import that
brings us here.
"""

from deepmd_lr import (  # schema args; `same_as`, EMA, compression, loss hooks
    argcheck,
    bridging,
    compat,
    compress,
    ema_default,
    loss,
    same_as,
)
from deepmd_lr.fitting import (  # registers the fitting heads
    charge,
    multipole,
    polarizability,
)
from deepmd_lr.model import (  # registers the `dp_lr` model type
    lr_model,
)

# `same_as` is not registration-by-decorator: it wraps DeePMD-kit symbols.
# Install it after the imports because it imports
# `deepmd.pt_expt.train.training`, and we are running *inside*
# `deepmd.pt_expt.__init__`. Kept here rather than at `same_as` import time so
# that merely importing the module -- which `argcheck` does, for one constant
# -- has no side effect on the backend.
same_as.install()
# Apply EMA defaults before CLI normalization and for direct Trainer callers.
# Install after `same_as` so the Trainer wrappers compose.
ema_default.install()
# A compressed DPA4C must ask for the CSR views its kernel needs; upstream's
# `get_geo_compress` never does for DPA4C. One boolean, see `compress.py`.
compress.install()

# `bridging_method` on a `dp_lr` model: upstream expands the key before it
# dispatches on the model type, and would refuse ours.
bridging.install()

# `ener_lr`: upstream's loss factory is a fixed if/elif over its own types.
loss.install()

# Checkpoints written by DeePMD-kit 3.2.0 hold tables 3.2.1 no longer stores.
compat.install()

__all__ = [
    "argcheck",
    "charge",
    "multipole",
    "polarizability",
    "compress",
    "ema_default",
    "loss",
    "lr_model",
    "same_as",
]
