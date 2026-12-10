# SPDX-License-Identifier: MIT
"""Let DeePMD-kit 3.2.1 take the checkpoints DeePMD-kit 3.2.0 wrote.

3.2.0 stored a few constant index and coefficient tables of the DPA4C and
DPA4 descriptors as buffers; 3.2.1 derives them and has no such entries. Not
all of its loaders were told:

- ``dp train --restart`` and ``--init-model`` compare the key sets first
  (``check_expert_state``) and refuse every 3.2.0 checkpoint, of either
  descriptor;
- a DPA4 descriptor still refuses one of the entries at a strict load, which
  is what ``--finetune`` and :func:`deepmd_lr.ase.load_model` do.

The tables hold no trained number, so dropping them loses nothing.
"""

from typing import (
    Any,
)

__all__ = ["RETIRED_BUFFERS", "install"]

#: State-dict entries of 3.2.0 that 3.2.1 derives, by the end of their key.
RETIRED_BUFFERS = (
    ".angular_channel_index",
    ".angular_harmonic_index",
    ".gie.l1_local_index",
    # `wigner_calc` and, with `extra_node_l`, `gie_zonal_wigner_calc`.
    "wigner_calc._l2_monomial_coeff",
)

_MARK = "_deepmd_lr_takes_3_2_0"


def install() -> None:
    """Drop the retired entries where DeePMD-kit does not. Idempotent."""
    from deepmd.pt_expt.descriptor.dpa4 import DescrptDPA4
    from deepmd.pt_expt.train import training

    load = DescrptDPA4._load_from_state_dict
    if not getattr(load, _MARK, False):

        def _load_from_state_dict(
            self: Any, state_dict: dict, prefix: str, *args: Any, **kwargs: Any
        ) -> None:
            state_dict.pop(prefix + "gie.l1_local_index", None)
            load(self, state_dict, prefix, *args, **kwargs)

        setattr(_load_from_state_dict, _MARK, True)
        DescrptDPA4._load_from_state_dict = _load_from_state_dict

    check = training.check_expert_state
    if not getattr(check, _MARK, False):

        def check_expert_state(missing: Any, unexpected: Any) -> None:
            check(
                missing,
                [name for name in unexpected if not name.endswith(RETIRED_BUFFERS)],
            )

        setattr(check_expert_state, _MARK, True)
        training.check_expert_state = check_expert_state
