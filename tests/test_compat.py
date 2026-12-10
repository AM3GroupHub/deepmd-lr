# SPDX-License-Identifier: MIT
"""Checkpoints of DeePMD-kit 3.2.0 under 3.2.1 (:mod:`deepmd_lr.compat`).

3.2.0 stored constant tables of its descriptors that 3.2.1 derives. The
restart check of ``dp train`` and the DPA4 descriptor's strict load refuse
them; the plugin drops them, and nothing else.
"""

import pytest
import torch
from deepmd.pt_expt.train import training

from deepmd_lr.compat import RETIRED_BUFFERS

from .test_dpa4 import build_dpa4
from .test_joint_model import build

PREFIX = "model.Default.atomic_model.descriptor"
STORED = {
    "dpa4c": ("angular_channel_index", "angular_harmonic_index"),
    "dpa4": ("gie.l1_local_index", "wigner_calc._l2_monomial_coeff"),
}


def test_every_stored_table_is_listed():
    for names in STORED.values():
        for name in names:
            assert (PREFIX + "." + name).endswith(RETIRED_BUFFERS)


def test_the_restart_check_ignores_what_3_2_0_stored():
    training.check_expert_state([], [PREFIX + name for name in RETIRED_BUFFERS])
    # A DPA4 with `extra_node_l` has a second Wigner calculator.
    training.check_expert_state(
        [], [PREFIX + ".gie_zonal_wigner_calc._l2_monomial_coeff"]
    )


def test_the_restart_check_still_refuses_anything_else():
    with pytest.raises(ValueError, match="does not"):
        training.check_expert_state([], [PREFIX + ".some_weight"])
    with pytest.raises(ValueError, match="lacks"):
        training.check_expert_state([PREFIX + ".some_weight"], [])


@pytest.mark.parametrize("kind", list(STORED))
def test_a_state_with_the_stored_tables_loads_strictly(kind):
    model = build() if kind == "dpa4c" else build_dpa4()
    state = dict(model.state_dict())
    for name in STORED[kind]:
        state["atomic_model.descriptor." + name] = torch.arange(3)
    model.load_state_dict(state, strict=True)
    state["atomic_model.descriptor.some_weight"] = torch.arange(3)
    with pytest.raises(RuntimeError, match="some_weight"):
        model.load_state_dict(state, strict=True)
