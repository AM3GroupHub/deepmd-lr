# SPDX-License-Identifier: MIT
"""Fitting heads contributed by this plugin."""

from deepmd_lr.fitting.charge import (
    CHARGE_VAR_NAME,
    ChargeFittingNet,
    ChargeFittingNetDP,
    project_to_total_charge,
)
from deepmd_lr.fitting.softness import (
    SOFTNESS_VAR_NAME,
    SoftnessFittingNet,
    SoftnessFittingNetDP,
)

__all__ = [
    "CHARGE_VAR_NAME",
    "SOFTNESS_VAR_NAME",
    "ChargeFittingNet",
    "ChargeFittingNetDP",
    "SoftnessFittingNet",
    "SoftnessFittingNetDP",
    "project_to_total_charge",
]
