# SPDX-License-Identifier: MIT
"""Let ``dp_lr`` take DeePMD-kit's ``bridging_method`` keys.

DeePMD-kit rewrites a model config that carries ``bridging_method`` into its
``linear_ener`` composition before it looks at ``model.type``, and refuses
any type but ``standard`` and ``dpa4``. A ``dp_lr`` model builds the same
composition itself (:meth:`LongRangeEnergyModel.get_model`), so its config
has to reach it unexpanded.

Its bridging also looks every type of the ``type_map`` up as an element. The
type maps ``scripts/xyz_to_deepmd.py`` writes list the periodic table behind
ASE's placeholder ``"X"``, so that a type index is the atomic number; no atom
has that type, and it is entered in DeePMD-kit's two tables as what it is, a
type with no nucleus and no radius.
"""

import functools
import importlib
from typing import (
    Any,
)

import numpy as np

__all__ = ["install"]

_MARK = "_deepmd_lr_passes_dp_lr"

#: ASE's placeholder at index 0 of a periodic-table type map.
_DUMMY_TYPE = "X"


def install() -> None:
    """Pass ``dp_lr`` configs through DeePMD-kit's bridging expansion
    untouched, and let a type map hold the placeholder type. Idempotent."""
    from deepmd.dpmodel.atomic_model import inner_potential
    from deepmd.utils import element_radii

    inner_potential.ELEMENT_TO_Z.setdefault(_DUMMY_TYPE, 0)
    element_radii._SYMBOL_TO_RADIUS.setdefault(_DUMMY_TYPE, 0.0)
    series = inner_potential.InnerPotential._series_constants
    if not getattr(series, _MARK, False):
        # With no nucleus, the X-X screening length divides by zero, into a
        # table entry of zero amplitude that no atom ever reads.
        @functools.wraps(series)
        def _series_constants(self: Any, type_map: list[str]) -> Any:
            with np.errstate(divide="ignore"):
                return series(self, type_map)

        setattr(_series_constants, _MARK, True)
        inner_potential.InnerPotential._series_constants = _series_constants

    module = importlib.import_module("deepmd.pt_expt.model.get_model")
    upstream = module.expand_bridging_method
    if getattr(upstream, _MARK, False):
        return

    def expand_bridging_method(data: dict[str, Any]) -> dict[str, Any]:
        if str(data.get("type", "standard")) == "dp_lr":
            return data
        return upstream(data)

    setattr(expand_bridging_method, _MARK, True)
    module.expand_bridging_method = expand_bridging_method
